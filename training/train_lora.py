from __future__ import annotations
"""
Native Windows/Linux 4-bit QLoRA fine-tuning script for Retep using
PyTorch CUDA + Hugging Face transformers + PEFT + TRL + bitsandbytes.

Tuned for NVIDIA RTX 4070 SUPER (12 GB VRAM, Ada Lovelace BF16) + 64 GB RAM.
Default base model: unsloth/Llama-3.2-3B-Instruct (ungated Meta Llama 3.2 3B,
~2.0 GB Q4_K_M GGUF for fast 24/7 inference on Oracle Cloud ARM VM).
"""

import argparse
import gc
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_lora")

# Ungated HF mirror of Llama-3.2-3B-Instruct (quantized to 4-bit NF4 on load)
DEFAULT_MODEL = "unsloth/Llama-3.2-3B-Instruct"

SANITY_PROMPTS = [
    "Frostbyte: anyone down for league tonight\nYogomogo: only if we ban briar",
    "Sapientor: bro i literally carried that last game\nFeelsVladMan: you were 1/9",
    "Yogomogo: whats the move for dinner",
    "KingSirk: retep be honest am i washed",
]


def detect_stop_tokens(model_name: str) -> list[str]:
    lower = model_name.lower()
    if "qwen" in lower:
        return ["<|im_end|>", "<|endoftext|>"]
    return ["<|eot_id|>", "<|end_of_text|>"]


def write_ollama_modelfile(
    out_path: Path,
    gguf_filename: str,
    stop_tokens: list[str],
    system_prompt: str,
) -> None:
    stops = "\n".join(f'PARAMETER stop "{tok}"' for tok in stop_tokens)
    content = f'''FROM ./{gguf_filename}

PARAMETER temperature 0.85
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.15
PARAMETER num_ctx 2048
PARAMETER num_predict 140
{stops}

SYSTEM """{system_prompt}"""
'''
    out_path.write_text(content, encoding="utf-8")
    logger.info("Wrote Ollama Modelfile -> %s", out_path)


def to_prompt_completion(example: dict) -> dict:
    """Split [system, user, assistant] into TRL prompt/completion for response-only loss."""
    msgs = example["messages"]
    return {
        "prompt": msgs[:-1],
        "completion": [msgs[-1]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Retep with 4-bit QLoRA on RTX 4070 SUPER")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HF base model ID")
    parser.add_argument("--train-file", type=Path, default=Path("training/data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/retep-3b"))
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step cap for smoke testing")
    parser.add_argument("--skip-merge", action="store_true", help="Only save LoRA adapter (skip BF16 merge)")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer
    from training.prepare_dataset import SYSTEM_PROMPT

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected! Run with .venv-train\\Scripts\\python.exe")

    if not args.train_file.exists():
        raise FileNotFoundError(
            f"Training file not found: {args.train_file}. Run `python training/prepare_dataset.py` first."
        )

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    logger.info(
        "GPU: %s | BF16: %s | Model: %s",
        torch.cuda.get_device_name(0), use_bf16, args.model,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    logger.info("Loading 4-bit quantized base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    data_files = {"train": str(args.train_file)}
    if args.val_file.exists():
        data_files["validation"] = str(args.val_file)
    dataset = load_dataset("json", data_files=data_files)
    dataset = dataset.map(to_prompt_completion, remove_columns=["messages"])

    has_val = "validation" in dataset and args.max_steps < 0
    if args.max_steps > 0:
        # Slice tiny subset during smoke test so dataset loading/tokenization is instant
        dataset["train"] = dataset["train"].select(range(min(len(dataset["train"]), args.max_steps * args.batch_size * args.grad_accum * 2)))

    logger.info("Loaded %d train examples (eval=%s)", len(dataset["train"]), has_val)

    checkpoints_dir = args.output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    effective_batch = args.batch_size * args.grad_accum
    est_steps = max(1, int((len(dataset["train"]) / effective_batch) * args.epochs))
    warmup_steps = min(100, max(2, int(est_steps * 0.05))) if args.max_steps < 0 else 1

    sft_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        max_length=args.max_length,
        completion_only_loss=True,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1 if args.max_steps > 0 else 25,
        eval_strategy="steps" if has_val else "no",
        eval_steps=250 if has_val else None,
        save_strategy="steps" if args.max_steps < 0 else "no",
        save_steps=500 if args.max_steps < 0 else 500,
        save_total_limit=3,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        dataloader_num_workers=0,  # Windows multiprocessing safe
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        peft_config=peft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if has_val else None,
        args=sft_args,
    )

    logger.info(
        "Starting QLoRA training (effective_batch=%d, warmup_steps=%d)...",
        effective_batch, warmup_steps,
    )
    trainer_stats = trainer.train()
    logger.info("Training finished! Metrics: %s", trainer_stats.metrics)

    # 1. Save portable LoRA adapter (~90 MB)
    adapter_dir = args.output_dir / "lora_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved LoRA adapter -> %s", adapter_dir)

    # 2. Quick qualitative sanity check on GPU
    trainer.model.eval()
    trainer.model.config.use_cache = True
    logger.info("=== Qualitative Sanity Check ===")
    for prompt in SANITY_PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = trainer.model.generate(
                **inputs,
                max_new_tokens=70,
                temperature=0.85,
                top_p=0.9,
                repetition_penalty=1.15,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        reply = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        ).strip()
        logger.info("\n[CONTEXT]\n%s\n[RETEP]: %s\n", prompt, reply)

    # 3. Free VRAM and perform exact BF16 merge in system RAM (64 GB RAM makes this fast & lossless)
    if not args.skip_merge:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()

        merged_dir = args.output_dir / "merged_hf"
        logger.info("Reloading base model in BF16 on CPU for lossless LoRA merge -> %s...", merged_dir)
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map="cpu",
            use_kernels=False,
        )
        merged = PeftModel.from_pretrained(base_model, str(adapter_dir))
        merged = merged.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_dir))
        logger.info("Saved merged BF16 Hugging Face model -> %s", merged_dir)

        stop_tokens = detect_stop_tokens(args.model)
        write_ollama_modelfile(
            args.output_dir / "Modelfile",
            f"{args.output_dir.name}-q4_k_m.gguf",
            stop_tokens,
            SYSTEM_PROMPT,
        )


if __name__ == "__main__":
    main()
