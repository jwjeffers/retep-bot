from __future__ import annotations
"""
QLoRA fine-tuning script for Retep using Unsloth on a single consumer GPU
(tuned for NVIDIA RTX 4070 SUPER 12 GB VRAM).

Trains a 4-bit quantized open-source base model (default: Llama-3.2-3B-Instruct
for fast 24/7 Oracle ARM CPU inference, or Llama-3.1-8B-Instruct for higher wit)
on the multi-turn ChatML JSONL dataset produced by training/prepare_dataset.py,
then exports both the portable PEFT LoRA adapter and a merged Q4_K_M GGUF for Ollama.
"""

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_lora")

DEFAULT_MODEL = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"

# Quick qualitative sanity prompts to run right after training finishes
SANITY_PROMPTS = [
    "Frostbyte: anyone down for league tonight\nYogomogo: only if we ban briar",
    "Sapientor: bro i literally carried that last game\nFeelsVladMan: you were 1/9",
    "Yogomogo: whats the move for dinner",
    "KingSirk: retep be honest am i washed",
]


def detect_template_config(model_name: str) -> tuple[str, str, str, list[str]]:
    """Return (unsloth_chat_template, instruction_part, response_part, stop_tokens)."""
    lower = model_name.lower()
    if "qwen" in lower:
        return (
            "qwen-2.5",
            "<|im_start|>user\n",
            "<|im_start|>assistant\n",
            ["<|im_end|>", "<|endoftext|>"],
        )
    # Default: Llama 3.1 / 3.2 instruct format
    return (
        "llama-3.1",
        "<|start_header_id|>user<|end_header_id|>\n\n",
        "<|start_header_id|>assistant<|end_header_id|>\n\n",
        ["<|eot_id|>", "<|end_of_text|>"],
    )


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Retep with Unsloth 4-bit QLoRA")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Unsloth/HF base model ID")
    parser.add_argument("--train-file", type=Path, default=Path("training/data/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/val.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/retep-3b"))
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--quant", type=str, default="q4_k_m", help="GGUF quantization method")
    parser.add_argument("--skip-gguf", action="store_true", help="Only save LoRA adapter (skip GGUF export)")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step cap for quick smoke tests")
    args = parser.parse_args()

    # Deferred heavy imports so --help works without GPU packages installed
    import torch
    from datasets import load_dataset
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from trl import SFTConfig, SFTTrainer
    from training.prepare_dataset import SYSTEM_PROMPT

    if not args.train_file.exists():
        raise FileNotFoundError(
            f"Training file not found: {args.train_file}. Run `python training/prepare_dataset.py` first."
        )

    template_name, instruction_part, response_part, stop_tokens = detect_template_config(args.model)
    logger.info("Loading base model %s (4-bit QLoRA, max_seq_length=%d)...", args.model, args.max_seq_length)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        dtype=None,  # Auto-selects BF16 on RTX 40-series
        load_in_4bit=True,
    )

    tokenizer = get_chat_template(tokenizer, chat_template=template_name)

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        use_rslora=True,
        random_state=42,
    )

    data_files = {"train": str(args.train_file)}
    if args.val_file.exists():
        data_files["validation"] = str(args.val_file)
    dataset = load_dataset("json", data_files=data_files)

    def format_chat(batch):
        texts = [
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    dataset = dataset.map(format_chat, batched=True, remove_columns=["messages"])
    logger.info("Formatted %d train examples", len(dataset["train"]))

    use_bf16 = is_bfloat16_supported()
    has_val = "validation" in dataset
    checkpoints_dir = args.output_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(checkpoints_dir),
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="adamw_8bit",
        weight_decay=0.01,
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=20,
        eval_strategy="steps" if has_val else "no",
        eval_steps=200 if has_val else None,
        save_strategy="steps",
        save_steps=400,
        save_total_limit=3,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        seed=42,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"] if has_val else None,
        args=sft_args,
    )

    # Mask loss on system prompt and chat history so Retep only learns how to reply
    trainer = train_on_responses_only(
        trainer,
        instruction_part=instruction_part,
        response_part=response_part,
    )

    logger.info("Starting QLoRA training (bf16=%s, effective_batch=%d)...", use_bf16, args.batch_size * args.grad_accum)
    trainer_stats = trainer.train()
    logger.info("Training complete! Metrics: %s", trainer_stats.metrics)

    # 1. Save portable LoRA adapter (~50-120 MB)
    adapter_dir = args.output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    logger.info("Saved LoRA adapter -> %s", adapter_dir)

    # 2. Quick qualitative check before export
    FastLanguageModel.for_inference(model)
    logger.info("=== Qualitative Sanity Check ===")
    for prompt in SANITY_PROMPTS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs,
                max_new_tokens=80,
                temperature=0.85,
                top_p=0.9,
                repetition_penalty=1.15,
                do_sample=True,
            )
        reply = tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True).strip()
        logger.info("\n[CONTEXT]\n%s\n[RETEP]: %s\n", prompt, reply)

    # 3. Export merged GGUF for Ollama / llama.cpp
    if not args.skip_gguf:
        gguf_dir = args.output_dir / "gguf"
        logger.info("Merging LoRA and exporting %s GGUF -> %s...", args.quant, gguf_dir)
        model.save_pretrained_gguf(
            str(gguf_dir),
            tokenizer,
            quantization_method=args.quant,
        )
        gguf_files = list(gguf_dir.glob("*.gguf"))
        gguf_name = gguf_files[0].name if gguf_files else f"unsloth.{args.quant.upper()}.gguf"
        write_ollama_modelfile(gguf_dir / "Modelfile", gguf_name, stop_tokens, SYSTEM_PROMPT)
        logger.info(
            "All set! Load into Ollama with:\n  cd %s && ollama create retep -f Modelfile && ollama run retep",
            gguf_dir,
        )


if __name__ == "__main__":
    main()
