# Retep QLoRA Training & Refresh Guide

This folder contains everything needed to train (and periodically refresh every 3–6 months) Retep's LoRA model locally on your **NVIDIA RTX 4070 SUPER (12 GB VRAM)** and deploy the merged GGUF to **Ollama** on your Oracle Cloud ARM VM.

## 1. Prepare the Dataset (Runs on Windows in ~15 seconds)

Pull the latest `retep.db` from your Oracle VM (optional if running locally), then generate `train.jsonl` and `val.jsonl`:

```powershell
# Optional: pull fresh DB from Oracle
scp -i path\to\your\oracle.key opc@150.136.90.166:~/retep-bot/retep.db training\data\retep_snapshot.db

# Clean & window messages into ChatML JSONL
python training/prepare_dataset.py --db retep.db --out-dir training/data --target-examples 30000
```

Inspect `training/data/sample_preview.txt` and `training/data/dataset_stats.json` to verify the cleaned conversations look natural.

- **Optional nickname overrides:** Create `training/aliases.json` mapping `{"discord_user_id": "PreferredName"}` if you want specific canonical names.
- **Optional PII blocklist:** Create `training/redacted_terms.txt` (gitignored), one sensitive term/name per line, to scrub before training.

## 2. Train the 4-bit QLoRA (RTX 4070 SUPER)

Unsloth's Triton kernels run smoothest in **WSL2 (Ubuntu)** with Python 3.11:

```bash
# One-time setup inside WSL2 Ubuntu (or dedicated Python 3.11 training venv)
python3 -m venv .venv-train
source .venv-train/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r training/requirements-train.txt

# Train Llama 3.2 3B Instruct (~45–60 min on RTX 4070 SUPER, ~2.0 GB GGUF for Oracle ARM)
python -m training.train_lora \
  --model unsloth/Llama-3.2-3B-Instruct-bnb-4bit \
  --output-dir training/outputs/retep-3b \
  --epochs 1.5

# (Optional) Train Llama 3.1 8B Instruct (~2 hrs on RTX 4070 SUPER, ~4.7 GB GGUF)
python -m training.train_lora \
  --model unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --output-dir training/outputs/retep-8b \
  --epochs 1.5
```

## 3. Test Locally & Deploy to Oracle Cloud VM

1. **Test locally in Ollama:**
   ```bash
   cd training/outputs/retep-3b/gguf
   ollama create retep -f Modelfile
   ollama run retep
   ```

2. **Deploy to your resized Oracle ARM VM (4 OCPUs / 24 GB RAM):**
   ```bash
   # On Oracle VM (one-time Ollama install):
   curl -fsSL https://ollama.com/install.sh | sh

   # Copy merged GGUF + Modelfile from your PC to Oracle VM:
   scp -i path\to\your\oracle.key training\outputs\retep-3b\gguf\*.gguf training\outputs\retep-3b\gguf\Modelfile opc@150.136.90.166:~/retep-model/

   # On Oracle VM: register model and enable LLM in .env
   cd ~/retep-model && ollama create retep -f Modelfile
   # Add to ~/retep-bot/.env:
   #   LLM_ENABLED=true
   #   OLLAMA_URL=http://127.0.0.1:11434
   #   OLLAMA_MODEL=retep
   #   RAG_ENABLED=true
   sudo systemctl restart retep
   ```
