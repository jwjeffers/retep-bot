from __future__ import annotations
"""
Overnight unattended 8B QLoRA training + GGUF export + dashboard refresh runner.
Keeps Windows awake while running, streams all output to training/outputs/retep-8b/train_8b.log,
and restores normal sleep settings on exit.
"""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "training" / "outputs" / "retep-8b"
LOG_PATH = OUT_DIR / "train_8b.log"


def _set_keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    try:
        flags = 0x80000001 if enable else 0x80000000  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    steps = [
        [
            py, "-m", "training.train_lora",
            "--model", "unsloth/Meta-Llama-3.1-8B-Instruct",
            "--output-dir", str(OUT_DIR),
            "--batch-size", "2",
            "--grad-accum", "8",
            "--epochs", "1.0",
            "--lr", "8e-5",
            "--lora-r", "32",
            "--lora-alpha", "64",
        ],
        [
            py, "-m", "training.export_gguf",
            "--merged-dir", str(OUT_DIR / "merged_hf"),
            "--outfile", str(OUT_DIR / "retep-8b-q4_k_m.gguf"),
            "--quant", "Q4_K_M",
        ],
        [
            py, "-c",
            "from core.dashboard import generate_dashboard; print('Dashboard refreshed:', generate_dashboard())",
        ],
    ]

    _set_keep_awake(True)
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as lf:
            for cmd in steps:
                header = "\n>>> " + " ".join(cmd) + "\n"
                lf.write(header)
                lf.flush()
                sys.stdout.write(header)
                sys.stdout.flush()

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()

                rc = proc.wait()
                if rc != 0:
                    raise SystemExit(rc)

        print("\n=== ALL DONE: Retep 8B QLoRA trained, quantized to GGUF, and Dashboard updated! ===")
    finally:
        _set_keep_awake(False)


if __name__ == "__main__":
    main()
