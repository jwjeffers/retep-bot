from __future__ import annotations
"""
Convert a merged Hugging Face model directory (training/outputs/retep-3b/merged_hf)
into a quantized Q4_K_M GGUF file ready for Ollama / llama.cpp — works natively on Windows
by downloading the official prebuilt llama.cpp release binaries (no C++ compiler needed).
"""

import argparse
import json
import logging
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_gguf")

LLAMA_CPP_DIR = Path("training/tools/llama_cpp")
CONVERT_SCRIPT_URL = "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py"
RELEASES_API_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"


def ensure_llama_cpp_tools() -> tuple[Path, Path]:
    """Ensure convert_hf_to_gguf.py and llama-quantize(.exe) are present locally."""
    LLAMA_CPP_DIR.mkdir(parents=True, exist_ok=True)
    repo_dir = LLAMA_CPP_DIR / "repo"
    convert_script = repo_dir / "convert_hf_to_gguf.py"

    if not convert_script.exists():
        logger.info("Fetching conversion scripts from ggml-org/llama.cpp (sparse clone)...")
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        subprocess.run(
            [
                "git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                "https://github.com/ggml-org/llama.cpp.git", str(repo_dir),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo_dir), "sparse-checkout", "set", "conversion", "gguf-py"],
            check=True,
        )

    exe_name = "llama-quantize.exe" if platform.system() == "Windows" else "llama-quantize"
    existing = list(LLAMA_CPP_DIR.rglob(exe_name))
    if existing:
        return convert_script, existing[0]

    if platform.system() != "Windows":
        sys_bin = shutil.which("llama-quantize")
        if sys_bin:
            return convert_script, Path(sys_bin)
        raise RuntimeError("llama-quantize not found on PATH. Install llama.cpp or run on Windows.")

    logger.info("Fetching latest prebuilt Windows CPU llama.cpp release...")
    req = urllib.request.Request(RELEASES_API_URL, headers={"User-Agent": "retep-bot"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    zip_url = None
    for release in releases:
        for asset in release.get("assets", []):
            name = asset.get("name", "").lower()
            if "win-cpu-x64" in name and name.endswith(".zip"):
                zip_url = asset["browser_download_url"]
                break
        if zip_url:
            break
    if not zip_url:
        raise RuntimeError("Could not find win-cpu-x64 release zip in ggml-org/llama.cpp")

    zip_path = LLAMA_CPP_DIR / "llama_cpp_win.zip"
    logger.info("Downloading %s...", zip_url)
    urllib.request.urlretrieve(zip_url, zip_path)

    bin_dir = LLAMA_CPP_DIR / "bin"
    bin_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(bin_dir)
    zip_path.unlink(missing_ok=True)

    found = list(bin_dir.rglob(exe_name))
    if not found:
        raise RuntimeError(f"{exe_name} not found inside downloaded release zip")
    return convert_script, found[0]


def export_gguf(merged_dir: Path, out_file: Path, quant: str = "Q4_K_M") -> Path:
    if not merged_dir.exists():
        raise FileNotFoundError(f"Merged model directory not found: {merged_dir}")

    convert_script, quantize_bin = ensure_llama_cpp_tools()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    f16_file = out_file.with_name(out_file.stem + "-f16.gguf")

    logger.info("Step 1/2: Converting Hugging Face model -> F16 GGUF (%s)...", f16_file)
    subprocess.run(
        [sys.executable, str(convert_script), str(merged_dir), "--outfile", str(f16_file), "--outtype", "f16"],
        check=True,
    )

    logger.info("Step 2/2: Quantizing F16 GGUF -> %s (%s)...", quant, out_file)
    subprocess.run(
        [str(quantize_bin), str(f16_file), str(out_file), quant],
        check=True,
    )

    f16_file.unlink(missing_ok=True)
    size_gb = out_file.stat().st_size / (1024 ** 3)
    logger.info("Exported quantized GGUF -> %s (%.2f GB)", out_file, size_gb)
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Export merged HF model to quantized GGUF for Ollama")
    parser.add_argument("--merged-dir", type=Path, default=Path("training/outputs/retep-3b/merged_hf"))
    parser.add_argument("--outfile", type=Path, default=Path("training/outputs/retep-3b/retep-3b-q4_k_m.gguf"))
    parser.add_argument("--quant", type=str, default="Q4_K_M")
    args = parser.parse_args()
    export_gguf(args.merged_dir, args.outfile, args.quant)


if __name__ == "__main__":
    main()
