"""Download LLM models from HuggingFace for AMD MI300X benchmarking.

Reads model definitions from configs/models.yaml, downloads each model
using huggingface_hub with authentication support and progress display.
"""

import argparse
import os
import yaml
from pathlib import Path

from huggingface_hub import snapshot_download, login


def load_model_config(config_path: str) -> dict:
    """Load and return model definitions from YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def download_model(hf_id: str, quantization: str, output_dir: str) -> str:
    """Download a specific model+quantization variant from HuggingFace."""
    # Quantized models have different repo IDs on HuggingFace
    if quantization != "fp16":
        quant_suffix = quantization.replace("_", "-")
        repo_id = f"{hf_id}-{quant_suffix}"
    else:
        repo_id = hf_id

    local_dir = Path(output_dir) / repo_id.replace("/", "--")
    print(f"Downloading {repo_id} -> {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(local_dir),
            local_dir_use_symlinks=True,
            resume_download=True,
        )
    except Exception as e:
        print(f"  [WARN] {quantization} variant not found for {hf_id}: {e}")
        # Fall back to base model for fp16 download
        if quantization == "fp16":
            raise
        return None

    print(f"  Saved to {local_dir}")
    return str(local_dir)


def main():
    parser = argparse.ArgumentParser(description="Download benchmark models from HuggingFace")
    parser.add_argument("--config", default="configs/models.yaml", help="Path to models config")
    parser.add_argument("--output-dir", default="models", help="Local directory for downloads")
    parser.add_argument("--model", default=None, help="Download only this model name (e.g. llama-3.1-8b)")
    parser.add_argument("--quant", default=None, help="Download only this quantization (e.g. fp16)")
    parser.add_argument("--hf-token", default=None, help="HuggingFace API token (or set HF_TOKEN env)")
    args = parser.parse_args()

    # Authenticate with HuggingFace if token provided
    token = args.hf_token or os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
        print("Authenticated with HuggingFace")

    config = load_model_config(args.config)
    models = config.get("models", {})

    for name, spec in models.items():
        # Filter by --model and --quant CLI flags
        if args.model and name != args.model:
            continue
        for quant in spec["quantizations"]:
            if args.quant and quant != args.quant:
                continue
            download_model(spec["hf_id"], quant, args.output_dir)

    print("Download complete.")


if __name__ == "__main__":
    main()
