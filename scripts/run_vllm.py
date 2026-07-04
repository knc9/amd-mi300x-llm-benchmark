"""Launch a vLLM inference server for a given model on AMD MI300X.

Reads vLLM parameters from configs/benchmark.yaml and starts the server
as a subprocess. Supports CLI overrides for model and tensor-parallel.
"""

import argparse
import subprocess
import sys
import yaml
from pathlib import Path


def load_benchmark_config(config_path: str) -> dict:
    """Load benchmark YAML config containing vLLM server settings."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_vllm_command(model_path: str, config: dict, overrides: dict) -> list[str]:
    """Construct the vLLM CLI command from config + CLI overrides."""
    vllm_cfg = config.get("vllm", {})
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--host", overrides.get("host", vllm_cfg.get("host", "0.0.0.0")),
        "--port", str(overrides.get("port", vllm_cfg.get("port", 8000))),
        "--gpu-memory-utilization", str(
            overrides.get("gpu_memory_utilization", vllm_cfg.get("gpu_memory_utilization", 0.90))
        ),
        "--max-model-len", str(
            overrides.get("max_model_len", vllm_cfg.get("max_model_len", 8192))
        ),
        "--tensor-parallel-size", str(
            overrides.get("tensor_parallel_size", vllm_cfg.get("tensor_parallel_size", 1))
        ),
    ]
    # AMD ROCm: ensure device is set correctly
    cmd.extend(["--device", "cuda"])  # ROCm uses CUDA-compatible API
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Start vLLM server for benchmarking on AMD MI300X")
    parser.add_argument("--model-path", required=True, help="Local path to the model directory")
    parser.add_argument("--config", default="configs/benchmark.yaml", help="Benchmark config path")
    parser.add_argument("--host", default=None, help="Override vLLM host")
    parser.add_argument("--port", default=None, type=int, help="Override vLLM port")
    parser.add_argument("--tensor-parallel-size", default=None, type=int, help="Override TP size")
    parser.add_argument("--gpu-memory-utilization", default=None, type=float, help="Override GPU mem util")
    parser.add_argument("--max-model-len", default=None, type=int, help="Override max model length")
    args = parser.parse_args()

    config = load_benchmark_config(args.config)

    # Collect non-None overrides
    overrides = {k: v for k, v in {
        "host": args.host, "port": args.port,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
    }.items() if v is not None}

    cmd = build_vllm_command(args.model_path, config, overrides)
    print(f"Starting vLLM server:\n  {' '.join(cmd)}")

    # Launch vLLM as foreground process so logs stream to console
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nvLLM server stopped.")
    except subprocess.CalledProcessError as e:
        print(f"vLLM exited with code {e.returncode}")
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
