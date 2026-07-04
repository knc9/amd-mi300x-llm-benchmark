# AMD MI300X LLM Benchmark

> Open-source benchmarking of popular LLMs on AMD Instinct™ MI300X GPUs using ROCm

## Overview

This project provides a comprehensive benchmarking suite for measuring inference performance of open-source Large Language Models on AMD Instinct MI300X GPUs (192GB HBM3). The goal is to provide the community with transparent, reproducible performance data across the AMD ROCm ecosystem.

## Models Benchmarked

| Model | Size | Quantization |
|-------|------|--------------|
| Llama 3.1 | 8B, 70B | FP16, INT8, INT4 (GPTQ/AWQ) |
| Qwen2.5 | 7B, 14B, 72B | FP16, INT8, INT4 |
| Mistral | 7B, 8x7B (Mixtral) | FP16, INT8 |
| DeepSeek-V2 | 16B, 236B (MoE) | FP16, INT4 |

## Metrics Measured

- **Tokens/sec** (generation throughput)
- **Time-to-first-token (TTFT)**
- **Peak GPU memory utilization**
- **Batch efficiency** (throughput vs batch size scaling)
- **Quantization impact** (performance vs quality tradeoff)

## Frameworks

- **Inference engine:** vLLM (ROCm backend)
- **Model loading:** Hugging Face Transformers
- **Quantization:** AutoGPTQ, AWQ, bitsandbytes
- **Profiling:** PyTorch Profiler, ROCm SMI

## Hardware

- **GPU:** AMD Instinct MI300X (1x GPU, 192GB HBM3)
- **Software:** ROCm 6.x, PyTorch 2.x, Python 3.11

## Repository Structure

```
amd-mi300x-llm-benchmark/
├── README.md
├── requirements.txt
├── configs/
│   ├── models.yaml          # Model configurations
│   └── benchmark.yaml       # Benchmark parameters
├── scripts/
│   ├── download_models.py   # Download models from HuggingFace
│   ├── run_vllm.py          # Start vLLM inference server
│   ├── benchmark.py         # Run benchmark suite
│   └── profile_gpu.py       # GPU profiling with ROCm SMI
├── results/
│   └── .gitkeep
└── analysis/
    ├── plot_results.py      # Generate performance charts
    └── compare_quantization.py
```

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Download models
python scripts/download_models.py --config configs/models.yaml

# Start vLLM server
python scripts/run_vllm.py --model meta-llama/Llama-3.1-8B-Instruct

# Run benchmarks
python scripts/benchmark.py --config configs/benchmark.yaml

# Generate plots
python analysis/plot_results.py --results results/
```

## License

MIT License — All benchmark results and scripts are free to use and modify.

## Contributing

Contributions welcome! Please open an issue or PR to add new models, metrics, or configurations.

## Acknowledgments

- AMD Instinct MI300X GPU access provided by [AMD Developer Cloud](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
- Powered by AMD ROCm™
