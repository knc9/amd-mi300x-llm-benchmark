"""Compare benchmark results across FP16, INT8, and INT4 quantization levels.

Loads per-quantization JSON files, generates comparison tables and bar charts.
"""

import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

QUANT_ORDER = ["fp16", "int8", "int4_gptq", "int4_awq"]
COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]

def load_quant_results(base_dir: str, model_name: str) -> dict:
    """Load benchmark JSON for each quantization variant of a model."""
    results = {}
    for quant in QUANT_ORDER:
        path = Path(base_dir) / f"benchmark_{model_name}_{quant}.json"
        if path.exists():
            with open(path) as f:
                results[quant] = json.load(f)
    return results

def build_comparison_table(results, prompt="short", concurrency=1, max_tokens=128) -> pd.DataFrame:
    """Build DataFrame comparing metrics across quantization levels."""
    rows = []
    for quant, raw in results.items():
        key = f"concurrency_{concurrency}_tokens_{max_tokens}"
        if key in raw and prompt in raw[key]:
            rows.append({"quantization": quant, **raw[key][prompt]})
    return pd.DataFrame(rows)

def plot_comparison(df, output_dir):
    """Generate bar charts for throughput and latency by quantization."""
    if df.empty:
        print("No data to plot."); return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    quants = df["quantization"].tolist()
    axes[0].bar(quants, df["avg_tokens_per_second"], color=COLORS[:len(quants)])
    axes[0].set_title("Throughput by Quantization"); axes[0].set_ylabel("Tokens/Second")
    axes[1].bar(quants, df["avg_latency_ms"], color=COLORS[:len(quants)])
    axes[1].set_title("Latency by Quantization"); axes[1].set_ylabel("Latency (ms)")
    fig.savefig(output_dir / "quantization_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Compare quantization benchmark results")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--model", default="llama-3.1-8b")
    parser.add_argument("--prompt", default="short")
    parser.add_argument("--concurrency", default=1, type=int)
    parser.add_argument("--max-tokens", default=128, type=int)
    parser.add_argument("--output-dir", default="results/plots")
    args = parser.parse_args()
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    results = load_quant_results(args.results_dir, args.model)
    if not results:
        print(f"No results found for {args.model}"); return
    df = build_comparison_table(results, args.prompt, args.concurrency, args.max_tokens)
    print("\n=== Quantization Comparison ===\n", df.to_string(index=False))
    plot_comparison(df, output_dir)
    print(f"Chart saved to {output_dir}")

if __name__ == "__main":
    main()
