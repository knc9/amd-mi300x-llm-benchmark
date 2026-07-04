"""Generate matplotlib charts from benchmark JSON results.

Reads benchmark_results.json, produces throughput vs concurrency and
latency breakdown charts. Saves as PNG files.
"""

import argparse, json, yaml
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

def flatten_results(raw: dict) -> pd.DataFrame:
    """Convert nested benchmark dict into a flat DataFrame."""
    rows = []
    for scenario_key, prompt_data in raw.items():
        parts = scenario_key.split("_")
        concurrency, max_tokens = int(parts[1]), int(parts[3])
        for prompt_name, metrics in prompt_data.items():
            row = {"scenario": scenario_key, "prompt": prompt_name,
                   "concurrency": concurrency, "max_tokens": max_tokens}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows)

def plot_throughput(df, output_dir):
    """Plot tokens/sec vs concurrency for each prompt type."""
    for prompt in df["prompt"].unique():
        subset = df[df["prompt"] == prompt]
        fig, ax = plt.subplots(figsize=(8, 5))
        for tokens in subset["max_tokens"].unique():
            grp = subset[subset["max_tokens"] == tokens].sort_values("concurrency")
            ax.plot(grp["concurrency"], grp["avg_tokens_per_second"], marker="o", label=f"tokens={tokens}")
        ax.set_xlabel("Concurrency"); ax.set_ylabel("Avg Tokens/Second")
        ax.set_title(f"Throughput vs Concurrency — {prompt}"); ax.legend(); ax.grid(True, alpha=0.3)
        fig.savefig(output_dir / f"throughput_{prompt}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

def plot_latency(df, output_dir):
    """Plot TTFT and total latency vs concurrency."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [(axes[0], "avg_ttft_ms", "TTFT"), (axes[1], "avg_latency_ms", "Latency")]:
        for prompt in df["prompt"].unique():
            grp = df[df["prompt"] == prompt].sort_values("concurrency")
            ax.plot(grp["concurrency"], grp[metric], marker="s", label=prompt)
        ax.set_xlabel("Concurrency"); ax.set_ylabel(f"{title} (ms)")
        ax.set_title(f"{title} vs Concurrency"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
    fig.savefig(output_dir / "latency_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Plot benchmark results")
    parser.add_argument("--results", default="results/benchmark_results.json")
    parser.add_argument("--output-dir", default="results/plots")
    args = parser.parse_args()
    output_dir = Path(args.output_dir); output_dir.mkdir(parents=True, exist_ok=True)
    df = flatten_results(load_results(args.results))
    plot_throughput(df, output_dir); plot_latency(df, output_dir)
    print(f"Charts saved to {output_dir}")

if __name__ == "__main__":
    main()
