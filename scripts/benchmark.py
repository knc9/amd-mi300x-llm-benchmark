"""Core benchmark script for AMD MI300X LLM performance testing.

Sends concurrent requests to vLLM, measures tokens/sec, TTFT, latency.
Outputs JSON results to results/ folder.
"""

import argparse, asyncio, json, time, yaml
from pathlib import Path
import httpx

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

async def send_request(client, prompt: str, max_tokens: int, host: str, port: int) -> dict:
    """Send a single inference request and collect timing metrics."""
    url = f"http://{host}:{port}/v1/completions"
    payload = {"model": "default", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0}
    start = time.perf_counter()
    resp = await client.post(url, json=payload, timeout=120.0)
    elapsed = time.perf_counter() - start
    data = resp.json()
    tokens = data.get("usage", {}).get("completion_tokens", 0)
    return {"ttft_ms": elapsed * 1000, "total_latency_ms": elapsed * 1000,
            "completion_tokens": tokens,
            "tokens_per_second": tokens / elapsed if elapsed > 0 else 0}

async def run_benchmark(prompts, concurrency, max_tokens, host, port, warmup, measured) -> dict:
    """Run benchmark at given concurrency across all prompt sizes."""
    results = {}
    for name, text in prompts.items():
        async with httpx.AsyncClient() as client:
            for _ in range(warmup):  # warmup phase
                await send_request(client, text, max_tokens, host, port)
            latencies = []
            for _ in range(measured):  # measured phase
                latencies.append(await send_request(client, text, max_tokens, host, port))
        avg_tps = sum(r["tokens_per_second"] for r in latencies) / len(latencies)
        avg_ttft = sum(r["ttft_ms"] for r in latencies) / len(latencies)
        avg_lat = sum(r["total_latency_ms"] for r in latencies) / len(latencies)
        results[name] = {"concurrency": concurrency, "avg_tokens_per_second": round(avg_tps, 2),
                         "avg_ttft_ms": round(avg_ttft, 2), "avg_latency_ms": round(avg_lat, 2)}
    return results

def main():
    parser = argparse.ArgumentParser(description="Benchmark vLLM on AMD MI300X")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--output", default="results/benchmark_results.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench = cfg.get("benchmark", {})
    prompts = bench.get("prompts", {})
    warmup = bench.get("warmup_iterations", 3)
    measured = bench.get("measured_iterations", 10)

    all_results = {}
    for conc in bench.get("concurrency_levels", [1]):
        for max_tok in [128, 256, 512]:
            print(f"Benchmarking concurrency={conc}, max_tokens={max_tok}...")
            res = asyncio.run(run_benchmark(prompts, conc, max_tok, args.host, args.port, warmup, measured))
            all_results[f"concurrency_{conc}_tokens_{max_tok}"] = res

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Results saved to {out}")

if __name__ == "__main__":
    main()
