"""GPU profiling script for AMD MI300X using rocm-smi.

Periodically samples GPU metrics (utilization, memory, power, temperature)
via rocm-smi subprocess calls and logs results to CSV.
"""

import argparse, csv, subprocess, time, yaml
from pathlib import Path

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)

def query_rocm_smi() -> list[dict]:
    """Run rocm-smi and parse GPU metrics into per-device dicts."""
    try:
        output = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--showpower",
             "--showtemp", "--showuse", "--csv"], text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    lines = output.strip().splitlines()
    if len(lines) < 2:
        return []
    headers = lines[0].split(",")
    return [dict(zip(headers, line.split(","))) for line in lines[1:]]

def extract_metrics(device: dict) -> dict:
    """Extract normalized metric values from a rocm-smi device dict."""
    return {"gpu_id": device.get("gpu", "N/A"),
            "gpu_utilization_pct": device.get("Gfx Use (%)", "N/A"),
            "gpu_memory_used_mb": device.get("VRAM Used (B)", "N/A"),
            "gpu_power_watts": device.get("Average Graphics Package Power (W)", "N/A"),
            "gpu_temperature_c": device.get("Gfx Temp (C)", "N/A")}

def main():
    parser = argparse.ArgumentParser(description="Profile AMD MI300X GPU metrics")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--output", default="results/gpu_profile.csv")
    parser.add_argument("--duration", default=60, type=int, help="Duration in seconds")
    args = parser.parse_args()

    cfg = load_config(args.config)
    interval_s = cfg.get("profiling", {}).get("sample_interval_ms", 100) / 1000.0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["timestamp", "gpu_id", "gpu_utilization_pct",
              "gpu_memory_used_mb", "gpu_power_watts", "gpu_temperature_c"]

    with open(out_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fields)
        writer.writeheader()
        elapsed = 0.0
        print(f"Profiling GPUs for {args.duration}s...")
        while elapsed < args.duration:
            devices = query_rocm_smi()
            ts = time.strftime("%Y-%m-%dT%H:%M:%S")
            for dev in devices:
                row = extract_metrics(dev)
                row["timestamp"] = ts
                writer.writerow(row)
            time.sleep(interval_s)
            elapsed += interval_s

    print(f"GPU profile saved to {out_path}")

if __name__ == "__main__":
    main()
