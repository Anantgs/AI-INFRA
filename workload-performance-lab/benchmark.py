"""Compare GPU training batch sizes with a fixed number of examples."""
import argparse
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
BATCHES = (256, 1024, 4096, 8192)
DATASET_SIZE = 65536
FEATURES = 256
WARMUP_STEPS = 5


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Compare GPU training batch sizes")
    parser.add_argument("--examples", type=positive, default=1048576,
                        help="measured example presentations per batch size and repeat")
    parser.add_argument("--repeats", type=positive, default=3)
    args = parser.parse_args()
    if args.examples % max(BATCHES):
        parser.error(f"--examples must be divisible by {max(BATCHES)}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the lab environment and GPU driver.")

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    # The same fixed dataset stays on the GPU for all runs; loading is not timed.
    inputs = torch.randn(DATASET_SIZE, FEATURES, device=device)
    targets = 2 * inputs[:, :1] + 1
    results = []
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Dataset: {DATASET_SIZE:,} synthetic examples, reused as needed", flush=True)
    print(f"Measured examples per run: {args.examples:,}; repeats: {args.repeats}", flush=True)

    for batch_size in BATCHES:
        runs = []
        steps = args.examples // batch_size
        for repeat in range(args.repeats):
            torch.manual_seed(7)
            model = nn.Sequential(nn.Linear(FEATURES, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
            loss_fn = nn.MSELoss()

            def step(offset):
                optimizer.zero_grad(set_to_none=True)
                batch = inputs[offset:offset + batch_size]
                expected = targets[offset:offset + batch_size]
                loss = loss_fn(model(batch), expected)
                loss.backward()
                optimizer.step()
                return loss

            for index in range(WARMUP_STEPS):
                step((index * batch_size) % DATASET_SIZE)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for index in range(steps):
                loss = step((index * batch_size) % DATASET_SIZE)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            runs.append({"seconds": elapsed, "mean_step_ms": elapsed / steps * 1000,
                         "examples_per_second": args.examples / elapsed,
                         "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                         "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 1024**2,
                         "final_loss": loss.item()})
            print(f"  batch={batch_size:>5} repeat={repeat + 1}: {elapsed:.3f}s, "
                  f"{runs[-1]['examples_per_second']:,.0f} examples/s", flush=True)
            del model, optimizer, loss
        results.append({"batch_size": batch_size, "steps_per_run": steps, "runs": runs,
                        "median_seconds": statistics.median(run["seconds"] for run in runs),
                        "median_step_ms": statistics.median(run["mean_step_ms"] for run in runs),
                        "median_examples_per_second": statistics.median(run["examples_per_second"] for run in runs),
                        "peak_allocated_mib": max(run["peak_allocated_mib"] for run in runs),
                        "peak_reserved_mib": max(run["peak_reserved_mib"] for run in runs)})

    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "gpu": torch.cuda.get_device_name(device),
              "pytorch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "python": platform.python_version(), "dataset_size": DATASET_SIZE, "features": FEATURES,
              "examples_per_run": args.examples, "repeats": args.repeats, "warmup_steps": WARMUP_STEPS,
              "batch_sizes": list(BATCHES), "results": results}
    print("\nBatch   Steps   Median ms/step   Median examples/s   Peak allocated MiB")
    for row in results:
        print(f"{row['batch_size']:>5} {row['steps_per_run']:>7} {row['median_step_ms']:>16.3f} "
              f"{row['median_examples_per_second']:>19,.0f} {row['peak_allocated_mib']:>20.1f}")
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    name = "benchmark-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ") + ".json"
    with (directory / name).open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"\nSaved results: {directory / name}")


if __name__ == "__main__":
    main()
