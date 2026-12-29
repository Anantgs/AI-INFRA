"""Compare GPU-resident, CPU-transfer, and file-backed batch inputs."""
import argparse
import json
import platform
import statistics
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATASET_SIZE = 32768
FEATURES = 256
BATCH_SIZE = 1024
WARMUP_STEPS = 5
MODES = ("gpu_resident", "cpu_transfer", "file_backed")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Compare three ways of supplying batches to the GPU")
    parser.add_argument("--examples", type=positive, default=262144,
                        help="measured example presentations per run; must be divisible by 1024")
    parser.add_argument("--repeats", type=positive, default=3)
    args = parser.parse_args()
    if args.examples % BATCH_SIZE:
        parser.error(f"--examples must be divisible by {BATCH_SIZE}")
    if not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Check the Stage 1 lab environment and GPU driver.")

    device = torch.device("cuda:0")
    torch.manual_seed(42)
    # One shared set of features and targets, identical across all three modes.
    cpu_data = torch.randn(DATASET_SIZE, FEATURES + 1)
    cpu_data[:, FEATURES] = 2 * cpu_data[:, 0] + 1
    gpu_data = cpu_data.to(device)
    steps = args.examples // BATCH_SIZE
    results = []
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Dataset: {DATASET_SIZE:,} synthetic examples; batch: {BATCH_SIZE:,}", flush=True)
    print(f"Measured presentations per run: {args.examples:,}; repeats: {args.repeats}", flush=True)

    # The file lives in WSL's temporary directory and is cleaned up after the run.
    # The OS may cache its contents; this is not a cold-storage benchmark.
    with tempfile.TemporaryDirectory(prefix="gpu-data-lab-") as temp_dir:
        dataset_path = Path(temp_dir) / "synthetic.npy"
        np.save(dataset_path, cpu_data.numpy(), allow_pickle=False)
        file_data = np.load(dataset_path, mmap_mode="r", allow_pickle=False)
        try:
            for mode in MODES:
                runs = []
                for repeat in range(args.repeats):
                    torch.manual_seed(7)
                    model = nn.Sequential(nn.Linear(FEATURES, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
                    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
                    loss_fn = nn.MSELoss()

                    def step(offset):
                        if mode == "gpu_resident":
                            batch = gpu_data[offset:offset + BATCH_SIZE]
                        elif mode == "cpu_transfer":
                            batch = cpu_data[offset:offset + BATCH_SIZE].to(device)
                        else:
                            # Copy from the file-backed mapping into ordinary CPU memory, then transfer.
                            batch = torch.from_numpy(np.array(file_data[offset:offset + BATCH_SIZE], copy=True)).to(device)
                        optimizer.zero_grad(set_to_none=True)
                        prediction = model(batch[:, :FEATURES])
                        loss = loss_fn(prediction, batch[:, FEATURES:FEATURES + 1])
                        loss.backward()
                        optimizer.step()
                        return loss

                    for index in range(WARMUP_STEPS):
                        step((index * BATCH_SIZE) % DATASET_SIZE)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for index in range(steps):
                        loss = step((index * BATCH_SIZE) % DATASET_SIZE)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    runs.append({"seconds": elapsed, "mean_step_ms": elapsed * 1000 / steps,
                                 "examples_per_second": args.examples / elapsed, "final_loss": loss.item()})
                    print(f"  {mode:>12} repeat={repeat + 1}: {elapsed:.3f}s, "
                          f"{runs[-1]['examples_per_second']:,.0f} examples/s", flush=True)
                    del model, optimizer, loss
                results.append({"mode": mode, "runs": runs,
                                "median_seconds": statistics.median(run["seconds"] for run in runs),
                                "median_step_ms": statistics.median(run["mean_step_ms"] for run in runs),
                                "median_examples_per_second": statistics.median(run["examples_per_second"] for run in runs)})
        finally:
            del file_data

    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "gpu": torch.cuda.get_device_name(device),
              "pytorch": torch.__version__, "cuda_runtime": torch.version.cuda, "python": platform.python_version(),
              "numpy": np.__version__, "dataset_size": DATASET_SIZE, "features": FEATURES,
              "batch_size": BATCH_SIZE, "examples_per_run": args.examples, "steps_per_run": steps,
              "repeats": args.repeats, "warmup_steps": WARMUP_STEPS,
              "notes": ["file-backed data can be served by the OS page cache", "temporary file created in WSL temp directory",
                        "dataset creation, file writing and opening, and warm-up excluded from timing"],
              "results": results}
    print("\nInput path       Median seconds   Median ms/step   Median examples/s")
    for row in results:
        print(f"{row['mode']:>12} {row['median_seconds']:>16.3f} {row['median_step_ms']:>16.3f} "
              f"{row['median_examples_per_second']:>19,.0f}")
    directory = ROOT / "results"
    directory.mkdir(exist_ok=True)
    name = "data-pipeline-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ") + ".json"
    with (directory / name).open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"\nSaved results: {directory / name}")


if __name__ == "__main__":
    main()
