"""Compare GPU work and memory with different synthetic batch sizes."""
import argparse
import time

import torch
from torch import nn


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description="Observe the effect of a larger GPU batch")
    parser.add_argument("--batch-size", type=positive, default=512)
    parser.add_argument("--steps", type=positive, default=300)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is not available to PyTorch")

    torch.manual_seed(42)
    device = torch.device("cuda")
    # A fixed synthetic batch is reused so that the experiment measures training,
    # not file loading or generating new data on every step.
    inputs = torch.randn(args.batch_size, 512, device=device)
    targets = inputs[:, :1] * 2.0 + 1.0
    model = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 1)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        return loss

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
    print(f"Batch: {args.batch_size} examples; features: 512; measured steps: {args.steps}", flush=True)
    print("Training... watch nvidia-smi in another terminal.", flush=True)
    start = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"Training time: {elapsed:.3f} seconds")
    print(f"Examples processed: {args.batch_size * args.steps}")
    print(f"Final loss on reused synthetic batch: {loss.item():.6f}")
    print(f"Peak PyTorch tensor memory: {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
    print(f"Peak PyTorch reserved memory: {torch.cuda.max_memory_reserved() / 1024**2:.1f} MiB")


if __name__ == "__main__":
    main()
