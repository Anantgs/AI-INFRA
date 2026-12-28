"""Train and reload the same tiny linear model on a selected device."""
import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description="Train a tiny CPU or GPU model")
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--epochs", type=int, default=500)
args = parser.parse_args()
if args.epochs < 1:
    parser.error("--epochs must be positive")
if args.device == "cuda" and not torch.cuda.is_available():
    parser.error("CUDA is not available to PyTorch; check the GPU driver and PyTorch installation")

torch.manual_seed(42)
torch.set_num_threads(1)
device = torch.device(args.device)
with (ROOT / "data.csv").open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))
inputs = torch.tensor([[float(row["input"]) / 10] for row in rows], device=device)
targets = torch.tensor([[float(row["target"]) / 10] for row in rows], device=device)
model = nn.Linear(1, 1).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loss_fn = nn.MSELoss()

if device.type == "cuda":
    torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(args.epochs):
    optimizer.zero_grad()
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()
if device.type == "cuda":
    torch.cuda.synchronize()
elapsed = time.perf_counter() - start

path = ROOT / f"model-{args.device}.pt"
torch.save(model.state_dict(), path)
restored = nn.Linear(1, 1).to(device)
restored.load_state_dict(torch.load(path, map_location=device, weights_only=True))
restored.eval()
with torch.no_grad():
    prediction = restored(torch.tensor([[1.1]], device=device)).item() * 10
    final_loss = loss_fn(restored(inputs), targets).item()

print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
print(f"Dataset: {len(rows)} examples; epochs: {args.epochs}")
print(f"Training time: {elapsed:.4f} seconds (training loop only)")
print(f"Final scaled training loss: {final_loss:.8f}")
print(f"Saved and reloaded: {path.name}")
print(f"Prediction for input 11: {prediction:.2f} (pattern suggests 23)")
