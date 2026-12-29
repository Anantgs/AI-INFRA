# 🚚 Where Does the GPU's Data Come From?

> **Stage 3 experiment:** Follow the same training data from CPU memory, GPU memory, and a file-backed array—and see how those paths affect the time we measure.

This guide explains the data-source experiment in the [workload performance lab](../README.md). The executable script is [`data_pipeline_benchmark.py`](../data_pipeline_benchmark.py).

## 🎯 Why this experiment?

Our earlier batch-size benchmark placed the dataset in GPU memory **before** timing. That let us explore batch size, but it did not include the work of getting batches to the GPU.

This experiment asks: **Does the path data takes to the GPU noticeably change training time for our small workload?** We use the same generated data, model architecture, batch size, and number of measured steps for each path.

This can help us decide where to investigate a slow training pipeline. The timing alone cannot prove that the GPU was waiting for data or identify a single bottleneck.

## 🍳 The kitchen analogy

Imagine preparing a meal:

| Computer concept | Kitchen analogy | What it holds |
|---|---|---|
| 🟨 File on storage | Ingredients in a cupboard | Data saved as a file |
| 🟦 CPU memory (RAM) | Ingredients on the counter | Data available to CPU programs |
| 🟪 GPU memory (VRAM) | A work surface beside the cook | Data and model values used by the GPU |

```mermaid
flowchart LR
    F["🟨 File-backed data<br/>Cupboard"] --> C["🟦 CPU memory<br/>Kitchen counter"]
    C --> G["🟪 GPU memory<br/>Work surface"]
    G --> T["🟩 Train the model"]
    classDef file fill:#fef3c7,stroke:#d97706,color:#451a03;
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef gpu fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef train fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class F file;
    class C cpu;
    class G gpu;
    class T train;
```

The GPU needs a batch in VRAM to train on it. The three modes start at different places in the diagram: **GPU memory**, **CPU memory**, or the **file-backed array**.

## 🧪 Where is the data created?

The script generates **32,768 synthetic examples**. Each example has 256 features and one target value. These snippets are from the experiment; names such as `DATASET_SIZE` and `device` are defined in the script.

### 🟦 1. CPU memory

```python
cpu_data = torch.randn(DATASET_SIZE, FEATURES + 1)
cpu_data[:, FEATURES] = 2 * cpu_data[:, 0] + 1
```

By default, `torch.randn` creates this tensor in **CPU memory**. The second line sets the target column. Think: *prepare the ingredients on the kitchen counter*.

### 🟪 2. GPU memory

```python
gpu_data = cpu_data.to(device)  # device is cuda:0
```

This creates a GPU copy in **VRAM**. Think: *move the ingredients onto the GPU's work surface*.

In `gpu_resident` mode, this copy is made **before timing**; the measured loop selects batches from `gpu_data`. In `cpu_transfer` mode, each measured step selects a CPU batch and copies it to the GPU:

```python
batch = cpu_data[offset:offset + BATCH_SIZE].to(device)
```

### 🟨 3. A file-backed array

The same data is also saved to a temporary file and opened as a file-backed NumPy array:

```python
np.save(dataset_path, cpu_data.numpy(), allow_pickle=False)
file_data = np.load(dataset_path, mmap_mode="r", allow_pickle=False)
```

In the measured `file_backed` loop, a batch is copied from that array to ordinary CPU memory and then transferred to the GPU:

```python
batch = torch.from_numpy(
    np.array(file_data[offset:offset + BATCH_SIZE], copy=True)
).to(device)
```

Think: *bring ingredients from the cupboard to the counter, then to the GPU's work surface*. The file is created in WSL's temporary directory before timing and is removed when the experiment finishes normally.

> 🟨 **File-backed does not always mean a physical disk read.** The operating system can serve recently accessed file data from its memory cache. This is an input-path comparison, not a cold-disk or storage-device benchmark.

## 🔁 The three measured paths

| Mode | During the timed training loop |
|---|---|
| `gpu_resident` | Select each batch already in GPU memory. |
| `cpu_transfer` | Select a batch from CPU memory and copy it to the GPU. |
| `file_backed` | Copy a batch from the file-backed array to CPU memory, then to the GPU. |

Each run processes **262,144 example presentations**, in batches of **1,024**, and each mode is repeated three times. The 32,768 examples are reused, so presentations are not all unique records. Each repeat starts a model with the same seed and performs five untimed warm-up steps.

## 📊 Our first results

These are medians from three runs per mode on the RTX 5060 Ti:

| Input path | Training-loop time | Average step time | Throughput |
|---|---:|---:|---:|
| 🟪 Already in GPU memory | 0.254 s | 0.993 ms | 1,031,629 examples/s |
| 🟦 Copied from CPU memory | 0.261 s | 1.018 ms | 1,005,422 examples/s |
| 🟨 File-backed | 0.257 s | 1.003 ms | 1,020,731 examples/s |

The times were close, and the file-backed repetitions varied. This run doesn't establish a reliable ranking or reveal a clear data-delivery bottleneck. All nine repetitions had the same final training loss, about `3.3199`, for these controlled inputs and settings. See the [saved report](../results/data-pipeline-20261229T004355-454245Z.json) for the individual runs.

## 🔬 What is included in the timer?

- Training is timed in all three modes, together with batch selection and any per-step CPU copies or GPU transfers for that mode.
- Dataset creation, the initial GPU copy, writing the temporary file, opening its mapping, model initialization, and warm-up happen **before** timing.
- The GPU is synchronized before and after the timed loop.
- The modes run in a fixed order. Python overhead, memory copying, operating-system caching, GPU clocks, and other activity can affect results.

## ▶️ Run it yourself

In WSL:

```bash
cd /mnt/d/AI-PRACTICLES/02-workload-performance-lab
../01-cpu-gpu-lab/.venv/bin/python data_pipeline_benchmark.py
```

For a shorter test:

```bash
../01-cpu-gpu-lab/.venv/bin/python data_pipeline_benchmark.py --examples 32768 --repeats 1
```

The script saves a new timestamped report in [`results/`](../results/) and does not overwrite previous reports. To watch the GPU in a second terminal, run `/usr/lib/wsl/lib/nvidia-smi -l 1`; press `Ctrl+C` to stop monitoring.
