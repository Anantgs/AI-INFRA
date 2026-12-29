# 📊 Workload Performance Lab

> **Stage 3:** Explore how batch size changes training time, throughput, and GPU memory on your RTX 5060 Ti.

This lab follows `cpu-gpu-lab`, which covered data, a small model, CUDA, GPU utilization, and VRAM. This experiment runs locally with synthetic data; it does not need cloud services, containers, or Kubernetes.

## 🧭 Our first question

**What changes when the GPU processes more examples in each training step?**

## 💡 What is happening here?

Imagine you have **1,048,576 items** to process. You could send them to the GPU **256 at a time**, or **8,192 at a time**. Both measured runs process the same number of items, but larger batches need fewer trips.

In this experiment:

1. We create a synthetic dataset of **65,536 examples** and keep it in GPU memory.
2. We train the same type of model using one batch size at a time.
3. Each measured run processes **1,048,576 example presentations**. The dataset is reused 16 times; those presentations are not all unique examples.
4. We repeat each batch size **three times**. The summary shows the median timing and throughput, plus the highest measured peak memory.

The five warm-up steps for each run happen before the measured presentations and update the model too.

### 📊 Our first results

These are the measurements from our first run on the **NVIDIA RTX 5060 Ti**:

| Batch size | Steps needed | Median throughput | Peak tensor memory |
|---:|---:|---:|---:|
| 256 | 4,096 | 307,341 examples/s | 82.5 MiB |
| 1,024 | 1,024 | 1,324,106 examples/s | 85.0 MiB |
| 4,096 | 256 | 5,311,188 examples/s | 94.0 MiB |
| 8,192 | 128 | 12,189,754 examples/s | 106.1 MiB |

> 🟩 **What we observed:** Larger batches gave this GPU more examples to process together and required fewer steps. For this synthetic model, throughput increased and peak tensor memory also rose. Your next run may produce different numbers.

> 🟨 **What the result does not tell us:** Fewer steps also mean fewer model updates, so this compares hardware performance rather than which batch size learns best. The data was already in VRAM; the timing excludes disk reads and CPU-to-GPU transfers.

### 🔢 Read one row together

For a batch size of **256**, each step processes 256 examples. To reach 1,048,576 presentations, the benchmark performs `1,048,576 ÷ 256 = 4,096` measured steps. Its median throughput was **307,341 presentations per second** across three runs, and the highest observed peak tensor allocation was **82.5 MiB**.

## 🗺️ The experiment at a glance

```mermaid
flowchart LR
    A["Same synthetic dataset<br/>65,536 examples"] --> B["Batch size<br/>256 · 1,024 · 4,096 · 8,192"]
    B --> C["Train the same model<br/>same measured examples per run"]
    C --> D["Measure time<br/>and GPU memory"]
    D --> E["Compare results<br/>and save JSON"]
```

Each run processes **1,048,576 example presentations** by default. This equals 16 passes through the 65,536-example dataset. Larger batches therefore use fewer optimizer steps to process the same number of examples. Each size is run three times; the summary shows median timings and the highest observed peak memory.

| Batch size | Measured steps | Example presentations |
|---:|---:|---:|
| 256 | 4,096 | 1,048,576 |
| 1,024 | 1,024 | 1,048,576 |
| 4,096 | 256 | 1,048,576 |
| 8,192 | 128 | 1,048,576 |

**Example:** A batch of 256 repeated for 4,096 measured steps processes `256 × 4,096 = 1,048,576` examples. These are *presentations*, not unique examples: the dataset is reused. Larger batches change the number of parameter updates, so this experiment compares performance rather than model accuracy or identical training outcomes.

## ▶️ Run the experiment

From WSL, use the Python environment already installed for Stage 2:

```bash
cd /mnt/d/AI-PRACTICLES/workload-performance-lab
../cpu-gpu-lab/.venv/bin/python benchmark.py
```

The program prints progress and a comparison table, then saves individual runs and environment details to a uniquely named JSON file in `results/`. Existing result files are not overwritten. To repeat a lighter exercise, use:

```bash
../cpu-gpu-lab/.venv/bin/python benchmark.py --examples 262144 --repeats 3
```

The `--examples` value must be divisible by 8,192. If CUDA is not available, check:

```bash
/usr/lib/wsl/lib/nvidia-smi
../cpu-gpu-lab/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

To watch the GPU in a second terminal while the experiment runs:

```bash
/usr/lib/wsl/lib/nvidia-smi -l 1
```

Press `Ctrl+C` to stop monitoring. One-second samples can miss short runs.

## 📖 Colourful glossary: the terms in this experiment

> 🟦 **Data and training** · 🟨 **Timing and speed** · 🟪 **GPU and memory**

### 🟦 Dataset and synthetic data

> A **dataset** is a collection of examples. **Synthetic data** is created for an experiment instead of collected from the real world.

**In our lab:** The script creates **65,536 synthetic examples**, each with 256 input features. The data and targets are created on the GPU before timing begins.

### 🟦 Example, feature, and target

> An **example** is one input together with its expected output, or **target**. A **feature** is an input value describing that example.

**In our lab:** Each example has **256 input features**. Its target is calculated from its first feature as `2 × first feature + 1`.

### 🟦 Model and parameters

> A **model** is a function that learns a relationship from data. Its adjustable values are called **parameters**, including weights and biases.

**In our lab:** Each repeat starts a newly initialized model with the same architecture and seed. Training adjusts its parameters to reduce loss.

### 🟦 Batch and batch size

> A **batch** is a group of examples processed together in a training step. **Batch size** is the number of examples in that group.

**Example:** With a batch size of **256**, one measured step processes 256 examples. A batch of **8,192** processes 32 times as many in one step.

### 🟦 Training step and optimizer

> A **training step** processes a batch, calculates prediction error, and uses an **optimizer** to update the model's parameters.

**In our lab:** Each measured step makes one update using stochastic gradient descent (**SGD**). The 256-example batch needs **4,096 steps** to process the default 1,048,576 presentations.

### 🟦 Epoch and example presentation

> An **epoch** is one complete pass through a dataset. An **example presentation** counts one time an example is processed, including repeated visits to the same example.

**Example:** `65,536 × 16 = 1,048,576` measured presentations: the same dataset is traversed **16 times**, not replaced with more than a million unique examples. Five warm-up steps happen separately before measurement.

### 🟦 Loss

> **Loss** measures the error between a model's predictions and its targets. Training attempts to reduce it.

**In our lab:** The script uses mean squared error. Batch sizes have different numbers of parameter updates, so this speed experiment does not establish which batch size learns best.

### 🟨 Warm-up

> **Warm-up** runs a few steps before measurement so one-time setup is less likely to distort the timing.

**In our lab:** Each repeat uses **five untimed training steps**. They update the model and use the current batch size.

### 🟨 Repetition and median

> A **repetition** is another run of the same configuration. The **median** is the middle value after sorting measurements.

**Example:** The first 256-batch run reported about **309,909**, **307,341**, and **293,279** presentations/s. Sorted, the middle value is **307,341 presentations/s**.

### 🟨 Latency and average step time

> **Latency** is the time taken by an operation. This lab reports **average step time**: elapsed training-loop time divided by measured steps.

**Example:** The median 256-batch run took about **3.412 seconds** for **4,096 steps**: `3.412 ÷ 4,096 × 1,000 ≈ 0.833 ms/step`. This is a loop average, not an individual-batch latency distribution or inference latency.

### 🟨 Throughput

> **Throughput** is the amount of work completed per unit of time.

**Example:** The median 256-batch run processed `1,048,576 ÷ 3.412 ≈ 307,341` example presentations per second. The inputs are reused, and startup, warm-up, and data creation are excluded.

### 🟨 GPU synchronization

> GPU operations can run asynchronously. **Synchronization** waits for queued GPU work to finish so the timer captures the measured work.

**In our lab:** The script synchronizes before starting and after ending each timed training loop.

### 🟨 Bottleneck

> A **bottleneck** is the part of a workload that most limits its speed.

**Example:** Depending on the workload, computation, memory transfers, or data loading could limit speed. Since this experiment keeps data on the GPU, it does not measure disk-loading or CPU-to-GPU transfer bottlenecks. Utilization alone cannot identify the bottleneck.

### 🟪 GPU, CUDA, and VRAM

> A **GPU** performs many calculations in parallel. **CUDA** is NVIDIA's platform for supported GPU computing. **VRAM** is memory on the GPU.

**In our lab:** PyTorch uses CUDA on your RTX 5060 Ti. The dataset, model, and working tensors occupy VRAM during the experiment.

### 🟪 Allocated, reserved, and device-wide memory

> **Allocated** memory holds live PyTorch tensors. **Reserved** memory is managed by PyTorch's allocator and includes allocated memory and cached blocks. Device-wide usage includes other GPU activity and runtime overhead.

**Example:** For batch size **256**, the run reported about **82.5 MiB peak allocated** and **88 MiB peak reserved**. Reserved includes allocated memory, so don't add them together. `nvidia-smi` reports device-wide usage and may be higher.

### 🟪 GPU utilization

> **GPU utilization** is the percentage of a sampling period during which one or more GPU kernels ran.

**Example:** A one-second `nvidia-smi` sample may miss a short run. A high percentage does not prove that every GPU resource is fully used or that the workload is optimized.

## 📏 Measurement quick reference

### 🟦 Batch size

> The number of examples processed together in one training step.

**Example:** A batch size of 256 means each step uses 256 examples and then updates the model's parameters once.

### 🟨 Average step time

> The elapsed training-loop time divided by the number of measured steps, in milliseconds.

**Example:** If 100 steps take 2 seconds, average step time is `2 ÷ 100 = 0.02 s = 20 ms`. This is an average training-step time, not a distribution of individual batch latencies or inference latency.

### 🟩 Throughput

> The number of example presentations processed per second.

**Example:** If a run processes 1,000 examples in 2 seconds, throughput is `1,000 ÷ 2 = 500 examples/s`. The displayed summary is the median of the per-run throughputs, not a count of unique records.

### 🟪 GPU memory

> PyTorch reports peak tensor allocation and peak reserved memory for its process. `nvidia-smi` shows device-wide memory and may include other applications and runtime overhead.

**Example:** A larger batch may need more memory for inputs and intermediate values. Allocated and reserved values are related, not independent totals to add together.

## 🔬 How the comparison works

- The same 65,536 synthetic examples and the same model architecture are used for each batch size. Data stays on the GPU, so this does **not** measure disk reads or CPU-to-GPU data transfer.
- Every repeat starts a newly initialized model with the same seed. Five untimed training steps warm up the GPU before timing; their batch sizes differ, so they process different numbers of examples and update the model before the measured loop.
- The timer covers the measured loop and synchronizes the GPU before and after it. Dataset generation, initial transfer/allocation, warm-up, and Python startup are excluded. Memory peaks are reset after warm-up and include live dataset and model tensors.
- Batch sizes run in a fixed order. GPU clocks, temperature, other workloads, and allocator caching can affect results; reserved memory may remain cached across runs. The recorded peak allocation and reserved memory are process measurements, not total device VRAM.
- A large batch can improve throughput while increasing average step time or memory. Higher utilization alone does not identify a bottleneck. This small synthetic model does not predict performance for every real workload.

## 📁 Files

- `benchmark.py` — runs the experiment and prints a summary.
- `results/` — timestamped JSON reports, one per invocation.
- `README.md` — instructions, explanations, and examples.
