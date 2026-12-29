# 📊 Workload Performance Lab

> **Stage 3:** Explore how batch size changes training time, throughput, and GPU memory on your RTX 5060 Ti.

This lab follows `01-cpu-gpu-lab`, which covered data, a small model, CUDA, GPU utilization, and VRAM. This experiment runs locally with synthetic data; it does not need cloud services, containers, or Kubernetes.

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
cd /mnt/d/AI-PRACTICLES/02-workload-performance-lab
../01-cpu-gpu-lab/.venv/bin/python benchmark.py
```

The program prints progress and a comparison table, then saves individual runs and environment details to a uniquely named JSON file in `results/`. Existing result files are not overwritten. To repeat a lighter exercise, use:

```bash
../01-cpu-gpu-lab/.venv/bin/python benchmark.py --examples 262144 --repeats 3
```

The `--examples` value must be divisible by 8,192. If CUDA is not available, check:

```bash
/usr/lib/wsl/lib/nvidia-smi
../01-cpu-gpu-lab/.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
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

## 🚚 Experiment 2: where does the data come from?

### 🎯 Why are we doing this?

The first experiment put all the data in GPU memory **before** starting the timer. That helped us study batch size, but it didn't include the journey data might take in a real training job.

This experiment asks: **Does getting data to the GPU noticeably affect how long training takes?** We keep the model, input values, batch size, number of examples, and training steps the same, then change the path each batch follows. The result can suggest where to investigate when training is slow; it doesn't prove on its own that the GPU was waiting.

### 🍳 A kitchen analogy

Imagine preparing a meal:

| Computer concept | Kitchen analogy | What it holds |
|---|---|---|
| 🟨 File on storage | Ingredients in a cupboard | Data saved as a file |
| 🟦 CPU memory (RAM) | Ingredients on the kitchen counter | Data available to CPU programs |
| 🟪 GPU memory (VRAM) | A small work surface next to the cook | Data and model values the GPU is working on |

Before the GPU trains on a batch, that batch must be available in VRAM. If it starts in a file or in CPU memory, it goes through additional steps:

```mermaid
flowchart LR
    F["🟨 File-backed data<br/>Cupboard"] --> C["🟦 CPU memory<br/>Kitchen counter"]
    C --> G["🟪 GPU memory<br/>Work surface"]
    G --> T["🟩 Training<br/>Process the batch"]
    classDef file fill:#fef3c7,stroke:#d97706,color:#451a03;
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef gpu fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef train fill:#dcfce7,stroke:#16a34a,color:#052e16;
    class F file;
    class C cpu;
    class G gpu;
    class T train;
```

> 💡 **Important:** The diagram shows possible paths. The GPU-resident case starts at the GPU-memory box; the CPU-transfer case starts at CPU memory; and the file-backed case starts with the file-backed array.

### 🧪 How does the script put data in each place?

All three modes use the **same synthetic values**. The snippets below come from `data_pipeline_benchmark.py`; the script defines the names and constants around them.

#### 🟦 1. Create data in CPU memory

```python
cpu_data = torch.randn(DATASET_SIZE, FEATURES + 1)
cpu_data[:, FEATURES] = 2 * cpu_data[:, 0] + 1
```

By default, this creates the tensor in **CPU memory**. Here, `DATASET_SIZE` is `32,768` and `FEATURES` is `256`; the extra column stores the target. Think: **put the ingredients on the counter**.

#### 🟪 2. Copy data to GPU memory

```python
gpu_data = cpu_data.to(device)  # device is cuda:0
```

This creates a copy in **GPU memory (VRAM)**. Think: **move the ingredients onto the GPU's work surface**. For `gpu_resident`, this copy happens before timing, and the measured loop selects batches from `gpu_data`.

For `cpu_transfer`, the measured loop selects a CPU batch and transfers it to the GPU on each step:

```python
batch = cpu_data[offset:offset + BATCH_SIZE].to(device)
```

#### 🟨 3. Save data to a file and read batches

```python
np.save(dataset_path, cpu_data.numpy(), allow_pickle=False)
file_data = np.load(dataset_path, mmap_mode="r", allow_pickle=False)
```

The script saves the same data to a temporary file, then opens a **file-backed array**. In the measured `file_backed` loop, it copies a batch into ordinary CPU memory and transfers it to the GPU:

```python
batch = torch.from_numpy(
    np.array(file_data[offset:offset + BATCH_SIZE], copy=True)
).to(device)
```

Think: **get a batch from the cupboard, put it on the counter, then move it to the GPU's work surface**. The operating system may keep file data in RAM, so a file-backed access does not guarantee a physical disk read. The temporary file is created before timing and removed when the experiment finishes normally.

### 🔁 Compare the three paths

| Mode | What happens during the timed loop? |
|---|---|
| `gpu_resident` | Select a batch already in GPU memory. |
| `cpu_transfer` | Select a batch in CPU memory and copy it to the GPU. |
| `file_backed` | Copy a batch from a file-backed array into CPU memory, then copy it to the GPU. |

Run the experiment in WSL:

```bash
cd /mnt/d/AI-PRACTICLES/02-workload-performance-lab
../01-cpu-gpu-lab/.venv/bin/python data_pipeline_benchmark.py
```

Each mode processes **262,144 example presentations** in batches of **1,024**, repeated three times. The same **32,768 synthetic examples** are reused; the five warm-up steps happen separately. Every repeat starts a model with the same seed. The program prints the elapsed time, average step time, and presentations per second, then saves the individual runs to a new `results/data-pipeline-*.json` file.

> 🟨 **What the numbers include:** The timed loop includes training and, where applicable, selecting/copying batches from CPU or file-backed memory to the GPU. Dataset creation, writing the temporary data file, opening its mapping, model initialization, and warm-up are excluded. The GPU is synchronized before and after timing.

> 🟪 **File-backed does not necessarily mean a physical disk read:** The dataset is stored in a temporary file in WSL's temporary directory. The operating system may serve some or all of it from its page cache, especially because examples are reused. This is a comparison of input paths, **not a cold-disk or storage-device benchmark**. The temporary file is removed when the run finishes normally.

The modes run in a fixed order, and differences include Python, allocation, memory copying, and transfer overhead—not just one isolated cost. Other activity, GPU clocks, and OS caching can affect the result. A longer end-to-end time suggests where to investigate; it doesn't by itself prove the GPU was idle or identify the only bottleneck. For a shorter test, add `--examples 32768 --repeats 1`.

### 📊 First data-pipeline results

On the RTX 5060 Ti, the first run gave these medians across three repetitions per mode:

| Input path | Median loop time | Median step time | Median throughput |
|---|---:|---:|---:|
| GPU-resident | 0.254 s | 0.993 ms | 1,031,629 examples/s |
| CPU transfer | 0.261 s | 1.018 ms | 1,005,422 examples/s |
| File-backed | 0.257 s | 1.003 ms | 1,020,731 examples/s |

All nine repetitions produced the same final training loss (about `3.3199`) for these controlled inputs and settings. The times are close and the file-backed repetitions varied, so this run alone does not establish a reliable ranking or prove a bottleneck. The operating system may have served file-backed data from cache. The [saved report](results/data-pipeline-20261229T004355-454245Z.json) contains every repetition and the experiment settings.

## 📁 Files

- `benchmark.py` — runs the experiment and prints a summary.
- `data_pipeline_benchmark.py` — compares GPU-resident, CPU-transfer, and file-backed inputs.
- `results/` — timestamped JSON reports, one per invocation.
- `README.md` — instructions, explanations, and examples.
