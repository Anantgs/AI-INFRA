# 🚀 CPU & GPU Learning Lab

> **The goal:** follow a tiny model from data to prediction, then see what changes when a GPU has more work to do.

This hands-on lab learns `target = 2 × input + 1` from a small CSV file, saves and reloads the trained model, and compares CPU and GPU execution. A second experiment uses synthetic batches to make GPU activity visible. It is separate from the cost anomaly detector.

### 🗺️ Your learning path

| Stage | Topic | Where we are |
|---|---|---|
| 1 | AI basics: data, training, and prediction | Completed with the tiny model |
| 2 | GPU basics: CUDA, parallel work, VRAM, and utilization | Current stage |
| 3 | Workload performance: batch size, latency, throughput, and bottlenecks | Next |
| 4 | GPU containers | Later |
| 5 | Kubernetes GPU scheduling | Later |
| 6 | Distributed computing | Later |
| 7 | Production operations and cost | Later |

### 📁 What's in this folder?

| File | Purpose |
|---|---|
| `data.csv` | Ten input/target examples for the tiny model |
| `train.py` | Trains, saves, reloads, and tests the tiny model |
| `model-cpu.pt`, `model-cuda.pt` | Saved model weights created by the corresponding runs |
| `batch_experiment.py` | Explores larger GPU batches and memory use |
| `.venv/` | Isolated WSL Python environment with PyTorch |

## 🧠 The model at a glance

```mermaid
flowchart LR
    A["CSV data<br/>1 → 3, 2 → 5, …"] --> B["Train the model<br/>on CPU or GPU"]
    B --> C["Save learned weights<br/>model-*.pt"]
    C --> D["Reload the model"]
    D --> E["Predict input 11<br/>≈ 23"]
    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef train fill:#dcfce7,stroke:#16a34a,color:#052e16;
    classDef result fill:#fef3c7,stroke:#d97706,color:#451a03;
    class A data;
    class B,C,D train;
    class E result;
```

**Try the pattern yourself:** for input `3`, the target is `2 × 3 + 1 = 7`. For a new input `11`, the expected result is `23`. The model sees the examples in the CSV and learns an approximation of this relationship; it is not programmed with the answer for `11`.

## 🧪 Experiment 1: tiny model on CPU and GPU

The lab uses its isolated Python environment with a PyTorch build that supports your NVIDIA GPU. Run:

```bash
cd /mnt/d/AI-PRACTICLES/01-cpu-gpu-lab
.venv/bin/python train.py --device cpu
.venv/bin/python train.py --device cuda
```

The commands write separate `model-cpu.pt` and `model-cuda.pt` files. Both runs use the same data, model, seed, and number of training steps. Times cover the training loop and synchronize the GPU; they do not include Python startup, loading data, saving the model, or GPU initialization. Compare results over several runs. With only 10 examples and a tiny model, the GPU may be slower because communication and execution overhead dominate. The prediction is approximate and can differ slightly between devices. This is a flow demonstration, not a useful real-world predictor or representative GPU benchmark.

### Example result from this machine

| Device | Training-loop time | Prediction for 11 |
|---|---:|---:|
| CPU | 0.1821 s | 22.99 |
| NVIDIA RTX 5060 Ti GPU | 0.7432 s | 22.99 |

These are example readings from one run each, not a general CPU/GPU ranking. The GPU was slower here because each training step performs very little work and GPU execution has overhead. Run the commands again to see how times vary.

If CUDA is unavailable, the script reports that explicitly. Check `nvidia-smi` and `.venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'` inside the same environment.

## ⚡ Experiment 2: give the GPU more work

`batch_experiment.py` trains a slightly larger model on a reusable synthetic batch. It lets you compare the amount of work done in each step without changing the original tiny model or its saved files. A batch is the group of examples processed in one training step.

In one WSL terminal, watch your GPU (press Ctrl+C to stop):

```bash
/usr/lib/wsl/lib/nvidia-smi -l 1
```

In a second terminal, compare two batch sizes. Both runs use 300 measured steps and five warm-up steps:

```bash
cd /mnt/d/AI-PRACTICLES/01-cpu-gpu-lab
.venv/bin/python batch_experiment.py --batch-size 512 --steps 300
.venv/bin/python batch_experiment.py --batch-size 8192 --steps 300
```

The larger batch processes 16 times as many examples in each step, so the two total times are for different amounts of work. The script synchronizes the GPU around the timed loop and prints the number of examples processed, final training loss, and peak PyTorch tensor and reserved memory. Allocated memory is for live tensors; reserved memory includes memory held by PyTorch's allocator. These are per-process figures, while `nvidia-smi` shows total device memory, including other applications and CUDA overhead. Short GPU bursts may be missed by one-second sampling; WSL may not list every process. A larger batch can increase VRAM use and offer more parallel work, but results depend on the machine. Lower `--batch-size` if you encounter an out-of-memory error. This is a demonstration with synthetic data, not a model-quality comparison or a full benchmark.

### Example: compare the batches

| Batch size | Measured steps | Example presentations | Training time | Peak tensor memory |
|---:|---:|---:|---:|---:|
| 512 | 300 | 153,600 | 0.190 s | 22.3 MiB |
| 8,192 | 300 | 2,457,600 | 0.421 s | 82.4 MiB |

These are single example runs from this machine, not universal results. The larger run processed 16 times as many examples in roughly 2.2 times the measured time and used more tensor memory. Since the script reuses one batch, those presentations are **not unique records**. Different batch sizes and repeated updates can also affect learning, so this is not a comparison of final model quality.

For a longer run that is easier to observe in `nvidia-smi`:

```bash
.venv/bin/python batch_experiment.py --batch-size 8192 --steps 10000
```

One observed run processed `8,192 × 10,000 = 81,920,000` example presentations in `8.802 s` and reported a peak of `82.4 MiB` for live PyTorch tensors.

## 📚 Understanding batches and VRAM

Think of a huge book and a small desk. You don’t put the whole book on the desk. You bring one small set of pages, work on them, then bring the next set. The full book is the dataset. The small set of pages is the batch. And the desk is VRAM. The desk also needs room for the model and its working-out. So VRAM limits how much can be worked on at one time, not how much data can exist overall.

```mermaid
flowchart LR
    A["Book<br/>Full dataset on disk or in RAM"] --> B["A few pages<br/>One batch"]
    B --> C["Desk: GPU VRAM<br/>Batch + model + working memory"]
    C --> D["Training step<br/>Update model parameters"]
    D --> B
    classDef dataset fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef batch fill:#fef3c7,stroke:#d97706,color:#451a03;
    classDef gpu fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    class A dataset;
    class B batch;
    class C,D gpu;
```

**Example:** A dataset may contain 100,000 examples while a batch contains 1,000. A pipeline could bring those examples to the GPU in 100 batches. The full dataset need not fit in VRAM, but each batch and the model's working memory must fit at the same time.

In the batch experiment, a single synthetic batch is created on the GPU and reused at every step. A real data pipeline can load successive batches from a larger dataset stored in system memory or on disk. The amount that fits depends on the model, batch, intermediate values, optimizer state, and other GPU memory usage.

## 📊 Example GPU monitoring output

Run `/usr/lib/wsl/lib/nvidia-smi -l 1` in WSL to refresh GPU readings once per second. The following is one actual snapshot captured during the 8,192-example, 10,000-step batch experiment on December 27, 2026:

```text
Sun Dec 27 11:55:42 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 615.65.07              KMD Version: 616.64        CUDA UMD Version: 13.4     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 5060 Ti     On  |   00000000:01:00.0  On |                  N/A |
| 30%   58C    P1            180W /  180W |    1073MiB /  16311MiB |     98%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            9515      C   /python3.10                           N/A      |
+-----------------------------------------------------------------------------------------+
```

In this sample, `1073MiB / 16311MiB` is total device memory used versus available, `98%` is sampled GPU utilization, and `58C` is the reported GPU temperature. The Python process was visible, although per-process GPU memory was `N/A` in this WSL output. Values change over time; this is an example, not the current state. High utilization alone does not prove the workload is optimally using every GPU resource.

## 📖 Glossary: concepts at a glance

> 🟦 **Blue** = data and training · 🟪 **Purple** = GPU and hardware · 🟨 **Yellow** = performance

### 🟦 Data and learning

#### 🟦 Dataset

> A collection of examples used for training or evaluation.

**Example:** `data.csv` contains 10 examples. The batch experiment generates synthetic data in memory.

#### 🟦 Example (or sample)

> One input and its expected output.

**Example:** Input `1` and target `3` form one example in `data.csv`.

#### 🟦 Feature

> An input value describing an example.

**Example:** The tiny model has one input feature; each synthetic example in the batch experiment has 512.

#### 🟦 Target (or label)

> The expected output used to calculate training error.

**Example:** For input `1`, the target is `3`.

#### 🟦 Model

> A mathematical function with adjustable values that learns a relationship from data.

**Example:** The tiny model learns to approximate `target = 2 × input + 1`.

#### 🟦 Parameters: weights and biases

> Adjustable values inside a model. Training updates them to reduce loss.

**🚕 A tiny example: predicting a cab fare**

Imagine a simple model that estimates a fare using the distance travelled:

```text
fare = base_fee + (per_km × distance)
```

Here, `base_fee` and `per_km` are the **parameters**. The distance is the input; the fare is the model's prediction. For example, suppose the model has learned these values:

| Parameter | Role | Example value |
|---|---|---:|
| `base_fee` | The starting amount (like a **bias**) | ₹50 |
| `per_km` | The amount added per kilometre (like a **weight**) | ₹12/km |

For a **5 km** trip, the predicted fare would be:

```text
₹50 + (₹12/km × 5 km) = ₹110
```

During training, the model can adjust `base_fee` and `per_km` using examples of distances and fares. A real fare may also depend on time, demand, tolls, or other factors; this is a deliberately simple example.

💡 **The connection to neural networks:** A neural network also learns numbers called weights and biases. They are arranged across layers, and their combination with nonlinear operations lets the network learn more complex relationships. Large models can have millions or billions of parameters.

**In our lab:** Since `train.py` divides inputs and targets by 10, its learned weight and bias approach `2` and `0.1` on that scaled data.

#### 🟦 Prediction

> The output produced by a model for an input.

**Example:** After training, input `11` produces a prediction near `23`.

#### 🟦 Training

> Repeatedly make predictions, measure their error, and adjust the model's parameters.

**Example:** `train.py` repeats this process for 500 epochs by default.

#### 🟦 Batch

> A group of examples processed together in one training step.

**Example:** A batch size of `8,192` means 8,192 examples are processed in each step.

#### 🟦 Step (or iteration)

> One pass through a batch followed by one optimizer update.

**Example:** The batch experiment reuses the same synthetic batch. `10,000` steps of `8,192` examples count `81,920,000` example presentations, not unique examples.

#### 🟦 Epoch

> One complete pass through the training dataset.

**Example:** `train.py` uses all 10 examples in each step, so one step is one epoch. Multiple batches normally mean multiple steps per epoch. The batch experiment reports steps, not epochs.

#### 🟦 Loss

> A number measuring the difference between predictions and targets; training aims to reduce it.

**Example:** These scripts use mean squared error. Low training loss on reused examples does not establish performance on unseen data.

#### 🟦 Optimizer

> A procedure that updates model parameters based on calculated gradients.

**Example:** Both scripts use stochastic gradient descent, or `SGD`.

#### 🟦 Learning rate

> A setting that controls the size of optimizer updates and influences training stability.

**Example:** `train.py` uses a learning rate of `0.1`; the batch experiment uses `0.001`.

> 💡 **Batch versus epoch:** A dataset of 10 examples split into batches of 5 takes two training steps to complete one epoch. Three epochs mean six steps and 30 example presentations. In `train.py`, all 10 examples are used together, so one step equals one epoch.

> 💡 **Loss example:** If targets are `[3, 5]` and predictions are `[2, 5]`, the squared errors are `[1, 0]`; their mean is `0.5`. This does not prove the model will predict new data well.

### 🟪 Hardware and GPU memory

#### 🟪 CPU

> A general-purpose processor well suited to varied tasks and small workloads.

**Example:** The CPU completed the tiny model's training loop in `0.1821 s` in one run.

#### 🟪 GPU

> A processor designed for many parallel calculations.

**Example:** Larger batches and matrix operations can offer your RTX 5060 Ti more parallel work.

#### 🟪 CUDA

> NVIDIA's platform for running supported computations on its GPUs.

**Example:** Select the GPU in the tiny model with `--device cuda`.

#### 🟪 VRAM

> GPU memory used to hold data, model parameters, and intermediate results; it is separate from system RAM.

**Example:** Your GPU reported `16,311 MiB` total in the monitoring snapshot above.

#### 🟪 Allocated GPU memory

> GPU memory currently occupied by PyTorch tensors.

**Example:** The larger-batch run reported a peak of `82.4 MiB` for live tensors.

#### 🟪 Reserved GPU memory

> Memory managed by PyTorch's allocator, including allocated memory and cached blocks.

**Example:** The larger-batch run reported `116 MiB` peak reserved. Device-wide `nvidia-smi` usage also includes other processes and runtime overhead.

### 🟨 Performance and measurement

#### 🟨 GPU utilization

> The percentage of a sampling period during which one or more GPU kernels were running.

**Example:** The monitor showed `98%` during an active sample. This alone does not prove every GPU resource was fully used or the workload was optimized.

#### 🟨 Warm-up

> Untimed steps performed before measuring to reduce the influence of one-time setup.

**Example:** The batch experiment performs five warm-up steps.

#### 🟨 Latency

> The time taken to complete an operation or batch.

**Example:** Loop time divided by measured steps gives an average step time, not necessarily individual prediction latency.

#### 🟨 Throughput

> The amount of work completed per unit of time.

**Example:** Divide example presentations by measured seconds to find presentations per second.

#### 🟨 Bottleneck

> The part of a workload that most limits its speed.

**Example:** Computation, memory transfers, or data loading may be the limiting factor. Utilization alone cannot identify which one.

> 💡 **Throughput example:** The longer run processed 81,920,000 example presentations in 8.802 seconds: about **9.3 million presentations per second** during the timed loop. These are repeated synthetic examples; startup, data creation, and warm-up are excluded.

> 💡 **Memory example:** PyTorch reported 82.4 MiB peak tensor allocation and 116 MiB peak reserved memory; the monitoring snapshot showed 1,073 MiB of total GPU memory in use. These figures measure different things, so do not add them together.
