# ⏱️ Latency & Throughput

> **Stage 3 lesson:** Learn how long a training step takes and how much work the GPU completes per second.

This lesson uses the first benchmark results from the [workload performance lab](../README.md). The experiment trained a small synthetic model on your **NVIDIA RTX 5060 Ti**.

## 🟨 Two questions, two measurements

### Latency: how long does one thing take?

> **Latency** is the time it takes to complete an operation.

**Example:** If a delivery takes 20 minutes to reach one customer, that delivery's latency is 20 minutes.

In our lab, we report **average training-step time**: the total measured training-loop time divided by the number of steps. It is an average, not a measurement of each individual step or of an inference request.

### Throughput: how much work gets done?

> **Throughput** is the amount of work completed per unit of time.

**Example:** If a delivery service completes 60 deliveries in one hour, its throughput is 60 deliveries per hour.

In our lab, throughput is the number of **example presentations per second** during the measured training loop. Some presentations reuse the same synthetic example.

## 📊 Your GPU results

| Batch size | Measured steps | Median average step time | Median throughput |
|---:|---:|---:|---:|
| 256 | 4,096 | 0.833 ms | 307,341 examples/s |
| 8,192 | 128 | 0.672 ms | 12,189,754 examples/s |

Each run processed **1,048,576 example presentations**. Each batch size was measured three times; the table shows the median values. The 65,536-example synthetic dataset was reused, so the presentations are not unique records.

> 💡 **What happened?** In this particular experiment, the larger batch processed more examples in each step and achieved higher throughput. Its measured average step time was also slightly lower. This isn't guaranteed for other models or workloads: a larger batch may take longer per step while still processing more examples per second.

## 🔢 Work through the 256-example batch

The middle run for batch size 256 took approximately **3.41177 seconds** and processed **1,048,576 presentations** in **4,096 measured steps**.

### 1. Average step time

```text
3.41177 seconds ÷ 4,096 steps × 1,000
≈ 0.833 milliseconds per step
```

### 2. Throughput

```text
1,048,576 presentations ÷ 3.41177 seconds
≈ 307,341 presentations per second
```

Numbers are rounded for readability. The complete per-run values are in the [saved results](../results/benchmark-20261229T000841-426292Z.json).

## 🧠 Why does batch size matter?

```mermaid
flowchart LR
    A["Same number of<br/>example presentations"] --> B["Small batch<br/>more training steps"]
    A --> C["Large batch<br/>fewer training steps"]
    B --> D["Measure time<br/>and memory"]
    C --> D
```

A larger batch can offer more parallel work and spread overhead across more examples. It can also require more VRAM. As batches grow, the speedup may become smaller or stop if a resource becomes limiting; this experiment alone doesn't identify where that happens.

> 🟪 **Training trade-off:** Fewer steps mean fewer optimizer updates for the same number of example presentations. These measurements compare hardware performance, not which batch size produces the best model.

## 🔬 What is included in the measurement?

- The same GPU-resident synthetic dataset and model architecture are used for each batch size.
- Five warm-up steps are excluded from timing. They update the model before measurement.
- The GPU is synchronized before and after the measured training loop.
- Python startup, dataset creation, warm-up, disk reads, and CPU-to-GPU data transfer are excluded.
- Other GPU activity, temperature, and GPU clocks can affect results. The figures are specific to this experiment, not a general CPU/GPU or production benchmark.

## ▶️ Repeat the experiment

From WSL, run the benchmark in the parent folder:

```bash
cd /mnt/d/AI-PRACTICLES/02-workload-performance-lab
../01-cpu-gpu-lab/.venv/bin/python benchmark.py
```

The program saves a new timestamped results file under `results/` without overwriting existing reports. Compare a new run with the examples above and see how much the numbers vary.
