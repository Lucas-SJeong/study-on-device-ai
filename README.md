# On-Device AI Practice & Study Notes (`study-on-device-ai`)

Hands-on experiments, deployment notes, and latency/memory benchmarks for running neural networks efficiently on resource-constrained edge hardware.

## Target Platforms

| Platform | Compute Tier | Primary Focus |
| :--- | :--- | :--- |
| **NVIDIA Jetson Orin Nano** | Edge GPU / TensorRT | FP16/INT8 quantization, TensorRT engine conversion, real-time vision & RL policy inference |
| **Raspberry Pi 4** | ARM Cortex-A72 CPU | ONNX Runtime / TFLite CPU inference optimization, multithreading, edge server pipelines |
| **STM32 Nucleo / ESP32** | Cortex-M / MCU | TinyML model footprint constraints, operator quantization, memory-bounded inference |

## Study & Experiment Roadmap

| Track | Topics | Status |
| :--- | :--- | :---: |
| **01. Model Export & Runtimes** | PyTorch → ONNX → TensorRT / ONNX Runtime / TFLite export pipelines & numerical parity checks | `In Progress` |
| **02. Quantization** | Post-Training Quantization (FP16, Dynamic/Static INT8), calibration datasets, accuracy vs. latency trade-offs | `In Progress` |
| **03. Pruning & Distillation** | Structured/unstructured pruning, knowledge distillation for lightweight vision & policy backbones | `In Progress` |
| **04. Edge Benchmarking** | End-to-end latency (p50/p95), throughput (FPS), peak RAM/VRAM, and power-efficiency profiling | `Planned` |

## Repository Conventions

Each experiment folder will follow a consistent layout:

```text
<track-number>-<topic>/
├── README.md        # Concept notes, hardware setup, and benchmark tables
├── scripts/         # Export, quantization, and profiling scripts
└── results/         # Latency/accuracy measurements and plots
```

## Study Notes & Experiments

* [`Optimization/`](./Optimization/README.md) — Fashion-MNIST CNN Quantization & Pruning
  * [`quantization.ipynb`](./Optimization/quantization.ipynb) — Symmetric uniform quantization & TFLite Full Integer (INT8) conversion
  * [`pruning.ipynb`](./Optimization/pruning.ipynb) — Weight magnitude mask pruning (`In Progress`)
