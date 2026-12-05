# CUDA VisionFlow: Multi-Stage GPU Image Processing, Edge Detection & Local HDR Pipeline

**CUDA VisionFlow** is a GPU-accelerated C++/CUDA batch image processing and computer vision pipeline developed for the **GPU Specialization Capstone Project**. It combines **NVIDIA Performance Primitives (NPP)** with **five custom shared-memory CUDA kernels**, **page-locked (pinned) host DMA memory**, and **multi-stream asynchronous CUDA execution** to process large batches of images at up to **471.9 MP/s** per stream (**442.5 MP/s** aggregate batch wall-clock throughput across 12 images / 15.31 MP) — achieving an aggregate **270.4× end-to-end speedup** (and up to **288.2×** on 2K/4K images) over a single-threaded C++ CPU reference implementation.

---

## Table of Contents

1. [Development Environment & GPU Hardware](#development-environment--gpu-hardware)
2. [Installation & Dependencies](#installation--dependencies)
3. [How GPU Hardware Is Used (Architecture & Kernels)](#how-gpu-hardware-is-used-architecture--kernels)
4. [Project Structure](#project-structure)
5. [Building, Testing & CLI Usage](#building-testing--cli-usage)
6. [Datasets & Proof of Execution Artifacts](#datasets--proof-of-execution-artifacts)
7. [Benchmark Results](#benchmark-results)
8. [Code Style & Verification](#code-style--verification)

---

## Development Environment & GPU Hardware

This project was developed and benchmarked locally on Linux outside of the Coursera Labs environment:

| Component | Specification |
| :--- | :--- |
| **GPU Hardware** | NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, Compute Capability `8.9`, 20 SMs, 5821.8 MiB VRAM, 48 KiB Shared Memory/Block) |
| **CUDA Driver / Toolkit** | NVIDIA Driver `620.73.04` (CUDA Driver `13.5` / CUDA Toolkit `12.4`, `nvcc V12.4.131`) |
| **CUDA Libraries** | NVIDIA Performance Primitives (`libnppc`, `libnppicc`, `libnppif`, `libnppist`, `libnppidei`) + CUDA Runtime (`libcudart`) |
| **Image I/O Library** | FreeImage `3.18.0` (`libfreeimage-dev`) for TIFF, PNG, JPEG, BMP, and PPM decoding/encoding |
| **Compilers** | `nvcc` 12.4 with `-ccbin g++-13` for `.cu` device compilation, `g++` (C++17, `-O3 -Wall -Wextra`) for host code and linking |
| **OS** | Ubuntu Linux (`x86_64`) |

> **Portability Note (Coursera Labs / Other GPUs):** The `Makefile` defaults to `CUDA_ARCH ?= 89` (RTX 4050) and automatically selects `g++-13` as the `nvcc` host compiler when present (falling back to `g++`). To compile for a different NVIDIA GPU architecture (e.g., Tesla T4 `sm_75`, V100 `sm_70`, Ampere `sm_86`), run `make CUDA_ARCH=75`.

---

## Installation & Dependencies

On Ubuntu/Debian Linux, install the NVIDIA CUDA Toolkit, NPP development libraries, FreeImage, and `g++`:

```bash
sudo apt-get update
sudo apt-get install -y \
  nvidia-cuda-toolkit \
  libnppc12 libnppial12 libnppicc12 libnppidei12 libnppif12 libnppist12 \
  libfreeimage-dev \
  g++ g++-13 make curl python3
```

Verify your GPU and `nvcc` installation:

```bash
nvidia-smi
nvcc --version
```

---

## How GPU Hardware Is Used (Architecture & Kernels)

Rather than wrapping a single library call, CUDA VisionFlow implements a multi-stage hybrid **NPP + Custom CUDA Kernel** pipeline where every stage executes asynchronously on the GPU inside non-blocking `cudaStream_t` workers backed by pre-allocated device buffers and pinned host memory (`cudaHostAlloc`):

```text
Pinned Host RGB ──[cudaMemcpyAsync H2D]──► GPU Device Memory
                                              │
        ┌─────────────────────────────────────┴─────────────────────────────────────┐
        ▼                                                                           ▼
[NVIDIA NPP Pipeline]                                                 [Custom CUDA Edge-Preserving & HDR]
1. nppiRGBToGray_8u_C3C1R_Ctx                                         3. BilateralFilterSharedKernel (7x7)
2. nppiFilterGaussBorder_8u_C1R_Ctx (5x5)                                - 22x22 shared-memory RGB tiles
3. nppiMean_StdDev_8u_C1R_Ctx                                            - __constant__ spatial Gaussian LUT
        │                                                                           │
        ▼                                                                           ▼
[Custom CUDA Edge Pipeline]                                           4. LocalContrastAcesHdrKernel
1. SobelGradientKernel                                                   - Detail = Orig - BilateralBase
   - 18x18 __shared__ tile with 1-px halo                                - Detail boost + linear ACES filmic curve
   - Computes Gx, Gy, magnitude, quantized angle                                    │
2. NonMaxSuppressionKernel                                                          ▼
   - 18x18 __shared__ magnitude tile                                  5. ComposeComparisonGridKernel
   - 4-direction NMS + 3x3 local hysteresis                              - GPU-side 2x2 visual proof grid
   - Warp-level __ballot_sync / __popc edge count
        │                                                                           │
        └─────────────────────────────────────┬─────────────────────────────────────┘
                                              ▼
                       [cudaMemcpyAsync D2H] ──► Pinned Host Staging ──► PNG Outputs + CSV
```

### Key GPU Optimization Techniques Implemented

1. **Shared-Memory Tiling with Halo Aprons (`src/cuda_kernels.cu`)**:
   - `SobelGradientKernel` and `NonMaxSuppressionKernel` use `16×16` thread blocks loading `18×18` shared-memory tiles with clamped 1-pixel borders so each interior pixel is read from global memory only once per stage.
   - `BilateralFilterSharedKernel` uses `16×16` thread blocks loading `22×22` separate `s_r`, `s_g`, `s_b` shared-memory arrays (3-pixel radius for a `7×7` filter, avoiding `uchar3` alignment padding).
2. **Constant Memory LUT (`d_bilateral_spatial`)**:
   - Precomputes the `7×7` spatial Gaussian kernel on the host once and caches it in `__constant__` memory (`InitCudaKernelConstants`) for broadcast reads across warps.
3. **Warp-Level Reduction for Global Statistics**:
   - `NonMaxSuppressionKernel` counts edge pixels using `__activemask()`, `__ballot_sync()`, and `__popc()` per warp, accumulating once per warp into `__shared__ unsigned int block_edge_sum` and issuing at most one global `atomicAdd` per thread block.
4. **Stream-Safe NVIDIA NPP Context (`src/npp_pipeline.cu`)**:
   - Populates `NppStreamContext` from `cudaGetDeviceProperties` and `cudaStreamGetFlags` so `nppiRGBToGray_8u_C3C1R_Ctx`, `nppiFilterGaussBorder_8u_C1R_Ctx`, and `nppiMean_StdDev_8u_C1R_Ctx` execute concurrently on each worker's `cudaStream_t`.
5. **Pre-Sized Buffers, Pinned DMA & Multi-Stream Overlap (`src/batch_processor.cc`)**:
   - Pre-allocates device and pinned host buffers for the largest image dimensions in the batch and runs a warmup pass before `steady_clock` / `cudaEvent_t` measurement so lazy NPP initialization and `cudaMalloc` never serialize concurrent streams.

---

## Project Structure

```text
gpu_capstone_project/
├── .clang-format                      # Google C++ Style Guide formatting config
├── Makefile                           # Build rules for vision_flow and test_pipeline
├── run.sh                             # End-to-end build, unit test & batch benchmark script
├── README.md                          # Project documentation (this file)
├── PROJECT_DESCRIPTION.md             # Concise technical summary for peer review
├── PRESENTATION.md                    # 5-10 minute video presentation & demo script
├── include/
│   ├── batch_processor.h              # Multi-stream batch orchestrator & CSV writer
│   ├── common.h                       # CUDA_CHECK / NPP_CHECK macros, config & metrics structs
│   ├── cpu_reference.h                # Single-threaded CPU reference & PSNR/MAE metrics
│   ├── cuda_kernels.h                 # Custom CUDA kernel launch wrappers
│   ├── image_io.h                     # FreeImage I/O & pinned host buffer RAII classes
│   └── npp_pipeline.h                 # Stream-aware NPP preprocessing & statistics API
├── src/
│   ├── batch_processor.cc             # Multi-stream worker pool, CUDA event timing, CSV output
│   ├── cpu_reference.cc               # CPU reference implementation + MAE/PSNR verification
│   ├── cuda_kernels.cu                # Sobel, NMS, Bilateral 7x7, ACES HDR, 2x2 Grid kernels
│   ├── image_io.cc                    # Top-down RGB888 FreeImage loader/saver & pinned memory
│   ├── main.cc                        # CLI flag parser & formatted benchmark summary printer
│   └── npp_pipeline.cu                # NppStreamContext setup & NPP filter/stats calls
├── tests/
│   └── test_pipeline.cc               # Automated GPU-vs-CPU verification test suite
├── scripts/
│   ├── download_dataset.sh            # Fetches 10 USC-SIPI Volume 3 TIFF test images
│   └── generate_synthetic_images.py   # Generates deterministic 2K (2048x2048) & 4K (3840x2160) PNGs
├── data/
│   ├── input/                         # 10 USC-SIPI TIFFs + 2K & 4K synthetic PNGs (12 images)
│   └── output/                        # 72 processed PNG outputs (edges, bilateral, hdr, comparison, stages)
└── results/
    ├── benchmark_metrics.csv          # Full 12-image GPU vs CPU benchmark & verification CSV
    ├── benchmark_streams1.csv         # Single-stream baseline CSV
    ├── execution.log                  # Console output log of 4-stream batch + CPU benchmark
    ├── streams1.log                   # Console output log of 1-stream baseline
    └── unit_test.log                  # Automated verification test output
```

---

## Building, Testing & CLI Usage

### Quick Start (Build + Unit Test + Full Batch Benchmark)

```bash
./run.sh
```

Or build manually with `make`:

```bash
make -j$(nproc) all
make test
```

### CLI Options

```text
./bin/vision_flow [OPTIONS]

Input/Output Options:
  --input=<file>         Process a single input image file
  --input_dir=<dir>      Process all images in directory (default: data/input)
  --output_dir=<dir>     Directory for processed PNGs (default: data/output)
  --csv=<path>           Output CSV metrics path (default: results/benchmark_metrics.csv)

Pipeline Options:
  --mode=<mode>          edge | denoise | hdr | all (default: all)
  --streams=<N>          Concurrent CUDA streams for batching (default: 4)
  --benchmark_cpu        Run CPU reference for speedup & PSNR/MAE verification
  --save_stages          Save intermediate grayscale & Gaussian stage PNGs

Algorithm Tuning:
  --sigma_s=<float>      Bilateral spatial sigma (default: 3.0)
  --sigma_r=<float>      Bilateral color range sigma (default: 28.0)
  --low_thresh=<float>   NMS hysteresis low threshold (default: 25.0)
  --high_thresh=<float>  NMS hysteresis high threshold (default: 70.0)
  --exposure=<float>     ACES HDR exposure multiplier (default: 1.25)
  --detail_boost=<float> Local micro-contrast boost (default: 1.65)
  --help                 Show help message
```

### Example Commands

```bash
# Process all images in data/input using 4 concurrent streams and CPU verification:
./bin/vision_flow --input_dir=data/input --output_dir=data/output --mode=all --streams=4 --benchmark_cpu --save_stages

# Edge-only mode on a single USC-SIPI image:
./bin/vision_flow --input=data/input/4.2.07.tiff --output_dir=data/output --mode=edge
```

---

## Datasets & Proof of Execution Artifacts

All **12 input images** (totaling **15.31 Megapixels**) are processed in a **single batch execution**:

1. **Real Images from USC-SIPI Image Database (Volume 3: Miscellaneous)** via `scripts/download_dataset.sh`:
   - `4.1.01.tiff`, `4.1.04.tiff`, `4.1.05.tiff` (`256×256` RGB)
   - `4.2.01.tiff` (Splash), `4.2.03.tiff` (Mandrill), `4.2.05.tiff` (Airplane), `4.2.06.tiff` (Sailboat), `4.2.07.tiff` (Peppers) (`512×512` RGB)
   - `5.2.08.tiff` (Couple, `512×512` Grayscale), `5.3.01.tiff` (Male, `1024×1024` Grayscale)
2. **High-Resolution Synthetic Scaling Scenes** via `scripts/generate_synthetic_images.py`:
   - `synthetic_2k_2048x2048.png` (`2048×2048` RGB, `4.19 MP`)
   - `synthetic_4k_3840x2160.png` (`3840×2160` RGB, `8.29 MP`)

Proof-of-execution artifacts committed in the repository:
- **72 Output PNGs** in `data/output/` (`*_edges.png`, `*_bilateral.png`, `*_hdr.png`, `*_comparison.png`, `*_stage_gray.png`, `*_stage_gauss.png`)
- **CSV Metrics** in [results/benchmark_metrics.csv](results/benchmark_metrics.csv) and [results/benchmark_streams1.csv](results/benchmark_streams1.csv)
- **Execution Logs** in [results/execution.log](results/execution.log), [results/streams1.log](results/streams1.log), and [results/unit_test.log](results/unit_test.log)

### Sample 2×2 GPU Output Composites

*(Top-Left: Original | Top-Right: Bilateral 7×7 Denoised | Bottom-Left: ACES Local-Contrast HDR | Bottom-Right: Sobel + NMS Edges)*

| USC-SIPI Peppers (`4.2.07.tiff`, 512×512) | USC-SIPI Mandrill (`4.2.03.tiff`, 512×512) |
| :---: | :---: |
| ![Peppers Comparison](data/output/4.2.07_comparison.png) | ![Mandrill Comparison](data/output/4.2.03_comparison.png) |

---

## Benchmark Results

Measured on **NVIDIA GeForce RTX 4050 Laptop GPU** (`streams=4`, `--mode=all`, `--benchmark_cpu`):

| Image | Resolution | H2D (ms) | NPP (ms) | Kernels (ms) | D2H (ms) | Total GPU (ms) | Throughput (MP/s) | CPU Ref (ms) | Speedup | Bilateral PSNR (dB) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4.1.01.tiff` | 256×256 | 0.039 | 0.025 | 0.047 | 0.125 | 0.236 | 278.1 | 39.76 | 168.7× | 101.07 |
| `4.1.04.tiff` | 256×256 | 0.043 | 0.030 | 0.059 | 0.132 | 0.264 | 248.3 | 39.30 | 148.9× | 99.99 |
| `4.1.05.tiff` | 256×256 | 0.041 | 0.031 | 0.058 | 0.199 | 0.330 | 198.4 | 39.89 | 120.8× | 99.99 |
| `4.2.01.tiff` | 512×512 | 0.164 | 0.054 | 0.157 | 0.480 | 0.854 | 306.8 | 159.83 | 187.1× | 97.09 |
| `4.2.03.tiff` | 512×512 | 0.171 | 0.064 | 0.161 | 0.525 | 0.921 | 284.5 | 161.98 | 175.8× | 99.31 |
| `4.2.05.tiff` | 512×512 | 0.122 | 0.057 | 0.172 | 0.427 | 0.778 | 336.7 | 158.19 | 203.2× | 99.31 |
| `4.2.06.tiff` | 512×512 | 0.235 | 0.139 | 0.161 | 0.690 | 1.225 | 214.0 | 160.12 | 130.7× | 104.08 |
| `4.2.07.tiff` | 512×512 | 0.108 | 0.052 | 0.153 | 0.434 | 0.747 | 351.1 | 158.00 | 211.6× | 102.32 |
| `5.2.08.tiff` | 512×512 | 0.130 | 0.048 | 0.162 | 0.681 | 1.020 | 256.9 | 157.95 | 154.8× | 97.54 |
| `5.3.01.tiff` | 1024×1024 | 0.453 | 0.113 | 0.563 | 1.712 | 2.841 | 369.1 | 631.30 | 222.2× | 105.33 |
| `synthetic_2k_2048x2048.png` | 2048×2048 | 1.225 | 0.435 | 2.591 | 4.638 | 8.888 | 471.9 | 2561.02 | 288.2× | 100.62 |
| `synthetic_4k_3840x2160.png` | 3840×2160 | 2.315 | 0.966 | 5.245 | 9.291 | 17.816 | 465.6 | 5086.55 | 285.5× | 100.85 |

- **Concurrent Batch Wall Time (`streams=1` vs `streams=4`)**:
  - `streams=1`: `48.76 ms` (`313.9 MP/s`)
  - `streams=4`: `34.59 ms` (`442.5 MP/s`) — **1.41× batch throughput gain** from H2D / Kernel / D2H stream overlap
- **Aggregate CPU vs GPU Speedup**: `9353.88 ms` (CPU) vs `34.59 ms` (GPU batch wall clock) = **270.4× speedup**

---

## Code Style & Verification

- Formatted and structured according to the **Google C++ Style Guide** (`.clang-format` provided with `BasedOnStyle: Google`, 2-space indentation, 80-column limit, `#ifndef` header guards, `PascalCase` types/functions, `snake_case_` member variables, `kConstant` naming, `CUDA_CHECK`/`NPP_CHECK` error handling).
- Automated verification (`./bin/test_pipeline`) validates GPU Bilateral output against the CPU reference (`PSNR = 99.99 dB`) and verifies Sobel+NMS edge density and NPP luminance statistics.
