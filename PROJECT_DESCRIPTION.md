# Project Description: CUDA VisionFlow

## Purpose & Motivation
High-throughput computer vision and computational photography pipelines frequently need to run multiple expensive per-pixel and neighborhood operations—such as Gaussian noise reduction, edge-preserving bilateral filtering, local micro-contrast tone mapping, and Sobel/Non-Maximum Suppression (NMS) edge detection—across large batches of high-resolution images. On a single-threaded CPU, processing even a modest 12-image batch spanning 256×256 up to 4K (`3840×2160`) takes over **9.35 seconds**, with a single 4K frame taking **5.09 seconds**.

The goal of **CUDA VisionFlow** is to demonstrate how combining **NVIDIA Performance Primitives (NPP)** with **custom shared-memory CUDA C++ kernels**, **page-locked DMA transfers**, and **multi-stream asynchronous execution** transforms this workload into a real-time batch pipeline capable of processing **15.31 Megapixels across 12 images in 34.59 ms** (**442.5 MP/s**, a **270.4× aggregate speedup**).

## Algorithms & GPU Kernels Implemented
1. **NVIDIA NPP Preprocessing & On-Device Statistics (`src/npp_pipeline.cu`)**:
   - Uses an explicit `NppStreamContext` bound to each worker's non-blocking `cudaStream_t` (`CreateNppStreamContext`).
   - Executes `nppiRGBToGray_8u_C3C1R_Ctx` (ITU-R BT.601 luminance conversion), `nppiFilterGaussBorder_8u_C1R_Ctx` (`5×5` Gaussian smoothing with replicated borders), and `nppiMean_StdDev_8u_C1R_Ctx` (device-side luminance mean and standard deviation).
2. **Shared-Memory Tiled Sobel Gradient (`SobelGradientKernel`)**:
   - `16×16` thread blocks cooperatively load `18×18` shared-memory luminance tiles (including 1-pixel clamped halo aprons) so interior pixels are fetched from global memory only once. Computes horizontal/vertical Sobel derivatives, gradient magnitude, and 4-sector quantized orientation (`0°`, `45°`, `90°`, `135°`).
3. **Non-Maximum Suppression & Warp-Reduced Edge Counting (`NonMaxSuppressionKernel`)**:
   - Loads `18×18` float magnitude tiles into `__shared__` memory, thins ridges to 1-pixel edges along the quantized gradient normal, and performs 3×3 local hysteresis classification.
   - Uses warp-level ballot voting (`__activemask()`, `__ballot_sync()`, `__popc()`) followed by a block-level shared accumulator so only a single global `atomicAdd` is issued per 256-thread block.
4. **Shared-Memory 7×7 Bilateral Filter (`BilateralFilterSharedKernel`)**:
   - Uses `16×16` blocks with `22×22` shared-memory R, G, and B tiles (`s_r`, `s_g`, `s_b`) and a precomputed `7×7` spatial Gaussian lookup table in `__constant__` memory (`d_bilateral_spatial`) to perform edge-preserving denoising at up to **97–105 dB PSNR** fidelity relative to the CPU reference.
5. **Local Micro-Contrast & ACES Filmic HDR Tone Mapping (`LocalContrastAcesHdrKernel`)**:
   - Decomposes each pixel into its bilateral base layer plus high-frequency detail (`orig - base`), boosts local micro-contrast, converts to linear space, applies exposure gain and the ACES filmic curve, and encodes back to sRGB gamma.
6. **GPU 2×2 Comparison Grid Composer (`ComposeComparisonGridKernel`)**:
   - Downsamples and stitches Original, Bilateral Denoised, ACES HDR, and Sobel+NMS Edges directly on the GPU for instant visual verification.

## Challenges Faced & Lessons Learned
1. **NPP Lazy Initialization Latency (`40.1 ms` Cold Start)**:
   - In initial profiling, the very first image (`4.1.01.tiff`) incurred a `40.1 ms` spike inside `nppiRGBToGray` / `nppiFilterGaussBorder` / `nppiMean_StdDev` while subsequent images took `0.025–0.05 ms`. Adding an explicit NPP + kernel warmup pass before batch timing eliminated the cold-start spike (bringing `4.1.01.tiff` down to `0.236 ms`).
2. **Host Page Faults & `cudaMalloc` Serialization Masking Stream Overlap**:
   - Initial multi-stream wall-clock runs measured `228.95 ms` despite total GPU kernel+DMA time being under `80 ms`, because dynamic `cudaMalloc` calls and CPU `std::vector` allocations/page faults inside the worker completion loop serialized execution. Pre-sizing both device buffers and host output vectors prior to the timed multi-stream dispatch loop dropped concurrent batch wall time from `228.95 ms` to `34.59 ms` and revealed a **1.41× improvement** going from `--streams=1` (`48.76 ms`) to `--streams=4` (`34.59 ms`).
3. **FreeImage Scanline & Channel Ordering**:
   - FreeImage stores bitmaps bottom-up and in BGR byte order on little-endian x86_64 hosts (`FI_RGBA_RED = 2`). Normalizing images into top-down packed RGB888 inside `src/image_io.cc` ensured consistent orientation and channel semantics across NPP, custom kernels, and PNG outputs.
4. **Toolchain Compatibility Outside Coursera Labs**:
   - On Ubuntu with CUDA 12.4 and system `g++` 15.2, `nvcc` requires `g++-13` (`-ccbin g++-13`) for `.cu` compilation while linking against system `libfreeimage` requires the system `g++` C++ ABI (`libstdc++`). Separating `NVCC_CXX` (`g++-13`) from `LINK_CXX` (`g++`) in the `Makefile` resolved the ABI mismatch cleanly.
5. **NPP vs. Binomial 5×5 Gaussian Comparison**:
   - While our custom Bilateral kernel matched the CPU reference within `97.09–105.33 dB` PSNR across all 12 images, the edge-map MAE against the CPU reference was `1.29–5.59` on smooth images and `22.02` on the high-frequency Mandrill image (`4.2.03.tiff`) due to minor filter weight differences between NPP's `NPP_MASK_SIZE_5_X_5` Gaussian and the CPU integer `[1,4,6,4,1]` binomial kernel.

## Quantitative Results Summary
Across **12 images** (10 USC-SIPI TIFFs + 2K & 4K synthetic scenes, **15.31 MP** total) on an **NVIDIA GeForce RTX 4050 Laptop GPU**:
- **Peak Single-Stream Throughput:** `540.9 MP/s` (`5.3.01.tiff`, 1024×1024) and `534.2 MP/s` (`2048×2048`)
- **4-Stream Concurrent Batch Wall Time:** `34.59 ms` (`442.5 MP/s`) vs. `48.76 ms` (`313.9 MP/s`) on 1 stream
- **CPU Reference Total Time:** `9,353.88 ms` (with 4K taking `5,086.55 ms` on CPU vs `17.82 ms` on GPU — **285.5× speedup**)
- **Aggregate End-to-End Batch Speedup:** **270.4×**
