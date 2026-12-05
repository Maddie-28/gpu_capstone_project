#ifndef VISION_FLOW_CUDA_KERNELS_H_
#define VISION_FLOW_CUDA_KERNELS_H_

#include <cuda_runtime.h>

#include <cstdint>

namespace vision_flow {

// Uploads spatial Gaussian weights to GPU __constant__ memory.
void InitCudaKernelConstants(float bilateral_sigma_s);

// Computes Sobel X/Y gradients, gradient magnitude, and quantized orientation
// (0, 1, 2, 3) using a 16x16 shared-memory tile with 1-pixel halo aprons.
void LaunchSobelGradient(const uint8_t* d_gray, float* d_grad_mag,
                       uint8_t* d_grad_dir, int width, int height,
                       cudaStream_t stream);

// Performs Non-Maximum Suppression (NMS) along the quantized gradient normal
// followed by double-threshold local hysteresis classification in shared memory.
// Also accumulates edge pixel count atomically into `d_edge_count`.
void LaunchNonMaxSuppression(const float* d_grad_mag,
                             const uint8_t* d_grad_dir, uint8_t* d_edges_out,
                             unsigned int* d_edge_count, int width, int height,
                             float low_thresh, float high_thresh,
                             cudaStream_t stream);

// Applies an edge-preserving 7x7 Bilateral Filter on RGB888 using shared-memory
// pixel tiles and __constant__ spatial Gaussian weights.
void LaunchBilateralFilter(const uint8_t* d_rgb_in, uint8_t* d_rgb_out,
                           int width, int height, float sigma_r,
                           cudaStream_t stream);

// Enhances local micro-contrast using the bilateral base layer and applies
// exposure + ACES filmic HDR tone mapping + sRGB gamma correction.
void LaunchLocalContrastAcesHdr(const uint8_t* d_rgb_in,
                                const uint8_t* d_bilateral_base,
                                uint8_t* d_rgb_out, int width, int height,
                                float exposure, float detail_boost,
                                cudaStream_t stream);

// Composites a 2x2 visual comparison grid at half-resolution per quadrant
// (total size width x height) directly on the GPU:
//   Top-Left:     Original RGB
//   Top-Right:    Bilateral Denoised
//   Bottom-Left:  ACES Local-Contrast HDR
//   Bottom-Right: Sobel + NMS Edge Map
void LaunchComposeComparisonGrid(const uint8_t* d_orig_rgb,
                                 const uint8_t* d_bilateral_rgb,
                                 const uint8_t* d_hdr_rgb,
                                 const uint8_t* d_edges_gray,
                                 uint8_t* d_grid_rgb_out, int width, int height,
                                 cudaStream_t stream);

}  // namespace vision_flow

#endif  // VISION_FLOW_CUDA_KERNELS_H_
