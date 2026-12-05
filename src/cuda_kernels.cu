#include "include/cuda_kernels.h"

#include <cmath>

#include "include/common.h"

namespace vision_flow {

namespace {

constexpr int kBlockDim = 16;
constexpr int kSobelHalo = 1;
constexpr int kSobelTileDim = kBlockDim + 2 * kSobelHalo;  // 18

constexpr int kBilateralRadius = 3;
constexpr int kBilateralDiam = 2 * kBilateralRadius + 1;  // 7
constexpr int kBilateralTileDim =
    kBlockDim + 2 * kBilateralRadius;  // 22

__constant__ float d_bilateral_spatial[kBilateralDiam * kBilateralDiam];

__device__ __forceinline__ float Clamp01(float v) {
  return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ uint8_t FloatToU8(float v) {
  return static_cast<uint8_t>(fminf(fmaxf(v + 0.5f, 0.0f), 255.0f));
}

// Kernel 1: Shared-memory tiled Sobel gradient magnitude & quantized direction.
__global__ void SobelGradientKernel(const uint8_t* __restrict__ d_gray,
                                    float* __restrict__ d_grad_mag,
                                    uint8_t* __restrict__ d_grad_dir, int width,
                                    int height) {
  __shared__ uint8_t tile[kSobelTileDim][kSobelTileDim];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kBlockDim + tx;

  const int origin_x = static_cast<int>(blockIdx.x) * kBlockDim - kSobelHalo;
  const int origin_y = static_cast<int>(blockIdx.y) * kBlockDim - kSobelHalo;

  for (int idx = tid; idx < kSobelTileDim * kSobelTileDim;
       idx += kBlockDim * kBlockDim) {
    const int sy = idx / kSobelTileDim;
    const int sx = idx % kSobelTileDim;
    const int gx = min(max(origin_x + sx, 0), width - 1);
    const int gy = min(max(origin_y + sy, 0), height - 1);
    tile[sy][sx] = d_gray[gy * width + gx];
  }
  __syncthreads();

  const int x = static_cast<int>(blockIdx.x) * kBlockDim + tx;
  const int y = static_cast<int>(blockIdx.y) * kBlockDim + ty;
  if (x >= width || y >= height) {
    return;
  }

  const int sx = tx + kSobelHalo;
  const int sy = ty + kSobelHalo;

  const float tl = static_cast<float>(tile[sy - 1][sx - 1]);
  const float tc = static_cast<float>(tile[sy - 1][sx]);
  const float tr = static_cast<float>(tile[sy - 1][sx + 1]);
  const float ml = static_cast<float>(tile[sy][sx - 1]);
  const float mr = static_cast<float>(tile[sy][sx + 1]);
  const float bl = static_cast<float>(tile[sy + 1][sx - 1]);
  const float bc = static_cast<float>(tile[sy + 1][sx]);
  const float br = static_cast<float>(tile[sy + 1][sx + 1]);

  const float gx = (-tl - 2.0f * ml - bl) + (tr + 2.0f * mr + br);
  const float gy = (-tl - 2.0f * tc - tr) + (bl + 2.0f * bc + br);

  const int out_idx = y * width + x;
  d_grad_mag[out_idx] = hypotf(gx, gy);

  // Quantize orientation into 4 sectors: 0 (0 deg), 1 (45), 2 (90), 3 (135).
  float angle = atan2f(gy, gx) * 57.2957795f;
  if (angle < 0.0f) {
    angle += 180.0f;
  }
  uint8_t dir = 0;
  if (angle >= 22.5f && angle < 67.5f) {
    dir = 1;
  } else if (angle >= 67.5f && angle < 112.5f) {
    dir = 2;
  } else if (angle >= 112.5f && angle < 157.5f) {
    dir = 3;
  }
  d_grad_dir[out_idx] = dir;
}

// Kernel 2: Shared-memory Non-Maximum Suppression + local hysteresis + atomic
// block-reduced edge counting.
__global__ void NonMaxSuppressionKernel(const float* __restrict__ d_grad_mag,
                                        const uint8_t* __restrict__ d_grad_dir,
                                        uint8_t* __restrict__ d_edges_out,
                                        unsigned int* __restrict__ d_edge_count,
                                        int width, int height, float low_thresh,
                                        float high_thresh) {
  __shared__ float mag_tile[kSobelTileDim][kSobelTileDim];
  __shared__ unsigned int block_edge_sum;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kBlockDim + tx;

  if (tid == 0) {
    block_edge_sum = 0;
  }

  const int origin_x = static_cast<int>(blockIdx.x) * kBlockDim - kSobelHalo;
  const int origin_y = static_cast<int>(blockIdx.y) * kBlockDim - kSobelHalo;

  for (int idx = tid; idx < kSobelTileDim * kSobelTileDim;
       idx += kBlockDim * kBlockDim) {
    const int sy = idx / kSobelTileDim;
    const int sx = idx % kSobelTileDim;
    const int gx = origin_x + sx;
    const int gy = origin_y + sy;
    if (gx >= 0 && gx < width && gy >= 0 && gy < height) {
      mag_tile[sy][sx] = d_grad_mag[gy * width + gx];
    } else {
      mag_tile[sy][sx] = 0.0f;
    }
  }
  __syncthreads();

  const int x = static_cast<int>(blockIdx.x) * kBlockDim + tx;
  const int y = static_cast<int>(blockIdx.y) * kBlockDim + ty;

  uint8_t edge_val = 0;
  if (x < width && y < height) {
    const int sx = tx + kSobelHalo;
    const int sy = ty + kSobelHalo;
    const int out_idx = y * width + x;

    const float center = mag_tile[sy][sx];
    const uint8_t dir = d_grad_dir[out_idx];

    float n1 = 0.0f;
    float n2 = 0.0f;
    if (dir == 0) {
      n1 = mag_tile[sy][sx - 1];
      n2 = mag_tile[sy][sx + 1];
    } else if (dir == 1) {
      n1 = mag_tile[sy - 1][sx + 1];
      n2 = mag_tile[sy + 1][sx - 1];
    } else if (dir == 2) {
      n1 = mag_tile[sy - 1][sx];
      n2 = mag_tile[sy + 1][sx];
    } else {
      n1 = mag_tile[sy - 1][sx - 1];
      n2 = mag_tile[sy + 1][sx + 1];
    }

    if (center >= n1 && center >= n2) {
      if (center >= high_thresh) {
        edge_val = 255;
      } else if (center >= low_thresh) {
        // Local 3x3 hysteresis check against strong-edge neighbors.
        bool connected_to_strong = false;
        for (int dy = -1; dy <= 1; ++dy) {
          for (int dx = -1; dx <= 1; ++dx) {
            if (mag_tile[sy + dy][sx + dx] >= high_thresh) {
              connected_to_strong = true;
            }
          }
        }
        if (connected_to_strong) {
          edge_val = 255;
        }
      }
    }
    d_edges_out[out_idx] = edge_val;
  }

  // Warp-level ballot reduction before single shared atomic, then one global
  // atomic per block.
  const unsigned int active_mask = __activemask();
  const unsigned int ballot = __ballot_sync(active_mask, edge_val > 0);
  const int lane_id = tid & 31;
  if (lane_id == 0) {
    atomicAdd(&block_edge_sum, static_cast<unsigned int>(__popc(ballot)));
  }
  __syncthreads();

  if (tid == 0 && block_edge_sum > 0) {
    atomicAdd(d_edge_count, block_edge_sum);
  }
}

// Kernel 3: Shared-memory 7x7 Bilateral Filter on RGB888 using __constant__
// spatial Gaussian LUT.
__global__ void BilateralFilterSharedKernel(const uint8_t* __restrict__ d_rgb_in,
                                            uint8_t* __restrict__ d_rgb_out,
                                            int width, int height,
                                            float inv_two_sigma_r_sq) {
  __shared__ uint8_t s_r[kBilateralTileDim][kBilateralTileDim];
  __shared__ uint8_t s_g[kBilateralTileDim][kBilateralTileDim];
  __shared__ uint8_t s_b[kBilateralTileDim][kBilateralTileDim];

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int tid = ty * kBlockDim + tx;

  const int origin_x =
      static_cast<int>(blockIdx.x) * kBlockDim - kBilateralRadius;
  const int origin_y =
      static_cast<int>(blockIdx.y) * kBlockDim - kBilateralRadius;

  for (int idx = tid; idx < kBilateralTileDim * kBilateralTileDim;
       idx += kBlockDim * kBlockDim) {
    const int sy = idx / kBilateralTileDim;
    const int sx = idx % kBilateralTileDim;
    const int gx = min(max(origin_x + sx, 0), width - 1);
    const int gy = min(max(origin_y + sy, 0), height - 1);
    const int p_idx = (gy * width + gx) * 3;
    s_r[sy][sx] = d_rgb_in[p_idx + 0];
    s_g[sy][sx] = d_rgb_in[p_idx + 1];
    s_b[sy][sx] = d_rgb_in[p_idx + 2];
  }
  __syncthreads();

  const int x = static_cast<int>(blockIdx.x) * kBlockDim + tx;
  const int y = static_cast<int>(blockIdx.y) * kBlockDim + ty;
  if (x >= width || y >= height) {
    return;
  }

  const int cx = tx + kBilateralRadius;
  const int cy = ty + kBilateralRadius;
  const float cr = static_cast<float>(s_r[cy][cx]);
  const float cg = static_cast<float>(s_g[cy][cx]);
  const float cb = static_cast<float>(s_b[cy][cx]);

  float sum_r = 0.0f;
  float sum_g = 0.0f;
  float sum_b = 0.0f;
  float sum_w = 0.0f;

  int k_idx = 0;
  for (int dy = -kBilateralRadius; dy <= kBilateralRadius; ++dy) {
    for (int dx = -kBilateralRadius; dx <= kBilateralRadius; ++dx) {
      const float nr = static_cast<float>(s_r[cy + dy][cx + dx]);
      const float ng = static_cast<float>(s_g[cy + dy][cx + dx]);
      const float nb = static_cast<float>(s_b[cy + dy][cx + dx]);

      const float dr = nr - cr;
      const float dg = ng - cg;
      const float db = nb - cb;
      const float color_dist_sq = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);

      const float w = d_bilateral_spatial[k_idx++] *
                      __expf(-color_dist_sq * inv_two_sigma_r_sq);
      sum_r += w * nr;
      sum_g += w * ng;
      sum_b += w * nb;
      sum_w += w;
    }
  }

  const float inv_w = 1.0f / fmaxf(sum_w, 1e-6f);
  const int out_idx = (y * width + x) * 3;
  d_rgb_out[out_idx + 0] = FloatToU8(sum_r * inv_w);
  d_rgb_out[out_idx + 1] = FloatToU8(sum_g * inv_w);
  d_rgb_out[out_idx + 2] = FloatToU8(sum_b * inv_w);
}

// Kernel 4: Local micro-contrast detail boost + ACES filmic HDR tone mapping.
__global__ void LocalContrastAcesHdrKernel(
    const uint8_t* __restrict__ d_rgb_in,
    const uint8_t* __restrict__ d_bilateral_base,
    uint8_t* __restrict__ d_rgb_out, int num_pixels, float exposure,
    float detail_boost) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_pixels) {
    return;
  }

  const int p = idx * 3;
  constexpr float kInv255 = 1.0f / 255.0f;

  float ch[3];
  for (int c = 0; c < 3; ++c) {
    const float orig = static_cast<float>(d_rgb_in[p + c]) * kInv255;
    const float base = static_cast<float>(d_bilateral_base[p + c]) * kInv255;
    const float detail = orig - base;
    const float boosted = Clamp01(base + detail_boost * detail);

    // sRGB -> Linear -> Exposure -> ACES Filmic Curve -> sRGB Gamma.
    const float linear = __powf(boosted, 2.2f) * exposure;
    const float aces =
        Clamp01((linear * (2.51f * linear + 0.03f)) /
                (linear * (2.43f * linear + 0.59f) + 0.14f));
    ch[c] = __powf(aces, 1.0f / 2.2f);
  }

  d_rgb_out[p + 0] = FloatToU8(ch[0] * 255.0f);
  d_rgb_out[p + 1] = FloatToU8(ch[1] * 255.0f);
  d_rgb_out[p + 2] = FloatToU8(ch[2] * 255.0f);
}

// Kernel 5: GPU 2x2 visual comparison composite generator.
__global__ void ComposeComparisonGridKernel(
    const uint8_t* __restrict__ d_orig_rgb,
    const uint8_t* __restrict__ d_bilateral_rgb,
    const uint8_t* __restrict__ d_hdr_rgb,
    const uint8_t* __restrict__ d_edges_gray,
    uint8_t* __restrict__ d_grid_rgb_out, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  const int half_w = width / 2;
  const int half_h = height / 2;
  const int out_idx = (y * width + x) * 3;

  // Draw crisp 2-pixel divider cross between quadrants.
  if (abs(x - half_w) <= 1 || abs(y - half_h) <= 1) {
    d_grid_rgb_out[out_idx + 0] = 24;
    d_grid_rgb_out[out_idx + 1] = 220;
    d_grid_rgb_out[out_idx + 2] = 180;
    return;
  }

  const bool right = (x >= half_w);
  const bool bottom = (y >= half_h);
  const int qx = right ? (x - half_w) : x;
  const int qy = bottom ? (y - half_h) : y;

  // 2x downsampling via nearest/2x2 box mapping back to full image coords.
  const int sx = min(qx * 2, width - 2);
  const int sy = min(qy * 2, height - 2);

  if (!right && !bottom) {
    // Top-Left: Original RGB (2x2 average).
    const int p0 = (sy * width + sx) * 3;
    const int p1 = (sy * width + sx + 1) * 3;
    const int p2 = ((sy + 1) * width + sx) * 3;
    const int p3 = ((sy + 1) * width + sx + 1) * 3;
    for (int c = 0; c < 3; ++c) {
      const int avg = (d_orig_rgb[p0 + c] + d_orig_rgb[p1 + c] +
                       d_orig_rgb[p2 + c] + d_orig_rgb[p3 + c]) >>
                      2;
      d_grid_rgb_out[out_idx + c] = static_cast<uint8_t>(avg);
    }
  } else if (right && !bottom) {
    // Top-Right: Bilateral Denoised.
    const int p0 = (sy * width + sx) * 3;
    const int p1 = (sy * width + sx + 1) * 3;
    const int p2 = ((sy + 1) * width + sx) * 3;
    const int p3 = ((sy + 1) * width + sx + 1) * 3;
    for (int c = 0; c < 3; ++c) {
      const int avg = (d_bilateral_rgb[p0 + c] + d_bilateral_rgb[p1 + c] +
                       d_bilateral_rgb[p2 + c] + d_bilateral_rgb[p3 + c]) >>
                      2;
      d_grid_rgb_out[out_idx + c] = static_cast<uint8_t>(avg);
    }
  } else if (!right && bottom) {
    // Bottom-Left: Local Contrast + ACES HDR.
    const int p0 = (sy * width + sx) * 3;
    const int p1 = (sy * width + sx + 1) * 3;
    const int p2 = ((sy + 1) * width + sx) * 3;
    const int p3 = ((sy + 1) * width + sx + 1) * 3;
    for (int c = 0; c < 3; ++c) {
      const int avg = (d_hdr_rgb[p0 + c] + d_hdr_rgb[p1 + c] +
                       d_hdr_rgb[p2 + c] + d_hdr_rgb[p3 + c]) >>
                      2;
      d_grid_rgb_out[out_idx + c] = static_cast<uint8_t>(avg);
    }
  } else {
    // Bottom-Right: Sobel + NMS Edge Map (take max in 2x2 so thin 1px edges
    // remain crisp after downsampling).
    const uint8_t e0 = d_edges_gray[sy * width + sx];
    const uint8_t e1 = d_edges_gray[sy * width + sx + 1];
    const uint8_t e2 = d_edges_gray[(sy + 1) * width + sx];
    const uint8_t e3 = d_edges_gray[(sy + 1) * width + sx + 1];
    const uint8_t emax = max(max(e0, e1), max(e2, e3));
    d_grid_rgb_out[out_idx + 0] = emax;
    d_grid_rgb_out[out_idx + 1] = emax;
    d_grid_rgb_out[out_idx + 2] = emax;
  }
}

}  // namespace

void InitCudaKernelConstants(float bilateral_sigma_s) {
  float spatial[kBilateralDiam * kBilateralDiam];
  const float inv_two_sigma_s_sq =
      1.0f / (2.0f * bilateral_sigma_s * bilateral_sigma_s);
  int idx = 0;
  for (int dy = -kBilateralRadius; dy <= kBilateralRadius; ++dy) {
    for (int dx = -kBilateralRadius; dx <= kBilateralRadius; ++dx) {
      const float dist_sq = static_cast<float>(dx * dx + dy * dy);
      spatial[idx++] = std::exp(-dist_sq * inv_two_sigma_s_sq);
    }
  }
  CUDA_CHECK(cudaMemcpyToSymbol(d_bilateral_spatial, spatial, sizeof(spatial)));
}

void LaunchSobelGradient(const uint8_t* d_gray, float* d_grad_mag,
                       uint8_t* d_grad_dir, int width, int height,
                       cudaStream_t stream) {
  const dim3 block(kBlockDim, kBlockDim);
  const dim3 grid((width + kBlockDim - 1) / kBlockDim,
                  (height + kBlockDim - 1) / kBlockDim);
  SobelGradientKernel<<<grid, block, 0, stream>>>(d_gray, d_grad_mag,
                                                  d_grad_dir, width, height);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchNonMaxSuppression(const float* d_grad_mag,
                             const uint8_t* d_grad_dir, uint8_t* d_edges_out,
                             unsigned int* d_edge_count, int width, int height,
                             float low_thresh, float high_thresh,
                             cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(d_edge_count, 0, sizeof(unsigned int), stream));
  const dim3 block(kBlockDim, kBlockDim);
  const dim3 grid((width + kBlockDim - 1) / kBlockDim,
                  (height + kBlockDim - 1) / kBlockDim);
  NonMaxSuppressionKernel<<<grid, block, 0, stream>>>(
      d_grad_mag, d_grad_dir, d_edges_out, d_edge_count, width, height,
      low_thresh, high_thresh);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchBilateralFilter(const uint8_t* d_rgb_in, uint8_t* d_rgb_out,
                           int width, int height, float sigma_r,
                           cudaStream_t stream) {
  const float inv_two_sigma_r_sq = 1.0f / (2.0f * sigma_r * sigma_r);
  const dim3 block(kBlockDim, kBlockDim);
  const dim3 grid((width + kBlockDim - 1) / kBlockDim,
                  (height + kBlockDim - 1) / kBlockDim);
  BilateralFilterSharedKernel<<<grid, block, 0, stream>>>(
      d_rgb_in, d_rgb_out, width, height, inv_two_sigma_r_sq);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchLocalContrastAcesHdr(const uint8_t* d_rgb_in,
                                const uint8_t* d_bilateral_base,
                                uint8_t* d_rgb_out, int width, int height,
                                float exposure, float detail_boost,
                                cudaStream_t stream) {
  const int num_pixels = width * height;
  constexpr int kThreads = 256;
  const int blocks = (num_pixels + kThreads - 1) / kThreads;
  LocalContrastAcesHdrKernel<<<blocks, kThreads, 0, stream>>>(
      d_rgb_in, d_bilateral_base, d_rgb_out, num_pixels, exposure,
      detail_boost);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchComposeComparisonGrid(const uint8_t* d_orig_rgb,
                                 const uint8_t* d_bilateral_rgb,
                                 const uint8_t* d_hdr_rgb,
                                 const uint8_t* d_edges_gray,
                                 uint8_t* d_grid_rgb_out, int width, int height,
                                 cudaStream_t stream) {
  const dim3 block(kBlockDim, kBlockDim);
  const dim3 grid((width + kBlockDim - 1) / kBlockDim,
                  (height + kBlockDim - 1) / kBlockDim);
  ComposeComparisonGridKernel<<<grid, block, 0, stream>>>(
      d_orig_rgb, d_bilateral_rgb, d_hdr_rgb, d_edges_gray, d_grid_rgb_out,
      width, height);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace vision_flow
