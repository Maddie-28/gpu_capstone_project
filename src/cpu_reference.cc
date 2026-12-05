#include "include/cpu_reference.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace vision_flow {

namespace {

inline int ClampInt(int v, int lo, int hi) {
  return std::max(lo, std::min(v, hi));
}

inline float Clamp01(float v) { return std::max(0.0f, std::min(v, 1.0f)); }

inline uint8_t FloatToU8(float v) {
  return static_cast<uint8_t>(std::max(0.0f, std::min(v + 0.5f, 255.0f)));
}

void CpuRgbToGray(const uint8_t* rgb, int width, int height,
                  std::vector<uint8_t>* gray) {
  const size_t n = static_cast<size_t>(width) * height;
  gray->resize(n);
  for (size_t i = 0; i < n; ++i) {
    const float r = static_cast<float>(rgb[i * 3 + 0]);
    const float g = static_cast<float>(rgb[i * 3 + 1]);
    const float b = static_cast<float>(rgb[i * 3 + 2]);
    (*gray)[i] = FloatToU8(0.299f * r + 0.587f * g + 0.114f * b);
  }
}

void CpuGauss5x5(const std::vector<uint8_t>& src, int width, int height,
                 std::vector<uint8_t>* dst) {
  static constexpr int kWeights[5][5] = {
      {1, 4, 6, 4, 1},
      {4, 16, 24, 16, 4},
      {6, 24, 36, 24, 6},
      {4, 16, 24, 16, 4},
      {1, 4, 6, 4, 1},
  };
  dst->resize(src.size());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int sum = 0;
      for (int dy = -2; dy <= 2; ++dy) {
        const int sy = ClampInt(y + dy, 0, height - 1);
        for (int dx = -2; dx <= 2; ++dx) {
          const int sx = ClampInt(x + dx, 0, width - 1);
          sum += src[sy * width + sx] * kWeights[dy + 2][dx + 2];
        }
      }
      (*dst)[y * width + x] = static_cast<uint8_t>((sum + 128) >> 8);
    }
  }
}

void CpuSobelAndNms(const std::vector<uint8_t>& gray, int width, int height,
                    float low_thresh, float high_thresh,
                    std::vector<uint8_t>* edges_out) {
  const size_t n = static_cast<size_t>(width) * height;
  std::vector<float> mag(n, 0.0f);
  std::vector<uint8_t> dir(n, 0);

  for (int y = 0; y < height; ++y) {
    const int ym = ClampInt(y - 1, 0, height - 1);
    const int yp = ClampInt(y + 1, 0, height - 1);
    for (int x = 0; x < width; ++x) {
      const int xm = ClampInt(x - 1, 0, width - 1);
      const int xp = ClampInt(x + 1, 0, width - 1);

      const float tl = gray[ym * width + xm];
      const float tc = gray[ym * width + x];
      const float tr = gray[ym * width + xp];
      const float ml = gray[y * width + xm];
      const float mr = gray[y * width + xp];
      const float bl = gray[yp * width + xm];
      const float bc = gray[yp * width + x];
      const float br = gray[yp * width + xp];

      const float gx = (-tl - 2.0f * ml - bl) + (tr + 2.0f * mr + br);
      const float gy = (-tl - 2.0f * tc - tr) + (bl + 2.0f * bc + br);
      mag[y * width + x] = std::hypot(gx, gy);

      float angle = std::atan2(gy, gx) * 57.2957795f;
      if (angle < 0.0f) {
        angle += 180.0f;
      }
      uint8_t d = 0;
      if (angle >= 22.5f && angle < 67.5f) {
        d = 1;
      } else if (angle >= 67.5f && angle < 112.5f) {
        d = 2;
      } else if (angle >= 112.5f && angle < 157.5f) {
        d = 3;
      }
      dir[y * width + x] = d;
    }
  }

  edges_out->assign(n, 0);
  auto mag_at = [&](int x, int y) -> float {
    if (x < 0 || x >= width || y < 0 || y >= height) {
      return 0.0f;
    }
    return mag[y * width + x];
  };

  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const float center = mag[y * width + x];
      const uint8_t d = dir[y * width + x];
      float n1 = 0.0f;
      float n2 = 0.0f;
      if (d == 0) {
        n1 = mag_at(x - 1, y);
        n2 = mag_at(x + 1, y);
      } else if (d == 1) {
        n1 = mag_at(x + 1, y - 1);
        n2 = mag_at(x - 1, y + 1);
      } else if (d == 2) {
        n1 = mag_at(x, y - 1);
        n2 = mag_at(x, y + 1);
      } else {
        n1 = mag_at(x - 1, y - 1);
        n2 = mag_at(x + 1, y + 1);
      }
      if (center >= n1 && center >= n2) {
        if (center >= high_thresh) {
          (*edges_out)[y * width + x] = 255;
        } else if (center >= low_thresh) {
          bool strong_neighbor = false;
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              if (mag_at(x + dx, y + dy) >= high_thresh) {
                strong_neighbor = true;
              }
            }
          }
          if (strong_neighbor) {
            (*edges_out)[y * width + x] = 255;
          }
        }
      }
    }
  }
}

void CpuBilateral7x7(const uint8_t* rgb_in, int width, int height,
                     float sigma_s, float sigma_r,
                     std::vector<uint8_t>* rgb_out) {
  constexpr int kR = 3;
  constexpr int kD = 2 * kR + 1;
  float spatial[kD * kD];
  const float inv_2ss = 1.0f / (2.0f * sigma_s * sigma_s);
  const float inv_2sr = 1.0f / (2.0f * sigma_r * sigma_r);
  int idx = 0;
  for (int dy = -kR; dy <= kR; ++dy) {
    for (int dx = -kR; dx <= kR; ++dx) {
      spatial[idx++] = std::exp(-static_cast<float>(dx * dx + dy * dy) * inv_2ss);
    }
  }

  rgb_out->resize(static_cast<size_t>(width) * height * 3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const int c_idx = (y * width + x) * 3;
      const float cr = rgb_in[c_idx + 0];
      const float cg = rgb_in[c_idx + 1];
      const float cb = rgb_in[c_idx + 2];

      float sr = 0.0f;
      float sg = 0.0f;
      float sb = 0.0f;
      float sw = 0.0f;
      int k = 0;
      for (int dy = -kR; dy <= kR; ++dy) {
        const int sy = ClampInt(y + dy, 0, height - 1);
        for (int dx = -kR; dx <= kR; ++dx) {
          const int sx = ClampInt(x + dx, 0, width - 1);
          const int p_idx = (sy * width + sx) * 3;
          const float nr = rgb_in[p_idx + 0];
          const float ng = rgb_in[p_idx + 1];
          const float nb = rgb_in[p_idx + 2];

          const float dr = nr - cr;
          const float dg = ng - cg;
          const float db = nb - cb;
          const float dist_sq = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
          const float w = spatial[k++] * std::exp(-dist_sq * inv_2sr);
          sr += w * nr;
          sg += w * ng;
          sb += w * nb;
          sw += w;
        }
      }
      const float inv_w = 1.0f / std::max(sw, 1e-6f);
      (*rgb_out)[c_idx + 0] = FloatToU8(sr * inv_w);
      (*rgb_out)[c_idx + 1] = FloatToU8(sg * inv_w);
      (*rgb_out)[c_idx + 2] = FloatToU8(sb * inv_w);
    }
  }
}

void CpuAcesHdr(const uint8_t* rgb_in, const std::vector<uint8_t>& base_rgb,
                int width, int height, float exposure, float detail_boost,
                std::vector<uint8_t>* rgb_out) {
  const size_t num_pixels = static_cast<size_t>(width) * height;
  rgb_out->resize(num_pixels * 3);
  constexpr float kInv255 = 1.0f / 255.0f;
  for (size_t i = 0; i < num_pixels * 3; ++i) {
    const float orig = static_cast<float>(rgb_in[i]) * kInv255;
    const float base = static_cast<float>(base_rgb[i]) * kInv255;
    const float boosted = Clamp01(base + detail_boost * (orig - base));
    const float linear = std::pow(boosted, 2.2f) * exposure;
    const float aces = Clamp01((linear * (2.51f * linear + 0.03f)) /
                               (linear * (2.43f * linear + 0.59f) + 0.14f));
    (*rgb_out)[i] = FloatToU8(std::pow(aces, 1.0f / 2.2f) * 255.0f);
  }
}

}  // namespace

CpuBenchmarkOutput RunCpuReferencePipeline(const uint8_t* rgb_in, int width,
                                           int height,
                                           const PipelineConfig& config) {
  CpuBenchmarkOutput out;
  const auto t0 = std::chrono::steady_clock::now();

  if (config.mode == PipelineMode::kEdge || config.mode == PipelineMode::kAll) {
    std::vector<uint8_t> gray;
    std::vector<uint8_t> blurred;
    CpuRgbToGray(rgb_in, width, height, &gray);
    CpuGauss5x5(gray, width, height, &blurred);
    CpuSobelAndNms(blurred, width, height, config.edge_low_thresh,
                   config.edge_high_thresh, &out.edges);
  }

  if (config.mode == PipelineMode::kDenoise ||
      config.mode == PipelineMode::kHdr || config.mode == PipelineMode::kAll) {
    CpuBilateral7x7(rgb_in, width, height, config.bilateral_sigma_s,
                    config.bilateral_sigma_r, &out.bilateral_rgb);
  }

  if (config.mode == PipelineMode::kHdr || config.mode == PipelineMode::kAll) {
    CpuAcesHdr(rgb_in, out.bilateral_rgb, width, height, config.hdr_exposure,
               config.hdr_detail_boost, &out.hdr_rgb);
  }

  const auto t1 = std::chrono::steady_clock::now();
  out.elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return out;
}

double ComputeMae(const uint8_t* a, const uint8_t* b, int width, int height,
                  int channels) {
  const size_t total = static_cast<size_t>(width) * height * channels;
  if (total == 0) {
    return 0.0;
  }
  double sum_abs = 0.0;
  for (size_t i = 0; i < total; ++i) {
    sum_abs += std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
  }
  return sum_abs / static_cast<double>(total);
}

double ComputePsnrDb(const uint8_t* a, const uint8_t* b, int width, int height,
                     int channels) {
  const size_t total = static_cast<size_t>(width) * height * channels;
  if (total == 0) {
    return 0.0;
  }
  double mse = 0.0;
  for (size_t i = 0; i < total; ++i) {
    const double diff = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    mse += diff * diff;
  }
  mse /= static_cast<double>(total);
  if (mse < 1e-9) {
    return 99.99;
  }
  return 10.0 * std::log10((255.0 * 255.0) / mse);
}

}  // namespace vision_flow
