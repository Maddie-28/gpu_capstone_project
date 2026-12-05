#ifndef VISION_FLOW_CPU_REFERENCE_H_
#define VISION_FLOW_CPU_REFERENCE_H_

#include <cstdint>
#include <vector>

#include "include/common.h"

namespace vision_flow {

struct CpuBenchmarkOutput {
  double elapsed_ms = 0.0;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> bilateral_rgb;
  std::vector<uint8_t> hdr_rgb;
};

// Runs a single-threaded C++ CPU reference equivalent of the GPU pipeline
// (RGB->Gray, 5x5 Gaussian, Sobel+NMS, 7x7 Bilateral, ACES HDR) for timing
// and numerical verification.
CpuBenchmarkOutput RunCpuReferencePipeline(const uint8_t* rgb_in, int width,
                                           int height,
                                           const PipelineConfig& config);

// Computes Mean Absolute Error (0..255 scale) between two single-channel maps.
double ComputeMae(const uint8_t* a, const uint8_t* b, int width, int height,
                  int channels);

// Computes Peak Signal-to-Noise Ratio (dB) between two 8-bit images.
double ComputePsnrDb(const uint8_t* a, const uint8_t* b, int width, int height,
                     int channels);

}  // namespace vision_flow

#endif  // VISION_FLOW_CPU_REFERENCE_H_
