#ifndef VISION_FLOW_COMMON_H_
#define VISION_FLOW_COMMON_H_

#include <cuda_runtime.h>
#include <nppdefs.h>

#include <cstdio>
#include <cstdlib>
#include <string>

// Checks a CUDA Runtime API call and aborts with diagnostics on failure.
#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
      std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__,       \
                   __LINE__, cudaGetErrorString(err__),                      \
                   static_cast<int>(err__));                                 \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

// Checks an NVIDIA Performance Primitives (NPP) API call on failure.
#define NPP_CHECK(call)                                                      \
  do {                                                                       \
    NppStatus status__ = (call);                                             \
    if (status__ != NPP_SUCCESS) {                                           \
      std::fprintf(stderr, "NPP error at %s:%d: status=%d\n", __FILE__,      \
                   __LINE__, static_cast<int>(status__));                    \
      std::exit(EXIT_FAILURE);                                               \
    }                                                                        \
  } while (0)

namespace vision_flow {

// Processing stages supported by the pipeline.
enum class PipelineMode {
  kEdge,     // NPP Gray+Gauss + Custom Sobel + NMS Edge Detection
  kDenoise,  // Custom Shared-Memory Bilateral Denoising
  kHdr,      // Local Contrast Enhancement + ACES Filmic Tone Mapping
  kAll       // All stages + 2x2 Comparison Composite
};

// Command-line configuration for batch and single-image execution.
struct PipelineConfig {
  std::string input_file;
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  std::string csv_path = "results/benchmark_metrics.csv";
  PipelineMode mode = PipelineMode::kAll;
  int num_streams = 4;
  bool benchmark_cpu = false;
  bool save_stages = false;

  // Algorithm parameters.
  int bilateral_radius = 3;
  float bilateral_sigma_s = 3.0f;
  float bilateral_sigma_r = 28.0f;
  float edge_low_thresh = 25.0f;
  float edge_high_thresh = 70.0f;
  float hdr_exposure = 1.25f;
  float hdr_detail_boost = 1.65f;
};

// Per-image profiling, verification, and quality metrics.
struct ImageMetrics {
  std::string filename;
  int width = 0;
  int height = 0;
  int source_channels = 0;
  double megapixels = 0.0;

  // GPU timings (milliseconds via cudaEvent_t).
  float h2d_ms = 0.0f;
  float npp_ms = 0.0f;
  float custom_kernels_ms = 0.0f;
  float d2h_ms = 0.0f;
  float total_gpu_ms = 0.0f;
  double gpu_throughput_mpps = 0.0;

  // Optional CPU reference comparison.
  double cpu_ms = 0.0;
  double speedup = 0.0;
  double mae_edge_vs_cpu = 0.0;
  double psnr_bilateral_db = 0.0;

  // Image statistics from NPP & custom kernels.
  double mean_luma = 0.0;
  double std_luma = 0.0;
  double edge_density_pct = 0.0;
};

// Converts PipelineMode enum to a human-readable lowercase identifier.
inline const char* PipelineModeToString(PipelineMode mode) {
  switch (mode) {
    case PipelineMode::kEdge:
      return "edge";
    case PipelineMode::kDenoise:
      return "denoise";
    case PipelineMode::kHdr:
      return "hdr";
    case PipelineMode::kAll:
      return "all";
  }
  return "all";
}

}  // namespace vision_flow

#endif  // VISION_FLOW_COMMON_H_
