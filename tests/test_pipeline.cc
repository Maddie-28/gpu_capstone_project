#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "include/batch_processor.h"
#include "include/common.h"
#include "include/cpu_reference.h"
#include "include/image_io.h"

namespace {

// Generates a deterministic 256x256 checkerboard + gradient test image.
std::vector<uint8_t> MakeSyntheticTestRgb(int width, int height) {
  std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const bool high = ((x / 32) + (y / 32)) % 2 == 0;
      const uint8_t base = high ? 210 : 45;
      const size_t idx = (static_cast<size_t>(y) * width + x) * 3;
      rgb[idx + 0] = base;
      rgb[idx + 1] = static_cast<uint8_t>((base + (x % 64)) & 0xFF);
      rgb[idx + 2] = static_cast<uint8_t>((255 - base));
    }
  }
  return rgb;
}

}  // namespace

int main() {
  vision_flow::ImageLibraryGuard image_guard;
  vision_flow::PrintGpuDeviceInfo();

  const std::string test_in = "/tmp/vision_flow_unit_test_in.png";
  const std::string test_out_dir = "/tmp/vision_flow_unit_test_out";
  const int kWidth = 256;
  const int kHeight = 256;

  const std::vector<uint8_t> rgb = MakeSyntheticTestRgb(kWidth, kHeight);
  if (!vision_flow::SaveImageRgb(test_in, kWidth, kHeight, rgb.data())) {
    std::fprintf(stderr, "TEST FAIL: could not write synthetic test image\n");
    return 1;
  }

  vision_flow::PipelineConfig cfg;
  cfg.input_file = test_in;
  cfg.output_dir = test_out_dir;
  cfg.csv_path = test_out_dir + "/metrics.csv";
  cfg.mode = vision_flow::PipelineMode::kAll;
  cfg.num_streams = 2;
  cfg.benchmark_cpu = true;

  std::vector<vision_flow::ImageMetrics> metrics;
  double wall_ms = 0.0;
  if (!vision_flow::RunBatchPipeline(cfg, &metrics, &wall_ms)) {
    std::fprintf(stderr, "TEST FAIL: RunBatchPipeline returned false\n");
    return 1;
  }

  assert(metrics.size() == 1);
  const auto& m = metrics[0];
  std::printf("Unit Test Verification:\n");
  std::printf("  PSNR (GPU Bilateral vs CPU) : %.2f dB\n", m.psnr_bilateral_db);
  std::printf("  MAE  (GPU Edge vs CPU)      : %.4f\n", m.mae_edge_vs_cpu);
  std::printf("  Edge Density                : %.2f%%\n", m.edge_density_pct);
  std::printf("  Mean Luma / StdDev (NPP)    : %.2f / %.2f\n", m.mean_luma,
              m.std_luma);

  if (m.psnr_bilateral_db < 45.0) {
    std::fprintf(stderr, "TEST FAIL: Bilateral PSNR too low (%.2f dB)\n",
                 m.psnr_bilateral_db);
    return 1;
  }
  if (m.edge_density_pct <= 0.5 || m.edge_density_pct >= 25.0) {
    std::fprintf(stderr, "TEST FAIL: Unexpected edge density %.2f%%\n",
                 m.edge_density_pct);
    return 1;
  }

  std::printf("ALL UNIT TESTS PASSED.\n");
  return 0;
}
