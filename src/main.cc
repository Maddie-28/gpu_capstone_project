#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "include/batch_processor.h"
#include "include/common.h"
#include "include/image_io.h"

namespace {

void PrintUsage(const char* prog) {
  std::printf(
      "CUDA VisionFlow: Multi-Stage GPU Image Processing & HDR Pipeline\n"
      "Usage: %s [OPTIONS]\n\n"
      "Input/Output Options:\n"
      "  --input=<file>         Process a single input image file\n"
      "  --input_dir=<dir>      Process all images in directory "
      "(default: data/input)\n"
      "  --output_dir=<dir>     Directory for processed PNGs "
      "(default: data/output)\n"
      "  --csv=<path>           Output CSV metrics path "
      "(default: results/benchmark_metrics.csv)\n\n"
      "Pipeline Options:\n"
      "  --mode=<mode>          edge | denoise | hdr | all (default: all)\n"
      "  --streams=<N>          Concurrent CUDA streams for batching "
      "(default: 4)\n"
      "  --benchmark_cpu        Run CPU reference for speedup & PSNR/MAE "
      "verification\n"
      "  --save_stages          Save intermediate grayscale & Gaussian stage "
      "PNGs\n\n"
      "Algorithm Tuning:\n"
      "  --sigma_s=<float>      Bilateral spatial sigma (default: 3.0)\n"
      "  --sigma_r=<float>      Bilateral color range sigma (default: 28.0)\n"
      "  --low_thresh=<float>   NMS hysteresis low threshold (default: 25.0)\n"
      "  --high_thresh=<float>  NMS hysteresis high threshold (default: 70.0)\n"
      "  --exposure=<float>     ACES HDR exposure multiplier (default: 1.25)\n"
      "  --detail_boost=<float> Local micro-contrast boost (default: 1.65)\n"
      "  --help                 Show this help message and exit\n",
      prog);
}

bool ParseFlagValue(const char* arg, const char* prefix, std::string* out) {
  const size_t len = std::strlen(prefix);
  if (std::strncmp(arg, prefix, len) == 0) {
    *out = arg + len;
    return true;
  }
  return false;
}

bool ParseCli(int argc, char** argv, vision_flow::PipelineConfig* cfg,
              bool* show_help) {
  *show_help = false;
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    std::string val;
    if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
      *show_help = true;
      return true;
    } else if (ParseFlagValue(arg, "--input=", &val)) {
      cfg->input_file = val;
    } else if (ParseFlagValue(arg, "--input_dir=", &val)) {
      cfg->input_dir = val;
    } else if (ParseFlagValue(arg, "--output_dir=", &val)) {
      cfg->output_dir = val;
    } else if (ParseFlagValue(arg, "--csv=", &val)) {
      cfg->csv_path = val;
    } else if (ParseFlagValue(arg, "--mode=", &val)) {
      if (val == "edge") {
        cfg->mode = vision_flow::PipelineMode::kEdge;
      } else if (val == "denoise") {
        cfg->mode = vision_flow::PipelineMode::kDenoise;
      } else if (val == "hdr") {
        cfg->mode = vision_flow::PipelineMode::kHdr;
      } else if (val == "all") {
        cfg->mode = vision_flow::PipelineMode::kAll;
      } else {
        std::fprintf(stderr, "Unknown --mode value: %s\n", val.c_str());
        return false;
      }
    } else if (ParseFlagValue(arg, "--streams=", &val)) {
      cfg->num_streams = std::atoi(val.c_str());
      if (cfg->num_streams < 1) {
        std::fprintf(stderr, "--streams must be >= 1\n");
        return false;
      }
    } else if (std::strcmp(arg, "--benchmark_cpu") == 0) {
      cfg->benchmark_cpu = true;
    } else if (std::strcmp(arg, "--save_stages") == 0) {
      cfg->save_stages = true;
    } else if (ParseFlagValue(arg, "--sigma_s=", &val)) {
      cfg->bilateral_sigma_s = std::strtof(val.c_str(), nullptr);
    } else if (ParseFlagValue(arg, "--sigma_r=", &val)) {
      cfg->bilateral_sigma_r = std::strtof(val.c_str(), nullptr);
    } else if (ParseFlagValue(arg, "--low_thresh=", &val)) {
      cfg->edge_low_thresh = std::strtof(val.c_str(), nullptr);
    } else if (ParseFlagValue(arg, "--high_thresh=", &val)) {
      cfg->edge_high_thresh = std::strtof(val.c_str(), nullptr);
    } else if (ParseFlagValue(arg, "--exposure=", &val)) {
      cfg->hdr_exposure = std::strtof(val.c_str(), nullptr);
    } else if (ParseFlagValue(arg, "--detail_boost=", &val)) {
      cfg->hdr_detail_boost = std::strtof(val.c_str(), nullptr);
    } else {
      std::fprintf(stderr, "Unrecognized argument: %s\n", arg);
      return false;
    }
  }
  return true;
}

void PrintSummaryTable(const std::vector<vision_flow::ImageMetrics>& metrics,
                       double gpu_wall_ms, bool has_cpu) {
  std::printf("\n%-26s %-11s %7s %7s %8s %7s %8s %8s", "Image", "WxH",
              "H2D(ms)", "NPP(ms)", "Kern(ms)", "D2H(ms)", "GPU(ms)", "MP/s");
  if (has_cpu) {
    std::printf(" %9s %8s %8s", "CPU(ms)", "Speedup", "PSNR(dB)");
  }
  std::printf("\n");
  std::printf("%s\n", std::string(has_cpu ? 120 : 90, '-').c_str());

  double total_mp = 0.0;
  double sum_gpu_ms = 0.0;
  double sum_cpu_ms = 0.0;

  for (const auto& m : metrics) {
    char res[24];
    std::snprintf(res, sizeof(res), "%dx%d", m.width, m.height);
    std::printf("%-26s %-11s %7.3f %7.3f %8.3f %7.3f %8.3f %8.1f",
                m.filename.c_str(), res, m.h2d_ms, m.npp_ms,
                m.custom_kernels_ms, m.d2h_ms, m.total_gpu_ms,
                m.gpu_throughput_mpps);
    if (has_cpu) {
      std::printf(" %9.2f %7.1fx %8.2f", m.cpu_ms, m.speedup,
                  m.psnr_bilateral_db);
      sum_cpu_ms += m.cpu_ms;
    }
    std::printf("\n");
    total_mp += m.megapixels;
    sum_gpu_ms += m.total_gpu_ms;
  }

  std::printf("%s\n", std::string(has_cpu ? 120 : 90, '-').c_str());
  const double batch_mpps =
      (gpu_wall_ms > 0.0) ? (total_mp / (gpu_wall_ms / 1000.0)) : 0.0;
  std::printf(
      "Processed %zu images (%.2f MP total) | Sum Stream GPU Time: %.2f ms | "
      "Concurrent Batch Wall Time: %.2f ms (%.1f MP/s)\n",
      metrics.size(), total_mp, sum_gpu_ms, gpu_wall_ms, batch_mpps);
  if (has_cpu && gpu_wall_ms > 0.0) {
    std::printf("CPU Reference Total: %.2f ms | Aggregate End-to-End Batch "
                "Speedup: %.1fx\n",
                sum_cpu_ms, sum_cpu_ms / gpu_wall_ms);
  }
}

}  // namespace

int main(int argc, char** argv) {
  vision_flow::PipelineConfig config;
  bool show_help = false;
  if (!ParseCli(argc, argv, &config, &show_help)) {
    PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (show_help) {
    PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  vision_flow::ImageLibraryGuard image_guard;
  vision_flow::PrintGpuDeviceInfo();

  std::printf("Pipeline Mode : %s | Streams: %d | CPU Benchmark: %s\n",
              vision_flow::PipelineModeToString(config.mode),
              config.num_streams, config.benchmark_cpu ? "ON" : "OFF");
  std::printf("Input Source  : %s\n",
              config.input_file.empty() ? config.input_dir.c_str()
                                        : config.input_file.c_str());
  std::printf("Output Dir    : %s | CSV: %s\n", config.output_dir.c_str(),
              config.csv_path.c_str());

  std::vector<vision_flow::ImageMetrics> metrics;
  double wall_clock_ms = 0.0;
  if (!vision_flow::RunBatchPipeline(config, &metrics, &wall_clock_ms)) {
    return EXIT_FAILURE;
  }

  PrintSummaryTable(metrics, wall_clock_ms, config.benchmark_cpu);
  return EXIT_SUCCESS;
}
