#include "include/batch_processor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

#include "include/common.h"
#include "include/cpu_reference.h"
#include "include/cuda_kernels.h"
#include "include/image_io.h"
#include "include/npp_pipeline.h"

namespace vision_flow {

namespace fs = std::filesystem;

namespace {

struct DeviceScalarStats {
  double mean_luma = 0.0;
  double std_luma = 0.0;
  unsigned int edge_count = 0;
};

template <typename T>
void EnsureDeviceCapacity(T** ptr, size_t* cap_elems, size_t needed_elems) {
  if (needed_elems <= *cap_elems && *ptr != nullptr) {
    return;
  }
  if (*ptr != nullptr) {
    CUDA_CHECK(cudaFree(*ptr));
    *ptr = nullptr;
    *cap_elems = 0;
  }
  if (needed_elems > 0) {
    CUDA_CHECK(cudaMalloc(ptr, needed_elems * sizeof(T)));
    *cap_elems = needed_elems;
  }
}

struct StreamWorker {
  cudaStream_t stream = nullptr;
  NppStreamContext npp_ctx{};

  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_h2d = nullptr;
  cudaEvent_t ev_npp = nullptr;
  cudaEvent_t ev_kernels = nullptr;
  cudaEvent_t ev_d2h = nullptr;

  // Device buffers and capacities (in elements).
  uint8_t* d_rgb_in = nullptr;
  size_t cap_rgb_in = 0;

  uint8_t* d_gray = nullptr;
  size_t cap_gray = 0;

  uint8_t* d_gauss = nullptr;
  size_t cap_gauss = 0;

  float* d_grad_mag = nullptr;
  size_t cap_grad_mag = 0;

  uint8_t* d_grad_dir = nullptr;
  size_t cap_grad_dir = 0;

  uint8_t* d_edges = nullptr;
  size_t cap_edges = 0;

  uint8_t* d_bilateral = nullptr;
  size_t cap_bilateral = 0;

  uint8_t* d_hdr = nullptr;
  size_t cap_hdr = 0;

  uint8_t* d_grid = nullptr;
  size_t cap_grid = 0;

  uint8_t* d_stats_scratch = nullptr;
  size_t cap_stats_scratch = 0;

  double* d_mean = nullptr;
  double* d_stddev = nullptr;
  unsigned int* d_edge_count = nullptr;

  // Pinned host staging buffers.
  PinnedBuffer h_in_rgb;
  PinnedBuffer h_gray;
  PinnedBuffer h_gauss;
  PinnedBuffer h_edges;
  PinnedBuffer h_bilateral;
  PinnedBuffer h_hdr;
  PinnedBuffer h_grid;
  DeviceScalarStats* h_stats = nullptr;

  bool has_pending = false;
  size_t pending_image_index = 0;

  void Init() {
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    npp_ctx = CreateNppStreamContext(stream);

    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_h2d));
    CUDA_CHECK(cudaEventCreate(&ev_npp));
    CUDA_CHECK(cudaEventCreate(&ev_kernels));
    CUDA_CHECK(cudaEventCreate(&ev_d2h));

    CUDA_CHECK(cudaMalloc(&d_mean, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_stddev, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_edge_count, sizeof(unsigned int)));
    CUDA_CHECK(cudaHostAlloc(&h_stats, sizeof(DeviceScalarStats),
                             cudaHostAllocDefault));
  }

  void Destroy() {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    if (ev_start != nullptr) cudaEventDestroy(ev_start);
    if (ev_h2d != nullptr) cudaEventDestroy(ev_h2d);
    if (ev_npp != nullptr) cudaEventDestroy(ev_npp);
    if (ev_kernels != nullptr) cudaEventDestroy(ev_kernels);
    if (ev_d2h != nullptr) cudaEventDestroy(ev_d2h);

    if (d_rgb_in != nullptr) cudaFree(d_rgb_in);
    if (d_gray != nullptr) cudaFree(d_gray);
    if (d_gauss != nullptr) cudaFree(d_gauss);
    if (d_grad_mag != nullptr) cudaFree(d_grad_mag);
    if (d_grad_dir != nullptr) cudaFree(d_grad_dir);
    if (d_edges != nullptr) cudaFree(d_edges);
    if (d_bilateral != nullptr) cudaFree(d_bilateral);
    if (d_hdr != nullptr) cudaFree(d_hdr);
    if (d_grid != nullptr) cudaFree(d_grid);
    if (d_stats_scratch != nullptr) cudaFree(d_stats_scratch);
    if (d_mean != nullptr) cudaFree(d_mean);
    if (d_stddev != nullptr) cudaFree(d_stddev);
    if (d_edge_count != nullptr) cudaFree(d_edge_count);
    if (h_stats != nullptr) cudaFreeHost(h_stats);
  }

  void EnsureBuffersForImage(int width, int height) {
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t rgb_bytes = pixels * 3;

    EnsureDeviceCapacity(&d_rgb_in, &cap_rgb_in, rgb_bytes);
    EnsureDeviceCapacity(&d_gray, &cap_gray, pixels);
    EnsureDeviceCapacity(&d_gauss, &cap_gauss, pixels);
    EnsureDeviceCapacity(&d_grad_mag, &cap_grad_mag, pixels);
    EnsureDeviceCapacity(&d_grad_dir, &cap_grad_dir, pixels);
    EnsureDeviceCapacity(&d_edges, &cap_edges, pixels);
    EnsureDeviceCapacity(&d_bilateral, &cap_bilateral, rgb_bytes);
    EnsureDeviceCapacity(&d_hdr, &cap_hdr, rgb_bytes);
    EnsureDeviceCapacity(&d_grid, &cap_grid, rgb_bytes);

    const size_t npp_scratch = QueryNppStatsScratchSize(width, height, npp_ctx);
    EnsureDeviceCapacity(&d_stats_scratch, &cap_stats_scratch, npp_scratch);

    h_in_rgb.EnsureCapacity(rgb_bytes);
    h_gray.EnsureCapacity(pixels);
    h_gauss.EnsureCapacity(pixels);
    h_edges.EnsureCapacity(pixels);
    h_bilateral.EnsureCapacity(rgb_bytes);
    h_hdr.EnsureCapacity(rgb_bytes);
    h_grid.EnsureCapacity(rgb_bytes);
  }
};

std::string StripExtension(const std::string& filename) {
  return fs::path(filename).stem().string();
}

struct PendingOutput {
  std::string stem;
  int width = 0;
  int height = 0;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> bilateral;
  std::vector<uint8_t> hdr;
  std::vector<uint8_t> grid;
  std::vector<uint8_t> gray;
  std::vector<uint8_t> gauss;
};

void FinalizeWorkerSlot(StreamWorker* worker,
                        const std::vector<HostImage>& images,
                        const PipelineConfig& config,
                        std::vector<ImageMetrics>* metrics,
                        std::vector<PendingOutput>* pending_outputs) {
  if (!worker->has_pending) {
    return;
  }

  CUDA_CHECK(cudaStreamSynchronize(worker->stream));

  const size_t idx = worker->pending_image_index;
  const HostImage& img = images[idx];
  ImageMetrics& m = (*metrics)[idx];

  m.filename = img.filename;
  m.width = img.width;
  m.height = img.height;
  m.source_channels = img.source_channels;
  m.megapixels = static_cast<double>(img.NumPixels()) / 1e6;

  CUDA_CHECK(cudaEventElapsedTime(&m.h2d_ms, worker->ev_start, worker->ev_h2d));
  CUDA_CHECK(cudaEventElapsedTime(&m.npp_ms, worker->ev_h2d, worker->ev_npp));
  CUDA_CHECK(cudaEventElapsedTime(&m.custom_kernels_ms, worker->ev_npp,
                                  worker->ev_kernels));
  CUDA_CHECK(cudaEventElapsedTime(&m.d2h_ms, worker->ev_kernels,
                                  worker->ev_d2h));
  CUDA_CHECK(cudaEventElapsedTime(&m.total_gpu_ms, worker->ev_start,
                                  worker->ev_d2h));

  if (m.total_gpu_ms > 0.0f) {
    m.gpu_throughput_mpps = m.megapixels / (m.total_gpu_ms / 1000.0);
  }
  m.mean_luma = worker->h_stats->mean_luma;
  m.std_luma = worker->h_stats->std_luma;
  m.edge_density_pct =
      100.0 * static_cast<double>(worker->h_stats->edge_count) /
      static_cast<double>(img.NumPixels());

  PendingOutput& out = (*pending_outputs)[idx];
  out.stem = StripExtension(img.filename);
  out.width = img.width;
  out.height = img.height;

  if (config.mode == PipelineMode::kEdge || config.mode == PipelineMode::kAll) {
    out.edges.resize(img.NumPixels());
    std::memcpy(out.edges.data(), worker->h_edges.data(), img.NumPixels());
  }
  if (config.mode == PipelineMode::kDenoise ||
      config.mode == PipelineMode::kHdr || config.mode == PipelineMode::kAll) {
    out.bilateral.resize(img.RgbBytes());
    std::memcpy(out.bilateral.data(), worker->h_bilateral.data(),
                img.RgbBytes());
  }
  if (config.mode == PipelineMode::kHdr || config.mode == PipelineMode::kAll) {
    out.hdr.resize(img.RgbBytes());
    std::memcpy(out.hdr.data(), worker->h_hdr.data(), img.RgbBytes());
  }
  if (config.mode == PipelineMode::kAll) {
    out.grid.resize(img.RgbBytes());
    std::memcpy(out.grid.data(), worker->h_grid.data(), img.RgbBytes());
  }
  if (config.save_stages) {
    out.gray.resize(img.NumPixels());
    out.gauss.resize(img.NumPixels());
    std::memcpy(out.gray.data(), worker->h_gray.data(), img.NumPixels());
    std::memcpy(out.gauss.data(), worker->h_gauss.data(), img.NumPixels());
  }

  worker->has_pending = false;
}

void EnqueueImageOnWorker(StreamWorker* worker, size_t image_index,
                          const HostImage& img, const PipelineConfig& config) {
  worker->EnsureBuffersForImage(img.width, img.height);
  std::memcpy(worker->h_in_rgb.data(), img.rgb_data.data(), img.RgbBytes());

  const int w = img.width;
  const int h = img.height;
  const size_t pixels = img.NumPixels();
  const size_t rgb_bytes = img.RgbBytes();

  CUDA_CHECK(cudaEventRecord(worker->ev_start, worker->stream));

  // 1. Host-to-Device DMA transfer.
  CUDA_CHECK(cudaMemcpyAsync(worker->d_rgb_in, worker->h_in_rgb.data(),
                             rgb_bytes, cudaMemcpyHostToDevice,
                             worker->stream));
  CUDA_CHECK(cudaEventRecord(worker->ev_h2d, worker->stream));

  // 2. NVIDIA NPP Preprocessing (RGB->Gray, 5x5 Gauss, Mean/StdDev).
  RunNppPreprocessAndStats(worker->d_rgb_in, w, h, worker->d_gray,
                           worker->d_gauss, worker->d_stats_scratch,
                           worker->d_mean, worker->d_stddev, worker->npp_ctx);
  CUDA_CHECK(cudaEventRecord(worker->ev_npp, worker->stream));

  // 3. Custom CUDA Kernels.
  const bool run_edge =
      (config.mode == PipelineMode::kEdge || config.mode == PipelineMode::kAll);
  const bool run_denoise = (config.mode == PipelineMode::kDenoise ||
                            config.mode == PipelineMode::kHdr ||
                            config.mode == PipelineMode::kAll);
  const bool run_hdr =
      (config.mode == PipelineMode::kHdr || config.mode == PipelineMode::kAll);

  if (run_edge) {
    LaunchSobelGradient(worker->d_gauss, worker->d_grad_mag,
                        worker->d_grad_dir, w, h, worker->stream);
    LaunchNonMaxSuppression(worker->d_grad_mag, worker->d_grad_dir,
                            worker->d_edges, worker->d_edge_count, w, h,
                            config.edge_low_thresh, config.edge_high_thresh,
                            worker->stream);
  } else {
    CUDA_CHECK(
        cudaMemsetAsync(worker->d_edge_count, 0, sizeof(unsigned int),
                        worker->stream));
  }

  if (run_denoise) {
    LaunchBilateralFilter(worker->d_rgb_in, worker->d_bilateral, w, h,
                          config.bilateral_sigma_r, worker->stream);
  }

  if (run_hdr) {
    LaunchLocalContrastAcesHdr(worker->d_rgb_in, worker->d_bilateral,
                               worker->d_hdr, w, h, config.hdr_exposure,
                               config.hdr_detail_boost, worker->stream);
  }

  if (config.mode == PipelineMode::kAll) {
    LaunchComposeComparisonGrid(worker->d_rgb_in, worker->d_bilateral,
                                worker->d_hdr, worker->d_edges, worker->d_grid,
                                w, h, worker->stream);
  }
  CUDA_CHECK(cudaEventRecord(worker->ev_kernels, worker->stream));

  // 4. Device-to-Host DMA transfers.
  if (run_edge) {
    CUDA_CHECK(cudaMemcpyAsync(worker->h_edges.data(), worker->d_edges, pixels,
                               cudaMemcpyDeviceToHost, worker->stream));
  }
  if (config.mode == PipelineMode::kDenoise ||
      config.mode == PipelineMode::kAll) {
    CUDA_CHECK(cudaMemcpyAsync(worker->h_bilateral.data(), worker->d_bilateral,
                               rgb_bytes, cudaMemcpyDeviceToHost,
                               worker->stream));
  }
  if (run_hdr) {
    CUDA_CHECK(cudaMemcpyAsync(worker->h_hdr.data(), worker->d_hdr, rgb_bytes,
                               cudaMemcpyDeviceToHost, worker->stream));
  }
  if (config.mode == PipelineMode::kAll) {
    CUDA_CHECK(cudaMemcpyAsync(worker->h_grid.data(), worker->d_grid,
                               rgb_bytes, cudaMemcpyDeviceToHost,
                               worker->stream));
  }
  if (config.save_stages) {
    CUDA_CHECK(cudaMemcpyAsync(worker->h_gray.data(), worker->d_gray, pixels,
                               cudaMemcpyDeviceToHost, worker->stream));
    CUDA_CHECK(cudaMemcpyAsync(worker->h_gauss.data(), worker->d_gauss, pixels,
                               cudaMemcpyDeviceToHost, worker->stream));
  }

  CUDA_CHECK(cudaMemcpyAsync(&worker->h_stats->mean_luma, worker->d_mean,
                             sizeof(double), cudaMemcpyDeviceToHost,
                             worker->stream));
  CUDA_CHECK(cudaMemcpyAsync(&worker->h_stats->std_luma, worker->d_stddev,
                             sizeof(double), cudaMemcpyDeviceToHost,
                             worker->stream));
  CUDA_CHECK(cudaMemcpyAsync(&worker->h_stats->edge_count, worker->d_edge_count,
                             sizeof(unsigned int), cudaMemcpyDeviceToHost,
                             worker->stream));

  CUDA_CHECK(cudaEventRecord(worker->ev_d2h, worker->stream));

  worker->has_pending = true;
  worker->pending_image_index = image_index;
}

}  // namespace

void PrintGpuDeviceInfo() {
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  int driver_ver = 0;
  int runtime_ver = 0;
  CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

  std::printf("==========================================================\n");
  std::printf("CUDA Device %d: %s\n", device, prop.name);
  std::printf("  Compute Capability : %d.%d | SMs: %d | MaxThreads/Block: %d\n",
              prop.major, prop.minor, prop.multiProcessorCount,
              prop.maxThreadsPerBlock);
  std::printf("  Global Memory      : %.1f MiB | Shared Mem/Block: %zu KiB\n",
              static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0),
              prop.sharedMemPerBlock / 1024);
  std::printf("  CUDA Driver/Runtime: %d.%d / %d.%d\n", driver_ver / 1000,
              (driver_ver % 1000) / 10, runtime_ver / 1000,
              (runtime_ver % 1000) / 10);
  std::printf("==========================================================\n");
}

bool RunBatchPipeline(const PipelineConfig& config,
                      std::vector<ImageMetrics>* out_metrics,
                      double* out_wall_clock_ms) {
  if (out_metrics == nullptr || out_wall_clock_ms == nullptr) {
    return false;
  }

  std::vector<std::string> input_paths;
  if (!config.input_file.empty()) {
    input_paths.push_back(config.input_file);
  } else {
    input_paths = CollectInputImages(config.input_dir);
  }

  if (input_paths.empty()) {
    std::fprintf(stderr, "No supported images found.\n");
    return false;
  }

  std::error_code ec;
  fs::create_directories(config.output_dir, ec);

  // Preload images into host RAM so disk decode speed does not mask GPU overlap.
  std::vector<HostImage> images;
  images.reserve(input_paths.size());
  for (const std::string& p : input_paths) {
    HostImage img;
    if (LoadImageRgb(p, &img)) {
      images.push_back(std::move(img));
    }
  }
  if (images.empty()) {
    std::fprintf(stderr, "Failed to load any input images.\n");
    return false;
  }

  // Warm up CUDA runtime and upload __constant__ kernel tables.
  CUDA_CHECK(cudaFree(nullptr));
  InitCudaKernelConstants(config.bilateral_sigma_s);

  const int num_streams = std::max(
      1, std::min(config.num_streams, static_cast<int>(images.size())));
  std::vector<StreamWorker> workers(num_streams);
  for (int s = 0; s < num_streams; ++s) {
    workers[s].Init();
  }

  int max_w = 0;
  int max_h = 0;
  for (const auto& img : images) {
    max_w = std::max(max_w, img.width);
    max_h = std::max(max_h, img.height);
  }

  out_metrics->assign(images.size(), ImageMetrics{});
  std::vector<PendingOutput> pending_outputs(images.size());

  // Pre-size device & pinned host buffers and warm up NPP + custom CUDA
  // kernels before timing so lazy JIT/context init and heap page faults do not
  // skew stream timings.
  for (int s = 0; s < num_streams; ++s) {
    workers[s].EnsureBuffersForImage(max_w, max_h);
  }
  for (size_t i = 0; i < images.size(); ++i) {
    PendingOutput& out = pending_outputs[i];
    const size_t pixels = images[i].NumPixels();
    const size_t rgb_bytes = images[i].RgbBytes();
    if (config.mode == PipelineMode::kEdge ||
        config.mode == PipelineMode::kAll) {
      out.edges.assign(pixels, 0);
    }
    if (config.mode == PipelineMode::kDenoise ||
        config.mode == PipelineMode::kHdr ||
        config.mode == PipelineMode::kAll) {
      out.bilateral.assign(rgb_bytes, 0);
    }
    if (config.mode == PipelineMode::kHdr ||
        config.mode == PipelineMode::kAll) {
      out.hdr.assign(rgb_bytes, 0);
    }
    if (config.mode == PipelineMode::kAll) {
      out.grid.assign(rgb_bytes, 0);
    }
    if (config.save_stages) {
      out.gray.assign(pixels, 0);
      out.gauss.assign(pixels, 0);
    }
  }
  {
    EnqueueImageOnWorker(&workers[0], 0, images[0], config);
    CUDA_CHECK(cudaStreamSynchronize(workers[0].stream));
    workers[0].has_pending = false;
  }

  const auto wall_start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < images.size(); ++i) {
    StreamWorker& worker = workers[i % num_streams];
    if (worker.has_pending) {
      FinalizeWorkerSlot(&worker, images, config, out_metrics,
                         &pending_outputs);
    }
    EnqueueImageOnWorker(&worker, i, images[i], config);
  }

  for (int s = 0; s < num_streams; ++s) {
    FinalizeWorkerSlot(&workers[s], images, config, out_metrics,
                       &pending_outputs);
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  const auto wall_end = std::chrono::steady_clock::now();
  *out_wall_clock_ms =
      std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

  for (int s = 0; s < num_streams; ++s) {
    workers[s].Destroy();
  }

  // Persist output PNGs after GPU timing completes.
  const fs::path out_dir(config.output_dir);
  for (const auto& out : pending_outputs) {
    if (!out.edges.empty()) {
      SaveImageGray((out_dir / (out.stem + "_edges.png")).string(), out.width,
                    out.height, out.edges.data());
    }
    if (!out.bilateral.empty() && (config.mode == PipelineMode::kDenoise ||
                                   config.mode == PipelineMode::kAll)) {
      SaveImageRgb((out_dir / (out.stem + "_bilateral.png")).string(),
                   out.width, out.height, out.bilateral.data());
    }
    if (!out.hdr.empty()) {
      SaveImageRgb((out_dir / (out.stem + "_hdr.png")).string(), out.width,
                   out.height, out.hdr.data());
    }
    if (!out.grid.empty()) {
      SaveImageRgb((out_dir / (out.stem + "_comparison.png")).string(),
                   out.width, out.height, out.grid.data());
    }
    if (!out.gray.empty()) {
      SaveImageGray((out_dir / (out.stem + "_stage_gray.png")).string(),
                    out.width, out.height, out.gray.data());
    }
    if (!out.gauss.empty()) {
      SaveImageGray((out_dir / (out.stem + "_stage_gauss.png")).string(),
                    out.width, out.height, out.gauss.data());
    }
  }

  // Optional single-threaded CPU reference comparison & numerical verification.
  if (config.benchmark_cpu) {
    for (size_t i = 0; i < images.size(); ++i) {
      const HostImage& img = images[i];
      const PendingOutput& gpu_out = pending_outputs[i];
      ImageMetrics& m = (*out_metrics)[i];

      const CpuBenchmarkOutput cpu_out = RunCpuReferencePipeline(
          img.rgb_data.data(), img.width, img.height, config);
      m.cpu_ms = cpu_out.elapsed_ms;
      m.speedup = (m.total_gpu_ms > 0.0f) ? (m.cpu_ms / m.total_gpu_ms) : 0.0;
      if (!cpu_out.edges.empty() && !gpu_out.edges.empty()) {
        m.mae_edge_vs_cpu = ComputeMae(gpu_out.edges.data(),
                                       cpu_out.edges.data(), img.width,
                                       img.height, 1);
      }
      if (!cpu_out.bilateral_rgb.empty() && !gpu_out.bilateral.empty()) {
        m.psnr_bilateral_db = ComputePsnrDb(gpu_out.bilateral.data(),
                                            cpu_out.bilateral_rgb.data(),
                                            img.width, img.height, 3);
      }
    }
  }

  if (!config.csv_path.empty()) {
    fs::path csv_parent = fs::path(config.csv_path).parent_path();
    if (!csv_parent.empty()) {
      fs::create_directories(csv_parent, ec);
    }
    WriteMetricsCsv(config.csv_path, *out_metrics);
  }

  return true;
}

bool WriteMetricsCsv(const std::string& csv_path,
                     const std::vector<ImageMetrics>& metrics) {
  std::ofstream ofs(csv_path);
  if (!ofs.is_open()) {
    std::fprintf(stderr, "Failed to open CSV for writing: %s\n",
                 csv_path.c_str());
    return false;
  }

  ofs << "filename,width,height,source_channels,megapixels,"
         "h2d_ms,npp_ms,custom_kernels_ms,d2h_ms,total_gpu_ms,"
         "throughput_mpps,cpu_ms,speedup,mae_edge_vs_cpu,psnr_bilateral_db,"
         "mean_luma,std_luma,edge_density_pct\n";

  ofs << std::fixed << std::setprecision(4);
  for (const auto& m : metrics) {
    ofs << m.filename << "," << m.width << "," << m.height << ","
        << m.source_channels << "," << m.megapixels << "," << m.h2d_ms << ","
        << m.npp_ms << "," << m.custom_kernels_ms << "," << m.d2h_ms << ","
        << m.total_gpu_ms << "," << m.gpu_throughput_mpps << "," << m.cpu_ms
        << "," << m.speedup << "," << m.mae_edge_vs_cpu << ","
        << m.psnr_bilateral_db << "," << m.mean_luma << "," << m.std_luma
        << "," << m.edge_density_pct << "\n";
  }
  return true;
}

}  // namespace vision_flow
