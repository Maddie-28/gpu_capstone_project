#include "include/npp_pipeline.h"

#include <nppi_color_conversion.h>
#include <nppi_filtering_functions.h>
#include <nppi_statistics_functions.h>

#include "include/common.h"

namespace vision_flow {

NppStreamContext CreateNppStreamContext(cudaStream_t stream) {
  NppStreamContext ctx{};
  ctx.hStream = stream;
  CUDA_CHECK(cudaGetDevice(&ctx.nCudaDeviceId));

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx.nCudaDeviceId));
  ctx.nMultiProcessorCount = prop.multiProcessorCount;
  ctx.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
  ctx.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
  ctx.nSharedMemPerBlock = prop.sharedMemPerBlock;

  CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                                    cudaDevAttrComputeCapabilityMajor,
                                    ctx.nCudaDeviceId));
  CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                                    cudaDevAttrComputeCapabilityMinor,
                                    ctx.nCudaDeviceId));
  CUDA_CHECK(cudaStreamGetFlags(stream, &ctx.nStreamFlags));
  return ctx;
}

size_t QueryNppStatsScratchSize(int width, int height,
                                const NppStreamContext& ctx) {
  const NppiSize roi = {width, height};
  size_t scratch_bytes = 0;
  NPP_CHECK(nppiMeanStdDevGetBufferHostSize_8u_C1R_Ctx(roi, &scratch_bytes,
                                                       ctx));
  return scratch_bytes;
}

void RunNppPreprocessAndStats(const uint8_t* d_rgb, int width, int height,
                              uint8_t* d_gray, uint8_t* d_gauss,
                              uint8_t* d_stats_scratch, double* d_mean_out,
                              double* d_stddev_out,
                              const NppStreamContext& ctx) {
  const NppiSize roi = {width, height};
  const NppiPoint offset = {0, 0};
  const int rgb_step = width * 3;
  const int gray_step = width;

  // Stage 1: Convert packed RGB888 to 8-bit luminance using ITU-R BT.601
  // coefficients via NVIDIA NPP.
  NPP_CHECK(nppiRGBToGray_8u_C3C1R_Ctx(d_rgb, rgb_step, d_gray, gray_step, roi,
                                       ctx));

  // Stage 2: 5x5 Gaussian smoothing with replicated border handling to
  // suppress sensor noise prior to Sobel gradient extraction.
  NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
      d_gray, gray_step, roi, offset, d_gauss, gray_step, roi,
      NPP_MASK_SIZE_5_X_5, NPP_BORDER_REPLICATE, ctx));

  // Stage 3: Compute image luminance mean and standard deviation on-device.
  NPP_CHECK(nppiMean_StdDev_8u_C1R_Ctx(d_gray, gray_step, roi, d_stats_scratch,
                                       d_mean_out, d_stddev_out, ctx));
}

}  // namespace vision_flow
