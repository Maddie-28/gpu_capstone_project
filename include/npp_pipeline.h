#ifndef VISION_FLOW_NPP_PIPELINE_H_
#define VISION_FLOW_NPP_PIPELINE_H_

#include <cuda_runtime.h>
#include <nppdefs.h>

#include <cstddef>
#include <cstdint>

namespace vision_flow {

// Builds an NppStreamContext bound to `stream` on the active CUDA device.
NppStreamContext CreateNppStreamContext(cudaStream_t stream);

// Queries the scratch device buffer size needed for nppiMean_StdDev_8u_C1R_Ctx.
size_t QueryNppStatsScratchSize(int width, int height,
                                const NppStreamContext& ctx);

// Runs NVIDIA NPP preprocessing & statistics on `d_rgb` (packed RGB888):
//   1. RGB -> 8-bit Grayscale (`nppiRGBToGray_8u_C3C1R_Ctx`)
//   2. 5x5 Gaussian smoothing (`nppiFilterGaussBorder_8u_C1R_Ctx`)
//   3. Mean and StdDev statistics (`nppiMean_StdDev_8u_C1R_Ctx`)
void RunNppPreprocessAndStats(const uint8_t* d_rgb, int width, int height,
                              uint8_t* d_gray, uint8_t* d_gauss,
                              uint8_t* d_stats_scratch, double* d_mean_out,
                              double* d_stddev_out,
                              const NppStreamContext& ctx);

}  // namespace vision_flow

#endif  // VISION_FLOW_NPP_PIPELINE_H_
