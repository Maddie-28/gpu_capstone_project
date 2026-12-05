#ifndef VISION_FLOW_BATCH_PROCESSOR_H_
#define VISION_FLOW_BATCH_PROCESSOR_H_

#include <string>
#include <vector>

#include "include/common.h"

namespace vision_flow {

// Prints active CUDA device properties to stdout.
void PrintGpuDeviceInfo();

// Executes the multi-stream CUDA + NPP pipeline across all images specified
// by `config`, saves outputs, runs optional CPU verification, writes CSV, and
// returns per-image metrics alongside total wall-clock GPU batch time (ms).
bool RunBatchPipeline(const PipelineConfig& config,
                      std::vector<ImageMetrics>* out_metrics,
                      double* out_wall_clock_ms);

// Writes per-image benchmark metrics to a CSV file.
bool WriteMetricsCsv(const std::string& csv_path,
                     const std::vector<ImageMetrics>& metrics);

}  // namespace vision_flow

#endif  // VISION_FLOW_BATCH_PROCESSOR_H_
