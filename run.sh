#!/usr/bin/env bash
# Build, unit-test, and execute the CUDA VisionFlow batch GPU benchmark.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

mkdir -p data/output results

echo "=== [1/4] Building CUDA VisionFlow ==="
make clean
make -j"$(nproc)" all

echo ""
echo "=== [2/4] Running GPU vs CPU Verification Unit Tests ==="
./bin/test_pipeline | tee results/unit_test.log

echo ""
echo "=== [3/4] Running Single-Stream Baseline (streams=1, no CPU ref) ==="
./bin/vision_flow \
  --input_dir=data/input \
  --output_dir=data/output \
  --mode=all \
  --streams=1 \
  --csv=results/benchmark_streams1.csv | tee results/streams1.log

echo ""
echo "=== [4/4] Running Multi-Stream Full Benchmark + CPU Verification (streams=4) ==="
./bin/vision_flow \
  --input_dir=data/input \
  --output_dir=data/output \
  --mode=all \
  --streams=4 \
  --benchmark_cpu \
  --save_stages \
  --csv=results/benchmark_metrics.csv | tee results/execution.log

echo ""
echo "Done! Generated outputs in data/output/ and reports in results/."
