# CUDA VisionFlow Makefile
# Targets NVIDIA CUDA 12.x + NPP + FreeImage on Linux.

CUDA_ARCH ?= 89
LINK_CXX  := g++
NVCC_CXX  := $(shell command -v g++-13 >/dev/null 2>&1 && echo g++-13 || echo g++)
NVCC      := nvcc

CXXFLAGS  := -std=c++17 -O3 -Wall -Wextra -I.
NVCCFLAGS := -std=c++17 -O3 -ccbin $(NVCC_CXX) -I. \
             -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH) \
             -Xcompiler -Wall,-Wextra

LDFLAGS   := -L/usr/local/cuda/lib64 -lcudart \
             -lnppc -lnppif -lnppicc -lnppist -lnppidei -lfreeimage

BIN_DIR   := bin
OBJ_DIR   := build

TARGET    := $(BIN_DIR)/vision_flow
TEST_BIN  := $(BIN_DIR)/test_pipeline

CC_SRCS   := src/image_io.cc src/cpu_reference.cc src/batch_processor.cc
CU_SRCS   := src/npp_pipeline.cu src/cuda_kernels.cu
MAIN_SRC  := src/main.cc
TEST_SRC  := tests/test_pipeline.cc

CC_OBJS   := $(patsubst src/%.cc,$(OBJ_DIR)/%.o,$(CC_SRCS))
CU_OBJS   := $(patsubst src/%.cu,$(OBJ_DIR)/%.cu.o,$(CU_SRCS))
MAIN_OBJ  := $(OBJ_DIR)/main.o
TEST_OBJ  := $(OBJ_DIR)/test_pipeline.o

.PHONY: all test run clean

all: $(TARGET) $(TEST_BIN)

$(TARGET): $(CC_OBJS) $(CU_OBJS) $(MAIN_OBJ) | $(BIN_DIR)
	$(LINK_CXX) $(CC_OBJS) $(CU_OBJS) $(MAIN_OBJ) -o $@ $(LDFLAGS)

$(TEST_BIN): $(CC_OBJS) $(CU_OBJS) $(TEST_OBJ) | $(BIN_DIR)
	$(LINK_CXX) $(CC_OBJS) $(CU_OBJS) $(TEST_OBJ) -o $@ $(LDFLAGS)

$(OBJ_DIR)/%.o: src/%.cc | $(OBJ_DIR)
	$(LINK_CXX) $(CXXFLAGS) -c $< -o $@

$(OBJ_DIR)/%.cu.o: src/%.cu | $(OBJ_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(OBJ_DIR)/test_pipeline.o: tests/test_pipeline.cc | $(OBJ_DIR)
	$(LINK_CXX) $(CXXFLAGS) -c $< -o $@

$(BIN_DIR) $(OBJ_DIR):
	mkdir -p $@

test: $(TEST_BIN)
	./$(TEST_BIN)

run: $(TARGET)
	./$(TARGET) --input_dir=data/input --output_dir=data/output --mode=all --streams=4 --benchmark_cpu --csv=results/benchmark_metrics.csv

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR)
