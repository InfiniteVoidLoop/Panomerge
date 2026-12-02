# =============================================================================
# File:        Makefile
# Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
# Description: Build configuration for Panorama Image Stitching (./stitch)
# =============================================================================

OPENCV ?= 1
ifeq ($(OPENCV),1)
OPENCV_CFLAGS := $(shell pkg-config --cflags opencv4 2>/dev/null || pkg-config --cflags opencv5 2>/dev/null || pkg-config --cflags opencv 2>/dev/null)
OPENCV_LIBS   := $(shell pkg-config --libs opencv4 2>/dev/null || pkg-config --libs opencv5 2>/dev/null || pkg-config --libs opencv 2>/dev/null)
endif

NVCC      := nvcc
CUDA_ARCH ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75
NVCCFLAGS := -O3 -std=c++17 $(CUDA_ARCH) -Isrc
LDFLAGS   :=

TARGET    := stitch
SRCS      := src/main.cu \
             src/stb_impl.cpp \
             src/v0/v0_sequential.cpp \
             src/v0/preprocessing.cpp \
             src/v0/fast_9.cpp \
             src/v0/brief.cpp \
             src/v0/homography.cpp \
             src/v1/v1_basic.cu \
             src/v1/preprocessing.cu \
             src/v1/fast_9.cu \
             src/v1/brief.cu \
             src/v1/matching.cu \
             src/v1/homography.cu \
             src/v1/warp_blend.cu \
             src/v2/v2_optimized.cu \
             src/v2/preprocessing.cu \
             src/v3/v3_optimized.cu \
             src/v4/v4_optimized.cu \
             src/v4/preprocessing.cu \
             src/v4/fast_9.cu \
             src/v4/warp_blend.cu

ifneq ($(strip $(OPENCV_LIBS)),)
NVCCFLAGS += -DUSE_OPENCV $(OPENCV_CFLAGS)
LDFLAGS   += $(OPENCV_LIBS)
SRCS      += src/opencv.cpp
endif
OBJS      := $(patsubst src/%,build/%.o,$(basename $(SRCS)))
HDRS      := $(wildcard src/*.h src/*.cuh src/v0/*.h src/v1/*.cuh src/v2/*.cuh src/v3/*.cuh src/v4/*.cuh)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCFLAGS) $(OBJS) $(LDFLAGS) -o $(TARGET)

build/%.o: src/%.cu $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

build/%.o: src/%.cpp $(HDRS)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

clean:
	rm -rf $(TARGET) *.o build
