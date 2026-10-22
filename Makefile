# =============================================================================
# File:        Makefile
# Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
# Description: Build configuration for Panorama Image Stitching (./stitch)
# =============================================================================

NVCC      := nvcc
NVCCFLAGS := -O3 -std=c++17 -arch=sm_75 -Isrc

TARGET    := stitch
SRCS      := src/main.cu \
             src/v0_sequential.cpp \
             src/convolution.cpp \
             src/fast_9.cpp \
             src/brief.cpp \
             src/homography.cpp \
             src/stb_impl.cpp
HDRS      := $(wildcard src/*.h src/*.cuh)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET) *.o
