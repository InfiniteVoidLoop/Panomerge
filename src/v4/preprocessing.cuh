// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 CUDA header for stream-enabled Stage 1 fused
//              RGB->Grayscale + Box Blur using shared memory halo tiling
//              and constant filter weights.
// ============================================================================

#ifndef V4_PREPROCESSING_CUH
#define V4_PREPROCESSING_CUH

#include <cuda_runtime.h>

#include <cstdint>

namespace v4 {

void uploadBlurKernel(const float* h_kernel, int filter_width);

void preprocessing(const uint8_t* d_rgb, uint8_t* d_blurred, int width, int height,
                   int filter_width, cudaStream_t stream = 0);

}  // namespace v4

#endif  // V4_PREPROCESSING_CUH
