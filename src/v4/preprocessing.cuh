// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V4 stream-enabled Stage 1 header.
// ============================================================================

#ifndef V4_PREPROCESSING_CUH
#define V4_PREPROCESSING_CUH

#include <cuda_runtime.h>

#include <cstdint>

namespace v4 {

void uploadBlurKernel(const float* h_kernel, int filter_width);

void preprocessing(const uint8_t* d_rgb, uint8_t* d_blurred, int width, int height,
                   int filter_width, cudaStream_t stream = 0);

}

#endif
