// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 1 preprocessing header.
// ============================================================================

#ifndef V1_PREPROCESSING_CUH
#define V1_PREPROCESSING_CUH

#include <cstdint>

namespace v1 {

void preprocessing(const uint8_t* d_rgb, uint8_t* d_gray, uint8_t* d_blurred, int width,
                   int height, const float* d_kernel, int filter_width);

}

#endif
