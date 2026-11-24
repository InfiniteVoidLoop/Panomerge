// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V2 Stage 1 preprocessing header.
// ============================================================================

#ifndef V2_PREPROCESSING_CUH
#define V2_PREPROCESSING_CUH

#include <cstdint>

namespace v2 {

void uploadBlurKernel(const float* h_kernel, int filter_width);

void preprocessing(const uint8_t* d_rgb, uint8_t* d_blurred, int width, int height,
                   int filter_width);

}  // namespace v2

#endif  // V2_PREPROCESSING_CUH
