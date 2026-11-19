// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V3 CUDA header for Stage 1 fused RGB->Grayscale + Box Blur
//              using shared memory halo tiling and constant filter weights.
// ============================================================================

#ifndef V3_PREPROCESSING_CUH
#define V3_PREPROCESSING_CUH

#include <cstdint>

namespace v3 {

void uploadBlurKernel(const float* h_kernel, int filter_width);

void preprocessing(const uint8_t* d_rgb, uint8_t* d_blurred, int width, int height,
                   int filter_width);

}  // namespace v3

#endif  // V3_PREPROCESSING_CUH
