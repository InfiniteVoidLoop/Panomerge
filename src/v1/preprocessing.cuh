// ============================================================================
// File:        preprocessing.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA header for Stage 1 Preprocessing (RGB -> Grayscale -> Box Blur).
// ============================================================================

#ifndef V1_PREPROCESSING_CUH
#define V1_PREPROCESSING_CUH

#include <cstdint>

namespace v1 {

void launchPreprocessOnGpu(const uint8_t* d_rgb, uint8_t* d_gray_tmp, uint8_t* d_blurred,
                           int width, int height, const float* d_kernel, int filter_width);

}  // namespace v1

#endif  // V1_PREPROCESSING_CUH
