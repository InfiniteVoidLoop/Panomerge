// ============================================================================
// File:        warp_blend.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 CUDA header for stream-enabled row-range Stage 6 Warping &
//              Blending so output strips overlap compute with async D2H copy.
// ============================================================================

#ifndef V4_WARP_BLEND_CUH
#define V4_WARP_BLEND_CUH

#include <cuda_runtime.h>

#include <cstdint>

#include "common.h"

namespace v4 {

void uploadInverseHomography(const Homography& H_inv);

void warpAndBlendRange(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                       int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                       int offset_x, int offset_y, int row_start, int row_end,
                       cudaStream_t stream = 0);

}  // namespace v4

#endif  // V4_WARP_BLEND_CUH
