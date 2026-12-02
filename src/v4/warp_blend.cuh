// ============================================================================
// File:        warp_blend.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V4 stream-enabled Stage 6 header.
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

}

#endif
