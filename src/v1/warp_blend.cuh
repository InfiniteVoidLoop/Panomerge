// ============================================================================
// File:        warp_blend.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 6 warping header.
// ============================================================================

#ifndef V1_WARP_BLEND_CUH
#define V1_WARP_BLEND_CUH

#include <cstdint>

#include "common.h"

namespace v1 {

void computeOutputBounds(int left_w, int left_h, int right_w, int right_h, const Homography& H,
                         int& out_w, int& out_h, int& offset_x, int& offset_y);

void warpAndBlend(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                  int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                  int offset_x, int offset_y, const Homography& H_inv);

}

#endif
