// ============================================================================
// File:        warp_blend.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V2 Stage 6 warping and blending header.
// ============================================================================

#ifndef V2_WARP_BLEND_CUH
#define V2_WARP_BLEND_CUH

#include <cstdint>

#include "common.h"

namespace v2 {

void warpAndBlend(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                  int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                  int offset_x, int offset_y, const Homography& H_inv);

}  // namespace v2

#endif  // V2_WARP_BLEND_CUH
