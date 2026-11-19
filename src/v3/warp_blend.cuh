// ============================================================================
// File:        warp_blend.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V3 CUDA header for Stage 6 Warping & Blending with constant
//              memory H_inv, reciprocal reduction, and 4x thread coarsening.
// ============================================================================

#ifndef V3_WARP_BLEND_CUH
#define V3_WARP_BLEND_CUH

#include <cstdint>

#include "common.h"

namespace v3 {

void warpAndBlend(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                  int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                  int offset_x, int offset_y, const Homography& H_inv);

}  // namespace v3

#endif  // V3_WARP_BLEND_CUH
