// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V2 Stage 2 FAST-9 keypoint detection header.
// ============================================================================

#ifndef V2_FAST_9_CUH
#define V2_FAST_9_CUH

#include <cstdint>

#include "common.h"

namespace v2 {

int keypointDetection(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                      int* d_num_candidates, int max_candidates, int width, int height,
                      const ConfigParams& params);

}  // namespace v2

#endif  // V2_FAST_9_CUH
