// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V3 CUDA header for Stage 2 FAST-9 Keypoint Detection using
//              shared memory halo tiling for corner scoring and NMS.
// ============================================================================

#ifndef V3_FAST_9_CUH
#define V3_FAST_9_CUH

#include <cstdint>

#include "common.h"

namespace v3 {

int keypointDetection(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                      int* d_num_candidates, int max_candidates, int width, int height,
                      const ConfigParams& params);

}  // namespace v3

#endif  // V3_FAST_9_CUH
