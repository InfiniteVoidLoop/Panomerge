// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA header for Stage 2 Keypoint Detection (FAST-9 + NMS + Top-K + Orientation).
// ============================================================================

#ifndef V1_FAST_9_CUH
#define V1_FAST_9_CUH

#include <cstdint>

#include "common.h"

namespace v1 {

int launchKeypointDetectionOnGpu(const uint8_t* d_blurred, float* d_score_map,
                                 Keypoint* d_candidates, int* d_num_candidates,
                                 int max_candidates, int width, int height,
                                 const ConfigParams& params);

}  // namespace v1

#endif  // V1_FAST_9_CUH
