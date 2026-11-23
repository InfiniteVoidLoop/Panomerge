// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 CUDA header for stream-enabled Stage 2 FAST-9 Keypoint
//              Detection, split into async candidate detection and post-sync
//              Top-K sorting + orientation.
// ============================================================================

#ifndef V4_FAST_9_CUH
#define V4_FAST_9_CUH

#include <cuda_runtime.h>

#include <cstdint>

#include "common.h"

namespace v4 {

// Asynchronous pixel-level phase: FAST-9 + NMS + async D2H of candidate count
void detectCandidatesAsync(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                           int* d_num_candidates, int* h_num_candidates_pinned, int max_candidates,
                           int width, int height, const ConfigParams& params,
                           cudaStream_t stream = 0);

// Post-sync phase: Top-K sort + orientation calculation
int finalizeKeypoints(const uint8_t* d_gray, Keypoint* d_candidates, int num_candidates,
                      int max_candidates, int width, int height, const ConfigParams& params);

}  // namespace v4

#endif  // V4_FAST_9_CUH
