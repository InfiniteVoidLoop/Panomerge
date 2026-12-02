// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V4 stream-enabled Stage 2 header.
// ============================================================================

#ifndef V4_FAST_9_CUH
#define V4_FAST_9_CUH

#include <cuda_runtime.h>

#include <cstdint>

#include "common.h"

namespace v4 {

void detectCandidatesAsync(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                           int* d_num_candidates, int* h_num_candidates_pinned, int max_candidates,
                           int width, int height, const ConfigParams& params,
                           cudaStream_t stream = 0);

int finalizeKeypoints(const uint8_t* d_gray, Keypoint* d_candidates, int num_candidates,
                      int max_candidates, int width, int height, const ConfigParams& params);

}

#endif
