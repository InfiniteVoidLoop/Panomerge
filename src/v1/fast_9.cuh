// ============================================================================
// File:        fast_9.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 2 FAST-9 header.
// ============================================================================

#ifndef V1_FAST_9_CUH
#define V1_FAST_9_CUH

#include <cstdint>

#include "common.h"

namespace v1 {

int keypointDetection(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                      int* d_num_candidates, int max_candidates, int width, int height,
                      const ConfigParams& params);

}

#endif
