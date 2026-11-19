// ============================================================================
// File:        matching.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA header for Stage 4 Feature Matching (Hamming + Lowe's Ratio Test).
// ============================================================================

#ifndef V1_MATCHING_CUH
#define V1_MATCHING_CUH

#include "common.h"

namespace v1 {

int keypointMatching(const BinaryDescriptor* d_desc_left, int num_left,
                     const BinaryDescriptor* d_desc_right, int num_right, float ratio_thresh,
                     Match* d_match_slots, Match* d_matches, int* d_num_matches);

}  // namespace v1

#endif  // V1_MATCHING_CUH
