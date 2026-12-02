// ============================================================================
// File:        matching.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 4 matching header.
// ============================================================================

#ifndef V1_MATCHING_CUH
#define V1_MATCHING_CUH

#include "common.h"

namespace v1 {

int keypointMatching(const BinaryDescriptor* d_desc_left, int num_left,
                     const BinaryDescriptor* d_desc_right, int num_right, float ratio_thresh,
                     Match* d_matches, int* d_num_matches);

}

#endif
