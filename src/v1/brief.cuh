// ============================================================================
// File:        brief.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 3 BRIEF header.
// ============================================================================

#ifndef V1_BRIEF_CUH
#define V1_BRIEF_CUH

#include <cstdint>
#include <vector>

#include "common.h"

namespace v1 {

std::vector<BriefPair> generateBriefPattern(int patch_size, uint32_t seed);

void keypointDescriptor(const uint8_t* d_gray, const Keypoint* d_keypoints, int num_kp,
                        int width, int height, const BriefPair* d_patterns,
                        BinaryDescriptor* d_descriptors);

}

#endif
