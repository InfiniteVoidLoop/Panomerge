// ============================================================================
// File:        brief.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA header for Stage 3 Feature Description (256-bit Rotated BRIEF).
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

}  // namespace v1

#endif  // V1_BRIEF_CUH
