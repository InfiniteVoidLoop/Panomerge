// ============================================================================
// File:        brief.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// // Created:     2026-10-19 08:30:06
// Description: This is header file for BRIEF descriptor algorithm.
// ============================================================================

#ifndef BRIEF_H
#define BRIEF_H
#include <vector>

#include "common.h"

using namespace std;

vector<BriefPair> generateBriefPattern(int patch_size, uint32_t seed);
BinaryDescriptor getDescriptor(int id, const vector<Keypoint>& keypoints,
                               const Image& gray_img, vector<BriefPair> patterns);
#endif
