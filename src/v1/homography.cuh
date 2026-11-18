// ============================================================================
// File:        homography.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA header for Stage 5 Homography Estimation (RANSAC + 4-Point DLT).
// ============================================================================

#ifndef V1_HOMOGRAPHY_CUH
#define V1_HOMOGRAPHY_CUH

#include "common.h"

namespace v1 {

void estimateHomography(const Keypoint* d_kp_left, const Keypoint* d_kp_right,
                        const Match* d_matches, int num_matches, const int* d_samples,
                        int num_iters, float inlier_thresh, Homography* d_cand_H,
                        int* d_inlier_counts, Homography* d_best_H, int* d_best_inliers);

bool invertHomography(const Homography& H, Homography& H_inv);

}  // namespace v1

#endif  // V1_HOMOGRAPHY_CUH
