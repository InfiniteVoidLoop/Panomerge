// ============================================================================
// File:        homography.cuh
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V1 CUDA Stage 5 homography header.
// ============================================================================

#ifndef V1_HOMOGRAPHY_CUH
#define V1_HOMOGRAPHY_CUH

#include "common.h"

namespace v1 {

void estimateHomography(const Keypoint* d_kp_left, const Keypoint* d_kp_right,
                        const Match* d_matches, int num_matches, uint32_t seed, int num_iters,
                        float inlier_thresh, Homography* d_cand_H, int* d_inlier_counts,
                        Homography* d_best_H, int* d_best_inliers);

bool invertHomography(const Homography& H, Homography& H_inv);

}

#endif
