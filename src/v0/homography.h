// ============================================================================
// File:        homography.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-19
// Description: Header file for 4-point DLT Homography solver and inlier counting.
// ============================================================================

#ifndef HOMOGRAPHY_H
#define HOMOGRAPHY_H

#include <vector>

#include "common.h"

using namespace std;

bool solveHomography4Points(const Keypoint pts_left[4], const Keypoint pts_right[4],
                            Homography& out_H);

int countInliers(const Homography& H, const vector<Keypoint>& kp_left,
                 const vector<Keypoint>& kp_right, const vector<Match>& matches,
                 float inlier_thresh);

bool invertHomography(const Homography& H, Homography& H_inv);

#endif  // HOMOGRAPHY_H
