// ============================================================================
// File:        homography.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-19
// Description: Implementation of 4-point DLT Homography solver and inlier counting.
// ============================================================================

#include "homography.h"

#include <algorithm>
#include <cmath>

using namespace std;

bool solveHomography4Points(const Keypoint pts_left[4], const Keypoint pts_right[4],
                            Homography& out_H) {
    double M[8][9] = {0.0};

    for (int i = 0; i < 4; ++i) {
        double xR = pts_right[i].x, yR = pts_right[i].y;
        double xL = pts_left[i].x, yL = pts_left[i].y;

        M[2 * i][0] = xR;
        M[2 * i][1] = yR;
        M[2 * i][2] = 1.0;
        M[2 * i][6] = -xR * xL;
        M[2 * i][7] = -yR * xL;
        M[2 * i][8] = xL;

        M[2 * i + 1][3] = xR;
        M[2 * i + 1][4] = yR;
        M[2 * i + 1][5] = 1.0;
        M[2 * i + 1][6] = -xR * yL;
        M[2 * i + 1][7] = -yR * yL;
        M[2 * i + 1][8] = yL;
    }

    // NOTE: Gaussian Elimination
    for (int col = 0; col < 8; ++col) {
        int pivot = col;
        for (int row = col + 1; row < 8; ++row) {
            if (std::abs(M[row][col]) > std::abs(M[pivot][col])) {
                pivot = row;
            }
        }
        if (std::abs(M[pivot][col]) < 1e-9) {
            return false;
        }
        for (int k = col; k < 9; ++k) {
            std::swap(M[col][k], M[pivot][k]);
        }
        for (int row = col + 1; row < 8; ++row) {
            double factor = M[row][col] / M[col][col];
            for (int k = col; k < 9; ++k) {
                M[row][k] -= factor * M[col][k];
            }
        }
    }

    // NOTE: Back substitution
    for (int i = 7; i >= 0; --i) {
        double sum = M[i][8];
        for (int j = i + 1; j < 8; ++j) {
            sum -= M[i][j] * out_H.data[j];
        }
        out_H.data[i] = sum / M[i][i];
    }
    out_H.data[8] = 1.0;
    return true;
}

int countInliers(const Homography& H, const vector<Keypoint>& kp_left,
                 const vector<Keypoint>& kp_right, const vector<Match>& matches,
                 float inlier_thresh) {
    int inliers = 0;
    double thresh_sq = inlier_thresh * inlier_thresh;

    for (size_t i = 0; i < matches.size(); ++i) {
        const Keypoint& pL = kp_left[matches[i].idx_a];
        const Keypoint& pR = kp_right[matches[i].idx_b];

        double w = H.data[6] * pR.x + H.data[7] * pR.y + H.data[8];
        if (std::abs(w) < 1e-9) {
            continue;
        }
        double proj_x = (H.data[0] * pR.x + H.data[1] * pR.y + H.data[2]) / w;
        double proj_y = (H.data[3] * pR.x + H.data[4] * pR.y + H.data[5]) / w;

        double dx = proj_x - pL.x;
        double dy = proj_y - pL.y;
        if (dx * dx + dy * dy < thresh_sq) {
            inliers++;
        }
    }
    return inliers;
}
