// ============================================================================
// File:        fast_9.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 23:34:30
// Description:  This is implementation file for FAST-9 keypoint detection algorithm.
// ============================================================================

#include "fast_9.h"

#include <cmath>

#include "common.h"

using namespace std;

// NOTE: Clockwise order offsets {dx (row), dy (col)}
static const int FAST_OFFSETS[16][2] = {
    {-3, 0},   // 0  (top)
    {-3, 1},   // 1
    {-2, 2},   // 2
    {-1, 3},   // 3
    {0, 3},    // 4  (right)
    {1, 3},    // 5
    {2, 2},    // 6
    {3, 1},    // 7
    {3, 0},    // 8  (bottom)
    {3, -1},   // 9
    {2, -2},   // 10
    {1, -3},   // 11
    {0, -3},   // 12 (left)
    {-1, -3},  // 13
    {-2, -2},  // 14
    {-3, -1}   // 15
};

bool isCorner(const Image& gray_img, int x, int y, int threshold) {
    // Boundary check: x is row (height), y is col (width)
    if (x < 3 || x >= gray_img.height - 3 || y < 3 || y >= gray_img.width - 3) {
        return false;
    }

    int center_val = gray_img.data[x * gray_img.width + y];
    int high_thresh = center_val + threshold;
    int low_thresh = center_val - threshold;

    int brighter_count = 0;
    int darker_count = 0;

    // Loop 16 + 8 steps to handle contiguous arcs wrapping around index 15 -> 0
    for (int k = 0; k < 16 + 8; ++k) {
        int idx = k % 16;
        int nx = x + FAST_OFFSETS[idx][0];
        int ny = y + FAST_OFFSETS[idx][1];
        int neighbor_val = gray_img.data[nx * gray_img.width + ny];

        if (neighbor_val > high_thresh) {
            brighter_count++;
            darker_count = 0;
        } else if (neighbor_val < low_thresh) {
            darker_count++;
            brighter_count = 0;
        } else {
            brighter_count = 0;
            darker_count = 0;
        }

        if (brighter_count >= 9 || darker_count >= 9) {
            return true;
        }
    }

    return false;
}

float cornerScore(const Image& gray_img, int x, int y) {
    int center_val = gray_img.data[x * gray_img.width + y];
    float score = 0.0f;

    for (int k = 0; k < 16; ++k) {
        int nx = x + FAST_OFFSETS[k][0];
        int ny = y + FAST_OFFSETS[k][1];
        int neighbor_val = gray_img.data[nx * gray_img.width + ny];
        score += abs(neighbor_val - center_val);
    }

    return score;
}

bool isLocalMax(const float* score_map, int width, int height, int x, int y, int nms_window) {
    float center_score = score_map[x * width + y];
    if (center_score <= 0.0f) {
        return false;
    }

    int radius = nms_window / 2;
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < height && ny >= 0 && ny < width) {
                if (score_map[nx * width + ny] >= center_score) {
                    return false;
                }
            }
        }
    }

    return true;
}

float computeOrientation(const Image& gray_img, int x, int y, int patch_size) {
    int radius = patch_size / 2;
    float m10 = 0.0f;
    float m01 = 0.0f;
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx >= 0 && nx < gray_img.height && ny >= 0 && ny < gray_img.width) {
                int pixel_val = gray_img.data[nx * gray_img.width + ny];
                m10 += dx * pixel_val;
                m01 += dy * pixel_val;
            }
        }
    }
    return atan2(m01, m10);
}
