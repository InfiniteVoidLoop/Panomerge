// ============================================================================
// File:        brief.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-19 08:51:32
// Description: This is the implementation for BRIEF descriptor algorithm
// ============================================================================

#include "brief.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
using namespace std;

vector<BriefPair> generateBriefPattern(int patch_size, uint32_t seed) {
    vector<BriefPair> pattern(256);
    mt19937 rng(seed);
    int limit = patch_size / 3;
    uniform_int_distribution<int> dist(-limit, limit);

    for (int b = 0; b < 256; ++b) {
        pattern[b].dx1 = dist(rng);
        pattern[b].dy1 = dist(rng);
        pattern[b].dx2 = dist(rng);
        pattern[b].dy2 = dist(rng);
    }
    return pattern;
}

BinaryDescriptor getDescriptor(int id, const vector<Keypoint>& keypoints, const Image& gray_img,
                               vector<BriefPair> patterns) {
    const Keypoint& keypoint = keypoints[id];
    BinaryDescriptor descriptor;

    int kx = static_cast<int>(keypoint.x);
    int ky = static_cast<int>(keypoint.y);

    float cos_a = cos(keypoint.angle);
    float sin_a = cos(keypoint.angle);

    for (int i = 0; i < 256; i++) {
        int dx1 = patterns[i].dx1;
        int dy1 = patterns[i].dy1;
        int dx2 = patterns[i].dx2;
        int dy2 = patterns[i].dy2;

        // NOTE: Rotate the sampling points by keypoint's angle
        int rx1 = static_cast<int>(dx1 * cos_a - dy1 * sin_a);
        int ry1 = static_cast<int>(dx1 * sin_a + dy1 * cos_a);

        int rx2 = static_cast<int>(dx2 * cos_a - dy2 * sin_a);
        int ry2 = static_cast<int>(dx2 * sin_a + dy2 * cos_a);

        int px1 = kx + rx1;
        int py1 = ky + ry1;
        int px2 = kx + rx2;
        int py2 = ky + ry2;

        px1 = max(0, min(px1, gray_img.height - 1));
        py1 = max(0, min(py1, gray_img.width - 1));
        px2 = max(0, min(px2, gray_img.height - 1));
        py2 = max(0, min(py2, gray_img.width - 1));

        uint8_t val1 = gray_img.data[px1 * gray_img.width + py1];
        uint8_t val2 = gray_img.data[px2 * gray_img.width + py2];

        if (val1 < val2) {
            descriptor.data[i / 32] |= (1u << (i % 32));
        }
    }
    return descriptor;
}
