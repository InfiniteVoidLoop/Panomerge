// ============================================================================
// File:        brief.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 3 256-bit Rotated BRIEF descriptor.
// ============================================================================

#include "brief.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <random>

#include "cuda_utils.cuh"

using namespace std;

namespace v1 {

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

__global__ void getDescriptorKernel(const uint8_t* gray, const Keypoint* keypoints, int num_kp,
                                    int width, int height, const BriefPair* patterns,
                                    BinaryDescriptor* descriptors) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_kp) {
        return;
    }

    Keypoint kp = keypoints[id];
    int kx = kp.x;
    int ky = kp.y;

    float cos_a = cos(kp.angle);
    float sin_a = sin(kp.angle);

    uint32_t desc[8] = {0};

    for (int i = 0; i < 256; i++) {
        int dx1 = patterns[i].dx1;
        int dy1 = patterns[i].dy1;
        int dx2 = patterns[i].dx2;
        int dy2 = patterns[i].dy2;

        // NOTE: Rotate the sampling points by keypoint's angle
        int rx1 = dx1 * cos_a - dy1 * sin_a;
        int ry1 = dx1 * sin_a + dy1 * cos_a;

        int rx2 = dx2 * cos_a - dy2 * sin_a;
        int ry2 = dx2 * sin_a + dy2 * cos_a;

        int px1 = kx + rx1;
        int py1 = ky + ry1;
        int px2 = kx + rx2;
        int py2 = ky + ry2;

        px1 = max(0, min(px1, height - 1));
        py1 = max(0, min(py1, width - 1));
        px2 = max(0, min(px2, height - 1));
        py2 = max(0, min(py2, width - 1));

        uint8_t val1 = gray[px1 * width + py1];
        uint8_t val2 = gray[px2 * width + py2];

        if (val1 < val2) {
            desc[i / 32] |= (1u << (i % 32));
        }
    }

    for (int k = 0; k < 8; k++) {
        descriptors[id].data[k] = desc[k];
    }
}

void keypointDescriptor(const uint8_t* d_gray, const Keypoint* d_keypoints, int num_kp,
                        int width, int height, const BriefPair* d_patterns,
                        BinaryDescriptor* d_descriptors) {
    if (num_kp <= 0) {
        return;
    }

    int block = 256;
    int grid = (num_kp + block - 1) / block;
    getDescriptorKernel<<<grid, block>>>(d_gray, d_keypoints, num_kp, width, height, d_patterns,
                                         d_descriptors);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace v1
