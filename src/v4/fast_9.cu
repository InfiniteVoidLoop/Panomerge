// ============================================================================
// File:        fast_9.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 Stage 2 stream-enabled FAST-9 keypoint detection.
// ============================================================================

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <algorithm>
#include <cmath>

#include "cuda_utils.cuh"
#include "fast_9.cuh"

using namespace std;

namespace v4 {

__global__ void fastCornerKernel(const uint8_t* gray, float* score_map, int width, int height,
                                 int threshold) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= height || y >= width) {
        return;
    }

    if (x < 3 || x >= height - 3 || y < 3 || y >= width - 3) {
        score_map[x * width + y] = 0.0f;
        return;
    }

    const int offsets[16][2] = {{-3, 0}, {-3, 1},  {-2, 2},  {-1, 3}, {0, 3},  {1, 3},
                                {2, 2},  {3, 1},   {3, 0},   {3, -1}, {2, -2}, {1, -3},
                                {0, -3}, {-1, -3}, {-2, -2}, {-3, -1}};

    int center_val = gray[x * width + y];
    int high_thresh = center_val + threshold;
    int low_thresh = center_val - threshold;

    // Compass pre-test 1 (Vertical: Top p0 & Bottom p8)
    int p0 = gray[(x - 3) * width + y];
    int p8 = gray[(x + 3) * width + y];
    bool v_bright = (p0 > high_thresh || p8 > high_thresh);
    bool v_dark = (p0 < low_thresh || p8 < low_thresh);
    if (!v_bright && !v_dark) {
        score_map[x * width + y] = 0.0f;
        return;
    }

    // Compass pre-test 2 (Horizontal: Right p4 & Left p12)
    int p4 = gray[x * width + (y + 3)];
    int p12 = gray[x * width + (y - 3)];
    bool h_bright = (p4 > high_thresh || p12 > high_thresh);
    bool h_dark = (p4 < low_thresh || p12 < low_thresh);
    if (!(v_bright && h_bright) && !(v_dark && h_dark)) {
        score_map[x * width + y] = 0.0f;
        return;
    }

    int brighter_count = 0;
    int darker_count = 0;
    bool is_corner = false;

    for (int k = 0; k < 16 + 8; ++k) {
        int idx = k % 16;
        int nx = x + offsets[idx][0];
        int ny = y + offsets[idx][1];
        int neighbor_val = gray[nx * width + ny];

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
            is_corner = true;
            break;
        }
    }

    if (!is_corner) {
        score_map[x * width + y] = 0.0f;
        return;
    }

    float score = 0.0f;
    for (int k = 0; k < 16; ++k) {
        int nx = x + offsets[k][0];
        int ny = y + offsets[k][1];
        int neighbor_val = gray[nx * width + ny];
        score += abs(neighbor_val - center_val);
    }
    score_map[x * width + y] = score;
}

// Sparse kernel (>98% pixels have score <= 0): early-exit before neighborhood reads
__global__ void nmsKernel(const float* score_map, int width, int height, int nms_window,
                          Keypoint* candidates, int* num_candidates, int max_candidates) {
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= height || y >= width) {
        return;
    }

    float center_score = score_map[x * width + y];
    if (center_score <= 0.0f) {
        return;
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
                    return;
                }
            }
        }
    }

    int out_idx = atomicAdd(num_candidates, 1);
    if (out_idx < max_candidates) {
        candidates[out_idx].x = x;
        candidates[out_idx].y = y;
        candidates[out_idx].response = center_score;
        candidates[out_idx].angle = 0.0f;
    }
}

__global__ void orientationKernel(const uint8_t* gray, Keypoint* keypoints, int num_kept, int width,
                                  int height, int patch_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_kept) {
        return;
    }

    int kx = keypoints[idx].x;
    int ky = keypoints[idx].y;
    int radius = patch_size / 2;
    float m10 = 0.0f;
    float m01 = 0.0f;

    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            int nx = kx + dx;
            int ny = ky + dy;
            if (nx >= 0 && nx < height && ny >= 0 && ny < width) {
                int pixel_val = gray[nx * width + ny];
                m10 += dx * pixel_val;
                m01 += dy * pixel_val;
            }
        }
    }

    keypoints[idx].angle = atan2(m01, m10);
}

struct KeypointDescCompare {
    __host__ __device__ bool operator()(const Keypoint& a, const Keypoint& b) const {
        if (a.response != b.response) {
            return a.response > b.response;
        }
        if (a.x != b.x) {
            return a.x < b.x;
        }
        return a.y < b.y;
    }
};

void detectCandidatesAsync(const uint8_t* d_gray, float* d_score_map, Keypoint* d_candidates,
                           int* d_num_candidates, int* h_num_candidates_pinned, int max_candidates,
                           int width, int height, const ConfigParams& params, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    fastCornerKernel<<<grid, block, 0, stream>>>(d_gray, d_score_map, width, height,
                                                 params.fast_threshold);
    CHECK_CUDA(cudaGetLastError());

    nmsKernel<<<grid, block, 0, stream>>>(d_score_map, width, height, params.nms_window,
                                          d_candidates, d_num_candidates, max_candidates);
    CHECK_CUDA(cudaGetLastError());

    CHECK_CUDA(cudaMemcpyAsync(h_num_candidates_pinned, d_num_candidates, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
}

int finalizeKeypoints(const uint8_t* d_gray, Keypoint* d_candidates, int num_candidates,
                      int max_candidates, int width, int height, const ConfigParams& params) {
    if (num_candidates > max_candidates) {
        num_candidates = max_candidates;
    }
    if (num_candidates <= 0) {
        return 0;
    }

    thrust::device_ptr<Keypoint> kp_begin(d_candidates);
    thrust::sort(thrust::device, kp_begin, kp_begin + num_candidates, KeypointDescCompare());

    int num_kept = min(num_candidates, params.max_keypoints);
    int threads_1d = 256;
    int blocks_1d = (num_kept + threads_1d - 1) / threads_1d;
    orientationKernel<<<blocks_1d, threads_1d>>>(d_gray, d_candidates, num_kept, width, height,
                                                 params.patch_size);
    CHECK_CUDA(cudaGetLastError());

    return num_kept;
}

}  // namespace v4
