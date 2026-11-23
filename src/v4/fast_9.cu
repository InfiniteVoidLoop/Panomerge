// ============================================================================
// File:        fast_9.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 CUDA implementation of Stage 2 FAST-9 Keypoint Detection
//              with stream-enabled async candidate detection so left and right
//              images run concurrently on separate CUDA streams.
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

// Block (16, 16) + radius 3 halo => 22x22 shared grayscale tile
__global__ void fastCornerKernel(const uint8_t* gray, float* score_map, int width, int height,
                                 int threshold) {
    __shared__ uint8_t s_gray[22][22];

    const int tile_w = 22;
    const int tile_size = 22 * 22;
    int tile_row0 = blockIdx.y * blockDim.y - 3;
    int tile_col0 = blockIdx.x * blockDim.x - 3;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x * blockDim.y;

    for (int i = tid; i < tile_size; i += num_threads) {
        int ty = i / tile_w;
        int tx = i % tile_w;
        int gx = min(max(tile_row0 + ty, 0), height - 1);
        int gy = min(max(tile_col0 + tx, 0), width - 1);
        s_gray[ty][tx] = gray[gx * width + gy];
    }
    __syncthreads();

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

    int sx = threadIdx.y + 3;
    int sy = threadIdx.x + 3;

    int center_val = s_gray[sx][sy];
    int high_thresh = center_val + threshold;
    int low_thresh = center_val - threshold;

    // FAST-9 lossless high-speed check on the 4 cardinal circle offsets {0, 4, 8, 12}
    int hi_cnt = 0;
    int lo_cnt = 0;
    for (int c = 0; c < 4; ++c) {
        int idx = c * 4;
        int val = s_gray[sx + offsets[idx][0]][sy + offsets[idx][1]];
        if (val > high_thresh) {
            hi_cnt++;
        } else if (val < low_thresh) {
            lo_cnt++;
        }
    }
    if (hi_cnt < 2 && lo_cnt < 2) {
        score_map[x * width + y] = 0.0f;
        return;
    }

    int brighter_count = 0;
    int darker_count = 0;
    bool is_corner = false;

    for (int k = 0; k < 16 + 8; ++k) {
        int idx = (k < 16) ? k : (k - 16);
        int neighbor_val = s_gray[sx + offsets[idx][0]][sy + offsets[idx][1]];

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
        int neighbor_val = s_gray[sx + offsets[k][0]][sy + offsets[k][1]];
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

    CHECK_CUDA(cudaMemsetAsync(d_num_candidates, 0, sizeof(int), stream));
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
