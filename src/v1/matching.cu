// ============================================================================
// File:        matching.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 4 Feature Matching on global memory.
// ============================================================================

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include "cuda_utils.cuh"
#include "matching.cuh"

namespace v1 {

__global__ void matchKernel(const BinaryDescriptor* desc_left, int num_left,
                            const BinaryDescriptor* desc_right, int num_right, float ratio_thresh,
                            Match* matches, int* num_matches) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_left) {
        return;
    }

    int d1 = 257;
    int d2 = 257;
    int best_j = -1;

    for (int j = 0; j < num_right; j++) {
        int distance = 0;
        for (int k = 0; k < 8; k++) {
            distance += __popc(desc_left[i].data[k] ^ desc_right[j].data[k]);
        }

        if (distance < d1) {
            d2 = d1;
            d1 = distance;
            best_j = j;
        } else if (distance < d2) {
            d2 = distance;
        }
    }

    // NOTE: Lowe's Ratio Test
    if (best_j != -1 && d1 < ratio_thresh * d2) {
        int out_idx = atomicAdd(num_matches, 1);
        matches[out_idx].idx_a = i;
        matches[out_idx].idx_b = best_j;
        matches[out_idx].distance = d1;
    }
}

struct MatchOrderCompare {
    __host__ __device__ bool operator()(const Match& a, const Match& b) const {
        return a.idx_a < b.idx_a;
    }
};

int keypointMatching(const BinaryDescriptor* d_desc_left, int num_left,
                     const BinaryDescriptor* d_desc_right, int num_right, float ratio_thresh,
                     Match* d_matches, int* d_num_matches) {
    if (num_left <= 0 || num_right < 2) {
        return 0;
    }

    CHECK_CUDA(cudaMemset(d_num_matches, 0, sizeof(int)));

    int block = 256;
    int grid = (num_left + block - 1) / block;
    matchKernel<<<grid, block>>>(d_desc_left, num_left, d_desc_right, num_right, ratio_thresh,
                                 d_matches, d_num_matches);
    CHECK_CUDA(cudaGetLastError());

    int num_matches = 0;
    CHECK_CUDA(cudaMemcpy(&num_matches, d_num_matches, sizeof(int), cudaMemcpyDeviceToHost));

    if (num_matches > 1) {
        thrust::device_ptr<Match> m_begin(d_matches);
        thrust::sort(thrust::device, m_begin, m_begin + num_matches, MatchOrderCompare());
    }

    return num_matches;
}

}  // namespace v1
