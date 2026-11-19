// ============================================================================
// File:        matching.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 4 Feature Matching on global memory.
// ============================================================================

#include <cuda_runtime.h>

#include "cuda_utils.cuh"
#include "matching.cuh"

namespace v1 {

__global__ void matchKernel(const BinaryDescriptor* desc_left, int num_left,
                            const BinaryDescriptor* desc_right, int num_right, float ratio_thresh,
                            Match* match_slots) {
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

    // NOTE: Lowe's Ratio Test; write to fixed slot i so compaction keeps deterministic order
    if (best_j != -1 && d1 < ratio_thresh * d2) {
        match_slots[i].idx_a = i;
        match_slots[i].idx_b = best_j;
        match_slots[i].distance = d1;
    } else {
        match_slots[i].idx_a = -1;
        match_slots[i].idx_b = -1;
        match_slots[i].distance = 0;
    }
}

__global__ void compactMatchesKernel(const Match* match_slots, int num_left, Match* matches,
                                     int* num_matches) {
    int count = 0;
    for (int i = 0; i < num_left; ++i) {
        if (match_slots[i].idx_a != -1) {
            matches[count++] = match_slots[i];
        }
    }
    *num_matches = count;
}

int keypointMatching(const BinaryDescriptor* d_desc_left, int num_left,
                     const BinaryDescriptor* d_desc_right, int num_right, float ratio_thresh,
                     Match* d_match_slots, Match* d_matches, int* d_num_matches) {
    if (num_left <= 0 || num_right < 2) {
        return 0;
    }

    int block = 256;
    int grid = (num_left + block - 1) / block;
    matchKernel<<<grid, block>>>(d_desc_left, num_left, d_desc_right, num_right, ratio_thresh,
                                 d_match_slots);
    CHECK_CUDA(cudaGetLastError());

    compactMatchesKernel<<<1, 1>>>(d_match_slots, num_left, d_matches, d_num_matches);
    CHECK_CUDA(cudaGetLastError());

    int num_matches = 0;
    CHECK_CUDA(cudaMemcpy(&num_matches, d_num_matches, sizeof(int), cudaMemcpyDeviceToHost));

    return num_matches;
}

}  // namespace v1
