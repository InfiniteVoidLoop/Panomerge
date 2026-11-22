// ============================================================================
// File:        homography.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 5 RANSAC + 4-Point DLT Homography.
// ============================================================================

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <cmath>

#include "cuda_utils.cuh"
#include "homography.cuh"

namespace v1 {

__device__ bool solveHomography4Points(const Keypoint pts_left[4], const Keypoint pts_right[4],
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
            if (fabs(M[row][col]) > fabs(M[pivot][col])) {
                pivot = row;
            }
        }
        if (fabs(M[pivot][col]) < 1e-9) {
            return false;
        }
        for (int k = col; k < 9; ++k) {
            double tmp = M[col][k];
            M[col][k] = M[pivot][k];
            M[pivot][k] = tmp;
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

__device__ int countInliers(const Homography& H, const Keypoint* kp_left, const Keypoint* kp_right,
                            const Match* matches, int num_matches, float inlier_thresh) {
    int inliers = 0;
    double thresh_sq = inlier_thresh * inlier_thresh;

    for (int i = 0; i < num_matches; ++i) {
        Keypoint pL = kp_left[matches[i].idx_a];
        Keypoint pR = kp_right[matches[i].idx_b];

        double w = H.data[6] * pR.x + H.data[7] * pR.y + H.data[8];
        if (fabs(w) < 1e-9) {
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

__global__ void ransacKernel(const Keypoint* kp_left, const Keypoint* kp_right,
                             const Match* matches, int num_matches, uint32_t seed, int num_iters,
                             float inlier_thresh, Homography* cand_H, int* inlier_counts) {
    int iter = blockIdx.x * blockDim.x + threadIdx.x;
    if (iter >= num_iters || num_matches < 4) {
        return;
    }

    curandStatePhilox4_32_10_t state;
    curand_init(seed, iter, 0, &state);

    Keypoint sample_left[4], sample_right[4];
    for (int k = 0; k < 4; ++k) {
        int idx = curand(&state) % num_matches;
        sample_left[k] = kp_left[matches[idx].idx_a];
        sample_right[k] = kp_right[matches[idx].idx_b];
    }

    Homography H_cand;
    if (!solveHomography4Points(sample_left, sample_right, H_cand)) {
        inlier_counts[iter] = -1;
        return;
    }

    cand_H[iter] = H_cand;
    inlier_counts[iter] = countInliers(H_cand, kp_left, kp_right, matches, num_matches, inlier_thresh);
}

__global__ void selectBestKernel(const Homography* cand_H, const int* inlier_counts, int num_iters,
                                 Homography* best_H, int* best_inliers) {
    __shared__ int s_count[256];
    __shared__ int s_idx[256];

    int tid = threadIdx.x;
    int local_count = -1;
    int local_idx = num_iters;

    for (int iter = tid; iter < num_iters; iter += blockDim.x) {
        int c = inlier_counts[iter];
        if (c > local_count || (c == local_count && iter < local_idx)) {
            local_count = c;
            local_idx = iter;
        }
    }

    s_count[tid] = local_count;
    s_idx[tid] = local_idx;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int other_count = s_count[tid + stride];
            int other_idx = s_idx[tid + stride];
            if (other_count > s_count[tid] ||
                (other_count == s_count[tid] && other_idx < s_idx[tid])) {
                s_count[tid] = other_count;
                s_idx[tid] = other_idx;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (s_count[0] > 0) {
            *best_inliers = s_count[0];
            *best_H = cand_H[s_idx[0]];
        } else {
            *best_inliers = 0;
            best_H->data[0] = 1.0; best_H->data[1] = 0.0; best_H->data[2] = 0.0;
            best_H->data[3] = 0.0; best_H->data[4] = 1.0; best_H->data[5] = 0.0;
            best_H->data[6] = 0.0; best_H->data[7] = 0.0; best_H->data[8] = 1.0;
        }
    }
}

void estimateHomography(const Keypoint* d_kp_left, const Keypoint* d_kp_right,
                        const Match* d_matches, int num_matches, uint32_t seed, int num_iters,
                        float inlier_thresh, Homography* d_cand_H, int* d_inlier_counts,
                        Homography* d_best_H, int* d_best_inliers) {
    if (num_matches < 4 || num_iters <= 0) {
        CHECK_CUDA(cudaMemset(d_best_inliers, 0, sizeof(int)));
        Homography identity;
        CHECK_CUDA(cudaMemcpy(d_best_H, &identity, sizeof(Homography), cudaMemcpyHostToDevice));
        return;
    }

    int block = 256;
    int grid = (num_iters + block - 1) / block;
    ransacKernel<<<grid, block>>>(d_kp_left, d_kp_right, d_matches, num_matches, seed, num_iters,
                                  inlier_thresh, d_cand_H, d_inlier_counts);
    CHECK_CUDA(cudaGetLastError());

    selectBestKernel<<<1, 256>>>(d_cand_H, d_inlier_counts, num_iters, d_best_H, d_best_inliers);
    CHECK_CUDA(cudaGetLastError());
}

bool invertHomography(const Homography& H, Homography& H_inv) {
    const double* m = H.data;

    double c00 =  (m[4] * m[8] - m[5] * m[7]);
    double c01 = -(m[3] * m[8] - m[5] * m[6]);
    double c02 =  (m[3] * m[7] - m[4] * m[6]);

    double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (abs(det) < 1e-12) {
        return false;
    }

    double inv_det = 1.0 / det;

    H_inv.data[0] = c00 * inv_det;
    H_inv.data[1] = -(m[1] * m[8] - m[2] * m[7]) * inv_det;
    H_inv.data[2] =  (m[1] * m[5] - m[2] * m[4]) * inv_det;

    H_inv.data[3] = c01 * inv_det;
    H_inv.data[4] =  (m[0] * m[8] - m[2] * m[6]) * inv_det;
    H_inv.data[5] = -(m[0] * m[5] - m[2] * m[3]) * inv_det;

    H_inv.data[6] = c02 * inv_det;
    H_inv.data[7] = -(m[0] * m[7] - m[1] * m[6]) * inv_det;
    H_inv.data[8] =  (m[0] * m[4] - m[1] * m[3]) * inv_det;

    return true;
}

}  // namespace v1
