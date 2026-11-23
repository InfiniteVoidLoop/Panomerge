// ============================================================================
// File:        warp_blend.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 CUDA implementation of Stage 6 Warping & Blending with
//              row-range partitioning [row_start, row_end) and CUDA stream
//              support to overlap rendering with async D2H panorama transfers.
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

#include "cuda_utils.cuh"
#include "warp_blend.cuh"

using namespace std;

namespace v4 {

__constant__ double c_H_inv[9];

__device__ __forceinline__ double clampByte(double val) {
    if (val < 0.0) {
        return 0.0;
    }
    if (val > 255.0) {
        return 255.0;
    }
    return val;
}

__device__ void bilinear(const uint8_t* img, int width, int height, double x, double y,
                         uint8_t out_rgb[3]) {
    int x0 = floor(x);
    int y0 = floor(y);
    int x1 = min(x0 + 1, height - 1);
    int y1 = min(y0 + 1, width - 1);

    double wx = x - x0;
    double wy = y - y0;

    double w00 = (1.0 - wx) * (1.0 - wy);
    double w01 = (1.0 - wx) * wy;
    double w10 = wx * (1.0 - wy);
    double w11 = wx * wy;

    int idx00 = (x0 * width + y0) * 3;
    int idx01 = (x0 * width + y1) * 3;
    int idx10 = (x1 * width + y0) * 3;
    int idx11 = (x1 * width + y1) * 3;

    for (int c = 0; c < 3; ++c) {
        out_rgb[c] = clampByte(w00 * img[idx00 + c] + w01 * img[idx01 + c] + w10 * img[idx10 + c] +
                               w11 * img[idx11 + c]);
    }
}

__global__ void warpBlendKernel(const uint8_t* left, int left_w, int left_h, const uint8_t* right,
                                int right_w, int right_h, uint8_t* panorama, int out_w, int out_h,
                                int offset_x, int offset_y, int row_start, int row_end) {
    int base_y = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int out_x = row_start + blockIdx.y * blockDim.y + threadIdx.y;
    if (out_x >= row_end || out_x >= out_h || base_y >= out_w) {
        return;
    }

    int lx = out_x + offset_x;
    bool row_in_left = (lx >= 0 && lx < left_h);
    int base_ly = base_y + offset_y;

    // Row-invariant base terms from __constant__ c_H_inv for 4 horizontal pixels
    double w_base = c_H_inv[6] * lx + c_H_inv[7] * base_ly + c_H_inv[8];
    double nx_base = c_H_inv[0] * lx + c_H_inv[1] * base_ly + c_H_inv[2];
    double ny_base = c_H_inv[3] * lx + c_H_inv[4] * base_ly + c_H_inv[5];

    for (int p = 0; p < 4; ++p) {
        int out_y = base_y + p;
        if (out_y >= out_w) {
            return;
        }

        int ly = base_ly + p;
        bool in_left = row_in_left && (ly >= 0 && ly < left_w);

        double w = w_base + p * c_H_inv[7];
        bool in_right = false;
        double rx = 0.0;
        double ry = 0.0;
        if (fabs(w) > 1e-9) {
            double inv_w = 1.0 / w;
            rx = (nx_base + p * c_H_inv[1]) * inv_w;
            ry = (ny_base + p * c_H_inv[4]) * inv_w;
            in_right = (rx >= 0.0 && rx < right_h - 1 && ry >= 0.0 && ry < right_w - 1);
        }

        int out_idx = (out_x * out_w + out_y) * 3;

        if (in_left && in_right) {
            uint8_t right_rgb[3];
            bilinear(right, right_w, right_h, rx, ry, right_rgb);
            int left_idx = (lx * left_w + ly) * 3;

            double dist_left = left_w - 1 - ly;
            double dist_right = ry;
            double alpha = dist_left / (dist_left + dist_right + 1e-6);
            double inv_alpha = 1.0 - alpha;

            for (int c = 0; c < 3; ++c) {
                panorama[out_idx + c] = alpha * left[left_idx + c] + inv_alpha * right_rgb[c];
            }
        } else if (in_left) {
            int left_idx = (lx * left_w + ly) * 3;
            panorama[out_idx + 0] = left[left_idx + 0];
            panorama[out_idx + 1] = left[left_idx + 1];
            panorama[out_idx + 2] = left[left_idx + 2];
        } else if (in_right) {
            uint8_t right_rgb[3];
            bilinear(right, right_w, right_h, rx, ry, right_rgb);
            panorama[out_idx + 0] = right_rgb[0];
            panorama[out_idx + 1] = right_rgb[1];
            panorama[out_idx + 2] = right_rgb[2];
        } else {
            panorama[out_idx + 0] = 0;
            panorama[out_idx + 1] = 0;
            panorama[out_idx + 2] = 0;
        }
    }
}

void uploadInverseHomography(const Homography& H_inv) {
    CHECK_CUDA(cudaMemcpyToSymbol(c_H_inv, H_inv.data, 9 * sizeof(double)));
}

void warpAndBlendRange(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                       int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                       int offset_x, int offset_y, int row_start, int row_end,
                       cudaStream_t stream) {
    int strip_h = row_end - row_start;
    if (out_w <= 0 || out_h <= 0 || strip_h <= 0) {
        return;
    }

    dim3 block(16, 16);
    int grid_x = ((out_w + 3) / 4 + block.x - 1) / block.x;
    int grid_y = (strip_h + block.y - 1) / block.y;
    dim3 grid(grid_x, grid_y);

    warpBlendKernel<<<grid, block, 0, stream>>>(d_left, left_w, left_h, d_right, right_w, right_h,
                                                d_panorama, out_w, out_h, offset_x, offset_y,
                                                row_start, row_end);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace v4
