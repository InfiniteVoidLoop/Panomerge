// ============================================================================
// File:        warp_blend.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 6 Inverse Warping & Linear Feathering.
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

#include "cuda_utils.cuh"
#include "warp_blend.cuh"

using namespace std;

namespace v1 {

__device__ void bilinear(const uint8_t* img, int width, int height, double x, double y,
                         uint8_t out_rgb[3]) {
    int x0 = floor(x);
    int y0 = floor(y);
    int x1 = min(x0 + 1, height - 1);
    int y1 = min(y0 + 1, width - 1);

    double wx = x - x0;
    double wy = y - y0;

    int idx00 = (x0 * width + y0) * 3;
    int idx01 = (x0 * width + y1) * 3;
    int idx10 = (x1 * width + y0) * 3;
    int idx11 = (x1 * width + y1) * 3;

    for (int c = 0; c < 3; ++c) {
        double val = (1.0 - wx) * (1.0 - wy) * img[idx00 + c] +
                     (1.0 - wx) * wy * img[idx01 + c] +
                     wx * (1.0 - wy) * img[idx10 + c] +
                     wx * wy * img[idx11 + c];
        if (val < 0.0) {
            val = 0.0;
        } else if (val > 255.0) {
            val = 255.0;
        }
        out_rgb[c] = val;
    }
}

__global__ void warpBlendKernel(const uint8_t* left, int left_w, int left_h, const uint8_t* right,
                                int right_w, int right_h, uint8_t* panorama, int out_w, int out_h,
                                int offset_x, int offset_y, Homography H_inv) {
    int out_y = blockIdx.x * blockDim.x + threadIdx.x;
    int out_x = blockIdx.y * blockDim.y + threadIdx.y;
    if (out_x >= out_h || out_y >= out_w) {
        return;
    }

    int lx = out_x + offset_x;
    int ly = out_y + offset_y;

    bool in_left = (lx >= 0 && lx < left_h && ly >= 0 && ly < left_w);

    double w = H_inv.data[6] * lx + H_inv.data[7] * ly + H_inv.data[8];
    bool in_right = false;
    double rx = 0.0;
    double ry = 0.0;
    if (fabs(w) > 1e-9) {
        rx = (H_inv.data[0] * lx + H_inv.data[1] * ly + H_inv.data[2]) / w;
        ry = (H_inv.data[3] * lx + H_inv.data[4] * ly + H_inv.data[5]) / w;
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

        for (int c = 0; c < 3; ++c) {
            double blended = alpha * left[left_idx + c] + (1.0 - alpha) * right_rgb[c];
            panorama[out_idx + c] = blended;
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

void computeOutputBounds(int left_w, int left_h, int right_w, int right_h, const Homography& H,
                         int& out_w, int& out_h, int& offset_x, int& offset_y) {
    double corners_r[4][2] = {{0.0, 0.0},
                              {0.0, right_w - 1.0},
                              {right_h - 1.0, 0.0},
                              {right_h - 1.0, right_w - 1.0}};

    double min_x = 0.0, max_x = left_h - 1.0;
    double min_y = 0.0, max_y = left_w - 1.0;

    for (int i = 0; i < 4; ++i) {
        double rx = corners_r[i][0];
        double ry = corners_r[i][1];
        double w = H.data[6] * rx + H.data[7] * ry + H.data[8];
        if (abs(w) > 1e-9) {
            double px = (H.data[0] * rx + H.data[1] * ry + H.data[2]) / w;
            double py = (H.data[3] * rx + H.data[4] * ry + H.data[5]) / w;
            min_x = min(min_x, px);
            max_x = max(max_x, px);
            min_y = min(min_y, py);
            max_y = max(max_y, py);
        }
    }

    offset_x = floor(min_x);
    offset_y = floor(min_y);
    out_h = ceil(max_x) - offset_x + 1;
    out_w = ceil(max_y) - offset_y + 1;

    out_h = min(max(out_h, left_h), left_h * 3);
    out_w = min(max(out_w, left_w), left_w * 3);
}

void warpAndBlend(const uint8_t* d_left, int left_w, int left_h, const uint8_t* d_right,
                  int right_w, int right_h, uint8_t* d_panorama, int out_w, int out_h,
                  int offset_x, int offset_y, const Homography& H_inv) {
    dim3 block(16, 16);
    dim3 grid((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y);

    warpBlendKernel<<<grid, block>>>(d_left, left_w, left_h, d_right, right_w, right_h, d_panorama,
                                     out_w, out_h, offset_x, offset_y, H_inv);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace v1
