// ============================================================================
// File:        preprocessing.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: V1 CUDA implementation of Stage 1 Preprocessing on global memory.
// ============================================================================

#include "preprocessing.cuh"

#include <cuda_runtime.h>

#include <algorithm>

#include "cuda_utils.cuh"

using namespace std;

namespace v1 {

__global__ void rgbToGrayKernel(const uint8_t* rgb, uint8_t* gray, int width, int height) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) {
        return;
    }

    int gray_idx = py * width + px;
    int rgb_idx = gray_idx * 3;
    float r = rgb[rgb_idx];
    float g = rgb[rgb_idx + 1];
    float b = rgb[rgb_idx + 2];
    gray[gray_idx] = 0.299f * r + 0.587f * g + 0.114f * b;
}

__global__ void boxBlur2DKernel(const uint8_t* gray, uint8_t* blurred, int width, int height,
                                const float* kernel, int kernel_size) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) {
        return;
    }

    int delta = kernel_size / 2;
    float sum = 0.0f;

    for (int ky = -delta; ky <= delta; ++ky) {
        for (int kx = -delta; kx <= delta; ++kx) {
            int img_x = min(max(px + kx, 0), width - 1);
            int img_y = min(max(py + ky, 0), height - 1);
            int idx = img_y * width + img_x;

            float kernel_value = kernel[(ky + delta) * kernel_size + (kx + delta)];
            sum += gray[idx] * kernel_value;
        }
    }

    if (sum < 0.0f) {
        sum = 0.0f;
    } else if (sum > 255.0f) {
        sum = 255.0f;
    }
    blurred[py * width + px] = sum;
}

void launchPreprocessOnGpu(const uint8_t* d_rgb, uint8_t* d_gray_tmp, uint8_t* d_blurred,
                           int width, int height, const float* d_kernel, int filter_width) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    rgbToGrayKernel<<<grid, block>>>(d_rgb, d_gray_tmp, width, height);
    CHECK_CUDA(cudaGetLastError());

    boxBlur2DKernel<<<grid, block>>>(d_gray_tmp, d_blurred, width, height, d_kernel, filter_width);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace v1
