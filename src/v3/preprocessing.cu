// ============================================================================
// File:        preprocessing.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V3 CUDA implementation of Stage 1 fusing RGB->Grayscale into
//              shared memory tile loading for 2D Box Blur with constant weights.
// ============================================================================

#include "preprocessing.cuh"

#include <cuda_runtime.h>

#include <algorithm>

#include "cuda_utils.cuh"

using namespace std;

namespace v3 {

__constant__ float c_blur_kernel[49];  // Supports up to 7x7 filter

// Block (16, 16) + halo up to radius 3 => max tile width 22
__global__ void fusedPreprocessKernel(const uint8_t* __restrict__ rgb,
                                      uint8_t* __restrict__ blurred, int width, int height,
                                      int kernel_size) {
    __shared__ uint8_t s_gray[22][22];

    int delta = kernel_size / 2;
    int tile_w = blockDim.x + 2 * delta;
    int tile_h = blockDim.y + 2 * delta;
    int tile_size = tile_w * tile_h;

    int tile_x0 = blockIdx.x * blockDim.x - delta;
    int tile_y0 = blockIdx.y * blockDim.y - delta;
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x * blockDim.y;

    // Load shared tile directly from RGB global memory and fuse RGB -> Grayscale
    for (int i = tid; i < tile_size; i += num_threads) {
        int ty = i / tile_w;
        int tx = i % tile_w;
        int gx = min(max(tile_x0 + tx, 0), width - 1);
        int gy = min(max(tile_y0 + ty, 0), height - 1);

        int rgb_idx = (gy * width + gx) * 3;
        float r = rgb[rgb_idx];
        float g = rgb[rgb_idx + 1];
        float b = rgb[rgb_idx + 2];
        s_gray[ty][tx] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
    __syncthreads();

    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) {
        return;
    }

    int sx = threadIdx.x + delta;
    int sy = threadIdx.y + delta;
    float sum = 0.0f;

    for (int ky = -delta; ky <= delta; ++ky) {
        for (int kx = -delta; kx <= delta; ++kx) {
            float kernel_value = c_blur_kernel[(ky + delta) * kernel_size + (kx + delta)];
            sum += s_gray[sy + ky][sx + kx] * kernel_value;
        }
    }

    if (sum < 0.0f) {
        sum = 0.0f;
    } else if (sum > 255.0f) {
        sum = 255.0f;
    }
    blurred[py * width + px] = sum;
}

void uploadBlurKernel(const float* h_kernel, int filter_width) {
    int count = min(filter_width * filter_width, 49);
    CHECK_CUDA(cudaMemcpyToSymbol(c_blur_kernel, h_kernel, count * sizeof(float)));
}

void preprocessing(const uint8_t* d_rgb, uint8_t* d_blurred, int width, int height,
                   int filter_width) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    fusedPreprocessKernel<<<grid, block>>>(d_rgb, d_blurred, width, height, filter_width);
    CHECK_CUDA(cudaGetLastError());
}

}  // namespace v3
