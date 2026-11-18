// ============================================================================
// File:        v1_basic.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: Version 1 (Basic CUDA) GPU implementation of Panorama Stitching.
//              Currently ported: Stage 1 (Preprocessing).
//              Stages 2-6 temporarily invoke V0 CPU helpers until ported step by step.
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "common.h"
#include "cuda_utils.cuh"
#include "versions.h"

using namespace std;

// ============================================================================
// STAGE 1 KERNELS: PREPROCESSING (RGB -> Grayscale -> 2D Box Blur)
// ============================================================================

__global__ void rgbToGray(const uint8_t* rgb, uint8_t* gray, int width, int height) {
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

__global__ void blurImage(const uint8_t* gray, uint8_t* blurred, int width, int height,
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

// ============================================================================
// STAGE 1 HOST DRIVER
// ============================================================================

static void preprocessing(const uint8_t* d_rgb, uint8_t* d_gray_tmp, uint8_t* d_blurred, int width,
                          int height, const float* d_kernel, int filter_width) {
    dim3 blockSize(16, 16);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    rgbToGray<<<gridSize, blockSize>>>(d_rgb, d_gray_tmp, width, height);
    CHECK_CUDA(cudaGetLastError());

    blurImage<<<gridSize, blockSize>>>(d_gray_tmp, d_blurred, width, height, d_kernel,
                                       filter_width);
    CHECK_CUDA(cudaGetLastError());
}

// ============================================================================
// TOP-LEVEL V1 PIPELINE ENTRY POINT
// ============================================================================

Image run_v1_basic(const Image& left, const Image& right, const ConfigParams& params,
                   Homography& out_H, TimeProcessing& timing) {
    GpuTimer gpu_timer;
    CpuTimer cpu_timer;

    size_t left_pixels = (size_t)left.width * left.height;
    size_t right_pixels = (size_t)right.width * right.height;
    size_t left_rgb_bytes = left_pixels * 3 * sizeof(uint8_t);
    size_t right_rgb_bytes = right_pixels * 3 * sizeof(uint8_t);
    size_t left_gray_bytes = left_pixels * sizeof(uint8_t);
    size_t right_gray_bytes = right_pixels * sizeof(uint8_t);

    int kernel_size = params.filter_width * params.filter_width;
    size_t kernel_bytes = (size_t)kernel_size * sizeof(float);
    vector<float> h_blur_kernel(kernel_size, 1.0f / kernel_size);

    // Allocate device memory (excluded from stage kernel timing)
    uint8_t *d_rgb_left = nullptr, *d_rgb_right = nullptr;
    uint8_t *d_gray_tmp_left = nullptr, *d_gray_tmp_right = nullptr;
    uint8_t *d_blur_left = nullptr, *d_blur_right = nullptr;
    float* d_blur_kernel = nullptr;

    CHECK_CUDA(cudaMalloc(&d_rgb_left, left_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_rgb_right, right_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_gray_tmp_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_gray_tmp_right, right_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_right, right_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_kernel, kernel_bytes));

    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(d_rgb_left, left.data, left_rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rgb_right, right.data, right_rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(
        cudaMemcpy(d_blur_kernel, h_blur_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));
    gpu_timer.Stop();
    timing.transfer_ms = gpu_timer.Elapsed();

    // Stage 1 (GPU): Preprocessing (RGB -> Grayscale -> 2D Box Blur)
    gpu_timer.Start();
    preprocessing(d_rgb_left, d_gray_tmp_left, d_blur_left, left.width, left.height, d_blur_kernel,
                  params.filter_width);
    preprocessing(d_rgb_right, d_gray_tmp_right, d_blur_right, right.width, right.height,
                  d_blur_kernel, params.filter_width);
    gpu_timer.Stop();
    timing.preprocess_ms = gpu_timer.Elapsed();

    Image gray_left(left.width, left.height, 1);
    Image gray_right(right.width, right.height, 1);

    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(gray_left.data, d_blur_left, left_gray_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(gray_right.data, d_blur_right, right_gray_bytes, cudaMemcpyDeviceToHost));
    gpu_timer.Stop();
    timing.transfer_ms += gpu_timer.Elapsed();

    CHECK_CUDA(cudaFree(d_rgb_left));
    CHECK_CUDA(cudaFree(d_rgb_right));
    CHECK_CUDA(cudaFree(d_gray_tmp_left));
    CHECK_CUDA(cudaFree(d_gray_tmp_right));
    CHECK_CUDA(cudaFree(d_blur_left));
    CHECK_CUDA(cudaFree(d_blur_right));
    CHECK_CUDA(cudaFree(d_blur_kernel));

    // Stage 2 (Temporary CPU fallback until Stage 2 GPU kernel is ported)
    cpu_timer.Start();
    vector<Keypoint> kp_left = keypointDetection(gray_left, params);
    vector<Keypoint> kp_right = keypointDetection(gray_right, params);
    cpu_timer.Stop();
    timing.keypoints_ms = cpu_timer.Elapsed();
    timing.num_kp_left = kp_left.size();
    timing.num_kp_right = kp_right.size();

    // Stage 3 (Temporary CPU fallback)
    cpu_timer.Start();
    vector<BinaryDescriptor> desc_left = keypointDescriptor(gray_left, kp_left, params);
    vector<BinaryDescriptor> desc_right = keypointDescriptor(gray_right, kp_right, params);
    cpu_timer.Stop();
    timing.descriptors_ms = cpu_timer.Elapsed();

    // Stage 4 (Temporary CPU fallback)
    cpu_timer.Start();
    vector<Match> matches = keypointMatching(desc_left, desc_right, params);
    cpu_timer.Stop();
    timing.matching_ms = cpu_timer.Elapsed();
    timing.num_matches = matches.size();

    // Stage 5 (Temporary CPU fallback)
    cpu_timer.Start();
    out_H = estimateHomography(kp_left, kp_right, matches, params, timing.num_inliers);
    cpu_timer.Stop();
    timing.homography_ms = cpu_timer.Elapsed();

    // Stage 6 (Temporary CPU fallback)
    cpu_timer.Start();
    Image panorama = warpAndBlend(left, right, out_H);
    cpu_timer.Stop();
    timing.warping_ms = cpu_timer.Elapsed();

    return panorama;
}
