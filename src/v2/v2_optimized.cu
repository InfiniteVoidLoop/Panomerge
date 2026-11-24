// ============================================================================
// File:        v2_optimized.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-19
// Description: V2 GPU pipeline (kernel optimizations, pageable host memory).
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "common.h"
#include "cuda_utils.cuh"
#include "fast_9.cuh"
#include "preprocessing.cuh"
#include "v1/brief.cuh"
#include "v1/homography.cuh"
#include "v1/matching.cuh"
#include "v1/warp_blend.cuh"
#include "versions.h"
#include "warp_blend.cuh"

using namespace std;

Image run_v2_optimized(const Image& left, const Image& right, const ConfigParams& params,
                       Homography& out_H, TimeProcessing& timing) {
    GpuTimer gpu_timer;

    size_t left_pixels = (size_t)left.width * left.height;
    size_t right_pixels = (size_t)right.width * right.height;
    size_t max_pixels = max(left_pixels, right_pixels);

    size_t left_rgb_bytes = left_pixels * 3 * sizeof(uint8_t);
    size_t right_rgb_bytes = right_pixels * 3 * sizeof(uint8_t);
    size_t left_gray_bytes = left_pixels * sizeof(uint8_t);
    size_t right_gray_bytes = right_pixels * sizeof(uint8_t);

    int k_elems = params.filter_width * params.filter_width;
    vector<float> h_blur_kernel(k_elems, 1.0f / k_elems);

    vector<BriefPair> h_patterns =
        v1::generateBriefPattern(params.patch_size, params.random_seed);
    size_t pattern_bytes = h_patterns.size() * sizeof(BriefPair);

    int max_candidates = max_pixels;
    int max_kept = params.max_keypoints;
    int num_iters = params.ransac_iterations;

    // Allocate device memory (d_gray_tmp_* and d_blur_kernel eliminated by Stage 1 fusion/constant)
    uint8_t *d_rgb_left = nullptr, *d_rgb_right = nullptr;
    uint8_t *d_blur_left = nullptr, *d_blur_right = nullptr;

    float* d_score_map = nullptr;
    Keypoint* d_kp_left = nullptr;
    Keypoint* d_kp_right = nullptr;
    int* d_num_candidates = nullptr;

    BriefPair* d_patterns = nullptr;
    BinaryDescriptor* d_desc_left = nullptr;
    BinaryDescriptor* d_desc_right = nullptr;

    Match* d_matches = nullptr;
    int* d_num_matches = nullptr;

    Homography* d_cand_H = nullptr;
    int* d_inlier_counts = nullptr;
    Homography* d_best_H = nullptr;
    int* d_best_inliers = nullptr;

    CHECK_CUDA(cudaMalloc(&d_rgb_left, left_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_rgb_right, right_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_right, right_gray_bytes));

    CHECK_CUDA(cudaMalloc(&d_score_map, max_pixels * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kp_left, max_candidates * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_kp_right, max_candidates * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_num_candidates, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_patterns, pattern_bytes));
    CHECK_CUDA(cudaMalloc(&d_desc_left, max_kept * sizeof(BinaryDescriptor)));
    CHECK_CUDA(cudaMalloc(&d_desc_right, max_kept * sizeof(BinaryDescriptor)));

    CHECK_CUDA(cudaMalloc(&d_matches, max_kept * sizeof(Match)));
    CHECK_CUDA(cudaMalloc(&d_num_matches, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_cand_H, num_iters * sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_inlier_counts, num_iters * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_best_H, sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_best_inliers, sizeof(int)));

    // Pageable H2D transfers + constant blur kernel upload
    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(d_rgb_left, left.data, left_rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rgb_right, right.data, right_rgb_bytes, cudaMemcpyHostToDevice));
    v2::uploadBlurKernel(h_blur_kernel.data(), params.filter_width);
    CHECK_CUDA(cudaMemcpy(d_patterns, h_patterns.data(), pattern_bytes, cudaMemcpyHostToDevice));
    gpu_timer.Stop();
    timing.transfer_ms = gpu_timer.Elapsed();

    // Stage 1 (GPU): Fused RGB -> Grayscale + Shared-Tile 2D Box Blur
    gpu_timer.Start();
    v2::preprocessing(d_rgb_left, d_blur_left, left.width, left.height, params.filter_width);
    v2::preprocessing(d_rgb_right, d_blur_right, right.width, right.height, params.filter_width);
    gpu_timer.Stop();
    timing.preprocess_ms = gpu_timer.Elapsed();

    // Stage 2 (GPU): Shared-Tile FAST-9 + Early Rejection + NMS + Top-K + Orientation
    gpu_timer.Start();
    int num_kp_left = v2::keypointDetection(d_blur_left, d_score_map, d_kp_left, d_num_candidates,
                                            max_candidates, left.width, left.height, params);
    int num_kp_right = v2::keypointDetection(d_blur_right, d_score_map, d_kp_right, d_num_candidates,
                                             max_candidates, right.width, right.height, params);
    gpu_timer.Stop();
    timing.keypoints_ms = gpu_timer.Elapsed();
    timing.num_kp_left = num_kp_left;
    timing.num_kp_right = num_kp_right;

    // Stage 3 (GPU): Feature Description (256-bit Rotated BRIEF)
    gpu_timer.Start();
    v1::keypointDescriptor(d_blur_left, d_kp_left, num_kp_left, left.width, left.height,
                           d_patterns, d_desc_left);
    v1::keypointDescriptor(d_blur_right, d_kp_right, num_kp_right, right.width, right.height,
                           d_patterns, d_desc_right);
    gpu_timer.Stop();
    timing.descriptors_ms = gpu_timer.Elapsed();

    // Stage 4 (GPU): Feature Matching (Brute-Force Hamming + Lowe's Ratio Test)
    gpu_timer.Start();
    int num_matches = v1::keypointMatching(d_desc_left, num_kp_left, d_desc_right, num_kp_right,
                                           params.ratio_thresh, d_matches, d_num_matches);
    gpu_timer.Stop();
    timing.matching_ms = gpu_timer.Elapsed();
    timing.num_matches = num_matches;

    // Stage 5 (GPU): Homography Estimation (GPU-side RANSAC Sampling + 4-Point DLT)
    gpu_timer.Start();
    v1::estimateHomography(d_kp_left, d_kp_right, d_matches, num_matches, params.random_seed,
                           num_iters, params.ransac_inlier_thresh, d_cand_H, d_inlier_counts,
                           d_best_H, d_best_inliers);
    gpu_timer.Stop();
    timing.homography_ms = gpu_timer.Elapsed();

    // Pageable D2H copy of estimated Homography & inlier count
    int best_inliers = 0;
    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(&out_H, d_best_H, sizeof(Homography), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&best_inliers, d_best_inliers, sizeof(int), cudaMemcpyDeviceToHost));
    gpu_timer.Stop();
    timing.transfer_ms += gpu_timer.Elapsed();
    timing.num_inliers = best_inliers;

    // Stage 6 (GPU): Constant-Cache FP32 H_inv + Single Reciprocal Warping & Blending
    Homography H_inv;
    Image panorama;
    if (!v1::invertHomography(out_H, H_inv)) {
        timing.warping_ms = 0.0;
        panorama = left;
    } else {
        int out_w = 0, out_h = 0, offset_x = 0, offset_y = 0;
        v1::computeOutputBounds(left.width, left.height, right.width, right.height, out_H, out_w,
                                out_h, offset_x, offset_y);

        size_t out_bytes = (size_t)out_w * out_h * 3 * sizeof(uint8_t);
        uint8_t* d_panorama = nullptr;
        CHECK_CUDA(cudaMalloc(&d_panorama, out_bytes));

        gpu_timer.Start();
        v2::warpAndBlend(d_rgb_left, left.width, left.height, d_rgb_right, right.width,
                         right.height, d_panorama, out_w, out_h, offset_x, offset_y, H_inv);
        gpu_timer.Stop();
        timing.warping_ms = gpu_timer.Elapsed();

        panorama = Image(out_w, out_h, 3, false);
        gpu_timer.Start();
        CHECK_CUDA(cudaMemcpy(panorama.data, d_panorama, out_bytes, cudaMemcpyDeviceToHost));
        gpu_timer.Stop();
        timing.transfer_ms += gpu_timer.Elapsed();

        CHECK_CUDA(cudaFree(d_panorama));
    }

    CHECK_CUDA(cudaFree(d_rgb_left));
    CHECK_CUDA(cudaFree(d_rgb_right));
    CHECK_CUDA(cudaFree(d_blur_left));
    CHECK_CUDA(cudaFree(d_blur_right));
    CHECK_CUDA(cudaFree(d_score_map));
    CHECK_CUDA(cudaFree(d_kp_left));
    CHECK_CUDA(cudaFree(d_kp_right));
    CHECK_CUDA(cudaFree(d_num_candidates));
    CHECK_CUDA(cudaFree(d_patterns));
    CHECK_CUDA(cudaFree(d_desc_left));
    CHECK_CUDA(cudaFree(d_desc_right));
    CHECK_CUDA(cudaFree(d_matches));
    CHECK_CUDA(cudaFree(d_num_matches));
    CHECK_CUDA(cudaFree(d_cand_H));
    CHECK_CUDA(cudaFree(d_inlier_counts));
    CHECK_CUDA(cudaFree(d_best_H));
    CHECK_CUDA(cudaFree(d_best_inliers));

    return panorama;
}
