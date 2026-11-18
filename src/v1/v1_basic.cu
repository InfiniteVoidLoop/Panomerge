// ============================================================================
// File:        v1_basic.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-18
// Description: Version 1 (Basic CUDA) pipeline orchestrator.
//              Currently ported: Stages 1-4 (Preprocessing, Keypoint Detection,
//                                BRIEF Description, Feature Matching).
//              Stages 5-6 temporarily invoke V0 CPU helpers until ported step by step.
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "brief.cuh"
#include "common.h"
#include "cuda_utils.cuh"
#include "fast_9.cuh"
#include "matching.cuh"
#include "preprocessing.cuh"
#include "versions.h"

using namespace std;

Image run_v1_basic(const Image& left, const Image& right, const ConfigParams& params,
                   Homography& out_H, TimeProcessing& timing) {
    GpuTimer gpu_timer;
    CpuTimer cpu_timer;

    size_t left_pixels = (size_t)left.width * left.height;
    size_t right_pixels = (size_t)right.width * right.height;
    size_t max_pixels = max(left_pixels, right_pixels);

    size_t left_rgb_bytes = left_pixels * 3 * sizeof(uint8_t);
    size_t right_rgb_bytes = right_pixels * 3 * sizeof(uint8_t);
    size_t left_gray_bytes = left_pixels * sizeof(uint8_t);
    size_t right_gray_bytes = right_pixels * sizeof(uint8_t);

    int k_elems = params.filter_width * params.filter_width;
    size_t kernel_bytes = (size_t)k_elems * sizeof(float);
    vector<float> h_blur_kernel(k_elems, 1.0f / k_elems);

    vector<BriefPair> h_patterns = v1::generateBriefPattern(params.patch_size, params.random_seed);
    size_t pattern_bytes = h_patterns.size() * sizeof(BriefPair);

    int max_candidates = max_pixels;
    int max_kept = params.max_keypoints;

    // Allocate device memory (excluded from stage kernel timing)
    uint8_t *d_rgb_left = nullptr, *d_rgb_right = nullptr;
    uint8_t *d_gray_tmp_left = nullptr, *d_gray_tmp_right = nullptr;
    uint8_t *d_blur_left = nullptr, *d_blur_right = nullptr;
    float* d_blur_kernel = nullptr;

    float* d_score_map = nullptr;
    Keypoint* d_kp_left = nullptr;
    Keypoint* d_kp_right = nullptr;
    int* d_num_candidates = nullptr;

    BriefPair* d_patterns = nullptr;
    BinaryDescriptor* d_desc_left = nullptr;
    BinaryDescriptor* d_desc_right = nullptr;

    Match* d_matches = nullptr;
    int* d_num_matches = nullptr;

    CHECK_CUDA(cudaMalloc(&d_rgb_left, left_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_rgb_right, right_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_gray_tmp_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_gray_tmp_right, right_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_right, right_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_kernel, kernel_bytes));

    CHECK_CUDA(cudaMalloc(&d_score_map, max_pixels * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kp_left, max_candidates * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_kp_right, max_candidates * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_num_candidates, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_patterns, pattern_bytes));
    CHECK_CUDA(cudaMalloc(&d_desc_left, max_kept * sizeof(BinaryDescriptor)));
    CHECK_CUDA(cudaMalloc(&d_desc_right, max_kept * sizeof(BinaryDescriptor)));

    CHECK_CUDA(cudaMalloc(&d_matches, max_kept * sizeof(Match)));
    CHECK_CUDA(cudaMalloc(&d_num_matches, sizeof(int)));

    // H2D transfers
    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(d_rgb_left, left.data, left_rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rgb_right, right.data, right_rgb_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_blur_kernel, h_blur_kernel.data(), kernel_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_patterns, h_patterns.data(), pattern_bytes, cudaMemcpyHostToDevice));
    gpu_timer.Stop();
    timing.transfer_ms = gpu_timer.Elapsed();

    // Stage 1 (GPU): Preprocessing (RGB -> Grayscale -> 2D Box Blur)
    gpu_timer.Start();
    v1::preprocessing(d_rgb_left, d_gray_tmp_left, d_blur_left, left.width, left.height,
                      d_blur_kernel, params.filter_width);
    v1::preprocessing(d_rgb_right, d_gray_tmp_right, d_blur_right, right.width, right.height,
                      d_blur_kernel, params.filter_width);
    gpu_timer.Stop();
    timing.preprocess_ms = gpu_timer.Elapsed();

    // Stage 2 (GPU): Keypoint Detection (FAST-9 + NMS + Top-K + Orientation)
    gpu_timer.Start();
    int num_kp_left = v1::keypointDetection(d_blur_left, d_score_map, d_kp_left, d_num_candidates,
                                            max_candidates, left.width, left.height, params);
    int num_kp_right = v1::keypointDetection(d_blur_right, d_score_map, d_kp_right, d_num_candidates,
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

    // Temporary D2H copy of keypoints & matches while Stages 5-6 are still on CPU
    vector<Keypoint> kp_left(min(num_kp_left, max_kept));
    vector<Keypoint> kp_right(min(num_kp_right, max_kept));
    vector<Match> matches(num_matches);

    gpu_timer.Start();
    if (num_kp_left > 0) {
        CHECK_CUDA(cudaMemcpy(kp_left.data(), d_kp_left, num_kp_left * sizeof(Keypoint),
                              cudaMemcpyDeviceToHost));
    }
    if (num_kp_right > 0) {
        CHECK_CUDA(cudaMemcpy(kp_right.data(), d_kp_right, num_kp_right * sizeof(Keypoint),
                              cudaMemcpyDeviceToHost));
    }
    if (num_matches > 0) {
        CHECK_CUDA(cudaMemcpy(matches.data(), d_matches, num_matches * sizeof(Match),
                              cudaMemcpyDeviceToHost));
    }
    gpu_timer.Stop();
    timing.transfer_ms += gpu_timer.Elapsed();

    CHECK_CUDA(cudaFree(d_rgb_left));
    CHECK_CUDA(cudaFree(d_rgb_right));
    CHECK_CUDA(cudaFree(d_gray_tmp_left));
    CHECK_CUDA(cudaFree(d_gray_tmp_right));
    CHECK_CUDA(cudaFree(d_blur_left));
    CHECK_CUDA(cudaFree(d_blur_right));
    CHECK_CUDA(cudaFree(d_blur_kernel));
    CHECK_CUDA(cudaFree(d_score_map));
    CHECK_CUDA(cudaFree(d_kp_left));
    CHECK_CUDA(cudaFree(d_kp_right));
    CHECK_CUDA(cudaFree(d_num_candidates));
    CHECK_CUDA(cudaFree(d_patterns));
    CHECK_CUDA(cudaFree(d_desc_left));
    CHECK_CUDA(cudaFree(d_desc_right));
    CHECK_CUDA(cudaFree(d_matches));
    CHECK_CUDA(cudaFree(d_num_matches));

    // Stage 5 (Temporary CPU fallback until Stage 5 GPU kernel is ported)
    cpu_timer.Start();
    out_H = estimateHomography(kp_left, kp_right, matches, params, timing.num_inliers);
    cpu_timer.Stop();
    timing.homography_ms = cpu_timer.Elapsed();

    // Stage 6 (Temporary CPU fallback until Stage 6 GPU kernel is ported)
    cpu_timer.Start();
    Image panorama = warpAndBlend(left, right, out_H);
    cpu_timer.Stop();
    timing.warping_ms = cpu_timer.Elapsed();

    return panorama;
}
