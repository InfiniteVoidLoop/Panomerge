// ============================================================================
// File:        v4_optimized.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: V4 GPU pipeline (V2 kernels + V3 pinned memory + CUDA streams).
// ============================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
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

static float elapsedMs(cudaEvent_t start, cudaEvent_t stop) {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    return ms;
}

Image run_v4_optimized(const Image& left, const Image& right, const ConfigParams& params,
                       Homography& out_H, TimeProcessing& timing) {
    const int NUM_STREAMS = 4;
    GpuTimer gpu_timer;

    size_t left_pixels = (size_t)left.width * left.height;
    size_t right_pixels = (size_t)right.width * right.height;

    size_t left_rgb_bytes = left_pixels * 3 * sizeof(uint8_t);
    size_t right_rgb_bytes = right_pixels * 3 * sizeof(uint8_t);
    size_t left_gray_bytes = left_pixels * sizeof(uint8_t);
    size_t right_gray_bytes = right_pixels * sizeof(uint8_t);

    int k_elems = params.filter_width * params.filter_width;
    vector<float> h_blur_kernel(k_elems, 1.0f / k_elems);

    vector<BriefPair> h_patterns_vec =
        v1::generateBriefPattern(params.patch_size, params.random_seed);
    size_t pattern_bytes = h_patterns_vec.size() * sizeof(BriefPair);

    int max_cand_left = left_pixels;
    int max_cand_right = right_pixels;
    int max_kept = params.max_keypoints;
    int num_iters = params.ransac_iterations;

    // Pinned host buffers (required for cudaMemcpyAsync)
    BriefPair* h_patterns = nullptr;
    Homography* h_best_H = nullptr;
    int* h_best_inliers = nullptr;
    int* h_num_cand_left = nullptr;
    int* h_num_cand_right = nullptr;

    CHECK_CUDA(cudaMallocHost(&h_patterns, pattern_bytes));
    CHECK_CUDA(cudaMallocHost(&h_best_H, sizeof(Homography)));
    CHECK_CUDA(cudaMallocHost(&h_best_inliers, sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&h_num_cand_left, sizeof(int)));
    CHECK_CUDA(cudaMallocHost(&h_num_cand_right, sizeof(int)));
    memcpy(h_patterns, h_patterns_vec.data(), pattern_bytes);

    // Separate per-stream device scratch buffers so Left & Right run concurrently
    uint8_t *d_rgb_left = nullptr, *d_rgb_right = nullptr;
    uint8_t *d_blur_left = nullptr, *d_blur_right = nullptr;

    float *d_score_map_left = nullptr, *d_score_map_right = nullptr;
    Keypoint *d_kp_left = nullptr, *d_kp_right = nullptr;
    int *d_num_cand_left = nullptr, *d_num_cand_right = nullptr;

    BriefPair* d_patterns = nullptr;
    BinaryDescriptor *d_desc_left = nullptr, *d_desc_right = nullptr;

    Match* d_matches = nullptr;
    int* d_num_matches = nullptr;

    Homography *d_cand_H = nullptr, *d_best_H = nullptr;
    int *d_inlier_counts = nullptr, *d_best_inliers = nullptr;

    CHECK_CUDA(cudaMalloc(&d_rgb_left, left_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_rgb_right, right_rgb_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_left, left_gray_bytes));
    CHECK_CUDA(cudaMalloc(&d_blur_right, right_gray_bytes));

    CHECK_CUDA(cudaMalloc(&d_score_map_left, left_pixels * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_score_map_right, right_pixels * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_kp_left, max_cand_left * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_kp_right, max_cand_right * sizeof(Keypoint)));
    CHECK_CUDA(cudaMalloc(&d_num_cand_left, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_num_cand_right, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_patterns, pattern_bytes));
    CHECK_CUDA(cudaMalloc(&d_desc_left, max_kept * sizeof(BinaryDescriptor)));
    CHECK_CUDA(cudaMalloc(&d_desc_right, max_kept * sizeof(BinaryDescriptor)));

    CHECK_CUDA(cudaMalloc(&d_matches, max_kept * sizeof(Match)));
    CHECK_CUDA(cudaMalloc(&d_num_matches, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_cand_H, num_iters * sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_inlier_counts, num_iters * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_best_H, sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_best_inliers, sizeof(int)));

    // Create 4 CUDA streams and 3 split-point events so stages sum cleanly to total time
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }
    cudaEvent_t ev_h2d_end, ev_s1_end, ev_warp_end;
    CHECK_CUDA(cudaEventCreate(&ev_h2d_end));
    CHECK_CUDA(cudaEventCreate(&ev_s1_end));
    CHECK_CUDA(cudaEventCreate(&ev_warp_end));

    // Pre-allocate pinned output panorama buffer before Phase 1 starts
    Image panorama(left.width * 3, left.height, 3, true);

    // =========================================================================
    // PHASE 1: Dual-Stream Left & Right (H2D + Stage 1 + Stage 2 FAST-9 & NMS)
    // =========================================================================
    gpu_timer.Start();

    v4::uploadBlurKernel(h_blur_kernel.data(), params.filter_width);
    CHECK_CUDA(cudaMemcpy(d_patterns, h_patterns, pattern_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_num_cand_left, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_num_cand_right, 0, sizeof(int)));

    // Stream 0: Left image (H2D -> Stage 1 -> Stage 2)
    CHECK_CUDA(
        cudaMemcpyAsync(d_rgb_left, left.data, left_rgb_bytes, cudaMemcpyHostToDevice, streams[0]));
    CHECK_CUDA(cudaEventRecord(ev_h2d_end, streams[0]));
    v4::preprocessing(d_rgb_left, d_blur_left, left.width, left.height, params.filter_width,
                      streams[0]);
    CHECK_CUDA(cudaEventRecord(ev_s1_end, streams[0]));
    v4::detectCandidatesAsync(d_blur_left, d_score_map_left, d_kp_left, d_num_cand_left,
                              h_num_cand_left, max_cand_left, left.width, left.height, params,
                              streams[0]);

    // Stream 1: Right image (H2D -> Stage 1 -> Stage 2)
    CHECK_CUDA(cudaMemcpyAsync(d_rgb_right, right.data, right_rgb_bytes, cudaMemcpyHostToDevice,
                               streams[1]));
    v4::preprocessing(d_rgb_right, d_blur_right, right.width, right.height, params.filter_width,
                      streams[1]);
    v4::detectCandidatesAsync(d_blur_right, d_score_map_right, d_kp_right, d_num_cand_right,
                              h_num_cand_right, max_cand_right, right.width, right.height, params,
                              streams[1]);

    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaStreamSynchronize(streams[1]));
    gpu_timer.Stop();
    gpu_timer.Elapsed();

    timing.transfer_ms = elapsedMs(gpu_timer.start, ev_h2d_end);
    timing.preprocess_ms = elapsedMs(ev_h2d_end, ev_s1_end);
    timing.keypoints_ms = elapsedMs(ev_s1_end, gpu_timer.stop);

    // =========================================================================
    // PHASE 2: Stage 2b Finalize (Top-K + Orientation) + Stages 3, 4, 5
    // =========================================================================
    gpu_timer.Start();
    int num_kp_left = v4::finalizeKeypoints(d_blur_left, d_kp_left, *h_num_cand_left, max_cand_left,
                                            left.width, left.height, params);
    int num_kp_right = v4::finalizeKeypoints(d_blur_right, d_kp_right, *h_num_cand_right,
                                             max_cand_right, right.width, right.height, params);
    gpu_timer.Stop();
    timing.keypoints_ms += gpu_timer.Elapsed();
    timing.num_kp_left = num_kp_left;
    timing.num_kp_right = num_kp_right;

    // Stage 3 (GPU): Feature Description (256-bit Rotated BRIEF)
    gpu_timer.Start();
    v1::keypointDescriptor(d_blur_left, d_kp_left, num_kp_left, left.width, left.height, d_patterns,
                           d_desc_left);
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

    // Stage 5 (GPU): Homography Estimation (GPU-side cuRAND RANSAC + 4-Point DLT)
    gpu_timer.Start();
    v1::estimateHomography(d_kp_left, d_kp_right, d_matches, num_matches, params.random_seed,
                           num_iters, params.ransac_inlier_thresh, d_cand_H, d_inlier_counts,
                           d_best_H, d_best_inliers);
    gpu_timer.Stop();
    timing.homography_ms = gpu_timer.Elapsed();

    // Pinned D2H copy of estimated Homography & inlier count
    gpu_timer.Start();
    CHECK_CUDA(cudaMemcpy(h_best_H, d_best_H, sizeof(Homography), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_best_inliers, d_best_inliers, sizeof(int), cudaMemcpyDeviceToHost));
    gpu_timer.Stop();
    timing.transfer_ms += gpu_timer.Elapsed();
    out_H = *h_best_H;
    timing.num_inliers = *h_best_inliers;

    // =========================================================================
    // PHASE 3: 4-Stream Chunked Stage 6 Warping + Async D2H Panorama Overlap
    // =========================================================================
    Homography H_inv;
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
        panorama.resize(out_w, out_h, 3, true);

        gpu_timer.Start();
        v4::uploadInverseHomography(H_inv);

        int rows_per_strip = (out_h + NUM_STREAMS - 1) / NUM_STREAMS;

        for (int i = 0; i < NUM_STREAMS; ++i) {
            int row_start = i * rows_per_strip;
            if (row_start >= out_h) {
                continue;
            }
            int row_end = min(row_start + rows_per_strip, out_h);
            int strip_h = row_end - row_start;
            size_t byte_offset = (size_t)row_start * out_w * 3 * sizeof(uint8_t);
            size_t strip_bytes = (size_t)strip_h * out_w * 3 * sizeof(uint8_t);

            v4::warpAndBlendRange(d_rgb_left, left.width, left.height, d_rgb_right, right.width,
                                  right.height, d_panorama, out_w, out_h, offset_x, offset_y,
                                  row_start, row_end, streams[i]);
            if (row_end == out_h) {
                CHECK_CUDA(cudaEventRecord(ev_warp_end, streams[i]));
            }
            CHECK_CUDA(cudaMemcpyAsync(panorama.data + byte_offset, d_panorama + byte_offset,
                                       strip_bytes, cudaMemcpyDeviceToHost, streams[i]));
        }

        for (int i = 0; i < NUM_STREAMS; ++i) {
            CHECK_CUDA(cudaStreamSynchronize(streams[i]));
        }
        gpu_timer.Stop();
        gpu_timer.Elapsed();

        timing.warping_ms = elapsedMs(gpu_timer.start, ev_warp_end);
        timing.transfer_ms += elapsedMs(ev_warp_end, gpu_timer.stop);

        CHECK_CUDA(cudaFree(d_panorama));
    }

    CHECK_CUDA(cudaEventDestroy(ev_h2d_end));
    CHECK_CUDA(cudaEventDestroy(ev_s1_end));
    CHECK_CUDA(cudaEventDestroy(ev_warp_end));
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
    }

    CHECK_CUDA(cudaFreeHost(h_patterns));
    CHECK_CUDA(cudaFreeHost(h_best_H));
    CHECK_CUDA(cudaFreeHost(h_best_inliers));
    CHECK_CUDA(cudaFreeHost(h_num_cand_left));
    CHECK_CUDA(cudaFreeHost(h_num_cand_right));

    CHECK_CUDA(cudaFree(d_rgb_left));
    CHECK_CUDA(cudaFree(d_rgb_right));
    CHECK_CUDA(cudaFree(d_blur_left));
    CHECK_CUDA(cudaFree(d_blur_right));
    CHECK_CUDA(cudaFree(d_score_map_left));
    CHECK_CUDA(cudaFree(d_score_map_right));
    CHECK_CUDA(cudaFree(d_kp_left));
    CHECK_CUDA(cudaFree(d_kp_right));
    CHECK_CUDA(cudaFree(d_num_cand_left));
    CHECK_CUDA(cudaFree(d_num_cand_right));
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
