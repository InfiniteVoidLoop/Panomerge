// ============================================================================
// File:        v4_optimized.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-11-23
// Description: Version 4 GPU pipeline orchestrator — builds on V2 pinned host
//              memory and V3 tuned kernels by adding CUDA Streams to overlap:
//              (1) Left/Right H2D transfers + Stage 1 + Stage 2 FAST-9/NMS,
//              (2) Stage 6 horizontal panorama strips + async D2H transfers.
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

static float eventElapsedMs(cudaEvent_t start, cudaEvent_t stop) {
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

    // Pinned host buffers (required for true cudaMemcpyAsync)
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

    Match *d_match_slots = nullptr, *d_matches = nullptr;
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

    CHECK_CUDA(cudaMalloc(&d_match_slots, max_kept * sizeof(Match)));
    CHECK_CUDA(cudaMalloc(&d_matches, max_kept * sizeof(Match)));
    CHECK_CUDA(cudaMalloc(&d_num_matches, sizeof(int)));

    CHECK_CUDA(cudaMalloc(&d_cand_H, num_iters * sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_inlier_counts, num_iters * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_best_H, sizeof(Homography)));
    CHECK_CUDA(cudaMalloc(&d_best_inliers, sizeof(int)));

    // Create 4 CUDA streams (streams[0..1] for Left/Right, streams[0..3] for Stage 6 strips)
    cudaStream_t streams[NUM_STREAMS];
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CHECK_CUDA(cudaStreamCreate(&streams[i]));
    }

    // Non-blocking timing events for Phase 1 (Left/Right overlap) and Phase 3 (Stage 6 overlap)
    cudaEvent_t ev_p1_start, ev_p1_end;
    cudaEvent_t ev_l_h2d_s, ev_l_pre_s, ev_l_kp_s, ev_l_end;
    cudaEvent_t ev_r_h2d_s, ev_r_pre_s, ev_r_kp_s, ev_r_end;
    cudaEvent_t ev_p3_start, ev_p3_end;
    cudaEvent_t ev_s6_start[NUM_STREAMS], ev_s6_mid[NUM_STREAMS], ev_s6_end[NUM_STREAMS];

    CHECK_CUDA(cudaEventCreate(&ev_p1_start));
    CHECK_CUDA(cudaEventCreate(&ev_p1_end));
    CHECK_CUDA(cudaEventCreate(&ev_l_h2d_s));
    CHECK_CUDA(cudaEventCreate(&ev_l_pre_s));
    CHECK_CUDA(cudaEventCreate(&ev_l_kp_s));
    CHECK_CUDA(cudaEventCreate(&ev_l_end));
    CHECK_CUDA(cudaEventCreate(&ev_r_h2d_s));
    CHECK_CUDA(cudaEventCreate(&ev_r_pre_s));
    CHECK_CUDA(cudaEventCreate(&ev_r_kp_s));
    CHECK_CUDA(cudaEventCreate(&ev_r_end));
    CHECK_CUDA(cudaEventCreate(&ev_p3_start));
    CHECK_CUDA(cudaEventCreate(&ev_p3_end));
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CHECK_CUDA(cudaEventCreate(&ev_s6_start[i]));
        CHECK_CUDA(cudaEventCreate(&ev_s6_mid[i]));
        CHECK_CUDA(cudaEventCreate(&ev_s6_end[i]));
    }

    // =========================================================================
    // PHASE 1: Dual-Stream Left & Right (H2D + Stage 1 + Stage 2 FAST-9 & NMS)
    // =========================================================================
    CHECK_CUDA(cudaEventRecord(ev_p1_start, 0));

    // Upload tiny shared data and zero candidate counters before launching both streams
    v4::uploadBlurKernel(h_blur_kernel.data(), params.filter_width);
    CHECK_CUDA(cudaMemcpy(d_patterns, h_patterns, pattern_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_num_cand_left, 0, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_num_cand_right, 0, sizeof(int)));

    // Stream 0 (Left branch): H2D -> Stage 1 -> Stage 2 FAST-9/NMS -> async D2H count
    CHECK_CUDA(cudaEventRecord(ev_l_h2d_s, streams[0]));
    CHECK_CUDA(cudaMemcpyAsync(d_rgb_left, left.data, left_rgb_bytes, cudaMemcpyHostToDevice,
                               streams[0]));
    CHECK_CUDA(cudaEventRecord(ev_l_pre_s, streams[0]));
    v4::preprocessing(d_rgb_left, d_blur_left, left.width, left.height, params.filter_width,
                      streams[0]);
    CHECK_CUDA(cudaEventRecord(ev_l_kp_s, streams[0]));
    v4::detectCandidatesAsync(d_blur_left, d_score_map_left, d_kp_left, d_num_cand_left,
                              h_num_cand_left, max_cand_left, left.width, left.height, params,
                              streams[0]);
    CHECK_CUDA(cudaEventRecord(ev_l_end, streams[0]));

    // Stream 1 (Right branch): overlaps H2D + compute concurrently with Stream 0
    CHECK_CUDA(cudaEventRecord(ev_r_h2d_s, streams[1]));
    CHECK_CUDA(cudaMemcpyAsync(d_rgb_right, right.data, right_rgb_bytes, cudaMemcpyHostToDevice,
                               streams[1]));
    CHECK_CUDA(cudaEventRecord(ev_r_pre_s, streams[1]));
    v4::preprocessing(d_rgb_right, d_blur_right, right.width, right.height, params.filter_width,
                      streams[1]);
    CHECK_CUDA(cudaEventRecord(ev_r_kp_s, streams[1]));
    v4::detectCandidatesAsync(d_blur_right, d_score_map_right, d_kp_right, d_num_cand_right,
                              h_num_cand_right, max_cand_right, right.width, right.height, params,
                              streams[1]);
    CHECK_CUDA(cudaEventRecord(ev_r_end, streams[1]));

    CHECK_CUDA(cudaStreamSynchronize(streams[0]));
    CHECK_CUDA(cudaStreamSynchronize(streams[1]));
    CHECK_CUDA(cudaEventRecord(ev_p1_end, 0));
    CHECK_CUDA(cudaEventSynchronize(ev_p1_end));

    double phase1_wall_ms = eventElapsedMs(ev_p1_start, ev_p1_end);
    timing.transfer_ms =
        eventElapsedMs(ev_l_h2d_s, ev_l_pre_s) + eventElapsedMs(ev_r_h2d_s, ev_r_pre_s);
    timing.preprocess_ms =
        eventElapsedMs(ev_l_pre_s, ev_l_kp_s) + eventElapsedMs(ev_r_pre_s, ev_r_kp_s);
    timing.keypoints_ms =
        eventElapsedMs(ev_l_kp_s, ev_l_end) + eventElapsedMs(ev_r_kp_s, ev_r_end);

    // =========================================================================
    // PHASE 2: Stage 2 Finalize (Top-K + Orientation) + Stages 3, 4, 5
    // =========================================================================
    gpu_timer.Start();
    int num_kp_left = v4::finalizeKeypoints(d_blur_left, d_kp_left, *h_num_cand_left, max_cand_left,
                                            left.width, left.height, params);
    int num_kp_right = v4::finalizeKeypoints(d_blur_right, d_kp_right, *h_num_cand_right,
                                             max_cand_right, right.width, right.height, params);
    gpu_timer.Stop();
    double s2_finalize_ms = gpu_timer.Elapsed();
    timing.keypoints_ms += s2_finalize_ms;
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
                                           params.ratio_thresh, d_match_slots, d_matches,
                                           d_num_matches);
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
    double h_d2h_ms = gpu_timer.Elapsed();
    timing.transfer_ms += h_d2h_ms;
    out_H = *h_best_H;
    timing.num_inliers = *h_best_inliers;

    // =========================================================================
    // PHASE 3: 4-Stream Chunked Stage 6 Warping + Async D2H Panorama Overlap
    // =========================================================================
    Homography H_inv;
    Image panorama;
    double phase3_wall_ms = 0.0;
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
        panorama = Image(out_w, out_h, 3, true);  // Pinned output buffer

        CHECK_CUDA(cudaEventRecord(ev_p3_start, 0));
        v4::uploadInverseHomography(H_inv);

        int rows_per_strip = (out_h + NUM_STREAMS - 1) / NUM_STREAMS;
        bool strip_used[NUM_STREAMS] = {false, false, false, false};

        for (int i = 0; i < NUM_STREAMS; ++i) {
            int row_start = i * rows_per_strip;
            if (row_start >= out_h) {
                continue;
            }
            int row_end = min(row_start + rows_per_strip, out_h);
            int strip_h = row_end - row_start;
            size_t byte_offset = (size_t)row_start * out_w * 3 * sizeof(uint8_t);
            size_t strip_bytes = (size_t)strip_h * out_w * 3 * sizeof(uint8_t);
            strip_used[i] = true;

            // Render horizontal strip i on streams[i], then immediately copy D2H on streams[i]
            CHECK_CUDA(cudaEventRecord(ev_s6_start[i], streams[i]));
            v4::warpAndBlendRange(d_rgb_left, left.width, left.height, d_rgb_right, right.width,
                                  right.height, d_panorama, out_w, out_h, offset_x, offset_y,
                                  row_start, row_end, streams[i]);
            CHECK_CUDA(cudaEventRecord(ev_s6_mid[i], streams[i]));
            CHECK_CUDA(cudaMemcpyAsync(panorama.data + byte_offset, d_panorama + byte_offset,
                                       strip_bytes, cudaMemcpyDeviceToHost, streams[i]));
            CHECK_CUDA(cudaEventRecord(ev_s6_end[i], streams[i]));
        }

        for (int i = 0; i < NUM_STREAMS; ++i) {
            if (strip_used[i]) {
                CHECK_CUDA(cudaStreamSynchronize(streams[i]));
            }
        }
        CHECK_CUDA(cudaEventRecord(ev_p3_end, 0));
        CHECK_CUDA(cudaEventSynchronize(ev_p3_end));
        phase3_wall_ms = eventElapsedMs(ev_p3_start, ev_p3_end);

        double warp_sum = 0.0;
        double d2h_sum = 0.0;
        for (int i = 0; i < NUM_STREAMS; ++i) {
            if (strip_used[i]) {
                warp_sum += eventElapsedMs(ev_s6_start[i], ev_s6_mid[i]);
                d2h_sum += eventElapsedMs(ev_s6_mid[i], ev_s6_end[i]);
            }
        }
        timing.warping_ms = warp_sum;
        timing.transfer_ms += d2h_sum;

        CHECK_CUDA(cudaFree(d_panorama));
    }

    // Honest overlapped end-to-end GPU wall time (avoids double-counting overlapped stages)
    timing.wall_total_ms = phase1_wall_ms + s2_finalize_ms + timing.descriptors_ms +
                           timing.matching_ms + timing.homography_ms + h_d2h_ms + phase3_wall_ms;

    // Destroy events and streams
    CHECK_CUDA(cudaEventDestroy(ev_p1_start));
    CHECK_CUDA(cudaEventDestroy(ev_p1_end));
    CHECK_CUDA(cudaEventDestroy(ev_l_h2d_s));
    CHECK_CUDA(cudaEventDestroy(ev_l_pre_s));
    CHECK_CUDA(cudaEventDestroy(ev_l_kp_s));
    CHECK_CUDA(cudaEventDestroy(ev_l_end));
    CHECK_CUDA(cudaEventDestroy(ev_r_h2d_s));
    CHECK_CUDA(cudaEventDestroy(ev_r_pre_s));
    CHECK_CUDA(cudaEventDestroy(ev_r_kp_s));
    CHECK_CUDA(cudaEventDestroy(ev_r_end));
    CHECK_CUDA(cudaEventDestroy(ev_p3_start));
    CHECK_CUDA(cudaEventDestroy(ev_p3_end));
    for (int i = 0; i < NUM_STREAMS; ++i) {
        CHECK_CUDA(cudaEventDestroy(ev_s6_start[i]));
        CHECK_CUDA(cudaEventDestroy(ev_s6_mid[i]));
        CHECK_CUDA(cudaEventDestroy(ev_s6_end[i]));
        CHECK_CUDA(cudaStreamDestroy(streams[i]));
    }

    // Free pinned host buffers
    CHECK_CUDA(cudaFreeHost(h_patterns));
    CHECK_CUDA(cudaFreeHost(h_best_H));
    CHECK_CUDA(cudaFreeHost(h_best_inliers));
    CHECK_CUDA(cudaFreeHost(h_num_cand_left));
    CHECK_CUDA(cudaFreeHost(h_num_cand_right));

    // Free device buffers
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
    CHECK_CUDA(cudaFree(d_match_slots));
    CHECK_CUDA(cudaFree(d_matches));
    CHECK_CUDA(cudaFree(d_num_matches));
    CHECK_CUDA(cudaFree(d_cand_H));
    CHECK_CUDA(cudaFree(d_inlier_counts));
    CHECK_CUDA(cudaFree(d_best_H));
    CHECK_CUDA(cudaFree(d_best_inliers));

    return panorama;
}
