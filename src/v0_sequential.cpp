// ============================================================================
// File:        v0_sequential.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:30:28
// Description: This is version 0 implementation of CPU based stitching images.
// ============================================================================

#include <random>
#include <vector>

#include "brief.h"
#include "common.h"
#include "convolution.h"
#include "cuda_utils.cuh"
#include "fast_9.h"
#include "homography.h"
#include "versions.h"

using namespace std;

// ============================================================================
// PREPROCESSING (RGB -> Grayscale -> 2D Filter Blur)
// ============================================================================
Image preprocessing(const Image& rgb_img, const ConfigParams& params) {
    // NOTE: Gray-scale image processing
    Image gray_img(rgb_img.width, rgb_img.height, 1);

    Image gray_blurred(rgb_img.width, rgb_img.height, 1);
    for (int i = 0; i < rgb_img.width * rgb_img.height; ++i) {
        int idx = i * 3;
        float r = rgb_img.data[idx];
        float g = rgb_img.data[idx + 1];
        float b = rgb_img.data[idx + 2];
        gray_img.data[i] = static_cast<uint8_t>(0.299f * r + 0.587f * g + 0.114f * b);
    }

    // NOTE: Create blur kernel
    float* blur_kernel = new float[params.filter_width * params.filter_width];

    for (int i = 0; i < params.filter_width; i++) {
        for (int j = 0; j < params.filter_width; j++) {
            blur_kernel[i * params.filter_width + j] =
                1.0f / (params.filter_width * params.filter_width);
        }
    }

    // NOTE: Convolve gray-scale image with blur kernel
    for (int pixel_y = 0; pixel_y < gray_img.height; ++pixel_y) {
        for (int pixel_x = 0; pixel_x < gray_img.width; ++pixel_x) {
            gray_blurred.data[pixel_y * gray_img.width + pixel_x] =
                convolvePixel(gray_img, pixel_x, pixel_y, blur_kernel, params.filter_width);
        }
    }

    delete[] blur_kernel;

    return gray_blurred;
}

// ============================================================================
// KEYPOINT DETECTION (FAST-9 + NMS + Top-K + Orientation)
// ============================================================================
vector<Keypoint> keypointDetection(const Image& gray_img, const ConfigParams& params) {
    vector<Keypoint> keypoints;
    vector<float> score_map(gray_img.width * gray_img.height, 0.0f);

    // NOTE: Compute FAST-9 corner score for each pixel
    for (int i = 0; i < gray_img.height; ++i) {
        for (int j = 0; j < gray_img.width; ++j) {
            if (isCorner(gray_img, i, j, params.fast_threshold)) {
                score_map[i * gray_img.width + j] = cornerScore(gray_img, i, j);
            }
        }
    }

    // NOTE: Non-Maximum Suppression (NMS) to keep only local maxima
    for (int i = 0; i < gray_img.height; ++i) {
        for (int j = 0; j < gray_img.width; ++j) {
            if (isLocalMax(score_map.data(), gray_img.width, gray_img.height, i, j,
                           params.nms_window)) {
                keypoints.emplace_back(i, j, score_map[i * gray_img.width + j]);
            }
        }
    }

    // NOTE: Get top-K keypoints
    sort(keypoints.begin(), keypoints.end(),
         [](const Keypoint& a, const Keypoint& b) { return a.response > b.response; });
    if (static_cast<int>(keypoints.size()) > params.max_keypoints) {
        keypoints.resize(params.max_keypoints);
    }

    // NOTE: Compute orientation for each keypoint
    for (int i = 0; i < keypoints.size(); ++i) {
        keypoints[i].angle =
            computeOrientation(gray_img, keypoints[i].x, keypoints[i].y, params.patch_size);
    }

    return keypoints;
}

// ============================================================================
// DESCRIPTION (256-bit Rotated BRIEF / ORB)
// ============================================================================

vector<BinaryDescriptor> keypointDescriptor(const Image& gray_img,
                                            const vector<Keypoint>& keypoints,
                                            const ConfigParams& params) {
    vector<BinaryDescriptor> descriptors(keypoints.size());
    vector<BriefPair> patterns = generateBriefPattern(params.patch_size, params.random_seed);

    for (int i = 0; i < keypoints.size(); i++) {
        descriptors[i] = getDescriptor(i, keypoints, gray_img, patterns);
    }

    return descriptors;
}

// ============================================================================
// MATCHING (Brute-Force Hamming Distance + Lowe's Ratio Test)
// ============================================================================
vector<Match> keypointMatching(const vector<BinaryDescriptor>& desc_left,
                               const vector<BinaryDescriptor>& desc_right,
                               const ConfigParams& params) {
    vector<Match> matches;
    if (desc_right.size() < 2) {
        return matches;
    }

    for (int i = 0; i < desc_left.size(); i++) {
        int d1 = 257;
        int d2 = 257;
        int best_j = -1;

        for (int j = 0; j < desc_right.size(); j++) {
            int distance = 0;
            for (int k = 0; k < 8; k++) {
                distance += __builtin_popcount(desc_left[i].data[k] ^ desc_right[j].data[k]);
            }

            if (distance < d1) {
                d2 = d1;
                d1 = distance;
                best_j = j;
            } else if (distance < d2) {
                d2 = distance;
            }
        }

        // NOTE: Lowe's Ratio Test (best candidate is lot more better than second best)
        if (best_j != -1 && d1 < params.ratio_thresh * d2) {
            matches.push_back({i, best_j, d1});
        }
    }

    return matches;
}

// ============================================================================
// HOMOGRAPHY ESTIMATION (RANSAC + 4-Point DLT)
// ============================================================================
// NOTE: Homography * Right = Left
Homography estimateHomography(const vector<Keypoint>& kp_left, const vector<Keypoint>& kp_right,
                              const vector<Match>& matches, const ConfigParams& params,
                              int& out_inliers) {
    Homography best_H;
    out_inliers = 0;
    if (matches.size() < 4) {
        return best_H;
    }

    mt19937 rng(params.random_seed);
    uniform_int_distribution<int> dist(0, static_cast<int>(matches.size()) - 1);
    int max_inliers = 0;

    for (int iter = 0; iter < params.ransac_iterations; ++iter) {
        Keypoint sample_left[4], sample_right[4];
        for (int k = 0; k < 4; ++k) {
            int idx = dist(rng);
            sample_left[k] = kp_left[matches[idx].idx_a];
            sample_right[k] = kp_right[matches[idx].idx_b];
        }

        Homography H_cand;
        if (!solveHomography4Points(sample_left, sample_right, H_cand)) {
            continue;
        }

        int inliers = countInliers(H_cand, kp_left, kp_right, matches, params.ransac_inlier_thresh);
        if (inliers > max_inliers) {
            max_inliers = inliers;
            best_H = H_cand;
        }
    }

    out_inliers = max_inliers;
    return best_H;
}

// ============================================================================
// WARPING & BLENDING (Inverse Warping + Bilinear + Feathering)
// ============================================================================
void bilinearSampleRGB(const Image& img, double x, double y, uint8_t out_rgb[3]) {
    int x0 = static_cast<int>(floor(x));
    int y0 = static_cast<int>(floor(y));
    int x1 = min(x0 + 1, img.height - 1);
    int y1 = min(y0 + 1, img.width - 1);

    double wx = x - x0;
    double wy = y - y0;

    int idx00 = (x0 * img.width + y0) * 3;
    int idx01 = (x0 * img.width + y1) * 3;
    int idx10 = (x1 * img.width + y0) * 3;
    int idx11 = (x1 * img.width + y1) * 3;

    for (int c = 0; c < 3; ++c) {
        // NOTE: Warping formula
        double val = (1.0 - wx) * (1.0 - wy) * img.data[idx00 + c] +
                     (1.0 - wx) * wy * img.data[idx01 + c] + wx * (1.0 - wy) * img.data[idx10 + c] +
                     wx * wy * img.data[idx11 + c];
        out_rgb[c] = static_cast<uint8_t>(min(max(val, 0.0), 255.0));
    }
}

Image warpAndBlend(const Image& left, const Image& right, const Homography& H) {
    // NOTE: Project corners of the right image to find the bounding box
    double corners_r[4][2] = {
        {0.0, 0.0},
        {0.0, static_cast<double>(right.width - 1)},
        {static_cast<double>(right.height - 1), 0.0},
        {static_cast<double>(right.height - 1), static_cast<double>(right.width - 1)}};

    double min_x = 0.0, max_x = static_cast<double>(left.height - 1);
    double min_y = 0.0, max_y = static_cast<double>(left.width - 1);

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

    int offset_x = static_cast<int>(floor(min_x));
    int offset_y = static_cast<int>(floor(min_y));
    int out_h = static_cast<int>(ceil(max_x)) - offset_x + 1;
    int out_w = static_cast<int>(ceil(max_y)) - offset_y + 1;

    out_h = min(std::max(out_h, left.height), left.height * 3);
    out_w = min(std::max(out_w, left.width), left.width * 3);

    Image panorama(out_w, out_h, 3);

    Homography H_inv;
    if (!invertHomography(H, H_inv)) {
        return left;
    }

    for (int out_x = 0; out_x < out_h; ++out_x) {
        for (int out_y = 0; out_y < out_w; ++out_y) {
            int lx = out_x + offset_x;
            int ly = out_y + offset_y;

            bool in_left = (lx >= 0 && lx < left.height && ly >= 0 && ly < left.width);

            double w = H_inv.data[6] * lx + H_inv.data[7] * ly + H_inv.data[8];
            bool in_right = false;
            double rx = 0.0, ry = 0.0;
            if (std::abs(w) > 1e-9) {
                rx = (H_inv.data[0] * lx + H_inv.data[1] * ly + H_inv.data[2]) / w;
                ry = (H_inv.data[3] * lx + H_inv.data[4] * ly + H_inv.data[5]) / w;
                in_right =
                    (rx >= 0.0 && rx < right.height - 1 && ry >= 0.0 && ry < right.width - 1);
            }

            int out_idx = (out_x * out_w + out_y) * 3;

            if (in_left && in_right) {
                uint8_t right_rgb[3];
                bilinearSampleRGB(right, rx, ry, right_rgb);
                int left_idx = (lx * left.width + ly) * 3;

                // Linear feathering weight based on horizontal distance to image borders
                double dist_left = static_cast<double>(left.width - 1 - ly);
                double dist_right = ry;
                double alpha = dist_left / (dist_left + dist_right + 1e-6);

                for (int c = 0; c < 3; ++c) {
                    double blended = alpha * left.data[left_idx + c] + (1.0 - alpha) * right_rgb[c];
                    panorama.data[out_idx + c] = static_cast<uint8_t>(blended);
                }
            } else if (in_left) {
                int left_idx = (lx * left.width + ly) * 3;
                panorama.data[out_idx + 0] = left.data[left_idx + 0];
                panorama.data[out_idx + 1] = left.data[left_idx + 1];
                panorama.data[out_idx + 2] = left.data[left_idx + 2];
            } else if (in_right) {
                uint8_t right_rgb[3];
                bilinearSampleRGB(right, rx, ry, right_rgb);
                panorama.data[out_idx + 0] = right_rgb[0];
                panorama.data[out_idx + 1] = right_rgb[1];
                panorama.data[out_idx + 2] = right_rgb[2];
            }
        }
    }

    return panorama;
}

// ============================================================================
// TOP-LEVEL V0 PIPELINE ENTRY POINT
// ============================================================================
Image run_v0_sequential(const Image& left, const Image& right, const ConfigParams& params,
                        Homography& out_H, TimeProcessing& timing) {
    CpuTimer timer;

    // Stage 1: Preprocessing
    timer.Start();
    Image gray_left = preprocessing(left, params);
    Image gray_right = preprocessing(right, params);
    timer.Stop();
    timing.preprocess_ms = timer.Elapsed();

    // Stage 2: Keypoint Detection
    timer.Start();
    vector<Keypoint> kp_left = keypointDetection(gray_left, params);
    vector<Keypoint> kp_right = keypointDetection(gray_right, params);
    timer.Stop();
    timing.keypoints_ms = timer.Elapsed();
    timing.num_kp_left = static_cast<int>(kp_left.size());
    timing.num_kp_right = static_cast<int>(kp_right.size());

    // Stage 3: Feature Description
    timer.Start();
    vector<BinaryDescriptor> desc_left = keypointDescriptor(gray_left, kp_left, params);
    vector<BinaryDescriptor> desc_right = keypointDescriptor(gray_right, kp_right, params);
    timer.Stop();
    timing.descriptors_ms = timer.Elapsed();

    // Stage 4: Descriptor Matching
    timer.Start();
    vector<Match> matches = keypointMatching(desc_left, desc_right, params);
    timer.Stop();
    timing.matching_ms = timer.Elapsed();
    timing.num_matches = static_cast<int>(matches.size());

    // Stage 5: Homography Estimation (RANSAC)
    timer.Start();
    out_H = estimateHomography(kp_left, kp_right, matches, params, timing.num_inliers);
    timer.Stop();
    timing.homography_ms = timer.Elapsed();

    // Stage 6: Warping & Blending
    timer.Start();
    Image panorama = warpAndBlend(left, right, out_H);
    timer.Stop();
    timing.warping_ms = timer.Elapsed();

    timing.transfer_ms = 0.0;
    return panorama;
}
