// ============================================================================
// File:        v0_sequential.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:30:28
// Description: This is version 0 implementation of CPU based stitching images.
// ============================================================================

#include <vector>

#include "brief.h"
#include "common.h"
#include "convolution.h"
#include "cuda_utils.cuh"
#include "fast_9.h"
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
Homography stage5_estimate_homography(const vector<Keypoint>& kp_left,
                                      const vector<Keypoint>& kp_right,
                                      const vector<Match>& matches, const ConfigParams& params) {
    Homography best_H;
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

    return best_H;
}

