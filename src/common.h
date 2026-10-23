// ============================================================================
// File:        common.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 21:06:15
// Description: This includes common data structures across the project
// ============================================================================

#ifndef COMMON_H
#define COMMON_H

#include <algorithm>
#include <cstdint>
#include <stdexcept>

using namespace std;

// NOTE: Image data structure
struct Image {
    int width{0}, height{0}, channels{0};
    uint8_t* data{nullptr};

    Image() = default;

    Image(int w, int h, int c) : width(w), height(h), channels(c) {
        if (c != 1 && c != 3) {
            throw invalid_argument("Channels must be 1 or 3");
        }
        data = new uint8_t[w * h * c]();
    }

    Image(const Image& other) : width(other.width), height(other.height), channels(other.channels) {
        if (other.data) {
            data = new uint8_t[width * height * channels];
            copy(other.data, other.data + width * height * channels, data);
        }
    }

    Image& operator=(const Image& other) {
        if (this != &other) {
            delete[] data;
            width = other.width;
            height = other.height;
            channels = other.channels;
            data = new uint8_t[width * height * channels];
            copy(other.data, other.data + width * height * channels, data);
        }
        return *this;
    }

    ~Image() { delete[] data; }
};

// NOTE: Keypoint data structure
struct Keypoint {
    float x{0}, y{0}, response{0}, angle{0};

    Keypoint() = default;
    Keypoint(float x_, float y_, float response_, float angle_ = 0)
        : x(x_), y(y_), response(response_), angle(angle_) {}
};

// NOTE: Sampling point-pair offsets for BRIEF descriptor
struct BriefPair {
    int dx1{0}, dy1{0};
    int dx2{0}, dy2{0};
};

// NOTE: Keypoint descriptor
struct BinaryDescriptor {
    uint32_t data[8]{0};
    BinaryDescriptor() = default;
};

// NOTE: Keypoint pair structure
struct Match {
    int idx_a{-1};
    int idx_b{-1};
    int distance{0};
};

// NOTE: Homography matrix (use for moving points from one image to another)
struct Homography {
    double data[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
};

// NOTE: Configuration parameters for the entire pipeline
struct ConfigParams {
    int filter_width{5};
    int fast_threshold{20};
    int nms_window{3};
    int max_keypoints{2000};
    int patch_size{31};
    float ratio_thresh{0.75f};
    int ransac_iterations{2000};
    float ransac_inlier_thresh{3.0f};
    uint32_t random_seed{42};
};

// NOTE: Time measurement and pipeline diagnostics for each stage
struct TimeProcessing {
    double preprocess_ms{0.0};
    double keypoints_ms{0.0};
    double descriptors_ms{0.0};
    double matching_ms{0.0};
    double homography_ms{0.0};
    double warping_ms{0.0};
    double transfer_ms{0.0};

    int num_kp_left{0};
    int num_kp_right{0};
    int num_matches{0};
    int num_inliers{0};

    double total_ms() const {
        return preprocess_ms + keypoints_ms + descriptors_ms + matching_ms + homography_ms +
               warping_ms + transfer_ms;
    }
};

#endif
