// ============================================================================
// File:        common.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 21:06:15
// Description: This includes common data structures across the project
// ============================================================================

#ifndef COMMON_H
#define COMMON_H

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

using namespace std;

// NOTE: Image data structure (supports pageable or CUDA pinned host memory)
struct Image {
    int width{0}, height{0}, channels{0};
    uint8_t* data{nullptr};
    size_t capacity{0};
    bool is_pinned{false};

    Image() = default;

    Image(int w, int h, int c, bool pinned = false) { resize(w, h, c, pinned); }

    void resize(int w, int h, int c, bool pinned = false) {
        if (c != 1 && c != 3) {
            throw invalid_argument("Channels must be 1 or 3");
        }
        size_t bytes = (size_t)w * h * c;
        if (!data || bytes > capacity || pinned != is_pinned) {
            release();
            is_pinned = pinned;
            if (is_pinned) {
                if (cudaMallocHost(&data, bytes) != cudaSuccess) {
                    throw runtime_error("cudaMallocHost failed");
                }
            } else {
                data = new uint8_t[bytes];
            }
            capacity = bytes;
        }
        width = w;
        height = h;
        channels = c;
    }

    Image(const Image& other)
        : width(other.width), height(other.height), channels(other.channels), is_pinned(false) {
        if (other.data) {
            size_t bytes = (size_t)width * height * channels;
            data = new uint8_t[bytes];
            capacity = bytes;
            copy(other.data, other.data + bytes, data);
        }
    }

    Image& operator=(const Image& other) {
        if (this != &other) {
            release();
            width = other.width;
            height = other.height;
            channels = other.channels;
            is_pinned = false;
            if (other.data) {
                size_t bytes = (size_t)width * height * channels;
                data = new uint8_t[bytes];
                capacity = bytes;
                copy(other.data, other.data + bytes, data);
            }
        }
        return *this;
    }

    Image(Image&& other) noexcept
        : width(other.width),
          height(other.height),
          channels(other.channels),
          data(other.data),
          capacity(other.capacity),
          is_pinned(other.is_pinned) {
        other.width = 0;
        other.height = 0;
        other.channels = 0;
        other.data = nullptr;
        other.capacity = 0;
        other.is_pinned = false;
    }

    Image& operator=(Image&& other) noexcept {
        if (this != &other) {
            release();
            width = other.width;
            height = other.height;
            channels = other.channels;
            data = other.data;
            capacity = other.capacity;
            is_pinned = other.is_pinned;
            other.width = 0;
            other.height = 0;
            other.channels = 0;
            other.data = nullptr;
            other.capacity = 0;
            other.is_pinned = false;
        }
        return *this;
    }

    void release() {
        if (data) {
            if (is_pinned) {
                cudaFreeHost(data);
            } else {
                delete[] data;
            }
            data = nullptr;
        }
        width = 0;
        height = 0;
        channels = 0;
        capacity = 0;
        is_pinned = false;
    }

    ~Image() { release(); }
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
    float data[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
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
    double wall_total_ms{-1.0};  // Used by V4 (streams) when stages overlap

    int num_kp_left{0};
    int num_kp_right{0};
    int num_matches{0};
    int num_inliers{0};

    double total_ms() const {
        if (wall_total_ms >= 0.0) {
            return wall_total_ms;
        }
        return preprocess_ms + keypoints_ms + descriptors_ms + matching_ms + homography_ms +
               warping_ms + transfer_ms;
    }
};

#endif
