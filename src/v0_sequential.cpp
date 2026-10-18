// ============================================================================
// File:        v0_sequential.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:30:28
// Description: This is version 0 implementation of CPU based stitching images.
// ============================================================================

#include <cmath>
#include <random>
#include <vector>

#include "common.h"
#include "convolution.h"
#include "cuda_utils.cuh"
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

    float* blur_kernel = new float[params.filter_width * params.filter_width];

    for (int i = 0; i < params.filter_width; i++) {
        for (int j = 0; j < params.filter_width; j++) {
            blur_kernel[i * params.filter_width + j] =
                1.0f / (params.filter_width * params.filter_width);
        }
    }

    for (int pixel_y = 0; pixel_y < gray_img.height; ++pixel_y) {
        for (int pixel_x = 0; pixel_x < gray_img.width; ++pixel_x) {
            gray_blurred.data[pixel_y * gray_img.width + pixel_x] =
                convolvePixel(gray_img, pixel_x, pixel_y, blur_kernel, params.filter_width);
        }
    }

    delete[] blur_kernel;

    return gray_blurred;
}

