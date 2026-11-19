// ============================================================================
// File:        preprocessing.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:40:32
// Description: V0 sequential implementation of Stage 1 Preprocessing
//              (RGB -> Grayscale -> 2D Box Blur convolution).
// ============================================================================

#include "preprocessing.h"

#include <algorithm>

using namespace std;

Image rgbToGray(const Image& rgb_img) {
    Image gray_img(rgb_img.width, rgb_img.height, 1);

    for (int i = 0; i < rgb_img.width * rgb_img.height; ++i) {
        int idx = i * 3;
        float r = rgb_img.data[idx];
        float g = rgb_img.data[idx + 1];
        float b = rgb_img.data[idx + 2];
        gray_img.data[i] = 0.299f * r + 0.587f * g + 0.114f * b;
    }

    return gray_img;
}

uint8_t convolvePixel(const Image& image, int x, int y, const float* kernel, int kernel_size) {
    int delta = kernel_size / 2;
    float sum = 0.0f;

    for (int ky = -delta; ky <= delta; ++ky) {
        for (int kx = -delta; kx <= delta; ++kx) {
            int img_x = min(max(x + kx, 0), image.width - 1);
            int img_y = min(max(y + ky, 0), image.height - 1);
            int idx = img_y * image.width + img_x;

            float kernel_value = kernel[(ky + delta) * kernel_size + (kx + delta)];
            sum += image.data[idx] * kernel_value;
        }
    }

    return min(max(sum, 0.0f), 255.0f);
}

Image boxBlur(const Image& gray_img, int filter_width) {
    Image gray_blurred(gray_img.width, gray_img.height, 1);

    // NOTE: Create blur kernel
    float* blur_kernel = new float[filter_width * filter_width];
    for (int i = 0; i < filter_width; i++) {
        for (int j = 0; j < filter_width; j++) {
            blur_kernel[i * filter_width + j] = 1.0f / (filter_width * filter_width);
        }
    }

    // NOTE: Convolve gray-scale image with blur kernel
    for (int pixel_y = 0; pixel_y < gray_img.height; ++pixel_y) {
        for (int pixel_x = 0; pixel_x < gray_img.width; ++pixel_x) {
            gray_blurred.data[pixel_y * gray_img.width + pixel_x] =
                convolvePixel(gray_img, pixel_x, pixel_y, blur_kernel, filter_width);
        }
    }

    delete[] blur_kernel;
    return gray_blurred;
}

Image preprocessing(const Image& rgb_img, const ConfigParams& params) {
    Image gray_img = rgbToGray(rgb_img);
    return boxBlur(gray_img, params.filter_width);
}
