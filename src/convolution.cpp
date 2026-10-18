// ============================================================================
// File:        convolution.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:40:32
// Description: Implementation of 1-channel 2D convolution for grayscale images.
// ============================================================================

#include "convolution.h"
using namespace std;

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

    return static_cast<uint8_t>(min(max(sum, 0.0f), 255.0f));
}

