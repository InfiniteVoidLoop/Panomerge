// ============================================================================
// File:        preprocessing.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:40:32
// Description: Header file for Stage 1 Preprocessing (RGB -> Grayscale -> Box Blur).
// ============================================================================

#ifndef V0_PREPROCESSING_H
#define V0_PREPROCESSING_H

#include "common.h"

Image rgbToGray(const Image& rgb_img);
uint8_t convolvePixel(const Image& image, int x, int y, const float* kernel, int kernel_size);
Image boxBlur(const Image& gray_img, int filter_width);
Image preprocessing(const Image& rgb_img, const ConfigParams& params);

#endif  // V0_PREPROCESSING_H
