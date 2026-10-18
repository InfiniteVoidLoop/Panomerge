// ============================================================================
// File:        convolution.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:40:32
// Description: This header file contains convolution operations for image processing.
// ============================================================================

#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include "common.h"

uint8_t convolvePixel(const Image& image, int x, int y, const float* kernel, int kernel_size);

#endif // CONVOLUTION_H
