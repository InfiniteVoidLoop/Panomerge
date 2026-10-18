// ============================================================================
// File:        fast_9.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-18 23:34:13
// Description:  This is header file for FAST-9 keypoint detection algorithm.
// ============================================================================

#ifndef FAST_9_H
#define FAST_9_H
#include <cmath>

#include "common.h"

bool isCorner(const Image& gray_img, int x, int y, int threshold);
float cornerScore(const Image& gray_img, int x, int y);
bool isLocalMax(const float* score_map, int width, int height, int x, int y, int nms_window);
float computeOrientation(const Image& gray_img, int x, int y, int patch_size);

#endif
