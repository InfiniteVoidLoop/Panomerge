// ============================================================================
// File:        fast_9.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: V0 CPU FAST-9 header.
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
