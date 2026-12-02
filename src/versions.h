// ============================================================================
// File:        versions.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: Pipeline entry points for V0-V4.
// ============================================================================

#ifndef VERSIONS_H
#define VERSIONS_H

#include "common.h"

Image run_v0_sequential(const Image& left, const Image& right, const ConfigParams& params,
                        Homography& out_H, TimeProcessing& timing);
Image run_v1_basic(const Image& left, const Image& right, const ConfigParams& params,
                   Homography& out_H, TimeProcessing& timing);
Image run_v2_optimized(const Image& left, const Image& right, const ConfigParams& params,
                       Homography& out_H, TimeProcessing& timing);
Image run_v3_optimized(const Image& left, const Image& right, const ConfigParams& params,
                       Homography& out_H, TimeProcessing& timing);
Image run_v4_optimized(const Image& left, const Image& right, const ConfigParams& params,
                       Homography& out_H, TimeProcessing& timing);

#endif
