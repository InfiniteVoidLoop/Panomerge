// ============================================================================
// File:        versions.h
// Author:     DangVoHongPhuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:11:52
// Description: This is a header file that contains running version information.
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
