// ============================================================================
// File:        versions.h
// Author:     DangVoHongPhuc (InfiniteVoidLoop)
// Created:     2026-10-18 22:11:52
// Description: This is a header file that contains running version information.
// ============================================================================

#ifndef VERSIONS_H
#define VERSIONS_H

#include <vector>

#include "common.h"

Image run_v0_sequential(const Image& left, const Image& right, const ConfigParams& params,
                        Homography& out_H, TimeProcessing& timing);
Image run_v1_basic(const Image& left, const Image& right, const ConfigParams& params,
                   Homography& out_H, TimeProcessing& timing);

// Temporary V0 stage declarations used during incremental V1 GPU porting
std::vector<Keypoint> keypointDetection(const Image& gray_img, const ConfigParams& params);
std::vector<BinaryDescriptor> keypointDescriptor(const Image& gray_img,
                                                 const std::vector<Keypoint>& keypoints,
                                                 const ConfigParams& params);
std::vector<Match> keypointMatching(const std::vector<BinaryDescriptor>& desc_left,
                                    const std::vector<BinaryDescriptor>& desc_right,
                                    const ConfigParams& params);
Homography estimateHomography(const std::vector<Keypoint>& kp_left,
                              const std::vector<Keypoint>& kp_right,
                              const std::vector<Match>& matches, const ConfigParams& params,
                              int& out_inliers);
Image warpAndBlend(const Image& left, const Image& right, const Homography& H);

#endif
