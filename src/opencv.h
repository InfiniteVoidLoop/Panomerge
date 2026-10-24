// ============================================================================
// File:        opencv.h
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: OpenCV baseline comparison module for Panorama Stitching
// ============================================================================

#ifndef OPENCV_H
#define OPENCV_H

#include <string>
#include "common.h"

using namespace std;

struct OpenCvStats {
    int num_kp_left{0};
    int num_kp_right{0};
    int num_matches{0};
    int num_inliers{0};
    double time_ms{0.0};
    double H[9]{0.0};
    double corner_errors[4]{0.0};
    double avg_corner_error{0.0};
};

Image run_opencv(const Image& left, const Image& right, const ConfigParams& params,
                 const Homography& H_v0, OpenCvStats& stats);

#endif
