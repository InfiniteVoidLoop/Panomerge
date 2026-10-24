// ============================================================================
// File:        opencv.cpp
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Description: OpenCV baseline comparison implementation
// ============================================================================

#include "opencv.h"

#include <chrono>
#include <cmath>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>

using namespace std;
using namespace cv;

static Mat imageToMat(const Image& img) {
    Mat rgb(img.height, img.width, CV_8UC3, img.data);
    Mat bgr;
    cvtColor(rgb, bgr, COLOR_RGB2BGR);
    return bgr;
}

static Image matToImage(const Mat& bgr) {
    Mat rgb;
    cvtColor(bgr, rgb, COLOR_BGR2RGB);
    Image img(rgb.cols, rgb.rows, 3);
    copy(rgb.data, rgb.data + rgb.cols * rgb.rows * 3, img.data);
    return img;
}

Image run_opencv(const Image& left, const Image& right, const ConfigParams& params,
                 const Homography& H_v0, OpenCvStats& stats) {
    Mat left_cv = imageToMat(left);
    Mat right_cv = imageToMat(right);

    auto t_start = chrono::high_resolution_clock::now();

    // 1. Detect and compute ORB features
    Ptr<ORB> orb = ORB::create(params.max_keypoints);
    vector<KeyPoint> kp_l, kp_r;
    Mat desc_l, desc_r;
    orb->detectAndCompute(left_cv, noArray(), kp_l, desc_l);
    orb->detectAndCompute(right_cv, noArray(), kp_r, desc_r);

    stats.num_kp_left = kp_l.size();
    stats.num_kp_right = kp_r.size();

    // 2. Feature Matching (BFMatcher + Lowe's Ratio Test)
    BFMatcher matcher(NORM_HAMMING);
    vector<vector<DMatch>> knn_matches;
    matcher.knnMatch(desc_r, desc_l, knn_matches, 2);

    vector<Point2f> pts_r, pts_l;
    for (size_t i = 0; i < knn_matches.size(); ++i) {
        if (knn_matches[i][0].distance < params.ratio_thresh * knn_matches[i][1].distance) {
            pts_r.push_back(kp_r[knn_matches[i][0].queryIdx].pt);
            pts_l.push_back(kp_l[knn_matches[i][0].trainIdx].pt);
        }
    }
    stats.num_matches = pts_r.size();

    // 3. RANSAC Homography
    vector<uchar> inliers_mask;
    Mat H_cv = findHomography(pts_r, pts_l, RANSAC, params.ransac_inlier_thresh, inliers_mask);
    stats.num_inliers = countNonZero(inliers_mask);

    auto t_end = chrono::high_resolution_clock::now();
    stats.time_ms = chrono::duration<double, milli>(t_end - t_start).count();

    if (H_cv.empty() || H_cv.rows != 3 || H_cv.cols != 3) {
        return left;
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            stats.H[r * 3 + c] = H_cv.at<double>(r, c);
        }
    }

    // 4. Compute 4-Corner Transfer Error between V0 and OpenCV
    // In V0: (row x, col y). In OpenCV: (col u, row v).
    // Convert V0 H to OpenCV frame: H_v0_cv = P * H_v0 * P
    double H_v0_in_cv[3][3] = {
        {H_v0.data[4], H_v0.data[3], H_v0.data[5]},
        {H_v0.data[1], H_v0.data[0], H_v0.data[2]},
        {H_v0.data[7], H_v0.data[6], H_v0.data[8]}
    };

    int W = right.width;
    int H = right.height;
    Point2f corners[4] = {
        Point2f(0.0f, 0.0f),
        Point2f((float)(W - 1), 0.0f),
        Point2f(0.0f, (float)(H - 1)),
        Point2f((float)(W - 1), (float)(H - 1))
    };

    double sum_err = 0.0;
    for (int i = 0; i < 4; ++i) {
        float u = corners[i].x;
        float v = corners[i].y;

        double w_v0 = H_v0_in_cv[2][0] * u + H_v0_in_cv[2][1] * v + H_v0_in_cv[2][2];
        double u_v0 = (H_v0_in_cv[0][0] * u + H_v0_in_cv[0][1] * v + H_v0_in_cv[0][2]) / w_v0;
        double v_v0 = (H_v0_in_cv[1][0] * u + H_v0_in_cv[1][1] * v + H_v0_in_cv[1][2]) / w_v0;

        double w_cv = H_cv.at<double>(2, 0) * u + H_cv.at<double>(2, 1) * v + H_cv.at<double>(2, 2);
        double u_cv = (H_cv.at<double>(0, 0) * u + H_cv.at<double>(0, 1) * v + H_cv.at<double>(0, 2)) / w_cv;
        double v_cv = (H_cv.at<double>(1, 0) * u + H_cv.at<double>(1, 1) * v + H_cv.at<double>(1, 2)) / w_cv;

        double err = sqrt((u_v0 - u_cv) * (u_v0 - u_cv) + (v_v0 - v_cv) * (v_v0 - v_cv));
        stats.corner_errors[i] = err;
        sum_err += err;
    }
    stats.avg_corner_error = sum_err / 4.0;

    // 5. Warp and blend panorama with OpenCV
    // Project right corners to find canvas bounds
    vector<Point2f> r_corners = {
        Point2f(0, 0), Point2f(W - 1, 0), Point2f(0, H - 1), Point2f(W - 1, H - 1)
    };
    vector<Point2f> proj_corners;
    perspectiveTransform(r_corners, proj_corners, H_cv);

    double min_u = 0, max_u = left.width - 1;
    double min_v = 0, max_v = left.height - 1;
    for (const auto& pt : proj_corners) {
        min_u = min(min_u, (double)pt.x);
        max_u = max(max_u, (double)pt.x);
        min_v = min(min_v, (double)pt.y);
        max_v = max(max_v, (double)pt.y);
    }

    int out_w = min(max((int)ceil(max_u) + 1, left.width), left.width * 3);
    int out_h = min(max((int)ceil(max_v) + 1, left.height), left.height * 3);

    Mat pano_cv;
    warpPerspective(right_cv, pano_cv, H_cv, Size(out_w, out_h));

    Mat roi(pano_cv, Rect(0, 0, left_cv.cols, left_cv.rows));
    left_cv.copyTo(roi);

    return matToImage(pano_cv);
}
