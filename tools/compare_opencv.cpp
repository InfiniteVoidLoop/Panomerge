// ============================================================================
// File:        tools/compare_opencv.cpp
// Description: Standalone benchmark comparing custom V0 baseline against OpenCV
// ============================================================================

#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>

#include <opencv2/opencv.hpp>
#include <opencv2/geometry.hpp>

#include "common.h"
#include "versions.h"

using namespace std;
using namespace cv;

static Image matToImage(const Mat& bgr) {
    Mat rgb;
    cvtColor(bgr, rgb, COLOR_BGR2RGB);
    Image img(rgb.cols, rgb.rows, 3);
    copy(rgb.data, rgb.data + rgb.cols * rgb.rows * 3, img.data);
    return img;
}

static Mat imageToMat(const Image& img) {
    Mat rgb(img.height, img.width, CV_8UC3, img.data);
    Mat bgr;
    cvtColor(rgb, bgr, COLOR_RGB2BGR);
    return bgr.clone();
}

int main(int argc, char** argv) {
    string left_path = (argc > 1) ? argv[1] : "data/site1_outdoor/720p/left.jpg";
    string right_path = (argc > 2) ? argv[2] : "data/site1_outdoor/720p/right.jpg";

    cout << "====================================================================" << endl;
    cout << "  BENCHMARK: Custom V0 Sequential vs OpenCV (C++)" << endl;
    cout << "====================================================================" << endl;
    cout << "Left Image : " << left_path << endl;
    cout << "Right Image: " << right_path << endl << endl;

    Mat left_cv = imread(left_path);
    Mat right_cv = imread(right_path);
    if (left_cv.empty() || right_cv.empty()) {
        cerr << "Error: Could not load input images!" << endl;
        return 1;
    }

    // 1. Run Custom V0 Sequential Baseline
    Image left_v0 = matToImage(left_cv);
    Image right_v0 = matToImage(right_cv);

    ConfigParams params;
    TimeProcessing timing_v0;
    Homography H_v0;

    auto t_start_v0 = chrono::high_resolution_clock::now();
    Image pano_v0 = run_v0_sequential(left_v0, right_v0, params, H_v0, timing_v0);
    auto t_end_v0 = chrono::high_resolution_clock::now();
    double time_v0_ms = chrono::duration<double, milli>(t_end_v0 - t_start_v0).count();

    // 2. Run OpenCV Pipeline (ORB + BFMatcher + RANSAC)
    auto t_start_cv = chrono::high_resolution_clock::now();
    Ptr<ORB> orb = ORB::create(params.max_keypoints);
    vector<KeyPoint> kp_l_cv, kp_r_cv;
    Mat desc_l_cv, desc_r_cv;
    orb->detectAndCompute(left_cv, noArray(), kp_l_cv, desc_l_cv);
    orb->detectAndCompute(right_cv, noArray(), kp_r_cv, desc_r_cv);

    BFMatcher matcher(NORM_HAMMING);
    vector<vector<DMatch>> knn_matches;
    matcher.knnMatch(desc_r_cv, desc_l_cv, knn_matches, 2);

    vector<Point2f> pts_r_cv, pts_l_cv;
    for (size_t i = 0; i < knn_matches.size(); ++i) {
        if (knn_matches[i][0].distance < params.ratio_thresh * knn_matches[i][1].distance) {
            pts_r_cv.push_back(kp_r_cv[knn_matches[i][0].queryIdx].pt);
            pts_l_cv.push_back(kp_l_cv[knn_matches[i][0].trainIdx].pt);
        }
    }

    vector<uchar> inliers_mask;
    Mat H_cv = findHomography(pts_r_cv, pts_l_cv, RANSAC, params.ransac_inlier_thresh, inliers_mask);
    int inliers_cv = countNonZero(inliers_mask);

    auto t_end_cv = chrono::high_resolution_clock::now();
    double time_cv_ms = chrono::duration<double, milli>(t_end_cv - t_start_cv).count();

    // 3. Print Side-by-Side Comparison Table
    cout << fixed << setprecision(3);
    cout << "--------------------------------------------------------------------" << endl;
    cout << "Metric                       |      Custom V0 |         OpenCV" << endl;
    cout << "--------------------------------------------------------------------" << endl;
    cout << "Keypoints Left               | " << setw(14) << timing_v0.num_kp_left << " | " << setw(14) << kp_l_cv.size() << endl;
    cout << "Keypoints Right              | " << setw(14) << timing_v0.num_kp_right << " | " << setw(14) << kp_r_cv.size() << endl;
    cout << "Candidate Matches            | " << setw(14) << timing_v0.num_matches << " | " << setw(14) << pts_r_cv.size() << endl;
    cout << "RANSAC Inliers               | " << setw(14) << timing_v0.num_inliers << " | " << setw(14) << inliers_cv << endl;
    double inlier_ratio_v0 = (timing_v0.num_matches > 0) ? (100.0 * timing_v0.num_inliers / timing_v0.num_matches) : 0.0;
    double inlier_ratio_cv = (!pts_r_cv.empty()) ? (100.0 * inliers_cv / pts_r_cv.size()) : 0.0;
    cout << "Inlier Ratio                 | " << setw(13) << inlier_ratio_v0 << "% | " << setw(13) << inlier_ratio_cv << "%" << endl;
    cout << "Pipeline Total Time          | " << setw(11) << time_v0_ms << " ms | " << setw(11) << time_cv_ms << " ms" << endl;
    cout << "--------------------------------------------------------------------" << endl << endl;

    // 4. Compute 4-Corner Transfer Error between V0 and OpenCV Homographies
    // In V0: (row x, col y). In OpenCV: (col u, row v).
    // Convert V0 H to OpenCV frame: H_v0_cv = P * H_v0 * P where P swaps (row, col)
    double H_v0_in_cv[3][3] = {
        {H_v0.data[4], H_v0.data[3], H_v0.data[5]},
        {H_v0.data[1], H_v0.data[0], H_v0.data[2]},
        {H_v0.data[7], H_v0.data[6], H_v0.data[8]}
    };

    int W = right_cv.cols;
    int H = right_cv.rows;
    Point2f corners[4] = {
        Point2f(0.0f, 0.0f),
        Point2f((float)(W - 1), 0.0f),
        Point2f(0.0f, (float)(H - 1)),
        Point2f((float)(W - 1), (float)(H - 1))
    };

    cout << "4-Corner Transfer Error (V0 vs OpenCV):" << endl;
    double sum_err = 0.0;
    const char* corner_names[4] = {"Top-Left    ", "Top-Right   ", "Bottom-Left ", "Bottom-Right"};

    for (int i = 0; i < 4; ++i) {
        float u = corners[i].x;
        float v = corners[i].y;

        // Project with V0 H (in cv frame)
        double w_v0 = H_v0_in_cv[2][0] * u + H_v0_in_cv[2][1] * v + H_v0_in_cv[2][2];
        double u_v0 = (H_v0_in_cv[0][0] * u + H_v0_in_cv[0][1] * v + H_v0_in_cv[0][2]) / w_v0;
        double v_v0 = (H_v0_in_cv[1][0] * u + H_v0_in_cv[1][1] * v + H_v0_in_cv[1][2]) / w_v0;

        // Project with OpenCV H
        double w_cv = H_cv.at<double>(2,0) * u + H_cv.at<double>(2,1) * v + H_cv.at<double>(2,2);
        double u_cv = (H_cv.at<double>(0,0) * u + H_cv.at<double>(0,1) * v + H_cv.at<double>(0,2)) / w_cv;
        double v_cv = (H_cv.at<double>(1,0) * u + H_cv.at<double>(1,1) * v + H_cv.at<double>(1,2)) / w_cv;

        double err = sqrt((u_v0 - u_cv) * (u_v0 - u_cv) + (v_v0 - v_cv) * (v_v0 - v_cv));
        sum_err += err;

        cout << "  Corner " << corner_names[i] << " : V0 -> (" << setw(7) << u_v0 << ", " << setw(7) << v_v0
             << ")  |  OpenCV -> (" << setw(7) << u_cv << ", " << setw(7) << v_cv
             << ")  |  Diff = " << setw(6) << err << " px" << endl;
    }

    double avg_err = sum_err / 4.0;
    cout << "--------------------------------------------------------------------" << endl;
    cout << "Average Corner Transfer Deviation: " << avg_err << " pixels" << endl;
    cout << "====================================================================" << endl;

    // Save V0 output
    imwrite("data/outputs/compare_v0.jpg", imageToMat(pano_v0));
    cout << "Saved custom V0 panorama to 'data/outputs/compare_v0.jpg'" << endl;

    // Save OpenCV output
    Mat pano_cv;
    warpPerspective(right_cv, pano_cv, H_cv, Size(pano_v0.width, pano_v0.height));
    Mat roi(pano_cv, Rect(0, 0, left_cv.cols, left_cv.rows));
    left_cv.copyTo(roi);
    imwrite("data/outputs/compare_opencv.jpg", pano_cv);
    cout << "Saved OpenCV panorama to   'data/outputs/compare_opencv.jpg'" << endl;

    return 0;
}
