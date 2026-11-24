// ============================================================================
// File:        main.cu
// Author:      Dang Vo Hong Phuc (InfiniteVoidLoop)
// Created:     2026-10-19
// Description: Main entry point, CLI parser, image I/O, and benchmark harness
//              for the Panorama Image Stitching pipeline.
// ============================================================================

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#include "common.h"
#include "cuda_utils.cuh"
#include "opencv.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include "versions.h"

using namespace std;

static void getOutputPaths(const string& base_path, int version, string& out_custom,
                           string& out_opencv) {
    filesystem::path p(base_path);
    string ver_tag = "_v" + to_string(version);

    if (!base_path.empty() && (base_path.back() == '/' || !p.has_extension())) {
        out_custom = (p / ("output" + ver_tag + ".jpg")).string();
        out_opencv = (p / "output_opencv.jpg").string();
    } else {
        string dir = p.parent_path().string();
        string stem = p.stem().string();
        string ext = p.extension().string();
        if (dir.empty()) {
            out_custom = stem + ver_tag + ext;
            out_opencv = stem + "_opencv" + ext;
        } else {
            out_custom = dir + "/" + stem + ver_tag + ext;
            out_opencv = dir + "/" + stem + "_opencv" + ext;
        }
    }
}

static void printUsage(const char* prog_name) {
    fprintf(stderr,
            "Usage: %s <left_image> <right_image> <output_image> "
            "[--version <0|1|2|...>] [--runs <N>]\n",
            prog_name);
}

static bool loadImageRGB(const string& path, Image& out_img, bool pinned = false) {
    int w = 0, h = 0, c = 0;
    uint8_t* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) {
        fprintf(stderr, "Error: Failed to load image '%s'\n", path.c_str());
        return false;
    }
    out_img = Image(w, h, 3, pinned);
    copy(raw, raw + ((size_t)w * h * 3), out_img.data);
    stbi_image_free(raw);
    return true;
}

static bool saveImageRGB(const string& path, const Image& img) {
    filesystem::path p(path);
    if (p.has_parent_path()) {
        filesystem::create_directories(p.parent_path());
    }

    string ext = "";
    size_t dot_pos = path.find_last_of('.');
    if (dot_pos != string::npos) {
        ext = path.substr(dot_pos);
        for (char& ch : ext)
            ch = tolower(ch);
    }

    int ok = 0;
    if (ext == ".jpg" || ext == ".jpeg") {
        ok = stbi_write_jpg(path.c_str(), img.width, img.height, img.channels, img.data, 95);
    } else {
        ok = stbi_write_png(path.c_str(), img.width, img.height, img.channels, img.data,
                            img.width * img.channels);
    }
    return ok != 0;
}

static Image dispatchVersion(int version, const Image& left, const Image& right,
                             const ConfigParams& params, Homography& out_H,
                             TimeProcessing& timing) {
    switch (version) {
        case 0:
            return run_v0_sequential(left, right, params, out_H, timing);
        case 1:
            return run_v1_basic(left, right, params, out_H, timing);
        case 2:
            return run_v2_optimized(left, right, params, out_H, timing);
        case 3:
            return run_v3_optimized(left, right, params, out_H, timing);
        case 4:
            return run_v4_optimized(left, right, params, out_H, timing);
        default:
            fprintf(stderr, "Error: Unsupported version %d (supported: 0, 1, 2, 3, 4)\n", version);
            exit(EXIT_FAILURE);
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }

    string left_path = argv[1];
    string right_path = argv[2];
    string output_path = argv[3];
    int version = 0;
    int runs = 5;

    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--version") == 0 && i + 1 < argc) {
            version = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = max(1, atoi(argv[++i]));
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            printUsage(argv[0]);
            return EXIT_FAILURE;
        }
    }

    printf("===========================================================================\n");
    printf("Panorama Image Stitching Benchmark (Version V%d, Runs: %d)\n", version, runs);
    printGpuInfo();
    printf("===========================================================================\n");

    // Load input images (directly into pinned memory for V3+)
    bool use_pinned = (version >= 3);
    Image left_img, right_img;
    if (!loadImageRGB(left_path, left_img, use_pinned) ||
        !loadImageRGB(right_path, right_img, use_pinned)) {
        return EXIT_FAILURE;
    }
    printf("Left Image : %s (%d x %d)\n", left_path.c_str(), left_img.width, left_img.height);
    printf("Right Image: %s (%d x %d)\n", right_path.c_str(), right_img.width, right_img.height);

    ConfigParams params;
    Homography out_H;
    TimeProcessing warmup_timing;

    // Warm-up run (initializes CUDA events & warms up caches)
    printf("Running warm-up iteration...\n");
    Image panorama = dispatchVersion(version, left_img, right_img, params, out_H, warmup_timing);

    // Timed benchmark runs
    TimeProcessing avg_time;
    TimeProcessing min_time;
    min_time.preprocess_ms = 1e18;
    min_time.keypoints_ms = 1e18;
    min_time.descriptors_ms = 1e18;
    min_time.matching_ms = 1e18;
    min_time.homography_ms = 1e18;
    min_time.warping_ms = 1e18;
    min_time.transfer_ms = 1e18;
    double min_total_ms = 1e18;

    for (int r = 0; r < runs; ++r) {
        TimeProcessing t;
        panorama = dispatchVersion(version, left_img, right_img, params, out_H, t);

        avg_time.preprocess_ms += t.preprocess_ms / runs;
        avg_time.keypoints_ms += t.keypoints_ms / runs;
        avg_time.descriptors_ms += t.descriptors_ms / runs;
        avg_time.matching_ms += t.matching_ms / runs;
        avg_time.homography_ms += t.homography_ms / runs;
        avg_time.warping_ms += t.warping_ms / runs;
        avg_time.transfer_ms += t.transfer_ms / runs;
        if (t.wall_total_ms >= 0.0) {
            if (avg_time.wall_total_ms < 0.0) {
                avg_time.wall_total_ms = 0.0;
            }
            avg_time.wall_total_ms += t.wall_total_ms / runs;
        }

        min_time.preprocess_ms = min(min_time.preprocess_ms, t.preprocess_ms);
        min_time.keypoints_ms = min(min_time.keypoints_ms, t.keypoints_ms);
        min_time.descriptors_ms = min(min_time.descriptors_ms, t.descriptors_ms);
        min_time.matching_ms = min(min_time.matching_ms, t.matching_ms);
        min_time.homography_ms = min(min_time.homography_ms, t.homography_ms);
        min_time.warping_ms = min(min_time.warping_ms, t.warping_ms);
        min_time.transfer_ms = min(min_time.transfer_ms, t.transfer_ms);
        min_total_ms = min(min_total_ms, t.total_ms());

        avg_time.num_kp_left = t.num_kp_left;
        avg_time.num_kp_right = t.num_kp_right;
        avg_time.num_matches = t.num_matches;
        avg_time.num_inliers = t.num_inliers;
    }

    printf("Keypoints  : Left = %d, Right = %d\n", avg_time.num_kp_left, avg_time.num_kp_right);
    printf("Matching   : %d candidate matches, %d RANSAC inliers\n", avg_time.num_matches,
           avg_time.num_inliers);

    double total_avg = avg_time.total_ms();
    auto pct = [&](double ms) { return (total_avg > 0.0) ? (ms / total_avg * 100.0) : 0.0; };

    printf("\n---------------------------------------------------------------------------\n");
    printf("%-28s | %12s | %12s | %14s\n", "Pipeline Stage", "Avg (ms)", "Min (ms)",
           "Percentage (%)");
    printf("---------------------------------------------------------------------------\n");
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 1: Preprocessing", avg_time.preprocess_ms,
           min_time.preprocess_ms, pct(avg_time.preprocess_ms));
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 2: Keypoint Detection",
           avg_time.keypoints_ms, min_time.keypoints_ms, pct(avg_time.keypoints_ms));
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 3: BRIEF Description",
           avg_time.descriptors_ms, min_time.descriptors_ms, pct(avg_time.descriptors_ms));
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 4: Feature Matching", avg_time.matching_ms,
           min_time.matching_ms, pct(avg_time.matching_ms));
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 5: Homography (RANSAC)",
           avg_time.homography_ms, min_time.homography_ms, pct(avg_time.homography_ms));
    printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Stage 6: Warping & Blending",
           avg_time.warping_ms, min_time.warping_ms, pct(avg_time.warping_ms));
    if (version > 0) {
        printf("%-28s | %12.3f | %12.3f | %13.2f%%\n", "Host-Device Transfer", avg_time.transfer_ms,
               min_time.transfer_ms, pct(avg_time.transfer_ms));
    }
    printf("---------------------------------------------------------------------------\n");
    printf("%-28s | %12.3f | %12.3f | %13s\n", "Total Pipeline Time", total_avg, min_total_ms,
           "100.00%");
    printf("---------------------------------------------------------------------------\n");

    printf("\nEstimated Homography Matrix H (Right -> Left):\n");
    for (int r = 0; r < 3; ++r) {
        printf("  [%12.6f, %12.6f, %12.6f]\n", out_H.data[r * 3 + 0], out_H.data[r * 3 + 1],
               out_H.data[r * 3 + 2]);
    }

    // Run OpenCV comparison
    OpenCvStats cv_stats;
    Image pano_opencv = run_opencv(left_img, right_img, params, out_H, cv_stats);

    double inlier_ratio_v0 =
        (avg_time.num_matches > 0) ? (100.0 * avg_time.num_inliers / avg_time.num_matches) : 0.0;
    double inlier_ratio_cv =
        (cv_stats.num_matches > 0) ? (100.0 * cv_stats.num_inliers / cv_stats.num_matches) : 0.0;

    char custom_label[32];
    snprintf(custom_label, sizeof(custom_label), "Custom V%d", version);

    printf("\n===========================================================================\n");
    printf("  BENCHMARK COMPARISON: %s vs OpenCV\n", custom_label);
    printf("===========================================================================\n");
    printf("%-35s | %17s | %17s\n", "Metric", custom_label, "OpenCV");
    printf("---------------------------------------------------------------------------\n");
    printf("%-35s | %17d | %17d\n", "Keypoints Left", avg_time.num_kp_left, cv_stats.num_kp_left);
    printf("%-35s | %17d | %17d\n", "Keypoints Right", avg_time.num_kp_right,
           cv_stats.num_kp_right);
    printf("%-35s | %17d | %17d\n", "Candidate Matches", avg_time.num_matches,
           cv_stats.num_matches);
    printf("%-35s | %17d | %17d\n", "RANSAC Inliers", avg_time.num_inliers, cv_stats.num_inliers);
    printf("%-35s | %16.2f%% | %16.2f%%\n", "Inlier Ratio", inlier_ratio_v0, inlier_ratio_cv);
    printf("%-35s | %14.3f ms | %14.3f ms\n", "Pipeline Total Time", total_avg, cv_stats.time_ms);
    printf("---------------------------------------------------------------------------\n");

    printf("4-Corner Transfer Error (%s vs OpenCV):\n", custom_label);
    const char* corner_names[4] = {"Top-Left    ", "Top-Right   ", "Bottom-Left ", "Bottom-Right"};
    for (int c = 0; c < 4; ++c) {
        printf("  Corner %s : Diff = %8.3f px\n", corner_names[c], cv_stats.corner_errors[c]);
    }
    printf("---------------------------------------------------------------------------\n");
    printf("Average Corner Transfer Deviation: %8.3f pixels\n", cv_stats.avg_corner_error);
    printf("===========================================================================\n");

    // Save both output panoramas
    string path_custom, path_opencv;
    getOutputPaths(output_path, version, path_custom, path_opencv);

    if (!saveImageRGB(path_custom, panorama)) {
        fprintf(stderr, "Error: Failed to save %s panorama to '%s'\n", custom_label,
                path_custom.c_str());
        return EXIT_FAILURE;
    }
    printf("\nSaved %s panorama (%d x %d) to '%s'\n", custom_label, panorama.width,
           panorama.height, path_custom.c_str());

    if (!saveImageRGB(path_opencv, pano_opencv)) {
        fprintf(stderr, "Error: Failed to save OpenCV panorama to '%s'\n", path_opencv.c_str());
        return EXIT_FAILURE;
    }
    printf("Saved OpenCV panorama    (%d x %d) to '%s'\n", pano_opencv.width, pano_opencv.height,
           path_opencv.c_str());

    return EXIT_SUCCESS;
}
