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

#include "common.h"
#include "cuda_utils.cuh"
#include "stb_image.h"
#include "stb_image_write.h"
#include "versions.h"

using namespace std;

static void printUsage(const char* prog_name) {
    fprintf(stderr,
            "Usage: %s <left_image> <right_image> <output_image> "
            "[--version <0|1|2|...>] [--runs <N>]\n",
            prog_name);
}

static bool loadImageRGB(const string& path, Image& out_img) {
    int w = 0, h = 0, c = 0;
    uint8_t* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) {
        fprintf(stderr, "Error: Failed to load image '%s'\n", path.c_str());
        return false;
    }
    out_img = Image(w, h, 3);
    copy(raw, raw + (w * h * 3), out_img.data);
    stbi_image_free(raw);
    return true;
}

static bool saveImageRGB(const string& path, const Image& img) {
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
        default:
            fprintf(stderr, "Error: Unsupported version %d (only --version 0 is implemented)\n",
                    version);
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

    printf("====================================================================\n");
    printf("Panorama Image Stitching Benchmark (Version V%d, Runs: %d)\n", version, runs);
    printGpuInfo();
    printf("====================================================================\n");

    // Load input images (excluded from pipeline timing)
    Image left_img, right_img;
    if (!loadImageRGB(left_path, left_img) || !loadImageRGB(right_path, right_img)) {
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

    printf("\n--------------------------------------------------------------------\n");
    printf("%-28s | %12s | %12s | %7s\n", "Pipeline Stage", "Avg (ms)", "Min (ms)",
           "Runtime Percentage (%)");
    printf("--------------------------------------------------------------------\n");
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 1: Preprocessing", avg_time.preprocess_ms,
           min_time.preprocess_ms, pct(avg_time.preprocess_ms));
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 2: Keypoint Detection",
           avg_time.keypoints_ms, min_time.keypoints_ms, pct(avg_time.keypoints_ms));
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 3: BRIEF Description",
           avg_time.descriptors_ms, min_time.descriptors_ms, pct(avg_time.descriptors_ms));
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 4: Feature Matching", avg_time.matching_ms,
           min_time.matching_ms, pct(avg_time.matching_ms));
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 5: Homography (RANSAC)",
           avg_time.homography_ms, min_time.homography_ms, pct(avg_time.homography_ms));
    printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Stage 6: Warping & Blending",
           avg_time.warping_ms, min_time.warping_ms, pct(avg_time.warping_ms));
    if (version > 0) {
        printf("%-28s | %12.3f | %12.3f | %6.2f%%\n", "Host-Device Transfer", avg_time.transfer_ms,
               min_time.transfer_ms, pct(avg_time.transfer_ms));
    }
    printf("--------------------------------------------------------------------\n");
    printf("%-28s | %12.3f | %12.3f | 100.00%%\n", "Total Pipeline Time", total_avg, min_total_ms);
    printf("--------------------------------------------------------------------\n");

    printf("\nEstimated Homography Matrix H (Right -> Left):\n");
    for (int r = 0; r < 3; ++r) {
        printf("  [%12.6f, %12.6f, %12.6f]\n", out_H.data[r * 3 + 0], out_H.data[r * 3 + 1],
               out_H.data[r * 3 + 2]);
    }

    // Save output panorama (excluded from pipeline timing)
    if (!saveImageRGB(output_path, panorama)) {
        fprintf(stderr, "Error: Failed to save output panorama to '%s'\n", output_path.c_str());
        return EXIT_FAILURE;
    }
    printf("\nSaved output panorama (%d x %d) to '%s'\n", panorama.width, panorama.height,
           output_path.c_str());

    return EXIT_SUCCESS;
}
