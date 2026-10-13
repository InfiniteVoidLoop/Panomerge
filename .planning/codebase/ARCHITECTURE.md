---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Architecture: Panorama Image Stitching Pipeline

**Analysis Date:** 2026-10-13

## System Overview

The system implements a classic end-to-end computer vision panorama stitching pipeline. Given two overlapping photos ($I_A$ and $I_B$) of a scene taken by rotating the camera about its center of projection, the pipeline estimates the homography transformation $H$ mapping $I_B$ into the coordinate frame of $I_A$ and renders an unified output panorama.

```
       Image A                         Image B
          │                               │
  ┌───────▼────────┐              ┌───────▼────────┐
  │ 1. Preprocess  │              │ 1. Preprocess  │  (Grayscale + Gaussian Blur)
  └───────┬────────┘              └───────┬────────┘
  ┌───────▼────────┐              ┌───────▼────────┐
  │ 2. Keypoints   │              │ 2. Keypoints   │  (FAST / Harris / Shi-Tomasi + NMS + Top-K)
  └───────┬────────┘              └───────┬────────┘
  ┌───────▼────────┐              ┌───────▼────────┐
  │ 3. Descriptors │              │ 3. Descriptors │  (BRIEF / ORB / SIFT-like)
  └───────┬────────┘              └───────┬────────┘
          └───────────────┬───────────────┘
                          │
                  ┌───────▼────────┐
                  │  4. Matching   │  (Brute-Force Nearest Neighbor + Ratio Test)
                  └───────┬────────┘
                  ┌───────▼────────┐
                  │ 5. Homography  │  (RANSAC + 4-Point DLT Estimation)
                  └───────┬────────┘
                  ┌───────▼────────┐
                  │ 6. Warp&Blend  │  (Inverse Warping + Linear/Feathering Blending)
                  └───────┬────────┘
                          │
                  ┌───────▼────────┐
                  │ Output Panorama│
                  └────────────────┘
```

---

## Pipeline Stages & Architectural Design

### Stage 1: Preprocessing

- **Function**: Converts multi-channel RGB input images into 1-channel luminance/grayscale images ($Y = 0.299R + 0.587G + 0.114B$) and applies a 2D Gaussian filter (or separable 1D horizontal & vertical passes) with standard deviation $\sigma$ to reduce sensor noise and high-frequency artifacts.
- **Data Flow**: `uint8_t[H * W * 3] (RGB)` → `float[H * W]` or `uint8_t[H * W]` (Smooth Grayscale).
- **Concurrency Characteristics**: Fully independent per image ($I_A$ and $I_B$) and embarrassingly parallel per pixel.

### Stage 2: Keypoint Detection

- **Function**: Detects prominent, repeatable features across the image. Standard algorithms include:
  - **FAST (Features from Accelerated Segment Test)**: High-speed corner detection testing intensity differences on a Bresenham circle of radius 3 (16 pixels).
  - **Harris / Shi-Tomasi Corner Detector**: Gradient covariance matrix structure tensor $M$, computing corner response function $R = \det(M) - k(\text{trace}(M))^2$ or $\lambda_{\min}$.
  - **Non-Maximum Suppression (NMS)**: Suppresses local non-extrema in a $3\times 3$ or $5\times 5$ window.
  - **Top-K Selection / Grid Bucketing**: Retains the highest-scoring keypoints across the image to maintain spatial uniformity.
- **Data Flow**: Grayscale image → Array of `Keypoint { float x, y; float response; }`.

### Stage 3: Feature Description

- **Function**: Encodes the neighborhood around each keypoint into an invariant vector:
  - **BRIEF / ORB**: 256-bit binary descriptor comparing pixel pairs within an oriented patch around the keypoint. Compact (32 bytes per keypoint), lightning-fast to compare via bitwise XOR and POPCOUNT.
  - **SIFT-like Gradient Histograms**: 128-dimensional floating point gradient orientation histograms.
- **Data Flow**: `Keypoint[]` + Grayscale image → Descriptor Matrix (e.g., `uint8_t[N][32]` for ORB or `float[N][128]` for SIFT).

### Stage 4: Feature Matching

- **Function**: Compares all descriptors from image $A$ against all descriptors from image $B$:
  - Distance Metric: Hamming distance for binary descriptors (`__popc(a ^ b)`); L2 Euclidean distance for float descriptors.
  - Filtering: Lowe's ratio test ($d_1 / d_2 < \tau$, typically $\tau \approx 0.75 - 0.8$) and optional mutual cross-checking.
- **Data Flow**: `DescA[N_A]`, `DescB[N_B]` → `Match[] { int idxA, idxB; float dist; }`.

### Stage 5: Homography Estimation (RANSAC)

- **Function**: Robustly finds the $3\times 3$ projective transformation matrix $H$ mapping homogeneous coordinates from $I_B$ to $I_A$:
  - Loops over $K$ hypothesis iterations (e.g., 1000 - 5000 iterations).
  - Randomly selects 4 non-collinear point correspondences.
  - Computes candidate $H$ via Direct Linear Transformation (DLT) solving an $8\times 9$ system via SVD or Gaussian elimination.
  - Counts inliers by calculating reprojection error: $\|p_A - H p_B\| < \epsilon$ (threshold $\epsilon \approx 3.0$ pixels).
  - Re-fits $H$ using all inliers in the best hypothesis.
- **Data Flow**: `Match[]` → Matrix $H \in \mathbb{R}^{3\times 3}$.

### Stage 6: Warping and Blending

- **Function**:
  - Computes the bounding box of the composite image by projecting corner vertices of $I_B$ through $H$ alongside $I_A$.
  - Inverse Warping: Iterates over destination panorama pixels and computes corresponding source coordinates in $I_B$ via $H^{-1}$ using bilinear interpolation.
  - Blending: Blends overlapping regions using linear feathering (weighted distance ramp) or multi-band Laplacian blending to eliminate exposure seams.
- **Data Flow**: $I_A$, $I_B$, $H \in \mathbb{R}^{3\times 3}$ → Output Panorama `uint8_t[H_{out} \times W_{out} \times 3]`.

---

## Architectural Versioning Strategy

1. **`V0` (Sequential Baseline)**: Single-threaded C/C++, baseline reference implementation, pure algorithmic focus, strict reproducibility.
2. **`V1` (Basic CUDA)**: Direct port to GPU kernels. 1 thread per pixel/keypoint/hypothesis. Verifies correctness against `V0`.
3. **`V2+` (Optimized CUDA)**: Shared memory tiling, constant memory kernels, warp primitives, stream concurrency, texture memory.

*Codebase architecture analysis: 2026-10-13*
