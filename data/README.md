# Dataset Specification & Organization (`data/`)

This directory contains the image datasets curated and standardized in accordance with **Section 1.2 & Section 3.6** of the **CSC14120 Parallel Programming Midterm Specification**.

All image pairs are strictly formatted to a **16:9 aspect ratio** and prepared across three benchmark resolution tiers to evaluate pipeline scalability and demonstrate **Amdahl's Law**.

---

## 1. Resolution Tiers

| Resolution Tier | Width $\times$ Height | Total Megapixels | Purpose |
| :--- | :---: | :---: | :--- |
| **720p** (Small) | $1280 \times 720$ | $\approx 0.92\text{ MP}$ | Quick sanity checks, parameter tuning, baseline verification |
| **1080p** (Medium) | $1920 \times 1080$ | $\approx 2.07\text{ MP}$ | Standard Full HD benchmark for feature detection & matching |
| **4K** (Large) | $3840 \times 2160$ | $\approx 8.29\text{ MP}$ | Stress testing compute-heavy stages (Smoothing, FAST-9, Warping) |

---

## 2. Directory Structure

```text
data/
├── README.md                      # Dataset documentation and benchmark guidelines
├── site1_outdoor/                 # Site 1: Outdoor natural & waterfront scene
│   ├── 720p/                      # left.jpg, right.jpg (1280 x 720)
│   ├── 1080p/                     # left.jpg, right.jpg (1920 x 1080)
│   └── 4k/                        # left.jpg, right.jpg (3840 x 2160)
├── site2_building/                # Site 2: Architectural & urban structure scene
│   ├── 720p/                      # left.jpg, right.jpg (1280 x 720)
│   ├── 1080p/                     # left.jpg, right.jpg (1920 x 1080)
│   └── 4k/                        # left.jpg, right.jpg (3840 x 2160)
├── site3_indoor/                  # Site 3: Indoor living room scene
│   ├── 720p/                      # left.jpg, right.jpg (1280 x 720)
│   ├── 1080p/                     # left.jpg, right.jpg (1920 x 1080)
│   └── 4k/                        # left.jpg, right.jpg (3840 x 2160)
├── challenging/                   # Challenging scene: Perspective distortion & low overlap
│   ├── 720p/                      # left.jpg, right.jpg (1280 x 720)
│   ├── 1080p/                     # left.jpg, right.jpg (1920 x 1080)
│   └── 4k/                        # left.jpg, right.jpg (3840 x 2160)
└── outputs/                       # Stitched panorama results
    ├── site1_outdoor/{720p, 1080p, 4k}/
    ├── site2_building/{720p, 1080p, 4k}/
    ├── site3_indoor/{720p, 1080p, 4k}/
    └── challenging/{720p, 1080p, 4k}/
```

---

## 3. Site Descriptions & Characteristics

1. **Site 1 (`site1_outdoor`)**:
   - **Scene**: Open-air natural landscape with rich vegetation and horizon textures.
   - **Characteristics**: Large number of corner keypoints, high inlier ratio ($\approx 89\%$), ideal for benchmarking spatial distribution of feature points.
2. **Site 2 (`site2_building`)**:
   - **Scene**: Urban architectural facade with structural lines and geometric windows.
   - **Characteristics**: Regular geometric structures, moderate inlier ratio ($\approx 80\%$), suitable for verifying projective homography accuracy.
3. **Site 3 (`site3_indoor`)**:
   - **Scene**: Domestic indoor scene with close-range objects and furniture.
   - **Characteristics**: Distinct planar surfaces, high feature quality, very high inlier ratio ($\approx 95\%$), minimal corner transfer deviation ($< 2\text{ px}$).
4. **Challenging (`challenging`)**:
   - **Scene**: Complex viewing angle with wide baseline, lighting variation, and lower overlap ratio.
   - **Characteristics**: Tests RANSAC resilience under low inlier ratios ($25\% - 47\%$) and evaluates blending quality across exposure differences.

---

## 4. Running Benchmarks with `./stitch`

The benchmark executable `./stitch` accepts either a directory or a target file path for the output. Parent directories are automatically created.

### Syntax
```bash
./stitch <left_image> <right_image> <output_dir_or_file> [--version 0] [--runs N]
```

### Examples

#### Run Single Benchmark (Site 1 - 720p)
```bash
./stitch data/site1_outdoor/720p/left.jpg data/site1_outdoor/720p/right.jpg data/outputs/site1_outdoor/720p --version 0 --runs 1
```
*Outputs generated:*
- `data/outputs/site1_outdoor/720p/output_v0.jpg`: Stitched panorama by custom sequential V0 pipeline.
- `data/outputs/site1_outdoor/720p/output_opencv.jpg`: Reference panorama produced by OpenCV.

#### Multi-Resolution Benchmark (Site 1 across all 3 resolutions)
```bash
# 720p
./stitch data/site1_outdoor/720p/left.jpg data/site1_outdoor/720p/right.jpg data/outputs/site1_outdoor/720p --version 0 --runs 5

# 1080p
./stitch data/site1_outdoor/1080p/left.jpg data/site1_outdoor/1080p/right.jpg data/outputs/site1_outdoor/1080p --version 0 --runs 5

# 4K
./stitch data/site1_outdoor/4k/left.jpg data/site1_outdoor/4k/right.jpg data/outputs/site1_outdoor/4k --version 0 --runs 5
```
