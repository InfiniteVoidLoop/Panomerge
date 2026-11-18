# Version 1 (V1 — Basic CUDA) Implementation Report

**Hardware Tested:** `NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)`  
**Compiler & Flags:** `nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75`  
**Benchmark Protocol:** 1 warm-up run + 5 timed runs (`--runs 5`), CUDA Events (`cudaEventRecord` / `cudaEventElapsedTime`) for GPU stages & H2D/D2H transfers.  
**Porting Status:** Stages 1–4 ported to GPU (`preprocessing`, `keypointDetection`, `keypointDescriptor`, `keypointMatching`); Stages 5–6 temporarily run on V0 CPU helpers until ported step by step.

---

## 5. V1 Basic CUDA

### 5.1 Thread-to-Block Mapping (Per Stage)

#### Stage 1: Preprocessing (`RGB -> Grayscale -> 2D 5x5 Box Blur`) — [DONE]
- **Source:** [`src/v1/preprocessing.cu`](../src/v1/preprocessing.cu) (`rgbToGrayKernel`, `boxBlurKernel`, `v1::preprocessing`), orchestrated by [`src/v1/v1_basic.cu`](../src/v1/v1_basic.cu)
- **Grid / Block Configuration:**
  - 2D Thread Block: `(16, 16)` (256 threads per block)
  - 2D Grid: `((width + 15) / 16, (height + 15) / 16)`
  - 1 thread processes 1 pixel `(px, py)` for both `left` and `right` images.
- **Implementation Notes (Global Memory Baseline):**
  - `rgbToGrayKernel` reads 3 `uint8_t` RGB channels per thread and computes luminance `0.299f * r + 0.587f * g + 0.114f * b`.
  - `boxBlurKernel` reads the `5x5` neighborhood (`delta = 2`, clamped at borders) and filter weights (`1.0f / 25.0f`) directly from global memory.

#### Stage 2: Keypoint Detection (`FAST-9 + NMS + Top-K + Orientation`) — [DONE]
- **Source:** [`src/v1/fast_9.cu`](../src/v1/fast_9.cu) (`fastCornerKernel`, `nmsKernel`, `thrust::sort`, `orientationKernel`, `v1::keypointDetection`)
- **Grid / Block Configuration:**
  - `fastCornerKernel`: 2D Block `(16, 16)`, Grid `((width + 15) / 16, (height + 15) / 16)` — 1 thread per pixel `(x, y)` checks the 16 circular FAST-9 offsets and writes corner response to `d_score_map` (or `0.0f` if not a corner / border `< 3`).
  - `nmsKernel`: 2D Block `(16, 16)` — 1 thread per pixel checks the `3x3` (`nms_window = 3`) neighborhood on `d_score_map` and compacts strict local maxima into `d_candidates` via `atomicAdd`.
  - **Top-K Selection:** `thrust::sort` sorts candidates on GPU descending by `response` (breaking equal-score ties deterministically by `(x, y)`), then keeps `min(num_candidates, max_keypoints)` (`2000`).
  - `orientationKernel`: 1D Block `(256)`, Grid `((num_kept + 255) / 256)` — 1 thread per kept keypoint scans its `31x31` patch (`patch_size = 31`) to compute intensity centroid moments `m10, m01` and `angle = atan2(m01, m10)`.

#### Stage 3: Feature Description (`256-bit Rotated BRIEF`) — [DONE]
- **Source:** [`src/v1/brief.cu`](../src/v1/brief.cu) (`generateBriefPattern`, `getDescriptorKernel`, `v1::keypointDescriptor`)
- **Grid / Block Configuration:**
  - 1D Thread Block: `(256)`
  - 1D Grid: `((num_kp + 255) / 256)` — 1 thread per kept keypoint (`<= 2000`).
- **Implementation Notes (Global Memory Baseline):**
  - `generateBriefPattern` creates the 256 sampling pairs once with `random_seed = 42` and uploads `d_patterns` (4 KB) to GPU global memory.
  - Each thread loads its keypoint `(kx, ky, angle)`, rotates all 256 `(dx1, dy1, dx2, dy2)` pairs by `(cos(angle), sin(angle))`, clamps coordinates to `[0..height-1, 0..width-1]`, samples `d_blur_left` / `d_blur_right` directly from global memory without any D2H grayscale image copy, and packs the 256 comparison bits into `uint32_t data[8]`.

#### Stage 4: Feature Matching (`Brute-Force Hamming + Lowe's Ratio Test`) — [DONE]
- **Source:** [`src/v1/matching.cu`](../src/v1/matching.cu) (`matchKernel`, `v1::keypointMatching`)
- **Grid / Block Configuration:**
  - 1D Thread Block: `(256)`
  - 1D Grid: `((num_left + 255) / 256)` — 1 thread per left keypoint descriptor (`<= 2000`).
- **Implementation Notes (Global Memory Baseline):**
  - Each thread compares its 256-bit left descriptor against all `num_right` descriptors in global memory using `__popc(desc_left[i].data[k] ^ desc_right[j].data[k])`, tracks `d1` and `d2`, applies Lowe's ratio test (`d1 < ratio_thresh * d2`), and compacts matches via `atomicAdd`.
  - `thrust::sort` orders output matches deterministically by `idx_a` so Stage 5 RANSAC draws remain reproducible across runs.

#### Stage 5: Homography Estimation (`RANSAC + 4-Point DLT`) — [Pending]
#### Stage 6: Warping & Blending (`Inverse Warping + Bilinear + Linear Feathering`) — [Pending]

---

### 5.2 Correctness Verification (V1 Stage 1–4 GPU vs V0 Sequential)

| Dataset Pair | Metric | V0 (CPU) | V1 (Stage 1–4 GPU) | Match vs V1 Stage 3? |
| :--- | :--- | :---: | :---: | :---: |
| `site3_indoor/720p` | Keypoints (L / R) | 85 / 102 | 85 / 103 | Exact |
| `site3_indoor/720p` | Matches / Inliers | 60 / 57 (95.00%) | 58 / 55 (94.83%) | Exact |
| `site3_indoor/720p` | Avg Corner Error vs OpenCV | 1.403 px | 4.455 px | Exact |
| `site1_outdoor/720p` | Keypoints (L / R) | 1827 / 1383 | 1825 / 1385 | Exact |
| `site1_outdoor/720p` | Matches / Inliers | 316 / 282 (89.24%) | 308 / 277 (89.94%) | Exact (14.484 px) |
| `site1_outdoor/1080p` | Matches / Inliers | 278 / 230 (82.73%) | 277 / 220 (79.42%) | Exact (11.533 px) |
| `site1_outdoor/4k` | Matches / Inliers | 152 / 74 (48.68%) | 152 / 68 (44.74%) | Exact (53.530 px) |

Moving Stage 4 (`matchKernel`) onto GPU produced **100% identical** matches, inliers, homography matrices, and corner transfer deviations compared to CPU `keypointMatching`.

---

### 5.3 Performance & Speedup (Stages 1–4 Checkpoint on `site1_outdoor`)

| Resolution | V0 Stage 4 Avg (ms) | V1 Stage 4 GPU Avg (ms) | Stage 4 Speedup | Transfer Avg (ms) | V0 Total (ms) | V1 Partial Total (ms) | Partial Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **720p** (`1280x720`) | 40.458 | **0.297** | **136.22x** | 1.301 | 269.855 | 76.701 | **3.52x** |
| **1080p** (`1920x1080`) | 69.998 | **0.958** | **73.07x** | 1.771 | 597.073 | 129.891 | **4.60x** |
| **4K** (`3840x2160`) | 68.818 | **0.502** | **137.09x** | 7.304 | 2023.472 | 525.731 | **3.85x** |

*Note: Remaining CPU Stages 5 & 6 (`Warping` alone takes `501.09 ms`, `95.3%` at 4K) now dominate execution time.*

### 5.4 Nsight Systems (`nsys`) Observation (Stages 1–3 @ 4K)
Running `nsys profile --trace=cuda --stats=true ./stitch ... --version 1 --runs 5` on `4K` shows:
- `v1::boxBlurKernel`: **49.2%** (`2.763 ms` avg per call)
- `v1::fastCornerKernel`: **25.8%** (`1.450 ms` avg per call)
- `v1::nmsKernel`: **8.3%** (`0.464 ms` avg per call)
- `v1::rgbToGrayKernel`: **8.2%** (`0.459 ms` avg per call)
- `v1::getDescriptorKernel`: **5.1%** (`0.287 ms` avg per call)
- `v1::orientationKernel`: **2.6%** (`0.146 ms` avg per call)
- `thrust::sort` (CUB merge sort kernels): **0.8%** combined

Remaining CPU execution is dominated by Stage 6 Warping (`519.5 ms`, `83.5%`) and Stage 4 Matching (`80.2 ms`, `12.9%`), which are the next stages to port to GPU.
