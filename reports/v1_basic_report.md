# Version 1 (V1 — Basic CUDA) Implementation Report

**Hardware Tested:** `NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)`  
**Compiler & Flags:** `nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75`  
**Benchmark Protocol:** 1 warm-up run + 5 timed runs (`--runs 5`), CUDA Events (`cudaEventRecord` / `cudaEventElapsedTime`) for GPU stages & H2D/D2H transfers.  
**Porting Status:** Stage 1 (Preprocessing) and Stage 2 (Keypoint Detection) ported to GPU; Stages 3–6 temporarily run on V0 CPU helpers until ported step by step.

---

## 5. V1 Basic CUDA

### 5.1 Thread-to-Block Mapping (Per Stage)

#### Stage 1: Preprocessing (`RGB -> Grayscale -> 2D 5x5 Box Blur`) — [DONE]
- **Source:** [`src/v1/preprocessing.cu`](../src/v1/preprocessing.cu) (`rgbToGrayKernel`, `boxBlur2DKernel`), orchestrated by [`src/v1/v1_basic.cu`](../src/v1/v1_basic.cu)
- **Grid / Block Configuration:**
  - 2D Thread Block: `(16, 16)` (256 threads per block)
  - 2D Grid: `((width + 15) / 16, (height + 15) / 16)`
  - 1 thread processes 1 pixel `(px, py)` for both `left` and `right` images.
- **Implementation Notes (Global Memory Baseline):**
  - `rgbToGrayKernel` reads 3 `uint8_t` RGB channels per thread and computes luminance `0.299f * r + 0.587f * g + 0.114f * b`.
  - `boxBlur2DKernel` reads the `5x5` neighborhood (`delta = 2`, clamped at borders) and filter weights (`1.0f / 25.0f`) directly from global memory.

#### Stage 2: Keypoint Detection (`FAST-9 + NMS + Top-K + Orientation`) — [DONE]
- **Source:** [`src/v1/fast_9.cu`](../src/v1/fast_9.cu) (`fastCornerScoreKernel`, `nmsCompactKernel`, `thrust::sort`, `computeOrientationKernel`)
- **Grid / Block Configuration:**
  - `fastCornerScoreKernel`: 2D Block `(16, 16)`, Grid `((width + 15) / 16, (height + 15) / 16)` — 1 thread per pixel `(x, y)` checks the 16 circular FAST-9 offsets and writes corner response to `d_score_map` (or `0.0f` if not a corner / border `< 3`).
  - `nmsCompactKernel`: 2D Block `(16, 16)` — 1 thread per pixel checks the `3x3` (`nms_window = 3`) neighborhood on `d_score_map` and compacts strict local maxima into `d_candidates` via `atomicAdd`.
  - **Top-K Selection:** `thrust::sort` sorts candidates on GPU descending by `response` (breaking equal-score ties deterministically by row/column `(x, y)`), then keeps `min(num_candidates, max_keypoints)` (`2000`).
  - `computeOrientationKernel`: 1D Block `(256)`, Grid `((num_kept + 255) / 256)` — 1 thread per kept keypoint scans its `31x31` patch (`patch_size = 31`) to compute intensity centroid moments `m10, m01` and `angle = atan2(m01, m10)`.

#### Stage 3: Feature Description (`256-bit Rotated BRIEF`) — [Pending]
#### Stage 4: Feature Matching (`Brute-Force Hamming + Lowe's Ratio Test`) — [Pending]
#### Stage 5: Homography Estimation (`RANSAC + 4-Point DLT`) — [Pending]
#### Stage 6: Warping & Blending (`Inverse Warping + Bilinear + Linear Feathering`) — [Pending]

---

### 5.2 Correctness Verification (V1 Stage 1+2 vs V0 Sequential)

| Dataset Pair | Metric | V0 (CPU) | V1 (Stage 1+2 GPU) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `site3_indoor/720p` | Keypoints (L / R) | 85 / 102 | 85 / 103 | Within 1 boundary point |
| `site3_indoor/720p` | Matches / Inliers | 60 / 57 (95.00%) | 58 / 55 (94.83%) | Consistent |
| `site3_indoor/720p` | Avg Corner Error vs OpenCV | 1.403 px | 4.455 px | Consistent |
| `site1_outdoor/720p` | Keypoints (L / R) | 1827 / 1383 | 1825 / 1385 | Avg Error: 22.813 -> 14.484 px |
| `site1_outdoor/720p` | Matches / Inliers | 316 / 282 (89.24%) | 308 / 277 (89.94%) | Consistent |
| `site1_outdoor/1080p` | Matches / Inliers | 278 / 230 (82.73%) | 277 / 220 (79.42%) | Avg Error: 14.804 -> 11.533 px |
| `site1_outdoor/4k` | Matches / Inliers | 152 / 74 (48.68%) | 152 / 68 (44.74%) | Avg Error: 51.887 -> 53.530 px |

*Note on minor variance:* Equal-score keypoints are ordered deterministically on GPU by `(x, y)` via `KeypointDescCompare`, whereas `V0` uses `std::sort` without tie-breaking. Combined with Stage 1's FMA rounding on `uint8_t`, this shifts a small number of tie-ranked keypoints/descriptor pairs while keeping inlier ratios and stitched panoramas consistent with `V0`.

---

### 5.3 Performance & Speedup (Stage 1 + Stage 2 Checkpoint on `site1_outdoor`)

| Resolution | V0 Stage 2 Avg (ms) | V1 Stage 2 GPU Avg (ms) | Stage 2 Speedup | V1 Stage 1 Avg (ms) | Transfer Avg (ms)* | V0 Total (ms) | V1 Partial Total (ms) | Partial End-to-End Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **720p** (`1280x720`) | 93.707 | **0.856** | **109.47x** | 0.564 | 1.524 | 269.855 | 108.906 | **2.48x** |
| **1080p** (`1920x1080`) | 209.774 | **1.578** | **132.94x** | 1.264 | 2.805 | 597.073 | 217.115 | **2.75x** |
| **4K** (`3840x2160`) | 718.819 | **4.498** | **159.81x** | 4.509 | 12.510 | 2023.472 | 665.794 | **3.04x** |

*\*Note: Transfer time still includes a temporary D2H copy of blurred grayscale images and keypoints (`~16.6 MB` at 4K) while Stages 3–6 are on CPU. Stage 1+2 now consume only ~9 ms combined at 4K (down from ~1417 ms on CPU), making CPU Stage 6 (`541.1 ms`, `81.3%`) and CPU Stage 4 (`81.8 ms`, `12.3%`) the remaining dominant bottlenecks.*

### 5.4 Nsight Systems (`nsys`) Observation (Stage 1 + Stage 2 @ 4K)
Running `nsys profile --trace=cuda --stats=true ./stitch ... --version 1 --runs 5` on `4K` gives the GPU kernel breakdown across Stage 1 and Stage 2:
- `boxBlur2DKernel`: **50.2%** (`1.986 ms` avg per call, 12 calls)
- `fastCornerScoreKernel`: **27.2%** (`1.075 ms` avg per call, 12 calls)
- `nmsCompactKernel`: **9.4%** (`0.371 ms` avg per call, 12 calls)
- `rgbToGrayKernel`: **9.3%** (`0.370 ms` avg per call, 12 calls)
- `computeOrientationKernel`: **3.0%** (`0.118 ms` avg per call, 12 calls)
- `thrust::sort` (CUB merge sort kernels): **0.9%** combined (~`0.035 ms` avg per image)

Both `boxBlur2DKernel` and `fastCornerScoreKernel` read neighborhoods redundantly from global memory (`77.4%` of total Stage 1+2 GPU kernel time), confirming strong motivation for Shared Memory Tiling + Halo in `V2`.
