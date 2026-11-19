# Version 1 (V1 — Basic CUDA) Implementation Report

**Hardware Tested:** `NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)`  
**Compiler & Flags:** `nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75`  
**Benchmark Protocol:** 1 warm-up run + 5 timed runs (`--runs 5`), CUDA Events (`cudaEventRecord` / `cudaEventElapsedTime`) for all GPU stages and H2D/D2H transfers.  
**Porting Status:** **COMPLETE (100% pure handwritten CUDA across all 6 stages)** — zero CPU fallbacks, zero Thrust/CUB library sorting.

---

## 5. V1 Basic CUDA

### 5.1 Thread-to-Block Mapping (Per Stage)

#### Stage 1: Preprocessing (`RGB -> Grayscale -> 2D 5x5 Box Blur`) — [DONE]
- **Source:** [`src/v1/preprocessing.cu`](../src/v1/preprocessing.cu) (`rgbToGrayKernel`, `boxBlurKernel`, `v1::preprocessing`), orchestrated by [`src/v1/v1_basic.cu`](../src/v1/v1_basic.cu)
- **Grid / Block Configuration:**
  - 2D Thread Block: `(16, 16)` (256 threads per block)
  - 2D Grid: `((width + 15) / 16, (height + 15) / 16)` — 1 thread per pixel `(px, py)` for both `left` and `right`.
- **Implementation Notes (Global Memory Baseline):**
  - `rgbToGrayKernel` computes `0.299f * r + 0.587f * g + 0.114f * b`.
  - `boxBlurKernel` reads the `5x5` neighborhood (`delta = 2`, clamped at borders) and `d_blur_kernel` weights directly from global memory.

#### Stage 2: Keypoint Detection (`FAST-9 + NMS + Top-K + Orientation`) — [DONE]
- **Source:** [`src/v1/fast_9.cu`](../src/v1/fast_9.cu) (`fastCornerKernel`, `nmsKernel`, `padCandidatesKernel`, `bitonicSortStepKernel`, `orientationKernel`, `v1::keypointDetection`)
- **Grid / Block Configuration:**
  - `fastCornerKernel`: 2D Block `(16, 16)` — 1 thread per pixel checks the 16 circular FAST-9 offsets (`fast_threshold = 20`) and writes corner score to `d_score_map` (or `0.0f` if non-corner / border `< 3`).
  - `nmsKernel`: 2D Block `(16, 16)` — 1 thread per pixel checks its `3x3` window (`nms_window = 3`) and compacts strict local maxima into `d_candidates` via `atomicAdd`.
  - **Top-K Selection (Self-Written GPU Bitonic Sort):** `padCandidatesKernel` pads candidates to the next power of 2 with sentinel score `-1.0f`, and `bitonicSortStepKernel` (1D Block `256`) sorts candidates descending by `response` (breaking ties deterministically by `(x, y)`), keeping at most `max_keypoints = 2000`.
  - `orientationKernel`: 1D Block `(256)` — 1 thread per kept keypoint integrates its `31x31` patch (`m10`, `m01`) and sets `angle = atan2(m01, m10)`.

#### Stage 3: Feature Description (`256-bit Rotated BRIEF`) — [DONE]
- **Source:** [`src/v1/brief.cu`](../src/v1/brief.cu) (`generateBriefPattern`, `getDescriptorKernel`, `v1::keypointDescriptor`)
- **Grid / Block Configuration:**
  - 1D Thread Block: `(256)`, Grid `((num_kp + 255) / 256)` — 1 thread per kept keypoint (`<= 2000`).
- **Implementation Notes (Global Memory Baseline):**
  - Each thread loads `(kx, ky, angle)`, rotates all 256 `BriefPair` offsets from `d_patterns` (global memory), samples `d_blur` directly on GPU, and packs 256 comparison bits into `uint32_t data[8]`.

#### Stage 4: Feature Matching (`Brute-Force Hamming + Lowe's Ratio Test`) — [DONE]
- **Source:** [`src/v1/matching.cu`](../src/v1/matching.cu) (`matchKernel`, `compactMatchesKernel`, `v1::keypointMatching`)
- **Grid / Block Configuration:**
  - `matchKernel`: 1D Thread Block `(256)`, Grid `((num_left + 255) / 256)` — 1 thread per left descriptor compares against all right descriptors in global memory using `__popc`, applies Lowe's ratio test (`d1 < 0.75 * d2`), and writes to fixed slot `d_match_slots[i]` (no atomic contention).
  - `compactMatchesKernel`: 1 thread scans the `<= 2000` slots sequentially into `d_matches` preserving deterministic `idx_a` order for RANSAC.

#### Stage 5: Homography Estimation (`RANSAC + 4-Point DLT`) — [DONE]
- **Source:** [`src/v1/homography.cu`](../src/v1/homography.cu) (`ransacKernel`, `selectBestKernel`, `v1::estimateHomography`)
- **Grid / Block Configuration:**
  - `ransacKernel`: 1D Block `(256)`, Grid `8` blocks (`2000` threads) — 1 thread per RANSAC iteration solves the 8x9 Gaussian elimination system in `double` and counts inliers across `d_matches`.
  - `selectBestKernel`: 1 Block `(256)` — shared-memory reduction finds the hypothesis with maximum inliers (tie-breaking on smaller iteration index).

#### Stage 6: Warping & Blending (`Inverse Warping + Bilinear + Linear Feathering`) — [DONE]
- **Source:** [`src/v1/warp_blend.cu`](../src/v1/warp_blend.cu) (`computeOutputBounds`, `warpBlendKernel`, `v1::warpAndBlend`)
- **Grid / Block Configuration:**
  - Host computes projected 4-corner bounding box `(out_w, out_h, offset_x, offset_y)` and `invertHomography(out_H, H_inv)` so `d_panorama` can be allocated.
  - `warpBlendKernel`: 2D Block `(16, 16)`, Grid `((out_w + 15) / 16, (out_h + 15) / 16)` — 1 thread per output pixel `(out_y, out_x)` applies `H_inv`, samples RGB from `d_rgb_right` in global memory via `bilinear`, and blends overlap with linear horizontal feathering (`alpha`).

---

### 5.2 Correctness Verification Across All Registered Sites (V1 vs V0 & OpenCV)

| Site (`720p` unless noted) | Version | Keypoints (L / R) | Matches / Inliers | Inlier Ratio | Avg Corner Error vs OpenCV |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Site 1: Outdoor (`720p`)** | V0 (CPU) | 1827 / 1383 | 316 / 282 | 89.24% | 22.813 px |
| **Site 1: Outdoor (`720p`)** | **V1 (GPU)** | 1825 / 1385 | 308 / 277 | 89.94% | **14.484 px** |
| **Site 1: Outdoor (`1080p`)** | V0 (CPU) | 2000 / 2000 | 278 / 230 | 82.73% | 14.804 px |
| **Site 1: Outdoor (`1080p`)** | **V1 (GPU)** | 2000 / 2000 | 277 / 220 | 79.42% | **11.533 px** |
| **Site 1: Outdoor (`4K`)** | V0 (CPU) | 2000 / 2000 | 152 / 74 | 48.68% | 51.887 px |
| **Site 1: Outdoor (`4K`)** | **V1 (GPU)** | 2000 / 2000 | 152 / 68 | 44.74% | 53.530 px |
| **Site 2: Building (`720p`)** | V0 (CPU) | 1312 / 1023 | 263 / 209 | 79.47% | 34.082 px |
| **Site 2: Building (`720p`)** | **V1 (GPU)** | 1314 / 1026 | 266 / 213 | 80.08% | **5.319 px** |
| **Site 3: Indoor (`720p`)** | V0 (CPU) | 85 / 102 | 60 / 57 | 95.00% | 1.403 px |
| **Site 3: Indoor (`720p`)** | **V1 (GPU)** | 85 / 103 | 58 / 55 | 94.83% | 4.455 px |
| **Challenging (`720p`)** | V0 (CPU) | 718 / 1004 | 91 / 43 | 47.25% | 32.501 px |
| **Challenging (`720p`)** | **V1 (GPU)** | 719 / 1002 | 92 / 45 | 48.91% | **14.537 px** |

All 6 GPU stages produce panoramas consistent with `V0` across every site and resolution.

---

### 5.3 Per-Stage Timing & Speedup (`site1_outdoor`, `GTX 1650 Ti`, `--runs 5`)

#### Per-Stage Breakdown (Avg ms)

| Pipeline Stage | 720p V0 (ms) | 720p V1 (ms) | 720p Speedup | 1080p V0 (ms) | 1080p V1 (ms) | 1080p Speedup | 4K V0 (ms) | 4K V1 (ms) | 4K Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Preprocessing** | 68.972 | 0.677 | 101.88x | 168.560 | 1.384 | 121.79x | 698.258 | 4.574 | **152.66x** |
| **Stage 2: Keypoint Detection** | 93.707 | 1.681 | 55.74x | 209.774 | 1.827 | 114.82x | 718.819 | 4.618 | **155.66x** |
| **Stage 3: BRIEF Description** | 10.149 | 0.283 | 35.86x | 14.914 | 0.368 | 40.53x | 13.990 | 0.580 | 24.12x |
| **Stage 4: Feature Matching** | 40.458 | 0.477 | 84.82x | 69.998 | 0.628 | 111.46x | 68.818 | 0.476 | **144.58x** |
| **Stage 5: Homography (RANSAC)** | 4.081 | 1.281 | 3.19x | 3.730 | 1.109 | 3.36x | 2.147 | 0.555 | 3.87x |
| **Stage 6: Warping & Blending** | 52.489 | 4.694 | 11.18x | 130.095 | 12.584 | 10.34x | 521.441 | 37.098 | **14.06x** |
| **Total Kernel Time (Stages 1–6)** | 269.855 | **9.093** | **29.68x** | 597.073 | **17.900** | **33.36x** | 2023.472 | **47.901** | **42.24x** |
| **Host–Device Transfer** | — | 2.955 | *(24.5%)* | — | 5.201 | *(22.5%)* | — | 22.538 | *(32.0%)* |
| **End-to-End Total** | **269.855** | **12.049** | **22.40x** | **597.073** | **23.100** | **25.85x** | **2023.472** | **70.438** | **28.73x** |

#### Cross-Site `720p` End-to-End Speedup Summary
- **Site 1 Outdoor (`720p`):** `269.855 ms -> 12.049 ms` (**22.40x**)
- **Site 2 Building (`720p`):** `269.327 ms -> 9.570 ms` (**28.14x**)
- **Site 3 Indoor (`720p`):** `187.299 ms -> 9.672 ms` (**19.37x**)
- **Challenging (`720p`):** `244.085 ms -> 8.101 ms` (**30.13x**)

---

### 5.4 Nsight Systems (`nsys`) Profiling & Bottleneck Identification for V2 (Full V1 @ 4K)

Running `nsys profile --trace=cuda --stats=true ./stitch ... --version 1 --runs 5` on `4K` reveals where V1 spends its GPU time:

| Kernel / Operation (`nsys` @ 4K, 6 runs) | Share of Kernel / Mem Time | Avg Time per Call | Target Stage |
| :--- | :---: | :---: | :--- |
| `v1::warpBlendKernel` | **78.9%** of kernel time | 39.468 ms | Stage 6 (Warping & Blending) |
| `v1::boxBlurKernel` | **8.2%** of kernel time | 2.043 ms | Stage 1 (Preprocessing) |
| `v1::fastCornerKernel` | **4.7%** of kernel time | 1.174 ms | Stage 2 (FAST-9) |
| `v1::nmsKernel` | **2.2%** of kernel time | 0.561 ms | Stage 2 (NMS) |
| `v1::rgbToGrayKernel` | **1.6%** of kernel time | 0.394 ms | Stage 1 (Preprocessing) |
| `v1::getDescriptorKernel` + `ransacKernel` + `bitonicSort` + `match` + `orientation` + `compact` + `selectBest` + `pad` | **4.4%** combined | — | Stages 2–5 |
| `[CUDA memcpy DtoH]` + `[CUDA memcpy HtoD]` (`408.7 MB` D2H, `298.8 MB` H2D across 6 runs) | **32.0%** of end-to-end | ~21.1 ms/run | Host–Device Transfer |

#### Key Takeaways Motivating Universal GPU Optimizations (`V2+`)
1. **Primary GPU Kernel Bottleneck — Stage 6 `warpBlendKernel` (`78.9%` of kernel time, `52.7%` of total time at 4K):**
   Stages 1–5 together take only **`10.80 ms`** at 4K, while `warpBlendKernel` alone takes **`37.098 ms`**. Packed 3-byte RGB storage forces every `bilinear` call to emit **12 uncoalesced 1-byte global reads** (4 corners × 3 channels) and **3 uncoalesced 1-byte global writes** per output pixel.
   $\Rightarrow$ **Universal `V2` target:** Align image storage to 4-byte `uchar4` (`[R, G, B, 0]`) for coalesced 32-bit reads/writes + move `H_inv` into `__constant__` memory while preserving exact `double` precision across all GPU architectures.
2. **Transfer Overhead (`32.0%` of end-to-end time at 4K):**
   Transferring 4K RGB inputs and output canvas over pageable memory costs `22.538 ms`.
   $\Rightarrow$ **Universal `V3` target:** **Pinned Memory (`cudaMallocHost`) + 2 CUDA Streams** running Left and Right Stages 1–3 concurrently.
3. **Remaining Feature-Extraction Hotspots (`boxBlurKernel` 8.2% + `fastCornerKernel` 4.7%):**
   $\Rightarrow$ **Universal `V4` target:** **Shared Memory Tiling with Halos + Separable 1D Convolution + Kernel Fusion**.
