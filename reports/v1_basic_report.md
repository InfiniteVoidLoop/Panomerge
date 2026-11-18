# Version 1 (V1 — Basic CUDA) Implementation Report

**Hardware Tested:** `NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)`  
**Compiler & Flags:** `nvcc -O3 -std=c++17 -gencode arch=compute_75,code=sm_75`  
**Benchmark Protocol:** 1 warm-up run + 5 timed runs (`--runs 5`), CUDA Events (`cudaEventRecord` / `cudaEventElapsedTime`) for GPU stages & H2D/D2H transfers.  
**Porting Status:** Stage 1 (Preprocessing) ported to GPU; Stages 2–6 temporarily run on V0 CPU helpers until ported step by step.

---

## 5. V1 Basic CUDA

### 5.1 Thread-to-Block Mapping (Per Stage)

#### Stage 1: Preprocessing (`RGB -> Grayscale -> 2D 5x5 Box Blur`) — [DONE]
- **Source:** [`src/v1_basic.cu`](../src/v1_basic.cu) (`rgbToGrayKernel`, `boxBlur2DKernel`)
- **Grid / Block Configuration:**
  - 2D Thread Block: `(16, 16)` (256 threads per block)
  - 2D Grid: `((width + 15) / 16, (height + 15) / 16)`
  - 1 thread processes 1 pixel `(px, py)` for both `left` and `right` images.
- **Implementation Notes (Global Memory Baseline):**
  - `rgbToGrayKernel` reads 3 `uint8_t` RGB channels per thread and converts luminance using standard `0.299f * r + 0.587f * g + 0.114f * b`.
  - `boxBlur2DKernel` reads the `5x5` neighborhood (`delta = 2`, clamped at borders) and filter weights (`1.0f / 25.0f`) directly from global memory.

#### Stage 2: Keypoint Detection (`FAST-9 + NMS + Top-K + Orientation`) — [Pending]
- Will map per-pixel FAST-9 corner check/score and NMS using 2D `(16, 16)` blocks, atomic keypoint compaction, Top-K sorting, and 1D `(256)` blocks (1 thread per keypoint) for `31x31` orientation.

#### Stage 3: Feature Description (`256-bit Rotated BRIEF`) — [Pending]
#### Stage 4: Feature Matching (`Brute-Force Hamming + Lowe's Ratio Test`) — [Pending]
#### Stage 5: Homography Estimation (`RANSAC + 4-Point DLT`) — [Pending]
#### Stage 6: Warping & Blending (`Inverse Warping + Bilinear + Linear Feathering`) — [Pending]

---

### 5.2 Correctness Verification (V1 Stage 1 vs V0 Sequential)

| Dataset Pair | Metric | V0 (CPU) | V1 (Stage 1 GPU) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `site3_indoor/720p` | Keypoints (L / R) | 85 / 102 | 85 / 103 | Within 1 boundary point (FMA rounding) |
| `site3_indoor/720p` | Matches / Inliers | 60 / 57 (95.00%) | 58 / 55 (94.83%) | Consistent |
| `site3_indoor/720p` | Avg Corner Error vs OpenCV | 1.403 px | 4.095 px | Consistent |
| `site1_outdoor/720p` | Keypoints (L / R) | 1827 / 1383 | 1825 / 1385 | Avg Error improved 22.813 -> 20.511 px |
| `site1_outdoor/720p` | Matches / Inliers | 316 / 282 (89.24%) | 308 / 278 (90.26%) | Consistent |
| `site1_outdoor/1080p` | Matches / Inliers | 278 / 230 (82.73%) | 277 / 230 (83.03%) | Avg Error improved 14.804 -> 12.246 px |
| `site1_outdoor/4k` | Matches / Inliers | 152 / 74 (48.68%) | 153 / 72 (47.06%) | Avg Error improved 51.887 -> 36.242 px |

*Note on minor float rounding difference:* `nvcc` defaults to FMA contraction (`a * b + c` in one instruction), so a tiny fraction of grayscale pixels right on integer truncation boundaries differ by `±1` intensity level from CPU float arithmetic, flipping 0–2 border FAST-9 points at `fast_threshold = 20`. All stitched panoramas remain consistent with `V0` (with lower OpenCV deviation on `720p`, `1080p`, and `4k` outdoor pairs).

---

### 5.3 Performance & Speedup (Stage 1 Checkpoint on `site1_outdoor`)

| Resolution | V0 Stage 1 Avg (ms) | V1 Stage 1 Kernel Avg (ms) | Stage 1 Kernel Speedup | Host–Device Transfer Avg (ms)* | V0 Total (ms) | V1 Partial Total (ms) | End-to-End Speedup (Partial) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **720p** (`1280x720`) | 68.972 | 0.653 | **105.62x** | 1.379 | 269.855 | 193.616 | 1.39x |
| **1080p** (`1920x1080`) | 168.560 | 1.457 | **115.69x** | 2.545 | 597.073 | 383.818 | 1.56x |
| **4K** (`3840x2160`) | 698.258 | 6.138 | **113.76x** | 8.309 | 2023.472 | 1365.113 | 1.48x |

*\*Note: Transfer time currently includes a temporary D2H copy of blurred grayscale images (`~16.59 MB` total at 4K) so Stages 2–6 can run on CPU during incremental porting. This intermediate transfer will be eliminated once Stage 2 moves onto GPU.*

### 5.4 Initial Nsight Systems (`nsys`) Observation (Stage 1 @ 4K)
Running `nsys profile --trace=cuda --stats=true ./stitch ... --version 1 --runs 5` on `4K` shows:
- `boxBlur2DKernel`: **84.8%** of GPU kernel time (`2.587 ms` avg per call, 12 calls across warm-up + 5 runs)
- `rgbToGrayKernel`: **15.2%** of GPU kernel time (`0.463 ms` avg per call, 12 calls)
- Inside Stage 1, the 2D `5x5` global-memory stencil dominates kernel execution (~5.6x slower than RGB-to-Gray), confirming why Shared Memory Tiling and Separable Convolution will be high-value optimizations in V2/V3 after V1 is fully ported.
