# GPU Optimization Report — Version 3 (V3: Kernel Fusion, Shared Memory Tiling, Constant Cache & Thread Coarsening)

## 1. Bottleneck Identified from V2

After eliminating pageable host staging overhead in [Version 2 (`v2_optimized.cu`)](file:///home/phuc/codespace/parallel_programming/midterm/src/v2/v2_optimized.cu), host-device transfers dropped by `1.47x–3.04x`, lowering `4K` (`site1_outdoor/4k`) pipeline time from `82.624 ms` to `57.779 ms`. However, `V2` still reuses all `v1::*` compute kernels unchanged. Profiling `V2` across the pipeline benchmark and `nsys` (`v2_final_4k`, 6 iterations = 1 warm-up + 5 measured runs) reveals three primary compute and memory-hierarchy bottlenecks:

1. **Stage 6 (`Warping & Blending`) — `36.426 ms` Avg @ `4K` (`63.04%` of V2 runtime; `80.2%` of GPU kernel time in `nsys`):**
   - `v1::warpBlendKernel` averaged `46.171 ms` per launch in `nsys` (`277.028 ms` total across 6 calls, min `40.829 ms`), performing per-pixel perspective divisions (`nx / w`, `ny / w`, blending `alpha`) and writing only 1 pixel per thread without constant caching or coarsening.
2. **Stage 1 (`Preprocessing`) — `4.697 ms` Avg @ `4K` (`8.13%` of V2 runtime):**
   - Runs two separate kernels (`v1::rgbToGrayKernel` = `4.880 ms` total / `0.407 ms` per call + `v1::boxBlurKernel` = `31.999 ms` total / `2.667 ms` per call = `36.879 ms` across 12 `nsys` launches), reading/writing intermediate global buffers `d_gray_tmp_left` / `d_gray_tmp_right` and repeating overlapping box-blur reads directly from global memory.
3. **Stage 2 (`Keypoint Detection`) — `3.781 ms` Avg @ `4K` (`6.54%` of V2 runtime):**
   - `v1::fastCornerKernel` (`14.601 ms` across 12 `nsys` launches, `1.217 ms` per call) reads the center pixel plus 16 Bresenham circle pixels directly from global DRAM for every pixel without shared-memory halo reuse or lossless 4-cardinal early rejection.

---

## 2. Optimization Ideas

Building directly on `V2`'s pinned host memory (`cudaMallocHost` images and transfer buffers) — while intentionally keeping **CUDA Streams** deferred to the final version — `V3` optimizes Stages 1, 2, and 6 across three orthogonal GPU hardware dimensions:

### 2.1 Stage 1: Kernel Fusion + Shared-Memory Halo Tiling + Constant Filter (`src/v3/preprocessing.cu`)
- Fuse RGB-to-Grayscale (`0.299f * r + 0.587f * g + 0.114f * b` stored as `uint8_t` to preserve `V1` quantization) directly into [`fusedPreprocessKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu#L24-L77) during cooperative loading of a `22 x 22` shared-memory grayscale tile (`__shared__ uint8_t s_gray[22][22]`, supporting `(16, 16)` blocks with halo radius up to `3`).
- Move the box-blur filter weights into read-only constant memory (`__constant__ float c_blur_kernel[49]`) via [`uploadBlurKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu#L79-L82).
- **Impact:** Removes the separate `rgbToGrayKernel` launch, eliminates `d_gray_tmp_left`, `d_gray_tmp_right`, and `d_blur_kernel` device allocations, and serves all convolution stencil reads from on-chip shared/constant memory.

### 2.2 Stage 2: Shared-Memory Halo Tiling + Cardinal Rejection (`src/v3/fast_9.cu`) + Sparse NMS Insight
- **`v3::fastCornerKernel`:** Cooperatively loads a `22 x 22` `__shared__ uint8_t s_gray[22][22]` halo tile per `(16, 16)` block and adds a lossless FAST-9 pre-check on the 4 cardinal ring points `{0, 4, 8, 12}` (`hi_cnt < 2 && lo_cnt < 2` exits early after writing `0.0f`), plus branch replacement for `% 16` (`(k < 16) ? k : (k - 16)`).
- **`v3::nmsKernel` (`nsys`-Guided Reversal of Shared Tiling):** An initial prototype cached `score_map` in a shared float tile (`s_scores`) before testing neighbors. `nsys` @ `4K` revealed that `nmsKernel` regressed roughly **2x (`~0.380 ms -> 0.756 ms` per call)** because **>98% of image pixels have `score_map <= 0.0f`**. Forcing non-corner threads to populate a shared tile and wait at `__syncthreads()` destroyed the benefit of early exit. Restoring direct global reads with immediate `if (center_score <= 0.0f) return;` (`commit 9f29a63`) recovered full speed (`0.399 ms/call`).
- **`v3::orientationKernel`:** Retains global patch sampling (scattered sparse keypoints have low spatial overlap) while annotating `__restrict__` for read-only cache utilization.

### 2.3 Stage 6: Constant `c_H_inv` + Reciprocal Reduction + 4x Thread Coarsening (`src/v3/warp_blend.cu`)
- Stores `H_inv.data` in `__constant__ double c_H_inv[9]` before launching [`warpBlendKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L60-L131).
- Preserves full FP64 (`double`) arithmetic for homography parity while applying universal algebraic strength reduction:
  - Replace two FP64 divisions per pixel (`nx / w`, `ny / w`) with one reciprocal (`double inv_w = 1.0 / w`) plus two multiplies,
  - Precompute normalized bilinear weights `w00`, `w01`, `w10`, `w11` outside the 3-channel loop in [`bilinear`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L34-L58),
  - Compute `double inv_alpha = 1.0 - alpha`, and mark image pointers `__restrict__`.
- **4x Horizontal Thread Coarsening:** Each thread processes 4 consecutive horizontal output pixels (`base_y = (blockIdx.x * blockDim.x + threadIdx.x) * 4`). Row-invariant perspective numerators/denominators (`w_base`, `nx_base`, `ny_base`) and vertical `in_left` row bounds (`row_in_left`) are evaluated once per thread and stepped incrementally (`w_base + p * c_H_inv[7]`, `nx_base + p * c_H_inv[1]`, `ny_base + p * c_H_inv[4]`).

---

## 3. Implementation Details

- [`src/v3/preprocessing.cuh`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cuh) & [`src/v3/preprocessing.cu`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu): `__constant__ float c_blur_kernel[49]`, [`uploadBlurKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu#L79-L82), [`fusedPreprocessKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu#L24-L77), [`v3::preprocessing`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/preprocessing.cu#L84-L91) (`commit d3a6ab6`).
- [`src/v3/fast_9.cuh`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cuh) & [`src/v3/fast_9.cu`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cu): Shared-tile [`fastCornerKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cu#L26-L121), sparse early-exit [`nmsKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cu#L124-L161), `__restrict__` [`orientationKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cu#L163-L189), and [`v3::keypointDetection`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/fast_9.cu#L203-L237) (`commits 3cd2251`, `9f29a63`).
- [`src/v3/warp_blend.cuh`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cuh) & [`src/v3/warp_blend.cu`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu): `__constant__ double c_H_inv[9]`, [`clampByte`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L24-L32), [`bilinear`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L34-L58), 4x-coarsened [`warpBlendKernel`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L60-L131), [`v3::warpAndBlend`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/warp_blend.cu#L133-L150) (`commit d8e42d2`).
- [`src/v3/v3_optimized.cu`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/v3_optimized.cu), [`src/versions.h`](file:///home/phuc/codespace/parallel_programming/midterm/src/versions.h), [`src/main.cu`](file:///home/phuc/codespace/parallel_programming/midterm/src/main.cu), [`Makefile`](file:///home/phuc/codespace/parallel_programming/midterm/Makefile): Wired [`run_v3_optimized`](file:///home/phuc/codespace/parallel_programming/midterm/src/v3/v3_optimized.cu#L31-L246) (`--version 3`), preserving `V2` pinned host memory while reusing `v1::*` Stages 3, 4, and 5 (`commit ab4cb1a`).

---

## 4. Benchmark Results & `nsys` Telemetry

All measurements were collected after final commit `9f29a63` on **NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)** using `--runs 5` after 1 warm-up iteration.

### 4.1 Output Correctness & Geometric Parity

Across all 6 datasets, `V3` achieves **exact agreement** with `V1` and `V2` in keypoint counts, candidate matches, RANSAC inliers, estimated homography matrix `H`, output dimensions, and OpenCV 4-corner transfer error, with sub-1-LSB JPEG-decoded mean pixel differences relative to `V2`:

| Dataset | Panorama Size | Matches / Inliers (V1/V2/V3) | Avg 4-Corner Diff vs OpenCV | `V2 vs V3` Mean Abs Diff | `V2 vs V3` Max Abs Diff |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `site1_outdoor/720p` | `2214 x 1167` | `308 / 277` (89.94%) | `14.484 px` | `0.0054` | `4` |
| `site1_outdoor/1080p` | `3331 x 1746` | `277 / 220` (79.42%) | `11.533 px` | `0.0065` | `5` |
| `site1_outdoor/4k` | `6585 x 3448` | `152 / 68` (44.74%) | `53.530 px` | `0.0116` | `8` |
| `site2_building/720p` | `2405 x 1248` | `266 / 213` (80.08%) | `5.319 px` | `0.0041` | `4` |
| `site3_indoor/720p` | `1885 x 722` | `58 / 55` (94.83%) | `4.455 px` | `0.0304` | `4` |
| `challenging/720p` | `2348 x 1131` | `92 / 45` (48.91%) | `14.537 px` | `0.0263` | `7` |

### 4.2 Targeted Stage Improvements (`site1_outdoor`, Avg / Min ms)

| Resolution | Stage | V1 Avg (ms) | V2 Avg (Min) | V3 Avg (Min) | V2 -> V3 Speedup (Avg / Min) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **720p** | Stage 1: Preprocessing | 0.663 | 0.481 (0.478) | **0.292** (0.288) | **1.65x / 1.66x** |
| | Stage 2: Keypoint Detection | 1.023 | 0.873 (0.626) | **0.664** (0.590) | **1.31x / 1.06x** |
| | Stage 6: Warping & Blending | 5.680 | 5.441 (3.702) | **3.470** (2.674) | **1.57x / 1.38x** |
| **1080p** | Stage 1: Preprocessing | 1.417 | 1.069 (1.067) | **0.670** (0.633) | **1.60x / 1.69x** |
| | Stage 2: Keypoint Detection | 1.566 | 1.261 (1.034) | 1.545 (**0.949**) | 0.82x / **1.09x** |
| | Stage 6: Warping & Blending | 12.503 | 9.240 (7.841) | **7.171** (6.384) | **1.29x / 1.23x** |
| **4K** | Stage 1: Preprocessing | 5.008 | 4.697 (4.194) | **3.095** (2.483) | **1.52x / 1.69x** |
| | Stage 2: Keypoint Detection | 4.497 | 3.781 (3.281) | 3.801 (**2.837**) | 0.99x / **1.16x** |
| | Stage 6: Warping & Blending | 44.451 | 36.426 (33.633) | **32.683** (29.349) | **1.11x / 1.15x** |

### 4.3 `nsys` Kernel-Level Comparison @ `4K` (`site1_outdoor/4k`, 6 iterations = 1 warm-up + 5 runs)

| GPU Kernel / Metric | V2 (`nsys` Avg/Call / Total ms) | V3 (`nsys` Avg/Call / Total ms) | Kernel Speedup |
| :--- | :---: | :---: | :---: |
| Stage 1: `rgbToGrayKernel` + `boxBlurKernel` vs `fusedPreprocessKernel` (12 calls) | `3.073 ms` / `36.879 ms` | **`1.519 ms` / `18.223 ms`** | **2.02x** |
| Stage 2: `fastCornerKernel` (12 calls) | `1.217 ms` / `14.601 ms` | **`0.927 ms` / `11.126 ms`** | **1.31x** |
| Stage 2: `nmsKernel` (12 calls) | `0.393 ms` / `4.719 ms` | `0.399 ms` / `4.784 ms` | 0.99x |
| Stage 2: `orientationKernel` (12 calls) | `0.129 ms` / `1.550 ms` | `0.128 ms` / `1.538 ms` | 1.01x |
| Stage 6: `warpBlendKernel` (6 calls) | `46.171 ms` (min `40.829`) / `277.028 ms` | **`36.747 ms` (min `31.030`) / `220.481 ms`** | **1.26x** (min **1.32x**) |
| **Total GPU Kernel Execution (`cuda_gpu_kern_sum`)** | **`345.395 ms`** | **`266.577 ms`** | **1.30x** |
| Total `cudaMemcpy` + `cudaMemset` (`cuda_gpu_mem_time_sum`) | `75.154 ms` | **`70.359 ms`** | **1.07x** |

### 4.4 End-to-End Pipeline Comparison (V0 -> V1 -> V2 -> V3 vs OpenCV)

| Dataset | V0 Avg (ms) | V1 Avg (ms) | V2 Avg (Min) | V3 Avg (Min) | OpenCV (ms) | V3 vs V2 | V3 vs V1 | V3 vs V0 | OpenCV / V3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site1_outdoor/720p` | 275.494 | 13.414 | 9.711 (7.900) | **7.701** (6.198) | 162.245 | **1.26x** | **1.74x** | **35.77x** | **21.07x** |
| `site1_outdoor/1080p` | 569.531 | 25.381 | 16.374 (14.379) | **14.483** (12.530) | 192.653 | **1.13x** | **1.75x** | **39.32x** | **13.30x** |
| `site1_outdoor/4k` | 1915.202 | 82.624 | 57.779 (53.027) | **54.285** (47.812) | 306.338 | **1.06x** | **1.52x** | **35.28x** | **5.64x** |
| `site2_building/720p` | 260.619 | 13.778 | **9.203** (7.914) | 9.423 (8.175) | 168.104 | 0.98x | **1.46x** | **27.66x** | **17.84x** |
| `site3_indoor/720p` | 181.896 | 8.359 | 5.409 (4.487) | **5.246** (3.953) | 162.068 | **1.03x** | **1.59x** | **34.67x** | **30.89x** |
| `challenging/720p` | 233.740 | 10.802 | 8.058 (6.939) | **7.157** (6.180) | 150.831 | **1.13x** | **1.51x** | **32.66x** | **21.07x** |

---

## 5. Analysis & Next Bottleneck (Targeting Final Version: CUDA Streams)

- **Kernel-Level Wins vs End-to-End Compression:** `V3` delivers strong kernel improvements validated by `nsys` (`2.02x` on Stage 1 via fusion + shared tile, `1.31x` on `fastCornerKernel`, `1.26x–1.32x` on `warpBlendKernel`, and `1.30x` across all GPU kernels at `4K`), bringing total pipeline performance to **27.66x–39.32x** over sequential `V0` and **5.64x–30.89x** over OpenCV. Note that on mobile GTX 1650 Ti boost-clock/thermal variance caused minor average noise on smaller `720p` runs (`site2_building/720p`: Stage 2 min `0.999 ms` vs outlier-inflated avg `1.710 ms` immediately following the `4K` suite).
- **Remaining Pipeline Bottlenecks Moving to the Final Version:**
  1. **Zero Execution / Transfer Concurrency (Default Stream Serialization):** In `V3`, every H2D copy (`13.021 ms`, `23.99%` @ `4K`), left/right feature-extraction branch (Stages 1–3), D2H panorama transfer, and host RANSAC sampling runs strictly sequentially on the default stream (`stream 0`). PCIe copy engines sit idle during GPU compute, and streaming multiprocessors sit idle during DMA transfers (`70.359 ms` of `cudaMemcpy` in `v3_final_4k`).
  2. **Stage 6 FP64 Roofline (`32.683 ms` Avg, `60.21%` of V3 @ `4K` / `82.7%` of `nsys` kernel time):** Maintaining strict `double` projection/blending arithmetic leaves `warpBlendKernel` compute-bound in consumer `sm_75` FP64 execution units even after `c_H_inv`, reciprocal substitution, and 4x coarsening.
  3. **Per-Call Synchronous Allocation Overhead (`nsys` `cuda_api_sum`):** Outside `GpuTimer` stage regions, `cudaHostAlloc` (`272.291 ms` across 32 calls), `cudaFreeHost` (`50.201 ms`), `cudaMalloc` (`5.713 ms`), and `cudaFree` (`3.831 ms`) synchronize the CUDA context across runs.
- **Recommended Final Version (`V4` — CUDA Streams):** Create dedicated asynchronous **`cudaStream_t`** streams (`stream_left`, `stream_right`) using `cudaMemcpyAsync`, overlapping left-image GPU kernels with right-image H2D transfers and kernels (plus overlapping RANSAC CPU sampling / output transfer chunks where possible) while pairing pinned memory (`V2`) and `V3` tuned kernels.
