# GPU Optimization Report — Version 2 (V2: Direct Pinned Host Memory)

## 1. Bottleneck Identified from V1

In [Version 1 (`v1_basic.cu`)](file:///home/phuc/codespace/parallel_programming/midterm/src/v1/v1_basic.cu), GPU execution reduced 6-stage pipeline latency from `275.494 ms` to `13.414 ms` at `720p`, `569.531 ms` to `25.381 ms` at `1080p`, and `1915.202 ms` to `82.624 ms` at `4K`. However, breaking down `V1` time by stage reveals that **`Host-Device Transfer` became the second-largest bottleneck**, accounting for **26.02%–32.68%** of total runtime:

| Dataset | Resolution | V1 Total (ms) | V1 Transfer (ms) | Transfer Share |
| :--- | :--- | :---: | :---: | :---: |
| `site1_outdoor/720p` | `1280 x 720` | 13.414 | 3.952 | 29.46% |
| `site1_outdoor/1080p` | `1920 x 1080` | 25.381 | 7.865 | 30.99% |
| `site1_outdoor/4k` | `3840 x 2160` | 82.624 | 27.002 | 32.68% |
| `site2_building/720p` | `1280 x 720` | 13.778 | 3.585 | 26.02% |
| `site3_indoor/720p` | `1280 x 720` | 8.359 | 2.678 | 32.04% |
| `challenging/720p` | `1280 x 720` | 10.802 | 3.094 | 28.65% |

**Root Cause:** Standard pageable host allocations (`malloc` / `std::vector`) allow the OS to swap or relocate physical pages. Because the GPU DMA controller requires fixed physical addresses, every `cudaMemcpy` in `V1` forced the CUDA driver to:
1. Allocate/reuse an internal **pinned staging buffer** in host RAM,
2. Perform a CPU `memcpy` from the pageable array into that staging buffer, and
3. Only then initiate PCIe DMA between the staging buffer and GPU VRAM.

At `4K`, moving two `3840 x 2160 x 3` RGB input images (`~49.77 MB` H2D) plus the stitched `6585 x 3448 x 3` panorama (`~68.12 MB` D2H) paid double host-memory traffic (`CPU memcpy` + `PCIe DMA`), consuming `27.002 ms` (`32.68%` of `V1` runtime).

---

## 2. Optimization Idea (Pinned Host Memory)

The goal of `V2` is to eliminate the CUDA driver's pageable-to-pinned staging copy **directly at allocation time**, without adding an extra user-space copy or altering any GPU compute kernels (`v1::*`):

- **Direct Page-Locked Input & Output Images:** Extend [`Image`](file:///home/phuc/codespace/parallel_programming/midterm/src/common.h) in [common.h](file:///home/phuc/codespace/parallel_programming/midterm/src/common.h) with an optional `pinned` flag backed by `cudaMallocHost` / `cudaFreeHost`. When `--version >= 2`, [`loadImageRGB`](file:///home/phuc/codespace/parallel_programming/midterm/src/main.cu) decodes JPEG/PNG bytes directly into the pinned `Image` buffer, and `V2` allocates the output `panorama` directly as pinned `Image(out_w, out_h, 3, true)` so D2H `cudaMemcpy` transfers directly over PCIe DMA.
- **Pinned Pipeline Host Buffers:** In [`run_v2_optimized`](file:///home/phuc/codespace/parallel_programming/midterm/src/v2/v2_optimized.cu#L29-L259), allocate host transfer buffers (`h_blur_kernel`, `h_patterns`, `h_samples`, `h_best_H`, `h_best_inliers`) directly via `cudaMallocHost` rather than staging from `std::vector`, keeping the pipeline minimal, readable, and algorithmically identical to `V1`.

```
V1 (Pageable):  [Pageable RAM] --(CPU memcpy)--> [Driver Pinned Staging] --(PCIe DMA)--> [VRAM]
V2 (Direct):    [cudaMallocHost Pinned RAM] -----------------------------(PCIe DMA)--> [VRAM]
```

---

## 3. Implementation Details

- **[`Image`](file:///home/phuc/codespace/parallel_programming/midterm/src/common.h) (`src/common.h`):**
  - Added `bool is_pinned{false}`, `Image(int w, int h, int c, bool pinned = false)` (`cudaMallocHost` / `cudaFreeHost`), move constructor/assignment, and `release()`.
- **[`loadImageRGB`](file:///home/phuc/codespace/parallel_programming/midterm/src/main.cu) & [`dispatchVersion`](file:///home/phuc/codespace/parallel_programming/midterm/src/main.cu) (`src/main.cu`):**
  - Updated [`loadImageRGB`](file:///home/phuc/codespace/parallel_programming/midterm/src/main.cu) so when `version >= 2` it loads directly into a pinned `Image`.
  - Wired `--version 2` to [`run_v2_optimized`](file:///home/phuc/codespace/parallel_programming/midterm/src/v2/v2_optimized.cu#L29-L259) via [versions.h](file:///home/phuc/codespace/parallel_programming/midterm/src/versions.h).
- **[`run_v2_optimized`](file:///home/phuc/codespace/parallel_programming/midterm/src/v2/v2_optimized.cu#L29-L259) (`src/v2/v2_optimized.cu`):**
  - Allocates `h_blur_kernel`, `h_patterns`, `h_samples`, `h_best_H`, and `h_best_inliers` directly with `cudaMallocHost` (and frees with `cudaFreeHost`).
  - Reuses all `v1::*` GPU kernels unchanged (`v1::preprocessing`, `v1::keypointDetection`, `v1::keypointDescriptor`, `v1::keypointMatching`, `v1::estimateHomography`, `v1::warpAndBlend`) so kernel numerics and output bytes remain identical to `V1`.

*(Commit: `031eee7` — `feat(v2): implement V2 using direct pinned host memory via cudaMallocHost`)*

---

## 4. Benchmark Results & Verification

All measurements were collected on **NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)** using `--runs 5` after 1 warm-up iteration.

### 4.1 Output Correctness (V1 vs V2 Byte Parity)

| Dataset | Panorama Dimensions | `cmp -s output_v1.jpg output_v2.jpg` |
| :--- | :---: | :---: |
| `site1_outdoor/720p` | `2214 x 1167` | **IDENTICAL (byte-for-byte)** |
| `site1_outdoor/1080p` | `3331 x 1746` | **IDENTICAL (byte-for-byte)** |
| `site1_outdoor/4k` | `6585 x 3448` | **IDENTICAL (byte-for-byte)** |
| `site2_building/720p` | `2405 x 1248` | **IDENTICAL (byte-for-byte)** |
| `site3_indoor/720p` | `1885 x 722` | **IDENTICAL (byte-for-byte)** |
| `challenging/720p` | `2348 x 1131` | **IDENTICAL (byte-for-byte)** |

### 4.2 Host-Device Transfer Speedup (V1 vs V2)

| Dataset | V1 Transfer Avg (Min) | V2 Transfer Avg (Min) | Transfer Speedup (Avg) |
| :--- | :---: | :---: | :---: |
| `site1_outdoor/720p` | 3.952 ms (2.604 ms) | 1.302 ms (1.212 ms) | **3.04x** |
| `site1_outdoor/1080p` | 7.865 ms (5.960 ms) | 2.954 ms (2.527 ms) | **2.66x** |
| `site1_outdoor/4k` | 27.002 ms (25.257 ms) | 11.030 ms (9.455 ms) | **2.45x** |
| `site2_building/720p` | 3.585 ms (2.359 ms) | 2.185 ms (1.346 ms) | **1.64x** |
| `site3_indoor/720p` | 2.678 ms (1.811 ms) | 1.335 ms (0.915 ms) | **2.01x** |
| `challenging/720p` | 3.094 ms (2.173 ms) | 2.105 ms (1.245 ms) | **1.47x** |

### 4.3 End-to-End Pipeline Comparison (V0 vs V1 vs V2 vs OpenCV)

| Dataset | V0 Avg (ms) | V1 Avg (ms) | V2 Avg (ms) | V2 Min (ms) | OpenCV (ms) | Speedup vs V1 | Speedup vs V0 | Speedup vs OpenCV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `site1_outdoor/720p` | 275.494 | 13.414 | **9.711** | 7.900 | 178.587 | **1.38x** | **28.37x** | **18.39x** |
| `site1_outdoor/1080p` | 569.531 | 25.381 | **16.374** | 14.379 | 205.601 | **1.55x** | **34.78x** | **12.56x** |
| `site1_outdoor/4k` | 1915.202 | 82.624 | **57.779** | 53.027 | 328.155 | **1.43x** | **33.15x** | **5.68x** |
| `site2_building/720p` | 260.619 | 13.778 | **9.203** | 7.914 | 167.254 | **1.50x** | **28.32x** | **18.17x** |
| `site3_indoor/720p` | 181.896 | 8.359 | **5.409** | 4.487 | 152.671 | **1.55x** | **33.63x** | **28.23x** |
| `challenging/720p` | 233.740 | 10.802 | **8.058** | 6.939 | 156.483 | **1.34x** | **29.01x** | **19.42x** |

---

## 5. Analysis & Next Bottleneck (Targeting V3)

While direct pinned memory accelerated `Host-Device Transfer` by **1.47x–3.04x** and improved end-to-end runtime by **1.34x–1.55x** with zero numerical drift, inspecting V2's per-stage breakdown and `nsys` profile at `4K` (`site1_outdoor/4k`, 6 iterations = 1 warm-up + 5 measured runs) exposes the next set of compute and memory-hierarchy bottlenecks:

1. **Stage 6 (`warpBlendKernel`) now dominates the pipeline (`63.04%` of V2 runtime @ `4K`, `36.426 ms` Avg; `80.2%` of total GPU kernel time / `277.028 ms` across 6 `4K` launches in `nsys`):**
   - `v1::warpBlendKernel` computes perspective projection via separate FP64 divisions per pixel and writes 1 output pixel per thread without constant caching or horizontal coarsening.
2. **Stage 1 (`Preprocessing`: `4.697 ms` Avg @ `4K`, `8.13%`):**
   - Launches two separate kernels (`v1::rgbToGrayKernel` `4.880 ms` + `v1::boxBlurKernel` `31.999 ms` = `36.879 ms` across 12 `4K` launches in `nsys`) backed by an intermediate `d_gray_tmp_*` global buffer and un-tiled global memory reads for every blur window.
3. **Stage 2 (`fastCornerKernel`: `3.781 ms` Avg @ `4K`, `6.54%`):**
   - `v1::fastCornerKernel` (`14.601 ms` across 12 `4K` launches in `nsys`) reads the center pixel plus 16 Bresenham circle neighbors directly from global memory without shared tiling or 4-cardinal early rejection.

These findings directly motivate **Version 3 (`V3`)**: kernel fusion + shared-memory halo tiling in Stage 1, shared-memory tiling + lossless 4-cardinal early rejection in Stage 2, and `__constant__ double c_H_inv[9]` + reciprocal strength reduction + 4x coarsening in Stage 6 (preserving CUDA Streams for the final version).
