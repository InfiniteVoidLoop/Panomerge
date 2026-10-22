# CSC14120 Parallel Programming — Panorama Image Stitching (Midterm Submission)

**Author:** Dang Vo Hong Phuc (`InfiniteVoidLoop`)  
**Course:** CSC14120 — Parallel Programming (VNU-HCM University of Science)  
**Deliverable:** Midterm Proposal & Sequential Baseline (`V0`)

---

## 1. Project Overview & Chosen Pipeline (`V0`)

This repository implements a complete 6-stage **Panorama Image Stitching** pipeline in C++17 / CUDA. For the Midterm submission, the single-threaded sequential baseline (`V0`) is implemented, verified, and profiled across 3 resolutions (`720p`, `1080p`, `4K`) to establish Amdahl's Law upper bounds and motivate the GPU parallelization plan (`V1`–`V3`).

| Stage | Chosen Algorithm | Key Parameters (`ConfigParams`) | GPU Suitability (`V1+`) |
| :--- | :--- | :--- | :--- |
| **1. Preprocessing** | Grayscale (`BT.601`) + 2D Box/Smoothing Filter | `filter_width = 9` | 2D stencil grid; shared-memory halo tiling & separable filters in `V2`. |
| **2. Keypoint Detection** | **FAST-9** + $3\times 3$ Non-Maximum Suppression + Top-$K$ + Intensity Centroid Orientation | `fast_threshold = 20`, `nms_window = 3`, `max_keypoints = 2000` | Per-pixel independent corner test; stream compaction + parallel sort. |
| **3. Feature Description** | **Rotated BRIEF** (256-bit binary descriptor in $31\times 31$ patch) | `patch_size = 31`, `random_seed = 42` | 256 bit tests packed into `uint32_t[8]`; sampling pairs fit in `__constant__` memory. |
| **4. Feature Matching** | Brute-Force Hamming Distance (`__builtin_popcount`) + **Lowe's Ratio Test** | `ratio_thresh = 0.75f` | All-pairs matrix structure; maps to hardware `__popc()` + shared-memory descriptor tiling. |
| **5. Homography Estimation** | **RANSAC** + 4-Point Direct Linear Transform (Gaussian Elimination with Partial Pivoting) | `ransac_iterations = 2000`, `ransac_inlier_thresh = 3.0f` | Independent hypotheses per thread/warp; warp-shuffle inlier reduction. |
| **6. Warping & Blending** | **Inverse Warping** ($H^{-1}$) + Bilinear Interpolation + Linear Feathering | Dynamic canvas bounding box | Embarrassingly parallel per output canvas pixel; hardware texture unit (`cudaTextureObject_t`). |

---

## 2. Midterm Perfection Roadmap & Checklist

Based on `doc/CSC14120_2026_Final Project_MidTerm-2.pdf` and `doc/CSC14120_2026_Final Project.pdf`:

- [x] **Core `V0` Implementation (`src/`)**:
  - [x] `src/common.h`, `src/cuda_utils.cuh`, `src/versions.h`, `src/stb_impl.cpp`
  - [x] Stage 1: `src/convolution.h`, `src/convolution.cpp`
  - [x] Stage 2: `src/fast_9.h`, `src/fast_9.cpp`
  - [x] Stage 3: `src/brief.h`, `src/brief.cpp`
  - [x] Stage 4 & 5: `src/homography.h`, `src/homography.cpp`
  - [x] Stage 6 & Pipeline Integration: `src/v0_sequential.cpp`
  - [x] CLI & Benchmark Harness: `src/main.cu` & `Makefile`
- [ ] **Step 1: Polish `src/` for 100% Spec Compliance**:
  - [ ] Use `std::chrono::high_resolution_clock` (`CpuTimer`) for `V0` CPU timing (per Section 4.2 of Final Project spec), while keeping `GpuTimer` (`cudaEvent_t`) ready for GPU versions `V1+`.
  - [ ] Track and print pipeline diagnostics (`Keypoints Left/Right`, `Matches`, `RANSAC Inliers`) in `PipelineStats` / `TimeProcessing` so the notebook report captures exact numbers for Section 3.5.
  - [ ] Add complete author info and external source / academic paper citations at the top of every file in `src/` (per Section 2 & 3.4).
- [ ] **Step 2: Run Full Multi-Resolution Benchmarks & Synthetic Homography Verification**:
  - [ ] Verify synthetic ground-truth homography recovery and compute 4-corner transfer error (pixels).
  - [ ] Run `./stitch` across `720p` ($1280\times 720$), `1080p` ($1920\times 1080$), and `4K` ($3840\times 2160$) on all 3 sites + challenging pair (`--runs 5`).
- [ ] **Step 3: Build Self-Contained Colab Report (`GroupXX_Midterm.ipynb`)**:
  - [ ] **3.1** Team Information & Work Plan Table (`V0` $\to$ `V3`).
  - [ ] **3.2** Problem Understanding (6-stage stitching pipeline in team's own words).
  - [ ] **3.3** Chosen Methods, Parameters, and Quality + GPU Suitability Justification.
  - [ ] **3.4** Sequential Version (`V0`) — Build directly from `src/` (`!make`), design notes, and short code excerpts.
  - [ ] **3.5** `V0` Results & Profiling:
    - Synthetic pair ground-truth Homography error test cell.
    - Stitched panorama gallery (3 sites + challenging failure/edge-case analysis).
    - Multi-resolution timing table & stacked bar chart (`720p`, `1080p`, `4K`).
    - Hot stages analysis & resolution scaling behavior.
    - Amdahl's Law calculation ($p$ and theoretical max speedup $1/(1-p)$).
  - [ ] **3.6** Dataset Overview & Google Drive link.
  - [ ] **3.7** GPU Plan (`V1` thread/warp/block mapping, `V2`/`V3` optimizations, and main risks).
  - [ ] **References & AI Tool Usage Declaration** (Section 6).
- [ ] **Step 4: Final Packaging (`GroupXX_Midterm.zip`)**:
  - [ ] Execute all notebook cells so all outputs/charts/panoramas are saved inline.
  - [ ] Package `GroupXX_Midterm.ipynb` + `src/` into `GroupXX_Midterm.zip`.

---

## 3. Build & Execution Instructions

### Hardware & Software Requirements
- **Compiler:** NVIDIA CUDA Compiler (`nvcc` $\ge 11.0$) with C++17 host compiler (`g++`)
- **Target GPU Architecture:** `sm_75` (NVIDIA GeForce GTX 1650 Ti / Tesla T4)

### Compilation
```bash
make clean && make
```

### Command-Line Usage (Section 4.1)
```bash
./stitch <left_image> <right_image> <output_image> [--version <0|1|2|...>] [--runs <N>]
```

### Example Commands
```bash
# Run V0 on Site 1 at 720p, 1080p, and 4K (5 timed runs + 1 warm-up)
./stitch data/site1_outdoor/720p/left.jpg  data/site1_outdoor/720p/right.jpg  data/outputs/site1_720p.jpg  --version 0 --runs 5
./stitch data/site1_outdoor/1080p/left.jpg data/site1_outdoor/1080p/right.jpg data/outputs/site1_1080p.jpg --version 0 --runs 5
./stitch data/site1_outdoor/4k/left.jpg    data/site1_outdoor/4k/right.jpg    data/outputs/site1_4k.jpg    --version 0 --runs 5
```
