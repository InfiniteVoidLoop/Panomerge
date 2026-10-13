---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Concerns: Technical Debt, Constraints & Risk Mitigation

**Analysis Date:** 2026-10-13

## 1. Algorithmic Bottlenecks & Known Constraints

### Keypoint Compaction & Variable Count

- **Issue**: Keypoint detection produces a variable, data-dependent number of corner points per image.
- **Challenge**: In sequential CPU execution, appending to a `std::vector<Keypoint>` is trivial. On the GPU, thread divergence and atomic contention (`atomicAdd`) during array compaction can create significant memory serialization.
- **Mitigation**: Use grid-based local max / top-$N$ filtering per tile, or stream compaction with parallel prefix sum (Scan) to collect keypoint indices cleanly.

### Descriptor Matching Complexity ($O(N_A \times N_B)$)

- **Issue**: Brute-force pairwise matching scales quadratically with keypoint count. At 5,000 keypoints per image, that requires 25,000,000 distance evaluations.
- **CPU Penalty**: Unaccelerated CPU loops in `V0` can become extremely slow if keypoint counts are unbounded.
- **Mitigation**: Bound keypoint detection to top $K$ features (e.g., $K = 2000$ or $3000$). For binary descriptors (ORB/BRIEF), use bitwise operations and lookup tables or `__builtin_popcount` in C++ and `__popc` in CUDA.

### RANSAC Randomness & Convergence

- **Issue**: RANSAC is non-deterministic if random seeds differ across runs, leading to minor variations in homography matrices and inlier counts.
- **Mitigation**: Fix random number generator seeds across benchmark runs (`std::mt19937 rng(42)`). When porting to CUDA, use `curand` with deterministic seeds or pre-generate hypothesis index quadruplets.

---

## 2. Memory & Image Resolution Constraints

### High-Resolution Memory Footprints (4K Images)

- **Footprint**:
  - A 4K image ($3840 \times 2160 \times 3$ channels) requires $\approx 24.88$ MB in raw RGB byte buffer.
  - Intermediate float grids (grayscale, Gaussian blurred, gradients) consume $3840 \times 2160 \times 4 \text{ bytes} \approx 33.17$ MB each.
  - The final stitched output canvas can easily reach $6000 \times 3000 \times 3 \approx 54$ MB.
- **Risk**: While within the 4 GB VRAM of the local GTX 1650 Ti and Colab T4, careless allocations across multiple candidate buffers could trigger host/device memory churn.
- **Mitigation**: Pre-allocate scratch working buffers and reuse arrays across stages rather than repeated dynamic `cudaMalloc` / `free`.

---

## 3. Strict Coursework & Submission Traps

### Fair Baseline Requirement

- **Risk**: Course instructions strictly prohibit multithreading (OpenMP, `std::thread`, TBB) and explicit SIMD vectorization in `V0`. Unintentionally leaving compiler auto-vectorization unchecked or using multithreaded libraries (like default OpenCV functions) violates midterm submission requirements.
- **Mitigation**: Write clean, pure standard single-threaded C++ for `V0` without external black-box library calls for pipeline stages.

### Google Colab Environment Reproducibility

- **Risk**: Notebooks that depend on local file paths or interactive GUI windows (`cv2.imshow`) fail during evaluation on headless Colab servers.
- **Mitigation**:
  - Keep `src/` directory self-contained.
  - All source files compiled via explicit `Makefile` or shell commands in Colab (`!make` or `!nvcc`).
  - All charts and images rendered directly into notebook output cells using `matplotlib.pyplot` or `PIL.Image`.

### Parallax & Dataset Quality

- **Risk**: Photos taken with lateral displacement (walking instead of rotating on the camera optical center) produce parallax errors that no 2D homography can align, leading to severe blur or failed RANSAC.
- **Mitigation**: Strictly follow the acquisition guidelines (stand in one place, rotate camera only, 30–50% overlap).

*Codebase concerns analysis: 2026-10-13*
