---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Conventions: Code Style, Patterns & Practices

**Analysis Date:** 2026-10-13

## 1. Coding Standards & Naming Conventions

- **Language Standards**: C++17 or C++20 for host code; standard CUDA C++ for device kernels.
- **Naming Conventions**:
  - Types & Structs: `PascalCase` (e.g., `Keypoint`, `PipelineParams`, `PanoramaResult`).
  - Functions & Methods: `snake_case` (e.g., `detect_keypoints`, `compute_descriptors`, `estimate_homography`).
  - Kernel Functions: Prefix with `k_` or `kernel_` (e.g., `k_gaussian_blur`, `k_match_descriptors`, `k_warp_blend`).
  - Constants & Macros: `UPPER_SNAKE_CASE` (e.g., `CHECK_CUDA`, `MAX_KEYPOINTS`, `RANSAC_THRESH`).
  - Variables: `snake_case` (e.g., `img_width`, `num_matches`, `inv_h`).
  - Member Variables: `snake_case` with trailing underscore or clear descriptive prefixes.

---

## 2. File Header Comments & Authorship

- As strictly required by course policy:
  ```cpp
  /**
   * File: src/v0_sequential.cpp
   * Authors: Group XX (Student ID 1, Student ID 2, ...)
   * Purpose: Single-threaded sequential implementation of 6-stage image stitching pipeline (V0).
   * External Citations: Adapted FAST corner algorithm from Edward Rosten / STB image libraries.
   */
  ```

---

## 3. CUDA Memory & Resource Management Rules

- **Error Trapping**: Every CUDA API call MUST be wrapped in `CHECK_CUDA(...)`.
- **Kernel Checks**: Check kernel launch errors with `CHECK_LAST_CUDA_ERROR()` and synchronize if in debug mode.
- **Resource Ownership (RAII)**:
  - Host allocations wrap in standard vectors or unique pointers with custom deleters where possible.
  - Device memory (`cudaMalloc`) must have matched `cudaFree` calls; pointers set to `nullptr` upon deallocation.
- **Memory Layouts**:
  - Prefer coalesced global memory access patterns: contiguous thread IDs mapping to contiguous memory addresses.
  - Structure of Arrays (SoA) over Array of Structures (AoS) for GPU kernel efficiency (e.g., separate arrays for $x$ and $y$ coords or planar color channels if beneficial).

---

## 4. Fair Baseline Rules for Sequential Version (V0)

- Single-threaded execution only.
- Strict prohibition of `#pragma omp parallel`, `std::thread`, `tbb`, or pthread constructs in `V0`.
- No hand-written vector intrinsics (`__m128`, `__m256`, AVX2) in `V0`.
- All algorithmic choices made for `V0` must match those executed in subsequent CUDA versions to maintain scientific rigor in timing and speedup comparisons.

---

## 5. Timing & Profiling Conventions

- Use monotonic wall-clock timing (`std::chrono::high_resolution_clock`) on CPU.
- Use `cudaEvent_t` (`cudaEventRecord`, `cudaEventSynchronize`, `cudaEventElapsedTime`) for GPU kernel benchmarks to eliminate CPU launch overhead.
- Always perform at least 1 warm-up run before collecting benchmark metrics.
- Report mean execution times across 3 to 5 trials.

*Codebase conventions analysis: 2026-10-13*
