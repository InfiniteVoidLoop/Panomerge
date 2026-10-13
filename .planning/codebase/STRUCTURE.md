---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Structure: Directory & Module Layout

**Analysis Date:** 2026-10-13

## Current Workspace Layout

The repository currently contains the root course specification documents, with the implementation scaffold preparing to emerge:

```
parallel_programming/midterm/
├── CSC14120_2026_Final Project_MidTerm-2.pdf   # Official Midterm course specification
├── CSC14120_2026_Final Project.pdf             # Full semester project specification
├── .planning/                                  # GSD lifecycle and tracking directory
│   └── codebase/                               # Architectural codebase knowledge maps
│       ├── STACK.md
│       ├── INTEGRATIONS.md
│       ├── ARCHITECTURE.md
│       ├── STRUCTURE.md
│       ├── CONVENTIONS.md
│       ├── TESTING.md
│       └── CONCERNS.md
└── (Planned Submission Layout)
    ├── GroupXX_Midterm.ipynb                   # Self-contained Google Colab notebook
    ├── Makefile                                # Compilation rules for local and Colab
    ├── dataset/                                # Registered test sites & multi-res image pairs
    │   ├── site1/ (small, medium, large)
    │   ├── site2/ (small, medium, large)
    │   ├── site3/ (small, medium, large)
    │   └── challenging/ (small, medium, large)
    └── src/                                    # Pipeline C++/CUDA source files
        ├── common.h                            # Data structs (Image, Keypoint, Match, Matrix3x3)
        ├── cuda_utils.cuh                      # CUDA error checking & macro utilities
        ├── versions.h                          # Pipeline function interfaces & version switches
        ├── stb_image.h                         # Image decoding library
        ├── stb_image_write.h                   # Image encoding library
        ├── stb_impl.cpp                        # STB implementation compilation unit
        ├── v0_sequential.cpp                   # Single-threaded V0 reference pipeline
        └── main.cu                             # Entry point / benchmark harness
```

---

## Target Source Code Organization (`src/`)

### 1. `common.h`

- Definition of core data structures:
  - `Image`: Width, height, channels, raw buffer pointers (`data`).
  - `Keypoint`: Coordinates $(x, y)$, scale, orientation, response value.
  - `Match`: Query index, train index, distance metric.
  - `Mat3`: $3\times 3$ affine/homography transform matrix representations.
  - Timer and profiling helper utilities.

### 2. `cuda_utils.cuh`

- Macros:
  - `CHECK_CUDA(call)`: Error checking macro for CUDA API functions with line number and file reporting.
  - `CHECK_LAST_CUDA_ERROR()`: Kernel launch error trapping.
- Device helper inline functions for coordinate conversions, math operations, and warp reductions.

### 3. `versions.h`

- Abstract interface for panorama pipeline execution:
  ```cpp
  struct PanoramaResult {
      Image panorama;
      double stage_times[6];
      double total_time;
      Mat3 homography;
  };

  PanoramaResult run_v0_sequential(const Image& imgA, const Image& imgB, const PipelineParams& params);
  PanoramaResult run_v1_cuda_basic(const Image& imgA, const Image& imgB, const PipelineParams& params);
  ```

### 4. `v0_sequential.cpp`

- Sequential, single-threaded C++ implementation of all six pipeline stages.
- No OpenMP `#pragma omp`, no `std::thread`, and no explicit SIMD vectorization to maintain a strict fair baseline.

### 5. `main.cu`

- Command-line parsing: handles `--version <v0|v1|...>`, `--inputA <path>`, `--inputB <path>`, `--output <path>`, `--runs <count>`, `--json <path>`.
- Executes warm-up runs, collects timing benchmarks across multiple iterations, and outputs structured results.

*Codebase structure analysis: 2026-10-13*
