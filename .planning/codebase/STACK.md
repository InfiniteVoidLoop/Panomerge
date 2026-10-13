---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Tech Stack: CSC14120 Parallel Programming - Midterm Project

**Analysis Date:** 2026-10-13

## Project Overview

This repository contains the coursework and midterm deliverables for **CSC14120 - Parallel Programming** (Faculty of Information Technology, VNU-HCM University of Science). The midterm project centers on building a comprehensive **Image Panorama Stitching** pipeline, starting with a single-threaded baseline sequential version (**V0**) in C/C++, evaluating profiling metrics and Amdahl's Law limits, and establishing the groundwork for future CUDA GPU acceleration (**V1** to **V4+**).

---

## Languages & Compilers

- **C++ (C++17 / C++20)**: Primary language for host pipeline, image processing algorithms, and sequential baseline `V0`.
- **CUDA C/C++ (CUDA 13.4)**:
  - Compiler: `nvcc` (release 13.4, V13.4.92).
  - Target architecture: Host hardware features NVIDIA GeForce GTX 1650 Ti (Turing architecture, Compute Capability 7.5 / `sm_75`).
- **C Compiler**: `gcc` / `g++` (GCC 16.2.1 20260810).
- **Python (Python 3.x)**: Used for Colab submission notebooks (`GroupXX_Midterm.ipynb`), visualization, data inspection, and dataset preparation.

---

## Build System & Tooling

- **GNU Make**: GNU Make 4.4.1 available for command-line build automation.
- **NVCC Toolchain**: Used for compiling `.cu`, `.cuh`, and `.cpp` sources linking with standard CUDA runtime (`libcudart`).
- **Jupyter Notebook**: Final deliverable mandates a self-contained notebook (`GroupXX_Midterm.ipynb`) capable of building and executing the pipeline end-to-end on Google Colab.

---

## Key Libraries & Dependencies

- **STB Libraries (`stb_image.h`, `stb_image_write.h`, `stb_impl.cpp`)**:
  - Single-header C/C++ public domain image loading/saving libraries for reading JPEG/PNG/PNM formats into raw RGB/RGBA byte buffers and saving output panoramas without requiring heavy external dependencies like OpenCV.
- **CUDA Runtime API (`<cuda_runtime.h>`)**:
  - Device memory management (`cudaMalloc`, `cudaMemcpy`, `cudaFree`), stream management, kernel launches, device synchronization, and error handling headers (`cuda_utils.cuh`).
- **C++ Standard Library (STL)**:
  - `<vector>`, `<cmath>`, `<algorithm>`, `<chrono>`, `<numeric>`, `<memory>`, `<cstring>` for host data management, math operations, and timing benchmarks.

---

## Hardware Environment

- **Host System**: Linux x86_64 (`linux-gnu`).
- **Target GPU**: NVIDIA GeForce GTX 1650 Ti (4096 MiB VRAM, 16 SMs, Turing architecture, CC 7.5).
- **Colab Target**: Google Colab environment (typically NVIDIA T4 / L4 / A100 GPU).

---

## Configuration & Datasets

- **Resolution Sets**:
  1. Small: 1280×720 (fast testing & debugging)
  2. Medium: 1920×1080 (main evaluation baseline)
  3. Large: 3840×2160 (stress test & maximum GPU scaling)
- **Dataset Requirements**: At least 3 registered sites (1 standard pair each) + 1 challenging pair.

*Codebase tech stack analysis: 2026-10-13*
