---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Integrations: External Services, Hardware & Data Sources

**Analysis Date:** 2026-10-13

## Overview

As a high-performance image processing and parallel computing project, external integrations focus primarily on hardware accelerators, execution runtime environments, cloud platforms, and dataset storage.

---

## 1. Hardware & Driver Interfaces

- **NVIDIA GPU Driver & CUDA Driver API**:
  - Driver Version: 615.71.09
  - CUDA UMD Version: 13.4
  - Integration Method: Communicates via CUDA Driver / Runtime libraries to dispatch parallel compute grids and execute streaming multiprocessor workloads.
- **Hardware Target**:
  - Local workstation: NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5).
  - Target Cloud runtime: NVIDIA T4 / L4 on Google Colab.

---

## 2. Platform & Cloud Environments

- **Google Colab Environment**:
  - The project mandates submission of `GroupXX_Midterm.ipynb` designed to run self-contained on Google Colab.
  - Integration includes Google Drive mounting (`google.colab.drive`) or direct HTTP/curl downloads for downloading raw datasets and assets.
  - Colab GPU runtime runtime hooks for checking GPU status (`!nvidia-smi`) and compiling code via shell execution cells (`!nvcc ...`).

---

## 3. Dataset Integrations

- **Cloud Storage (Google Drive / Public Links)**:
  - Links embedded in `GroupXX_Midterm.ipynb` to download the team's custom photographic dataset.
  - Image sets organized under standard structure:
    - 3 unique physical sites (indoor, outdoor, choice).
    - 1 standard pair per site with 30-50% horizontal/rotational overlap.
    - 1 challenging pair (low lighting, repetitive textures, moving objects, or parallax).
    - Multi-resolution scaling: 720p (1280×720), 1080p (1920×1080), 4K (3840×2160).
  - Synthetic ground truth pairs for homography correctness verification.

---

## 4. File Format & Media I/O

- **Image Input/Output**:
  - Formats: PNG, JPEG, Netpbm formats (PNM / PPM / PGM).
  - Interfaced via header-only libraries (`stb_image.h` / `stb_image_write.h`).
- **Timing & Benchmark Reporting**:
  - High-precision C++ standard library clock (`std::chrono::high_resolution_clock`).
  - Output formats: Formatted ASCII tables in stdout and JSON/CSV data outputs for Colab matplotlib visualization.

*Codebase integrations analysis: 2026-10-13*
