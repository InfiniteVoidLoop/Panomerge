# CSC14120 Parallel Programming — Panorama Image Stitching (V0–V4)

- **University:** VNU-HCM University of Science (FIT-HCMUS)
- **Course:** CSC14120 — Parallel Programming
- **Instructors:** ThS. Pham Trong Nghia, CN. Nguyen Thanh Tinh
- **Team:** `CPU_1Core` — **Dang Vo Hong Phuc (`23120155`)**
- **Dataset Link:** [Google Drive Dataset Folder](https://drive.google.com/drive/folders/1fnGxgy3NGTkDSNLhgd1fzAwnSXiyukwk?usp=sharing)
- **Presentation Video:** *(Add Unlisted YouTube Link Here)*

---

## 1. Versions Overview (`src/`)

All five versions implement the same 6-stage stitching pipeline (Grayscale + $5\times 5$ Box Blur $\to$ FAST-9 + NMS + Orientation $\to$ 256-bit Rotated BRIEF $\to$ Hamming + Ratio Test $\to$ 2000-trial RANSAC DLT $\to$ Inverse Warping & Feather Blending):

| Version | Directory | Description | 4K Avg Time |
| :---: | :--- | :--- | :---: |
| `V0` | `src/v0/` | Single-threaded C++17 CPU sequential baseline | `1697.2 ms` |
| `V1` | `src/v1/` | Basic CUDA GPU port (all 6 stages on GPU + `cuRAND`) | `39.0 ms` |
| `V2` | `src/v2/` | Stage 1 kernel optimization (RGB->Gray + blur fusion, shared halo tile, constant memory) | `36.2 ms` |
| `V3` | `src/v3/` | Direct pinned host memory (`cudaMallocHost`) for fast PCIe DMA | `20.6 ms` |
| `V4` | `src/v4/` | Multi-stream overlap (4 CUDA streams overlapping H2D/D2H transfers with kernels) | **`18.9 ms`** |

---

## 2. Hardware Requirements

- **GPU:** NVIDIA CUDA-capable GPU, Compute Capability `7.5+` with $\ge 4\text{ GB}$ VRAM (tested on **NVIDIA GeForce GTX 1650 Ti, 4 GB VRAM** and compatible out-of-the-box with **Google Colab Tesla T4**).
- **CPU & RAM:** x86_64 CPU with $\ge 8\text{ GB}$ system RAM.

---

## 3. Setup & Dependencies

- **OS:** Linux (Ubuntu / Arch Linux / Google Colab)
- **CUDA Toolkit:** CUDA `11.0+` (`nvcc`, `curand`, Thrust — tested with CUDA `13.5`) and `g++` with C++17 support
- **Libraries:**
  - `OpenCV 4/5` + `pkg-config` (used **only** as an external reference for verification, never inside `V0`–`V4`)
  - `stb_image.h` & `stb_image_write.h` (already bundled inside `src/`)

Install dependencies on Ubuntu / Debian / Colab if missing:
```bash
sudo apt-get update && sudo apt-get install -y build-essential pkg-config libopencv-dev
```

---

## 4. Compilation

```bash
make clean
make
```
*(Default target is `sm_75`. To compile for another GPU architecture, e.g. `sm_86`: `make CUDA_ARCH="-gencode arch=compute_86,code=sm_86"`.)*

---

## 5. Execution Instructions

### CLI Syntax
```bash
./stitch <left_image> <right_image> <output_path> [--version <0|1|2|3|4>] [--runs <N>]
```

### Example Commands
```bash
# Run V0 Sequential CPU baseline on 720p (1 warm-up + 5 timed runs)
./stitch data/site1_outdoor/720p/left.jpg data/site1_outdoor/720p/right.jpg data/outputs/site1_outdoor/720p --version 0 --runs 5

# Run V4 Multi-Stream CUDA on 4K (1 warm-up + 5 timed runs)
./stitch data/site1_outdoor/4k/left.jpg data/site1_outdoor/4k/right.jpg data/outputs/site1_outdoor/4k --version 4 --runs 5

# Optional: Profile with Nsight Systems (nsys) and Nsight Compute (ncu)
nsys profile --stats=true ./stitch data/site1_outdoor/4k/left.jpg data/site1_outdoor/4k/right.jpg data/outputs/site1_outdoor/4k --version 4 --runs 5
sudo ncu --section Occupancy ./stitch data/site1_outdoor/4k/left.jpg data/site1_outdoor/4k/right.jpg data/outputs/site1_outdoor/4k --version 4 --runs 1
```

---

## 6. Expected Outputs

1. **Terminal Benchmark Output:** Prints GPU properties (`cudaDeviceProp`), keypoints/matches/inliers, per-stage average & minimum times (ms), estimated $3\times 3$ homography matrix $H$, and comparison table vs OpenCV:
   ```text
   ===========================================================================
   Panorama Image Stitching Benchmark (Version V4, Runs: 5)
   GPU Device           : NVIDIA GeForce GTX 1650 Ti (Compute Capability 7.5)
   SM Count             : 16 SMs | Warp Size: 32 | Max Threads/Block: 1024
   Memory               : 3.64 GB Global | 48 KB Shared/Block | 64 KB Constant
   Async Engine Count   : 3 copy engine(s) | Device Overlap: Yes | Concurrent Kernels: Yes
   ===========================================================================
   ...
   Total Pipeline Time          |       18.861 |       14.715 |       100.00%
   ```
2. **Saved Panorama Images:** Writes both the stitched custom panorama (`output_v<N>.jpg`) and the OpenCV reference panorama (`output_opencv.jpg`) to the specified output path.
