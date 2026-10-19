# 14-Day Action Plan: Panorama Image Stitching (Sequential V0 & Midterm Submission)
**Course:** CSC14120 - Parallel Programming  
**Target Audience:** Beginner with zero prior Computer Vision (CV) experience  
**Goal:** Deliver a fully working single-threaded C++ baseline (`V0`), profile across 3 resolutions, compute Amdahl's Law limits, prepare datasets, and complete `GroupXX_Midterm.ipynb` ready for submission.

---

## High-Level Strategy & Design Choices for Beginners

Computer Vision can feel overwhelming because of heavy mathematical formulations (e.g., SVD, Scale-Space Pyramids, Hessian matrices). To succeed in 2 weeks without prior CV experience, **choose algorithms that are intuitive, easy to implement in plain C++, and map cleanly to GPU hardware later:**

| Stage | Recommended Algorithm | Why for Beginners? | GPU Suitability |
| :--- | :--- | :--- | :--- |
| **1. Preprocessing** | Grayscale + Separable 1D Gaussian Blur | Straightforward loop convolution; no complex math. | Classic stencil memory tiling. |
| **2. Keypoint Detection** | **FAST** (Features from Accelerated Segment Test) + Local NMS | Only compares pixel brightness differences on a 16-pixel circle. Zero matrix calculus! | Per-pixel test kernel. |
| **3. Description** | **BRIEF** (Binary Robust Independent Elementary Features) | Pre-computed 256 pixel pairs; just 0 or 1 comparisons resulting in a 32-byte binary vector. | Fast bit packing into registers. |
| **4. Matching** | Brute-Force Matcher + Hamming Distance + Lowe's Ratio Test | Bitwise XOR + count set bits (`__builtin_popcount`). Distance ratio check filters bad matches. | All-pairs comparison; `__popc()` on GPU. |
| **5. Homography** | **RANSAC** + 4-Point Normalized DLT (Direct Linear Transform) | Randomly picks 4 pairs, solves an $8 \times 8$ linear equation via Gaussian elimination, counts inliers. | Independent hypothesis evaluations. |
| **6. Warping & Blending** | Inverse Warping + Bilinear Interpolation + Linear Feathering | Loops over output canvas pixels, looks up source coordinates via $H^{-1}$, blends overlap with weight gradient. | Embarrassingly parallel per output pixel. |

---

## Detailed 14-Day Roadmap

```
Week 1: Foundations, Image I/O, Algorithms, & Stage-by-Stage Implementation
  Day 1 ──► Project Setup & Data Capture
  Day 2 ──► Image Representation & Stage 1 (Grayscale + Gaussian Blur)
  Day 3 ──► Stage 2 (FAST Corner Detection & Non-Maximum Suppression)
  Day 4 ──► Stage 3 (BRIEF Descriptor Extraction)
  Day 5 ──► Stage 4 (Hamming Distance Matching & Ratio Test)
  Day 6 ──► Stage 5 (4-Point Homography & RANSAC)
  Day 7 ──► Stage 6 (Inverse Warping, Bilinear Interpolation & Blending)

Week 2: Integration, Profiling, Colab Notebook, & Final Packaging
  Day 8  ──► Full Pipeline Integration (`V0` End-to-End Test)
  Day 9  ──► Synthetic Verification & Homography Error Calculation
  Day 10 ──► Multi-Resolution Benchmarking (720p, 1080p, 4K) & Profiling
  Day 11 ──► Amdahl's Law Modeling & GPU Migration Planning (V1-V3)
  Day 12 ──► Google Colab Notebook (`GroupXX_Midterm.ipynb`) Assembly
  Day 13 ──► Sanity Audit, Clean Room Colab Run (`Run all`), Edge-Case Fixes
  Day 14 ──► Final Submission Package (`GroupXX_Midterm.zip`) & Defense Prep
```

---

### Phase 1: Foundations & Core Implementation (Week 1)

#### Day 1: Project Setup & Image Acquisition
- **Understand the rules**:
  - `V0` must be single-threaded C/C++ (no OpenMP, no `std::thread`, no hand-written SIMD).
  - Use `stb_image.h` and `stb_image_write.h` for image loading/saving.
- **Capture the Dataset**:
  - Find **3 unique physical sites** (e.g., Site 1: Classroom/Indoor, Site 2: Campus Garden/Outdoor, Site 3: Hallway).
  - **Rule**: Stand in one spot and rotate the phone/camera (DO NOT walk to avoid parallax).
  - Capture 1 standard pair per site (30–50% horizontal overlap).
  - Capture 1 challenging pair (e.g., repetitive patterns, dim lighting, moving pedestrians).
  - Resize each pair into 3 target resolutions:
    - Small: $1280 \times 720$
    - Medium: $1920 \times 1080$
    - Large: $3840 \times 2160$
  - Upload raw and prepared folders to Google Drive.

#### Day 2: Image I/O & Stage 1 (Preprocessing)
- **Concept**: A digital color image is a flat 1D array of bytes: `size = width * height * 3`. Pixel at $(x, y)$ is at index `(y * width + x) * 3`.
- **Tasks**:
  1. Setup project directory skeleton (`src/common.h`, `src/stb_image.h`, `src/stb_image_write.h`, `src/stb_impl.cpp`).
  2. Implement **Grayscale conversion**: $Y = 0.299R + 0.587G + 0.114B$.
  3. Implement **Gaussian Blur**:
     - Kernel radius $r = 1$ or $2$ ($3 \times 3$ or $5 \times 5$, $\sigma \approx 1.0$).
     - Implement as separable 1D horizontal pass followed by 1D vertical pass to speed up computation ($2k$ operations instead of $k^2$).
  4. Save output image to disk and visually verify it is slightly blurred.

#### Day 3: Stage 2 (Keypoint Detection — FAST-9)
- **Concept**: A corner is a point where a circle of 16 surrounding pixels has at least 9 consecutive pixels that are all significantly brighter or darker than the center pixel: $|I_p - I_c| > T$.
- **Tasks**:
  1. Define Bresenham circle offsets around $(x, y)$ of radius 3 (16 pixel offsets).
  2. Fast rejection test: check pixels 1, 9, 5, 13 first.
  3. Compute corner response metric (e.g., sum of absolute differences $\sum |I_p - I_c|$).
  4. Apply **Non-Maximum Suppression (NMS)** in a $3 \times 3$ window to retain only local peak corners.
  5. Select Top-$K$ keypoints (e.g., $K = 2000$) to keep execution bounded and fast.

#### Day 4: Stage 3 (Feature Description — BRIEF)
- **Concept**: A descriptor represents the unique pattern around a keypoint. BRIEF uses 256 pre-defined pairs of relative $(dx, dy)$ offsets sampled from a Gaussian distribution around the keypoint. For each pair $(p_1, p_2)$, if $I(p_1) < I(p_2)$, set bit = 1; else 0.
- **Tasks**:
  1. Generate a fixed deterministic table of 256 point pairs within a patch of size $31 \times 31$ pixels.
  2. For each keypoint, evaluate 256 pixel comparisons and pack into 32 bytes (`uint8_t desc[32]`).
  3. Handle border clipping (skip keypoints closer than 16 pixels to image edges).

#### Day 5: Stage 4 (Descriptor Matching)
- **Concept**: To find corresponding points between image A and image B, compare descriptors.
- **Tasks**:
  1. Implement **Hamming Distance**:
     - For two 32-byte arrays: distance is sum of bitwise XOR differences (`__builtin_popcount(a[i] ^ b[i])`).
  2. For every keypoint in Image A, compute Hamming distance to all keypoints in Image B.
  3. Find the closest neighbor ($d_1$) and second-closest neighbor ($d_2$).
  4. Apply **Lowe's Ratio Test**: Accept match if $d_1 < 0.75 \times d_2$.
  5. Optional: Symmetric cross-checking (A matches B, and B matches A).

#### Day 6: Stage 5 (Homography Estimation — RANSAC)
- **Concept**: Even with ratio testing, false matches (outliers) exist. RANSAC repeatedly picks 4 random match pairs, estimates candidate matrix $H$, and counts how many other matches agree (inliers).
- **Tasks**:
  1. 4-Point DLT Solver:
     - Formulate $8 \times 8$ linear system for 4 points $(x, y) \to (x', y')$.
     - Solve using Gaussian Elimination with partial pivoting.
  2. Implement RANSAC loop:
     - Set iterations $N = 2000$, threshold $\epsilon = 3.0$ pixels.
     - Inlier check: project point $p_B$ via candidate $H$: $\tilde{p}_A = H p_B$. Check if $\|\tilde{p}_A - p_A\|_2 < \epsilon$.
     - Track the hypothesis that has the highest inlier count.
  3. Recompute final $H$ on all identified inliers.

#### Day 7: Stage 6 (Warping & Blending)
- **Concept**:
  - Transform Image B so that it aligns seamlessly with Image A.
  - Forward warping leaves holes; therefore, use **Inverse Warping**: iterate over the output canvas $(x, y)$, calculate source coordinate $(u, v) = H^{-1} (x, y)$, and interpolate color.
- **Tasks**:
  1. Compute bounding box of output canvas using corners of Image A and warped corners of Image B.
  2. Compute matrix inverse $H^{-1}$ (analytic $3 \times 3$ inverse).
  3. Implement **Bilinear Interpolation** for continuous $(u, v)$ lookups.
  4. Implement **Feathering Blending**:
     - Where only Image A has pixels $\to$ copy Image A.
     - Where only Image B has pixels $\to$ copy Image B.
     - Where both overlap $\to$ weighted average based on horizontal distance ramp to avoid visible boundary lines.

---

### Phase 2: Integration, Profiling & Notebook (Week 2)

#### Day 8: Full Pipeline Integration
- Combine all 6 stages into a single executable `main` / `v0_sequential.cpp`.
- Verify the end-to-end flow on small test images:
  `Input A + Input B` $\longrightarrow$ `Output Panorama`.
- Inspect output images: check for ghosting, misalignment, or blur. Tune RANSAC thresholds and FAST sensitivity if needed.

#### Day 9: Correctness Verification (Synthetic Pair Test)
- **Requirement**: Ground-truth homography error evaluation.
- **Tasks**:
  1. Write a synthetic test utility:
     - Take a reference image $I_0$.
     - Define an exact known ground-truth homography $H_{gt}$ (e.g., slight rotation + translation).
     - Warp $I_0$ to create $I_{warped}$.
  2. Run the `V0` pipeline on pair $(I_0, I_{warped})$ to obtain estimated matrix $H_{est}$.
  3. Calculate the corner transfer error:
     $$\text{Error} = \frac{1}{4} \sum_{i=1}^4 \| H_{gt}(c_i) - H_{est}(c_i) \|_2$$
  4. Ensure error $< 1.5$ pixels.

#### Day 10: Multi-Resolution Profiling & Benchmarking
- **Tasks**:
  1. Implement high-resolution timer (`std::chrono::high_resolution_clock`) around each of the 6 stages.
  2. Run 3–5 trials per resolution after a warm-up pass.
  3. Record average execution times (in ms) into a clean benchmark table:
     - Small ($1280 \times 720$)
     - Medium ($1920 \times 1080$)
     - Large ($3840 \times 2160$)
  4. Identify hot stages (e.g., Preprocessing & Warping scale with total pixels $O(W \times H)$; Matching scales with $O(N_A \times N_B)$).

#### Day 11: Amdahl's Law & GPU Acceleration Strategy
- **Amdahl's Law Analysis**:
  - Identify parallelizable stages (e.g., Stages 1, 2, 3, 4, 6 represent fraction $p$ of runtime).
  - Calculate theoretical speedup ceiling: $\text{Speedup}_{\max} = \frac{1}{1 - p}$.
- **Formulate GPU Plan (For Midterm Section 3.7)**:
  - **V1 (Basic CUDA)**:
    - Thread mapping: 1 thread per pixel for Gaussian blur & Warping; 1 thread per keypoint for BRIEF; 1 thread per descriptor pair for Matching; 1 thread/block per RANSAC iteration.
  - **V2 / V3 (Optimization Ideas)**:
    - Shared memory tiling for Gaussian convolution (halo boundary handling).
    - Constant memory for Gaussian weights and BRIEF sampling coordinates.
    - Texture memory / hardware bilinear interpolation units for warping.
    - CUDA Streams to run Stage 1–3 for Image A and Image B concurrently.

#### Day 12: Google Colab Notebook Assembly (`GroupXX_Midterm.ipynb`)
- Setup sections matching the midterm specification checklist:
  - **3.1 Team info & Work allocation table**.
  - **3.2 Problem understanding** (in your own words with diagrams).
  - **3.3 Chosen methods & parameter justifications**.
  - **3.4 V0 implementation details & citation**.
  - **3.5 V0 profiling table, hot stages, Amdahl estimate, and panorama gallery**.
  - **3.6 Dataset Google Drive link & description**.
  - **3.7 GPU plan & thread mappings**.
- Follow the **One Source of Truth** rule: notebook compiles `src/` via shell command `!make` or `!nvcc` and executes the binary.

#### Day 13: Clean-Room Testing & Edge Case Auditing
- Open a fresh Colab instance (or private browser tab).
- Test the full workflow from start to finish:
  `Git Clone / Download` $\to$ `Compile` $\to$ `Execute V0` $\to$ `Render Plots & Panoramas`.
- Verify: **Every single table number and graph is generated directly by code outputs**.

#### Day 14: Final Packaging & Submission
- Package zip structure according to specifications:
  ```text
  GroupXX_Midterm.zip
  ├── GroupXX_Midterm.ipynb
  └── src/
      ├── common.h
      ├── cuda_utils.cuh
      ├── versions.h
      ├── stb_image.h
      ├── stb_image_write.h
      ├── stb_impl.cpp
      ├── v0_sequential.cpp
      └── main.cu
  ```
- Double-check file top headers: include author student IDs and citations for any reused algorithms.
- Submit via the course portal before the deadline!

---

## Starter Checklist Summary

- [ ] Take photos for 3 sites + 1 challenging pair (rotate camera only!).
- [ ] Prepare Small, Medium, and Large resolution sets on Google Drive.
- [ ] Build single-threaded C++ `V0` with STB image library.
- [ ] Implement 6 pipeline stages: Grayscale/Blur, FAST, BRIEF, BF Matcher, RANSAC, Warp/Blend.
- [ ] Run synthetic pair ground truth test (error $< 1.5$ px).
- [ ] Record timing table across 3 resolutions.
- [ ] Calculate Amdahl's Law theoretical speedup.
- [ ] Verify `GroupXX_Midterm.ipynb` runs top-to-bottom on Colab.
- [ ] Package into `GroupXX_Midterm.zip` and submit.
