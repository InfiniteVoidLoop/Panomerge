---
last_mapped_commit: c4975358d2d0045ab0a1270cb4fc72ca3c5ce307
last_mapped_at: 2026-10-13
---
# Testing: Verification, Profiling & Benchmarking Practices

**Analysis Date:** 2026-10-13

## 1. Testing Framework & Strategy

The project relies on three complementary validation tiers:

1. **Algorithmic Correctness (Ground Truth Verification)**
2. **Visual Consistency (Qualitative Inspection)**
3. **Multi-Resolution Benchmarking & Profiling (Quantitative Analysis)**

---

## 2. Correctness Testing: Synthetic Pair & Homography Error

- **Synthetic Ground Truth Test**:
  - Apply a known synthetic projective matrix $H_{gt}$ to an image to generate a warped counterpart with exact ground-truth correspondences.
  - Run the pipeline to estimate $H_{est}$.
  - Compute the transfer error across the 4 image corner points $\{c_i\}_{i=1}^4$:
    $$\text{Error} = \frac{1}{4} \sum_{i=1}^4 \| H_{gt}(c_i) - H_{est}(c_i) \|_2$$
  - Passing criteria: Error must be well within sub-pixel or low-pixel threshold (e.g., $< 1.5$ - $2.0$ pixels).
- **Match Inlier Rate**:
  - Verify that RANSAC identifies a sufficient inlier count (e.g., $\ge 30$ reliable inliers) for real camera pairs.

---

## 3. Qualitative Verification: Output Panorama Inspection

- For every registered site (minimum 3 sites + 1 challenging pair):
  - Produce rendered composite panoramas at all target resolutions.
  - Check for visual alignment defects, ghosting, double edges, severe perspective distortion, and blending seams.
  - Save full-resolution artifacts to disk and inline downsampled previews directly in the Colab notebook.

---

## 4. Multi-Resolution Performance Benchmarking

- **Test Matrix**:
  | Scale | Resolution | Width × Height | Total Pixels | Purpose |
  |---|---|---|---|---|
  | Small | 720p | $1280 \times 720$ | $\approx 0.92$ MP | Rapid sanity checks & functional debugging |
  | Medium | 1080p | $1920 \times 1080$ | $\approx 2.07$ MP | Primary benchmark baseline for report speedup table |
  | Large | 4K | $3840 \times 2160$ | $\approx 8.29$ MP | GPU stress testing; highlights parallelism scalability |

- **Metrics Collected**:
  - Individual stage durations (milliseconds):
    1. Preprocessing time
    2. Keypoint detection time
    3. Descriptor extraction time
    4. Feature matching time
    5. RANSAC homography estimation time
    6. Warping & blending time
  - Total end-to-end execution time.
  - Percentage distribution across stages ($p_i = t_i / t_{\text{total}}$).

---

## 5. Profiling & Amdahl's Law Analysis

- **Amdahl's Law Formula**:
  $$\text{Speedup}_{\max} = \frac{1}{(1 - p) + \frac{p}{S}} \le \frac{1}{1 - p}$$
  where $p$ is the execution time fraction of stages targeted for GPU acceleration, and $S$ is the theoretical speedup of those parallelized stages.
- The profiling harness must output:
  - Exact fraction $p$ for chosen CUDA stages.
  - The theoretical ceiling $\text{Speedup}_{\max} = 1 / (1 - p)$.
  - Stage sensitivity as problem resolution increases from 720p to 4K.

*Codebase testing analysis: 2026-10-13*
