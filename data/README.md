# Dataset Organization (`data/`)

This directory contains the image datasets organized according to **Section 3.4** of the **CSC14120 Parallel Programming Midterm Specification**.

## Directory Structure

```text
data/
├── README.md                     # Dataset documentation and directory layout
├── site1_outdoor/                # Site 1: Outdoor Harbor / Boat scene
│   ├── raw/                      # Original unscaled image pair
│   ├── 720p/                     # 1280 x 720 (Small benchmark resolution)
│   ├── 1080p/                    # 1920 x 1080 (Medium benchmark resolution)
│   └── 4k/                       # 3840 x 2160 (Large benchmark resolution)
├── site2_architecture/           # Site 2: Architecture / Urban scene (Budapest)
│   ├── raw/
│   ├── 720p/
│   ├── 1080p/
│   └── 4k/
├── site3_indoor/                 # Site 3: Indoor / Desk & Document scene (Newspaper)
│   ├── raw/
│   ├── 720p/
│   ├── 1080p/
│   └── 4k/
├── challenging/                  # Challenging image pair (repetitive patterns / perspective)
│   ├── left.jpg
│   └── right.jpg
└── outputs/                      # Output directory for stitched panoramas
```

## Running Benchmarks with `./stitch`

```bash
# Multi-Resolution Benchmark on Site 1 (720p, 1080p, 4K)
./stitch data/site1_outdoor/720p/left.jpg  data/site1_outdoor/720p/right.jpg  data/outputs/site1_720p.jpg  --version 0 --runs 5
./stitch data/site1_outdoor/1080p/left.jpg data/site1_outdoor/1080p/right.jpg data/outputs/site1_1080p.jpg --version 0 --runs 5
./stitch data/site1_outdoor/4k/left.jpg    data/site1_outdoor/4k/right.jpg    data/outputs/site1_4k.jpg    --version 0 --runs 5
```
