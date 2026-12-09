# Grayscale + Sobel Edge Detection on a Raspberry Pi 3B+

Course project for **CPE 4420: High Performance Embedded Systems** (Cal Poly).
Authors: Kevin Grant and Noah Tran.

The program reads 4K video frames, converts each to grayscale, and runs a Sobel edge filter. The repo holds a slow reference version and an optimized version, plus the tests and measurements used to compare them on a Raspberry Pi 3B+ (4× Cortex-A53, aarch64).

## What it computes

1. **Grayscale** from interleaved BGR: `(54*R + 183*G + 19*B) >> 8`.
2. **Sobel**: `|Gx| + |Gy|`, clamped to 255, using the standard 3×3 kernels.
3. **Borders** (first/last row and column) are 0.

Every version produces a **bit-identical** result, checked by a checksum.

## Programs

| Binary | Source | What it is |
|---|---|---|
| `original` | `sobel_original.cpp` | Reference. Two passes (full gray image, then Sobel), scalar, one thread. |
| `sobel_optimized` | `streamingSobel.cpp` | Fused grayscale + Sobel using three rotating row buffers per thread. Rows are split into bands across threads. |

`sobel_optimized` options:

- `--threads N`: number of worker threads.
- `--pool`: keep persistent worker threads (synchronized with barriers) instead of creating and joining threads every frame.
- `--kernel direct|separable|neon`: scalar, separable scalar, or ARM NEON SIMD.
- `--prefetch N`: prefetch N rows ahead (`neon` only).

## Build

Needs g++, `pkg-config`, and the OpenCV 4 development package. NEON requires an aarch64 machine such as the Pi.

```bash
make          # builds ./original and ./sobel_optimized
make clean
```

## Run

Frames and videos are not in the repo (`*.mp4` and `*.ppm` are git-ignored).

```bash
# Extract one frame once, so decoding is not timed
./sobel_optimized --input 4k_video.mp4 --save-frame frame.ppm

# Benchmark one frame (prints config, checksum, loop_ms, ms_per_frame)
./original --input frame.ppm --iterations 1
./sobel_optimized --input frame.ppm --threads 4 --iterations 120 --pool --kernel neon

# Add --dump to write the output image (correctness checks only, not timing runs)

# Whole video, end-to-end FPS (decode included)
./sobel_optimized --video 4k_video.mp4 --threads 4 --pool --kernel neon --seconds 300
./sobel_optimized --video 4k_video.mp4 --threads 4 --decode-only --seconds 300
```

## Test correctness

```bash
python3 tests/make_test_images.py     # small odd-sized images (and one random 4K image) into tests/images/
python3 tests/test_correctness.py     # every kernel/thread-count/mode vs ./original
python3 compare.py ref.png test.png   # pixel-by-pixel diff of two output images
```

`test_correctness.py` checks 1, 2, 3, 4 and 8 threads, per-frame and pooled threads, and all three kernels against the reference checksum, on each test image (and `frame.ppm` if present).

## Results

Raw `perf stat` output is kept unedited under `results/`:

| Folder | Contents |
|---|---|
| `results/lab7_results/` | Lab 7: reference vs. optimized at 1, 2, 4 and 8 threads (cycles, instructions, cache, OS activity). |
| `results/final_results/T1/` | Change 1: per-frame threads vs. persistent pool at 1, 2, 4 and 8 threads. |
| `results/final_results/T2/` | Change 2: `direct`, `separable` and `neon` kernels at several thread counts, and NEON prefetch of 0, 1, 2 and 4 rows at 1 and 4 threads. |
| `results/final_results/final_fps/` | Full 4K video, 4 threads, 300 s runs. |

Full-video throughput (from `final_fps/`):

| Run | FPS | Decode ms/frame | Process ms/frame |
|---|---|---|---|
| Decode only | 6.43 | 155.4 | n/a |
| `direct` kernel, pool | 5.21 | 163.0 | 29.0 |
| `neon` kernel, pool | 5.65 | 151.6 | 25.4 |

Decoding the 4K video takes far longer than filtering a frame, so end-to-end FPS is limited mostly by decode.

`run.sh` wraps `perf stat -r 5` for a single configuration (edit the variables at the top) and logs temperature and throttling flags before and after.

## Other files

- `sobel_filter.h`: shared declarations.
- `memory_experiment.cpp`: times row-major vs. column-major traversal of a 10,000 × 10,000 array.
- `sobel_filter.cpp`, `streamingSobelBaseline.cpp`: earlier versions kept for reference; the Makefile does not build them.
- `sobel_03.txt`, `sobel_0O.txt`, `sobel_03_vector.txt`: `objdump` disassembly listings used to compare compiler optimization levels.
