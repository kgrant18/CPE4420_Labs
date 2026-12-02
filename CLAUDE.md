# CLAUDE.md — CPE 4420 Grayscale + Sobel Project (Raspberry Pi 3B+)

## Who I am and how to help
- Kevin Grant, Cal Poly Computer Engineering (4th year) + M.S. CS. Partner: **Noah Tran**.
- Course: **CPE 4420, High Performance Embedded Systems**.
- My main language is **C**; I'm not very familiar with C++/OOP. Explain C++ (OpenCV, `std::thread`) when it comes up; prefer C-style code and NEON intrinsics (`<arm_neon.h>`).
- Act as a **tutor**: explain the *why*, check my numbers and reasoning, push back on weak hypotheses, and don't just hand me finished work. When I ask for something simple, explain it simply first, then map it to the real terms.
- Don't treat any AI claim of correctness or performance as evidence — the course requires measured proof.

## Hardware and software (all measurements must come from the Pi, not my laptop)
| Item | Value |
|---|---|
| Board | Raspberry Pi 3 Model B+ Rev 1.4 (hostname `kevgar`, user `kevin`) |
| CPU | 4× Arm Cortex-A53 r0p4, in-order, dual-issue, 600–1400 MHz (max IPC 2) |
| Caches | 32 KiB L1D + 32 KiB L1I per core; 512 KiB shared L2; one LPDDR2 interface |
| OS / kernel | Debian 13 (trixie), **aarch64** (64-bit → NEON/ASIMD available), kernel 6.18.60+rpt-rpi-v8 |
| Compiler / perf | g++ (Debian 14.2.0-19) 14.2.0 / perf 6.18.60 |
| Governor | `ondemand` (first run after idle is slow — always warm up) |
| `perf_event_paranoid` | default 2 (see perf pitfalls below) |

**Thermal:** the 3B+ **soft temperature limit is 60 °C** (`get_throttled` bit `0x8` / history `0x80000`), which drops the clock to ~1.2 GHz. Lab 7 hit `0x80008` on a bare board. Use real cooling, a proper **5.1 V / 2.5 A wall supply** (not laptop USB → undervoltage `0x50005`), reboot to clear history bits, and keep the setup fixed for a whole experiment.

## Repository
- GitHub: `kgrant18/CPE4420_Labs`, working branch `lab7` (Noah's old commit preserved on `pi-backup`). Edit on **one** machine; always `git pull` first. Use `tmux` on the Pi for long runs.
- Key files:
  - `sobel_original.cpp` — **reference**: two-pass (full-frame gray image, then separate Sobel pass), scalar, calls `cv::Mat::ptr()` per pixel.
  - `streamingSobel.cpp` — **optimized** (measured): fused grayscale+Sobel with 3 rotating row buffers per thread; rows split into N contiguous bands, each band recomputes 2 halo rows; `std::thread` **created and joined every frame**.
  - `sobel_filter.h` — shared declarations (`Workspace`, `RowBuffers`, etc.).
  - `Makefile`, `run.sh` (= `run_block.sh`, thermal-checked perf blocks), `compare.py` (pixel-by-pixel diff vs. reference).
  - (`sobel_filter.cpp` is stale Lab 6 code — not the measured version.)
- Build flags (both executables): `-O3 -pthread -Wall -Wextra $(pkg-config --cflags opencv4)`, link `$(pkg-config --libs opencv4)`.

## Algorithm / output definition (must stay bit-exact)
- Gray: `(54*R + 183*G + 19*B) >> 8` (fixed-point BT.709), input is interleaved **BGR** (`cv::Vec3b`).
- Sobel: `Gx = -p00 + p02 - 2p10 + 2p12 - p20 + p22`, `Gy = p00 + 2p01 + p02 - p20 - 2p21 - p22`, `mag = |Gx| + |Gy|` clamped to 255.
- Border pixels (row 0, last row, col 0, last col) = **0** (output `cv::Mat::zeros`, allocated once).
- Output index: the 3×3 window centered on row `y` writes `out.ptr(y)` (an old off-by-one wrote `y-1`).

## Benchmark mode (current)
```
./sobel_optimized --threads N --iterations K [--input frame.ppm] [--dump] [--save-frame out.ppm]
./original --iterations K [--input frame.ppm] [--dump]
```
- Loads one frame **before** timing via `loadFrame()` (reads a pre-extracted lossless `frame.ppm`; falls back to video decode for non-.ppm input). Create it once: `./sobel_optimized --input 4k_video.mp4 --save-frame frame.ppm`.
- Workspace (output + per-thread row buffers) allocated once; loop does only grayscale+Sobel (+ thread create/join); checksum + one print line after the loop: `config=… threads=… iterations=… checksum=… loop_ms=… ms_per_frame=…`.
- `--dump` writes the output image for correctness only; never during perf runs.
- **Checksum bug to fix:** my Lab 7 FNV-1a used offset basis `1469598103934665603` (missing a digit). The correct value is **`14695981039346656037ULL`**. Switch to the course-provided `checksum()` (requires `CV_8UC1`); all checksum values will change.

## Lab 7 findings (perf counters) — the basis for the final project
Lab 7 numbers: one 4K frame from `4k_video.mp4` (not yet Big Buck Bunny), 140 iterations, `perf stat -r 5`, means.

| Config | ms/frame | Speedup vs 1T | Cycles/frame (M) | Instr/frame (M) | IPC | Eff. CPUs | Ctx sw/run | Migr/run |
|---|---|---|---|---|---|---|---|---|
| original (two-pass) | 370.96 | — | 529.75 | 568.36 | 1.07 | — | — | — |
| optimized 1T | 44.58 | 1.00× | 75.96 | 39.51 | 0.52 | 0.966 | 217 | 0 |
| optimized 2T | 25.05 | 1.78× | 82.36 | 39.52 | 0.48 | 1.649 | 461 | 0 |
| optimized 4T (best) | 17.84 | 2.50× | 105.19 | 39.54 | 0.38 | 2.636 | 1,276 | 35 |
| optimized 8T | ~20.5 (rounded; re-check) | ~2.17× | 103.21 | 39.59 | 0.38 | 2.491 | 2,350 | 538 |

Single-thread: L1D refs/frame 225.82 M → 17.72 M; L1D misses/frame 630,396 → 671,690; miss rate 0.28% → 3.79%.

Interpretation (already argued in the Lab 7 report):
- The 8.3× single-thread gain came mainly from **compiler auto-vectorization**, not memory locality: instructions/frame −93% (68.5 → ~4.8 instr/pixel), L1D refs −92%, L1D misses ~flat. Same `-O3` for both; the reference's per-pixel `ptr()` calls + `unsigned char*` aliasing block hoisting/vectorization. My original "memory locality" hypothesis was rejected.
- Thread scaling: instructions flat (same work split), but cycles/frame +38% at 4T and IPC 0.52 → 0.38 ⇒ cores stall on a **shared resource** (L2 / LPDDR2) — counters can't prove which.
- 8T: more context switches/migrations, slower, lower effective CPUs ⇒ consistent with oversubscription; direct switch cost (~10 ms/run) is far below the ~370–420 ms lost, so likely indirect (load imbalance at per-frame join, migrations).
- Context switches/frame: 1.6 (1T), 3.3 (2T), 9.1 (4T), 16.8 (8T) — attributed to per-frame thread create/join.
- Memory floor estimate: ~33 MB moved per frame (24.9 MB BGR read + 8.3 MB written); 4T ≈ 1.9 GB/s, likely near the Pi 3B+'s practical bandwidth.

## perf / measurement pitfalls learned
- `cache-references` / `cache-misses` on ARMv8 = **L1D_CACHE / L1D_CACHE_REFILL** (L1 data, not LLC).
- With `perf_event_paranoid=2`, perf silently counts software events as `:u` → **context-switches/migrations read 0**. For Set C use `sudo sysctl kernel.perf_event_paranoid=1`, then restore to 2. Never run the benchmark itself with sudo.
- `task-clock` prints in **nanoseconds** in this perf version (no "msec"); effective CPUs = task-clock / elapsed.
- **Process scope:** perf counts the whole process. Startup still costs ~1.75 s / ~2.3 G cycles per run — 85% in the dynamic linker resolving **272 shared libraries** pulled in by OpenCV imgcodecs/videoio. This inflates per-frame counts of fast configs (~20% of 1T cycles, ~40% of 4T elapsed) and dilutes effective CPUs. Use `loop_ms` for time. Fix if time allows: link only `opencv_core` and read/write PPM/PGM manually, or subtract matched `--iterations 1` runs.
- Earlier, video decode at startup cost ~4.1 G cycles (≈⅓ of 1T cycles) → replaced by the PPM loader.
- Counter sets used: A `cycles:u,instructions:u`; B `cache-references:u,cache-misses:u`; C `task-clock,context-switches,cpu-migrations,page-faults`. ≤2 hardware events per command → no multiplexing on the A53.
- Protocol: idle/cool to within 5 °C of baseline, check `vcgencmd measure_temp` + `get_throttled`, warm-up run, `perf stat -r 5`, check again; discard any block with a current bit or a new history bit. Keep raw output unedited.

## Final project (due Fri Dec 11, 2026)
Requirements (summary): correct reference; ≥2 **major architectural changes** (must change how data is organized or work is divided — flags, thread count, constants, and overclocking do **not** count); cover **both** memory/data movement **and** parallelism; final recommended version; benchmark mode (as above) + a normal mode producing an inspectable image; correctness tests with the course checksum on an ordinary image + small test images (odd sizes, rows not divisible by thread count); ≥5 runs per result reporting **median and range**, speedup vs. reference, perf counters (cycles, instructions, task-clock, cache refs/misses; note unsupported events); runs ≥2 s, warm-up, thermal watch; **final FPS on the full 4K60 Big Buck Bunny video** (≥5 min or whole video, decode included); report ~4–6 pages answering: final FPS, what changed and why, correctness, fair comparison, time/speedup/counters, recommendation + tradeoffs, a **rejected idea**; demo; individual half-page reflections. Generative AI allowed if disclosed and understood.

Schedule: proposal due **Tue Nov 17** (submitted); design checkpoint week of **Nov 30** (working code for both changes, correctness, preliminary data); final **Dec 11**.

### Baselines
- **Reference** (correctness oracle + headline "speedup vs. reference"): two-pass `sobel_original`, 1 thread.
- **Starting point** (what each new change is compared against): Lab 7 fused streaming with per-frame threads, at the same thread count. Each step is judged vs. the previous version; the final is also reported vs. the reference.
- Re-measure both on a **Big Buck Bunny** frame with the course checksum, median + range.

### Change 1 — Persistent worker threads (parallelism)
Create N workers once; each frame the main thread publishes the frame + a generation counter; workers process their band with their own preallocated row buffers and signal completion (barrier / condition variable); join once at exit.
Hypothesis: context switches/frame drop to ~the sync minimum; time/frame at 4T improves only a few percent (thread create/join costs fractions of a ms vs ~17.8 ms/frame), larger at 8T; if 4T doesn't improve, memory contention is the limit. Counters: context-switches, cpu-migrations, task-clock, cycles, instructions.

### Change 2 — Explicit NEON SIMD kernel + data layout (memory/data movement)
- `vld3q_u8` de-interleaves 16 BGR pixels into B/G/R vectors; compute in **16-bit lanes** (8 px/vector; Sobel max |Gx|+|Gy| = 4080 fits) instead of possible 32-bit `int` lanes; saturating narrow to clamp; 16-byte-aligned, padded row buffers; optional software prefetch of upcoming rows / non-temporal output stores.
- **Separable Sobel** (bit-exact): per column `vs[x] = p0 + 2p1 + p2`, `vd[x] = p0 - p2`; then `Gx = vs[x+1] - vs[x-1]`, `Gy = vd[x-1] + 2vd[x] + vd[x+1]`. Cuts gray loads 9 → 3 per pixel and roughly halves the arithmetic. Store `vs`/`vd` as 16-bit arrays (~7.5 KB each, fits L1 with the gray rows) or keep them in registers using `vextq`.
- Build order: separable version in plain C first (verify checksum, measure), then NEON (measure again) to separate "less work" from "explicit SIMD".
- Hypothesis: instructions and L1D refs/frame drop; L1D misses ~unchanged (same data streamed); clear speedup at 1T, smaller at 4T because the 4T version is already near the shared-memory limit. Counters: cycles, instructions, IPC, cache refs/misses, plus A53 `l2d_cache_refill` / `bus_access` if `perf list` shows them. Control experiment: a plain read-24.9 MB/write-8.3 MB loop at 1T/4T to measure the memory floor.

### Other ideas
- **Optional:** overclocking (`arm_freq`) on the final version only — stock vs. OC on the same Pi, labeled separately, with settings, cooling, temps, throttling, and stability logged. Not an architectural change.
- Candidates for the "rejected idea" / future work: overlapping video decode with processing (4K software decode on the 3B+ likely dominates end-to-end FPS), cache-sized tiles, thread pinning (4T has only ~35 migrations/run, so little to gain).

### Proposed work split (confirm with Noah)
- Kevin: persistent thread pool; benchmark mode and perf/thermal scripts.
- Noah: NEON SIMD kernel; small test images and comparison tool.
- Both: re-baselining on Big Buck Bunny, video mode for final FPS, integration, report.

## Open items
- [ ] Switch to the course checksum function; re-run correctness on BBB frame + small test images.
- [ ] Re-baseline reference and starting point on a Big Buck Bunny frame (median + range).
- [ ] Get the precise 8T time from the Lab 7 raw files.
- [ ] Implement persistent pool; implement separable C version, then NEON.
- [ ] Video mode for final FPS; measure decode-only time.