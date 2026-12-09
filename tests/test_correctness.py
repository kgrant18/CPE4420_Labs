#!/usr/bin/env python3
"""Correctness gate: ./sobel_optimized at every thread count must print the same
checksum as ./original on every test image. On a mismatch, compare.py reports
the max pixel difference, how many pixels differ, and where.
Run from the repo root:  python3 tests/test_correctness.py [image.ppm ...]"""
import glob
import os
import re
import subprocess
import sys

THREADS = [1, 2, 3, 4, 8]
MODES = [[], ["--pool"]]
KERNELS = ["direct", "separable", "neon"]


def run(cmd):
    """Run one command and return its checksum (exit if it failed)."""
    res = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"checksum=([0-9a-f]+)", res.stdout)
    if res.returncode != 0 or not m:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{res.stdout}{res.stderr}")
    return m.group(1)


def reference(image, dump=False):
    return run(["./original", "--iterations", "1", "--input", image] + (["--dump"] if dump else []))


def optimized(image, t, mode, dump=False):
    return run(["./sobel_optimized", "--threads", str(t), "--iterations", "1", "--input", image, "--kernel", kernel]
               + mode + (["--dump"] if dump else []))


images = sys.argv[1:] or sorted(glob.glob("tests/images/*.ppm")) + (["frame.ppm"] if os.path.exists("frame.ppm") else [])
failures = 0

for image in images:
    ref = reference(image)
    print(f"{os.path.basename(image):24s} reference {ref}")
    for kernel in KERNELS: 
        for mode in MODES:
            name = f"{kernel}/{'pool' if mode else 'per-frame'}"
            for t in THREADS:
                got = optimized(image, t, mode)
                ok = (got == ref)
                print(f"    optimized {t}T  {got}  {'PASS' if ok else 'FAIL'}")
                if not ok:
                    failures += 1
                    reference(image, dump=True)                 # writes out_original.png
                    optimized(image, t, mode, dump=True)              # writes out_optimized_<t>t.png
                    subprocess.run([sys.executable, "compare.py", "out_original.png", f"out_optimized_{t}t.png"])

print("\nALL PASS" if failures == 0 else f"\n{failures} FAILURE(S)")
sys.exit(1 if failures else 0)
