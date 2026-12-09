#!/usr/bin/env python3
"""Generate small PPM test images that expose boundary and band-split bugs.
Usage: python3 tests/make_test_images.py   (writes tests/images/*.ppm)"""
import os
import sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "images")
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(4420)          # fixed seed -> same images every time


def save_ppm(name, rgb):
    h, w, _ = rgb.shape
    with open(os.path.join(out, name), "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode())      # PPM header: magic, size, max value
        f.write(rgb.astype(np.uint8).tobytes())       # then raw RGB bytes


def random_img(w, h):
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def gradient(w, h):
    x = np.linspace(0, 255, w)[None, :].repeat(h, 0)
    y = np.linspace(0, 255, h)[:, None].repeat(w, 1)
    return np.stack([x, y, (x + y) / 2], axis=2)


def checker(w, h, cell=4):
    yy, xx = np.indices((h, w))
    v = (((xx // cell) + (yy // cell)) % 2) * 255
    return np.stack([v, v, v], axis=2)


cases = {
    "tiny_1x1.ppm": random_img(1, 1),
    "tiny_2x2.ppm": random_img(2, 2),
    "tiny_3x3.ppm": random_img(3, 3),
    "odd_7x5.ppm": random_img(7, 5),
    "odd_33x17.ppm": random_img(33, 17),
    "rows37_64x37.ppm": random_img(64, 37),
    "rows5_40x5.ppm": random_img(40, 5),
    "gradient_129x67.ppm": gradient(129, 67),
    "checker_64x48.ppm": checker(64, 48),
    "random_3840x2160.ppm": random_img(3840, 2160),
}
for name, img in cases.items():
    save_ppm(name, img)
    print("wrote", os.path.join(out, name))
