#!/usr/bin/env python3
"""Downscale a folder of X-ray images once, so training isn't bottlenecked by
decoding 1024x1024 PNGs every epoch. Keeps file names; preserves aspect ratio.

    python scripts/resize_images.py --src data/nih/images --dst data/nih/images_384 --size 384
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image


def resize_one(args):
    src, dst, size = args
    if dst.exists():
        return
    img = Image.open(src)
    img = img.convert("L") if img.mode not in ("L", "I;16") else img
    img.thumbnail((size, size), Image.LANCZOS)
    img.save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    jobs = [(p, dst / p.name, a.size) for p in Path(a.src).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    with ProcessPoolExecutor(a.workers) as ex:
        for i, _ in enumerate(ex.map(resize_one, jobs, chunksize=64)):
            if i % 5000 == 0:
                print(f"{i}/{len(jobs)}")
    print(f"done: {len(jobs)} images -> {dst}")


if __name__ == "__main__":
    main()
