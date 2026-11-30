#!/usr/bin/env python3
"""Generate a tiny FAKE chest-X-ray-like dataset to smoke-test the training
pipeline end to end (CI / no GPU / before downloading 45 GB of real data).

The images are procedural blobs, NOT medical images. A model trained on them
is useless for real X-rays and must never be used for anything but testing.

    python scripts/make_fake_xray_data.py --out data/fake_xray --n 400
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

LABELS = ["Cardiomegaly", "Effusion", "Nodule"]


def make(rng: random.Random, labels: set[str], size: int = 256) -> Image.Image:
    img = Image.new("L", (size, size), 20)
    d = ImageDraw.Draw(img)
    # two "lungs"
    d.ellipse((30, 40, 120, 220), fill=90)
    d.ellipse((136, 40, 226, 220), fill=90)
    heart = 40 if "Cardiomegaly" in labels else 24
    d.ellipse((128 - heart, 130 - heart // 2, 128 + heart, 130 + heart), fill=170)
    if "Effusion" in labels:
        d.rectangle((136, 185, 226, 220), fill=180)
    if "Nodule" in labels:
        x, y = rng.randint(50, 100), rng.randint(60, 150)
        d.ellipse((x, y, x + 12, y + 12), fill=200)
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)
    arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 8, arr.shape)
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake_xray")
    ap.add_argument("--n", type=int, default=400)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "labels", "patient_id"])
        for i in range(args.n):
            labels = {l for l in LABELS if rng.random() < 0.3}
            name = f"fake_{i:05d}.png"
            make(rng, labels).save(out / "images" / name)
            w.writerow([name, "|".join(sorted(labels)) or "No Finding", f"p{i // 2}"])
    print(f"{args.n} fake images -> {out} (labels: {', '.join(LABELS)})")


if __name__ == "__main__":
    main()
