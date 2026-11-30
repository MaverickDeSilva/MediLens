#!/usr/bin/env python3
"""Check a MediOCR checkpoint (and the page clean-up around it) against the
kinds of damage real phone photos have: blur, JPEG, noise, low resolution,
tilt, shadows, a table around the page, boxed tables, inverted colours.

For each condition it reads the demo lab report and prescription and reports
the character error rate, and for the lab report how many of the 11 values
the app would show correctly (a wrong number is worse than a missing one).

    python scripts/evaluate_ocr.py --ckpt checkpoints/ocr/best.pt

The demo documents are clean renders, so this measures robustness, not
accuracy on real scans: test on your own (consented) photos as well.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medilens.analysis.lab_report import analyse_lab_text  # noqa: E402
from medilens.ocr.engine import OCREngine  # noqa: E402
from medilens.ocr.segment import segment_page  # noqa: E402
from medilens.ocr.synth import edit_distance  # noqa: E402

LAB_VALUES = {"hemoglobin": 10.9, "wbc": 7800, "platelets": 1.2, "mcv": 74, "fbs": 118, "hba1c": 6.1,
              "ldl": 168, "hdl": 44, "creatinine": 0.9, "tsh": 6.8, "vitamin_d": 14}


def _arr(im: Image.Image) -> np.ndarray:
    return np.asarray(im, dtype=np.float32)


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _jpeg(im: Image.Image, q: int) -> Image.Image:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue()))


def _boxed(im: Image.Image) -> Image.Image:
    """Rules between the rows and a border around them, as many lab reports print."""
    lines = sorted({(s.box[1], s.box[3]) for s in segment_page(im)})
    gaps = [(a[1] + b[0]) // 2 for a, b in zip(lines, lines[1:])]
    if len(gaps) < 2:
        return im
    out = im.copy()
    d = ImageDraw.Draw(out)
    top, bottom, x0, x1 = gaps[0], lines[-1][1] + 6, 4, im.width - 5
    for y in gaps + [bottom]:
        d.line((x0, y, x1, y), fill=0, width=2)
    for x in (x0, x1):
        d.line((x, top, x, bottom), fill=0, width=2)
    return out


def conditions(base: Image.Image) -> dict[str, Image.Image]:
    rng = np.random.default_rng(0)
    a = _arr(base)
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]

    def on_table(level: int, frac: float = 1.0) -> Image.Image:
        W, H = int(w / frac) + 200, int(h / frac) + 200
        t = Image.new("L", (W, H), level)
        t.paste(base, (100, 100))
        return t

    half = a.copy()
    half[:, : w // 2] *= 0.45
    return {
        "clean": base,
        "blur": base.filter(ImageFilter.GaussianBlur(1.0)),
        "jpeg quality 25": _jpeg(base, 25),
        "noise": _img(a + rng.normal(0, 15, a.shape)),
        "60% resolution": base.resize((int(w * .6), int(h * .6)), Image.BILINEAR),
        "4x resolution (phone photo)": base.resize((w * 4, h * 4), Image.BICUBIC),
        "tilted 1 degree": base.rotate(1.0, fillcolor=255, expand=True),
        "faint + soft shadow": _img(_arr(ImageEnhance.Contrast(base).enhance(0.5)) * np.linspace(1, .65, w)[None]),
        "sharp shadow (half page)": _img(half),
        "corner shadow": _img(np.where(xx + yy < (h + w) * .4, a * .5, a)),
        "page on dark table": on_table(45),
        "page on grey table": on_table(140),
        "small page in big photo": on_table(70, 0.55),
        "white on black": ImageOps.invert(base),
        "boxed table": _boxed(base),
        "blur + jpeg + noise + shadow": _jpeg(_img(_arr(base.filter(ImageFilter.GaussianBlur(.7)))
                                                   * np.linspace(1, .65, w)[None] + rng.normal(0, 8, a.shape)), 40),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a = ap.parse_args()
    eng = OCREngine(a.ckpt)
    lab = Image.open(ROOT / "examples/demo_lab_report.png").convert("L")
    rx = Image.open(ROOT / "examples/demo_prescription.png").convert("L")
    truth = {k: " ".join((ROOT / f"examples/demo_{k}.txt").read_text(encoding="utf-8").split()) for k in ("lab_report", "prescription")}
    expected = analyse_lab_text((ROOT / "examples/demo_lab_report.txt").read_text(encoding="utf-8"))
    want = {r.test_id: r.value for r in expected.results}
    assert len(want) == len(LAB_VALUES)

    print(f"{'condition':30s} {'report CER':>10s} {'values right':>12s} {'values WRONG':>12s} {'Rx CER':>8s}")
    tot_right = tot_wrong = 0
    rx_conds = conditions(rx)
    for name, im in conditions(lab).items():
        text = eng.read_page(im).text
        cer = edit_distance(" ".join(text.split()), truth["lab_report"]) / len(truth["lab_report"])
        got = {r.test_id: r.value for r in analyse_lab_text(text).results}
        right = sum(abs(got[k] - v) < 1e-6 for k, v in want.items() if k in got)
        wrong = sum(abs(got[k] - v) > 1e-6 for k, v in want.items() if k in got)
        tot_right, tot_wrong = tot_right + right, tot_wrong + wrong
        rx_text = eng.read_page(rx_conds[name]).text
        rx_cer = edit_distance(" ".join(rx_text.split()), truth["prescription"]) / len(truth["prescription"])
        print(f"{name:30s} {cer:10.2%} {right:9d}/{len(want)} {wrong:12d} {rx_cer:8.2%}")
    n = len(want) * len(rx_conds)
    print(f"\nlab values read correctly: {tot_right}/{n}; read WRONG (shown with a wrong number): {tot_wrong}")


if __name__ == "__main__":
    main()
