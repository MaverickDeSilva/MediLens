"""Synthetic text-line generator for training MediOCR from scratch.

Real medical documents are private, so the OCR model is first trained on an
unlimited stream of rendered lines that look like lab reports and
prescriptions: realistic test names, numbers, units, ranges, medicine names
and dosing abbreviations, in many fonts, with blur, noise, rotation and JPEG
artefacts. It can later be fine-tuned on a small set of real, locally
labelled lines (see docs/TRAINING.md).
"""

from __future__ import annotations

import io
import os
import random
import string
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import Dataset

from .. import knowledge as kb
from .charset import Charset
from .engine import prepare_line

FONT_DIRS = [
    "/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".fonts"),
    str(Path.home() / ".local/share/fonts"), "/Library/Fonts", "/System/Library/Fonts",
    str(Path.home() / "Library/Fonts"), "C:/Windows/Fonts",
]
_SKIP = ("symbol", "emoji", "wingding", "dingbat", "math", "music", "japanese", "cjk", "noto color", "z003", "d050000l")


@lru_cache(maxsize=1)
def find_fonts(extra_dirs: tuple[str, ...] = ()) -> list[str]:
    out = []
    for d in list(extra_dirs) + FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                if f.lower().endswith((".ttf", ".otf")) and not any(s in f.lower() for s in _SKIP):
                    out.append(os.path.join(root, f))
    return sorted(set(out))


def _num(rng: random.Random, lo: float, hi: float) -> str:
    v = rng.uniform(lo, hi)
    style = rng.random()
    if hi >= 1000 and style < 0.5:
        return f"{int(v):,}"
    if hi >= 100:
        return f"{int(v)}" if style < 0.6 else f"{v:.1f}"
    return f"{v:.1f}" if style < 0.6 else f"{v:.2f}"


def _word(rng: random.Random) -> str:
    syl = ["ka", "ra", "ni", "lo", "me", "sa", "ta", "de", "vi", "an", "el", "son", "per", "ra", "ma", "ri"]
    w = "".join(rng.choice(syl) for _ in range(rng.randint(1, 3)))
    return w.capitalize() if rng.random() < 0.6 else w


def lab_line(rng: random.Random) -> str:
    t = rng.choice(kb.lab_tests())
    name = rng.choice(t["aliases"] + [t["name"]] * 2)
    if rng.random() < 0.4:
        name = name.upper() if len(name) <= 5 else name.title()
    unit = rng.choice(list(t["units"]))
    f, o = t["units"][unit]
    lo, hi = t["range"]["any"]
    lo_u, hi_u = lo * f + o, hi * f + o
    value = _num(rng, max(0, lo_u * 0.5), hi_u * 1.5 + 0.1)
    unit_disp = unit.replace("u", "µ", 1) if unit.startswith("u") and rng.random() < 0.5 else unit
    flag = rng.choice(["", "", "", " H", " L", " *"])
    rng_text = rng.choice([f"{_num(rng, lo_u, lo_u)} - {_num(rng, hi_u, hi_u)}", f"{_num(rng, lo_u, lo_u)}-{_num(rng, hi_u, hi_u)}",
                           f"< {_num(rng, hi_u, hi_u)}", f"({_num(rng, lo_u, lo_u)} - {_num(rng, hi_u, hi_u)})"])
    parts = rng.choice([[name], [name + ":"], [name, value + flag], [value + flag, unit_disp], [rng_text], [name, value + flag, unit_disp]])
    return " ".join(parts)


def rx_line(rng: random.Random) -> str:
    m = rng.choice(kb.medications())
    name = rng.choice(m["aliases"])
    name = name.title() if rng.random() < 0.5 else (name.upper() if rng.random() < 0.3 else name)
    form = rng.choice(["Tab", "Tab.", "Cap", "Cap.", "Syr", "Inj", "T.", "", ""])
    strength = rng.choice(["5", "10", "20", "25", "40", "50", "100", "250", "400", "500", "625", "850", "1000"])
    unit = rng.choice(["mg", "mg", "mg", "mcg", "ml", "g", "IU"])
    freq = rng.choice(["OD", "BD", "TDS", "QID", "nocte", "mane", "SOS", "PRN", "1-0-1", "1-1-1", "0-0-1", "1-0-0", "q8h", "stat"])
    timing = rng.choice(["", "", "pc", "ac", "after meals", "before food", "with food"])
    dur = rng.choice(["", "x 5 days", "x 7d", "5/7", "for 2 weeks", "1/52", "x 3 days", "for 1 month"])
    parts = [form, name, f"{strength}{rng.choice(['', ' '])}{unit}", freq, timing, dur]
    if rng.random() < 0.3:
        parts = [p for p in parts if p][: rng.randint(1, 4)]
    return " ".join(p for p in parts if p)


def misc_line(rng: random.Random) -> str:
    choices = [
        lambda: f"Patient Name: {_word(rng)} {_word(rng)}",
        lambda: f"Age/Sex: {rng.randint(1, 95)} Y / {rng.choice(['M', 'F', 'Male', 'Female'])}",
        lambda: f"Date: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2015, 2026)}",
        lambda: f"Ref. By: Dr. {_word(rng)}",
        lambda: rng.choice(["COMPLETE BLOOD COUNT", "LIPID PROFILE", "LIVER FUNCTION TEST", "RENAL PROFILE",
                            "THYROID PROFILE", "Test Name", "Result", "Units", "Reference Range", "Biological Ref. Interval",
                            "Rx", "Diagnosis:", "Specimen: Blood", "Sample collected on", "End of report", "Signature"]),
        lambda: " ".join(_word(rng) for _ in range(rng.randint(2, 6))),
        lambda: "".join(rng.choice(string.ascii_letters + string.digits + "-/.,:()%") for _ in range(rng.randint(3, 25))),
    ]
    return rng.choice(choices)()


def random_text(rng: random.Random) -> str:
    r = rng.random()
    text = lab_line(rng) if r < 0.45 else rx_line(rng) if r < 0.8 else misc_line(rng)
    return text.strip()[:80] or "Result"


def render_line(text: str, font_path: str, rng: random.Random) -> Image.Image:
    size = rng.randint(18, 44)
    font = ImageFont.truetype(font_path, size)
    x0, y0, x1, y1 = font.getbbox(text)
    pad_x, pad_y = rng.randint(2, 14), rng.randint(2, 10)
    w, h = (x1 - x0) + 2 * pad_x, (y1 - y0) + 2 * pad_y
    bg = rng.randint(185, 255)
    img = Image.new("L", (max(w, 8), max(h, 8)), color=bg)
    ink = rng.randint(0, min(90, bg - 80))
    ImageDraw.Draw(img).text((pad_x - x0, pad_y - y0), text, font=font, fill=ink)
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BILINEAR, expand=True, fillcolor=bg)
    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.5:
        arr = np.asarray(img, dtype=np.float32)
        arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(2, 14), arr.shape)
        img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    if rng.random() < 0.4:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(25, 85))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    return img


class SynthLineDataset(Dataset):
    """Deterministic per index (same idx -> same sample), so a fixed
    validation set is just a different index range."""

    def __init__(self, length: int, seed: int = 0, fonts: list[str] | None = None, charset: Charset | None = None):
        self.length = length
        self.seed = seed
        self.fonts = fonts or find_fonts()
        if not self.fonts:
            raise RuntimeError("No .ttf/.otf fonts found. Pass font paths or install some fonts.")
        self.charset = charset or Charset()

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        rng = random.Random(self.seed * 1_000_003 + idx)
        text = self.charset.normalise(random_text(rng))
        for _ in range(3):
            try:
                img = render_line(text, rng.choice(self.fonts), rng)
                break
            except OSError:
                continue
        x = prepare_line(img)
        return x, torch.tensor(self.charset.encode(text), dtype=torch.long), text


def collate_lines(batch):
    xs, ys, texts = zip(*batch)
    W = max(x.shape[-1] for x in xs)
    images = torch.zeros(len(xs), 1, xs[0].shape[-2], W)
    widths = []
    for i, x in enumerate(xs):
        images[i, :, :, : x.shape[-1]] = x
        widths.append(x.shape[-1] // 4)
    targets = torch.cat(ys)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return images, targets, target_lengths, torch.tensor(widths, dtype=torch.long), list(texts)


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
