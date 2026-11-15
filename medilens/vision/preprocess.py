"""Image loading, normalisation and augmentation for X-rays (no torchvision)."""

from __future__ import annotations

import io
import random

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps

MEAN, STD = 0.5, 0.25


def load_image(data: bytes | str) -> Image.Image:
    img = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
    img = ImageOps.exif_transpose(img)
    return img


def to_gray(img: Image.Image) -> Image.Image:
    if img.mode in ("I;16", "I;16B", "I"):
        arr = np.asarray(img).astype(np.float32)
        lo, hi = np.percentile(arr, [0.5, 99.5])
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        return Image.fromarray(arr.astype(np.uint8))
    return img.convert("L")


def looks_like_xray(img: Image.Image) -> tuple[bool, str]:
    """Cheap sanity check so we do not run the X-ray model on, e.g., a selfie."""
    if min(img.size) < 128:
        return False, "Image is too small to analyse (needs at least 128 px)."
    rgb = np.asarray(img.convert("RGB").resize((128, 128))).astype(np.float32)
    colourfulness = np.abs(rgb[..., 0] - rgb[..., 1]).mean() + np.abs(rgb[..., 1] - rgb[..., 2]).mean()
    if colourfulness > 12:
        return False, "This looks like a colour photo, not an X-ray film."
    return True, ""


def square_resize(img: Image.Image, size: int) -> Image.Image:
    img = ImageOps.pad(img, (max(img.size),) * 2, color=0)  # letterbox, keep anatomy unclipped
    return img.resize((size, size), Image.BILINEAR)


def to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy((arr - MEAN) / STD)[None]  # (1, H, W)


def preprocess(img: Image.Image, size: int) -> torch.Tensor:
    return to_tensor(square_resize(to_gray(img), size))


def augment(img: Image.Image, size: int, rng: random.Random) -> torch.Tensor:
    """Mild, anatomy-preserving augmentation. No horizontal flips: left/right
    matters in chest films (heart position, side of an effusion)."""
    img = to_gray(img)
    w, h = img.size
    scale = rng.uniform(0.85, 1.0)
    cw, ch = int(w * scale), int(h * scale)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
    img = img.crop((x0, y0, x0 + cw, y0 + ch))
    img = img.rotate(rng.uniform(-7, 7), resample=Image.BILINEAR, fillcolor=0)
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.15))
    return to_tensor(square_resize(img, size))
