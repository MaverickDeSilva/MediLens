"""OCR runtime: page image -> text, using the from-scratch MediOCR model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

from .charset import Charset
from .crnn import load_mediocr
from .segment import clean_page, segment_page

LINE_HEIGHT = 32


def prepare_line(img: Image.Image, height: int = LINE_HEIGHT, max_width: int = 2048) -> torch.Tensor:
    """Grayscale line crop -> (1, H, W) tensor with ink ~1 and paper ~0."""
    g = ImageOps.grayscale(img)
    w, h = g.size
    new_w = int(min(max_width, max(8, round(w * height / max(h, 1)))))
    new_w += (-new_w) % 4
    g = g.resize((new_w, height), Image.BILINEAR)
    arr = 1.0 - np.asarray(g, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def pad_batch(tensors: list[torch.Tensor]) -> torch.Tensor:
    W = max(t.shape[-1] for t in tensors)
    out = torch.zeros(len(tensors), 1, tensors[0].shape[-2], W)
    for i, t in enumerate(tensors):
        out[i, :, :, : t.shape[-1]] = t
    return out


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass
class OCRResult:
    lines: list[OCRLine]

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)

    @property
    def mean_confidence(self) -> float:
        return float(np.mean([l.confidence for l in self.lines])) if self.lines else 0.0


class OCREngine:
    def __init__(self, checkpoint, device: str = "cpu"):
        self.device = device
        self.model, _ = load_mediocr(checkpoint, device)
        self.charset = Charset(self.model.cfg.chars)

    @torch.no_grad()
    def recognise(self, crops: list[Image.Image], batch_size: int = 32) -> list[tuple[str, float]]:
        tensors = [prepare_line(c) for c in crops]
        order = sorted(range(len(tensors)), key=lambda i: tensors[i].shape[-1])
        results: list[tuple[str, float]] = [("", 0.0)] * len(tensors)
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            x = pad_batch([tensors[i] for i in idx]).to(self.device)
            logp = self.model(x)  # (T, B, C)
            probs, best = logp.exp().max(-1)
            for b, i in enumerate(idx):
                T = tensors[i].shape[-1] // 4
                ids = best[:T, b].tolist()
                text = self.charset.decode_greedy(ids)
                p = probs[:T, b]
                mask = best[:T, b] != 0
                conf = float(p[mask].mean()) if mask.any() else 0.0
                results[i] = (text.strip(), conf)
        return results

    def read_page(self, img: Image.Image) -> OCRResult:
        img = ImageOps.exif_transpose(img).convert("L")
        if max(img.size) > 3000:  # very large phone photos: speed up segmentation
            scale = 3000 / max(img.size)
            img = img.resize((int(img.width * scale), int(img.height * scale)), Image.BILINEAR)
        img = Image.fromarray(clean_page(np.asarray(img)))  # the reader sees the cleaned page too
        segs = segment_page(img, clean=False)
        if not segs:
            return OCRResult(lines=[])
        texts = self.recognise([img.crop(s.box) for s in segs])
        lines: dict[int, list] = {}
        for s, (t, c) in zip(segs, texts):
            lines.setdefault(s.line, []).append((s.box, t, c))
        out = []
        for _, cells in sorted(lines.items()):
            cells.sort(key=lambda x: x[0][0])
            text = "  ".join(t for _, t, _ in cells if t)  # double space = column break
            if not text:
                continue
            box = (
                min(b[0] for b, _, _ in cells), min(b[1] for b, _, _ in cells),
                max(b[2] for b, _, _ in cells), max(b[3] for b, _, _ in cells),
            )
            out.append(OCRLine(text, float(np.mean([c for _, _, c in cells])), box))
        return OCRResult(lines=out)
