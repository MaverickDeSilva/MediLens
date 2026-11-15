"""Classical page layout analysis: page image -> text line / cell crops.

1. Otsu binarisation (ink vs paper).
2. Horizontal projection profile -> text line bands.
3. Inside each line, wide horizontal gaps split table columns (lab reports
   are usually tables), so each cell is recognised separately and re-joined
   with a double space, which the report parser treats as a column break.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps


@dataclass
class Segment:
    line: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1


def otsu_threshold(gray: np.ndarray) -> int:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    sum_all = np.dot(np.arange(256), hist)
    w_b = sum_b = 0.0
    best_t, best_var = 127, -1.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b, m_f = sum_b / w_b, (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best_var:
            best_t, best_var = t, var
    return best_t


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end indices of consecutive True runs."""
    padded = np.concatenate([[False], mask, [False]])
    d = np.diff(padded.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def segment_page(img: Image.Image, min_line_height: int = 6, column_gap_factor: float = 1.5) -> list[Segment]:
    gray = np.asarray(ImageOps.grayscale(img))
    ink = gray <= otsu_threshold(gray)
    if ink.mean() > 0.5:  # white text on dark background
        ink = ~ink
    rows = ink.sum(1) > max(1, 0.002 * ink.shape[1])
    segments: list[Segment] = []
    line_no = 0
    for y0, y1 in _runs(rows):
        if y1 - y0 < min_line_height:
            continue
        band = ink[y0:y1]
        cols = band.sum(0) > 0
        pieces = _runs(cols)
        if not pieces:
            continue
        h = y1 - y0
        # Merge pieces separated by normal word spacing; split on wide gaps.
        merged = [list(pieces[0])]
        for a, b in pieces[1:]:
            if a - merged[-1][1] <= column_gap_factor * h:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        pad = max(2, h // 6)
        for a, b in merged:
            segments.append(
                Segment(
                    line_no,
                    (max(0, a - pad), max(0, y0 - pad), min(ink.shape[1], b + pad), min(ink.shape[0], y1 + pad)),
                )
            )
        line_no += 1
    return segments
