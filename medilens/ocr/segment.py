"""Classical page layout analysis: page image -> text line / cell crops.

0. Clean-up (``clean_page``): lighting normalisation, so shadows and uneven
   phone-camera lighting do not swamp the threshold, then removal of table
   borders and other ruling lines, which would glue lines and columns together.
1. Otsu binarisation (ink vs paper).
2. Horizontal projection profile -> text line bands.
3. Inside each line, wide horizontal gaps split table columns (lab reports
   are usually tables), so each cell is recognised separately and re-joined
   with a double space, which the report parser treats as a column break.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter, ImageOps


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


# ----------------------------------------------------------------- lighting
def _rect_max(a: np.ndarray, dy: tuple[int, int], dx: tuple[int, int]) -> np.ndarray:
    """Max of `a` over the window [y+dy0, y+dy1] x [x+dx0, x+dx1] (edges replicated)."""
    r = max(abs(v) for v in dy + dx)
    p = np.pad(a, r, mode="edge")
    H, W = a.shape
    rows = np.max([p[:, r + i : r + i + W] for i in range(dx[0], dx[1] + 1)], axis=0)
    return np.max([rows[r + j : r + j + H] for j in range(dy[0], dy[1] + 1)], axis=0)


def light_on_dark(gray: np.ndarray) -> bool:
    """Light text on a dark background? Then the bright pixels are only thin
    strokes, so no coarse block of the image is mostly bright. (A page
    photographed on a dark table is the opposite: one big bright block.)"""
    gray = gray.astype(np.uint8)
    t = otsu_threshold(gray)
    if (gray > t).mean() >= 0.5:
        return False
    h, w = gray.shape
    k = max(1, max(h, w) // 32)
    cells = np.asarray(Image.fromarray(gray).resize((max(1, w // k), max(1, h // k)), Image.BOX))
    return bool((cells > t).mean() < 0.02)


def normalise_lighting(gray: np.ndarray, radius: int = 4) -> np.ndarray:
    """Grayscale page -> dark ink on evenly white paper.

    The page is divided by an estimate of the paper brightness around each
    point, which removes shadows, vignetting and colour casts. The estimate is
    the brightest spot nearby (text is thin, so that is the paper next to it),
    looked for separately in the four quadrants around the point, keeping the
    darkest of the four: whatever the angle of a sharp shadow edge, or of the
    edge of the table under a photographed page, one quadrant lies entirely on
    the point's own side of it. Light text on a dark background is inverted first.
    """
    g = gray.astype(np.float32)
    if light_on_dark(gray):
        g = 255.0 - g
    h, w = g.shape
    scale = max(1, max(h, w) // 128)
    small = np.asarray(Image.fromarray(g.astype(np.uint8)).resize((max(1, w // scale), max(1, h // scale)), Image.BOX),
                       dtype=np.float32)
    r = radius
    paper = np.minimum.reduce([_rect_max(small, dy, dx) for dy in ((-r, 0), (0, r)) for dx in ((-r, 0), (0, r))])
    paper = np.asarray(Image.fromarray(paper.astype(np.uint8)).resize((w, h), Image.BILINEAR), dtype=np.float32)
    out = np.clip(g / np.maximum(paper, 1.0), 0.0, 1.0)
    ink = np.percentile(out, 1)  # darkest ink -> black, so faint photos keep their contrast
    if ink < 0.95:
        out = np.clip((out - ink) / (1.0 - ink), 0.0, 1.0)
    return (out * 255).astype(np.uint8)


# -------------------------------------------------------------------- rules
def _long_runs(mask: np.ndarray, factor: float = 3.0) -> np.ndarray:
    """Pixels in vertical runs much longer than a character is tall
    (table borders, underlines, the edge of a shadow)."""
    H, W = mask.shape
    d = np.diff(np.pad(mask, ((1, 1), (0, 0))).astype(np.int8), axis=0).T  # (W, H+1): runs ordered per column
    sc, sr = np.nonzero(d == 1)
    _, er = np.nonzero(d == -1)
    if len(sc) < 20:
        return np.zeros_like(mask)
    lengths = er - sr
    keep = lengths >= max(8, factor * np.percentile(lengths, 95))
    marks = np.zeros((W, H + 1), np.int32)
    np.add.at(marks, (sc[keep], sr[keep]), 1)
    np.add.at(marks, (sc[keep], er[keep]), -1)
    return (np.cumsum(marks, axis=1)[:, :H] > 0).T


def rule_mask(ink: np.ndarray) -> np.ndarray:
    """Long straight ink runs, horizontal or vertical: never text."""
    return _long_runs(ink) | _long_runs(ink.T).T


def binarise(gray: np.ndarray) -> np.ndarray:
    ink = gray <= otsu_threshold(gray)
    return ~ink if ink.mean() > 0.5 else ink  # white text on dark background


def clean_page(gray: np.ndarray) -> np.ndarray:
    """Grayscale page -> evenly lit page with ruling lines painted out.
    Both the line finder and the text reader work on this."""
    g = normalise_lighting(gray)
    rules = rule_mask(binarise(g))
    if rules.any():
        rules = np.asarray(Image.fromarray(rules.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))) > 0
        g = g.copy()
        g[rules] = 255  # including the anti-aliased fringe
    return g


# ------------------------------------------------------------------- layout
def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end indices of consecutive True runs."""
    padded = np.concatenate([[False], mask, [False]])
    d = np.diff(padded.astype(np.int8))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def _line_bands(rows: np.ndarray, min_line_height: int) -> list[tuple[int, int]]:
    """Text line bands from the row profile. A hairline gap (where a rule
    through the text was painted out) does not split a line."""
    runs = _runs(rows)
    if not runs:
        return []
    typical = float(np.median([b - a for a, b in runs if b - a >= min_line_height] or [min_line_height]))
    bands = [list(runs[0])]
    for a, b in runs[1:]:
        if a - bands[-1][1] <= max(1, round(0.12 * typical)):
            bands[-1][1] = b
        else:
            bands.append([a, b])
    return [(a, b) for a, b in bands if b - a >= min_line_height]


def segment_page(img: Image.Image, min_line_height: int = 6, column_gap_factor: float = 1.5,
                 clean: bool = True) -> list[Segment]:
    gray = np.asarray(ImageOps.grayscale(img))
    if clean:
        gray = clean_page(gray)
    ink = binarise(gray)
    ink &= ~rule_mask(ink)
    rows = ink.sum(1) > max(1, 0.002 * ink.shape[1])
    segments: list[Segment] = []
    line_no = 0
    for y0, y1 in _line_bands(rows, min_line_height):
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
