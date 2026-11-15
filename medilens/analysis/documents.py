"""Turn an uploaded file (image, PDF, or text) into text + a document type guess."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .. import knowledge as kb
from ..ocr.segment import segment_page


@dataclass
class Extracted:
    source: str  # "text" | "pdf" | "image"
    text: str = ""
    image: Image.Image | None = None
    ocr_confidence: float | None = None
    warnings: list[str] = field(default_factory=list)


def sniff(data: bytes) -> str:
    if data[:5] == b"%PDF-":
        return "pdf"
    try:
        Image.open(io.BytesIO(data)).verify()
        return "image"
    except (UnidentifiedImageError, OSError, SyntaxError):
        pass
    try:
        data.decode("utf-8")
        return "text"
    except UnicodeDecodeError:
        return "unknown"


def pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("Reading PDFs needs the optional 'pypdf' package: pip install pypdf") from e
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def looks_like_document_image(img: Image.Image) -> bool:
    """Text pages have many thin, regular line bands; X-rays have a few huge blobs."""
    g = ImageOps.grayscale(img)
    if max(g.size) > 1600:
        s = 1600 / max(g.size)
        g = g.resize((int(g.width * s), int(g.height * s)))
    segs = segment_page(g)
    if len({s.line for s in segs}) < 4:
        return False
    heights = [s.box[3] - s.box[1] for s in segs]
    return float(np.median(heights)) < 0.08 * g.height


def classify_text(text: str) -> str:
    """'lab_report' or 'prescription', by counting recognised entities."""
    lab_hits = med_hits = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        words = re.findall(r"[A-Za-z][A-Za-z\-]+", line)
        if any(kb.find_lab_test(" ".join(words[:k])) for k in range(1, min(5, len(words)) + 1)):
            lab_hits += 1
        if any(kb.find_medication(w) for w in words):
            med_hits += 1
        if re.search(r"(?i)\b(rx|tab|cap|bd|tds|od|prn|sos|mg)\b", line):
            med_hits += 0.5
    return "prescription" if med_hits > lab_hits else "lab_report"
