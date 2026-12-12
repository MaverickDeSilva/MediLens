"""Turn an uploaded file (image, PDF, or text) into text + a document type guess."""

from __future__ import annotations

import io
import re
from collections import Counter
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


UNREADABLE = "\ufffd"  # Unicode replacement character


def pdf_text(data: bytes) -> str:
    return read_pdf(data).text


def read_pdf(data: bytes) -> Extracted:
    """The PDF's text layer, one printed row per line.

    pypdf reads the text first; it refuses to guess characters it cannot
    decode (see _read_pdf_pypdf), and if any were found its result is used.
    Otherwise table rows are rebuilt from where each piece of text sits on the
    page (pdfminer.six), and used only if both readers found exactly the same
    digits, so rebuilding rows can reorder text but never change a number."""
    out = _read_pdf_pypdf(data)
    if out.warnings or not out.text.strip():
        return out
    try:
        import pdfminer  # noqa: F401
    except ImportError:
        out.warnings.append("Tables in PDFs are read more reliably with the 'pdfminer.six' package "
                            "(pip install pdfminer.six). Please check each value against your report.")
        return out
    rows = _pdf_rows(data)
    if rows is None:
        return out
    if Counter(re.findall(r"\d", rows)) != Counter(re.findall(r"\d", out.text)):
        out.warnings.append("The columns in this PDF could not be lined up with certainty, so some results may "
                            "not have been read. Please check them against your report.")
        return out
    return Extracted("pdf", rows)


def _text_lines(item):
    """Every horizontal text line in a pdfminer layout item, including inside figures."""
    from pdfminer.layout import LTTextLineHorizontal

    if isinstance(item, LTTextLineHorizontal):
        yield item
    elif hasattr(item, "__iter__"):
        for child in item:
            yield from _text_lines(child)


def _pdf_rows(data: bytes) -> str | None:
    """Rebuild printed rows from text positions. PDFs often place each table
    column separately ("NAME", later "13.0 - 17.0", then "15.3"), and reading
    them in file order runs columns together ("13.0 - 17.015.3"). Text pieces
    whose vertical centres line up form one row, ordered left to right and
    separated by two spaces. None if pdfminer is missing or a glyph can't be
    decoded (pypdf's reader repairs those)."""
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LAParams
    except ImportError:
        return None
    params = LAParams(line_margin=0.2, char_margin=2.0, boxes_flow=None, all_texts=True)
    try:
        pages = []
        for page in extract_pages(io.BytesIO(data), laparams=params):
            pieces = []
            for ln in _text_lines(page):
                text = re.sub(r"\s+", " ", ln.get_text()).strip()
                if text:
                    pieces.append(((ln.y0 + ln.y1) / 2, max(ln.y1 - ln.y0, 1.0), ln.x0, text))
            pieces.sort(key=lambda p: (-p[0], p[2]))
            rows: list[list] = []
            for cy, h, x, text in pieces:
                row = rows[-1] if rows else None
                if row and abs(row[0] - cy) <= 0.45 * max(h, row[1]):
                    row[2].append((x, text))
                else:
                    rows.append([cy, h, [(x, text)]])
            pages.append("\n".join("  ".join(t for _, t in sorted(r[2])) for r in rows))
    except Exception:  # a damaged or unusual PDF: let pypdf try
        return None
    text = "\n\n".join(pages)
    if "(cid:" in text:  # a character pdfminer could not decode
        return None
    return text


def _read_pdf_pypdf(data: bytes) -> Extracted:
    """The PDF's text layer as pypdf reads it. Some PDF tools give glyphs private names such as
    "g3" (glyph number 3, the space in most TrueType fonts); pypdf then writes
    "/g3" into the text in place of each space. Names the font's encoding puts
    at character code 32 are turned back into spaces. Any other undecodable
    glyph becomes U+FFFD and no value is read from its line (a missing value
    is safer than a wrong one), and the user is warned."""
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("Reading PDFs needs the optional 'pypdf' package: pip install pypdf") from e
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    out = Extracted("pdf", text)
    names = {n: c for n, c in _undecodable_glyphs(reader).items() if "/" + n in text}
    if names:
        rx = re.compile("/(" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + ")")

        def decode(m: re.Match) -> str:
            name = m.group(1)
            if names[name] == 32:
                return " "
            u = re.fullmatch(r"uni([0-9A-Fa-f]{4})", name)
            # Anything else is unknown: never guess it (it could be a digit). U+FFFD
            # marks it, and the report parsers read no value from such a line.
            return chr(int(u.group(1), 16)) if u else UNREADABLE

        out.text = rx.sub(decode, text)
        left = out.text.count(UNREADABLE)
        if left:
            readable = len(re.findall(r"[A-Za-z0-9]", out.text))
            if left > 0.2 * max(readable, 1):
                out.text = ""
                out.warnings.append("The text in this PDF uses character codes that can't be decoded. Please export "
                                    "the page as an image (PNG/JPG) and upload that instead.")
                return out
            out.warnings.append(f"Some characters in this PDF could not be decoded and are shown as {UNREADABLE}. "
                                "No values were read from those lines; check them against the original.")
    elif len(re.findall(r"/g\d+", text)) >= 5:
        # Glyph names whose font could not be found: where each name ends is unknown
        # ("/g33/17" may be "/g3" + "3/17"), so lines containing one are marked unreadable.
        out.text = re.sub(r"/(g\d+)", UNREADABLE + r"\1", text)
        out.warnings.append("This PDF's text contains character codes that could not be decoded, so no values were "
                            "read from those lines. Please upload an image of the page instead.")
    return out


def _font_dicts(resources, depth: int = 0):
    """Fonts used by a page, including those inside form XObjects."""
    if resources is None or depth > 3:
        return
    resources = resources.get_object()
    fonts = resources.get("/Font")
    if fonts is not None:
        for f in fonts.get_object().values():
            yield f.get_object()
    xobjects = resources.get("/XObject")
    if xobjects is not None:
        for x in xobjects.get_object().values():
            x = x.get_object()
            if x.get("/Subtype") == "/Form":
                yield from _font_dicts(x.get("/Resources"), depth + 1)


def _undecodable_glyphs(reader) -> dict[str, int]:
    """Glyph names in the fonts' /Differences encodings that pypdf cannot turn
    into characters (it writes them into the text as "/name"), with the
    character code each one is assigned to."""
    try:
        from pypdf._codecs import adobe_glyphs
    except ImportError:  # private module; without it, rely on the text check in read_pdf
        adobe_glyphs = {}
    names: dict[str, int] = {}
    for page in reader.pages:
        for font in _font_dicts(page.get("/Resources")):
            enc = font.get("/Encoding")
            enc = enc.get_object() if enc is not None else None
            if not hasattr(enc, "get") or "/Differences" not in enc:
                continue
            code = 0
            for item in enc["/Differences"]:
                item = item.get_object() if hasattr(item, "get_object") else item
                if isinstance(item, int):
                    code = int(item)
                    continue
                name = str(item)
                if name not in adobe_glyphs:
                    names.setdefault(name.lstrip("/"), code)
                code += 1
    return names


def looks_like_prose(text: str) -> bool:
    """Letters, discharge summaries and case reports are written in sentences;
    lab reports and prescriptions are lists of short lines."""
    counts = [len(line.split()) for line in text.splitlines() if line.strip()]
    in_long = [n for n in counts if n >= 12]
    # Measured in words, not lines: a letter's short header lines (patient, ward, dates,
    # headings) must not outvote its paragraphs.
    return len(in_long) >= 2 and sum(in_long) >= 0.5 * sum(counts)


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
