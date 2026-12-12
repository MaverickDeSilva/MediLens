#!/usr/bin/env python3
"""Create FICTIONAL sample reports for trying and demonstrating MediLens.

Every document says on its face that it is a fictional sample: the laboratory,
clinic, hospital, people and results are made up. Each one shows a different
part of MediLens (see SAMPLES below and examples/samples/README.md).

    python scripts/make_sample_reports.py --out examples/samples

PDFs are written directly (Helvetica, one positioned piece of text per table
cell, as lab systems do), so no PDF library is needed. The photo version of the
dengue report needs a TrueType font (DejaVu Sans, Liberation Sans or Arial) for Pillow.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.ocr.synth import find_fonts  # noqa: E402

A4 = (595.28, 841.89)
TEAL = (0.05, 0.42, 0.36)
INK = (0.12, 0.14, 0.16)
GREY = (0.42, 0.45, 0.48)
RED = (0.72, 0.11, 0.11)
LAB = "MediLens Sample Laboratory"
NOTICE = "SAMPLE REPORT  -  FICTIONAL DATA FOR TESTING MEDILENS  -  NOT A REAL MEDICAL RECORD"

# Helvetica advance widths (1/1000 em) for printable ASCII, from the standard font metrics.
_W = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278] + [556] * 10 + [
    278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722,
    778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500,
    556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500,
    500, 500, 334, 260, 334, 584]


def text_width(s: str, size: float, bold: bool = False) -> float:
    w = sum(_W[ord(c) - 32] if 32 <= ord(c) < 127 else 556 for c in s) * size / 1000
    return w * (1.06 if bold else 1.0)


class Page:
    """Drawing items in PDF points (origin bottom-left), drawn to PDF and, optionally, to an image."""

    def __init__(self):
        self.items: list[tuple] = []

    def text(self, x, y, s, size=9.5, bold=False, color=INK, align="left"):
        if align == "right":
            x -= text_width(s, size, bold)
        elif align == "center":
            x -= text_width(s, size, bold) / 2
        self.items.append(("text", x, y, s, size, bold, color))

    def rect(self, x, y, w, h, fill):
        self.items.append(("rect", x, y, w, h, fill))

    def line(self, x1, y1, x2, y2, width=0.6, color=GREY):
        self.items.append(("line", x1, y1, x2, y2, width, color))

    def wrap(self, x, y, s, width, size=10.0, leading=14.0, bold=False, color=INK) -> float:
        """Write a paragraph wrapped to width; returns the y below it."""
        line = ""
        for word in s.split():
            cand = f"{line} {word}".strip()
            if text_width(cand, size, bold) > width and line:
                self.text(x, y, line, size, bold, color)
                y -= leading
                line = word
            else:
                line = cand
        if line:
            self.text(x, y, line, size, bold, color)
            y -= leading
        return y


def _pdf_string(s: str) -> str:
    raw = s.encode("cp1252")
    return "(" + "".join("\\" + chr(b) if chr(b) in "\\()" else chr(b) if 32 <= b < 127 else f"\\{b:03o}"
                         for b in raw) + ")"


def write_pdf(pages: list[Page], path: Path, title: str) -> None:
    objs: list[bytes] = []

    def add(body: str | bytes) -> int:
        objs.append(body.encode("latin-1") if isinstance(body, str) else body)
        return len(objs)

    add("<< /Type /Catalog /Pages 2 0 R >>")
    add("")  # page tree, filled in below
    f1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    kids = []
    for page in pages:
        ops = []
        for it in page.items:
            if it[0] == "rect":
                _, x, y, w, h, (r, g, b) = it
                ops.append(f"{r:.3f} {g:.3f} {b:.3f} rg {x:.2f} {y:.2f} {w:.2f} {h:.2f} re f")
            elif it[0] == "line":
                _, x1, y1, x2, y2, width, (r, g, b) = it
                ops.append(f"{r:.3f} {g:.3f} {b:.3f} RG {width:.2f} w {x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")
            else:
                _, x, y, s, size, bold, (r, g, b) = it
                ops.append(f"BT {r:.3f} {g:.3f} {b:.3f} rg /{'F2' if bold else 'F1'} {size:.2f} Tf "
                           f"1 0 0 1 {x:.2f} {y:.2f} Tm {_pdf_string(s)} Tj ET")
        stream = "\n".join(ops).encode("latin-1")
        content = add(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
        kids.append(add(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {A4[0]} {A4[1]}] /Contents {content} 0 R "
                        f"/Resources << /Font << /F1 {f1} 0 R /F2 {f2} 0 R >> >> >>"))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    info = add(f"<< /Title {_pdf_string(title)} /Producer (MediLens sample generator - fictional data) >>")
    out, offsets = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info {info} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def render_png(page: Page, scale: float = 2.0) -> Image.Image:
    fonts = find_fonts()
    regular = next((f for f in fonts if f.endswith(("LiberationSans-Regular.ttf", "DejaVuSans.ttf", "arial.ttf"))), None)
    bold = next((f for f in fonts if f.endswith(("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "arialbd.ttf"))),
                regular)
    if regular is None:
        raise SystemExit("No TrueType font found for the photo version (install DejaVu Sans or Liberation Sans).")
    W, H = int(A4[0] * scale), int(A4[1] * scale)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    cache: dict = {}
    rgb = lambda c: tuple(int(v * 255) for v in c)  # noqa: E731
    for it in page.items:
        if it[0] == "rect":
            _, x, y, w, h, fill = it
            d.rectangle([x * scale, H - (y + h) * scale, (x + w) * scale, H - y * scale], fill=rgb(fill))
        elif it[0] == "line":
            _, x1, y1, x2, y2, width, color = it
            d.line([x1 * scale, H - y1 * scale, x2 * scale, H - y2 * scale], fill=rgb(color),
                   width=max(1, round(width * scale)))
        else:
            _, x, y, s, size, b, color = it
            key = (b, size)
            if key not in cache:
                cache[key] = ImageFont.truetype(bold if b else regular, round(size * scale))
            d.text((x * scale, H - y * scale), s, font=cache[key], fill=rgb(color), anchor="ls")
    return img


def as_phone_photo(img: Image.Image, seed: int = 7, angle: float = 0.6) -> Image.Image:
    """A slightly tilted page on a desk, lit unevenly, as a phone camera takes it."""
    rng = random.Random(seed)
    page = img.rotate(-angle, resample=Image.BICUBIC, expand=True, fillcolor=(140, 128, 112))
    W, H = page.size
    bg = Image.new("RGB", (W + 120, H + 160), (132, 120, 104))
    bg.paste(page, (60, 70))
    shade = Image.new("L", bg.size)
    sd = ImageDraw.Draw(shade)
    for yy in range(bg.size[1]):
        sd.line([(0, yy), (bg.size[0], yy)], fill=int(255 - 38 * (yy / bg.size[1]) ** 1.5))
    out = Image.composite(bg, Image.new("RGB", bg.size, (0, 0, 0)), shade)
    out = out.filter(ImageFilter.GaussianBlur(0.6))
    px = out.load()
    for _ in range(out.size[0] * out.size[1] // 40):
        x, y = rng.randrange(out.size[0]), rng.randrange(out.size[1])
        v = rng.randint(-14, 14)
        r, g, b = px[x, y]
        px[x, y] = (max(0, min(255, r + v)), max(0, min(255, g + v)), max(0, min(255, b + v)))
    return out


# ------------------------------------------------------------------- layouts
COLS = {"test": 46, "result": 262, "flag": 318, "unit": 352, "range": 448}


def header(p: Page, patient: dict, title: str, page_no: int = 1, pages: int = 1) -> float:
    W, H = A4
    p.rect(0, H - 78, W, 78, TEAL)
    p.text(40, H - 40, LAB, 19, True, (1, 1, 1))
    p.text(40, H - 58, "Fictional laboratory for testing MediLens  |  12 Example Road, Colombo  |  Tel 011 000 0000",
           8.2, False, (0.86, 0.95, 0.92))
    p.text(W - 40, H - 40, "LAB REPORT", 11, True, (1, 1, 1), "right")
    p.rect(0, H - 96, W, 18, (1.0, 0.93, 0.80))
    p.text(W / 2, H - 90.5, NOTICE, 8, True, (0.55, 0.30, 0.0), "center")
    y = H - 122
    left = [("Patient", patient["name"]), ("Age / Sex", patient["age_sex"]), ("Referred by", patient["doctor"])]
    right = [("Reference No.", patient["ref"]), ("Collected", patient["collected"]),
             ("Reported", patient["reported"])]
    for (a, b), (c, d) in zip(left, right):
        p.text(40, y, a, 8.8, False, GREY)
        p.text(118, y, b, 9.5, True)
        p.text(330, y, c, 8.8, False, GREY)
        p.text(408, y, d, 9.5)
        y -= 15
    p.text(W - 40, y + 2, f"Page {page_no} of {pages}", 8, False, GREY, "right")
    y -= 10
    p.line(40, y, W - 40, y, 0.8, TEAL)
    y -= 22
    p.text(40, y, title, 12.5, True, TEAL)
    return y - 12


def table_head(p: Page, y: float, qualitative: bool = False) -> float:
    W = A4[0]
    p.rect(40, y - 5, W - 80, 17, (0.93, 0.96, 0.95))
    heads = [("TEST", "test"), ("RESULT", "result")] if qualitative else \
        [("TEST", "test"), ("RESULT", "result"), ("FLAG", "flag"), ("UNIT", "unit"), ("REFERENCE RANGE", "range")]
    for label, col in heads:
        p.text(COLS[col], y, label, 8.2, True, GREY)
    return y - 21


def rows(p: Page, y: float, items: list) -> float:
    """items: ("Section name",) or (name, result, unit, range, flag)."""
    for it in items:
        if len(it) == 1:
            y -= 3
            p.text(COLS["test"], y, it[0], 9.2, True, TEAL)
            y -= 16
            continue
        name, result, unit, rng, flag = it
        indent = 10 if name.startswith("  ") else 0
        p.text(COLS["test"] + indent, y, name.strip(), 9.6)
        p.text(COLS["result"], y, result, 9.6, bool(flag), RED if flag else INK)
        if flag:
            p.text(COLS["flag"], y, flag, 9.6, True, RED)
        p.text(COLS["unit"], y, unit, 9.0)
        p.text(COLS["range"], y, rng, 9.0)
        y -= 17
    return y


def qual_rows(p: Page, y: float, items: list[tuple[str, str]]) -> float:
    for name, result in items:
        p.text(COLS["test"], y, name, 9.6)
        p.text(COLS["result"], y, result, 9.6, result.upper() in ("POSITIVE", "REACTIVE", "DETECTED"),
               RED if result.upper() in ("POSITIVE", "REACTIVE", "DETECTED") else INK)
        y -= 17
    return y


def footer(p: Page, note: str = "", lab: bool = True) -> None:
    W = A4[0]
    if note:
        p.wrap(40, 150, note, W - 80, 8.6, 12, color=GREY)
    p.line(40, 84, W - 40, 84)
    if lab:
        p.text(40, 70, "Checked by: Sample Technologist (fictional)", 8.2, False, GREY)
        p.text(W - 40, 70, "Dr. Sample Pathologist (fictional)", 8.2, False, GREY, "right")
    p.text(W / 2, 46, "Fictional sample made for testing MediLens. It is not a real medical record and "
           "must not be used for any medical decision.", 7.6, False, GREY, "center")


def lab_report(patient: dict, sections: list[tuple[str, list]], note: str = "", qual: list | None = None,
               qual_title: str = "", qual_note: str = "") -> list[Page]:
    pages = 2 if qual else 1
    p = Page()
    y = header(p, patient, sections[0][0], 1, pages)
    for i, (title, items) in enumerate(sections):
        if i:
            y -= 8
            p.text(40, y, title, 12.5, True, TEAL)
            y -= 12
        y = table_head(p, y)
        y = rows(p, y, items)
    footer(p, note)
    out = [p]
    if qual:
        q = Page()
        y = header(q, patient, qual_title, 2, 2)
        y = table_head(q, y, qualitative=True)
        y = qual_rows(q, y, qual)
        if qual_note:
            q.text(40, y - 8, "Comment:", 9, True, GREY)
            q.wrap(40, y - 24, qual_note, A4[0] - 80, 9.2, 13, color=INK)
        footer(q)
        out.append(q)
    return out


def flag(value: float, lo: float | None, hi: float | None) -> str:
    return "L" if lo is not None and value < lo else "H" if hi is not None and value > hi else ""


def r(name: str, value: str, unit: str, rng: str) -> tuple:
    """A result row; the flag is worked out from the printed range, as a lab system does."""
    v = float(value.replace(",", ""))
    rng_s = rng.replace(" ", "")
    if rng_s.startswith("<"):
        lo, hi = None, float(rng_s[1:])
    elif rng_s.startswith(">"):
        lo, hi = float(rng_s[1:]), None
    else:
        a, b = rng_s.split("-")
        lo, hi = float(a), float(b)
    return (name, value, unit, rng, flag(v, lo, hi))


def letter_pages(org: str, sub: str, title: str, meta: list[tuple[str, str]], paragraphs: list[tuple[str, str]],
                 sign: str) -> list[Page]:
    p = Page()
    W, H = A4
    p.rect(0, H - 78, W, 78, TEAL)
    p.text(40, H - 40, org, 19, True, (1, 1, 1))
    p.text(40, H - 58, sub, 8.2, False, (0.86, 0.95, 0.92))
    p.rect(0, H - 96, W, 18, (1.0, 0.93, 0.80))
    p.text(W / 2, H - 90.5, NOTICE.replace("REPORT", "DOCUMENT"), 8, True, (0.55, 0.30, 0.0), "center")
    y = H - 126
    p.text(40, y, title, 13, True, TEAL)
    y -= 22
    for a, b in meta:
        p.text(40, y, a, 8.8, False, GREY)
        p.text(130, y, b, 9.5, True)
        y -= 15
    y -= 6
    p.line(40, y, W - 40, y, 0.8, TEAL)
    y -= 22
    for head, body in paragraphs:
        if head:
            p.text(40, y, head, 10.2, True, INK)
            y -= 15
        y = p.wrap(40, y, body, W - 80, 10, 14.5) - 8
    p.text(40, y - 10, sign, 10, False)
    footer(p, lab=False)
    return [p]


def prescription_pages() -> list[Page]:
    p = Page()
    W, H = A4
    p.rect(0, H - 78, W, 78, TEAL)
    p.text(40, H - 40, "MediLens Sample Clinic", 19, True, (1, 1, 1))
    p.text(40, H - 58, "Fictional clinic for testing MediLens  |  12 Example Road, Colombo  |  Tel 011 000 0000",
           8.2, False, (0.86, 0.95, 0.92))
    p.text(W - 40, H - 40, "PRESCRIPTION", 11, True, (1, 1, 1), "right")
    p.rect(0, H - 96, W, 18, (1.0, 0.93, 0.80))
    p.text(W / 2, H - 90.5, NOTICE.replace("REPORT", "PRESCRIPTION"), 8, True, (0.55, 0.30, 0.0), "center")
    y = H - 124
    for (a, b), (c, d) in zip([("Patient", "Sample Patient C"), ("Age / Sex", "52 Y / M")],
                              [("Date", "12/12/2026"), ("Weight", "78 kg")]):
        p.text(40, y, a, 8.8, False, GREY)
        p.text(118, y, b, 9.5, True)
        p.text(330, y, c, 8.8, False, GREY)
        p.text(390, y, d, 9.5)
        y -= 15
    p.text(40, y - 4, "Diagnosis: type 2 diabetes, high cholesterol, high blood pressure, knee pain", 9.5)
    y -= 22
    p.line(40, y, W - 40, y, 0.8, TEAL)
    y -= 34
    p.text(40, y, "Rx", 22, True, TEAL)
    y -= 30
    items = [
        "Tab Metformin 500mg 1-0-1 pc x 30 days",
        "Tab Atorvastatin 20mg nocte x 30 days",
        "Tab Losartan 50mg OD x 30 days",
        "Tab Aspirin 75mg OD pc x 30 days",
        "Tab Ibuprofen 400mg TDS pc x 5 days",
        "Tab Paracetamol 500mg SOS",
    ]
    for i, line in enumerate(items, 1):
        p.text(52, y, f"{i}.", 11, False, GREY)
        p.text(72, y, line, 11.5)
        y -= 26
    y -= 10
    p.text(40, y, "Review in 1 month with fasting blood sugar and lipid profile.", 10, False, INK)
    p.text(W - 40, y - 60, "Dr. Sample Doctor (fictional)", 10, True, INK, "right")
    p.text(W - 40, y - 74, "MBBS (Sample)  |  Reg. No. SAMPLE-000", 8.4, False, GREY, "right")
    footer(p, lab=False)
    return [p]


def patient(name, age_sex, ref, doctor="Dr. Sample Doctor"):
    return {"name": name, "age_sex": age_sex, "ref": ref, "doctor": doctor,
            "collected": "12/12/2026  08:15", "reported": "12/12/2026  11:40"}


SAMPLES: dict[str, tuple[str, callable]] = {
    "01_blood_count_normal.pdf": ("A full blood count with every result within range.", lambda: lab_report(
        patient("Sample Patient A", "29 Y / F", "SMP-0001", "Self"),
        [("COMPLETE BLOOD COUNT", [
            r("Total White Cell Count", "6.8", "10^9/L", "4.0 - 11.0"),
            ("Differential count",),
            r("  Neutrophils", "58", "%", "40 - 75"),
            r("  Lymphocytes", "32", "%", "20 - 45"),
            r("  Monocytes", "6", "%", "2 - 10"),
            r("  Eosinophils", "3", "%", "1 - 6"),
            r("  Basophils", "1", "%", "0 - 2"),
            ("Red cells and platelets",),
            r("Haemoglobin", "13.2", "g/dL", "12.0 - 15.5"),
            r("Red Blood Cells", "4.62", "10^12/L", "4.10 - 5.10"),
            r("Haematocrit", "40.1", "%", "36.0 - 46.0"),
            r("Mean Cell Volume", "86.8", "fL", "80.0 - 100.0"),
            r("Mean Cell Haemoglobin", "28.6", "pg", "27.0 - 33.0"),
            r("MCHC", "32.9", "g/dL", "32.0 - 36.0"),
            r("RDW", "12.8", "%", "11.5 - 14.5"),
            r("Platelet Count", "265", "10^9/L", "150 - 400"),
            r("ESR", "12", "mm/hr", "0 - 20"),
        ])])),
    "02_dengue_fever.pdf": ("Day 3 of fever: low platelets and white cells, high haematocrit, dengue NS1 positive "
                            "(two pages).", lambda: lab_report(
        patient("Sample Patient B", "41 Y / M", "SMP-0002", "Dr. Sample Doctor"),
        [("COMPLETE BLOOD COUNT", [
            r("Total White Cell Count", "2.9", "10^9/L", "4.0 - 11.0"),
            ("Differential count",),
            r("  Neutrophils", "38", "%", "40 - 75"),
            r("  Lymphocytes", "49", "%", "20 - 45"),
            r("  Monocytes", "9", "%", "2 - 10"),
            r("  Eosinophils", "3", "%", "1 - 6"),
            r("  Basophils", "1", "%", "0 - 2"),
            ("Red cells and platelets",),
            r("Haemoglobin", "17.1", "g/dL", "13.5 - 17.5"),
            r("Haematocrit", "54.2", "%", "41.0 - 53.0"),
            r("Mean Cell Volume", "88.4", "fL", "80.0 - 100.0"),
            r("Platelet Count", "62", "10^9/L", "150 - 400"),
        ])],
        note="Fever for 3 days. Repeat full blood count is advised as clinically indicated.",
        qual=[("Dengue NS1 Antigen", "POSITIVE"), ("Dengue IgM Antibody", "NEGATIVE"),
              ("Dengue IgG Antibody", "NEGATIVE")],
        qual_title="DENGUE SEROLOGY (RAPID TEST)",
        qual_note="NS1 antigen can usually be detected from the first day of fever for up to about 9 days. "
                  "IgM antibodies usually appear after about 5 days of illness. Correlate with clinical findings.")),
    "03_diabetes_cholesterol.pdf": ("High fasting sugar and HbA1c, and a lipid profile with high LDL and low HDL.",
                                    lambda: lab_report(
        patient("Sample Patient C", "52 Y / M", "SMP-0003"),
        [("BLOOD SUGAR", [
            r("Fasting Blood Glucose", "136", "mg/dL", "70 - 99"),
            r("HbA1c", "7.4", "%", "4.0 - 5.6"),
        ]), ("LIPID PROFILE (FASTING)", [
            r("Total Cholesterol", "242", "mg/dL", "< 200"),
            r("Triglycerides", "210", "mg/dL", "< 150"),
            r("HDL Cholesterol", "36", "mg/dL", "> 40"),
            r("LDL Cholesterol", "164", "mg/dL", "< 100"),
        ])],
        note="Fasting sample (12 hours). LDL cholesterol calculated by the Friedewald formula.")),
    "04_kidney_liver.pdf": ("Reduced kidney function, raised potassium and liver enzymes.", lambda: lab_report(
        patient("Sample Patient D", "63 Y / F", "SMP-0004"),
        [("RENAL FUNCTION AND ELECTROLYTES", [
            r("Serum Creatinine", "1.6", "mg/dL", "0.6 - 1.1"),
            r("eGFR", "35", "mL/min/1.73m²", "> 90"),
            r("Blood Urea", "58", "mg/dL", "15 - 45"),
            r("Uric Acid", "6.8", "mg/dL", "2.4 - 6.0"),
            r("Sodium", "136", "mmol/L", "135 - 145"),
            r("Potassium", "5.4", "mmol/L", "3.5 - 5.1"),
            r("Chloride", "101", "mmol/L", "98 - 107"),
        ]), ("LIVER FUNCTION TESTS", [
            r("ALT (SGPT)", "78", "U/L", "7 - 55"),
            r("AST (SGOT)", "64", "U/L", "8 - 48"),
            r("Alkaline Phosphatase", "118", "U/L", "40 - 130"),
            r("Gamma GT", "52", "U/L", "5 - 36"),
            r("Total Bilirubin", "0.9", "mg/dL", "0.1 - 1.2"),
            r("Albumin", "3.9", "g/dL", "3.5 - 5.0"),
            r("Total Protein", "7.1", "g/dL", "6.0 - 8.3"),
        ])],
        note="eGFR calculated with the CKD-EPI equation.")),
    "05_thyroid_vitamins.pdf": ("Raised TSH, low vitamin D, low vitamin B12 and low iron stores.", lambda: lab_report(
        patient("Sample Patient E", "37 Y / F", "SMP-0005"),
        [("THYROID FUNCTION", [
            r("TSH", "7.9", "µIU/mL", "0.4 - 4.0"),
            r("Free T4", "0.9", "ng/dL", "0.8 - 1.8"),
        ]), ("VITAMINS AND IRON", [
            r("Vitamin D (25-OH)", "14", "ng/mL", "30 - 100"),
            r("Vitamin B12", "180", "pg/mL", "200 - 900"),
            r("Ferritin", "9", "ng/mL", "11 - 307"),
            r("Haemoglobin", "11.1", "g/dL", "12.0 - 15.5"),
        ])])),
    "06_urgent_values.pdf": ("Results far outside the usual range (very high potassium and glucose, very low "
                             "haemoglobin), which MediLens marks as urgent.", lambda: lab_report(
        patient("Sample Patient F", "58 Y / M", "SMP-0006"),
        [("URGENT CHEMISTRY", [
            r("Potassium", "6.8", "mmol/L", "3.5 - 5.1"),
            r("Sodium", "131", "mmol/L", "135 - 145"),
            r("Random Blood Glucose", "452", "mg/dL", "70 - 139"),
            r("Serum Creatinine", "2.9", "mg/dL", "0.7 - 1.3"),
        ]), ("HAEMATOLOGY", [
            r("Haemoglobin", "6.4", "g/dL", "13.5 - 17.5"),
            r("Platelet Count", "188", "10^9/L", "150 - 400"),
        ])],
        note="Critical results telephoned to the requesting ward at 11:35 (fictional).")),
    "07_prescription.pdf": ("A typed prescription: dosing abbreviations (1-0-1, OD, TDS, nocte, SOS) and an "
                            "interaction to check (ibuprofen with aspirin).", prescription_pages),
    "08_discharge_letter.pdf": ("A discharge letter written in sentences: MediLens explains the medicines and "
                                "tests it names.", lambda: letter_pages(
        "MediLens Sample Hospital", "Fictional hospital for testing MediLens  |  12 Example Road, Colombo",
        "DISCHARGE SUMMARY",
        [("Patient", "Sample Patient B"), ("Age / Sex", "41 Y / M"), ("Admitted", "09/12/2026"),
         ("Discharged", "12/12/2026"), ("Ward", "Medical ward 3 (fictional)")],
        [("Reason for admission", "The patient was admitted with three days of high fever, headache and body "
          "aches. The dengue NS1 antigen test was positive on admission."),
         ("Progress", "His platelet count fell during the first two days and then began to rise. The haematocrit "
          "was watched closely and stayed stable with oral fluids. He had no bleeding and no warning signs."),
         ("Medicines on discharge", "Paracetamol for fever when needed, and oral rehydration salts (ORS) to keep "
          "drinking enough fluids. He was advised to avoid ibuprofen and aspirin until reviewed."),
         ("Follow-up", "Please repeat the full blood count in two days at the medical clinic, and return at once "
          "if there is severe stomach pain, repeated vomiting, bleeding, or drowsiness.")],
        "Dr. Sample Doctor (fictional), Medical Registrar")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples/samples")
    ap.add_argument("--no-photo", action="store_true", help="skip the phone-photo version of the dengue report")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (desc, make) in SAMPLES.items():
        pages = make()
        write_pdf(pages, out / name, f"MediLens sample - {desc}")
        print(f"{name:32} {len(pages)} page(s)  {desc}")
        if name == "02_dengue_fever.pdf" and not a.no_photo:
            img = render_png(pages[0])
            img.convert("L").save(out / "09_blood_count_scan.png", optimize=True)
            as_phone_photo(img).save(out / "10_blood_count_phone_photo.jpg", quality=88)
            # Tilted further than the text reader handles: rows drift into each other, so
            # MediLens should warn and leave values out rather than read wrong ones.
            as_phone_photo(img, seed=11, angle=1.6).save(out / "11_blood_count_tilted_photo.jpg", quality=88)
            print("09_blood_count_scan.png, 10_blood_count_phone_photo.jpg, 11_blood_count_tilted_photo.jpg: "
                  "page 1 of the dengue report as images")


if __name__ == "__main__":
    main()
