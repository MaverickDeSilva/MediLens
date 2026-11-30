#!/usr/bin/env python3
"""Create FICTIONAL demo documents for trying MediLens without real data:
a lab report (text + image) and a prescription (text + image).

    python scripts/make_demo_documents.py --out examples
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.ocr.synth import find_fonts  # noqa: E402

LAB = """CITY DIAGNOSTIC LABORATORY (DEMO - FICTIONAL)
Patient Name: Demo Patient    Age/Sex: 46 Y / F
COMPLETE BLOOD COUNT
Hemoglobin  10.9  g/dL  12.0 - 15.5
WBC  7,800  /cumm  4000 - 11000
Platelet Count  1.2  lakhs/cumm  1.5 - 4.0
MCV  74  fL  80 - 100
BIOCHEMISTRY
Fasting Blood Sugar  118  mg/dL  70 - 99
HbA1c  6.1  %
LDL Cholesterol  168  mg/dL  < 100
HDL Cholesterol  44  mg/dL
Serum Creatinine  0.9  mg/dL  0.6 - 1.1
TSH  6.8  uIU/mL  0.4 - 4.0
Vitamin D  14  ng/mL
"""

RX = """Dr. Demo Clinic (FICTIONAL)
Rx
Tab Metformin 500mg BD pc
Tab Atorvastatin 10mg nocte
Tab Levothyroxine 50 mcg OD ac
Ferrous sulfate 200mg 1-0-1 x 30 days
Paracetamol 500mg SOS
"""


def render(text: str, path: Path, font_path: str, size: int = 26):
    font = ImageFont.truetype(font_path, size)
    lines = text.strip("\n").split("\n")
    w = max(int(font.getlength(l)) for l in lines) + 120
    h = len(lines) * int(size * 1.9) + 100
    img = Image.new("L", (w, h), 250)
    d = ImageDraw.Draw(img)
    y = 50
    for line in lines:
        x = 60
        # Render table columns with wide gaps, like a real lab report.
        for i, cell in enumerate(line.split("  ")):
            d.text((x, y), cell.strip(), font=font, fill=20)
            x += int(font.getlength(cell.strip())) + (90 if i == 0 else 70)
        y += int(size * 1.9)
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="examples")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fonts = [f for f in find_fonts() if "DejaVuSans.ttf" in f or "LiberationSans-Regular" in f] or find_fonts()
    (out / "demo_lab_report.txt").write_text(LAB, encoding="utf-8")
    (out / "demo_prescription.txt").write_text(RX, encoding="utf-8")
    if fonts:
        render(LAB, out / "demo_lab_report.png", fonts[0])
        render(RX, out / "demo_prescription.png", fonts[0])
    print(f"demo documents written to {out}")


if __name__ == "__main__":
    main()
