from pathlib import Path

import pytest

from medilens import knowledge as kb
from medilens.analysis.lab_report import analyse_lab_text, explain_lab_report, parse_line
from medilens.analysis.prescription import analyse_prescription_text, explain_prescription
from medilens.retrieval.bm25 import BM25Index, knowledge_passages

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def by_id(report, test_id):
    return next(r for r in report.results if r.test_id == test_id)


def test_kb_lookup_tolerates_variants():
    assert kb.find_lab_test("Haemoglobin")["id"] == "hemoglobin"
    assert kb.find_lab_test("SGPT")["id"] == "alt"
    assert kb.find_lab_test("Hemoglobin (Photometry)")["id"] == "hemoglobin"
    assert kb.find_lab_test("Hemogl0bin")["id"] == "hemoglobin"  # OCR-style typo
    assert kb.find_lab_test("xyz") is None
    assert kb.find_medication("Augmentin")["id"] == "co_amoxiclav"
    assert kb.find_medication("metfromin")["id"] == "metformin"


def test_parse_typical_lines():
    p = parse_line("Hemoglobin  10.9  g/dL  12.0 - 15.5")
    assert p["value"] == 10.9 and p["unit"] == "g/dL" and (p["ref_low"], p["ref_high"]) == (12.0, 15.5)
    p = parse_line("WBC: 12,500 /cumm (4000 - 11000)")
    assert p["value"] == 12500 and p["unit"] == "cells/uL" and p["ref_high"] == 11000
    p = parse_line("Potassium 5.8 H mmol/L 3.5-5.1")
    assert p["flag"] == "H" and p["value"] == 5.8
    p = parse_line("LDL Cholesterol : 165 mg/dL < 100")
    assert p["ref_high"] == 100 and p["ref_low"] is None


def test_interpretation_and_bands():
    text = """Hemoglobin 10.9 g/dL 12.0 - 15.5
Fasting Blood Sugar 118 mg/dL
HbA1c 6.1 %
Vitamin D 14 ng/mL
Platelet Count 1.2 lakhs/cumm 1.5 - 4.0
TSH 2.1 uIU/mL 0.4 - 4.0
Random line with 123 numbers"""
    r = analyse_lab_text(text, sex="female")
    assert by_id(r, "hemoglobin").status == "low"
    fbs = by_id(r, "fasting_glucose")
    assert fbs.status == "borderline" and "prediabetes" in fbs.category
    assert by_id(r, "hba1c").category == "in the prediabetes range"
    assert by_id(r, "vitamin_d").status == "low"
    assert by_id(r, "platelets").status == "low"
    assert by_id(r, "tsh").status == "normal"
    assert any("Random line" in u for u in r.unrecognised)
    text_out = explain_lab_report(r)
    assert "Hemoglobin" in text_out and "Questions you could ask" in text_out


def test_unit_conversion_and_inference():
    r = analyse_lab_text("Glucose fasting 7.2 mmol/L")
    g = by_id(r, "fasting_glucose")
    assert g.status == "high" and abs(g.ref_high - 99 * 0.0555) < 0.01
    # missing unit: 7800 WBC is clearly cells/uL, not x10^9/L
    w = by_id(analyse_lab_text("WBC 7800"), "wbc")
    assert w.unit == "cells/uL" and w.unit_assumed and w.status == "normal"


def test_critical_values_flagged():
    r = analyse_lab_text("Potassium 6.9 mmol/L 3.5 - 5.1\nSodium 140 mmol/L")
    assert by_id(r, "potassium").status == "critical_high"
    assert len(r.critical) == 1
    assert "Important" in explain_lab_report(r)


def test_prescription_parsing():
    text = """Tab Metformin 500mg BD pc
Tab. Atorvastatin 10 mg nocte x 30 days
Ferrous sulfate 200mg 1-0-1 5/7
Ibuprofen 400mg TDS
Warfarin 5mg OD
Xylophrenic 20mg OD"""
    p = analyse_prescription_text(text)
    names = [i.medication_id for i in p.items]
    assert names[:3] == ["metformin", "atorvastatin", "iron"]
    met = p.items[0]
    assert met.strength == "500 mg" and met.how_often == "twice a day" and met.timing == "after food"
    assert p.items[1].duration == "for 30 days" and p.items[1].how_often == "at night"
    assert p.items[2].how_often == "1 in the morning, 1 at night" and p.items[2].duration == "for 5 days"
    assert any("warfarin" in n for n in p.interactions)
    assert p.unrecognised == ["Xylophrenic 20mg OD"]
    out = explain_prescription(p)
    assert "Never change a dose" in out


def test_bm25_retrieval():
    idx = BM25Index(knowledge_passages())
    top = idx.search("what does high LDL cholesterol mean", k=3)
    assert top and "LDL" in top[0][0].title
    top = idx.search("side effects of metformin", k=1)
    assert "Metformin" in top[0][0].title


def test_sex_specific_bands():
    female = by_id(analyse_lab_text("HDL Cholesterol 44 mg/dL", sex="female"), "hdl")
    male = by_id(analyse_lab_text("HDL Cholesterol 44 mg/dL", sex="male"), "hdl")
    assert female.status == "low" and male.status == "normal"


def test_no_redundant_doctor_questions():
    out = explain_lab_report(analyse_lab_text("Fasting Blood Sugar 118 mg/dL\nHbA1c 6.1 %"))
    assert "Should I get an HbA1c test?" not in out
    out = explain_lab_report(analyse_lab_text("Fasting Blood Sugar 118 mg/dL"))
    assert "Should I get an HbA1c test?" in out


def test_value_not_swallowed_into_name():
    p = parse_line("LDL Cholesterol 165 mg/dL")
    assert p["test"]["id"] == "ldl" and p["value"] == 165


def test_entity_linked_retrieval_finds_brand_names(tmp_path):
    from medilens.assistant import MediLensAssistant
    from medilens.config import Settings

    s = Settings(home=tmp_path)
    s.text_model = s.tokenizer = s.xray_model = s.ocr_model = None
    a = MediLensAssistant(s)
    assert a.retrieve("Tell me about Augmentin.")[0][0].id == "med:co_amoxiclav"
    ans = a.ask("Tell me about Augmentin.")["answer"]
    assert "Clavulanic" in ans and "Ondansetron" not in ans


def test_ocr_confusions_in_test_names():
    assert kb.find_lab_test("hbAlc")["id"] == "hba1c"
    assert kb.find_lab_test("Vitamin Bl2")["id"] == "vitamin_b12"
    assert kb.find_lab_test("Alc") is None  # could be Absolute Lymphocyte Count: never guess


def test_number_formats_on_reports():
    rep = analyse_lab_text(
        "Platelet Count  1,50,000  /cumm  1,50,000 - 4,50,000\n"  # lakh grouping
        "Serum Creatinine  0,9  mg/dL  0,6 - 1,1\n"  # decimal comma (or a dot misread by OCR)
        "WBC  7,800  /cumm  4,000 - 11,000\n"
    )
    assert by_id(rep, "platelets").value == 150000 and by_id(rep, "platelets").status == "normal"
    assert by_id(rep, "creatinine").value == 0.9 and by_id(rep, "creatinine").ref_high == 1.1
    assert by_id(rep, "wbc").value == 7800


def test_dot_thousands_only_when_the_scale_says_so():
    # "7.800" against a range in the thousands is 7,800 (a misread comma), and the user is told
    wbc = analyse_lab_text("WBC  7.800  /cumm  4000 - 11000").results[0]
    assert wbc.value == 7800 and wbc.status == "normal" and "7.800" in wbc.value_note
    assert "7.800" in explain_lab_report(analyse_lab_text("WBC  7.800  /cumm  4000 - 11000"))
    # ...but real decimals with three digits stay as they are
    for line, value in (("Serum Creatinine  1.100  mg/dL  0.6 - 1.1", 1.1),
                        ("Platelet Count  1.500  lakhs/cumm  1.5 - 4.0", 1.5), ("TSH  4.500  uIU/mL", 4.5)):
        r = analyse_lab_text(line).results[0]
        assert r.value == value and r.value_note is None, line


def _pdf(lines: list[str], differences: str) -> bytes:
    """A one-page PDF whose Helvetica font has a custom /Differences encoding."""
    content = "BT /F1 11 Tf 50 750 Td 14 TL " + " ".join(f"({line}) '" for line in lines) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding "
        f"/BaseEncoding /WinAnsiEncoding /Differences {differences} >> >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def test_pdf_with_glyph_named_spaces_is_repaired():
    """Some PDF tools name the space glyph "g3"; pypdf then writes "/g3" for every space."""
    pytest.importorskip("pypdf")
    from medilens.analysis.documents import read_pdf

    lines = ["Hemoglobin 11.2 g/dL (13.0 - 17.0)", "Seen again on 3/17/2006."]
    ex = read_pdf(_pdf(lines, "[32 /g3]"))
    assert ex.text.splitlines() == lines and not ex.warnings  # "/g33/17" was "/g3" + "3/17"
    r = analyse_lab_text(ex.text)
    assert [(x.test_id, x.value) for x in r.results] == [("hemoglobin", 11.2)]


def test_pdf_undecodable_digit_is_never_read_as_a_value():
    pytest.importorskip("pypdf")
    from medilens.analysis.documents import UNREADABLE, read_pdf

    # The digit 1 (code 49) has a private glyph name: it must not be guessed or read as "20".
    ex = read_pdf(_pdf(["Hemoglobin 11.2 g/dL", "Potassium 4.5 mmol/L", "Chloride 98 mmol/L"], "[32 /g3 49 /g20]"))
    assert ex.text.splitlines()[0] == f"Hemoglobin {UNREADABLE}{UNREADABLE}.2 g/dL" and ex.warnings
    r = analyse_lab_text(ex.text)
    assert {x.test_id: x.value for x in r.results} == {"potassium": 4.5, "chloride": 98}
    # Mostly undecodable text: ask for an image instead.
    assert read_pdf(_pdf(["11 11 11"], "[32 /g3 49 /g20]")).text == ""


def test_letter_written_in_sentences():
    from medilens.analysis.documents import looks_like_prose
    from medilens.analysis.letter import analyse_letter, explain_letter
    from medilens.analysis.prescription import analyse_prescription_text

    letter = ("Dear Doctor, I reviewed this patient in clinic today after his recent admission with chest pain.\n"
              "His hemoglobin was 11.2 g/dL compared with 15.4 last year, and he remains on warfarin 5 mg daily.\n"
              "He completed a course of cefalexin 500 mg for a skin infection and is now feeling much better.\n"
              "Please repeat the blood count in four weeks and let us know if there are any concerns. Yours sincerely")
    assert looks_like_prose(letter)
    assert not looks_like_prose((EXAMPLES / "demo_lab_report.txt").read_text(encoding="utf-8"))
    assert not looks_like_prose((EXAMPLES / "demo_prescription.txt").read_text(encoding="utf-8"))
    found = analyse_letter(letter)
    assert set(found["medicines"]) == {"warfarin", "cefalexin"} and "hemoglobin" in found["tests"]
    text = explain_letter(found)
    assert "letter or report" in text and "11.2" not in text  # numbers in sentences are not interpreted
    # Read as a prescription anyway, whole sentences are not listed as unidentified items.
    assert all(len(u.split()) <= 15 for u in analyse_prescription_text(letter).unrecognised)
