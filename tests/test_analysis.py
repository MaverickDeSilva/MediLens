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


def _table_pdf(rows: list[list[tuple[float, str]]]) -> bytes:
    """A one-page PDF that places each table cell separately, right-hand columns
    first, as some lab systems do: read in file order, the columns run together."""
    ops, y = ["BT /F1 10 Tf"], 700.0
    for cells in rows:
        order = sorted(cells, key=lambda c: -c[0])  # rightmost cell first
        x0, text = order[0]
        ops.append(f"1 0 0 1 {x0} {y} Tm ({text}) Tj")
        px = x0
        for x, text in order[1:]:
            ops.append(f"{x - px} 0 Td ({text}) Tj")
            px = x
        y -= 18
    ops.append("ET")
    content = " ".join(ops)
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


_CBC_ROWS = [
    [(36, "TOTAL WHITE CELL COUNT"), (282, "10.5"), (318, "10^9/L"), (462, "4.00 - 11.0")],
    [(48, "NEUTROPHILS"), (282, "56.3"), (330, "%   5.9"), (462, "40%-80% (2.0-7.0)")],
    [(48, "MONOCYTES"), (282, "10.1"), (330, "%   1.1"), (430, "H"), (462, "02%-10% (0.2-1.0)")],
    [(48, "BASOPHILS"), (282, "0.3"), (330, "%   0.0"), (462, "<0.1%-02%")],
    [(48, "HAEMATOCRIT"), (282, "46.3"), (330, "L/L(%)"), (462, "40.0 - 47.0")],
    [(48, "M.C.H. CONCENTRATION"), (282, "33.0"), (330, "g/dL"), (462, "32.0 - 36.0")],
    [(48, "RED CELLS DISTRIBUTION WIDTH"), (282, "13.5"), (330, "%"), (462, "12.0 - 15.0")],
    [(36, "PLATELET COUNT"), (282, "237"), (318, "10^9/L"), (462, "150 - 400")],
    [(36, "DENGUE VIRUS NS1 ANTIGEN"), (282, "NEGATIVE")],
]


def test_pdf_table_columns_are_rebuilt_into_rows():
    """Each cell placed separately: in file order "150 - 400" and "237" run together as
    "150 - 400237"; rebuilt by position the row reads correctly."""
    pytest.importorskip("pypdf")
    pytest.importorskip("pdfminer")
    from medilens.analysis.documents import read_pdf

    ex = read_pdf(_table_pdf(_CBC_ROWS))
    assert "PLATELET COUNT  237  10^9/L  150 - 400" in ex.text.splitlines() and not ex.warnings
    r = analyse_lab_text(ex.text)
    got = {x.test_id: (x.value, x.unit, x.ref_low, x.ref_high, x.status) for x in r.results}
    assert got == {
        "wbc": (10.5, "x10^9/L", 4.0, 11.0, "normal"),
        "neutrophils": (56.3, "%", 40.0, 80.0, "normal"),  # not the absolute-count range 2.0-7.0
        "monocytes": (10.1, "%", 2.0, 10.0, "high"),
        "basophils": (0.3, "%", None, 2.0, "normal"),  # "<0.1%" has no lower limit
        "hematocrit": (46.3, "%", 40.0, 47.0, "normal"),  # "L/L(%)" is given as a percentage
        "mchc": (33.0, "g/dL", 32.0, 36.0, "normal"),
        "rdw": (13.5, "%", 12.0, 15.0, "normal"),
        "platelets": (237.0, "x10^9/L", 150.0, 400.0, "normal"),
    }
    assert [(q.test_id, q.result) for q in r.qualitative] == [("dengue_ns1", "negative")]


def test_a_number_that_opens_a_range_is_never_the_value():
    # Columns run together (a PDF read in file order): no value rather than a wrong one.
    for line in ["PLATELET COUNT 150 - 400237 10^9/L", "TOTAL WHITE CELL COUNT 4.00 - 11.010.5 10^9/L",
                 "Hemoglobin 13.0 to 17.0"]:
        assert analyse_lab_text(line).results == [], line
    # A dash used as an empty flag column is not a range.
    r = analyse_lab_text("WBC 7.8 - 4.0 - 11.0 x10^9/L").results[0]
    assert (r.value, r.ref_low, r.ref_high) == (7.8, 4.0, 11.0)


def test_a_range_is_never_flipped_or_read_from_a_unit():
    # "10^9/L" read from a photo as "10-9/L" is a unit, not the range 9-10.
    r = analyse_lab_text("Total White Cell Count  2.9  L  10-9/L  4.0. 11.0").results[0]
    assert (r.unit, r.unit_assumed, r.ref_source, r.status) == ("x10^9/L", False, "typical", "low")
    p = parse_line("Red Blood Cell Count 4.8 10-12/L 4.5 - 5.5")  # not a believable 10-12
    assert (p["unit"], p["ref_low"], p["ref_high"]) == ("x10^12/L", 4.5, 5.5)
    # A range printed high to low is an OCR slip, not the lab's range: never flip it.
    for line in ["Neutrophils 38 L % 40 - 7.5", "Haematocrit 54.2 H % 53.0 - 41.0"]:
        p = parse_line(line)
        assert (p["ref_low"], p["ref_high"]) == (None, None), line
    assert analyse_lab_text("Neutrophils 38 L % 40 - 7.5").results[0].status == "low"  # was "normal" (7.5-40)
    p = parse_line("WBC 7.8 11.0 - 4.0 - 11.0 x10^9/L")  # the real range after a skipped one
    assert (p["ref_low"], p["ref_high"]) == (4.0, 11.0)
    p = parse_line("Platelets 250000 150000 - 450000 /cumm")  # a range before a unit is still a range
    assert (p["ref_low"], p["ref_high"]) == (150000, 450000)


def test_sample_photos_never_show_a_wrong_number(tmp_path):
    """The scan and phone photos of the dengue sample, read by the published text-reading
    model: a number may be missed, but every value and lab range shown must be the printed one."""
    pytest.importorskip("torch")
    from medilens.assistant import MediLensAssistant
    from medilens.config import Settings

    repo = Path(__file__).parents[1]
    model = repo / "models" / "ocr" / "best.pt"
    if not model.exists():
        pytest.skip("published text-reading model not present")
    s = Settings(home=tmp_path, ocr_model=model)
    a = MediLensAssistant(s)
    printed = {"wbc": (2.9, 4.0, 11.0), "neutrophils": (38, 40, 75), "lymphocytes": (49, 20, 45),
               "monocytes": (9, 2, 10), "eosinophils": (3, 1, 6), "basophils": (1, 0, 2),
               "hemoglobin": (17.1, 13.5, 17.5), "hematocrit": (54.2, 41.0, 53.0), "mcv": (88.4, 80.0, 100.0),
               "platelets": (62, 150, 400)}
    for name in ["09_blood_count_scan.png", "10_blood_count_phone_photo.jpg", "11_blood_count_tilted_photo.jpg"]:
        r = a.analyse((repo / "examples" / "samples" / name).read_bytes())
        assert r.kind == "lab_report", name
        if "tilted" not in name:  # the steep photo reads nothing (examples/samples/README.md)
            assert r.structured["results"], name
        for x in r.structured["results"]:
            value, lo, hi = printed[x["test_id"]]
            assert x["value"] == value, (name, x["test_id"], x["value"])
            if x["ref_source"] == "report":
                assert (x["ref_low"], x["ref_high"]) == (lo, hi), (name, x["test_id"], x["ref_low"], x["ref_high"])


def test_positive_and_negative_results():
    from medilens.analysis.lab_report import explain_lab_report, parse_qualitative

    cases = {
        "DENGUE VIRUS NS1 ANTIGEN  NEGATIVE": ("dengue_ns1", "negative"),
        "Dengue IgM  NON-REACTIVE": ("dengue_igm", "negative"),
        "Dengue IgG: Reactive": ("dengue_igg", "positive"),
        "Dengue NS1 Ag - Positive (index 3.2)": ("dengue_ns1", "positive"),
        "NS1  not detected": ("dengue_ns1", "negative"),
        # Sentences that mention the test are not results.
        "NS1 antigen was found circulating in infected patients": None,
        "Dengue NS1 negative test results cannot exclude a recent infection": None,
    }
    for line, want in cases.items():
        q = parse_qualitative(line)
        assert (q and (q.test_id, q.result)) == want, line
    r = analyse_lab_text("Hemoglobin 13.5 g/dL 13.0 - 17.0\nDengue NS1 Antigen Positive")
    text = explain_lab_report(r)
    assert "Dengue NS1 Antigen: Positive" in text and "**Important:** Dengue NS1 Antigen is positive" in text
    assert explain_lab_report(analyse_lab_text("Dengue IgM NEGATIVE")).startswith("I found 1 test reported as")


def test_letter_naming_a_positive_negative_test():
    from medilens.analysis.letter import analyse_letter, explain_letter

    found = analyse_letter("She was admitted with fever. The dengue NS1 antigen was positive and her platelets fell.")
    assert "dengue_ns1" in found["tests"]
    assert "**Dengue NS1 Antigen**" in explain_letter(found)


def test_letters_and_lab_reports_with_long_comments():
    from medilens.analysis.documents import looks_like_prose
    from medilens.analysis.lab_report import table_rows

    header = "Patient  Sample Patient B\nAge / Sex  41 Y / M\nAdmitted  09/12/2026\nWard  3\nProgress\n"
    letter = header + (
        "His platelet count fell during the first two days and then began to rise again slowly.\n"
        "The haematocrit was watched closely and stayed stable with oral fluids and rest at home.\n"
        "He was advised to avoid ibuprofen and aspirin until he is reviewed at the clinic again.\n")
    assert looks_like_prose(letter) and table_rows(letter) == 0  # short header lines don't outvote sentences
    comments = ("A negative result does not exclude infection and the test should be repeated if fever continues.\n"
                * 4)
    lab = "Hemoglobin 13.2 g/dL 12.0 - 15.5\nPlatelet Count 62 10^9/L 150 - 400\nWBC 2.9 10^9/L 4.0 - 11.0\n" + comments
    assert looks_like_prose(lab) and table_rows(lab) == 3  # the assistant reads this as a lab report


def test_sample_reports_read_as_described(tmp_path):
    """The fictional samples in examples/samples (scripts/make_sample_reports.py)."""
    pytest.importorskip("pypdf")
    pytest.importorskip("pdfminer")
    import importlib.util

    from medilens.analysis.documents import looks_like_prose, read_pdf
    from medilens.analysis.lab_report import table_rows

    spec = importlib.util.spec_from_file_location("samples", Path(__file__).parents[1] / "scripts" / "make_sample_reports.py")
    samples = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(samples)

    def text(name):
        path = tmp_path / name
        samples.write_pdf(samples.SAMPLES[name][1](), path, name)
        return read_pdf(path.read_bytes()).text

    r = analyse_lab_text(text("02_dengue_fever.pdf"))
    assert {x.test_id: x.status for x in r.results if x.status != "normal"} == {
        "wbc": "low", "neutrophils": "low", "lymphocytes": "high", "hematocrit": "high", "platelets": "low"}
    assert [(q.test_id, q.result) for q in r.qualitative] == [
        ("dengue_ns1", "positive"), ("dengue_igm", "negative"), ("dengue_igg", "negative")]
    urgent = analyse_lab_text(text("06_urgent_values.pdf"))
    assert {x.test_id for x in urgent.critical} == {"potassium", "random_glucose", "hemoglobin"}
    letter = text("08_discharge_letter.pdf")
    assert looks_like_prose(letter) and table_rows(letter) < 3
