"""Lab report understanding: text lines -> structured, interpreted results.

This part is deliberately deterministic (rules + curated knowledge base),
not generative: numbers, units and reference ranges must never be
"hallucinated". The language model only rephrases these verified facts.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

from .. import knowledge as kb

# Numbers as printed on reports: 7,800 / 1,500,000 / 1,50,000 (lakh grouping, common
# in South Asia) / 0,9 (decimal comma: European style, or a dot misread by OCR).
_GROUPED = r"\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}"
NUM = rf"(?:{_GROUPED})(?:\.\d+)?(?![\d,])|\d+,\d{{1,2}}(?![\d,])|\d+(?:\.\d+)?|\.\d+"
_NUM_RE = re.compile(NUM)
# "13.0 - 17.0", "4.5 to 5.6", and percentages written on both ends ("40%-80%").
_RANGE_RE = re.compile(rf"(?P<lo>{NUM})\s*%?\s*(?:-|–|—|to)\s*(?P<hi>{NUM})", re.I)
_STARTS_RANGE = re.compile(rf"\s*%?\s*(?:-|–|—|to)\s*(?P<hi>{NUM})", re.I)
_UPPER_RE = re.compile(rf"(?:<=?|≤|up\s*to|upto|less\s+than|below)\s*(?P<hi>{NUM})", re.I)
_LOWER_RE = re.compile(rf"(?:>=?|≥|more\s+than|greater\s+than|above)\s*(?P<lo>{NUM})", re.I)
_FLAG_RE = re.compile(r"^\s*(?:\(|\[)?(H|L|HH|LL|HIGH|LOW|\*|↑|↓|A|ABN)(?:\)|\])?(?=\s|$)", re.I)
_DOT_THOUSANDS = re.compile(r"\d{1,3}\.\d{3}")  # "7.800": European style, or a comma misread by OCR
# "10^9/L" with the caret read as a dash ("10-9/L", common in photos) is a unit, not a range.
_POWER_UNIT = re.compile(r"(?<![\d.,])10\s*[-–—]\s*(3|6|9|12)(?=\s*/\s*[lLuµμm])")


def _num(s: str) -> float:
    if re.fullmatch(r"\d+,\d{1,2}", s):  # decimal comma; a thousands group always has 3 digits
        return float(s.replace(",", "."))
    return float(s.replace(",", ""))


@dataclass
class LabResult:
    test_id: str
    name: str
    panel: str
    raw_line: str
    value: float
    unit: str | None
    unit_assumed: bool
    ref_low: float | None
    ref_high: float | None
    ref_source: str  # "report" | "typical" | "none"
    status: str  # low | normal | high | borderline | critical_low | critical_high | unknown
    category: str | None  # guideline band label, e.g. "in the prediabetes range"
    what: str
    meaning: str
    ask: list[str] = field(default_factory=list)
    value_note: str | None = None  # e.g. how an ambiguous number was read

    @property
    def abnormal(self) -> bool:
        return self.status not in ("normal", "unknown")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QualitativeResult:
    """A test reported as positive or negative (e.g. dengue NS1 antigen), not as a number."""

    test_id: str
    name: str
    panel: str
    raw_line: str
    result: str  # "positive" | "negative"
    printed: str  # as written on the report, e.g. "NON-REACTIVE"
    what: str
    meaning: str
    ask: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LabReport:
    results: list[LabResult]
    unrecognised: list[str]
    sex: str | None = None
    qualitative: list[QualitativeResult] = field(default_factory=list)

    @property
    def abnormal(self) -> list[LabResult]:
        return [r for r in self.results if r.abnormal]

    @property
    def critical(self) -> list[LabResult]:
        return [r for r in self.results if r.status.startswith("critical")]

    def to_dict(self) -> dict:
        return {
            "results": [r.to_dict() for r in self.results],
            "unrecognised": self.unrecognised,
            "sex": self.sex,
            "qualitative": [q.to_dict() for q in self.qualitative],
        }


# ------------------------------------------------------------------ parsing
def _split_name(line: str) -> tuple[dict | None, str]:
    """Find the longest leading phrase that names a known test."""
    # Separate a name glued to its value ("Hb:12.1") and drop leading bullets.
    clean = re.sub(r"[:=]", " ", line).strip(" -•*\t")
    words = clean.split()
    # The name can't extend past the first purely numeric token (that's the value).
    limit = next((i for i, w in enumerate(words) if _NUM_RE.fullmatch(w)), len(words))
    for k in range(min(7, limit), 0, -1):
        cand = " ".join(words[:k])
        test = kb.find_lab_test(cand)
        if test:
            return test, " ".join(words[k:])
    return None, clean


def _first_range(text: str):
    """The first low-to-high range in text. Searching again from a skipped range's
    upper number finds "4.0 - 11.0" in "11.0 - 4.0 - 11.0"."""
    pos = 0
    while (r := _RANGE_RE.search(text, pos)):
        if _num(r.group("lo")) <= _num(r.group("hi")):
            return r
        pos = r.start("hi")
    return None


def parse_line(line: str) -> dict | None:
    test, rest = _split_name(line)
    if test is None:
        return None
    rest = _POWER_UNIT.sub(r"10^\1", rest)
    m = _NUM_RE.search(rest)
    if not m:
        return None
    token = m.group()
    value = _num(token)
    after = rest[m.end():]
    # A number that opens a range ("150 - 400") is the range, not the result. Then the
    # result is missing or the columns are out of order ("150 - 400237"): read nothing
    # rather than risk a wrong value.
    opens = _STARTS_RANGE.match(after)
    if opens and _num(opens.group("hi")) > value:
        return None

    flag = None
    fm = _FLAG_RE.match(after)
    if fm:
        flag = fm.group(1).upper()
        after = after[fm.end():]

    lo = hi = None
    # A range is printed low to high. "53.0 - 41.0" is not one (an OCR slip such as
    # "40 - 7.5", or numbers from two columns): skip it rather than flip it, so the
    # report's range is never one the lab did not print.
    rng_m = _first_range(after) or _UPPER_RE.search(after) or _LOWER_RE.search(after)
    unit_text = after
    if rng_m:
        g = rng_m.groupdict()
        lo = _num(g["lo"]) if g.get("lo") else None
        hi = _num(g["hi"]) if g.get("hi") else None
        unit_text = after[: rng_m.start()]
        if g.get("lo") and unit_text.rstrip().endswith("<"):  # "<0.1%-02%": no lower limit
            lo, unit_text = None, unit_text.rstrip()[:-1]
        if not unit_text.strip():
            unit_text = after[rng_m.end():]  # unit printed after the range
    percent = "(%)" in unit_text.replace(" ", "")  # "L/L(%)": the value is given as a percentage
    unit_text = re.sub(r"[()\[\]]", " ", unit_text).strip()
    unit = "%" if percent else kb.normalise_unit(unit_text)
    if unit is None and unit_text:
        unit = kb.normalise_unit(unit_text.split()[0])
    return {"test": test, "value": value, "token": token, "unit": unit, "ref_low": lo, "ref_high": hi, "flag": flag}


# Longest forms first: "non-reactive" must not be read as "reactive".
_QUAL_WORDS = [("not detected", "negative"), ("non reactive", "negative"), ("nonreactive", "negative"),
               ("negative", "negative"), ("detected", "positive"), ("reactive", "positive"), ("positive", "positive")]


def parse_qualitative(line: str) -> QualitativeResult | None:
    """A known positive/negative test name followed directly by its result
    ("DENGUE VIRUS NS1 ANTIGEN  NEGATIVE"). Sentences that merely mention the
    test ("NS1 antigen was found in ...") are not results."""
    words = re.sub(r"[:=]", " ", line).strip(" -•*\t").split()
    for k in range(min(7, len(words) - 1), 0, -1):
        test = kb.find_qualitative_test(" ".join(words[:k]))
        if test is None:
            continue
        rest = re.sub(r"[^a-z ]+", " ", " ".join(words[k:]).lower().replace("-", " "))
        rest = re.sub(r"\s+", " ", rest).strip()
        for phrase, result in _QUAL_WORDS:
            if rest == phrase or rest.startswith(phrase + " "):
                n = len(phrase.split())
                if phrase in ("non reactive", "not detected") and "-" in words[k]:
                    n -= 1  # "NON-REACTIVE" is one printed word
                tail = words[k + n:]
                # A result ends the row, or is followed by a short note or "(index 3.2)";
                # a sentence ("negative test results cannot exclude ...") is not a result.
                if len(tail) > 2 and not re.match(r"[(\[\d]", tail[0]):
                    return None
                printed = " ".join(words[k:k + n])
                return QualitativeResult(test["id"], test["name"], test["panel"], line.strip(), result, printed,
                                         test["what"], test[result], list(test.get("ask", [])))
        return None
    return None


def _log_distance(v: float, lo: float | None, hi: float | None) -> float:
    """How far v is from [lo, hi] in orders of magnitude (0 if inside)."""
    if v <= 0:
        return math.inf
    d = 0.0
    if lo is not None and lo > 0 and v < lo:
        d = math.log10(lo / v)
    elif hi is not None and hi > 0 and v > hi:
        d = math.log10(v / hi)
    return d


def _dot_as_thousands(parsed: dict, conv) -> bool:
    """True if a number like "7.800" must mean 7,800: only when the range it is
    measured against (the report's own, else the typical one in the report's
    unit) is about a thousand times larger. Without a known scale, leave it."""
    if not _DOT_THOUSANDS.fullmatch(parsed.get("token", "")):
        return False
    lo, hi = parsed["ref_low"], parsed["ref_high"]
    if lo is None and hi is None:
        if not conv:
            return False
        klo, khi = parsed["test"]["range"]["any"]
        lo, hi = klo * conv[0] + conv[1], khi * conv[0] + conv[1]
    v = parsed["value"]
    as_read, as_thousands = _log_distance(v, lo, hi), _log_distance(v * 1000, lo, hi)
    return as_read >= 2 and as_thousands <= 0.5


def _infer_unit(test: dict, value: float) -> str | None:
    """Pick the unit under which the value is most plausible (closest in log
    space to the typical range). Used when the report's unit is missing/unreadable."""
    lo, hi = test["range"]["any"]
    best, best_d = None, math.inf
    for u, (f, o) in test["units"].items():
        a, b = lo * f + o, hi * f + o
        if value <= 0:
            continue
        a = max(a, 1e-3)
        d = 0.0 if a <= value <= b else min(abs(math.log(value / a)), abs(math.log(value / max(b, 1e-3))))
        if d < best_d:
            best, best_d = u, d
    return best


def interpret(parsed: dict, raw_line: str, sex: str | None = None) -> LabResult:
    test = parsed["test"]
    value = parsed["value"]
    unit = parsed["unit"]
    conv = kb.unit_conversion(test, unit)
    value_note = None
    if _dot_as_thousands(parsed, conv):
        value *= 1000
        value_note = (f'written as "{parsed["token"]}" on the report; read as {value:,.0f} because of the '
                      "range it is measured against. Please check this number on the report.")
    unit_assumed = False
    if conv is None:
        guess = _infer_unit(test, value)
        if guess is not None:
            unit, conv, unit_assumed = guess, tuple(test["units"][guess]), True

    canonical = (value - conv[1]) / conv[0] if conv else None
    sex_key = sex if sex in ("male", "female") and sex in test["range"] else "any"

    lo, hi, source = parsed["ref_low"], parsed["ref_high"], "report"
    if lo is None and hi is None:
        source = "none"
        if conv:
            klo, khi = test["range"][sex_key]
            lo, hi, source = klo * conv[0] + conv[1], khi * conv[0] + conv[1], "typical"

    status = "unknown"
    if lo is not None or hi is not None:
        if lo is not None and value < lo:
            status = "low"
        elif hi is not None and value > hi:
            status = "high"
        else:
            status = "normal"
    elif parsed.get("flag") in ("H", "HH", "HIGH", "↑"):
        status = "high"
    elif parsed.get("flag") in ("L", "LL", "LOW", "↓"):
        status = "low"

    category = None
    bands = test.get(f"bands_{sex}") or test.get("bands")
    if canonical is not None and bands:
        for band in bands:
            if band["below"] is None or canonical < band["below"]:
                category = band["label"]
                if source != "report":
                    status = band["status"]
                break

    crit = test.get("critical", {})
    if canonical is not None:
        if "low" in crit and canonical < crit["low"]:
            status = "critical_low"
        elif "high" in crit and canonical > crit["high"]:
            status = "critical_high"

    if status in ("low", "critical_low"):
        meaning = test["low"]
    elif status in ("high", "critical_high"):
        meaning = test["high"]
    elif status == "borderline":
        # Which side of the typical range is it on? (e.g. prediabetes = high side,
        # vitamin D "insufficient" = low side)
        below = canonical is not None and canonical < test["range"]["any"][0]
        meaning = test["low"] if below else test["high"]
    else:
        meaning = "This result is within the expected range."

    return LabResult(
        test_id=test["id"],
        name=test["name"],
        panel=test["panel"],
        raw_line=raw_line.strip(),
        value=value,
        unit=unit,
        unit_assumed=unit_assumed,
        ref_low=None if lo is None else round(lo, 3),
        ref_high=None if hi is None else round(hi, 3),
        ref_source=source,
        status=status,
        category=category,
        what=test["what"],
        meaning=meaning,
        ask=list(test.get("ask", [])),
        value_note=value_note,
    )


def table_rows(text: str) -> int:
    """Short lines that read as a lab result ("Hemoglobin 13.2 g/dL 12.0 - 15.5"). A
    lab report with long comments still has these; a letter written in sentences doesn't."""
    return sum(1 for line in text.splitlines()
               if 0 < len(line.split()) < 12 and "\ufffd" not in line and parse_line(line.strip()) is not None)


def analyse_lab_text(text: str, sex: str | None = None) -> LabReport:
    results: list[LabResult] = []
    unrecognised: list[str] = []
    qualitative: list[QualitativeResult] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        q = parse_qualitative(line) if line and "\ufffd" not in line else None
        if q is not None:
            if q.test_id not in seen:
                seen.add(q.test_id)
                qualitative.append(q)
            continue
        if not line or not _NUM_RE.search(line):
            continue
        # U+FFFD marks a character that could not be decoded (e.g. in a PDF):
        # a digit may be missing, so no value is read from this line.
        parsed = None if "\ufffd" in line else parse_line(line)
        if parsed is None:
            if re.search(r"[A-Za-z]{3,}", line):
                unrecognised.append(line)
            continue
        r = interpret(parsed, line, sex)
        if r.test_id in seen:  # keep first occurrence (reports sometimes repeat in summaries)
            continue
        seen.add(r.test_id)
        results.append(r)
    return LabReport(results=results, unrecognised=unrecognised[:30], sex=sex, qualitative=qualitative)


# -------------------------------------------------------------- explanation
_STATUS_WORDS = {
    "low": "lower than the reference range",
    "high": "higher than the reference range",
    "borderline": "borderline",
    "critical_low": "MUCH lower than expected",
    "critical_high": "MUCH higher than expected",
    "normal": "within the reference range",
    "unknown": "could not be compared to a range",
}


_PRETTY_UNITS = {"uIU/mL": "µIU/mL", "umol/L": "µmol/L", "cells/uL": "cells/µL", "ug/L": "µg/L",
                 "x10^9/L": "×10⁹/L", "x10^3/uL": "×10³/µL", "x10^12/L": "×10¹²/L", "x10^6/uL": "×10⁶/µL",
                 "mL/min/1.73m2": "mL/min/1.73m²"}


def pretty_unit(u: str | None) -> str:
    return f" {_PRETTY_UNITS.get(u, u)}" if u else ""


def _fmt(x: float | None) -> str:
    if x is None:
        return "?"
    return f"{x:,.2f}".rstrip("0").rstrip(".")


def _range_text(r: LabResult) -> str:
    if r.ref_low is None and r.ref_high is None:
        return ""
    if r.ref_low is not None and r.ref_high is not None:
        rng = f"{_fmt(r.ref_low)}–{_fmt(r.ref_high)}"
    elif r.ref_high is not None:
        rng = f"below {_fmt(r.ref_high)}"
    else:
        rng = f"above {_fmt(r.ref_low)}"
    src = "your lab's range" if r.ref_source == "report" else "typical adult range"
    return f" ({src}: {rng})"


def explain_lab_report(report: LabReport) -> str:
    quals = report.qualitative
    if not report.results and not quals:
        return (
            "I could not find any lab tests I recognise in this document. If it is a photo, "
            "try a sharper, well-lit, straight-on picture, or type the values in."
        )
    out = []
    n, ab = len(report.results), report.abnormal
    if n:
        out.append(f"I found {n} test result{'s' if n != 1 else ''}. "
                   f"{n - len(ab)} {'is' if n - len(ab) == 1 else 'are'} within range and "
                   f"{len(ab)} {'needs' if len(ab) == 1 else 'need'} attention.")
    if quals:
        names = ", ".join(q.name for q in quals)
        out.append(f"{'I also found' if n else 'I found'} {len(quals)} test{'s' if len(quals) != 1 else ''} "
                   f"reported as positive or negative ({names}).")
    pos = [q.name for q in quals if q.result == "positive"]
    if pos:
        out.append(f"\n**Important:** {', '.join(pos)} {'is' if len(pos) == 1 else 'are'} positive. "
                   "Please make sure your doctor sees this result soon.")
    if report.critical:
        names = ", ".join(r.name for r in report.critical)
        out.append(f"\n**Important:** {names} {'is' if len(report.critical) == 1 else 'are'} far outside the usual "
                   "range. Please contact your doctor today, or seek urgent care if you feel unwell.")
    if ab:
        out.append("\n### Results outside the usual range")
        for r in sorted(ab, key=lambda r: not r.status.startswith("critical")):
            unit = pretty_unit(r.unit)
            cat = f" — {r.category}" if r.category else ""
            out.append(f"- **{r.name}: {_fmt(r.value)}{unit}** is {_STATUS_WORDS[r.status]}{_range_text(r)}{cat}.")
            out.append(f"  - *What it is:* {r.what}")
            out.append(f"  - *What this can mean:* {r.meaning}")
            if r.unit_assumed:
                out.append(f"  - *Note:* the unit was unclear, so I assumed{pretty_unit(r.unit)}. Please check this on the report.")
            if r.value_note:
                out.append(f"  - *Note:* {r.value_note}")
    normal = [r for r in report.results if not r.abnormal]
    if normal:
        out.append("\n### Results within range")
        for r in normal:
            unit = pretty_unit(r.unit)
            cat = f" ({r.category})" if r.category and r.category != "normal" else ""
            note = f" — note: {r.value_note}" if r.value_note else ""
            out.append(f"- {r.name}: {_fmt(r.value)}{unit}{cat}{note}")
    if quals:
        out.append("\n### Positive / negative results")
        for q in quals:
            out.append(f"- **{q.name}: {q.result.capitalize()}**"
                       + (f' (written as "{q.printed}")' if q.printed.lower() != q.result else ""))
            out.append(f"  - *What it is:* {q.what}")
            out.append(f"  - *What this can mean:* {q.meaning}")
    qs = []
    present = {r.test_id: [a for a in kb.find_lab_test(r.name)["aliases"] if len(a) >= 4] for r in report.results}
    for r in ab:
        for q in r.ask:
            # Don't suggest asking for a test that is already on this report.
            redundant = any(tid != r.test_id and any(a in q.lower() for a in aliases) for tid, aliases in present.items())
            if q not in qs and not redundant:
                qs.append(q)
    for q in quals:
        for a in q.ask:
            if a not in qs:
                qs.append(a)
    if qs:
        out.append("\n### Questions you could ask your doctor")
        out += [f"- {q}" for q in qs[:6]]
    out.append("\nReference ranges differ between labs, ages and situations (for example pregnancy). "
               "Your doctor will interpret these results together with your symptoms and history.")
    return "\n".join(out)
