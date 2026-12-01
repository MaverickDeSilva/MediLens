"""Prescription understanding: decode medicine names, strengths and
abbreviations ("1 tab BD pc x 5/7") into plain language.

MediLens explains what is written; it never suggests a different dose.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .. import knowledge as kb

_STRENGTH_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mg|mcg|µg|ug|g|ml|iu|units?|%)(?![a-z])", re.I)
_PATTERN_RE = re.compile(r"(?<![\d.])([0-9½]{1,2})\s*[-–]\s*([0-9½]{1,2})\s*[-–]\s*([0-9½]{1,2})(?:\s*[-–]\s*([0-9½]{1,2}))?(?![\d.])")
_DAYS_RE = re.compile(
    r"(?:x|for|×)\s*(\d+)\s*(days?|d|weeks?|wks?|w|months?|m)\b|(?<![\d/])(\d+)\s*/\s*(7|52|12)(?!\d)",
    re.I,
)
_QH_RE = re.compile(r"\bq\s*(\d{1,2})\s*h(?:rs?|ourly)?\b", re.I)


@dataclass
class MedicationLine:
    raw_line: str
    medication_id: str | None
    name: str
    strength: str | None
    form: str | None
    how_often: str | None
    timing: str | None
    route: str | None
    duration: str | None
    as_needed: bool
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Prescription:
    items: list[MedicationLine]
    unrecognised: list[str]
    interactions: list[str]

    def to_dict(self) -> dict:
        return {
            "items": [i.to_dict() for i in self.items],
            "unrecognised": self.unrecognised,
            "interactions": self.interactions,
        }


def _tokens(line: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z\-+/]*", line)


def _find_med(line: str) -> tuple[dict | None, str | None]:
    toks = _tokens(line)
    # Try 3-, 2- then 1-word phrases so "folic acid" wins over "acid".
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            phrase = " ".join(toks[i : i + n])
            med = kb.find_medication(phrase)
            if med:
                return med, phrase
    return None, None


def _lookup(table: dict, line: str) -> str | None:
    low = " " + re.sub(r"[.\s]+", " ", line.lower()) + " "
    hits = []
    for abbr, meaning in table.items():
        if re.search(rf"(?<![a-z]){re.escape(abbr)}(?![a-z])", low):
            hits.append(meaning)
    return ", ".join(dict.fromkeys(hits)) or None


def _pattern_text(m: re.Match) -> str:
    parts = [p for p in m.groups() if p is not None]
    slots = ["morning", "afternoon", "night"] if len(parts) == 3 else ["morning", "afternoon", "evening", "night"]
    said = [f"{p} in the {s}" if s != "night" else f"{p} at night" for p, s in zip(parts, slots) if p not in ("0",)]
    return ", ".join(said) if said else None


def parse_line(line: str) -> MedicationLine | None:
    med, matched = _find_med(line)
    if med is None:
        return None
    ab = kb.abbreviations()
    strength = None
    sm = _STRENGTH_RE.search(line)
    if sm:
        strength = f"{sm.group(1)} {sm.group(2)}"

    how_often = None
    pm = _PATTERN_RE.search(line)
    if pm:
        how_often = _pattern_text(pm)
    qh = _QH_RE.search(line)
    if not how_often and qh:
        how_often = f"every {qh.group(1)} hours"
    if not how_often:
        how_often = _lookup(ab["frequency"], line)
    as_needed = bool(re.search(r"(?<![a-z])(prn|sos|as needed|when needed|if needed|when required)(?![a-z])", line, re.I))

    duration = None
    dm = _DAYS_RE.search(line)
    if dm:
        if dm.group(1):
            n, u = dm.group(1), dm.group(2).lower()
            unit = "days" if u.startswith("d") else "weeks" if u.startswith("w") else "months"
            duration = f"for {n} {unit if n != '1' else unit[:-1]}"
        else:
            n, d = dm.group(3), dm.group(4)
            unit = {"7": "days", "52": "weeks", "12": "months"}[d]
            duration = f"for {n} {unit if n != '1' else unit[:-1]}"

    timing = _lookup(ab["timing"], line)
    if not timing:
        if re.search(r"after (food|meals?)", line, re.I):
            timing = "after food"
        elif re.search(r"before (food|meals?)", line, re.I):
            timing = "before food"
        elif re.search(r"with (food|meals?)", line, re.I):
            timing = "with food"

    return MedicationLine(
        raw_line=line.strip(),
        medication_id=med["id"],
        name=med["name"],
        strength=strength,
        form=_lookup(ab["form"], line),
        how_often=how_often,
        timing=timing,
        route=_lookup(ab["route"], line),
        duration=duration,
        as_needed=as_needed,
        info={k: med[k] for k in ("class", "used_for", "tips", "side_effects", "warnings")},
    )


# Pairs worth double-checking with a pharmacist (not an exhaustive interaction checker).
_GROUPS = {
    "nsaid": {"ibuprofen", "diclofenac"},
    "antiplatelet": {"aspirin", "clopidogrel"},
    "anticoag": {"warfarin"},
    "binder": {"antacid", "iron", "calcium_supplement"},
    "absorbs_poorly_with_binders": {"ciprofloxacin", "doxycycline", "levothyroxine"},
    "raas": {"losartan", "telmisartan", "enalapril"},
}
_RULES = [
    ({"nsaid", "anticoag"}, "An anti-inflammatory painkiller together with warfarin increases bleeding risk."),
    ({"antiplatelet", "anticoag"}, "Combining blood thinners increases bleeding risk; this is sometimes intended, but should be confirmed."),
    ({"nsaid", "antiplatelet"}, "An anti-inflammatory painkiller with aspirin/clopidogrel increases stomach bleeding risk."),
    ({"binder", "absorbs_poorly_with_binders"}, "Antacids, iron or calcium can stop some medicines (e.g. ciprofloxacin, doxycycline, levothyroxine) being absorbed; they usually need to be taken a few hours apart."),
]


def check_interactions(ids: set[str]) -> list[str]:
    present = {g for g, members in _GROUPS.items() if ids & members}
    notes = [msg for need, msg in _RULES if need <= present]
    if len(ids & _GROUPS["nsaid"]) >= 2:
        notes.append("Two anti-inflammatory painkillers (NSAIDs) together add side effects without much extra benefit.")
    if len(ids & _GROUPS["raas"]) >= 2:
        notes.append("Two medicines that act on the same blood-pressure system (ACE inhibitor/ARB) are rarely combined.")
    if "ssri" in ids and "tramadol" in ids:
        notes.append("Tramadol with an SSRI antidepressant can, rarely, cause serotonin syndrome or seizures.")
    if "clopidogrel" in ids and "omeprazole" in ids:
        notes.append("Omeprazole/esomeprazole may reduce how well clopidogrel works; pantoprazole is often preferred.")
    return notes


def analyse_prescription_text(text: str) -> Prescription:
    items, unrecognised = [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        item = None if "\ufffd" in line else parse_line(line)  # U+FFFD: undecodable character
        if item:
            items.append(item)
        elif _STRENGTH_RE.search(line) and re.search(r"[A-Za-z]{4,}", line) and len(line.split()) <= 15:
            # Prescription items are short lines; a long sentence is not one.
            unrecognised.append(line)
    inter = check_interactions({i.medication_id for i in items if i.medication_id})
    return Prescription(items=items, unrecognised=unrecognised, interactions=inter)


def explain_prescription(p: Prescription) -> str:
    if not p.items and not p.unrecognised:
        return ("I could not find any medicines I recognise. Prescriptions are often handwritten; "
                "please ask your pharmacist to read it with you, or type the medicine names in.")
    out = []
    for i in p.items:
        out.append(f"### {i.name}")
        out.append(f"*{i.info['class']}.* {i.info['used_for']}")
        parts = [x for x in (i.strength, i.form) if x]
        how = [x for x in (i.how_often, i.timing, i.route, i.duration) if x]
        if i.as_needed and not any("needed" in h for h in how):
            how.append("only when needed")
        if parts or how:
            out.append(f"- **As written:** {' '.join(parts) + (' — ' if parts and how else '')}{', '.join(how)}.")
        for t in i.info["tips"]:
            out.append(f"- {t}")
        if i.info["side_effects"]:
            out.append(f"- *Common side effects:* {' '.join(i.info['side_effects'])}")
        for w in i.info["warnings"]:
            out.append(f"- ⚠️ {w}")
        out.append("")
    if p.unrecognised:
        out.append("### Items I could not identify")
        out += [f"- `{u}` — please ask your pharmacist what this is." for u in p.unrecognised]
        out.append("")
    if p.interactions:
        out.append("### Worth checking with your pharmacist")
        out += [f"- {n}" for n in p.interactions]
        out.append("")
    out.append("Always take your medicines exactly as your doctor or pharmacist told you. "
               "Never change a dose or stop a medicine based on this explanation.")
    return "\n".join(out)
