"""Curated medical knowledge base: lab tests, medicines, abbreviations, X-ray findings."""

from __future__ import annotations

import difflib
import json
import re
from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).parent


@lru_cache(maxsize=None)
def _load(name: str) -> dict:
    return json.loads((_DIR / name).read_text(encoding="utf-8"))


def lab_tests() -> list[dict]:
    return _load("lab_tests.json")["tests"]


def qualitative_tests() -> list[dict]:
    """Tests reported as positive / negative rather than as a number."""
    return _load("lab_tests.json").get("qualitative", [])


def medications() -> list[dict]:
    return _load("medications.json")["medications"]


def abbreviations() -> dict:
    return _load("abbreviations.json")


def xray_findings() -> dict:
    return _load("xray_findings.json")["findings"]


def with_article(phrase: str) -> str:
    """'a diabetes medicine' / 'an antibiotic'."""
    return ("an " if phrase[:1].lower() in "aeiou" else "a ") + phrase


def _norm(s: str) -> str:
    s = s.lower().replace("µ", "u").replace("μ", "u")
    s = re.sub(r"[^a-z0-9%+/ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@lru_cache(maxsize=None)
def _lab_alias_index() -> dict[str, dict]:
    return {_norm(a): t for t in lab_tests() for a in t["aliases"] + [t["name"]]}


@lru_cache(maxsize=None)
def _med_alias_index() -> dict[str, dict]:
    return {_norm(a): m for m in medications() for a in m["aliases"]}


def find_lab_test(name: str, cutoff: float = 0.86) -> dict | None:
    """Look up a lab test by name/abbreviation, tolerating small OCR errors."""
    idx = _lab_alias_index()
    key = _norm(name)
    if key in idx:
        return idx[key]
    # Strip a trailing method/specimen descriptor e.g. "Hemoglobin (Photometry)".
    key2 = _norm(re.sub(r"\(.*?\)", "", name))
    if key2 in idx:
        return idx[key2]
    if len(key2) < 4:  # short abbreviations must match exactly ("ALC" is not "A1c")
        return None
    # Common OCR letter/digit confusions inside names: hbAlc -> hba1c, Bl2 -> b12.
    for a, b in (("l", "1"), ("i", "1"), ("o", "0"), ("1", "l"), ("0", "o")):
        key3 = re.sub(rf"(?<=[a-z0-9]){a}|{a}(?=[0-9])", b, key2)
        if key3 != key2 and key3 in idx:
            return idx[key3]
    m = difflib.get_close_matches(key2, idx.keys(), n=1, cutoff=cutoff)
    return idx[m[0]] if m else None


@lru_cache(maxsize=None)
def _qualitative_alias_index() -> dict[str, dict]:
    return {_norm(a): t for t in qualitative_tests() for a in t["aliases"] + [t["name"]]}


def find_qualitative_test(name: str) -> dict | None:
    """Exact name match only: no fuzzy matching for a positive/negative result."""
    return _qualitative_alias_index().get(_norm(name))


def find_medication(word: str, cutoff: float = 0.85) -> dict | None:
    idx = _med_alias_index()
    key = _norm(word)
    if key in idx:
        return idx[key]
    if len(key) < 5:
        return None
    m = difflib.get_close_matches(key, idx.keys(), n=1, cutoff=cutoff)
    return idx[m[0]] if m else None


# ----------------------------------------------------------------- units
_UNIT_ALIASES = {
    "g/dl": "g/dL", "gm/dl": "g/dL", "gm%": "g/dL", "g%": "g/dL", "gms/dl": "g/dL", "gm/dL": "g/dL",
    "g/l": "g/L", "gm/l": "g/L",
    "mg/dl": "mg/dL", "mg%": "mg/dL",
    "mg/l": "mg/L",
    "mmol/l": "mmol/L", "mmol/mol": "mmol/mol",
    "umol/l": "umol/L", "micromol/l": "umol/L",
    "pmol/l": "pmol/L", "nmol/l": "nmol/L",
    "meq/l": "mEq/L",
    "u/l": "U/L", "iu/l": "U/L", "units/l": "U/L",
    "miu/l": "mIU/L", "uiu/ml": "uIU/mL", "microiu/ml": "uIU/mL",
    "ng/ml": "ng/mL", "ng/dl": "ng/dL", "pg/ml": "pg/mL", "ug/l": "ug/L",
    "fl": "fL", "pg": "pg", "%": "%", "l/l": "L/L",
    "mm/hr": "mm/hr", "mm/h": "mm/hr", "mm/1st hr": "mm/hr", "mm/1sthr": "mm/hr", "mm in 1st hr": "mm/hr", "mm/1hr": "mm/hr",
    "x10^9/l": "x10^9/L", "10^9/l": "x10^9/L", "x10 9/l": "x10^9/L", "10 9/l": "x10^9/L", "10*9/l": "x10^9/L", "g/l (cells)": "x10^9/L",
    "x10^3/ul": "x10^3/uL", "10^3/ul": "x10^3/uL", "10 3/ul": "x10^3/uL", "x10 3/ul": "x10^3/uL", "10*3/ul": "x10^3/uL",
    "k/ul": "x10^3/uL", "thou/ul": "x10^3/uL", "10^3/mm3": "x10^3/uL", "x10^3/mm3": "x10^3/uL",
    "x10^12/l": "x10^12/L", "10^12/l": "x10^12/L", "10 12/l": "x10^12/L", "10*12/l": "x10^12/L",
    "x10^6/ul": "x10^6/uL", "10^6/ul": "x10^6/uL", "mill/cumm": "x10^6/uL", "million/cumm": "x10^6/uL",
    "million/ul": "x10^6/uL", "mil/ul": "x10^6/uL", "millions/cumm": "x10^6/uL", "m/ul": "x10^6/uL", "10 6/ul": "x10^6/uL",
    "/cumm": "cells/uL", "cells/cumm": "cells/uL", "/cu mm": "cells/uL", "cells/cu mm": "cells/uL", "/mm3": "cells/uL",
    "cells/mm3": "cells/uL", "/ul": "cells/uL", "cells/ul": "cells/uL", "/c.mm": "cells/uL", "/cmm": "cells/uL",
    "lakhs/cumm": "lakhs/cumm", "lakh/cumm": "lakhs/cumm", "lakhs/cu mm": "lakhs/cumm", "lakhs/ul": "lakhs/cumm",
    "ml/min/1.73m2": "mL/min/1.73m2", "ml/min/1.73 m2": "mL/min/1.73m2", "ml/min/1.73m^2": "mL/min/1.73m2", "ml/min": "mL/min/1.73m2",
    "ratio": "ratio",
}


def normalise_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().lower().replace("µ", "u").replace("μ", "u").replace("³", "^3").replace("²", "2")
    s = s.replace("×", "x").replace(" x ", "x").replace("cu.mm", "cumm").replace("c.mm", "cumm")
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s+", " ", s)
    if s in _UNIT_ALIASES:
        return _UNIT_ALIASES[s]
    s2 = s.replace(" ", "")
    for k, v in _UNIT_ALIASES.items():
        if k.replace(" ", "") == s2:
            return v
    return None


# Units that are numerically identical for our purposes.
_EQUIV = {"mEq/L": "mmol/L", "uIU/mL": "mIU/L", "ug/L": "ng/mL", "x10^3/uL": "x10^9/L", "x10^6/uL": "x10^12/L"}


def unit_conversion(test: dict, unit: str | None) -> tuple[float, float] | None:
    """(factor, offset) to convert the test's canonical unit into ``unit``."""
    if unit is None:
        return None
    units = test["units"]
    if unit in units:
        return tuple(units[unit])
    alt = _EQUIV.get(unit)
    if alt and alt in units:
        return tuple(units[alt])
    for u, conv in units.items():
        if _EQUIV.get(u) == unit:
            return tuple(conv)
    return None
