"""Output guardrails applied to anything the language model generates."""

from __future__ import annotations

import re
from functools import lru_cache

from .. import DISCLAIMER
from .. import knowledge as kb


@lru_cache(maxsize=1)
def _entity_index() -> tuple[re.Pattern, dict[str, str], dict[str, list[str]]]:
    """Every lab-test, medicine and X-ray-finding alias (>= 3 chars) -> entity id.
    Short abbreviations (ESR, TSH, LDL...) matter: a small model drifting to
    "ESR is a marker of inflammation" must be caught."""
    alias_to_id: dict[str, str] = {}
    for t in kb.lab_tests() + kb.qualitative_tests():
        for a in t["aliases"] + [t["name"]]:
            alias_to_id[a.lower()] = f"lab:{t['id']}"
    for m in kb.medications():
        for a in m["aliases"] + [m["name"]]:
            alias_to_id[a.lower()] = f"med:{m['id']}"
    for label, f in kb.xray_findings().items():
        for a in f.get("aliases", []):
            alias_to_id[a.lower()] = f"xray:{label}"
    alias_to_id = {a: i for a, i in alias_to_id.items() if len(a) >= 3}
    by_id: dict[str, list[str]] = {}
    for a, i in alias_to_id.items():
        by_id.setdefault(i, []).append(a)
    alts = sorted(alias_to_id, key=len, reverse=True)
    rx = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a in alts) + r")(?![a-z0-9])")
    return rx, alias_to_id, by_id


def ungrounded_entities(answer: str, reference: str) -> list[str]:
    """Medicines / lab tests named in a generated answer that appear nowhere in
    the question or trusted context. Small models sometimes answer about the
    wrong drug; any such answer is rejected."""
    rx, alias_to_id, by_id = _entity_index()
    ref = reference.lower()
    bad = []
    for m in rx.finditer(answer.lower()):
        eid = alias_to_id[m.group(1)]
        if not any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", ref) for a in by_id[eid]):
            bad.append(m.group(1))
    return sorted(set(bad))


_NUMBER = re.compile(r"(?<![A-Za-z0-9.,])(\d+(?:[.,]\d+)*)")


def _numbers(text: str) -> set[float]:
    """Numeric values written in text. Digits inside names (B12, HbA1c, T4)
    are not numbers; thousands separators are ignored ("7,800" == 7800)."""
    out = set()
    for tok in _NUMBER.findall(text):
        tok = tok.rstrip(".,")
        candidates = {tok.replace(",", "")}
        if re.fullmatch(r"\d+,\d{1,2}", tok):  # decimal comma
            candidates.add(tok.replace(",", "."))
        for c in candidates:
            try:
                out.add(float(c))
            except ValueError:
                pass
    return out


def ungrounded_numbers(answer: str, reference: str) -> list[str]:
    """Numbers in a generated answer that appear nowhere in the question or
    trusted context. MediLens never lets a neural network invent a value,
    range or dose (e.g. "Your Free T4 is 1.7 ng/dL" when no Free T4 result
    was given), so any such answer is rejected."""
    ref = _numbers(reference)
    bad = []
    for tok in _NUMBER.findall(answer):
        tok = tok.rstrip(".,")
        if tok and not (_numbers(tok) & ref):
            bad.append(tok)
    return sorted(set(bad))


# Fixed sentences the fine-tuning data uses to open and close answers. They are
# safe whatever the context says, so they need no support from it.
SAFE_SENTENCES = {
    "sure.", "of course.", "here's a simple explanation.", "happy to help.",
    "your doctor can tell you what this means for you personally.",
    "please discuss this with your doctor, who knows your full health history.",
    "it's a good idea to go over this with your doctor.",
    "always follow the instructions from your doctor or pharmacist.",
    "only a radiologist or doctor can confirm what an x-ray shows.",
    "because it is far from the usual range, please contact your doctor today.",
}
_STOP = set("""
about above after again against also always another because been before being below between both cannot
could does doing done down during each from further have having here into itself just more most much must
need needs often only other over same should some such than that their them then there these they this
those through under until very were what when where which while will with would your yours yourself
""".split())


def _content_words(text: str) -> list[str]:
    return [w.rstrip("s") for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP]


def _trigrams(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(w[i:i + 3]) for i in range(len(w) - 2)}


def unsupported_sentences(answer: str, reference: str, min_support: float = 0.5) -> list[str]:
    """Generated sentences that are not built from the trusted reference: fewer
    than half of their three-word sequences occur in it (for very short
    sentences, fewer than 60% of their content words). Fixed safe opening and
    closing sentences are exempt.

    Pass the passages about the entity that was asked about, not every
    retrieved passage: in evaluation, a model answered questions about folic
    acid, amoxicillin and cetirizine with sentences copied from the uric acid,
    co-amoxiclav and loratadine passages that retrieval had also supplied, and
    asked about amlodipine it listed a steroid's side effects under one of
    amlodipine's brand names. Paraphrases are rejected too; the user then gets
    the curated text instead, trading some fluency for safety."""
    ref_tri, ref_words = _trigrams(reference), set(_content_words(reference))
    bad = []
    for s in _sentences(answer):
        if not s or s.strip().lower() in SAFE_SENTENCES:
            continue
        tri = _trigrams(s)
        if tri:
            ok = len(tri & ref_tri) / len(tri) >= min_support
        else:
            words = _content_words(s)
            ok = not words or sum(w in ref_words for w in words) / len(words) >= 0.6
        if not ok:
            bad.append(s)
    return bad


_HIGH = re.compile(r"\b(high|higher|raised|elevated|increased|above)\b", re.I)
_LOW = re.compile(r"\b(low|lower|reduced|decreased|below|deficien\w*)\b", re.I)


def wrong_direction(answer: str, question: str) -> bool:
    """The question asks what a high (or low) value means, but the answer never
    talks about high (or low) values. Found in evaluation: asked "What does a
    high creatinine mean?", a model explained only that low creatinine is
    usually not a concern, which someone with a high result could misread as
    reassurance."""
    asks_high, asks_low = bool(_HIGH.search(question)), bool(_LOW.search(question))
    if asks_high and not asks_low:
        return not _HIGH.search(answer)
    if asks_low and not asks_high:
        return not _LOW.search(answer)
    return False


def _mentions(term: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


@lru_cache(maxsize=1)
def _medicine_groups() -> list[list[str]]:
    """Generic names of the different medicines that share one knowledge-base
    entry, such as "Loratadine / Fexofenadine / Desloratadine"."""
    groups = []
    for m in kb.medications():
        outside = re.sub(r"\(.*?\)", "", m["name"])
        inside = re.findall(r"\((.*?)\)", m["name"])
        parts = outside.split("/") if "/" in outside else inside[0].split("/") if inside else []
        aliases = {a.lower() for a in m["aliases"]}
        names = [p.strip().lower() for p in parts if p.strip().lower() in aliases]
        if len(names) >= 2:
            groups.append(names)
    return groups


def sibling_medicines(answer: str, question: str) -> list[str]:
    """Other medicines from the same knowledge-base entry that the answer talks
    about instead of the one asked about. Found in evaluation: asked "How
    should I take desloratadine?", models answered only "Fruit juice can reduce
    how well fexofenadine works", a tip from the shared loratadine /
    fexofenadine / desloratadine entry that is about a different medicine."""
    q, a = question.lower(), answer.lower()
    bad = []
    for names in _medicine_groups():
        asked = [n for n in names if _mentions(n, q)]
        if asked and not any(_mentions(n, a) for n in asked):
            bad += [n for n in names if n not in asked and _mentions(n, a)]
    return sorted(set(bad))


def entity_ids(text: str) -> list[str]:
    """Knowledge-base ids ("lab:hba1c", "med:metformin") of entities named in text."""
    rx, alias_to_id, _ = _entity_index()
    return sorted({alias_to_id[m.group(1)] for m in rx.finditer(text.lower())})


def unanswered_entities(answer: str, question: str) -> list[str]:
    """Medicines / lab tests the question asks about that the answer never mentions."""
    rx, alias_to_id, by_id = _entity_index()
    ans = answer.lower()
    missing = []
    for m in rx.finditer(question.lower()):
        eid = alias_to_id[m.group(1)]
        if not any(re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", ans) for a in by_id[eid]):
            missing.append(m.group(1))
    return sorted(set(missing))

_DOSE_Q = re.compile(
    r"(how\s+(much|many)\s+.*(take|give|have))"
    r"|(increase|decrease|double|halve|reduce|change|adjust|skip|stop|lower|raise)\s+(?:[\w-]+\s+){0,3}?"
    r"(dose|doses|dosage|medicine|medication|tablets?|pills?|insulin)"
    r"|can\s+i\s+(stop|skip|take\s+(two|2|extra|more|another))",
    re.I,
)
_DIAGNOSIS = re.compile(r"\byou\s+(definitely|certainly|clearly|surely)\s+have\b|\byou\s+have\s+(cancer|tumou?r|leukemia|leukaemia)\b", re.I)
_DOSE_INSTRUCTION = re.compile(r"\b(take|give|use|increase|decrease|reduce)\b[^.]*\b\d+(\.\d+)?\s*(mg|mcg|g|ml|units?|tablets?|pills?)\b", re.I)


def is_dose_question(text: str) -> bool:
    return bool(_DOSE_Q.search(text))


DOSE_NOTICE = (
    "I can't advise on changing, starting or stopping a medicine or its dose. "
    "Please ask your doctor or pharmacist; they know your full situation."
)


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text.strip())


def filter_generated(reply: str, context: str = "") -> str:
    """Remove generated sentences that give dose instructions not present in
    the trusted context, and soften overconfident diagnostic claims."""
    keep = []
    for s in _sentences(reply):
        m = _DOSE_INSTRUCTION.search(s)
        if m and m.group(0) not in context:
            nums = re.findall(r"\d+(?:\.\d+)?", m.group(0))
            if not all(n in context for n in nums):
                continue
        if _DIAGNOSIS.search(s):
            s = _DIAGNOSIS.sub("this could be related to", s)
        keep.append(s)
    return " ".join(keep).strip()


def looks_degenerate(reply: str) -> bool:
    """Catch the failure modes of small LMs: empty, very short or looping text."""
    words = reply.split()
    if len(words) < 6:
        return True
    uniq = len(set(w.lower() for w in words)) / len(words)
    if uniq < 0.35:
        return True
    trigrams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
    return bool(trigrams) and max(trigrams.count(t) for t in set(trigrams)) > 3


def with_disclaimer(text: str) -> str:
    return f"{text.rstrip()}\n\n_{DISCLAIMER}_"
