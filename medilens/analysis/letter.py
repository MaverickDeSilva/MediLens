"""Letters, discharge summaries and case reports: documents written in sentences.

MediLens cannot summarise a whole letter safely, so it only explains the
medicines and tests the letter names, found by exact name matching. Numbers in
a letter are not read or interpreted, because a value in a sentence ("compared
to 15.4 last year") has no reliable test, unit or date attached.
"""

from __future__ import annotations

from .. import knowledge as kb
from ..safety.guard import entity_ids

INTRO = ("This looks like a letter or report written in sentences (for example a clinic letter, discharge summary "
         "or case report), not a lab report or a prescription list. MediLens can't summarise a whole letter, but it "
         "can explain the medicines and tests the letter mentions.")


def analyse_letter(text: str) -> dict:
    ids = entity_ids(text)
    return {"medicines": [i[4:] for i in ids if i.startswith("med:")],
            "tests": [i[4:] for i in ids if i.startswith("lab:")]}


def explain_letter(found: dict) -> str:
    meds = {m["id"]: m for m in kb.medications()}
    tests = {t["id"]: t for t in kb.lab_tests() + kb.qualitative_tests()}
    out = [INTRO, ""]
    if not found["medicines"] and not found["tests"]:
        out.append("I couldn't find any medicines or tests that I recognise in it.")
    if found["medicines"]:
        out.append("### Medicines mentioned")
        for mid in sorted(found["medicines"], key=lambda i: meds[i]["name"]):
            m = meds[mid]
            out.append(f"- **{m['name']}**: *{m['class']}.* {m['used_for']}")
            out += [f"  - {t}" for t in m["tips"]]
            if m["side_effects"]:
                out.append(f"  - *Common side effects:* {' '.join(m['side_effects'])}")
            out += [f"  - ⚠️ {w}" for w in m["warnings"]]
        out.append("")
    if found["tests"]:
        out.append("### Tests mentioned")
        for tid in sorted(found["tests"], key=lambda i: tests[i]["name"]):
            out.append(f"- **{tests[tid]['name']}**: {tests[tid]['what']}")
        out.append("")
    out.append("Numbers written in the letter were not read or checked. Please ask your doctor to go through the "
               "letter with you, and never change a medicine because of this explanation.")
    return "\n".join(out)
