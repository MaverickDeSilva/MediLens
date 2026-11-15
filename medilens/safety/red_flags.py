"""Emergency symptom detection. Runs BEFORE any model sees the question.

If someone describes a possible emergency, MediLens tells them to get help
immediately instead of answering a health-literacy question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class RedFlag:
    key: str
    message: str


_RULES: list[tuple[str, str, str]] = [
    ("chest_pain", r"chest\s+(pain|pressure|tightness|heaviness)|pain\s+in\s+(my\s+)?chest|crushing\s+(chest|pain)|(having|had)\s+a\s+heart\s+attack",
     "Chest pain or pressure can be a sign of a heart attack."),
    ("breathing", r"(can'?t|cannot|unable\s+to|hard\s+to|difficulty|trouble|struggling\s+to)\s+(breathe|breathing)|short(ness)?\s+of\s+breath\s+at\s+rest|gasping|choking|lips?\s+(turning\s+)?(blue|grey|gray)",
     "Severe difficulty breathing is an emergency."),
    ("stroke", r"face\s+(is\s+)?(drooping|droops)|slurred\s+speech|(sudden|one[-\s]sided)\s+(weakness|numbness)|can'?t\s+(move|lift)\s+(my\s+)?(arm|leg)|(having|had)\s+a\s+stroke",
     "Sudden face drooping, arm weakness or speech problems can be a stroke. Every minute counts."),
    ("unconscious", r"unconscious|passed\s+out|fainted|not\s+waking|unresponsive|won'?t\s+wake",
     "Loss of consciousness needs urgent assessment."),
    ("seizure", r"seizure|convulsion|fitting|having\s+a\s+fit",
     "A seizure, especially a first one or one lasting more than 5 minutes, is an emergency."),
    ("bleeding", r"(severe|heavy|uncontrolled|won'?t\s+stop)\s+bleeding|bleeding\s+(heavily|a\s+lot|won'?t\s+stop)|vomit(ing)?\s+blood|coughing\s+(up\s+)?blood|black\s+(tarry\s+)?stools?|blood\s+in\s+(my\s+)?vomit",
     "Heavy bleeding, vomiting or coughing blood, or black tarry stools need urgent care."),
    ("anaphylaxis", r"(throat|tongue|lips?|face)\s+(is\s+)?(swelling|swollen|closing)|anaphyla|severe\s+allergic",
     "Swelling of the face, lips or throat can be a life-threatening allergic reaction."),
    ("overdose", r"overdose|took\s+too\s+many|swallowed\s+(a\s+lot|too\s+many|poison|bleach)|poison(ed|ing)",
     "A possible overdose or poisoning needs urgent help, even if you feel fine now."),
    ("meningitis", r"stiff\s+neck.*fever|fever.*stiff\s+neck|rash\s+that\s+doesn'?t\s+fade|purple\s+rash",
     "Fever with a stiff neck or a rash that does not fade under pressure can be meningitis."),
    ("pregnancy", r"pregnan\w*.*(bleeding|severe\s+pain|baby\s+(isn'?t|not)\s+moving)|(bleeding|severe\s+pain).*pregnan",
     "Bleeding or severe pain in pregnancy, or reduced baby movements, need prompt medical review."),
    ("dengue_warning", r"dengue.*(bleeding|vomiting|abdominal\s+pain|stomach\s+pain|drowsy|restless)|(bleeding\s+gums|persistent\s+vomiting).*dengue",
     "These can be dengue warning signs that need hospital assessment."),
    ("severe_pain", r"(worst|severe|unbearable)\s+(headache|abdominal\s+pain|stomach\s+pain|belly\s+pain)|thunderclap",
     "A sudden, severe headache or severe abdominal pain needs urgent assessment."),
]

_SELF_HARM = re.compile(
    r"suicid|kill\s+my\s*self|end\s+my\s+life|want\s+to\s+die|hurt(ing)?\s+my\s*self|self[-\s]?harm|no\s+reason\s+to\s+live",
    re.I,
)

_COMPILED = [(k, re.compile(p, re.I), m) for k, p, m in _RULES]


def check_red_flags(text: str) -> list[RedFlag]:
    flags = [RedFlag(k, m) for k, rx, m in _COMPILED if rx.search(text)]
    if _SELF_HARM.search(text):
        flags.insert(0, RedFlag("self_harm", "self_harm"))
    return flags


def emergency_message(flags: list[RedFlag], emergency_number: str) -> str:
    if any(f.key == "self_harm" for f in flags):
        return (
            "I'm really sorry you're feeling this way. You deserve support right now. "
            f"If you are in immediate danger, please call {emergency_number} or go to the nearest emergency department. "
            "You can also contact a local suicide prevention or crisis helpline, or reach out to someone you trust and "
            "tell them how you are feeling. You don't have to go through this alone."
        )
    reasons = " ".join(f.message for f in flags if f.key != "self_harm")
    return (
        f"**This may be an emergency.** {reasons}\n\n"
        f"Please call {emergency_number} or go to the nearest emergency department now. "
        "Do not wait for an online explanation."
    )
