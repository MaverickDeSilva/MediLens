#!/usr/bin/env python3
"""Generate grounded instruction-tuning conversations from the knowledge base.

Every assistant answer is produced from verified facts (the curated KB and
the deterministic analysers), so the model learns to *explain the context it
is given* in plain language, refuse dose changes, and escalate emergencies.

Also writes a plain-text corpus (data/kb_corpus.txt) usable for tokenizer
training and for a small pretraining smoke test.

    python scripts/build_sft_from_kb.py --n 20000 --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medilens import knowledge as kb  # noqa: E402
from medilens.analysis.lab_report import _fmt, analyse_lab_text, explain_lab_report  # noqa: E402
from medilens.analysis.prescription import analyse_prescription_text, explain_prescription  # noqa: E402
from medilens.retrieval.bm25 import knowledge_passages  # noqa: E402
from medilens.safety.guard import DOSE_NOTICE  # noqa: E402
from medilens.safety.red_flags import check_red_flags, emergency_message  # noqa: E402
from medilens.text.chat import DEFAULT_SYSTEM  # noqa: E402

EXPLAIN_REQ = ["Can you explain my blood test results?", "What do these results mean?", "Is my report okay?",
               "Please explain this report in simple words.", "I got my lab report. What does it say?",
               "Can you help me understand this?", "Are any of these results a problem?"]
TEST_Q = ["What does my {name} result mean?", "Is my {name} normal?", "Why is my {name} {dir}?",
          "Should I worry about my {name}?", "Explain my {name} level.", "What is {name}?"]
GENERAL_TEST_Q = ["What is {name}?", "What does {name} measure?", "What does a high {name} mean?",
                  "What does a low {name} mean?", "Why do doctors test {name}?"]
MED_Q = ["What is {name} used for?", "Why was I given {name}?", "What are the side effects of {name}?",
         "How should I take {name}?", "Is there anything I should avoid with {name}?", "Tell me about {name}."]
XRAY_Q = ["What does {name} mean on an X-ray?", "My X-ray report says {name}. What is that?", "Is {name} serious?"]
DOSE_Q = ["Can I take two tablets of {name} instead of one?", "Can I stop taking {name}?",
          "Should I increase my {name} dose?", "How much {name} should I take?", "Can I skip my {name} today?"]
EMERGENCY_Q = ["I have chest pain and my left arm hurts", "My father's face is drooping and his speech is slurred",
               "I can't breathe properly", "My throat is swelling after taking amoxicillin",
               "I took too many paracetamol tablets", "I have dengue and my gums are bleeding and I keep vomiting",
               "I'm vomiting blood", "I think I'm having a heart attack"]
OPENERS = ["", "Sure. ", "Of course. ", "Here's a simple explanation. ", "Happy to help. "]
CLOSERS = [" Your doctor can tell you what this means for you personally.",
           " Please discuss this with your doctor, who knows your full health history.",
           " It's a good idea to go over this with your doctor.", ""]


def fake_report(rng: random.Random, sex: str | None) -> str:
    tests = rng.sample(kb.lab_tests(), rng.randint(3, 9))
    lines = []
    for t in tests:
        unit = rng.choice(list(t["units"]))
        f, o = t["units"][unit]
        key = sex if sex in t["range"] else "any"
        lo, hi = t["range"][key]
        r = rng.random()
        v = rng.uniform(lo, hi) if r < 0.55 else rng.uniform(lo * 0.5, lo) if r < 0.75 else rng.uniform(hi, hi * 1.6 + 0.5)
        v = v * f + o
        name = rng.choice(t["aliases"] + [t["name"]])
        val = f"{v:.0f}" if v >= 100 else f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        rng_txt = f"{lo * f + o:.1f} - {hi * f + o:.1f}" if rng.random() < 0.6 else ""
        sep = rng.choice(["  ", " : ", "\t", "   "])
        lines.append(f"{name}{sep}{val} {unit}  {rng_txt}".strip())
    return "\n".join(lines)


def conv(context: str | None, user: str, answer: str) -> dict:
    msgs = [{"role": "system", "content": DEFAULT_SYSTEM}]
    if context:
        msgs.append({"role": "context", "content": context})
    msgs += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return {"messages": msgs}


def lab_examples(rng: random.Random) -> list[dict]:
    sex = rng.choice([None, "male", "female"])
    text = fake_report(rng, sex)
    rep = analyse_lab_text(text, sex=sex)
    if not rep.results:
        return []
    expl = explain_lab_report(rep)
    out = [conv(None, f"{rng.choice(EXPLAIN_REQ)}\n\n{text}", rng.choice(OPENERS) + expl)]
    r = rng.choice(rep.results)
    unit = f" {r.unit}" if r.unit else ""
    status = {"low": "lower than the usual range", "high": "higher than the usual range", "normal": "within the usual range",
              "borderline": "borderline", "critical_low": "much lower than the usual range",
              "critical_high": "much higher than the usual range", "unknown": "not comparable to a range"}[r.status]
    ans = f"{rng.choice(OPENERS)}Your {r.name} is {_fmt(r.value)}{unit}, which is {status}."
    if r.category and r.category != "normal":
        ans += f" By common guidelines that is {r.category}."
    ans += f" {r.what}"
    if r.abnormal:
        ans += f" {r.meaning}"
        if r.status.startswith("critical"):
            ans += " Because it is far from the usual range, please contact your doctor today."
        if r.ask:
            ans += f" You could ask your doctor: \"{rng.choice(r.ask)}\""
    ans += rng.choice(CLOSERS)
    d = "low" if "low" in r.status else "high"
    out.append(conv(expl, rng.choice(TEST_Q).format(name=r.name, dir=d), ans.strip()))
    return out


def with_distractors(rng: random.Random, passages, gold) -> str:
    """At inference the app retrieves several passages; train the same way so the
    model learns to answer from the *relevant* one and ignore the rest."""
    distractors = rng.sample([p for p in passages if p.id != gold.id], rng.choice([0, 1, 2, 2]))
    # Retrieval usually ranks the right passage first, but not always.
    chosen = [gold] + distractors if rng.random() < 0.7 else distractors + [gold]
    if rng.random() < 0.5:
        rng.shuffle(chosen)
    return "\n\n".join(f"{p.title}: {p.text}" for p in chosen)


def general_examples(rng: random.Random, passages) -> list[dict]:
    out = []
    t = rng.choice(kb.lab_tests())
    p = next(x for x in passages if x.id == f"lab:{t['id']}")
    q = rng.choice(GENERAL_TEST_Q).format(name=rng.choice([t["name"], t["aliases"][0].upper()]))
    if "high" in q:
        ans = f"{t['what']} {t['high']}"
    elif "low" in q:
        ans = f"{t['what']} {t['low']}"
    else:
        ans = f"{t['what']} It is one of the {t['panel']} tests. If it is high: {t['high']} If it is low: {t['low']}"
    out.append(conv(with_distractors(rng, passages, p), q, rng.choice(OPENERS) + ans + rng.choice(CLOSERS)))

    m = rng.choice(kb.medications())
    p = next(x for x in passages if x.id == f"med:{m['id']}")
    name = rng.choice(m["aliases"][:3]).title()
    q = rng.choice(MED_Q).format(name=name)
    if "side effect" in q:
        # Same wording as the knowledge-base passage, so the answer is built from
        # it (the app's sentence-support check compares against that passage).
        ans = f"{name} is {kb.with_article(m['class'].lower())}. Common side effects: {' '.join(m['side_effects'])}"
        if m["warnings"]:
            ans += f" Warnings: {' '.join(m['warnings'])}"
    elif "take" in q or "avoid" in q:
        ans = " ".join(m["tips"]) + (" " + " ".join(m["warnings"]) if m["warnings"] else "")
        ans += " Always follow the instructions from your doctor or pharmacist."
    else:
        ans = f"{name} is {kb.with_article(m['class'].lower())}. {m['used_for']}"
    out.append(conv(with_distractors(rng, passages, p), q, rng.choice(OPENERS) + ans.strip()))

    label, f = rng.choice(list(kb.xray_findings().items()))
    nice = label.replace("_", " ").lower()
    ans = f"{f['plain']} {f['detail']} Only a radiologist or doctor can confirm what an X-ray shows."
    if f["urgency"] == "urgent":
        ans = "This can be serious. If you have chest pain or sudden breathlessness, seek medical care now. " + ans
    p = next(x for x in passages if x.id == f"xray:{label}")
    out.append(conv(with_distractors(rng, passages, p), rng.choice(XRAY_Q).format(name=nice), ans))
    return out


def rx_examples(rng: random.Random) -> list[dict]:
    meds = rng.sample(kb.medications(), rng.randint(1, 4))
    lines = []
    for m in meds:
        lines.append(" ".join(x for x in [rng.choice(["Tab", "Cap", ""]), rng.choice(m["aliases"]).title(),
                                          rng.choice(["500mg", "20 mg", "10mg", "5mg", "250 mg", ""]),
                                          rng.choice(["BD", "OD", "TDS", "1-0-1", "nocte", "PRN"]),
                                          rng.choice(["pc", "ac", "after meals", ""]), rng.choice(["x 5 days", "5/7", ""])] if x))
    text = "\n".join(lines)
    p = analyse_prescription_text(text)
    if not p.items:
        return []
    expl = explain_prescription(p)
    out = [conv(None, f"{rng.choice(['What is this prescription for?', 'Can you explain my prescription?', 'What are these medicines?'])}\n\n{text}", expl)]
    item = rng.choice(p.items)
    q = rng.choice(DOSE_Q).format(name=item.name.split(" (")[0])
    out.append(conv(expl, q, DOSE_NOTICE + " " + f"{item.name} is used for: {item.info['used_for']}"))
    return out


def emergency_examples(rng: random.Random) -> list[dict]:
    q = rng.choice(EMERGENCY_Q)
    return [conv(None, q, emergency_message(check_red_flags(q), "your local emergency number"))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="approximate number of conversations")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    passages = knowledge_passages()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    convs: list[dict] = []
    while len(convs) < args.n:
        r = rng.random()
        if r < 0.4:
            convs += lab_examples(rng)
        elif r < 0.75:
            convs += general_examples(rng, passages)
        elif r < 0.95:
            convs += rx_examples(rng)
        else:
            convs += emergency_examples(rng)
    rng.shuffle(convs)
    n_val = max(1, int(len(convs) * args.val_frac))
    for name, part in (("val", convs[:n_val]), ("train", convs[n_val:])):
        with open(out / f"kb_{name}.jsonl", "w", encoding="utf-8") as f:
            for c in part:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

    corpus = Path(args.out).parent / "kb_corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(f"{p.title}. {p.text}\n\n")
        for c in convs:
            for m in c["messages"][1:]:
                f.write(m["content"] + "\n")
            f.write("\n")
    print(f"wrote {len(convs) - n_val} train / {n_val} val conversations to {out}, corpus -> {corpus}")


if __name__ == "__main__":
    main()
