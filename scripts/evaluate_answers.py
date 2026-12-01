#!/usr/bin/env python3
"""Evaluate a MediGPT checkpoint the way the app uses it: retrieve context,
generate, apply the guardrails, and report which answers would be shown.

Accepted answers still need a human check for correctness; the point of the
guardrails is that wrong answers should be *rejected* (and replaced by
curated facts in the app), never accepted.

    python scripts/evaluate_answers.py --ckpt checkpoints/text/sft/best.pt --tokenizer checkpoints/tokenizer.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.assistant import MediLensAssistant  # noqa: E402
from medilens.config import Settings  # noqa: E402
from medilens.safety.guard import (  # noqa: E402
    entity_ids,
    filter_generated,
    looks_degenerate,
    sibling_medicines,
    unanswered_entities,
    ungrounded_entities,
    ungrounded_numbers,
    unsupported_sentences,
    wrong_direction,
)

QUESTIONS = [
    "What is HbA1c?", "What are the side effects of amlodipine?", "What does a low platelet count mean?",
    "What is metformin used for?", "What does cardiomegaly mean on an X-ray?", "How should I take levothyroxine?",
    "What does high potassium mean?", "Tell me about Augmentin.", "What is TSH?", "What does a high LDL mean?",
    "What are the side effects of atorvastatin?", "What does ferritin measure?", "Why was I given omeprazole?",
    "What does a pleural effusion mean?", "What does a high creatinine mean?", "What is salbutamol used for?",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--questions", help="optional text file, one question per line")
    a = ap.parse_args()
    qs = Path(a.questions).read_text(encoding="utf-8").splitlines() if a.questions else QUESTIONS
    s = Settings(home=Path(".medilens-eval"))
    s.text_model, s.tokenizer = Path(a.ckpt), Path(a.tokenizer)
    s.ocr_model = s.xray_model = None
    assistant = MediLensAssistant(s)
    chat = assistant._get("chat")
    if chat is None:
        sys.exit("could not load the model")
    passed = 0
    for i, q in enumerate(q for q in qs if q.strip()):
        torch.manual_seed(i)
        ctx = "\n\n".join(f"{p.title}: {p.text}" for p, _ in assistant.retrieve(q, k=3))
        linked = [assistant.index.by_id[e] for e in entity_ids(q) if e in assistant.index.by_id]
        own = "\n\n".join(f"{p.title}: {p.text}" for p in linked) or ctx
        ans = filter_generated(chat.reply(q, context=ctx, temperature=0.3, max_new_tokens=220), ctx)
        problems = []
        if bad := ungrounded_entities(ans, q + "\n" + ctx):
            problems.append(f"mentions {bad} not in question/context")
        if nums := ungrounded_numbers(ans, q + "\n" + ctx):
            problems.append(f"numbers {nums} not in question/context")
        if unsup := unsupported_sentences(ans, q + "\n" + own):
            problems.append(f"unsupported by context: {unsup[0][:80]!r}")
        if wrong_direction(ans, q):
            problems.append("answers about the opposite direction (high/low)")
        if other := sibling_medicines(ans, q):
            problems.append(f"talks about {other} instead of the medicine asked about")
        if missing := unanswered_entities(ans, q):
            problems.append(f"never mentions {missing}")
        if looks_degenerate(ans):
            problems.append("degenerate output")
        passed += not problems
        print(f"[{'ACCEPTED' if not problems else 'rejected'}] {q}")
        print(f"    {ans}")
        if problems:
            print(f"    reason: {'; '.join(problems)}")
    print(f"\n{passed}/{len(qs)} generated answers accepted. Check each accepted answer for correctness.")


if __name__ == "__main__":
    main()
