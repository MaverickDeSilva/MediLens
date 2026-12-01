#!/usr/bin/env python3
"""Measure how often retrieval puts the right knowledge-base passage first.

For every lab test, medicine and X-ray finding in the knowledge base, questions
are generated from templates with every alias (brand names, abbreviations,
spelling variants), and the passage for that entity must be ranked first
(top-1) or among the three passages given to the language model (top-3).
Compares BM25 alone with entity linking followed by BM25, as the app uses.

    python scripts/evaluate_retrieval.py

The questions all name the entity, so this measures alias coverage and
ranking, not understanding of questions that never name what they are about.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.assistant import MediLensAssistant  # noqa: E402
from medilens.config import Settings  # noqa: E402
from medilens.safety.guard import _entity_index  # noqa: E402

TEMPLATES = {
    "lab": ["What does a high {a} mean?", "What is {a}?", "Why would my {a} be low?"],
    "med": ["What is {a} used for?", "What are the side effects of {a}?", "Why was I given {a}?"],
    "xray": ["What does {a} mean on an X-ray?", "My X-ray says {a}. What is that?"],
}


def main():
    s = Settings(home=Path(tempfile.mkdtemp()))
    s.text_model = s.tokenizer = s.ocr_model = s.xray_model = None
    assistant = MediLensAssistant(s)
    index = assistant.index
    _, _, by_id = _entity_index()
    questions = [(t.format(a=alias), eid)
                 for eid, aliases in sorted(by_id.items()) if eid in index.by_id
                 for alias in aliases for t in TEMPLATES[eid.split(":")[0]]]
    print(f"{len(questions)} questions about {len({e for _, e in questions})} entities "
          f"({len(index.passages)} passages)\n")
    for name, retrieve in (("BM25 only", lambda q: index.search(q, k=3)),
                           ("entity linking + BM25 (app)", lambda q: assistant.retrieve(q, k=3))):
        top1 = top3 = 0
        misses = []
        t0 = time.perf_counter()
        for q, eid in questions:
            ids = [p.id for p, _ in retrieve(q)]
            top1 += ids[:1] == [eid]
            top3 += eid in ids[:3]
            if ids[:1] != [eid]:
                misses.append(q)
        ms = (time.perf_counter() - t0) / len(questions) * 1000
        print(f"{name:30s} top-1 {top1 / len(questions):6.1%}  top-3 {top3 / len(questions):6.1%}  ({ms:.2f} ms per question)")
        for q in misses[:5]:
            print(f"    missed: {q}")


if __name__ == "__main__":
    main()
