#!/usr/bin/env python3
"""Convert the MedQuAD dataset (47k consumer health Q&A pairs from NIH
websites, CC BY 4.0) into:
  * SFT conversations     -> <out>/medquad_{train,val}.jsonl
  * retrieval passages    -> <out>/medquad_passages.jsonl  (for BM25 grounding)
  * pretraining text      -> <out>/medquad_corpus.txt

Get the data first (it is not redistributed here):
    git clone https://github.com/abachaa/MedQuAD data/raw/MedQuAD

    python scripts/prepare_medquad.py --src data/raw/MedQuAD --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.text.chat import DEFAULT_SYSTEM  # noqa: E402

CLOSER = " For advice about your own situation, please talk to your doctor."


def clean(t: str) -> str:
    t = re.sub(r"\s+", " ", t or "").strip()
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--max-answer-chars", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs, passages = [], []
    for xml in sorted(Path(args.src).rglob("*.xml")):
        try:
            root = ET.parse(xml).getroot()
        except ET.ParseError:
            continue
        focus = clean(root.findtext("Focus") or "")
        for qa in root.iter("QAPair"):
            q, a = clean(qa.findtext("Question")), clean(qa.findtext("Answer"))
            if not q or not a or len(a) < 40:  # some subsets ship without answers (licence)
                continue
            a = a[: args.max_answer_chars]
            pairs.append((focus, q, a))
            passages.append({"id": f"medquad:{len(passages)}", "title": focus or q, "text": a})

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_val = max(1, len(pairs) // 50)
    for name, part in (("val", pairs[:n_val]), ("train", pairs[n_val:])):
        with open(out / f"medquad_{name}.jsonl", "w", encoding="utf-8") as f:
            for focus, q, a in part:
                msgs = [{"role": "system", "content": DEFAULT_SYSTEM}]
                if rng.random() < 0.7:  # teach the model to use retrieved context when present
                    msgs.append({"role": "context", "content": f"{focus}: {a[:1500]}"})
                msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a + CLOSER}]
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    with open(out / "medquad_passages.jsonl", "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(out.parent / "medquad_corpus.txt", "w", encoding="utf-8") as f:
        for focus, q, a in pairs:
            f.write(f"{q}\n{a}\n\n")
    print(f"{len(pairs)} Q&A pairs -> {out}")


if __name__ == "__main__":
    main()
