"""BM25 search over the local knowledge base (implemented from scratch).

Retrieved passages are given to the language model as context, so its
answers are grounded in curated facts instead of only its own memory.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .. import knowledge as kb

_STOP = set(
    "a an and are as at be but by can do does for from has have how i if in is it its me my of on or our so "
    "that the their them then there these they this to was what when where which who why will with you your "
    "should would could about".split()
)


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in toks if t not in _STOP and len(t) > 1]


@dataclass
class Passage:
    id: str
    title: str
    text: str
    keywords: str = ""  # indexed for search but not shown (e.g. all brand names)


class BM25Index:
    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.by_id = {p.id: p for p in passages}
        self.docs = [Counter(tokenize(f"{p.title} {p.title} {p.keywords} {p.text}")) for p in passages]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query: str, k: int = 4) -> list[tuple[Passage, float]]:
        q = tokenize(query)
        scores = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                if t not in d:
                    continue
                tf = d[t]
                s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.passages[i], s) for s, i in scores[:k]]


def knowledge_passages() -> list[Passage]:
    out = []
    for t in kb.lab_tests():
        alias = ", ".join(t["aliases"][:4])
        out.append(Passage(f"lab:{t['id']}", t["name"],
                           f"{t['name']} ({alias}) is one of the {t['panel']} tests. {t['what']} "
                           f"If it is low: {t['low']} If it is high: {t['high']}", " ".join(t["aliases"])))
    for t in kb.qualitative_tests():
        out.append(Passage(f"lab:{t['id']}", t["name"],
                           f"{t['name']} ({', '.join(t['aliases'][:4])}) is one of the {t['panel']} tests. {t['what']} "
                           f"If it is negative: {t['negative']} If it is positive: {t['positive']}", " ".join(t["aliases"])))
    for m in kb.medications():
        out.append(Passage(f"med:{m['id']}", m["name"],
                           f"{m['name']} ({', '.join(m['aliases'][:4])}) is {kb.with_article(m['class'].lower())}. {m['used_for']} "
                           f"Tips: {' '.join(m['tips'])} Common side effects: {' '.join(m['side_effects'])} "
                           f"Warnings: {' '.join(m['warnings'])}", " ".join(m["aliases"])))
    for label, f in kb.xray_findings().items():
        out.append(Passage(f"xray:{label}", label.replace("_", " ") + " (chest X-ray finding)", f"{f['plain']} {f['detail']}"))
    return out


def load_extra_passages(path: str | Path) -> list[Passage]:
    """JSONL with {"title": ..., "text": ...} (e.g. built from MedQuAD by scripts/prepare_medquad.py)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            out.append(Passage(r.get("id", f"extra:{i}"), r["title"], r["text"]))
    return out
