#!/usr/bin/env python3
"""Talk to a trained MediGPT checkpoint directly (for evaluating training runs).

    python scripts/sample_text.py --ckpt checkpoints/text/sft/best.pt --tokenizer checkpoints/tokenizer.json \
        --question "What is HbA1c?" --context-from-kb
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.retrieval.bm25 import BM25Index, knowledge_passages  # noqa: E402
from medilens.text.generate import ChatModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--question", action="append", required=True, help="repeatable")
    ap.add_argument("--context-from-kb", action="store_true", help="retrieve KB passages as context (like the app)")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    chat = ChatModel(a.ckpt, a.tokenizer)
    idx = BM25Index(knowledge_passages()) if a.context_from_kb else None
    for q in a.question:
        ctx = None
        if idx:
            ctx = "\n\n".join(f"{p.title}: {p.text}" for p, _ in idx.search(q, k=1))
        print(f"\nQ: {q}")
        print(f"A: {chat.reply(q, context=ctx, temperature=a.temperature, max_new_tokens=a.max_new_tokens)}")


if __name__ == "__main__":
    main()
