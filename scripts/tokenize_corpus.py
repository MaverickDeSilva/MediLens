#!/usr/bin/env python3
"""Tokenize text files into uint16 train/val binaries for pretraining.

Documents are separated by blank lines (or one document per file with
--doc-per-file). A small fraction of documents is held out for validation.

    python scripts/tokenize_corpus.py --tokenizer checkpoints/tokenizer.json \
        --input data/corpus/*.txt --out data/pretrain
"""

from __future__ import annotations

import argparse
import glob
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.text.data import write_token_file  # noqa: E402
from medilens.text.tokenizer import BPETokenizer  # noqa: E402


def iter_docs(paths, doc_per_file: bool):
    for p in paths:
        text = Path(p).read_text(encoding="utf-8", errors="ignore")
        if doc_per_file:
            yield text
        else:
            for d in text.split("\n\n"):
                if d.strip():
                    yield d.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--val-frac", type=float, default=0.005)
    ap.add_argument("--doc-per-file", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tok = BPETokenizer.load(args.tokenizer)
    assert tok.vocab_size < 65535, "uint16 storage needs vocab < 65535"
    paths = sorted({p for pat in args.input for p in glob.glob(pat)})
    rng = random.Random(args.seed)
    train, val = [], []
    for d in iter_docs(paths, args.doc_per_file):
        (val if rng.random() < args.val_frac else train).append(tok.encode(d, allow_special=False))
    if not val:
        val.append(train.pop())
    out = Path(args.out)
    nt = write_token_file(train, out / "train.bin", tok.eos_id)
    nv = write_token_file(val, out / "val.bin", tok.eos_id)
    print(f"train: {nt:,} tokens, val: {nv:,} tokens -> {out}")


if __name__ == "__main__":
    main()
