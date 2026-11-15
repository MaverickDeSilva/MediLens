#!/usr/bin/env python3
"""Train the byte-level BPE tokenizer from scratch on your text corpus.

    python scripts/train_tokenizer.py --input data/corpus/*.txt --vocab-size 16384 \
        --out checkpoints/tokenizer.json
"""

from __future__ import annotations

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.text.tokenizer import BPETokenizer  # noqa: E402


def iter_texts(paths: list[str], max_bytes: int):
    seen = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                yield line
                seen += len(line)
                if seen >= max_bytes:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", required=True, help="text files or globs")
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--max-mb", type=float, default=200, help="train on at most this much text")
    ap.add_argument("--out", default="checkpoints/tokenizer.json")
    args = ap.parse_args()
    paths = sorted({p for pat in args.input for p in glob.glob(pat)})
    if not paths:
        sys.exit("no input files found")
    t0 = time.time()
    tok = BPETokenizer.train(iter_texts(paths, int(args.max_mb * 1e6)), vocab_size=args.vocab_size, verbose=True)
    tok.save(args.out)
    sample = "Hemoglobin 10.9 g/dL is lower than the reference range. Take metformin with meals."
    ids = tok.encode(sample)
    assert tok.decode(ids) == sample
    print(f"vocab {tok.vocab_size} trained in {time.time() - t0:.0f}s -> {args.out}")
    print(f"sample: {len(sample)} chars -> {len(ids)} tokens")


if __name__ == "__main__":
    main()
