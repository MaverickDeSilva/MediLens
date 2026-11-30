"""Byte-level BPE tokenizer, implemented and trained from scratch.

* Works on raw UTF-8 bytes, so any language/character is representable and
  there is never an "unknown" token.
* Text is first split into word-like chunks with a regex, then byte pairs
  are merged greedily by learned rank.
* Training uses incremental pair counts and a lazy max-heap, so learning a
  16k vocabulary on tens of MB of text takes minutes in pure Python.

Id layout: 0..255 raw bytes | special tokens | learned merges.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|context|>",
    "<|end|>",
]

# Every character falls into exactly one alternative, so no text is ever lost.
PRETOKENIZE = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d{1,3}| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, specials: list[str] | None = None):
        self.specials = list(specials or SPECIAL_TOKENS)
        self.special_to_id = {s: 256 + i for i, s in enumerate(self.specials)}
        self.id_to_special = {i: s for s, i in self.special_to_id.items()}
        self.merges: list[tuple[int, int]] = []
        self.ranks: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for s, i in self.special_to_id.items():
            self.vocab[i] = s.encode()
        for pair in merges or []:
            self._add_merge(tuple(pair))
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in self.specials) + ")")
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------ properties
    @property
    def first_merge_id(self) -> int:
        return 256 + len(self.specials)

    @property
    def vocab_size(self) -> int:
        return self.first_merge_id + len(self.merges)

    def token_id(self, special: str) -> int:
        return self.special_to_id[special]

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    def _add_merge(self, pair: tuple[int, int]) -> int:
        new_id = self.first_merge_id + len(self.merges)
        self.merges.append(pair)
        self.ranks[pair] = len(self.merges) - 1
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        return new_id

    # -------------------------------------------------------------- training
    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
        verbose: bool = False,
    ) -> "BPETokenizer":
        tok = cls()
        n_merges = vocab_size - tok.first_merge_id
        if n_merges <= 0:
            raise ValueError(f"vocab_size must exceed {tok.first_merge_id}")

        counts: Counter[bytes] = Counter()
        for text in texts:
            for piece in tok._special_re.split(text):
                if piece in tok.special_to_id:
                    continue
                counts.update(w.encode("utf-8") for w in PRETOKENIZE.findall(piece))

        words: list[list[int]] = [list(w) for w in counts]
        freqs: list[int] = list(counts.values())
        pair_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
        where: defaultdict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += freqs[wi]
                where[pair].add(wi)

        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        for step in range(n_merges):
            best = None
            while heap:
                neg, pair = heapq.heappop(heap)
                if pair_counts.get(pair, 0) == -neg and -neg > 0:
                    best = pair
                    break
            if best is None or pair_counts[best] < min_frequency:
                break
            new_id = tok._add_merge(best)
            touched: set[tuple[int, int]] = set()
            for wi in list(where[best]):
                w = words[wi]
                f = freqs[wi]
                for pair in zip(w, w[1:]):
                    pair_counts[pair] -= f
                    touched.add(pair)
                    where[pair].discard(wi)
                merged, i = [], 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == best[0] and w[i + 1] == best[1]:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(w[i])
                        i += 1
                words[wi] = merged
                for pair in zip(merged, merged[1:]):
                    pair_counts[pair] += f
                    touched.add(pair)
                    where[pair].add(wi)
            for pair in touched:
                c = pair_counts.get(pair, 0)
                if c > 0:
                    heapq.heappush(heap, (-c, pair))
                else:
                    pair_counts.pop(pair, None)
                    where.pop(pair, None)
            if verbose and (step + 1) % 1000 == 0:
                print(f"  merge {step + 1}/{n_merges}: {tok.vocab[new_id]!r}")
        return tok

    # ------------------------------------------------------------- encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            ids[best_i : best_i + 2] = [self.first_merge_id + best_rank]
        if len(self._cache) < 200_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        out: list[int] = []
        pieces = self._special_re.split(text) if allow_special else [text]
        for piece in pieces:
            if not piece:
                continue
            if allow_special and piece in self.special_to_id:
                out.append(self.special_to_id[piece])
                continue
            for chunk in PRETOKENIZE.findall(piece):
                out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i in self.id_to_special:
                if not skip_special:
                    buf.extend(self.vocab[i])
                continue
            buf.extend(self.vocab.get(i, b""))
        return buf.decode("utf-8", errors="replace")

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {"type": "medilens-bpe", "version": 1, "specials": self.specials, "merges": self.merges}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "medilens-bpe":
            raise ValueError(f"{path} is not a MediLens tokenizer file")
        return cls(merges=[tuple(m) for m in data["merges"]], specials=data["specials"])
