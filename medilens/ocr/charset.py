"""Character set for the OCR model. Index 0 is the CTC 'blank'."""

from __future__ import annotations

EXTRA = "µ°±×≤≥²³·–—’“”"
CHARS = "".join(chr(c) for c in range(32, 127)) + EXTRA


class Charset:
    def __init__(self, chars: str = CHARS):
        self.chars = chars
        self.index = {c: i + 1 for i, c in enumerate(chars)}

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1  # + blank

    def normalise(self, text: str) -> str:
        text = text.replace("\t", " ").replace("μ", "µ")
        return "".join(c if c in self.index else "?" for c in text)

    def encode(self, text: str) -> list[int]:
        return [self.index[c] for c in self.normalise(text)]

    def decode_greedy(self, ids: list[int]) -> str:
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return "".join(out)
