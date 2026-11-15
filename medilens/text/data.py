"""Datasets for the two training stages of MediGPT.

Stage 1 (pretraining): a flat stream of token ids stored as a uint16 memmap
(``.bin``). Random windows are sampled, so the file can be far larger than RAM.

Stage 2 (supervised fine-tuning): JSONL conversations, loss only on answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .chat import encode_chat
from .tokenizer import BPETokenizer


def write_token_file(token_lists, out_path: str | Path, eos_id: int) -> int:
    """Concatenate documents (separated by EOS) into a uint16 binary file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "wb") as f:
        for ids in token_lists:
            arr = np.asarray(list(ids) + [eos_id], dtype=np.uint16)
            arr.tofile(f)
            n += arr.size
    return n


class PretrainDataset:
    """Samples random (x, y) windows from a token memmap."""

    def __init__(self, path: str | Path, seq_len: int):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{path} has only {len(self.data)} tokens; need > {seq_len + 1}")

    def __len__(self) -> int:
        return len(self.data)

    def batch(self, batch_size: int, generator: torch.Generator | None = None):
        hi = len(self.data) - self.seq_len - 1
        starts = torch.randint(0, hi, (batch_size,), generator=generator).tolist()
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1 : s + 1 + self.seq_len] for s in starts]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


class SFTDataset(Dataset):
    """JSONL lines of {"messages": [{"role": ..., "content": ...}, ...]}."""

    def __init__(self, path: str | Path, tok: BPETokenizer, max_len: int):
        self.examples = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                msgs = json.loads(line)["messages"]
                ids, labels = encode_chat(tok, msgs, max_len=max_len)
                if any(l != -100 for l in labels[1:]):
                    self.examples.append((ids, labels))
        self.pad_id = tok.pad_id

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]

    def collate(self, batch):
        L = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), L), self.pad_id, dtype=torch.long)
        y = torch.full((len(batch), L), -100, dtype=torch.long)
        for b, (ids, labels) in enumerate(batch):
            # Next-token prediction: input ids[:-1] predicts labels[1:].
            x[b, : len(ids) - 1] = torch.tensor(ids[:-1])
            y[b, : len(labels) - 1] = torch.tensor(labels[1:])
        return x, y
