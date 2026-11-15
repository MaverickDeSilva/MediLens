"""Chest X-ray dataset with patient-level splitting.

Supports the NIH ChestX-ray14 metadata file (``Data_Entry_2017.csv``) out of
the box, or any CSV with the columns ``image,labels,patient_id`` where
``labels`` is a ``|``-separated list (empty or "No Finding" = normal).

Splitting is done by *patient*, never by image: the same person's films in
both train and test would make the evaluation look better than reality.
"""

from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from .preprocess import augment, preprocess


def patient_split(patient_id: str, val_frac: float = 0.1, test_frac: float = 0.1) -> str:
    h = int(hashlib.sha256(str(patient_id).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def read_metadata(csv_path: str | Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if "Image Index" in r:  # NIH format
                rows.append(
                    {"image": r["Image Index"], "labels": r["Finding Labels"], "patient_id": r["Patient ID"]}
                )
            else:
                rows.append({"image": r["image"], "labels": r.get("labels", ""), "patient_id": r["patient_id"]})
    return rows


class ChestXrayDataset(Dataset):
    def __init__(
        self,
        csv_path: str | Path,
        image_dir: str | Path,
        labels: list[str],
        split: str,
        image_size: int = 320,
        seed: int = 0,
    ):
        self.image_dir = Path(image_dir)
        self.labels = labels
        self.size = image_size
        self.train = split == "train"
        self.rng = random.Random(seed)
        index = {l: i for i, l in enumerate(labels)}
        self.items = []
        for r in read_metadata(csv_path):
            if patient_split(r["patient_id"]) != split:
                continue
            y = torch.zeros(len(labels))
            for l in r["labels"].split("|"):
                l = l.strip()
                if l in index:
                    y[index[l]] = 1.0
            self.items.append((r["image"], y))
        if not self.items:
            raise ValueError(f"No images for split '{split}' in {csv_path}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        name, y = self.items[i]
        img = Image.open(self.image_dir / name)
        x = augment(img, self.size, self.rng) if self.train else preprocess(img, self.size)
        return x, y

    def positive_weights(self) -> torch.Tensor:
        """neg/pos ratio per label, capped, to counter rare-finding imbalance."""
        Y = torch.stack([y for _, y in self.items])
        pos = Y.sum(0).clamp(min=1)
        return ((len(Y) - pos) / pos).clamp(max=50.0)
