"""MediOCR: a CRNN (CNN + bidirectional LSTM) text-line recogniser, trained
from scratch with CTC loss.

Input: a grayscale text line resized to height 32 (any width).
Output: per-timestep character probabilities (one step per 4 pixels of width).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from ..quant import dequantise_state
from .charset import CHARS


@dataclass
class MediOCRConfig:
    chars: str = CHARS
    height: int = 32
    hidden: int = 256
    lstm_layers: int = 2
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


def _conv(cin, cout, k=3, p=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, 1, p, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class MediOCR(nn.Module):
    def __init__(self, cfg: MediOCRConfig | None = None):
        super().__init__()
        self.cfg = cfg or MediOCRConfig()
        assert self.cfg.height == 32, "the conv stack below assumes 32 px line height"
        self.cnn = nn.Sequential(
            _conv(1, 64), nn.MaxPool2d(2, 2),  # 16 x W/2
            _conv(64, 128), nn.MaxPool2d(2, 2),  # 8 x W/4
            _conv(128, 256), _conv(256, 256), nn.MaxPool2d((2, 1), (2, 1)),  # 4 x W/4
            _conv(256, 384), _conv(384, 384), nn.MaxPool2d((2, 1), (2, 1)),  # 2 x W/4
            _conv(384, 384, k=(2, 1), p=0),  # 1 x W/4
        )
        self.rnn = nn.LSTM(
            384,
            self.cfg.hidden,
            num_layers=self.cfg.lstm_layers,
            bidirectional=True,
            dropout=self.cfg.dropout if self.cfg.lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(2 * self.cfg.hidden, len(self.cfg.chars) + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, 32, W) -> log-probs (T, B, C) as expected by nn.CTCLoss."""
        f = self.cnn(x).squeeze(2)  # (B, C, T)
        f = f.permute(2, 0, 1)  # (T, B, C)
        f, _ = self.rnn(f)
        return self.fc(f).log_softmax(-1)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_mediocr(path, device: str = "cpu") -> tuple[MediOCR, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MediOCR(MediOCRConfig(**ckpt["config"]))
    model.load_state_dict(dequantise_state(ckpt))
    model.to(device).eval()
    return model, ckpt
