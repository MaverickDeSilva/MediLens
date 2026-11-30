"""MediXNet: a residual CNN for chest X-ray finding detection, from scratch.

Architecture: convolutional stem -> 4 residual stages with
squeeze-and-excitation channel attention -> global average pooling ->
multi-label classifier (one sigmoid per finding; a film can show several).
Input is a single-channel (grayscale) image, typically 320x320.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from ..quant import dequantise_state

NIH_FINDINGS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]


@dataclass
class MediXNetConfig:
    labels: list[str] = field(default_factory=lambda: list(NIH_FINDINGS))
    in_channels: int = 1
    widths: tuple[int, ...] = (64, 128, 256, 512)
    depths: tuple[int, ...] = (2, 2, 2, 2)
    stem_width: int = 32
    dropout: float = 0.2
    image_size: int = 320

    def to_dict(self) -> dict:
        d = asdict(self)
        d["widths"], d["depths"] = list(self.widths), list(self.depths)
        return d


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, ch // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout),
            nn.SiLU(inplace=True),
            nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
            nn.BatchNorm2d(cout),
            SqueezeExcite(cout),
        )
        self.skip = (
            nn.Identity()
            if stride == 1 and cin == cout
            else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        )
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.body[4].weight)  # each block starts as identity: stabler training

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class MediXNet(nn.Module):
    def __init__(self, cfg: MediXNetConfig | None = None):
        super().__init__()
        self.cfg = cfg or MediXNetConfig()
        c = self.cfg
        self.stem = nn.Sequential(
            nn.Conv2d(c.in_channels, c.stem_width, 3, 2, 1, bias=False),
            nn.BatchNorm2d(c.stem_width),
            nn.SiLU(inplace=True),
            nn.Conv2d(c.stem_width, c.stem_width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c.stem_width),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )
        stages, cin = [], c.stem_width
        for i, (w, d) in enumerate(zip(c.widths, c.depths)):
            blocks = [ResBlock(cin, w, stride=1 if i == 0 else 2)]
            blocks += [ResBlock(w, w, 1) for _ in range(d - 1)]
            stages.append(nn.Sequential(*blocks))
            cin = w
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(c.dropout)
        self.head = nn.Linear(cin, len(c.labels))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)
        return self.head(self.drop(self.pool(f).flatten(1)))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_medixnet(path, device: str = "cpu") -> tuple[MediXNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    cfg["widths"], cfg["depths"] = tuple(cfg["widths"]), tuple(cfg["depths"])
    model = MediXNet(MediXNetConfig(**cfg))
    model.load_state_dict(dequantise_state(ckpt))
    model.to(device).eval()
    return model, ckpt
