"""Grad-CAM heatmaps: show *where* on the film the model was looking.

This matters for trust: a person (and their doctor) can see whether a
highlighted pattern sits over the lungs, or over a label/marker on the film.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .xray_net import MediXNet


def gradcam(model: MediXNet, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Return an (H, W) heatmap in [0, 1] for one class and one image (1,1,H,W)."""
    model.eval()
    feats = model.features(x)
    feats.retain_grad()
    logits = model.head(model.pool(feats).flatten(1))
    model.zero_grad(set_to_none=True)
    logits[0, class_idx].backward()
    weights = feats.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam.detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(gray: Image.Image, heat: np.ndarray, alpha: float = 0.4) -> Image.Image:
    base = np.asarray(gray.convert("RGB").resize(heat.shape[::-1]), dtype=np.float32)
    # Simple blue -> red colour ramp.
    colour = np.stack([heat, 0.3 * (1 - np.abs(heat - 0.5) * 2), 1 - heat], axis=-1) * 255
    mix = (1 - alpha * heat[..., None]) * base + alpha * heat[..., None] * colour
    return Image.fromarray(mix.clip(0, 255).astype(np.uint8))
