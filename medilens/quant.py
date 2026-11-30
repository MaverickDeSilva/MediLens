"""8-bit storage for released model weights.

Large weight matrices are stored as int8 with one float scale per row
(symmetric, weight-only quantisation). They are turned back into float32 when
the model loads, so inference code and speed are unchanged; only the file is
about half the size of fp16. Small tensors (norms, biases) stay in fp16.
"""

from __future__ import annotations

import torch

MIN_INT8_NUMEL = 4096


def quantise_state(state: dict, min_numel: int = MIN_INT8_NUMEL) -> tuple[dict, dict]:
    """State dict -> (state with int8 matrices / fp16 rest, {name: per-row scales}).
    Tied (shared) tensors stay shared."""
    out, scales, seen = {}, {}, {}
    for k, t in state.items():
        key = (t.data_ptr(), tuple(t.shape), t.dtype)
        if key in seen:
            out[k], src = seen[key]
            if src in scales:
                scales[k] = scales[src]
            continue
        t = t.detach()
        if t.is_floating_point() and t.dim() == 2 and t.numel() >= min_numel:
            w = t.float()
            s = (w.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
            out[k] = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
            scales[k] = s.half()
        elif t.is_floating_point():
            out[k] = t.half().clone()
        else:
            out[k] = t.clone()
        seen[key] = (out[k], k)
    return out, scales


def dequantise_state(ckpt: dict) -> dict:
    """The float state dict of a checkpoint, undoing `quantise_state` if used."""
    state, scales = ckpt["model"], ckpt.get("int8_scales") or {}
    if not scales:
        return state
    out, done = {}, {}
    for k, t in state.items():
        if k in scales:
            ptr = t.data_ptr()
            if ptr not in done:
                done[ptr] = t.float() * scales[k].float()[:, None]
            out[k] = done[ptr]
        else:
            out[k] = t
    return out
