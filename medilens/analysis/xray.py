"""Chest X-ray analysis with MediXNet + Grad-CAM, explained in plain language."""

from __future__ import annotations

import base64
import io
from dataclasses import asdict, dataclass

import torch

from .. import knowledge as kb
from ..vision.gradcam import gradcam, overlay
from ..vision.preprocess import looks_like_xray, preprocess, square_resize, to_gray
from ..vision.xray_net import load_medixnet


@dataclass
class XrayFinding:
    label: str
    probability: float
    threshold: float
    plain: str
    detail: str
    urgency: str


@dataclass
class XrayResult:
    ok: bool
    message: str
    findings: list[XrayFinding]
    all_scores: dict[str, float]
    heatmap_png_b64: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class XrayAnalyzer:
    def __init__(self, checkpoint, device: str = "cpu"):
        self.device = device
        self.model, ckpt = load_medixnet(checkpoint, device)
        labels = self.model.cfg.labels
        self.thresholds = ckpt.get("thresholds") or {l: 0.5 for l in labels}
        self.metrics = ckpt.get("metrics", {})

    def analyse(self, img) -> XrayResult:
        ok, why = looks_like_xray(img)
        if not ok:
            return XrayResult(False, why, [], {})
        size = self.model.cfg.image_size
        x = preprocess(img, size)[None].to(self.device)
        with torch.no_grad():
            probs = torch.sigmoid(self.model(x))[0].cpu().tolist()
        labels = self.model.cfg.labels
        scores = {l: round(p, 4) for l, p in zip(labels, probs)}
        info = kb.xray_findings()
        findings = []
        for l, p in zip(labels, probs):
            t = float(self.thresholds.get(l, 0.5))
            if p >= t:
                f = info.get(l, {"plain": l, "detail": "", "urgency": "soon"})
                findings.append(XrayFinding(l, round(p, 3), round(t, 3), f["plain"], f["detail"], f["urgency"]))
        findings.sort(key=lambda f: f.probability - f.threshold, reverse=True)

        heat_b64 = None
        if findings:
            idx = labels.index(findings[0].label)
            with torch.enable_grad():
                heat = gradcam(self.model, x.clone().requires_grad_(True), idx)
            vis = overlay(square_resize(to_gray(img), size), heat)
            buf = io.BytesIO()
            vis.save(buf, format="PNG")
            heat_b64 = base64.b64encode(buf.getvalue()).decode()
        return XrayResult(True, "", findings, scores, heat_b64)


def explain_xray(r: XrayResult) -> str:
    if not r.ok:
        return f"I could not analyse this image: {r.message}"
    out = []
    if not r.findings:
        out.append(
            "The AI did not detect any of the 14 chest X-ray patterns it was trained to look for. "
            "This does **not** mean the X-ray is normal: the model can miss things, and it cannot "
            "see anything outside those patterns. Only the radiologist's report is reliable."
        )
    else:
        urgent = [f for f in r.findings if f.urgency == "urgent"]
        if urgent:
            out.append("**Some patterns the AI noticed can be serious.** If you have chest pain, sudden "
                       "breathlessness or feel unwell, seek medical care now.\n")
        out.append("The AI noticed patterns that **may** be consistent with the following. "
                   "These are possibilities to discuss with your doctor, not a diagnosis:\n")
        for f in r.findings:
            out.append(f"- **{f.plain}** (model score {f.probability:.0%})\n  - {f.detail}")
        out.append("\nThe coloured overlay shows where on the image the model was looking for its top finding.")
    out.append(
        "\nX-ray AI models make mistakes, especially with images taken on different machines, phone "
        "photos of films, children's X-rays, or side (lateral) views. Please rely on the radiologist's report."
    )
    return "\n".join(out)
