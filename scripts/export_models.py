#!/usr/bin/env python3
"""Package trained MediLens models into a small, shareable zip.

* keeps only what inference needs (config, weights, thresholds, metrics)
* drops optimizer state and absolute paths from the training machine
* stores float weights as fp16 (half the size; they load back into fp32), or
  with --int8 text, the language model's weight matrices as int8 with per-row
  scales (a quarter of the size; see medilens/quant.py)
* writes either a models/ folder (shipped in the repo, found automatically)
  or a zip laid out as checkpoints/... for unzipping into the MediLens folder
* verifies every exported file loads, and writes a manifest with sha256 sums

    python scripts/export_models.py --version v0.1.0 \
        --tokenizer checkpoints/tokenizer.json --text checkpoints/text/sft/best.pt \
        --ocr checkpoints/ocr/best.pt --out-dir models          # publish into the repo
    (or --out dist/medilens-models-v0.1.0.zip to make a zip that unzips into checkpoints/)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.ocr.crnn import load_mediocr  # noqa: E402
from medilens.quant import quantise_state  # noqa: E402
from medilens.text.model import load_medigpt  # noqa: E402
from medilens.text.tokenizer import BPETokenizer  # noqa: E402
from medilens.vision.xray_net import load_medixnet  # noqa: E402

KEEP = {"config", "model", "thresholds", "metrics", "step", "val_loss", "stage", "cer", "line_acc",
        "epoch", "val_mean_auroc"}


def half_state(state: dict) -> dict:
    """fp16 copy of a state dict, preserving tied (shared) tensors."""
    out, seen = {}, {}
    for k, t in state.items():
        key = (t.data_ptr(), t.shape, t.dtype)
        if key not in seen:
            seen[key] = t.detach().half().clone() if t.is_floating_point() else t.detach().clone()
        out[k] = seen[key]
    return out


def slim(src: Path, dst: Path, int8: bool = False) -> dict:
    ck = torch.load(src, map_location="cpu", weights_only=False)
    meta = {k: v for k, v in ck.items() if k in KEEP and k != "model"}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if int8:
        state, scales = quantise_state(ck["model"])
        torch.save({**meta, "model": state, "int8_scales": scales, "format": "medilens-release-2"}, dst)
        meta["weights"] = "int8 matrices + fp16"
    else:
        torch.save({**meta, "model": half_state(ck["model"]), "format": "medilens-release-1"}, dst)
        meta["weights"] = "fp16"
    return {k: v for k, v in meta.items() if k not in ("config",)}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--text", help="MediGPT checkpoint (SFT)")
    ap.add_argument("--ocr", help="MediOCR checkpoint")
    ap.add_argument("--xray", help="MediXNet checkpoint (only one trained on real X-rays!)")
    ap.add_argument("--int8", nargs="*", default=[], choices=["text", "ocr", "xray"],
                    help="store these models' weight matrices as int8 (check quality afterwards!)")
    ap.add_argument("--notes", default="", help="free-text description stored in the manifest")
    ap.add_argument("--out", help="write a zip (files under checkpoints/, for unzipping into the MediLens folder)")
    ap.add_argument("--out-dir", help="write files directly into this folder instead (e.g. models/)")
    a = ap.parse_args()
    if bool(a.out) == bool(a.out_dir):
        ap.error("give exactly one of --out or --out-dir")

    stage = Path(tempfile.mkdtemp())
    pre = "checkpoints/" if a.out else ""
    manifest = {"version": a.version, "notes": a.notes, "files": {}}
    try:
        if a.tokenizer:
            dst = stage / f"{pre}tokenizer.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(a.tokenizer, dst)
            manifest["files"][f"{pre}tokenizer.json"] = {"vocab_size": BPETokenizer.load(dst).vocab_size}
        jobs = [("text", a.text, f"{pre}text/sft/best.pt", load_medigpt),
                ("ocr", a.ocr, f"{pre}ocr/best.pt", load_mediocr),
                ("xray", a.xray, f"{pre}xray/best.pt", load_medixnet)]
        for name, src, rel, loader in jobs:
            if not src:
                continue
            info = slim(Path(src), stage / rel, int8=name in a.int8)
            model, _ = loader(stage / rel)  # must load cleanly into the inference code
            info["parameters"] = sum(p.numel() for p in model.parameters())
            manifest["files"][rel] = {"model": name, **info}
        if a.text and a.tokenizer:
            tok = BPETokenizer.load(stage / f"{pre}tokenizer.json")
            model, _ = load_medigpt(stage / f"{pre}text/sft/best.pt")
            assert model.cfg.vocab_size == tok.vocab_size, "tokenizer does not match the language model"
        for rel in manifest["files"]:
            p = stage / rel
            manifest["files"][rel].update({"sha256": sha256(p), "bytes": p.stat().st_size})
        (stage / "MODELS.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

        print(json.dumps(manifest, indent=2, default=str))
        if a.out_dir:
            dest = Path(a.out_dir)
            if dest.exists():
                shutil.rmtree(dest)  # replace the previous published version entirely
            shutil.copytree(stage, dest)
            size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
            print(f"\n{dest}/ ({size / 1e6:.1f} MB)")
            return
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(stage).as_posix())
        print(f"\n{out} ({out.stat().st_size / 1e6:.1f} MB)")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main()
