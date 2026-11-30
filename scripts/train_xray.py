#!/usr/bin/env python3
"""Train MediXNet from scratch on chest X-rays (multi-label).

Default data: NIH ChestX-ray14 (112,120 frontal films, 14 labels).
    python scripts/train_xray.py --csv data/nih/Data_Entry_2017.csv \
        --images data/nih/images --out checkpoints/xray --epochs 25

Splits are by patient. Per-label decision thresholds are tuned on the
validation split; final metrics are reported on the untouched test split and
saved in the checkpoint (they feed the model card).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.train_utils import autocast, cosine_lr, pick_device, set_seed  # noqa: E402
from medilens.vision.data import ChestXrayDataset  # noqa: E402
from medilens.vision.metrics import auroc, youden_threshold  # noqa: E402
from medilens.vision.xray_net import NIH_FINDINGS, MediXNet, MediXNetConfig  # noqa: E402


@torch.no_grad()
def predict(model, loader, device, dtype):
    model.eval()
    P, Y = [], []
    for x, y in loader:
        with autocast(device, dtype):
            P.append(torch.sigmoid(model(x.to(device)).float()).cpu())
        Y.append(y)
    model.train()
    return torch.cat(P).numpy(), torch.cat(Y).numpy()


def report(P, Y, labels):
    per = {l: auroc(P[:, i], Y[:, i]) for i, l in enumerate(labels)}
    valid = [v for v in per.values() if not np.isnan(v)]
    return float(np.mean(valid)) if valid else float("nan"), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", nargs="+", default=NIH_FINDINGS)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--width-mult", type=float, default=1.0, help="scale channel widths (0.5 for a lighter model)")
    ap.add_argument("--out", default="checkpoints/xray")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mk = lambda split: ChestXrayDataset(args.csv, args.images, args.labels, split, args.size, seed=args.seed)  # noqa: E731
    train_ds, val_ds, test_ds = mk("train"), mk("val"), mk("test")
    print(f"images: train {len(train_ds):,} | val {len(val_ds):,} | test {len(test_ds):,} (split by patient)")
    dl = lambda ds, shuffle: DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,  # noqa: E731
                                        pin_memory=device == "cuda", drop_last=shuffle, persistent_workers=args.workers > 0)
    train_dl, val_dl, test_dl = dl(train_ds, True), dl(val_ds, False), dl(test_ds, False)

    widths = tuple(int(w * args.width_mult) for w in (64, 128, 256, 512))
    cfg = MediXNetConfig(labels=list(args.labels), widths=widths, image_size=args.size)
    model = MediXNet(cfg).to(device)
    print(f"MediXNet: {model.num_params() / 1e6:.1f}M parameters, device={device}")

    pos_weight = train_ds.positive_weights().to(device)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.dtype == "fp16"))
    total = args.epochs * len(train_dl)
    warm = int(args.warmup_epochs * len(train_dl))
    best_auc, step = -1.0, 0
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    for epoch in range(args.epochs):
        t0, running = time.time(), 0.0
        for i, (x, y) in enumerate(train_dl):
            for g in opt.param_groups:
                g["lr"] = cosine_lr(step, args.lr, args.lr / 100, warm, total)
            with autocast(device, args.dtype):
                loss = lossf(model(x.to(device, non_blocking=True)).float(), y.to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            running += loss.item()
            step += 1
            if i % 100 == 0:
                print(f"epoch {epoch + 1} [{i}/{len(train_dl)}] loss {loss.item():.4f}")
        P, Y = predict(model, val_dl, device, args.dtype)
        mean_auc, per = report(P, Y, args.labels)
        print(f"epoch {epoch + 1}: train loss {running / len(train_dl):.4f} | val mean AUROC {mean_auc:.4f} | {time.time() - t0:.0f}s")
        log.write(json.dumps({"epoch": epoch + 1, "val_mean_auroc": mean_auc, "val_auroc": per}) + "\n")
        log.flush()
        if mean_auc > best_auc:
            best_auc = mean_auc
            thresholds = {l: youden_threshold(P[:, i], Y[:, i]) for i, l in enumerate(args.labels)}
            torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "thresholds": thresholds,
                        "epoch": epoch + 1, "val_mean_auroc": mean_auc}, out / "best.pt")

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    P, Y = predict(model, test_dl, device, args.dtype)
    test_auc, test_per = report(P, Y, args.labels)
    th = ck["thresholds"]
    sens_spec = {}
    for i, l in enumerate(args.labels):
        pred, lab = P[:, i] >= th[l], Y[:, i].astype(bool)
        sens = float((pred & lab).sum() / max(1, lab.sum()))
        spec = float((~pred & ~lab).sum() / max(1, (~lab).sum()))
        sens_spec[l] = {"sensitivity": sens, "specificity": spec, "auroc": test_per[l]}
    ck["metrics"] = {"test_mean_auroc": test_auc, "per_label": sens_spec, "n_test": len(test_ds)}
    torch.save(ck, out / "best.pt")
    (out / "test_metrics.json").write_text(json.dumps(ck["metrics"], indent=2), encoding="utf-8")
    print(f"TEST mean AUROC {test_auc:.4f} (per-label metrics in {out / 'test_metrics.json'})")


if __name__ == "__main__":
    main()
