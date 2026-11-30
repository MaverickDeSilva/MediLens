#!/usr/bin/env python3
"""Train the MediOCR text-line recogniser from scratch with CTC loss.

Trains on unlimited synthetic lines (see medilens/ocr/synth.py). Optionally
mixes in real labelled lines: a folder of line images, each with a
same-named .txt file holding the exact transcription.

    python scripts/train_ocr.py --steps 60000 --batch-size 64 --out checkpoints/ocr
    python scripts/train_ocr.py --init-from checkpoints/ocr/best.pt --real-dir data/ocr_real --steps 5000 --lr 2e-4
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.ocr.charset import Charset  # noqa: E402
from medilens.ocr.crnn import MediOCR, MediOCRConfig  # noqa: E402
from medilens.ocr.engine import prepare_line  # noqa: E402
from medilens.ocr.synth import SynthLineDataset, collate_lines, edit_distance  # noqa: E402
from medilens.train_utils import cosine_lr, pick_device, set_seed  # noqa: E402


class RealLines(Dataset):
    def __init__(self, folder: str, charset: Charset):
        self.items = [p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg") and p.with_suffix(".txt").exists()]
        self.charset = charset

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        text = self.charset.normalise(p.with_suffix(".txt").read_text(encoding="utf-8").strip())
        return prepare_line(Image.open(p)), torch.tensor(self.charset.encode(text)), text


@torch.no_grad()
def evaluate(model, loader, charset, device, max_batches=50):
    model.eval()
    errs = chars = exact = n = 0
    for b, (x, _, _, widths, texts) in enumerate(loader):
        if b >= max_batches:
            break
        best = model(x.to(device)).argmax(-1).cpu()  # (T, B)
        for i, t in enumerate(texts):
            pred = charset.decode_greedy(best[: widths[i], i].tolist())
            errs += edit_distance(pred, t)
            chars += max(1, len(t))
            exact += pred == t
            n += 1
    model.train()
    return errs / max(1, chars), exact / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-size", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--real-dir", help="folder of real line images + .txt labels to mix in")
    ap.add_argument("--init-from")
    ap.add_argument("--out", default="checkpoints/ocr")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = MediOCRConfig()
    model = MediOCR(cfg)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
    model.to(device)
    charset = Charset(cfg.chars)
    print(f"MediOCR: {model.num_params() / 1e6:.1f}M parameters, device={device}")

    train_ds: Dataset = SynthLineDataset(args.steps * args.batch_size, seed=args.seed + 1, charset=charset)
    if args.real_dir:
        real = RealLines(args.real_dir, charset)
        print(f"mixing in {len(real)} real labelled lines (oversampled)")
        reps = max(1, len(train_ds) // (4 * max(1, len(real))))
        train_ds = ConcatDataset([train_ds] + [real] * min(reps, 200))
    val_ds = SynthLineDataset(args.val_size, seed=99_999, charset=charset)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                          collate_fn=collate_lines, drop_last=True, persistent_workers=args.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_lines)

    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_cer = float("inf")
    step, t0 = 0, time.time()
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    model.train()
    for x, targets, tlens, widths, _ in train_dl:
        if step >= args.steps:
            break
        for g in opt.param_groups:
            g["lr"] = cosine_lr(step, args.lr, args.lr / 20, args.warmup, args.steps)
        logp = model(x.to(device))
        loss = ctc(logp.float().cpu() if device == "mps" else logp.float(), targets, widths, tlens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            print(f"step {step:>6} | ctc loss {loss.item():.4f} | {time.time() - t0:.1f}s")
            t0 = time.time()
        if step % args.eval_every == 0 or step == args.steps:
            cer, acc = evaluate(model, val_dl, charset, device)
            print(f"  eval step {step}: character error rate {cer:.3%}, exact-line accuracy {acc:.1%}")
            log.write(json.dumps({"step": step, "loss": loss.item(), "cer": cer, "line_acc": acc}) + "\n")
            log.flush()
            ck = {"config": cfg.to_dict(), "model": model.state_dict(), "step": step, "cer": cer, "line_acc": acc}
            torch.save(ck, out / "last.pt")
            if cer < best_cer:
                best_cer = cer
                torch.save(ck, out / "best.pt")
    print(f"done. best CER {best_cer:.3%}; checkpoints in {out}")


if __name__ == "__main__":
    main()
