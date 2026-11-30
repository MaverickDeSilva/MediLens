#!/usr/bin/env python3
"""Train MediGPT from scratch.

Stage 1, pretraining (learn language + medical knowledge from raw text):
    python scripts/train_text.py --stage pretrain --preset small \
        --tokenizer checkpoints/tokenizer.json \
        --train-bin data/pretrain/train.bin --val-bin data/pretrain/val.bin \
        --out checkpoints/text/pretrain --max-steps 50000

Stage 2, supervised fine-tuning (learn to explain, stay grounded, stay safe):
    python scripts/train_text.py --stage sft --init-from checkpoints/text/pretrain/best.pt \
        --tokenizer checkpoints/tokenizer.json \
        --sft-train data/sft/kb_train.jsonl data/sft/medquad_train.jsonl \
        --sft-val data/sft/kb_val.jsonl --out checkpoints/text/sft --max-steps 5000 --lr 1e-4
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medilens.text.data import PretrainDataset, SFTDataset  # noqa: E402
from medilens.text.model import PRESETS, MediGPT, MediGPTConfig  # noqa: E402
from medilens.text.tokenizer import BPETokenizer  # noqa: E402
from medilens.train_utils import autocast, cosine_lr, pick_device, set_seed  # noqa: E402


def infinite(loader):
    while True:
        yield from loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--init-from", help="checkpoint to start from (required for sft)")
    ap.add_argument("--resume", action="store_true", help="resume from <out>/last.pt")
    ap.add_argument("--train-bin")
    ap.add_argument("--val-bin")
    ap.add_argument("--sft-train", nargs="+")
    ap.add_argument("--sft-val", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = BPETokenizer.load(args.tokenizer)
    min_lr = args.min_lr if args.min_lr is not None else args.lr / 10

    # ----------------------------------------------------------- model
    start_step, best_val, opt_state = 0, math.inf, None
    if args.resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        cfg = MediGPTConfig(**ckpt["config"])
        model = MediGPT(cfg)
        model.load_state_dict(ckpt["model"])
        start_step, best_val, opt_state = ckpt["step"], ckpt.get("best_val", math.inf), ckpt.get("optimizer")
        print(f"resumed from step {start_step}")
    elif args.init_from:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = MediGPTConfig(**ckpt["config"])
        cfg.dropout = args.dropout
        model = MediGPT(cfg)
        model.load_state_dict(ckpt["model"])
        print(f"initialised from {args.init_from}")
    else:
        if args.stage == "sft":
            print("warning: SFT without --init-from trains a fresh model only on instructions")
        preset = dict(PRESETS[args.preset])
        if args.seq_len:
            preset["max_seq_len"] = args.seq_len
        cfg = MediGPTConfig(vocab_size=tok.vocab_size, dropout=args.dropout, **preset)
        model = MediGPT(cfg)
    if cfg.vocab_size != tok.vocab_size:
        sys.exit(f"tokenizer vocab {tok.vocab_size} != model vocab {cfg.vocab_size}")
    model.to(device)
    print(f"MediGPT: {model.num_params() / 1e6:.1f}M parameters, device={device}, ctx={cfg.max_seq_len}")
    seq_len = args.seq_len or cfg.max_seq_len

    opt = model.configure_optimizer(args.lr, args.weight_decay)
    if opt_state:
        opt.load_state_dict(opt_state)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and args.dtype == "fp16"))
    fwd = torch.compile(model) if args.compile else model

    # ------------------------------------------------------------ data
    if args.stage == "pretrain":
        train_ds = PretrainDataset(args.train_bin, seq_len)
        val_ds = PretrainDataset(args.val_bin, seq_len)
        print(f"pretraining tokens: train {len(train_ds):,}, val {len(val_ds):,}")
        get_train = lambda: train_ds.batch(args.batch_size)  # noqa: E731
        def val_batches():
            g = torch.Generator().manual_seed(0)
            for _ in range(args.eval_iters):
                yield val_ds.batch(args.batch_size, generator=g)
    else:
        tr = ConcatDataset([SFTDataset(p, tok, seq_len) for p in args.sft_train])
        va = ConcatDataset([SFTDataset(p, tok, seq_len) for p in (args.sft_val or args.sft_train[:1])])
        collate = tr.datasets[0].collate
        print(f"SFT conversations: train {len(tr):,}, val {len(va):,}")
        it = infinite(DataLoader(tr, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True))
        get_train = lambda: next(it)  # noqa: E731
        def val_batches():
            dl = DataLoader(va, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
            for i, b in enumerate(dl):
                if i >= args.eval_iters:
                    break
                yield b

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for x, y in val_batches():
            with autocast(device, args.dtype):
                _, loss, _ = fwd(x.to(device), y.to(device))
            losses.append(loss.item())
        model.train()
        return sum(losses) / max(1, len(losses))

    def save(name: str, step: int, val: float):
        torch.save({
            "config": cfg.to_dict(), "model": model.state_dict(), "optimizer": opt.state_dict(),
            "step": step, "val_loss": val, "best_val": best_val, "stage": args.stage,
            "tokenizer": str(Path(args.tokenizer).resolve()),
        }, out / name)

    # ------------------------------------------------------------ loop
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    model.train()
    t0 = time.time()
    for step in range(start_step, args.max_steps):
        lr = cosine_lr(step, args.lr, min_lr, args.warmup, args.max_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        total = 0.0
        for _ in range(args.grad_accum):
            x, y = get_train()
            with autocast(device, args.dtype):
                _, loss, _ = fwd(x.to(device, non_blocking=True), y.to(device, non_blocking=True))
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if step % 20 == 0:
            dt = time.time() - t0
            t0 = time.time()
            print(f"step {step:>6} | loss {total:.4f} | lr {lr:.2e} | gnorm {float(gnorm):.2f} | {dt:.1f}s")
        if (step + 1) % args.eval_every == 0 or step + 1 == args.max_steps:
            val = evaluate()
            ppl = math.exp(min(val, 20))
            print(f"  eval step {step + 1}: val loss {val:.4f} (perplexity {ppl:.1f})")
            log.write(json.dumps({"step": step + 1, "train_loss": total, "val_loss": val, "lr": lr}) + "\n")
            log.flush()
            if val < best_val:
                best_val = val
                save("best.pt", step + 1, val)
            save("last.pt", step + 1, val)
    print(f"done. best val loss {best_val:.4f}; checkpoints in {out}")


if __name__ == "__main__":
    main()
