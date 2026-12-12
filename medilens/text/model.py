"""MediGPT: a decoder-only transformer language model written from scratch.

Building blocks (all implemented here, initialised randomly):
  * RMSNorm pre-normalisation
  * Rotary position embeddings (RoPE)
  * Grouped-query attention (fewer K/V heads -> smaller KV cache, faster on CPU)
  * SwiGLU feed-forward network
  * Tied input/output embeddings
  * KV cache for fast autoregressive generation
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

if __name__ == "__main__" and not __package__:  # run as a file: python medilens/text/model.py
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "medilens.text"

from ..quant import dequantise_state  # noqa: E402


@dataclass
class MediGPTConfig:
    vocab_size: int = 8192
    max_seq_len: int = 1024
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4
    ffn_hidden: int | None = None  # default: ~8/3 * d_model rounded to 64
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = True

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        if self.ffn_hidden is None:
            self.ffn_hidden = 64 * math.ceil(int(8 * self.d_model / 3) / 64)

    def to_dict(self) -> dict:
        return asdict(self)


# Parameter counts with a 16k vocabulary.
PRESETS: dict[str, dict] = {
    "tiny": dict(d_model=192, n_layers=4, n_heads=6, n_kv_heads=2, max_seq_len=512),  # 4.7M, CPU-trainable
    "small": dict(d_model=512, n_layers=8, n_heads=8, n_kv_heads=4, max_seq_len=1024),  # 32M
    "base": dict(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, max_seq_len=2048),  # 88M
    "medium": dict(d_model=1024, n_layers=24, n_heads=16, n_kv_heads=4, max_seq_len=2048),  # 283M
}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.to(dtype)) * self.weight


def rope_tables(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, inv_freq)  # (T, D/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D); rotate pairs (x1, x2) in the two halves of the head dim.
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    cos = cos[None, None].to(x.dtype)
    sin = sin[None, None].to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: MediGPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.q = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.kv = nn.Linear(cfg.d_model, 2 * cfg.n_kv_heads * self.head_dim, bias=False)
        self.o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache: tuple[torch.Tensor, torch.Tensor] | None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.n_kv, self.head_dim).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        past = 0
        if cache is not None:
            past = cache[0].shape[2]
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        rep = self.n_heads // self.n_kv
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        drop = self.dropout if self.training else 0.0
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)
        else:
            i = torch.arange(T, device=x.device)[:, None]
            j = torch.arange(past + T, device=x.device)[None, :]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=(j <= past + i), dropout_p=drop)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.o(y), new_cache


class SwiGLU(nn.Module):
    def __init__(self, cfg: MediGPTConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.ffn_hidden, bias=False)
        self.down = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.drop(self.down(F.silu(gate) * up))


class Block(nn.Module):
    def __init__(self, cfg: MediGPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None):
        h, new_cache = self.attn(self.norm1(x), cos, sin, cache)
        x = x + self.drop(h)
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class MediGPT(nn.Module):
    def __init__(self, cfg: MediGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_tables(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Scale residual output projections (GPT-2 style) for stable deep training.
        for name, p in self.named_parameters():
            if name.endswith("attn.o.weight") or name.endswith("ffn.down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: list | None = None,
        last_only: bool = False,
    ):
        B, T = idx.shape
        start = 0 if not kv_cache else kv_cache[0][0].shape[2]
        if start + T > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {start + T} exceeds max_seq_len {self.cfg.max_seq_len}")
        cos = self.rope_cos[start : start + T]
        sin = self.rope_sin[start : start + T]

        x = self.drop(self.embed(idx))
        new_cache = []
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, cos, sin, kv_cache[i] if kv_cache else None)
            new_cache.append(c)
        x = self.norm(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
            return logits, loss, new_cache
        if last_only:
            x = x[:, -1:, :]
        return self.lm_head(x), None, new_cache

    def configure_optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95)):
        decay, no_decay = [], []
        seen = set()
        for _, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=betas)


def load_medigpt(path, device: str = "cpu") -> tuple[MediGPT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = MediGPT(MediGPTConfig(**ckpt["config"]))
    model.load_state_dict(dequantise_state(ckpt))
    model.to(device).eval()
    return model, ckpt


def _demo() -> None:
    """Print the network, load the trained weights and let MediGPT answer questions.

    From the MediLens folder:  python -m medilens.text.model
                          or:  python medilens/text/model.py -q "What is HbA1c?"
    """
    import argparse
    import os
    import time
    from pathlib import Path

    from ..retrieval.bm25 import BM25Index, knowledge_passages
    from .generate import ChatModel

    root = Path(os.environ.get("MEDILENS_MODELS", Path(__file__).resolve().parents[2] / "models"))
    ap = argparse.ArgumentParser(description="Show MediGPT and let the trained model answer a question.")
    ap.add_argument("-q", "--question", action="append", help="question to ask (repeatable)")
    ap.add_argument("--ckpt", default=str(root / "text" / "sft" / "best.pt"))
    ap.add_argument("--tokenizer", default=str(root / "tokenizer.json"))
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--max-new-tokens", type=int, default=220)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not Path(a.ckpt).exists():
        raise SystemExit(f"No trained weights at {a.ckpt}. Put the models folder inside MediLens or set MEDILENS_MODELS.")

    model, ckpt = load_medigpt(a.ckpt)
    c = model.cfg
    block = model.blocks[0]
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    print("MediGPT: decoder-only transformer, written from scratch in PyTorch")
    print(f"  vocabulary {c.vocab_size:,} | context {c.max_seq_len} tokens | width {c.d_model} | {c.n_layers} layers")
    print(f"  attention: {c.n_heads} query heads sharing {c.n_kv_heads} key/value heads, rotary positions")
    print(f"  feed-forward: SwiGLU, hidden size {c.ffn_hidden:,} | normalisation: RMSNorm")
    print(f"  parameters: {model.num_params():,}")
    print(f"    token embedding (shared with output) {count(model.embed):>12,}")
    print(f"    each of the {c.n_layers} blocks{'':17}{count(block):>12,}"
          f"  (attention {count(block.attn):,}, feed-forward {count(block.ffn):,})")
    print(f"    final norm{'':28}{count(model.norm):>12,}")
    print(f"Trained weights: {a.ckpt}")
    print(f"  stage {ckpt.get('stage')}, step {ckpt.get('step', 0):,}, validation loss {ckpt.get('val_loss', 0):.3f}")
    del model, ckpt

    torch.manual_seed(a.seed)
    chat = ChatModel(a.ckpt, a.tokenizer)
    index = BM25Index(knowledge_passages())
    for q in a.question or ["What does high LDL cholesterol mean?"]:
        hits = index.search(q, k=1)
        context = "\n\n".join(f"{p.title}: {p.text}" for p, _ in hits)
        t0 = time.perf_counter()
        answer = chat.reply(q, context=context, temperature=a.temperature, max_new_tokens=a.max_new_tokens)
        took = time.perf_counter() - t0
        print(f"\nQuestion: {q}")
        print(f"Passage found by BM25: {', '.join(p.title for p, _ in hits) or 'none'}")
        print(f"MediGPT: {answer}")
        print(f"({len(chat.tok.encode(answer))} tokens in {took:.1f} s)")
    print("\nThis is the raw model. The app also checks for red flags before it and runs 9 safety checks after it.")


if __name__ == "__main__":
    _demo()
