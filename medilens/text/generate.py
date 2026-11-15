"""Text generation with KV caching and standard sampling controls."""

from __future__ import annotations

import torch

from .chat import DEFAULT_SYSTEM, encode_chat
from .model import MediGPT, load_medigpt
from .tokenizer import BPETokenizer


@torch.no_grad()
def sample(
    model: MediGPT,
    prompt_ids: list[int],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float | None = 0.9,
    repetition_penalty: float = 1.1,
    stop_ids: set[int] | None = None,
    device: str = "cpu",
) -> list[int]:
    model.eval()
    max_ctx = model.cfg.max_seq_len
    if len(prompt_ids) >= max_ctx:  # callers should budget the prompt (see encode_chat); last resort
        prompt_ids = prompt_ids[-(max_ctx - 1) :]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    logits, _, cache = model(idx, last_only=True)
    out: list[int] = []
    seen = set(prompt_ids)
    for _ in range(max_new_tokens):
        logits = logits[0, -1].float()
        if repetition_penalty != 1.0 and seen:
            ids = torch.tensor(list(seen), device=logits.device)
            vals = logits[ids]
            logits[ids] = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        if temperature <= 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temperature
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                logits[logits < kth] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            if top_p and top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                keep = torch.cumsum(sp, dim=0) - sp < top_p
                sp = sp * keep
                probs = torch.zeros_like(probs).scatter(0, si, sp)
                probs = probs / probs.sum()
            nxt = int(torch.multinomial(probs, 1))
        if stop_ids and nxt in stop_ids:
            break
        out.append(nxt)
        seen.add(nxt)
        if len(prompt_ids) + len(out) >= max_ctx:
            break
        logits, _, cache = model(torch.tensor([[nxt]], device=device), kv_cache=cache)
    return out


class ChatModel:
    """Convenience wrapper: tokenizer + MediGPT checkpoint -> chat replies."""

    def __init__(self, checkpoint, tokenizer_path, device: str = "cpu"):
        self.device = device
        self.tok = BPETokenizer.load(tokenizer_path)
        self.model, _ = load_medigpt(checkpoint, device)
        self.stop = {self.tok.token_id("<|end|>"), self.tok.eos_id}

    def reply(self, user: str, context: str | None = None, history: list[dict] | None = None, **kw) -> str:
        msgs = [{"role": "system", "content": DEFAULT_SYSTEM}]
        if context:
            msgs.append({"role": "context", "content": context})
        msgs += history or []
        msgs.append({"role": "user", "content": user})
        ctx = self.model.cfg.max_seq_len
        reserve = min(kw.get("max_new_tokens", 256), ctx // 3)  # keep room for context in small models
        ids, _ = encode_chat(self.tok, msgs, add_generation_prompt=True, max_len=ctx, reserve=reserve)
        out = sample(self.model, ids, stop_ids=self.stop, device=self.device, **kw)
        return self.tok.decode(out).strip()
