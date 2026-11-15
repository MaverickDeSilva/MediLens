"""Chat template shared by training (SFT) and inference.

<|bos|><|system|>...<|end|><|context|>...<|end|><|user|>...<|end|><|assistant|>...<|end|><|eos|>

Only assistant turns contribute to the fine-tuning loss.
"""

from __future__ import annotations

from .tokenizer import BPETokenizer

ROLE_TOKENS = {
    "system": "<|system|>",
    "context": "<|context|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
}

DEFAULT_SYSTEM = (
    "You are MediLens, a careful health-literacy assistant. Explain medical "
    "information in simple, kind, plain language. Use only the facts in the "
    "context when it is given. Never diagnose, never change medicine doses, "
    "and always encourage the person to confirm with their doctor."
)


def encode_chat(
    tok: BPETokenizer,
    messages: list[dict],
    add_generation_prompt: bool = False,
    max_len: int | None = None,
) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels). labels are -100 except on assistant text."""
    ids = [tok.bos_id]
    labels = [-100]
    end = tok.token_id("<|end|>")
    for m in messages:
        role_tok = tok.token_id(ROLE_TOKENS[m["role"]])
        body = tok.encode(m["content"].strip(), allow_special=False)
        ids += [role_tok] + body + [end]
        if m["role"] == "assistant":
            labels += [-100] + body + [end]
        else:
            labels += [-100] * (len(body) + 2)
    if add_generation_prompt:
        ids.append(tok.token_id("<|assistant|>"))
        labels.append(-100)
    elif messages and messages[-1]["role"] == "assistant":
        ids.append(tok.eos_id)
        labels.append(tok.eos_id)
    if max_len is not None and len(ids) > max_len:
        ids, labels = ids[:max_len], labels[:max_len]
    return ids, labels
