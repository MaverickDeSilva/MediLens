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
    reserve: int = 0,
) -> tuple[list[int], list[int]]:
    """Return (input_ids, labels). labels are -100 except on assistant text.

    If the conversation exceeds ``max_len - reserve`` tokens (``reserve`` = room
    kept for generation), the *context* turns are trimmed first (keeping their
    beginning, where the best-ranked passage sits), so the system prompt,
    question and answer survive intact.
    """
    end = tok.token_id("<|end|>")
    bodies = [tok.encode(m["content"].strip(), allow_special=False) for m in messages]
    if max_len is not None:
        tail = 1 if (add_generation_prompt or (messages and messages[-1]["role"] == "assistant")) else 0
        over = 1 + sum(len(b) + 2 for b in bodies) + tail - (max_len - reserve)
        for i, m in enumerate(messages):
            if over <= 0:
                break
            if m["role"] == "context":
                cut = min(over, len(bodies[i]))
                bodies[i] = bodies[i][: len(bodies[i]) - cut]
                over -= cut
    ids = [tok.bos_id]
    labels = [-100]
    for m, body in zip(messages, bodies):
        role_tok = tok.token_id(ROLE_TOKENS[m["role"]])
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
