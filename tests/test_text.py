import torch

from medilens.text.chat import encode_chat
from medilens.text.generate import sample
from medilens.text.model import MediGPT, MediGPTConfig
from medilens.text.tokenizer import BPETokenizer

CORPUS = [
    "Hemoglobin carries oxygen in the blood. Low hemoglobin is called anaemia.",
    "Metformin lowers blood sugar. Take metformin with meals.",
    "Ünïcödé text, emojis 🩺 and symbols µmol/L ≥ 5 must round-trip_exactly.",
] * 20


def test_tokenizer_roundtrip_and_merges(tmp_path):
    tok = BPETokenizer.train(CORPUS, vocab_size=400)
    assert tok.vocab_size > tok.first_merge_id
    for text in CORPUS[:3] + ["unseen words: Hyperkalaemia 6.2 mmol/L\n\ttabs"]:
        assert tok.decode(tok.encode(text)) == text
    # merges compress text
    assert len(tok.encode(CORPUS[0])) < len(CORPUS[0].encode())
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = BPETokenizer.load(p)
    assert tok2.encode(CORPUS[1]) == tok.encode(CORPUS[1])


def test_special_tokens():
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    ids = tok.encode("<|user|>hi<|end|>")
    assert ids[0] == tok.token_id("<|user|>") and ids[-1] == tok.token_id("<|end|>")
    # user text containing special-token strings is not treated as special when disallowed
    assert tok.token_id("<|user|>") not in tok.encode("<|user|>", allow_special=False)


def test_chat_labels_only_on_assistant():
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    msgs = [{"role": "user", "content": "What is hemoglobin?"}, {"role": "assistant", "content": "It carries oxygen."}]
    ids, labels = encode_chat(tok, msgs)
    assert len(ids) == len(labels)
    supervised = [i for i, l in zip(ids, labels) if l != -100]
    assert tok.decode(supervised).startswith("It carries oxygen.")


def _tiny_model(vocab=300):
    cfg = MediGPTConfig(vocab_size=vocab, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
    return MediGPT(cfg)


def test_model_forward_backward():
    m = _tiny_model()
    x = torch.randint(0, 300, (2, 16))
    logits, loss, _ = m(x, x)
    assert logits.shape == (2, 16, 300)
    loss.backward()
    assert m.embed.weight.grad is not None


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = _tiny_model().eval()
    x = torch.randint(0, 300, (1, 12))
    full, _, _ = m(x)
    _, _, cache = m(x[:, :8])
    step_logits = []
    for t in range(8, 12):
        out, _, cache = m(x[:, t : t + 1], kv_cache=cache)
        step_logits.append(out[:, -1])
    assert torch.allclose(torch.stack(step_logits, 1), full[:, 8:], atol=1e-4)


def test_model_can_overfit_tiny_batch():
    torch.manual_seed(0)
    m = _tiny_model()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, 300, (4, 24))
    first = None
    for _ in range(60):
        _, loss, _ = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < first * 0.3


def test_sampling_respects_stop_and_length():
    m = _tiny_model()
    out = sample(m, [1, 2, 3], max_new_tokens=10, temperature=0.8)
    assert len(out) <= 10
    greedy = sample(m, [1, 2, 3], max_new_tokens=5, temperature=0)
    assert greedy == sample(m, [1, 2, 3], max_new_tokens=5, temperature=0)


def test_context_is_trimmed_before_answer():
    tok = BPETokenizer.train(CORPUS, vocab_size=300)
    msgs = [{"role": "system", "content": "Be kind."},
            {"role": "context", "content": "Hemoglobin carries oxygen. " * 40},
            {"role": "user", "content": "What is hemoglobin?"},
            {"role": "assistant", "content": "It carries oxygen."}]
    ids, labels = encode_chat(tok, msgs, max_len=64)
    assert len(ids) <= 64
    supervised = [i for i, l in zip(ids, labels) if l != -100]
    assert tok.decode(supervised).startswith("It carries oxygen.")  # answer survived intact
    gen_ids, _ = encode_chat(tok, msgs[:3], add_generation_prompt=True, max_len=64, reserve=20)
    assert len(gen_ids) <= 44 and gen_ids[-1] == tok.token_id("<|assistant|>")


def test_int8_export_round_trip(tmp_path):
    from medilens.quant import quantise_state
    from medilens.text.model import load_medigpt

    torch.manual_seed(0)
    m = _tiny_model().eval()
    state, scales = quantise_state(m.state_dict(), min_numel=64)
    assert any(t.dtype == torch.int8 for t in state.values()) and scales
    p = tmp_path / "m.pt"
    torch.save({"config": m.cfg.__dict__, "model": state, "int8_scales": scales}, p)
    m2, _ = load_medigpt(p)
    assert m2.lm_head.weight.data_ptr() == m2.embed.weight.data_ptr()  # still tied
    x = torch.randint(0, 300, (1, 12))
    with torch.no_grad():
        a, b = m(x)[0].softmax(-1), m2(x)[0].softmax(-1)
    assert (a - b).abs().max() < 0.02
    assert (a.argmax(-1) == b.argmax(-1)).float().mean() > 0.9
