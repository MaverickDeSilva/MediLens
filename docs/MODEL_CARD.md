# Model card

All three models are original architectures implemented in this repository and trained from random initialisation. No pretrained weights are used.

> **Status:** the code and training pipeline are complete and tested. Released weights so far are **small models trained on a 4-core CPU** (no GPU, no large datasets). They show the system working end to end, but they are not accurate enough to rely on. The X-ray model has not been released: it requires real chest X-ray data and a GPU.

## Released models

| Version (`models/`) | Model | Training | Result |
|---|---|---|---|
| v0.1.0 | Tokenizer | BPE, 4,096 tokens, on knowledge-base text | Exact round-trip on all test text |
| v0.1.0 | MediGPT `tiny` (2.4M params, 256-token context) | 800 pretraining + 800 fine-tuning steps on knowledge-base data | SFT val loss 0.127. With `scripts/evaluate_answers.py` (16 questions): 6 generated answers accepted, all correct; the other 10 (wrong medicine/test, or off-topic) were rejected by the guardrails and replaced by curated facts in the app |
| v0.1.0 | MediOCR (6.4M params) | 600 steps on synthetic lines | Synthetic CER 7.6% (45% of lines exact). On the demo report photo it found 9 of 11 tests but misread several digits (8 → 6) |

## MediGPT (language model)
- **Type:** decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU), presets from 4.7M to 283M parameters.
- **Tokenizer:** byte-level BPE trained from scratch.
- **Training:** (1) next-token pretraining on general-English plus consumer-health text; (2) supervised fine-tuning on knowledge-base-grounded conversations and MedQuAD.
- **Intended use:** rephrase verified facts provided as context into plain language; answer general health-literacy questions with retrieval.
- **Out of scope:** diagnosis, dosing, emergencies, recalling exact reference values from memory.
- **Metrics:** run `scripts/evaluate_answers.py` (generation + guardrails, as in the app). The key safety number is **wrong answers accepted**, which must be 0; it was 0/16 for v0.1.0 after the guardrail fix described below.
- **Guardrail fix (found by evaluation):** an off-topic answer to an X-ray question ("pleural effusion" answered about blood sugar/ESR) was initially accepted, because X-ray findings and short abbreviations weren't checked. Both are now covered and tested.
- **Risks:** hallucination, outdated knowledge, English only.

## MediOCR (text recognition)
- **Type:** CRNN (CNN + 2-layer BiLSTM), CTC loss, 109 characters, 6.4M parameters.
- **Training data:** synthetic rendered lab/prescription lines; optional real-line fine-tuning.
- **Metrics:** synthetic validation CER: _TBD_; real held-out CER: _TBD_.
- **Limitations:** printed text only; struggles with handwriting, heavy skew, glare and complex multi-column layouts.

## MediXNet (chest X-ray)
- **Type:** residual CNN with squeeze-and-excitation, 11.3M parameters at full width, 14 sigmoid outputs, Grad-CAM explanations.
- **Training data:** NIH ChestX-ray14 (patient-level 80/10/10 split).
- **Decision thresholds:** per finding, Youden's J on validation.
- **Metrics (test split):** mean AUROC: _TBD_; per-finding AUROC, sensitivity and specificity: see `checkpoints/xray/test_metrics.json`.
- **Limitations:** noisy text-mined labels; frontal adult films only; domain shift across hospitals and devices; can't assess anything beyond its 14 labels.

## Ethical considerations
- Users may over-trust AI output. Every surface repeats that MediLens isn't a doctor and points to professional care.
- Dataset demographics (mostly US hospitals) may not represent other populations. Validate locally.
- Privacy: inference is offline-only; see [PRIVACY.md](PRIVACY.md).
