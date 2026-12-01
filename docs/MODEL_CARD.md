# Model card

All three models are original architectures implemented in this repository and trained from random initialisation. No pretrained weights are used.

> **Status:** the code and training pipeline are complete and tested. Released weights so far are **small models trained on a 4-core CPU** (no GPU, no large datasets). They show the system working end to end, but they are not accurate enough to rely on. The X-ray model has not been released: it requires real chest X-ray data and a GPU.

## Released models

| Version (`models/`) | Model | Training | Result |
|---|---|---|---|
| v0.1.0 | Tokenizer | BPE, 4,096 tokens, on knowledge-base text | Exact round-trip on all test text |
| v0.1.0 | MediGPT `tiny` (2.4M params, 256-token context) | 800 pretraining + 800 fine-tuning steps on knowledge-base data | SFT val loss 0.127. With `scripts/evaluate_answers.py` (16 questions): 6 generated answers accepted, all correct; the other 10 (wrong medicine/test, or off-topic) were rejected by the guardrails and replaced by curated facts in the app |
| v0.1.0 | MediOCR (6.4M params) | 600 steps on synthetic lines | Synthetic CER 7.6% (45% of lines exact). On the demo report photo it found 9 of 11 tests but misread several digits (8 → 6) |
| v0.2.0 | Tokenizer, MediGPT `tiny` | unchanged from v0.1.0 | A retrain with a 512-token context scored the same on `scripts/evaluate_answers.py` (6/16 accepted, all correct), so v0.1.0 was kept |
| **v0.2.0** (current OCR) | MediOCR (6.4M params) | + 1,800 steps (2,400 in total) on synthetic lines | Synthetic CER **2.4%** (91% of lines exact). With the v0.2 page clean-up, `scripts/evaluate_ocr.py` (demo report and prescription under 16 photo conditions): **176/176 lab values right, 0 wrong**; prescription CER 0% in 15 of 16 conditions (0.6% when tilted). v0.1.0 under the same test: 93/176 right, **46 wrong** |
| v0.3.0 | MediGPT `tiny` (2.4M params, 512-token context) | The 512-token v0.2 retrain, fine-tuned for 3,000 more steps on 49,000 knowledge-base conversations (side-effect answers in the passage's own wording); val loss 0.094; about 40 min on a 4-core CPU | With every guardrail, on 48 original + 48 fresh questions: **58/96 answers accepted, all correct** (v0.2.0: 48/96; the 512-token retrain before this fine-tuning: 50/96). Evaluation also found two accepted answers about the opposite direction (high asked, low explained), now rejected by `wrong_direction`, and one about a different medicine of the same group (asked about desloratadine, it gave only the entry's fexofenadine tip), now rejected by `sibling_medicines`; it was first counted as correct, giving 59/96 |
| not released | MediGPT `small`, first fine-tuning (27.8M params, 8,192-token BPE, 256-token context) | 1,400 pretraining steps on 6.5M tokens of knowledge-base + MedQuAD text (val loss 1.589), 1,200 fine-tuning steps on 23,909 conversations (val loss 0.851); 4-core CPU, about 6 hours | With every guardrail: 6/16 and 23/48 answers accepted, all correct (tiny: 6/16 and 24/48, all correct). Without the sentence-support check, 1 of its 7 accepted answers on the 16 questions was wrong (a steroid's side effects listed for amlodipine), and with a looser version of the check 3 of 26 on 48 questions (facts borrowed from another retrieved passage, e.g. loratadine's for cetirizine); this is why the check was added and tightened. Not better than tiny, larger and slower, so not released. It is far below compute-optimal (0.2 tokens per parameter instead of about 20) |
| **v0.4.0** (current) | MediGPT `small` (27.8M params, 8,192-token BPE, 512-token context), weights stored as int8 (28.0 MB) | The same pretrained weights (1,400 steps on 6.5M tokens of knowledge-base + MedQuAD text), fine-tuned again for 1,500 steps on the 49,000 knowledge-base conversations only, with a 512-token context; val loss 0.103; about 5 h on a 4-core CPU | With every guardrail: **64/96 answers accepted, all correct** (v0.3.0: 58/96), checked by hand. The full-precision checkpoint had 66 accepted; the int8 copy gave the same answers apart from opening/closing phrases, except one answer that invented a value ("Your Albumin is 4.36 g/dL"), which the number check rejected, and the desloratadine answer above. Median answer time 0.46 s (tiny: 0.13 s) |

## MediGPT (language model)
- **Type:** decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU), presets from 4.7M to 283M parameters.
- **Tokenizer:** byte-level BPE trained from scratch.
- **Training:** (1) next-token pretraining on general-English plus consumer-health text; (2) supervised fine-tuning on knowledge-base-grounded conversations and MedQuAD.
- **Intended use:** rephrase verified facts provided as context into plain language; answer general health-literacy questions with retrieval.
- **Out of scope:** diagnosis, dosing, emergencies, recalling exact reference values from memory.
- **Metrics:** run `scripts/evaluate_answers.py` (generation + guardrails, as in the app; `--questions` for your own list). The key safety number is **wrong answers accepted**, which must be 0; it was 0/16 for v0.1.0 after the guardrail fix described below, and 0/96 for v0.3.0 and v0.4.0 with every current guardrail.
- **Guardrail fix (found by evaluation):** an off-topic answer to an X-ray question ("pleural effusion" answered about blood sugar/ESR) was initially accepted, because X-ray findings and short abbreviations weren't checked. Both are now covered and tested.
- **Risks:** hallucination, outdated knowledge, English only.

## MediOCR (text recognition)
- **Type:** CRNN (CNN + 2-layer BiLSTM), CTC loss, 109 characters, 6.4M parameters.
- **Training data:** synthetic rendered lab/prescription lines; optional real-line fine-tuning.
- **Page clean-up (v0.2):** before reading, the page is evened out (shadows, a table around the page, white-on-black) and table borders are painted out; see `medilens/ocr/segment.py`.
- **Metrics:** synthetic validation CER 2.4% (v0.2.0). Robustness: run `scripts/evaluate_ocr.py`; the key safety number is **values read wrong**, which should be 0 (a wrong number is worse than a missing one). Real held-out CER: _TBD_ (needs real, consented report photos).
- **Number formats:** `7,800`, `1,50,000` (lakh grouping) and `0,9` (decimal comma) are understood. A number like `7.800` is read as 7,800 only when its own reference range is in the thousands, and the user is told.
- **Limitations:** printed text only; trained on synthetic lines, so real-photo accuracy is unmeasured. Struggles with handwriting, tilt beyond a few degrees (no deskew yet), glare, and rules drawn through the text itself.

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
