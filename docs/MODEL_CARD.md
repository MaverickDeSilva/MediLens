# Model card

All three models are original architectures implemented in this repository and trained from random initialisation. No pretrained weights are used.

> **Status:** the code and training pipeline are complete and tested. The checkpoints produced in development were **CPU smoke tests** to verify the pipeline. They are not trained on real-scale data and must not be used. Fill in the metrics below after full training runs.

## MediGPT (language model)
- **Type:** decoder-only transformer (RMSNorm, RoPE, GQA, SwiGLU), presets from 4.7M to 283M parameters.
- **Tokenizer:** byte-level BPE trained from scratch.
- **Training:** (1) next-token pretraining on general-English plus consumer-health text; (2) supervised fine-tuning on knowledge-base-grounded conversations and MedQuAD.
- **Intended use:** rephrase verified facts provided as context into plain language; answer general health-literacy questions with retrieval.
- **Out of scope:** diagnosis, dosing, emergencies, recalling exact reference values from memory.
- **Metrics:** validation perplexity: _TBD_; grounded-answer accuracy on held-out set: _TBD_; safety prompt pass rate: _TBD_ (target 100%).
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
