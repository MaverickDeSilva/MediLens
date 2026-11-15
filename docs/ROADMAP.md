# Roadmap

## Phase 1: foundation ✅
- [x] From-scratch architectures: MediGPT, BPE tokenizer, MediOCR, MediXNet
- [x] Deterministic lab report and prescription understanding over a curated knowledge base
- [x] Encrypted vault, offline guard, local-only web app and CLI
- [x] Safety layer (red flags, dose refusal, output guardrails)
- [x] Training scripts for all models + grounded SFT data generator
- [x] Test suite (CPU)

## Phase 2: real training and evaluation
- [ ] Assemble the pretraining corpus (see DATA.md) and train `base` MediGPT on GPU
- [ ] Train MediOCR at full scale; collect and label (with consent) a real evaluation set of report lines
- [ ] Train MediXNet on ChestX-ray14; external validation on a second dataset
- [ ] Build a safety red-team prompt set and an automatic evaluation harness
- [ ] Clinician and pharmacist review of the knowledge base

## Phase 3: product
- [ ] Track lab values over time (trend charts from vault history)
- [ ] Desktop installer (bundled Python, one click)
- [ ] Int8 quantisation and ONNX export for faster CPU and mobile inference
- [ ] Layout-aware OCR for complex multi-column reports
- [ ] Handwriting recognition for prescriptions (needs a consented dataset)
- [ ] More languages: translated knowledge base, multilingual corpus, red-flag patterns per language
- [ ] More document types: urine tests, ECG reports, discharge summaries, ultrasound reports

## Phase 4: trust
- [ ] Usability study with non-medical users
- [ ] Independent security review of the vault and web app
- [ ] Regulatory assessment for target countries
