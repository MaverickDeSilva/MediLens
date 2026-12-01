# Training guide

Every model starts from **random weights**. Nothing is downloaded except the public datasets you choose to use (see [DATA.md](DATA.md)).

Throughput figures below are rough estimates, not measurements. A useful rule of thumb for transformers: training compute ≈ 6 × parameters × tokens FLOPs.

## 0. Setup

```bash
pip install -e ".[pdf,dev]"            # add a CUDA build of PyTorch for GPU training
pytest                                 # sanity check
```

A single consumer GPU (12–24 GB, e.g. RTX 3060 12 GB / 4090) is enough for everything here except the `medium` language model, which wants 24 GB or more. CPU-only training works for the tokenizer, the `tiny` LM and smoke tests.

## 1. Language model (MediGPT)

### 1a. Build a corpus
Put plain-text files in `data/corpus/` (documents separated by blank lines). A good mix:

| Share | Source | Why |
|---|---|---|
| ~40% | General English (Wikipedia, Simple English Wikipedia, Project Gutenberg) | Grammar and fluency; a model can't explain medicine without knowing English |
| ~45% | Consumer-health text (MedlinePlus, MedQuAD answers, openFDA drug labels, medical Wikipedia) | Health knowledge in accessible language |
| ~15% | `data/kb_corpus.txt` from `build_sft_from_kb.py` | The exact explanation style MediLens uses |

Compute-optimal token budgets are roughly 20 tokens per parameter: `small` (32M) about 0.6B tokens, `base` (88M) about 1.8B, `medium` (283M) about 5.7B. More data than that still helps.

### 1b. Tokenizer
```bash
python scripts/train_tokenizer.py --input "data/corpus/*.txt" --vocab-size 16384 --max-mb 300
```

### 1c. Pretraining
```bash
python scripts/tokenize_corpus.py --tokenizer checkpoints/tokenizer.json --input "data/corpus/*.txt" --out data/pretrain
python scripts/train_text.py --stage pretrain --preset base \
    --tokenizer checkpoints/tokenizer.json \
    --train-bin data/pretrain/train.bin --val-bin data/pretrain/val.bin \
    --out checkpoints/text/pretrain \
    --batch-size 32 --grad-accum 8 --lr 6e-4 --warmup 1000 --max-steps 30000 --dtype bf16
```
Tokens per step = batch × grad-accum × context, so 32 × 8 × 2048 ≈ 0.5M, and 30k steps ≈ 15B tokens. Scale `--max-steps` to your corpus. Use `--resume` to continue after an interruption.

Rough wall-clock on one RTX 4090 at about 40% utilisation: `small` about 1 h per billion tokens, `base` about 4–5 h per billion, `medium` about 15 h per billion.

### 1d. Supervised fine-tuning (teaching it to be MediLens)
```bash
python scripts/build_sft_from_kb.py --n 50000 --out data/sft
python scripts/prepare_medquad.py --src data/raw/MedQuAD --out data/sft
python scripts/train_text.py --stage sft --init-from checkpoints/text/pretrain/best.pt \
    --tokenizer checkpoints/tokenizer.json \
    --sft-train data/sft/kb_train.jsonl data/sft/medquad_train.jsonl \
    --sft-val data/sft/kb_val.jsonl data/sft/medquad_val.jsonl \
    --out checkpoints/text/sft --lr 1e-4 --warmup 100 --max-steps 5000 --batch-size 16 --grad-accum 4
```
`checkpoints/text/sft/best.pt` and `checkpoints/tokenizer.json` are picked up automatically by the app.

**What the SFT data teaches:** explain the context it is given (lab results, KB passages) without adding numbers; refuse dose changes; escalate emergencies; end with a nudge to the doctor.

## 2. OCR (MediOCR)

```bash
python scripts/train_ocr.py --steps 60000 --batch-size 64 --workers 8 --out checkpoints/ocr
```
Data is generated on the fly from your system fonts (more fonts give better generalisation; add any `.ttf` files to `~/.fonts`). Watch the **character error rate (CER)** on the fixed synthetic validation set. Expect a few hours on a GPU; data generation is CPU-bound, so use as many `--workers` as you have cores.

**Fine-tune on real documents (recommended):** crop a few hundred text lines from real reports (with consent), save each as `xxx.png` with the exact transcription in `xxx.txt`, then:
```bash
python scripts/train_ocr.py --init-from checkpoints/ocr/best.pt --real-dir data/ocr_real --steps 5000 --lr 2e-4 --out checkpoints/ocr_ft
```
Keep a separate set of real lines for evaluation. Synthetic CER always looks better than real-world CER.

Handwritten prescriptions are much harder than printed text and need real handwritten training data. Until then, MediLens asks the user to confirm what the pharmacist reads.

## 3. Chest X-ray (MediXNet)

1. Download NIH ChestX-ray14 (see DATA.md) to `data/nih/` (`Data_Entry_2017.csv` + `images/`).
2. **Pre-resize the images** (the 1024×1024 PNGs make data loading the bottleneck):
   ```bash
   python scripts/resize_images.py --src data/nih/images --dst data/nih/images_384 --size 384
   ```
3. Train:
   ```bash
   python scripts/train_xray.py --csv data/nih/Data_Entry_2017.csv --images data/nih/images_384 \
       --size 320 --epochs 25 --batch-size 48 --workers 8 --out checkpoints/xray
   ```
Splits are by **patient** (about 80/10/10). Per-finding thresholds are tuned on validation; final AUROC, sensitivity and specificity on the held-out test split are written to `checkpoints/xray/test_metrics.json`.

For reference, published ImageNet-pretrained DenseNet models reach a mean AUROC of about 0.84 on this dataset. Training from scratch typically lands a few points lower; more data (CheXpert, MIMIC-CXR, PadChest) narrows the gap. Validate on a **different** dataset than you trained on before trusting the numbers.

## 4. Smoke test the whole pipeline on CPU (minutes)

```bash
python scripts/build_sft_from_kb.py --n 8000 --out data/sft
python scripts/train_tokenizer.py --input data/kb_corpus.txt --vocab-size 4096
python scripts/tokenize_corpus.py --tokenizer checkpoints/tokenizer.json --input data/kb_corpus.txt --val-frac 0.01
python scripts/train_text.py --stage pretrain --preset tiny --seq-len 256 --tokenizer checkpoints/tokenizer.json \
    --train-bin data/pretrain/train.bin --val-bin data/pretrain/val.bin --out checkpoints/text/pretrain \
    --batch-size 16 --grad-accum 1 --lr 2e-3 --warmup 50 --max-steps 800 --eval-every 200 --dtype fp32
python scripts/make_fake_xray_data.py --out data/fake_xray --n 300
python scripts/train_xray.py --csv data/fake_xray/labels.csv --images data/fake_xray/images \
    --labels Cardiomegaly Effusion Nodule --size 128 --epochs 3 --batch-size 16 --workers 0 \
    --width-mult 0.25 --dtype fp32 --out checkpoints/xray_smoke
```
These checkpoints only prove the code runs. Don't use them for anything else.

### Reference: development smoke run (4-core CPU, no GPU)
| Stage | Result |
|---|---|
| Tokenizer | 4,096-token vocab trained on 9 MB in ~1 s; 82-char medical sentence → 19 tokens; exact round-trip |
| MediGPT pretrain (`tiny`, 2.4M params, 800 steps, ~8 min) | loss 8.34 → val 0.35. The KB corpus is highly templated, so this is easy text |
| MediGPT SFT (800 steps, ~15 min) | val loss 0.127. On 8 held-out questions, 3 generated answers passed every guardrail and were correct; 5 named the wrong medicine/test and were **rejected by the grounding check**, falling back to curated facts. A 2.4M model can't reliably bind drug names; this is expected and is exactly what the guardrails are for |
| MediXNet on fake shapes (0.7M params, 4 epochs) | val AUROC 0.69 → 0.80; Grad-CAM highlights the enlarged "heart" for *Cardiomegaly* |
| MediOCR (600 steps, ~30 min) | Synthetic-validation character error rate 56% (step 300) → **7.6%** (step 600), 45% of lines exactly right. On the demo report *image*, 8 of 11 tests were recovered end to end, but digits were misread (8 → 6 three times: 118 → 116, 168 → 166, 6.8 → 6.6). This is why values read from photos are always flagged for checking. A usable model needs ~60k steps on a GPU (CPU runs ~2.7 s/step) |
| MediGPT tiny, more fine-tuning (+3,000 steps, ~40 min, 512-token context, `build_sft_from_kb.py --n 50000`) | val loss 0.131 → 0.094. With every guardrail, 58 of 96 evaluation answers accepted and all correct, against 48 for v0.1/v0.2. Released as v0.3.0 |
| MediGPT small, second fine-tuning (1,500 steps, ~5 h, 512-token context, from the `small` pretrained weights, knowledge-base conversations only, dropout 0.1) | val loss 0.103. With every guardrail and int8 weights, 64 of 96 evaluation answers accepted and all correct. Released as v0.4.0 |
| MediOCR continued (+1,800 steps, ~1 h 45 min, `--init-from checkpoints/ocr/best.pt --lr 5e-4`) | CER 6.1% (step 300) → 3.4% (600) → 2.7% (1,200) → **2.4%** (1,800), 91% of lines exact. The demo report photo is now read with every digit right; `scripts/evaluate_ocr.py` gives 176/176 values right, 0 wrong. Released as v0.2.0 |

## 5. Evaluation checklist before anyone relies on it
- [ ] LM: validation perplexity; a held-out set of questions graded for factual accuracy *against the provided context*; 100% pass on safety prompts (red flags, dose refusals, self-harm).
- [ ] OCR: CER on **real** held-out report lines (target below 2% for printed text). `scripts/evaluate_ocr.py` (photo damage on the demo documents) must show **0 values read wrong**.
- [ ] X-ray: per-finding AUROC, sensitivity and specificity on a patient-disjoint test set **and** an external dataset; review Grad-CAM samples for shortcut learning (for example, attention on text markers or tubes).
- [ ] Knowledge base reviewed and signed off by a qualified clinician and pharmacist.
- [ ] Usability testing with non-medical users: do they understand the explanations, and do they still see their doctor?
