# MediLens

**A private, fully local AI health assistant, built and trained from scratch.**

MediLens helps people without medical training understand their own health documents:

- 🧪 **Lab reports**: which results are outside the range, what each test measures, what high or low values commonly mean, and what to ask the doctor.
- 💊 **Prescriptions**: what each medicine is for, how to read "1 tab BD pc × 5/7", common side effects, warnings, and combinations worth checking with a pharmacist.
- 🩻 **Chest X-rays**: patterns a radiologist may comment on, explained in plain words, with a heatmap showing where the model looked.
- 💬 **Questions**: follow-up questions answered from a curated local knowledge base, with emergency-symptom detection.

> ⚠️ MediLens is a health-literacy tool, **not a doctor**. It does not diagnose, never changes doses, and can be wrong. It is not a certified medical device.

## Why it's different

| Requirement | How MediLens does it |
|---|---|
| **Personal data stays personal** | Runs 100% offline on your computer. A process-wide network guard blocks every non-local connection, the web UI binds to `127.0.0.1` only, and documents are stored in an **AES-256-GCM encrypted vault** unlocked by your National ID and password (scrypt key derivation). The National ID is never stored, only a salted hash names your vault folder. No cloud accounts, no telemetry. |
| **Our own model, not an existing one** | Every network (language model, OCR, X-ray CNN) and the tokenizer is **implemented in this repo and trained from random initialisation**. No pretrained weights, no third-party model downloads. PyTorch is used only as a maths library. |
| **Doesn't make up numbers** | Values, units and ranges are parsed and interpreted by **deterministic code over a curated knowledge base**. The language model only explains verified facts given to it as context, and its output passes through guardrails. |
| **Safe by design** | Red-flag detection (chest pain, stroke signs, overdose, self-harm…) runs *before* any model and points to emergency care. Requests to change doses are refused. Critical lab values are highlighted. |

## Architecture

```mermaid
flowchart LR
    U[Upload: photo / PDF / text] --> D{Detect type}
    D -->|document image| OCR[MediOCR<br/>CNN + BiLSTM + CTC]
    D -->|PDF / text| T[Text]
    OCR --> T
    D -->|chest X-ray| X[MediXNet<br/>ResNet-SE CNN + Grad-CAM]
    T --> L[Lab parser + KB<br/>ranges, units, critical values]
    T --> P[Prescription parser + KB<br/>abbreviations, interactions]
    L --> E[Plain-language explanation]
    P --> E
    X --> E
    E --> V[(Encrypted vault<br/>AES-256-GCM)]
    Q[Question] --> RF{Red-flag check}
    RF -->|emergency| EM[Seek care now]
    RF --> R[BM25 retrieval<br/>over local KB]
    R --> G[MediGPT<br/>decoder-only transformer]
    E --> G
    G --> GR[Guardrails] --> A[Answer]
```

| Component | What it is | Code |
|---|---|---|
| **MediGPT** | Decoder-only transformer: RMSNorm, rotary embeddings, grouped-query attention, SwiGLU, KV cache. Presets from 4.7M to 283M parameters. | `medilens/text/model.py` |
| **BPE tokenizer** | Byte-level BPE trained on your corpus; handles any language or character. | `medilens/text/tokenizer.py` |
| **MediOCR** | CRNN (7-layer CNN + 2-layer BiLSTM) trained with CTC loss on unlimited synthetic report and prescription lines. | `medilens/ocr/` |
| **MediXNet** | Residual CNN with squeeze-and-excitation attention; 14-finding multi-label chest X-ray classifier with per-finding calibrated thresholds and Grad-CAM. | `medilens/vision/` |
| **Knowledge base** | 46 lab tests (ranges, unit conversions, guideline bands, critical values), 3 dengue tests reported as positive/negative, 45 medicine groups, prescription abbreviations, 14 X-ray findings. | `medilens/knowledge/*.json` |
| **Safety** | Emergency red flags, dose-change refusal, removal of unsupported dose instructions, grounding checks (an answer is rejected if it names a medicine/test not in the question or context, contains a number that is not there, has sentences not built from the passage about what was asked, explains low values when high ones were asked about (or the reverse), or talks about a different medicine from the same group), degenerate-output detection. | `medilens/safety/` |
| **Privacy** | Encrypted vault, offline network guard, local-only web server with token + Host checks + strict CSP. | `medilens/privacy/`, `medilens/app/` |

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Quick start

```bash
git clone <this repo> && cd MediLens
python -m venv .venv && source .venv/bin/activate
pip install -e ".[pdf,dev]"
pytest                                  # 71 tests, CPU only
```

The lab-report and prescription explainers work **immediately** on text and PDFs, with no trained model needed:

```bash
python scripts/make_demo_documents.py   # fictional demo report + prescription
medilens analyse examples/demo_lab_report.txt --sex female
medilens analyse examples/demo_prescription.txt
medilens ask "What does a high TSH mean?"
medilens serve                          # private web app at http://127.0.0.1:8765
```

`examples/samples/` has eleven fictional sample documents to upload: blood counts (normal, and dengue with NS1 positive), diabetes and cholesterol, kidney and liver, thyroid and vitamins, urgent values, a prescription, a discharge letter, and the dengue report as a scan and as phone photos. Its [README](examples/samples/README.md) says what MediLens should show for each; `python scripts/make_sample_reports.py` regenerates them.

The web app is laid out like a phone app, with Home, Ask, Reports and More tabs and a + button to upload a report. To save reports, create an account with your **National ID** (Sri Lankan NIC, old `851234567V` or new `198512345678` format) and a password of 8 or more characters. Each National ID gets its own encrypted vault on this computer, so family members can use **Switch** to sign in to their own. You can also continue without an account; nothing is saved then.

Reading photos uses the text-reading (OCR) model, X-rays need the X-ray model, and free-form answers use the language model. Small trained versions of the first two are included (see below); X-rays need training on real data.

## Trained models (included)

Trained weights ship in the [`models/`](models/) folder, so `git clone` (or `git pull`) gives you working models with no extra download. `medilens status` shows which ones the app found. Every model was trained from scratch by this project's own scripts, only on synthetic and knowledge-base data (no personal data). [`models/MODELS.json`](models/MODELS.json) lists each file's version, training metrics and SHA-256 checksum.

| Model | Size | Can it be relied on? |
|---|---|---|
| Language model (MediGPT `small` v0.4, 27.8M params, 512-token context, 8-bit weights) + tokenizer | 28.0 MB | **No.** Small CPU-trained model. In evaluation two in three of its answers pass every guardrail (all correct); the rest are replaced with curated facts. The previous 2.4M-parameter `tiny` model (v0.3.0) passed 58 of 96, against 64 for this one (see the model card) |
| Text reader for photos (MediOCR v0.2, 6.4M params) | 12.9 MB | **Not on its own.** Reads the demo report correctly under 16 kinds of photo damage (shadows, blur, a table around the page, boxed tables…; `scripts/evaluate_ocr.py`), but it was trained only on synthetic text and has not been tested on real reports. The app always asks you to check each number |
| Chest X-ray (MediXNet) | not included | Needs real chest X-ray data and a GPU (see [docs/TRAINING.md](docs/TRAINING.md)) |

Models you train yourself go in `checkpoints/` (never committed: it may hold models fine-tuned on personal documents), and the app **prefers them** over `models/`. To publish your own trained models into `models/`:
```bash
python scripts/export_models.py --version v0.4.0 --tokenizer checkpoints/tokenizer.json --text checkpoints/text/sft/best.pt --ocr checkpoints/ocr/best.pt --int8 text --out-dir models
```

## Training the models (from scratch)

Full guide, including hardware estimates: **[docs/TRAINING.md](docs/TRAINING.md)**. Data sources and licences: **[docs/DATA.md](docs/DATA.md)**.

```bash
# 1. Language model
python scripts/build_sft_from_kb.py --n 50000 --out data/sft                # grounded instruction data
python scripts/prepare_medquad.py --src data/raw/MedQuAD --out data/sft     # + public consumer-health Q&A
python scripts/train_tokenizer.py --input "data/corpus/*.txt" --vocab-size 16384
python scripts/tokenize_corpus.py --tokenizer checkpoints/tokenizer.json --input "data/corpus/*.txt"
python scripts/train_text.py --stage pretrain --preset small --tokenizer checkpoints/tokenizer.json \
    --train-bin data/pretrain/train.bin --val-bin data/pretrain/val.bin --out checkpoints/text/pretrain
python scripts/train_text.py --stage sft --init-from checkpoints/text/pretrain/best.pt \
    --tokenizer checkpoints/tokenizer.json --sft-train data/sft/kb_train.jsonl data/sft/medquad_train.jsonl \
    --sft-val data/sft/kb_val.jsonl --out checkpoints/text/sft --lr 1e-4 --max-steps 5000

# 2. OCR (synthetic data, no download needed)
python scripts/train_ocr.py --steps 60000 --out checkpoints/ocr

# 3. Chest X-ray (NIH ChestX-ray14, ~45 GB)
python scripts/train_xray.py --csv data/nih/Data_Entry_2017.csv --images data/nih/images --out checkpoints/xray
```

## Project layout

```
medilens/
  text/        tokenizer, MediGPT model, chat template, datasets, generation
  ocr/         MediOCR (CRNN), synthetic data, page segmentation, runtime engine
  vision/      MediXNet, preprocessing, patient-split dataset, metrics, Grad-CAM
  analysis/    lab report, prescription and X-ray analysers, document loading
  knowledge/   curated JSON knowledge base + lookup / unit conversion
  retrieval/   BM25 search over the knowledge base
  safety/      red flags and output guardrails
  privacy/     encrypted vault and offline network guard
  app/         local web server + UI (standard library only)
  assistant.py orchestrator, cli.py command line
scripts/       data preparation and training
tests/         unit and integration tests
docs/          architecture, training, data, privacy, safety, model card, roadmap
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Training guide](docs/TRAINING.md)
- [Datasets and licences](docs/DATA.md)
- [Privacy and threat model](docs/PRIVACY.md)
- [Safety and limitations](docs/SAFETY.md)
- [Model card](docs/MODEL_CARD.md)
- [Roadmap](docs/ROADMAP.md)

## Medical disclaimer

MediLens provides general health information to help people understand their documents. It is not medical advice, diagnosis or treatment, and it is not a substitute for a qualified healthcare professional. In an emergency, contact your local emergency number immediately.

## Licence

MediLens is released under the [MIT License](LICENSE): you may use, change and share the code and the included models, as long as you keep the copyright notice. Datasets you download for training keep their own licences; see [docs/DATA.md](docs/DATA.md).
