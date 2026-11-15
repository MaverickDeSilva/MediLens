# data/

Training data lives here and is **never committed** (see `.gitignore`).
See [docs/DATA.md](../docs/DATA.md) for sources and licences and
[docs/TRAINING.md](../docs/TRAINING.md) for the expected layout:

```
data/corpus/        plain-text pretraining corpus (*.txt)
data/pretrain/      train.bin / val.bin (from scripts/tokenize_corpus.py)
data/sft/           *.jsonl conversations (from build_sft_from_kb.py, prepare_medquad.py)
data/raw/MedQuAD/   git clone of MedQuAD
data/nih/           NIH ChestX-ray14 (Data_Entry_2017.csv + images/)
data/ocr_real/      optional real OCR lines (xxx.png + xxx.txt)
```

Never put real patient documents here unless they belong to you and stay on your machine.
