# Architecture

MediLens follows one rule above all: **facts come from verifiable code and curated data; neural networks perceive (read pixels) and phrase (write plain language) but never invent medical numbers.**

## 1. Pipelines

### Lab report
1. **Input**: photo/scan → MediOCR, PDF → embedded text (`pypdf`), or pasted text. Many lab systems place each table cell separately, so text read in file order runs columns together (`150 - 400237`); `read_pdf` rebuilds each printed row from where its pieces sit on the page (`pdfminer.six`) and uses the rebuilt rows only if they contain exactly the same digits as `pypdf`'s reading. The lab parser never takes a number that opens a range (`150 - 400`) as the result. Some PDF tools give glyphs private names (`g3` for the space), which `pypdf` writes into the text as `/g3`; `read_pdf` turns names the font puts at the space code back into spaces and replaces any other undecodable glyph with `�`, and no value is read from a line containing one.
2. **Parse** (`analysis/lab_report.py`): for each line, find the longest leading phrase that matches a known test (aliases plus fuzzy matching for OCR typos such as `Hemogl0bin`), then the value (`7,800`, `1,50,000`, decimal comma `0,9`; `7.800` counts as 7,800 only when the line's own range is in the thousands, and the user is told), an optional H/L flag, the unit and the reference range (`a - b`, `< b`, `> a`).
3. **Normalise units**: 85 unit spellings (`/cumm`, `x10³/µL`, `lakhs/cumm`, `mg%`…) map to canonical units with conversion factors. If the unit is missing, the most plausible unit is inferred from the value's magnitude and flagged as *assumed*.
4. **Interpret**: compare against **the report's own range first**, else typical adult ranges (sex-specific where relevant). Guideline bands add categories, e.g. *prediabetes range* for HbA1c 5.7–6.4 %. Critical values (e.g. K⁺ > 6.2 mmol/L) are escalated.
5. **Explain**: a template renders verified facts into plain language, with suggested questions for the doctor.

### Letters and reports
Text written in sentences (a clinic letter, discharge summary or case report) is recognised by its long lines (`looks_like_prose`). MediLens does not summarise it: `analysis/letter.py` lists the medicines and tests it names, by exact name matching, with the knowledge-base explanation of each, and states that numbers in the letter were not read.

### Prescription
Medicine names are matched against 45 medicine groups (generic and brand names, fuzzy). Strength, form, frequency (`BD`, `TDS`, `1-0-1`, `q8h`), timing (`ac`/`pc`), route and duration (`x 5 days`, `5/7`, `1/52`) are decoded. A small rule set flags combinations worth checking with a pharmacist (for example warfarin + NSAID, or ciprofloxacin + antacid). Unrecognised items are listed, never guessed.

### Chest X-ray
`looks_like_xray` rejects colour photos, then MediXNet predicts 14 findings. Per-finding thresholds tuned on validation data (Youden's J) decide what is reported, and Grad-CAM shows where the model looked. Wording is always "may be consistent with", with urgency hints (for example pneumothorax → seek care if symptomatic).

### Questions
1. Red-flag regexes run first. A self-harm signal returns only supportive crisis guidance; other emergencies prepend an emergency banner.
2. Dose-change questions get a fixed refusal notice.
3. BM25 retrieves knowledge-base passages; with the current document's explanation, they form the `<|context|>` turn.
4. MediGPT generates; `filter_generated` drops sentences containing dose instructions not present in the context and softens overconfident diagnoses. The **grounding check** rejects answers that mention a medicine or test not present in the question/context (e.g. answering about furosemide when asked about amlodipine) or that never mention what was asked about. Every number in a generated answer must appear in the question or context (`ungrounded_numbers`), and every sentence except fixed safe phrases must be built from the passage about the entity that was asked about, at least half of its three-word sequences (`unsupported_sentences`): a model must not borrow facts from the other retrieved passages. A question about high (or low) values must be answered about that direction (`wrong_direction`), and an answer must not be only about another medicine that shares the asked medicine's knowledge-base entry, such as fexofenadine for desloratadine (`sibling_medicines`). `looks_degenerate` catches looping or empty output. Any rejection falls back to the curated passages about the entity in question.

SFT data mirrors inference: the correct passage is mixed with 0–2 distractor passages, so the model learns to answer from the relevant one.

## 2. Models

### MediGPT (`text/model.py`)
| | tiny | small | base | medium |
|---|---|---|---|---|
| d_model | 192 | 512 | 768 | 1024 |
| layers | 4 | 8 | 12 | 24 |
| heads / KV heads | 6 / 2 | 8 / 4 | 12 / 4 | 16 / 4 |
| context | 512 | 1024 | 2048 | 2048 |
| params (16k vocab) | 4.7M | 32M | 88M | 283M |

Pre-norm RMSNorm; rotary position embeddings; grouped-query attention (smaller KV cache, fast on CPU); SwiGLU feed-forward; tied embeddings; residual projections scaled by 1/√(2L). Training: AdamW (β = 0.9/0.95, wd 0.1 on matrices only), cosine LR with warmup, gradient clipping, bf16 autocast on GPU.

Chat template:
```
<|bos|><|system|>…<|end|><|context|>…<|end|><|user|>…<|end|><|assistant|>…<|end|><|eos|>
```
Only assistant tokens carry loss during fine-tuning.

### Tokenizer (`text/tokenizer.py`)
Byte-level BPE with GPT-style pre-tokenisation. Id layout: 256 bytes, then 8 special tokens, then merges. Training uses incremental pair counts and a lazy heap, so it is fast in pure Python.

### MediOCR (`ocr/crnn.py`)
Input: a line at 32 px height, any width. CNN (64→128→256→256→384→384→384 channels) reduces height to 1 and width by 4. A 2-layer BiLSTM (256 hidden) feeds a linear layer over 109 characters plus the CTC blank. Before that, the page is cleaned (`ocr/segment.py`): it is divided by a local estimate of the paper brightness (the brightest spot in each of the four quadrants around a point, keeping the darkest, so sharp shadow edges and the table around a photographed page are handled), white-on-black is inverted, and table borders (ink runs far longer than a character) are painted out. Pages are then split into lines and table cells by classical projection-profile segmentation. The reader sees the cleaned page too. Cells on a line are joined with a double space, which the lab parser uses as a column break.

### MediXNet (`vision/xray_net.py`)
Stem (2 conv + max-pool) → 4 residual stages (64/128/256/512 channels, 2 blocks each) with squeeze-and-excitation → global average pool → dropout → 14 logits. Zero-initialised last BatchNorm in each block. Grayscale 320×320 letterboxed input. Augmentation has no horizontal flips, because left/right matters on a chest film. Weighted BCE counters class imbalance.

## 3. Why hybrid (rules + neural)?
A small model trained from scratch on a modest corpus *will* hallucinate if asked to recall reference ranges or doses. Keeping numbers in deterministic code makes the critical path testable (see `tests/test_analysis.py`) and auditable by clinicians, who can review the JSON knowledge base directly. The neural parts do what rules can't: read messy pixels, see patterns in radiographs, and talk naturally.
