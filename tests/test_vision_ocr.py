import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from medilens.ocr.charset import Charset
from medilens.ocr.crnn import MediOCR
from medilens.ocr.segment import segment_page
from medilens.ocr.synth import SynthLineDataset, collate_lines, edit_distance, find_fonts, random_text
from medilens.vision.gradcam import gradcam
from medilens.vision.metrics import auroc, youden_threshold
from medilens.vision.preprocess import looks_like_xray, preprocess
from medilens.vision.xray_net import MediXNet, MediXNetConfig


def test_medixnet_shapes_and_gradcam():
    cfg = MediXNetConfig(widths=(16, 32, 64, 128), stem_width=16, image_size=128)
    m = MediXNet(cfg)
    x = torch.randn(2, 1, 128, 128)
    assert m(x).shape == (2, 14)
    heat = gradcam(m, x[:1].clone().requires_grad_(True), class_idx=1)
    assert heat.shape == (128, 128) and 0 <= heat.min() and heat.max() <= 1


def test_preprocess_and_xray_check():
    gray = Image.fromarray((np.random.rand(300, 260) * 255).astype(np.uint8))
    assert preprocess(gray, 128).shape == (1, 128, 128)
    assert looks_like_xray(gray)[0]
    colour = Image.new("RGB", (300, 300), (200, 30, 30))
    assert not looks_like_xray(colour)[0]


def test_auroc_and_threshold():
    y = np.array([0, 0, 1, 1])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert abs(auroc(np.array([0.5, 0.5, 0.5, 0.5]), y) - 0.5) < 1e-9
    t = youden_threshold(np.array([0.1, 0.2, 0.8, 0.9]), y)
    assert 0.2 < t <= 0.8


def test_charset_ctc_decode():
    cs = Charset()
    ids = cs.encode("Hb 12.5")
    # simulate CTC output with repeats and blanks
    ctc = []
    for i in ids:
        ctc += [i, i, 0]
    assert cs.decode_greedy(ctc) == "Hb 12.5"


def test_crnn_forward_ctc():
    m = MediOCR()
    x = torch.randn(3, 1, 32, 160)
    logp = m(x)
    assert logp.shape == (40, 3, len(Charset().chars) + 1)
    loss = torch.nn.CTCLoss(zero_infinity=True)(logp, torch.randint(1, 50, (15,)), torch.full((3,), 40), torch.tensor([5, 5, 5]))
    loss.backward()


def test_synth_dataset_deterministic():
    if not find_fonts():
        return
    ds = SynthLineDataset(10, seed=3)
    a, b = ds[4], ds[4]
    assert a[2] == b[2] and torch.equal(a[0], b[0])
    batch = collate_lines([ds[i] for i in range(4)])
    images, targets, tlens, widths, texts = batch
    assert images.shape[0] == 4 and targets.numel() == int(tlens.sum())
    assert all(w >= l for w, l in zip(widths, tlens))  # CTC feasibility


def test_random_text_variety():
    rng = random.Random(0)
    texts = {random_text(rng) for _ in range(200)}
    assert len(texts) > 150


def test_segment_page_finds_lines_and_columns():
    img = Image.new("L", (800, 300), 255)
    d = ImageDraw.Draw(img)
    for i, y in enumerate((40, 120, 200)):
        d.rectangle((40, y, 240, y + 20), fill=0)  # name column
        d.rectangle((500, y, 600, y + 20), fill=0)  # value column
    segs = segment_page(img)
    assert len({s.line for s in segs}) == 3
    assert len(segs) == 6


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
