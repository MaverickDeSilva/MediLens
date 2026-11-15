import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from medilens.ocr.charset import Charset
from medilens.ocr.crnn import MediOCR
from medilens.ocr.segment import clean_page, light_on_dark, segment_page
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


def _table_page(w=800, h=300):
    """Three rows of (name, value) blocks, like a two-column lab report."""
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    for y in (40, 120, 200):
        d.rectangle((40, y, 240, y + 20), fill=0)
        d.rectangle((500, y, 600, y + 20), fill=0)
    return img


def _lines_and_cells(img):
    segs = segment_page(img)
    return len({s.line for s in segs}), len(segs)


def test_segmentation_survives_photo_lighting():
    page = np.asarray(_table_page(), dtype=np.float32)
    shadow = page.copy()
    shadow[:, :400] *= 0.45  # sharp shadow over the left half
    yy, xx = np.mgrid[: page.shape[0], : page.shape[1]]
    corner = np.where(xx + yy < 450, page * 0.5, page)  # diagonal shadow edge
    table = Image.new("L", (1000, 500), 50)
    table.paste(_table_page(), (100, 100))  # page photographed on a dark table
    for img in (Image.fromarray(shadow.astype(np.uint8)), Image.fromarray(corner.astype(np.uint8)), table):
        assert _lines_and_cells(img) == (3, 6)


def test_table_rules_do_not_glue_lines_together():
    img = _table_page()
    d = ImageDraw.Draw(img)
    for y in (20, 90, 170, 250):  # rules between the rows
        d.line((20, y, 780, y), fill=0, width=2)
    for x in (20, 400, 780):  # box and column divider
        d.line((x, 20, x, 250), fill=0, width=2)
    assert _lines_and_cells(img) == (3, 6)
    assert clean_page(np.asarray(img))[20:251, 400].min() == 255  # painted out for the reader too


def test_light_on_dark_detection():
    page = Image.new("L", (800, 300), 255)
    d = ImageDraw.Draw(page)
    for i, y in enumerate(range(30, 280, 30)):
        d.text((40, y), f"Hemoglobin  10.{i}  g/dL  12.0 - 15.5", fill=0)  # real (thin-stroked) text
    assert not light_on_dark(np.asarray(page))
    assert light_on_dark(255 - np.asarray(page))
    small_page_on_table = Image.new("L", (1600, 1200), 40)
    small_page_on_table.paste(page, (100, 100))  # only ~12% of the photo is paper
    assert not light_on_dark(np.asarray(small_page_on_table))
