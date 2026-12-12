"""MediLens orchestrator: routes a document to the right pipeline and answers
follow-up questions, with safety checks on the way in and out.

    upload -> detect type -> (OCR) -> deterministic analysis (facts)
           -> plain-language explanation (template, optionally LM-polished)
    question -> red-flag check -> BM25 retrieval + document facts -> MediGPT
             -> guardrails -> answer (falls back to retrieved facts if needed)
"""

from __future__ import annotations

import io
import re
import logging
from dataclasses import dataclass, field

from PIL import Image

from . import DISCLAIMER
from .analysis import documents
from .analysis.lab_report import analyse_lab_text, explain_lab_report, table_rows
from .analysis.letter import analyse_letter, explain_letter
from .analysis.prescription import analyse_prescription_text, explain_prescription
from .config import Settings
from .retrieval.bm25 import BM25Index, knowledge_passages
from .safety.guard import (
    DOSE_NOTICE,
    filter_generated,
    is_dose_question,
    entity_ids,
    looks_degenerate,
    unanswered_entities,
    ungrounded_entities,
    ungrounded_numbers,
    sibling_medicines,
    unsupported_sentences,
    with_disclaimer,
    wrong_direction,
)
from .safety.red_flags import check_red_flags, emergency_message

log = logging.getLogger("medilens")

KINDS = ("auto", "lab_report", "prescription", "xray")

# Questions *about* a condition (vs. reporting a symptom happening now).
_EDUCATIONAL = re.compile(
    r"\b(what\s+(is|are|causes|does|do)|explain|define|meaning\s+of|signs\s+of|symptoms\s+of|risk\s+factors?|how\s+(is|are|do|does)\s+\w+\s+(treated|diagnosed|prevented))\b",
    re.I,
)


@dataclass
class Analysis:
    kind: str
    explanation: str
    structured: dict = field(default_factory=dict)
    extracted_text: str = ""
    warnings: list[str] = field(default_factory=list)
    heatmap_png_b64: str | None = None
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class MediLensAssistant:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings.load()
        self._ocr = self._xray = self._chat = None
        self._loaded: set[str] = set()
        self.index = BM25Index(knowledge_passages())

    # ------------------------------------------------------- lazy model load
    def _get(self, name: str):
        if name in self._loaded:
            return getattr(self, f"_{name}")
        self._loaded.add(name)
        try:
            if name == "ocr" and self.s.ocr_model:
                from .ocr.engine import OCREngine
                self._ocr = OCREngine(self.s.ocr_model, self.s.device)
            elif name == "xray" and self.s.xray_model:
                from .analysis.xray import XrayAnalyzer
                self._xray = XrayAnalyzer(self.s.xray_model, self.s.device)
            elif name == "chat" and self.s.text_model and self.s.tokenizer:
                from .text.generate import ChatModel
                self._chat = ChatModel(self.s.text_model, self.s.tokenizer, self.s.device)
        except Exception as e:  # a broken checkpoint must not take the app down
            log.warning("could not load %s model: %s", name, e)
        return getattr(self, f"_{name}")

    def status(self) -> dict:
        return {
            "ocr_model": bool(self._get("ocr")),
            "xray_model": bool(self._get("xray")),
            "language_model": bool(self._get("chat")),
            "knowledge_passages": len(self.index.passages),
        }

    # -------------------------------------------------------------- analyse
    def analyse(self, data: bytes, kind: str = "auto", sex: str | None = None) -> Analysis:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        src = documents.sniff(data)
        warnings: list[str] = []
        text = ""
        img = None

        if src == "pdf":
            pdf = documents.read_pdf(data)
            text = pdf.text
            if not text.strip():
                return Analysis(kind, pdf.warnings[0] if pdf.warnings else
                                "This PDF has no selectable text (it is probably a scan). "
                                "Please export the page as an image (PNG/JPG) and upload that instead.")
            warnings += pdf.warnings
        elif src == "text":
            text = data.decode("utf-8")
        elif src == "image":
            img = Image.open(io.BytesIO(data))
            img.load()
        else:
            return Analysis(kind, "I could not read this file. Please upload a PNG/JPG image, a PDF, or a text file.")

        if img is not None:
            # A document photo stays "auto" until its text is read: only the
            # text tells a prescription from a lab report.
            if kind == "auto" and not documents.looks_like_document_image(img):
                kind = "xray"
            if kind == "xray":
                return self._analyse_xray(img)
            ocr = self._get("ocr")
            if ocr is None:
                return Analysis(kind, "The text-reading (OCR) model has not been trained yet, so I can't read "
                                "photos of documents. Train it with `python scripts/train_ocr.py`, or paste the text instead.")
            res = ocr.read_page(img)
            text = res.text
            # OCR can misread digits (e.g. 8 -> 6), which changes a result silently,
            # so values read from an image are always flagged for checking.
            if res.mean_confidence < 0.75:
                warnings.append("Parts of this image were hard to read. Some values may be wrong.")
            warnings.append("These values were read from a photo by the text-reading model. Please check each "
                            "number against your original report before relying on the explanation.")

        if kind in ("auto", "xray"):
            prose = documents.looks_like_prose(text) and table_rows(text) < 3
            kind = "letter" if prose else documents.classify_text(text)
        if kind == "letter":
            found = analyse_letter(text)
            explanation = explain_letter(found)
            structured = found
        elif kind == "prescription":
            p = analyse_prescription_text(text)
            explanation = explain_prescription(p)
            structured = p.to_dict()
        else:
            r = analyse_lab_text(text, sex=sex)
            explanation = explain_lab_report(r)
            structured = r.to_dict()
        return Analysis(kind, explanation, structured, text, warnings)

    def _analyse_xray(self, img: Image.Image) -> Analysis:
        from .analysis.xray import explain_xray

        model = self._get("xray")
        if model is None:
            return Analysis("xray", "The X-ray model has not been trained yet. Train it with "
                            "`python scripts/train_xray.py` (see docs/TRAINING.md).")
        r = model.analyse(img)
        d = r.to_dict()
        heat = d.pop("heatmap_png_b64")
        return Analysis("xray", explain_xray(r), d, "", [], heat)

    # ------------------------------------------------------------------ ask
    def ask(self, question: str, document: dict | None = None, history: list[dict] | None = None) -> dict:
        flags = check_red_flags(question)
        if flags and (any(f.key == "self_harm" for f in flags) or not _EDUCATIONAL.search(question)):
            # Someone describing a possible emergency gets only the emergency guidance.
            return {"answer": emergency_message(flags, self.s.emergency_number), "emergency": True, "sources": []}
        prefix = emergency_message(flags, self.s.emergency_number) + "\n\n---\n\n" if flags else ""
        if is_dose_question(question):
            prefix += DOSE_NOTICE + "\n\n"

        hits = self.retrieve(question, k=3)
        context_parts = []
        if document:
            context_parts.append("The person's document, as analysed:\n" + document.get("explanation", "")[:2500])
        context_parts += [f"{p.title}: {p.text}" for p, _ in hits]
        context = "\n\n".join(context_parts)
        # Generated sentences must come from the passages about what was asked
        # (plus the user's document), not from the other retrieved passages.
        linked = [self.index.by_id[e] for e in entity_ids(question) if e in self.index.by_id]
        own = "\n\n".join(([context_parts[0]] if document else []) + [f"{p.title}: {p.text}" for p in linked]) \
            if linked else context

        answer = None
        chat = self._get("chat")
        if chat is not None:
            try:
                raw = chat.reply(question, context=context, history=history, temperature=0.3, max_new_tokens=220)
                cleaned = filter_generated(raw, context)
                grounded = not ungrounded_entities(cleaned, question + "\n" + context)
                numbers_ok = not ungrounded_numbers(cleaned, question + "\n" + context)
                supported = not unsupported_sentences(cleaned, question + "\n" + own)
                on_topic = not (unanswered_entities(cleaned, question) or wrong_direction(cleaned, question)
                                or sibling_medicines(cleaned, question))
                if grounded and numbers_ok and supported and on_topic and not looks_degenerate(cleaned):
                    answer = cleaned
                else:
                    log.info("rejected generated answer (grounded=%s, numbers=%s, supported=%s, on_topic=%s)",
                             grounded, numbers_ok, supported, on_topic)
            except Exception as e:
                log.warning("generation failed: %s", e)
        if answer is None:
            answer = self._extractive_answer(question, hits, document)
        return {
            "answer": with_disclaimer(prefix + answer),
            "emergency": bool(flags),
            "sources": [p.title for p, _ in hits],
        }

    def retrieve(self, question: str, k: int = 3):
        """Entity linking first (a named medicine/test always gets its own
        passage, ranked first), then BM25 for the rest."""
        linked = [self.index.by_id[e] for e in entity_ids(question) if e in self.index.by_id]
        hits = [(p, float("inf")) for p in linked]
        for p, s in self.index.search(question, k=k + len(linked)):
            if p not in linked:
                hits.append((p, s))
        return hits[:max(k, len(linked))]

    @staticmethod
    def _extractive_answer(question: str, hits, document: dict | None) -> str:
        if not hits and not document:
            return ("I don't have information on that in my local knowledge base. "
                    "A doctor or pharmacist is the best person to ask.")
        parts = []
        if document and not hits:
            parts.append("Here is the explanation of your document again:\n\n" + document.get("explanation", ""))
        # If the question names a medicine or test, show only passages about it;
        # otherwise the best match, plus the runner-up only if it scored nearly as well.
        named = set(entity_ids(question))
        about = [(p, s) for p, s in hits if p.id in named]
        chosen = about or [(p, s) for i, (p, s) in enumerate(hits[:2]) if i == 0 or s >= 0.7 * hits[0][1]]
        chosen = chosen[:2]
        for p, _ in chosen:
            parts.append(f"**{p.title}.** {p.text}")
        return "\n\n".join(parts)
