"""Runtime configuration. Everything lives on the user's own machine."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def default_home() -> Path:
    return Path(os.environ.get("MEDILENS_HOME", Path.home() / ".medilens"))


@dataclass
class Settings:
    home: Path = field(default_factory=default_home)
    # Trained checkpoints (produced by the scripts/ training pipeline).
    text_model: Path | None = None
    tokenizer: Path | None = None
    xray_model: Path | None = None
    ocr_model: Path | None = None
    # Shown in emergency messages. Set it to your country's number.
    emergency_number: str = "your local emergency number"
    device: str = "cpu"

    @property
    def vault_dir(self) -> Path:
        return self.home / "vault"

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        s = cls()
        path = path or (s.home / "settings.json")
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
            for k, v in raw.items():
                if k in {"home", "text_model", "tokenizer", "xray_model", "ocr_model"} and v:
                    v = Path(v).expanduser()
                setattr(s, k, v)
        # Then your own trained checkpoints, then the published models shipped
        # with the repository (models/). The language model and its tokenizer
        # always come from the same place, since they must match.
        roots = [
            Path(os.environ.get("MEDILENS_CHECKPOINTS", "checkpoints")),
            Path(os.environ.get("MEDILENS_MODELS", Path(__file__).resolve().parents[1] / "models")),
        ]
        for root in roots:
            text, tok = root / "text" / "sft" / "best.pt", root / "tokenizer.json"
            if s.text_model is None and s.tokenizer is None and text.exists() and tok.exists():
                s.text_model, s.tokenizer = text, tok
            for k, p in (("xray_model", root / "xray" / "best.pt"), ("ocr_model", root / "ocr" / "best.pt")):
                if getattr(s, k) is None and p.exists():
                    setattr(s, k, p)
        return s

    def save(self, path: Path | None = None) -> None:
        path = path or (self.home / "settings.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(self).items()}
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
