"""An off-the-shelf AI-image detector, wrapped as one weak signal.

Free AI-image detectors are known to flag real photos, so this score is
never used on its own: it becomes a reason to look ("an open detector rates
this photo as likely AI-generated") next to the other checks, and the raw
number is kept for measuring how often the detector is right.

The model runs locally through Hugging Face transformers, which is an
optional extra (pip install -r requirements-ai.txt). The weights are
downloaded by transformers on first use and are not part of this repo.

Default model: Organika/sdxl-detector (licence CC BY-NC 3.0, so
non-commercial use only). Its card says it was trained on Wikimedia images
and SDXL images made from captions of them, and that it may do worse on
images from other generators. Any image-classification model whose labels
say which class is AI and which is real can be used with --model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from PIL import Image, ImageOps

from .hashing import to_8bit
from .signals import Reason

DEFAULT_MODEL = "Organika/sdxl-detector"
DEFAULT_THRESHOLD = 0.9  # starting value; fixed on real data before any test run

# Label names used by common detectors, compared lower-case and trimmed.
AI_LABELS = frozenset({"artificial", "ai", "ai-generated", "ai_generated", "fake", "generated", "synthetic"})
REAL_LABELS = frozenset({"human", "hum", "real", "natural", "photo"})

# One image in, a list of {"label": str, "score": float} out, the shape the
# transformers image-classification pipeline returns.
Classifier = Callable[[Image.Image], list]


class MissingExtras(RuntimeError):
    """transformers (and torch) aren't installed."""


class UnknownLabels(ValueError):
    """The model's labels don't say which class is AI-generated."""


class ModelLoadError(RuntimeError):
    """The model couldn't be loaded (wrong id or revision, no network, ...)."""


def ai_probability(predictions: list) -> float:
    """How strongly the model says "AI-generated", from 0 to 1.

    With both an AI and a real label in the output, the AI share of the two;
    with only one of them, that label's score (or one minus it).
    """
    ai = real = 0.0
    seen_ai = seen_real = False
    for p in predictions:
        label = str(p.get("label", "")).strip().lower()
        score = float(p.get("score", 0.0))
        if label in AI_LABELS:
            ai, seen_ai = ai + score, True
        elif label in REAL_LABELS:
            real, seen_real = real + score, True
    if seen_ai and seen_real:
        total = ai + real
        return ai / total if total > 0 else 0.5
    if seen_ai:
        return min(max(ai, 0.0), 1.0)
    if seen_real:
        return min(max(1.0 - real, 0.0), 1.0)
    labels = sorted({str(p.get("label")) for p in predictions})
    raise UnknownLabels(f"can't tell which of these labels means AI-generated: {labels}")


def pipeline_classifier(model: str = DEFAULT_MODEL, revision: str | None = None) -> Classifier:
    """A local transformers pipeline for `model` (downloads weights on first use).

    Always on the CPU: left alone it picks the Mac GPU, where recent torch
    crashes on macOS 14, and scores then depend on the machine.
    """
    try:
        from transformers import pipeline
    except ImportError:
        raise MissingExtras(
            "the AI-image score needs extra packages: pip install -r requirements-ai.txt") from None
    try:
        pipe = pipeline("image-classification", model=model, revision=revision, device="cpu")
    except Exception as e:  # transformers raises OSError, ValueError, ... depending on what's wrong
        at = f" (revision {revision})" if revision else ""
        raise ModelLoadError(f"couldn't load model {model}{at}: {e}") from e
    return lambda img: pipe(img)


@dataclass
class Detector:
    model: str = DEFAULT_MODEL
    revision: str | None = None
    threshold: float = DEFAULT_THRESHOLD
    classify: Classifier | None = None
    _ready: Classifier | None = field(default=None, init=False, repr=False)

    def load(self) -> Classifier:
        """Load the model now (once), so a bad id fails before any photo is read."""
        if self._ready is None:
            self._ready = self.classify or pipeline_classifier(self.model, self.revision)
        return self._ready

    def score(self, img: Image.Image) -> float:
        classify = self.load()
        # Same orientation as shown on the site, and plain 8-bit RGB (no alpha, no palette).
        img = to_8bit(ImageOps.exif_transpose(img)).convert("RGB")
        return ai_probability(classify(img))

    def reason(self, probability: float) -> Reason | None:
        return ai_score_reason(probability, self.threshold)


def ai_score_reason(probability: float, threshold: float = DEFAULT_THRESHOLD) -> Reason | None:
    if probability >= threshold:
        return Reason("ai_score", "An open AI-image detector rates this photo as likely AI-generated. "
                                  "These detectors also flag real photos, so treat it as a hint.")
    return None
