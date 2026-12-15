"""Recognition data and confidence thresholds."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from PIL import Image

from vntts.dialog import is_symbol_only_text

default_minimum_ocr_confidence = 60.0

OcrData = Mapping[str, Sequence[object]]


@dataclass(frozen=True)
class OCRLine:
    text: str
    left: int
    top: int
    right: int
    bottom: int


def format_ocr_confidence(score: float, minimum: float) -> str:
    """Keep the displayed score on the same side of the recognition threshold."""
    for places in (0, 1, 2):
        value = f"{score:.{places}f}"
        if (float(value) < minimum) == (score < minimum):
            return f"{value}%"
    return f"{score}%"


@dataclass(frozen=True)
class OCRResult:
    character: str
    text: str
    confidence: float
    profile: str
    attempts: int
    corrections: tuple[str, ...] = ()
    processed_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_confidence: float | None = None
    dialogue_confidence: float | None = None
    speaker_note: str = ""
    source_text_confirmed: bool = False
    sparse_model_needed: bool = False

    def is_confident(self, minimum: float = default_minimum_ocr_confidence) -> bool:
        return self.confidence >= minimum and (
            any(character.isalnum() for character in self.text)
            or is_symbol_only_text(self.text)
        )

    def is_readable(self, minimum: float = default_minimum_ocr_confidence) -> bool:
        # Exact source authority does not change the measured OCR confidence.
        return self.source_text_confirmed or self.is_confident(minimum)
