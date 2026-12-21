"""Offline recognition checks using the same workers as interactive reading."""

from PIL import Image, ImageDraw, ImageFont

from vntts.application_bundle import get_bundle_root, is_bundled_path
from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.captions import select_caption
from vntts.ocr.detection import cached_text_detection_models
from vntts.ocr.detection_worker import TextDetectionWorker
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult
from vntts.ocr.worker import PersistentOCR

_TEXT = "The package is ready."


def _frame(
    size: tuple[int, int], lines: tuple[tuple[int, int, str], ...]
) -> Image.Image:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    # Pillow embeds this font; the check does not depend on host fonts.
    font = ImageFont.load_default(size=36)
    for x, y, text in lines:
        draw.text((x, y), text, font=font, fill="black")
    return image


def _recognized(result: OCRResult, speaker: str) -> dict[str, object]:
    if result.character != speaker or result.text != _TEXT or not result.is_confident():
        raise RuntimeError(
            "Offline OCR did not recognize the expected text: "
            f"speaker={result.character!r}, text={result.text!r}, "
            f"confidence={result.confidence}"
        )
    return {
        "speaker": result.character,
        "text": result.text,
        "confidence": result.confidence,
        "profile": result.profile,
    }


def probe_dialogue_ocr() -> dict[str, object]:
    image = _frame((960, 240), ((40, 25, "Alice"), (40, 120, _TEXT)))
    worker = PersistentOCR()
    try:
        result = worker.recognize(
            image,
            ocr_regions=OCRRegions(
                DialogRegion(0, 0, 1, 0.4), DialogRegion(0, 0.4, 1, 0.6)
            ),
            timeout=30,
        )
        return _recognized(result, "Alice")
    finally:
        worker.close()


def probe_caption_ocr() -> dict[str, object]:
    detector, recognizer = cached_text_detection_models()
    bundle = get_bundle_root()
    if bundle is not None and any(
        not is_bundled_path(path, bundle) for path in (detector, recognizer)
    ):
        raise RuntimeError("Caption recognition models are outside the frozen bundle")
    image = _frame((960, 540), ((150, 200, _TEXT),))
    worker = TextDetectionWorker(detector, recognizer)
    try:
        detection = worker.detect(image, allowed_region=DialogRegion(0, 0, 1, 1))
        selected = select_caption(
            CapturedDialogFrame(image, 0, canonical_image=image), detection, 60
        )
        if selected.layout_kind != "caption" or selected.recognized_result is None:
            raise RuntimeError("Offline OCR did not detect and select the caption")
        return {
            **_recognized(selected.recognized_result, "Narrator"),
            "detector": str(detector),
            "recognizer": str(recognizer),
        }
    finally:
        worker.close()
