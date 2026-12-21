"""Select ordinary scene text and crop captions from the original frame."""

from collections.abc import Callable
from dataclasses import replace

from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import (
    ScreenTextDetection,
    TextBlock,
    TextLine,
    center_in_region,
    group_text_lines,
)
from vntts.reading.dialogue import StoryObservationMatch

type StoryMatcher = Callable[[str, str], StoryObservationMatch]
type PrepareMatcher = Callable[[], StoryMatcher | None]


def select_ordinary_caption(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    prepare_matcher: PrepareMatcher | None = None,
) -> CapturedDialogFrame:
    """Keep the dialogue crop when its body is visible, even at low confidence."""
    dialogue = frame.dialogue_text_region
    if dialogue is not None and any(
        line.text.strip() and center_in_region(line.box, dialogue)
        for line in detection.lines
    ):
        return frame
    candidates = group_text_lines(
        line
        for line in detection.lines
        if frame.capture_region is None
        or not center_in_region(line.box, frame.capture_region)
    )
    if not candidates:
        return frame
    story_matcher = prepare_matcher() if prepare_matcher is not None else None
    if story_matcher is not None:
        matches = [
            (block, match)
            for block in candidates
            if (match := story_matcher("", block.text)).method
            not in ("expected-no-match", "no-expected-candidates")
        ]
        if not matches:
            return frame
        if len(matches) != 1 or not matches[0][1].complete:
            return frame.as_pending()
        candidate = matches[0][0]
    elif len(candidates) == 1:
        candidate = candidates[0]
    else:
        return frame.as_pending()
    return crop_caption(frame, candidate, minimum_confidence)


def crop_caption(
    frame: CapturedDialogFrame,
    candidate: TextBlock,
    minimum: float,
    *,
    layout: str | None = None,
    speaker: TextLine | None = None,
    continue_point: tuple[float, float] | None = None,
    silent_event_id: str | None = None,
) -> CapturedDialogFrame:
    confidence = min(line.confidence for line in candidate.lines)
    if confidence < minimum:
        return frame.as_pending(layout)
    layout = layout or "caption"
    image = frame.canonical_image
    assert image is not None
    box = TextBlock((speaker, *candidate.lines)).box if speaker else candidate.box
    crop = box.crop(image)
    provenance = frame.provenance
    if provenance is not None:
        provenance = replace(
            provenance,
            capture_bounds=box.capture_box(
                {"width": image.width, "height": image.height}
            ),
            output_dimensions=crop.size,
        )
        crop.info["capture_provenance"] = provenance.as_dict()
    return replace(
        frame,
        image=crop,
        ocr_regions=None,
        layout_id=layout,
        layout_kind=layout,
        navigation_allowed=continue_point is not None,
        continue_point=continue_point,
        silent_event_id=silent_event_id,
        recognized_result=OCRResult(
            speaker.text if speaker else "Narrator",
            candidate.text,
            min(confidence, speaker.confidence) if speaker else confidence,
            "caption-ppocr",
            1,
            processed_image=candidate.box.crop(image) if speaker else crop,
            speaker_image=speaker.box.crop(image) if speaker else None,
            speaker_confidence=speaker.confidence if speaker else None,
            dialogue_confidence=confidence,
        ),
        provenance=provenance,
    )
