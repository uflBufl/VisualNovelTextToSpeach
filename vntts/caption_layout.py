"""Select and crop scene text for reading, replay capture and offline checks."""

from collections.abc import Callable
from dataclasses import replace

from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.reverse1999.anecdote_caption import select_anecdote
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
_NO_MATCH = {"expected-no-match", "no-expected-candidates"}


def select_caption(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    story_matcher: StoryMatcher | None = None,
    silent_event_id: str | None = None,
) -> CapturedDialogFrame:
    """Select among already permitted blocks; never concatenate ambiguous groups."""
    if frame.canonical_image is None or detection.dialogue_text_present:
        return frame
    if detection.anecdote:
        entry = select_anecdote(
            detection,
            minimum_confidence,
            has_story_source=story_matcher is not None,
            silent_event_id=silent_event_id,
        )
        if entry is None:
            return frame.as_pending("anecdote")
        if story_matcher is not None:
            speaker = entry.speaker.text if entry.speaker else ""
            match = story_matcher(speaker, entry.body.text)
            if match.method in _NO_MATCH or not match.complete:
                return frame.as_pending("anecdote")
        return _crop_block(
            frame,
            entry.body,
            minimum_confidence,
            layout="anecdote",
            speaker=entry.speaker,
            continue_point=entry.continue_point,
            silent_event_id=silent_event_id,
        )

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
    if story_matcher is not None:
        matches = [
            (block, match)
            for block in candidates
            if (match := story_matcher("", block.text)).method not in _NO_MATCH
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
    return _crop_block(
        frame,
        candidate,
        minimum_confidence,
        layout="caption",
        silent_event_id=silent_event_id,
    )


def _crop_block(
    frame: CapturedDialogFrame,
    candidate: TextBlock,
    minimum: float,
    *,
    layout: str,
    speaker: TextLine | None = None,
    continue_point: tuple[float, float] | None = None,
    silent_event_id: str | None = None,
) -> CapturedDialogFrame:
    confidence = min(line.confidence for line in candidate.lines)
    if confidence < minimum:
        return frame.as_pending("anecdote" if layout == "anecdote" else None)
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
