"""Select temporary text blocks from the same captured window as dialogue."""

from collections.abc import Callable
from dataclasses import replace

from vntts.chapter_voice_preload import StoryObservationMatch
from vntts.dialog_capture import CapturedDialogFrame
from vntts.ocr.detection import (
    ScreenTextDetection,
    TextBlock,
    center_in_region,
    group_text_lines,
)
from vntts.ocr.result import OCRResult


def select_caption(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    story_matcher: Callable[[str, str], StoryObservationMatch] | None = None,
    silent_event_id: str | None = None,
) -> CapturedDialogFrame:
    """Select among already permitted blocks; never concatenate ambiguous groups."""
    image = frame.canonical_image
    if image is None or detection.dialogue_text_present:
        return frame
    speaker = None
    candidates: tuple[TextBlock, ...]
    if detection.anecdote:
        frame = replace(frame, layout_id="anecdote", navigation_allowed=False)
        if detection.anecdote_covered and story_matcher is None:
            return replace(frame, layout_kind="pending")
        if (
            detection.anecdote in ("confirmation", "ellipsis")
            and silent_event_id is None
        ):
            return replace(frame, layout_kind="pending")
        body = detection.lines
        if detection.anecdote == "dialogue" and body:
            speaker, body = body[0], body[1:]
        if not body or (speaker and speaker.confidence < minimum_confidence):
            return replace(frame, layout_kind="pending", navigation_allowed=False)
        candidates = (TextBlock(body),)
    else:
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
            (block, story_matcher(speaker.text if speaker else "", block.text))
            for block in candidates
        ]
        matches = [
            (block, match)
            for block, match in matches
            if match.method not in {"expected-no-match", "no-expected-candidates"}
        ]
        if not matches and not detection.anecdote:
            return frame
        if len(matches) != 1 or not matches[0][1].complete:
            return replace(frame, layout_kind="pending", navigation_allowed=False)
        candidates = (matches[0][0],)
    if len(candidates) != 1:
        return replace(frame, layout_kind="pending", navigation_allowed=False)
    candidate = candidates[0]
    confidence = min(line.confidence for line in candidate.lines)
    if confidence < minimum_confidence:
        return replace(frame, layout_kind="pending", navigation_allowed=False)
    continue_point = None
    if detection.anecdote and not detection.anecdote_covered:
        # The last body row stays inside the active entry even when earlier
        # rows scroll or the speaker label extends past a short reply.
        row = candidate.lines[-1].box
        continue_point = (row.left + row.width / 2, row.top + row.height / 2)
    box = TextBlock(detection.lines).box if speaker else candidate.box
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
        layout_id="anecdote" if detection.anecdote else "caption",
        layout_kind="anecdote" if detection.anecdote else "caption",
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
