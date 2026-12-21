"""Interpret a recognized sheet without opening game data or sending input."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vntts.caption_layout import crop_caption
from vntts.ocr.screen_text import TextBlock

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.caption_layout import PrepareMatcher
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.ocr.screen_text import ScreenTextDetection


def select_anecdote(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    prepare_matcher: PrepareMatcher | None,
    silent_reply: Callable[[ScreenTextDetection], str | None] | None,
) -> CapturedDialogFrame:
    """Keep the current entry pending until the entire reply can be read."""
    # A choice result or pause needs its scripted predecessor. A story match
    # cannot authorize it, even if the same text also occurs in the catalog.
    event_id = silent_reply(detection) if silent_reply is not None else None
    if detection.anecdote in ("confirmation", "ellipsis") and event_id is None:
        return frame.as_pending("anecdote")
    speaker = None
    body = detection.lines
    if detection.anecdote == "dialogue" and body:
        speaker, body = body[0], body[1:]
    if not body or (speaker and speaker.confidence < minimum_confidence):
        return frame.as_pending("anecdote")
    block = TextBlock(body)
    match = (
        prepare_matcher() if event_id is None and prepare_matcher is not None else None
    )
    if match is None and detection.anecdote_covered:
        return frame.as_pending("anecdote")
    if (
        match is not None
        and not match(speaker.text if speaker else "", block.text).complete
    ):
        return frame.as_pending("anecdote")
    point = None
    if not detection.anecdote_covered:
        # The last body row stays inside the entry when earlier rows scroll
        # away or a speaker label extends past a short reply.
        row = body[-1].box
        point = (row.left + row.width / 2, row.top + row.height / 2)
    return crop_caption(
        frame,
        block,
        minimum_confidence,
        layout="anecdote",
        speaker=speaker,
        continue_point=point,
        silent_event_id=event_id,
    )
