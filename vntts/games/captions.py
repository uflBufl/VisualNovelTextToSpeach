"""Apply game evidence to captions from live, replay and offline captures."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vntts.caption_layout import select_ordinary_caption
from vntts.games.reverse1999.anecdote_caption import select_anecdote
from vntts.games.reverse1999.map_chapters import allows_caption
from vntts.reading.dialogue import StoryObservationMatch

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.caption_layout import PrepareMatcher
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.dialogue_search import DialogueStore
    from vntts.ocr.screen_text import ScreenTextDetection
    from vntts.reading.dialogue import ChapterDialogue


def caption_match(
    store: DialogueStore,
    matched: StoryObservationMatch,
    equivalents: tuple[ChapterDialogue, ...],
) -> StoryObservationMatch:
    """Equivalent speech can confirm text without choosing a story position."""
    if not allows_caption(store, matched.line, equivalents):
        return StoryObservationMatch(None, "expected-no-match")
    if equivalents:
        return StoryObservationMatch(None, "expected-equivalent-speech", complete=True)
    return matched


def select_caption(
    frame: CapturedDialogFrame,
    detection: ScreenTextDetection,
    minimum_confidence: float,
    *,
    prepare_matcher: PrepareMatcher | None = None,
    silent_reply: Callable[[ScreenTextDetection], str | None] | None = None,
) -> CapturedDialogFrame:
    """Use evidence visible in the capture even when there is no window title."""
    if frame.canonical_image is None or detection.dialogue_text_present:
        return frame
    if detection.anecdote:
        return select_anecdote(
            frame,
            detection,
            minimum_confidence,
            prepare_matcher=prepare_matcher,
            silent_reply=silent_reply,
        )
    return select_ordinary_caption(
        frame, detection, minimum_confidence, prepare_matcher=prepare_matcher
    )
