"""Decide when a game layout replaces the configured dialogue key."""

from collections.abc import Callable

from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.reverse1999.advance import advance_page
from vntts.reading.advance.request import AutoAdvanceAttempt


def advance_for_layout(
    latest: object,
    target: object,
    *,
    confirmed_document: CapturedDialogFrame | None,
    detect_anecdotes: bool,
    dispatch_id: str,
    report: Callable[[dict[str, object]], None],
    refusal: Callable[[], str | None],
) -> AutoAdvanceAttempt | None:
    """Only None permits the story key. A declined click is a final result."""
    if confirmed_document is not None:
        # Document playback confirms a fresh capture before publishing it as latest.
        frame = confirmed_document
    elif not isinstance(latest, CapturedDialogFrame):
        return None
    elif latest.layout_id == "map":
        return AutoAdvanceAttempt(False, "layout-navigation-disabled")
    elif not latest.uses_click:
        return None
    elif not detect_anecdotes:
        return AutoAdvanceAttempt(False, "layout-navigation-disabled")
    else:
        frame = latest

    return advance_page(
        frame, target, dispatch_id=dispatch_id, report=report, refusal=refusal
    )
