"""Decide when a game layout replaces the configured dialogue key."""

from collections.abc import Callable

from vntts.capture.targets import WindowCaptureTarget
from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.reverse1999.layout import click_window_matches
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.advance_click import ClickContinueResult, click_continue


def advance_for_layout(
    latest: object,
    target: object,
    *,
    confirmed_document: CapturedDialogFrame | None,
    detect_anecdotes: bool,
    dispatch_id: str,
    report: Callable[[dict[str, object]], None],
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

    if not isinstance(target, WindowCaptureTarget):
        return AutoAdvanceAttempt(False, "layout-navigation-disabled")
    if not click_window_matches(target):
        click = ClickContinueResult(False, "click-game-window-mismatch")
    elif (
        frame.provenance is None
        or frame.canonical_image is None
        or frame.continue_point is None
    ):
        click = ClickContinueResult(False, "click-incomplete-frame")
    else:
        click = click_continue(
            target,
            frame.provenance,
            frame.continue_point,
            content_size=frame.canonical_image.size,
        )
    report(
        {
            "input_method": "map-click"
            if frame.layout_id == "map"
            else "anecdote-click",
            "dispatched": click.dispatched,
            "reason": click.reason,
            "retryable_before_dispatch": click.retryable,
        }
    )
    return AutoAdvanceAttempt(
        click.dispatched,
        click.reason,
        dispatch_id,
        retryable_before_dispatch=click.retryable,
    )
