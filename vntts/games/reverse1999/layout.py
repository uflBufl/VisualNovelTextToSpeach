"""Reverse: 1999 window and reading-area rules, independent of game data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vntts.games import ReadingLayout
from vntts.games.reverse1999 import GAME_NAME
from vntts.ocr.regions import DialogRegion

if TYPE_CHECKING:
    from vntts.capture.targets import WindowCaptureTarget

# The full anecdote column extends to 92.5% of the 16:9 canvas.
_ANECDOTE_REGION = DialogRegion(0.04, 0.10, 0.92, 0.85)


def matches_window(mode: str, title: str | None) -> bool:
    return mode == "window" and (title or "").strip().casefold() == GAME_NAME.casefold()


class Reverse1999Layout(ReadingLayout):
    def __init__(self, *, detect_anecdotes: bool, read_map_content: bool) -> None:
        # A full-page entry can also produce a confident but cropped lower line.
        super().__init__(
            prefer_scene_text=detect_anecdotes or read_map_content,
            anecdote_region=_ANECDOTE_REGION if detect_anecdotes else None,
        )

    def repair_legacy_scene(
        self, scene: DialogRegion, dialogue: DialogRegion
    ) -> DialogRegion:
        # Older calibrations could move the dialogue box out of its saved scene.
        repaired = scene.enclosing(dialogue)
        return (
            repaired.enclosing(self.anecdote_region)
            if self.anecdote_region
            else repaired
        )


def anecdote_click_window_matches(target: WindowCaptureTarget) -> bool:
    window = target.selected_window or target.last_window
    return window is not None and matches_window("window", window.title)
