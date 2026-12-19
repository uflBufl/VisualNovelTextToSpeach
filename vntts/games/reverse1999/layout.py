"""Reverse: 1999 window and reading-area rules, independent of game data."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vntts.ocr.regions import DialogRegion

if TYPE_CHECKING:
    from vntts.capture.targets import WindowCaptureTarget
    from vntts.settings import AppSettings

# The full anecdote column extends to 92.5% of the 16:9 canvas.
anecdote_scene_region = DialogRegion(0.04, 0.10, 0.92, 0.85)


def _matches_window(mode: str, title: str | None) -> bool:
    return mode == "window" and (title or "").strip().casefold() == "reverse: 1999"


def anecdote_calibration_enabled(
    mode: str, title: str | None, *, detect_anecdotes: bool
) -> bool:
    return detect_anecdotes and _matches_window(mode, title)


def prefer_scene_text(settings: AppSettings) -> bool:
    # A full-page entry can also produce a confident but cropped lower line.
    return (
        settings.discover_text_layouts
        and (settings.detect_anecdotes or settings.read_map_content)
        and _matches_window(settings.capture_mode, settings.game_window_title)
    )


def repair_legacy_scene(
    settings: AppSettings,
    scene: DialogRegion,
    dialogue: DialogRegion,
    *,
    binding: tuple[str, str | None],
) -> DialogRegion | None:
    # Older calibrations could move the dialogue box out of its saved scene.
    if not settings.discover_text_layouts or not _matches_window(*binding):
        return None
    repaired = scene.enclosing(dialogue)
    return (
        repaired.enclosing(anecdote_scene_region)
        if settings.detect_anecdotes
        else repaired
    )


def anecdote_click_window_matches(target: WindowCaptureTarget) -> bool:
    window = target.selected_window or target.last_window
    return window is not None and _matches_window("window", window.title)
