"""Select reading layouts independently of optional game data providers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from vntts.prepared_audio import PregenerationSetupError

if TYPE_CHECKING:
    from PIL import Image

    from vntts.controller import AppController
    from vntts.games.reverse1999.anecdote_ocr import AnecdoteParagraph
    from vntts.games.reverse1999.anecdote_reading import AnecdoteReading
    from vntts.games.reverse1999.importer import Reverse1999GameImporter
    from vntts.ocr.regions import DialogRegion
    from vntts.settings import AppSettings


@dataclass(frozen=True, slots=True)
class ReadingLayout:
    """Reading and calibration rules for a capture source and its current options."""

    prefer_scene_text: bool = False
    anecdote_region: DialogRegion | None = None

    def repair_legacy_scene(
        self, scene: DialogRegion, dialogue: DialogRegion
    ) -> DialogRegion | None:
        """A clipped scene needs recalibration unless the game can recover it."""
        return None


DEFAULT_READING_LAYOUT = ReadingLayout()


def reading_layout(
    settings: AppSettings, *, binding: tuple[str, str | None] | None = None
) -> ReadingLayout:
    return reading_layout_for_target(
        *(binding or (settings.capture_mode, settings.game_window_title)),
        detect_anecdotes=settings.detect_anecdotes,
        read_map_content=settings.read_map_content,
    )


def reading_layout_for_target(
    mode: str, title: str | None, *, detect_anecdotes: bool, read_map_content: bool
) -> ReadingLayout:
    """Resolve the editor's draft directly, without applying its settings."""
    from vntts.games.reverse1999.layout import Reverse1999Layout, matches_window

    if matches_window(mode, title):
        return Reverse1999Layout(
            detect_anecdotes=detect_anecdotes, read_map_content=read_map_content
        )
    return DEFAULT_READING_LAYOUT


def create_anecdote_reading(app: AppController) -> AnecdoteReading:
    # Scene entries can be identified by pixels, even without a game title.
    from vntts.games.reverse1999.anecdote_reading import AnecdoteReading

    return AnecdoteReading(app)


def find_scene_entry(
    image: Image.Image, allowed_region: DialogRegion | None, *, detect_anecdotes: bool
) -> AnecdoteParagraph | None:
    """Recognize page layouts by pixels, including in full-screen captures."""
    if allowed_region is None or not detect_anecdotes:
        return None
    from vntts.games.reverse1999.anecdote_ocr import anecdote_paragraph

    return anecdote_paragraph(image, allowed_region)


class GameContentImportError(PregenerationSetupError):
    """A supported game importer could not produce usable story content."""


class GameContentImportCancelled(GameContentImportError):
    """The user cancelled the exact importer process."""


def reading_importer(
    game_id: str | None, *, output_root: Path | None = None
) -> Reverse1999GameImporter | None:
    from vntts.games import reverse1999

    if game_id != reverse1999.GAME_ID or not reverse1999.extractor_available():
        return None
    from vntts.games.reverse1999.importer import Reverse1999GameImporter

    return Reverse1999GameImporter(output_root=output_root)
