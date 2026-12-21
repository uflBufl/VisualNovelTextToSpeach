"""Recognize letters, map notes and conversations from scene evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.reading.anecdote_documents import visible_document

if TYPE_CHECKING:
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.ocr.screen_text import ScreenTextDetection
    from vntts.reading.documents import ReadingDocument
    from vntts.reading.map_text import MapReader


@dataclass(frozen=True, slots=True)
class SceneDocuments:
    """Use the same document candidates for the OCR area and the resulting lines."""

    letters: tuple[ReadingDocument, ...]
    map_reader: MapReader | None

    @property
    def covers_dialogue(self) -> bool:
        # The bottom of an opened sheet can overlap the ordinary dialogue strip.
        return bool(self.letters) or self.map_reader is not None

    def select(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum: float,
        *,
        current: ReadingDocument | None,
    ) -> CapturedDialogFrame | None:
        """A fragment can confirm the current document after a scroll."""
        if detection.anecdote:
            return None
        if self.letters:
            document = visible_document(
                self.letters, detection.lines, minimum, current=current
            )
            if document is not None:
                return frame.as_pending("anecdote", document=document)
        if self.map_reader is None:
            return None
        return self.map_reader.select(frame, detection, minimum, current)
