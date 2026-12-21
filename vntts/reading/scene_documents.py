"""Recognize open letters, map notes and conversations before ordinary captions."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from vntts.reading.anecdote_documents import visible_document
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.documents import ReadingDocument
from vntts.reading.live import LiveDialogReader
from vntts.reading.speech import raise_playback_failure

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.controller import AppController
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.ocr.screen_text import ScreenTextDetection
    from vntts.reading.map_text import MapReader


@dataclass(frozen=True)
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
        current: ReadingDocument | None,
    ) -> CapturedDialogFrame | None:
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


def _read_document(
    app: AppController, document: ReadingDocument, current: Callable[[], bool]
) -> None:
    if document.rows:
        for row in document.rows:
            if not current():
                break
            backend = app.speech_backend
            if isinstance(backend, GeneratedAudioFallbackBackend):
                route = backend.prepare_route(
                    row.speaker, row.text, line_id=row.line_id
                )
                outcome = backend.play_route(route, playback_guard=current)
                raise_playback_failure(outcome)
                if not outcome.successful:
                    break
            elif not app._speak_with_live_backend(row.speaker, row.text, current):
                break
        return
    for paragraph in document.text.splitlines():
        if not current():
            return
        if paragraph.strip() and not app._speak_with_live_backend(
            "Narrator", paragraph.strip(), current
        ):
            return


def hold_document(
    app: AppController, frame: CapturedDialogFrame, *, cancelled: Callable[[], bool]
) -> CapturedDialogFrame | None:
    reader = app.live_reader
    if not isinstance(reader, LiveDialogReader):
        return None
    previous = reader.open_document
    if frame.document is not None:
        if previous is not None and frame.document != previous:
            reader.dismiss_document(cancelled=cancelled)
        reader.show_document(
            frame.document,
            partial(_read_document, app, frame.document),
            cancelled=cancelled,
        )
        return frame
    if previous is None:
        return None
    if (
        not frame.anecdote_active
        and frame.layout_id != "map"
        and reader.hold_document(cancelled=cancelled)
    ):
        return frame.as_pending("anecdote" if previous.kind == "letter" else "map")
    reader.dismiss_document(cancelled=cancelled)
    return None
