"""Recognize open letters, map notes and conversations before ordinary captions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from vntts.ocr.result import OCRResult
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
    from vntts.reading.map_text import MapTextIndex


@dataclass(frozen=True)
class SceneDocuments:
    """Use the same document candidates for the OCR area and the resulting lines."""

    letters: tuple[ReadingDocument, ...]
    map_index: MapTextIndex | None

    @property
    def covers_dialogue(self) -> bool:
        # The bottom of an opened sheet can overlap the ordinary dialogue strip.
        return bool(self.letters or self.map_index)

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
        return self._map_frame(frame, detection, minimum, current)

    def _map_frame(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum: float,
        current: ReadingDocument | None,
    ) -> CapturedDialogFrame | None:
        index = self.map_index
        if not index or detection.dialogue_text_present:
            return None
        pending = frame.as_pending("map")
        match = index.match(
            detection.lines, minimum, current_id=current.id if current else None
        )
        if index.controls_visible(detection.lines, minimum, match):
            return pending
        if match is None:
            return pending if index.dialogue_pending(detection.lines, minimum) else None
        first = match.rows[0]
        if match.kind == "note":
            title = first.text if first.sequence == 0 else "Map note"
        else:
            title = first.speaker
        document = ReadingDocument(
            match.id,
            title,
            "\n".join(row.text for row in match.rows),
            match.kind,
            match.rows,
        )
        return replace(
            pending,
            document=document,
            recognized_result=OCRResult(
                first.speaker,
                document.text,
                min(line.confidence for line in match.lines),
                f"map-{match.kind}",
                1,
                source_text_confirmed=True,
            ),
        )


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
    app: AppController, frame: CapturedDialogFrame
) -> CapturedDialogFrame | None:
    reader = app.live_reader
    if not isinstance(reader, LiveDialogReader):
        return None
    previous = reader.open_document
    if frame.document is not None:
        if previous is not None and frame.document != previous:
            reader.dismiss_document()
        reader.show_document(
            frame.document, partial(_read_document, app, frame.document)
        )
        return frame
    if previous is None:
        return None
    if (
        not frame.anecdote_active
        and frame.layout_id != "map"
        and reader.hold_document()
    ):
        return frame.as_pending("anecdote" if previous.kind == "letter" else "map")
    reader.dismiss_document()
    return None
