"""Manage live playback of a document already identified in the scene."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.live import LiveDialogReader
from vntts.reading.speech import raise_playback_failure

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.controller import AppController
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.reading.documents import ReadingDocument


def update_document_playback(
    app: AppController,
    reader: LiveDialogReader | None,
    frame: CapturedDialogFrame,
    *,
    cancelled: Callable[[], bool],
) -> CapturedDialogFrame | None:
    """Keep dialogue on hold while a document owns the live reader."""
    if not isinstance(reader, LiveDialogReader):
        return None
    notices = reader.notices
    previous = notices.open_document
    document = frame.document
    if document is not None:
        if previous is not None and document != previous:
            notices.dismiss_document(cancelled=cancelled)
        notices.show_document(
            document, partial(_read_document, app, document), cancelled=cancelled
        )
        return frame
    if previous is None:
        return None
    # An explicit return to the sheet or map ends playback immediately. Only
    # an inconclusive capture can keep the previous document for another frame.
    if (
        not frame.anecdote_active
        and frame.layout_id != "map"
        and notices.hold_document(cancelled=cancelled)
    ):
        return frame.as_pending("anecdote" if previous.kind == "letter" else "map")
    notices.dismiss_document(cancelled=cancelled)
    return None


def _read_document(
    app: AppController, document: ReadingDocument, current: Callable[[], bool]
) -> None:
    if not document.rows:
        for paragraph in document.text.splitlines():
            if not current():
                return
            text = paragraph.strip()
            if text and not app._speak_with_live_backend("Narrator", text, current):
                return
        return

    for row in document.rows:
        if not current():
            return
        backend = app.speech_backend
        if isinstance(backend, GeneratedAudioFallbackBackend):
            route = backend.prepare_route(row.speaker, row.text, line_id=row.line_id)
            outcome = backend.play_route(route, playback_guard=current)
            raise_playback_failure(outcome)
            if not outcome.successful:
                return
        elif not app._speak_with_live_backend(row.speaker, row.text, current):
            return
