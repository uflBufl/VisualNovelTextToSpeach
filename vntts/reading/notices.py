"""Own on-screen notices and document speech on the live reader's audio queue."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

from vntts.audio.control import (
    PcmAdmission,
    PcmAdmissionRejected,
    pcm_admission_context,
    playback_pause_context,
    stream_guard_context,
)
from vntts.ocr.timeout import check_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from vntts.reading.documents import ReadingDocument
    from vntts.reading.live import LiveDialogReader

    type Announce = Callable[[Callable[[], bool]], object]


class _Scope(NamedTuple):
    run_id: str
    queue_epoch: int
    generation: int


@dataclass(slots=True, eq=False)
class _Notice:
    """Each showing has its own identity, even when the text repeats."""

    scope: _Scope
    message: str
    document: ReadingDocument | None = None
    interrupted: bool = False
    missing_frame: bool = False
    playback_attempted: bool = False


class ReadingNotices:
    """Share the reader lock and playback executor without consuming a story line."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._visible: _Notice | None = None
        # A retired notice still occupies its audio slot until the job finishes.
        self.future: Future[None] | None = None

    def _scope_locked(self) -> _Scope | None:
        reader = self._reader
        if (
            reader.active_generation == reader.suppressed_generation
            or reader.stop_event.is_set()
            or reader.emergency_stopped
            or reader.is_shutting_down
        ):
            return None
        return _Scope(reader.run_id, reader.queue_epoch, reader.active_generation)

    def _current_locked(self) -> _Notice | None:
        notice = self._visible
        if notice is not None and notice.scope == self._scope_locked():
            return notice
        return None

    @property
    def has_notice(self) -> bool:
        with self._reader.state_lock:
            return self._current_locked() is not None

    @property
    def open_document(self) -> ReadingDocument | None:
        with self._reader.state_lock:
            notice = self._current_locked()
            return notice.document if notice is not None else None

    def snapshot_locked(self) -> tuple[str, ReadingDocument | None, bool]:
        notice = self._current_locked()
        if notice is None:
            return "", None, False
        speaking = (
            notice.document is not None
            and self.future is not None
            and not notice.interrupted
            and not self._reader.paused
        )
        return notice.message, notice.document, speaking

    def clear_locked(self) -> None:
        self._visible = None

    def interrupt_locked(self, *, pause: bool = False) -> None:
        # Document output follows PlaybackPause. A paused hint must never resume.
        notice = self._visible
        if notice is not None and not (pause and notice.document is not None):
            notice.interrupted = True

    def set_message(
        self,
        generation: int,
        message: str,
        *,
        announce: Announce | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> None:
        reader = self._reader
        with reader.state_lock:
            check_cancelled(cancelled)
            scope = self._scope_locked()
            if scope is None or generation != scope.generation:
                return
            previous = self._visible
            # Dispatch and later timeouts may describe one interaction. Update
            # the text, but speak at most the first hint for this scope.
            if previous is not None and previous.scope == scope:
                if previous.document is None and previous.message != message:
                    self._visible = _Notice(scope, message)
                return
            notice = self._visible = _Notice(scope, message)
            if (
                announce is not None
                and not reader.paused
                and self.future is None
                and not reader.speech_futures
                and not reader.deferred_chunks
            ):
                self._queue_locked(notice, announce)

    def show_document(
        self,
        document: ReadingDocument,
        read: Announce,
        *,
        cancelled: Callable[[], bool],
    ) -> None:
        reader = self._reader
        with reader.state_lock:
            check_cancelled(cancelled)
            scope = self._scope_locked()
            if scope is None:
                return
            previous = self._visible
            if (
                previous is not None
                and previous.scope == scope
                and previous.document == document
            ):
                previous.missing_frame = False
                if previous.playback_attempted or self.future is not None:
                    return
            if (
                reader.paused
                or reader.current_chunk
                or reader.speech_futures
                or reader.deferred_chunks
            ):
                return
            if self.future is not None:
                # Stop the hint and require a fresh frame once the device is free.
                self.interrupt_locked()
                return
            notice = self._visible = _Notice(scope, document.notice, document)
            self._queue_locked(notice, read)

    def hold_document(self, *, cancelled: Callable[[], bool]) -> bool:
        """Tolerate one inconclusive frame without treating it as dismissal."""
        with self._reader.state_lock:
            check_cancelled(cancelled)
            notice = self._current_locked()
            if notice is None or notice.document is None or notice.missing_frame:
                return False
            notice.missing_frame = True
            return True

    def dismiss_document(self, *, cancelled: Callable[[], bool]) -> None:
        with self._reader.state_lock:
            check_cancelled(cancelled)
            notice = self._current_locked()
            if notice is None or notice.document is None:
                return
            # Keep the interaction acknowledged so its hint cannot replay.
            self._visible = _Notice(notice.scope, "")
            playing = self.future is not None
        if playing:
            self._reader._interrupt_speech()

    def _queue_locked(self, notice: _Notice, announce: Announce) -> None:
        try:
            future = self._reader.playback_executor.submit(self._play, notice, announce)
        except RuntimeError:
            logging.getLogger(__name__).warning(
                "Could not queue reading notice", exc_info=True
            )
            return
        self.future = future
        future.add_done_callback(self._finished)

    def _play(self, notice: _Notice, announce: Announce) -> None:
        reader = self._reader
        is_document = notice.document is not None

        def current() -> bool:
            with reader.state_lock:
                return (
                    not notice.interrupted
                    and (not reader.paused or is_document)
                    and self._current_locked() is notice
                )

        if not current() or not reader._is_focused():
            return
        # Checking window focus can block while another thread replaces the notice.
        if not current():
            return
        admission = PcmAdmission(current)
        token = pcm_admission_context.set(admission)
        guard_token = stream_guard_context.set(current)
        pause_token = playback_pause_context.set(
            reader.playback_pause if is_document else None
        )
        try:
            announce(current)
        except PcmAdmissionRejected:
            pass
        except Exception:
            if current():
                logging.getLogger(__name__).warning(
                    "Could not speak reading notice", exc_info=True
                )
        finally:
            playback_pause_context.reset(pause_token)
            stream_guard_context.reset(guard_token)
            pcm_admission_context.reset(token)
            if is_document:
                with reader.state_lock:
                    # Losing focus before the first audio allows a retry when
                    # another capture confirms the document.
                    notice.playback_attempted = bool(admission.admitted or current())

    def _finished(self, future: Future[None]) -> None:
        with self._reader.state_lock:
            if self.future is not future:
                return
            self.future = None
        self._reader._schedule_deferred_if_possible()
