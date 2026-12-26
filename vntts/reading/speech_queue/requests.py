"""Translate manual reads and tracked OCR into the shared speech queue."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vntts.reading.observation import observation_for
from vntts.reading.page_progress import visible_page_text
from vntts.reading.pipeline.ocr import frame_capture_evidence
from vntts.reading.tracking import SpeechChunk

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from vntts.reading.documents import ReadingDocument
    from vntts.reading.frames import Frame
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import IncrementalDialogTracker


@dataclass(frozen=True, slots=True)
class SpeechBatch:
    """Bind all rows before listeners or story admission can reenter reading."""

    generation: int
    run_id: str
    epoch: int
    capture_id: str | None
    tracked: bool
    current: Callable[[], bool] | None = None

    @classmethod
    def capture_locked(
        cls,
        reader: LiveDialogReader,
        *,
        tracked: bool = False,
        current: Callable[[], bool] | None = None,
    ) -> SpeechBatch:
        return cls(
            reader.active_generation,
            reader.run_id,
            reader.speech.epoch,
            reader.pipeline.snapshot().last_route_capture_id,
            tracked,
            current,
        )

    def is_current_locked(self, reader: LiveDialogReader) -> bool:
        # Capture Stop ends OCR input but still permits a manual read.
        return (
            self.run_id == reader.run_id
            and self.epoch == reader.speech.epoch
            and not (self.tracked and reader.stop_event.is_set())
            and not reader.emergency_stopped
            and not reader.is_shutting_down
            and (self.current is None or self.current())
        )


class SpeechRequests:
    """Explicit requests advance the queue without moving the OCR tracker."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._offset = 0

    def restart_locked(self) -> None:
        self._offset = 0

    def tracked_generation_locked(self, tracker: IncrementalDialogTracker) -> int:
        return tracker.generation + self._offset

    def schedule_tracked(
        self, tracker: IncrementalDialogTracker, chunks: Iterable[SpeechChunk]
    ) -> None:
        """Bind tracker output even when only readiness changed."""
        reader = self._reader
        with ExitStack() as reports, reader.state_lock:
            if reader.stop_event.is_set() or reader.is_shutting_down:
                return
            generation = self.tracked_generation_locked(tracker)
            offset = self._offset
            session = reader.reading_session
            anecdote = None
            if session is not None:
                session.bind_generation(tracker, generation)
                anecdote = session.reading_anecdote
            reader._set_generation_locked(generation, reports)
            batch = SpeechBatch.capture_locked(reader, tracked=True)
        scheduled = (
            replace(
                chunk,
                generation=chunk.generation + offset,
                anecdote=chunk.anecdote if anecdote is None else anecdote,
            )
            for chunk in chunks
        )
        reader.speech.schedule(scheduled, batch=batch)
        reader.advance.update_ready(tracker, batch=batch)

    def replace_queue(self, reason: str, *, current: Callable[[], bool]) -> int | None:
        """Pin the replacement before cleanup can start another selection."""
        reader = self._reader
        with ExitStack() as cleanup, reader.pause_condition:
            if not current():
                return None
            reader._clear_queue_locked(cleanup, reason=reason)
            return reader.speech.epoch

    def _begin_locked(self, block_reason: str | None, reports: ExitStack) -> int:
        reader = self._reader
        generation = reader.active_generation + 1
        self._offset += 1
        reader._set_generation_locked(generation, reports)
        reader.advance.explicit_line_locked(generation, block_reason)
        return generation

    def _begin(
        self, block_reason: str | None, current: Callable[[], bool] | None
    ) -> SpeechBatch | None:
        reader = self._reader
        with ExitStack() as reports, reader.state_lock:
            if (
                reader.is_shutting_down
                or reader.emergency_stopped
                or (current is not None and not current())
            ):
                return None
            self._begin_locked(block_reason, reports)
            return SpeechBatch.capture_locked(reader, current=current)

    def enqueue_line(
        self,
        character: str,
        text: str,
        *,
        line_id: str | None = None,
        auto_advance_block_reason: str | None = None,
        one_shot: bool = False,
        anecdote: bool = False,
        current: Callable[[], bool] | None = None,
    ) -> bool:
        batch = self._begin(auto_advance_block_reason, current)
        if batch is None:
            return False
        chunk = SpeechChunk(
            batch.generation,
            character,
            text,
            line_id=line_id,
            one_shot=one_shot,
            anecdote=anecdote,
        )
        return self._reader.speech.schedule((chunk,), batch=batch)

    def enqueue_document(
        self, document: ReadingDocument, *, current: Callable[[], bool] | None = None
    ) -> bool:
        """Keep a one-time map read in order and reuse each paragraph's audio."""
        if not document.rows:
            return False
        batch = self._begin("map", current)
        if batch is None:
            return False
        chunks = (
            SpeechChunk(
                batch.generation,
                row.speaker,
                row.text,
                ordinal=ordinal,
                line_id=row.line_id,
                one_shot=True,
            )
            for ordinal, row in enumerate(document.rows, start=1)
        )
        return self._reader.speech.schedule(chunks, batch=batch)

    def enqueue_page(
        self, frame: Frame, *, current: Callable[[], bool] | None = None
    ) -> bool:
        """Read one snapshot without advancing the live document position."""
        reader = self._reader
        texts = visible_page_text(observation_for(frame).page_lines)
        capture_id, _ = frame_capture_evidence(frame)
        with ExitStack() as reports, reader.state_lock:
            if (
                not texts
                or reader.emergency_stopped
                or reader.is_shutting_down
                or reader.is_running
                or (current is not None and not current())
            ):
                return False
            self.admit_page_locked(texts, reports, one_shot=True, capture_id=capture_id)
        reader.speech.dispatch()
        return True

    def admit_page_locked(
        self,
        texts: tuple[str, ...],
        reports: ExitStack,
        *,
        capture_id: str | None,
        one_shot: bool = False,
    ) -> None:
        # Page progress and admission commit together, without story callbacks.
        reader = self._reader
        reader.advance.stop_locked()
        generation = self._begin_locked("screen-page" if one_shot else None, reports)
        reader.speech.insert_page_locked(
            SpeechChunk(
                generation,
                "Narrator",
                text,
                ordinal=ordinal,
                run_id=reader.run_id,
                capture_id=capture_id,
                one_shot=one_shot,
                screen_page=True,
            )
            for ordinal, text in enumerate(texts, start=1)
        )
