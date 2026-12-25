"""Own the FIFO from speech admission to the end of playback."""

from __future__ import annotations

import logging
from collections import OrderedDict
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from threading import TIMEOUT_MAX
from time import monotonic
from typing import TYPE_CHECKING

from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.reading.limits import positive_count
from vntts.reading.speech_queue.corrections import SpeechCorrections
from vntts.reading.speech_queue.workers import SpeechWorkers

if TYPE_CHECKING:
    from collections.abc import Iterable
    from concurrent.futures import Future

    from vntts.reading.controls import ReplayState
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


class LiveSpeechQueue:
    """Share the reader lock for state changes, never for executor submission.

    Accepted dialogue remains available for OCR identity and cursor leases after
    playback. Only unfinished lines participate in scheduling, in admission order.
    """

    def __init__(self, reader: LiveDialogReader, *, max_jobs: int) -> None:
        self._reader = reader
        self.workers = SpeechWorkers(reader)
        self.corrections = SpeechCorrections(reader)
        self.max_jobs = max_jobs
        self.epoch = 0
        self._admitting: set[str] = set()
        self.accepted: dict[str, SpeechChunk] = {}
        self.cancelled: set[str] = set()
        self.completed: set[str] = set()
        self.sealed: set[int] = set()
        self._pending: OrderedDict[str, SpeechChunk] = OrderedDict()
        self._submitting: SpeechChunk | None = None
        self._interruptions = 0
        self.futures: dict[Future, SpeechChunk] = {}
        self.prepared: dict[str, object] = {}
        self.playback_future: Future | None = None

    @property
    def max_jobs(self) -> int:
        return self._max_jobs

    @max_jobs.setter
    def max_jobs(self, value: int) -> None:
        self._max_jobs = positive_count(value, "max_speech_jobs")

    def restart_locked(self) -> None:
        self.cancelled.clear()
        self.completed.clear()
        self.sealed.clear()
        self.workers.prepared_ids.clear()
        self.corrections.restart_locked()

    def owns_locked(self, chunk: SpeechChunk) -> bool:
        return (
            chunk.run_id in (None, self._reader.run_id)
            and chunk.playback_id not in self.completed
            and chunk.playback_id not in self.cancelled
            and (
                self.accepted.get(chunk.playback_id) is chunk
                or chunk.generation == self._reader.active_generation
            )
        )

    def dialogue_locked(self, generation: int) -> Iterable[SpeechChunk]:
        return (
            chunk
            for chunk in self.accepted.values()
            if chunk.generation == generation
            and chunk.run_id == self._reader.run_id
            and not chunk.explicit_replay
            and not chunk.screen_page
            and chunk.playback_id not in self.cancelled
        )

    def busy_locked(self) -> bool:
        return bool(
            self._pending
            or self.futures
            or self._reader.current_chunk
            or self._interruptions
        )

    def queued_locked(self) -> bool:
        return bool(self._pending) or any(not f.done() for f in self.futures)

    def depth_locked(self) -> int:
        # A cancelled job can still occupy an executor until its callback runs.
        return len(self._pending) + sum(
            chunk.playback_id not in self._pending for chunk in self.futures.values()
        )

    def waiting_locked(self) -> Iterable[SpeechChunk]:
        started = {chunk.playback_id for chunk in self.futures.values()}
        if self._submitting is not None:
            started.add(self._submitting.playback_id)
        return (
            chunk
            for key, chunk in self._pending.items()
            if key not in self.prepared and key not in started
        )

    def gate_details_locked(self) -> dict[str, object]:
        return {
            "current_chunk_present": self._reader.current_chunk is not None,
            "speech_future_count": len(self.futures) + len(self.prepared),
            "deferred_chunk_present": any(self.waiting_locked()),
        }

    def diagnostic_context_locked(self) -> dict[str, object]:
        reader = self._reader
        chunk = (
            reader.current_chunk
            or next(iter(self._pending.values()), None)
            or next(iter(self.futures.values()), self._submitting)
        )
        context = {} if chunk is None else reader.pipeline.chunk_context(chunk)
        context.pop("generation", None)
        return dict(
            context,
            suppressed_generation=reader.suppressed_generation,
            **self.gate_details_locked(),
        )

    def _may_admit_locked(self, chunk: SpeechChunk) -> bool:
        reader = self._reader
        return (
            chunk.run_id in (None, reader.run_id)
            and chunk.generation >= reader.active_generation
            and reader.suppressed_generation != chunk.generation
            and chunk.playback_id not in self.cancelled
            and chunk.playback_id not in self.completed
            and not reader.emergency_stopped
            and not reader.is_shutting_down
        )

    def admit(
        self, chunk: SpeechChunk, *, replay_state: ReplayState | None = None
    ) -> SpeechChunk | None:
        reader = self._reader
        key = chunk.playback_id
        with reader.state_lock:
            if key in self.accepted:
                return self.accepted[key]
            if key in self._admitting or not self._may_admit_locked(chunk):
                return None
            epoch = self.epoch
            self._admitting.add(key)
            chunk = replace(
                chunk,
                run_id=reader.run_id,
                capture_id=chunk.capture_id
                or reader.pipeline.snapshot().last_route_capture_id,
            )
        # The controller may need the story lock, which precedes the reader lock.
        try:
            accepted = chunk if chunk.screen_page else reader.accept_chunk(chunk)
        except BaseException:
            with reader.state_lock:
                self._admitting.discard(key)
            raise
        with reader.state_lock:
            self._admitting.discard(key)
            if accepted is None:
                return None
            valid = (
                epoch == self.epoch
                and accepted.run_id == reader.run_id
                and self._may_admit_locked(accepted)
            )
            if valid and replay_state is not None:
                valid = reader.controls.admit_replay_locked(replay_state)
            if valid:
                if not accepted.screen_page:
                    reader.advance.confirmed_origin_generation = None
                if (
                    accepted.generation not in self.sealed
                    or accepted.explicit_replay
                    or accepted.screen_page
                ):
                    self._insert_locked(
                        accepted,
                        first=replay_state is not None
                        and replay_state.interrupted is not None,
                    )
                    return accepted
                self.completed.add(key)
                report = reader.pipeline.event_locked(
                    "late-chunk-suppressed",
                    accepted.generation,
                    chunk_id=accepted.chunk_id,
                    chunk_ordinal=accepted.ordinal,
                    chunk_characters=len(accepted.text),
                )
        if not accepted.screen_page:
            reader.reject_chunk(accepted)
        if not valid:
            return None
        report()
        return accepted

    def _insert_locked(self, chunk: SpeechChunk, *, first: bool = False) -> None:
        # Admission and FIFO insertion are one commit. A later line must never
        # take the last preparation slot ahead of this one.
        key = chunk.playback_id
        self.accepted[key] = self._pending[key] = chunk
        if first:
            self._pending.move_to_end(key, last=False)
        self._reader.pipeline.sentence_ready_locked(chunk)

    def admit_page_locked(self, chunks: Iterable[SpeechChunk]) -> None:
        for chunk in chunks:
            self._insert_locked(chunk)

    def tracked_generation_locked(self, tracker: IncrementalDialogTracker) -> int:
        return tracker.generation + self._reader._explicit_generation_offset

    def schedule_tracked(
        self, tracker: IncrementalDialogTracker, chunks: Iterable[SpeechChunk]
    ) -> None:
        """Bind tracker output to the reader generation, even for an empty batch."""
        reader = self._reader
        with ExitStack() as reports, reader.state_lock:
            if reader.stop_event.is_set() or reader.is_shutting_down:
                return
            offset = reader._explicit_generation_offset
            generation = self.tracked_generation_locked(tracker)
            session = reader.reading_session
            if session is not None:
                scheduled = session.bind_chunks(tracker, chunks, offset)
            else:
                scheduled = (
                    replace(chunk, generation=chunk.generation + offset)
                    for chunk in chunks
                )
            reader._set_generation_locked(generation, reports)
        self.schedule(scheduled)
        reader.advance.update_ready(tracker, generation)

    def schedule(self, chunks: Iterable[SpeechChunk]) -> None:
        try:
            for chunk in chunks:
                self.admit(chunk)
        finally:
            self.dispatch()

    def _withdraw_locked(self, chunk: SpeechChunk) -> bool:
        if self.accepted.get(chunk.playback_id) is not chunk:
            return False
        del self.accepted[chunk.playback_id]
        self.corrections.discard_locked(chunk)
        return True

    def cancel_locked(self, chunk: SpeechChunk, cleanup: ExitStack) -> None:
        key = chunk.playback_id
        self.cancelled.add(key)
        self._pending.pop(key, None)
        self.prepared.pop(key, None)
        self._reader.pipeline.discard_locked(chunk)
        if self._withdraw_locked(chunk):
            self._release_on_exit(cleanup, chunk)
        for future, pending in self.futures.items():
            if pending is chunk:
                self._cancel_on_exit(cleanup, future)
        self._reader.pause_condition.notify_all()

    @staticmethod
    def _cancel_on_exit(cleanup: ExitStack, future: Future) -> None:
        cleanup.enter_context(
            cleanup_on_exit(future.cancel, description="Queued speech cancellation")
        )

    def _release_on_exit(self, cleanup: ExitStack, chunk: SpeechChunk) -> None:
        if chunk.screen_page:
            return
        cleanup.enter_context(
            cleanup_on_exit(
                partial(self._reader.reject_chunk, chunk),
                description="Cancelled speech admission release",
            )
        )

    def interrupt_locked(self, cleanup: ExitStack) -> None:
        # The device stop applies to the whole output. Keep new work queued
        # until every overlapping stop has returned, including reentrant stops.
        self._interruptions += 1
        cleanup.enter_context(
            cleanup_on_exit(self._interrupt, description="Speech interruption")
        )

    def _interrupt(self) -> None:
        try:
            self._reader.interrupt_speech()
        except Exception as error:
            self._reader.report_error(error)
        finally:
            with self._reader.state_lock:
                self._interruptions -= 1
            self.dispatch()

    def seal(self, generation: int) -> bool:
        """Drop OCR suffixes after a full line, preserving explicit repeats."""
        reader = self._reader
        with ExitStack() as cleanup, reader.pause_condition:
            if generation != reader.active_generation and not any(
                chunk.generation == generation for chunk in self.accepted.values()
            ):
                return False
            self.sealed.add(generation)
            for chunk in tuple(self._pending.values()):
                if (
                    chunk.generation == generation
                    and chunk is not reader.current_chunk
                    and not chunk.explicit_replay
                    and not chunk.screen_page
                ):
                    self.cancel_locked(chunk, cleanup)
                    self.completed.add(chunk.playback_id)
        self.dispatch()
        return True

    def clear_locked(self, cleanup: ExitStack) -> bool:
        """Revoke immediately, then release the device and leases outside the lock."""
        reader = self._reader
        self.epoch += 1
        self.cancelled.update(self.accepted)
        for chunk in self.accepted.values():
            self._release_on_exit(cleanup, chunk)
        self.accepted.clear()
        self.corrections.discard_locked()
        had_pending = bool(self._pending)
        self._pending.clear()
        self.prepared.clear()
        reader.pipeline.clear_locked()
        if reader.current_chunk is not None:
            self.cancelled.add(reader.current_chunk.playback_id)
        reader.pause_condition.notify_all()
        # A running preparation needs interruption even before the first sound.
        active = (
            reader.current_chunk is not None
            or bool(self.futures)
            or self._submitting is not None
            or reader.notices.occupies_output
        )
        if active:
            self.interrupt_locked(cleanup)
        for future in reversed(self.futures):
            self._cancel_on_exit(cleanup, future)
        return active or had_pending

    def has_pending_raw_locked(
        self, generation: int, character: str, text: str
    ) -> bool:
        return any(
            chunk.generation == generation
            and chunk.line_id is None
            and not chunk.explicit_replay
            and not chunk.screen_page
            and chunk.character == character
            and chunk.text == text
            for chunk in self._pending.values()
        )

    def _next_locked(self) -> tuple[SpeechChunk, object | None] | None:
        reader = self._reader
        if (
            not self._pending
            or self._interruptions
            or reader.paused
            or reader.emergency_stopped
            or reader.is_shutting_down
        ):
            return None
        first = next(iter(self._pending.values()))
        if (
            self.playback_future is None
            and not reader.notices.occupies_output
            and first.playback_id in self.prepared
        ):
            self._submitting = first
            return first, self.prepared.pop(first.playback_id)

        active = len(self.futures) + int(reader.notices.occupies_output)
        if active >= self.max_jobs:
            return None
        chunk = next(iter(self.waiting_locked()), None)
        if chunk is None:
            return None
        # A replay can move ahead of an already buffered successor. If the
        # limit fell meanwhile, that successor cannot free a slot by playing.
        if active + len(self.prepared) >= self.max_jobs and chunk is not first:
            return None
        self._submitting = chunk
        return chunk, None

    def dispatch(self) -> None:
        """Reserve one submission at a time, including inline done callbacks."""
        reader = self._reader
        with reader.state_lock:
            if self._submitting is not None:
                return
            task = self._next_locked()
            if task is None:
                reader.pause_condition.notify_all()
                return
        while task is not None:
            try:
                self._submit(*task)
            except BaseException:
                with reader.state_lock:
                    self._submitting = None
                    reader.pause_condition.notify_all()
                raise
            with reader.state_lock:
                self._submitting = None
                task = self._next_locked()
                if task is None:
                    reader.pause_condition.notify_all()

    def _complete_locked(self, chunk: SpeechChunk) -> None:
        if chunk.run_id not in (None, self._reader.run_id):
            return
        self.completed.add(chunk.playback_id)
        self._pending.pop(chunk.playback_id, None)
        self._reader.pipeline.discard_locked(chunk)

    def _submit(self, chunk: SpeechChunk, prepared: object | None) -> None:
        reader = self._reader
        future: Future
        try:
            if prepared is None:
                future = reader.speech_executor.submit(self.workers.prepare, chunk)
            else:
                future = reader.playback_executor.submit(
                    self.workers.play, chunk, prepared
                )
        except Exception as error:
            with reader.state_lock:
                release = self._withdraw_locked(chunk)
                self._complete_locked(chunk)
            self._report_result(chunk, release, error)
            return
        with reader.state_lock:
            self.futures[future] = chunk
            if prepared is not None:
                self.playback_future = future
            stale = self._pending.get(chunk.playback_id) is not chunk
            if stale:
                reader.pipeline.queue_changed_locked()
        future.add_done_callback(
            self._preparation_finished if prepared is None else self._playback_finished
        )
        if stale:
            future.cancel()

    def _report_result(
        self, chunk: SpeechChunk, release: bool, error: BaseException | None
    ) -> None:
        if release and not chunk.screen_page:
            attempt_cleanup(
                partial(self._reader.reject_chunk, chunk),
                description="Rejected speech admission release",
                primary_error=error,
            )
        if isinstance(error, Exception):
            self._reader._report_worker_error(error)
        elif error is not None:
            # Raising from a Future callback would terminate the executor thread.
            logging.getLogger(__name__).error("Speech worker stopped", exc_info=error)

    def _preparation_finished(self, future: Future[object | None]) -> None:
        reader = self._reader
        error = prepared = None
        if not future.cancelled():
            error = future.exception()
            if error is None:
                prepared = future.result()
        release = False
        with reader.state_lock:
            chunk = self.futures.pop(future)
            if (
                prepared is not None
                and self._pending.get(chunk.playback_id) is chunk
                and reader.is_playback_current(chunk)
            ):
                self.prepared[chunk.playback_id] = prepared
                reader.pipeline.synthesized_locked()
            else:
                self._complete_locked(chunk)
                release = self._withdraw_locked(chunk)
        try:
            self._report_result(chunk, release, error)
        finally:
            self.dispatch()

    def _playback_finished(self, future: Future[None]) -> None:
        reader = self._reader
        cancelled = future.cancelled()
        error = None if cancelled else future.exception()
        with reader.state_lock:
            chunk = self.futures.pop(future)
            if self.playback_future is future:
                self.playback_future = None
            self._complete_locked(chunk)
            release = (cancelled or error is not None) and self._withdraw_locked(chunk)
        try:
            # A playback-end notification must see only the remaining queue.
            reader.finish_playback(chunk)
            self._report_result(chunk, release, error)
        finally:
            self.dispatch()
        reader.advance.maybe_schedule()

    def _idle_locked(self) -> bool:
        reader = self._reader
        return not (
            self.futures
            or self._interruptions
            or self._submitting is not None
            or reader.notices.occupies_output
            or self.prepared
            or (self._pending and not reader.paused)
        )

    def wait_until_idle(self, deadline: float | None) -> None:
        condition = self._reader.pause_condition
        with condition:
            timeout = (
                None if deadline is None else min(deadline - monotonic(), TIMEOUT_MAX)
            )
            if not condition.wait_for(self._idle_locked, timeout=timeout):
                raise TimeoutError
