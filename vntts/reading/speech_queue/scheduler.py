"""Plan bounded synthesis and ordered playback for admitted speech."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from threading import TIMEOUT_MAX
from time import monotonic
from typing import TYPE_CHECKING
from weakref import WeakSet

from vntts.cleanup import cleanup_on_exit
from vntts.reading.limits import positive_count
from vntts.reading.speech_queue.corrections import SpeechCorrections
from vntts.reading.speech_queue.jobs import SpeechJobs
from vntts.reading.speech_queue.requests import SpeechBatch
from vntts.reading.speech_queue.workers import SpeechWorkers

if TYPE_CHECKING:
    from collections.abc import Iterable

    from vntts.reading.controls import ReplayState
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import PlaybackIdentity, SpeechChunk


@dataclass(slots=True)
class _Generation:
    """Only the current dialogue and unfinished work need preparation guards."""

    pending: dict[str, SpeechChunk] = field(default_factory=dict)
    prepared_ids: set[str] = field(default_factory=set)
    sealed: bool = False


class LiveSpeechQueue:
    """Share the reader lock for state changes, never for executor submission.

    The ordered admissions are the FIFO. Finished payloads leave it immediately.
    OCR evidence and Repeat have their own lifetimes.
    """

    def __init__(self, reader: LiveDialogReader, *, max_jobs: int) -> None:
        self._reader = reader
        self.workers = SpeechWorkers(reader)
        self.jobs = SpeechJobs(reader)
        self.corrections = SpeechCorrections(reader)
        self.max_jobs = max_jobs
        self.epoch = 0
        self._admitting: set[str] = set()
        self.accepted: OrderedDict[str, SpeechChunk] = OrderedDict()
        self._generations: defaultdict[int, _Generation] = defaultdict(_Generation)
        # A late callback or a copy made before admission must still be rejected.
        # Release each guard as soon as the last copy of its attempt goes away.
        self.cancelled: WeakSet[PlaybackIdentity] = WeakSet()
        self.completed: WeakSet[PlaybackIdentity] = WeakSet()
        self._submitting: SpeechChunk | None = None
        self._interruptions = 0
        self.prepared: dict[str, object] = {}

    @property
    def max_jobs(self) -> int:
        return self._max_jobs

    @max_jobs.setter
    def max_jobs(self, value: int) -> None:
        self._max_jobs = positive_count(value, "max_speech_jobs")

    def restart_locked(self) -> None:
        self.cancelled.clear()
        self.completed.clear()
        self._generations.clear()
        self.corrections.restart_locked()

    def generation_changed_locked(self, previous: int) -> None:
        self._forget_if_idle_locked(previous)
        self.corrections.generation_changed_locked()

    def _forget_if_idle_locked(self, generation: int) -> None:
        state = self._generations.get(generation)
        if state is None or state.pending:
            return
        if generation != self._reader.active_generation or not (
            state.sealed or state.prepared_ids
        ):
            del self._generations[generation]
        else:
            state.pending.clear()

    def sealed_locked(self, generation: int) -> bool:
        state = self._generations.get(generation)
        return state is not None and state.sealed

    def prepared_ids_locked(self, generation: int) -> set[str]:
        return self._generations[generation].prepared_ids

    def owns_locked(self, chunk: SpeechChunk) -> bool:
        return (
            chunk.run_id in (None, self._reader.run_id)
            and chunk.attempt not in self.completed
            and chunk.attempt not in self.cancelled
            and (
                self.accepted.get(chunk.playback_id) is chunk
                or chunk.generation == self._reader.active_generation
            )
        )

    def pending_dialogue_locked(self, generation: int) -> Iterable[SpeechChunk]:
        state = self._generations.get(generation)
        if state is None:
            return ()
        return (
            chunk
            for chunk in state.pending.values()
            if chunk.run_id == self._reader.run_id
            and chunk.tracks_dialogue
            and chunk.attempt not in self.cancelled
        )

    def busy_locked(self) -> bool:
        return bool(
            self.accepted
            or self.jobs.active
            or self._reader.playback.current
            or self._interruptions
        )

    def queued_locked(self) -> bool:
        return bool(self.accepted) or self.jobs.unfinished_locked()

    def depth_locked(self) -> int:
        # A cancelled job can still occupy an executor, but a manual read from
        # before capture started does not belong to the new run's statistics.
        return len(self.accepted) + sum(
            chunk.playback_id not in self.accepted
            and chunk.run_id in (None, self._reader.run_id)
            for chunk in self.jobs.active
        )

    def waiting_locked(self) -> Iterable[SpeechChunk]:
        started = {chunk.playback_id for chunk in self.jobs.active}
        if self._submitting is not None:
            started.add(self._submitting.playback_id)
        return (
            chunk
            for key, chunk in self.accepted.items()
            if key not in self.prepared and key not in started
        )

    def gate_details_locked(self) -> dict[str, object]:
        return {
            "current_chunk_present": self._reader.playback.current is not None,
            "speech_future_count": len(self.jobs.active) + len(self.prepared),
            "deferred_chunk_present": any(self.waiting_locked()),
        }

    def diagnostic_context_locked(self) -> dict[str, object]:
        reader = self._reader
        chunk = (
            reader.playback.current
            or next(iter(self.accepted.values()), None)
            or next(iter(self.jobs.active), self._submitting)
        )
        context = {} if chunk is None else reader.pipeline.chunk_context(chunk)
        context.pop("generation", None)
        return dict(
            context,
            suppressed_generation=reader.suppressed_generation,
            **self.gate_details_locked(),
        )

    def _may_admit_locked(self, chunk: SpeechChunk, batch: SpeechBatch) -> bool:
        reader = self._reader
        return (
            batch.is_current_locked(reader)
            and chunk.generation >= reader.active_generation
            and reader.suppressed_generation != chunk.generation
            and chunk.attempt not in self.cancelled
            and chunk.attempt not in self.completed
        )

    def admit(
        self,
        chunk: SpeechChunk,
        *,
        replay_state: ReplayState | None = None,
        batch: SpeechBatch | None = None,
    ) -> SpeechChunk | None:
        reader = self._reader
        key = chunk.playback_id
        with reader.state_lock:
            if key in self.accepted:
                return self.accepted[key]
            if batch is None:
                batch = SpeechBatch.capture_locked(reader)
            if (
                key in self._admitting
                or chunk.run_id not in (None, batch.run_id)
                or not self._may_admit_locked(chunk, batch)
            ):
                return None
            self._admitting.add(key)
            chunk = replace(
                chunk,
                run_id=batch.run_id,
                capture_id=chunk.capture_id or batch.capture_id,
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
            valid = accepted.run_id == batch.run_id and self._may_admit_locked(
                accepted, batch
            )
            if valid and replay_state is not None:
                valid = reader.controls.admit_replay_locked(replay_state)
            if valid:
                if not accepted.screen_page:
                    reader.advance.confirmed_origin_generation = None
                if (
                    not self.sealed_locked(accepted.generation)
                    or not accepted.tracks_dialogue
                ):
                    self._insert_locked(
                        accepted,
                        first=replay_state is not None
                        and replay_state.interrupted is not None,
                    )
                    return accepted
                self.completed.add(accepted.attempt)
                report = reader.pipeline.event_locked(
                    "late-chunk-suppressed",
                    accepted.generation,
                    chunk_id=accepted.chunk_id,
                    chunk_ordinal=accepted.ordinal,
                    chunk_characters=len(accepted.text),
                )
        if not accepted.screen_page:
            reader.reject_chunk(accepted)
        if valid:
            report()
        return None

    def _insert_locked(self, chunk: SpeechChunk, *, first: bool = False) -> None:
        # Admission and FIFO insertion are one commit. A later line must never
        # take the last preparation slot ahead of this one.
        key = chunk.playback_id
        self.accepted[key] = self._generations[chunk.generation].pending[key] = chunk
        if first:
            self.accepted.move_to_end(key, last=False)
        self._reader.pipeline.sentence_ready_locked(chunk)

    def insert_page_locked(self, chunks: Iterable[SpeechChunk]) -> None:
        for chunk in chunks:
            self._insert_locked(chunk)

    def schedule(
        self, chunks: Iterable[SpeechChunk], *, batch: SpeechBatch | None = None
    ) -> bool:
        """Return whether any row was admitted, even if playback finished inline."""
        if batch is None:
            with self._reader.state_lock:
                batch = SpeechBatch.capture_locked(self._reader)
        admitted = False
        try:
            for chunk in chunks:
                if self.admit(chunk, batch=batch) is not None:
                    admitted = True
        finally:
            self.dispatch()
        return admitted

    def _retire_locked(self, chunk: SpeechChunk) -> bool:
        if not self.pending_locked(chunk):
            return False
        key = chunk.playback_id
        # Deleting the last key alone leaves storage for the entire document.
        if len(self.accepted) == 1:
            self.accepted.clear()
        else:
            del self.accepted[key]
        del self._generations[chunk.generation].pending[key]
        self._forget_if_idle_locked(chunk.generation)
        return True

    def cancel_locked(self, chunk: SpeechChunk, cleanup: ExitStack) -> None:
        self.cancelled.add(chunk.attempt)
        removed = self._retire_locked(chunk)
        self.corrections.discard_locked(chunk)
        self.prepared.pop(chunk.playback_id, None)
        self._reader.pipeline.discard_locked(chunk)
        if removed:
            self._release_on_exit(cleanup, chunk)
        self.jobs.cancel_locked(cleanup, chunk)
        self._reader.pause_condition.notify_all()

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
            if (
                generation != reader.active_generation
                and generation not in self._generations
            ):
                return False
            state = self._generations[generation]
            state.sealed = True
            for chunk in tuple(state.pending.values()):
                if chunk is not reader.playback.current and chunk.tracks_dialogue:
                    self.cancel_locked(chunk, cleanup)
                    self.completed.add(chunk.attempt)
        self.dispatch()
        return True

    def clear_locked(self, cleanup: ExitStack) -> bool:
        """Revoke immediately, then release the device and leases outside the lock."""
        reader = self._reader
        self.epoch += 1
        had_pending = bool(self.accepted)
        for chunk in self.accepted.values():
            self.cancelled.add(chunk.attempt)
            self._release_on_exit(cleanup, chunk)
        self.accepted.clear()
        self._generations.clear()
        self.corrections.restart_locked()
        self.prepared.clear()
        reader.pipeline.clear_locked()
        if reader.playback.current is not None:
            self.cancelled.add(reader.playback.current.attempt)
        reader.pause_condition.notify_all()
        # A running preparation needs interruption even before the first sound.
        active = (
            reader.playback.current is not None
            or bool(self.jobs.active)
            or self._submitting is not None
            or reader.notices.occupies_output
        )
        if active:
            self.interrupt_locked(cleanup)
        self.jobs.cancel_locked(cleanup)
        return active or had_pending

    def has_pending_raw_locked(
        self, generation: int, character: str, text: str
    ) -> bool:
        return any(
            chunk.line_id is None
            and chunk.character == character
            and chunk.text == text
            for chunk in self.pending_dialogue_locked(generation)
        )

    def _next_locked(self) -> tuple[SpeechChunk, object | None] | None:
        reader = self._reader
        if (
            not self.accepted
            or self._interruptions
            or reader.paused
            or reader.emergency_stopped
            or reader.is_shutting_down
        ):
            return None
        first = next(iter(self.accepted.values()))
        if (
            not self.jobs.playing
            and not reader.notices.occupies_output
            and first.playback_id in self.prepared
        ):
            self._submitting = first
            return first, self.prepared.pop(first.playback_id)

        active = len(self.jobs.active) + int(reader.notices.occupies_output)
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
                self.jobs.submit(*task)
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

    def pending_locked(self, chunk: SpeechChunk) -> bool:
        return self.accepted.get(chunk.playback_id) is chunk

    def preparation_finished_locked(
        self, chunk: SpeechChunk, prepared: object | None
    ) -> bool:
        if (
            prepared is not None
            and self.pending_locked(chunk)
            and self._reader.playback.is_allowed_locked(chunk)
        ):
            self.prepared[chunk.playback_id] = prepared
            self._reader.pipeline.synthesized_locked()
            return False
        return self.complete_locked(chunk, failed=True)

    def complete_locked(self, chunk: SpeechChunk, *, failed: bool) -> bool:
        """Retire the FIFO entry and return whether to release a story lease."""
        if chunk.run_id not in (None, self._reader.run_id):
            return False
        self.completed.add(chunk.attempt)
        removed = self._retire_locked(chunk)
        if removed:
            if failed:
                self.corrections.discard_locked(chunk)
            elif chunk.tracks_dialogue:
                self.corrections.completed_locked(chunk)
        self._reader.pipeline.discard_locked(chunk)
        if failed:
            return removed and not chunk.screen_page
        # A player can return False without failing its Future. There is no
        # longer a FIFO entry to release on Clear. Let navigation keep only
        # occurrences which actually produced audio, even if Clear raced play.
        return (
            chunk.sequence_event_id is not None
            and self._reader.playback.last_completed is not chunk
        )

    def _idle_locked(self) -> bool:
        reader = self._reader
        return not (
            self.jobs.active
            or self._interruptions
            or self._submitting is not None
            or reader.notices.occupies_output
            # Buffered audio belongs to its pending row. Pause defers both.
            or (self.accepted and not reader.paused)
        )

    def wait_until_idle(self, deadline: float | None) -> None:
        condition = self._reader.pause_condition
        with condition:
            timeout = (
                None if deadline is None else min(deadline - monotonic(), TIMEOUT_MAX)
            )
            if not condition.wait_for(self._idle_locked, timeout=timeout):
                raise TimeoutError
