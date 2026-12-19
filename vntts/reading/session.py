"""Speech history, playback completion and advance ownership across layouts."""

from collections.abc import Callable, Iterable
from copy import copy
from dataclasses import dataclass, field, replace
from weakref import WeakKeyDictionary, WeakValueDictionary

from vntts.dialog import ocr_texts_equivalent
from vntts.reading.observation import ReadingLayout, ReadingObservation
from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


@dataclass
class _AdvanceLease:
    attempts: int = 0
    blocked: bool = False
    origin_generation: int | None = None
    played_ordinals: set[int] = field(default_factory=set)
    completed_part: SpeechChunk | None = None

    def release(self) -> None:
        self.attempts -= 1


@dataclass
class _TrackerAdvance:
    generation: int
    live_generation: int | None = None
    lease: _AdvanceLease = field(default_factory=_AdvanceLease)


class ReadingSession:
    def __init__(
        self,
        tracker: IncrementalDialogTracker,
        tracker_factory: Callable[..., IncrementalDialogTracker],
        tracker_options: dict[str, object],
    ) -> None:
        self.tracker = tracker
        self.tracker_factory = tracker_factory
        self.tracker_options = tracker_options
        self.layout: ReadingLayout | None = None
        self.trackers: dict[ReadingLayout, IncrementalDialogTracker] = {}
        self.generation = tracker.generation
        self.restored_generation: int | None = None
        self.adjacent_tracker: IncrementalDialogTracker | None = None
        self.advance_states: WeakKeyDictionary[
            IncrementalDialogTracker, _TrackerAdvance
        ] = WeakKeyDictionary()
        self._anecdote_occurrences: WeakValueDictionary[int, _AdvanceLease] = (
            WeakValueDictionary()
        )

    @property
    def reading_anecdote(self) -> bool:
        return self.layout is not None and self.layout.anecdote

    def select(self, layout: ReadingLayout) -> IncrementalDialogTracker:
        self.generation = max(self.generation, self.tracker.generation)
        if layout == self.layout:
            return self.tracker
        restored = layout in self.trackers
        if self.layout is None:
            tracker = self.tracker
        else:
            # Anecdote entries use their full text to resolve speech roles.
            self.adjacent_tracker = (
                None if self.reading_anecdote or layout.anecdote else self.tracker
            )
            tracker = (
                self.trackers[layout]
                if restored
                else self.tracker_factory(**self.tracker_options)
            )
            lease = self._advance_state(tracker).lease
            self.generation += 1
            tracker.generation = self.generation
            self.advance_states[tracker] = _TrackerAdvance(
                tracker.generation, lease=lease
            )
        self.layout = layout
        self.tracker = tracker
        if layout.resumable:
            self.trackers[layout] = tracker
        tracker.preserve_full_dialogue = layout.anecdote
        self.restored_generation = tracker.generation if restored else None
        return tracker

    def coalesce(self, text: str, line_id: str | None) -> IncrementalDialogTracker:
        previous = self.adjacent_tracker
        if previous is None or self.tracker.committed_text:
            self.adjacent_tracker = None
            return self.tracker
        same_occurrence = (
            previous.canonical_line_id == line_id
            if previous.canonical_line_id is not None and line_id is not None
            else ocr_texts_equivalent(
                previous.latest_text, text, punctuation_fallback=True
            )
        )
        if not previous.committed_text or not same_occurrence:
            return self.tracker
        occurrence = copy(previous)
        lease = self._advance_state(previous).lease
        occurrence.generation = self.tracker.generation
        self.advance_states[occurrence] = _TrackerAdvance(
            occurrence.generation, lease=lease
        )
        occurrence.history = copy(previous.history)
        occurrence.pending_history = copy(previous.pending_history)
        occurrence.accepted_line_ids = set(previous.accepted_line_ids)
        self.tracker = occurrence
        if self.layout is not None and self.layout.resumable:
            self.trackers[self.layout] = occurrence
        self.restored_generation = occurrence.generation
        self.adjacent_tracker = None
        return occurrence

    def _advance_state(self, tracker: IncrementalDialogTracker) -> _TrackerAdvance:
        state = self.advance_states.get(tracker)
        if state is None or state.generation != tracker.generation:
            previous = state
            state = self.advance_states[tracker] = _TrackerAdvance(tracker.generation)
            if previous is not None and tracker.silent_event_id is not None:
                # Silent entries advance independently but still need the
                # spoken predecessor to verify their place in the script.
                state.lease.completed_part = previous.lease.completed_part
        return state

    def bind_generation(
        self, tracker: IncrementalDialogTracker, generation: int
    ) -> None:
        state = self._advance_state(tracker)
        state.live_generation = generation
        if state.lease.origin_generation is None:
            state.lease.origin_generation = generation
        if self.reading_anecdote:
            # Restoring a tracker assigns a new generation to the same entry.
            # Playback already queued can still complete under an older one.
            self._anecdote_occurrences[generation] = state.lease

    def bind_chunks(
        self,
        tracker: IncrementalDialogTracker,
        chunks: Iterable[SpeechChunk],
        offset: int,
    ) -> Iterable[SpeechChunk]:
        self.bind_generation(tracker, tracker.generation + offset)
        anecdote = self.reading_anecdote
        return (
            replace(chunk, generation=chunk.generation + offset, anecdote=anecdote)
            for chunk in chunks
        )

    def clear_playback(self) -> None:
        for state in self.advance_states.values():
            state.lease.completed_part = None
            state.lease.played_ordinals.clear()
        self._anecdote_occurrences.clear()

    def finish_part(self, chunk: SpeechChunk) -> None:
        if not chunk.anecdote:
            return
        # A manual replay only updates the UI. Output recovery retains the
        # original generation and ordinal even after a temporary layout.
        part = chunk.dialogue_part
        if part is None:
            return
        generation, ordinal = part
        occurrence = self._anecdote_occurrences.get(generation)
        if occurrence is not None and ordinal is not None:
            occurrence.played_ordinals.add(ordinal)
            occurrence.completed_part = chunk

    def completed_anecdote(
        self, generation: int, *, include_silent: bool = False
    ) -> SpeechChunk | None:
        state = self.advance_states.get(self.tracker)
        if (
            self.reading_anecdote
            and state is not None
            and state.generation == self.tracker.generation
            and state.live_generation == generation
            and (include_silent or self.tracker.silent_event_id is None)
            and len(state.lease.played_ordinals) == self.tracker.next_chunk_ordinal - 1
        ):
            return state.lease.completed_part
        return None

    def playback_ready(self, screen: ReadingObservation, generation: int) -> bool:
        if self.layout != screen.layout:
            return False
        if not self.reading_anecdote:
            return True
        if screen.silent_event_id is not None:
            return self.tracker.silent_event_id == screen.silent_event_id
        return self.completed_anecdote(generation) is not None

    def block_advance(self, generation: int, *, current: bool = False) -> None:
        if current:
            self._advance_state(self.tracker).lease.blocked = True
        for state in tuple(self.advance_states.values()):
            if generation in (state.live_generation, state.lease.origin_generation):
                state.lease.blocked = True

    def can_advance(
        self, tracker: IncrementalDialogTracker, *, fresh: bool = False
    ) -> bool:
        lease = self._advance_state(tracker).lease
        return (
            not lease.attempts
            and not lease.blocked
            and (tracker.generation != self.restored_generation or fresh)
        )

    def claim_advance(
        self,
        tracker: IncrementalDialogTracker,
        *,
        fresh: bool = False,
        retry: bool = False,
    ) -> Callable[[], None] | None:
        state = self._advance_state(tracker)
        lease = state.lease
        if retry:
            if (
                lease.attempts != 1
                or lease.blocked
                or state.live_generation != lease.origin_generation
            ):
                return None
        elif not self.can_advance(tracker, fresh=fresh):
            return None
        lease.attempts += 1
        return lease.release
