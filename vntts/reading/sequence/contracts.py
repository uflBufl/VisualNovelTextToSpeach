"""Plan and cursor contracts shared by live navigation and playback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursorSnapshot,
    StoryCursorState,
)


class SequenceChapter(Protocol):
    chapter: str
    entry_event_ids: Sequence[str]
    event_ids: Sequence[str]


class SequencePlan(Protocol):
    events: Mapping[str, LiveSequenceEvent]
    chapters: Sequence[SequenceChapter]

    def event_for_line(self, line_id: str) -> LiveSequenceEvent | None: ...


@runtime_checkable
class SequenceCursor(Protocol):
    plan: SequencePlan
    current_event_id: str | None
    occurrence_id: int
    reason: str | None
    state: StoryCursorState
    current_event: LiveSequenceEvent | None
    can_auto_advance: bool
    can_confirm_visual_transition: bool

    def snapshot(self) -> StoryCursorSnapshot: ...
    def reset(self, reason: str) -> None: ...
    def desynchronize(self, reason: str) -> None: ...
    def bounded_visible_successors(
        self, *, maximum_visible_depth: int = 3, maximum_nodes: int = 24
    ) -> tuple[LiveSequenceEvent, ...]: ...
    def deterministic_visual_successor(self) -> LiveSequenceEvent | None: ...
    def deterministic_upcoming_visible_event(self) -> LiveSequenceEvent | None: ...
    def deterministic_manual_successor(self) -> LiveSequenceEvent | None: ...
    def anchor_event(
        self, event_id: str, reason: str | None = None
    ) -> StoryCursorSnapshot: ...
    def begin_playback(self) -> StoryCursorSnapshot: ...
    def finish_playback(
        self, *, successful: bool = True, failure_reason: str = "playback-failed"
    ) -> StoryCursorSnapshot: ...
    def dispatch_advance(self) -> StoryCursorSnapshot: ...
    def observe_line(self, line_id: str) -> StoryCursorSnapshot: ...
    def observe_bounded_line(
        self, line_id: str, allowed_event_ids: Sequence[str]
    ) -> StoryCursorSnapshot: ...


@dataclass(frozen=True)
class SequenceEventLease:
    event_id: str
    occurrence_id: int
