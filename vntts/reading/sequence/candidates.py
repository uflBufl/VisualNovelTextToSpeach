"""Bound OCR and dialogue matching to the same captured story position."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from hashlib import sha256
from typing import TYPE_CHECKING

from vntts.reading.dialogue import ChapterDialogue, StoryMatchingCancelled
from vntts.reading.sequence.cursor import LiveSequenceEvent, StoryCursorState

if TYPE_CHECKING:
    from vntts.dialogue_search import DialogueStore
    from vntts.reading.sequence.contracts import SequenceCursor, SequencePlan


class SequenceLineIndex:
    """Share only plan and catalog data, never a cursor or a matcher's selection."""

    def __init__(self, plan: SequencePlan, store: DialogueStore) -> None:
        self.plan = plan
        self.store = store
        self._continuations: dict[str, tuple[str, ...]] | None = None

    def canonical_line(
        self, event_id: str | None, *, observed_line_id: str | None = None
    ) -> ChapterDialogue | None:
        """Return the checksum-bound story payload owned by one plan event.

        OCR and visual tracking may identify an event, but they are never speech
        payload authorities. Every sequence speech route crosses this boundary
        and receives speaker/text from the story index selected by the plan's
        line identity.
        """
        plan = self.plan
        if event_id is None:
            return None
        event = plan.events.get(str(event_id))
        if event is None or not event.is_speech or not event.line_id:
            return None
        if observed_line_id is not None and str(observed_line_id) != event.line_id:
            return None
        if plan.event_for_line(event.line_id) != event:
            return None
        line = self.store.line_for_id(event.line_id)
        if line is None or line.line_id != event.line_id or not line.text_sha256:
            return None
        if sha256(line.text.encode("utf-8")).hexdigest() != line.text_sha256:
            return None
        return line

    @cached_property
    def initial_ids(self) -> tuple[str, ...]:
        return tuple(
            event.line_id
            for event in self.plan.events.values()
            if event.is_speech and event.line_id is not None
        )

    @cached_property
    def _chapters(self) -> dict[str, tuple[str, ...]]:
        chapters: dict[str, list[str]] = {}
        for event in self.plan.events.values():
            if event.is_speech and event.line_id:
                chapters.setdefault(event.chapter, []).append(event.line_id)
        return {key: tuple(ids) for key, ids in chapters.items()}

    def chapter_ids(
        self, chapter: str, *, continuations: bool, cancelled: Callable[[], bool]
    ) -> tuple[str, ...]:
        ids = self._chapters.get(chapter, ())
        if not continuations:
            return ids
        # The producer's episode metadata permits exact observation only.
        # Build privately so cancellation never leaves a partial index.
        if self._continuations is None:
            extra: dict[str, list[str]] = {}
            with self.store.query(cancelled):
                for key, lines in self._chapters.items():
                    if cancelled():
                        raise StoryMatchingCancelled
                    line = self.store.line_for_id(lines[0])
                    if line is None or line.chapter != key:
                        continue
                    opening = line.episode_start_chapter
                    if opening is not None and opening != key:
                        extra.setdefault(opening, []).extend(lines)
            self._continuations = {key: tuple(rows) for key, rows in extra.items()}
        return ids + self._continuations.get(chapter, ())


@dataclass(frozen=True, slots=True)
class SequenceCandidates:
    """Use the full plan only for anchoring. Later reads have a bounded lookahead."""

    index: SequenceLineIndex
    current: LiveSequenceEvent | None
    successors: tuple[LiveSequenceEvent, ...]
    allow_continuations: bool

    @classmethod
    def capture(
        cls, index: SequenceLineIndex, cursor: SequenceCursor | None
    ) -> SequenceCandidates:
        if (
            cursor is None
            or cursor.current_event is None
            or cursor.state
            in {StoryCursorState.UNSYNCHRONIZED, StoryCursorState.ANCHORING}
        ):
            return cls(index, None, (), False)
        current = cursor.current_event
        return cls(
            index,
            current,
            cursor.bounded_visible_successors(),
            current.control in {"terminal", "manual"}
            and cursor.state != StoryCursorState.PLAYING,
        )

    def _visible_events(self) -> tuple[LiveSequenceEvent, ...]:
        current = self.current
        if current is None or not current.is_speech:
            return self.successors
        # A loop can bring the current event back into the bounded lookahead.
        return (
            current,
            *(event for event in self.successors if event.event_id != current.event_id),
        )

    @property
    def event_ids(self) -> tuple[str, ...]:
        return tuple(event.event_id for event in self._visible_events())

    @property
    def line_ids(self) -> tuple[str, ...]:
        if self.current is None:
            return self.index.initial_ids
        return tuple(
            event.line_id
            for event in self._visible_events()
            if event.is_speech and event.line_id is not None
        )

    def matching_chapter(
        self, indexed_ids: set[str], cancelled: Callable[[], bool]
    ) -> tuple[str, ...]:
        """Only open the chapter after the observed text hit the exact index."""
        if not indexed_ids or self.current is None:
            return ()
        if cancelled():
            raise StoryMatchingCancelled
        ids = self.index.chapter_ids(
            self.current.chapter,
            continuations=self.allow_continuations,
            cancelled=cancelled,
        )
        return () if indexed_ids.isdisjoint(ids) else ids
