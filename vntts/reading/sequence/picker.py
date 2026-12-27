"""Browse visible story events without holding the navigation lock."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import batched
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.reading.sequence.candidates import SequenceLineIndex
    from vntts.reading.sequence.contracts import SequenceChapter
    from vntts.reading.sequence.cursor import LiveSequenceEvent


PAGE_SIZE = 50


@dataclass(frozen=True, slots=True)
class StoryChoice:
    event_id: str
    label: str
    select: Callable[[], bool]


@dataclass(frozen=True, slots=True)
class StoryPicker:
    index: SequenceLineIndex
    current_event_id: str | None
    current: Callable[[], bool]
    select: Callable[[str], bool]

    @property
    def chapters(self) -> Sequence[SequenceChapter]:
        return self.index.plan.chapters

    def initial_chapter(self) -> int:
        if self.current_event_id is not None:
            current = self.index.plan.events[self.current_event_id]
            for i, chapter in enumerate(self.chapters):
                if chapter.chapter == current.chapter:
                    return i
        for i, chapter in enumerate(self.chapters):
            if next(self.visible_events(chapter), None) is not None:
                return i
        return 0

    def visible_events(self, chapter: SequenceChapter) -> Iterator[LiveSequenceEvent]:
        events = self.index.plan.events
        for event_id in chapter.event_ids:
            event = events[event_id]
            if event.kind in {"speech", "silent"}:
                yield event

    def _previews(
        self, events: Sequence[LiveSequenceEvent], *, full: bool = False
    ) -> Iterator[tuple[LiveSequenceEvent, str]]:
        ids = tuple(event.line_id for event in events if event.line_id is not None)
        rows = {row.line_id: row for row in self.index.store.lines_for_ids(ids)}
        for event in events:
            line = rows.get(event.line_id)
            if line is None:
                yield (
                    event,
                    "Silent: silent dialogue"
                    if event.kind == "silent"
                    else "Line unavailable",
                )
            else:
                text = line.text
                if not full and len(text) > 90:
                    text = f"{text[:87]}..."
                yield event, f"{line.speaker}: {text}"

    def expected_choices(
        self, events: tuple[LiveSequenceEvent, ...]
    ) -> tuple[StoryChoice, ...]:
        # QInputDialog returns the label. Distinguish repeated captions.
        options = tuple(
            (event.event_id, f"{preview} (line {event.sequence})")
            for event, preview in self._previews(events)
        )
        counts = Counter(label for _, label in options)
        return tuple(
            StoryChoice(
                event_id,
                f"{label} [{event_id}]" if counts[label] > 1 else label,
                partial(self.select, event_id),
            )
            for event_id, label in options
        )

    def page(self, events: Sequence[LiveSequenceEvent]) -> tuple[StoryChoice, ...]:
        chapters = {event.chapter for event in events}
        entries = {
            event_id
            for chapter in self.chapters
            if chapter.chapter in chapters
            for event_id in chapter.entry_event_ids
        }
        choices = []
        for event, preview in self._previews(events):
            entry = "entry; " if event.event_id in entries else ""
            label = (
                f"Chapter {event.chapter}, {entry}sequence {event.sequence} - "
                f"{preview} [{event.event_id}]"
            )
            choices.append(
                StoryChoice(event.event_id, label, partial(self.select, event.event_id))
            )
        return tuple(choices)

    def search(self, text: str) -> Iterator[tuple[LiveSequenceEvent, ...]]:
        """Yield even empty batches so a sparse search can be interrupted."""
        query = text.strip().casefold()
        events = (
            event for chapter in self.chapters for event in self.visible_events(chapter)
        )
        for batch in batched(events, PAGE_SIZE):
            if not self.current():
                return
            yield tuple(
                event
                for event, preview in self._previews(batch, full=True)
                if query
                in f"{event.chapter} {event.sequence} {event.event_id} {preview}".casefold()
            )
