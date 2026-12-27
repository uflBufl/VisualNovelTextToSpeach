"""Match one observation against captured candidates without moving the story cursor."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryMatchingCancelled,
    StoryObservationMatch,
)
from vntts.reading.sequence.recovery import find_indexed_line
from vntts.reading.story_matching import resolve_complete_exact_line

if TYPE_CHECKING:
    from vntts.reading.matching.matcher import DialogueMatcher
    from vntts.reading.recognition import StoryObservationLease, StoryRecognition
    from vntts.reading.sequence.candidates import SequenceCandidates


@dataclass(frozen=True, slots=True)
class ObservationResult:
    """An exact chapter match can reanchor. An indexed line is only a manual offer."""

    match: StoryObservationMatch
    chapter: StoryObservationMatch | None = None
    indexed: ChapterDialogue | None = None
    canonical: ChapterDialogue | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservationSearch:
    recognition: StoryRecognition
    lease: StoryObservationLease
    matcher: DialogueMatcher
    candidates: SequenceCandidates
    fully_observed_line_id: str | None
    allow_recovery: bool
    audio: bool

    def _cancelled(self) -> bool:
        return self.recognition.observation_cancelled(self.lease)

    def resolve(
        self, character: str, text: str, reserved: StoryObservationMatch | None
    ) -> ObservationResult:
        result = (
            ObservationResult(reserved)
            if reserved is not None
            else self._match(character, text)
        )
        line = (result.chapter or result.match).line
        if not self.audio or line is None or line.line_id is None:
            return result
        if self._cancelled():
            raise StoryMatchingCancelled
        # Catalog reads can outlive a capture. Resolve the payload against this
        # search's own store before reacquiring the lock and moving the cursor.
        index = self.candidates.index
        event = index.plan.event_for_line(line.line_id)
        if event is None:
            return result
        canonical = index.canonical_line(event.event_id, observed_line_id=line.line_id)
        return replace(result, canonical=canonical)

    def _match(self, character: str, text: str) -> ObservationResult:
        scope = self.candidates
        if scope.current is None:
            line, method = self.recognition.resolve_initial_line(
                character,
                text,
                matcher=self.matcher,
                line_ids=scope.line_ids,
                prefer_synthesis=False,
            )
            match = StoryObservationMatch(line, method)
        else:
            match = self.matcher.resolve_observation_among(
                character,
                text,
                scope.line_ids,
                allow_prefix=True,
                recover_crop_noise=True,
                update_context=False,
                fully_observed_line_id=self.fully_observed_line_id,
            )
        if match.line is not None or (
            scope.current is None and not self.allow_recovery
        ):
            return ObservationResult(match)

        indexed_ids = self.matcher.indexed_line_ids(text)
        if not indexed_ids:
            return ObservationResult(match)
        chapter = None
        if chapter_ids := scope.matching_chapter(indexed_ids, self._cancelled):
            line, method = resolve_complete_exact_line(
                self.matcher,
                character,
                text,
                chapter_ids,
                fully_observed_line_id=self.fully_observed_line_id,
            )
            if line is not None:
                chapter = StoryObservationMatch(line, method, complete=True)
        indexed = (
            find_indexed_line(
                self.matcher, scope.index.plan, character, text, indexed_ids
            )
            if self.allow_recovery
            else None
        )
        return ObservationResult(match, chapter, indexed)
