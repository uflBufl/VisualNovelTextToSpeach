"""Score raw text first and recover noisy crops only when raw evidence fails."""

from dataclasses import dataclass
from functools import cached_property

from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.candidates import Candidates, observation_crops
from vntts.reading.matching.query import Observation
from vntts.story_text_matching import (
    MatchingText,
    TextEvidence,
    compare_text,
    edit_budget,
    prepare_text,
    retrieval_distance,
)


@dataclass(frozen=True)
class Comparison:
    line: ChapterDialogue
    observed: str
    evidence: TextEvidence
    noise: bool = False
    speaker_in_crop: bool = False
    suffix_trimmed: bool = False


class Scores:
    """Keep cutoffs and cached comparisons local to one set of competing lines."""

    def __init__(self, query: Observation, candidates: Candidates) -> None:
        self.query = query
        self.candidates = candidates
        self.rows = candidates.text_rows
        text = str(query.text)
        self._prepared = {text: query.shape}
        self._cache: dict[tuple[str, ChapterDialogue], TextEvidence] = {}
        self._exact = any(
            query.shape == query.source.matching_shape(row) for row in self.rows
        )
        self.raw = tuple(
            Comparison(row, text, self.compare(text, row)) for row in self.rows
        )

    def _shape(self, span: str) -> MatchingText:
        if span not in self._prepared:
            self._prepared[span] = prepare_text(span)
        return self._prepared[span]

    def _budget(self, row: ChapterDialogue) -> int:
        return edit_budget(self.query.source.matching_shape(row))

    def compare(self, span: str, row: ChapterDialogue) -> TextEvidence:
        query = self.query
        query.source._check_matching_cancelled()
        key = span, row
        if key in self._cache:
            return self._cache[key]
        shape = self._shape(span)
        source = query.source.matching_shape(row)
        limit = 0 if self._exact else retrieval_distance(shape)
        evidence = compare_text(shape, source, limit=limit)
        if (
            not evidence.complete
            and span == str(query.text)
            and query.already_seen(row)
            and query.speaker
            and query.speaker == dialogue_keys.normalized(row.speaker)
            and 0 < evidence.distance <= min(edit_budget(source), limit)
        ):
            # Completion belongs to this already-seen occurrence, not an OCR glyph.
            evidence = TextEvidence(
                evidence.distance, True, None, source.alphanumeric_length
            )
        self._cache[key] = evidence
        return evidence

    def complete(self, item: Comparison) -> bool:
        return item.evidence.complete and item.evidence.distance <= self._budget(
            item.line
        )

    def incomplete(self, item: Comparison) -> bool:
        distance = item.evidence.prefix_distance
        return (
            not item.suffix_trimmed
            and distance is not None
            and distance <= self._budget(item.line)
        )

    @cached_property
    def needs_crops(self) -> bool:
        return self.query.recover_crop_noise and not any(
            self.complete(item) or self.incomplete(item) for item in self.raw
        )

    @cached_property
    def comparisons(self) -> tuple[Comparison, ...]:
        if not self.needs_crops:
            return self.raw
        crops = [
            (row, span, named, trimmed)
            for row in self.rows
            for span, named, trimmed in observation_crops(self.query, row)
        ]
        keys = {
            span: dialogue_keys.exact(span)
            for span in dict.fromkeys(crop[1] for crop in crops)
        }
        sources = {row: dialogue_keys.exact(row.text) for row in self.rows}
        exact = [crop for crop in crops if keys[crop[1]] == sources[crop[0]]]
        if exact:
            # Strict crops outrank fuzzy ones. Longer alternatives still compete.
            crops = exact
            self._exact = True
        return self.raw + tuple(
            Comparison(row, span, self.compare(span, row), True, named, trimmed)
            for row, span, named, trimmed in crops
        )

    @cached_property
    def full(self) -> tuple[Comparison, ...]:
        return tuple(item for item in self.comparisons if self.complete(item))

    def priority(self, item: Comparison) -> tuple[bool, int, int]:
        if dialogue_keys.exact(item.observed) == dialogue_keys.exact(item.line.text):
            level = 0
        elif dialogue_keys.normalized(
            item.observed
        ) == self.query.source.store.normalized_text(item.line):
            level = 1
        elif item.evidence.distance == 0:
            level = 2
        else:
            level = 3
        return item.noise, level, item.evidence.distance

    def supports_prefix(self, item: Comparison) -> bool:
        # A trimmed observed tail cannot establish a growing source tail.
        distance = item.evidence.prefix_distance
        if distance is None or not self.incomplete(item):
            return False
        shape = self._shape(item.observed)
        if distance > edit_budget(shape):
            return False
        length = shape.alphanumeric_length
        if length >= 20:
            return True
        named = self.query.allow_speaker_evidence and (
            item.speaker_in_crop
            or self.query.speaker == dialogue_keys.normalized(item.line.speaker)
        )
        if not named:
            return False
        canonical = self.query.source.matching_shape(item.line).alphanumeric_length
        return length >= 12 or (
            canonical <= 12 and length >= 3 and length / canonical >= 0.6
        )
