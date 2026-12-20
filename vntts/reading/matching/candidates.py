"""Bound the search to authorized identities, including lazy crop and prefix lookups."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING

from vntts.dialog import is_symbol_only_text
from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.query import Observation
from vntts.story_text_matching import (
    compare_text,
    edit_budget,
    prepare_text,
    retrieval_distance,
)

if TYPE_CHECKING:
    from vntts.chapter_voice_preload import ChapterVoicePreloader


@dataclass(frozen=True)
class Candidates:
    rows: tuple[ChapterDialogue, ...]
    missing: int = 0
    original: bool | None = None
    named_original: str = ""

    @classmethod
    def from_ids(
        cls, source: ChapterVoicePreloader, ids: Iterable[object]
    ) -> "Candidates":
        allowed = dict.fromkeys(str(value) for value in ids if value)
        rows = tuple(
            row
            for line_id in allowed
            if (row := source.line_for_id(line_id)) is not None and row.text_sha256
        )
        return cls(rows, len(allowed) - len(rows))

    @cached_property
    def text_rows(self) -> tuple[ChapterDialogue, ...]:
        return tuple(row for row in self.rows if not is_symbol_only_text(row.text))

    def _accepts(self, row: ChapterDialogue) -> bool:
        if self.original is not None:
            return row.has_original_speech == self.original
        return (
            not self.named_original
            or not row.has_original_speech
            or dialogue_keys.normalized(row.speaker) == self.named_original
        )

    def continuations(
        self, query: Observation, span: str, distance: int
    ) -> Iterable[ChapterDialogue]:
        if not query.indexed:
            return ()
        return (
            row
            for row in query.source.store.iter_candidates(span, distance=distance)
            if self._accepts(row)
        )

    def with_crops(self, query: Observation) -> "Candidates":
        expanded = dict.fromkeys(self.text_rows)
        store = query.source.store
        for start, end, _trimmed in _crop_bounds(str(query.text)):
            query.source._check_matching_cancelled()
            span = str(query.text)[start:end]
            for row in store.candidates(
                span, prefix=query.allow_prefix, original=self.original
            ):
                if self._accepts(row):
                    expanded[row] = None
            if not query.allow_prefix:
                for row in self._crop_continuations(query, span):
                    expanded[row] = None
        found = Candidates.from_ids(query.source, (row.line_id for row in expanded))
        return replace(self, rows=found.rows, missing=found.missing)

    def _crop_continuations(
        self, query: Observation, span: str
    ) -> Iterable[ChapterDialogue]:
        # A longer line can veto a crop even when the index only returned full lines.
        witnessed: set[bool] = set()
        shape = prepare_text(span)
        for row in query.source.store.iter_candidates(
            span, distance=edit_budget(shape), original=self.original
        ):
            lane = row.has_original_speech
            if (
                lane in witnessed
                or not self._accepts(row)
                or not any(
                    crop == span
                    for crop, _named, _trimmed in observation_crops(query, row)
                )
            ):
                continue
            source = query.source.matching_shape(row)
            evidence = compare_text(shape, source)
            budget = min(edit_budget(source), edit_budget(shape))
            if (
                evidence.prefix_distance is not None
                and evidence.prefix_distance <= budget
            ):
                yield row
                witnessed.add(lane)
                if (
                    self.original is not None
                    or not query.prefer_synthesis
                    or len(witnessed) == 2
                ):
                    break


def indexed_candidates(query: Observation) -> tuple[ChapterDialogue, ...]:
    source = query.source
    observed = query.shape
    exact = any(
        (not query.prefer_synthesis or not row.has_original_speech)
        and source.matching_shape(row) == observed
        for row in source.store.exact_rows(query.text)
    )
    limit = 0 if exact else retrieval_distance(observed)
    rows = source.store.candidates(
        query.text, prefix=query.allow_prefix, distance=limit
    )
    if is_symbol_only_text(query.text) or query.allow_prefix:
        return rows

    def viable(row: ChapterDialogue) -> bool:
        source._check_matching_cancelled()
        shape = source.matching_shape(row)
        budget = edit_budget(shape)
        evidence = compare_text(observed, shape)
        return (evidence.complete and evidence.distance <= budget) or (
            evidence.prefix_distance is not None and evidence.prefix_distance <= budget
        )

    candidates = dict.fromkeys(rows)
    guarded = {row.has_original_speech for row in rows if viable(row)}
    required = 2 if query.prefer_synthesis else 1
    if len(guarded) < required:
        # Exact synthesis lookup can still need fuzzy full-source witnesses.
        distance = (
            retrieval_distance(observed)
            if query.prefer_synthesis
            else edit_budget(observed)
        )
        for row in source.store.iter_candidates(query.text, distance=distance):
            lane = row.has_original_speech
            if lane not in guarded and viable(row):
                guarded.add(lane)
                candidates[row] = None
                if len(guarded) >= required:
                    break
    return tuple(candidates)


def _crop_bounds(text: str) -> Iterable[tuple[int, int, bool]]:
    tokens = tuple(re.finditer(r"\S+", text))
    for start in range(min(8, len(tokens))):
        for dropped in range(min(4, len(tokens) - start)):
            if start or dropped:
                yield (
                    tokens[start].start(),
                    tokens[len(tokens) - dropped - 1].end(),
                    bool(dropped),
                )


def observation_crops(
    query: Observation, row: ChapterDialogue
) -> Iterable[tuple[str, bool, bool]]:
    text = str(query.text)
    length = sum(character.isalnum() for character in row.text)
    name = dialogue_keys.normalized(row.speaker)
    limit = max(16, round(len(row.text) * 0.5))
    for start, end, trimmed in _crop_bounds(text):
        leading = text[:start]
        name_in_crop = bool(
            query.allow_speaker_evidence
            and name
            and name != "narrator"
            and f" {name} " in f" {dialogue_keys.normalized(leading)} "
        )
        if not name_in_crop and (length < 7 or len(leading.strip()) > limit):
            continue
        if len(text[end:].strip()) <= limit:
            yield text[start:end], name_in_crop, trimmed
