"""Evidence shared by all candidate groups for a single OCR reading."""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue, story_position
from vntts.story_text_matching import MatchingText, prepare_text

if TYPE_CHECKING:
    from vntts.reading.matching.matcher import DialogueMatcher


@dataclass(frozen=True, kw_only=True)
class Observation:
    source: DialogueMatcher
    text: object
    character: object = ""
    line_ids: Iterable[object] | None = None
    allow_prefix: bool = False
    recover_crop_noise: bool = False
    allow_speaker_evidence: bool = True
    prefer_synthesis: bool = False
    fully_observed_line_id: str | None = None

    @property
    def indexed(self) -> bool:
        return self.line_ids is None

    @cached_property
    def speaker(self) -> str:
        return (
            dialogue_keys.normalized(self.character)
            if self.allow_speaker_evidence
            else ""
        )

    @cached_property
    def shape(self) -> MatchingText:
        return prepare_text(self.text)

    @cached_property
    def normalized(self) -> str:
        return dialogue_keys.normalized(self.text)

    @cached_property
    def _expected_positions(self) -> set[tuple[str, int]]:
        current = self.source.current_match
        if current is None:
            return set()
        self.source._check_matching_cancelled()
        position = story_position(current)
        positions = {(current.chapter, position)}
        for row in self.source.chapter_rows(current.chapter):
            if story_position(row) > position:
                positions.add((current.chapter, story_position(row)))
                break
        return positions

    def expected(self, row: ChapterDialogue) -> bool:
        return (row.chapter, story_position(row)) in self._expected_positions

    def already_seen(self, row: ChapterDialogue) -> bool:
        current = self.source.current_match
        return (
            current is not None
            and row.line_id == self.fully_observed_line_id
            and row.chapter == current.chapter
            and story_position(row) == story_position(current)
        )
