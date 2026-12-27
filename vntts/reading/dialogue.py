"""Dialogue identity, story position and the outcome of matching a visible line."""

from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from typing import TypeAlias

EXACT_STORY_MATCHES = frozenset(
    {
        "expected-exact",
        "expected-normalized-exact",
        "expected-text-only",
        "expected-normalized-text-only",
    }
)
ResolutionDiagnostics: TypeAlias = dict[str, int | float | str]


@dataclass(frozen=True)
class ChapterDialogue:
    line_id: str | None
    chapter: str
    sequence: int
    speaker: str
    text: str
    text_sha256: str | None
    source_audio_status: str = "unknown"
    source_audio_id: str | None = None
    source_audio_duration_seconds: float | None = None
    source_audio_completeness: str = "unknown"
    story_title: str | None = None
    source_audio_authoritative: bool = False
    story_order: int | None = None
    source_audio_main_story: bool = False
    episode_start_chapter: str | None = None

    @cached_property
    def has_valid_text_checksum(self) -> bool:
        """Reuse the checksum check only for this immutable catalog row."""
        return bool(
            self.text_sha256
            and sha256(self.text.encode("utf-8")).hexdigest() == self.text_sha256
        )

    @property
    def has_original_speech(self) -> bool:
        return self.source_audio_status == "available" and (
            self.source_audio_main_story
            or (
                self.source_audio_authoritative
                and self.source_audio_completeness == "full"
            )
        )

    @property
    def has_full_source_audio(self) -> bool:
        return (
            self.source_audio_status == "available"
            and self.source_audio_authoritative
            and self.source_audio_completeness == "full"
            and self.source_audio_duration_seconds is not None
        )


@dataclass(frozen=True)
class StoryObservationMatch:
    line: ChapterDialogue | None
    method: str
    complete: bool = False
    prefix: bool = False


class StoryMatchingCancelled(Exception):
    """The reading session stopped before its matching query completed."""


@dataclass(frozen=True)
class ChapterMatch:
    chapter: str
    sequence: int
    confidence: float
    story_order: int | None = None
    # A position estimate from voice lookahead has no confirmed dialogue.
    anchor: ChapterDialogue | None = field(default=None, compare=False, repr=False)

    @classmethod
    def confirmed(cls, line: ChapterDialogue) -> "ChapterMatch":
        return cls(line.chapter, line.sequence, 1.0, line.story_order, anchor=line)


def story_position(row: ChapterDialogue | ChapterMatch) -> int:
    return row.story_order if row.story_order is not None else row.sequence
