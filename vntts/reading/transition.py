"""Decide what the raw OCR establishes before expanding a story prefix."""

from dataclasses import dataclass
from enum import Enum, auto

from vntts.reading import dialogue_keys
from vntts.reading.dialogue import ChapterDialogue
from vntts.story_text_matching import compare_text, prepare_text


class TransitionKind(Enum):
    CURRENT = auto()
    AMBIGUOUS = auto()
    SUCCESSOR_PREFIX = auto()
    SUCCESSOR_COMPLETE = auto()
    RECOVER = auto()


@dataclass(frozen=True)
class ReadingTransition:
    kind: TransitionKind
    current: ChapterDialogue | None
    expected: ChapterDialogue | None
    speaker_matches: bool = False

    @property
    def text_matches(self) -> bool:
        return self.kind in (
            TransitionKind.SUCCESSOR_PREFIX,
            TransitionKind.SUCCESSOR_COMPLETE,
        )

    @property
    def supports_successor(self) -> bool:
        return self.text_matches and self.speaker_matches


def _speaker_matches(character: str, line: ChapterDialogue) -> bool:
    return dialogue_keys.normalized(character) in {
        "",
        "narrator",
        dialogue_keys.normalized(line.speaker),
    }


def decide_transition(
    character: str,
    text: str,
    *,
    current: ChapterDialogue | None,
    expected: ChapterDialogue | None,
    dispatched: bool,
) -> ReadingTransition:
    """Only distinctive evidence can support a dispatched successor.

    The controller supplies an eligible immediate successor. Other observations
    may use ordinary bounded recovery, without permission to expand a prefix.
    """
    same_speaker = current is not None and _speaker_matches(character, current)
    if current is not None and same_speaker:
        # Before the key, punctuation still matters for full-text confirmation.
        if dialogue_keys.visible(text) == dialogue_keys.visible(current.text):
            if dispatched and dialogue_keys.normalized(
                character
            ) != dialogue_keys.normalized(current.speaker):
                # Filling a missing name from the plan would also authorize a retry.
                return ReadingTransition(TransitionKind.AMBIGUOUS, current, expected)
            return ReadingTransition(TransitionKind.CURRENT, current, expected)
    if not dispatched and expected is None:
        return ReadingTransition(TransitionKind.RECOVER, current, expected)

    observed = prepare_text(text)
    successor = (
        compare_text(observed, prepare_text(expected.text), limit=0)
        if expected is not None
        else None
    )
    if dispatched and current is not None and same_speaker:
        origin = compare_text(observed, prepare_text(current.text), limit=0)
        if origin.complete:
            # A missing nameplate or final period is not a new occurrence.
            return ReadingTransition(TransitionKind.AMBIGUOUS, current, expected)
        if (
            origin.prefix_distance == 0
            and successor is not None
            and expected is not None
        ):
            # A shorter, fully displayed response can share the origin's start.
            if successor.prefix_distance == 0 or (
                successor.complete
                and dialogue_keys.visible(text) != dialogue_keys.visible(expected.text)
            ):
                return ReadingTransition(TransitionKind.AMBIGUOUS, current, expected)

    # Preserve the raw prefix for routing even when the nameplate conflicts.
    # Only a compatible speaker permits playback on that evidence.
    kind = TransitionKind.RECOVER
    if successor is not None:
        if successor.complete:
            kind = TransitionKind.SUCCESSOR_COMPLETE
        elif successor.prefix_distance == 0:
            kind = TransitionKind.SUCCESSOR_PREFIX
    return ReadingTransition(
        kind,
        current,
        expected,
        speaker_matches=expected is not None and _speaker_matches(character, expected),
    )
