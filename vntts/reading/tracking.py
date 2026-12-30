"""Incremental OCR dialogue tracking for live reading."""

import os
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from hashlib import sha256
from itertools import pairwise
from math import inf, nextafter
from time import monotonic
from typing import TYPE_CHECKING
from unicodedata import normalize
from uuid import uuid4

from rapidfuzz.distance import Levenshtein

from vntts.audio.events import plan_inline_audio_events
from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.story_text_matching import prepare_text

if TYPE_CHECKING:
    from vntts.generated_audio import GeneratedAudioReference
    from vntts.reading.dialogue import ChapterDialogue


def _punctuation_boundaries(text: str, punctuation: str) -> Iterator[int]:
    events = iter(plan_inline_audio_events(text).events if "*" in text else ())
    event = next(events, None)
    for position, character in enumerate(text):
        if event is not None and position == event["end"]:
            event = next(events, None)
        if event is not None and position >= event["start"]:
            continue
        following = position + 1
        if character in punctuation and (
            following == len(text) or text[following].isspace()
        ):
            yield following


def _related_ocr_text(previous: str, text: str, prefix_length: int) -> bool:
    meaningful_prefix = min(8, max(1, len(previous) // 3))
    return (
        prefix_length >= meaningful_prefix
        or SequenceMatcher(None, previous, text).ratio() >= 0.5
    )


@dataclass(frozen=True, slots=True, weakref_slot=True)
class PlaybackIdentity:
    """Shared by every copy of a playback attempt, including the original OCR row."""

    value: str = field(default_factory=lambda: uuid4().hex)


@dataclass(frozen=True)
class SpeechChunk:
    generation: int
    character: str
    text: str
    ordinal: int | None = field(default=None, compare=False)
    line_id: str | None = field(default=None, compare=False)
    explicit_replay: bool = False
    run_id: str | None = field(default=None, compare=False)
    capture_id: str | None = field(default=None, compare=False)
    attempt: PlaybackIdentity = field(
        default_factory=PlaybackIdentity, compare=False, repr=False
    )
    sequence_event_id: str | None = field(default=None, compare=False)
    sequence_occurrence_id: int | None = field(default=None, compare=False)
    prepared_audio: "GeneratedAudioReference | None" = field(
        default=None, compare=False, repr=False
    )
    first_observed_at: float | None = field(default=None, compare=False)
    complete_at_start: bool = field(default=False, compare=False)
    resumed_part: tuple[int, int | None] | None = field(default=None, compare=False)
    one_shot: bool = field(default=False, compare=False)
    anecdote: bool = field(default=False, compare=False)
    screen_page: bool = field(default=False, compare=False)

    @property
    def playback_id(self) -> str:
        return self.attempt.value

    @property
    def tracks_dialogue(self) -> bool:
        """Only an original dialogue occurrence can replace or seal a line."""
        return not self.explicit_replay and not self.screen_page

    @property
    def dialogue_part(self) -> tuple[int, int | None] | None:
        if self.explicit_replay:
            return self.resumed_part
        return self.generation, self.ordinal

    @property
    def chunk_id(self) -> str | None:
        if self.ordinal is None:
            return None
        payload = (
            f"{self.generation}\0{self.ordinal}\0{self.character.casefold()}\0"
            f"{self.text.casefold()}\0"
            f"{self.line_id or ''}"
        )
        return sha256(payload.encode("utf-8")).hexdigest()[:16]


TrackerResolver = Callable[[str, str], "ChapterDialogue | None"]
TrackerProbe = Callable[[str, str], bool]


class IncrementalDialogTracker:
    def __init__(
        self,
        *,
        stability_frames: int = 2,
        idle_flush_seconds: float = 0.7,
        min_chunk_characters: int = 20,
        complete_sentences_only: bool = True,
        complete_dialogue_only: bool = False,
        early_dialogue_resolver: TrackerResolver | None = None,
        incomplete_dialogue_probe: TrackerProbe | None = None,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.stability_frames = stability_frames
        self.idle_flush_seconds = idle_flush_seconds
        self.min_chunk_characters = min_chunk_characters
        self.complete_sentences_only = complete_sentences_only
        self.complete_dialogue_only = complete_dialogue_only
        self.preserve_full_dialogue = False
        self.early_dialogue_resolver = early_dialogue_resolver
        self.incomplete_dialogue_probe = incomplete_dialogue_probe
        self.clock = clock
        self.generation = 0
        self.character: str | None = None
        self.latest_text = ""
        self.committed_text = ""
        self.conflicting_observation = False
        self.observation_missing = False
        self.transition_expected = False
        self.last_change_at = 0.0
        self.stable_text = ""
        self.last_stable_change_at: float | None = None
        self.history: deque[str] = deque(maxlen=stability_frames)
        self.pending_character: str | None = None
        self.pending_line_id: str | None = None
        self.pending_history: deque[str] = deque(maxlen=stability_frames)
        self.next_chunk_ordinal = 1
        self.silent_event_id: str | None = None
        self.canonical_line_id: str | None = None
        self.early_dialogue_prefix: str | None = None
        self.accepted_line_ids: set[str] = set()
        self.admission_reason = "empty"
        self.first_observation: tuple[str, str, float] | None = None

    def record_observation(self, character: str, text: str, observed_at: float) -> None:
        """Retain text timing even while routing waits for a complete match."""
        if not text:
            return
        previous = self.first_observation
        if (
            previous is not None
            and character == previous[0]
            and self._texts_are_related(previous[1], text)
            and (
                previous[:2] != (self.character, self.latest_text)
                or not self._is_new_dialog(character, text)
            )
        ):
            observed_at = previous[2]
        self.first_observation = character, text, observed_at

    def _first_observed_at(self, character: str, text: str) -> float | None:
        observation = self.first_observation
        if (
            observation is not None
            and character == observation[0]
            and self._texts_are_related(observation[1], text)
        ):
            return observation[2]
        return None

    @property
    def committed_position(self) -> int:
        return len(self.committed_text)

    def expect_new_dialog(self) -> None:
        if self.latest_text:
            self.transition_expected = True

    def observe(self, character: str, text: str) -> list[SpeechChunk]:
        now = self.clock()
        self.record_observation(character, text, now)
        self.admission_reason = "waiting-stability"

        if not text:
            self.observation_missing = True
            self.history.clear()
            self.stable_text = ""
            self.last_stable_change_at = None
            self._clear_pending_dialog()
            self.admission_reason = "empty"
            return []

        if (
            self.observation_missing
            and self.committed_text
            and self._comparison_key(text) == self._comparison_key(self.committed_text)
            and self._is_speaker_noise_over_committed_text(character, text)
        ):
            character = self.character or character
        if self._observation_is_blocked(character, text, now):
            return []

        if self._is_new_dialog(character, text):
            if self.latest_text:
                return self._observe_new_dialog_candidate(character, text, now)
            self._start_dialog(character, text, now)
            return []

        self._clear_pending_dialog()
        self.conflicting_observation = False
        if text != self.latest_text or self.observation_missing:
            self.last_change_at = now
        self.character = character
        self.latest_text = text
        self.history.append(text)

        if len(self.history) < self.stability_frames:
            return []

        self.observation_missing = False
        stable_text = os.path.commonprefix(list(self.history))
        if stable_text != self.stable_text:
            self.stable_text = stable_text
            self.last_stable_change_at = now
        idle = self.idle_elapsed(self.last_change_at, now)
        return self._emit_stable(character, stable_text, idle=idle)

    def idle_elapsed(self, since: float, now: float) -> bool:
        # An exact millisecond boundary can round one float below its
        # deadline, e.g. 0.6 compared with 0.2 + 0.4.
        return nextafter(now, inf) >= since + self.idle_flush_seconds

    def _emit_stable(
        self, character: str, stable_text: str, *, idle: bool
    ) -> list[SpeechChunk]:
        if (
            self.complete_dialogue_only
            and self.committed_position == 0
            and self.early_dialogue_resolver is not None
        ):
            line = self.early_dialogue_resolver(character, stable_text)
            if line is not None and line.line_id:
                if line.line_id in self.accepted_line_ids:
                    self.admission_reason = "canonical-held"
                    return []
                source = prepare_text(line.text).key
                if not self._history_matches_early_source(source):
                    self.admission_reason = "waiting-stability"
                    return []
                self.character = line.speaker
                self.canonical_line_id = line.line_id
                self.accepted_line_ids.add(line.line_id)
                self.early_dialogue_prefix = stable_text
                return [
                    replace(chunk, line_id=line.line_id)
                    for chunk in self._emit(line.text, flush=True)
                ]
        if (
            self.complete_dialogue_only
            and idle
            and self.committed_position == 0
            and self.incomplete_dialogue_probe is not None
            and self.incomplete_dialogue_probe(character, stable_text)
        ):
            self.admission_reason = "incomplete-source-prefix"
            return []
        return self._emit(stable_text, flush=idle)

    def _history_matches_early_source(self, source: str) -> bool:
        samples = [prepare_text(sample).key for sample in self.history]
        if all(source.startswith(sample) for sample in samples):
            return True
        # The resolver already established an unambiguous stable opening.
        # Only a strictly growing, unfinished letter may disagree with it;
        # a repeated or internal error is not evidence of typewriter progress.
        if len(samples) < 2 or any(
            len(current) <= len(previous) for previous, current in pairwise(samples)
        ):
            return False
        return all(
            source.startswith(sample)
            or (
                1 < len(sample) < len(source)
                and source.startswith(sample[:-1])
                and sample[-1].isalpha()
                and source[len(sample) - 1].isalpha()
                and raw.rstrip()[-1].isalpha()
            )
            for raw, sample in zip(self.history, samples, strict=True)
        )

    def _observation_is_blocked(self, character: str, text: str, now: float) -> bool:
        if (
            character == self.character
            and self.committed_text
            and not self._texts_are_related(self.committed_text, text)
        ):
            return False
        if (
            self.canonical_line_id is not None
            and (
                self.early_dialogue_prefix is None
                or self.latest_text == self.committed_text
            )
            and character == self.character
            and not self.transition_expected
            and not self.observation_missing
        ):
            self._clear_pending_dialog()
            self.conflicting_observation = False
            self.admission_reason = "canonical-held"
            return True
        if self._is_speaker_noise_over_committed_text(character, text):
            self._clear_pending_dialog()
            self.admission_reason = "speaker-noise"
            return True
        if character != self.character or self.transition_expected:
            return False
        if self.committed_text:
            committed_key = self._comparison_key(self.committed_text)
            observed_key = self._comparison_key(text)
            if observed_key == committed_key:
                return False
            if observed_key and committed_key.startswith(observed_key):
                # Speech already owns the full line, but the game is still
                # typing. Restart the idle timer on progress, not on duplicates.
                if self.early_dialogue_prefix is not None and len(observed_key) > len(
                    self._comparison_key(self.latest_text)
                ):
                    self.latest_text = text
                    self.last_stable_change_at = now
                self._clear_pending_dialog()
                self.admission_reason = "committed-prefix"
                return True
        if self.committed_text.startswith(text) and text != self.committed_text:
            self._clear_pending_dialog()
            self.admission_reason = "committed-prefix"
            return True
        if self.committed_text and not text.startswith(self.committed_text):
            self.conflicting_observation = True
            self._clear_pending_dialog()
            self.admission_reason = "committed-conflict"
            return True
        return False

    def observe_silent(self, event_id: str) -> bool:
        self.observation_missing = False
        self.admission_reason = "silent"
        if self.silent_event_id == event_id:
            return False
        self._clear_dialog()
        self.first_observation = None
        self.last_stable_change_at = self.clock()
        self.silent_event_id = event_id
        return True

    def continues_raw_dialogue(self, character: str, text: str) -> bool:
        """Can an identified line refine this OCR occurrence without starting another?"""
        if (
            self.canonical_line_id is not None
            or self.transition_expected
            or character != self.character
            or not self.latest_text
        ):
            return False
        if not self.committed_text:
            return self._texts_are_related(self.latest_text, text)

        # A growing frame can share just an opening with its predecessor.
        # With committed words, require a continuation or a whole-line match.
        previous = self.committed_text
        if text == previous or (
            text.startswith(previous)
            and not (previous[-1].isalnum() and text[len(previous)].isalnum())
        ):
            return True
        old, new = self._comparison_key(previous), self._comparison_key(text)
        if old == new:
            return True
        if (
            min(len(old), len(new)) < 4
            or is_symbol_only_text(previous)
            or is_symbol_only_text(text)
        ):
            return False
        # Allow dropped OCR spans, but at least two thirds of the longer
        # line must survive. A common prefix alone cannot withdraw speech.
        limit = max(len(old), len(new)) // 3
        return Levenshtein.distance(old, new, score_cutoff=limit) <= limit

    def observe_identified(
        self, character: str, text: str, line_id: str, *, exact: bool
    ) -> list[SpeechChunk]:
        self.record_observation(character, text, self.clock())
        if line_id in self.accepted_line_ids:
            if self.canonical_line_id == line_id:
                return self.observe_canonical(character, text, line_id)
            self.admission_reason = "canonical-held"
            return []
        if not exact:
            if self.pending_line_id != line_id or self.pending_character != character:
                self._clear_pending_dialog()
                self.pending_line_id = line_id
                self.pending_character = character
            self.pending_history.append(text)
            if len(self.pending_history) < self.stability_frames:
                self.admission_reason = "waiting-stability"
                return []

        if self.continues_raw_dialogue(character, text):
            # Recognition supplies identity for words already accepted from OCR.
            self.observation_missing = False
            self._clear_pending_dialog()
            self.canonical_line_id = line_id
            self.accepted_line_ids.add(line_id)
            self.latest_text = text
            self.stable_text = text
            self.conflicting_observation = False
            if self.committed_text and not text.startswith(self.committed_text):
                self.committed_text = text
                self.admission_reason = "canonical-held"
                return []
            chunks = self._emit(text, flush=True)
            return [replace(chunk, line_id=line_id) for chunk in chunks]
        return self.observe_canonical(character, text, line_id)

    def observe_complete(self, character: str, text: str) -> list[SpeechChunk]:
        """Admit verified complete speech without assigning a story occurrence."""
        now = self.clock()
        self.record_observation(character, text, now)
        if not text:
            return self.observe(character, text)
        if (
            character == self.character
            and self.latest_text
            and (
                text == self.committed_text
                or not self.transition_expected
                and self.canonical_line_id is None
                and text.startswith(self.committed_text or self.latest_text)
            )
        ):
            self._clear_pending_dialog()
            self.conflicting_observation = False
            self.observation_missing = False
            if self.latest_text != text:
                self.last_stable_change_at = now
            self.history.append(text)
            self.latest_text = text
            self.stable_text = text
        else:
            self._start_dialog(character, text, now)
            self.stable_text = text
        return self._emit(text, flush=True)

    @classmethod
    def _texts_are_related(cls, previous: str, text: str) -> bool:
        if previous.startswith(text) or text.startswith(previous):
            return True
        previous_key = cls._comparison_key(previous)
        text_key = cls._comparison_key(text)
        if is_symbol_only_text(previous) or is_symbol_only_text(text):
            return (
                is_symbol_only_text(previous)
                and is_symbol_only_text(text)
                and (
                    previous_key.startswith(text_key)
                    or text_key.startswith(previous_key)
                )
            )
        return (
            previous_key.startswith(text_key)
            or text_key.startswith(previous_key)
            or _related_ocr_text(
                previous_key,
                text_key,
                len(os.path.commonprefix([previous_key, text_key])),
            )
        )

    def observe_canonical(
        self, character: str, text: str, line_id: str
    ) -> list[SpeechChunk]:
        self.record_observation(character, text, self.clock())
        self.observation_missing = False
        if self.canonical_line_id == line_id:
            self._clear_pending_dialog()
            self.conflicting_observation = False
            if self.early_dialogue_prefix is not None:
                self.latest_text = text
                self.stable_text = text
            self.admission_reason = "canonical-held"
            return []
        now = self.clock()
        self._start_dialog(character, text, now)
        self.committed_text = text
        self.stable_text = text
        self.next_chunk_ordinal = 2
        self.canonical_line_id = line_id
        self.accepted_line_ids.add(line_id)
        self.admission_reason = "emitted"
        return [
            SpeechChunk(
                self.generation,
                character,
                text,
                ordinal=1,
                line_id=line_id,
                first_observed_at=self._first_observed_at(character, text),
            )
        ]

    def flush(self) -> list[SpeechChunk]:
        if (
            self.observation_missing
            or not self.latest_text
            or self.conflicting_observation
        ):
            self.admission_reason = (
                "committed-conflict" if self.conflicting_observation else "empty"
            )
            return []
        return self._emit(self.latest_text, flush=True)

    def is_idle_complete(self) -> bool:
        if (
            self.observation_missing
            or self.pending_history
            or self.conflicting_observation
        ):
            return False
        if self.silent_event_id is not None:
            return True
        if self.canonical_line_id is not None and (
            self.early_dialogue_prefix is None
            or self.latest_text == self.committed_text
        ):
            return True
        if (
            not self.latest_text
            or len(self.history) < self.stability_frames
            or self.last_stable_change_at is None
            or not self.stable_text
        ):
            return False
        stable_length = len(self.stable_text.rstrip())
        return (
            self.committed_position >= stable_length
            or bool(self.committed_text)
            and self._comparison_key(self.committed_text)
            == self._comparison_key(self.stable_text)
        ) and self.idle_elapsed(self.last_stable_change_at, self.clock())

    def _is_new_dialog(self, character: str, text: str) -> bool:
        if not self.latest_text:
            return True
        if self.transition_expected and (
            character != self.character or text != self.latest_text
        ):
            return True
        if character != self.character:
            return True
        if text == self.latest_text or text.startswith(self.latest_text):
            return False

        prefix_length = len(os.path.commonprefix([self.latest_text, text]))
        if len(text) < self.committed_position and prefix_length < len(text):
            return True
        return not _related_ocr_text(self.latest_text, text, prefix_length)

    def _is_speaker_noise_over_committed_text(self, character: str, text: str) -> bool:
        """Ignore a speaker wobble that still contains the spoken dialogue.

        The nameplate is a small OCR target and can temporarily be recognized
        as Narrator while the dialogue crop also picks up background glyphs.
        Once the stable dialogue has been committed, that must not create a new
        speech generation for the same words.
        """
        if character == self.character or not self.committed_text:
            return False
        if is_symbol_only_text(self.committed_text) or is_symbol_only_text(text):
            return False
        committed_key = self._comparison_key(self.committed_text)
        text_key = self._comparison_key(text)
        if committed_key == text_key and (
            character.casefold() == "narrator"
            or (self.character or "").casefold() == "narrator"
        ):
            return True
        if len(committed_key) < 4 or not text_key:
            return False
        if self.early_dialogue_prefix is not None and not self.transition_expected:
            # Early speech owns only the prefix actually seen, not every similar reply.
            prefix_key = self._comparison_key(self.early_dialogue_prefix)
            if prefix_key in text_key:
                return True
        return committed_key in text_key

    def _observe_new_dialog_candidate(
        self, character: str, text: str, now: float
    ) -> list[SpeechChunk]:
        if self.pending_line_id is not None or not self._matches_pending_dialog(
            character, text
        ):
            self._clear_pending_dialog()
            self.pending_character = character
        self.pending_history.append(text)

        if len(self.pending_history) < self.stability_frames:
            return []

        candidate_history = list(self.pending_history)
        self._start_dialog(character, text, now)
        self.history.clear()
        self.history.extend(candidate_history)
        stable_text = os.path.commonprefix(candidate_history)
        self.stable_text = stable_text
        # The pending frames already satisfied the same stability requirement.
        return self._emit_stable(character, stable_text, idle=False)

    def _matches_pending_dialog(self, character: str, text: str) -> bool:
        if character != self.pending_character or not self.pending_history:
            return False
        previous = self.pending_history[-1]
        if text == previous or text.startswith(previous) or previous.startswith(text):
            return True
        return _related_ocr_text(
            previous, text, len(os.path.commonprefix([previous, text]))
        )

    def _clear_pending_dialog(self) -> None:
        self.pending_character = None
        self.pending_line_id = None
        self.pending_history.clear()

    @staticmethod
    def _comparison_key(text: str) -> str:
        if is_symbol_only_text(text):
            return f"symbols:{symbol_text_key(text)}"
        key = "".join(
            character.casefold()
            for character in normalize("NFKD", text)
            if character.isalnum()
        )
        return key or text.strip()

    def _start_dialog(self, character: str, text: str, now: float) -> None:
        self._clear_dialog()
        self.character = character
        self.latest_text = text
        self.last_change_at = now
        self.last_stable_change_at = now
        self.history.append(text)

    def _clear_dialog(self) -> None:
        self.generation += 1
        self.character = None
        self.latest_text = ""
        self.committed_text = ""
        self.conflicting_observation = False
        self.observation_missing = False
        self.transition_expected = False
        self.last_change_at = 0.0
        self.stable_text = ""
        self.last_stable_change_at = None
        self.history.clear()
        self.next_chunk_ordinal = 1
        self.silent_event_id = None
        self.canonical_line_id = None
        self.early_dialogue_prefix = None
        self._clear_pending_dialog()

    def _emit(self, stable_text: str, *, flush: bool) -> list[SpeechChunk]:
        whole_dialogue = self.complete_dialogue_only or self.preserve_full_dialogue
        if whole_dialogue and not flush:
            self.admission_reason = "waiting-boundary"
            return []
        if self.committed_text and self._comparison_key(
            stable_text
        ) == self._comparison_key(self.committed_text):
            self.admission_reason = "unchanged"
            return []
        if not stable_text.startswith(self.committed_text):
            self.conflicting_observation = True
            self.admission_reason = "committed-conflict"
            return []
        if len(stable_text) <= len(self.committed_text):
            self.admission_reason = "unchanged"
            return []

        unspoken_text = stable_text[len(self.committed_text) :]
        boundary = len(unspoken_text) if flush else self._find_boundary(unspoken_text)
        if boundary == 0:
            self.admission_reason = "waiting-boundary"
            return []

        text = unspoken_text[:boundary].strip()
        symbols_only = is_symbol_only_text(text)
        if (
            text
            and not symbols_only
            and not any(character.isalnum() for character in text)
        ):
            self.admission_reason = "unrecognized"
            return []
        self.committed_text += unspoken_text[:boundary]
        if not text or symbols_only:
            self.admission_reason = "silent"
            return []

        sentences = [text] if whole_dialogue else self._split_sentences(text)
        chunks = []
        for sentence in sentences:
            if not any(character.isalnum() for character in sentence):
                continue
            chunks.append(
                SpeechChunk(
                    self.generation,
                    self.character or "Narrator",
                    sentence,
                    ordinal=self.next_chunk_ordinal,
                    first_observed_at=self._first_observed_at(
                        self.character or "Narrator", sentence
                    ),
                )
            )
            self.next_chunk_ordinal += 1
        self.admission_reason = "emitted" if chunks else "silent"
        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        sentences = []
        start = 0
        for next_position in _punctuation_boundaries(text, ".!?"):
            sentence = text[start:next_position].strip()
            if sentence:
                sentences.append(sentence)
            start = next_position
        remainder = text[start:].strip()
        if remainder:
            sentences.append(remainder)
        return sentences

    def _find_boundary(self, text: str) -> int:
        sentence_boundary = self._last_punctuation_boundary(text, ".!?")
        if sentence_boundary:
            return sentence_boundary

        # Short clause fragments make XTTS try to continue from a comma or
        # semicolon and can produce buzzing, repeated syllables, or unstable
        # prosody. Live reading therefore waits for a complete sentence or an
        # idle flush by default. The old clause behavior remains opt-in for
        # integrations that explicitly prioritize latency over voice quality.
        if self.complete_sentences_only:
            return 0

        if len(text.strip()) < self.min_chunk_characters:
            return 0
        return self._last_punctuation_boundary(text, ",;:")

    @staticmethod
    def _last_punctuation_boundary(text: str, punctuation: str) -> int:
        return max(_punctuation_boundaries(text, punctuation), default=0)
