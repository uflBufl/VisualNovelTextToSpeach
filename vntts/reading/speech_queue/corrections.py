"""Coordinate raw live speech, its first audible output and later OCR identity."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from contextlib import ExitStack

    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


class Correction(Enum):
    KEEP = auto()
    WAIT = auto()
    REPLACE = auto()


@dataclass(slots=True)
class _DialogueEvidence:
    """OCR needs a sole raw row for a late match, or one unambiguous identity."""

    generation: int
    count: int = 0
    single: SpeechChunk | None = None
    identified: SpeechChunk | None = None
    ambiguous: bool = False

    def add(self, chunk: SpeechChunk) -> None:
        self.count += 1
        self.single = chunk if self.count == 1 else None
        if chunk.line_id:
            self.identify(chunk)

    def identify(self, chunk: SpeechChunk) -> None:
        previous = self.identified
        if previous is not None and (
            previous.line_id != chunk.line_id
            or previous.character != chunk.character
            or previous.text != chunk.text
        ):
            self.ambiguous = True
        self.identified = chunk


class SpeechCorrections:
    """Only the live/no-match route can be withdrawn before its first PCM."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._candidate: SpeechChunk | None = None
        self._admitted_generation: int | None = None
        self._late_identity: SpeechChunk | None = None
        self._finished: _DialogueEvidence | None = None

    def restart_locked(self) -> None:
        self._candidate = None
        self._admitted_generation = None
        self._late_identity = None
        self._finished = None

    def generation_changed_locked(self) -> None:
        self._candidate = None
        origin = self._reader.advance.confirmed_origin_generation
        if self._finished is not None and self._finished.generation != origin:
            self._finished = None
        if self._late_identity is not None and self._late_identity.generation != origin:
            self._late_identity = None

    def discard_locked(self, chunk: SpeechChunk) -> None:
        if self._candidate is chunk:
            self._candidate = None
        if self._finished is not None and self._finished.single is chunk:
            self._finished = None
        if (
            self._late_identity is not None
            and self._late_identity.attempt == chunk.attempt
        ):
            self._late_identity = None

    def completed_locked(self, chunk: SpeechChunk) -> None:
        reader = self._reader
        if chunk.generation not in (
            reader.active_generation,
            reader.advance.confirmed_origin_generation,
        ):
            return
        if self._finished is None or self._finished.generation != chunk.generation:
            self._finished = _DialogueEvidence(chunk.generation)
        self._finished.add(chunk)

    def _evidence_locked(self, generation: int) -> _DialogueEvidence:
        finished = self._finished
        evidence = (
            replace(finished)
            if finished is not None and finished.generation == generation
            else _DialogueEvidence(generation)
        )
        for chunk in self._reader.speech.pending_dialogue_locked(generation):
            evidence.add(chunk)
        return evidence

    def canonical_locked(self, generation: int) -> SpeechChunk | None:
        evidence = self._evidence_locked(generation)
        late = self._late_identity
        if late is not None and late.generation == generation:
            evidence.identify(late)
        chunk = evidence.identified
        if (
            evidence.ambiguous
            or chunk is None
            or chunk.run_id != self._reader.run_id
            or chunk.attempt in self._reader.speech.cancelled
        ):
            return None
        return chunk

    def allow_replacement(self, chunk: SpeechChunk) -> bool:
        reader = self._reader
        with reader.state_lock:
            if (
                chunk.generation != reader.active_generation
                or chunk.run_id != reader.run_id
                or chunk.line_id is not None
                or chunk.explicit_replay
                or chunk.generation == self._admitted_generation
                or reader.speech.sealed_locked(chunk.generation)
                or reader.speech.accepted.get(chunk.playback_id) is not chunk
                or not reader.playback.is_allowed_locked(chunk)
                or reader.stop_event.is_set()
            ):
                return False
            self._candidate = chunk
            return True

    def claim_first_pcm(self, chunk: SpeechChunk) -> bool:
        """Dialogue and its speaker announcement share this admission."""
        reader = self._reader
        with reader.state_lock:
            if not reader.playback.owns_output_locked(chunk):
                return False
            # Older queued audio can still play while a new line is eligible.
            if not chunk.screen_page and chunk.generation == reader.active_generation:
                self._admitted_generation = chunk.generation
                self._candidate = None
            return True

    def resolve_locked(
        self, generation: int, character: str, committed_text: str, cleanup: ExitStack
    ) -> Correction:
        """OCR has established continuity. Revoke only the matching unheard job."""
        reader = self._reader
        queue = reader.speech
        if (
            generation != reader.active_generation
            or queue.sealed_locked(generation)
            or generation == reader.suppressed_generation
        ):
            return Correction.WAIT
        if generation == self._admitted_generation:
            return Correction.KEEP
        # A failed or silent playback may have left the FIFO without ever
        # sending PCM. It remains eligible until withdrawn or superseded.
        candidate = self._candidate
        if (
            candidate is not None
            and candidate.run_id == reader.run_id
            and candidate.generation == generation
            and candidate.character == character
            and candidate.text == committed_text
        ):
            reader.playback.forget_replaced_locked(candidate)
            queue.cancel_locked(candidate, cleanup)
            return Correction.REPLACE
        if queue.has_pending_raw_locked(generation, character, committed_text):
            # Do not keep a frame for later use. Wait for fresh recognition
            # after preparation qualifies the job or it starts playing.
            return Correction.WAIT
        return Correction.KEEP

    def remember_identity_locked(
        self, generation: int, character: str, text: str, line_id: str
    ) -> None:
        """Attach visual evidence without rewriting the words used for Repeat."""
        reader = self._reader
        if generation != reader.active_generation:
            return
        sole = self._evidence_locked(generation).single
        if sole is not None and sole.line_id is None and sole.character == character:
            self._late_identity = replace(sole, text=text, line_id=line_id)

    def forget_identity_locked(self) -> None:
        self._late_identity = None
