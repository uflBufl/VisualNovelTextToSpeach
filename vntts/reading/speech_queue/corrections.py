"""Coordinate raw live speech, its first audible output and later OCR identity."""

from __future__ import annotations

from dataclasses import replace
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


class SpeechCorrections:
    """Only the live/no-match route can be withdrawn before its first PCM."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self._candidate: SpeechChunk | None = None
        self._admitted_generation: int | None = None
        self._late_identity: SpeechChunk | None = None

    def restart_locked(self) -> None:
        self._candidate = None
        self._admitted_generation = None
        self._late_identity = None

    def discard_locked(self, chunk: SpeechChunk | None = None) -> None:
        if chunk is None or self._candidate is chunk:
            self._candidate = None

    def allow_replacement(self, chunk: SpeechChunk) -> bool:
        reader = self._reader
        with reader.state_lock:
            if (
                chunk.generation != reader.active_generation
                or chunk.run_id != reader.run_id
                or chunk.line_id is not None
                or chunk.explicit_replay
                or chunk.generation == self._admitted_generation
                or chunk.generation in reader.speech.sealed
                or reader.speech.accepted.get(chunk.playback_id) is not chunk
                or not reader.is_playback_current(chunk)
                or reader.stop_event.is_set()
            ):
                return False
            self._candidate = chunk
            return True

    def claim_first_pcm(self, chunk: SpeechChunk) -> bool:
        """Dialogue and its speaker announcement share this admission."""
        reader = self._reader
        with reader.state_lock:
            if reader.current_chunk is not chunk or not reader.is_playback_current(
                chunk
            ):
                return False
            # Older queued audio can still play while a new line is eligible.
            if not chunk.screen_page and chunk.generation == reader.active_generation:
                self._admitted_generation = chunk.generation
                self.discard_locked()
            return True

    def resolve_locked(
        self, generation: int, character: str, committed_text: str, cleanup: ExitStack
    ) -> Correction:
        """OCR has established continuity. Revoke only the matching unheard job."""
        reader = self._reader
        queue = reader.speech
        if (
            generation != reader.active_generation
            or generation in queue.sealed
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
            reader.controls.forget_replaced_locked(candidate)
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
        accepted = tuple(reader.speech.dialogue_locked(generation))
        if (
            len(accepted) == 1
            and accepted[0].line_id is None
            and accepted[0].character == character
        ):
            self._late_identity = replace(accepted[0], text=text, line_id=line_id)

    def forget_identity_locked(self) -> None:
        self._late_identity = None

    def identity_for_locked(self, chunk: SpeechChunk) -> SpeechChunk:
        late = self._late_identity
        return (
            late
            if late is not None and late.playback_id == chunk.playback_id
            else chunk
        )
