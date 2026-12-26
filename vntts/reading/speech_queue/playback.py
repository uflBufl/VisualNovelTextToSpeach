"""State of a dispatched line, from queue ownership to audible output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


@dataclass(slots=True)
class _Output:
    chunk: SpeechChunk
    source: str = ""
    voice: str = ""
    line: tuple[str, str] | None = None
    game_audio: bool = False


class LivePlayback:
    """Share the reader lock with the FIFO, controls and player callbacks."""

    def __init__(
        self, reader: LiveDialogReader, state_changed: Callable[[], object] | None
    ) -> None:
        self._reader = reader
        self.state_changed = state_changed or (lambda: None)
        self.current: SpeechChunk | None = None
        self.last_dispatched: SpeechChunk | None = None
        self.last_completed: SpeechChunk | None = None
        self._output: _Output | None = None

    def restart_locked(self) -> None:
        self.current = self.last_dispatched = self.last_completed = None
        self._output = None

    def clear_locked(self) -> None:
        # Keep the repeat target until a new run, even if the FIFO is cleared.
        self.last_completed = None
        if self._reader.reading_session is not None:
            self._reader.reading_session.clear_playback()
        self._reader.controls.discard_interruption_locked()

    def forget_replaced_locked(self, chunk: SpeechChunk) -> None:
        """A withdrawn OCR reading must never return through Repeat or Resume."""
        if self.last_dispatched is chunk:
            self.last_dispatched = None
            self._reader.controls.discard_interruption_locked()
        if self.last_completed is chunk:
            self.last_completed = None

    def is_allowed_locked(self, chunk: SpeechChunk) -> bool:
        reader = self._reader
        return (
            not reader.emergency_stopped
            and not reader.is_shutting_down
            and reader.speech.owns_locked(chunk)
            and (
                not reader.speech.sealed_locked(chunk.generation)
                or self.current is chunk
                or not chunk.tracks_dialogue
            )
            and reader.suppressed_generation != chunk.generation
        )

    def is_allowed(self, chunk: SpeechChunk) -> bool:
        """Check cancellation without blocking the audio event consumer on Pause."""
        with self._reader.state_lock:
            return self.is_allowed_locked(chunk)

    def owns_output_locked(self, chunk: SpeechChunk) -> bool:
        return self.current is chunk and self.is_allowed_locked(chunk)

    def _wait_locked(self, chunk: SpeechChunk) -> bool:
        while self.is_allowed_locked(chunk):
            if not self._reader.paused:
                return True
            self._reader.pause_condition.wait()
        return False

    def wait_until_playable(self, chunk: SpeechChunk) -> bool:
        with self._reader.pause_condition:
            return self._wait_locked(chunk)

    def begin_dispatch(self, chunk: SpeechChunk) -> float | None:
        with self._reader.pause_condition:
            if not self._wait_locked(chunk):
                return None
            started = self._reader.pipeline.playback_started_locked(chunk)
            self.current = self.last_dispatched = chunk
            return started

    def end_dispatch(self, chunk: SpeechChunk, *, completed: bool) -> float:
        reader = self._reader
        with reader.pause_condition:
            # Successful output waits for Resume. Skip and cancellation can
            # revoke the line even after the player returned success.
            completed = completed and self.current is chunk and self._wait_locked(chunk)
            if self.current is chunk:
                self.current = None
            ended = reader.pipeline.playback_finished_locked(chunk, completed)
            if completed:
                self.last_completed = chunk
                if reader.reading_session is not None:
                    reader.reading_session.finish_part(chunk)
            return ended

    def _output_locked(self, chunk: SpeechChunk) -> _Output:
        if self._output is None or self._output.chunk is not chunk:
            self._output = _Output(chunk)
        return self._output

    def set_audio(self, chunk: SpeechChunk, source: str, voice: str) -> _Output | None:
        """Return the identity of this output for callbacks that can outlive it."""
        with self._reader.state_lock:
            if not self.owns_output_locked(chunk):
                return None
            output = self._output_locked(chunk)
            output.source, output.voice = source, voice
            return output

    def _notify_state(self) -> None:
        # A disconnected UI must not interrupt PCM or the job's completion.
        try:
            self.state_changed()
        except Exception as error:
            self._reader._report_worker_error(error)

    def start_output(
        self,
        chunk: SpeechChunk,
        *,
        character: str | None = None,
        text: str | None = None,
        game_audio: bool = False,
        expected: _Output | None = None,
    ) -> bool:
        """Publish the line at local audio onset or game audio dispatch."""
        with self._reader.state_lock:
            if expected is not None and expected is not self._output:
                return False
            if not self.owns_output_locked(chunk):
                return False
            output = self._output_locked(chunk)
            output.line = (
                chunk.character if character is None else character,
                chunk.text if text is None else text,
            )
            output.game_audio = game_audio
        self._notify_state()
        return True

    def finish_output(
        self, chunk: SpeechChunk, *, expected: _Output | None = None
    ) -> None:
        with self._reader.state_lock:
            output = self._output
            if output is None or output.chunk is not chunk:
                return
            if expected is not None:
                # The announcement and dialogue share a chunk. Retire the
                # announcement even if its first PCM has not been reported.
                if output is not expected:
                    return
                self._output = None
            if output.line is None:
                return
            output.line = None
        self._notify_state()

    def snapshot_locked(self, interrupted: SpeechChunk | None) -> dict[str, bool | str]:
        output = self._output
        current = self.current
        visible: SpeechChunk | None
        valid = current is None or self.is_allowed_locked(current)
        if (
            valid
            and output is not None
            and output.chunk is current
            and output.line is not None
        ):
            character, text = output.line
            speaking, game_audio = not output.game_audio, output.game_audio
            visible = current
        else:
            # During preparation, keep even a short line that finished between
            # refreshes. A cancelled dispatch must not restore previous text.
            visible = interrupted or (self.last_completed if valid else None)
            character, text = (visible.character, visible.text) if visible else ("", "")
            speaking = game_audio = False
        audio = output if output is not None and output.chunk is visible else None
        return {
            "speaking": speaking,
            "game_audio": game_audio,
            "speaking_character": character,
            "speaking_text": text,
            "audio_source": audio.source if audio else "",
            "playback_voice": audio.voice if audio else "",
        }
