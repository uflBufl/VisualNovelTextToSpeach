"""Live playback commands share the reader lock with capture and the speech queue."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from vntts.audio.control import PlaybackPause
from vntts.cleanup import cleanup_on_exit
from vntts.reading.tracking import SpeechChunk

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader


@dataclass(frozen=True, slots=True, eq=False)
class ReplayState:
    """Identity changes even if output fails and recovers during one admission."""

    interrupted: SpeechChunk | None = None
    # The playing chunk may precede the generation visible when output failed.
    generation: int = 0


class _EmergencyStop(Enum):
    REQUESTED = auto()
    DRAINING = auto()
    FINISHED = auto()


class PlaybackControls:
    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self.pause = PlaybackPause()
        self._replay = ReplayState()
        self._stop: _EmergencyStop | None = None

    @property
    def emergency_stopped(self) -> bool:
        return self._stop is not None

    @property
    def stop_pending(self) -> bool:
        return self._stop in (_EmergencyStop.REQUESTED, _EmergencyStop.DRAINING)

    def restart_locked(self, *, paused: bool) -> None:
        self._stop = None
        self._replay = ReplayState()
        self.pause = PlaybackPause()
        if paused:
            self.pause.set_paused(True)

    def request_emergency_stop(self, *, reuse: bool = False) -> bool:
        """Revoke playback immediately, leaving native audio paused until cleanup."""
        reader = self._reader
        with reader.pause_condition:
            was_running = reader.is_running
            # Only the UI coordinator knows whether a finished drain is being reused.
            if self._stop is not _EmergencyStop.DRAINING and not (
                reuse and self._stop is _EmergencyStop.FINISHED
            ):
                self._stop = _EmergencyStop.REQUESTED
            reader.workers.request_stop()
            return was_running

    def emergency_stop(self) -> bool:
        reader = self._reader
        with ExitStack() as cleanup:
            with reader.state_lock:
                # A backend stop can synchronously ask us to stop again. Only
                # the outer cleanup owns release of the native pause.
                if self._stop is _EmergencyStop.DRAINING:
                    return False
                was_running = self.request_emergency_stop()
                self._stop = _EmergencyStop.DRAINING
                cleanup.enter_context(
                    cleanup_on_exit(
                        self._finish_stop, description="Reader waiter release"
                    )
                )
                report = reader.pipeline.event_locked(
                    "reading-control", reader.active_generation, action="emergency-stop"
                )
            cleared = reader.clear_queue(reason="emergency-stop")
        report()
        return was_running or cleared

    def _finish_stop(self) -> None:
        with self._reader.pause_condition:
            self._stop = _EmergencyStop.FINISHED
            self.release_waiters_locked()

    def resume_after_emergency(self) -> bool:
        with self._reader.state_lock:
            if (
                self._stop is not _EmergencyStop.FINISHED
                or self._reader.is_shutting_down
            ):
                return False
            self._stop = None
            return True

    def release_waiters_locked(self) -> None:
        # Waking workers to observe cancellation must never resume buffered PCM.
        if not self.stop_pending:
            self._replay = ReplayState()
            self.pause.set_paused(False)
        self._reader.pause_condition.notify_all()

    def resume(
        self,
        output_available: Callable[[], bool],
        *,
        interrupted_only: bool,
        on_unavailable: Callable[[], None] | None = None,
    ) -> bool:
        """Check the device outside the lock, then resume only the intended pause."""
        with self._reader.state_lock:
            if not self._reader.paused or self.emergency_stopped:
                return False
            state = self.replay_state_locked()
            if interrupted_only and state.interrupted is None:
                return False
        if output_available():
            return self.change_pause(resume=state)
        # A device probe can outlive the pause just as a successful resume can.
        with self._reader.state_lock:
            if (
                not self._reader.paused
                or self.emergency_stopped
                or self.replay_state_locked() is not state
            ):
                return False
        if on_unavailable is not None:
            on_unavailable()
        return False

    def change_pause(
        self, *, resume: ReplayState | None = None, pause_only: bool = False
    ) -> bool:
        """Return whether the command was accepted. The reader exposes the paused state."""
        reader = self._reader
        with reader.pause_condition:
            if self.emergency_stopped or reader.is_shutting_down:
                return False
            # An output interruption may have paused playback since the key
            # was pressed. A pause request must never bypass the device probe.
            if pause_only and reader.paused:
                return False
            state = self.replay_state_locked()
            if resume is not None and (state is not resume or not reader.paused):
                return False
            pausing = not reader.paused
            replay = None
            if pausing:
                self._pause_locked()
            elif state.interrupted is not None:
                replay = self._replay_locked(state.interrupted, resume=True)
            else:
                self.release_waiters_locked()
            report = reader.pipeline.event_locked(
                "reading-control",
                reader.active_generation,
                action="pause" if pausing else "resume",
            )
        # Admission can enter navigation. An interrupted line resumes only
        # when the queue accepts it at the head with the same replay state.
        if (
            replay is not None
            and reader.speech.admit(replay, replay_state=state) is None
        ):
            return False
        reader.speech.dispatch()
        if not reader.paused:
            reader.advance.resume()
        report()
        return True

    def _pause_locked(self, interrupted: SpeechChunk | None = None) -> None:
        reader = self._reader
        self._replay = ReplayState(interrupted, reader.active_generation)
        self.pause.set_paused(True)
        if interrupted is None:
            reader.notices.interrupt_locked(pause=True)
        reader.frames.invalidate_locked()
        reader.advance.cancel_locked(pause=True)
        reader.pause_condition.notify_all()

    def mark_output_interrupted(self, chunk: SpeechChunk) -> bool:
        reader = self._reader
        with reader.pause_condition:
            if (
                (
                    chunk.generation != reader.active_generation
                    and reader.playback.current is not chunk
                )
                or (reader.stop_event.is_set() and not chunk.one_shot)
                or not reader.playback.is_allowed_locked(chunk)
            ):
                return False
            self._pause_locked(chunk)
            return True

    def discard_interruption_locked(self) -> None:
        self._replay = ReplayState()

    def replay_state_locked(self) -> ReplayState:
        reader = self._reader
        chunk = self._replay.interrupted
        if chunk is not None and (
            self._replay.generation != reader.active_generation
            or chunk.run_id not in (None, reader.run_id)
            or reader.suppressed_generation == reader.active_generation
            or chunk.attempt in reader.speech.cancelled
            or self.emergency_stopped
            or reader.is_shutting_down
            or (reader.stop_event.is_set() and not chunk.one_shot)
        ):
            self.discard_interruption_locked()
        return self._replay

    def admit_replay_locked(self, state: ReplayState) -> bool:
        if self.replay_state_locked() is not state:
            return False
        if state.interrupted is not None:
            self.release_waiters_locked()
        return True

    def repeat_last(self) -> bool:
        reader = self._reader
        with reader.state_lock:
            chunk = reader.playback.last_dispatched
            state = self.replay_state_locked()
            if chunk is None or state.interrupted is not None:
                return False
            replay = self._replay_locked(chunk)
        if reader.speech.admit(replay, replay_state=state) is None:
            return False
        reader.speech.dispatch()
        return True

    def _replay_locked(
        self, chunk: SpeechChunk, *, resume: bool = False
    ) -> SpeechChunk:
        return SpeechChunk(
            self._reader.active_generation,
            chunk.character,
            chunk.text,
            run_id=self._reader.run_id,
            line_id=chunk.line_id,
            capture_id=chunk.capture_id,
            explicit_replay=True,
            resumed_part=chunk.dialogue_part if resume else None,
            prepared_audio=chunk.prepared_audio,
            one_shot=chunk.one_shot,
            anecdote=chunk.anecdote,
            screen_page=chunk.screen_page,
        )

    def skip_current(self) -> bool:
        reader = self._reader
        with ExitStack() as cleanup, reader.pause_condition:
            current = reader.playback.current
            if current is None:
                return False
            reader.speech.cancel_locked(current, cleanup)
            reader.speech.interrupt_locked(cleanup)
            return True
