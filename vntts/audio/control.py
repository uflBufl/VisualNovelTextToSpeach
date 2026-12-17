"""Pause timing, interruption and ownership of the first PCM write."""

from collections.abc import Callable
from contextvars import ContextVar
from threading import Lock
from time import monotonic


class AudioDeviceChangedError(RuntimeError):
    """The selected output changed before this playback finished."""


class AudioStreamStoppedError(RuntimeError):
    """The native output stopped before it finished submitting PCM."""


class PlaybackPause:
    """Keep one playback's pause state and deadlines independent of other outputs."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.paused_at: float | None = None
        self.paused_seconds = 0.0

    def set_paused(self, paused: bool) -> None:
        with self.lock:
            now = monotonic()
            if paused and self.paused_at is None:
                self.paused_at = now
            elif not paused and self.paused_at is not None:
                self.paused_seconds += now - self.paused_at
                self.paused_at = None

    def is_paused(self) -> bool:
        with self.lock:
            return self.paused_at is not None

    def active_time(self) -> float:
        with self.lock:
            now = monotonic()
            return (
                self.paused_at if self.paused_at is not None else now
            ) - self.paused_seconds


playback_pause_context: ContextVar[PlaybackPause | None] = ContextVar(
    "playback_pause_context", default=None
)

# Optional lifetime check for audio that can expire even after the last write.
stream_guard_context: ContextVar[Callable[[], bool] | None] = ContextVar(
    "stream_guard_context", default=None
)


class PcmAdmissionRejected(RuntimeError):
    """The playback owner was replaced before its first PCM admission."""


class PcmAdmission:
    """Claim one playback authority across its streams and copied contexts."""

    def __init__(self, claim: Callable[[], bool]) -> None:
        self.claim = claim
        self.lock = Lock()
        self.admitted: bool | None = None

    def admit(self) -> None:
        with self.lock:
            if self.admitted is None:
                self.admitted = bool(self.claim())
            if not self.admitted:
                raise PcmAdmissionRejected("Playback replaced before first PCM")


pcm_admission_context: ContextVar[PcmAdmission | None] = ContextVar(
    "pcm_admission_context", default=None
)
