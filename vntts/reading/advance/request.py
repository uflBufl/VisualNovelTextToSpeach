"""Keep the identity of an input request across the unlocked navigation callback."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.reading.frames import Frame, FrameContext
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.live_ocr.contracts import RecognizedDialog


@dataclass(frozen=True)
class AutoAdvanceAttempt:
    """Typed callback result so a safe wait is not mistaken for a hard block."""

    dispatched: bool
    reason: str
    dispatch_id: str | None = None
    retry: Callable[[], object] | None = field(default=None, compare=False, repr=False)
    requires_cursor_confirmation: bool = False
    retryable_before_dispatch: bool = False

    def __bool__(self) -> bool:
        return self.dispatched


@dataclass(frozen=True, slots=True)
class FrameRequest:
    """An unsent advance waiting for OCR of a frame captured after the delay."""

    generation: int
    requested_at: float
    frame: Frame | None


@dataclass
class AdvanceRetry:
    """One opportunity to repeat an input for the original visible line."""

    callback: Callable[[], object]
    dialog: RecognizedDialog
    owner: str | None
    capture_context: tuple[object, ...]
    after: float | None = None
    first_frame: Frame | None = None
    first_source: float | None = None

    @staticmethod
    def context(frame: Frame) -> tuple[object, ...]:
        provenance = getattr(frame, "provenance", None)
        return tuple(
            getattr(provenance, name, None)
            for name in (
                "run_id",
                "session_id",
                "window_id",
                "owner_pid",
                "layout_epoch",
            )
        )

    def observe(self, frame: Frame, captured_at: float | None) -> bool:
        # A capture request can return a cached frame, even with a new capture ID.
        if self.after is None or captured_at is None or captured_at <= self.after:
            return False
        provenance = getattr(frame, "provenance", None)
        source = getattr(provenance, "source_monotonic", None)
        if source is None:
            source = getattr(provenance, "acquired_monotonic", None)
        if source is None:
            source = captured_at
        uncertainty = getattr(provenance, "clock_uncertainty_ms", None) or 0
        if source - uncertainty / 1000 <= self.after:
            return False
        if self.first_source is None:
            self.first_frame = frame
            self.first_source = source
            return False
        previous = getattr(self.first_frame, "provenance", None)
        previous_sequence = getattr(previous, "frame_sequence", None)
        sequence = getattr(provenance, "frame_sequence", None)
        if source <= self.first_source or frame is self.first_frame:
            return False
        if previous_sequence is None or sequence is None:
            return sequence is previous_sequence
        return bool(sequence > previous_sequence)


@dataclass(slots=True, eq=False)
class AdvanceRequest:
    """Evidence accepted before leaving the reader lock for an input callback."""

    reader: "LiveDialogReader"
    generation: int
    frames: FrameContext
    queue_epoch: int
    serial: int
    owner: str | None
    retry: AdvanceRetry | None
    sender_replaced: bool = False

    def invoke(self, callback: Callable[[], object]) -> object:
        """Carry the checked frame into the synchronous navigation callback."""
        token = _advance_request.set(self)
        try:
            return callback()
        finally:
            _advance_request.reset(token)

    def owns_dialogue_locked(self) -> bool:
        reader = self.reader
        return (
            reader.run_id == self.frames.run_id
            and reader.active_generation == self.generation
            and reader.speech.epoch == self.queue_epoch
            and not reader.stop_event.is_set()
            and not reader.is_shutting_down
            and not reader.emergency_stopped
            and reader.advance.callback is not None
        )

    def current_locked(self) -> bool:
        return (
            self.owns_dialogue_locked()
            and self.serial == self.reader.advance.timer_serial
        )

    def can_send_locked(self) -> bool:
        reader = self.reader
        return (
            not self.sender_replaced
            and self.current_locked()
            and self.frames.is_current_locked(reader)
            and reader.advance.can_dispatch_locked(self.generation, self.retry)
        )


# Input callbacks can enter navigation, which takes the cursor lock before the
# reader lock. Carry the original request across that unlocked handoff.
_advance_request: ContextVar[AdvanceRequest | None] = ContextVar(
    "advance_request", default=None
)


def advance_request_current_locked(
    reader: "LiveDialogReader | None", event_id: str | None = None
) -> bool:
    request = _advance_request.get()
    return request is None or (
        request.reader is reader
        and (event_id is None or request.owner is None or request.owner == event_id)
        and request.can_send_locked()
    )
