"""Keep the identity of an input request across the unlocked navigation callback."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.reading.advance.retry import AdvanceRetry
    from vntts.reading.frames import Frame, FrameContext
    from vntts.reading.live import LiveDialogReader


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


@dataclass(slots=True, eq=False)
class AdvanceRequest:
    """Evidence accepted before leaving the reader lock for an input callback."""

    reader: "LiveDialogReader"
    generation: int
    frames: FrameContext
    queue_epoch: int
    serial: int
    retry: AdvanceRetry | None
    anchor: Frame | None
    owner: str | None = None
    routed_frame_equivalent: bool = False
    frame_equivalence_ms: float = 0.0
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
            and self.serial == self.reader.advance.timers.serial
        )

    def can_send_locked(self) -> bool:
        reader = self.reader
        return (
            not self.sender_replaced
            and self.current_locked()
            and self.frames.is_current_locked(reader)
            and reader.advance.readiness.can_dispatch_locked(
                self.generation, self.retry
            )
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
