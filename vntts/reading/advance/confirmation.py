"""Track the visible result of a sent input without sending another one."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING

from vntts.dialog import ocr_texts_equivalent
from vntts.reading.limits import finite_seconds, positive_wait_seconds, thread_seconds

if TYPE_CHECKING:
    from threading import Timer

    from vntts.reading.advance.retry import AdvanceRetry
    from vntts.reading.advance.timers import AdvanceTimers
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.live_ocr.contracts import Observation


@dataclass(frozen=True, slots=True)
class Confirmation:
    state: str | None
    next_delay: float | None
    allow_retry: bool = False


@dataclass(slots=True)
class PendingAdvance:
    """One sent input, including its original dialogue and any visible progress."""

    generation: int
    attempt: int = 1
    requires_cursor_confirmation: bool = False
    origin: Observation | None = None
    text: str = ""
    progress_at: float | None = None
    typing: bool = False
    hidden: bool = False
    dispatched_at: float = field(default_factory=monotonic)
    retry: AdvanceRetry | None = None

    def observe_text(self, character: str | None, text: str, now: float) -> None:
        if not text:
            return
        # Compare with the line that received input. Later observations can be
        # tentative OCR results the tracker subsequently discards.
        if self.origin is not None and (
            ocr_texts_equivalent(character or "", self.origin[0] or "")
            and ocr_texts_equivalent(text, self.origin[1], punctuation_fallback=True)
        ):
            self.text = ""
            self.progress_at = None
            self.typing = False
            self.hidden = False
            return
        self.typing = bool(
            self.text and text.startswith(self.text) and len(text) > len(self.text)
        )
        if text != self.text:
            self.progress_at = now
        self.text = text

    def check(
        self,
        *,
        now: float,
        terminal: bool,
        hidden: bool,
        returning_frame: bool,
        interval: float,
        timeout: float,
    ) -> Confirmation:
        """Wait for a returning frame or progressing text before reporting a miss."""
        returning = self.hidden and returning_frame
        report_hidden = hidden and not self.hidden
        self.hidden = hidden
        remaining = timeout - interval
        if hidden or returning:
            # A puzzle can hide the dialogue. On return give OCR one interval.
            return Confirmation(
                "dialogue-hidden" if report_hidden else None,
                interval if terminal or returning else remaining,
            )
        if self.text and (self.progress_at is None or now - self.progress_at < timeout):
            return Confirmation(
                "typing" if self.typing else "recognition-wait", interval
            )
        if not terminal:
            return Confirmation("waiting", remaining, allow_retry=not self.text)
        return Confirmation("successor-unavailable" if self.text else "failed", None)


class AdvanceConfirmation:
    """Observe one sent input. Its deadlines can enable a retry but never send it."""

    def __init__(
        self,
        reader: LiveDialogReader,
        timers: AdvanceTimers,
        *,
        confirmation_timeout_seconds: float,
        terminal_timeout_seconds: float,
    ) -> None:
        self._reader = reader
        self._timers = timers
        self.pending: PendingAdvance | None = None
        self.interval_seconds = positive_wait_seconds(
            confirmation_timeout_seconds, "auto_advance_confirmation_timeout_seconds"
        )
        self.terminal_timeout_seconds = finite_seconds(
            terminal_timeout_seconds, "auto_advance_terminal_timeout_seconds"
        )
        if self.terminal_timeout_seconds <= self.interval_seconds:
            raise ValueError(
                "auto_advance_terminal_timeout_seconds must be greater than "
                "auto_advance_confirmation_timeout_seconds"
            )
        thread_seconds(
            self.terminal_timeout_seconds - self.interval_seconds,
            "auto_advance_terminal_timeout_seconds",
        )

    @property
    def retry(self) -> AdvanceRetry | None:
        return None if self.pending is None else self.pending.retry

    def begin_locked(
        self,
        generation: int,
        attempt: int,
        *,
        requires_cursor_confirmation: bool,
        retry: AdvanceRetry | None,
        dispatched_at: float,
    ) -> Timer | None:
        reader = self._reader
        self.pending = PendingAdvance(
            generation,
            attempt,
            requires_cursor_confirmation=requires_cursor_confirmation,
            origin=reader.last_observation,
            retry=retry,
            dispatched_at=dispatched_at,
        )
        reader.pipeline.dispatched_locked(dispatched_at)
        # Resume monitors the existing press without retrying it.
        if reader.paused:
            return None
        return self._arm_locked(self.pending)

    def confirm_locked(self, reports: ExitStack) -> None:
        pending, self.pending = self.pending, None
        assert pending is not None
        reports.callback(
            self._reader.advance.state_report_locked(
                "confirmed", pending.generation, pending.attempt
            )
        )
        reports.callback(
            self._reader.pipeline.confirmed_locked(pending.generation, pending.attempt)
        )

    def observe_text(self, character: str | None, text: str) -> None:
        with self._reader.state_lock:
            if self.pending is not None:
                self.pending.observe_text(character, text, monotonic())

    def discard_retry_locked(self, retry: AdvanceRetry | None = None) -> None:
        # A late frame cannot discard a retry created by a newer dispatch.
        pending = self.pending
        if pending is not None and (retry is None or pending.retry is retry):
            pending.retry = None

    def check_owner_locked(self, owner: str | None) -> None:
        retry = self.retry
        if retry is not None and retry.owner != owner:
            self.discard_retry_locked(retry)

    def can_retry_locked(self, generation: int, retry: AdvanceRetry) -> bool:
        pending = self.pending
        frames = self._reader.frames
        return (
            pending is not None
            and pending.retry is retry
            and pending.generation == generation
            and pending.attempt == 1
            and frames.latest.visible
            and frames.routed.same_capture(frames.latest)
            and not pending.text
            and not pending.hidden
        )

    def _current_locked(self, pending: PendingAdvance) -> bool:
        reader = self._reader
        return (
            self.pending is pending
            and (
                pending.generation == reader.active_generation
                or pending.requires_cursor_confirmation
            )
            and not reader.paused
            and not reader.stop_event.is_set()
        )

    def _confirmation_expired(
        self,
        generation: int,
        attempt: int,
        terminal: bool = False,
        timer_serial: int | None = None,
    ) -> None:
        reader = self._reader
        with reader.state_lock:
            if not self._timers.consume_locked(timer_serial):
                return
            pending = self.pending
            if (
                pending is None
                or pending.generation != generation
                or pending.attempt != attempt
                or not self._current_locked(pending)
            ):
                return
            serial = self._timers.serial
        focused = reader.capture.is_focused()
        now = monotonic()
        with ExitStack() as reports, reader.state_lock:
            # Pause and resume can replace the timer for the same attempt.
            # Commit the next deadline or timeout before releasing the lock.
            if serial != self._timers.serial or not self._current_locked(pending):
                return
            state, timer = self._resolve_locked(
                pending, terminal=terminal, focused=focused, now=now
            )
            if state is not None:
                reports.callback(
                    reader.advance.state_report_locked(state, generation, attempt)
                )
            if timer is None:
                reports.callback(
                    reader.pipeline.event_locked(
                        "auto-advance-timeout", generation, now, attempt=attempt
                    )
                )
        if timer is not None:
            timer.start()

    def _resolve_locked(
        self,
        pending: PendingAdvance,
        *,
        terminal: bool,
        focused: bool,
        now: float,
    ) -> tuple[str | None, Timer | None]:
        if not focused:
            pending.retry = None
            return None, self._arm_locked(pending, terminal=terminal)

        reader = self._reader
        result = pending.check(
            now=now,
            terminal=terminal,
            hidden=(
                not reader.frames.latest.visible
                and reader.frames.latest.captured_at is not None
                and reader.frames.latest.captured_at > pending.dispatched_at
            ),
            returning_frame=reader.frames.latest.visible and reader.frames.pending,
            interval=self.interval_seconds,
            timeout=self.terminal_timeout_seconds,
        )
        if not result.allow_retry:
            pending.retry = None
        elif pending.retry is not None:
            # Only two distinct captures after this point can authorize a retry.
            pending.retry.after = monotonic()
        if result.next_delay is None:
            if pending.requires_cursor_confirmation:
                # A terminal timeout changes the expected successor to recovery
                # even if the screen has not changed since OCR started.
                reader.frames.invalidate_locked()
            reader.advance.failed_generation = reader.active_generation
            self.pending = None
            return result.state, None
        return result.state, self._arm_locked(
            pending, delay_seconds=result.next_delay, terminal=True
        )

    def _arm_locked(
        self,
        pending: PendingAdvance,
        *,
        delay_seconds: float | None = None,
        terminal: bool = False,
    ) -> Timer:
        return self._timers.arm_locked(
            self.interval_seconds if delay_seconds is None else delay_seconds,
            self._confirmation_expired,
            pending.generation,
            pending.attempt,
            terminal,
        )

    def resume_locked(self) -> Timer | None:
        pending = self.pending
        if (
            pending is None
            or self._timers.current is not None
            or not self._current_locked(pending)
        ):
            return None
        return self._arm_locked(pending)
