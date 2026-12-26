"""Own live auto-advance decisions, input and confirmation on the reader's lock."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.confirmation import AdvanceConfirmation
from vntts.reading.advance.readiness import AdvanceReadiness
from vntts.reading.advance.request import (
    AdvanceRequest,
    AutoAdvanceAttempt,
    FrameRequest,
)
from vntts.reading.advance.retry import AdvanceRetry
from vntts.reading.advance.sender import AdvanceSender
from vntts.reading.advance.timers import AdvanceTimers
from vntts.reading.frames import FrameSnapshot
from vntts.reading.limits import (
    nonnegative_seconds,
    thread_seconds,
)

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.live_ocr.contracts import RecognizedDialog
    from vntts.reading.speech_queue.requests import SpeechBatch
    from vntts.reading.tracking import IncrementalDialogTracker


class LiveAdvance:
    """One reader's input lifecycle. Only fresh OCR can authorize visible input."""

    def __init__(
        self,
        reader: LiveDialogReader,
        *,
        callback: Callable[[], object] | None,
        require_visible: bool,
        delay_seconds: float,
        confirmation_timeout_seconds: float,
        terminal_timeout_seconds: float,
        state_changed: Callable[[str, int, int], None] | None,
    ) -> None:
        self._reader = reader
        self.callback = callback
        self.require_visible = bool(require_visible)
        self.delay_seconds = delay_seconds
        self.timers = AdvanceTimers()
        self.confirmation = AdvanceConfirmation(
            reader,
            self.timers,
            confirmation_timeout_seconds=confirmation_timeout_seconds,
            terminal_timeout_seconds=terminal_timeout_seconds,
        )
        self.state_changed = state_changed or (
            lambda _state, _generation, _attempt: None
        )
        self.ready_generation: int | None = None
        self.last_dispatched_generation: int | None = None
        self.confirmed_origin_generation: int | None = None
        self.failed_generation: int | None = None
        self.blocked_generation: int | None = None
        self.block_reason: str | None = None
        self.readiness = AdvanceReadiness(reader)
        self.sender = AdvanceSender(reader)
        self._waits: set[str] = set()
        self.frame_request: FrameRequest | None = None
        self.input_origin = "automatic"
        self._last_dispatch: tuple[int, str] | None = None

    @property
    def delay_seconds(self) -> float:
        return self._delay_seconds

    @delay_seconds.setter
    def delay_seconds(self, value: float) -> None:
        name = "auto_advance_delay_seconds"
        self._delay_seconds = thread_seconds(nonnegative_seconds(value, name), name)

    @property
    def pending_generation(self) -> int | None:
        pending = self.confirmation.pending
        return pending.generation if pending is not None else None

    def dispatch_id_locked(self, generation: int) -> str | None:
        last = self._last_dispatch
        return last[1] if last is not None and last[0] == generation else None

    def cancel_locked(self, *, pause: bool = False) -> None:
        """Revoke permission to send. Pause still needs an in-flight receipt."""
        self.confirmation.discard_retry_locked()
        self.frame_request = None
        if not pause:
            self.sender.current = None
        self.input_origin = "automatic"
        self.timers.cancel_locked()

    def resume(self) -> None:
        with self._reader.state_lock:
            # Until the receipt arrives we don't know which attempt to monitor.
            if self.sender.current is not None:
                return
            timer = self.confirmation.resume_locked()
        if timer is not None:
            timer.start()
        else:
            self.maybe_schedule()

    def stop_locked(self) -> None:
        self.confirmation.pending = None
        self._waits.clear()
        self.cancel_locked()

    def clear_locked(self) -> None:
        self.confirmed_origin_generation = None
        self.blocked_generation = None
        self.block_reason = None
        self.stop_locked()

    def restart_locked(self) -> None:
        self.ready_generation = None
        self.last_dispatched_generation = None
        self._last_dispatch = None
        self.failed_generation = None
        self.sender.click_rechecked = False
        self.clear_locked()

    def set_callback(self, callback: Callable[[], object] | None) -> bool:
        with self._reader.state_lock:
            changed = callback != self.callback
            self.callback = callback
            if callback is None:
                self.failed_generation = None
                self.last_dispatched_generation = None
                self.confirmed_origin_generation = None
                self.stop_locked()
                return False
            if changed:
                self.confirmation.discard_retry_locked()
                if self.sender.current is not None:
                    # The callback can be on either side of the native press.
                    # Revoke permission to send, but still accept its receipt.
                    self.sender.current.sender_replaced = True
                    return True
                if self.confirmation.pending is None:
                    self.cancel_locked()
        self.maybe_schedule()
        return True

    def explicit_line_locked(self, generation: int, block_reason: str | None) -> None:
        self.confirmed_origin_generation = None
        if block_reason is not None:
            self.blocked_generation = generation
            self.block_reason = block_reason

    def block_layout_locked(self, generation: int) -> None:
        reader = self._reader
        if reader.reading_session is not None:
            reader.reading_session.block_advance(
                generation, current=generation == reader.active_generation
            )

    def block_generation(self, generation: int, reason: object) -> bool:
        with self._reader.state_lock:
            self.block_layout_locked(generation)
            if generation != self._reader.active_generation:
                return False
            self.cancel_locked()
            self.blocked_generation = generation
            self.block_reason = str(reason).strip() or None
        return True

    def confirm_pending(self) -> bool:
        """Confirm a sent input from cursor-owned visual evidence."""
        with ExitStack() as reports, self._reader.state_lock:
            pending = self.confirmation.pending
            if pending is None:
                return False
            self.cancel_locked()
            self.confirmation.confirm_locked(reports)
        return True

    def generation_changed_locked(self, previous: int, reports: ExitStack) -> None:
        self.confirmed_origin_generation = None
        self.failed_generation = None
        self.sender.click_rechecked = False
        self._waits.clear()
        self.ready_generation = None
        self.blocked_generation = None
        self.block_reason = None
        pending = self.confirmation.pending
        if pending is not None and pending.requires_cursor_confirmation:
            # Layout trackers can change before the cursor identifies a successor.
            # Keep the confirmation deadline without repeating the original key.
            self.confirmation.discard_retry_locked()
            return
        if pending is not None and pending.generation == previous:
            self.confirmed_origin_generation = previous
            self.confirmation.confirm_locked(reports)
        self.cancel_locked()

    def invalidate_route_locked(self) -> None:
        self.ready_generation = None
        # A noisy frame can revoke an unsent request. A sent key still needs
        # its confirmation deadline even when this route no longer matches.
        if self.confirmation.pending is None:
            self.cancel_locked()
        else:
            self.confirmation.discard_retry_locked()

    def awaiting_dialogue_locked(self) -> bool:
        return self.confirmation.pending is not None or (
            self.last_dispatched_generation == self._reader.active_generation
            and self.failed_generation == self._reader.active_generation
        )

    def observe_frame(
        self,
        snapshot: FrameSnapshot,
        *,
        retry: AdvanceRetry | None,
        dialog: RecognizedDialog | None,
    ) -> bool:
        """Dispatch a mature request or keep collecting evidence for one retry."""
        reader = self._reader
        with ExitStack() as reports, reader.state_lock:
            if not snapshot.same_capture(reader.frames.latest):
                return False
            prior = self.frame_request
            if (
                prior is not None
                and snapshot.captured_at is not None
                and snapshot.captured_at >= prior.requested_at
            ):
                generation = prior.generation
                retry = None
            elif (
                retry is not None
                and self.confirmation.retry is retry
                and retry.matches(snapshot, dialog)
            ):
                if not retry.observe(snapshot.frame, snapshot.captured_at):
                    return True
                generation = reader.active_generation
                dialog = None
            else:
                return False
            # No unlocked gap between accepting this OCR and binding its frame.
            request = self.readiness.begin_locked(
                reports, generation, self.timers.serial, retry
            )
        self._send_if_ready(request, dialog)
        return False

    def update_ready(
        self,
        tracker: IncrementalDialogTracker,
        *,
        batch: SpeechBatch | None = None,
    ) -> None:
        reader = self._reader
        with reader.state_lock:
            generation = reader.active_generation
            if batch is not None and (
                batch.generation != generation or not batch.is_current_locked(reader)
            ):
                return
            self.ready_generation = (
                generation if self.readiness.tracker_ready_locked(tracker) else None
            )
            if self.ready_generation is None and self.confirmation.pending is None:
                self.cancel_locked()
        self.maybe_schedule()

    def _can_request_locked(self, generation: int) -> bool:
        # A delay can expire during uncertain OCR. The input itself still needs
        # a fresh, accepted observation in can_dispatch_locked.
        return (
            self.ready_generation == generation
            and self.sender.current is None
            and self.confirmation.pending is None
            and self.frame_request is None
            and self.readiness.eligible_locked(generation)
        )

    def maybe_schedule(self) -> None:
        reader = self._reader
        with ExitStack() as reports, reader.state_lock:
            generation = reader.active_generation
            if self.callback is None:
                return
            if (
                self.timers.current is not None
                or reader.frames.uncertain
                or not self._can_request_locked(generation)
            ):
                reader.pipeline.advance.withheld_locked(
                    reports, generation, "schedule-precondition"
                )
                return
            timer = self.timers.arm_locked(self.delay_seconds, self.request, generation)
        timer.start()

    def request(
        self,
        generation: int,
        timer_serial: int | None = None,
        *,
        input_origin: str = "automatic",
    ) -> None:
        reader = self._reader
        if input_origin not in {"automatic", "user-diagnostic"}:
            raise ValueError("Unknown input diagnostic origin")
        if not self.require_visible:
            if input_origin != "automatic":
                return
            if timer_serial is not None:
                with reader.state_lock:
                    self.timers.consume_locked(timer_serial)
            self.dispatch(generation, timer_serial)
            return
        with reader.pause_condition:
            # A refused diagnostic may refer to a still-live automatic timer.
            if input_origin == "automatic" and timer_serial is not None:
                if not self.timers.consume_locked(timer_serial):
                    return
            elif not self.timers.matches_locked(timer_serial):
                return
            if (
                (input_origin == "user-diagnostic" and generation <= 0)
                or self.last_dispatched_generation == generation
                or not self._can_request_locked(generation)
            ):
                return
            if input_origin == "user-diagnostic" or self.timers.current is not None:
                self.timers.cancel_locked()
            self.input_origin = input_origin
            self.frame_request = FrameRequest(
                generation, monotonic(), reader.frames.routed.frame
            )
            reader.pause_condition.notify_all()

    def dispatch(
        self,
        generation: int,
        timer_serial: int | None = None,
        *,
        dialog: RecognizedDialog | None = None,
    ) -> None:
        # Only observe_frame can authorize a retry from two fresh captures.
        with ExitStack() as reports, self._reader.state_lock:
            request = self.readiness.begin_locked(
                reports, generation, timer_serial, None
            )
        self._send_if_ready(request, dialog)

    def _send_if_ready(
        self, request: AdvanceRequest | None, dialog: RecognizedDialog | None
    ) -> None:
        if request is not None and self.readiness.check(request):
            self.sender.send(request, dialog)

    def sent(
        self,
        request: AdvanceRequest,
        receipt: AutoAdvanceAttempt,
        dialog: RecognizedDialog | None,
    ) -> None:
        reader = self._reader
        generation, retry = request.generation, request.retry
        dispatch_id = receipt.dispatch_id
        with reader.state_lock:
            awaiting_receipt = self.sender.current is request
            if awaiting_receipt:
                self.sender.current = None
            if not request.owns_dialogue_locked():
                return
            self.last_dispatched_generation = generation
            # Pause invalidates permission to send, not a key already sent.
            # Only the original sender may resume monitoring after that barrier.
            current = request.current_locked()
            if not current and not awaiting_receipt:
                return
            self._waits.clear()
            attempt = 2 if retry is not None else 1
            self._last_dispatch = (
                (generation, dispatch_id) if dispatch_id is not None else None
            )
            self.frame_request = None
            dispatched_at = monotonic()
            timer = self.confirmation.begin_locked(
                generation,
                attempt,
                requires_cursor_confirmation=receipt.requires_cursor_confirmation,
                retry=AdvanceRetry.for_input(
                    request,
                    receipt,
                    dialog,
                    automatic=current
                    and not reader.paused
                    and self.input_origin == "automatic",
                ),
                dispatched_at=dispatched_at,
            )
            if timer is None:
                return
            report = reader.pipeline.event_locked(
                "key-dispatch",
                generation,
                dispatched_at,
                attempt=attempt,
                routed_frame_equivalent=request.routed_frame_equivalent,
                frame_equivalence_ms=request.frame_equivalence_ms,
            )
            notify = self.state_report_locked("dispatched", generation, attempt)
        report()
        notify()
        timer.start()

    def wait_locked(
        self,
        reports: ExitStack,
        generation: int,
        state: str,
        reason: str,
        *,
        focused: bool | None = None,
        timer_serial: int | None = None,
    ) -> None:
        """Notify once per dialogue, then reconsider readiness after releasing the lock."""
        reports.callback(self.maybe_schedule)
        if state not in self._waits:
            self._waits.add(state)
            reports.callback(self.state_report_locked(state, generation, 0))
        self._reader.pipeline.advance.withheld_locked(
            reports, generation, reason, focused=focused, timer_serial=timer_serial
        )

    def state_report_locked(
        self, state: str, generation: int, attempt: int
    ) -> Callable[[], None]:
        """A pipeline listener can replace the line before the status is delivered."""
        reader = self._reader
        # Confirmation refers to the previous line. Bind the line active when
        # the decision was made, independently of the reported generation.
        # Already admitted audio can still fail after capture stops.
        allow_stopped = state == "preparation-failed"
        scope = reader.notices.scope_locked(allow_stopped=allow_stopped)

        def report() -> None:
            with reader.state_lock:
                if scope is None or scope != reader.notices.scope_locked(
                    allow_stopped=allow_stopped
                ):
                    return
            try:
                self.state_changed(state, generation, attempt)
            except Exception as error:
                reader.report_error(error)

        return report
