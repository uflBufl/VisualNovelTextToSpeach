"""Own live auto-advance decisions, input and confirmation on the reader's lock."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.confirmation import AdvanceConfirmation
from vntts.reading.advance.request import (
    AdvanceRequest,
    AutoAdvanceAttempt,
    FrameRequest,
)
from vntts.reading.advance.retry import AdvanceRetry
from vntts.reading.advance.timers import AdvanceTimers
from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.limits import (
    nonnegative_seconds,
    thread_seconds,
)
from vntts.reading.observation import observation_for
from vntts.reading_diagnostics import retain_visual_wait_frames
from vntts.support_timeline_acquisition import CONTINUATION_GATE_REASONS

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
        self._click_recheck_generation: int | None = None
        self._focus_wait_generation: int | None = None
        self._visual_wait_generation: int | None = None
        self._gate_reports: dict[str, tuple[object, int, float]] = {}
        self.frame_request: FrameRequest | None = None
        self._sending: AdvanceRequest | None = None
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
            self._sending = None
        self.input_origin = "automatic"
        self.timers.cancel_locked()

    def resume(self) -> None:
        with self._reader.state_lock:
            # Until the receipt arrives we don't know which attempt to monitor.
            if self._sending is not None:
                return
            timer = self.confirmation.resume_locked()
        if timer is not None:
            timer.start()
        else:
            self.maybe_schedule()

    def stop_locked(self) -> None:
        self.confirmation.pending = None
        self._focus_wait_generation = None
        self._visual_wait_generation = None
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
        self._click_recheck_generation = None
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
                if self._sending is not None:
                    # The callback can be on either side of the native press.
                    # Revoke permission to send, but still accept its receipt.
                    self._sending.sender_replaced = True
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
        self._click_recheck_generation = None
        self._focus_wait_generation = None
        self._visual_wait_generation = None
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
        with self._reader.state_lock:
            if not snapshot.same_capture(self._reader.frames.latest):
                return False
            request = self.frame_request
            serial = self.timers.serial
        if (
            request is not None
            and snapshot.captured_at is not None
            and snapshot.captured_at >= request.requested_at
        ):
            self.dispatch(request.generation, serial, dialog=dialog)
        elif retry is not None and retry.matches(snapshot, dialog):
            with self._reader.state_lock:
                if self.confirmation.retry is not retry:
                    return False
                if not retry.observe(snapshot.frame, snapshot.captured_at):
                    return True
                generation = self._reader.active_generation
            self.dispatch(generation, serial, retry=retry)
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
                generation
                if tracker.is_idle_complete()
                and reader._layout_navigation_allowed_locked()
                and (
                    reader.reading_session is None
                    or reader.reading_session.can_advance(
                        tracker,
                        fresh=self._fresh_layout_confirmation_locked(),
                    )
                )
                else None
            )
            if self.ready_generation is None and self.confirmation.pending is None:
                self.cancel_locked()
        self.maybe_schedule()

    def _fresh_layout_confirmation_locked(self) -> bool:
        reader = self._reader
        return bool(
            reader.frames.latest.frame is not None
            and reader.frames.routed.same_capture(reader.frames.latest)
            and reader.frames.latest.visible
            and reader.frames.latest.complete
            and not reader.frames.uncertain
        )

    def _gate_details_locked(
        self, timer_serial: int | None = None
    ) -> dict[str, object]:
        reader = self._reader
        return {
            "run_id": reader.run_id,
            "active_generation": reader.active_generation,
            "dialog_ready_generation": self.ready_generation,
            "pending_auto_advance_generation": self.pending_generation,
            "failed_auto_advance_generation": self.failed_generation,
            "blocked_generation": self.blocked_generation,
            "suppressed_generation": reader.suppressed_generation,
            "auto_advance_enabled": self.callback is not None,
            "already_dispatched": (
                self.last_dispatched_generation == reader.active_generation
            ),
            "timer_pending": self.timers.current is not None,
            "timer_serial": timer_serial,
            "current_timer_serial": self.timers.serial,
            "frame_version": reader.frames.latest.version,
            "processed_frame_version": reader.frames.processed_version,
            "frame_route_epoch": reader.frames.epoch,
            "routed_latest_equal": (
                reader.frames.routed.fingerprint == reader.frames.latest.fingerprint
            ),
            "routed_frame_present": reader.frames.routed.fingerprint is not None,
            "latest_frame_present": reader.frames.latest.fingerprint is not None,
            "visible": reader.frames.latest.visible,
            "completion_cue": reader.frames.latest.complete,
            "observation_uncertain": reader.frames.uncertain,
            **reader.speech.gate_details_locked(),
            "paused": reader.paused,
            "emergency_stopped": reader.emergency_stopped,
            "shutting_down": reader.is_shutting_down,
            "stop_requested": reader.stop_event.is_set(),
        }

    def _report_gate(
        self,
        generation: int,
        reason: str,
        details: dict[str, object] | None = None,
        *,
        focused: bool | None = None,
    ) -> None:
        reader = self._reader
        reason = reason if reason in CONTINUATION_GATE_REASONS else "callback-blocked"
        now = monotonic()
        with reader.state_lock:
            if details is None:
                details = self._gate_details_locked()
            previous = self._gate_reports.get(reason)
            if (
                previous is not None
                and previous[:2] == (details["run_id"], generation)
                and now - previous[2] < 1.0
            ):
                return
            self._gate_reports[reason] = details["run_id"], generation, now
            if len(self._gate_reports) > 16:
                oldest = next(iter(self._gate_reports))
                del self._gate_reports[oldest]
        reader.pipeline.report(
            "auto-advance-withheld",
            generation,
            now,
            reason=reason,
            focused=focused,
            **details,
        )

    def _ready_locked(self) -> bool:
        reader = self._reader
        screen = observation_for(reader.frames.latest.frame)
        if not screen.can_advance_from(observation_for(reader.frames.routed.frame)):
            return False
        if reader.reading_session is None:
            return not screen.uses_click
        return reader.reading_session.playback_ready(screen, reader.active_generation)

    def _eligible_locked(self, generation: int) -> bool:
        reader = self._reader
        return (
            self.callback is not None
            and generation == reader.active_generation
            and self.failed_generation != generation
            and self.blocked_generation != generation
            and reader.suppressed_generation != generation
            and not reader.paused
            and not reader.stop_event.is_set()
            and not reader.speech.busy_locked()
            and self._ready_locked()
        )

    def _can_request_locked(self, generation: int) -> bool:
        # A delay can expire during uncertain OCR. The input itself still needs
        # a fresh, accepted observation in can_dispatch_locked.
        return (
            self.ready_generation == generation
            and self._sending is None
            and self.confirmation.pending is None
            and self.frame_request is None
            and self._eligible_locked(generation)
        )

    def maybe_schedule(self) -> None:
        reader = self._reader
        with reader.state_lock:
            generation = reader.active_generation
            if (
                self.timers.current is not None
                or reader.frames.uncertain
                or not self._can_request_locked(generation)
            ):
                details = (
                    self._gate_details_locked() if self.callback is not None else None
                )
                timer = None
            else:
                details = None
                timer = self.timers.arm_locked(
                    self.delay_seconds, self.request, generation
                )
        if timer is None:
            if self.callback is not None:
                self._report_gate(generation, "schedule-precondition", details)
            return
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

    def can_dispatch_locked(self, generation: int, retry: AdvanceRetry | None) -> bool:
        reader = self._reader
        if (
            not self._eligible_locked(generation)
            or reader.emergency_stopped
            or reader.is_shutting_down
            or reader.frames.uncertain
        ):
            return False
        if retry is None:
            return (
                self.ready_generation == generation
                and self.last_dispatched_generation != generation
            )
        return self.confirmation.can_retry_locked(generation, retry)

    def dispatch(
        self,
        generation: int,
        timer_serial: int | None = None,
        *,
        dialog: RecognizedDialog | None = None,
        retry: AdvanceRetry | None = None,
    ) -> None:
        reader = self._reader
        reason = None
        with reader.state_lock:
            # Visible delays were consumed before requesting fresh OCR.
            # A direct dispatch must never detach a confirmation deadline.
            if not self.require_visible and timer_serial is not None and retry is None:
                current = self.timers.consume_locked(timer_serial)
            else:
                current = self.timers.matches_locked(timer_serial)
            if not current:
                reason = "stale-auto-advance-timer"
            elif not self.can_dispatch_locked(generation, retry):
                reason = "dispatch-precondition"
            details = (
                self._gate_details_locked(timer_serial) if reason is not None else None
            )
        if reason is not None:
            self._report_gate(generation, reason, details)
            return
        focused = reader.capture.is_focused()
        with reader.state_lock:
            if (
                not self.timers.matches_locked(timer_serial)
                or generation != reader.active_generation
                or reader.paused
                or reader.stop_event.is_set()
            ):
                invalidated = self._gate_details_locked(timer_serial)
            else:
                invalidated = None
        if invalidated is not None:
            self._report_gate(generation, "ownership-changed-after-focus", invalidated)
            return
        if not focused:
            if retry is not None:
                return
            # A nonmodal voice prompt can own focus exactly when speech ends.
            # Keep a delayed attempt alive so returning to the game cannot
            # strand a ready dialogue forever.
            with reader.state_lock:
                report_focus_wait = self._focus_wait_generation != generation
                self._focus_wait_generation = generation
                focus_details = self._gate_details_locked(timer_serial)
            self._report_gate(
                generation, "game-focus-not-owned", focus_details, focused=False
            )
            if report_focus_wait:
                self.report_state("focus-wait", generation, 0)
            self.maybe_schedule()
            return
        owner = reader.stable_frame_owner()
        with reader.state_lock:
            context = FrameContext.capture_locked(reader)
            routed_frame = context.routed.frame
            if retry is not None:
                routed_frame = retry.first_frame
            elif (
                self.frame_request is not None and self.frame_request.frame is not None
            ):
                routed_frame = self.frame_request.frame
        comparison_started = monotonic()
        # A retry and an initial request each have their own fixed anchor.
        same_routed = self.require_visible and context.latest.equivalent_to(
            routed_frame, reader.frame_equivalent, reader.report_error
        )
        frame_equivalence_ms = (monotonic() - comparison_started) * 1000
        current_owner = reader.stable_frame_owner()
        focused = reader.capture.is_focused()
        with reader.state_lock:
            if (
                not self.timers.matches_locked(timer_serial)
                or context.run_id != reader.run_id
                or owner != current_owner
                or (retry is not None and owner != retry.owner)
                or not self.can_dispatch_locked(generation, retry)
            ):
                invalidated = self._gate_details_locked(timer_serial)
            else:
                invalidated = None
            if invalidated is None:
                visual_ready = not self.require_visible or (
                    focused and same_routed and context.visible_locked(reader)
                )
                request = AdvanceRequest(
                    reader,
                    generation,
                    context,
                    reader.speech.epoch,
                    self.timers.serial,
                    owner,
                    retry,
                )
                report_visual_wait = (
                    not visual_ready and self._visual_wait_generation != generation
                )
                if not visual_ready:
                    self._visual_wait_generation = generation
                visual_details = (
                    self._gate_details_locked(timer_serial)
                    if not visual_ready
                    else None
                )
        if invalidated is not None:
            self._report_gate(generation, "ownership-changed-after-render", invalidated)
            return
        if retry is not None and not visual_ready:
            return
        if not focused:
            self._handle_refusal(request, "focus-wait")
            return
        if not visual_ready:
            with reader.state_lock:
                if (
                    self.frame_request is not None
                    and self.frame_request.generation == generation
                    and self.timers.matches_locked(timer_serial)
                ):
                    self.cancel_locked()
            retain_visual_wait_frames(
                routed_frame,
                context.latest.frame,
                run_id=context.run_id,
                generation=generation,
                frame_version=context.latest.version,
            )
            self._report_gate(
                generation,
                "owned-frame-not-visible-and-stable",
                visual_details,
                focused=True,
            )
            if report_visual_wait:
                self.report_state("visual-wait", generation, 0)
            self.maybe_schedule()
            return
        self._send(
            request,
            same_routed,
            frame_equivalence_ms,
            dialog=dialog,
        )

    def _send(
        self,
        request: AdvanceRequest,
        same_routed: bool,
        frame_equivalence_ms: float,
        *,
        dialog: RecognizedDialog | None = None,
    ) -> None:
        reader = self._reader
        retry = request.retry
        with reader.state_lock:
            if self._sending is not None or not request.can_send_locked():
                return
            release_advance = (
                reader.reading_session.claim_advance(
                    reader.reading_session.tracker,
                    fresh=self._fresh_layout_confirmation_locked(),
                    retry=retry is not None,
                )
                if reader.reading_session is not None
                else lambda: None
            )
            if release_advance is None:
                return
            callback = retry.callback if retry else self.callback
            assert callback is not None
            self._sending = request
        try:
            try:
                response = request.invoke(callback)
            except Exception as error:
                # The OS may already have sent input. Keep the claim on an unknown result.
                if retry is None:
                    self._handle_refusal(request, "callback-blocked")
                reader.report_error(error)
                return
            if response is False:
                self._declined(request, None, release_advance)
                return
            # Untyped callbacks (including replay) can return None on success.
            receipt = (
                response
                if isinstance(response, AutoAdvanceAttempt)
                else AutoAdvanceAttempt(True, "dispatched", retry=callback)
            )
            if not receipt.dispatched:
                self._declined(request, receipt, release_advance)
                return
            self._sent(request, receipt, dialog, same_routed, frame_equivalence_ms)
        finally:
            with reader.state_lock:
                # A refusal arriving after Pause/Resume releases the last
                # barrier to scheduling a fresh request.
                resume = self._sending is request and not request.current_locked()
                if self._sending is request:
                    self._sending = None
            if resume:
                self.resume()

    def _declined(
        self,
        request: AdvanceRequest,
        receipt: AutoAdvanceAttempt | None,
        release_advance: Callable[[], None],
    ) -> None:
        reader = self._reader
        generation = request.generation
        reason = receipt.reason if receipt is not None else None
        with reader.state_lock:
            if not request.current_locked():
                release_advance()
                return
            if self._sending is request:
                self._sending = None
            # A native guard can decline before mouse-down. Re-enter capture
            # and OCR once, never replay the old coordinates.
            recheck = (
                receipt is not None
                and receipt.retryable_before_dispatch
                and self.require_visible
                and self.input_origin == "automatic"
                and self._click_recheck_generation != generation
                and observation_for(reader.frames.latest.frame).uses_click
            )
            if request.retry is None and (request.sender_replaced or recheck):
                if recheck:
                    self._click_recheck_generation = generation
                release_advance()
                self.cancel_locked()
        if request.retry is not None:
            # The original press still awaits confirmation and owns its lease.
            self._report_gate(generation, reason or "callback-blocked")
        elif request.sender_replaced or recheck:
            if recheck and receipt is not None:
                self._report_gate(generation, receipt.reason)
            self.maybe_schedule()
        else:
            self._handle_refusal(request, reason, release_advance=release_advance)

    def _sent(
        self,
        request: AdvanceRequest,
        receipt: AutoAdvanceAttempt,
        dialog: RecognizedDialog | None,
        same_routed: bool,
        frame_equivalence_ms: float,
    ) -> None:
        reader = self._reader
        generation, retry = request.generation, request.retry
        dispatch_id = receipt.dispatch_id
        with reader.state_lock:
            awaiting_receipt = self._sending is request
            if awaiting_receipt:
                self._sending = None
            if not request.owns_dialogue_locked():
                return
            self.last_dispatched_generation = generation
            # Pause invalidates permission to send, not a key already sent.
            # Only the original sender may resume monitoring after that barrier.
            current = request.current_locked()
            if not current and not awaiting_receipt:
                return
            self._focus_wait_generation = None
            self._visual_wait_generation = None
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
                routed_frame_equivalent=bool(same_routed),
                frame_equivalence_ms=frame_equivalence_ms,
            )
        report()
        self.report_state("dispatched", generation, attempt)
        timer.start()

    def _handle_refusal(
        self,
        request: AdvanceRequest,
        refusal_reason: str | None,
        *,
        release_advance: Callable[[], None] = lambda: None,
    ) -> None:
        reader = self._reader
        generation = request.generation
        if refusal_reason is None and not reader.capture.is_focused():
            refusal_reason = "focus-wait"
        with reader.state_lock:
            # An exception leaves the sender in flight with an unknown OS
            # result. Pause must not turn it into permission to press again.
            unknown = self._sending is request and request.owns_dialogue_locked()
            if not unknown and not request.current_locked():
                release_advance()
                return
            if refusal_reason == "reading-control-barrier":
                release_advance()
            elif refusal_reason == "focus-wait":
                release_advance()
                report_wait = self._focus_wait_generation != generation
                self._focus_wait_generation = generation
            elif refusal_reason == "visual-wait":
                release_advance()
                report_wait = self._visual_wait_generation != generation
                self._visual_wait_generation = generation
            else:
                self.failed_generation = generation
                self.cancel_locked()

        if refusal_reason == "reading-control-barrier":
            self._report_gate(generation, refusal_reason)
            return
        if refusal_reason == "focus-wait":
            self._report_gate(
                generation, "game-focus-lost-before-dispatch", focused=False
            )
        elif refusal_reason == "visual-wait":
            self._report_gate(generation, "canonical-full-text-not-confirmed")
        else:
            self._report_gate(generation, refusal_reason or "callback-blocked")
            self.report_state("blocked", generation, 0)
            return
        if report_wait:
            self.report_state(refusal_reason, generation, 0)
        self.maybe_schedule()

    def report_state(self, state: str, generation: int, attempt: int) -> None:
        try:
            self.state_changed(state, generation, attempt)
        except Exception as error:
            self._reader.report_error(error)
