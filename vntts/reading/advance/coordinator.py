"""Own live auto-advance decisions, input and confirmation on the reader's lock."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from threading import Timer
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.confirmation import PendingAdvance
from vntts.reading.advance.request import (
    AdvanceRequest,
    AdvanceRetry,
    AutoAdvanceAttempt,
    FrameRequest,
)
from vntts.reading.observation import observation_for
from vntts.reading.timeouts import (
    finite_seconds,
    nonnegative_seconds,
    positive_wait_seconds,
    thread_seconds,
)
from vntts.reading_diagnostics import retain_visual_wait_frames
from vntts.support_timeline_acquisition import CONTINUATION_GATE_REASONS

if TYPE_CHECKING:
    from vntts.reading.live import Frame, LiveDialogReader, RecognizedDialog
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
        self.confirmation_timeout_seconds = positive_wait_seconds(
            confirmation_timeout_seconds, "auto_advance_confirmation_timeout_seconds"
        )
        self.terminal_timeout_seconds = finite_seconds(
            terminal_timeout_seconds, "auto_advance_terminal_timeout_seconds"
        )
        if self.terminal_timeout_seconds <= self.confirmation_timeout_seconds:
            raise ValueError(
                "auto_advance_terminal_timeout_seconds must be greater than "
                "auto_advance_confirmation_timeout_seconds"
            )
        thread_seconds(
            self.terminal_timeout_seconds - self.confirmation_timeout_seconds,
            "auto_advance_terminal_timeout_seconds",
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
        self.timer: Timer | None = None
        self.timer_serial = 0
        self.frame_request: FrameRequest | None = None
        self._sending: AdvanceRequest | None = None
        self.pending: PendingAdvance | None = None
        self.retry: AdvanceRetry | None = None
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
        pending = self.pending
        return pending.generation if pending is not None else None

    def dispatch_id_locked(self, generation: int) -> str | None:
        last = self._last_dispatch
        return last[1] if last is not None and last[0] == generation else None

    def _end_wait_locked(self) -> None:
        self.pending = None
        self._focus_wait_generation = None
        self._visual_wait_generation = None

    def cancel_locked(self) -> None:
        """Revoke unsent input and timers. A pause keeps an already sent input."""
        self.retry = None
        timer = self.timer
        self.timer = None
        self.frame_request = None
        self._sending = None
        self.input_origin = "automatic"
        self.timer_serial += 1
        if timer is not None:
            timer.cancel()

    def stop_locked(self) -> None:
        self._end_wait_locked()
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
                self.retry = None
                if self._sending is not None:
                    # The callback can be on either side of the native press.
                    # Revoke permission to send, but still accept its receipt.
                    self._sending.sender_replaced = True
                    return True
                if self.pending is None:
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

    def _confirm_locked(self) -> None:
        reader = self._reader
        self._end_wait_locked()
        reader.pipeline_metrics = replace(
            reader.pipeline_metrics, last_auto_advance_at=monotonic()
        )

    def confirm_pending(self) -> bool:
        """Confirm a sent input from cursor-owned visual evidence."""
        with self._reader.state_lock:
            pending = self.pending
            if pending is None:
                return False
            self.cancel_locked()
            self._confirm_locked()
        self.report_confirmed(pending)
        return True

    def generation_changed_locked(self, previous: int) -> PendingAdvance | None:
        self.confirmed_origin_generation = None
        self.failed_generation = None
        self._click_recheck_generation = None
        self._focus_wait_generation = None
        self._visual_wait_generation = None
        self.ready_generation = None
        self.blocked_generation = None
        self.block_reason = None
        pending = self.pending
        if pending is not None and pending.requires_cursor_confirmation:
            # Layout trackers can change before the cursor identifies a successor.
            # Keep the confirmation deadline without repeating the original key.
            self.retry = None
            return None
        confirmed = None
        if pending is not None and pending.generation == previous:
            self.confirmed_origin_generation = previous
            self._confirm_locked()
            confirmed = pending
        self.cancel_locked()
        return confirmed

    def report_confirmed(self, pending: PendingAdvance) -> None:
        self._reader._report_pipeline_event(
            "confirmed-next-dialogue",
            pending.generation,
            monotonic(),
            attempt=pending.attempt,
        )
        self.report_state("confirmed", pending.generation, pending.attempt)

    def invalidate_route_locked(self) -> None:
        self.ready_generation = None
        # A noisy frame can revoke an unsent request. A sent key still needs
        # its confirmation deadline even when this route no longer matches.
        if self.pending is None:
            self.cancel_locked()
        else:
            self.retry = None

    def awaiting_dialogue_locked(self) -> bool:
        return self.pending is not None or (
            self.last_dispatched_generation == self._reader.active_generation
            and self.failed_generation == self._reader.active_generation
        )

    def observe_text(self, character: str | None, text: str) -> None:
        with self._reader.state_lock:
            if self.pending is not None:
                self.pending.observe_text(character, text, monotonic())

    def observe_frame(
        self,
        frame: Frame,
        *,
        captured_at: float | None,
        visible: bool,
        retry: AdvanceRetry | None,
        dialog: RecognizedDialog | None,
    ) -> bool:
        """Dispatch a mature request or keep collecting evidence for one retry."""
        with self._reader.state_lock:
            request = self.frame_request
            serial = self.timer_serial
        if (
            request is not None
            and captured_at is not None
            and captured_at >= request.requested_at
        ):
            self.dispatch(request.generation, serial, dialog=dialog)
        elif (
            retry is not None
            and visible
            and retry.context(frame) == retry.capture_context
            and dialog == retry.dialog
        ):
            with self._reader.state_lock:
                if self.retry is not retry:
                    return False
                if not retry.observe(frame, captured_at):
                    return True
                generation = self._reader.active_generation
            self.dispatch(generation, serial, retry=retry)
        return False

    def discard_retry_locked(self, retry: AdvanceRetry | None = None) -> None:
        # A late frame cannot discard a retry created by a newer dispatch.
        if retry is None or self.retry is retry:
            self.retry = None

    def check_owner_locked(self, owner: str | None) -> None:
        if self.retry is not None and self.retry.owner != owner:
            self.retry = None

    def update_ready(self, tracker: IncrementalDialogTracker, generation: int) -> None:
        reader = self._reader
        with reader.state_lock:
            if generation != reader.active_generation:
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
            if self.ready_generation is None and self.pending is None:
                self.cancel_locked()
        self.maybe_schedule()

    def _fresh_layout_confirmation_locked(self) -> bool:
        reader = self._reader
        return bool(
            reader.latest_frame is not None
            and reader.routed_frame is reader.latest_frame
            and reader.latest_frame_visible
            and reader.latest_frame_complete
            and not reader.observation_uncertain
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
            "timer_pending": self.timer is not None,
            "timer_serial": timer_serial,
            "current_timer_serial": self.timer_serial,
            "frame_version": reader.frame_version,
            "processed_frame_version": reader.processed_frame_version,
            "frame_route_epoch": reader.frame_route_epoch,
            "routed_latest_equal": (
                reader.routed_frame_fingerprint == reader.latest_frame_fingerprint
            ),
            "routed_frame_present": reader.routed_frame_fingerprint is not None,
            "latest_frame_present": reader.latest_frame_fingerprint is not None,
            "visible": reader.latest_frame_visible,
            "completion_cue": reader.latest_frame_complete,
            "observation_uncertain": reader.observation_uncertain,
            "current_chunk_present": reader.current_chunk is not None,
            "speech_future_count": len(reader.speech_futures),
            "deferred_chunk_present": bool(reader.deferred_chunks),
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
        reader._report_pipeline_event(
            "auto-advance-withheld",
            generation,
            now,
            reason=reason,
            focused=focused,
            **details,
        )

    def _ready_locked(self) -> bool:
        reader = self._reader
        screen = observation_for(reader.latest_frame)
        if not screen.can_advance_from(observation_for(reader.routed_frame)):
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
            and reader.current_chunk is None
            and not reader.speech_futures
            and not reader.deferred_chunks
            and self._ready_locked()
        )

    def _can_request_locked(self, generation: int) -> bool:
        # A delay can expire during uncertain OCR. The input itself still needs
        # a fresh, accepted observation in can_dispatch_locked.
        return (
            self.ready_generation == generation
            and self._sending is None
            and self.pending is None
            and self.frame_request is None
            and self._eligible_locked(generation)
        )

    def _arm_timer_locked(
        self, delay: float, callback: Callable[..., None], *args: int
    ) -> Timer:
        """Publish the new timer under the reader lock, then start it outside."""
        self.timer_serial += 1
        timer = Timer(delay, callback, args=(*args, self.timer_serial))
        timer.daemon = True
        self.timer = timer
        return timer

    def _timer_current_locked(self, serial: int | None) -> bool:
        return serial is None or serial == self.timer_serial

    def maybe_schedule(self) -> None:
        reader = self._reader
        with reader.state_lock:
            generation = reader.active_generation
            if (
                self.timer is not None
                or reader.observation_uncertain
                or not self._can_request_locked(generation)
            ):
                details = (
                    self._gate_details_locked() if self.callback is not None else None
                )
                timer = None
            else:
                details = None
                timer = self._arm_timer_locked(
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
            if not self._timer_current_locked(timer_serial):
                return
            # A fired timer is spent even if the latest capture rules out input.
            # An operator request can refer to a timer that is still pending.
            if input_origin == "automatic" and timer_serial is not None:
                self.timer = None
            if (
                (input_origin == "user-diagnostic" and generation <= 0)
                or self.last_dispatched_generation == generation
                or not self._can_request_locked(generation)
            ):
                return
            timer = self.timer
            self.timer = None
            if timer is not None:
                timer.cancel()
            if input_origin == "user-diagnostic":
                self.timer_serial += 1
            self.input_origin = input_origin
            self.frame_request = FrameRequest(
                generation, monotonic(), reader.routed_frame
            )
            reader.pause_condition.notify_all()

    def can_dispatch_locked(self, generation: int, retry: AdvanceRetry | None) -> bool:
        reader = self._reader
        if (
            not self._eligible_locked(generation)
            or reader.emergency_stopped
            or reader.is_shutting_down
            or reader.observation_uncertain
        ):
            return False
        if retry is None:
            return (
                self.ready_generation == generation
                and self.last_dispatched_generation != generation
            )
        return (
            self.retry is retry
            and self.pending is not None
            and self.pending.generation == generation
            and self.pending.attempt == 1
            and reader.latest_frame_visible
            and reader.routed_frame is reader.latest_frame
            and not self.pending.text
            and not self.pending.hidden
        )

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
            if not self._timer_current_locked(timer_serial):
                reason = "stale-auto-advance-timer"
            else:
                if retry is None:
                    self.timer = None
                if not self.can_dispatch_locked(generation, retry):
                    reason = "dispatch-precondition"
            details = (
                self._gate_details_locked(timer_serial) if reason is not None else None
            )
        if reason is not None:
            self._report_gate(generation, reason, details)
            return
        focused = reader._is_focused()
        with reader.state_lock:
            if (
                not self._timer_current_locked(timer_serial)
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
            routed_frame = reader.routed_frame
            if retry is not None:
                routed_frame = retry.first_frame
            elif (
                self.frame_request is not None and self.frame_request.frame is not None
            ):
                routed_frame = self.frame_request.frame
            latest_frame = reader.latest_frame
            frame_version = reader.frame_version
            route_epoch = reader.frame_route_epoch
            run_id = reader.run_id
            same_routed = False
        comparison_started = monotonic()
        # Keep the original route anchor: accepting successive offsets would drift.
        if (
            self.require_visible
            and routed_frame is not None
            and latest_frame is not None
        ):
            try:
                same_routed = reader.frame_equivalent(routed_frame, latest_frame)
            except Exception as error:
                reader.report_error(error)
        frame_equivalence_ms = (monotonic() - comparison_started) * 1000
        current_owner = reader.stable_frame_owner()
        focused = reader._is_focused()
        with reader.state_lock:
            if (
                not self._timer_current_locked(timer_serial)
                or run_id != reader.run_id
                or owner != current_owner
                or (retry is not None and owner != retry.owner)
                or not self.can_dispatch_locked(generation, retry)
            ):
                invalidated = self._gate_details_locked(timer_serial)
            else:
                invalidated = None
            if invalidated is None:
                visual_ready = bool(
                    not self.require_visible
                    or (
                        focused
                        and reader.latest_frame_visible
                        and same_routed
                        and frame_version == reader.frame_version
                        and route_epoch == reader.frame_route_epoch
                        and latest_frame is reader.latest_frame
                        and not reader.observation_uncertain
                    )
                )
                request = AdvanceRequest(
                    reader,
                    generation,
                    run_id,
                    reader.queue_epoch,
                    self.timer_serial,
                    frame_version,
                    route_epoch,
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
                    and self._timer_current_locked(timer_serial)
                ):
                    self.cancel_locked()
            retain_visual_wait_frames(
                routed_frame,
                latest_frame,
                run_id=run_id,
                generation=generation,
                frame_version=frame_version,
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
                if self._sending is request:
                    self._sending = None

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
                and observation_for(reader.latest_frame).uses_click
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
            if self._sending is request:
                self._sending = None
            if not request.owns_dialogue_locked():
                return
            # A sent key cannot be unsent. If Pause has already been released,
            # a newly scheduled timer still must not press the same key again.
            self.last_dispatched_generation = generation
            if not request.current_locked() and not reader.paused:
                return
            self._focus_wait_generation = None
            self._visual_wait_generation = None
            attempt = 2 if retry is not None else 1
            if self.timer is not None:
                self.timer.cancel()
            self._last_dispatch = (
                (generation, dispatch_id) if dispatch_id is not None else None
            )
            self.frame_request = None
            self.retry = None
            if (
                not reader.paused
                and not request.sender_replaced
                and attempt == 1
                and dialog is not None
                and self.input_origin == "automatic"
                and not observation_for(reader.latest_frame).uses_click
                and receipt.retry is not None
            ):
                self.retry = AdvanceRetry(
                    receipt.retry,
                    dialog,
                    request.owner,
                    AdvanceRetry.context(reader.latest_frame),
                )
            self.pending = PendingAdvance(
                generation,
                attempt,
                requires_cursor_confirmation=receipt.requires_cursor_confirmation,
                origin=reader.last_observation,
            )
            reader.pipeline_metrics = replace(
                reader.pipeline_metrics,
                last_auto_advance_dispatched_at=monotonic(),
            )
            if reader.paused:
                # Resume monitors the existing press without retrying it.
                return
            timer = self._arm_confirmation_locked(self.pending)
        reader._report_pipeline_event(
            "key-dispatch",
            generation,
            monotonic(),
            attempt=attempt,
            routed_frame_equivalent=bool(same_routed),
            frame_equivalence_ms=frame_equivalence_ms,
        )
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
        if refusal_reason is None and not reader._is_focused():
            refusal_reason = "focus-wait"
        with reader.state_lock:
            if not request.current_locked():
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

    def _confirmation_current_locked(self, pending: PendingAdvance) -> bool:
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
            if not self._timer_current_locked(timer_serial):
                return
            self.timer = None
            pending = self.pending
            if (
                pending is None
                or pending.generation != generation
                or pending.attempt != attempt
                or not self._confirmation_current_locked(pending)
            ):
                return
            serial = self.timer_serial
        focused = reader._is_focused()
        now = monotonic()
        with reader.state_lock:
            # Pause and resume can replace the timer for the same attempt.
            # Commit the next deadline or timeout before releasing the lock.
            if serial != self.timer_serial or not self._confirmation_current_locked(
                pending
            ):
                return
            state, timer = self._resolve_confirmation_locked(
                pending, terminal=terminal, focused=focused, now=now
            )
        if timer is None:
            reader._report_pipeline_event(
                "auto-advance-timeout", generation, now, attempt=attempt
            )
        if state is not None:
            self.report_state(state, generation, attempt)
        if timer is not None:
            timer.start()

    def _resolve_confirmation_locked(
        self,
        pending: PendingAdvance,
        *,
        terminal: bool,
        focused: bool,
        now: float,
    ) -> tuple[str | None, Timer | None]:
        if not focused:
            self.retry = None
            return None, self._arm_confirmation_locked(pending, terminal=terminal)

        reader = self._reader
        dispatched_at = reader.pipeline_metrics.last_auto_advance_dispatched_at
        result = pending.check(
            now=now,
            terminal=terminal,
            hidden=(
                not reader.latest_frame_visible
                and reader.latest_frame_captured_at is not None
                and dispatched_at is not None
                and reader.latest_frame_captured_at > dispatched_at
            ),
            returning_frame=reader.latest_frame_visible
            and reader.processed_frame_version < reader.frame_version,
            interval=self.confirmation_timeout_seconds,
            timeout=self.terminal_timeout_seconds,
        )
        if not result.allow_retry:
            self.retry = None
        elif self.retry is not None:
            # Only two distinct captures after this point can authorize a retry.
            self.retry.after = monotonic()
        if result.next_delay is None:
            self.failed_generation = reader.active_generation
            self._end_wait_locked()
            return result.state, None
        return result.state, self._arm_confirmation_locked(
            pending, delay_seconds=result.next_delay, terminal=True
        )

    def _arm_confirmation_locked(
        self,
        pending: PendingAdvance,
        *,
        delay_seconds: float | None = None,
        terminal: bool = False,
    ) -> Timer:
        return self._arm_timer_locked(
            self.confirmation_timeout_seconds
            if delay_seconds is None
            else delay_seconds,
            self._confirmation_expired,
            pending.generation,
            pending.attempt,
            terminal,
        )

    def resume_confirmation(self) -> None:
        with self._reader.state_lock:
            pending = self.pending
            if (
                pending is None
                or self.timer is not None
                or not self._confirmation_current_locked(pending)
            ):
                return
            timer = self._arm_confirmation_locked(pending)
        timer.start()

    def report_state(self, state: str, generation: int, attempt: int) -> None:
        try:
            self.state_changed(state, generation, attempt)
        except Exception as error:
            self._reader.report_error(error)
