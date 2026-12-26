"""Bind auto-advance permission to one capture before querying the game."""

from __future__ import annotations

from contextlib import ExitStack
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.request import AdvanceRequest
from vntts.reading.frames import FrameContext
from vntts.reading.observation import observation_for
from vntts.reading_diagnostics import retain_visual_wait_frames

if TYPE_CHECKING:
    from vntts.reading.advance.retry import AdvanceRetry
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import IncrementalDialogTracker


class AdvanceReadiness:
    """Check a request without claiming an input or invoking its sender."""

    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader

    def fresh_layout_locked(self) -> bool:
        frames = self._reader.frames
        return (
            frames.latest.frame is not None
            and frames.routed.same_capture(frames.latest)
            and frames.latest.visible
            and frames.latest.complete
            and not frames.uncertain
        )

    def tracker_ready_locked(self, tracker: IncrementalDialogTracker) -> bool:
        reader = self._reader
        session = reader.reading_session
        return (
            tracker.is_idle_complete()
            and reader._layout_navigation_allowed_locked()
            and (
                session is None
                or session.can_advance(tracker, fresh=self.fresh_layout_locked())
            )
        )

    def _playback_ready_locked(self) -> bool:
        reader = self._reader
        screen = observation_for(reader.frames.latest.frame)
        if not screen.can_advance_from(observation_for(reader.frames.routed.frame)):
            return False
        if reader.reading_session is None:
            return not screen.uses_click
        return reader.reading_session.playback_ready(screen, reader.active_generation)

    def eligible_locked(self, generation: int) -> bool:
        reader = self._reader
        advance = reader.advance
        return (
            advance.callback is not None
            and generation == reader.active_generation
            and advance.failed_generation != generation
            and advance.blocked_generation != generation
            and reader.suppressed_generation != generation
            and not reader.paused
            and not reader.emergency_stopped
            and not reader.is_shutting_down
            and not reader.stop_event.is_set()
            and not reader.speech.busy_locked()
            and self._playback_ready_locked()
        )

    def can_dispatch_locked(self, generation: int, retry: AdvanceRetry | None) -> bool:
        reader = self._reader
        if reader.frames.uncertain or not self.eligible_locked(generation):
            return False
        advance = reader.advance
        if retry is not None:
            return advance.confirmation.can_retry_locked(generation, retry)
        return (
            advance.ready_generation == generation
            and advance.last_dispatched_generation != generation
        )

    def begin_locked(
        self,
        reports: ExitStack,
        generation: int,
        serial: int | None,
        retry: AdvanceRetry | None,
    ) -> AdvanceRequest | None:
        """Freeze the capture, route and concrete serial even for direct calls."""
        reader = self._reader
        advance = reader.advance
        if not advance.timers.matches_locked(serial):
            reason = "stale-auto-advance-timer"
        elif not self.can_dispatch_locked(generation, retry):
            reason = "dispatch-precondition"
        else:
            frames = FrameContext.capture_locked(reader)
            prior = advance.frame_request
            anchor = frames.routed.frame
            if retry is not None:
                anchor = retry.first_frame
            elif prior is not None and prior.frame is not None:
                anchor = prior.frame
            return AdvanceRequest(
                reader,
                generation,
                frames,
                reader.speech.epoch,
                advance.timers.serial,
                retry,
                anchor,
            )
        reader.pipeline.advance.withheld_locked(
            reports, generation, reason, timer_serial=serial
        )
        return None

    def check(self, request: AdvanceRequest) -> bool:
        """Probe outside the lock. Never rebind a request to a newer capture."""
        reader = self._reader
        request.owner = reader.stable_frame_owner()
        focused = reader.capture.is_focused()
        with ExitStack() as reports, reader.state_lock:
            if not request.can_send_locked():
                reader.pipeline.advance.withheld_locked(
                    reports,
                    request.generation,
                    "ownership-changed-after-focus",
                    timer_serial=request.serial,
                )
                return False
            if not focused:
                if request.retry is None:
                    reader.advance.wait_locked(
                        reports,
                        request.generation,
                        "focus-wait",
                        "game-focus-not-owned",
                        focused=False,
                        timer_serial=request.serial,
                    )
                return False

        started = monotonic()
        request.routed_frame_equivalent = (
            reader.advance.require_visible
            and request.frames.latest.equivalent_to(
                request.anchor, reader.frame_equivalent, reader.report_error
            )
        )
        request.frame_equivalence_ms = (monotonic() - started) * 1000
        focused = reader.capture.is_focused()
        owner = reader.stable_frame_owner()
        with ExitStack() as reports, reader.state_lock:
            if (
                owner != request.owner
                or (request.retry is not None and owner != request.retry.owner)
                or not request.can_send_locked()
            ):
                reader.pipeline.advance.withheld_locked(
                    reports,
                    request.generation,
                    "ownership-changed-after-render",
                    timer_serial=request.serial,
                )
                return False
            if focused and (
                not reader.advance.require_visible
                or (request.routed_frame_equivalent and request.frames.latest.visible)
            ):
                return True
            if request.retry is None:
                self._wait_locked(request, focused, reports)
            return False

    def _wait_locked(
        self, request: AdvanceRequest, focused: bool, reports: ExitStack
    ) -> None:
        advance = self._reader.advance
        generation = request.generation
        if not focused:
            advance.wait_locked(
                reports,
                generation,
                "focus-wait",
                "game-focus-lost-before-dispatch",
                focused=False,
                timer_serial=request.serial,
            )
            return
        # A visual mismatch needs a new anchor. Only this request can revoke it.
        advance.wait_locked(
            reports,
            generation,
            "visual-wait",
            "owned-frame-not-visible-and-stable",
            focused=True,
            timer_serial=request.serial,
        )
        if (
            advance.frame_request is not None
            and advance.frame_request.generation == generation
        ):
            advance.cancel_locked()
        reports.callback(
            retain_visual_wait_frames,
            request.anchor,
            request.frames.latest.frame,
            run_id=request.frames.run_id,
            generation=generation,
            frame_version=request.frames.latest.version,
        )
