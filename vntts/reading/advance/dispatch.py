"""Authorize automatic input against current visual and sequence evidence."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.input import InputRequest, send_input
from vntts.reading.advance.request import (
    AutoAdvanceAttempt,
    advance_request_current_locked,
)
from vntts.reading.auto_advance_policy import auto_advance_allowed
from vntts.reading.frames import FrameContext
from vntts.reading.live import LiveDialogReader
from vntts.reading.pipeline.recorder import deliver_event
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import StoryCursorError, StoryCursorState

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.reading.sequence.contracts import SequenceCursor
    from vntts.reading.sequence.navigation import ReadingNavigation


class AdvanceDispatch:
    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app
        # Revoking input must not permit a second first press on the same visit.
        self.last_dispatched: SequenceEventLease | None = None
        self.dispatch_lease: SequenceEventLease | None = None
        self.input: Callable[[InputRequest], AutoAdvanceAttempt] = partial(
            send_input, app
        )

    def revoke(self, *, forget_position: bool = False) -> None:
        with self._nav.lock:
            self.dispatch_lease = None
            if forget_position:
                self.last_dispatched = None

    def _enabled(self) -> bool:
        settings = self._app.settings
        return settings.auto_advance_enabled and auto_advance_allowed(
            settings.capture_mode,
            settings.live_sequence_mode,
            read_screen_pages=settings.read_screen_pages,
        )

    def callback(self) -> Callable[[], AutoAdvanceAttempt] | None:
        if not self._enabled():
            return None
        if self._app.settings.live_sequence_mode == "audio-auto":
            return self.dispatch if self._nav.audio_active() else None
        return self.dialogue

    def dialogue(self) -> AutoAdvanceAttempt:
        with ExitStack() as reports:
            attempt = self._try_input(reports, self._app.live_reader)
            return replace(attempt, retry=self.dialogue) if attempt else attempt

    def document_locked(
        self,
        reports: ExitStack,
        reader: LiveDialogReader,
        frame: CapturedDialogFrame,
        cancelled: Callable[[], bool],
    ) -> AutoAdvanceAttempt:
        """Only a fresh, already claimed document may bypass dialogue routing."""
        app = self._app
        same_window = app.capture.input_guard()

        def refusal() -> str | None:
            if (
                cancelled()
                or reader is not app.live_reader
                or not same_window()
                or not app.settings.read_map_content
                or self.callback() is None
            ):
                return "reading-control-barrier"
            return None

        return self.input(
            InputRequest(reports, reader, app.capture_target, refusal, frame)
        )

    def _try_input(
        self,
        reports: ExitStack,
        reader: LiveDialogReader | None,
        *,
        lease: SequenceEventLease | None = None,
        retry: bool = False,
    ) -> AutoAdvanceAttempt:
        app = self._app
        mode = app.settings.live_sequence_mode
        if not self._enabled() or (mode == "audio-auto") != (lease is not None):
            return AutoAdvanceAttempt(False, "dispatch-disabled")

        # Focus and image comparison can both run application callbacks.
        cursor = self._nav.cursor
        target = app.capture_target
        same_window = app.capture.input_guard()
        if not app.capture.is_game_focused():
            return AutoAdvanceAttempt(False, "focus-wait")
        visual_guard = self.visual_guard(reader)

        def refusal() -> str | None:
            if (
                reader is not app.live_reader
                or not same_window()
                or mode != app.settings.live_sequence_mode
                or not self._enabled()
            ):
                return "reading-control-barrier"
            reason = self._refusal_locked(reader, lease.event_id if lease else None)
            if reason:
                return reason
            if not visual_guard():
                return "visual-wait"
            if lease is not None:
                if cursor is None or cursor is not self._nav.cursor_for_lease_locked(
                    lease
                ):
                    return "visual-wait"
                return self._sequence_refusal(cursor, lease, retry=retry)
            return None

        with reader.state_lock if reader is not None else nullcontext():
            if reason := refusal():
                return AutoAdvanceAttempt(False, reason)
            return self.input(InputRequest(reports, reader, target, refusal))

    def _sequence_refusal(
        self, cursor: SequenceCursor, lease: SequenceEventLease, *, retry: bool
    ) -> str | None:
        if not retry and not cursor.can_auto_advance:
            return "cursor-not-auto-advance-eligible"
        if self._nav.visits.route(lease) is None:
            return "event-route-not-terminal"
        if retry:
            if (
                lease is not self.dispatch_lease
                or lease is not self.last_dispatched
                or cursor.state != StoryCursorState.WAITING_TRANSITION
            ):
                return "dispatch-lease-not-current"
        elif lease == self.last_dispatched:
            return "event-advance-already-dispatched"
        if self._nav.prefix.waiting_locked():
            return "visual-wait"
        return None

    def dispatch(
        self, *, retry_lease: SequenceEventLease | None = None
    ) -> AutoAdvanceAttempt:
        app = self._app
        # Notify in input order once both the cursor and the reader are unlocked.
        with ExitStack() as authorization, ExitStack() as reports, self._nav.lock:
            cursor = self._nav.cursor
            if cursor is None or app.settings.live_sequence_mode != "audio-auto":
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            event = cursor.current_event
            if event is None:
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            # A reloaded plan may reuse both IDs. A retry must retain the exact
            # permission issued for its own press, including during focus checks.
            lease = retry_lease or SequenceEventLease(
                event.event_id, cursor.occurrence_id
            )
            if (
                retry_lease is not None
                and self._nav.cursor_for_lease_locked(lease) is None
            ):
                return AutoAdvanceAttempt(False, "dispatch-lease-not-current")
            if reason := self._sequence_refusal(
                cursor, lease, retry=retry_lease is not None
            ):
                return AutoAdvanceAttempt(False, reason)
            reader = app.live_reader
            advanced = self._try_input(
                reports, reader, lease=lease, retry=retry_lease is not None
            )
            if not advanced:
                return advanced
            attempt = replace(advanced, requires_cursor_confirmation=True)
            if (
                cursor is not self._nav.cursor_for_lease_locked(lease)
                or reader is not app.live_reader
            ):
                return attempt
            if retry_lease is not None:
                # This press belongs to the transition already in flight.
                return attempt
            self.last_dispatched = lease
            try:
                snapshot = cursor.dispatch_advance()
            except StoryCursorError:
                cursor.desynchronize("advance-dispatched-without-cursor-transition")
                self._nav.status.publish()
                return AutoAdvanceAttempt(False, "cursor-dispatch-failed")
            self.dispatch_lease = lease
            context = (
                {"run_id": reader.run_id}
                if isinstance(reader, LiveDialogReader)
                else {}
            )
            authorization.callback(
                deliver_event,
                app.pipeline_event_handler,
                app.error_handler,
                "sequence-key-dispatch-authorized",
                reader.active_generation if reader is not None else 0,
                monotonic(),
                event_id=snapshot.current_event_id,
                line_id=snapshot.current_line_id,
                occurrence_id=lease.occurrence_id,
                next_event_count=len(snapshot.expected_successor_ids),
                dispatch_id=advanced.dispatch_id,
                **context,
            )
            self._nav.status.publish()
            successor = cursor.deterministic_visual_successor()
            if (
                event.is_speech
                and successor is not None
                and successor.is_speech
                and successor.control != "manual"
            ):
                return replace(
                    attempt,
                    retry=partial(self.dispatch, retry_lease=lease),
                )
            return attempt

    def visual_guard(self, reader: LiveDialogReader | None) -> Callable[[], bool]:
        app = self._app
        if reader is None or reader.advance.require_visible is not True:
            return lambda: True
        with reader.state_lock:
            context = FrameContext.capture_locked(reader)
        same = context.latest.equivalent_to(
            context.routed.frame, reader.frame_equivalent, app.error_handler
        )
        return lambda: same and context.visible_locked(reader)

    @staticmethod
    def _refusal_locked(
        reader: LiveDialogReader | None,
        event_id: str | None = None,
    ) -> str | None:
        if not advance_request_current_locked(reader, event_id):
            return "reading-control-barrier"
        if reader is None:
            return None
        if reader.frames.uncertain is True:
            return "visual-wait"
        if (
            isinstance(reader, LiveDialogReader)
            and not reader.layout_navigation_allowed()
        ):
            return "layout-navigation-disabled"
        if (
            reader.paused is True
            or reader.emergency_stopped is True
            or reader.is_shutting_down is True
            or reader.stop_event.is_set() is True
            or reader.suppressed_generation == reader.active_generation
        ):
            return "reading-control-barrier"
        return None
