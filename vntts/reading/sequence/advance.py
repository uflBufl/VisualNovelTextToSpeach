"""Authorize automatic input against current visual and sequence evidence."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading.advance.request import (
    AutoAdvanceAttempt,
    advance_request_current_locked,
)
from vntts.reading.auto_advance_policy import auto_advance_allowed
from vntts.reading.live import LiveDialogReader
from vntts.reading.pipeline.recorder import deliver_event
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import StoryCursorError, StoryCursorState

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.sequence.navigation import ReadingNavigation


class SequenceAdvance:
    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app

    def callback(self) -> Callable[[], object] | None:
        app = self._app
        if not app.settings.auto_advance_enabled or not auto_advance_allowed(
            app.settings.capture_mode,
            app.settings.live_sequence_mode,
        ):
            return None
        if app.settings.live_sequence_mode == "audio-auto":
            if not self._nav.audio_active():
                return None
            return self.dispatch
        return app._auto_advance_dialog

    def dispatch(
        self, *, retry_lease: SequenceEventLease | None = None
    ) -> AutoAdvanceAttempt:
        app = self._app
        # Notify in input order once both the cursor and the reader are unlocked.
        with ExitStack() as authorization, ExitStack() as reports, self._nav.lock:
            cursor = self._nav.cursor
            if (
                cursor is None
                or app.settings.live_sequence_mode != "audio-auto"
                or (retry_lease is None and not cursor.can_auto_advance)
            ):
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            event = cursor.current_event
            if event is None:
                return AutoAdvanceAttempt(False, "cursor-not-auto-advance-eligible")
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if lease not in self._nav.terminal_routes:
                return AutoAdvanceAttempt(False, "event-route-not-terminal")
            if retry_lease is not None:
                if (
                    lease != retry_lease
                    or lease != self._nav.prefix_dispatch_lease
                    or lease not in self._nav.advance_leases
                    or cursor.state != StoryCursorState.WAITING_TRANSITION
                ):
                    return AutoAdvanceAttempt(False, "dispatch-lease-not-current")
            elif lease in self._nav.advance_leases:
                return AutoAdvanceAttempt(False, "event-advance-already-dispatched")
            if self._nav.prefix_confirmation_event_id == cursor.current_event_id:
                return AutoAdvanceAttempt(False, "visual-wait")
            if not app._is_game_focused():
                return AutoAdvanceAttempt(False, "focus-wait")
            reader = app.live_reader
            visual_guard = self.visual_guard(reader)
            with reader.state_lock if reader is not None else nullcontext():
                refusal = self.refusal_locked(reader, event.event_id)
                if refusal is not None:
                    return refusal
                if (
                    reader is not app.live_reader
                    or cursor is not self._nav.cursor_for_lease_locked(lease)
                    or not visual_guard()
                ):
                    return AutoAdvanceAttempt(False, "visual-wait")
                advanced = app._auto_advance_dialog(
                    focus_verified=True, reports=reports
                )
                if not advanced:
                    return (
                        advanced
                        if isinstance(advanced, AutoAdvanceAttempt)
                        else AutoAdvanceAttempt(False, "dispatch-disabled")
                    )
            attempt = (
                replace(advanced, requires_cursor_confirmation=True)
                if isinstance(advanced, AutoAdvanceAttempt)
                else AutoAdvanceAttempt(
                    True, "dispatched", requires_cursor_confirmation=True
                )
            )
            if (
                cursor is not self._nav.cursor_for_lease_locked(lease)
                or reader is not app.live_reader
            ):
                return attempt
            if retry_lease is not None:
                # This press belongs to the transition already in flight.
                return attempt
            self._nav.advance_leases.add(lease)
            try:
                snapshot = cursor.dispatch_advance()
            except StoryCursorError:
                cursor.desynchronize("advance-dispatched-without-cursor-transition")
                self._nav.publish_status()
                return AutoAdvanceAttempt(False, "cursor-dispatch-failed")
            self._nav.prefix_dispatch_lease = lease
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
                dispatch_id=advanced.dispatch_id
                if isinstance(advanced, AutoAdvanceAttempt)
                else None,
                **context,
            )
            self._nav.publish_status()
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
            latest, routed = reader.latest_frame, reader.routed_frame
            run_id = reader.run_id
            version, epoch = reader.frame_version, reader.frame_route_epoch
        same = False
        if latest is not None and routed is not None:
            try:
                same = reader.frame_equivalent(routed, latest)
            except Exception as error:
                same = False
                app.error_handler(error)
        return lambda: bool(
            same
            and latest is not None
            and routed is not None
            and reader.latest_frame_visible
            and reader.run_id == run_id
            and reader.frame_version == version
            and reader.frame_route_epoch == epoch
            and reader.latest_frame is latest
            and reader.routed_frame is routed
        )

    @staticmethod
    def refusal_locked(
        reader: LiveDialogReader | None,
        event_id: str | None = None,
    ) -> AutoAdvanceAttempt | None:
        if not advance_request_current_locked(reader, event_id):
            return AutoAdvanceAttempt(False, "reading-control-barrier")
        if reader is None:
            return None
        if reader.observation_uncertain is True:
            return AutoAdvanceAttempt(False, "visual-wait")
        if (
            isinstance(reader, LiveDialogReader)
            and not reader.layout_navigation_allowed()
        ):
            return AutoAdvanceAttempt(False, "layout-navigation-disabled")
        if (
            reader.paused is True
            or reader.emergency_stopped is True
            or reader.is_shutting_down is True
            or reader.stop_event.is_set() is True
            or reader.suppressed_generation == reader.active_generation
        ):
            return AutoAdvanceAttempt(False, "reading-control-barrier")
        return None
