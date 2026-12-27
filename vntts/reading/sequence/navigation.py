"""Reading session cursor, plan and occurrence ownership."""

from __future__ import annotations

import logging
from hashlib import sha256
from threading import Lock, RLock
from typing import TYPE_CHECKING, TypeGuard
from weakref import ReferenceType

from vntts.reading.advance.dispatch import AdvanceDispatch
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.sequence.contracts import (
    SequenceCursor,
    SequenceEventLease,
    SequencePlan,
)
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursor,
    StoryCursorState,
)
from vntts.reading.sequence.playback import SequencePlayback
from vntts.reading.sequence.recovery import SequenceRecovery
from vntts.reading.sequence.status import (
    LiveSequenceStatus,
    SequenceUnavailableReason,
    load_sequence_unavailable_reason,
    sequence_unavailable_notice,
)
from vntts.reading.sequence.transitions import SequenceTransitions
from vntts.settings import is_live_sequence_audio_mode

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.tracking import SpeechChunk


def _is_story_cursor(value: object) -> TypeGuard[SequenceCursor]:
    return isinstance(value, SequenceCursor)


class ReadingNavigation:
    """Own the cursor and the permissions issued for each visit to a story event."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self.unavailable_reason: SequenceUnavailableReason | None = None
        self._unavailable_context: tuple[object, ...] | None = None
        self.prefetch_lock = Lock()
        self.prefetch_keys: set[tuple[object, ...]] = set()
        self.terminal_routes: dict[SequenceEventLease, str] = {}
        self.advance_leases: set[SequenceEventLease] = set()
        # OCR needs the occurrence after playback releases the original chunk.
        self.admissions: dict[str, dict[int, ReferenceType[SpeechChunk]]] = {}
        self.playback_leases: set[SequenceEventLease] = set()
        self.lock = RLock()
        self.plan: SequencePlan | None = None
        self.cursor: SequenceCursor | None = None
        self.explicit_anchor_pending = False
        self.last_prefix_gate: tuple[object, ...] | None = None
        self.prefix_dispatch_lease: SequenceEventLease | None = None
        self.prefix_confirmation_event_id: str | None = None
        self.continuation_owner: tuple[object, object] | None = None
        self.continuation_line_ids: dict[str, tuple[str, ...]] = {}
        self.recovery = SequenceRecovery(self, app)
        self.transitions = SequenceTransitions(self, app)
        self.playback = SequencePlayback(self, app)
        self.advance = AdvanceDispatch(self, app)

    def revoke_dispatch(self) -> None:
        with self.lock:
            self.prefix_dispatch_lease = None

    def invalidate_observation_locked(self) -> None:
        self._app.recognition.invalidate()
        self.recovery.discard_locked()

    def stop_session(self) -> None:
        with self.lock:
            self.invalidate_observation_locked()
            self.prefix_dispatch_lease = None

    def _clear_admission_locked(self, *, preserve_position: bool = False) -> None:
        self.admissions.clear()
        self.playback_leases.clear()
        self.prefix_dispatch_lease = None
        if not preserve_position:
            self.recovery.discard_locked()
            self.prefix_confirmation_event_id = None
            self.last_prefix_gate = None

    def has_admission_locked(self, lease: SequenceEventLease) -> bool:
        occurrences = self.admissions.get(lease.event_id)
        return occurrences is not None and lease.occurrence_id in occurrences

    def admitted_chunk_locked(self, lease: SequenceEventLease) -> SpeechChunk | None:
        occurrences = self.admissions.get(lease.event_id)
        owner = None if occurrences is None else occurrences.get(lease.occurrence_id)
        return None if owner is None else owner()

    def canonical_line_locked(
        self, event_id: str | None, *, observed_line_id: str | None = None
    ) -> ChapterDialogue | None:
        """Return the checksum-bound story payload owned by one plan event.

        OCR and visual tracking may identify an event, but they are never speech
        payload authorities. Every sequence speech route crosses this boundary
        and receives speaker/text from the story index selected by the plan's
        line identity.
        """
        app = self._app
        plan = self.plan
        if plan is None or event_id is None:
            return None
        event = plan.events.get(str(event_id))
        if event is None or not event.is_speech or not event.line_id:
            return None
        if observed_line_id is not None and str(observed_line_id) != event.line_id:
            return None
        if plan.event_for_line(event.line_id) != event:
            return None
        line = app.dialogue_matcher.line_for_id(event.line_id)
        if line is None or line.line_id != event.line_id or not line.text_sha256:
            return None
        if sha256(line.text.encode("utf-8")).hexdigest() != line.text_sha256:
            return None
        return line

    def cursor_for_lease_locked(
        self, lease: SequenceEventLease
    ) -> SequenceCursor | None:
        cursor = self.cursor
        if (
            cursor is None
            or cursor.current_event_id != lease.event_id
            or cursor.occurrence_id != lease.occurrence_id
        ):
            return None
        return cursor

    def seal_route_locked(
        self, cursor: SequenceCursor, lease: SequenceEventLease, route: str
    ) -> bool:
        existing = self.terminal_routes.setdefault(lease, route)
        if existing != route:
            cursor.desynchronize("conflicting-terminal-audio-route")
            self.publish_status()
            return False
        return True

    def start_session(self, *, preserve_position: bool = False) -> None:
        with self.lock:
            self._clear_admission_locked(preserve_position=preserve_position)
            if (
                not preserve_position
                and self._app.prepared_audio.active
                and not self.audio_active()
            ):
                self._app.dialogue_matcher.current_match = None
            cursor = self.cursor
            if cursor is None:
                return
            if self.explicit_anchor_pending:
                self.explicit_anchor_pending = False
            elif not preserve_position:
                cursor.reset("live-session-started")
            self.publish_status()

    def anchor_locked(
        self,
        event: LiveSequenceEvent,
        line: ChapterDialogue | None,
        *,
        reason: str,
        pending_start: bool,
    ) -> bool:
        """Start a new occurrence only after the manual selection is authorized."""
        cursor = self.cursor
        if cursor is None:
            return False
        self._clear_admission_locked()
        cursor.anchor_event(event.event_id, reason)
        if line is not None:
            self._app.dialogue_matcher.select_line(line)
        elif not self.mark_silence_locked(event.event_id):
            return False
        self.explicit_anchor_pending = pending_start
        return True

    def mark_silence_locked(self, event_id: str) -> bool:
        cursor = self.cursor
        if cursor is None or cursor.current_event_id != event_id:
            return False
        event = cursor.current_event
        if event is None or event.kind != "silent":
            return False
        lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
        return self.seal_route_locked(cursor, lease, "silence")

    def load_plan(self) -> bool:
        with self.lock:
            return self._load_plan_locked()

    def _load_plan_locked(self) -> bool:
        app = self._app
        app.audio_routing.invalidate_context()
        self.continuation_owner = None
        self.continuation_line_ids.clear()
        self.plan = None
        self.cursor = None
        reason_context = (
            app.settings.active_profile_id,
            app.settings.game_pack,
            app.settings.story_index,
            app.settings.live_sequence_plan,
            app.settings.generated_audio_manifest,
            app.settings.read_screen_pages,
        )
        if reason_context != self._unavailable_context:
            self.unavailable_reason = (
                load_sequence_unavailable_reason(app.settings.game_pack)
                if not app.settings.read_screen_pages
                and not app.settings.live_sequence_plan
                else None
            )
            self._unavailable_context = reason_context
        self.explicit_anchor_pending = False
        with self.prefetch_lock:
            self.prefetch_keys.clear()
        self.terminal_routes.clear()
        self._clear_admission_locked()
        self.advance_leases.clear()
        if app.settings.read_screen_pages or app.settings.live_sequence_mode == "off":
            self.publish_status()
            return False
        if (
            app.settings.live_sequence_mode == "audio-auto"
            and not app.settings.live_sequence_plan
            and not app.settings.story_index
        ):
            self.publish_status()
            return False
        if not app.settings.live_sequence_plan:
            app.status_handler(
                "Sequence-first rollout disabled: configure a live sequence plan"
            )
            self.publish_status()
            return False
        if not app.settings.story_index:
            app.status_handler(
                "Sequence-first rollout disabled: configure its story index"
            )
            self.publish_status()
            return False
        try:
            plan = app.live_sequence_plan_factory(
                app.settings.live_sequence_plan,
                app.settings.story_index,
            )
            cursor = StoryCursor(plan)
            if not _is_story_cursor(cursor):
                raise TypeError(
                    "Live sequence cursor factory returned an invalid cursor"
                )
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Unable to load live sequence plan %s with story index %s",
                app.settings.live_sequence_plan,
                app.settings.story_index,
            )
            app.status_handler(f"Sequence-first rollout disabled: {error}")
            self.publish_status()
            return False
        self.plan = plan
        self.cursor = cursor
        app.status_handler(
            f"Sequence-first {app.settings.live_sequence_mode} ready: "
            f"{len(plan.events)} planned events"
        )
        self.publish_status()
        return True

    def audio_active(self) -> bool:
        app = self._app
        return bool(
            self.cursor is not None
            and is_live_sequence_audio_mode(app.settings.live_sequence_mode)
        )

    def status(self) -> LiveSequenceStatus:
        with self.lock:
            return self._status_locked()

    def try_status(self) -> LiveSequenceStatus | None:
        """Skip a UI poll while a worker owns the cursor or loads a plan."""
        if not self.lock.acquire(blocking=False):
            return None
        try:
            return self._status_locked()
        finally:
            self.lock.release()

    def set_unavailable_reason(self, reason: SequenceUnavailableReason | None) -> None:
        app = self._app
        with self.lock:
            self.unavailable_reason = (
                reason if not app.settings.live_sequence_plan else None
            )
            self.publish_status()

    def _ocr_activity(self, state: StoryCursorState) -> str:
        app = self._app
        recognized_frames = 0
        live_reader = getattr(app, "live_reader", None)
        if live_reader is not None:
            recognized_frames = live_reader.pipeline.snapshot().recognized_frames
        if state in {
            StoryCursorState.UNSYNCHRONIZED,
            StoryCursorState.ANCHORING,
        }:
            ocr_activity = (
                f"Full OCR anchoring; {recognized_frames} frame(s) recognized"
            )
        elif state in {
            StoryCursorState.DESYNCHRONIZED,
            StoryCursorState.MANUAL,
        }:
            ocr_activity = (
                f"Recovery OCR available; {recognized_frames} frame(s) recognized"
            )
        else:
            ocr_activity = f"OCR observing visible dialogue; {recognized_frames} frame(s) recognized"
        return ocr_activity

    def _status_locked(self) -> LiveSequenceStatus:
        app = self._app
        cursor = self.cursor
        mode = app.settings.live_sequence_mode
        if cursor is None:
            reason = self.unavailable_reason
            notice = sequence_unavailable_notice(reason)
            return LiveSequenceStatus(
                mode,
                "off" if mode == "off" else "unavailable",
                reason=reason.value if reason is not None else None,
                guidance=(
                    notice
                    if notice
                    else "Sequence-first routing is off."
                    if mode == "off"
                    else "Configure a valid story index and live sequence plan."
                ),
            )
        snapshot = cursor.snapshot()
        event = cursor.current_event
        line = (
            None
            if event is None or event.line_id is None
            else app.dialogue_matcher.line_for_id(event.line_id)
        )
        recovery_required = False
        if snapshot.state == StoryCursorState.UNSYNCHRONIZED:
            guidance = (
                "Waiting for one exact OCR anchor. You can set the visible story "
                "position manually."
            )
        elif snapshot.state == StoryCursorState.PLAYING:
            guidance = (
                "Canonical audio is playing; watching for the next visible dialogue."
            )
        elif snapshot.reason == "audio-output-changed":
            guidance = "Audio output changed during this line. Continue manually in the game when ready."
        elif snapshot.reason == "playback-failed":
            recovery_required = True
            guidance = (
                "Playback failed. Replay or set the visible story position before "
                "continuing."
            )
        elif snapshot.state == StoryCursorState.DESYNCHRONIZED:
            recovery_required = True
            guidance = "Story position lost. Choose the line shown in the game."
        elif snapshot.state == StoryCursorState.MANUAL:
            guidance = (
                "Make the in-game decision. Reading resumes automatically when the "
                "next dialogue appears."
            )
        elif (
            snapshot.state == StoryCursorState.WAITING_TRANSITION
            and cursor.deterministic_manual_successor() is not None
        ):
            guidance = (
                "The next planned event is a choice or manual boundary. Make the "
                "in-game decision; reading resumes when the next dialogue appears."
            )
        elif event is not None and not event.successors:
            guidance = "This is a terminal sequence event; no successor is expected."
        elif cursor.can_confirm_visual_transition:
            candidate = cursor.deterministic_visual_successor()
            if candidate is None:
                recovery_required = True
                guidance = (
                    "Make your choice in the game, then select the line on screen."
                )
            else:
                guidance = "Watching for the next recognized dialogue."
        else:
            guidance = "Waiting for canonical playback to complete."
        expected_audio_route = app.audio_routing.expected_route(event, line)
        trace = getattr(app, "last_audio_route_trace", None)
        actual_audio_route = "-"
        if (
            trace is not None
            and snapshot.current_line_id is not None
            and trace.line_id == snapshot.current_line_id
        ):
            actual_audio_route = trace.effective_source
            if trace.fallback_reason:
                actual_audio_route += f" ({trace.fallback_reason})"
        indexed_event_id = self.recovery.indexed_event_id_locked()
        if indexed_event_id is not None:
            recovery_required = True
            guidance = (
                "The visible line is indexed outside the expected story path. "
                "Read indexed current line uses the configured audio priority; "
                "then continue manually in the game, or set story position."
            )
        return LiveSequenceStatus(
            mode,
            snapshot.state.value,
            chapter=event.chapter if event is not None else None,
            sequence=event.sequence if event is not None else None,
            event_id=snapshot.current_event_id,
            line_id=snapshot.current_line_id,
            speaker=line.speaker if line is not None else None,
            text=line.text if line is not None else None,
            reason=snapshot.reason,
            next_event_count=len(snapshot.expected_successor_ids),
            recovery_required=recovery_required,
            guidance=guidance,
            expected_audio_route=expected_audio_route,
            actual_audio_route=actual_audio_route,
            ocr_activity=self._ocr_activity(snapshot.state),
            expected_candidate_count=len(self.recovery.expected_events_locked()),
            indexed_current_event_id=indexed_event_id,
            story_title=(
                app.dialogue_matcher.story_title_for(event.chapter, event.line_id)
                if event is not None
                else None
            ),
        )

    def publish_status(self) -> LiveSequenceStatus:
        app = self._app
        status = self.status()
        try:
            app.sequence_status_handler(status)
        except Exception as error:
            app.error_handler(error)
        return status
