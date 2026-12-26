"""Reading session cursor, manual selections and occurrence ownership."""

from __future__ import annotations

import logging
from hashlib import sha256
from threading import Lock, RLock
from time import monotonic
from typing import TYPE_CHECKING, TypeGuard
from weakref import ReferenceType

from vntts.reading.advance.dispatch import AdvanceDispatch
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.live import LiveDialogReader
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
    from vntts.reading.dialogue_routing import DialogueDelivery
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
        self.indexed_current_recovery: (
            tuple[ChapterDialogue, str, object, int, FrameSnapshot | None] | None
        ) = None
        self.prefix_dispatch_lease: SequenceEventLease | None = None
        self.prefix_confirmation_event_id: str | None = None
        self.continuation_owner: tuple[object, object] | None = None
        self.continuation_line_ids: dict[str, tuple[str, ...]] = {}
        self.transitions = SequenceTransitions(self, app)
        self.playback = SequencePlayback(self, app)
        self.advance = AdvanceDispatch(self, app)

    def revoke_dispatch(self) -> None:
        with self.lock:
            self.prefix_dispatch_lease = None

    def invalidate_observation_locked(self) -> None:
        self._app.recognition.invalidate()
        self.indexed_current_recovery = None

    def stop_session(self) -> None:
        with self.lock:
            self.invalidate_observation_locked()
            self.prefix_dispatch_lease = None

    def _clear_admission_locked(self, *, preserve_position: bool = False) -> None:
        self.admissions.clear()
        self.playback_leases.clear()
        self.prefix_dispatch_lease = None
        if not preserve_position:
            self.indexed_current_recovery = None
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
        recovery = self._current_recovery_locked()
        if recovery is not None:
            recovery_required = True
            guidance = (
                "The visible line is indexed outside the expected story path. "
                "Read indexed current line uses the configured audio priority; "
                "then continue manually in the game, or set story position."
            )
        expected_candidate_count = len(self.expected_events())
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
            expected_candidate_count=expected_candidate_count,
            indexed_current_event_id=recovery[1] if recovery is not None else None,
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

    def anchor_options(self) -> tuple[tuple[str, str], ...]:
        with self.lock:
            return self._anchor_options_locked()

    def _anchor_options_locked(self) -> tuple[tuple[str, str], ...]:
        app = self._app
        plan = self.plan
        if plan is None or not is_live_sequence_audio_mode(
            app.settings.live_sequence_mode
        ):
            return ()
        options = []
        for chapter in plan.chapters:
            entries = set(chapter.entry_event_ids)
            for event_id in chapter.event_ids:
                event = plan.events[event_id]
                if event.kind not in {"speech", "silent"}:
                    continue
                line = (
                    None
                    if event.line_id is None
                    else app.dialogue_matcher.line_for_id(event.line_id)
                )
                speaker = line.speaker if line is not None else "Silent"
                text = line.text if line is not None else "silent dialogue"
                preview = text if len(text) <= 90 else f"{text[:87]}..."
                entry = "entry; " if event_id in entries else ""
                label = (
                    f"Chapter {chapter.chapter}, {entry}sequence {event.sequence} - "
                    f"{speaker}: {preview} [{event_id}]"
                )
                options.append((label, event_id))
        return tuple(options)

    def expected_events(self) -> tuple[LiveSequenceEvent, ...]:
        with self.lock:
            return self._expected_events_locked()

    def _expected_events_locked(self) -> tuple[LiveSequenceEvent, ...]:
        app = self._app
        cursor = self.cursor
        if cursor is None or not is_live_sequence_audio_mode(
            app.settings.live_sequence_mode
        ):
            return ()
        if cursor.state in {
            StoryCursorState.UNSYNCHRONIZED,
            StoryCursorState.ANCHORING,
            StoryCursorState.PLAYING,
        }:
            return ()
        if (
            cursor.state == StoryCursorState.LOCKED
            and not cursor.can_confirm_visual_transition
        ):
            return ()
        return cursor.bounded_visible_successors()

    def expected_options(self) -> tuple[tuple[str, str], ...]:
        with self.lock:
            return self._expected_options_locked()

    def _expected_options_locked(self) -> tuple[tuple[str, str], ...]:
        app = self._app
        options = []
        for event in self._expected_events_locked():
            line = (
                None
                if event.line_id is None
                else app.dialogue_matcher.line_for_id(event.line_id)
            )
            speaker = line.speaker if line is not None else "Silent"
            text = line.text if line is not None else "silent dialogue"
            preview = text if len(text) <= 90 else f"{text[:87]}..."
            options.append(
                (
                    f"{speaker}: {preview} (line {event.sequence})",
                    event.event_id,
                )
            )
        return tuple(options)

    def select_expected(self, event_id: str) -> bool:
        app = self._app
        with self.lock:
            candidates = {
                event.event_id: event for event in self._expected_events_locked()
            }
            event = candidates.get(str(event_id))
            if self.cursor is None or event is None:
                app.status_handler(
                    "Expected story event was not selected: the candidate is stale or "
                    "outside the current bounded path"
                )
                return False
            return self._apply_selection_locked(
                event,
                reason=(
                    "visual-transition-confirmed"
                    if event.kind == "silent"
                    else "explicit-expected-selection"
                ),
                pipeline_stage="sequence-explicit-expected-selection",
                success_message=(
                    f"Expected story event selected: sequence {event.sequence}"
                ),
            )

    def _apply_selection_locked(
        self,
        event: LiveSequenceEvent,
        *,
        reason: str,
        pipeline_stage: str,
        success_message: str,
    ) -> bool:
        app = self._app
        cursor = self.cursor
        if cursor is None:
            return False
        previous_event_id = cursor.current_event_id
        delivery = app.dialogues.delivery()
        delivery.bind_position()
        running = delivery.reader is not None and delivery.reader.is_running
        line = self.canonical_line_locked(event.event_id)
        if delivery.cancelled():
            return False
        if self._reject_missing_line(
            event,
            line,
            pipeline_stage,
            previous_event_id,
        ):
            return False
        self._clear_admission_locked()
        if running and not delivery.replace_queue("explicit-sequence-replacement"):
            return False
        cursor.anchor_event(event.event_id, reason)
        if line is not None:
            app.dialogue_matcher.select_line_id(line.line_id)
        delivery.bind_position()
        if line is None and not self.mark_silence_locked(event.event_id):
            return False
        if running:
            accepted = self._deliver_explicit_line(delivery, line)
            if delivery.cancelled():
                return False
            if not accepted:
                self._report_queue_failure(
                    cursor,
                    event,
                    pipeline_stage,
                    previous_event_id,
                )
                return False
        else:
            self.explicit_anchor_pending = True
            app.dialog_handler(
                line.speaker if line is not None else "Narrator",
                line.text if line is not None else "Silent dialogue",
            )
            if delivery.cancelled():
                return False
        self._report_selection(
            pipeline_stage,
            previous_event_id,
            event,
            "accepted",
        )
        if delivery.cancelled():
            return False
        self.publish_status()
        if delivery.cancelled():
            return False
        app.status_handler(success_message)
        return True

    def _reject_missing_line(
        self,
        event: LiveSequenceEvent,
        line: ChapterDialogue | None,
        pipeline_stage: str,
        previous_event_id: str | None,
    ) -> bool:
        app = self._app
        if not event.is_speech or line is not None:
            return False
        self._report_selection(
            pipeline_stage,
            previous_event_id,
            event,
            "missing-canonical-line",
        )
        self.publish_status()
        app.status_handler(
            "Story event was not selected: its canonical line is unavailable"
        )
        return True

    def _deliver_explicit_line(
        self,
        delivery: DialogueDelivery,
        line: ChapterDialogue | None,
        *,
        manual_continuation: bool = False,
    ) -> bool:
        app = self._app
        reader = delivery.reader
        if reader is None:
            return False
        if line is not None:
            try:
                if not app.dialogues.enqueue_selected(
                    delivery, line, manual_continuation=manual_continuation
                ):
                    return False
            except Exception as error:
                app.error_handler(error)
                return False
        if delivery.cancelled():
            return False
        reader.bind_current_frame_route(current=delivery.current)
        if line is None and delivery.current():
            app.dialog_handler("Narrator", "Silent dialogue")
        return delivery.current()

    def _report_queue_failure(
        self,
        cursor: SequenceCursor,
        event: LiveSequenceEvent,
        pipeline_stage: str,
        previous_event_id: str | None,
    ) -> None:
        app = self._app
        cursor.desynchronize("explicit-route-failed")
        self._report_selection(
            pipeline_stage,
            previous_event_id,
            event,
            "route-failed",
        )
        self.publish_status()
        app.status_handler(
            "Story event was selected but canonical audio could not be queued; "
            "replay or set the visible story position"
        )

    def resync(self, event_id: str) -> bool:
        app = self._app
        with self.lock:
            cursor = self.cursor
            plan = self.plan
            if (
                cursor is None
                or plan is None
                or not is_live_sequence_audio_mode(app.settings.live_sequence_mode)
            ):
                app.status_handler(
                    "Story position is unavailable: configure sequence-first manual "
                    "audio"
                )
                return False
            event = plan.events.get(str(event_id))
            if event is None or event.kind not in {"speech", "silent"}:
                app.status_handler(
                    "Story position was not changed: invalid visible event"
                )
                return False
            return self._apply_selection_locked(
                event,
                reason=(
                    "visual-transition-confirmed"
                    if event.kind == "silent"
                    else "explicit-user-resync"
                ),
                pipeline_stage="sequence-explicit-user-resync",
                success_message=(
                    f"Story position set to chapter {event.chapter}, "
                    f"sequence {event.sequence}"
                ),
            )

    def remember_recovery_locked(
        self,
        line: ChapterDialogue | None,
        previous_event_id: str | None,
        candidate_events: tuple[LiveSequenceEvent, ...],
        exact: ChapterDialogue | None,
        exact_result: str,
    ) -> None:
        app = self._app
        cursor, plan = self.cursor, self.plan
        if (
            line is not None
            or cursor is None
            or plan is None
            or cursor.state == StoryCursorState.PLAYING
        ):
            return
        if exact_result not in {"expected-exact", "expected-normalized-exact"}:
            exact = None
        exact_event = (
            plan.event_for_line(exact.line_id)
            if exact is not None and exact.line_id
            else None
        )
        allowed = {event.event_id for event in candidate_events}
        if (
            exact is not None
            and exact_event is not None
            and exact_event.event_id != previous_event_id
            and exact_event.event_id not in allowed
        ):
            reader = app.live_reader
            self.indexed_current_recovery = (
                exact,
                exact_event.event_id,
                getattr(reader, "run_id", None),
                app.observation_serial,
                reader.frames.observed
                if isinstance(reader, LiveDialogReader)
                else None,
            )

    def _current_recovery_locked(
        self,
    ) -> tuple[ChapterDialogue, str, object, int, FrameSnapshot | None] | None:
        app = self._app
        recovery = self.indexed_current_recovery
        reader = getattr(app, "live_reader", None)
        if (
            recovery is None
            or reader is None
            or app.shutdown_requested.is_set()
            or reader.emergency_stopped is True
            or recovery[2] != getattr(reader, "run_id", None)
            or recovery[3] != app.observation_serial
        ):
            return None
        if isinstance(reader, LiveDialogReader):
            captured = recovery[4]
            with reader.state_lock:
                context = FrameContext.capture_locked(reader)
            latest = context.latest
            if captured is None or captured.frame is None or not latest.visible:
                return None
            if not captured.same_capture(latest) and (
                captured.frame is latest.frame
                or not latest.equivalent_to(
                    captured.frame, reader.frame_equivalent, app.error_handler
                )
            ):
                return None
            with reader.state_lock:
                if not context.is_current_locked(reader):
                    return None
        return recovery

    def read_indexed_current(self) -> bool:
        """Explicitly read the displayed indexed recovery; never infer a graph edge."""
        app = self._app
        with self.lock:
            delivery = app.dialogues.delivery()
            delivery.bind_position()
            recovery = self._current_recovery_locked()
            cursor = self.cursor
            if (
                recovery is None
                or recovery is not self.indexed_current_recovery
                or cursor is None
                or delivery.cancelled()
            ):
                return False
            line, event_id, _run, _serial, _frame = recovery
            self._clear_admission_locked()
            if not delivery.replace_queue("indexed-current-recovery"):
                return False
            cursor.anchor_event(event_id, "explicit-indexed-current-read")
            app.dialogue_matcher.select_line_id(line.line_id)
            delivery.bind_position()
            accepted = self._deliver_explicit_line(
                delivery, line, manual_continuation=True
            )
            if delivery.cancelled():
                return False
            if not accepted:
                cursor.desynchronize("explicit-route-failed")
                delivery.bind_position()
            self.publish_status()
        if delivery.cancelled():
            return False
        app.status_handler(
            "Reading indexed current line; continue manually in the game"
            if accepted
            else "Indexed current line could not be queued"
        )
        return accepted

    def _report_selection(
        self,
        stage: str,
        previous_event_id: str | None,
        event: LiveSequenceEvent,
        outcome: str,
    ) -> None:
        app = self._app
        generation = (
            app.live_reader.active_generation if app.live_reader is not None else 0
        )
        app.pipeline_event_handler(
            stage,
            generation,
            monotonic(),
            previous_event_id=previous_event_id,
            event_id=event.event_id,
            line_id=event.line_id,
            reason=self.cursor.reason if self.cursor is not None else None,
            outcome=outcome,
        )
