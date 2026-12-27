"""Match observations and commit only transitions owned by the current frame."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from vntts.dialog import is_symbol_only_text
from vntts.reading import dialogue_keys
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryMatchingCancelled,
    StoryObservationMatch,
)
from vntts.reading.live_ocr.contracts import SilentDialogRoute
from vntts.reading.recognition import StoryObservationLease
from vntts.reading.sequence.contracts import SequenceCursor, SequenceEventLease
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursorSnapshot,
    StoryCursorState,
)
from vntts.reading.sequence.observation import ObservationResult, ObservationSearch
from vntts.reading.transition import (
    ReadingTransition,
    TransitionKind,
    decide_transition,
)
from vntts.settings import is_live_sequence_audio_mode

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.sequence.navigation import ReadingNavigation


class ObservedEvent(NamedTuple):
    snapshot: StoryCursorSnapshot
    line: ChapterDialogue | None
    method: str


def _silent_sequence_successor(
    cursor: SequenceCursor, text: str, *, shadow: bool
) -> LiveSequenceEvent | None:
    if not is_symbol_only_text(text):
        return None
    # Shadow tracking also follows an unambiguous path without playing audio.
    current = cursor.current_event
    if (
        shadow
        and cursor.state != StoryCursorState.PLAYING
        and current is not None
        and current.control in {"automatic", "passive"}
    ):
        event = cursor.deterministic_upcoming_visible_event()
    else:
        event = cursor.deterministic_visual_successor()
    return event if event is not None and event.kind == "silent" else None


class SequenceTransitions:
    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app

    def reading_transition_locked(self, character: str, text: str) -> ReadingTransition:
        app = self._app
        cursor = self._nav.cursor
        dispatched = (
            cursor is not None
            and app.settings.live_sequence_mode == "audio-auto"
            and cursor.state == StoryCursorState.WAITING_TRANSITION
        )
        current = (
            self._nav.canonical_line_locked(cursor.current_event_id)
            if dispatched and cursor is not None
            else self.admitted_line_locked()
        )
        return decide_transition(
            character,
            text,
            current=current,
            expected=self.expected_prefix_line_locked(),
            dispatched=dispatched,
        )

    def uncertain_locked(self) -> bool:
        self._nav.invalidate_observation_locked()
        if self.dispatched_successor_locked() is not None:
            return True
        self._nav.prefix_dispatch_lease = None
        return False

    def finish_dialogue(self) -> bool:
        with self._nav.lock:
            cursor = self._nav.cursor
            if (
                cursor is not None
                and self._nav.audio_active()
                and cursor.state
                not in {StoryCursorState.UNSYNCHRONIZED, StoryCursorState.ANCHORING}
            ):
                return False
        self._app.dialog_handler("Narrator", "")
        return True

    def route_dialogue(
        self, character: str, text: str, lease: StoryObservationLease
    ) -> tuple[ChapterDialogue, str] | SilentDialogRoute | bool:
        """Accept plain dialogue or bind a sequence match to its indexed speech."""
        app, nav = self._app, self._nav
        observation = self.observe(character, text, lease=lease)
        with nav.lock:
            if app.recognition.lease_locked(lease).stale:
                return False
            cursor = nav.cursor
            if observation is not None and (
                cursor is None or cursor.snapshot() != observation.snapshot
            ):
                return False
            if not nav.audio_active():
                return True
            if observation is None or cursor is None:
                # A later exact frame may still establish the initial anchor.
                return False
            snapshot, observed_line, match_result = observation
            event = cursor.current_event
            if snapshot.state == StoryCursorState.DESYNCHRONIZED or event is None:
                return False
            if event.kind == "silent" and observed_line is None:
                if not nav.mark_silence_locked(event.event_id):
                    return False
                app.dialog_handler(character or "Narrator", text)
                return SilentDialogRoute(event.event_id)
            if not event.is_speech or observed_line is None:
                return False
            return observed_line, match_result

    def observe(
        self,
        character: str,
        text: str,
        *,
        lease: StoryObservationLease | None = None,
    ) -> ObservedEvent | None:
        app, nav = self._app, self._nav
        with nav.lock:
            lease = app.recognition.lease_locked(lease)
            cursor = nav.cursor
            if (
                lease.stale
                or cursor is None
                or nav.plan is None
                or app.settings.live_sequence_mode == "off"
            ):
                return None
            event = cursor.current_event
            if (
                event is not None
                and event.kind == "silent"
                and app.settings.live_sequence_mode == "audio-auto"
                and cursor.can_auto_advance
                and is_symbol_only_text(text)
            ):
                return ObservedEvent(cursor.snapshot(), None, "expected-silent-symbols")
            transition = self.reading_transition_locked(character, text)
            if transition.kind is TransitionKind.AMBIGUOUS:
                return None
            if transition.kind is TransitionKind.CURRENT:
                assert event is not None and transition.current is not None
                # The current line was already read through canonical_line_locked.
                if app.recognition.lease_locked(lease).stale:
                    return None
                app.dialogue_matcher.select_line(transition.current)
                lease.advance(app.dialogue_matcher.current_match)
                self._confirm_prefix_locked(event.event_id, transition.current)
                if app.recognition.lease_locked(lease).stale:
                    return None
                return ObservedEvent(
                    cursor.snapshot(), transition.current, "expected-owned-exact"
                )

            candidates = nav.candidates_locked()
            assert candidates is not None
            if candidates.current is not None:
                silent = _silent_sequence_successor(
                    cursor, text, shadow=app.settings.live_sequence_mode == "shadow"
                )
                if silent is not None:
                    if app.recognition.lease_locked(lease).stale:
                        return None
                    previous = cursor.snapshot()
                    snapshot = cursor.anchor_event(
                        silent.event_id, "visual-transition-confirmed"
                    )
                    return self._publish_locked(
                        lease,
                        previous,
                        ObservedEvent(snapshot, None, "expected-silent-symbols"),
                    )
            search = ObservationSearch(
                recognition=app.recognition,
                lease=lease,
                matcher=app.recognition.snapshot_locked(lease.request_cancelled),
                candidates=candidates,
                audio=nav.audio_active(),
                fully_observed_line_id=app.recognition.fully_observed_line_id(),
                allow_recovery=app.live_reader is not None
                and cursor.state != StoryCursorState.PLAYING,
            )

        try:
            reserved = self._reserve_prefix(transition, text, lease)
            result = search.resolve(character, text, reserved)
        except StoryMatchingCancelled:
            lease.stale = True
            return None

        with nav.lock:
            if app.recognition.lease_locked(lease).stale:
                return None
            if transition.expected is not None and not self._owns_dispatch_locked(
                transition.expected
            ):
                lease.stale = True
                return None
            return self._commit_locked(cursor, search, result)

    def _owns_dispatch_locked(self, expected: ChapterDialogue) -> bool:
        successor = self.dispatched_successor_locked()
        return successor is not None and successor.line_id == expected.line_id

    def _reserve_prefix(
        self, transition: ReadingTransition, text: str, lease: StoryObservationLease
    ) -> StoryObservationMatch | None:
        expected = transition.expected
        if expected is None:
            return None
        app, nav = self._app, self._nav
        # The dispatch can be withdrawn while the audio catalog is preparing a WAV.
        # A failed reservation can only fall back to matching on the original dispatch.
        reserved = False
        if transition.supports_successor:
            with nav.lock:
                if (
                    app.recognition.lease_locked(lease).stale
                    or self.expected_prefix_line_locked() != expected
                ):
                    raise StoryMatchingCancelled
                backend = app.speech_backend
                if isinstance(backend, GeneratedAudioFallbackBackend):
                    lease.prefix_reservations = backend.generated_reservations
            reserved = app.audio_routing.reserve_prefix(expected)
        with nav.lock:
            if (
                app.recognition.lease_locked(lease).stale
                or not self._owns_dispatch_locked(expected)
                or (reserved and self.expected_prefix_line_locked() != expected)
            ):
                raise StoryMatchingCancelled
            self._report_prefix_gate_locked(
                "owned-prefix-accepted"
                if reserved
                else "prefix-text-mismatch"
                if not transition.text_matches
                else "prefix-speaker-mismatch"
                if not transition.speaker_matches
                else "generated-reservation-failed",
                line_id=expected.line_id,
                normalized_text_characters=len(dialogue_keys.normalized(text)),
                prefix_matches=transition.text_matches,
                speaker_matches=transition.speaker_matches,
                reservation_ready=reserved,
            )
        if not reserved:
            return None
        complete = transition.kind is TransitionKind.SUCCESSOR_COMPLETE
        return StoryObservationMatch(
            expected,
            "expected-owned-exact" if complete else "expected-owned-prefix",
            complete=complete,
            prefix=not complete,
        )

    def _commit_locked(
        self,
        cursor: SequenceCursor,
        search: ObservationSearch,
        result: ObservationResult,
    ) -> ObservedEvent | None:
        """Only the live owner may publish the private match or change the cursor."""
        app, nav = self._app, self._nav
        previous = cursor.snapshot()
        app.dialogue_matcher.last_resolution_diagnostics = (
            search.matcher.last_resolution_diagnostics
        )
        scope = search.candidates
        match = result.match
        if scope.current is None:
            line = match.line
            snapshot = (
                None
                if line is None or line.line_id is None
                else cursor.observe_line(line.line_id)
            )
        else:
            snapshot, match = self._apply_observation_locked(
                cursor, result, scope.event_ids
            )
        if snapshot is None:
            if result.indexed is not None:
                nav.recovery.remember_locked(
                    result.indexed, previous.current_event_id, scope.successors
                )
            if not app.recognition.lease_locked(search.lease).stale:
                self._report_miss_locked(search, previous, match.method)
            return None

        # A private matcher can suggest a prefix the cursor refused. Only select
        # an accepted line, and bind speech to the checked index before notifying.
        line = match.line
        if line is not None and snapshot.state != StoryCursorState.DESYNCHRONIZED:
            if search.audio:
                line = result.canonical
                if line is None or line.line_id != snapshot.current_line_id:
                    cursor.desynchronize("canonical-line-integrity-failed")
                    nav.status.publish()
                    return None
            app.dialogue_matcher.select_line(line)
        return self._publish_locked(
            search.lease,
            previous,
            ObservedEvent(snapshot, line, match.method),
            complete=match.complete,
        )

    def _publish_locked(
        self,
        lease: StoryObservationLease,
        previous: StoryCursorSnapshot,
        observed: ObservedEvent,
        *,
        complete: bool = False,
    ) -> ObservedEvent | None:
        app, nav = self._app, self._nav
        snapshot, line, method = observed
        # Only our own cursor change can advance the lease. A synchronous callback
        # may stop reading or start another observation, even at the same event.
        lease.advance(app.dialogue_matcher.current_match, snapshot)
        if app.recognition.lease_locked(lease).stale:
            return None
        reader = app.live_reader
        if (
            app.settings.live_sequence_mode == "audio-auto"
            and snapshot.state != StoryCursorState.DESYNCHRONIZED
            and complete
            and line is not None
            and snapshot.current_event_id is not None
            and snapshot.current_event_id == nav.prefix_confirmation_event_id
        ):
            self._confirm_prefix_locked(snapshot.current_event_id, line)
            if app.recognition.lease_locked(lease).stale:
                return None
        if (
            previous.state == StoryCursorState.WAITING_TRANSITION
            and snapshot.state != StoryCursorState.DESYNCHRONIZED
            and snapshot.current_event_id != previous.current_event_id
            and reader is not None
        ):
            reader.advance.confirm_pending()
            if app.recognition.lease_locked(lease).stale:
                return None
        app.pipeline_event_handler(
            f"sequence-{app.settings.live_sequence_mode}",
            reader.active_generation if reader is not None else 0,
            monotonic(),
            state=snapshot.state.value,
            previous_event_id=previous.current_event_id,
            event_id=snapshot.current_event_id,
            line_id=None if line is None else snapshot.current_line_id,
            next_event_count=len(snapshot.expected_successor_ids),
            reason=snapshot.reason,
            match_result=method,
        )
        if app.recognition.lease_locked(lease).stale:
            return None
        nav.status.publish()
        return None if app.recognition.lease_locked(lease).stale else observed

    def _apply_observation_locked(
        self,
        cursor: SequenceCursor,
        result: ObservationResult,
        candidate_event_ids: tuple[str, ...],
    ) -> tuple[StoryCursorSnapshot | None, StoryObservationMatch]:
        match = result.match
        chapter = result.chapter
        chapter_line = None if chapter is None else chapter.line
        chapter_event = (
            None
            if chapter_line is None or chapter_line.line_id is None
            else cursor.plan.event_for_line(chapter_line.line_id)
        )
        line = match.line
        resolved_event = (
            None
            if line is None or line.line_id is None
            else cursor.plan.event_for_line(line.line_id)
        )
        observed_event = chapter_event or resolved_event
        if (
            observed_event is not None
            and observed_event.event_id != cursor.current_event_id
            and observed_event.event_id in self._nav.admissions
        ):
            return None, StoryObservationMatch(
                None, "expected-previously-admitted-occurrence"
            )
        if (
            chapter is not None
            and chapter_event is not None
            and chapter_event.event_id not in candidate_event_ids
        ):
            return cursor.anchor_event(
                chapter_event.event_id, "observation-chapter-exact"
            ), chapter
        line = self._apply_prefix_barrier_locked(cursor, match, resolved_event)
        if line is None or line.line_id is None:
            return None, match
        return cursor.observe_bounded_line(line.line_id, candidate_event_ids), match

    def _apply_prefix_barrier_locked(
        self,
        cursor: SequenceCursor,
        observation_match: StoryObservationMatch,
        resolved_event: LiveSequenceEvent | None,
    ) -> ChapterDialogue | None:
        app = self._app
        line = observation_match.line
        if app.settings.live_sequence_mode != "audio-auto" or line is None:
            return line
        if not observation_match.prefix:
            return line

        if (
            resolved_event is not None
            and resolved_event.event_id == cursor.current_event_id
            and resolved_event.event_id == self._nav.prefix_confirmation_event_id
        ):
            return line
        # Focus or the dispatch lease can change after the audio reservation.
        if (
            observation_match.method != "expected-owned-prefix"
            or resolved_event is None
            or self.dispatched_successor_locked() != resolved_event
        ):
            return None
        self._nav.prefix_confirmation_event_id = resolved_event.event_id
        return line

    def _confirm_prefix_locked(self, event_id: str, line: ChapterDialogue) -> None:
        app = self._app
        if self._nav.prefix_confirmation_event_id != event_id:
            return
        self._nav.prefix_confirmation_event_id = None
        reader = app.live_reader
        if reader is not None and line.line_id is not None:
            reader.pipeline.canonical_full_text(line_id=line.line_id)

    def _report_prefix_gate_locked(self, reason: str, **details: object) -> None:
        app = self._app
        cursor = self._nav.cursor
        if cursor is None:
            return
        identity = (
            cursor.current_event_id,
            cursor.occurrence_id,
            app.live_reader.run_id if app.live_reader is not None else None,
            reason,
            *details.items(),
        )
        if identity == self._nav.last_prefix_gate:
            return
        self._nav.last_prefix_gate = identity
        app.pipeline_event_handler(
            "sequence-prefix-gate",
            app.live_reader.active_generation if app.live_reader is not None else 0,
            monotonic(),
            event_id=cursor.current_event_id,
            occurrence_id=cursor.occurrence_id,
            reason=reason,
            **details,
        )

    def expected_prefix_line_locked(
        self, *, report_gate: bool = False
    ) -> ChapterDialogue | None:
        event = self.dispatched_successor_locked(report_gate=report_gate)
        if event is None:
            return None
        return self._declared_generated_line_locked(event, report_gate=report_gate)

    def dispatched_line_locked(self) -> ChapterDialogue | None:
        successor = self.dispatched_successor_locked()
        if successor is None:
            return None
        return self._nav.canonical_line_locked(successor.event_id)

    def admitted_line_locked(self) -> ChapterDialogue | None:
        app = self._app
        cursor = self._nav.cursor
        if (
            cursor is not None
            and app.settings.live_sequence_mode == "audio-auto"
            and app.game_focused
            and cursor.state in {StoryCursorState.LOCKED, StoryCursorState.PLAYING}
            and cursor.current_event_id is not None
            and self._nav.has_admission_locked(
                SequenceEventLease(cursor.current_event_id, cursor.occurrence_id)
            )
        ):
            return self._nav.canonical_line_locked(cursor.current_event_id)
        return None

    def dispatched_successor_locked(
        self, *, report_gate: bool = False
    ) -> LiveSequenceEvent | None:
        app = self._app
        cursor = self._nav.cursor
        if (
            cursor is None
            or app.settings.live_sequence_mode != "audio-auto"
            or cursor.state != StoryCursorState.WAITING_TRANSITION
            or cursor.current_event_id is None
        ):
            return None
        reason = None
        if not app.game_focused:
            reason = "game-focus-not-owned"
        elif self._nav.prefix_dispatch_lease != SequenceEventLease(
            cursor.current_event_id, cursor.occurrence_id
        ):
            reason = "dispatch-lease-not-current"
        reader = app.live_reader
        if reason is None and reader is not None:
            if reader.advance.failed_generation == reader.active_generation:
                reason = "advance-confirmation-timed-out"
            elif reader.paused is True:
                reason = "reading-paused"
            elif reader.emergency_stopped is True or reader.stop_event.is_set() is True:
                reason = "reading-stopped"
        if reason is not None:
            if report_gate:
                self._report_prefix_gate_locked(reason)
            return None
        successor = cursor.deterministic_visual_successor()
        if successor is None and report_gate:
            self._report_prefix_gate_locked("no-deterministic-speech-successor")
        return successor

    def _declared_generated_line_locked(
        self, event: LiveSequenceEvent | None, *, report_gate: bool = False
    ) -> ChapterDialogue | None:
        app = self._app
        if event is None or not event.is_speech:
            if report_gate:
                self._report_prefix_gate_locked("no-deterministic-speech-successor")
            return None
        line = self._nav.canonical_line_locked(event.event_id)
        backend = app.speech_backend
        if line is None:
            reason = "canonical-line-integrity-failed"
        elif not isinstance(backend, GeneratedAudioFallbackBackend):
            reason = "generated-backend-unavailable"
        elif backend.library is None:
            reason = "generated-library-unavailable"
        elif not backend.declares_generated_audio(line):
            reason = "generated-entry-unavailable"
        else:
            reason = "owned-successor-eligible"
        if report_gate and reason != "owned-successor-eligible":
            self._report_prefix_gate_locked(
                reason, target_event_id=event.event_id, line_id=event.line_id
            )
        return line if reason == "owned-successor-eligible" else None

    def _report_miss_locked(
        self, search: ObservationSearch, previous: StoryCursorSnapshot, method: str
    ) -> None:
        app = self._app
        generation = app.live_reader.active_generation if app.live_reader else 0
        diagnostics = dict(search.matcher.last_resolution_diagnostics)
        diagnostics.pop("match_result", None)
        app.pipeline_event_handler(
            "sequence-candidate-miss",
            generation,
            monotonic(),
            state=previous.state.value,
            event_id=previous.current_event_id,
            candidate_event_ids=tuple(
                event.event_id for event in search.candidates.successors
            ),
            match_result=method,
            **diagnostics,
        )
        if not app.recognition.lease_locked(search.lease).stale:
            self._nav.status.publish()

    def stable_frame_owner(self) -> str | None:
        app = self._app
        with self._nav.lock:
            cursor = self._nav.cursor
            if cursor is None or not is_live_sequence_audio_mode(
                app.settings.live_sequence_mode
            ):
                return None
            return cursor.current_event_id

    def ocr_purpose(self) -> str | None:
        """Describe the cursor context for each OCR cycle."""
        app = self._app
        with self._nav.lock:
            cursor = self._nav.cursor
            if not self._nav.audio_active():
                return "legacy"
            if cursor is None:
                return None
            if cursor.state in {
                StoryCursorState.UNSYNCHRONIZED,
                StoryCursorState.ANCHORING,
            }:
                return "initial-anchor"
            if cursor.state in {
                StoryCursorState.MANUAL,
                StoryCursorState.DESYNCHRONIZED,
            }:
                return "explicit-recovery"
            if (
                app.live_reader is not None
                and app.live_reader.frames.uncertain is True
                and self.owns_current_locked()
            ):
                return "current-canonical-recheck"
            if self.expected_prefix_line_locked(report_gate=True) is not None:
                return "expected-successor-prefix"
            reader = app.live_reader
            if (
                app.settings.live_sequence_mode == "audio-auto"
                and cursor.state == StoryCursorState.WAITING_TRANSITION
                and reader is not None
                and reader.advance.failed_generation == reader.active_generation
                and reader.advance.last_dispatched_generation
                == reader.active_generation
            ):
                return "post-advance-recovery"
            if (
                app.settings.live_sequence_mode == "audio-auto"
                and cursor.state == StoryCursorState.WAITING_TRANSITION
                and (event := cursor.deterministic_visual_successor()) is not None
                and self._declared_generated_line_locked(event) is not None
            ):
                return "bounded-transition-confirmation"
            return (
                self._bounded_successor_ocr_purpose_locked(cursor)
                or "visible-dialogue-confirmation"
            )

    def _bounded_successor_ocr_purpose_locked(
        self, cursor: SequenceCursor
    ) -> str | None:
        if self._nav.prefix_confirmation_event_id == cursor.current_event_id:
            return None
        if not cursor.can_confirm_visual_transition:
            return None
        candidates = cursor.bounded_visible_successors()
        deterministic = cursor.deterministic_visual_successor()
        if candidates and (
            deterministic is None
            or len(candidates) != 1
            or candidates[0].event_id != deterministic.event_id
        ):
            return "bounded-branch-disambiguation"
        return None

    def prefix_recheck_required(self) -> bool:
        app = self._app
        with self._nav.lock:
            return bool(
                self._nav.cursor is not None
                and is_live_sequence_audio_mode(app.settings.live_sequence_mode)
                and self._nav.prefix_confirmation_event_id is not None
                and self._nav.prefix_confirmation_event_id
                == self._nav.cursor.current_event_id
            )

    def owns_current_locked(self) -> bool:
        cursor = self._nav.cursor
        return bool(
            cursor is not None
            and self._nav.audio_active()
            and cursor.state in {StoryCursorState.LOCKED, StoryCursorState.PLAYING}
            and self._nav.canonical_line_locked(cursor.current_event_id) is not None
        )
