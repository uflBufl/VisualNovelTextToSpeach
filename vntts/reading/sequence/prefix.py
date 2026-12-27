"""Early playback for a dispatched successor and proof of its full visible text."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from vntts.reading import dialogue_keys
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryMatchingCancelled,
    StoryObservationMatch,
)
from vntts.reading.sequence.contracts import SequenceCursor, SequenceEventLease
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursorSnapshot,
    StoryCursorState,
)
from vntts.reading.transition import (
    ReadingTransition,
    TransitionKind,
    decide_transition,
)

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.recognition import StoryObservationLease
    from vntts.reading.sequence.navigation import ReadingNavigation


class SequencePrefix:
    """Reserve generated audio before allowing incomplete text to move the cursor."""

    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app
        self.pending: SequenceEventLease | None = None
        self.last_gate: tuple[object, ...] | None = None

    def reset_locked(self) -> None:
        self.pending = None
        self.last_gate = None

    def waiting_locked(self) -> bool:
        return (
            self.pending is not None
            and self._nav.cursor_for_lease_locked(self.pending) is not None
        )

    def recheck_required(self) -> bool:
        with self._nav.lock:
            return self._nav.audio_active() and self.waiting_locked()

    def decide_locked(self, character: str, text: str) -> ReadingTransition:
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
            expected=self.expected_line_locked(),
            dispatched=dispatched,
        )

    def uncertain_locked(self) -> bool:
        self._nav.invalidate_observation_locked()
        if self.dispatched_successor_locked() is not None:
            return True
        self._nav.advance.revoke()
        return False

    def owns_dispatch_locked(self, expected: ChapterDialogue) -> bool:
        successor = self.dispatched_successor_locked()
        return successor is not None and successor.line_id == expected.line_id

    def reserve(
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
                    or self.expected_line_locked() != expected
                ):
                    raise StoryMatchingCancelled
                backend = app.speech_backend
                if isinstance(backend, GeneratedAudioFallbackBackend):
                    lease.prefix_reservations = backend.generated_reservations
            reserved = app.audio_routing.reserve_prefix(expected)
        with nav.lock:
            if (
                app.recognition.lease_locked(lease).stale
                or not self.owns_dispatch_locked(expected)
                or (reserved and self.expected_line_locked() != expected)
            ):
                raise StoryMatchingCancelled
            self._report_gate_locked(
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

    def accepts_locked(
        self,
        match: StoryObservationMatch,
        event: LiveSequenceEvent | None,
    ) -> bool:
        if not match.prefix or self._app.settings.live_sequence_mode != "audio-auto":
            return True
        if event is None:
            return False
        if (
            self.pending is not None
            and self.pending.event_id == event.event_id
            and self.waiting_locked()
        ):
            return True
        # Focus or input ownership can change while reserving the recording.
        return (
            match.method == "expected-owned-prefix"
            and self.dispatched_successor_locked() == event
        )

    def commit_locked(
        self, snapshot: StoryCursorSnapshot, match: StoryObservationMatch
    ) -> None:
        """The recheck belongs to the cursor move, even if delivery is cancelled."""
        if match.method == "expected-owned-prefix":
            assert snapshot.current_event_id is not None
            self.pending = SequenceEventLease(
                snapshot.current_event_id, snapshot.occurrence_id
            )
        elif self.pending is not None and not self.waiting_locked():
            self.pending = None

    def confirm_locked(self, snapshot: StoryCursorSnapshot) -> bool:
        """Release only this visit and report whether a reader callback ran."""
        if (
            not self.waiting_locked()
            or snapshot.state == StoryCursorState.DESYNCHRONIZED
            or self._app.settings.live_sequence_mode != "audio-auto"
        ):
            return False
        self.pending = None
        reader = self._app.live_reader
        if reader is None or snapshot.current_line_id is None:
            return False
        reader.pipeline.canonical_full_text(line_id=snapshot.current_line_id)
        return True

    def ocr_purpose_locked(self, cursor: SequenceCursor) -> str | None:
        app = self._app
        if self.expected_line_locked(report_gate=True) is not None:
            return "expected-successor-prefix"
        reader = app.live_reader
        if (
            app.settings.live_sequence_mode == "audio-auto"
            and cursor.state == StoryCursorState.WAITING_TRANSITION
            and reader is not None
            and reader.advance.failed_generation == reader.active_generation
            and reader.advance.last_dispatched_generation == reader.active_generation
        ):
            return "post-advance-recovery"
        if (
            app.settings.live_sequence_mode == "audio-auto"
            and cursor.state == StoryCursorState.WAITING_TRANSITION
            and (event := cursor.deterministic_visual_successor()) is not None
            and self._declared_generated_line_locked(event) is not None
        ):
            return "bounded-transition-confirmation"
        return None

    def _report_gate_locked(self, reason: str, **details: object) -> None:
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
        if identity == self.last_gate:
            return
        self.last_gate = identity
        app.pipeline_event_handler(
            "sequence-prefix-gate",
            app.live_reader.active_generation if app.live_reader is not None else 0,
            monotonic(),
            event_id=cursor.current_event_id,
            occurrence_id=cursor.occurrence_id,
            reason=reason,
            **details,
        )

    def expected_line_locked(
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
            and (
                cursor.state.allows_playback or cursor.state == StoryCursorState.PLAYING
            )
            and cursor.current_event_id is not None
            and self._nav.visits.admitted(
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
        elif self._nav.advance.dispatch_lease != SequenceEventLease(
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
                self._report_gate_locked(reason)
            return None
        successor = cursor.deterministic_visual_successor()
        if successor is None and report_gate:
            self._report_gate_locked("no-deterministic-speech-successor")
        return successor

    def _declared_generated_line_locked(
        self, event: LiveSequenceEvent | None, *, report_gate: bool = False
    ) -> ChapterDialogue | None:
        app = self._app
        if event is None or not event.is_speech:
            if report_gate:
                self._report_gate_locked("no-deterministic-speech-successor")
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
            self._report_gate_locked(
                reason, target_event_id=event.event_id, line_id=event.line_id
            )
        return line if reason == "owned-successor-eligible" else None
