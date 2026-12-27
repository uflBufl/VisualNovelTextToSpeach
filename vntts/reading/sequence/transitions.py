"""Match observations and commit only transitions owned by the current frame."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING, NamedTuple

from vntts.dialog import is_symbol_only_text
from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryMatchingCancelled,
    StoryObservationMatch,
)
from vntts.reading.live_ocr.contracts import SilentDialogRoute
from vntts.reading.recognition import StoryObservationLease
from vntts.reading.sequence.contracts import SequenceCursor
from vntts.reading.sequence.cursor import (
    LiveSequenceEvent,
    StoryCursorSnapshot,
    StoryCursorState,
)
from vntts.reading.sequence.observation import ObservationResult, ObservationSearch
from vntts.reading.transition import TransitionKind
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
            transition = nav.prefix.decide_locked(character, text)
            if transition.kind is TransitionKind.AMBIGUOUS:
                return None
            if transition.kind is TransitionKind.CURRENT:
                assert event is not None and transition.current is not None
                # The current line was already read through canonical_line_locked.
                if app.recognition.lease_locked(lease).stale:
                    return None
                snapshot = cursor.snapshot()
                app.dialogue_matcher.select_line(transition.current)
                if not self._adopt_locked(lease, snapshot, complete=True):
                    return None
                return ObservedEvent(
                    snapshot, transition.current, "expected-owned-exact"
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
            reserved = nav.prefix.reserve(transition, text, lease)
            result = search.resolve(character, text, reserved)
        except StoryMatchingCancelled:
            lease.stale = True
            return None

        with nav.lock:
            if app.recognition.lease_locked(lease).stale:
                return None
            if transition.expected is not None and not nav.prefix.owns_dispatch_locked(
                transition.expected
            ):
                lease.stale = True
                return None
            return self._commit_locked(cursor, search, result)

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
            nav.prefix.commit_locked(snapshot, match)
            app.dialogue_matcher.select_line(line)
        return self._publish_locked(
            search.lease,
            previous,
            ObservedEvent(snapshot, line, match.method),
            complete=match.complete,
        )

    def _adopt_locked(
        self,
        lease: StoryObservationLease,
        snapshot: StoryCursorSnapshot,
        *,
        complete: bool,
    ) -> bool:
        # Only our own cursor change can advance the lease. A synchronous callback
        # may stop reading or start another observation, even at the same event.
        recognition = self._app.recognition
        lease.advance(self._app.dialogue_matcher.current_match, snapshot)
        if recognition.lease_locked(lease).stale:
            return False
        if complete and self._nav.prefix.confirm_locked(snapshot):
            return not recognition.lease_locked(lease).stale
        return True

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
        if not self._adopt_locked(lease, snapshot, complete=complete):
            return None
        reader = app.live_reader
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
            and self._nav.visits.seen(observed_event.event_id)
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
        if (
            line is None
            or line.line_id is None
            or not self._nav.prefix.accepts_locked(match, resolved_event)
        ):
            return None, match
        return cursor.observe_bounded_line(line.line_id, candidate_event_ids), match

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
            return (
                self._nav.prefix.ocr_purpose_locked(cursor)
                or self._bounded_successor_ocr_purpose_locked(cursor)
                or "visible-dialogue-confirmation"
            )

    def _bounded_successor_ocr_purpose_locked(
        self, cursor: SequenceCursor
    ) -> str | None:
        if self._nav.prefix.waiting_locked():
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

    def owns_current_locked(self) -> bool:
        cursor = self._nav.cursor
        return bool(
            cursor is not None
            and self._nav.audio_active()
            and (
                cursor.state.allows_playback or cursor.state == StoryCursorState.PLAYING
            )
            and self._nav.canonical_line_locked(cursor.current_event_id) is not None
        )
