"""Match observations and commit only transitions owned by the current frame."""

from __future__ import annotations

from collections.abc import Sequence
from time import monotonic
from typing import TYPE_CHECKING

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
from vntts.reading.sequence.recovery import find_indexed_line
from vntts.reading.story_matching import resolve_complete_exact_line
from vntts.reading.transition import (
    ReadingTransition,
    TransitionKind,
    decide_transition,
)
from vntts.settings import is_live_sequence_audio_mode

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.sequence.navigation import ReadingNavigation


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

    def matching_chapter(
        self, lease: StoryObservationLease, indexed_ids: set[str]
    ) -> tuple[str, ...]:
        """Load the full chapter for competing prefixes only after a text hit."""
        if not indexed_ids:
            return ()
        with self._nav.lock:
            if self._app.recognition.lease_locked(lease).stale:
                raise StoryMatchingCancelled
            line_ids = self._chapter_line_ids_locked()
        return () if indexed_ids.isdisjoint(line_ids) else line_ids

    def _chapter_line_ids_locked(self) -> tuple[str, ...]:
        app = self._app
        cursor, plan = self._nav.cursor, self._nav.plan
        current = None if cursor is None else cursor.current_event
        if (
            cursor is None
            or current is None
            or plan is None
            or app.settings.live_sequence_mode == "off"
        ):
            return ()
        chapter_line_ids = tuple(
            event.line_id
            for event in plan.events.values()
            if event.is_speech and event.chapter == current.chapter and event.line_id
        )
        if (
            current.control not in {"terminal", "manual"}
            or cursor.state == StoryCursorState.PLAYING
        ):
            return chapter_line_ids
        # A producer-declared continuation permits exact observation, never advance.
        matcher = app.dialogue_matcher
        owner = self._nav.continuation_owner
        if owner is None or owner[0] is not plan or owner[1] is not matcher.store:
            continuations: dict[str, list[str]] = {}
            episode_starts: dict[str, str | None] = {}
            for event in plan.events.values():
                if not event.is_speech or not event.line_id:
                    continue
                if event.chapter not in episode_starts:
                    line = matcher.line_for_id(event.line_id)
                    episode_starts[event.chapter] = (
                        line.episode_start_chapter
                        if line is not None and line.chapter == event.chapter
                        else None
                    )
                opening = episode_starts[event.chapter]
                if opening is not None and opening != event.chapter:
                    continuations.setdefault(opening, []).append(event.line_id)
            self._nav.continuation_line_ids = {
                chapter: tuple(line_ids) for chapter, line_ids in continuations.items()
            }
            self._nav.continuation_owner = (plan, matcher.store)
        return (
            *chapter_line_ids,
            *self._nav.continuation_line_ids.get(current.chapter, ()),
        )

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
    ) -> tuple[ChapterDialogue, object] | SilentDialogRoute | bool:
        """Accept plain dialogue or bind a sequence match to its indexed speech."""
        app, nav = self._app, self._nav
        observation = self.observe(character, text, lease=lease)
        with nav.lock:
            if app.recognition.lease_locked(lease).stale:
                return False
            cursor = nav.cursor
            if observation is not None and (
                cursor is None or cursor.snapshot() != observation[0]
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
            if not event.is_speech:
                return False
            line = nav.canonical_line_locked(
                event.event_id,
                observed_line_id=observed_line.line_id
                if observed_line is not None
                else None,
            )
            if line is None:
                cursor.desynchronize("canonical-line-integrity-failed")
                nav.status.publish()
                return False
            app.dialogue_matcher.select_line(line)
            lease.owner = app.recognition.observation_owner()
            return line, match_result

    def observe(
        self,
        character: str,
        text: str,
        *,
        lease: StoryObservationLease | None = None,
    ) -> tuple[StoryCursorSnapshot, ChapterDialogue | None, object] | None:
        app = self._app
        with self._nav.lock:
            lease = app.recognition.lease_locked(lease)
            if lease.stale:
                return None
            cursor, plan = self._nav.cursor, self._nav.plan
            if (
                cursor is None
                or plan is None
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
                return cursor.snapshot(), None, "expected-silent-symbols"
            transition = self.reading_transition_locked(character, text)
            if transition.kind is TransitionKind.AMBIGUOUS:
                return None
            if transition.kind is TransitionKind.CURRENT:
                assert event is not None and transition.current is not None
                self._confirm_prefix_locked(event, transition.current)
                return cursor.snapshot(), transition.current, "expected-owned-exact"
            owner_matcher = app.dialogue_matcher
            previous_event_id = cursor.current_event_id
            confirming_dispatch = cursor.state == StoryCursorState.WAITING_TRANSITION
            initial = previous_event_id is None or cursor.state in {
                StoryCursorState.UNSYNCHRONIZED,
                StoryCursorState.ANCHORING,
            }
            candidate_events = () if initial else cursor.bounded_visible_successors()
            silent_event = (
                None
                if initial
                else _silent_sequence_successor(
                    cursor, text, shadow=app.settings.live_sequence_mode == "shadow"
                )
            )
            current = cursor.current_event
            candidate_event_ids = tuple(
                dict.fromkeys(
                    (
                        *(
                            (current.event_id,)
                            if current is not None and current.is_speech
                            else ()
                        ),
                        *(event.event_id for event in candidate_events),
                    )
                )
            )
            candidate_line_ids = (
                app.recognition.initial_line_ids_locked()
                if initial
                else tuple(
                    plan.events[event_id].line_id
                    for event_id in candidate_event_ids
                    if plan.events[event_id].line_id is not None
                )
            )
            allow_recovery = (
                app.live_reader is not None and cursor.state != StoryCursorState.PLAYING
            )
            fully_observed_line_id = app.recognition.fully_observed_line_id()
            expected = transition.expected
            matcher = app.recognition.snapshot_locked(lease.request_cancelled)
            lease.owner = app.recognition.observation_owner()
        try:
            observation_match = None
            if initial:
                line, match_result = app.recognition.resolve_initial_line(
                    character,
                    text,
                    matcher=matcher,
                    line_ids=candidate_line_ids,
                    prefer_synthesis=False,
                )
            elif silent_event is not None:
                line, match_result = None, "expected-silent-symbols"
            else:
                if expected is not None:
                    with self._nav.lock:
                        if app.recognition.lease_locked(lease).stale:
                            return None
                        eligible = (
                            transition.supports_successor
                            and self.expected_prefix_line_locked() == expected
                        )
                    # Reserving may decode a WAV or wait on catalog publication.
                    # Stop and frame changes must still be able to revoke the lease.
                    reserved = eligible and app.audio_routing.reserve_prefix(expected)
                    with self._nav.lock:
                        if app.recognition.lease_locked(lease).stale or (
                            reserved and self.expected_prefix_line_locked() != expected
                        ):
                            lease.stale = True
                            return None
                        self._report_prefix_gate_locked(
                            "owned-prefix-accepted"
                            if reserved
                            else "prefix-text-mismatch"
                            if not transition.text_matches
                            else "prefix-speaker-mismatch"
                            if not transition.speaker_matches
                            else "generated-reservation-failed",
                            line_id=expected.line_id,
                            normalized_text_characters=len(
                                dialogue_keys.normalized(text)
                            ),
                            prefix_matches=transition.text_matches,
                            speaker_matches=transition.speaker_matches,
                            reservation_ready=reserved,
                        )
                    if reserved:
                        complete = transition.kind is TransitionKind.SUCCESSOR_COMPLETE
                        observation_match = StoryObservationMatch(
                            expected,
                            "expected-owned-exact"
                            if complete
                            else "expected-owned-prefix",
                            complete=complete,
                            prefix=not complete,
                        )
                if observation_match is None:
                    observation_match = matcher.resolve_observation_among(
                        character,
                        text,
                        candidate_line_ids,
                        allow_prefix=True,
                        recover_crop_noise=True,
                        fully_observed_line_id=fully_observed_line_id,
                    )
                line, match_result = observation_match.line, observation_match.method
            indexed_ids = (
                matcher.indexed_line_ids(text)
                if line is None and (observation_match is not None or allow_recovery)
                else set()
            )
            chapter_line, chapter_match = None, str(match_result)
            if observation_match is not None and (
                chapter_line_ids := self.matching_chapter(lease, indexed_ids)
            ):
                chapter_line, chapter_match = resolve_complete_exact_line(
                    matcher,
                    character,
                    text,
                    chapter_line_ids,
                    fully_observed_line_id=fully_observed_line_id,
                )
            recovery_line = (
                find_indexed_line(matcher, plan, character, text, indexed_ids)
                if indexed_ids and allow_recovery
                else None
            )
        except StoryMatchingCancelled:
            lease.stale = True
            return None
        with self._nav.lock:
            if app.recognition.lease_locked(lease).stale:
                return None
            owner_matcher.current_match = matcher.current_match
            owner_matcher.last_resolution_diagnostics = (
                matcher.last_resolution_diagnostics
            )
            if initial:
                snapshot = (
                    None
                    if line is None or line.line_id is None
                    else cursor.observe_line(line.line_id)
                )
            elif silent_event is not None:
                snapshot = cursor.anchor_event(
                    silent_event.event_id, "visual-transition-confirmed"
                )
                candidate_events = (silent_event,)
            else:
                assert observation_match is not None
                snapshot, line, match_result = self._apply_observation_locked(
                    cursor,
                    observation_match,
                    candidate_event_ids,
                    chapter_line,
                    chapter_match,
                )
            if line is None and recovery_line is not None:
                self._nav.recovery.remember_locked(
                    recovery_line, previous_event_id, candidate_events
                )
            candidate_miss = self._report_candidate_miss_if_needed(
                cursor,
                line,
                snapshot,
                previous_event_id,
                candidate_events,
                match_result,
            )
            lease.owner = app.recognition.observation_owner()
            if candidate_miss or snapshot is None:
                return None
            generation = (
                app.live_reader.active_generation if app.live_reader is not None else 0
            )
            if (
                confirming_dispatch
                and snapshot.state != StoryCursorState.DESYNCHRONIZED
                and snapshot.current_event_id != previous_event_id
                and app.live_reader is not None
            ):
                app.live_reader.advance.confirm_pending()
            app.pipeline_event_handler(
                (
                    "sequence-shadow"
                    if app.settings.live_sequence_mode == "shadow"
                    else f"sequence-{app.settings.live_sequence_mode}"
                ),
                generation,
                monotonic(),
                state=snapshot.state.value,
                previous_event_id=previous_event_id,
                event_id=snapshot.current_event_id,
                line_id=None if line is None else snapshot.current_line_id,
                next_event_count=len(snapshot.expected_successor_ids),
                reason=snapshot.reason,
                match_result=match_result,
            )
            self._nav.status.publish()
            lease.owner = app.recognition.observation_owner()
            return snapshot, line, match_result

    def _apply_observation_locked(
        self,
        cursor: SequenceCursor,
        observation_match: StoryObservationMatch,
        candidate_event_ids: tuple[str, ...],
        chapter_line: ChapterDialogue | None,
        chapter_match: str,
    ) -> tuple[StoryCursorSnapshot | None, ChapterDialogue | None, object]:
        line, match_result = observation_match.line, observation_match.method
        chapter_event = (
            None
            if chapter_line is None or chapter_line.line_id is None
            else cursor.plan.event_for_line(chapter_line.line_id)
        )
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
            return None, None, "expected-previously-admitted-occurrence"
        if (
            chapter_event is not None
            and chapter_event.event_id not in candidate_event_ids
        ):
            return (
                cursor.anchor_event(
                    chapter_event.event_id, "observation-chapter-exact"
                ),
                chapter_line,
                chapter_match,
            )
        line = self._apply_prefix_barrier_locked(
            cursor, observation_match, resolved_event
        )
        snapshot = (
            None
            if line is None or line.line_id is None
            else cursor.observe_bounded_line(line.line_id, candidate_event_ids)
        )
        return snapshot, line, match_result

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
            if observation_match.complete and resolved_event is not None:
                self._confirm_prefix_locked(resolved_event, line)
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
        self._nav.prefix_confirmation_event_id = (
            None if resolved_event is None else resolved_event.event_id
        )
        return line

    def _confirm_prefix_locked(
        self, event: LiveSequenceEvent, line: ChapterDialogue
    ) -> None:
        app = self._app
        if self._nav.prefix_confirmation_event_id != event.event_id:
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

    def _report_candidate_miss_if_needed(
        self,
        cursor: SequenceCursor,
        line: ChapterDialogue | None,
        snapshot: StoryCursorSnapshot | None,
        previous_event_id: str | None,
        candidate_events: Sequence[LiveSequenceEvent],
        match_result: object,
    ) -> bool:
        app = self._app
        if line is None and snapshot is not None:
            return False
        if line is not None and line.line_id is not None:
            return False
        generation = app.live_reader.active_generation if app.live_reader else 0
        diagnostics = dict(app.dialogue_matcher.last_resolution_diagnostics)
        diagnostics.pop("match_result", None)
        app.pipeline_event_handler(
            "sequence-candidate-miss",
            generation,
            monotonic(),
            state=cursor.state.value,
            event_id=previous_event_id,
            candidate_event_ids=tuple(event.event_id for event in candidate_events),
            match_result=match_result,
            **diagnostics,
        )
        self._nav.status.publish()
        return True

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
