"""Manual story positions and one-time recovery of indexed dialogue."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic
from typing import TYPE_CHECKING, Literal

from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.sequence.contracts import sequence_read
from vntts.reading.sequence.cursor import LiveSequenceEvent, StoryCursorState

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.dialogue import ChapterDialogue
    from vntts.reading.dialogue_routing import DialogueDelivery
    from vntts.reading.matching.matcher import DialogueMatcher
    from vntts.reading.recognition import StoryObservationLease
    from vntts.reading.sequence.contracts import SequenceCursor, SequencePlan
    from vntts.reading.sequence.navigation import ReadingNavigation


def find_indexed_line(
    matcher: DialogueMatcher,
    plan: SequencePlan,
    character: str,
    text: str,
    indexed_ids: set[str],
) -> ChapterDialogue | None:
    """Keep ambiguous, out-of-plan and text-only matches out of manual recovery."""
    candidates = (
        line_id for line_id in indexed_ids if plan.event_for_line(line_id) is not None
    )
    line, method = matcher.resolve_exact_among(
        character, text, candidates, update_context=False
    )
    return line if method in {"expected-exact", "expected-normalized-exact"} else None


type _Outcome = Literal["accepted", "missing-canonical-line", "route-failed"]


class _Action(StrEnum):
    RESYNC = "explicit-user-resync"
    EXPECTED = "explicit-expected-selection"
    INDEXED = "explicit-indexed-current-read"


@dataclass(frozen=True, slots=True)
class _IndexedLine:
    event: LiveSequenceEvent
    line: ChapterDialogue
    observation: StoryObservationLease
    captured: FrameSnapshot | None


class SequenceRecovery:
    """Offer manual choices and commit them against the current observation."""

    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app
        self._indexed: _IndexedLine | None = None

    def discard_locked(self) -> None:
        self._indexed = None

    def remember_locked(
        self,
        exact: ChapterDialogue,
        previous_event_id: str | None,
        candidates: tuple[LiveSequenceEvent, ...],
    ) -> None:
        """An exact off-path match is an offer, never an inferred graph edge."""
        nav, app = self._nav, self._app
        cursor, plan, reader = nav.cursor, nav.plan, app.live_reader
        if (
            cursor is None
            or plan is None
            or reader is None
            or cursor.state == StoryCursorState.PLAYING
            or not exact.line_id
        ):
            return
        event = plan.event_for_line(exact.line_id)
        if (
            event is None
            or event.event_id == previous_event_id
            or any(item.event_id == event.event_id for item in candidates)
        ):
            return
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                observation = app.recognition.lease_locked()
                captured = reader.frames.observed
        else:
            observation = app.recognition.lease_locked()
            captured = None
        line = nav.canonical_line_locked(event.event_id, observed_line_id=exact.line_id)
        if line is None or app.recognition.lease_locked(observation).stale:
            return
        self._indexed = _IndexedLine(event, line, observation, captured)

    def _current_locked(self, *, blocking: bool = True) -> _IndexedLine | None:
        app = self._app
        offer, reader = self._indexed, app.live_reader
        if offer is None or reader is None or reader.emergency_stopped is True:
            return None
        if isinstance(reader, LiveDialogReader):
            captured = offer.captured
            with sequence_read(reader.state_lock, blocking=blocking):
                if app.recognition.lease_locked(offer.observation).stale:
                    return None
                context = FrameContext.capture_locked(reader)
            latest = context.latest
            if captured is None or captured.frame is None or not latest.visible:
                return None
            if not captured.same_capture(latest):
                if captured.frame is latest.frame or not latest.equivalent_to(
                    captured.frame, reader.frame_equivalent, app.error_handler
                ):
                    return None
                # Equivalence runs outside the reader lock and can run callbacks.
                with sequence_read(reader.state_lock, blocking=blocking):
                    if (
                        not context.is_current_locked(reader)
                        or self._indexed is not offer
                        or app.recognition.lease_locked(offer.observation).stale
                    ):
                        return None
        elif app.recognition.lease_locked(offer.observation).stale:
            return None
        return offer

    def indexed_event_id_locked(self, *, blocking: bool) -> str | None:
        offer = self._current_locked(blocking=blocking)
        return offer.event.event_id if offer else None

    def _preview(self, event: LiveSequenceEvent) -> str:
        line = (
            self._app.dialogue_matcher.line_for_id(event.line_id)
            if event.line_id is not None
            else None
        )
        if line is None:
            return "Silent: silent dialogue"
        text = line.text if len(line.text) <= 90 else f"{line.text[:87]}..."
        return f"{line.speaker}: {text}"

    def anchor_options(self) -> tuple[tuple[str, str], ...]:
        nav = self._nav
        with nav.lock:
            plan = nav.plan
            if plan is None or not nav.audio_active():
                return ()
            options = []
            for chapter in plan.chapters:
                entries = set(chapter.entry_event_ids)
                for event_id in chapter.event_ids:
                    event = plan.events[event_id]
                    if event.kind not in {"speech", "silent"}:
                        continue
                    entry = "entry; " if event_id in entries else ""
                    label = (
                        f"Chapter {chapter.chapter}, {entry}sequence {event.sequence} - "
                        f"{self._preview(event)} [{event_id}]"
                    )
                    options.append((label, event_id))
            return tuple(options)

    def expected_events_locked(self) -> tuple[LiveSequenceEvent, ...]:
        cursor = self._nav.cursor
        if cursor is None or not self._nav.audio_active():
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

    def manual_guidance_locked(self) -> str | None:
        """The picker can repeat a line. OCR alone cannot prove a second visit."""
        cursor = self._nav.cursor
        if cursor is None:
            return None
        boundary = (
            cursor.current_event
            if cursor.state == StoryCursorState.MANUAL
            else cursor.deterministic_manual_successor()
        )
        if boundary is None:
            return None

        # A later unseen line in the full picker says nothing about the first
        # visible result of this decision.
        immediate = cursor.bounded_visible_successors(maximum_visible_depth=1)
        if boundary.kind == "wait" or not immediate:
            return (
                "Continue manually in the game. Set the story position when "
                "the next dialogue appears."
            )
        readable = sum(
            event.is_speech
            and event.event_id != cursor.current_event_id
            and not self._nav.visits.seen(event.event_id)
            for event in immediate
        )
        if not readable:
            return (
                "Make the in-game decision, then select the line on screen in Reading."
            )
        if readable < len(immediate):
            return (
                "Make the in-game decision. In Reading, select any silent line "
                "or line you have already read."
            )
        return "Make the in-game decision. Reading resumes when the next line is recognized."

    def expected_options(self) -> tuple[tuple[str, str], ...]:
        with self._nav.lock:
            options = tuple(
                (f"{self._preview(event)} (line {event.sequence})", event.event_id)
                for event in self.expected_events_locked()
            )
        # The picker returns the label. Repeated captions must remain selectable.
        counts = Counter(label for label, _ in options)
        return tuple(
            (f"{label} [{event_id}]" if counts[label] > 1 else label, event_id)
            for label, event_id in options
        )

    def resync(self, event_id: str) -> bool:
        return self._select(_Action.RESYNC, event_id)

    def select_expected(self, event_id: str) -> bool:
        return self._select(_Action.EXPECTED, event_id)

    def read_indexed_current(self) -> bool:
        return self._select(_Action.INDEXED)

    def _visible_event_locked(
        self, action: _Action, event_id: str
    ) -> LiveSequenceEvent | None:
        nav, app = self._nav, self._app
        if action is _Action.EXPECTED:
            for candidate in self.expected_events_locked():
                if candidate.event_id == event_id:
                    return candidate
            app.status_handler(
                "Expected story event was not selected: the candidate is stale or "
                "outside the current bounded path"
            )
            return None
        if nav.plan is None or not nav.audio_active():
            app.status_handler(
                "Story position is unavailable: configure sequence-first manual audio"
            )
            return None
        event = nav.plan.events.get(event_id)
        if event is None or event.kind not in {"speech", "silent"}:
            app.status_handler("Story position was not changed: invalid visible event")
            return None
        return event

    def _select(self, action: _Action, event_id: str = "") -> bool:
        nav, app = self._nav, self._app
        with nav.lock:
            delivery = app.dialogues.delivery()
            delivery.bind_position()
            indexed = action is _Action.INDEXED
            line: ChapterDialogue | None
            if indexed:
                offer = self._current_locked()
                if offer is None:
                    return False
                event, line = offer.event, offer.line
            else:
                selected = self._visible_event_locked(action, event_id)
                if selected is None:
                    return False
                event = selected
                line = nav.canonical_line_locked(event.event_id)
            cursor = nav.cursor
            if cursor is None or delivery.cancelled():
                return False
            previous = cursor.current_event_id
            outcome = self._apply_locked(delivery, cursor, event, line, action)
            if outcome is None:
                return False
            if not indexed:
                app.pipeline_event_handler(
                    f"sequence-{action.value}",
                    delivery.reader.active_generation
                    if delivery.reader is not None
                    else 0,
                    monotonic(),
                    previous_event_id=previous,
                    event_id=event.event_id,
                    line_id=event.line_id,
                    reason=cursor.reason,
                    outcome=outcome,
                )
                if delivery.cancelled():
                    return False
            nav.status.publish()
        if delivery.cancelled():
            return False
        app.status_handler(_message(action, event, outcome))
        return outcome == "accepted"

    def _apply_locked(
        self,
        delivery: DialogueDelivery,
        cursor: SequenceCursor,
        event: LiveSequenceEvent,
        line: ChapterDialogue | None,
        action: _Action,
    ) -> _Outcome | None:
        """Only report failures owned by this selection. A superseded one is silent."""
        if event.is_speech and line is None:
            return "missing-canonical-line"
        indexed = action is _Action.INDEXED
        play = indexed or (delivery.reader is not None and delivery.reader.is_running)
        if play and not delivery.replace_queue(
            "indexed-current-recovery" if indexed else "explicit-sequence-replacement"
        ):
            return None
        if not self._nav.anchor_locked(
            event,
            line,
            reason="visual-transition-confirmed"
            if event.kind == "silent"
            else action.value,
            pending_start=not play,
        ):
            return None
        delivery.bind_position()
        if delivery.cancelled():
            return None
        accepted = self._deliver(delivery, line, play=play, indexed=indexed)
        if delivery.cancelled():
            return None
        if accepted:
            return "accepted"
        cursor.desynchronize("explicit-route-failed")
        delivery.bind_position()
        return "route-failed"

    def _deliver(
        self,
        delivery: DialogueDelivery,
        line: ChapterDialogue | None,
        *,
        play: bool,
        indexed: bool,
    ) -> bool:
        app = self._app
        reader = delivery.reader
        if play and reader is not None:
            if line is not None:
                try:
                    if not app.dialogues.enqueue_selected(
                        delivery, line, manual_continuation=indexed
                    ):
                        return False
                except Exception as error:
                    app.error_handler(error)
                    return False
            if delivery.cancelled():
                return False
            reader.bind_current_frame_route(current=delivery.current)
        if not play or line is None:
            if delivery.cancelled():
                return False
            app.dialog_handler(
                line.speaker if line is not None else "Narrator",
                line.text if line is not None else "Silent dialogue",
            )
        return True


def _message(action: _Action, event: LiveSequenceEvent, outcome: _Outcome) -> str:
    if outcome == "missing-canonical-line":
        return "Story event was not selected: its canonical line is unavailable"
    if outcome == "route-failed":
        if action is _Action.INDEXED:
            return "Indexed current line could not be queued"
        return (
            "Story event was selected but canonical audio could not be queued; "
            "replay or set the visible story position"
        )
    if action is _Action.INDEXED:
        return "Reading indexed current line; continue manually in the game"
    if action is _Action.EXPECTED:
        return f"Expected story event selected: sequence {event.sequence}"
    return f"Story position set to chapter {event.chapter}, sequence {event.sequence}"
