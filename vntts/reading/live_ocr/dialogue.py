"""State of dialogue recognition across frames in a single OCR run."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Literal

from vntts.reading.live_ocr.contracts import (
    CanonicalDialogRoute,
    CanonicalRecognition,
    DialogRoute,
    Observation,
    SilentDialogRoute,
)
from vntts.reading.pipeline.ocr import frame_capture_evidence
from vntts.reading.session import ReadingSession

if TYPE_CHECKING:
    from contextlib import ExitStack

    from vntts.reading.frames import FrameSnapshot
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.observation import ReadingLayout, ReadingObservation
    from vntts.reading.tracking import IncrementalDialogTracker, SpeechChunk


@dataclass(frozen=True, slots=True)
class DialogueResult:
    observation: Observation
    # An empty batch still updates navigation readiness. None skips scheduling.
    chunks: list[SpeechChunk] | None = None
    hold_reason: Literal["waiting-stability", "routing-held"] | None = None


class LiveDialogue:
    def __init__(
        self, reader: LiveDialogReader, tracker: IncrementalDialogTracker
    ) -> None:
        self.reader = reader
        self.tracker = tracker
        self.canonical: CanonicalRecognition | None = None
        reader.reading_session = None

    def select_layout_locked(
        self, layout: ReadingLayout | None, reports: ExitStack
    ) -> None:
        if layout is None:
            return
        reader = self.reader
        if reader.reading_session is None:
            reader.reading_session = ReadingSession(
                self.tracker, reader.tracker_factory, reader.tracker_options
            )
        tracker = reader.reading_session.select(layout)
        if tracker is not self.tracker:
            self.tracker = tracker
            self.canonical = None
            reader._set_generation_locked(
                tracker.generation + reader._explicit_generation_offset, reports
            )

    def observe(
        self,
        snapshot: FrameSnapshot,
        screen: ReadingObservation,
        recognition: Observation | CanonicalRecognition,
        *,
        awaiting_dialogue: bool,
    ) -> DialogueResult:
        reader, tracker = self.reader, self.tracker
        character: str | None
        if isinstance(recognition, CanonicalRecognition):
            self.canonical = recognition.after(self.canonical)
            character, text = recognition.dialog.character, recognition.dialog.text
        else:
            self.canonical = None
            character, text = recognition
        reader._record_route_observation(snapshot, "ocr")
        if awaiting_dialogue:
            reader.pipeline.ocr.call("tracking-transition", tracker.expect_new_dialog)
        _, observed_at = frame_capture_evidence(snapshot.frame)
        if observed_at is None:
            observed_at = snapshot.captured_at
        if observed_at is None:
            observed_at = monotonic()
        tracker.record_observation(character or "Narrator", text, observed_at)
        reader.pipeline.ocr.progress("routing")
        if self.canonical is not None and not self.canonical.stable_for(
            tracker.stability_frames
        ):
            return DialogueResult((character, text), hold_reason="waiting-stability")
        route = self._route(character, text, screen.silent_event_id)
        if route is None:
            return DialogueResult((character, text), hold_reason="routing-held")
        return self._accept(snapshot, route, observed_at)

    def _route(
        self, character: str | None, text: str, silent_id: str | None
    ) -> DialogRoute | None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        ocr.call("observing-transition", reader.advance.observe_text, character, text)
        if not text:
            ocr.call(
                "tracking-empty", self.tracker.observe, character or "Narrator", ""
            )
            reader.advance.update_ready(self.tracker, reader.active_generation)
        if silent_id:
            # This event bypasses the controller. Even identical words after it
            # belong to a new occurrence and need a new routing decision.
            reader._clear_observation_route()
            return SilentDialogRoute(silent_id)
        return ocr.call(
            "routing-observation", reader._report_observation, character, text
        )

    def _accept(
        self, snapshot: FrameSnapshot, route: DialogRoute, observed_at: float
    ) -> DialogueResult:
        reader = self.reader
        ocr = reader.pipeline.ocr
        if isinstance(route, SilentDialogRoute):
            character, text = None, ""
        elif isinstance(route, CanonicalDialogRoute):
            character, text = route.character, route.text
        else:
            character, text = route
        already_routed, self.canonical = reader._bind_observed_route(
            self.tracker, character, text, self.canonical, snapshot
        )
        line_id = None
        if not isinstance(route, SilentDialogRoute):
            line_id = ocr.call(
                "resolving-line", reader.line_id_resolver, character, text
            )
            character = self._coalesce(character, text, line_id, observed_at)
        if not already_routed:
            ocr.call(
                "publishing-route",
                reader.frame_routed,
                snapshot,
                "ocr",
                character,
                text,
            )
        if isinstance(route, SilentDialogRoute):
            ocr.call("tracking-silent", self.tracker.observe_silent, route.event_id)
            return DialogueResult((character, text), [])
        chunks = None
        if not isinstance(route, CanonicalDialogRoute):
            chunks = reader._replace_unheard_candidate(
                self.tracker, self.canonical, character, text
            )
        if chunks is None:
            chunks = reader._track_routed_dialog(
                self.tracker, character, text, self.canonical, line_id
            )
        return DialogueResult((character, text), chunks)

    def _coalesce(
        self, character: str | None, text: str, line_id: str | None, observed_at: float
    ) -> str | None:
        reader = self.reader
        session = reader.reading_session
        if session is None or session.adjacent_tracker is None:
            return character
        canonical = self.canonical
        if (
            line_id is None
            and canonical is not None
            and canonical.matches(character, text)
            and canonical.current_for(reader.run_id, reader.frames.epoch)
        ):
            line_id = canonical.dialog.line_id
        tracker = session.coalesce(text, line_id)
        if tracker is not self.tracker:
            self.tracker = tracker
            character = tracker.character or character
            tracker.record_observation(character or "Narrator", text, observed_at)
        return character
