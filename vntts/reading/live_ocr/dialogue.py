"""State of dialogue recognition across frames in a single OCR run."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Literal

from vntts.dialog import ocr_texts_equivalent
from vntts.reading import dialogue_keys
from vntts.reading.live_ocr.contracts import (
    CanonicalDialogRoute,
    DialogRoute,
    Observation,
    SilentDialogRoute,
)
from vntts.reading.live_ocr.recognition import CanonicalHistory, CanonicalRecognition
from vntts.reading.pipeline.ocr import frame_capture_evidence
from vntts.reading.session import ReadingSession
from vntts.reading.speech_queue.corrections import Correction

if TYPE_CHECKING:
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
        self._previous: CanonicalHistory | None = None
        self._opening_text: str | None = None
        reader.reading_session = None

    def select_layout_locked(
        self, layout: ReadingLayout | None, reports: ExitStack
    ) -> None:
        if layout is None:
            return
        reader = self.reader
        if reader.reading_session is None:
            reader.reading_session = ReadingSession(
                self.tracker, reader.ocr.tracker_factory, reader.ocr.tracker_options
            )
        tracker = reader.reading_session.select(layout)
        if tracker is not self.tracker:
            self.tracker = tracker
            self._previous = None
            reader._set_generation_locked(
                reader.requests.tracked_generation_locked(tracker), reports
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
        canonical = None
        if isinstance(recognition, CanonicalRecognition):
            canonical = recognition
            if self._previous is not None and self._previous.confirms(recognition):
                canonical = replace(
                    recognition, observations=self._previous.observations + 1
                )
            self._previous = canonical.history()
            character, text = recognition.dialog.character, recognition.dialog.text
        else:
            self._previous = None
            character, text = recognition
        # Keep the actual first OCR text through stability checks. A story match
        # can already contain the whole line while the game is still typing.
        if not reader.frames.processed_version or self._opening_text is not None:
            visible = (
                canonical.dialog.observed_text
                if canonical is not None and canonical.dialog.observed_text is not None
                else text
            )
            key = dialogue_keys.exact(visible)
            if not reader.frames.processed_version:
                self._opening_text = key or None
            elif key != self._opening_text:
                self._opening_text = None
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
        if canonical is not None and not canonical.stable_for(tracker.stability_frames):
            return DialogueResult((character, text), hold_reason="waiting-stability")
        route = self._route(character, text, screen.silent_event_id)
        if route is None:
            return DialogueResult((character, text), hold_reason="routing-held")
        return self._accept(snapshot, route, observed_at, canonical)

    def _route(
        self, character: str | None, text: str, silent_id: str | None
    ) -> DialogRoute | None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        ocr.call(
            "observing-transition",
            reader.advance.confirmation.observe_text,
            character,
            text,
        )
        if not text:
            ocr.call(
                "tracking-empty", self.tracker.observe, character or "Narrator", ""
            )
            reader.advance.update_ready(self.tracker)
        if silent_id:
            # This event bypasses the controller. Even identical words after it
            # belong to a new occurrence and need a new routing decision.
            reader._clear_observation_route()
            return SilentDialogRoute(silent_id)
        return ocr.call(
            "routing-observation", reader._report_observation, character, text
        )

    def _accept(
        self,
        snapshot: FrameSnapshot,
        route: DialogRoute,
        observed_at: float,
        canonical: CanonicalRecognition | None,
    ) -> DialogueResult:
        reader = self.reader
        ocr = reader.pipeline.ocr
        if isinstance(route, SilentDialogRoute):
            character, text = None, ""
        elif isinstance(route, CanonicalDialogRoute):
            character, text = route.character, route.text
        else:
            character, text = route
        already_routed, canonical = self._bind_route(
            character, text, canonical, snapshot
        )
        line_id = None
        if not isinstance(route, SilentDialogRoute):
            line_id = ocr.call(
                "resolving-line", reader.line_id_resolver, character, text
            )
            character = self._coalesce(character, text, line_id, observed_at, canonical)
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
            self._previous = None
            self._opening_text = None
            ocr.call("tracking-silent", self.tracker.observe_silent, route.event_id)
            return DialogueResult((character, text), [])
        chunks = self._track(
            character,
            text,
            None if isinstance(route, CanonicalDialogRoute) else canonical,
            line_id,
        )
        if chunks and self._opening_text is not None:
            if dialogue_keys.exact(chunks[0].text) == self._opening_text:
                chunks[0] = replace(chunks[0], complete_at_start=True)
            self._opening_text = None
        if canonical is not None and canonical.matches(character, text):
            # Playback can change purpose or hand off the cursor. Only the line
            # already committed by this tracker keeps its confirmation.
            committed = (
                canonical.dialog.line_id is not None
                and self.tracker.canonical_line_id == canonical.dialog.line_id
                and self.tracker.committed_text == text
            )
            self._previous = canonical.history(committed=committed)
        return DialogueResult((character, text), chunks)

    def _coalesce(
        self,
        character: str | None,
        text: str,
        line_id: str | None,
        observed_at: float,
        canonical: CanonicalRecognition | None,
    ) -> str | None:
        reader = self.reader
        session = reader.reading_session
        if session is None or session.adjacent_tracker is None:
            return character
        if (
            line_id is None
            and canonical is not None
            and canonical.matches(character, text)
            and canonical.check()
        ):
            line_id = canonical.dialog.line_id
        tracker = session.coalesce(text, line_id)
        if tracker is not self.tracker:
            self.tracker = tracker
            character = tracker.character or character
            tracker.record_observation(character or "Narrator", text, observed_at)
        return character

    def _bind_route(
        self,
        character: str | None,
        text: str,
        canonical: CanonicalRecognition | None,
        snapshot: FrameSnapshot,
    ) -> tuple[bool, CanonicalRecognition | None]:
        reader, tracker = self.reader, self.tracker
        tracker_character = "Narrator" if character is None and text else character
        with reader.state_lock:
            already_routed = snapshot.same_capture(reader.frames.routed)
            changed_identity = (
                not (
                    ocr_texts_equivalent(
                        tracker_character or "", tracker.character or ""
                    )
                    and ocr_texts_equivalent(
                        text, tracker.latest_text, punctuation_fallback=True
                    )
                )
                or canonical is not None
                and canonical.dialog.line_id is not None
                and canonical.dialog.line_id != tracker.canonical_line_id
            )
            if changed_identity:
                reader.advance.invalidate_route_locked()
            previous_epoch = reader.frames.epoch
            if (
                canonical is not None
                and canonical.matches(character, text)
                and canonical.check.state_refusal_locked() is None
            ):
                # Routing may advance the story owner; OCR was validated before it.
                reader.frames.fully_observed = canonical.dialog
            reader.frames.accept_locked(snapshot)
            if canonical is not None:
                canonical = canonical.after_routing(previous_epoch, reader.frames.epoch)
        return already_routed, canonical

    def _track(
        self,
        character: str | None,
        text: str,
        canonical: CanonicalRecognition | None,
        line_id: str | None,
    ) -> list[SpeechChunk] | None:
        ocr = self.reader.pipeline.ocr
        tracker = self.tracker
        # A cursor may own different words or another occurrence of the
        # same words. OCR cannot withdraw speech on that owner's behalf.
        if (
            canonical is not None
            and canonical.matches(character, text)
            and (line_id is None or line_id == canonical.dialog.line_id)
        ):
            dialog = canonical.dialog
            correctable = (
                dialog.line_id is not None
                and dialog.allow_unheard_replacement
                and bool(tracker.committed_text)
                and tracker.continues_raw_dialogue(dialog.character, text)
            )
            if line_id is None or correctable:
                return self._track_recognized(canonical, correctable=correctable)
        if line_id is not None:
            assert character is not None
            return ocr.call(
                "tracking-canonical",
                tracker.observe_canonical,
                character,
                text,
                line_id,
            )
        return ocr.call(
            "tracking-dialogue",
            tracker.observe,
            "Narrator" if character is None else character,
            text,
        )

    def _track_recognized(
        self, canonical: CanonicalRecognition, *, correctable: bool
    ) -> list[SpeechChunk] | None:
        reader, tracker = self.reader, self.tracker
        ocr = reader.pipeline.ocr
        dialog = canonical.dialog
        character, text, line_id = dialog.character, dialog.text, dialog.line_id
        if not canonical.check():
            return None
        if line_id is None:
            return ocr.call(
                "tracking-complete", tracker.observe_complete, character, text
            )
        previous_id = tracker.canonical_line_id
        if line_id in tracker.accepted_line_ids and line_id != previous_id:
            return None

        queue = reader.speech
        if correctable:
            # External freshness probes run unlocked. Recheck the publication
            # before competing with first PCM, and release futures afterwards.
            with ExitStack() as cleanup, reader.state_lock:
                if canonical.check.state_refusal_locked() is not None:
                    return None
                decision = queue.corrections.resolve_locked(
                    reader.requests.tracked_generation_locked(tracker),
                    character,
                    tracker.committed_text,
                    cleanup,
                )
                if decision is Correction.WAIT:
                    return None
                if decision is Correction.REPLACE:
                    return tracker.observe_canonical(character, text, line_id)

        chunks = ocr.call(
            "tracking-identified",
            tracker.observe_identified,
            character,
            text,
            line_id,
            exact=True,
        )
        if (
            not chunks
            and previous_id is None
            and tracker.canonical_line_id == line_id
            and tracker.committed_text == text
        ):
            with reader.state_lock:
                queue.corrections.remember_identity_locked(
                    reader.requests.tracked_generation_locked(tracker),
                    character,
                    text,
                    line_id,
                )
        return chunks
