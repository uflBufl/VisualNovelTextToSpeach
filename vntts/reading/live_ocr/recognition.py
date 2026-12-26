"""Validate a live OCR result against the capture and its reading context."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from vntts.dialog_capture import OCRUncertainError
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.live_ocr.contracts import (
    Observation,
    RecognizedDialog,
    ScreenObservation,
)
from vntts.reading.observation import observation_for

if TYPE_CHECKING:
    from vntts.reading.frames import FrameContext, FrameSnapshot
    from vntts.reading.live import LiveDialogReader


def ocr_inactive_reason_locked(reader: LiveDialogReader) -> str | None:
    if reader.stop_event.is_set():
        return "ocr-stopped"
    if reader.paused:
        return "ocr-paused"
    if reader.emergency_stopped:
        return "ocr-emergency-stopped"
    if reader.is_shutting_down:
        return "ocr-shutting-down"
    return None


@dataclass(frozen=True, slots=True)
class LiveOCRCheck:
    """One capture's authority, including the story owner before routing."""

    reader: LiveDialogReader
    snapshot: FrameSnapshot
    run_id: str
    epoch: int
    purpose: str
    owner: str | None

    def context_refusal(self) -> str | None:
        """Run external probes without holding the reader lock."""
        return self.story_refusal() or self.focus_refusal()

    def story_refusal(self) -> str | None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        with reader.state_lock:
            frame = reader.frames.latest.frame
        screen = observation_for(frame)
        if (
            ocr.call("validating-purpose", screen.ocr_purpose, reader.ocr_purpose)
            != self.purpose
        ):
            return "ocr-purpose-changed"
        if ocr.call("validating-owner", reader.stable_frame_owner) != self.owner:
            return "ocr-owner-changed"
        return None

    def focus_refusal(self) -> str | None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        if not ocr.call("validating-focus", reader.capture.is_focused):
            return "ocr-focus-lost"
        return None

    def state_refusal_locked(self) -> str | None:
        reader = self.reader
        inactive = ocr_inactive_reason_locked(reader)
        if inactive is not None:
            return inactive
        latest = reader.frames.latest
        if not self.snapshot.same_capture(latest):
            return "ocr-capture-replaced-during-validation"
        if self.epoch != reader.frames.epoch:
            return "ocr-epoch-changed"
        if self.run_id != reader.run_id:
            return "ocr-run-changed"
        if self.snapshot.visible != latest.visible:
            return "ocr-visibility-changed"
        if not self.snapshot.visible:
            return "ocr-frame-not-visible"
        return None

    def __call__(self) -> bool:
        with self.reader.state_lock:
            if self.state_refusal_locked() is not None:
                return False
        if self.context_refusal() is not None:
            return False
        with self.reader.state_lock:
            return self.state_refusal_locked() is None


@dataclass(frozen=True, slots=True)
class CanonicalHistory:
    """Only unconfirmed matches need a second observation in the same context."""

    dialog: RecognizedDialog
    run_id: str
    epoch: int
    observations: int
    pending_context: tuple[str, str | None] | None = None

    def confirms(self, recognition: CanonicalRecognition) -> bool:
        check = recognition.check
        return (
            self.run_id == check.run_id
            and self.epoch == check.epoch
            and self.dialog == recognition.dialog
            and (
                self.pending_context is None
                or self.pending_context == (check.purpose, check.owner)
            )
        )


@dataclass(frozen=True, slots=True)
class CanonicalRecognition:
    dialog: RecognizedDialog
    check: LiveOCRCheck
    observations: int = 1

    def history(self, *, committed: bool = False) -> CanonicalHistory:
        check = self.check
        return CanonicalHistory(
            self.dialog,
            check.run_id,
            check.epoch,
            self.observations,
            None if committed else (check.purpose, check.owner),
        )

    def matches(self, character: str | None, text: str) -> bool:
        return (character, text) == (self.dialog.character, self.dialog.text)

    def stable_for(self, frames: int) -> bool:
        return self.dialog.exact_match or self.observations >= frames

    def after_routing(self, previous_epoch: int, epoch: int) -> CanonicalRecognition:
        if self.check.epoch != previous_epoch:
            return self
        return replace(self, check=replace(self.check, epoch=epoch))


def publish_screen_observation(
    reader: LiveDialogReader,
    text: str,
    uncertain: bool,
    run_id: str,
    queue_epoch: int,
    serial: int,
) -> None:
    # A queued UI signal must not retain the capture. A route commit or a
    # low-confidence result can change navigation without hiding this text.
    def is_active() -> bool:
        with reader.state_lock:
            return (
                reader.run_id == run_id
                and reader.speech.epoch == queue_epoch
                and reader.frames.screen_serial == serial
                and ocr_inactive_reason_locked(reader) is None
            )

    try:
        reader.pipeline.ocr.call(
            "publishing-screen-observation",
            reader.screen_observed,
            ScreenObservation(text, uncertain, is_active, reader),
        )
    except Exception as error:
        try:
            reader.report_error(error)
        except Exception:
            # Display feedback must not interrupt recognition or speech.
            pass


def recognize_current_frame(
    reader: LiveDialogReader,
    context: FrameContext,
    purpose: str,
) -> Observation | CanonicalRecognition | None:
    ocr = reader.pipeline.ocr
    snapshot = context.latest
    run_id = context.run_id
    owner = ocr.call("reading-owner", reader.stable_frame_owner)
    check = LiveOCRCheck(reader, snapshot, run_id, context.epoch, purpose, owner)
    with reader.state_lock:
        # Either external probe may have yielded to pause, resync or Stop.
        if (
            not context.is_current_locked(reader)
            or ocr_inactive_reason_locked(reader) is not None
        ):
            return None
        reader.advance.confirmation.check_owner_locked(owner)
        queue_epoch = reader.speech.epoch
        generation = reader.active_generation
    ocr.progress("recognizing")
    with ocr.attempt(run_id, generation, snapshot) as attempt:
        try:
            recognized = reader.recognize_frame(snapshot.frame)
        except OCRPreviewCancelled as error:
            attempt.outcome, attempt.error_type = "cancelled", type(error).__name__
            return None
        except OCRUncertainError as error:
            attempt.uncertainty = error
            recognized = error.result.character, error.result.text
        finally:
            attempt.call_finished()

        ocr.progress("validating-freshness")
        refusal = check.context_refusal()
        with reader.state_lock:
            attempt.latest = reader.frames.latest
            attempt.refusal = refusal or check.state_refusal_locked()
            if attempt.refusal is not None:
                attempt.outcome = "stale"
                return None
            reader.frames.screen_serial += 1
            serial = reader.frames.screen_serial

        uncertainty = attempt.uncertainty
        if isinstance(recognized, RecognizedDialog):
            text = (
                recognized.text
                if recognized.observed_text is None
                else recognized.observed_text
            )
        else:
            text = recognized[1]
        publish_screen_observation(
            reader, text, uncertainty is not None, run_id, queue_epoch, serial
        )
        with reader.state_lock:
            attempt.refusal = check.state_refusal_locked()
            if attempt.refusal is not None:
                attempt.latest = reader.frames.latest
                attempt.outcome = "stale"
                return None
        if uncertainty is not None:
            attempt.refusal = ocr.call(
                "reporting-uncertainty", reader.ocr_uncertain, uncertainty, check
            )
            if attempt.refusal is not None:
                with reader.state_lock:
                    attempt.latest = reader.frames.latest
                attempt.outcome = "stale"
                return None
            reader.capture.observe((None, ""))
            attempt.outcome = "uncertain"
            return None
        attempt.outcome = "accepted"

    # The diagnostic handler also runs unlocked. Accepted OCR is evidence,
    # not permission to route into a replaced frame or a new reading run.
    with reader.state_lock:
        if check.state_refusal_locked() is not None:
            return None
    if isinstance(recognized, RecognizedDialog):
        return CanonicalRecognition(recognized, check)
    return recognized
