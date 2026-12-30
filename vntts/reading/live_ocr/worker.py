"""Serial handoff from capture to OCR, dialogue admission and speech."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.reading.frames import FrameContext
from vntts.reading.live_ocr.contracts import (
    Observation,
    RecognizedDialog,
)
from vntts.reading.live_ocr.dialogue import LiveDialogue
from vntts.reading.live_ocr.recognition import (
    CanonicalRecognition,
    ocr_inactive_reason_locked,
    publish_screen_observation,
    recognize_current_frame,
)
from vntts.reading.page_progress import PageProgress
from vntts.reading.pipeline.ocr import (
    TrackerAdmissionDiagnostics,
    frame_capture_evidence,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from vntts.reading.advance.retry import AdvanceRetry
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.observation import ReadingLayout, ReadingObservation
    from vntts.reading.tracking import IncrementalDialogTracker


@dataclass(slots=True)
class LiveOCRWorker:
    """Keep configuration across starts and create fresh recognition state per run."""

    reader: LiveDialogReader
    prepare: Callable[[Event], None] | None
    tracker_factory: Callable[..., IncrementalDialogTracker]
    tracker_options: dict[str, object]

    def run(self, stop_event: Event) -> None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        if self.prepare is not None:
            ocr.call("preparing-ocr", self.prepare, stop_event)
        tracker = ocr.call(
            "initializing-tracker", self.tracker_factory, **self.tracker_options
        )
        frames = OCRFrameConsumer(reader, tracker)
        try:
            while not stop_event.is_set():
                frames.consume_next(stop_event)
        finally:
            frames.admission.finish()

        ocr.progress("flushing")
        if not reader.stop_event.is_set() and not reader.is_shutting_down:
            # A layout switch may have replaced the initial tracker.
            current = frames.dialogue.tracker
            chunks = ocr.call("flushing-tracker", current.flush)
            ocr.call(
                "scheduling-flush", reader.requests.schedule_tracked, current, chunks
            )
        ocr.progress("finished")


class OCRFrameConsumer:
    """One run's dialogue, page progress and admission diagnostics."""

    def __init__(
        self,
        reader: LiveDialogReader,
        tracker: IncrementalDialogTracker,
    ) -> None:
        self.reader = reader
        self.dialogue = LiveDialogue(reader, tracker)
        self.admission = TrackerAdmissionDiagnostics(reader.pipeline.report)
        self.page_layout: ReadingLayout | None = None
        self.page_progress: PageProgress | None = None
        self._page_buffer: object | None = None
        self._buffer_since: float | None = None

    def consume_next(self, stop_event: Event) -> None:
        reader = self.reader
        reader.pipeline.ocr.progress("waiting-for-frame")
        snapshot = None
        retry = None
        retry_observed = False
        try:
            with ExitStack() as reports, reader.pause_condition:
                reader.pause_condition.wait_for(
                    lambda: reader.frames.pending or stop_event.is_set()
                )
                if stop_event.is_set():
                    return
                snapshot = reader.frames.latest
                retry = reader.advance.confirmation.retry
                screen = reader._observe_frame_layout_locked(snapshot.frame)
                self.dialogue.select_layout_locked(screen.tracked_layout, reports)
                context = FrameContext.capture_locked(reader)
                if not snapshot.same_capture(context.latest):
                    return
            retry_observed = self._process(context, screen, retry)
        except Exception as error:
            if snapshot is None:
                raise
            reader.pipeline.ocr.call("reporting-error", reader.report_error, error)
            with reader.state_lock:
                reader.capture.next_interval = reader.capture.interval_seconds
        finally:
            if snapshot is not None:
                with reader.pause_condition:
                    # An unconfirmed retry belongs to this capture alone.
                    if retry is not None and not retry_observed:
                        reader.advance.confirmation.discard_retry_locked(retry)
                    reader.frames.processed_version = snapshot.version
                    reader.pause_condition.notify_all()

    def _process(
        self,
        context: FrameContext,
        screen: ReadingObservation,
        retry: AdvanceRetry | None,
    ) -> bool:
        """Return whether this frame supplied evidence for the pending retry."""
        reader = self.reader
        ocr = reader.pipeline.ocr
        snapshot = context.latest
        if screen.layout.page:
            self._process_page(context, screen)
            return False
        purpose = ocr.call("reading-purpose", screen.ocr_purpose, reader.ocr_purpose)
        with reader.state_lock:
            if not context.is_current_locked(reader):
                return False
            self.page_progress = None
            self.page_layout = None
            awaiting_dialogue = reader.advance.awaiting_dialogue_locked()
        if purpose is None:
            self.admission.observe(
                self.dialogue.tracker, reader.run_id, "visual", snapshot, "visual-only"
            )
            ocr.call(
                "observing-frame", reader.frame_observed, snapshot, "locked-visual-only"
            )
            return False
        recognition = recognize_current_frame(reader, context, purpose)
        if recognition is None:
            return False
        result = self.dialogue.observe(
            snapshot, screen, recognition, awaiting_dialogue=awaiting_dialogue
        )
        tracker = self.dialogue.tracker
        self.admission.observe(
            tracker, reader.run_id, "ocr", snapshot, result.hold_reason
        )
        if result.chunks is not None:
            ocr.call(
                "scheduling-speech",
                reader.requests.schedule_tracked,
                tracker,
                result.chunks,
            )
        reader.capture.observe(result.observation)
        if result.hold_reason is not None:
            return False
        with reader.state_lock:
            if retry is not reader.advance.confirmation.retry:
                retry = None
            if reader.advance.frame_request is None and retry is None:
                return False
        # A controller replacement cannot serve as visual evidence for an input.
        return reader.advance.observe_frame(
            snapshot, retry=retry, dialog=self._retry_dialog(tracker, recognition)
        )

    def _recent_page_repeat(
        self, buffer_id: object | None, captured_at: float | None
    ) -> bool:
        # Use the first observation on the reader's clock. Repeated capture
        # requests must not restart the idle timeout on a static screen.
        if buffer_id is None or buffer_id != self._page_buffer:
            self._page_buffer = buffer_id
            self._buffer_since = captured_at
            return False
        return (
            captured_at is not None
            and self._buffer_since is not None
            and not self.dialogue.tracker.idle_elapsed(self._buffer_since, captured_at)
        )

    def _process_page(self, context: FrameContext, screen: ReadingObservation) -> None:
        reader = self.reader
        ocr = reader.pipeline.ocr
        if not ocr.call("validating-page-focus", reader.capture.is_focused):
            return
        snapshot = context.latest
        capture_id, captured_at = frame_capture_evidence(snapshot.frame)
        if captured_at is None:
            captured_at = snapshot.captured_at
        ocr.progress("tracking-page")
        with ExitStack() as reports, reader.state_lock:
            if (
                not context.is_current_locked(reader)
                or ocr_inactive_reason_locked(reader) is not None
            ):
                return
            if self.page_progress is None or self.page_layout != screen.layout:
                self.page_layout = screen.layout
                self.page_progress = PageProgress()
                self._page_buffer = None
            texts = self.page_progress.observe(
                screen.page_lines,
                recent_repeat=self._recent_page_repeat(
                    screen.page_buffer_id, captured_at
                ),
            )
            reader._record_route_observation(snapshot, "ocr")
            if texts:
                reader.requests.admit_page_locked(texts, reports, capture_id=capture_id)
            reader.frames.screen_serial += 1
            serial = reader.frames.screen_serial
            queue_epoch = reader.speech.epoch
        if texts:
            ocr.call("scheduling-page", reader.speech.dispatch)
        page_text = "\n".join(line.text for line in screen.page_lines)
        publish_screen_observation(
            reader, page_text, False, context.run_id, queue_epoch, serial
        )
        reader.capture.observe(("Narrator", page_text))

    @staticmethod
    def _retry_dialog(
        tracker: IncrementalDialogTracker,
        observation: Observation | CanonicalRecognition,
    ) -> RecognizedDialog | None:
        if not tracker.is_idle_complete():
            return None
        character: str | None
        if isinstance(observation, CanonicalRecognition):
            dialog = observation.dialog
            if (
                not dialog.exact_match
                or dialog.line_id != tracker.canonical_line_id
                or (
                    dialog.observed_text is not None
                    and " ".join(dialog.observed_text.split()) != dialog.text
                )
            ):
                return None
            character, text = dialog.character, dialog.text
        else:
            character, text = observation
        if (
            not character
            or not text
            or (character, text) != (tracker.character, tracker.committed_text)
        ):
            return None
        return RecognizedDialog(character, text, tracker.canonical_line_id)
