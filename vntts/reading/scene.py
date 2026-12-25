"""Select text from one calibrated scene. Only live capture opens documents."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.captions import select_caption
from vntts.ocr.detection import SCENE_DETECTION_MAX_SIDE
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled
from vntts.reading.dialogue import StoryMatchingCancelled
from vntts.reading.document_playback import update_document_playback
from vntts.reading.live import LiveDialogReader
from vntts.reading.scene_documents import SceneDocuments
from vntts.reading.screen_page import select_page

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.ocr.corrections import OCRCorrectionDictionary
    from vntts.ocr.regions import DialogRegion
    from vntts.ocr.screen_text import ScreenTextDetection
    from vntts.reading.areas import CaptureCalibration
    from vntts.reading.documents import ReadingDocument
    from vntts.reading.matching.matcher import DialogueMatcher
    from vntts.reading.recognition import StoryObservationLease
    from vntts.settings import AppSettings


@dataclass(frozen=True, slots=True)
class SceneRequest:
    """Keep the capture source and the rules that determined OCR coverage together."""

    settings: AppSettings
    target: object | None
    reader: LiveDialogReader | None
    matcher: DialogueMatcher
    corrections: OCRCorrectionDictionary
    audio_active: bool
    cancellation: CancellationSignal
    lease: StoryObservationLease


class ReadingScene:
    def __init__(self, app: AppController) -> None:
        self._app = app

    def begin(
        self,
        cancellation: CancellationSignal | None = None,
        *,
        source_only: bool = False,
    ) -> SceneRequest:
        app = self._app
        with app.navigation.lock:
            reader = app.live_reader
            stop = cancellation
            if stop is None:
                stop = (
                    reader.stop_event
                    if isinstance(reader, LiveDialogReader)
                    else app.shutdown_requested
                )
            generation = getattr(reader, "active_generation", None)
            audio_active = app.navigation.audio_active()

            # Use only the original stop signal for the shared OCR worker. A
            # superseded scene discards its result without killing the worker.
            def cancelled() -> bool:
                return (
                    stop.is_set()
                    or audio_active != app.navigation.audio_active()
                    or (
                        not source_only
                        and generation != getattr(reader, "active_generation", None)
                    )
                )

            # A manual snapshot owns its captured dictionary and stop signal.
            # Progress on the live reader must not retire an unrelated snapshot.
            lease = app.recognition.lease_locked(source_only=source_only)
            lease.request_cancelled = cancelled
            return SceneRequest(
                app.settings,
                app.capture_target,
                reader,
                app.dialogue_matcher,
                app.correction_dictionary,
                audio_active,
                stop,
                lease,
            )

    def live(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration,
        request: SceneRequest,
    ) -> CapturedDialogFrame:
        enabled = (
            request.settings.detect_anecdotes and not request.settings.read_screen_pages
        )
        selected = self.select(
            frame,
            calibration,
            request=request,
            documents=self._app.anecdotes.pending_documents() if enabled else (),
        )
        if not isinstance(selected, CapturedDialogFrame):
            return selected
        return self.hold(selected, request)

    def hold(
        self, frame: CapturedDialogFrame, request: SceneRequest
    ) -> CapturedDialogFrame:
        app = self._app
        app.recognition.require_current(request.lease)
        if request.settings.read_screen_pages:
            return frame
        cancelled = partial(app.recognition.observation_cancelled, request.lease)
        enabled = request.settings.detect_anecdotes
        if enabled:
            app.anecdotes.observe(frame, cancelled=cancelled)
        if held := update_document_playback(
            app, request.reader, frame, cancelled=cancelled
        ):
            return held
        if enabled:
            frame = app.anecdotes.hold_action(frame, cancelled=cancelled)
        return frame

    def select(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration | None = None,
        *,
        cancel_event: CancellationSignal | None = None,
        request: SceneRequest | None = None,
        story_region: DialogRegion | None = None,
        require_model: bool = False,
        documents: tuple[ReadingDocument, ...] = (),
    ) -> CapturedDialogFrame:
        app = self._app
        if request is None:
            request = self.begin(
                cancel_event if cancel_event is not None else app.shutdown_requested
            )
        else:
            # The capture can outlive its catalog, even before the detector starts.
            app.recognition.require_current(request.lease)
        settings = request.settings
        if not isinstance(frame, CapturedDialogFrame):
            return frame
        if (
            not settings.discover_text_layouts
            or frame.canonical_image is None
            or (app.ocr.scene_unavailable and not require_model)
        ):
            return (
                frame.as_pending("screen-page") if settings.read_screen_pages else frame
            )
        if calibration is not None:
            story_region = calibration.scene
        elif story_region is None:
            story_region = app._story_region()
        if story_region is None:
            return (
                frame.as_pending("screen-page") if settings.read_screen_pages else frame
            )
        started = monotonic()
        selected, detection = self._recognize(
            frame,
            story_region,
            settings.ocr_minimum_confidence,
            request,
            detect_anecdotes=settings.detect_anecdotes,
            read_map_content=settings.read_map_content,
            read_screen_pages=settings.read_screen_pages,
            documents=documents,
            require_model=require_model,
        )
        if detection is None:
            return selected
        return replace(selected, layout_detection_ms=(monotonic() - started) * 1000)

    def preview(
        self,
        frame: CapturedDialogFrame,
        story_region: DialogRegion,
        minimum: float,
        request: SceneRequest,
        *,
        detect_anecdotes: bool,
        read_map_content: bool,
        read_screen_pages: bool = False,
    ) -> OCRResult:
        self._app.recognition.require_current(request.lease)
        selected, detection = self._recognize(
            frame,
            story_region,
            minimum,
            request,
            detect_anecdotes=detect_anecdotes,
            read_map_content=read_map_content,
            read_screen_pages=read_screen_pages,
            preview=True,
        )
        assert detection is not None
        if selected.recognized_result is not None:
            if selected.layout_kind == "anecdote":
                return replace(selected.recognized_result, profile="anecdote-ppocr")
            return selected.recognized_result
        return OCRResult(
            "Narrator",
            "",
            0,
            "dialogue-active"
            if detection.dialogue_text_present
            else "layout-pending"
            if selected.layout_kind == "pending"
            else "story-area-empty",
            0,
        )

    def _recognize(
        self,
        frame: CapturedDialogFrame,
        story_region: DialogRegion,
        minimum: float,
        request: SceneRequest,
        *,
        detect_anecdotes: bool,
        read_map_content: bool,
        read_screen_pages: bool,
        documents: tuple[ReadingDocument, ...] = (),
        preview: bool = False,
        require_model: bool = False,
    ) -> tuple[CapturedDialogFrame, ScreenTextDetection | None]:
        app = self._app
        if read_screen_pages:
            assert frame.canonical_image is not None
            detection = app.ocr.detect_scene(
                frame,
                story_region,
                request.cancellation,
                include_dialogue=True,
                detect_anecdotes=False,
                preview=preview,
                require_model=require_model,
                detailed=max(frame.canonical_image.size) > SCENE_DETECTION_MAX_SIDE,
            )
            app.recognition.require_current(request.lease)
            return select_page(frame, detection, story_region, minimum), detection
        map_reader = (
            request.matcher.map_reader
            if read_map_content and not request.audio_active
            else None
        )
        sources = SceneDocuments(documents, map_reader)
        detection = app.ocr.detect_scene(
            frame,
            story_region,
            request.cancellation,
            include_dialogue=sources.covers_dialogue,
            detect_anecdotes=detect_anecdotes,
            preview=preview,
            require_model=require_model,
        )
        app.recognition.require_current(request.lease)
        if detection is None:
            return frame, None
        if sources.covers_dialogue:
            reader = request.reader
            current = (
                reader.notices.open_document
                if isinstance(reader, LiveDialogReader)
                else None
            )
            opened = sources.select(frame, detection, minimum, current=current)
            app.recognition.require_current(request.lease)
            if opened is not None:
                return opened, detection
            if (
                map_reader is not None
                and not detection.anecdote
                and not detection.dialogue_text_present
                and (heading := map_reader.index.note_heading(detection.lines, minimum))
            ):
                detail = app.ocr.detect_scene(
                    frame,
                    story_region,
                    request.cancellation,
                    include_dialogue=True,
                    detect_anecdotes=False,
                    preview=preview,
                    require_model=require_model,
                    detailed=True,
                )
                app.recognition.require_current(request.lease)
                if detail is not None:
                    opened = map_reader.select(
                        frame, detail, minimum, current, note_heading=heading
                    )
                    app.recognition.require_current(request.lease)
                    if opened is not None:
                        return opened, detail
        if detection.dialogue_text_present:
            return frame, detection
        return self.select_caption(frame, detection, minimum, request), detection

    def select_caption(
        self,
        frame: CapturedDialogFrame,
        detection: ScreenTextDetection,
        minimum: float,
        request: SceneRequest,
    ) -> CapturedDialogFrame:
        app = self._app
        try:
            selected = select_caption(
                frame,
                detection,
                minimum,
                prepare_matcher=partial(app.recognition.caption_matcher, request),
                silent_reply=app.anecdotes.silent_reply,
            )
        except StoryMatchingCancelled:
            raise OCRPreviewCancelled("Story caption selection cancelled") from None
        app.recognition.require_current(request.lease)
        return selected
