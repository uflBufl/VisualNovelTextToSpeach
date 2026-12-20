"""Select text from one calibrated scene. Only live capture opens documents."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from vntts.dialog_capture import CapturedDialogFrame
from vntts.model_assets import ModelDownloadCancelled
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.live import LiveDialogReader
from vntts.reading.scene_documents import SceneDocuments, hold_document

if TYPE_CHECKING:
    from threading import Event

    from vntts.controller import AppController
    from vntts.ocr.detection import ScreenTextDetection
    from vntts.ocr.detection_worker import TextDetectionWorker
    from vntts.ocr.regions import DialogRegion
    from vntts.reading.areas import CaptureCalibration
    from vntts.reading.documents import ReadingDocument
    from vntts.settings import AppSettings


class ReadingScene:
    def __init__(self, app: AppController) -> None:
        self._app = app

    def live(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration,
        settings: AppSettings,
        cancellation: Event,
    ) -> CapturedDialogFrame:
        enabled = settings.detect_anecdotes
        selected = self.select(
            frame,
            calibration,
            settings=settings,
            cancel_event=cancellation,
            documents=self._app.anecdotes.pending_documents() if enabled else (),
        )
        if not isinstance(selected, CapturedDialogFrame):
            return selected
        return self.hold(selected, detect_anecdotes=enabled)

    def hold(
        self, frame: CapturedDialogFrame, *, detect_anecdotes: bool
    ) -> CapturedDialogFrame:
        app = self._app
        if detect_anecdotes:
            app.anecdotes.observe(frame)
        if held := hold_document(app, frame):
            return held
        return app.anecdotes.hold_action(frame) if detect_anecdotes else frame

    def select(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration | None = None,
        *,
        settings: AppSettings | None = None,
        cancel_event: Event | None = None,
        story_region: DialogRegion | None = None,
        require_model: bool = False,
        documents: tuple[ReadingDocument, ...] = (),
    ) -> CapturedDialogFrame:
        app = self._app
        settings = settings if settings is not None else app.settings
        cancellation = (
            cancel_event if cancel_event is not None else app.shutdown_requested
        )
        if (
            not settings.discover_text_layouts
            or not isinstance(frame, CapturedDialogFrame)
            or frame.canonical_image is None
            or (app.caption_discovery_unavailable and not require_model)
        ):
            return frame
        if calibration is not None:
            story_region = calibration.scene
        elif story_region is None:
            story_region = app._story_region()
        if story_region is None:
            return frame
        with app.caption_discovery_lock:
            if cancellation.is_set() or app.shutdown_requested.is_set():
                raise OCRPreviewCancelled("Screen text preparation cancelled")
            if app.caption_discovery_unavailable and not require_model:
                return frame
            try:
                discovery = app._prepare_caption_discovery(cancellation)
            except ModelDownloadCancelled, OCRPreviewCancelled:
                raise
            except RecognitionFilesUnavailable as error:
                if require_model:
                    raise
                app.caption_discovery_unavailable = True
                app.error_handler(error)
                return frame
            except Exception as error:
                app.caption_discovery_unavailable = True
                app.error_handler(
                    RuntimeError(
                        f"Scene text is unavailable: {error}. "
                        "Reading can continue in the dialogue box."
                    )
                )
                return frame
        started = monotonic()
        selected, _ = self._recognize(
            frame,
            discovery,
            story_region,
            settings.ocr_minimum_confidence,
            cancellation,
            detect_anecdotes=settings.detect_anecdotes,
            read_map_content=settings.read_map_content,
            documents=documents,
        )
        return replace(selected, layout_detection_ms=(monotonic() - started) * 1000)

    def preview(
        self,
        frame: CapturedDialogFrame,
        story_region: DialogRegion,
        minimum: float,
        cancellation: Event,
        *,
        detect_anecdotes: bool,
        read_map_content: bool,
    ) -> OCRResult:
        discovery = self._app._prepare_caption_discovery(cancellation)
        selected, detection = self._recognize(
            frame,
            discovery,
            story_region,
            minimum,
            cancellation,
            detect_anecdotes=detect_anecdotes,
            read_map_content=read_map_content,
            preview=True,
        )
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
        discovery: TextDetectionWorker,
        story_region: DialogRegion,
        minimum: float,
        cancellation: Event,
        *,
        detect_anecdotes: bool,
        read_map_content: bool,
        documents: tuple[ReadingDocument, ...] = (),
        preview: bool = False,
    ) -> tuple[CapturedDialogFrame, ScreenTextDetection]:
        app = self._app
        matcher = app.dialogue_matcher
        sources = SceneDocuments(
            documents,
            matcher.map_text
            if read_map_content and not app.navigation.audio_active()
            else None,
        )
        full_scene = sources.covers_dialogue
        assert frame.canonical_image is not None
        detection = discovery.detect(
            frame.canonical_image,
            allowed_region=story_region,
            covered_region=None if full_scene else frame.capture_region,
            dialogue_region=None if full_scene else frame.dialogue_text_region,
            detect_anecdotes=detect_anecdotes,
            cancel_event=cancellation,
        )
        if preview:
            with app.caption_discovery_lock:
                if cancellation.is_set() or app.shutdown_requested.is_set():
                    raise OCRPreviewCancelled("Screen text detection cancelled")
                if app.caption_discovery is discovery:
                    app.caption_discovery_unavailable = False
        elif cancellation.is_set() or app.shutdown_requested.is_set():
            raise OCRPreviewCancelled("Story caption selection cancelled")
        if full_scene:
            reader = app.live_reader
            current = (
                reader.open_document if isinstance(reader, LiveDialogReader) else None
            )
            opened = sources.select(frame, detection, minimum, current)
            if opened is not None:
                # The catalog can be replaced while OCR or document matching runs.
                if (
                    matcher is not app.dialogue_matcher
                    or cancellation.is_set()
                    or app.shutdown_requested.is_set()
                ):
                    raise OCRPreviewCancelled("Scene document selection cancelled")
                return opened, detection
        return app.recognition.select_caption(
            frame, detection, minimum, cancellation
        ), detection
