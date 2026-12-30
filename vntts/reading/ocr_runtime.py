"""Own Reading's native dialogue OCR and shared scene detector."""

from __future__ import annotations

import logging
from threading import Event, Lock, RLock
from typing import TYPE_CHECKING

from vntts.asset_integrity import ModelIntegrityError
from vntts.cleanup import cleanup_on_exit
from vntts.model_assets import ModelDownloadCancelled
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.detection import (
    SCENE_DETECTION_MAX_SIDE,
    cached_text_detection_models,
)
from vntts.ocr.detection_worker import TextDetectionWorker
from vntts.ocr.screen_text import ScreenTextDetection
from vntts.ocr.sparse import cached_sparse_ocr_model
from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled
from vntts.ocr.worker import (
    cancel_pending_ocr,
    close_ocr_worker,
    configure_sparse_ocr,
    open_ocr_worker,
    probe_native_ocr,
)
from vntts.profiles import resolve_story_region
from vntts.reading.screen_page import recover_wrap

if TYPE_CHECKING:
    from pathlib import Path

    from PIL import Image

    from vntts.controller import AppController, _Executor, _ExecutorFuture
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.ocr.regions import DialogRegion
    from vntts.settings import AppSettings


def local_sparse_model(language: str) -> Path | None:
    """Short-line rescue is optional and uses only verified local files."""
    if language.casefold() in {"eng", "en"}:
        try:
            return cached_sparse_ocr_model()
        except OSError, ModelIntegrityError:
            pass
    return None


def detect_page_lines(
    worker: TextDetectionWorker,
    image: Image.Image,
    region: DialogRegion,
    minimum: float,
    stop: CancellationSignal | None = None,
) -> ScreenTextDetection:
    """Use the same full-window evidence for live pages, preview and replay."""

    def detect(area: DialogRegion, *, detailed: bool = False) -> ScreenTextDetection:
        return worker.detect(
            image,
            allowed_region=area,
            covered_region=None,
            dialogue_region=None,
            detect_anecdotes=False,
            cancel_event=stop,
            detailed=detailed,
        )

    if max(image.size) <= SCENE_DETECTION_MAX_SIDE:
        return detect(region)
    return recover_wrap(detect(region, detailed=True), image, region, minimum, detect)


class ReadingOCR:
    def __init__(self, app: AppController) -> None:
        self._app = app
        self._native_lock = Lock()
        self._sparse_model: Path | None = None
        self._prepared_language: str | None = None
        self._scene_lock = RLock()
        self._scene_worker: TextDetectionWorker | None = None
        self.scene_unavailable = False
        self._executor: _Executor | None = None
        self._futures: tuple[_ExecutorFuture, ...] = ()

    def open(self) -> None:
        open_ocr_worker()

    def _cancelled(self, stop: CancellationSignal) -> bool:
        return stop.is_set() or self._app.shutdown_requested.is_set()

    def prepare(self, settings: AppSettings, cancellation: Event) -> None:
        """Publish both jobs under the runtime startup lock before content loading."""
        if self._cancelled(cancellation):
            return
        if self._executor is None:
            self._executor = self._app.thread_pool_executor_factory(
                max_workers=2, thread_name_prefix="reading-recognition"
            )
        self._futures = tuple(f for f in self._futures if not f.done())
        for task in (self.prepare_scene, self.prepare_native):
            self._futures += (
                self._executor.submit(task, cancellation, settings=settings),
            )

    @property
    def preparing(self) -> bool:
        # A draft preview can also be checking model files outside our pool.
        return self._scene_lock.locked() or any(
            not future.done() for future in self._futures
        )

    def begin_shutdown(self) -> None:
        # Runtime shutdown has signalled the scene worker's cancellation event.
        # Interrupt native probes without waiting for either preparation lock.
        close_ocr_worker()

    def drain(self, *, wait: bool) -> None:
        if not wait:
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
            return
        # Closing the detector takes the same lock as cold model verification.
        # Wait for it only in the blocking drain, before runtime admission reopens.
        with cleanup_on_exit(
            self._close_scene, description="Screen text worker shutdown"
        ):
            if self._executor is not None:
                self._executor.shutdown(wait=True)
        self._executor = None
        self._futures = ()
        self._prepared_language = None

    def configure_native(self, settings: AppSettings) -> None:
        with self._native_lock:
            self._configure_native(settings, self._app.shutdown_requested)

    def _configure_native(self, settings: AppSettings, stop: Event) -> None:
        model = local_sparse_model(settings.ocr_language)
        if self._cancelled(stop):
            return
        configure_sparse_ocr(model)
        if model != self._sparse_model:
            self._sparse_model = model
            self._prepared_language = None

    def prepare_native(
        self, stop: Event, *, settings: AppSettings | None = None
    ) -> None:
        try:
            with self._native_lock:
                if self._cancelled(stop):
                    return
                # Early startup precedes settings publication. Live starts already
                # have the runtime's sparse model configured.
                if settings is not None:
                    self._configure_native(settings, stop)
                language = (settings or self._app.settings).ocr_language
                if self._cancelled(stop) or self._prepared_language == language:
                    return
                probe_native_ocr(
                    language=language, cancelled=lambda: self._cancelled(stop)
                )
                if not self._cancelled(stop):
                    self._prepared_language = language
        except OCRPreviewCancelled:
            return
        except Exception:
            # The first real request owns error reporting and recovery.
            logging.getLogger(__name__).debug("OCR warm-up failed", exc_info=True)

    def prepare_scene(
        self, stop: Event, *, settings: AppSettings | None = None
    ) -> None:
        settings = settings or self._app.settings
        if (
            self._cancelled(stop)
            or not settings.discover_text_layouts
            or self.scene_unavailable
        ):
            return
        try:
            if resolve_story_region(settings, self._app.profile_store) is not None:
                with self._scene_lock:
                    if self.scene_unavailable:
                        return
                    worker = self._worker(stop)
                worker.prepare(cancel_event=stop)
        except OCRPreviewCancelled:
            return
        except Exception:
            logging.getLogger(__name__).debug("Layout warm-up failed", exc_info=True)

    def _check_scene(self, stop: CancellationSignal) -> None:
        if self._cancelled(stop):
            raise OCRPreviewCancelled("Screen text detection cancelled")

    def _worker(self, stop: CancellationSignal) -> TextDetectionWorker:
        """Construct once under the scene lock. Never hold it during inference."""
        self._check_scene(stop)
        if self._scene_worker is None:
            self._app.status_handler("Preparing screen text recognition…")
            try:
                paths = cached_text_detection_models()
            except Exception:
                self._check_scene(stop)
                raise
            self._check_scene(stop)
            self._scene_worker = TextDetectionWorker(
                *paths, cancel_event=self._app.shutdown_requested
            )
        return self._scene_worker

    def retry_scene(self) -> None:
        # A settings refresh can reuse an already warmed detector.
        with self._scene_lock:
            self.scene_unavailable = False

    def _scene_for_reading(
        self, stop: CancellationSignal, *, require_model: bool
    ) -> TextDetectionWorker | None:
        if self.scene_unavailable and not require_model:
            return None
        try:
            return self._worker(stop)
        except ModelDownloadCancelled, OCRPreviewCancelled:
            raise
        except Exception as error:
            self._check_scene(stop)
            if isinstance(error, RecognitionFilesUnavailable):
                if require_model:
                    raise
                failure: Exception = error
            else:
                next_step = (
                    "Restore scene text or turn off scrolling page mode."
                    if self._app.settings.read_screen_pages
                    else "Reading can continue in the dialogue box."
                )
                failure = RuntimeError(
                    f"Scene text is unavailable: {error}. {next_step}"
                )
            self.scene_unavailable = True
            self._app.error_handler(failure)
            return None

    def detect_scene(
        self,
        frame: CapturedDialogFrame,
        region: DialogRegion,
        stop: CancellationSignal,
        *,
        include_dialogue: bool,
        detect_anecdotes: bool,
        preview: bool,
        require_model: bool,
        detailed: bool = False,
        page_minimum: float | None = None,
    ) -> ScreenTextDetection | None:
        image = frame.canonical_image
        assert image is not None
        if detailed and max(image.size) <= SCENE_DETECTION_MAX_SIDE:
            return None
        with self._scene_lock:
            worker = (
                self._worker(stop)
                if preview
                else self._scene_for_reading(stop, require_model=require_model)
            )
        if worker is None:
            return None
        try:
            detection = (
                detect_page_lines(worker, image, region, page_minimum, stop)
                if page_minimum is not None
                else worker.detect(
                    image,
                    allowed_region=region,
                    covered_region=None if include_dialogue else frame.capture_region,
                    dialogue_region=None
                    if include_dialogue
                    else frame.dialogue_text_region,
                    detect_anecdotes=detect_anecdotes,
                    cancel_event=stop,
                    detailed=detailed,
                )
            )
        except Exception:
            # Shutdown may have closed this worker just before request admission.
            self._check_scene(stop)
            raise
        with self._scene_lock:
            self._check_scene(stop)
            if preview and self._scene_worker is worker:
                self.scene_unavailable = False
        return detection

    def cancel_pending(self) -> None:
        # Live scene requests use the reader stop event. An independent draft
        # preview may still be using the same detector.
        cancel_pending_ocr()

    def _close_scene(self) -> None:
        with self._scene_lock:
            if self._scene_worker is not None:
                self._scene_worker.close()
                self._scene_worker = None
            self.scene_unavailable = False
