"""Schedule one-time dialog reads independently of live capture."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, RLock
from time import monotonic
from typing import Protocol, Unpack

from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogRead,
    DialogReadOptions,
    DialogVoiceRouter,
    run_dialog_read_safely,
)
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import CaptureCalibration


class _DialogReadFuture(Protocol):
    def done(self) -> bool: ...

    def cancel(self) -> bool: ...
    def cancelled(self) -> bool: ...
    def result(self, timeout: float | None = None) -> object: ...


class _DialogReadExecutor(Protocol):
    def submit(
        self, callback: Callable[..., object], /, *args: object, **kwargs: object
    ) -> _DialogReadFuture: ...


class _LiveReaderState(Protocol):
    @property
    def is_running(self) -> bool: ...


type _DeliverDialog = Callable[[str, str, CapturedDialogFrame | None], object]


@dataclass(frozen=True)
class _ReadCancellation:
    shutdown: Event | None
    stop: Event = field(default_factory=Event)

    def is_set(self) -> bool:
        return self.stop.is_set() or (
            self.shutdown is not None and self.shutdown.is_set()
        )


class _DialogFrameSelector(Protocol):
    def __call__(
        self,
        frame: CapturedDialogFrame,
        calibration: CaptureCalibration | None,
        /,
        *,
        cancel_event: Event,
    ) -> CapturedDialogFrame: ...


type PrepareDialogRead = Callable[[_ReadCancellation], DialogRead]


class DialogReadScheduler:
    def __init__(
        self,
        executor: _DialogReadExecutor,
        prepare: PrepareDialogRead,
        *,
        live_reader: _LiveReaderState | None = None,
        shutdown_requested: Event | None = None,
        error_handler: Callable[[Exception], object] | None = None,
        observation_handler: _DeliverDialog | None = None,
    ) -> None:
        self._executor = executor
        self._prepare = prepare
        self._error_handler = error_handler
        self._observation_handler = observation_handler
        self._live_reader = live_reader
        self._shutdown_requested = shutdown_requested
        self._active_read: _DialogReadFuture | None = None
        self._request: _ReadCancellation | None = None
        self._draining_reads: list[_DialogReadFuture] = []
        self._lock = RLock()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._active_read is not None and not self._active_read.done()

    @property
    def has_pending_work(self) -> bool:
        with self._lock:
            return self.is_running or any(
                not future.done() for future in self._draining_reads
            )

    def request_cancel(self) -> None:
        """Signal Stop from the UI without waiting for delivery or draining futures."""
        request = self._request
        if request is not None:
            request.stop.set()

    def cancel(self) -> bool:
        with self._lock:
            active = self.is_running
            self.request_cancel()
            future = self._active_read
            self._active_read = None
            if future is not None:
                self._draining_reads.append(future)
        if future is not None:
            future.cancel()
        return active

    def wait(self, timeout_seconds: float = 5.0) -> None:
        deadline = monotonic() + timeout_seconds
        with self._lock:
            futures = tuple(self._draining_reads)
        for future in futures:
            if not future.cancelled():
                future.result(timeout=max(0.0, deadline - monotonic()))
        with self._lock:
            self._draining_reads = [f for f in self._draining_reads if not f.done()]

    def __call__(self) -> bool:
        with self._lock:
            if (
                self._shutdown_requested is not None
                and self._shutdown_requested.is_set()
            ):
                return False
            if self._live_reader is not None and self._live_reader.is_running:
                print("Stop live reading before requesting a one-time read")
                return False
            if self.is_running:
                print("A dialog read is already in progress")
                return False

            self.request_cancel()
            request = self._request = _ReadCancellation(self._shutdown_requested)
            try:
                read = self._prepare(request)
            except OCRPreviewCancelled:
                return False
            frame: CapturedDialogFrame | None = None

            def observe(captured: CapturedDialogFrame) -> None:
                nonlocal frame
                frame = captured

            def guarded_deliver(character: str, text: str) -> object:
                with self._lock:
                    if request.is_set() or (
                        read.cancelled is not None and read.cancelled()
                    ):
                        return False
                    if self._observation_handler is not None:
                        return self._observation_handler(character, text, frame)
                    return read.deliver(character, text)

            job = replace(
                read,
                speech_handler=guarded_deliver,
                frame_observer=observe
                if self._observation_handler is not None
                else None,
            )
            self._active_read = self._executor.submit(
                run_dialog_read_safely, job, self._error_handler
            )
            return True


def create_dialog_read_scheduler(
    executor: _DialogReadExecutor,
    voice_router: DialogVoiceRouter,
    screenshot_directory: str | Path,
    *,
    live_reader: _LiveReaderState | None = None,
    shutdown_requested: Event | None = None,
    error_handler: Callable[[Exception], object] | None = None,
    observation_handler: _DeliverDialog | None = None,
    correction_dictionary_provider: Callable[[], OCRCorrectionDictionary] | None = None,
    calibration_provider: Callable[[], CaptureCalibration] | None = None,
    result_resolver: Callable[[OCRResult, Callable[[], bool]], OCRResult] | None = None,
    frame_selector: _DialogFrameSelector | None = None,
    **options: Unpack[DialogReadOptions],
) -> DialogReadScheduler:
    defaults = DialogRead(voice_router, screenshot_directory, **options)

    def prepare(request: _ReadCancellation) -> DialogRead:
        calibration = (
            calibration_provider() if calibration_provider is not None else None
        )

        def select(captured: CapturedDialogFrame) -> CapturedDialogFrame:
            assert frame_selector is not None
            return frame_selector(captured, calibration, cancel_event=request.stop)

        def resolve(result: OCRResult) -> OCRResult:
            assert result_resolver is not None
            return result_resolver(result, request.is_set)

        return replace(
            defaults,
            correction_dictionary=correction_dictionary_provider()
            if correction_dictionary_provider is not None
            else defaults.correction_dictionary,
            region=calibration.dialogue if calibration is not None else None,
            ocr_regions=calibration.ocr_regions if calibration is not None else None,
            result_resolver=resolve if result_resolver is not None else None,
            frame_selector=select if frame_selector is not None else None,
            cancelled=request.is_set,
        )

    return DialogReadScheduler(
        executor,
        prepare,
        live_reader=live_reader,
        shutdown_requested=shutdown_requested,
        error_handler=error_handler,
        observation_handler=observation_handler,
    )
