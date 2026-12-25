"""One lifetime for the live capture producer and its OCR consumer."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from functools import partial
from threading import TIMEOUT_MAX, Event
from time import monotonic
from typing import TYPE_CHECKING, ParamSpec, Protocol, TypeVar

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader


_P = ParamSpec("_P")
_R = TypeVar("_R")


class WorkerExecutor(Protocol):
    def submit(
        self,
        function: Callable[_P, _R],
        /,
        *arguments: _P.args,
        **keywords: _P.kwargs,
    ) -> Future[_R]: ...


class CaptureWorkers:
    """Share the reader lock. Executors belong to the controller or replay."""

    def __init__(
        self,
        reader: LiveDialogReader,
        capture_executor: WorkerExecutor,
        ocr_executor: WorkerExecutor,
    ) -> None:
        self._reader = reader
        self.capture_executor = capture_executor
        self.ocr_executor = ocr_executor
        self.capture_future: Future[None] | None = None
        self.ocr_future: Future[None] | None = None
        self.stop_event = Event()
        self._starting: Event | None = None

    def _capturing_locked(self) -> bool:
        return self.capture_future is not None and not self.capture_future.done()

    def _recognizing_locked(self) -> bool:
        return self.ocr_future is not None and not self.ocr_future.done()

    def active_locked(self) -> bool:
        return (
            self._starting is not None
            or self._capturing_locked()
            or self._recognizing_locked()
        )

    def start(self, *, paused: bool, prepare: Callable[[Event], bool] | None) -> bool:
        reader = self._reader
        with reader.state_lock:
            if (
                reader.is_shutting_down
                or reader.controls.stop_pending
                or self._starting is not None
                or self._capturing_locked()
                or (self._recognizing_locked() and not self.stop_event.is_set())
            ):
                return False
            restarting = self.capture_future is not None or self.ocr_future is not None
            # Reserve before preflight or releasing old speech leases. Stop
            # can revoke this request without publishing a new reader event.
            requested = self._starting = Event()
        try:
            # Only a signalled OCR tail can still be active here. A refused
            # restart must not discard the speech left by a graceful stop.
            deadline = monotonic() + 5.0 if restarting else None
            if restarting and not self._drain(self.wait_until_idle, deadline):
                return False
            if requested.is_set() or reader.is_shutting_down:
                return False
            if prepare is not None and not prepare(requested):
                return False
            if requested.is_set() or reader.is_shutting_down:
                return False
            reader.clear_queue(reason="start-capture")
            if (
                restarting
                and not requested.is_set()
                and not self._drain(reader.speech.wait_until_idle, deadline)
            ):
                return False
            with reader.state_lock:
                if requested.is_set() or reader.is_shutting_down:
                    return False
                reader._reset_run_locked(paused=paused)
                self.stop_event = requested
                self.capture_future = self.ocr_future = None
            return self._submit(requested)
        finally:
            with reader.pause_condition:
                self._starting = None
                reader.pause_condition.notify_all()

    def _drain(
        self, wait: Callable[[float | None], None], deadline: float | None
    ) -> bool:
        try:
            wait(deadline)
        except TimeoutError as error:
            self._reader.report_error(error)
            return False
        return True

    def _submit(self, stop_event: Event) -> bool:
        # Submission and done callbacks can run application code synchronously.
        # Keep each submitted future joinable even if its peer cannot start.
        reader = self._reader
        try:
            ocr = self.ocr_executor.submit(self._run, reader._run_ocr, stop_event)
            with reader.state_lock:
                self.ocr_future = ocr
            ocr.add_done_callback(partial(self._on_done, stop_event))
            if stop_event.is_set():
                return False
            capture = self.capture_executor.submit(
                self._run, reader._run_capture, stop_event
            )
            with reader.state_lock:
                self.capture_future = capture
            capture.add_done_callback(partial(self._on_done, stop_event))
            return not stop_event.is_set()
        except BaseException:
            with reader.pause_condition:
                self._signal_locked(stop_event)
            raise

    def _run(self, worker: Callable[[Event], None], stop_event: Event) -> None:
        if stop_event.is_set():
            return
        try:
            worker(stop_event)
        except BaseException as error:
            # Wake the peer before reporting. A failing error handler must not
            # replace the original exception stored in the future.
            with self._reader.pause_condition:
                self._signal_locked(stop_event)
            if isinstance(error, Exception):
                self._reader._report_worker_error(error)
            raise

    def _on_done(self, stop_event: Event, future: Future[None]) -> None:
        # Cancellation and executor startup failures can bypass _run. A late
        # completion must only signal its own run, even after a restart.
        if stop_event.is_set():
            return
        cancelled = future.cancelled()
        error = None if cancelled else future.exception()
        if not cancelled and error is None:
            return
        with self._reader.pause_condition:
            self._signal_locked(stop_event)
        if isinstance(error, Exception):
            self._reader._report_worker_error(error)

    def _signal_locked(self, stop_event: Event) -> None:
        stop_event.set()
        self._reader.pause_condition.notify_all()

    def request_stop_locked(self) -> None:
        if self._starting is not None:
            self._starting.set()
        self._signal_locked(self.stop_event)

    def stop(self) -> bool:
        """End live input, allowing accepted speech to finish."""
        reader = self._reader
        with reader.pause_condition:
            if not self.active_locked():
                return False
            self.request_stop_locked()
            reader.discard_observed_dialog_locked()
            reader.controls.release_waiters_locked()
            reader.advance.stop_locked()
            report = reader.pipeline.event_locked(
                "reading-control", reader.active_generation, action="stop-capture"
            )
        reader.speech.dispatch()
        report()
        return True

    def wait_until_idle(self, deadline: float | None) -> None:
        condition = self._reader.pause_condition
        with condition:
            run = self.stop_event
            # A committed run can be between submissions. A waiter must see
            # every submitted job, including after a partial startup failure.
            if self._starting is run:
                if not condition.wait_for(
                    lambda: self._starting is not run, timeout=_remaining(deadline)
                ):
                    raise TimeoutError(
                        "Live reader did not finish starting before timeout"
                    )
                if self.stop_event is not run:
                    return  # A newer run has already drained this pair.
            pair = self.capture_future, self.ocr_future

        fatal = None
        for future in pair:
            if future is None or future.cancelled():
                continue
            try:
                # The worker already reported ordinary failures. exception()
                # returns worker timeouts and raises only for a wait deadline.
                error = future.exception(timeout=_remaining(deadline))
            except CancelledError:
                continue
            if fatal is None and error is not None and not isinstance(error, Exception):
                fatal = error
        if fatal is not None:
            raise fatal


def _remaining(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError("Live reader did not quiesce before timeout")
    return min(remaining, TIMEOUT_MAX)
