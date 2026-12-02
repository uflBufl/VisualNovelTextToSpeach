"""Latest-result-wins Qt workers for blocking UI tasks."""

import logging
from collections.abc import Callable
from functools import partial
from time import perf_counter

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from shiboken6 import isValid

from vntts.support import background_failure_details, record_background_operation


class _TaskSignals(QObject):
    finished = Signal(int, object, object)
    progress = Signal(int, str)


class _Task(QRunnable):
    def __init__(
        self,
        serial: int,
        function: Callable[[], object],
        signals: _TaskSignals,
    ) -> None:
        super().__init__()
        self.serial = serial
        self.function = function
        self.signals = signals

    def run(self) -> None:
        started = perf_counter()
        result: object = None
        failure: Exception | None = None
        details = {"outcome": "complete"}
        try:
            result = self.function()
        except Exception as error:
            failure = error
            details = background_failure_details(error)
            logging.getLogger(__name__).log(
                logging.INFO if details["outcome"] == "cancelled" else logging.ERROR,
                "Background task %s ended with an exception",
                _operation_name(self.function),
                exc_info=True,
            )
        record_background_operation(
            _operation_name(self.function),
            (perf_counter() - started) * 1000,
            details.pop("outcome"),
            **details,
        )
        # QApplication destruction retires native signals even while a queued
        # callable still owns their Python wrapper. Its result has no receiver.
        if not isValid(self.signals):
            return
        try:
            self.signals.finished.emit(self.serial, result, failure)
        except RuntimeError:
            if isValid(self.signals):
                raise


def _operation_name(function: Callable[..., object]) -> str:
    while isinstance(function, partial):
        function = function.func
    owner = getattr(function, "__self__", None)
    name = getattr(function, "__name__", type(function).__name__)
    return f"{type(owner).__name__}.{name}" if owner is not None else name


class LatestTaskRunner(QObject):
    """Run blocking calls while accepting only the latest launch identity."""

    finished = Signal(object, object)
    activeChanged = Signal(bool)
    progressChanged = Signal(str)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool or QThreadPool.globalInstance()
        self._serial = 0
        self._active = False
        # A queued task retains these signals until it exits, even if its UI
        # owner is deleted after cancellation. Qt disconnects the dead receiver.
        self._signals = _TaskSignals()
        self._signals.finished.connect(self._task_finished)
        self._signals.progress.connect(self._task_progress)

    def start_with_progress(
        self, function: Callable[..., object], *args: object, **kwargs: object
    ) -> int:
        report = partial(self._signals.progress.emit, self._serial + 1)
        return self.start(function, *args, progress=report, **kwargs)

    def _task_progress(self, serial: int, message: str) -> None:
        if self._active and serial == self._serial:
            self.progressChanged.emit(message)

    @property
    def active(self) -> bool:
        return self._active

    def start(
        self,
        function: Callable[..., object],
        *arguments: object,
        **keyword_arguments: object,
    ) -> int:
        task_function = partial(function, *arguments, **keyword_arguments)
        self._serial += 1
        serial = self._serial
        self._set_active(True)
        try:
            self.thread_pool.start(_Task(serial, task_function, self._signals))
        except Exception as error:
            logging.getLogger(__name__).exception(
                "Unable to start background task %s", _operation_name(task_function)
            )
            self._task_finished(serial, None, error)
        return serial

    def cancel(self) -> bool:
        if not self._active:
            return False
        self._serial += 1
        self._set_active(False)
        return True

    def _task_finished(
        self, serial: int, result: object, error: Exception | None
    ) -> None:
        if serial != self._serial or not self._active:
            return
        self._set_active(False)
        if serial != self._serial:
            return
        self.finished.emit(result, error)

    def _set_active(self, active: bool) -> None:
        active = bool(active)
        if self._active == active:
            return
        self._active = active
        if not active:
            self.progressChanged.emit("")
        self.activeChanged.emit(active)
