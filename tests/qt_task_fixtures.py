"""Qt worker ownership and test-controlled execution."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from threading import Event, get_ident

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QRunnable, Qt, QThreadPool


def flush_deferred_deletes() -> None:
    """Finish deleteLater cleanups in tests without a running Qt event loop."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def destruction_threads(obj: QObject) -> list[int]:
    """Record where Qt actually destroys the native object, before queued delivery."""
    threads: list[int] = []
    obj.destroyed.connect(
        lambda: threads.append(get_ident()), Qt.ConnectionType.DirectConnection
    )
    return threads


@contextmanager
def release_and_wait_for_pool(
    pool: QThreadPool,
    release: Event,
    *,
    finish: Callable[[], None] | None = None,
) -> Iterator[None]:
    try:
        yield
    finally:
        release.set()
        try:
            if finish is not None:
                finish()
        finally:
            assert pool.waitForDone(3000), "Qt workers did not finish"


class ManualThreadPool:
    def __init__(self) -> None:
        self.tasks: list[QRunnable] = []

    def start(self, task: QRunnable) -> None:
        self.tasks.append(task)

    def run_next(self) -> None:
        self.tasks.pop(0).run()
