"""Real worker shared by shutdown tests and their isolated cleanup probe."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest import TestCase


def start_blocked_worker(
    case: TestCase, release: Event, on_release: Callable[[], object] | None = None
) -> ThreadPoolExecutor:
    started = Event()

    def run() -> None:
        started.set()
        release.wait()
        if on_release is not None:
            on_release()

    worker = ThreadPoolExecutor(max_workers=1)
    # Cleanups run in reverse order, even when the startup assertion fails.
    case.addCleanup(worker.shutdown, wait=True)
    case.addCleanup(release.set)
    worker.submit(run)
    case.assertTrue(started.wait(1))
    return worker
