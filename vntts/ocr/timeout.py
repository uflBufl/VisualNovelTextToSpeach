"""Shared cancellation and time budget for a recognition request."""

import math
from collections.abc import Callable
from time import monotonic
from typing import Protocol


class CancellationSignal(Protocol):
    """Read-only cancellation shared by the scene detector and story matching."""

    def is_set(self) -> bool: ...


class OCRPreviewCancelled(RuntimeError):
    """A pending or active OCR request was cancelled."""


def check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise OCRPreviewCancelled("OCR request cancelled")


def ocr_budget(
    timeout: float | None, cancelled: Callable[[], bool] | None
) -> Callable[[], float | None]:
    if timeout is not None:
        try:
            finite = math.isfinite(timeout)
        except OverflowError:
            finite = False
        if not finite or timeout <= 0:
            raise ValueError("OCR timeout must be positive and finite")
    deadline = monotonic() + timeout if timeout is not None else None

    def remaining() -> float | None:
        if cancelled is not None and cancelled():
            raise OCRPreviewCancelled("OCR preview cancelled")
        if deadline is None:
            return None
        seconds = deadline - monotonic()
        if seconds <= 0:
            raise TimeoutError("OCR preview timed out")
        return seconds

    return remaining
