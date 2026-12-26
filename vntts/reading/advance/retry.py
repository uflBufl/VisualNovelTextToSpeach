"""Eligibility and capture evidence for repeating one automatic input."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.reading.observation import observation_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.reading.advance.request import AdvanceRequest, AutoAdvanceAttempt
    from vntts.reading.frames import Frame, FrameSnapshot
    from vntts.reading.live_ocr.contracts import RecognizedDialog


@dataclass
class AdvanceRetry:
    """One opportunity to repeat an input for the original visible line."""

    callback: Callable[[], object]
    dialog: RecognizedDialog
    owner: str | None
    capture_context: tuple[object, ...]
    after: float | None = None
    first_frame: Frame | None = None
    first_source: float | None = None

    @classmethod
    def for_input(
        cls,
        request: AdvanceRequest,
        receipt: AutoAdvanceAttempt,
        dialog: RecognizedDialog | None,
        *,
        automatic: bool,
    ) -> AdvanceRetry | None:
        """Only the first automatic key can be repeated, never a mouse click."""
        frame = request.frames.latest.frame
        if (
            request.retry is not None
            or request.sender_replaced
            or not automatic
            or dialog is None
            or receipt.retry is None
            or observation_for(frame).uses_click
        ):
            return None
        return cls(receipt.retry, dialog, request.owner, cls.context(frame))

    def matches(self, snapshot: FrameSnapshot, dialog: RecognizedDialog | None) -> bool:
        return (
            snapshot.visible
            and self.context(snapshot.frame) == self.capture_context
            and dialog == self.dialog
        )

    @staticmethod
    def context(frame: Frame) -> tuple[object, ...]:
        provenance = getattr(frame, "provenance", None)
        return tuple(
            getattr(provenance, name, None)
            for name in (
                "run_id",
                "session_id",
                "window_id",
                "owner_pid",
                "layout_epoch",
            )
        )

    def observe(self, frame: Frame, captured_at: float | None) -> bool:
        # A capture request can return a cached frame, even with a new capture ID.
        if self.after is None or captured_at is None or captured_at <= self.after:
            return False
        provenance = getattr(frame, "provenance", None)
        source = getattr(provenance, "source_monotonic", None)
        if source is None:
            source = getattr(provenance, "acquired_monotonic", None)
        if source is None:
            source = captured_at
        uncertainty = getattr(provenance, "clock_uncertainty_ms", None) or 0
        if source - uncertainty / 1000 <= self.after:
            return False
        if self.first_source is None:
            self.first_frame = frame
            self.first_source = source
            return False
        previous = getattr(self.first_frame, "provenance", None)
        previous_sequence = getattr(previous, "frame_sequence", None)
        sequence = getattr(provenance, "frame_sequence", None)
        if source <= self.first_source or frame is self.first_frame:
            return False
        if previous_sequence is None or sequence is None:
            return sequence is previous_sequence
        return bool(sequence > previous_sequence)
