"""Capture, recognition and navigation share the reader's existing state lock."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from typing import TYPE_CHECKING, TypeAlias

from vntts.reading.observation import PLAIN_DIALOGUE, ReadingLayout, ReadingObservation

if TYPE_CHECKING:
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.live_ocr.contracts import RecognizedDialog


Frame: TypeAlias = object
FrameFingerprint: TypeAlias = object


@dataclass(frozen=True, slots=True, eq=False)
class FrameSnapshot:
    """One publication. A capture source may return the same pixels or object again."""

    frame: Frame | None = field(default=None, repr=False)
    _: KW_ONLY
    fingerprint: FrameFingerprint | None = None
    captured_at: float | None = None
    visible: bool = False
    complete: bool = False
    version: int = 0

    def same_capture(self, other: FrameSnapshot) -> bool:
        return self.version == other.version and self.frame is other.frame

    def equivalent_to(
        self,
        anchor: Frame | None,
        compare: Callable[[Frame, Frame], bool],
        report_error: Callable[[Exception], object],
    ) -> bool:
        """Compare outside the lock. The caller must recheck the context afterwards."""
        if self.frame is None or anchor is None:
            return False
        try:
            return compare(anchor, self.frame)
        except Exception as error:
            report_error(error)
            return False


@dataclass(slots=True)
class ReaderFrames:
    """The latest capture, the OCR observation and the accepted route may differ."""

    latest: FrameSnapshot = field(default_factory=FrameSnapshot)
    observed: FrameSnapshot = field(default_factory=FrameSnapshot)
    routed: FrameSnapshot = field(default_factory=FrameSnapshot)
    fully_observed: RecognizedDialog | None = None
    processed_version: int = 0
    epoch: int = 0
    uncertain: bool = False
    screen_serial: int = 0
    _layout_context: tuple[ReadingLayout, bool] = PLAIN_DIALOGUE.routing_context

    @property
    def pending(self) -> bool:
        return self.processed_version < self.latest.version

    def publish_locked(
        self,
        frame: Frame,
        *,
        fingerprint: FrameFingerprint,
        captured_at: float | None,
        visible: bool,
        complete: bool,
    ) -> FrameSnapshot:
        self.latest = FrameSnapshot(
            frame,
            fingerprint=fingerprint,
            captured_at=captured_at,
            visible=visible,
            complete=complete,
            version=self.latest.version + 1,
        )
        return self.latest

    def change_layout_locked(self, screen: ReadingObservation) -> bool:
        context = screen.routing_context
        if context == self._layout_context:
            return False
        self._layout_context = context
        self.routed = FrameSnapshot()
        self.fully_observed = None
        self.invalidate_locked()
        return True

    def invalidate_locked(self) -> None:
        """Revoke outstanding permissions without discarding the dialogue anchor."""
        self.epoch += 1
        self.screen_serial += 1

    def mark_uncertain_locked(self) -> None:
        # Keep the new text visible as uncertain while withholding navigation.
        self.uncertain = True
        self.epoch += 1

    def accept_locked(self, snapshot: FrameSnapshot) -> None:
        self.routed = snapshot
        self.uncertain = False
        self.epoch += 1


@dataclass(frozen=True, slots=True)
class FrameContext:
    """Visual evidence held across an unlocked comparison or navigation callback."""

    run_id: str
    epoch: int
    latest: FrameSnapshot
    routed: FrameSnapshot

    @classmethod
    def capture_locked(cls, reader: LiveDialogReader) -> FrameContext:
        frames = reader.frames
        return cls(reader.run_id, frames.epoch, frames.latest, frames.routed)

    def is_current_locked(self, reader: LiveDialogReader) -> bool:
        frames = reader.frames
        return (
            self.run_id == reader.run_id
            and self.epoch == frames.epoch
            and self.latest.same_capture(frames.latest)
            and self.routed.same_capture(frames.routed)
        )

    def visible_locked(self, reader: LiveDialogReader) -> bool:
        return (
            self.is_current_locked(reader)
            and reader.frames.latest.visible
            and not reader.frames.uncertain
        )
