"""Track the visible result of a sent input without sending another one."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING

from vntts.dialog import ocr_texts_equivalent

if TYPE_CHECKING:
    from vntts.reading.live_ocr.contracts import Observation


@dataclass(frozen=True, slots=True)
class Confirmation:
    state: str | None
    next_delay: float | None
    allow_retry: bool = False


@dataclass(slots=True)
class PendingAdvance:
    """One sent input, including its original dialogue and any visible progress."""

    generation: int
    attempt: int = 1
    requires_cursor_confirmation: bool = False
    origin: Observation | None = None
    text: str = ""
    progress_at: float | None = None
    typing: bool = False
    hidden: bool = False
    dispatched_at: float = field(default_factory=monotonic)

    def observe_text(self, character: str | None, text: str, now: float) -> None:
        if not text:
            return
        # Compare with the line that received input. Later observations can be
        # tentative OCR results the tracker subsequently discards.
        if self.origin is not None and (
            ocr_texts_equivalent(character or "", self.origin[0] or "")
            and ocr_texts_equivalent(text, self.origin[1], punctuation_fallback=True)
        ):
            self.text = ""
            self.progress_at = None
            self.typing = False
            self.hidden = False
            return
        self.typing = bool(
            self.text and text.startswith(self.text) and len(text) > len(self.text)
        )
        if text != self.text:
            self.progress_at = now
        self.text = text

    def check(
        self,
        *,
        now: float,
        terminal: bool,
        hidden: bool,
        returning_frame: bool,
        interval: float,
        timeout: float,
    ) -> Confirmation:
        """Wait for a returning frame or progressing text before reporting a miss."""
        returning = self.hidden and returning_frame
        report_hidden = hidden and not self.hidden
        self.hidden = hidden
        remaining = timeout - interval
        if hidden or returning:
            # A puzzle can hide the dialogue. On return give OCR one interval.
            return Confirmation(
                "dialogue-hidden" if report_hidden else None,
                interval if terminal or returning else remaining,
            )
        if self.text and (self.progress_at is None or now - self.progress_at < timeout):
            return Confirmation(
                "typing" if self.typing else "recognition-wait", interval
            )
        if not terminal:
            return Confirmation("waiting", remaining, allow_retry=not self.text)
        return Confirmation("successor-unavailable" if self.text else "failed", None)
