"""Claim a single input, call the game outside the reader lock and settle refusals."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING

from vntts.reading.advance.request import AdvanceRequest, AutoAdvanceAttempt
from vntts.reading.observation import observation_for

if TYPE_CHECKING:
    from collections.abc import Callable

    from vntts.reading.live import LiveDialogReader
    from vntts.reading.live_ocr.contracts import RecognizedDialog


class AdvanceSender:
    def __init__(self, reader: LiveDialogReader) -> None:
        self._reader = reader
        self.current: AdvanceRequest | None = None
        self.click_rechecked = False

    def send(self, request: AdvanceRequest, dialog: RecognizedDialog | None) -> None:
        reader = self._reader
        advance = reader.advance
        retry = request.retry
        with reader.state_lock:
            if self.current is not None or not request.can_send_locked():
                return
            session = reader.reading_session
            release = (
                session.claim_advance(
                    session.tracker,
                    fresh=advance.readiness.fresh_layout_locked(),
                    retry=retry is not None,
                )
                if session is not None
                else lambda: None
            )
            if release is None:
                return
            callback = retry.callback if retry else advance.callback
            assert callback is not None
            self.current = request
        try:
            try:
                response = request.invoke(callback)
            except Exception as error:
                # The OS may have sent the key. Even a pause cycle cannot
                # turn an unknown result into permission for another press.
                with ExitStack() as reports, reader.state_lock:
                    if (
                        retry is None
                        and self.current is request
                        and request.owns_dialogue_locked()
                    ):
                        self._block_locked(
                            reports, request.generation, "callback-blocked"
                        )
                reader.report_error(error)
                return

            # Untyped callbacks (including replay) can return None on success.
            if response is False:
                self._declined(request, None, release)
            elif isinstance(response, AutoAdvanceAttempt) and not response.dispatched:
                self._declined(request, response, release)
            else:
                receipt = (
                    response
                    if isinstance(response, AutoAdvanceAttempt)
                    else AutoAdvanceAttempt(True, "dispatched", retry=callback)
                )
                advance.sent(request, receipt, dialog)
        finally:
            with reader.state_lock:
                # A refusal arriving after Pause/Resume releases the last
                # barrier to scheduling a fresh request.
                resume = self.current is request and not request.current_locked()
                if self.current is request:
                    self.current = None
            if resume:
                advance.resume()

    def _declined(
        self,
        request: AdvanceRequest,
        receipt: AutoAdvanceAttempt | None,
        release: Callable[[], None],
    ) -> None:
        reader = self._reader
        advance = reader.advance
        generation = request.generation
        reason = receipt.reason if receipt is not None else None
        if receipt is None and request.retry is None and not request.sender_replaced:
            # Only a bare refusal needs a focus probe. It may belong to a
            # dialogue which was already cancelled inside the callback.
            with reader.state_lock:
                if not request.current_locked():
                    release()
                    return
            if not reader.capture.is_focused():
                reason = "focus-wait"
        with ExitStack() as reports, reader.state_lock:
            if not request.current_locked():
                release()
                return
            self.current = None
            if request.retry is not None:
                # The original press still awaits confirmation and owns its lease.
                reader.pipeline.advance.withheld_locked(
                    reports, generation, reason or "callback-blocked"
                )
                return

            # A native guard can decline before mouse-down. Re-enter capture
            # and OCR once, never replay the old coordinates.
            recheck = (
                receipt is not None
                and receipt.retryable_before_dispatch
                and advance.require_visible
                and advance.input_origin == "automatic"
                and not self.click_rechecked
                and observation_for(reader.frames.latest.frame).uses_click
            )
            if request.sender_replaced or recheck:
                release()
                advance.cancel_locked()
                reports.callback(advance.maybe_schedule)
                if recheck and receipt is not None:
                    self.click_rechecked = True
                    reader.pipeline.advance.withheld_locked(
                        reports, generation, receipt.reason
                    )
            elif reason == "reading-control-barrier":
                release()
                reader.pipeline.advance.withheld_locked(reports, generation, reason)
            elif reason == "focus-wait":
                release()
                advance.wait_locked(
                    reports,
                    generation,
                    reason,
                    "game-focus-lost-before-dispatch",
                    focused=False,
                )
            elif reason == "visual-wait":
                release()
                advance.wait_locked(
                    reports, generation, reason, "canonical-full-text-not-confirmed"
                )
            else:
                self._block_locked(reports, generation, reason or "callback-blocked")

    def _block_locked(self, reports: ExitStack, generation: int, reason: str) -> None:
        advance = self._reader.advance
        advance.failed_generation = generation
        advance.cancel_locked()
        reports.callback(advance.state_report_locked("blocked", generation, 0))
        self._reader.pipeline.advance.withheld_locked(reports, generation, reason)
