"""Send one layout action or the configured dialogue key, with a single receipt."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.capture.targets import WindowCaptureTarget
from vntts.dialog_capture import CapturedDialogFrame
from vntts.games.advance import advance_for_layout
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.auto_advance import DialogueAdvancer
from vntts.reading.live import LiveDialogReader
from vntts.reading.pipeline.input import InputReport

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import ExitStack

    from vntts.controller import AppController
    from vntts.reading.capture import CaptureTarget


@dataclass(frozen=True, slots=True)
class InputRequest:
    """Keep the original reader and capture through native input preparation."""

    reports: ExitStack
    reader: LiveDialogReader | None
    target: CaptureTarget | None
    refusal: Callable[[], str | None]
    document_frame: CapturedDialogFrame | None = None

    def key_refusal(self, focus: dict[str, object]) -> str | None:
        """A title lookup can find a new window without updating the capture target."""
        if reason := self.refusal():
            return reason
        if focus.get("focused") is False:
            return "focus-wait"
        if not isinstance(self.target, WindowCaptureTarget):
            return None
        window = self.target.last_window
        if window is None or focus.get("focused") is not True:
            return "focus-wait"
        owner = window.handle, window.process_id
        if owner != (
            focus.get("selected_window_id"),
            focus.get("selected_pid"),
        ):
            return "reading-control-barrier"
        if isinstance(self.reader, LiveDialogReader):
            frames = self.reader.frames
            for frame in (frames.routed.frame, frames.latest.frame):
                if (
                    isinstance(frame, CapturedDialogFrame)
                    and frame.provenance is not None
                ):
                    source = frame.provenance
                    if owner != (source.window_id, source.owner_pid):
                        return "reading-control-barrier"
        return None


def send_input(app: AppController, request: InputRequest) -> AutoAdvanceAttempt:
    reader = request.reader
    report = InputReport(app, request)
    attempt = advance_for_layout(
        reader.frames.latest.frame if isinstance(reader, LiveDialogReader) else None,
        request.target,
        confirmed_document=request.document_frame,
        detect_anecdotes=app.settings.detect_anecdotes,
        dispatch_id=report.dispatch_id,
        report=report,
        refusal=request.refusal,
    )
    if attempt is not None:
        return attempt

    reason = "dispatch-disabled"

    def authorize_press(focus: dict[str, object]) -> bool:
        nonlocal reason
        if refusal := request.key_refusal(focus):
            reason = refusal
            return False
        return True

    advanced = DialogueAdvancer(
        app.settings.auto_advance_key,
        diagnostic_handler=report,
        focus_probe=report.focus_snapshot,
        authorize_press=authorize_press,
    ).advance()
    return AutoAdvanceAttempt(
        bool(advanced), "dispatched" if advanced else reason, report.dispatch_id
    )
