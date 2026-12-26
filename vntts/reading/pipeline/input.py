"""Bind input diagnostics to a single dispatch and deliver after unlocking."""

from __future__ import annotations

from contextlib import ExitStack
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from vntts.numeric_values import optional_finite_number
from vntts.reading.live import LiveDialogReader
from vntts.reading.pipeline.recorder import deliver_event

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.documents import ReadingDocument


class InputReport:
    def __init__(
        self,
        app: AppController,
        reader: LiveDialogReader | None,
        reports: ExitStack,
        *,
        document: ReadingDocument | None,
    ) -> None:
        self.dispatch_id = uuid4().hex
        self._app = app
        self._reader = reader
        self._reports = reports
        self._generation = reader.active_generation if reader is not None else 0
        self._context: dict[str, object] = {
            "dispatch_id": self.dispatch_id,
            "input_origin": reader.advance.input_origin
            if isinstance(reader, LiveDialogReader)
            else "automatic",
        }
        cursor = app.navigation.cursor
        if document is not None:
            self._context["line_id"] = document.id
        elif cursor is not None:
            self._context.update(
                event_id=cursor.current_event_id, occurrence_id=cursor.occurrence_id
            )
            event = cursor.current_event
            if event is not None:
                self._context["line_id"] = event.line_id
        elif isinstance(reader, LiveDialogReader):
            dispatched = reader.playback.last_dispatched
            if dispatched is not None and dispatched.generation == self._generation:
                self._context["line_id"] = dispatched.line_id

    def _focus(self, prefix: str) -> dict[str, object]:
        try:
            probe = getattr(self._app.capture_target, "input_focus_snapshot", None)
            if not callable(probe):
                return {}
            return {f"{prefix}_{key}": value for key, value in probe().items()}
        except Exception as error:
            return {f"{prefix}_focus_error_type": type(error).__name__}

    def before(self) -> dict[str, object]:
        return self._focus("before")

    def __call__(self, details: dict[str, object]) -> None:
        details = {**self._context, **details, **self._focus("after")}
        occurred_at = optional_finite_number(details.get("completed_monotonic"))
        if occurred_at is None:
            occurred_at = monotonic()
        if isinstance(self._reader, LiveDialogReader):
            self._reports.callback(
                self._reader.pipeline.event_locked(
                    "key-input", self._generation, occurred_at, **details
                )
            )
        else:
            self._reports.callback(
                deliver_event,
                self._app.pipeline_event_handler,
                self._app.error_handler,
                "key-input",
                self._generation,
                occurred_at,
                **details,
            )
