"""Translate live reader events into status updates and line-specific notices."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from vntts.ocr.result import format_ocr_confidence
from vntts.reading.auto_advance_policy import auto_advance_key_labels
from vntts.reading.frames import FrameContext
from vntts.reading.live import LiveDialogReader
from vntts.reading.status import (
    FOCUS_LOST,
    FOCUS_LOST_WITH_ADVANCE,
    FOCUS_RESTORED,
    FOCUS_RESTORED_PAUSED,
)

if TYPE_CHECKING:
    from vntts.controller import AppController


class _Message(NamedTuple):
    status: str
    notice: str | None = None


_MESSAGES = {
    "dispatched": _Message("Auto advance key sent; waiting for dialogue change"),
    "dialogue-hidden": _Message("Waiting for dialogue to return"),
    "confirmed": _Message("Auto advance confirmed by new dialogue"),
    "focus-wait": _Message("Auto advance is waiting; focus the selected game window"),
    "typing": _Message("The game advanced; waiting for the next line to finish typing"),
    "recognition-wait": _Message(
        "The game image changed; waiting to identify the next dialogue"
    ),
    "visual-wait": _Message(
        "Auto advance is waiting for the current line to finish rendering"
    ),
    "waiting": _Message("Auto advance is continuing to wait for the next line."),
    "successor-unavailable": _Message(
        "The game image changed but the next dialogue is unavailable; read the "
        "current line or continue manually",
        "The next line was not identified. Read once or advance manually in the game.",
    ),
    "blocked": _Message(
        "Auto advance was blocked because the current cursor event no longer owns "
        "one safe automatic transition. Resynchronize manually.",
        "Story position needs attention. Open Reading to resynchronize.",
    ),
    "preparation-failed": _Message(
        "Audio preparation failed after retry; this dialogue was not played. "
        "Check Support and logs, or restart reading to retry.",
        "This line could not be prepared. Open Reading to check readiness or restart reading.",
    ),
}

# Keep routine reports in the support log without replacing actionable guidance.
ROUTINE_ADVANCE_STATUSES = frozenset(
    _MESSAGES[state].status for state in ("dispatched", "dialogue-hidden", "confirmed")
)

_MANUAL = {
    "dispatched": _Message(
        "Auto advance key sent; a choice/manual boundary is next. Make the "
        "in-game decision; reading resumes with the next dialogue."
    ),
    "waiting": _Message(
        "A choice/manual boundary is waiting for your in-game decision; no "
        "second key will be sent."
    ),
    "failed": _Message(
        "The expected choice/manual transition was not confirmed; no second "
        "key was sent. Make the decision; reading is still watching for the "
        "next dialogue.",
        "Make the in-game choice. Reading resumes with the next dialogue.",
    ),
}


class ReadingFeedback:
    def __init__(self, app: AppController) -> None:
        self._app = app

    def _current(self, reader: LiveDialogReader | None, session_id: str | None) -> bool:
        app = self._app
        return app.live_reader is reader and (
            session_id is None
            or (reader is not None and session_id == app.live_reader_session_id)
        )

    def ocr_uncertain_locked(
        self, reader: LiveDialogReader | None, confidence: float, minimum: float
    ) -> Callable[[], None]:
        """Bind the warning to the capture, even before a new speech queue starts."""
        app = self._app
        session_id = app.live_reader_session_id
        serial = app.observation_serial
        if isinstance(reader, LiveDialogReader):
            frames = FrameContext.capture_locked(reader)
            generation = reader.active_generation
            queue_epoch = reader.speech.epoch
            stopped = reader.stop_event.is_set()

        def publish() -> None:
            # A diagnostic listener can have moved on to another line or session.
            if isinstance(reader, LiveDialogReader):
                with reader.state_lock:
                    if (
                        reader.active_generation != generation
                        or reader.speech.epoch != queue_epoch
                        or reader.stop_event.is_set() != stopped
                        or not frames.is_current_locked(reader)
                    ):
                        return
            if (
                app.shutdown_requested.is_set()
                or not self._current(reader, session_id)
                or serial != app.observation_serial
            ):
                return
            score = format_ocr_confidence(confidence, minimum)
            areas = (
                "the reading areas"
                if app.settings.discover_text_layouts
                else "the dialogue box"
            )
            app.status_handler(
                f"OCR uncertain: {score} (requires {minimum:g}%). "
                f"Waiting for readable text. Check {areas} if the text moved."
            )

        return publish

    def _message(self, state: str, attempt: int) -> _Message | None:
        if state not in _MANUAL:
            return _MESSAGES.get(state)
        navigation = self._app.navigation
        with navigation.lock:
            cursor = navigation.cursor
            if (
                cursor is not None
                and cursor.deterministic_manual_successor() is not None
            ):
                return _MANUAL[state]
        if state == "failed":
            key = auto_advance_key_labels[self._app.settings.auto_advance_key]
            return _Message(
                "No change confirmed after two attempts. Advance manually "
                "only if the same line is still visible."
                if attempt == 2
                else "The next line was not confirmed. Advance manually only if "
                "the same line is still visible.",
                f"Same line still visible? Advance manually with {key} in the game.",
            )
        return _MESSAGES[state]

    def advance_changed(
        self,
        state: str,
        generation: int,
        attempt: int,
        *,
        session_id: str | None = None,
    ) -> None:
        app = self._app
        reader = app.live_reader
        if not self._current(reader, session_id):
            return
        preparation_failed = state == "preparation-failed"
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                scope = reader.notices.scope_locked(allow_stopped=preparation_failed)
            if scope is None or app.scene.anecdotes.notice(reader, generation, state):
                return
        elif preparation_failed:
            return

        # Looking up a manual successor can wait for navigation. The same
        # reader can move on or clear its queue while the lock is unavailable.
        message = self._message(state, attempt)
        if message is None or not self._current(reader, session_id):
            return
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                if scope != reader.notices.scope_locked(
                    allow_stopped=preparation_failed
                ):
                    return
                if preparation_failed and (
                    generation != reader.active_generation
                    or generation != reader.advance.blocked_generation
                ):
                    return
                if message.notice is not None:
                    reader.notices.set_message(generation, message.notice)
        if self._current(reader, session_id):
            app.status_handler(message.status)

    def capture_changed(
        self, focused: bool, interval_seconds: float, *, session_id: str | None = None
    ) -> None:
        app = self._app
        reader = app.live_reader
        if not self._current(reader, session_id):
            return
        # Revoke the old permission before notifying a diagnostic handler that
        # may synchronously install another reader and authorize a new line.
        if not focused and app.diagnostics.focused:
            with app.navigation.lock:
                if not self._current(reader, session_id):
                    return
                app.navigation.revoke_dispatch()
        was_focused = app.diagnostics.update_capture(focused, interval_seconds)
        if was_focused == focused or not self._current(reader, session_id):
            return
        blocked_reason = None
        if isinstance(reader, LiveDialogReader):
            with reader.state_lock:
                if reader.advance.blocked_generation == reader.active_generation:
                    blocked_reason = reader.advance.block_reason
        if focused:
            status = blocked_reason or (
                FOCUS_RESTORED_PAUSED
                if reader is not None and reader.playback_pause.is_paused()
                else FOCUS_RESTORED
            )
        else:
            status = (
                FOCUS_LOST_WITH_ADVANCE
                if app.settings.auto_advance_enabled
                else FOCUS_LOST
            )
            if blocked_reason:
                status += f". {blocked_reason}"
        if self._current(reader, session_id) and app.diagnostics.focused == focused:
            app.status_handler(status)
