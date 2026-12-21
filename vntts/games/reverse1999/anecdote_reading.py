"""Interpret the visible anecdote using the completed entry and its script."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from time import monotonic
from typing import TYPE_CHECKING

from vntts.anecdote_speech import ANECDOTE_LINE_PREFIX
from vntts.dialog import is_symbol_only_text, symbol_text_key
from vntts.dialog_capture import CapturedDialogFrame, dialog_completion_cue_visible
from vntts.games.reverse1999.anecdote_actions import (
    AnecdoteScript,
    load_anecdote_script,
)
from vntts.ocr.timeout import check_cancelled
from vntts.reading.live import LiveDialogReader

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.ocr.screen_text import ScreenTextDetection
    from vntts.reading.documents import ReadingDocument
    from vntts.reading.tracking import SpeechChunk


class AnecdoteReading:
    def __init__(self, app: AppController) -> None:
        self._app = app
        self.script: AnecdoteScript | None = None

    def observe(
        self, frame: CapturedDialogFrame, *, cancelled: Callable[[], bool]
    ) -> None:
        if frame.anecdote_active and self.script is None:
            script = load_anecdote_script()
            check_cancelled(cancelled)
            self.script = script

    def pending_documents(self) -> tuple[ReadingDocument, ...]:
        reader, script = self._app.live_reader, self.script
        if (
            not isinstance(reader, LiveDialogReader)
            or not script
            or not script.documents_after
        ):
            return ()
        with reader.state_lock:
            session = reader.reading_session
            if session is None:
                return ()
            completed = session.completed_anecdote(reader.active_generation)
            if completed is None:
                return ()
            line_id = session.tracker.canonical_line_id
        if line_id:
            return script.documents_after.get(line_id, ())
        # A heading shared by several chapters can still lead to an unambiguous
        # document. Only the title and body on screen can confirm which one.
        with self._app.navigation.lock:
            matching = self._app.dialogue_matcher.matching_snapshot()
        return tuple(
            dict.fromkeys(
                doc
                for row in matching.equivalent_speech_candidates(
                    completed.character, completed.text
                )
                if row.line_id is not None
                for doc in script.documents_after.get(row.line_id, ())
            )
        )

    def hold_action(
        self, frame: CapturedDialogFrame, *, cancelled: Callable[[], bool]
    ) -> CapturedDialogFrame:
        # A modal choice or illustration can cover the entire sheet. While
        # waiting for it, never route its controls as lower dialogue.
        reader = self._app.live_reader
        if not isinstance(reader, LiveDialogReader):
            return frame
        if frame.layout.anecdote:
            return frame
        with reader.state_lock:
            session = reader.reading_session
            if session is None or not session.reading_anecdote:
                return frame
            previous = session.tracker.canonical_line_id
            known_action = self.script is not None and previous in self.script.hints
            generation = reader.active_generation
            completed = session.completed_anecdote(generation)
            possible_modal = (
                not previous and frame.layout_id != "anecdote" and completed is not None
            )
            if not known_action and not possible_modal:
                # The next entry stays pending while the game types it. Only
                # suggest an unknown action after the full transition timeout.
                sent = reader.pipeline_metrics.last_auto_advance_dispatched_at
                if (
                    frame.layout_id != "anecdote"
                    or reader.pending_auto_advance_generation != generation
                    or sent is None
                    or monotonic() - sent < reader.auto_advance_terminal_timeout_seconds
                ):
                    return frame
            waiting = (
                completed is not None
                and not reader.paused
                and not reader.current_chunk
                and not reader.speech_futures
                and not reader.deferred_chunks
                and (
                    reader.reading_notice is None
                    or reader.reading_notice[:3]
                    != (reader.run_id, reader.queue_epoch, generation)
                )
            )
        # A repeated heading can lack a canonical ID. A possible action
        # can suppress modal OCR but cannot authorize a click or pick a line.
        if possible_modal and not known_action and not self._possible_action(completed):
            return frame
        if self._ordinary_story_resumed(frame):
            return frame
        if waiting:
            self.notice(reader, generation, "interaction", cancelled=cancelled)
        if frame.layout_id == "anecdote":
            return frame
        return frame.as_pending("anecdote")

    def _ordinary_story_resumed(self, frame: CapturedDialogFrame) -> bool:
        # A player can leave a choice without completing it. A blank frame,
        # elapsed time or readable button text alone cannot establish that.
        if frame.uses_dialogue_region and dialog_completion_cue_visible(frame):
            return True
        result = frame.recognized_result
        if (
            frame.layout_kind not in ("dialogue", "caption")
            or result is None
            or not result.is_readable(self._app.settings.ocr_minimum_confidence)
        ):
            return False
        with self._app.navigation.lock:
            matcher = self._app.dialogue_matcher.matching_snapshot()
        line, _ = matcher.resolve_indexed_complete(
            result.character, result.text, update_context=False
        )
        return bool(
            line and line.line_id and not line.line_id.startswith(ANECDOTE_LINE_PREFIX)
        )

    def _shared_heading_pause(
        self, script: AnecdoteScript, completed: SpeechChunk
    ) -> tuple[str, str] | None:
        # A shared heading alone doesn't identify a chapter. Once the dots
        # are visible, rule out only alternatives known to start with a word.
        with self._app.navigation.lock:
            matching = self._app.dialogue_matcher.matching_snapshot()
        candidates = matching.equivalent_speech_candidates(
            completed.character, completed.text
        )
        remaining = [
            row.line_id
            for row in candidates
            if row.line_id not in script.word_after_heading
        ]
        if len(candidates) > 1 and len(remaining) == 1:
            return script.ellipsis_after.get(remaining[0] or "")
        return None

    def silent_reply(self, detection: ScreenTextDetection) -> str | None:
        # The speech index omits punctuation-only replies. A prefix like
        # "..." is not proof of completion without the preceding plot entry.
        reader = self._app.live_reader
        script = self.script
        if (
            script is None
            or not isinstance(reader, LiveDialogReader)
            or self._app.settings.live_sequence_mode != "off"
        ):
            return None
        if detection.anecdote == "confirmation" and len(detection.lines) == 1:
            events = script.confirmation_after
            key = " ".join(detection.lines[0].text.split())
        elif detection.anecdote == "ellipsis" and detection.lines:
            events = script.ellipsis_after
            key = symbol_text_key(detection.lines[0].text)
        elif detection.anecdote == "dialogue" and len(detection.lines) == 2:
            text = detection.lines[-1].text
            if not is_symbol_only_text(text):
                return None
            events = script.silent_after
            key = symbol_text_key(text)
        else:
            return None
        with reader.state_lock:
            session = reader.reading_session
            if session is None:
                return None
            generation = reader.active_generation
            completed = session.completed_anecdote(generation, include_silent=True)
        if completed is None:
            return None
        expected = events.get(completed.line_id or "")
        if completed.line_id is None and detection.anecdote == "ellipsis":
            expected = self._shared_heading_pause(script, completed)
        if expected is None or expected[1] != key:
            return None
        predecessor = None
        if detection.anecdote == "ellipsis":
            for line in detection.lines[1:]:
                predecessor = expected[0]
                expected = events.get(predecessor)
                if expected is None or expected[1] != symbol_text_key(line.text):
                    return None
        with reader.state_lock:
            if (
                reader.reading_session is not session
                or reader.active_generation != generation
                or session.completed_anecdote(generation, include_silent=True)
                is not completed
            ):
                return None
            # A second pause needs both rows on screen and the first pause
            # already tracked. A repeated or partially cropped frame cannot
            # start the chain over or skip an unobserved event.
            current = session.tracker.silent_event_id
            if current == expected[0]:
                return current
            if current != predecessor:
                return None
            if (
                predecessor is not None
                or completed.line_id == session.tracker.canonical_line_id
            ):
                return expected[0]
        return None

    def _possible_action(self, completed: SpeechChunk | None) -> str | None:
        if completed is None or self.script is None:
            return None
        hints = self.script.hints
        with self._app.navigation.lock:
            matcher = self._app.dialogue_matcher.matching_snapshot()
        candidates = matcher.equivalent_speech_candidates(
            completed.character, completed.text
        )
        actions = {hints[row.line_id] for row in candidates if row.line_id in hints}
        return f"Possible action. {actions.pop()}" if len(actions) == 1 else None

    def notice(
        self,
        reader: LiveDialogReader,
        generation: int,
        state: str,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> bool:
        if not self._app.settings.detect_anecdotes:
            return False
        with reader.state_lock:
            session = reader.reading_session
            if (
                session is None
                or not session.reading_anecdote
                or generation != reader.active_generation
            ):
                return False
            line_id = session.tracker.canonical_line_id
            completed = session.completed_anecdote(generation)
        hints = self.script.hints if self.script else {}
        hint = hints.get(line_id or "")
        if (
            state in ("interaction", "failed", "successor-unavailable")
            and not line_id
            and hints
            and completed is not None
        ):
            # Identical headings can precede both text and an illustration.
            # Only suggest a gesture after a stall. Never bind a branch to it.
            hint = self._possible_action(completed)
        if state in ("dispatched", "dialogue-hidden", "waiting") and not hint:
            self._app.status_handler("Waiting for the next anecdote entry.")
            return True
        if state == "blocked":
            message = "Could not click the current entry safely. Continue manually in the game."
        elif state in (
            "dispatched",
            "dialogue-hidden",
            "waiting",
            "failed",
            "successor-unavailable",
            "interaction",
        ):
            message = (
                hint
                or "Check for a choice or highlighted object, or continue manually in the game."
            )
        else:
            return False
        notice = message + " Reading resumes with the next entry."
        reader.set_reading_notice(
            generation,
            notice,
            cancelled=cancelled,
            announce=(
                partial(self._app._speak_with_live_backend, "Narrator", message)
                if self._app.settings.speak_anecdote_hints
                else None
            ),
        )
        return True
