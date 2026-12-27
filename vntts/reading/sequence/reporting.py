"""Collect the current story position and describe it without changing playback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vntts.reading.live import LiveDialogReader
from vntts.reading.sequence.contracts import (
    SequenceBusy,
    sequence_read,
)
from vntts.reading.sequence.cursor import StoryCursorState
from vntts.reading.sequence.status import (
    LiveSequenceStatus,
    SequenceUnavailableReason,
    load_sequence_unavailable_reason,
    sequence_unavailable_notice,
)

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.audio_routes import AudioRouteTrace
    from vntts.reading.sequence.contracts import SequenceCursor
    from vntts.reading.sequence.navigation import ReadingNavigation


@dataclass(frozen=True, slots=True)
class _Guidance:
    text: str
    recovery_required: bool = False


_ANCHORING = {StoryCursorState.UNSYNCHRONIZED, StoryCursorState.ANCHORING}


def _guidance(
    cursor: SequenceCursor, *, indexed_event_id: str | None, candidate_count: int
) -> _Guidance:
    """Describe only actions available for this position, in order of priority."""
    if indexed_event_id is not None:
        return _Guidance(
            "The visible line is outside the expected story path. Read the indexed "
            "line using the configured audio priority, then continue manually in "
            "the game. You can also set the story position.",
            recovery_required=True,
        )
    state = cursor.state
    if state in _ANCHORING:
        return _Guidance(
            "Waiting for one exact OCR anchor. You can set the visible story "
            "position manually."
        )
    if state == StoryCursorState.PLAYING:
        return _Guidance(
            "Canonical audio is playing. Watching for the next visible dialogue."
        )
    if cursor.reason == "audio-output-changed":
        return _Guidance(
            "Audio output changed during this line. Continue manually in the game when ready."
        )
    if cursor.reason == "playback-failed":
        return _Guidance(
            "Playback failed. Replay or set the visible story position before continuing.",
            recovery_required=True,
        )
    if state == StoryCursorState.DESYNCHRONIZED:
        return _Guidance(
            "Story position lost. Choose the line shown in the game.",
            recovery_required=True,
        )
    if (
        state == StoryCursorState.MANUAL
        or cursor.deterministic_manual_successor() is not None
    ):
        if candidate_count:
            return _Guidance(
                "Make the in-game decision. Reading resumes automatically when the "
                "next dialogue appears."
            )
        return _Guidance(
            "Continue manually in the game. Set the story position when the next dialogue appears."
        )
    event = cursor.current_event
    if event is not None and not event.successors:
        return _Guidance("This is a terminal sequence event. No successor is expected.")
    if not cursor.can_confirm_visual_transition:
        return _Guidance("Waiting for canonical playback to complete.")
    if cursor.deterministic_visual_successor() is not None:
        return _Guidance("Watching for the next recognized dialogue.")
    return _Guidance(
        "Make your choice in the game, then select the line on screen.",
        recovery_required=True,
    )


def _ocr_activity(state: StoryCursorState, recognized_frames: int) -> str:
    if state in _ANCHORING:
        activity = "Full OCR anchoring"
    elif state in {StoryCursorState.DESYNCHRONIZED, StoryCursorState.MANUAL}:
        activity = "Recovery OCR available"
    else:
        activity = "OCR observing visible dialogue"
    unit = "frame" if recognized_frames == 1 else "frames"
    return f"{activity} ({recognized_frames} {unit} recognized)"


def _actual_route(trace: AudioRouteTrace | None) -> str:
    if trace is None:
        return "-"
    if trace.fallback_reason:
        return f"{trace.effective_source} ({trace.fallback_reason})"
    return trace.effective_source


class SequenceStatusReporter:
    """Own reading status publication, including UI polls that can skip a busy frame."""

    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app
        self._reason: SequenceUnavailableReason | None = None
        self._context: tuple[object, ...] | None = None

    def refresh_context_locked(self) -> None:
        """Keep progressive preparation notices across unrelated setting changes."""
        settings = self._app.settings
        context = (
            settings.active_profile_id,
            settings.game_pack,
            settings.story_index,
            settings.live_sequence_plan,
            settings.generated_audio_manifest,
            settings.read_screen_pages,
        )
        if context != self._context:
            self._reason = (
                load_sequence_unavailable_reason(settings.game_pack)
                if not settings.read_screen_pages and not settings.live_sequence_plan
                else None
            )
            self._context = context

    def set_unavailable_reason(self, reason: SequenceUnavailableReason | None) -> None:
        with self._nav.lock:
            self._reason = reason if not self._app.settings.live_sequence_plan else None
            self.publish()

    def _unavailable_locked(self) -> LiveSequenceStatus:
        mode = self._app.settings.live_sequence_mode
        guidance = sequence_unavailable_notice(self._reason)
        if not guidance:
            guidance = (
                "Sequence-first routing is off."
                if mode == "off"
                else "Configure a valid story index and live sequence plan."
            )
        return LiveSequenceStatus(
            mode,
            "off" if mode == "off" else "unavailable",
            reason=self._reason.value if self._reason is not None else None,
            guidance=guidance,
        )

    def _visible_route_locked(self, line_id: str | None, *, blocking: bool) -> str:
        if not line_id:
            return "-"
        route = self._app.diagnostics.sequence_route(blocking=blocking)
        if route is None:
            return "-"
        owner, trace = route
        if self._nav.cursor_for_lease_locked(owner) is None or trace.line_id != line_id:
            return "-"
        return _actual_route(trace)

    def current(self) -> LiveSequenceStatus:
        with self._nav.lock:
            return self._current_locked(blocking=True)

    def poll(self) -> LiveSequenceStatus | None:
        """An unavailable snapshot must not switch an indexed read back to OCR."""
        try:
            with sequence_read(self._nav.lock, blocking=False):
                return self._current_locked(blocking=False)
        except SequenceBusy:
            return None

    def _current_locked(self, *, blocking: bool) -> LiveSequenceStatus:
        nav, app = self._nav, self._app
        if nav.cursor is None:
            return self._unavailable_locked()
        # Comparing a new capture can invoke callbacks. Read the cursor and
        # chapter only after the recovery offer has survived that comparison.
        indexed = nav.recovery.indexed_event_id_locked(blocking=blocking)
        cursor = nav.cursor
        if cursor is None:
            return self._unavailable_locked()
        reader = app.live_reader
        recognized = 0
        if isinstance(reader, LiveDialogReader):
            with sequence_read(reader.state_lock, blocking=blocking):
                recognized = reader.pipeline.snapshot().recognized_frames
        elif reader is not None:
            recognized = reader.pipeline.snapshot().recognized_frames
        snapshot = cursor.snapshot()
        event = cursor.current_event
        line = (
            app.dialogue_matcher.line_for_id(snapshot.current_line_id)
            if snapshot.current_line_id is not None
            else None
        )
        title = line.story_title if line is not None else None
        if event is not None and line is None:
            title = app.dialogue_matcher.story_title_for(event.chapter)
        count = len(nav.recovery.expected_events_locked())
        guidance = _guidance(cursor, indexed_event_id=indexed, candidate_count=count)
        return LiveSequenceStatus(
            app.settings.live_sequence_mode,
            snapshot.state.value,
            chapter=event.chapter if event is not None else None,
            sequence=event.sequence if event is not None else None,
            event_id=snapshot.current_event_id,
            line_id=snapshot.current_line_id,
            speaker=line.speaker if line is not None else None,
            text=line.text if line is not None else None,
            reason=snapshot.reason,
            next_event_count=len(snapshot.expected_successor_ids),
            recovery_required=guidance.recovery_required,
            guidance=guidance.text,
            expected_audio_route=app.audio_routing.expected_route(event, line),
            actual_audio_route=self._visible_route_locked(
                snapshot.current_line_id, blocking=blocking
            ),
            ocr_activity=_ocr_activity(snapshot.state, recognized),
            expected_candidate_count=count,
            indexed_current_event_id=indexed,
            story_title=title,
        )

    def publish(self) -> LiveSequenceStatus:
        status = self.current()
        try:
            self._app.sequence_status_handler(status)
        except Exception as error:
            self._app.error_handler(error)
        return status
