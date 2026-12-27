"""Route observed and selected dialogue to the reading session that requested it."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from vntts.reading.commands import ReadingCommandTarget
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import (
    CanonicalDialogRoute,
    DialogObservationDecision,
    SilentDialogRoute,
)
from vntts.reading.snapshot import SnapshotSource

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.dialog_capture import CapturedDialogFrame
    from vntts.reading.dialogue import ChapterDialogue
    from vntts.reading.frames import FrameSnapshot


class DialogueDelivery:
    """Check ownership without taking the story lock from the speech queue."""

    def __init__(
        self, app: AppController, cancelled: Callable[[], bool] | None = None
    ) -> None:
        self._app = app
        self._target = ReadingCommandTarget(app)
        self.reader = self._target.reader
        self._cancelled = cancelled or SnapshotSource.current(app).cancellation()
        reader = self.reader
        self._epoch = (
            reader.speech.epoch if isinstance(reader, LiveDialogReader) else None
        )
        # A manual read may start after Stop. Only a later stop retires it.
        stop = reader.stop_event if isinstance(reader, LiveDialogReader) else None
        self._stop = stop if stop is not None and not stop.is_set() else None
        self._frame: FrameSnapshot | None = None
        self._position: tuple[object, ...] | None = None

    def _story_position(self) -> tuple[object, ...]:
        app = self._app
        cursor = app.navigation.cursor
        return (
            app.observation_serial,
            id(app.dialogue_matcher),
            app.dialogue_matcher.current_match,
            id(cursor),
            cursor.occurrence_id if cursor is not None else None,
        )

    def bind_position(self) -> None:
        # A manual anchor can move the cursor, but cannot adopt a newer frame.
        if self._position is None and isinstance(self.reader, LiveDialogReader):
            self._frame = self.reader.frames.latest
        self._position = self._story_position()

    def cancelled(self) -> bool:
        return (
            not self._target.current()
            or self._cancelled()
            or (self._stop is not None and self._stop.is_set())
            or (
                isinstance(self.reader, LiveDialogReader)
                and (
                    self.reader.speech.epoch != self._epoch
                    or (
                        self._frame is not None
                        and self._frame is not self.reader.frames.latest
                    )
                )
            )
            or (self._position is not None and self._position != self._story_position())
        )

    def current(self) -> bool:
        return not self.cancelled()

    def replace_queue(self, reason: str) -> bool:
        reader = self.reader
        if reader is None or self.cancelled():
            return False
        epoch = reader.requests.replace_queue(reason, current=self.current)
        if epoch is None:
            return False
        self._epoch = epoch
        return self.current()


class ReadingDialogues:
    def __init__(self, app: AppController) -> None:
        self._app = app

    def delivery(self, cancelled: Callable[[], bool] | None = None) -> DialogueDelivery:
        return DialogueDelivery(self._app, cancelled)

    def _notify(
        self,
        delivery: DialogueDelivery,
        character: str,
        text: str,
        *,
        include_next: bool = True,
    ) -> bool:
        app = self._app
        if delivery.cancelled():
            return False
        app.voice_warmup.observe(character, text, include_next=include_next)
        if delivery.cancelled():
            return False
        app.dialog_handler(character or "Narrator", text)
        return delivery.current()

    def observe(
        self,
        character: str | None,
        text: str,
        *,
        session_id: str | None = None,
        one_shot: DialogueDelivery | None = None,
    ) -> DialogObservationDecision:
        app = self._app
        delivery = one_shot or self.delivery()
        with app.navigation.lock:
            if delivery.cancelled() or (
                session_id is not None
                and (
                    delivery.reader is None or session_id != app.live_reader_session_id
                )
            ):
                return False
            app.navigation.invalidate_observation_locked()
            lease = app.recognition.lease_locked()
            lease.request_cancelled = delivery.cancelled
        if not text:
            return app.navigation.transitions.finish_dialogue() and delivery.current()
        observed = character or "Narrator", text
        character = app.recognition.canonical_character(character, text, lease=lease)
        if one_shot is not None:
            if app.recognition.observation_cancelled(lease):
                return False
            early = app.recognition.resolve_early_dialogue(character, text)
            if early is not None:
                character, text = early.speaker, early.text
        route = app.navigation.transitions.route_dialogue(character, text, lease)
        with app.navigation.lock:
            if route is False or app.recognition.lease_locked(lease).stale:
                return False
            delivery.bind_position()
        if isinstance(route, SilentDialogRoute):
            return route
        match_result = None
        if isinstance(route, tuple):
            line, match_result = route
            character, text = line.speaker, line.text
        if not self._notify(
            delivery,
            character,
            text,
            include_next=match_result
            not in {"expected-owned-prefix", "expected-owned-exact"},
        ):
            return False
        if match_result == "expected-owned-prefix":
            return CanonicalDialogRoute(character, text)
        if isinstance(route, tuple) or (character, text) != observed:
            return character, text
        return True

    def enqueue(
        self,
        character: str,
        text: str,
        frame: CapturedDialogFrame | None = None,
        *,
        delivery: DialogueDelivery | None = None,
    ) -> bool:
        delivery = delivery or self.delivery()
        reader = delivery.reader
        if reader is None or delivery.cancelled():
            return False
        if isinstance(reader, LiveDialogReader) and not reader.capture.observe_one_shot(
            frame, current=delivery.current
        ):
            return False
        if frame is not None and frame.layout.page:
            return reader.requests.enqueue_page(frame, current=delivery.current)
        if frame is not None and frame.document is not None and frame.document.rows:
            return reader.requests.enqueue_document(
                frame.document, current=delivery.current
            )

        decision = self.observe(character, text, one_shot=delivery)
        if decision is False or delivery.cancelled():
            return False
        if isinstance(decision, SilentDialogRoute):
            return True
        if isinstance(decision, CanonicalDialogRoute):
            character, text = decision.character, decision.text
        elif isinstance(decision, tuple):
            routed_character, text = decision
            if routed_character is not None:
                character = routed_character
        line_id = self._prepared_line_id(character, text)
        if delivery.cancelled():
            return False
        return reader.requests.enqueue_line(
            character,
            text,
            line_id=line_id,
            one_shot=True,
            anecdote=frame is not None and frame.layout.anecdote,
            current=delivery.current,
        )

    def _prepared_line_id(self, character: str, text: str) -> str | None:
        app = self._app
        if not app.prepared_audio.active:
            return None
        matcher = app.dialogue_matcher
        match = matcher.current_match
        line_ids = (
            tuple(
                row.line_id
                for row in matcher.chapter_rows(match.chapter)
                if row.line_id
            )
            if match
            else None
        )
        line, _method = matcher.resolve_complete_among(
            character,
            text,
            line_ids,
            update_context=False,
            prefer_synthesis=match is None,
            fully_observed_line_id=app.recognition.fully_observed_line_id(),
        )
        return line.line_id if line else None

    def enqueue_selected(
        self,
        delivery: DialogueDelivery,
        line: ChapterDialogue,
        *,
        manual_continuation: bool,
    ) -> bool:
        reader = delivery.reader
        if reader is None or not self._notify(delivery, line.speaker, line.text):
            return False
        return reader.requests.enqueue_line(
            line.speaker,
            line.text,
            line_id=line.line_id,
            auto_advance_block_reason=(
                "explicit-current-read-manual-continuation"
                if manual_continuation
                else None
            ),
            current=delivery.current,
        )
