"""Prepare one successor against the reading context captured before submission."""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from vntts.settings import is_live_sequence_audio_mode

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
    from vntts.reading.dialogue import ChapterDialogue
    from vntts.reading.sequence.contracts import SequenceCursor, SequenceEventLease
    from vntts.settings import AppSettings
    from vntts.speech.contracts import SpeechBackend


@dataclass(frozen=True, slots=True)
class SuccessorPrefetch:
    cursor: SequenceCursor
    owner: SequenceEventLease
    line: ChapterDialogue
    backend: SpeechBackend | GeneratedAudioFallbackBackend
    settings: AppSettings

    @property
    def key(self) -> tuple[object, ...]:
        return (
            id(self.cursor),
            id(self.settings),
            id(self.backend),
            self.owner,
            self.line.line_id,
            self.line.text_sha256,
        )

    def _current(self, app: AppController) -> bool:
        # Audio preparation can outlast playback. Only the same visit can use it.
        return (
            app.navigation.cursor is self.cursor
            and self.cursor.current_event_id == self.owner.event_id
            and self.cursor.occurrence_id == self.owner.occurrence_id
            and self.backend is app.speech_backend
            and self.settings is app.settings
            and is_live_sequence_audio_mode(self.settings.live_sequence_mode)
            and app.game_focused
        )

    def run(self, app: AppController) -> str:
        started_at = monotonic()
        with app.navigation.lock:
            authorized = self._current(app)
        outcome = "stale"
        if authorized:
            try:
                # The synthesizer polls without acquiring the navigation lock.
                outcome = app.audio_routing.prepare_successor(
                    self.backend, self.line, cancelled=lambda: not self._current(app)
                )
            except Exception as error:
                outcome = "failed"
                app.error_handler(error)
        with app.navigation.lock:
            if outcome in {"reserved", "prepared"} and not self._current(app):
                outcome = "stale"
            reader = app.live_reader
            generation = reader.active_generation if reader is not None else 0
            target = (
                None
                if self.line.line_id is None
                else self.cursor.plan.event_for_line(self.line.line_id)
            )
        try:
            app.pipeline_event_handler(
                "sequence-successor-prefetch",
                generation,
                monotonic(),
                event_id=self.owner.event_id,
                target_event_id=None if target is None else target.event_id,
                line_id=self.line.line_id,
                outcome=outcome,
                prefetch_ms=round((monotonic() - started_at) * 1000),
            )
        except Exception as error:
            app.error_handler(error)
        return outcome
