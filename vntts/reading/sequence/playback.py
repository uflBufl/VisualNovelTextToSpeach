"""Admit canonical speech, prefetch successors and seal playback outcomes."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING
from weakref import ref

from vntts.audio.control import AudioDeviceChangedError
from vntts.audio.playback import PlaybackOutcome
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routing import live_materializer
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live import LiveDialogReader
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import StoryCursorError, StoryCursorState
from vntts.reading.tracking import SpeechChunk
from vntts.settings import is_live_sequence_audio_mode
from vntts.speech.contracts import SpeechBackend

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.sequence.navigation import ReadingNavigation


def seals_occurrence(outcome: PlaybackOutcome) -> bool:
    """Even interrupted speech owns the occurrence if audio already started."""
    return outcome.successful or (
        isinstance(outcome.first_audio_ms, (int, float))
        and not isinstance(outcome.first_audio_ms, bool)
    )


class SequencePlayback:
    def __init__(self, nav: ReadingNavigation, app: AppController) -> None:
        self._nav = nav
        self._app = app

    def line_id(self, character: str, text: str) -> str | None:
        """Return the exact cursor-owned line identity for a routed observation."""
        app = self._app
        with self._nav.lock:
            cursor = self._nav.cursor
            if cursor is None or not is_live_sequence_audio_mode(
                app.settings.live_sequence_mode
            ):
                return None
            event = cursor.current_event
            if event is None or not event.is_speech or event.line_id is None:
                return None
            line = self._nav.canonical_line_locked(event.event_id)
            if line is None or (line.speaker, line.text) != (character, text):
                return None
            return str(line.line_id)

    def accept_chunk(self, chunk: SpeechChunk) -> SpeechChunk | None:
        app = self._app
        if chunk.explicit_replay:
            return chunk
        if not self._nav.audio_active():
            return app.audio_routing.reserve_equivalent(chunk)
        with self._nav.lock:
            cursor = self._nav.cursor
            event = None if cursor is None else cursor.current_event
            if (
                cursor is None
                or cursor.state != StoryCursorState.LOCKED
                or event is None
                or not event.is_speech
            ):
                return None
            line = self._nav.canonical_line_locked(event.event_id)
            if (
                line is None
                or chunk.line_id != event.line_id
                or (chunk.character, chunk.text) != (line.speaker, line.text)
            ):
                return None
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if (
                self._nav.has_admission_locked(lease)
                or lease in self._nav.terminal_routes
            ):
                return None
            accepted = replace(
                chunk,
                sequence_event_id=lease.event_id,
                sequence_occurrence_id=lease.occurrence_id,
            )
            occurrences = self._nav.admissions.setdefault(lease.event_id, {})
            occurrences[lease.occurrence_id] = ref(accepted)
            return accepted

    def reject_chunk(self, chunk: SpeechChunk) -> None:
        if chunk.sequence_event_id is None or chunk.sequence_occurrence_id is None:
            return
        lease = SequenceEventLease(
            chunk.sequence_event_id, chunk.sequence_occurrence_id
        )
        with self._nav.lock:
            if (
                self._nav.admitted_chunk_locked(lease) is chunk
                and lease not in self._nav.playback_leases
                and lease not in self._nav.terminal_routes
            ):
                occurrences = self._nav.admissions[lease.event_id]
                del occurrences[lease.occurrence_id]
                if not occurrences:
                    del self._nav.admissions[lease.event_id]

    def begin(self, chunk: SpeechChunk) -> SequenceEventLease | None:
        app = self._app
        successor = None
        with self._nav.lock:
            cursor = self._nav.cursor
            if cursor is None or not is_live_sequence_audio_mode(
                app.settings.live_sequence_mode
            ):
                return None
            admitted_lease = (
                SequenceEventLease(
                    chunk.sequence_event_id, chunk.sequence_occurrence_id
                )
                if chunk.sequence_event_id is not None
                and chunk.sequence_occurrence_id is not None
                else None
            )
            if admitted_lease is not None:
                if (
                    self._nav.admitted_chunk_locked(admitted_lease) is not chunk
                    or admitted_lease in self._nav.terminal_routes
                    or admitted_lease in self._nav.playback_leases
                ):
                    return None
                if self._nav.cursor_for_lease_locked(admitted_lease) is None:
                    self._nav.playback_leases.add(admitted_lease)
                    return admitted_lease
            event = cursor.current_event
            if (
                cursor.state != StoryCursorState.LOCKED
                or event is None
                or not event.is_speech
                or (chunk.line_id is not None and chunk.line_id != event.line_id)
            ):
                return None
            line = self._nav.canonical_line_locked(event.event_id)
            if line is None or (line.speaker, line.text) != (
                chunk.character,
                chunk.text,
            ):
                return None
            lease = SequenceEventLease(event.event_id, cursor.occurrence_id)
            if lease in self._nav.terminal_routes:
                return None
            try:
                cursor.begin_playback()
            except StoryCursorError:
                self._nav.playback_leases.discard(lease)
                return None
            self._nav.playback_leases.add(lease)
            candidate = cursor.deterministic_upcoming_visible_event()
            if candidate is not None and candidate.is_speech and candidate.line_id:
                successor = self._nav.canonical_line_locked(candidate.event_id)
            self._nav.publish_status()
        self.schedule_prefetch(lease, successor)
        return lease

    def schedule_prefetch(
        self, owner_lease: SequenceEventLease, line: ChapterDialogue | None
    ) -> bool:
        app = self._app
        backend = app.speech_backend
        executor = app.speech_executor
        can_generate = live_materializer(backend) is not None
        can_reserve = bool(
            isinstance(backend, GeneratedAudioFallbackBackend)
            and backend.library is not None
        )
        if (
            line is None
            or executor is None
            or not isinstance(owner_lease, SequenceEventLease)
            or not (can_generate or can_reserve)
            or not line.line_id
            or not line.text_sha256
        ):
            return False
        key = (id(backend), owner_lease, line.line_id, line.text_sha256)
        with self._nav.prefetch_lock:
            if key in self._nav.prefetch_keys:
                return False
            self._nav.prefetch_keys.add(key)
        try:
            executor.submit(
                self.prefetch_successor,
                key,
                backend,
                owner_lease,
                line,
            )
        except RuntimeError:
            with self._nav.prefetch_lock:
                self._nav.prefetch_keys.discard(key)
            return False
        return True

    def prefetch_successor(
        self,
        key: tuple[object, ...],
        backend: SpeechBackend | GeneratedAudioFallbackBackend,
        owner_lease: SequenceEventLease,
        line: ChapterDialogue,
    ) -> str:
        app = self._app
        started_at = monotonic()
        settings = app.settings
        with self._nav.lock:
            authorized = bool(
                backend is app.speech_backend
                and settings is app.settings
                and self._nav.cursor_for_lease_locked(owner_lease) is not None
                and app.game_focused
                and is_live_sequence_audio_mode(app.settings.live_sequence_mode)
            )
        if not authorized:
            outcome = "stale"
        else:
            try:
                outcome = app.audio_routing.prepare_successor(backend, line)
            except Exception as error:
                outcome = "failed"
                app.error_handler(error)
        with self._nav.lock:
            if outcome in {"reserved", "prepared"} and (
                backend is not app.speech_backend
                or settings is not app.settings
                or self._nav.cursor_for_lease_locked(owner_lease) is None
                or not app.game_focused
            ):
                outcome = "stale"
            generation = (
                app.live_reader.active_generation if app.live_reader is not None else 0
            )
            plan = self._nav.plan
            target = (
                None
                if plan is None or line.line_id is None
                else plan.event_for_line(line.line_id)
            )
        try:
            app.pipeline_event_handler(
                "sequence-successor-prefetch",
                generation,
                monotonic(),
                event_id=owner_lease.event_id,
                target_event_id=None if target is None else target.event_id,
                line_id=line.line_id,
                outcome=outcome,
                prefetch_ms=round((monotonic() - started_at) * 1000),
            )
        except Exception as error:
            app.error_handler(error)
        with self._nav.prefetch_lock:
            self._nav.prefetch_keys.discard(key)
        return outcome

    def finish(
        self,
        lease: SequenceEventLease | None,
        outcome: PlaybackOutcome | None,
    ) -> bool:
        app = self._app
        with self._nav.lock:
            if not isinstance(lease, SequenceEventLease):
                return False
            cursor = self._nav.cursor_for_lease_locked(lease)
            admitted_playback = (
                lease in self._nav.playback_leases
                and self._nav.has_admission_locked(lease)
            )
            self._nav.playback_leases.discard(lease)
            if not admitted_playback and (
                cursor is None or cursor.state != StoryCursorState.PLAYING
            ):
                return False
            terminal_route = None
            if outcome is not None and seals_occurrence(outcome):
                terminal_route = str(outcome.audio_source or "unknown")
                if cursor is None:
                    self._nav.terminal_routes.setdefault(lease, terminal_route)
                elif not self._nav.seal_route_locked(cursor, lease, terminal_route):
                    return False
            if cursor is None or cursor.state != StoryCursorState.PLAYING:
                return False
            successful = outcome is not None and outcome.successful
            output_changed = (
                outcome is not None and outcome.error_type is AudioDeviceChangedError
            )
            cursor.finish_playback(
                successful=successful,
                failure_reason="audio-output-changed"
                if output_changed
                else "playback-failed",
            )
            generation = (
                app.live_reader.active_generation if app.live_reader is not None else 0
            )
            app.pipeline_event_handler(
                "sequence-playback-state",
                generation,
                monotonic(),
                state=cursor.state.value,
                event_id=lease.event_id,
                line_id=cursor.snapshot().current_line_id,
                occurrence_id=lease.occurrence_id,
                terminal_route=terminal_route,
                outcome="interrupted"
                if output_changed
                else "completed"
                if successful
                else "failed",
            )
            self._nav.publish_status()
            return successful

    def visible_occurrence_current(
        self, reader: LiveDialogReader, chunk: SpeechChunk
    ) -> bool:
        if chunk.sequence_event_id is None or chunk.sequence_occurrence_id is None:
            return reader.active_generation == chunk.generation
        with self._nav.lock:
            return (
                self._nav.cursor_for_lease_locked(
                    SequenceEventLease(
                        chunk.sequence_event_id, chunk.sequence_occurrence_id
                    )
                )
                is not None
            )

    def suppressed(
        self,
        reader: LiveDialogReader,
        chunk: SpeechChunk,
        sequence_lease: SequenceEventLease | None,
    ) -> bool:
        app = self._app
        if (
            chunk.explicit_replay
            or not self._nav.audio_active()
            or chunk.line_id is None
            or sequence_lease is not None
        ):
            return False
        app.pipeline_event_handler(
            "sequence-playback-suppressed",
            reader.active_generation,
            monotonic(),
            line_id=chunk.line_id,
            reason="cursor-does-not-own-unplayed-line",
            outcome="suppressed",
        )
        app.status_handler(
            f"Duplicate or stale canonical audio suppressed: {chunk.line_id}"
        )
        return True
