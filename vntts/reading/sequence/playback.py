"""Admit canonical speech, prefetch successors and seal playback outcomes."""

from __future__ import annotations

from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.control import AudioDeviceChangedError
from vntts.audio.playback import PlaybackOutcome
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routing import live_materializer
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.live import LiveDialogReader
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.sequence.cursor import StoryCursorError, StoryCursorState
from vntts.reading.sequence.prefetch import SuccessorPrefetch
from vntts.reading.tracking import SpeechChunk
from vntts.settings import is_live_sequence_audio_mode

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
        self._prefetch_lock = Lock()
        self._prefetch_keys: set[tuple[object, ...]] = set()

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
            return self._nav.visits.admit(lease, chunk)

    def reject_chunk(self, chunk: SpeechChunk) -> None:
        lease = SequenceEventLease.from_chunk(chunk)
        if lease is None:
            return
        with self._nav.lock:
            self._nav.visits.reject(lease, chunk)

    def begin(self, chunk: SpeechChunk) -> SequenceEventLease | None:
        app = self._app
        successor = None
        with self._nav.lock:
            cursor = self._nav.cursor
            if cursor is None or not is_live_sequence_audio_mode(
                app.settings.live_sequence_mode
            ):
                return None
            lease = self._nav.chunk_lease_locked(chunk)
            if (
                lease is None
                or self._nav.visits.route(lease) is not None
                or lease.occurrence_id in self._nav.visits.active
            ):
                return None
            if self._nav.cursor_for_lease_locked(lease) is None:
                # A queued earlier line may play without moving the visible cursor.
                self._nav.visits.begin_playback(lease)
                return lease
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
            try:
                cursor.begin_playback()
            except StoryCursorError:
                return None
            self._nav.visits.begin_playback(lease)
            candidate = cursor.deterministic_upcoming_visible_event()
            if candidate is not None and candidate.is_speech and candidate.line_id:
                successor = self._nav.canonical_line_locked(candidate.event_id)
            self._nav.status.publish()
            if not self._nav.visits.owns_playback(lease):
                return None
        self.schedule_prefetch(lease, successor)
        return lease

    def schedule_prefetch(
        self, owner_lease: SequenceEventLease, line: ChapterDialogue | None
    ) -> bool:
        app = self._app
        with self._nav.lock:
            executor = app.speech_executor
            backend = app.speech_backend
            cursor = self._nav.cursor_for_lease_locked(owner_lease)
            if (
                cursor is None
                or not self._nav.visits.owns_playback(owner_lease)
                or line is None
                or not line.line_id
                or not line.text_sha256
                or executor is None
                or backend is None
                or (
                    live_materializer(backend) is None
                    and not (
                        isinstance(backend, GeneratedAudioFallbackBackend)
                        and backend.library is not None
                    )
                )
            ):
                return False
            job = SuccessorPrefetch(cursor, owner_lease, line, backend, app.settings)

        key = job.key
        with self._prefetch_lock:
            if key in self._prefetch_keys:
                return False
            self._prefetch_keys.add(key)

        def release(_future: object = None) -> None:
            with self._prefetch_lock:
                self._prefetch_keys.discard(key)

        try:
            future = executor.submit(job.run, app)
        except RuntimeError:
            release()
            return False
        except BaseException:
            release()
            raise
        # A cancelled job may never enter the worker.
        future.add_done_callback(release)
        return True

    def finish(
        self,
        lease: SequenceEventLease | None,
        outcome: PlaybackOutcome | None,
    ) -> bool:
        app = self._app
        with self._nav.lock:
            terminal_route = (
                str(outcome.audio_source or "unknown")
                if outcome is not None and seals_occurrence(outcome)
                else None
            )
            if lease is None or not self._nav.visits.end_playback(
                lease, heard=terminal_route is not None
            ):
                return False
            cursor = self._nav.cursor_for_lease_locked(lease)
            if terminal_route is not None:
                if cursor is None:
                    self._nav.visits.seal(lease, terminal_route, visible=False)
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
            self._nav.status.publish()
            return successful

    def visible_occurrence_current(
        self, reader: LiveDialogReader, chunk: SpeechChunk
    ) -> bool:
        with self._nav.lock:
            if chunk.sequence_event_id is None:
                if reader.active_generation != chunk.generation:
                    return False
                if chunk.line_id is None or not self._nav.audio_active():
                    return True
            return self._nav.route_owner_locked(chunk) is not None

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
