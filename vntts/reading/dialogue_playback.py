"""Coordinate playback of one Reading dialogue with its sequence and history."""

from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.control import AudioDeviceChangedError, PcmAdmissionRejected
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.observer import observe_playback_start
from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    SilentPlayback,
    outcome_for_prepared,
    play_voice_sequence,
    replay_audio_capture_context,
)
from vntts.generated_audio import PreparedGeneratedAudio
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PreparedSourceAudioPassThrough,
    RouteDecision,
    SourceAudioRoute,
    remaining_source_audio_lead,
)
from vntts.reading.audio_routing import PreparedLiveChunkRoutes
from vntts.reading.sequence.playback import seals_occurrence
from vntts.reading.speech import raise_playback_failure
from vntts.reading.status import GAME_AUDIO_MANUAL, OUTPUT_CHANGED
from vntts.voices import VoiceManifestError

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.history import DialogueHistoryEntry
    from vntts.reading.live import LiveDialogReader
    from vntts.reading.tracking import SpeechChunk


def _source_lead_ms(audio: object) -> int | None:
    if isinstance(
        audio,
        (
            GeneratedAudioRoute,
            PendingGeneratedAudioRoute,
            LiveFallbackRoute,
            LiveTTSRoute,
        ),
    ):
        seconds = remaining_source_audio_lead(audio, monotonic)
        if seconds > 0:
            return round(seconds * 1000)
    return None


class ReadingDialoguePlayback:
    """Keep the sequence lease until the dialogue and any pause have finished."""

    def __init__(self, app: AppController) -> None:
        self._app = app

    def play(self, chunk: SpeechChunk, audio: object) -> bool:
        app = self._app
        reader = app.live_reader
        if reader is None:
            return False
        target = app.diagnostics.audio_target(chunk)
        sequence = None if chunk.screen_page else app.navigation.playback
        lease = None
        if sequence is not None:
            if not chunk.explicit_replay:
                lease = sequence.begin(chunk)
            if sequence.suppressed(reader, chunk, lease):
                return False

        part = chunk.dialogue_part
        history_entry: DialogueHistoryEntry | None = None

        def record_dialogue_start() -> None:
            nonlocal history_entry
            if not reader.playback.start_output(chunk):
                return
            if part is None:
                return
            generation, ordinal = part
            history_entry = app.history.add(
                chunk.character,
                chunk.text,
                utterance=(chunk.run_id or reader.run_id, generation),
                ordinal=ordinal,
            )

        outcome = None
        source = None
        try:
            interruption = None
            if isinstance(audio, PreparedLiveChunkRoutes):
                interruption = app.speaker_announcements.play_before_dialogue(
                    chunk, audio
                )
                audio = audio.dialogue
                if interruption is None and not reader.playback.wait_until_playable(
                    chunk
                ):
                    return False

            source = app.audio_diagnostics.describe_source(audio)
            lead_ms = _source_lead_ms(audio)
            app.status_handler(f"Audio source for {chunk.character}: {source}")
            self.guard_original_completion(reader, chunk, audio)
            started = monotonic()
            with audio_lifecycle_context.set(self._context(reader, chunk)):
                with (
                    replay_audio_capture_context.set(part is not None),
                    observe_playback_start(record_dialogue_start),
                ):
                    outcome = interruption or self.dispatch(reader, chunk, audio)
                if (
                    history_entry is not None
                    and part is not None
                    and outcome.replay_audio is not None
                ):
                    app.history.retain_audio(
                        history_entry.id, part[1], outcome.replay_audio
                    )
                if outcome.successful and not reader.playback.wait_until_playable(
                    chunk
                ):
                    outcome = replace(outcome, status=PlaybackStatus.INTERRUPTED)
                self._complete(reader, chunk, audio, outcome, started, lead_ms)
                return outcome.successful
        finally:
            if sequence is not None:
                sequence.finish(lease, outcome)
            if source is not None:
                if (
                    isinstance(audio, PendingGeneratedAudioRoute)
                    and outcome is not None
                    and outcome.audio_source
                ):
                    source = outcome.audio_source
                app.diagnostics.refresh(outcome, source, target=target)

    def _context(
        self, reader: LiveDialogReader, chunk: SpeechChunk
    ) -> dict[str, object]:
        run_id = chunk.run_id or getattr(reader, "run_id", None)
        return {
            "session_id": self._app.live_reader_session_id,
            **({"run_id": run_id} if isinstance(run_id, str) else {}),
            "playback_id": chunk.playback_id,
            "capture_id": chunk.capture_id,
            "generation": chunk.generation,
            "chunk_id": chunk.chunk_id,
        }

    def _complete(
        self,
        reader: LiveDialogReader,
        chunk: SpeechChunk,
        audio: object,
        outcome: PlaybackOutcome,
        started: float,
        lead_ms: int | None,
    ) -> None:
        app = self._app
        output_interrupted = (
            outcome.error_type is AudioDeviceChangedError
            and reader.mark_output_interrupted(chunk)
        )
        if output_interrupted:
            app.status_handler(OUTPUT_CHANGED)
        if chunk.tracks_dialogue:
            if not outcome.successful and not (chunk.anecdote and output_interrupted):
                reader.advance.block_generation(
                    chunk.generation,
                    "Playback was interrupted; retry or wait for a new dialogue",
                )
            if seals_occurrence(outcome) and (
                app.navigation.audio_active()
                or isinstance(
                    audio,
                    (
                        GeneratedAudioRoute,
                        PendingGeneratedAudioRoute,
                        SourceAudioRoute,
                        PreparedGeneratedAudio,
                        PreparedSourceAudioPassThrough,
                        AudioEventOmissionRoute,
                    ),
                )
            ):
                reader.speech.seal(chunk.generation)
        app.audio_diagnostics.report_playback(chunk, outcome, lead_ms)
        onset = outcome.onset_observation(started)
        if onset is not None:
            reader.pipeline.first_pcm(onset[0], provenance=onset[1], chunk=chunk)
        raise_playback_failure(outcome)
        if outcome.generation_limited:
            message = (
                "MOSS stopped at the dialogue safety limit; the line was not cached."
            )
            if not chunk.screen_page:
                message += " Auto advance remains safe after playback completes."
            app.status_handler(message)
        self.observe_backpressure(outcome.underflowed)

    def guard_original_completion(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> None:
        source_audio = audio.prepared if isinstance(audio, SourceAudioRoute) else audio
        if (
            not chunk.explicit_replay
            and isinstance(source_audio, PreparedSourceAudioPassThrough)
            and source_audio.completion_seconds is None
            and reader.advance.block_generation(chunk.generation, GAME_AUDIO_MANUAL)
        ):
            reader.notices.set_message(chunk.generation, GAME_AUDIO_MANUAL)
            self._app.status_handler(GAME_AUDIO_MANUAL)

    def is_current(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> bool:
        if not reader.playback.is_allowed(chunk):
            return False
        if not isinstance(
            audio,
            (
                SourceAudioRoute,
                PreparedSourceAudioPassThrough,
                PendingGeneratedAudioRoute,
            ),
        ):
            return True
        return self._app.navigation.playback.visible_occurrence_current(reader, chunk)

    def dispatch(
        self, reader: LiveDialogReader, chunk: SpeechChunk, audio: object
    ) -> PlaybackOutcome:
        play_route = getattr(self._app.speech_backend, "play_route", None)
        play_prepared = getattr(self._app.speech_backend, "play_prepared", None)
        outcome = None
        pending_dispatched = False

        def playback_guard() -> bool:
            # Require the visible occurrence while waiting. After dispatch,
            # the reader alone decides whether playback can continue.
            if pending_dispatched:
                return reader.playback.is_allowed(chunk)
            return self.is_current(reader, chunk, audio)

        def pending_dispatch(route: RouteDecision) -> bool:
            nonlocal pending_dispatched
            if not playback_guard():
                return False
            pending_dispatched = True
            self._record_audio(reader, chunk, route)
            return True

        try:
            if not isinstance(audio, PendingGeneratedAudioRoute):
                self._record_audio(reader, chunk, audio)
            if isinstance(audio, RouteDecision) and callable(play_route):
                if isinstance(audio, PendingGeneratedAudioRoute):
                    outcome = play_route(
                        audio,
                        playback_guard=playback_guard,
                        on_playback_dispatch=pending_dispatch,
                    )
                else:
                    outcome = play_route(audio, playback_guard=playback_guard)
            elif isinstance(audio, PreparedPlayback) and callable(play_prepared):
                if isinstance(audio.payload, SilentPlayback):
                    outcome = outcome_for_prepared(
                        audio,
                        PlaybackStatus.COMPLETED
                        if playback_guard()
                        else PlaybackStatus.INTERRUPTED,
                        0.0,
                    )
                else:
                    outcome = play_voice_sequence(
                        audio,
                        lambda part: play_prepared(part, playback_guard=playback_guard),
                        playback_guard,
                    )
        except PcmAdmissionRejected:
            return PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        if outcome is None:
            raise TypeError("Speech backend does not implement typed playback")
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Speech backend returned an untyped playback outcome")
        if (
            outcome.status is PlaybackStatus.FAILED
            and outcome.error_type is PcmAdmissionRejected
        ):
            outcome = replace(
                outcome, status=PlaybackStatus.INTERRUPTED, error=None, error_type=None
            )
        return outcome

    def _record_audio(
        self, reader: LiveDialogReader, chunk: SpeechChunk, route: object
    ) -> None:
        prepared = (
            route.prepared
            if isinstance(route, (LiveFallbackRoute, LiveTTSRoute))
            else route
        )
        voice = prepared.voice_label if isinstance(prepared, PreparedPlayback) else None
        if (
            not voice
            and isinstance(prepared, PreparedPlayback)
            and not isinstance(
                prepared.payload,
                (
                    PreparedGeneratedAudio,
                    PreparedSourceAudioPassThrough,
                    SilentPlayback,
                ),
            )
        ):
            role = (
                route.decision.requested_voice_character
                if isinstance(route, LiveFallbackRoute)
                else chunk.character
            )
            try:
                voice = self._app._resolve_voice_label(role)
            except OSError, VoiceManifestError:
                # Looking up a display name must not interrupt prepared audio.
                voice = None
        reader.playback.set_audio(
            chunk, self._app.audio_diagnostics.describe_source(route), voice or ""
        )
        if isinstance(route, (SourceAudioRoute, PreparedSourceAudioPassThrough)):
            # The original has no local PCM onset. Its text is still current.
            reader.playback.start_output(chunk, game_audio=True)

    def observe_backpressure(self, underflowed: bool) -> None:
        jobs, changed = self._app.live_speech_backpressure.observe_playback(
            underflowed=underflowed,
        )
        reader = self._app.live_reader
        if reader is None:
            return
        reader.speech.max_jobs = jobs
        if changed:
            self._app.status_handler(
                "Audio underrun detected; live speech prefetch disabled temporarily"
                if underflowed
                else "Audio playback stable; live speech prefetch restored"
            )
