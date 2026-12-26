"""Select and play optional speaker names for a Reading session."""

from __future__ import annotations

import logging
from dataclasses import replace
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.control import AudioDeviceChangedError, PcmAdmissionRejected
from vntts.audio.events import spoken_text_for_tts
from vntts.audio.lifecycle import audio_lifecycle_context
from vntts.audio.observer import observe_playback_start
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.generated_audio import (
    GeneratedAudioLibrary,
    PreparedGeneratedAudio,
    _narrator_fallback_role,
)
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveTTSRoute,
    PreparedSourceAudioPassThrough,
    SourceAudioRoute,
)
from vntts.reading.speech import raise_playback_failure
from vntts.reading.tracking import SpeechChunk
from vntts.speaker_announcements import announcement_cue, announcement_label
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.errors import TTSConfigurationError
from vntts.voices import is_narrator, is_unattributed_speaker, normalize_character_name

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.audio_routing import PreparedLiveChunkRoutes

SpeakerAnnouncementRoute = LiveTTSRoute | GeneratedAudioRoute


class ReadingSpeakerAnnouncements:
    """Track visible speakers separately from the availability of the narrator."""

    def __init__(self, app: AppController) -> None:
        self._app = app
        self._lock = Lock()
        self.last_visible_speaker_key: str | None = None
        self._unavailable_configuration: tuple[object, ...] | None = None

    def reset_speaker(self) -> None:
        with self._lock:
            self.last_visible_speaker_key = None

    def reset_availability(self) -> None:
        with self._lock:
            self._unavailable_configuration = None

    def needs_live_engine(self, routed: GeneratedAudioFallbackBackend) -> bool:
        app = self._app
        mode = app.settings.effective_speaker_announcement_mode
        library = routed.library
        if mode == "off" or library is None:
            return False
        for entry in library.index.entries:
            fallback_role = None
            if mode == "narrator-fallback-roles":
                fallback_role = _narrator_fallback_role(entry)
                if fallback_role is None:
                    continue
            # A covered role needs neither an audio read nor another story lookup.
            speaker = fallback_role or getattr(entry, "document", {}).get("speaker")
            if (
                isinstance(speaker, str)
                and isinstance(library, GeneratedAudioLibrary)
                and library.has_speaker_announcement(
                    entry.line_id, entry.text_sha256, announcement_label(speaker)
                )
            ):
                continue
            line = app.dialogue_matcher.line_for_id(entry.line_id)
            if line is None:
                return True
            if line.has_original_speech or (
                fallback_role is not None
                and app.audio_routing.has_manual_voice_override(line.speaker)
            ):
                continue
            return True
        return False

    def prepare(
        self, chunk: SpeechChunk, dialogue_route: object
    ) -> tuple[SpeakerAnnouncementRoute | None, str | None]:
        mode = self._app.settings.effective_speaker_announcement_mode
        if (
            mode == "off"
            or chunk.ordinal not in {None, 1}
            or not spoken_text_for_tts(chunk.text)
        ):
            return None, None
        visible_speaker = str(chunk.character or "Narrator").strip() or "Narrator"
        announcement_speaker = self._candidate(mode, visible_speaker, dialogue_route)
        speaker_key = normalize_character_name(
            announcement_speaker or visible_speaker
        ) or ("unknown" if is_unattributed_speaker(visible_speaker) else "narrator")
        with self._lock:
            if speaker_key == self.last_visible_speaker_key:
                return None, None
            if announcement_speaker is None or isinstance(
                dialogue_route,
                (
                    SourceAudioRoute,
                    PreparedSourceAudioPassThrough,
                    AudioEventOmissionRoute,
                ),
            ):
                self.last_visible_speaker_key = speaker_key
                return None, None
            label = announcement_label(announcement_speaker)
            recording = self._recorded_name(dialogue_route, label)
            if recording is None:
                if self._live_unavailable():
                    return None, None
                prepared = self._prepare_live(label)
                source = "live-accessibility-announcement"
                reference = self._app.audio_diagnostics.voice_reference_identifier(
                    "Narrator", prepared.payload
                )
            else:
                source = "generated-accessibility-announcement"
                reference = None
        trace = AudioRouteTrace(
            chunk.generation,
            source,
            "speaker-change",
            "setting-enabled",
            reference,
            chunk.line_id if recording is not None else None,
            "speaker-announcement-v2",
            chunk_id=f"{chunk.chunk_id or chunk.generation}:speaker-announcement",
            chunk_ordinal=0,
            chunk_characters=len(label),
            audio_line_id=recording.line_id if recording is not None else None,
        )
        try:
            self._app.route_trace_handler(trace)
            self._app.pipeline_event_handler(
                "speaker-announcement-route",
                chunk.generation,
                monotonic(),
                **trace.support_details(),
            )
        except Exception as error:
            self._app.error_handler(error)
        if recording is not None:
            return GeneratedAudioRoute(recording, trace), announcement_speaker
        return LiveTTSRoute(prepared, trace), announcement_speaker

    def _recorded_name(
        self, dialogue_route: object, label: str
    ) -> PreparedGeneratedAudio | None:
        backend = self._app.speech_backend
        if not (
            isinstance(dialogue_route, GeneratedAudioRoute)
            and isinstance(backend, GeneratedAudioFallbackBackend)
            and isinstance(backend.library, GeneratedAudioLibrary)
        ):
            return None
        # The equivalent recording can belong to a different story line.
        dialogue = dialogue_route.prepared
        return backend.library.find_speaker_announcement(
            dialogue.line_id, dialogue.text_sha256, label
        )

    def _prepare_live(self, label: str) -> PreparedPlayback:
        backend = getattr(
            self._app.speech_backend, "live_backend", self._app.speech_backend
        )
        prepare_name = getattr(backend, "prepare_speaker_announcement", None)
        if callable(prepare_name):
            prepared = prepare_name(label)
        else:
            prepare = getattr(backend, "prepare_playback", None)
            if not callable(prepare):
                raise TypeError(
                    "Live backend does not implement typed speaker announcements"
                )
            cue = announcement_cue(getattr(backend, "name", ""), label, native=True)
            prepared = prepare("Narrator", cue.text)
        if not isinstance(prepared, PreparedPlayback):
            raise TypeError("Live backend returned an untyped speaker announcement")
        return replace(prepared, speaker_announcement=True)

    def _live_unavailable(self) -> bool:
        return (
            self._unavailable_configuration is not None
            and self._unavailable_configuration == self._configuration()
        )

    def _configuration(self) -> tuple[object, ...]:
        backend = getattr(
            self._app.speech_backend, "live_backend", self._app.speech_backend
        )
        registry = getattr(backend, "registry", None)
        return (
            id(backend),
            id(getattr(backend, "process", None)),
            getattr(backend, "narrator_reference", None),
            registry.resolve("Narrator") if registry is not None else None,
            self._app.settings.speech_backend == "pocket-tts"
            and pocket_model.pocket_model_ready(self._app.settings.effective_tts_model),
            self._app.settings.effective_speaker_announcement_mode,
        )

    def report_error(self, error: Exception, *, startup: bool = False) -> None:
        # A failed startup leaves no live engine. Transient errors during
        # playback can be retried on the next line.
        if startup or isinstance(error, TTSConfigurationError):
            with self._lock:
                configuration = self._configuration()
                if self._unavailable_configuration == configuration:
                    return
                self._unavailable_configuration = configuration
        if isinstance(error, TTSConfigurationError):
            error = TTSConfigurationError(
                "Speaker announcements are unavailable; dialogue will continue. "
                f"Fix the live narrator configuration and restart reading setup: {error}"
            )
        logging.getLogger(__name__).warning(
            "Optional speaker announcement failed: %s", error, exc_info=error
        )
        self._app.status_handler(
            f"Speaker announcement unavailable; continuing dialogue: {error}"
        )

    def _candidate(
        self, mode: str, visible_speaker: str, dialogue_route: object
    ) -> str | None:
        unknown = is_unattributed_speaker(visible_speaker)
        if mode != "narrator-fallback-roles":
            return "Unknown" if unknown else visible_speaker
        if isinstance(dialogue_route, GeneratedAudioRoute):
            return dialogue_route.prepared.narrator_fallback_role
        if isinstance(dialogue_route, LiveFallbackRoute):
            return (
                "Unknown"
                if unknown
                else dialogue_route.decision.requested_voice_character
            )
        if not isinstance(dialogue_route, (LiveTTSRoute, PreparedPlayback)):
            return None
        if self._app.audio_routing.has_resolved_voice(dialogue_route):
            return None
        if unknown:
            return "Unknown"
        router = self._app.voice_router
        if (
            is_narrator(visible_speaker)
            or router is None
            or router.registry.resolve(visible_speaker) is not None
        ):
            return None
        return visible_speaker

    def play_before_dialogue(
        self, chunk: SpeechChunk, audio: PreparedLiveChunkRoutes
    ) -> PlaybackOutcome | None:
        """Only an output device change interrupts the following dialogue."""
        if audio.speaker_announcement is None or audio.announced_speaker is None:
            return None
        try:
            outcome = self.play(
                chunk, audio.speaker_announcement, audio.announced_speaker
            )
        except Exception as error:
            self.report_error(error)
            return None
        if outcome.error_type is AudioDeviceChangedError:
            return PlaybackOutcome(
                PlaybackStatus.INTERRUPTED, None, error_type=AudioDeviceChangedError
            )
        return None

    def play(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
    ) -> PlaybackOutcome:
        speaker_key = normalize_character_name(announced_speaker) or "unknown"
        with self._lock:
            if speaker_key == self.last_visible_speaker_key or (
                isinstance(route, LiveTTSRoute) and self._live_unavailable()
            ):
                return PlaybackOutcome(
                    PlaybackStatus.PASSTHROUGH_UNOBSERVED,
                    0.0,
                    audio_source=route.trace.effective_source,
                )
        outcome = self._dispatch(chunk, route, announced_speaker)
        self._report_outcome(chunk, route, announced_speaker, outcome)
        self._app.dialogue_playback.observe_backpressure(outcome.underflowed)
        if outcome.status is PlaybackStatus.COMPLETED:
            with self._lock:
                self.last_visible_speaker_key = speaker_key
        elif outcome.status is PlaybackStatus.FAILED:
            try:
                raise_playback_failure(outcome)
            except Exception as error:
                self.report_error(error)
        return outcome

    def _dispatch(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
    ) -> PlaybackOutcome:
        backend = self._app.speech_backend
        play_route = getattr(backend, "play_route", None)
        live_backend = getattr(backend, "live_backend", backend)
        play_prepared = getattr(live_backend, "play_prepared", None)
        if not callable(play_route) and (
            isinstance(route, GeneratedAudioRoute) or not callable(play_prepared)
        ):
            raise TypeError("Backend cannot play a typed speaker announcement")
        reader = self._app.live_reader
        if reader is None:
            raise RuntimeError("The speech engine is not ready")

        announcement = None

        def announcement_started() -> None:
            if announcement is not None and reader.playback.start_output(
                chunk,
                character="Narrator",
                text=f"{announced_speaker}.",
                expected=announcement,
            ):
                self._app.status_handler(f"Announcing speaker: {announced_speaker}")

        voice_label = (
            route.prepared.voice_character
            if isinstance(route, GeneratedAudioRoute)
            else route.prepared.voice_label
        )
        context_token = audio_lifecycle_context.set(
            {
                "session_id": self._app.live_reader_session_id,
                "generation": chunk.generation,
                "chunk_id": route.trace.chunk_id,
            }
        )
        try:
            announcement = reader.playback.set_audio(
                chunk, "Speaker announcement", voice_label or ""
            )
            with observe_playback_start(announcement_started):
                if callable(play_route):
                    outcome = play_route(
                        route,
                        playback_guard=lambda: reader.playback.is_allowed(chunk),
                    )
                else:
                    assert callable(play_prepared)
                    outcome = play_prepared(
                        route.prepared,
                        playback_guard=lambda: reader.playback.is_allowed(chunk),
                    )
        except PcmAdmissionRejected:
            outcome = PlaybackOutcome(PlaybackStatus.INTERRUPTED, None)
        finally:
            audio_lifecycle_context.reset(context_token)
            reader.playback.finish_output(chunk, expected=announcement)
        if not isinstance(outcome, PlaybackOutcome):
            raise TypeError("Live backend returned an untyped announcement outcome")
        if (
            outcome.status is PlaybackStatus.FAILED
            and outcome.error_type is PcmAdmissionRejected
        ):
            outcome = replace(
                outcome, status=PlaybackStatus.INTERRUPTED, error=None, error_type=None
            )
        return replace(outcome, audio_source=route.trace.effective_source)

    def _report_outcome(
        self,
        chunk: SpeechChunk,
        route: SpeakerAnnouncementRoute,
        announced_speaker: str,
        outcome: PlaybackOutcome,
    ) -> None:
        try:
            self._app.pipeline_event_handler(
                "speaker-announcement-outcome",
                chunk.generation,
                monotonic(),
                outcome=outcome.status.value,
                underflowed=outcome.underflowed,
                generation_limited=outcome.generation_limited,
                synthesis_ms=outcome.synthesis_ms,
                playback_ms=outcome.playback_ms,
                first_audio_ms=outcome.first_audio_ms,
                cache_source=outcome.cache_source,
                effective_source=outcome.audio_source,
                announced_speaker=announced_speaker,
                chunk_id=route.trace.chunk_id,
                chunk_ordinal=route.trace.chunk_ordinal,
                chunk_characters=route.trace.chunk_characters,
            )
        except Exception as error:
            self._app.error_handler(error)
