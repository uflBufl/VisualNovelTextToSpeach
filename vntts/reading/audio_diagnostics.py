"""Audio source labels and diagnostics for reading and playback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from time import monotonic
from typing import TYPE_CHECKING, Protocol

from vntts.audio.playback import PlaybackOutcome, PreparedPlayback, SilentPlayback
from vntts.generated_audio import PreparedGeneratedAudio
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import (
    AudioEventOmissionRoute,
    AudioRouteTrace,
    GeneratedAudioRoute,
    LiveFallbackRoute,
    LiveTTSRoute,
    PendingGeneratedAudioRoute,
    PreparedSourceAudioPassThrough,
    RouteDecision,
    SourceAudioRoute,
)
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import SpeechChunk
from vntts.speech.backends.streaming import PreparedStreamingSpeech
from vntts.voices import normalize_character_name

if TYPE_CHECKING:
    from vntts.controller import AppController


class DiagnosticRouteMetrics(Protocol):
    @property
    def synthesis_ms(self) -> float | None: ...

    @property
    def playback_ms(self) -> float | None: ...

    @property
    def first_audio_ms(self) -> float | None: ...

    @property
    def cache_source(self) -> str | None: ...

    @property
    def audio_source(self) -> str | None: ...


@dataclass(frozen=True)
class _RouteDiagnosticMetrics:
    synthesis_ms: float | None
    playback_ms: float | None
    first_audio_ms: float | None
    cache_source: str | None
    audio_source: str | None


def diagnostic_route_metrics(value: object) -> DiagnosticRouteMetrics | None:
    if isinstance(
        value,
        (RouteDecision, PreparedPlayback),
    ):
        trace = getattr(value, "trace", None)
        return _RouteDiagnosticMetrics(
            synthesis_ms=value.synthesis_ms,
            playback_ms=getattr(value, "playback_ms", None),
            first_audio_ms=value.first_audio_ms,
            cache_source=value.cache_source,
            audio_source=(
                value.audio_source
                if isinstance(value, PreparedPlayback)
                else trace.effective_source
                if isinstance(trace, AudioRouteTrace)
                else None
            ),
        )
    return None


class ReadingAudioDiagnostics:
    """Describe a decision without changing story matching or choosing another route."""

    def __init__(self, app: AppController) -> None:
        self._app = app

    def publish(
        self, chunk: SpeechChunk, prepared: object, *, cancelled: Callable[[], bool]
    ) -> str | None:
        app = self._app
        trace = self.build_trace(chunk, prepared)
        source = self.describe_source(prepared)
        if cancelled():
            return None
        app.last_audio_source_description = source
        app.last_audio_route_trace = trace
        try:
            app.route_trace_handler(trace)
        except Exception as error:
            app.error_handler(error)
        self._record_pipeline_route(chunk, trace)
        app.navigation.publish_status()
        return source

    def describe_source(self, prepared: object) -> str:
        app = self._app
        if isinstance(prepared, AudioEventOmissionRoute):
            return "Authorized silent audio event omission"
        if isinstance(prepared, PendingGeneratedAudioRoute):
            return f"Waiting for prepared audio (line {prepared.line_id})"
        if (
            isinstance(prepared, (GeneratedAudioRoute, LiveFallbackRoute, LiveTTSRoute))
            and prepared.source_audio_lead_seconds > 0
        ):
            following = self.describe_source(
                replace(prepared, source_audio_lead_seconds=0.0)
            )
            return (
                f"Original game cue ({prepared.source_audio_lead_seconds:.2f}s including post-roll), "
                f"then {following}"
            )
        if isinstance(prepared, LiveFallbackRoute) and not isinstance(
            prepared.prepared.payload, SilentPlayback
        ):
            return (
                "Authorized live fallback "
                f"({prepared.decision.provider}/{prepared.decision.model})"
            )
        if isinstance(
            prepared,
            (SourceAudioRoute, GeneratedAudioRoute, LiveFallbackRoute, LiveTTSRoute),
        ):
            prepared = prepared.prepared
        if isinstance(prepared, PreparedPlayback):
            prepared = prepared.payload
        if isinstance(prepared, SilentPlayback):
            return "No spoken text"
        if isinstance(prepared, PreparedSourceAudioPassThrough):
            completion = (
                f", completion {prepared.completion_seconds:.2f}s"
                if prepared.completion_seconds is not None
                else ", completion unavailable"
            )
            return f"Original game audio (line {prepared.line_id}{completion})"
        if isinstance(prepared, PreparedGeneratedAudio):
            identity = prepared.recorded_voice
            source = (
                f"source voice: {identity['source_character']}"
                + (
                    f"; voice ID: {identity['speaker']}"
                    if identity["speaker"] != identity["source_character"]
                    else ""
                )
                if identity is not None
                else "source voice: unknown (not recorded)"
            )
            return (
                f"Generated audio (line {prepared.line_id})\n"
                f"Recorded with: {prepared.provider or 'engine not recorded'}; "
                f"model: {prepared.model or 'not recorded'}; "
                f"voice role: {prepared.voice_character or 'not recorded'}; {source}"
            )
        if isinstance(prepared, PreparedStreamingSpeech):
            source = {
                "fresh-generation": "fresh generation",
                "memory-cache": "memory cache",
                "persistent-cache": "persistent cache",
            }.get(prepared.cache_source, prepared.cache_source)
            return f"MOSS {source} (voice {prepared.voice_key})"
        backend = (
            app.speech_backend.live_backend
            if isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
            else app.speech_backend
        )
        name = getattr(backend, "name", app.settings.speech_backend)
        return f"Live TTS ({name})"

    def _record_pipeline_route(
        self, chunk: SpeechChunk, trace: AudioRouteTrace
    ) -> None:
        app = self._app
        occurred_at = monotonic()
        try:
            app.pipeline_event_handler(
                "route-decision",
                chunk.generation,
                occurred_at,
                effective_source=trace.effective_source,
                match_result=trace.match_result,
                fallback_reason=trace.fallback_reason,
                line_id=trace.line_id,
                audio_line_id=trace.audio_line_id,
                artifact_preflight_state=trace.artifact_preflight_state,
                chunk_id=trace.chunk_id,
                chunk_ordinal=trace.chunk_ordinal,
                chunk_characters=trace.chunk_characters,
            )
            app.pipeline_event_handler(
                "voice-resolution",
                chunk.generation,
                occurred_at,
                voice_reference_id=trace.voice_reference_id,
                chunk_id=trace.chunk_id,
                chunk_ordinal=trace.chunk_ordinal,
                chunk_characters=trace.chunk_characters,
            )
        except Exception as error:
            app.error_handler(error)

    def report_playback(
        self,
        chunk: SpeechChunk,
        outcome: PlaybackOutcome,
        source_audio_lead_ms: int | None,
    ) -> None:
        playback_telemetry = {
            "outcome": outcome.status.value,
            "underflowed": outcome.underflowed,
            "generation_limited": outcome.generation_limited,
            "synthesis_ms": outcome.synthesis_ms,
            "playback_ms": outcome.playback_ms,
            "first_audio_ms": outcome.first_audio_ms,
            "onset_provenance": (
                outcome.onset_provenance
                if outcome.first_audio_at is not None
                else "estimated"
                if outcome.first_audio_ms is not None
                else "unobserved"
            ),
            "end_provenance": outcome.end_provenance,
            "measurement": "software-output; physical-onset-unobserved",
            "cache_source": outcome.cache_source,
            "effective_source": outcome.audio_source,
            "source_audio_lead_ms": source_audio_lead_ms,
            "chunk_id": chunk.chunk_id,
            "chunk_ordinal": chunk.ordinal,
            "chunk_characters": len(chunk.text),
        }
        try:
            self._app.pipeline_event_handler(
                "playback-completion",
                chunk.generation,
                monotonic(),
                **playback_telemetry,
                source_sample_rate=outcome.source_sample_rate,
                playback_sample_rate=outcome.playback_sample_rate,
                sample_count=outcome.sample_count,
                expected_playback_ms=outcome.expected_playback_ms,
            )
            self._app.pipeline_event_handler(
                "playback-outcome",
                chunk.generation,
                monotonic(),
                **playback_telemetry,
            )
        except Exception as error:
            self._app.error_handler(error)

    def build_trace(self, chunk: SpeechChunk, prepared: object) -> AudioRouteTrace:
        route = prepared.trace if isinstance(prepared, RouteDecision) else None
        if route is None:
            line, match_result = self._resolve_trace_line(chunk)
            if not isinstance(prepared, PreparedPlayback):
                raise TypeError("Speech backend returned an untyped prepared payload")
            effective_source = prepared.audio_source
            if self._app.settings.audio_source_policy == "live-tts-only":
                fallback_reason = "policy-live-tts-only"
                artifact_state = "not-requested-live-tts-policy"
            elif not self._app.settings.story_index:
                fallback_reason = "story-index-not-configured"
                artifact_state = "story-index-not-configured"
            else:
                fallback_reason = "audio-route-wrapper-unavailable"
                artifact_state = "audio-artifact-unavailable"
            route = AudioRouteTrace(
                None,
                effective_source,
                match_result,
                fallback_reason,
                None,
                line.line_id if line is not None else None,
                artifact_state,
            )
        prepared_payload = (
            None
            if isinstance(
                prepared, (PendingGeneratedAudioRoute, AudioEventOmissionRoute)
            )
            else prepared.prepared
            if isinstance(
                prepared,
                (
                    SourceAudioRoute,
                    GeneratedAudioRoute,
                    LiveFallbackRoute,
                    LiveTTSRoute,
                ),
            )
            else prepared
        )
        if isinstance(prepared_payload, PreparedPlayback):
            prepared_payload = prepared_payload.payload
        voice_reference_id = (
            None
            if prepared_payload is None
            or isinstance(
                prepared_payload,
                (PreparedGeneratedAudio, PreparedSourceAudioPassThrough),
            )
            else self.voice_reference_identifier(chunk.character, prepared_payload)
        )
        return replace(
            route,
            generation=chunk.generation,
            voice_reference_id=voice_reference_id,
            chunk_id=chunk.chunk_id,
            chunk_ordinal=chunk.ordinal,
            chunk_characters=len(chunk.text),
        )

    def _resolve_trace_line(
        self, chunk: SpeechChunk
    ) -> tuple[ChapterDialogue | None, str]:
        matcher = self._app.dialogue_matcher
        if isinstance(matcher, DialogueMatcher):
            return matcher.matching_snapshot().resolve_exact_with_result(
                chunk.character, chunk.text, update_context=False
            )
        resolve = getattr(matcher, "resolve_exact_with_result", None)
        if callable(resolve):
            resolved = resolve(chunk.character, chunk.text)
            if (
                isinstance(resolved, tuple)
                and len(resolved) == 2
                and (resolved[0] is None or isinstance(resolved[0], ChapterDialogue))
                and isinstance(resolved[1], str)
            ):
                return resolved[0], resolved[1]
        line = matcher.resolve_exact(
            chunk.character,
            chunk.text,
        )
        return line, "exact" if line is not None else "no-match"

    def voice_reference_identifier(
        self, character: str, prepared: object
    ) -> str | None:
        app = self._app
        resolved = getattr(prepared, "voice_reference_id", None)
        if isinstance(resolved, str):
            return resolved
        voice_key = str(getattr(prepared, "voice_key", "")).strip()
        registry = getattr(app.voice_router, "registry", None)
        voice = registry.resolve(character) if registry is not None else None
        if voice is not None and voice.references:
            key = voice_key or normalize_character_name(voice.character)
            return f"voice:{key}:reference-1"
        live_backend = (
            app.speech_backend.live_backend
            if isinstance(app.speech_backend, GeneratedAudioFallbackBackend)
            else app.speech_backend
        )
        if (
            voice is None
            and voice_key == "narrator"
            and getattr(live_backend, "name", None) == "moss-tts"
            and getattr(live_backend, "narrator_reference", None)
        ):
            return "voice:narrator:reference-1"
        narrator = normalize_character_name(character) in {"", "narrator"}
        if voice is None and narrator and app.settings.tts_speaker_wav:
            return f"voice:{voice_key or 'narrator'}:reference-1"
        if voice_key:
            return f"voice:{voice_key}:built-in"
        if voice is not None:
            return f"speaker:{voice.speaker}"
        narrator_speaker = getattr(app.voice_router, "narrator_speaker", None)
        return f"speaker:{narrator_speaker}" if narrator_speaker else None
