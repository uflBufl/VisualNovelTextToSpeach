"""Immutable audio choices shared by Reading, playback and diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias, TypedDict

if TYPE_CHECKING:
    from vntts.audio.playback import PreparedPlayback
    from vntts.generated_audio import (
        AudioEventOmissionDecision,
        LiveFallbackDecision,
        PreparedGeneratedAudio,
    )


@dataclass(frozen=True)
class PreparedSourceAudioPassThrough:
    """A line whose original audio is already being played by the game."""

    line_id: str | None
    text_sha256: str | None
    source_audio_id: str | None = None
    completion_seconds: float | None = None
    completion_source: str | None = None
    completion_deadline: float | None = None


@dataclass(frozen=True)
class AudioRouteTrace:
    generation: int | None
    effective_source: str
    match_result: str
    fallback_reason: str | None
    voice_reference_id: str | None
    line_id: str | None
    artifact_preflight_state: str
    chunk_id: str | None = None
    chunk_ordinal: int | None = None
    chunk_characters: int | None = None
    audio_line_id: str | None = None

    def message(self) -> str:
        values = (
            ("generation", self.generation),
            ("source", self.effective_source),
            ("line", self.line_id),
            ("audio-line", self.audio_line_id),
            ("match", self.match_result),
            ("fallback", self.fallback_reason),
            ("voice-reference", self.voice_reference_id),
            ("artifact-preflight", self.artifact_preflight_state),
            ("chunk", self.chunk_id),
            ("chunk-ordinal", self.chunk_ordinal),
            ("chunk-characters", self.chunk_characters),
        )
        return "Audio route: " + "; ".join(
            f"{key}={value if value is not None else 'none'}" for key, value in values
        )

    def support_details(self) -> AudioRouteDetails:
        return {
            "effective_source": self.effective_source,
            "match_result": self.match_result,
            "fallback_reason": self.fallback_reason,
            "voice_reference_id": self.voice_reference_id,
            "line_id": self.line_id,
            "audio_line_id": self.audio_line_id,
            "artifact_preflight_state": self.artifact_preflight_state,
            "chunk_id": self.chunk_id,
            "chunk_ordinal": self.chunk_ordinal,
            "chunk_characters": self.chunk_characters,
        }

    def support_fields(self) -> AudioRouteSupportFields:
        return {"generation": self.generation, **self.support_details()}


@dataclass(frozen=True)
class SourceAudioRoute:
    prepared: PreparedSourceAudioPassThrough
    trace: AudioRouteTrace
    synthesis_ms: float = 0.0
    first_audio_ms: float | None = None
    cache_source: str | None = None


@dataclass(frozen=True)
class GeneratedAudioRoute:
    prepared: PreparedGeneratedAudio
    trace: AudioRouteTrace
    synthesis_ms: float = 0.0
    first_audio_ms: float | None = None
    cache_source: str | None = "generated-audio"
    source_audio_lead_seconds: float = 0.0
    source_audio_lead_deadline: float | None = None


@dataclass(frozen=True)
class PendingGeneratedAudioRoute:
    line_id: str
    text_sha256: str
    text: str
    synthesis_character: str
    trace: AudioRouteTrace
    synthesis_ms: float = 0.0
    first_audio_ms: float | None = None
    cache_source: str | None = "generation-in-progress"
    source_audio_lead_deadline: float | None = None
    native_audio_events_available: bool = False


@dataclass(frozen=True)
class _LiveRoute:
    """Preparation metrics follow the current audio, even after materialization."""

    prepared: PreparedPlayback
    source_audio_lead_seconds: float = field(default=0.0, kw_only=True)
    source_audio_lead_deadline: float | None = field(default=None, kw_only=True)

    @property
    def synthesis_ms(self) -> float | None:
        return self.prepared.synthesis_ms

    @property
    def first_audio_ms(self) -> float | None:
        return self.prepared.first_audio_ms

    @property
    def cache_source(self) -> str | None:
        return self.prepared.cache_source


@dataclass(frozen=True)
class LiveFallbackRoute(_LiveRoute):
    decision: LiveFallbackDecision
    trace: AudioRouteTrace


@dataclass(frozen=True)
class LiveTTSRoute(_LiveRoute):
    trace: AudioRouteTrace


@dataclass(frozen=True)
class AudioEventOmissionRoute:
    decision: AudioEventOmissionDecision
    trace: AudioRouteTrace
    synthesis_ms: float = 0.0
    first_audio_ms: float | None = None
    cache_source: str | None = "audio-event-omission"


ResolvedPendingRoute = (
    GeneratedAudioRoute | LiveFallbackRoute | LiveTTSRoute | AudioEventOmissionRoute
)
ReadyRoute = SourceAudioRoute | ResolvedPendingRoute
RouteDecision = ReadyRoute | PendingGeneratedAudioRoute
PlaybackGuard: TypeAlias = Callable[[], bool] | None


class AudioRouteDetails(TypedDict):
    effective_source: str
    match_result: str
    fallback_reason: str | None
    voice_reference_id: str | None
    line_id: str | None
    audio_line_id: str | None
    artifact_preflight_state: str
    chunk_id: str | None
    chunk_ordinal: int | None
    chunk_characters: int | None


class AudioRouteSupportFields(AudioRouteDetails):
    generation: int | None


class LiveSpeechRequired(RuntimeError):
    """The selected route needs a live engine that has not been initialized."""

    def __init__(self, trace: AudioRouteTrace) -> None:
        self.trace = trace
        super().__init__(
            "The selected audio route requires live speech: "
            + (trace.fallback_reason or trace.artifact_preflight_state)
        )


def remaining_source_audio_lead(
    route: PendingGeneratedAudioRoute
    | GeneratedAudioRoute
    | LiveFallbackRoute
    | LiveTTSRoute,
    clock: Callable[[], float],
) -> float:
    """A native cue keeps the same deadline through generation and playback."""
    if route.source_audio_lead_deadline is not None:
        return max(0.0, route.source_audio_lead_deadline - clock())
    if isinstance(route, PendingGeneratedAudioRoute):
        return 0.0
    return route.source_audio_lead_seconds
