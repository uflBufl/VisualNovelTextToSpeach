"""Coqui XTTS voice routing and playback."""

from collections.abc import Callable, Generator, Mapping
from time import monotonic
from typing import Protocol

import numpy as np

from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    prepare_playback_payload,
    prepared_playback_from_render,
)
from vntts.speech.backends.common import Clock, PlaybackGuard
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import get_tts_profile
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.voices import CharacterVoiceRegistry


class _XTTSVoiceRouter(Protocol):
    tts: object
    registry: CharacterVoiceRegistry

    def prepare_playback(
        self,
        character: str,
        text: str,
        *,
        synthesis_options: Mapping[str, object] | None,
        cache_policy: SynthesisCachePolicy,
        cancellation: Callable[[], bool],
    ) -> PreparedPlayback: ...

    def play_prepared(
        self, prepared: PreparedPlayback, *, playback_guard: PlaybackGuard
    ) -> PlaybackOutcome: ...


class XTTSVoiceRouterBackend:
    """Compatibility adapter around the existing Coqui voice router."""

    name = "coqui-xtts"
    generation_profile = "configured"
    # Coqui 0.28's synthesizer appends this many zeros after its final sentence.
    trailing_padding_samples = 10_000
    capabilities = SpeechBackendCapabilities(
        voice_cloning=True,
        streaming=False,
        concurrent_prepare_and_play=True,
    )

    def __init__(
        self,
        voice_router: _XTTSVoiceRouter,
        *,
        model_name: str | None = None,
        clock: Clock = monotonic,
    ) -> None:
        self.voice_router = voice_router
        self.model_name = model_name
        self.clock = clock
        sample_rate = getattr(voice_router.tts, "sample_rate", 24_000)
        self.sample_rate = (
            int(sample_rate)
            if isinstance(sample_rate, (int, float))
            and not isinstance(sample_rate, bool)
            else 24_000
        )
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None

    @property
    def registry(self) -> CharacterVoiceRegistry:
        return self.voice_router.registry

    @registry.setter
    def registry(self, registry: CharacterVoiceRegistry) -> None:
        self.voice_router.registry = registry

    def prepare(self, character: str, text: str) -> object:
        return prepare_playback_payload(self, character, text)

    def prepare_playback(self, character: str, text: str) -> PreparedPlayback:
        return prepared_playback_from_render(self, character, text)

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        """Render Coqui/XTTS PCM through the configured voice router."""
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("XTTS received an invalid render request")
        spoken_text = " ".join((request.text or "").split())
        if not spoken_text:
            raise TTSSynthesisError("XTTS received empty text")
        if request.seed is not None:
            raise TTSConfigurationError(
                "XTTS does not expose deterministic seeded generation"
            )
        profile = str(request.generation_profile or "configured").strip().casefold()
        synthesis_options: Mapping[str, object] | None = None
        if profile != self.generation_profile:
            synthesis_options = get_tts_profile(profile)
        try:
            cache_policy = SynthesisCachePolicy(request.cache_policy)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Unknown synthesis cache policy {request.cache_policy!r}"
            ) from error
        return SynthesisChunkStream(
            self._render_chunks(
                request,
                spoken_text,
                profile,
                synthesis_options,
                cache_policy,
            )
        )

    def _render_chunks(
        self,
        request: SynthesisRequest,
        spoken_text: str,
        profile: str,
        synthesis_options: Mapping[str, object] | None,
        cache_policy: SynthesisCachePolicy,
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        started = self.clock()
        prepared = self.voice_router.prepare_playback(
            request.voice,
            spoken_text,
            synthesis_options=synthesis_options,
            cache_policy=cache_policy,
            cancellation=request.cancellation_requested,
        )
        elapsed_ms = (self.clock() - started) * 1000
        cancelled = bool(
            request.cancellation_requested() or not prepared.generation_completed
        )
        completion = (
            SynthesisCompletion.CANCELLED if cancelled else SynthesisCompletion.COMPLETE
        )
        pcm = (
            np.asarray(prepared.payload, dtype=np.float32).squeeze().reshape(-1, 1)
            if not cancelled
            else np.empty((0, 1), dtype=np.float32)
        )
        padding = self.trailing_padding_samples
        if len(pcm) > padding and not np.any(pcm[-padding:]):
            pcm = pcm[:-padding]
        cache_source = str(prepared.cache_source or "fresh-generation")
        first_chunk_ms = prepared.synthesis_ms
        self.last_synthesis_ms = first_chunk_ms
        self.last_first_audio_ms = first_chunk_ms if pcm.size else None
        if pcm.size:
            yield SynthesisChunk(
                pcm=pcm,
                sample_rate=self.sample_rate,
                index=0,
                elapsed_ms=elapsed_ms,
            )
        return SynthesisResult(
            pcm=pcm,
            sample_rate=self.sample_rate,
            completion=completion,
            limits=SynthesisLimits(max_tokens=None, max_audio_seconds=None),
            timing=SynthesisTiming(
                first_chunk_ms=self.last_first_audio_ms,
                total_ms=elapsed_ms,
            ),
            diagnostics=SynthesisDiagnostics(
                backend=self.name,
                cache_source=cache_source,
                generation_profile=profile,
                seed=None,
                chunk_count=1 if pcm.size else 0,
                sample_count=len(pcm),
            ),
        )

    def speak(
        self, character: str, text: str, *, playback_guard: PlaybackGuard = None
    ) -> bool:
        outcome = self.play_prepared(
            self.prepare_playback(character, text), playback_guard=playback_guard
        )
        if outcome.status is PlaybackStatus.FAILED:
            raise AudioPlaybackError(outcome.error or "XTTS playback failed")
        return bool(outcome.successful)

    def play(self, prepared: object, *, playback_guard: PlaybackGuard = None) -> bool:
        typed = PreparedPlayback(
            prepared,
            self.last_synthesis_ms,
            self.last_first_audio_ms,
            getattr(self.voice_router.tts, "last_cache_source", None),
            f"live:{self.name}",
        )
        outcome = self.play_prepared(typed, playback_guard=playback_guard)
        if outcome.status is PlaybackStatus.FAILED:
            raise AudioPlaybackError(outcome.error or "XTTS playback failed")
        return bool(outcome.successful)

    def play_prepared(
        self, prepared: PreparedPlayback, *, playback_guard: PlaybackGuard = None
    ) -> PlaybackOutcome:
        return self.voice_router.play_prepared(prepared, playback_guard=playback_guard)

    def stop(self) -> bool:
        stop = getattr(self.voice_router.tts, "stop", None)
        return bool(stop()) if callable(stop) else False

    @property
    def last_playback_underrun(self) -> bool:
        return bool(getattr(self.voice_router.tts, "last_playback_underrun", False))
