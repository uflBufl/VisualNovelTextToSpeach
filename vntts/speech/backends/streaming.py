"""Streaming speech preparation, conditioning, cancellation and playback."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Iterator, Mapping
from contextvars import copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full, Queue
from threading import TIMEOUT_MAX, Event, Lock, Thread
from time import monotonic
from typing import ClassVar, Protocol, TypedDict

import numpy as np
from vntts_artifacts.atomic_io import atomic_output_path

from vntts.application_directories import get_local_data_directory
from vntts.audio.cache import PersistentAudioCache
from vntts.audio.control import playback_pause_context
from vntts.audio.output import (
    AudioOutput,
    StreamingAudioStream,
    playback_error_status,
    resolve_audio_output,
    sanitize_playback_audio,
    stream_underflowed,
)
from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
    ReplayAudioCapture,
    announcement_chunks,
    outcome_for_prepared,
)
from vntts.bounded_cache import BoundedCache
from vntts.document_identity import canonical_document_sha256
from vntts.speaker_announcements import MOSS_ANNOUNCEMENT_INSTRUCTION
from vntts.speech.backends.common import (
    AudioArray,
    Clock,
    PlaybackGuard,
    ProgressCallback,
    _finite_streaming_seconds,
    _read_cached_audio,
    _store_cached_audio,
    _streaming_samples,
    _to_float32_array,
)
from vntts.speech.cache import SpeechCacheKeyFactory, _source_identity
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import (
    normalize_speech_language,
    resolve_generation_profile,
    validate_speed,
    validate_volume,
)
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
    moss_generation_limits,
    normalize_short_trailing_ellipsis,
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
)


class GeneratedChunk(Protocol):
    @property
    def audio(self) -> object: ...


class StreamingModel(Protocol):
    sample_rate: int

    def encode_reference_audio(self, source: str) -> object: ...

    def _ensure_audio_tokenizer(self, *, source: str | None = None) -> None: ...

    def generate(
        self,
        *,
        text: str,
        prompt_audio_codes: object,
        language: str,
        mode: str,
        max_tokens: int,
        stream: bool,
        do_sample: bool,
        streaming_first_chunk_frames: int,
        streaming_interval: float,
        **generation_options: object,
    ) -> Iterator[GeneratedChunk]: ...


class StreamingModelFactory(Protocol):
    def __call__(self, model_name: str, *, lazy: bool) -> StreamingModel: ...


class _StreamingPlaybackResult(TypedDict):
    completed: bool
    error: Exception | None
    underflowed: bool
    first_audio_ms: float | None


def _raise_playback_failure(outcome: object, default_message: str) -> None:
    if not hasattr(outcome, "error") or not hasattr(outcome, "error_type"):
        raise AudioPlaybackError(default_message)
    message = outcome.error or default_message
    error_type = outcome.error_type
    if isinstance(error_type, type) and issubclass(
        error_type, (TTSConfigurationError, TTSSynthesisError)
    ):
        raise error_type(message)
    raise AudioPlaybackError(message)


@dataclass(frozen=True)
class VoiceConditioning:
    voice_key: str
    source: Path | None
    source_identity: str
    conditioning_key: str | None = None
    reference_transcript: str | None = None
    instruction: str | None = None

    @property
    def cache_identity(self) -> str:
        # Fish, Qwen and ZONOS include the reference in their conditioning
        # key. MOSS also needs it for in-memory prompts and generated audio.
        return self.conditioning_key or f"{self.voice_key}:{self.source_identity}"


@dataclass(frozen=True)
class PreparedStreamingSpeech:
    voice_key: str
    prompt_audio_codes: object
    text: str
    cache_key: tuple[str, str, str, int | None, str | None]
    persistent_cache_key: str | None
    max_tokens: int
    max_audio_seconds: float
    cached_audio: AudioArray | None = None
    cache_source: str = "fresh-generation"
    seed: int | None = None
    generation_profile: str = "stable"
    generation_options: tuple[tuple[str, float], ...] = ()
    cache_policy: SynthesisCachePolicy = SynthesisCachePolicy.USE
    instruction: str | None = None


def streaming_options(
    cached_stream_chunk_seconds: float,
    streaming_first_chunk_frames: int,
    streaming_interval: float,
    playback_consumer_join_timeout: float,
) -> tuple[float, int, float, float]:
    cached_seconds = _finite_streaming_seconds(
        cached_stream_chunk_seconds, "cached_stream_chunk_seconds"
    )
    try:
        first_frames = max(1, int(streaming_first_chunk_frames))
    except (TypeError, ValueError, OverflowError) as error:
        raise TTSConfigurationError(
            "streaming_first_chunk_frames must be convertible to an integer"
        ) from error
    interval = max(
        0.08, _finite_streaming_seconds(streaming_interval, "streaming_interval")
    )
    join_timeout = max(
        0.01,
        _finite_streaming_seconds(
            playback_consumer_join_timeout, "playback_consumer_join_timeout"
        ),
    )
    if join_timeout > TIMEOUT_MAX:
        raise TTSConfigurationError(
            "playback_consumer_join_timeout exceeds the thread timeout range"
        )
    return cached_seconds, first_frames, interval, join_timeout


class StreamingVoiceRouterBackend(ABC):
    """Prepare, cache and play a stream of generated speech chunks."""

    name: str
    display_name: str
    narrator_speaker: str
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]]
    capabilities = SpeechBackendCapabilities(
        voice_cloning=True,
        streaming=True,
        concurrent_prepare_and_play=False,
    )

    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        narrator_reference: str | Path | None = None,
        language: object = "English",
        model_name: object = None,
        volume: int | float = 1.0,
        model_factory: StreamingModelFactory | None = None,
        asset_progress: Callable[[str], None] | None = None,
        audio_output: AudioOutput | None = None,
        clock: Clock = monotonic,
        audio_cache_size: int = 32,
        playback_latency: object = "low",
        runtime_directory: str | Path | None = None,
        prompt_cache_directory: str | Path | None = None,
        persistent_audio_cache_directory: str | Path | None = None,
        persistent_audio_cache_max_entries: int | None = None,
        prompt_code_loader: Callable[[Path], object] | None = None,
        prompt_code_saver: Callable[[object, Path], object] | None = None,
        array_evaluator: Callable[[object], object] | None = None,
        cached_stream_chunk_seconds: float = 0.2,
        streaming_first_chunk_frames: int = 4,
        streaming_interval: float = 0.25,
        generation_profile: object = "stable",
        playback_consumer_join_timeout: float = 5.0,
    ) -> None:
        validate_volume(volume)
        (
            self.generation_profile,
            self.generation_options,
        ) = resolve_generation_profile(
            generation_profile,
            profiles=self._generation_profiles,
            backend=self.display_name,
        )
        (
            cached_stream_chunk_seconds,
            streaming_first_chunk_frames,
            streaming_interval,
            playback_consumer_join_timeout,
        ) = streaming_options(
            cached_stream_chunk_seconds,
            streaming_first_chunk_frames,
            streaming_interval,
            playback_consumer_join_timeout,
        )
        self.model_name = self._resolve_model_name(model_name)
        self._mlx: object | None = None
        self.model = self._load_model(model_factory, runtime_directory, asset_progress)
        self.registry = registry
        self.narrator_reference = narrator_reference
        self.language = normalize_speech_language(language)
        self.audio_output = audio_output
        self.clock = clock
        self.playback_latency = playback_latency
        self.sample_rate = int(getattr(self.model, "sample_rate", 48_000))
        self.cached_stream_chunk_samples = _streaming_samples(
            self.sample_rate, cached_stream_chunk_seconds, "cached_stream_chunk_seconds"
        )
        self.prompt_audio_codes: dict[str, object] = {}
        self.prompt_cache_directory = Path(
            prompt_cache_directory
            or get_local_data_directory() / "models" / self.name / "voices"
        ).expanduser()
        self.prompt_code_loader = prompt_code_loader or self._load_prompt_codes
        self.prompt_code_saver = prompt_code_saver or self._save_prompt_codes
        self.array_evaluator = array_evaluator or self._evaluate_array
        self.model_lock = Lock()
        self.playback_lock = Lock()
        self.active_stream_lock = Lock()
        self.active_stream: StreamingAudioStream | None = None
        self.active_generation: Iterator[GeneratedChunk] | None = None
        self.playback_stop = Event()
        self.playback_cancel_requested = Event()
        self.playback_active = False
        self.last_playback_underrun = False
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None
        self.last_playback_ms: float | None = None
        self.last_audio_source: str | None = None
        self.last_generation_limited = False
        self.last_generated_audio: AudioArray | None = None
        self.audio_cache: BoundedCache[
            tuple[str, str, str, int | None, str | None], AudioArray
        ] = BoundedCache(audio_cache_size)
        self.configure_audio_cache(
            persistent_audio_cache_directory, persistent_audio_cache_max_entries
        )
        self.streaming_first_chunk_frames = streaming_first_chunk_frames
        self.streaming_interval = streaming_interval
        self.playback_consumer_join_timeout = playback_consumer_join_timeout
        self.set_volume(volume)
        self.set_speed(1.0)

    def configure_audio_cache(
        self,
        persistent_audio_cache_directory: str | Path | None,
        persistent_audio_cache_max_entries: int | None,
    ) -> None:
        self.persistent_audio_cache = PersistentAudioCache(
            persistent_audio_cache_directory
            or get_local_data_directory() / "audio-cache" / self.name,
            sample_rate=self.sample_rate,
            max_entries=(
                max(64, self.audio_cache.max_entries * 8)
                if persistent_audio_cache_max_entries is None
                else persistent_audio_cache_max_entries
            ),
        )
        self.persistent_cache_keys = SpeechCacheKeyFactory(
            self.persistent_audio_cache,
            backend=self.name,
            model=self.model,
            model_identity=self.model_name,
            sample_rate=self.sample_rate,
        )

    def _load_model(
        self,
        model_factory: StreamingModelFactory | None,
        runtime_directory: str | Path | None,
        asset_progress: Callable[[str], None] | None = None,
    ) -> StreamingModel:
        if model_factory is not None:
            try:
                return model_factory(self.model_name, lazy=False)
            except Exception as error:
                raise TTSConfigurationError(
                    f"{self.display_name} could not load {self.model_name!r}: {error}"
                ) from error

        return self._load_default_model(runtime_directory, asset_progress)

    def _resolve_model_name(self, model_name: object) -> str:
        return str(model_name or self.name)

    def _load_default_model(
        self,
        runtime_directory: str | Path | None,
        asset_progress: Callable[[str], None] | None,
    ) -> StreamingModel:
        raise NotImplementedError(f"{self.display_name} requires a model factory")

    def prepare(self, character: str, text: str) -> object:
        prepared = self.prepare_playback(character, text)
        self.last_synthesis_ms = prepared.synthesis_ms
        self.last_first_audio_ms = prepared.first_audio_ms
        self.last_audio_source = prepared.audio_source
        return prepared.payload

    def prepare_playback(
        self, character: str, text: str, *, instruction: str | None = None
    ) -> PreparedPlayback:
        payload = self._prepare_request(
            SynthesisRequest(
                voice=character,
                text=text,
                generation_profile=self.generation_profile,
                instruction=instruction,
            )
        )
        first_audio_ms = 0.0 if payload.cached_audio is not None else None
        return PreparedPlayback(
            payload,
            first_audio_ms,
            None,
            payload.cache_source,
            f"{self.name}:{payload.cache_source}",
        )

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        """Render PCM without opening an audio device."""
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError(
                f"{self.display_name} received an invalid render request"
            )
        prepared = self._prepare_request(request)
        self.playback_stop.clear()
        return self._render_prepared(prepared, request)

    def _validate_render_request(
        self, request: SynthesisRequest
    ) -> tuple[str, str, dict[str, float], SynthesisCachePolicy]:
        spoken_text = normalize_short_trailing_ellipsis(
            " ".join((request.text or "").split())
        )
        if not spoken_text:
            raise TTSSynthesisError(f"{self.display_name} received empty text")
        profile, generation_options = resolve_generation_profile(
            request.generation_profile,
            profiles=self._generation_profiles,
            backend=self.display_name,
        )
        try:
            cache_policy = SynthesisCachePolicy(request.cache_policy)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Unknown synthesis cache policy {request.cache_policy!r}"
            ) from error
        return spoken_text, profile, generation_options, cache_policy

    def synthesis_key(self, request: SynthesisRequest) -> str:
        spoken_text, profile, options, _policy = self._validate_render_request(request)
        conditioning = self._conditioning_for_request(request)
        return self._persistent_conditioning_key(
            conditioning,
            spoken_text,
            seed=request.seed,
            generation_profile=profile,
            generation_options=options,
        )

    def _generation_limits(self, text: str) -> tuple[int, float]:
        return moss_generation_limits(text)

    def _prepare_request(self, request: SynthesisRequest) -> PreparedStreamingSpeech:
        spoken_text, profile, generation_options, cache_policy = (
            self._validate_render_request(request)
        )
        conditioning = self._conditioning_for_request(request)
        voice_key = conditioning.voice_key
        max_tokens, max_audio_seconds = self._generation_limits(spoken_text)
        cache_key = (
            conditioning.cache_identity,
            spoken_text,
            profile,
            request.seed,
            conditioning.instruction,
        )
        persistent_key = (
            self._persistent_conditioning_key(
                conditioning,
                spoken_text,
                seed=request.seed,
                generation_profile=profile,
                generation_options=generation_options,
            )
            if cache_policy is not SynthesisCachePolicy.BYPASS
            and (
                self.persistent_audio_cache.max_entries > 0
                or self.persistent_audio_cache.store.has_saved_entries()
            )
            else None
        )
        cached_audio, cache_source = _read_cached_audio(
            self.audio_cache,
            self.persistent_audio_cache,
            cache_key,
            persistent_key,
            cache_policy,
        )
        prompt_audio_codes = None
        if cached_audio is None:
            with self.model_lock:
                resolved_voice_key, prompt_audio_codes = (
                    self._resolve_conditioning_prompt(request.voice, conditioning)
                )
            if resolved_voice_key != voice_key:
                raise TTSConfigurationError(
                    f"{self.display_name} resolved inconsistent voice conditioning"
                )
        self.last_audio_source = f"{self.name}:{cache_source}"
        return PreparedStreamingSpeech(
            voice_key,
            prompt_audio_codes,
            spoken_text,
            cache_key,
            persistent_key,
            max_tokens,
            max_audio_seconds,
            cached_audio,
            cache_source,
            request.seed,
            profile,
            tuple(sorted(generation_options.items())),
            cache_policy,
            instruction=conditioning.instruction,
        )

    def _render_prepared(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> SynthesisChunkStream:
        return SynthesisChunkStream(self._render_chunks(prepared, request))

    def _render_chunks(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        started = self.clock()
        first_chunk_ms: float | None = None
        chunks: list[AudioArray] = []
        completion = SynthesisCompletion.COMPLETE
        emitted_samples = 0
        max_samples = max(1, round(self.sample_rate * prepared.max_audio_seconds))
        generation: Iterator[GeneratedChunk] | None = None
        source_chunks: Generator[AudioArray, None, None] | None = None
        cache_source = prepared.cache_source
        self.last_generation_limited = False
        self.last_generated_audio = prepared.cached_audio
        self.last_synthesis_ms = 0.0 if prepared.cached_audio is not None else None
        self.last_first_audio_ms = self.last_synthesis_ms

        def cancelled() -> bool:
            return self.playback_stop.is_set() or request.cancellation_requested()

        def bounded(audio: AudioArray) -> AudioArray | None:
            nonlocal emitted_samples, completion
            remaining = max_samples - emitted_samples
            if remaining <= 0:
                completion = SynthesisCompletion.LIMITED
                return None
            if len(audio) > remaining:
                audio = audio[:remaining]
                completion = SynthesisCompletion.LIMITED
            emitted_samples += len(audio)
            return audio

        def finish(final_completion: SynthesisCompletion) -> SynthesisResult:
            channels = chunks[0].shape[1] if chunks else 1
            pcm = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.empty((0, channels), dtype=np.float32)
            )
            self.last_generation_limited = (
                final_completion is SynthesisCompletion.LIMITED
            )
            self.last_generated_audio = pcm if chunks else None
            if (
                final_completion is SynthesisCompletion.COMPLETE
                and prepared.cached_audio is None
                and prepared.cache_policy is not SynthesisCachePolicy.BYPASS
            ):
                _store_cached_audio(
                    self.audio_cache,
                    self.persistent_audio_cache,
                    prepared.cache_key,
                    prepared.persistent_cache_key,
                    pcm,
                )
            return SynthesisResult(
                pcm=pcm,
                sample_rate=self.sample_rate,
                completion=final_completion,
                limits=SynthesisLimits(
                    max_tokens=prepared.max_tokens,
                    max_audio_seconds=prepared.max_audio_seconds,
                ),
                timing=SynthesisTiming(
                    first_chunk_ms=first_chunk_ms,
                    total_ms=(self.clock() - started) * 1000,
                ),
                diagnostics=SynthesisDiagnostics(
                    backend=self.name,
                    cache_source=cache_source,
                    generation_profile=prepared.generation_profile,
                    seed=prepared.seed,
                    chunk_count=len(chunks),
                    sample_count=len(pcm),
                ),
            )

        try:
            if cancelled():
                return finish(SynthesisCompletion.CANCELLED)
            if prepared.cached_audio is not None:
                source_chunks = self._cached_chunks(prepared.cached_audio)
                first_chunk_ms = 0.0
            else:
                cache_source = "fresh-generation"

                def generated_chunks() -> Generator[AudioArray, None, None]:
                    nonlocal generation, completion
                    with self.model_lock:
                        generation = self._generate(prepared, request)
                        self.active_generation = generation
                        for generated in generation:
                            if getattr(generated, "generation_limited", False) is True:
                                completion = SynthesisCompletion.LIMITED
                            yield self._to_numpy_audio(generated.audio)

                source_chunks = generated_chunks()

            for audio in source_chunks:
                if cancelled():
                    completion = SynthesisCompletion.CANCELLED
                    break
                if not audio.size:
                    continue
                if prepared.cached_audio is None:
                    bounded_audio = bounded(audio)
                    if bounded_audio is None:
                        break
                    audio = bounded_audio
                if first_chunk_ms is None:
                    first_chunk_ms = (self.clock() - started) * 1000
                    self.last_synthesis_ms = first_chunk_ms
                    self.last_first_audio_ms = first_chunk_ms
                chunks.append(audio)
                yield SynthesisChunk(
                    pcm=audio,
                    sample_rate=self.sample_rate,
                    index=len(chunks) - 1,
                    elapsed_ms=(self.clock() - started) * 1000,
                )
                if completion is SynthesisCompletion.LIMITED or cancelled():
                    break

            if cancelled() and completion is SynthesisCompletion.COMPLETE:
                completion = SynthesisCompletion.CANCELLED
            if not chunks and completion is SynthesisCompletion.COMPLETE:
                raise TTSSynthesisError(f"{self.display_name} generated no audio")
            return finish(completion)
        except TTSConfigurationError, TTSSynthesisError:
            raise
        except Exception as error:
            if cancelled():
                return finish(SynthesisCompletion.CANCELLED)
            raise TTSSynthesisError(str(error)) from error
        finally:
            self._close_render_generators(generation, source_chunks)

    def _close_render_generators(
        self,
        generation: Iterator[GeneratedChunk] | None,
        source_chunks: Generator[AudioArray, None, None] | None,
    ) -> None:
        try:
            if generation is not None:
                self._close_active_generation()
        finally:
            # The wrapper owns model_lock even when its frame survives close().
            if source_chunks is not None:
                source_chunks.close()

    def prime(self, character: str) -> bool:
        conditioning = self._resolve_conditioning(character)
        with self.model_lock:
            if conditioning.cache_identity in self.prompt_audio_codes:
                return False
            self._resolve_conditioning_prompt(character, conditioning)
        return True

    @abstractmethod
    def _generate(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> Iterator[GeneratedChunk]: ...

    def speak(
        self, character: str, text: str, *, playback_guard: PlaybackGuard = None
    ) -> bool:
        outcome = self.play_prepared(
            self.prepare_playback(character, text), playback_guard=playback_guard
        )
        if outcome.status is PlaybackStatus.FAILED:
            _raise_playback_failure(outcome, f"{self.display_name} playback failed")
        return bool(outcome.successful)

    def play(self, prepared: object, *, playback_guard: PlaybackGuard = None) -> bool:
        typed = PreparedPlayback(
            prepared,
            0.0 if getattr(prepared, "cached_audio", None) is not None else None,
            0.0 if getattr(prepared, "cached_audio", None) is not None else None,
            getattr(prepared, "cache_source", None),
            f"{self.name}:{getattr(prepared, 'cache_source', 'unknown')}",
        )
        outcome = self.play_prepared(typed, playback_guard=playback_guard)
        self.last_playback_ms = outcome.playback_ms
        self.last_playback_underrun = outcome.underflowed
        self.last_generation_limited = outcome.generation_limited
        self.last_synthesis_ms = outcome.synthesis_ms
        self.last_first_audio_ms = outcome.first_audio_ms
        self.last_audio_source = outcome.audio_source
        if outcome.status is PlaybackStatus.FAILED:
            _raise_playback_failure(outcome, f"{self.display_name} playback failed")
        return bool(outcome.successful)

    def play_prepared(
        self, prepared: PreparedPlayback, *, playback_guard: PlaybackGuard = None
    ) -> PlaybackOutcome:
        if not isinstance(prepared, PreparedPlayback) or not isinstance(
            prepared.payload, PreparedStreamingSpeech
        ):
            raise TTSConfigurationError(
                f"{self.display_name} received invalid prepared speech"
            )
        if playback_guard is not None and not playback_guard():
            return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
        payload = prepared.payload

        with self.playback_lock:
            with self.active_stream_lock:
                previous_stream = self.active_stream
            if previous_stream is not None:
                return outcome_for_prepared(
                    prepared,
                    PlaybackStatus.FAILED,
                    None,
                    error=f"A previous {self.display_name} playback stream did not stop",
                    error_type=AudioPlaybackError,
                )
            if playback_guard is not None and not playback_guard():
                return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
            self.playback_stop.clear()
            self.playback_cancel_requested.clear()
            started = self.clock()
            underflowed = False
            rendered = None
            replay = ReplayAudioCapture(self.sample_rate)
            try:
                self.playback_active = True
                request = SynthesisRequest(
                    voice=payload.voice_key,
                    text=payload.text,
                    seed=payload.seed,
                    generation_profile=payload.generation_profile,
                    cancellation=(
                        None if playback_guard is None else lambda: not playback_guard()
                    ),
                    cache_policy=payload.cache_policy,
                )
                playback_prepared = payload
                if (
                    payload.cached_audio is None
                    and payload.cache_policy is not SynthesisCachePolicy.BYPASS
                ):
                    playback_prepared = replace(
                        payload,
                        cache_policy=SynthesisCachePolicy.BYPASS,
                    )
                rendered = self._render_prepared(playback_prepared, request)
                played, underflowed, first_write_ms = self._play_rendered_stream(
                    rendered,
                    playback_guard,
                    started=started,
                    replay_capture=replay,
                    speaker_announcement=prepared.speaker_announcement,
                )
                if not played:
                    try:
                        result = rendered.result
                    except RuntimeError:
                        result = None
                    resolved = (
                        replace(
                            prepared,
                            synthesis_ms=result.timing.first_chunk_ms,
                            first_audio_ms=first_write_ms,
                            cache_source=result.diagnostics.cache_source,
                            audio_source=(
                                f"{self.name}:{result.diagnostics.cache_source}"
                            ),
                        )
                        if result is not None
                        else replace(prepared, first_audio_ms=first_write_ms)
                    )
                    return outcome_for_prepared(
                        resolved,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        underflowed=underflowed,
                        generation_limited=(
                            result is not None
                            and result.completion is SynthesisCompletion.LIMITED
                        ),
                        first_audio_ms=first_write_ms,
                        replay_audio=replay.finish(False),
                    )
                result = rendered.result
                completed = result.completion is not SynthesisCompletion.CANCELLED
                if (
                    completed
                    and result.completion is SynthesisCompletion.COMPLETE
                    and payload.cached_audio is None
                    and payload.cache_policy is not SynthesisCachePolicy.BYPASS
                ):
                    _store_cached_audio(
                        self.audio_cache,
                        self.persistent_audio_cache,
                        payload.cache_key,
                        payload.persistent_cache_key,
                        result.pcm,
                    )
                resolved = replace(
                    prepared,
                    synthesis_ms=result.timing.first_chunk_ms,
                    first_audio_ms=first_write_ms,
                    cache_source=result.diagnostics.cache_source,
                    audio_source=f"{self.name}:{result.diagnostics.cache_source}",
                )
                return outcome_for_prepared(
                    resolved,
                    (
                        PlaybackStatus.COMPLETED
                        if completed
                        else PlaybackStatus.INTERRUPTED
                    ),
                    (self.clock() - started) * 1000,
                    underflowed=underflowed,
                    generation_limited=(
                        result.completion is SynthesisCompletion.LIMITED
                    ),
                    first_audio_ms=first_write_ms,
                    replay_audio=replay.finish(
                        result.completion is SynthesisCompletion.COMPLETE, result.pcm
                    ),
                )
            except Exception as error:
                with self.active_stream_lock:
                    stream_still_owned = self.active_stream is not None
                explicitly_cancelled = self.playback_cancel_requested.is_set() or (
                    playback_guard is not None and not playback_guard()
                )
                if explicitly_cancelled and not stream_still_owned:
                    return outcome_for_prepared(
                        prepared,
                        PlaybackStatus.INTERRUPTED,
                        (self.clock() - started) * 1000,
                        underflowed=underflowed,
                        replay_audio=replay.finish(False),
                    )
                return outcome_for_prepared(
                    prepared,
                    playback_error_status(error),
                    (self.clock() - started) * 1000,
                    underflowed=underflowed,
                    error=str(error),
                    error_type=type(error),
                    replay_audio=(None if stream_still_owned else replay.finish(False)),
                )
            finally:
                if rendered is not None:
                    rendered.close()
                self._close_active_generation()
                with self.active_stream_lock:
                    self.playback_active = self.active_stream is not None

    def _play_rendered_stream(
        self,
        rendered: SynthesisChunkStream,
        playback_guard: PlaybackGuard,
        *,
        started: float,
        replay_capture: ReplayAudioCapture | None = None,
        speaker_announcement: bool = False,
    ) -> tuple[bool, bool, float | None]:
        chunks = announcement_chunks(rendered) if speaker_announcement else rendered
        try:
            first_chunk = next(chunks)
        except StopIteration:
            return False, False, None

        chunk_queue: Queue[object] = Queue(maxsize=4)
        playback_finished = object()
        playback_result: _StreamingPlaybackResult = {
            "completed": False,
            "error": None,
            "underflowed": False,
            "first_audio_ms": None,
        }
        audio_output = self._resolve_audio_output()
        self._enqueue_stream_chunk(chunk_queue, first_chunk)
        context = copy_context()
        consumer = Thread(
            target=context.run,
            args=(
                self._consume_rendered_chunks,
                audio_output,
                first_chunk,
                chunk_queue,
                playback_finished,
                playback_result,
                playback_guard,
                started,
                replay_capture,
            ),
            name="vntts-moss-playback",
            daemon=True,
        )
        consumer.start()
        render_exhausted = False
        try:
            for chunk in chunks:
                if not self._enqueue_stream_chunk(chunk_queue, chunk):
                    break
            else:
                render_exhausted = True
        finally:
            if not render_exhausted:
                rendered.close()
            if not self.playback_stop.is_set():
                self._enqueue_stream_chunk(chunk_queue, playback_finished)
            pause = playback_pause_context.get()
            wait_clock = monotonic if pause is None else pause.active_time
            deadline = wait_clock() + self.playback_consumer_join_timeout
            while consumer.is_alive() and not self.playback_stop.is_set():
                remaining = deadline - wait_clock()
                if remaining <= 0:
                    break
                consumer.join(timeout=min(0.1, remaining))
            if consumer.is_alive():
                self.playback_stop.set()
                consumer.join(timeout=self.playback_consumer_join_timeout)
                if consumer.is_alive():
                    raise AudioPlaybackError(
                        f"{self.display_name} playback stream ignored cancellation and remains active"
                    )
        error = playback_result["error"]
        if error is not None:
            raise error
        return (
            bool(playback_result["completed"]),
            bool(playback_result["underflowed"]),
            playback_result["first_audio_ms"],
        )

    def _enqueue_stream_chunk(
        self, chunk_queue: Queue[object], value: SynthesisChunk | object
    ) -> bool:
        while not self.playback_stop.is_set():
            try:
                chunk_queue.put(value, timeout=0.1)
                return True
            except Full:
                continue
        return False

    def _consume_rendered_chunks(
        self,
        audio_output: AudioOutput,
        first_chunk: SynthesisChunk,
        chunk_queue: Queue[object],
        playback_finished: object,
        playback_result: _StreamingPlaybackResult,
        playback_guard: PlaybackGuard,
        started: float,
        replay_capture: ReplayAudioCapture | None = None,
    ) -> None:
        try:
            with audio_output.OutputStream(
                samplerate=self.sample_rate,
                channels=first_chunk.pcm.shape[1],
                dtype="float32",
                latency=self.playback_latency,
            ) as stream:
                with self.active_stream_lock:
                    self.active_stream = stream
                wrote_audio = False
                while not self._cancelled(playback_guard):
                    try:
                        item = chunk_queue.get(timeout=0.1)
                    except Empty:
                        continue
                    if item is playback_finished:
                        playback_result["completed"] = wrote_audio
                        break
                    if not isinstance(item, SynthesisChunk):
                        continue
                    if not wrote_audio:
                        playback_result["first_audio_ms"] = (
                            self.clock() - started
                        ) * 1000
                    playback_result["underflowed"] = (
                        bool(self._write_stream_chunk(stream, item.pcm))
                        or playback_result["underflowed"]
                    )
                    if replay_capture is not None:
                        replay_capture.append(item.pcm)
                    wrote_audio = True
            playback_result["underflowed"] = (
                stream_underflowed(stream) or playback_result["underflowed"]
            )
        except Exception as error:
            playback_result["error"] = error
            self.playback_stop.set()
        finally:
            with self.active_stream_lock:
                self.active_stream = None
                self.playback_active = False

    def _resolve_audio_output(self) -> AudioOutput:
        self.audio_output = resolve_audio_output(self.audio_output)
        return self.audio_output

    def warm_up(
        self, *, progress: ProgressCallback | None = None, text: str = "Voice ready."
    ) -> int:
        progress = progress or (lambda _current, _total, _character: None)
        voices = sorted(
            self.registry.unique_voices(),
            key=lambda voice: voice.character.casefold(),
        )
        characters = ["Narrator", *(voice.character for voice in voices)]
        for current, character in enumerate(characters, start=1):
            progress(current, len(characters), character)
            self.prime(character)

        # Compile the MLX generation path before live reading begins. The
        # generated warm-up is cached and never sent to the output device.
        warmup_request = SynthesisRequest(
            voice="Narrator",
            text=text,
            generation_profile=self.generation_profile,
        )
        prepared = self._prepare_request(warmup_request)
        if prepared.cached_audio is None:
            self.playback_stop.clear()
            self._render_prepared(
                replace(prepared, max_tokens=min(128, prepared.max_tokens)),
                warmup_request,
            ).collect()
        return len(characters)

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        self.narrator_reference = (
            voice.references[0] if voice and voice.references else fallback
        )

    def set_volume(self, volume: int | float) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: int | float) -> None:
        self.speed = validate_speed(speed)

    def set_generation_profile(self, profile: object) -> bool:
        profile_name, options = resolve_generation_profile(
            profile, profiles=self._generation_profiles, backend=self.display_name
        )
        if (
            profile_name == self.generation_profile
            and options == self.generation_options
        ):
            return False
        self.generation_profile = profile_name
        self.generation_options = options
        self.audio_cache.clear()
        return True

    def set_live_mode_active(self, active: object) -> bool:
        return bool(active)

    def stop(self) -> bool:
        was_playing = self.playback_active
        self.playback_cancel_requested.set()
        self.playback_stop.set()
        with self.active_stream_lock:
            stream = self.active_stream
        if stream is not None:
            stream.abort()
        self._close_active_generation()
        return was_playing

    def _cancelled(self, playback_guard: PlaybackGuard) -> bool:
        if self.playback_stop.is_set():
            return True
        if playback_guard is not None and not playback_guard():
            self.playback_stop.set()
            return True
        return False

    def _write_stream_chunk(
        self, stream: StreamingAudioStream, audio: AudioArray
    ) -> bool:
        underflowed = stream.write(self._prepare_audio(audio))
        return bool(underflowed)

    @abstractmethod
    def _resolve_conditioning(self, character: str) -> VoiceConditioning: ...

    def _conditioning_for_request(self, request: SynthesisRequest) -> VoiceConditioning:
        conditioning = self._resolve_conditioning(request.voice)
        if self.name == "fish-s2-pro" or (
            self.name == "moss-tts"
            and request.instruction == MOSS_ANNOUNCEMENT_INSTRUCTION
        ):
            return replace(conditioning, instruction=request.instruction)
        if request.instruction is not None:
            raise TTSConfigurationError("Scene instructions require Fish S2 Pro")
        return conditioning

    @abstractmethod
    def _resolve_conditioning_prompt(
        self, character: str, conditioning: VoiceConditioning
    ) -> tuple[str, object]: ...

    def _persistent_conditioning_key(
        self,
        conditioning: VoiceConditioning,
        text: str,
        *,
        seed: int | None = None,
        generation_profile: str | None = None,
        generation_options: Mapping[str, float] | None = None,
    ) -> str:
        assert conditioning.source is not None
        voice_and_text_key = self._persistent_cache_key(
            conditioning.conditioning_key or conditioning.voice_key,
            text,
            conditioning.source,
            source_identity=conditioning.source_identity,
            seed=seed,
            generation_profile=generation_profile,
            generation_options=generation_options,
        )
        if conditioning.instruction is None:
            return voice_and_text_key
        return canonical_document_sha256(
            {
                "synthesis_key": voice_and_text_key,
                "instruction": conditioning.instruction,
            }
        )

    def _persistent_cache_key(
        self,
        voice_key: str,
        text: str,
        source: Path,
        *,
        source_identity: str | None = None,
        seed: int | None = None,
        generation_profile: str | None = None,
        generation_options: Mapping[str, float] | None = None,
    ) -> str:
        profile = generation_profile or self.generation_profile
        options = generation_options or self.generation_options
        seed_identity = {} if seed is None else {"seed": seed}
        max_tokens, max_audio_seconds = self._generation_limits(text)
        return str(
            self.persistent_cache_keys.key(
                voice_key=voice_key,
                source_identity=source_identity
                if source_identity is not None
                else _source_identity(source),
                text=text,
                speed=self.speed,
                language=self.language,
                generation_profile=profile,
                **options,
                **seed_identity,
                max_tokens=max_tokens,
                max_audio_seconds=max_audio_seconds,
                streaming_first_chunk_frames=self.streaming_first_chunk_frames,
                streaming_interval=self.streaming_interval,
            )
        )

    def _cached_chunks(self, audio: AudioArray) -> Generator[AudioArray, None, None]:
        prepared = (
            audio
            if audio.ndim == 2 and audio.shape[1] in {1, 2}
            else self._to_numpy_audio(audio)
        )
        for start in range(0, len(prepared), self.cached_stream_chunk_samples):
            yield prepared[start : start + self.cached_stream_chunk_samples]

    @classmethod
    def _to_numpy_audio(cls, audio: object) -> AudioArray:
        prepared = _to_float32_array(audio).squeeze()
        if prepared.ndim == 1:
            return prepared.reshape(-1, 1)
        if prepared.ndim != 2:
            raise TTSSynthesisError(
                f"{cls.display_name} returned unsupported audio shape {prepared.shape}"
            )
        if prepared.shape[0] in {1, 2} and prepared.shape[1] > 2:
            prepared = prepared.T
        if prepared.shape[1] not in {1, 2}:
            raise TTSSynthesisError(
                f"{cls.display_name} returned unsupported audio shape {prepared.shape}"
            )
        return prepared

    def _prepare_audio(self, audio: AudioArray) -> AudioArray:
        prepared = np.asarray(audio, dtype=np.float32).copy()
        sanitize_playback_audio(prepared, self.volume)
        return prepared

    def _evaluate_array(self, value: object) -> None:
        if self._mlx is not None:
            evaluate = getattr(self._mlx, "eval")
            evaluate(value)

    def _load_prompt_codes(self, path: Path) -> object:
        if self._mlx is None:
            raise RuntimeError("MLX is not available")
        load = getattr(self._mlx, "load")
        values = load(path)
        if not isinstance(values, Mapping):
            raise TypeError("MLX prompt cache did not contain a mapping")
        return values["prompt_audio_codes"]

    def _save_prompt_codes(self, codes: object, path: Path) -> bool:
        if self._mlx is None:
            return False
        with atomic_output_path(path) as temporary_path:
            save_safetensors = getattr(self._mlx, "save_safetensors")
            save_safetensors(
                temporary_path,
                {"prompt_audio_codes": codes},
            )
        return True

    def _close_active_generation(self) -> None:
        generation = self.active_generation
        self.active_generation = None
        close = getattr(generation, "close", None)
        if callable(close):
            try:
                close()
            except RuntimeError, ValueError:
                pass
