"""Pocket TTS voice routing and incremental PCM generation."""

from collections.abc import Callable, Generator, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from typing import Protocol, TypeGuard

import numpy as np
from vntts_artifacts.atomic_io import atomic_output_path

from vntts.application_directories import get_local_data_directory
from vntts.audio.cache import PersistentAudioCache
from vntts.audio.observer import playback_preparation_context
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
    prepare_playback_payload,
)
from vntts.bounded_cache import BoundedCache
from vntts.speech.backends.common import (
    AudioArray,
    Clock,
    PlaybackGuard,
    ProgressCallback,
    VoicePrompt,
    _finite_streaming_seconds,
    _read_cached_audio,
    _store_cached_audio,
    _streaming_samples,
    _to_float32_array,
)
from vntts.speech.backends.pocket.voices import (
    PocketVoiceSource,
    pocket_narrator_reference,
    resolve_pocket_voice_source,
)
from vntts.speech.cache import (
    SpeechCacheKeyFactory,
    _source_identity,
    resolved_file_identity,
    voice_artifact_cache_path,
)
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import validate_speed, validate_volume
from vntts.speech.runtime.activation import activate_backend_runtime
from vntts.speech.synthesis import (
    CancellationSignal,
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
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    pocket_tts_preset_voices,
)


class _PocketTTSModel(Protocol):
    sample_rate: int

    def get_state_for_audio_prompt(self, source: str) -> object: ...

    def generate_audio_stream(
        self, state: object, text: str, *, stop: CancellationSignal
    ) -> Iterator[object]: ...


class _PocketTTSModelFactory(Protocol):
    def __call__(self) -> _PocketTTSModel: ...


class _WritableCancellationSignal(CancellationSignal, Protocol):
    def set(self) -> None: ...


def _is_writable_cancellation_signal(
    value: object,
) -> TypeGuard[_WritableCancellationSignal]:
    return callable(getattr(value, "is_set", None)) and callable(
        getattr(value, "set", None)
    )


@dataclass(frozen=True)
class PocketTTSPreparedSpeech:
    voice_key: str
    voice_state: object
    text: str
    cache_key: tuple[str, str, str]
    persistent_cache_key: str | None
    cached_audio: AudioArray | None = None
    cache_source: str = "fresh-generation"
    generation_profile: str = "default"
    cache_policy: SynthesisCachePolicy = SynthesisCachePolicy.USE
    voice_reference_id: str | None = None


class PocketTTSVoiceRouterBackend:
    """Experimental CPU voice cloning with first-chunk streaming playback."""

    name = "pocket-tts"
    _narrator_voice: CharacterVoice | None = None
    generation_profile = "default"
    capabilities = SpeechBackendCapabilities(
        voice_cloning=True,
        streaming=True,
        # Voice-state preparation and streaming use the same model instance.
        concurrent_prepare_and_play=False,
    )

    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        narrator_reference: str | Path | None = None,
        model_name: object = None,
        volume: int | float = 1.0,
        model_factory: _PocketTTSModelFactory | None = None,
        state_exporter: Callable[[object, Path], object] | None = None,
        audio_output: AudioOutput | None = None,
        clock: Clock = monotonic,
        audio_cache_size: int = 32,
        playback_latency: object = "low",
        runtime_directory: str | Path | None = None,
        voice_state_cache_directory: str | Path | None = None,
        persistent_audio_cache_directory: str | Path | None = None,
        persistent_audio_cache_max_entries: int | None = None,
        cached_stream_chunk_seconds: float = 0.2,
        stream_prefill_seconds: float = 0.25,
    ) -> None:
        validate_volume(volume)
        cached_stream_chunk_seconds = _finite_streaming_seconds(
            cached_stream_chunk_seconds, "cached_stream_chunk_seconds"
        )
        stream_prefill_seconds = _finite_streaming_seconds(
            stream_prefill_seconds, "stream_prefill_seconds"
        )
        from vntts.speech.backends.pocket.model import (
            POCKET_DEFAULT_MODEL,
            normalize_pocket_model_name,
        )

        selected_model = normalize_pocket_model_name(model_name)
        self.model_name = (
            self.name if selected_model == POCKET_DEFAULT_MODEL else selected_model
        )
        prepared_presets: dict[str, Path] = {}
        if model_factory is None:
            runtime_site_packages = activate_pocket_tts_runtime(runtime_directory)
            try:
                from pocket_tts import TTSModel, export_model_state
            except ImportError as error:
                raise TTSConfigurationError(
                    "Pocket TTS could not be imported from "
                    f"{runtime_site_packages}. Reinstall it with "
                    "`uv sync --project backends/pocket-tts`."
                ) from error
            from vntts.speech.backends.pocket.model import (
                load_prepared_pocket_model,
                verify_pocket_runtime_version,
            )

            verify_pocket_runtime_version()
            model, prepared_presets = load_prepared_pocket_model(
                TTSModel.load_model,
                explicit_runtime=runtime_directory is not None,
                model_name=selected_model,
            )
            state_exporter = export_model_state
        else:
            model = model_factory()
        self.model = model
        self._prepared_presets = prepared_presets
        self._model_identity = None
        if prepared_presets:
            from vntts.speech.backends.pocket.model import (
                MODEL_REVISION,
                PUBLIC_REVISION,
            )

            revision = (
                MODEL_REVISION
                if getattr(self.model, "has_voice_cloning", False)
                else PUBLIC_REVISION
            )
            identity = (
                "english" if selected_model == POCKET_DEFAULT_MODEL else selected_model
            )
            self._model_identity = f"pocket-tts:{identity}:{revision}"
        elif selected_model != POCKET_DEFAULT_MODEL:
            self._model_identity = (
                f"pocket-tts:{selected_model}:"
                f"{type(model).__module__}.{type(model).__qualname__}"
            )
        self.registry = registry
        self.narrator_speaker = "Pocket TTS default"
        self.narrator_reference = narrator_reference or "alba"
        self.state_exporter = state_exporter
        self.audio_output = audio_output
        self.clock = clock
        self.playback_latency = playback_latency
        self.sample_rate = int(self.model.sample_rate)
        self.cached_stream_chunk_samples = _streaming_samples(
            self.sample_rate, cached_stream_chunk_seconds, "cached_stream_chunk_seconds"
        )
        self.stream_prefill_samples = _streaming_samples(
            self.sample_rate, stream_prefill_seconds, "stream_prefill_seconds"
        )
        self.voice_states: dict[tuple[str, str], object] = {}
        self.voice_state_cache_directory = Path(
            voice_state_cache_directory
            or get_local_data_directory() / "models" / "pocket-tts" / "voices"
        ).expanduser()
        self.model_lock = Lock()
        self.playback_lock = Lock()
        self.active_stream_lock = Lock()
        self.active_stream: StreamingAudioStream | None = None
        self.active_generation_cancel: _WritableCancellationSignal | None = None
        self.playback_stop = Event()
        self.playback_active = False
        self.last_playback_underrun = False
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None
        self.last_playback_ms: float | None = None
        self.audio_cache: BoundedCache[tuple[str, str, str], AudioArray] = BoundedCache(
            audio_cache_size
        )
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
            sample_rate=self.sample_rate,
            model_identity=self._model_identity,
        )
        self.set_volume(volume)
        self.set_speed(1.0)

    def prepare(self, character: str, text: str) -> object:
        return prepare_playback_payload(self, character, text)

    def prepare_playback(self, character: str, text: str) -> PreparedPlayback:
        return self._prepare_playback(character, text)

    def prepare_playback_with_voice(
        self, character: str, text: str, voice: CharacterVoice
    ) -> PreparedPlayback:
        source = resolve_pocket_voice_source(
            self.registry,
            self.narrator_reference,
            character,
            voice=voice,
            narrator_voice=self._narrator_voice,
        )
        return self._prepare_playback(character, text, source=source)

    def _prepare_playback(
        self, character: str, text: str, *, source: PocketVoiceSource | None = None
    ) -> PreparedPlayback:
        payload = self._prepare_request(
            SynthesisRequest(
                voice=character,
                text=text,
                generation_profile=self.generation_profile,
            ),
            source=source,
        )
        first_audio_ms = 0.0 if payload.cached_audio is not None else None
        return PreparedPlayback(
            payload,
            first_audio_ms,
            None,
            payload.cache_source,
            f"live:{self.name}",
        )

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        """Render Pocket TTS PCM without opening an audio device."""
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError("Pocket TTS received an invalid render request")
        prepared = self._prepare_request(request)
        self.playback_stop.clear()
        return self._render_prepared(prepared, request)

    def render_with_voice_source(
        self, request: SynthesisRequest, voice_source: PocketVoiceSource
    ) -> SynthesisChunkStream:
        prepared = self._prepare_request(request, source=voice_source)
        self.playback_stop.clear()
        return self._render_prepared(prepared, request)

    def _validate_render_request(
        self, request: SynthesisRequest
    ) -> tuple[str, str, SynthesisCachePolicy]:
        spoken_text = " ".join((request.text or "").split())
        if not spoken_text:
            raise TTSSynthesisError("Pocket TTS received empty text")
        profile = str(request.generation_profile or "default").strip().casefold()
        if profile != self.generation_profile:
            raise TTSConfigurationError(
                "Pocket TTS supports only the 'default' generation profile"
            )
        if request.seed is not None:
            raise TTSConfigurationError(
                "Pocket TTS does not expose deterministic seeded generation"
            )
        try:
            cache_policy = SynthesisCachePolicy(request.cache_policy)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Unknown synthesis cache policy {request.cache_policy!r}"
            ) from error
        return spoken_text, profile, cache_policy

    def synthesis_key(self, request: SynthesisRequest) -> str:
        spoken_text, _profile, _policy = self._validate_render_request(request)
        prompt = self._voice_prompt(self._resolve_voice_source(request.voice))
        return prompt.audio_key(self.persistent_cache_keys, spoken_text, self.speed)

    @staticmethod
    def _voice_prompt(source: PocketVoiceSource) -> VoicePrompt:
        reference = source.source
        if source.resolved_path is not None:
            identity = resolved_file_identity(source.resolved_path)
        elif isinstance(reference, str) and reference in pocket_tts_preset_voices:
            identity = reference
        else:
            identity = _source_identity(reference)
        return VoicePrompt(source.voice_key, reference, identity)

    def _prepare_request(
        self, request: SynthesisRequest, *, source: PocketVoiceSource | None = None
    ) -> PocketTTSPreparedSpeech:
        spoken_text, profile, cache_policy = self._validate_render_request(request)
        source = source or self._resolve_voice_source(request.voice)
        prompt = self._voice_prompt(source)
        cache_key = (*prompt.state_key, spoken_text)
        persistent_key = (
            prompt.audio_key(self.persistent_cache_keys, spoken_text, self.speed)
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
        voice_state = None
        if cached_audio is None:
            with self.model_lock:
                voice_state = self._resolve_voice_state(prompt)
        return PocketTTSPreparedSpeech(
            prompt.voice_key,
            voice_state,
            spoken_text,
            cache_key,
            persistent_key,
            cached_audio,
            cache_source,
            profile,
            cache_policy,
            source.identifier,
        )

    def _render_prepared(
        self, prepared: PocketTTSPreparedSpeech, request: SynthesisRequest
    ) -> SynthesisChunkStream:
        return SynthesisChunkStream(self._render_chunks(prepared, request))

    def _render_chunks(
        self, prepared: PocketTTSPreparedSpeech, request: SynthesisRequest
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        started = self.clock()
        first_chunk_ms: float | None = None
        chunks: list[AudioArray] = []
        completion = SynthesisCompletion.COMPLETE
        render_finished = False
        generation_cancel: _WritableCancellationSignal = (
            request.cancellation
            if _is_writable_cancellation_signal(request.cancellation)
            else Event()
        )
        source_chunks: Iterator[object] = iter(())
        self.active_generation_cancel = generation_cancel
        self.last_synthesis_ms = 0.0 if prepared.cached_audio is not None else None
        self.last_first_audio_ms = self.last_synthesis_ms

        def cancelled() -> bool:
            return (
                generation_cancel.is_set()
                or self.playback_stop.is_set()
                or request.cancellation_requested()
            )

        def finish(final_completion: SynthesisCompletion) -> SynthesisResult:
            pcm = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.empty((0, 1), dtype=np.float32)
            )
            if (
                final_completion is SynthesisCompletion.COMPLETE
                and prepared.cached_audio is None
                and prepared.cache_policy is not SynthesisCachePolicy.BYPASS
            ):
                cached_audio = pcm.reshape(-1)
                _store_cached_audio(
                    self.audio_cache,
                    self.persistent_audio_cache,
                    prepared.cache_key,
                    prepared.persistent_cache_key,
                    cached_audio,
                )
            return SynthesisResult(
                pcm=pcm,
                sample_rate=self.sample_rate,
                completion=final_completion,
                limits=SynthesisLimits(
                    max_tokens=None,
                    max_audio_seconds=None,
                ),
                timing=SynthesisTiming(
                    first_chunk_ms=first_chunk_ms,
                    total_ms=(self.clock() - started) * 1000,
                ),
                diagnostics=SynthesisDiagnostics(
                    backend=self.name,
                    cache_source=prepared.cache_source,
                    generation_profile=prepared.generation_profile,
                    seed=None,
                    chunk_count=len(chunks),
                    sample_count=len(pcm),
                ),
            )

        try:
            if prepared.cached_audio is not None:
                source_chunks = self._cached_chunks(prepared.cached_audio)
                first_chunk_ms = 0.0
            else:

                def generated_chunks() -> Iterator[object]:
                    with self.model_lock:
                        report_preparation = playback_preparation_context.get()
                        if report_preparation is not None:
                            report_preparation("generating-first-chunk")
                        yield from self.model.generate_audio_stream(
                            prepared.voice_state,
                            prepared.text,
                            stop=generation_cancel,
                        )

                source_chunks = generated_chunks()

            for raw in source_chunks:
                if cancelled():
                    generation_cancel.set()
                    completion = SynthesisCompletion.CANCELLED
                    continue
                audio = self._to_numpy(raw).reshape(-1, 1)
                if not audio.size:
                    continue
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
            if cancelled() and completion is SynthesisCompletion.COMPLETE:
                generation_cancel.set()
                completion = SynthesisCompletion.CANCELLED
            if not chunks and completion is SynthesisCompletion.COMPLETE:
                raise TTSSynthesisError("Pocket TTS generated no audio")
            result = finish(completion)
            render_finished = True
            return result
        except TTSConfigurationError, TTSSynthesisError:
            raise
        except Exception as error:
            if cancelled():
                generation_cancel.set()
                result = finish(SynthesisCompletion.CANCELLED)
                render_finished = True
                return result
            raise TTSSynthesisError(str(error)) from error
        finally:
            if not render_finished:
                generation_cancel.set()
                # Let the SDK join its decoder before another render takes the model lock.
                with suppress(Exception):
                    for _ in source_chunks:
                        pass
            if self.active_generation_cancel is generation_cancel:
                self.active_generation_cancel = None

    def prime(self, character: str) -> bool:
        prompt = self._voice_prompt(self._resolve_voice_source(character))
        with self.model_lock:
            if prompt.state_key in self.voice_states:
                return False
            self._resolve_voice_state(prompt)
        return True

    def speak(
        self, character: str, text: str, *, playback_guard: PlaybackGuard = None
    ) -> bool:
        outcome = self.play_prepared(
            self.prepare_playback(character, text), playback_guard=playback_guard
        )
        if outcome.status is PlaybackStatus.FAILED:
            raise AudioPlaybackError(outcome.error or "Pocket TTS playback failed")
        return bool(outcome.successful)

    def play(self, prepared: object, *, playback_guard: PlaybackGuard = None) -> bool:
        typed = PreparedPlayback(
            prepared,
            0.0 if getattr(prepared, "cached_audio", None) is not None else None,
            0.0 if getattr(prepared, "cached_audio", None) is not None else None,
            getattr(prepared, "cache_source", None),
            f"live:{self.name}",
        )
        outcome = self.play_prepared(typed, playback_guard=playback_guard)
        self.last_playback_ms = outcome.playback_ms
        self.last_playback_underrun = outcome.underflowed
        self.last_synthesis_ms = outcome.synthesis_ms
        self.last_first_audio_ms = outcome.first_audio_ms
        if outcome.status is PlaybackStatus.FAILED:
            raise AudioPlaybackError(outcome.error or "Pocket TTS playback failed")
        return bool(outcome.successful)

    def play_prepared(
        self, prepared: PreparedPlayback, *, playback_guard: PlaybackGuard = None
    ) -> PlaybackOutcome:
        if playback_guard is not None and not playback_guard():
            return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
        if not isinstance(prepared, PreparedPlayback) or not isinstance(
            prepared.payload, PocketTTSPreparedSpeech
        ):
            raise TTSConfigurationError("Pocket TTS received invalid prepared speech")
        payload = prepared.payload

        with self.playback_lock:
            if playback_guard is not None and not playback_guard():
                return outcome_for_prepared(prepared, PlaybackStatus.INTERRUPTED, None)
            self.playback_stop.clear()
            started = self.clock()
            rendered = None
            underflowed = False
            replay = ReplayAudioCapture(self.sample_rate)
            try:
                self.playback_active = True
                request = SynthesisRequest(
                    voice=payload.voice_key,
                    text=payload.text,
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
                with self._resolve_audio_output().OutputStream(
                    samplerate=self.sample_rate,
                    channels=1,
                    dtype="float32",
                    latency=self.playback_latency,
                ) as stream:
                    with self.active_stream_lock:
                        self.active_stream = stream
                    chunks: Iterator[SynthesisChunk] = rendered
                    if payload.cached_audio is None:
                        chunks = self._prefill_rendered_chunks(rendered)
                    if prepared.speaker_announcement:
                        chunks = announcement_chunks(chunks)
                    completed, underflowed, _first_write_ms = self._write_chunks(
                        stream,
                        (chunk.pcm for chunk in chunks),
                        playback_guard,
                        started=started,
                        replay_capture=replay,
                    )
                underflowed = underflowed or stream_underflowed(stream)
                result = rendered.result
                completed = completed and result.completion is not (
                    SynthesisCompletion.CANCELLED
                )
                if (
                    completed
                    and result.completion is SynthesisCompletion.COMPLETE
                    and payload.cached_audio is None
                    and payload.cache_policy is not SynthesisCachePolicy.BYPASS
                ):
                    cached_audio = result.pcm.reshape(-1)
                    _store_cached_audio(
                        self.audio_cache,
                        self.persistent_audio_cache,
                        payload.cache_key,
                        payload.persistent_cache_key,
                        cached_audio,
                    )
                resolved = replace(
                    prepared,
                    synthesis_ms=result.timing.first_chunk_ms,
                    first_audio_ms=_first_write_ms,
                    cache_source=result.diagnostics.cache_source,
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
                    first_audio_ms=_first_write_ms,
                    replay_audio=replay.finish(
                        completed and result.completion is SynthesisCompletion.COMPLETE,
                        result.pcm,
                    ),
                )
            except Exception as error:
                if self.playback_stop.is_set():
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
                    replay_audio=replay.finish(False),
                )
            finally:
                if rendered is not None:
                    rendered.close()
                with self.active_stream_lock:
                    self.active_stream = None
                self.playback_active = False

    def _prefill_rendered_chunks(
        self, chunks: Iterator[SynthesisChunk]
    ) -> Iterator[SynthesisChunk]:
        buffered = []
        buffered_samples = 0
        for chunk in chunks:
            buffered.append(chunk)
            buffered_samples += len(chunk.pcm)
            if buffered_samples >= self.stream_prefill_samples:
                first = buffered[0]
                yield SynthesisChunk(
                    pcm=np.concatenate([item.pcm for item in buffered], axis=0),
                    sample_rate=self.sample_rate,
                    index=first.index,
                    elapsed_ms=chunk.elapsed_ms,
                )
                buffered.clear()
                break
        if buffered:
            first = buffered[0]
            yield SynthesisChunk(
                pcm=np.concatenate([item.pcm for item in buffered], axis=0),
                sample_rate=self.sample_rate,
                index=first.index,
                elapsed_ms=buffered[-1].elapsed_ms,
            )
        for chunk in chunks:
            yield chunk

    def _resolve_audio_output(self) -> AudioOutput:
        self.audio_output = resolve_audio_output(self.audio_output)
        return self.audio_output

    def warm_up(
        self, *, progress: ProgressCallback | None = None, text: str | None = None
    ) -> int:
        del text
        progress = progress or (lambda _current, _total, _character: None)
        voices = sorted(
            self.registry.unique_voices(),
            key=lambda voice: voice.character.casefold(),
        )
        characters = ["Narrator", *(voice.character for voice in voices)]
        for current, character in enumerate(characters, start=1):
            progress(current, len(characters), character)
            self.prime(character)
        return len(characters)

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        self._narrator_voice = voice
        self.narrator_reference = pocket_narrator_reference(voice, fallback)

    def set_volume(self, volume: int | float) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: int | float) -> None:
        # Pocket TTS 2.1 has no pitch-preserving speed control.
        self.speed = validate_speed(speed)

    def set_live_mode_active(self, active: object) -> bool:
        return bool(active)

    def stop(self) -> bool:
        was_playing = self.playback_active
        self.playback_stop.set()
        with self.active_stream_lock:
            stream = self.active_stream
        if stream is not None:
            stream.abort()
        generation_cancel = self.active_generation_cancel
        if generation_cancel is not None:
            generation_cancel.set()
        return was_playing

    def _write_chunks(
        self,
        stream: StreamingAudioStream,
        chunks: Iterator[object],
        playback_guard: PlaybackGuard,
        *,
        started: float | None = None,
        replay_capture: ReplayAudioCapture | None = None,
    ) -> tuple[bool, bool, float | None]:
        wrote_audio = False
        cancelled = False
        underflowed_any = False
        first_audio_ms = None
        for chunk in chunks:
            if self.playback_stop.is_set():
                cancelled = True
                continue
            if playback_guard is not None and not playback_guard():
                generation_cancel = self.active_generation_cancel
                if generation_cancel is not None:
                    generation_cancel.set()
                cancelled = True
                continue
            raw = self._to_numpy(chunk)
            if raw.size == 0:
                continue
            if not wrote_audio and started is not None:
                first_audio_ms = (self.clock() - started) * 1000
            underflowed = stream.write(self._prepare_audio(raw).reshape(-1, 1))
            if replay_capture is not None:
                replay_capture.append(raw)
            underflowed_any = underflowed_any or bool(underflowed)
            wrote_audio = True
        if cancelled:
            return False, underflowed_any, first_audio_ms
        if not wrote_audio:
            raise TTSSynthesisError("Pocket TTS generated no audio")
        return True, underflowed_any, first_audio_ms

    def _resolve_voice_state(self, prompt: VoicePrompt) -> object:
        state_key = prompt.state_key
        cached = self.voice_states.get(state_key)
        if cached is not None:
            return cached

        report_preparation = playback_preparation_context.get()
        if report_preparation is not None:
            report_preparation("preparing-voice")
        cache_path = self._voice_state_cache_path(*state_key)
        if cache_path.is_file():
            try:
                state = self.model.get_state_for_audio_prompt(str(cache_path))
            except OSError, RuntimeError, TypeError, ValueError:
                state = None
            if state is not None:
                self.voice_states[state_key] = state
                return state

        reference = prompt.source
        try:
            state = self.model.get_state_for_audio_prompt(
                str(self._prepared_presets.get(str(reference), reference))
            )
        except Exception as error:
            message = str(error)
            if "accept the terms" in message and "voice cloning" in message:
                raise TTSConfigurationError(
                    "Add voice cloning to Pocket TTS in Settings > Models to use a recording."
                ) from error
            raise TTSConfigurationError(
                f"Pocket TTS could not prepare voice {prompt.voice_key!r}: {message}"
            ) from error
        self.voice_states[state_key] = state
        self._save_voice_state(state, cache_path)
        return state

    def _resolve_voice_source(self, character: str) -> PocketVoiceSource:
        return resolve_pocket_voice_source(
            self.registry,
            self.narrator_reference,
            character,
            narrator_voice=self._narrator_voice,
        )

    def _voice_state_cache_path(self, voice_key: str, source_identity: str) -> Path:
        model_identity = self._model_identity or (
            f"{type(self.model).__module__}.{type(self.model).__qualname__}:"
            f"{self.sample_rate}"
        )
        return voice_artifact_cache_path(
            self.voice_state_cache_directory,
            voice_key=voice_key,
            source_identity=source_identity,
            model_identity=model_identity,
            suffix=".safetensors",
        )

    def _save_voice_state(self, state: object, cache_path: Path) -> bool:
        if not callable(self.state_exporter):
            return False
        try:
            with atomic_output_path(cache_path) as temporary_path:
                self.state_exporter(state, temporary_path)
        except OSError, RuntimeError, TypeError, ValueError:
            return False
        return True

    def _cached_chunks(self, audio: AudioArray) -> Iterator[AudioArray]:
        for start in range(0, len(audio), self.cached_stream_chunk_samples):
            yield audio[start : start + self.cached_stream_chunk_samples]

    def _to_numpy(self, chunk: object) -> AudioArray:
        return _to_float32_array(chunk).squeeze()

    def _prepare_audio(self, audio: object) -> AudioArray:
        prepared = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
        sanitize_playback_audio(prepared, self.volume)
        return prepared


def activate_pocket_tts_runtime(runtime_directory: str | Path | None = None) -> Path:
    return Path(
        activate_backend_runtime(
            runtime_directory,
            environment_variable="VNTTS_POCKET_TTS_RUNTIME",
            backend_directory="pocket-tts",
            missing_message=(
                "Pocket TTS is not installed. Run "
                "`uv sync --project backends/pocket-tts`, then restart the app."
            ),
        )
    )
