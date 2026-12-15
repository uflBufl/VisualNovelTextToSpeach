import os
import sys
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import suppress
from contextvars import copy_context
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Full, Queue
from threading import TIMEOUT_MAX, Event, Lock, Thread
from time import monotonic
from typing import ClassVar, Protocol, TypeAlias, TypedDict, TypeGuard, TypeVar

import numpy as np
from numpy.typing import NDArray
from vntts_artifacts.atomic_io import atomic_output_path

from vntts.application_directories import get_local_data_directory
from vntts.audio.cache import PersistentAudioCache
from vntts.audio.control import playback_pause_context
from vntts.audio.observer import playback_preparation_context
from vntts.audio.output import (
    AudioOutput,
    StreamingAudioStream,
    SynchronousPcmPlaybackMixin,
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
    prepared_playback_from_render,
    synthesized_mono_pcm,
)
from vntts.bounded_cache import BoundedCache
from vntts.document_identity import canonical_document_sha256
from vntts.numeric_values import optional_finite_number
from vntts.speaker_announcements import MOSS_ANNOUNCEMENT_INSTRUCTION
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import get_tts_profile, validate_speed, validate_volume
from vntts.speech.runtime import (
    SpeechCacheKeyFactory,
    _source_identity,
    activate_backend_runtime,
    voice_artifact_cache_path,
)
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
    moss_generation_limits,
    normalize_short_trailing_ellipsis,
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    _validate_voice_reference_ownership,
    is_narrator,
    normalize_character_name,
    pocket_tts_preset_voices,
    resolve_required_voice_reference,
)

PlaybackGuard = Callable[[], bool] | None
ProgressCallback = Callable[[int, int, str], object]
Clock = Callable[[], float]
AudioArray: TypeAlias = NDArray[np.float32]
_CacheKey = TypeVar("_CacheKey")


def _read_cached_audio(
    memory: BoundedCache[_CacheKey, AudioArray],
    persistent: PersistentAudioCache,
    key: _CacheKey,
    persistent_key: str | None,
    policy: SynthesisCachePolicy,
) -> tuple[AudioArray | None, str]:
    if policy is not SynthesisCachePolicy.USE:
        return None, "fresh-generation"
    audio = memory.get(key)
    if audio is not None:
        return audio, "memory-cache"
    if persistent_key is None:
        return None, "fresh-generation"
    audio = (
        persistent.get(persistent_key)
        if persistent.max_entries > 0
        else persistent.get_existing(persistent_key)
    )
    if audio is not None:
        memory.put(key, audio)
        return audio, "persistent-cache"
    return None, "fresh-generation"


def _store_cached_audio(
    memory: BoundedCache[_CacheKey, AudioArray],
    persistent: PersistentAudioCache,
    key: _CacheKey,
    persistent_key: str | None,
    audio: AudioArray,
) -> None:
    memory.put(key, audio)
    if persistent_key is not None:
        persistent.put(persistent_key, audio)


class _ChatterboxTensor(Protocol):
    def detach(self) -> object: ...


class _ChatterboxModel(Protocol):
    sr: int
    conds: object
    norm_loudness: object

    def generate(self, text: str) -> _ChatterboxTensor: ...

    def prepare_conditionals(self, reference: str) -> None: ...


class _ChatterboxModelFactory(Protocol):
    def __call__(self, *, device: str, nano: bool) -> _ChatterboxModel: ...


class _PocketTTSModel(Protocol):
    sample_rate: int

    def get_state_for_audio_prompt(self, source: str) -> object: ...

    def generate_audio_stream(
        self, state: object, text: str, *, stop: CancellationSignal
    ) -> Iterator[object]: ...


class _PocketTTSModelFactory(Protocol):
    def __call__(self) -> _PocketTTSModel: ...


class _MossGeneratedChunk(Protocol):
    @property
    def audio(self) -> object: ...


class _MossTTSModel(Protocol):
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
    ) -> Iterator[_MossGeneratedChunk]: ...


class _MossTTSModelFactory(Protocol):
    def __call__(self, model_name: str, *, lazy: bool) -> _MossTTSModel: ...


class _StreamingPlaybackResult(TypedDict):
    completed: bool
    error: Exception | None
    underflowed: bool
    first_audio_ms: float | None


class _TorchCuda(Protocol):
    def is_available(self) -> bool: ...


class _TorchModule(Protocol):
    cuda: _TorchCuda

    def set_num_threads(self, count: int) -> None: ...


def _is_torch_module(value: object) -> TypeGuard[_TorchModule]:
    cuda = getattr(value, "cuda", None)
    return callable(getattr(cuda, "is_available", None)) and callable(
        getattr(value, "set_num_threads", None)
    )


def _load_torch_module() -> _TorchModule:
    try:
        import torch
    except ImportError as error:
        raise TTSConfigurationError("Chatterbox Nano requires PyTorch") from error
    if not _is_torch_module(torch):
        raise TTSConfigurationError("Installed PyTorch has an unsupported interface")
    return torch


class _WritableCancellationSignal(CancellationSignal, Protocol):
    def set(self) -> None: ...


def _is_writable_cancellation_signal(
    value: object,
) -> TypeGuard[_WritableCancellationSignal]:
    return callable(getattr(value, "is_set", None)) and callable(
        getattr(value, "set", None)
    )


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


def _to_float32_array(value: object) -> AudioArray:
    """Convert optional tensor-style backend values without exposing them upstream."""
    current = value
    for method_name in ("detach", "cpu", "numpy"):
        method = getattr(current, method_name, None)
        if callable(method):
            current = method()
    return np.asarray(current, dtype=np.float32)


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


@dataclass(frozen=True)
class _MossVoiceConditioning:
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
class MossTTSPreparedSpeech:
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


default_moss_tts_model = "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"

moss_tts_generation_profiles = {
    "stable": {
        "audio_temperature": 0.8,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
    "natural": {
        "audio_temperature": 1.2,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
    "expressive": {
        "audio_temperature": 1.7,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
}

moss_language_names = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "th": "Thai",
    "tl": "Tagalog",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "yue": "Cantonese",
    "zh": "Chinese",
}


def normalize_moss_language(language: object) -> str:
    value = str(language or "English").strip()
    return moss_language_names.get(value.casefold().replace("_", "-"), value)


def get_moss_tts_generation_profile(
    name: object,
    *,
    profiles: Mapping[str, Mapping[str, float]] = moss_tts_generation_profiles,
) -> tuple[str, dict[str, float]]:
    profile_name = str(name or "stable").strip().casefold()
    try:
        return profile_name, dict(profiles[profile_name])
    except KeyError as error:
        available = ", ".join(sorted(profiles))
        raise TTSConfigurationError(
            f"Unknown MOSS-TTS voice profile {name!r}; available profiles: {available}"
        ) from error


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


class ChatterboxNanoVoiceRouterBackend(SynchronousPcmPlaybackMixin):
    """Low-latency English voice cloning with persistent voice conditioning."""

    name = "chatterbox-nano"
    generation_profile = "default"
    playback_configuration_error = TTSConfigurationError
    invalid_playback_message = "Chatterbox received invalid playback"
    capabilities = SpeechBackendCapabilities(
        voice_cloning=True,
        streaming=False,
        concurrent_prepare_and_play=True,
    )
    audio_output: AudioOutput | None
    playback_latency: object
    sample_rate: int
    playback_lock: Lock
    playback_state_lock: Lock
    playback_active: bool
    active_playback_stop: Event | None
    clock: Clock

    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        narrator_reference: str | Path | None = None,
        volume: int | float = 1.0,
        model_factory: _ChatterboxModelFactory | None = None,
        torch_module: _TorchModule | None = None,
        audio_output: AudioOutput | None = None,
        clock: Clock = monotonic,
        audio_cache_size: int = 32,
        playback_latency: object = "high",
        runtime_directory: str | Path | None = None,
        conditioning_cache_directory: str | Path | None = None,
        persistent_audio_cache_directory: str | Path | None = None,
        persistent_audio_cache_max_entries: int | None = None,
    ) -> None:
        validate_volume(volume)
        if model_factory is None:
            runtime_site_packages = activate_chatterbox_runtime(runtime_directory)
            try:
                from chatterbox.tts_turbo import ChatterboxTurboTTS
            except ImportError as error:
                raise TTSConfigurationError(
                    "Chatterbox Nano could not be imported from "
                    f"{runtime_site_packages}. Reinstall it with "
                    "`uv sync --project backends/chatterbox-nano`."
                ) from error
            from vntts.speech.catalog import cached_chatterbox_model

            prepared = cached_chatterbox_model()
            model_factory = (
                (
                    lambda *, device, nano: ChatterboxTurboTTS.from_local(
                        prepared, device, nano=nano
                    )
                )
                if prepared is not None
                else ChatterboxTurboTTS.from_pretrained
            )
        if torch_module is None:
            torch_module = _load_torch_module()
        self.torch_module = torch_module
        device = select_torch_device(torch_module)
        cpu_playback_headroom = (
            configure_cpu_synthesis_threads(torch_module) if device == "cpu" else True
        )
        self.cpu_normal_threads = get_torch_thread_count(torch_module)
        self.cpu_live_threads = (
            min(2, self.cpu_normal_threads) if self.cpu_normal_threads else None
        )
        self.live_mode_active = False
        self.model = model_factory(device=device, nano=True)
        self.device = device
        self.capabilities = SpeechBackendCapabilities(
            voice_cloning=True,
            streaming=False,
            # CPU inference can starve PortAudio and produce a continuous buzz.
            # Overlap is safe only when the runtime successfully reserves CPU
            # threads for OCR and the audio callback.
            concurrent_prepare_and_play=cpu_playback_headroom,
        )
        self.registry = registry
        self.narrator_speaker = "Chatterbox default"
        self.narrator_reference = narrator_reference
        self.audio_output = audio_output
        self.clock = clock
        self.playback_latency = playback_latency
        self.sample_rate = int(self.model.sr)
        self.default_conditionals = getattr(self.model, "conds", None)
        self.conditionals: dict[str, object] = {}
        self.conditioning_cache_directory = Path(
            conditioning_cache_directory
            or get_local_data_directory()
            / "models"
            / "chatterbox-nano"
            / "conditionals"
        ).expanduser()
        self.synthesis_lock = Lock()
        self.playback_lock = Lock()
        self.playback_state_lock = Lock()
        self.playback_active = False
        self.active_playback_stop: Event | None = None
        self.last_playback_underrun = False
        self.last_synthesis_ms: float | None = None
        self.last_first_audio_ms: float | None = None
        self.last_playback_ms: float | None = None
        self.audio_cache: BoundedCache[tuple[str, str], AudioArray] = BoundedCache(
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
        )
        self.set_volume(volume)
        self.set_speed(1.0)

    def prepare(self, character: str, text: str) -> object:
        return prepare_playback_payload(self, character, text)

    def prepare_playback(self, character: str, text: str) -> PreparedPlayback:
        return prepared_playback_from_render(self, character, text)

    def render(self, request: SynthesisRequest) -> SynthesisChunkStream:
        """Render Chatterbox PCM without importing or opening an audio device."""
        if not isinstance(request, SynthesisRequest):
            raise TTSConfigurationError(
                "Chatterbox Nano received an invalid render request"
            )
        spoken_text, profile, cache_policy = self._validate_render_request(request)
        return SynthesisChunkStream(
            self._render_chunks(request, spoken_text, profile, cache_policy)
        )

    def synthesis_key(self, request: SynthesisRequest) -> str:
        spoken_text, _profile, _policy = self._validate_render_request(request)
        return self._persistent_cache_key(request.voice, spoken_text)

    def prime(self, character: str) -> bool:
        """Load or create a speaker embedding before dialogue is complete."""
        with self.synthesis_lock:
            normalized_character = normalize_character_name(character) or "narrator"
            if normalized_character == "narrator":
                return False
            voice = self.registry.resolve(character)
            if voice is None or voice.speaker in self.conditionals:
                return False
            self._resolve_conditionals(character)
            return True

    def synthesize(self, character: str, text: str) -> object:
        return synthesized_mono_pcm(self, character, text)

    def _validate_render_request(
        self, request: SynthesisRequest
    ) -> tuple[str, str, SynthesisCachePolicy]:
        spoken_text = " ".join((request.text or "").split())
        if not spoken_text:
            raise TTSSynthesisError("Chatterbox Nano received empty text")
        profile = str(request.generation_profile or "default").strip().casefold()
        if profile != self.generation_profile:
            raise TTSConfigurationError(
                "Chatterbox Nano supports only the 'default' generation profile"
            )
        if request.seed is not None:
            raise TTSConfigurationError(
                "Chatterbox Nano does not expose deterministic seeded generation"
            )
        try:
            cache_policy = SynthesisCachePolicy(request.cache_policy)
        except ValueError as error:
            raise TTSConfigurationError(
                f"Unknown synthesis cache policy {request.cache_policy!r}"
            ) from error
        return spoken_text, profile, cache_policy

    def _render_chunks(
        self,
        request: SynthesisRequest,
        spoken_text: str,
        profile: str,
        cache_policy: SynthesisCachePolicy,
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        normalized_character = normalize_character_name(request.voice) or "narrator"
        cache_key = normalized_character, spoken_text
        persistent_key = (
            self._persistent_cache_key(request.voice, spoken_text)
            if cache_policy is not SynthesisCachePolicy.BYPASS
            and (
                self.persistent_audio_cache.max_entries > 0
                or self.persistent_audio_cache.store.has_saved_entries()
            )
            else None
        )
        started = self.clock()
        with self.synthesis_lock:
            audio, cache_source = _read_cached_audio(
                self.audio_cache,
                self.persistent_audio_cache,
                cache_key,
                persistent_key,
                cache_policy,
            )
            if request.cancellation_requested():
                completion = SynthesisCompletion.CANCELLED
                audio = None
            else:
                completion = SynthesisCompletion.COMPLETE
            if audio is None and completion is SynthesisCompletion.COMPLETE:
                try:
                    self.model.conds = self._resolve_conditionals(request.voice)
                    generated = self.model.generate(spoken_text)
                    audio = _to_float32_array(generated)
                except Exception as error:
                    raise TTSSynthesisError(str(error)) from error
                audio = np.asarray(audio, dtype=np.float32).squeeze()
                if request.cancellation_requested():
                    completion = SynthesisCompletion.CANCELLED
                    audio = None
                elif cache_policy is not SynthesisCachePolicy.BYPASS:
                    _store_cached_audio(
                        self.audio_cache,
                        self.persistent_audio_cache,
                        cache_key,
                        persistent_key,
                        audio,
                    )

        elapsed_ms = (self.clock() - started) * 1000
        first_chunk_ms: float = (
            0.0 if cache_source != "fresh-generation" else elapsed_ms
        )
        self.last_synthesis_ms = first_chunk_ms
        self.last_first_audio_ms = first_chunk_ms
        pcm = (
            np.asarray(audio, dtype=np.float32).reshape(-1, 1)
            if audio is not None
            else np.empty((0, 1), dtype=np.float32)
        )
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
                first_chunk_ms=first_chunk_ms if pcm.size else None,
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
            raise AudioPlaybackError(outcome.error or "Chatterbox playback failed")
        return bool(outcome.successful)

    def play(self, prepared: object, *, playback_guard: PlaybackGuard = None) -> bool:
        typed = PreparedPlayback(
            prepared,
            self.last_synthesis_ms,
            self.last_first_audio_ms,
            None,
            f"live:{self.name}",
        )
        outcome = self.play_prepared(typed, playback_guard=playback_guard)
        self.last_playback_ms = outcome.playback_ms
        self.last_playback_underrun = outcome.underflowed
        if outcome.status is PlaybackStatus.FAILED:
            raise AudioPlaybackError(outcome.error or "Chatterbox playback failed")
        return bool(outcome.successful)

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
            self.synthesize(character, text)
        return len(characters)

    def set_volume(self, volume: int | float) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: int | float) -> None:
        # Nano does not currently expose a pitch-preserving speed control.
        self.speed = validate_speed(speed)

    def set_live_mode_active(self, active: object) -> bool:
        self.live_mode_active = bool(active)
        if self.device != "cpu":
            return self.live_mode_active
        target = (
            self.cpu_live_threads if self.live_mode_active else self.cpu_normal_threads
        )
        if target is not None:
            self.torch_module.set_num_threads(target)
        return self.live_mode_active

    def _resolve_conditionals(self, character: str) -> object:
        voice = self.registry.resolve(character)
        if is_narrator(character) or voice is None:
            if self.narrator_reference:
                return self._prepare_conditionals(
                    "narrator",
                    self.narrator_reference,
                )
            if self.default_conditionals is not None:
                return self.default_conditionals
            raise TTSConfigurationError(
                "This Chatterbox model has no default narrator voice; configure "
                "a narrator recording in Voices."
            )

        cached = self.conditionals.get(voice.speaker)
        if cached is not None:
            return cached
        if not voice.references:
            raise TTSConfigurationError(
                f"Voice {voice.character!r} has no reference recording"
            )
        return self._prepare_conditionals(voice.speaker, voice.references[0])

    def _prepare_conditionals(self, key: str, reference: str | Path) -> object:
        cache_path = self._conditioning_cache_path(key, reference)
        cached = self._load_conditionals(cache_path)
        if cached is not None:
            self.conditionals[key] = cached
            return cached

        normalizer = getattr(self.model, "norm_loudness", None)
        if callable(normalizer):
            self.model.norm_loudness = lambda wav, *args, **kwargs: np.asarray(
                normalizer(wav, *args, **kwargs),
                dtype=np.asarray(wav).dtype,
            )
        try:
            self.model.prepare_conditionals(str(reference))
        finally:
            if callable(normalizer):
                self.model.norm_loudness = normalizer
        conditionals = self.model.conds
        self.conditionals[key] = conditionals
        self._save_conditionals(conditionals, cache_path)
        return conditionals

    def _conditioning_cache_path(self, key: str, reference: str | Path) -> Path:
        reference = Path(reference).expanduser().resolve()
        model_identity = (
            f"{type(self.model).__module__}.{type(self.model).__qualname__}:"
            f"{getattr(self.model, 'model_label', 'nano')}:{self.sample_rate}"
        )
        return Path(
            voice_artifact_cache_path(
                self.conditioning_cache_directory,
                voice_key=key,
                source=reference,
                model_identity=model_identity,
                suffix=".pt",
            )
        )

    def _load_conditionals(self, cache_path: Path) -> object | None:
        if not cache_path.is_file() or self.default_conditionals is None:
            return None
        loader = getattr(type(self.default_conditionals), "load", None)
        if not callable(loader):
            return None
        try:
            loaded: object = loader(cache_path, map_location=self.device)
            return loaded
        except OSError, RuntimeError, TypeError, ValueError:
            return None

    def _save_conditionals(self, conditionals: object, cache_path: Path) -> bool:
        save = getattr(conditionals, "save", None)
        if not callable(save):
            return False
        try:
            with atomic_output_path(cache_path) as temporary_path:
                save(temporary_path)
        except OSError, RuntimeError, TypeError, ValueError:
            return False
        return True

    def _persistent_cache_key(self, character: str, text: str) -> str:
        voice = self.registry.resolve(character)
        if is_narrator(character) or voice is None:
            voice_key = "narrator"
            source = self.narrator_reference or "embedded-default"
        else:
            voice_key = voice.speaker
            source = voice.references[0] if voice.references else "missing-reference"
        return str(
            self.persistent_cache_keys.key(
                voice_key=voice_key,
                source=source,
                text=text,
                speed=self.speed,
            )
        )

    def _prepare_audio(self, audio: object, fade_seconds: float = 0.01) -> AudioArray:
        prepared = np.asarray(audio, dtype=np.float32).squeeze().copy()
        if prepared.ndim != 1 or len(prepared) < 4:
            prepared *= self.volume
            return prepared

        # Model output can contain a small DC offset, non-finite samples, or
        # peaks outside the float audio range. At full application volume those
        # become audible hum or clipping distortion in CoreAudio/PortAudio.
        np.nan_to_num(prepared, copy=False)
        dc_offset = float(np.mean(prepared, dtype=np.float64))
        if abs(dc_offset) > 1e-4:
            prepared -= dc_offset
        prepared *= self.volume
        peak = float(np.max(np.abs(prepared)))
        if peak > 0.95:
            prepared *= 0.95 / peak

        fade_samples = min(round(self.sample_rate * fade_seconds), len(prepared) // 2)
        if fade_samples >= 2:
            fade = np.linspace(0.0, 1.0, fade_samples, dtype=prepared.dtype)
            prepared[:fade_samples] *= fade
            prepared[-fade_samples:] *= fade[::-1]
        return prepared


def _finite_streaming_seconds(value: float, name: str) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TTSConfigurationError(f"{name} must be a finite number") from error
    if optional_finite_number(seconds) is None:
        raise TTSConfigurationError(f"{name} must be a finite number")
    return seconds


def _moss_streaming_options(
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


def _streaming_samples(sample_rate: int, seconds: float, name: str) -> int:
    try:
        return max(1, round(sample_rate * seconds))
    except OverflowError as error:
        raise TTSConfigurationError(f"{name} exceeds the sample count range") from error


def resolve_pocket_voice_source(
    registry: CharacterVoiceRegistry,
    narrator_reference: str | Path,
    character: str,
    *,
    voice: CharacterVoice | None = None,
) -> tuple[str, str | Path]:
    if voice is None:
        voice = registry.resolve(character)
    else:
        _validate_voice_reference_ownership(voice)
    if is_narrator(character) or voice is None:
        return "narrator", narrator_reference
    if not voice.references:
        if voice.speaker in pocket_tts_preset_voices:
            return voice.speaker, voice.speaker
        raise TTSConfigurationError(
            f"Voice {voice.character!r} has no reference recording"
        )
    return voice.speaker, voice.references[0]


def pocket_voice_reference_identifier(voice_key: str, source: str | Path) -> str:
    kind = "built-in" if source in pocket_tts_preset_voices else "reference-1"
    return f"voice:{voice_key}:{kind}"


class PocketTTSVoiceRouterBackend:
    """Experimental CPU voice cloning with first-chunk streaming playback."""

    name = "pocket-tts"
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
        from vntts.pocket_model import POCKET_DEFAULT_MODEL, normalize_pocket_model_name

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
            from vntts.pocket_model import (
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
            from vntts.pocket_model import MODEL_REVISION, PUBLIC_REVISION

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
            self.registry, self.narrator_reference, character, voice=voice
        )
        return self._prepare_playback(character, text, source=source)

    def _prepare_playback(
        self, character: str, text: str, *, source: tuple[str, str | Path] | None = None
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
        self, request: SynthesisRequest, voice_source: tuple[str, str | Path]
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
        voice_key, source = self._resolve_voice_source(request.voice)
        return self._persistent_cache_key(voice_key, spoken_text, source)

    def _prepare_request(
        self, request: SynthesisRequest, *, source: tuple[str, str | Path] | None = None
    ) -> PocketTTSPreparedSpeech:
        spoken_text, profile, cache_policy = self._validate_render_request(request)
        voice_key, reference = source or self._resolve_voice_source(request.voice)
        cache_key = voice_key, str(reference), spoken_text
        persistent_key = (
            self._persistent_cache_key(voice_key, spoken_text, reference)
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
                _voice_key, voice_state = self._resolve_voice_state(
                    request.voice, source=(voice_key, reference)
                )
        return PocketTTSPreparedSpeech(
            voice_key,
            voice_state,
            spoken_text,
            cache_key,
            persistent_key,
            cached_audio,
            cache_source,
            profile,
            cache_policy,
            pocket_voice_reference_identifier(voice_key, reference),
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
        voice_key, source = self._resolve_voice_source(character)
        with self.model_lock:
            if (voice_key, str(source)) in self.voice_states:
                return False
            self._resolve_voice_state(character)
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

    def _resolve_voice_state(
        self, character: str, *, source: tuple[str, str | Path] | None = None
    ) -> tuple[str, object]:
        voice_key, reference = source or self._resolve_voice_source(character)
        state_key = voice_key, str(reference)
        cached = self.voice_states.get(state_key)
        if cached is not None:
            return voice_key, cached

        report_preparation = playback_preparation_context.get()
        if report_preparation is not None:
            report_preparation("preparing-voice")
        cache_path = self._voice_state_cache_path(voice_key, reference)
        if cache_path.is_file():
            try:
                state = self.model.get_state_for_audio_prompt(str(cache_path))
            except OSError, RuntimeError, TypeError, ValueError:
                state = None
            if state is not None:
                self.voice_states[state_key] = state
                return voice_key, state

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
                f"Pocket TTS could not prepare voice {voice_key!r}: {message}"
            ) from error
        self.voice_states[state_key] = state
        self._save_voice_state(state, cache_path)
        return voice_key, state

    def _resolve_voice_source(self, character: str) -> tuple[str, str | Path]:
        return resolve_pocket_voice_source(
            self.registry, self.narrator_reference, character
        )

    def _voice_state_cache_path(self, voice_key: str, source: str | Path) -> Path:
        model_identity = self._model_identity or (
            f"{type(self.model).__module__}.{type(self.model).__qualname__}:"
            f"{self.sample_rate}"
        )
        return Path(
            voice_artifact_cache_path(
                self.voice_state_cache_directory,
                voice_key=voice_key,
                source=source,
                model_identity=model_identity,
                suffix=".safetensors",
            )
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

    def _persistent_cache_key(
        self, voice_key: str, text: str, source: str | Path
    ) -> str:
        return str(
            self.persistent_cache_keys.key(
                voice_key=voice_key,
                source=source,
                text=text,
                speed=self.speed,
            )
        )

    def _cached_chunks(self, audio: AudioArray) -> Iterator[AudioArray]:
        for start in range(0, len(audio), self.cached_stream_chunk_samples):
            yield audio[start : start + self.cached_stream_chunk_samples]

    def _to_numpy(self, chunk: object) -> AudioArray:
        return _to_float32_array(chunk).squeeze()

    def _prepare_audio(self, audio: object) -> AudioArray:
        prepared = np.asarray(audio, dtype=np.float32).reshape(-1).copy()
        sanitize_playback_audio(prepared, self.volume)
        return prepared


class MossTTSVoiceRouterBackend:
    """High-fidelity Apple Silicon voice cloning with streaming playback."""

    # Local v1.5 MLX's upstream sampling avoids low-temperature silence loops.
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {
        **moss_tts_generation_profiles,
        "stable": {
            **moss_tts_generation_profiles["stable"],
            "audio_temperature": 1.7,
        },
    }
    name = "moss-tts"
    display_name = "MOSS-TTS"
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
        model_factory: _MossTTSModelFactory | None = None,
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
        ) = get_moss_tts_generation_profile(
            generation_profile, profiles=self._generation_profiles
        )
        (
            cached_stream_chunk_seconds,
            streaming_first_chunk_frames,
            streaming_interval,
            playback_consumer_join_timeout,
        ) = _moss_streaming_options(
            cached_stream_chunk_seconds,
            streaming_first_chunk_frames,
            streaming_interval,
            playback_consumer_join_timeout,
        )
        self.model_name = str(
            model_name
            or os.environ.get("VNTTS_MOSS_MODEL", "")
            or default_moss_tts_model
        )
        self._mlx: object | None = None
        self.model = self._load_moss_model(
            model_factory, runtime_directory, asset_progress
        )
        self.registry = registry
        self.narrator_speaker = "MOSS reference voice"
        self.narrator_reference = narrator_reference
        self.language = normalize_moss_language(language)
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
            or get_local_data_directory() / "models" / "moss-tts" / "voices"
        ).expanduser()
        self.prompt_code_loader = prompt_code_loader or self._load_prompt_codes
        self.prompt_code_saver = prompt_code_saver or self._save_prompt_codes
        self.array_evaluator = array_evaluator or self._evaluate_array
        self.model_lock = Lock()
        self.playback_lock = Lock()
        self.active_stream_lock = Lock()
        self.active_stream: StreamingAudioStream | None = None
        self.active_generation: Iterator[_MossGeneratedChunk] | None = None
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

    def _load_moss_model(
        self,
        model_factory: _MossTTSModelFactory | None,
        runtime_directory: str | Path | None,
        asset_progress: Callable[[str], None] | None = None,
    ) -> _MossTTSModel:
        if model_factory is not None:
            try:
                return model_factory(self.model_name, lazy=False)
            except Exception as error:
                raise TTSConfigurationError(
                    f"{self.display_name} could not load {self.model_name!r}: {error}"
                ) from error

        runtime_site_packages = activate_moss_tts_runtime(runtime_directory)
        try:
            import mlx.core as mx
            from mlx_audio.tts import load
            from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS, get_model_name_parts

            from vntts.moss_mlx_assets import codec_source, open_asset
        except ImportError as error:
            raise TTSConfigurationError(
                f"MOSS-TTS could not be imported from {runtime_site_packages}: {error}"
            ) from error
        from vntts.moss_compat import install_moss_quantized_codec_compat

        install_moss_quantized_codec_compat()
        self._mlx = mx
        report = asset_progress or (lambda _message: None)
        with open_asset(
            "model", self.model_name, DEFAULT_ALLOW_PATTERNS, report
        ) as model_dir:
            # Materialize on the startup thread before another MLX stream uses the weights.
            model: _MossTTSModel = load(
                model_dir,
                lazy=False,
                model_name_parts=get_model_name_parts(self.model_name),
            )
            config = getattr(model, "config", None)
            source = codec_source(
                model_dir,
                getattr(config, "audio_tokenizer_pretrained_name_or_path", None),
            )
        with open_asset(
            "codec", source, ["*.json", "*.safetensors", "*.index.json", "*.md"], report
        ) as codec_dir:
            model._ensure_audio_tokenizer(source=str(codec_dir))
        return model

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
        profile, generation_options = get_moss_tts_generation_profile(
            request.generation_profile, profiles=self._generation_profiles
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

    def _prepare_request(self, request: SynthesisRequest) -> MossTTSPreparedSpeech:
        spoken_text, profile, generation_options, cache_policy = (
            self._validate_render_request(request)
        )
        conditioning = self._conditioning_for_request(request)
        voice_key = conditioning.voice_key
        max_tokens, max_audio_seconds = moss_generation_limits(spoken_text)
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
        return MossTTSPreparedSpeech(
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
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> SynthesisChunkStream:
        return SynthesisChunkStream(self._render_chunks(prepared, request))

    def _render_chunks(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Generator[SynthesisChunk, None, SynthesisResult]:
        started = self.clock()
        first_chunk_ms: float | None = None
        chunks: list[AudioArray] = []
        completion = SynthesisCompletion.COMPLETE
        emitted_samples = 0
        max_samples = max(1, round(self.sample_rate * prepared.max_audio_seconds))
        generation: Iterator[_MossGeneratedChunk] | None = None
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
        generation: Iterator[_MossGeneratedChunk] | None,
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

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_MossGeneratedChunk]:
        if prepared.seed is not None and self._mlx is not None:
            # A disk prompt-cache hit leaves the codec cold; loading its layers
            # consumes MLX random state, so do it before seeding generation.
            self.model._ensure_audio_tokenizer()
            random_module = getattr(self._mlx, "random")
            seed = getattr(random_module, "seed")
            seed(prepared.seed)
        options: dict[str, object] = dict(prepared.generation_options)
        if prepared.instruction is not None:
            options["instruction"] = prepared.instruction
        return self.model.generate(
            text=prepared.text,
            prompt_audio_codes=prepared.prompt_audio_codes,
            language=self.language,
            mode="generation",
            max_tokens=prepared.max_tokens,
            stream=True,
            do_sample=True,
            streaming_first_chunk_frames=self.streaming_first_chunk_frames,
            streaming_interval=self.streaming_interval,
            **options,
        )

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
            prepared.payload, MossTTSPreparedSpeech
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
                replace(prepared, max_tokens=128),
                warmup_request,
            ).collect()
        return len(characters)

    def set_volume(self, volume: int | float) -> None:
        self.volume = validate_volume(volume)

    def set_speed(self, speed: int | float) -> None:
        # MOSS-TTS does not expose pitch-preserving speed control.
        self.speed = validate_speed(speed)

    def set_generation_profile(self, profile: object) -> bool:
        profile_name, options = get_moss_tts_generation_profile(
            profile, profiles=self._generation_profiles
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

    def _resolve_conditioning(self, character: str) -> _MossVoiceConditioning:
        voice_key, source = self._resolve_voice_source(character)
        return _MossVoiceConditioning(voice_key, source, _source_identity(source))

    def _conditioning_for_request(
        self, request: SynthesisRequest
    ) -> _MossVoiceConditioning:
        conditioning = self._resolve_conditioning(request.voice)
        if self.name == "fish-s2-pro" or (
            self.name == "moss-tts"
            and request.instruction == MOSS_ANNOUNCEMENT_INSTRUCTION
        ):
            return replace(conditioning, instruction=request.instruction)
        if request.instruction is not None:
            raise TTSConfigurationError("Scene instructions require Fish S2 Pro")
        return conditioning

    def _persistent_conditioning_key(
        self,
        conditioning: _MossVoiceConditioning,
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

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: _MossVoiceConditioning
    ) -> tuple[str, object]:
        voice_key, source = conditioning.voice_key, conditioning.source
        assert source is not None
        key = conditioning.cache_identity
        cached = self.prompt_audio_codes.get(key)
        if cached is not None:
            return voice_key, cached

        cache_path = voice_artifact_cache_path(
            self.prompt_cache_directory,
            voice_key=voice_key,
            source=source,
            source_identity=conditioning.source_identity,
            model_identity=f"{self.model_name}:{self.sample_rate}",
            suffix=".safetensors",
        )
        if cache_path.is_file():
            try:
                codes = self.prompt_code_loader(cache_path)
                self.array_evaluator(codes)
            except OSError, RuntimeError, TypeError, ValueError, KeyError:
                codes = None
            if codes is not None:
                self.prompt_audio_codes[key] = codes
                return voice_key, codes

        try:
            codes = self.model.encode_reference_audio(str(source))
            self.array_evaluator(codes)
        except Exception as error:
            raise TTSConfigurationError(
                f"MOSS-TTS could not prepare voice {voice_key!r}: {error}"
            ) from error
        self.prompt_audio_codes[key] = codes
        try:
            self.prompt_code_saver(codes, cache_path)
        except OSError, RuntimeError, TypeError, ValueError:
            pass
        return voice_key, codes

    def _resolve_voice_source(self, character: str) -> tuple[str, Path]:
        voice_key, source = resolve_required_voice_reference(
            self.registry,
            character,
            self.narrator_reference,
            backend_name="MOSS-TTS",
            missing_message=(
                "MOSS-TTS requires a narrator reference recording. Assign an "
                "recording to Narrator in Voices."
            ),
            error_type=TTSConfigurationError,
        )
        return str(voice_key), Path(source)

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
        max_tokens, max_audio_seconds = moss_generation_limits(text)
        return str(
            self.persistent_cache_keys.key(
                voice_key=voice_key,
                source=source,
                source_identity=source_identity,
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


def select_torch_device(torch_module: _TorchModule) -> str:
    if torch_module.cuda.is_available():
        return "cuda"
    # Chatterbox Nano's autoregressive T3 stage is currently much slower on
    # Apple Metal than on CPU (measured at 18s versus about 2s per test line).
    # Keep CPU as the measured macOS path until the upstream MPS kernels improve.
    return "cpu"


def configure_cpu_synthesis_threads(
    torch_module: _TorchModule, reserved_threads: int = 2
) -> bool:
    """Reserve CPU capacity for OCR and uninterrupted audio callbacks."""
    get_num_threads = getattr(torch_module, "get_num_threads", None)
    set_num_threads = getattr(torch_module, "set_num_threads", None)
    if not callable(get_num_threads) or not callable(set_num_threads):
        return False
    try:
        current = int(get_num_threads())
    except TypeError, ValueError:
        return False
    target = max(1, current - max(1, int(reserved_threads)))
    if target >= current:
        return False
    set_num_threads(target)
    return True


def get_torch_thread_count(torch_module: _TorchModule) -> int | None:
    get_num_threads = getattr(torch_module, "get_num_threads", None)
    if not callable(get_num_threads):
        return None
    try:
        count = int(get_num_threads())
    except TypeError, ValueError:
        return None
    return count if count > 0 else None


def activate_chatterbox_runtime(runtime_directory: str | Path | None = None) -> Path:
    return Path(
        activate_backend_runtime(
            runtime_directory,
            environment_variable="VNTTS_CHATTERBOX_RUNTIME",
            backend_directory="chatterbox-nano",
            missing_message=(
                "Chatterbox Nano is not installed. Run "
                "`uv sync --project backends/chatterbox-nano`, then restart the app."
            ),
        )
    )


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


def activate_moss_tts_runtime(runtime_directory: str | Path | None = None) -> Path:
    if sys.platform != "darwin" or os.uname().machine != "arm64":
        raise TTSConfigurationError(
            "MOSS-TTS with MLX requires macOS on Apple Silicon."
        )
    return Path(
        activate_backend_runtime(
            runtime_directory,
            environment_variable="VNTTS_MOSS_RUNTIME",
            backend_directory="moss-tts",
            missing_message=(
                "MOSS-TTS is not installed. Run "
                "`uv sync --project backends/moss-tts`, then restart the app."
            ),
        )
    )
