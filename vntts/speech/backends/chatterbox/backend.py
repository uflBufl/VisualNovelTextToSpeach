"""Chatterbox Nano voice routing and PyTorch runtime selection."""

from collections.abc import Generator
from pathlib import Path
from threading import Event, Lock
from time import monotonic
from typing import Protocol, TypeGuard

import numpy as np
from vntts_artifacts.atomic_io import atomic_output_path

from vntts.application_directories import get_local_data_directory
from vntts.audio.cache import PersistentAudioCache
from vntts.audio.output import (
    AudioOutput,
    SynchronousPcmPlaybackMixin,
)
from vntts.audio.playback import (
    PlaybackStatus,
    PreparedPlayback,
    prepare_playback_payload,
    prepared_playback_from_render,
    synthesized_mono_pcm,
)
from vntts.bounded_cache import BoundedCache
from vntts.speech.backends.common import (
    AudioArray,
    Clock,
    PlaybackGuard,
    ProgressCallback,
    _read_cached_audio,
    _store_cached_audio,
    _to_float32_array,
)
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.errors import (
    AudioPlaybackError,
    TTSConfigurationError,
    TTSSynthesisError,
)
from vntts.speech.profiles import validate_speed, validate_volume
from vntts.speech.runtime import (
    SpeechCacheKeyFactory,
    activate_backend_runtime,
    voice_artifact_cache_path,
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
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    is_narrator,
    normalize_character_name,
)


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

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        self.narrator_reference = (
            voice.references[0] if voice and voice.references else fallback
        )
        self.conditionals.pop("narrator", None)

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
