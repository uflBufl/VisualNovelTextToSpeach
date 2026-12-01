"""Qwen3-TTS Base voice cloning on Apple Silicon and CUDA."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Any, ClassVar, Protocol, cast

from vntts.audio_output import AudioOutput
from vntts.huggingface_assets import AssetProgress
from vntts.services.tts_engine import TTSConfigurationError, validate_volume
from vntts.speech_backend import (
    MossTTSPreparedSpeech,
    MossTTSVoiceRouterBackend,
    _moss_streaming_options,
    _MossGeneratedChunk,
    _MossTTSModelFactory,
    _MossVoiceConditioning,
    moss_generation_limits,
)
from vntts.speech_backend_contract import SpeechBackendCapabilities
from vntts.synthesis import SynthesisRequest
from vntts.voices import CharacterVoiceRegistry, resolve_required_voice_reference

QWEN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit"
QWEN_REVISION = "e7dd0585652209fa0d7783659aad4e8a324de11c"
QWEN_CUDA_MODEL = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN_CUDA_REVISION = "5d83992436eae1d760afd27aff78a71d676296fc"


class _CudaQwenModel:
    sample_rate = 24_000

    def __init__(self, model: Any) -> None:
        self.model = model

    def create_voice_clone_prompt(self, **options: Any) -> Any:
        return self.model.create_voice_clone_prompt(**options)

    def generate_voice_clone(self, **options: Any) -> Any:
        return self.model.generate_voice_clone(**options)


def _cuda_inference_dtype() -> object:
    import torch

    if not torch.cuda.is_available():
        raise TTSConfigurationError("Qwen3-TTS requires an NVIDIA CUDA GPU on Windows")
    capability = torch.cuda.get_device_capability(0)
    if capability < (7, 5):
        raise TTSConfigurationError(
            "Qwen3-TTS requires NVIDIA Turing (RTX 20 series) or newer"
        )
    # Keep the checkpoint's numerical range even on Turing, which lacks native BF16.
    return torch.bfloat16 if capability >= (8, 0) else torch.float32


def _load_cuda_qwen_model(model_path: str, dtype: object) -> _CudaQwenModel:
    from qwen_tts import Qwen3TTSModel

    return _CudaQwenModel(
        Qwen3TTSModel.from_pretrained(
            model_path,
            device_map="cuda:0",
            dtype=dtype,
            attn_implementation="sdpa",
        )
    )


class _QwenGeneratedResult(_MossGeneratedChunk, Protocol):
    token_count: int


class _QwenSpeechTokenizer(Protocol):
    has_encoder: bool


class _QwenTTSModel(Protocol):
    sample_rate: int
    speech_tokenizer: _QwenSpeechTokenizer

    def generate(
        self,
        *,
        text: str,
        ref_audio: str,
        ref_text: str | None,
        lang_code: str,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        max_tokens: int,
        stream: bool,
    ) -> Iterator[_QwenGeneratedResult]: ...


class _QwenTTSModelFactory(Protocol):
    # MLX and CUDA return different provider models. The constructor validates
    # the platform-specific interface after shared backend initialization.
    def __call__(self, model_name: str, *, lazy: bool) -> object: ...


@dataclass
class _QwenGeneratedChunk:
    audio: object
    generation_limited: bool


def _require_qwen_model(model: object) -> _QwenTTSModel:
    tokenizer = getattr(model, "speech_tokenizer", None)
    if (
        not isinstance(getattr(model, "sample_rate", None), int)
        or not callable(getattr(model, "generate", None))
        or not getattr(tokenizer, "has_encoder", False)
    ):
        raise TTSConfigurationError("Qwen Base reference encoder is missing")
    return cast(_QwenTTSModel, model)


def _reference_prompt_codes(value: object) -> tuple[str, str | None]:
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], str)
        and (value[1] is None or isinstance(value[1], str))
    ):
        return value
    raise TTSConfigurationError("Qwen Base reference encoder is missing")


class QwenTTSVoiceRouterBackend(MossTTSVoiceRouterBackend):
    """Reuse the project's bounded renderer and playback with Qwen conditioning."""

    name = "qwen-tts"
    display_name = "Qwen3-TTS"
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {"stable": {}}
    capabilities = SpeechBackendCapabilities(
        voice_cloning=True,
        streaming=False,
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
        model_factory: _QwenTTSModelFactory | None = None,
        audio_output: AudioOutput | None = None,
        clock: Callable[[], float] = monotonic,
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
        asset_progress: Callable[[str], None] | None = None,
        model_progress: Callable[[AssetProgress], None] | None = None,
    ) -> None:
        if sys.platform not in {"darwin", "win32"}:
            raise TTSConfigurationError(
                "Qwen3-TTS requires Apple Silicon or Windows CUDA"
            )
        validate_volume(volume)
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
        del model_name, generation_profile  # This backend pins one tested model.
        metal_available = False
        resolved_model_factory: _QwenTTSModelFactory
        if model_factory is None:
            from vntts.huggingface_assets import download_snapshot

            if sys.platform == "darwin":
                import mlx.core as mx
                from mlx_audio.tts.utils import load_model

                if not mx.metal.is_available():
                    raise TTSConfigurationError(
                        "Qwen MLX requires an Apple Silicon GPU"
                    )
                metal_available = True
                model_path = download_snapshot(
                    QWEN_MODEL,
                    revision=QWEN_REVISION,
                    token=False,
                    asset="Qwen3-TTS model",
                    report=asset_progress,
                    progress=model_progress,
                )

                def load_qwen_model(model_name: str, *, lazy: bool) -> object:
                    return load_model(model_path, lazy=lazy)

                resolved_model_factory = load_qwen_model

            else:
                cuda_dtype = _cuda_inference_dtype()
                model_path = download_snapshot(
                    QWEN_CUDA_MODEL,
                    revision=QWEN_CUDA_REVISION,
                    token=False,
                    asset="Qwen3-TTS model",
                    report=asset_progress,
                    progress=model_progress,
                )

                def load_cuda_model(model_name: str, *, lazy: bool) -> _CudaQwenModel:
                    return _load_cuda_qwen_model(model_path, cuda_dtype)

                resolved_model_factory = load_cuda_model
        else:
            model_path = QWEN_MODEL if sys.platform == "darwin" else QWEN_CUDA_MODEL
            resolved_model_factory = model_factory
        if asset_progress is not None:
            asset_progress("Loading local Qwen3-TTS model...")
        if model_progress is not None:
            model_progress(AssetProgress("loading", "Qwen3-TTS model"))
        super().__init__(
            registry,
            narrator_reference=narrator_reference,
            language=language,
            model_name=model_path,
            volume=volume,
            # The base constructor only needs common model state before Qwen
            # overrides all MOSS-specific generation and prompt-code hooks.
            model_factory=cast(_MossTTSModelFactory, resolved_model_factory),
            audio_output=audio_output,
            clock=clock,
            audio_cache_size=audio_cache_size,
            playback_latency=playback_latency,
            runtime_directory=runtime_directory,
            prompt_cache_directory=prompt_cache_directory,
            persistent_audio_cache_directory=persistent_audio_cache_directory,
            persistent_audio_cache_max_entries=persistent_audio_cache_max_entries,
            prompt_code_loader=prompt_code_loader,
            prompt_code_saver=prompt_code_saver,
            array_evaluator=array_evaluator,
            cached_stream_chunk_seconds=cached_stream_chunk_seconds,
            streaming_first_chunk_frames=streaming_first_chunk_frames,
            streaming_interval=streaming_interval,
            generation_profile="stable",
            playback_consumer_join_timeout=playback_consumer_join_timeout,
        )
        self.narrator_speaker = "Qwen reference voice"
        self.language = "English"
        self.device = (
            "cuda"
            if sys.platform == "win32"
            else "metal"
            if metal_available
            else "unknown"
        )
        if sys.platform == "win32":
            import torch

            self.torch = torch
        else:
            self._qwen_model = _require_qwen_model(self.model)
            if not self._qwen_model.speech_tokenizer.has_encoder:
                raise TTSConfigurationError("Qwen Base reference encoder is missing")

    def _resolve_prompt_codes(self, character: str) -> tuple[str, object]:
        return self._resolve_conditioning_prompt(
            character, self._resolve_conditioning(character)
        )

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: _MossVoiceConditioning
    ) -> tuple[str, object]:
        voice_key, source = conditioning.voice_key, conditioning.source
        transcript = conditioning.reference_transcript
        if sys.platform == "win32":
            prompt = self.prompt_audio_codes.get(conditioning.cache_identity)
            if prompt is None:
                prompt = self.model.create_voice_clone_prompt(
                    ref_audio=str(source),
                    ref_text=transcript,
                    x_vector_only_mode=transcript is None,
                )
                self.prompt_audio_codes[conditioning.cache_identity] = prompt
            return voice_key, prompt
        return voice_key, (str(source), transcript)

    def _resolve_voice_source(self, character: str) -> tuple[str, Path]:
        voice_key, source = resolve_required_voice_reference(
            self.registry,
            character,
            self.narrator_reference,
            backend_name="Qwen3-TTS",
            missing_message="Qwen3-TTS requires a voice reference recording.",
            error_type=TTSConfigurationError,
        )
        return str(voice_key), Path(source)

    def _resolve_conditioning(self, character: str) -> _MossVoiceConditioning:
        voice_key, source = self._resolve_voice_source(character)
        voice = self.registry.resolve(character)
        if (
            voice is not None
            and voice.references
            and Path(voice.references[0]).expanduser().resolve() == source
        ):
            transcript = (voice.reference_transcript or "").strip() or None
        else:
            transcript = self._reference_transcript(source)
        return self._reference_conditioning(voice_key, source, transcript)

    def _reference_transcript(
        self, source: Path, *, voice_key: str | None = None
    ) -> str | None:
        candidates = [
            voice
            for voice in (
                *self.registry.unique_voices(),
                *(
                    voice
                    for voice in self.registry.assignments.values()
                    if voice is not None
                ),
            )
            if voice.references
            and Path(voice.references[0]).expanduser().resolve() == source
        ]
        preferred = [voice for voice in candidates if voice.speaker == voice_key]
        transcripts = {
            voice.reference_transcript.strip()
            for voice in preferred or candidates
            if voice.reference_transcript and voice.reference_transcript.strip()
        }
        # Ambiguous metadata cannot safely condition an exact reference transcript.
        return next(iter(transcripts)) if len(transcripts) == 1 else None

    def _reference_conditioning(
        self, voice_key: str, source: Path, transcript: str | None
    ) -> _MossVoiceConditioning:
        identity = self.persistent_cache_keys.key(
            voice_key="qwen-conditioning-v2",
            source=source,
            text="",
            speed=1.0,
            reference_transcript=transcript,
        )
        return _MossVoiceConditioning(voice_key, source, identity, transcript)

    def _persistent_cache_key(
        self,
        voice_key: str,
        text: str,
        source: Path,
        *,
        seed: int | None = None,
        generation_profile: str | None = None,
        generation_options: Mapping[str, float] | None = None,
    ) -> str:
        # Legacy callers do not carry the selected voice's resolved binding.
        source = source.expanduser().resolve()
        transcript = self._reference_transcript(source, voice_key=voice_key)
        conditioning = self._reference_conditioning(voice_key, source, transcript)
        return self._persistent_conditioning_key(
            conditioning,
            text,
            seed=seed,
            generation_profile=generation_profile,
            generation_options=generation_options,
        )

    def _persistent_conditioning_key(
        self,
        conditioning: _MossVoiceConditioning,
        text: str,
        *,
        seed: int | None = None,
        generation_profile: str | None = None,
        generation_options: Mapping[str, float] | None = None,
    ) -> str:
        transcript = conditioning.reference_transcript
        max_seconds = moss_generation_limits(text)[1]
        return self.persistent_cache_keys.key(
            voice_key=conditioning.cache_identity,
            source=conditioning.source,
            text=text,
            speed=self.speed,
            reference_transcript=transcript,
            conditioning_mode="full-reference" if transcript else "speaker-only",
            language="English",
            profile=generation_profile or self.generation_profile,
            seed=seed,
            max_tokens=max(1, math.floor(max_seconds * 12.5)),
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            repetition_penalty=1.5,
        )

    def _prepare_request(self, request: SynthesisRequest) -> MossTTSPreparedSpeech:
        prepared = super()._prepare_request(request)
        return replace(
            prepared,
            max_tokens=max(1, math.floor(prepared.max_audio_seconds * 12.5)),
        )

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_MossGeneratedChunk]:
        if sys.platform == "win32":
            import torch

            if request.seed is not None:
                torch.manual_seed(request.seed)
            with torch.inference_mode():
                wavs, sample_rate = cast(
                    _CudaQwenModel, self.model
                ).generate_voice_clone(
                    text=prepared.text,
                    language="English",
                    voice_clone_prompt=prepared.prompt_audio_codes,
                    max_new_tokens=prepared.max_tokens,
                    temperature=0.9,
                    top_k=50,
                    top_p=1.0,
                    repetition_penalty=1.5,
                )
            if sample_rate != self.sample_rate:
                raise TTSConfigurationError(
                    f"Qwen3-TTS returned unexpected sample rate {sample_rate}"
                )
            yield _QwenGeneratedChunk(audio=wavs[0], generation_limited=False)
            return
        if request.seed is not None:
            import mlx.core as mx

            mx.random.seed(request.seed)
        reference_audio, reference_text = _reference_prompt_codes(
            prepared.prompt_audio_codes
        )
        for result in self._qwen_model.generate(
            text=prepared.text,
            ref_audio=reference_audio,
            ref_text=reference_text,
            lang_code="English",
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            repetition_penalty=1.5,
            max_tokens=prepared.max_tokens,
            stream=False,
        ):
            yield _QwenGeneratedChunk(
                audio=result.audio,
                generation_limited=result.token_count >= prepared.max_tokens,
            )
