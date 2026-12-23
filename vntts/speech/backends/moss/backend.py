"""Local MOSS-TTS model loading and generation on Apple Silicon."""

import os
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Protocol, cast

from vntts.speech.backends.moss.profiles import (
    default_moss_tts_model,
    moss_tts_generation_profiles,
)
from vntts.speech.backends.streaming import (
    GeneratedChunk,
    PreparedStreamingSpeech,
    StreamingModel,
    StreamingVoiceRouterBackend,
    VoiceConditioning,
)
from vntts.speech.cache import resolved_file_identity, voice_artifact_cache_path
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.activation import activate_backend_runtime
from vntts.speech.synthesis import SynthesisRequest
from vntts.voices import ResolvedVoiceReference, resolve_required_voice_reference


class _MossGenerationResult(GeneratedChunk, Protocol):
    token_count: int


@dataclass(frozen=True)
class _MossChunk:
    audio: object
    generation_limited: bool


class MossTTSVoiceRouterBackend(StreamingVoiceRouterBackend):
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
    narrator_speaker = "MOSS reference voice"

    def _resolve_model_name(self, model_name: object) -> str:
        return str(
            model_name
            or os.environ.get("VNTTS_MOSS_MODEL", "")
            or default_moss_tts_model
        )

    def _load_default_model(
        self,
        runtime_directory: str | Path | None,
        asset_progress: Callable[[str], None] | None,
    ) -> StreamingModel:
        runtime_site_packages = activate_moss_tts_runtime(runtime_directory)
        try:
            import mlx.core as mx
            from mlx_audio.tts import load
            from mlx_audio.utils import DEFAULT_ALLOW_PATTERNS, get_model_name_parts

            from vntts.speech.backends.moss.mlx_assets import codec_source, open_asset
        except ImportError as error:
            raise TTSConfigurationError(
                f"MOSS-TTS could not be imported from {runtime_site_packages}: {error}"
            ) from error
        from vntts.speech.backends.moss.compat import (
            install_moss_quantized_codec_compat,
        )

        install_moss_quantized_codec_compat()
        self._mlx = mx
        report = asset_progress or (lambda _message: None)
        with open_asset(
            "model", self.model_name, DEFAULT_ALLOW_PATTERNS, report
        ) as model_dir:
            # Materialize on the startup thread before another MLX stream uses the weights.
            model: StreamingModel = load(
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

    def _resolve_conditioning(self, character: str) -> VoiceConditioning:
        reference = self._resolve_voice_source(character)
        return VoiceConditioning(
            reference.voice_key,
            reference.source,
            resolved_file_identity(reference.source),
        )

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: VoiceConditioning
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

    def _resolve_voice_source(self, character: str) -> ResolvedVoiceReference:
        return resolve_required_voice_reference(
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

    def _generate(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> Iterator[GeneratedChunk]:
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
        stream = self.model.generate(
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
        frame_count = 0
        try:
            for result in cast(Iterator[_MossGenerationResult], stream):
                # Each local generation step emits one codec frame or samples
                # EOS without a frame. The runtime reports new frames per chunk.
                frame_count += result.token_count
                yield _MossChunk(result.audio, frame_count >= prepared.max_tokens)
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()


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
