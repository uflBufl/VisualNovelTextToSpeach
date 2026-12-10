"""Local Fish S2 Pro cloning through the isolated Apple Silicon worker."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

from vntts.authoring.audio_events import fish_audio_event_text
from vntts.document_identity import canonical_document_sha256
from vntts.fish_context import validate_fish_instruction
from vntts.fish_model import MODEL_IDENTITY as FISH_MODEL_IDENTITY
from vntts.fish_model import fish_model_directory
from vntts.services.tts_engine import TTSConfigurationError
from vntts.speech_backend import (
    MossTTSPreparedSpeech,
    MossTTSVoiceRouterBackend,
    _MossVoiceConditioning,
)
from vntts.synthesis import SynthesisCachePolicy, SynthesisRequest
from vntts.voices import (
    CharacterVoiceRegistry,
    reference_transcript_for_source,
    resolve_required_voice_reference,
)

FISH_NARRATOR = "Fish S2 Pro reference voice"


class _FishGeneration(Protocol):
    audio: object
    sample_rate: int
    token_count: int


class _FishTokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


class _FishModel(Protocol):
    tokenizer: _FishTokenizer

    def _prepare_reference_prompt(
        self, audio: object, text: str | None
    ) -> tuple[list[str], list[object]]: ...

    def _build_conversation(
        self, texts: list[str], codes: list[object], *, instruct: str | None = None
    ) -> object: ...

    def _generate_stream(
        self,
        *,
        base_conversation: object,
        batches: list[str],
        max_tokens: int,
        top_p: float,
        top_k: int,
        temperature: float,
        speed: float,
        streaming_interval: float,
    ) -> Iterator[_FishGeneration]: ...


@dataclass(frozen=True)
class _FishChunk:
    audio: object
    generation_limited: bool = False


class FishTTSVoiceRouterBackend(MossTTSVoiceRouterBackend):
    name = "fish-s2-pro"
    display_name = "Fish S2 Pro"
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {"stable": {}}

    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        model_name: str | None = None,
        asset_progress: Callable[[str], None] | None = None,
        **options: Any,
    ) -> None:
        from platform import machine, system

        if system() != "Darwin" or machine() != "arm64":
            raise TTSConfigurationError("Fish S2 Pro requires Apple Silicon")
        model_source = model_name

        def load_fish_model(model_name: str, *, lazy: bool) -> Any:
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model

            if not mx.metal.is_available():
                raise TTSConfigurationError("Fish S2 Pro requires an Apple Silicon GPU")
            if asset_progress is not None:
                asset_progress("Verifying local Fish S2 Pro weights...")
            model_path = fish_model_directory(model_source)
            if asset_progress is not None:
                asset_progress("Loading Fish S2 Pro...")
            self._mlx = mx
            return load_model(model_path, lazy=lazy)

        super().__init__(
            registry,
            model_factory=load_fish_model,
            model_name=FISH_MODEL_IDENTITY,
            **options,
        )
        self._fish_model = cast(_FishModel, self.model)
        self.narrator_speaker = FISH_NARRATOR
        self.device = "metal"

    def _resolve_conditioning(self, character: str) -> _MossVoiceConditioning:
        narrator_reference = self.narrator_reference
        if narrator_reference is None:
            narrator = self.registry.resolve("Narrator")
            if narrator is not None and narrator.references:
                narrator_reference = narrator.references[0]
        voice_key, source = resolve_required_voice_reference(
            self.registry,
            character,
            narrator_reference,
            backend_name=self.display_name,
            missing_message="Fish S2 Pro requires a voice reference recording.",
            error_type=TTSConfigurationError,
        )
        voice = self.registry.resolve(character)
        if (
            voice
            and voice.references
            and Path(voice.references[0]).expanduser().resolve() == source
        ):
            transcript = (voice.reference_transcript or "").strip() or None
        else:
            transcript = reference_transcript_for_source(self.registry, source)
        identity = self.persistent_cache_keys.key(
            voice_key=voice_key,
            source=source,
            text="",
            speed=1.0,
            reference_transcript=transcript,
        )
        return _MossVoiceConditioning(voice_key, source, identity, transcript)

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: _MossVoiceConditioning
    ) -> tuple[str, object]:
        from mlx_audio.utils import load_audio

        key = conditioning.cache_identity
        try:
            if key not in self.prompt_audio_codes:
                audio = load_audio(
                    str(conditioning.source), sample_rate=self.sample_rate
                )
                transcripts, codes = self._fish_model._prepare_reference_prompt(
                    audio, conditioning.reference_transcript
                )
                if len(transcripts) != 1 or len(codes) != 1:
                    raise ValueError("Fish S2 Pro requires one encoded voice reference")
                self.prompt_audio_codes[key] = transcripts, codes
            transcripts, codes = cast(
                tuple[list[str], list[object]], self.prompt_audio_codes[key]
            )
            conversation = self._fish_model._build_conversation(
                transcripts, codes, instruct=conditioning.instruction
            )
        except Exception as error:
            raise TTSConfigurationError(
                f"Fish S2 Pro could not prepare voice {conditioning.voice_key!r}: {error}"
            ) from error
        return conditioning.voice_key, conversation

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
            conditioning.cache_identity,
            text,
            conditioning.source,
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

    def _prepare_request(self, request: SynthesisRequest) -> MossTTSPreparedSpeech:
        prepared = super()._prepare_request(request)
        return replace(prepared, max_tokens=min(prepared.max_tokens, 512))

    def _validate_render_request(
        self, request: SynthesisRequest
    ) -> tuple[str, str, dict[str, float], SynthesisCachePolicy]:
        try:
            validate_fish_instruction(request.instruction)
        except ValueError as error:
            raise TTSConfigurationError(str(error)) from error
        return super()._validate_render_request(
            replace(request, text=fish_audio_event_text(request.text or ""))
        )

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_FishChunk]:
        import mlx.core as mx

        if prepared.seed is not None:
            mx.random.seed(prepared.seed)
        text = f"<|speaker:0|>{prepared.text}"
        # Match the pinned runtime's per-turn semantic-token ceiling.
        budget = min(
            prepared.max_tokens,
            max(32, len(self._fish_model.tokenizer.encode(text)) * 12),
        )
        frames = 0
        for result in self._fish_model._generate_stream(
            base_conversation=prepared.prompt_audio_codes,
            batches=[text],
            max_tokens=budget,
            top_p=0.7,
            top_k=30,
            temperature=0.7,
            speed=1.0,
            streaming_interval=self.streaming_interval,
        ):
            if result.sample_rate != self.sample_rate:
                raise TTSConfigurationError(
                    "Fish S2 Pro returned an unexpected sample rate"
                )
            frames += result.token_count
            yield _FishChunk(result.audio, generation_limited=frames >= budget)
