"""Local Fish S2 Pro cloning and shared voice conditioning."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

import numpy as np

from vntts.authoring.audio_events import fish_audio_event_text
from vntts.document_identity import canonical_document_sha256
from vntts.fish_batch import FISH_BASE_BATCH_SIZE, FISH_MAX_BATCH_SIZE
from vntts.fish_context import validate_fish_instruction
from vntts.fish_model import (
    MODEL_IDENTITY,
    fish_load_directory,
    fish_model_directory,
    fish_model_identity,
)
from vntts.runtime_platform import is_windows_x64
from vntts.services.tts_engine import TTSConfigurationError, TTSSynthesisError
from vntts.speech_backend import (
    MossTTSPreparedSpeech,
    MossTTSVoiceRouterBackend,
    _MossVoiceConditioning,
)
from vntts.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.voices import (
    CharacterVoiceRegistry,
    reference_transcript_for_source,
    resolve_required_voice_reference,
)

FISH_NARRATOR = "Fish S2 Pro reference voice"
FISH_MODEL_IDENTITY = MODEL_IDENTITY
_FISH_MAX_DECODE_BATCH_FRAMES = 384


@cache
def load_fish_cuda() -> None:
    """Initialize the worker GPU before importing MLX Audio or opening weights."""
    from vntts.fish_cuda import prepare_fish_cuda

    if not prepare_fish_cuda():
        raise TTSConfigurationError("Fish S2 Pro requires an NVIDIA driver on Windows")
    import mlx.core as mx

    # cuda.is_available() reports the compiled backend even with zero devices.
    if not mx.cuda.is_available() or not mx.is_available(mx.gpu):
        raise TTSConfigurationError(
            "Fish S2 Pro requires an NVIDIA CUDA GPU and a compatible driver on Windows"
        )
    mx.set_default_device(mx.gpu)
    from vntts.fish_cuda_memory import configure_fish_cuda_memory

    configure_fish_cuda_memory(mx)


class _FishGeneration(Protocol):
    audio: object
    sample_rate: int
    token_count: int


class _FishTokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


class _FishConversation(Protocol):
    messages: list[object]


class _FishCodes(Protocol):
    shape: tuple[int, ...]


class _FishCodec(Protocol):
    frame_length: int
    encoder: Any

    def quantizer(self, features: object) -> Any: ...

    def reset_streaming_state(self) -> None: ...


def _encode_cuda_reference(
    codec: _FishCodec, audio: Any, cancelled: Callable[[], bool] | None
) -> object | None:
    """Bound the high-resolution activations of the pinned Fish S1 DAC."""
    import mlx.core as mx

    # load_audio supplies mono samples. Match DAC.encode's right padding once.
    frame = codec.frame_length
    waveform = mx.pad(audio[None, None, :], [(0, 0), (0, 0), (0, -audio.size % frame)])
    layers = codec.encoder.block
    # The initial causal conv and the next three conv blocks downsample by
    # 2 * 4 * 8. One 2048-sample frame covers their entire left context
    # (6 + 80 + 2*82 + 8*86 samples) and keeps all strides aligned.
    block_size = 16 * frame
    parts = []
    for start in range(0, waveform.shape[-1], block_size):
        if cancelled and cancelled():
            return None
        overlap = frame if start else 0
        part = waveform[..., start - overlap : start + block_size]
        for layer in layers[:4]:
            part = layer(part)
        part = part[..., overlap // 64 :]
        mx.eval(part)  # Release this block's intermediates before the next one.
        parts.append(part)
    if cancelled and cancelled():
        return None
    # Run attention and quantization once over the complete feature sequence.
    features = mx.concatenate(parts, axis=-1)
    for layer in layers[4:]:
        features = layer(features)
    codes: object = codec.quantizer(features).codes[0]
    mx.eval(codes)
    return codes


class _FishModel(Protocol):
    tokenizer: _FishTokenizer
    codec: _FishCodec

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

    def _generate_codes_for_text_batch(
        self,
        conversations: list[object],
        batch_texts: list[str],
        *,
        max_new_tokens: int,
        top_p: float,
        top_k: int,
        temperature: float,
    ) -> list[_FishCodes]: ...

    def _decode_codes_batch(self, codes: list[_FishCodes]) -> list[object]: ...


@dataclass(frozen=True)
class _FishChunk:
    audio: object
    generation_limited: bool = False


class FishVoiceRouterBase(MossTTSVoiceRouterBackend):
    name = "fish-s2-pro"
    display_name = "Fish S2 Pro"
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {"stable": {}}

    last_reference_audio_ms: int | None = None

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
        self.last_reference_audio_ms = None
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

    def _batch_results(
        self,
        requests: Sequence[SynthesisRequest],
        prepared: Sequence[MossTTSPreparedSpeech],
        generated: Mapping[int, tuple[object, int]],
        token_budgets: Sequence[int],
        started: float,
    ) -> list[SynthesisResult]:
        elapsed_ms = (self.clock() - started) * 1000
        results = []
        for index, (request, item) in enumerate(zip(requests, prepared, strict=True)):
            completion = SynthesisCompletion.COMPLETE
            if self.playback_stop.is_set() or request.cancellation_requested():
                pcm = np.empty((0, 1), dtype=np.float32)
                completion = SynthesisCompletion.CANCELLED
            else:
                waveform, token_count = generated[index]
                pcm = self._to_numpy_audio(waveform)
                if not pcm.size:
                    raise TTSSynthesisError("Fish S2 Pro generated no audio")
                max_samples = max(1, round(self.sample_rate * item.max_audio_seconds))
                if len(pcm) > max_samples or token_count >= token_budgets[index]:
                    completion = SynthesisCompletion.LIMITED
                pcm = pcm[:max_samples]
            results.append(
                SynthesisResult(
                    pcm,
                    self.sample_rate,
                    completion,
                    SynthesisLimits(item.max_tokens, item.max_audio_seconds),
                    SynthesisTiming(elapsed_ms if pcm.size else None, elapsed_ms),
                    SynthesisDiagnostics(
                        self.name,
                        "fresh-generation",
                        item.generation_profile,
                        item.seed,
                        int(bool(pcm.size)),
                        len(pcm),
                    ),
                )
            )
        return results


class FishTTSVoiceRouterBackend(FishVoiceRouterBase):
    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        model_name: str | None = None,
        asset_progress: Callable[[str], None] | None = None,
        startup_stage: Callable[[str], None] | None = None,
        **options: Any,
    ) -> None:
        from platform import machine, system

        cuda = is_windows_x64()
        if not cuda and (system() != "Darwin" or machine() != "arm64"):
            raise TTSConfigurationError(
                "Fish S2 Pro requires Apple Silicon or Windows x64 with NVIDIA CUDA"
            )
        model_source = model_name

        def load_fish_model(model_name: str, *, lazy: bool) -> Any:
            if cuda:
                load_fish_cuda()

            import mlx.core as mx
            from mlx_audio.tts.utils import load_model

            if not cuda and not mx.metal.is_available():
                raise TTSConfigurationError("Fish S2 Pro requires an Apple Silicon GPU")
            if asset_progress is not None:
                asset_progress("Verifying local Fish S2 Pro weights...")
            model_path = fish_model_directory(model_source)
            if startup_stage:
                startup_stage("verify-weights")
            if asset_progress is not None:
                asset_progress("Loading Fish S2 Pro...")
            self._mlx = mx
            with fish_load_directory(model_path) as directory:
                if startup_stage:
                    startup_stage("stage-files")
                model = load_model(directory, lazy=lazy)
                if startup_stage:
                    startup_stage("load-model")
                return model

        super().__init__(
            registry,
            model_factory=load_fish_model,
            model_name=fish_model_identity(model_source),
            **options,
        )
        self._fish_model = cast(_FishModel, self.model)
        self.narrator_speaker = FISH_NARRATOR
        self.device = "cuda" if cuda else "metal"
        self.last_reference_audio_ms: int | None = None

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
                if self.device == "cuda":
                    self.last_reference_audio_ms = round(
                        audio.size * 1000 / self.sample_rate
                    )
                    tokens = _encode_cuda_reference(
                        self._fish_model.codec, audio, conditioning.cancelled
                    )
                    if tokens is None:
                        return conditioning.voice_key, None
                    transcripts = [conditioning.reference_transcript or ""]
                    codes = [tokens]
                else:
                    transcripts, codes = self._fish_model._prepare_reference_prompt(
                        audio, conditioning.reference_transcript
                    )
                    if len(transcripts) != 1 or len(codes) != 1:
                        raise ValueError(
                            "Fish S2 Pro requires one encoded voice reference"
                        )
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

    def render_batch(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        """Render independent lanes without reading or populating scalar caches."""
        if not 1 <= len(requests) <= FISH_MAX_BATCH_SIZE:
            raise TTSConfigurationError(
                f"Fish S2 Pro batches require 1 to {FISH_MAX_BATCH_SIZE} requests"
            )
        if any(not isinstance(request, SynthesisRequest) for request in requests):
            raise TTSConfigurationError(
                "Fish S2 Pro received an invalid render request"
            )
        requests = [
            replace(request, cache_policy=SynthesisCachePolicy.BYPASS)
            for request in requests
        ]
        if self.device == "cuda":
            return [self.render(request).collect() for request in requests]
        prepared = [self._prepare_request(request) for request in requests]
        text_budgets = [self._text_token_budget(item.text) for item in prepared]
        max_tokens = max(item.max_tokens for item in prepared)
        # The runtime takes one ceiling and RNG seed for the entire batch.
        token_budgets = [
            min(item.max_tokens, budget)
            for item, budget in zip(prepared, text_budgets, strict=True)
        ]
        if len({item.seed for item in prepared}) != 1 or any(
            min(max_tokens, budget) != lane_budget
            for budget, lane_budget in zip(text_budgets, token_budgets, strict=True)
        ):
            return [self.render(request).collect() for request in requests]

        import mlx.core as mx
        from mlx_audio.tts.models.fish_qwen3_omni.prompt import (
            Conversation,
            Message,
            TextPart,
        )

        self.playback_stop.clear()
        started = self.clock()
        active = [
            index
            for index, request in enumerate(requests)
            if not request.cancellation_requested()
        ]
        generated: dict[int, tuple[object, int]] = {}
        try:
            with self.model_lock:
                if active:
                    texts = [f"<|speaker:0|>{prepared[index].text}" for index in active]
                    conversations = []
                    for index, text in zip(active, texts, strict=True):
                        base = cast(
                            _FishConversation, prepared[index].prompt_audio_codes
                        )
                        conversation = Conversation(list(base.messages))
                        conversation.append(
                            Message(
                                role="user",
                                parts=[TextPart(text)],
                                add_im_start=True,
                                add_im_end=True,
                            )
                        )
                        conversations.append(conversation)
                    if prepared[0].seed is not None:
                        mx.random.seed(prepared[0].seed)
                    codes = self._fish_model._generate_codes_for_text_batch(
                        conversations,
                        texts,
                        max_new_tokens=max_tokens,
                        top_p=0.7,
                        top_k=30,
                        temperature=0.7,
                    )
                    # The codec pads every lane to the longest code sequence.
                    width = len(active)
                    longest = max(frames.shape[1] for frames in codes)
                    if longest * width > _FISH_MAX_DECODE_BATCH_FRAMES:
                        # Even a pair of long lines can exceed the decode budget.
                        # Keep a single waveform intact regardless of its length.
                        width = min(
                            FISH_BASE_BATCH_SIZE,
                            max(1, _FISH_MAX_DECODE_BATCH_FRAMES // longest),
                        )
                    for start in range(0, len(active), width):
                        chunk = slice(start, start + width)
                        decoded = self._fish_model._decode_codes_batch(codes[chunk])
                        # Finish lazy codec work before constructing the next graph.
                        mx.eval(*decoded)
                        for index, frames, waveform in zip(
                            active[chunk], codes[chunk], decoded, strict=True
                        ):
                            generated[index] = (waveform, frames.shape[1])
        except TTSConfigurationError, TTSSynthesisError:
            raise
        except Exception as error:
            if not self.playback_stop.is_set() and not all(
                request.cancellation_requested() for request in requests
            ):
                raise TTSSynthesisError(str(error)) from error

        return self._batch_results(
            requests, prepared, generated, token_budgets, started
        )

    def _text_token_budget(self, text: str) -> int:
        tagged = f"<|speaker:0|>{text}"
        return max(32, len(self._fish_model.tokenizer.encode(tagged)) * 12)

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_FishChunk]:
        import mlx.core as mx

        if prepared.seed is not None:
            mx.random.seed(prepared.seed)
        text = f"<|speaker:0|>{prepared.text}"
        # Match the pinned runtime's per-turn semantic-token ceiling.
        budget = min(prepared.max_tokens, self._text_token_budget(prepared.text))
        frames = 0
        stream = self._fish_model._generate_stream(
            base_conversation=prepared.prompt_audio_codes,
            batches=[text],
            max_tokens=budget,
            top_p=0.7,
            top_k=30,
            temperature=0.7,
            speed=1.0,
            streaming_interval=self.streaming_interval,
        )
        try:
            for result in stream:
                if result.sample_rate != self.sample_rate:
                    raise TTSConfigurationError(
                        "Fish S2 Pro returned an unexpected sample rate"
                    )
                frames += result.token_count
                yield _FishChunk(result.audio, generation_limited=frames >= budget)
        finally:
            # The codec otherwise keeps decoder buffers and KV caches until
            # the next stream, even while encoding a different reference.
            self._fish_model.codec.reset_streaming_state()
