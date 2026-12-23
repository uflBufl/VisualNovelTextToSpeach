"""Local Fish cloning and shared voice conditioning."""

from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, ClassVar, Protocol, cast

import numpy as np

from vntts.audio.events import fish_audio_event_text
from vntts.speech.backends.fish.batch import FISH_BASE_BATCH_SIZE, FISH_MAX_BATCH_SIZE
from vntts.speech.backends.fish.context import validate_fish_instruction
from vntts.speech.backends.fish.model import (
    FISH_NARRATOR,
    MODEL_IDENTITY,
    fish_load_directory,
    fish_model_directory,
    fish_model_identity,
    is_fish_drama,
)
from vntts.speech.backends.streaming import (
    PreparedStreamingSpeech,
    StreamingVoiceRouterBackend,
    VoiceConditioning,
)
from vntts.speech.cache import resolved_file_identity
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.synthesis import (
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
    resolve_required_voice_reference,
)

FISH_MODEL_IDENTITY = MODEL_IDENTITY
_FISH_MAX_DECODE_BATCH_FRAMES = 384
_DRAMA_CACHE_BYTES = 768 * 1024**2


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
    def reset_streaming_state(self) -> None: ...


class _DramaCodec(_FishCodec, Protocol):
    frame_length: int


class _DramaGeneration(_FishGeneration, Protocol):
    segment_idx: int


class _DramaModel(Protocol):
    codec: _DramaCodec

    def generate(
        self,
        *,
        text: str,
        ref_audio: str,
        ref_text: str,
        max_tokens: int,
        stream: bool,
        first_chunk_frames: int,
        streaming_interval: float,
    ) -> Generator[_DramaGeneration, None, None]: ...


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


class FishVoiceRouterBase(StreamingVoiceRouterBackend):
    name = "fish-s2-pro"
    display_name = "Fish S2 Pro"
    narrator_speaker = FISH_NARRATOR
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {"stable": {}}

    def _resolve_conditioning(self, character: str) -> VoiceConditioning:
        reference = resolve_required_voice_reference(
            self.registry,
            character,
            self.narrator_reference,
            backend_name=self.display_name,
            missing_message=f"{self.display_name} requires a voice reference recording.",
            error_type=TTSConfigurationError,
            use_registry_narrator=True,
        )

        voice_key, source = reference.voice_key, reference.source
        transcript = reference.transcript(self.registry)
        source_identity = resolved_file_identity(source)
        identity = self.persistent_cache_keys.key(
            voice_key=voice_key,
            source_identity=source_identity,
            text="",
            speed=1.0,
            reference_transcript=transcript,
        )
        return VoiceConditioning(
            voice_key, source, source_identity, identity, transcript
        )

    def _prepare_request(self, request: SynthesisRequest) -> PreparedStreamingSpeech:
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
        prepared: Sequence[PreparedStreamingSpeech],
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

        model_source = model_name
        self._is_drama = is_fish_drama(model_source)
        if self._is_drama:
            self.display_name = "Fish Drama 3"
        if system() != "Darwin" or machine() != "arm64":
            raise TTSConfigurationError(
                f"{self.display_name} MLX requires Apple Silicon"
            )

        def load_fish_model(model_name: str, *, lazy: bool) -> Any:
            import mlx.core as mx
            from mlx_audio.tts.utils import load_model

            if not mx.metal.is_available():
                raise TTSConfigurationError(
                    f"{self.display_name} requires an Apple Silicon GPU"
                )
            if asset_progress is not None:
                asset_progress(f"Verifying local {self.display_name} weights...")
            model_path = fish_model_directory(model_source)
            if startup_stage:
                startup_stage("verify-weights")
            if asset_progress is not None:
                asset_progress(f"Loading {self.display_name}...")
            self._mlx = mx
            if self._is_drama:
                mx.set_cache_limit(_DRAMA_CACHE_BYTES)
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
        self.device = "metal"

    def _conditioning_for_request(self, request: SynthesisRequest) -> VoiceConditioning:
        if not self._is_drama:
            return super()._conditioning_for_request(request)
        # Drama encodes the recording with its transcript on the first render.
        # An unused voice without a transcript must not block startup.
        conditioning = self._resolve_conditioning(request.voice)
        if conditioning.reference_transcript is None:
            raise TTSConfigurationError(
                f"Fish Drama 3 requires a transcript for the selected voice recording ({request.voice})."
            )
        return conditioning

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: VoiceConditioning
    ) -> tuple[str, object]:
        if self._is_drama:
            prompt = (str(conditioning.source), conditioning.reference_transcript)
            self.prompt_audio_codes[conditioning.cache_identity] = prompt
            return conditioning.voice_key, prompt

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

    def render_batch(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        """Render independent lanes without reading or populating scalar caches."""
        if not 1 <= len(requests) <= FISH_MAX_BATCH_SIZE:
            raise TTSConfigurationError(
                f"{self.display_name} batches require 1 to {FISH_MAX_BATCH_SIZE} requests"
            )
        if any(not isinstance(request, SynthesisRequest) for request in requests):
            raise TTSConfigurationError(
                f"{self.display_name} received an invalid render request"
            )
        requests = [
            replace(request, cache_policy=SynthesisCachePolicy.BYPASS)
            for request in requests
        ]
        prepared = [self._prepare_request(request) for request in requests]
        if self._is_drama:
            self.playback_stop.clear()
            return [
                self._render_prepared(item, request).collect()
                for item, request in zip(prepared, requests, strict=True)
            ]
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

    def _prepare_request(self, request: SynthesisRequest) -> PreparedStreamingSpeech:
        prepared = super()._prepare_request(request)
        if not self._is_drama:
            return prepared

        model = cast(_DramaModel, self.model)
        frame_rate = self.sample_rate / model.codec.frame_length
        return replace(
            prepared,
            max_tokens=min(
                prepared.max_tokens, ceil(prepared.max_audio_seconds * frame_rate)
            ),
        )

    def _generate(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> Iterator[_FishChunk]:
        import mlx.core as mx

        if prepared.seed is not None:
            mx.random.seed(prepared.seed)
        if self._is_drama:
            yield from self._generate_drama(prepared, request)
            return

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

    def _generate_drama(
        self, prepared: PreparedStreamingSpeech, request: SynthesisRequest
    ) -> Iterator[_FishChunk]:
        model = cast(_DramaModel, self.model)
        audio, transcript = cast(tuple[str, str], prepared.prompt_audio_codes)
        stream = model.generate(
            text=prepared.text,
            ref_audio=audio,
            ref_text=transcript,
            max_tokens=prepared.max_tokens,
            stream=True,
            first_chunk_frames=self.streaming_first_chunk_frames,
            streaming_interval=self.streaming_interval,
        )
        segment_index, segment_frames = 0, 0
        try:
            with closing(stream):
                for result in stream:
                    if self.playback_stop.is_set() or request.cancellation_requested():
                        return
                    if result.sample_rate != self.sample_rate:
                        raise TTSConfigurationError(
                            "Fish Drama 3 returned an unexpected sample rate"
                        )
                    if result.segment_idx != segment_index:
                        segment_index = result.segment_idx
                        segment_frames = 0
                    # The runtime reports frames per stream piece and applies
                    # max_tokens separately to each text segment.
                    segment_frames += result.token_count
                    if result.token_count:
                        yield _FishChunk(
                            result.audio,
                            generation_limited=segment_frames >= prepared.max_tokens,
                        )
        finally:
            model.codec.reset_streaming_state()
