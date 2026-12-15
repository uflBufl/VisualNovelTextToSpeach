"""ZONOS3-Mini voice cloning and incremental MLX synthesis."""

from __future__ import annotations

import math
import queue
import sys
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Protocol, cast

import numpy as np

from vntts.huggingface_assets import AssetProgress
from vntts.speech.backends import (
    MossTTSPreparedSpeech,
    MossTTSVoiceRouterBackend,
    _MossGeneratedChunk,
    _MossTTSModelFactory,
    _MossVoiceConditioning,
)
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.runtime import _source_identity
from vntts.speech.synthesis import SynthesisRequest
from vntts.voices import ZONOS_AUTO_SPEAKER, CharacterVoiceRegistry, is_narrator
from vntts.zonos_model import MODEL_REPO, MODEL_REVISION

ZONOS_MODEL = MODEL_REPO
# Weights and implementation are both part of the audio/conditioning identity.
ZONOS_MODEL_IDENTITY = (
    f"{ZONOS_MODEL}@{MODEL_REVISION}"
    ":mlx-a50e14117d99181ba7f28047b451ba03ba1a09a9:embedding-prefix-v1"
)
ZONOS_ANNOUNCEMENT_PROFILE = "aligned-announcement-v1"
_ANNOUNCEMENT_ASSETS = Path(__file__).with_name("zonos_assets")


@dataclass
class _GeneratedChunk:
    audio: object
    generation_limited: bool = False


class _ZonosModel(Protocol):
    sample_rate: int

    def encode_reference_audio(self, source: str) -> object: ...

    def generate(
        self,
        *,
        text: str,
        speaker: object,
        max_tokens: int,
        seed: int | None,
        cancelled: Callable[[], bool],
        announcement: bool = False,
    ) -> Iterator[_MossGeneratedChunk]: ...

    def close(self) -> None: ...


def _reference_pcm(source: str) -> np.ndarray:
    """The native encoder consumes mono 44.1 kHz PCM, without requiring ffmpeg."""
    import soundfile as sf
    from scipy.signal import resample_poly

    pcm, rate = sf.read(source, dtype="float32", always_2d=True)
    if not len(pcm) or not np.isfinite(pcm).all():
        raise TTSConfigurationError(
            "ZONOS3-Mini reference recording is empty or invalid"
        )
    mono = pcm.mean(axis=1, dtype=np.float32)
    if rate != 44_100:
        divisor = math.gcd(rate, 44_100)
        mono = resample_poly(mono, 44_100 // divisor, rate // divisor)
    return np.asarray(mono, dtype=np.float32)


class _ZonosMLXModel:
    sample_rate = 44_100

    def __init__(self, files: Mapping[str, Path]) -> None:
        import mlx.core as mx
        import torch
        from zonos3.tokenizer.textnorm import load_normalizer
        from zonos3_mlx.engine import Engine
        from zonos3_mlx.scheduler import Scheduler

        if not mx.metal.is_available():
            raise TTSConfigurationError("ZONOS3-Mini requires an Apple Silicon GPU")
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        # Upstream loaders materialize LM, codec and speaker weights with mx.eval;
        # synchronize before the scheduler/codec threads receive these arrays.
        self.engine = Engine.load(
            files["backbone-ptq.gguf"],
            zac=[str(files["zac-keep2.gguf"])],
            spk_encoder=str(files["spk-encoder.gguf"]),
            normalizer=load_normalizer(),
            laci_heads={"en_us": str(_ANNOUNCEMENT_ASSETS / "en-us-alignment.json")},
        )
        self._add_pause_embeddings()
        mx.synchronize()
        self.scheduler = Scheduler(self.engine, batch=2)
        self.scheduler.start(warmup=False)
        self._closed = False

    def _add_pause_embeddings(self) -> None:
        import mlx.core as mx
        from zonos3.tts.prompt import TTSPromptBuilder

        # The pinned GGUF omits the trained pause rows used by short-text inference.
        engine = self.engine
        model = engine.lm
        table = model.t["text_embd.weight"]
        pauses = np.load(_ANNOUNCEMENT_ASSETS / "pause-embeddings.npy")
        start = table.shape[0]
        spec = {
            **engine.text_tokenizer_spec,
            "pauses": {
                "ids": [start, start + 1],
                "markers": ["\ue003", "\ue004"],
                "seconds": [0.2475, 0.495],
            },
        }
        table = mx.concatenate((table, mx.array(pauses).astype(table.dtype)))
        mx.eval(table)
        model.t["text_embd.weight"] = table
        model.config = engine.config = replace(
            engine.config,
            text_extra_tokens=engine.config.text_extra_tokens + len(pauses),
            text_tokenizer_spec=spec,
        )
        engine.text_tokenizer_spec = spec
        engine._builder = TTSPromptBuilder(
            replace(engine.prompt_builder().config, text_tokenizer_spec=spec)
        )

    @staticmethod
    def _plan_announcement(
        engine: Any, request: dict[str, Any], speaker: object
    ) -> Any:
        from zonos3.tts.short_text import registry
        from zonos3.tts.span_follow import token_char_ranges
        from zonos3_mlx.engine import plan_request

        language = request["language"]
        label = engine.normalize_text(request["text"], language, True)
        short = registry()
        prompt = label + short.pause_marker + short.fillers[language]
        plan = plan_request(
            engine,
            dict(request, text=prompt, text_normalization=False, laci=True),
            speaker,
        )
        # Use the upstream short-text cut even for speaker names over two words.
        plan.short_text = next(
            index
            for index, (start, end) in enumerate(
                token_char_ranges(prompt, engine.text_tokenizer_spec)
            )
            if start > len(label) and not prompt[start:end].isspace()
        )
        return plan

    def encode_reference_audio(self, source: str) -> object:
        import torch
        from zonos3.tts.plan import Speaker

        pcm = _reference_pcm(source)
        embedding = self.scheduler.submit(
            self.engine.speaker_encoder.embed, pcm
        ).result()
        return Speaker("embedding", embedding=torch.from_numpy(embedding.copy()))

    def generate(
        self,
        *,
        text: str,
        speaker: object,
        max_tokens: int,
        seed: int | None,
        cancelled: Callable[[], bool],
        announcement: bool = False,
    ) -> Iterator[_MossGeneratedChunk]:
        from zonos3.reference.synth import Sampling
        from zonos3.tts.audio import output_pcm
        from zonos3.tts.stream import StreamDecoder, StreamSettings
        from zonos3_mlx.engine import plan_request
        from zonos3_mlx.scheduler import Job

        if cancelled():
            return
        request = dict(
            text=text,
            language="en_us",
            speaker_mode="embedding",
            max_tokens=max_tokens,
            seed=seed,
            stream=True,
            short_text="off",
        )
        plan = self.scheduler.submit(
            self._plan_announcement if announcement else plan_request,
            self.engine,
            request,
            speaker,
        ).result()
        decoder = self.engine.decoder_of(plan.request.decoder)
        config = self.engine.config
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        rows = 0
        eos_seen = False
        failed = False

        def create_decoder() -> Any:
            return StreamDecoder(
                decoder.decode,
                stream=None if announcement else decoder.stream(),
                n_codebooks=config.n_codebooks,
                audio_pad_id=config.audio_pad_id,
                hop=decoder.hop,
                prefill_rows=plan.prefill_rows,
                context_codes=plan.context_codes,
                mode="whole" if announcement else "prefix",
                settings=StreamSettings(),
                codebooks=int(plan.request.stream_codebooks)
                if decoder.early_decode
                else None,
                first_only=plan.request.stream_codebooks_scope == "first",
            )

        stream = self.scheduler.codec_submit(create_decoder).result()

        def decode(
            fn: Callable[..., object], *args: object, last: bool = False
        ) -> None:
            nonlocal failed
            if failed or job.aborted:
                return
            try:
                pcm = fn(*args)
                events.put(("audio", pcm))
                if last:
                    events.put(("done", None))
            except Exception as error:
                failed = True
                self.scheduler.abort(job)
                events.put(("error", error))

        def sink(event: tuple[Any, ...]) -> None:
            nonlocal rows, eos_seen, failed
            if failed or job.aborted:
                return
            if event[0] == "row":
                rows += 1
                eos_seen = eos_seen or event[2] is not None
                self.scheduler.codec_submit(decode, stream.push, event[1], event[2])
            elif event[0] == "done":
                if announcement and event[1]["end"] != "short_text":
                    failed = True
                    events.put(
                        (
                            "error",
                            TTSSynthesisError("Could not isolate the speaker name"),
                        )
                    )
                else:
                    self.scheduler.codec_submit(decode, stream.finish, last=True)
            else:
                failed = True
                events.put(("error", RuntimeError(str(event[1]))))

        job = Job(
            plan,
            Sampling.from_request(plan.request),
            sink,
            config.eoa_id,
            laci_hold=announcement,
        )
        try:
            if cancelled():
                return
            self.scheduler.enqueue(job)
            gain = self.engine.output_gain(None, plan.request.decoder)
            while not cancelled():
                try:
                    kind, payload = events.get(timeout=0.05)
                except queue.Empty:
                    continue
                if kind == "audio":
                    # Native decoder headroom/limiting is part of model output;
                    # playback volume is applied only by the shared audio owner.
                    yield _GeneratedChunk(output_pcm(payload, gain))
                elif kind == "done":
                    yield _GeneratedChunk(
                        np.empty(0, dtype=np.float32),
                        generation_limited=not eos_seen and rows >= plan.max_tokens,
                    )
                    return
                else:
                    raise payload
        finally:
            self.scheduler.abort(job)
            # Drain this request's queued decodes before releasing its state.
            self.scheduler.codec_submit(lambda: None).result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.scheduler.stop()


class ZonosTTSVoiceRouterBackend(MossTTSVoiceRouterBackend):
    """Use the shared bounded PCM renderer with ZONOS's native speaker embeddings."""

    name = "zonos3-mini"
    display_name = "ZONOS3-Mini"
    _generation_profiles: ClassVar[Mapping[str, Mapping[str, float]]] = {
        "stable": {},
        ZONOS_ANNOUNCEMENT_PROFILE: {},
    }

    def __init__(
        self,
        registry: CharacterVoiceRegistry,
        *,
        model_name: object = None,
        language: object = "English",
        generation_profile: object = "stable",
        model_factory: Callable[..., _ZonosModel] | None = None,
        allow_download: bool = False,
        asset_progress: Callable[[str], None] | None = None,
        model_progress: Callable[[AssetProgress], None] | None = None,
        **options: Any,
    ) -> None:
        # Weight downloads belong to Settings > Models, including worker startup.
        del language, generation_profile, allow_download
        if model_name not in (None, ZONOS_MODEL, ZONOS_MODEL_IDENTITY, self.name):
            raise TTSConfigurationError(f"ZONOS3-Mini uses {ZONOS_MODEL}")
        if model_factory is None:
            if sys.platform != "darwin":
                raise TTSConfigurationError("ZONOS3-Mini requires Apple Silicon")
            from vntts.zonos_model import zonos_model_files

            files = zonos_model_files(allow_download=False, progress=model_progress)
            if asset_progress is not None:
                asset_progress("Loading local ZONOS3-Mini model...")
            if model_progress is not None:
                model_progress(AssetProgress("loading", "ZONOS3-Mini model"))

            def model_factory(_name: str, *, lazy: bool) -> _ZonosModel:
                return _ZonosMLXModel(files)

        super().__init__(
            registry,
            model_name=ZONOS_MODEL_IDENTITY,
            model_factory=cast(_MossTTSModelFactory, model_factory),
            asset_progress=asset_progress,
            generation_profile="stable",
            **options,
        )
        self._zonos_model = cast(_ZonosModel, self.model)
        self.narrator_speaker = ZONOS_AUTO_SPEAKER
        self.language = "en_us"
        self.device = "metal"

    def _resolve_conditioning(self, character: str) -> _MossVoiceConditioning:
        voice = self.registry.resolve(character)
        if is_narrator(character) or voice is None:
            voice_key = "narrator"
            source = self.narrator_reference
        else:
            voice_key = voice.speaker
            source = (
                voice.references[0] if voice.references else self.narrator_reference
            )
        path = None if source is None else Path(source).expanduser().resolve()
        if path is not None and not path.is_file():
            raise TTSConfigurationError(
                f"ZONOS3-Mini voice reference does not exist: {path}"
            )
        source_identity = _source_identity(path)
        identity = self.persistent_cache_keys.key(
            voice_key="zonos-embedding-v1"
            if path is not None
            else "zonos-auto-speaker-v1",
            source=path,
            source_identity=source_identity,
            text="",
            speed=1.0,
        )
        return _MossVoiceConditioning(str(voice_key), path, source_identity, identity)

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: _MossVoiceConditioning
    ) -> tuple[str, object]:
        if conditioning.source is None:
            self.prompt_audio_codes[conditioning.cache_identity] = None
            return conditioning.voice_key, None
        if conditioning.cache_identity not in self.prompt_audio_codes:
            self.prompt_audio_codes[conditioning.cache_identity] = (
                self._zonos_model.encode_reference_audio(str(conditioning.source))
            )
        return conditioning.voice_key, self.prompt_audio_codes[
            conditioning.cache_identity
        ]

    def _persistent_conditioning_key(
        self,
        conditioning: _MossVoiceConditioning,
        text: str,
        *,
        seed: int | None = None,
        generation_profile: str | None = None,
        generation_options: Mapping[str, float] | None = None,
    ) -> str:
        return self.persistent_cache_keys.key(
            voice_key=conditioning.cache_identity,
            source=conditioning.source,
            source_identity=conditioning.source_identity,
            text=text,
            speed=self.speed,
            language="en_us",
            generation_profile=generation_profile or "stable",
            seed=seed,
            max_tokens=self._token_limit(text),
            speaker_mode="embedding"
            if conditioning.source is not None
            else "auto-speaker",
            decode_mode="prefix",
        )

    @staticmethod
    def _token_limit(text: str) -> int:
        from vntts.speech.synthesis import moss_generation_limits

        return max(1, math.ceil(moss_generation_limits(text)[1] * 15) + 32)

    def _prepare_request(self, request: SynthesisRequest) -> MossTTSPreparedSpeech:
        prepared = super()._prepare_request(request)
        return replace(prepared, max_tokens=self._token_limit(prepared.text))

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_MossGeneratedChunk]:
        return self._zonos_model.generate(
            text=prepared.text,
            speaker=prepared.prompt_audio_codes,
            max_tokens=prepared.max_tokens,
            seed=prepared.seed,
            announcement=prepared.generation_profile == ZONOS_ANNOUNCEMENT_PROFILE,
            cancelled=lambda: (
                self.playback_stop.is_set() or request.cancellation_requested()
            ),
        )

    def shutdown(self) -> None:
        self.stop()
        self._zonos_model.close()
