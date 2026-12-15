"""Fish S2 Pro on Windows CUDA via the managed audio.cpp GGUF server."""

from __future__ import annotations

import base64
import io
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from typing import Any, cast

import soundfile as sf
import soxr

from vntts.audio.pcm import decode_pcm16
from vntts.fish_backend import FISH_NARRATOR, FishVoiceRouterBase, _FishChunk
from vntts.fish_gguf_installation import ensure_fish_gguf, fish_gguf_paths
from vntts.fish_gguf_server import DEVICE, RATE, SPEAKER_TAG, FishServer
from vntts.fish_model import (
    MODEL_GGUF,
    fish_model_bits,
    fish_model_identity,
    fish_runtime_source,
)
from vntts.runtime_platform import is_windows_x64
from vntts.runtime_preparation import (
    Cancellation,
    RuntimePreparationCancelled,
    check_runtime_cancelled,
)
from vntts.speech.backends import (
    MossTTSPreparedSpeech,
    ProgressCallback,
    _MossVoiceConditioning,
)
from vntts.speech.errors import TTSConfigurationError, TTSInputError, TTSSynthesisError
from vntts.speech.profiles import validate_volume
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisRequest,
    SynthesisResult,
)
from vntts.support import record_background_operation
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_FRAME = 2048
# audio.cpp caps inline WAVs at 5 MiB, including the PCM header.
_MAX_REFERENCE_SAMPLES = (5 * 1024**2 - 44) // 2


def _reference(path: Path) -> str:
    # The native API accepts inline WAV. Keep the request independent of file
    # paths, the source codec, and the server's working directory.
    with sf.SoundFile(path) as source:
        if (
            not 0
            < round(source.frames * RATE / source.samplerate)
            <= _MAX_REFERENCE_SAMPLES
        ):
            raise ValueError(
                "Fish GGUF needs a nonempty reference that fits in 5 MiB of mono PCM16 at 44.1 kHz (about 59 seconds)"
            )
        audio = source.read(dtype="float32", always_2d=True).mean(axis=1)
        if source.samplerate != RATE:
            audio = soxr.resample(audio, source.samplerate, RATE)
    output = io.BytesIO()
    sf.write(output, audio, RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(output.getvalue()).decode("ascii")


class FishGgufVoiceRouterBackend(FishVoiceRouterBase):
    display_name = "Fish S2 Pro GGUF"
    device = DEVICE
    starts_on_demand = True

    def __init__(self, registry: CharacterVoiceRegistry, **options: Any) -> None:
        if not is_windows_x64():
            raise TTSConfigurationError(
                "Fish S2 Pro GGUF requires Windows x64 with NVIDIA CUDA"
            )
        self._model_source = fish_runtime_source(options.pop("model_name", MODEL_GGUF))
        self.model_identity = fish_model_identity(self._model_source)
        options.pop("defer_startup", None)
        self.startup_progress: Callable[[str], None] | None = options.pop(
            "startup_progress", None
        )
        self.startup_cancellation: Cancellation = options.pop(
            "startup_cancellation", None
        )
        self._allow_download = options.pop("allow_download", False)
        self._server = FishServer(
            model_bits=fish_model_bits(self._model_source),
            startup_timeout=options.pop("startup_timeout", 150),
            request_timeout=options.pop("request_timeout", 240),
        )
        self._closed = False
        super().__init__(
            registry,
            model_name=self.model_identity,
            model_factory=lambda *args, **kwargs: SimpleNamespace(sample_rate=RATE),
            **options,
        )
        self.narrator_speaker = FISH_NARRATOR

    @property
    def process(self) -> subprocess.Popen[bytes] | None:
        return self._server.process

    @property
    def runtime_status(self) -> str | None:
        return self.device.upper() if self._server.has_rendered else None

    def set_volume(self, volume: object) -> None:
        self.volume = validate_volume(volume)

    def set_narrator_voice(
        self, voice: CharacterVoice | None, fallback: str | Path | None = None
    ) -> None:
        self.narrator_reference = (
            voice.references[0] if voice and voice.references else fallback
        )

    def prepare_fish_story(
        self,
        registry: CharacterVoiceRegistry,
        cache_root: Path,
        options: Mapping[str, object],
    ) -> bool:
        if self._closed or self._model_source != fish_runtime_source(
            cast(str | None, options.get("model_name"))
        ):
            return False
        with self.model_lock:
            self.registry = registry
            self.narrator_reference = cast(
                str | Path | None, options.get("narrator_reference")
            )
            self.startup_cancellation = cast(
                Cancellation, options.get("startup_cancellation")
            )
            self.startup_progress = cast(
                Callable[[str], None] | None, options.get("startup_progress")
            )
            self.audio_cache.clear()
            self.prompt_audio_codes.clear()
            self.configure_audio_cache(
                cache_root / "audio",
                cast(int | None, options.get("persistent_audio_cache_max_entries")),
            )
        return True

    def _resolve_conditioning_prompt(
        self, character: str, conditioning: _MossVoiceConditioning
    ) -> tuple[str, object]:
        key = conditioning.cache_identity
        if key not in self.prompt_audio_codes:
            assert conditioning.source is not None
            try:
                reference = _reference(conditioning.source)
            except ValueError as error:
                raise TTSInputError(
                    f"Fish GGUF cannot use the recording for {character!r}: {error}"
                ) from error
            except (OSError, RuntimeError) as error:
                raise TTSConfigurationError(
                    f"Fish GGUF could not prepare voice {character!r}: {error}"
                ) from error
            if len(self.prompt_audio_codes) >= 4:
                self.prompt_audio_codes.pop(next(iter(self.prompt_audio_codes)))
            self.prompt_audio_codes[key] = reference
        # v0.9.8 has no Fish system instruction field. Never put scene
        # dialogue in the spoken input or pass it as the reference transcript.
        return conditioning.voice_key, (
            self.prompt_audio_codes[key],
            conditioning.reference_transcript or "",
        )

    def _prepare_request(self, request: SynthesisRequest) -> MossTTSPreparedSpeech:
        if request.preview and request.cancellation is not None:
            # Preview owners reuse this backend after cancellation or a cache
            # hit. Only the current preview's cancellation event is still valid.
            self.startup_cancellation = None
        prepared = super()._prepare_request(request)
        # One codec frame per step, plus EOS. Leave one extra frame so the
        # common duration guard sees missed EOS instead of caching a cutoff.
        steps = int(prepared.max_audio_seconds * RATE / _FRAME) + 2
        return replace(prepared, max_tokens=min(prepared.max_tokens, steps))

    def _ensure_server(self, cancelled: Callable[[], bool]) -> None:
        if self._closed:
            raise TTSConfigurationError("Fish GGUF backend is closed")
        process = self.process
        if process is not None and process.poll() is None:
            return
        started = monotonic()

        def startup_cancelled() -> bool:
            if cancelled():
                return True
            try:
                check_runtime_cancelled(self.startup_cancellation)
            except RuntimePreparationCancelled:
                return True
            return False

        if self._allow_download:
            paths = ensure_fish_gguf(
                self._model_source,
                cancellation=startup_cancelled,
                progress=self.startup_progress,
                allow_download=True,
            )
        else:
            paths = fish_gguf_paths(self._model_source, cancellation=startup_cancelled)
        if self.startup_progress:
            self.startup_progress("Starting Fish S2 Pro GGUF...")
        self._server.start(paths, startup_cancelled)
        record_background_operation(
            "fish-gguf-startup",
            (monotonic() - started) * 1000,
            "complete",
            fish_model_bits=self._server.model_bits,
        )

    @staticmethod
    def _body(
        prepared: MossTTSPreparedSpeech, *, batch: bool = False
    ) -> dict[str, object]:
        reference, transcript = cast(tuple[str, str], prepared.prompt_audio_codes)
        text = SPEAKER_TAG + prepared.text
        body: dict[str, object] = {
            ("text" if batch else "input"): text,
            "voice_ref": {"type": "base64", "data": reference},
            # audio.cpp drops empty options but requires reference_text for inline
            # audio. Its Fish prompt builder prefixes even wordless audio with this tag.
            "reference_text": transcript or SPEAKER_TAG,
            "temperature": 0.7,
            "top_p": 0.7,
            "top_k": 30,
            "max_tokens": prepared.max_tokens,
            "options": {"text_chunk_size": max(200, len(text.encode("utf-8")) + 1)},
        }
        if prepared.seed is not None:
            body["seed"] = prepared.seed & 0xFFFFFFFF
        return body

    def render_batch(
        self, requests: Sequence[SynthesisRequest]
    ) -> list[SynthesisResult]:
        """Run an opt-in pair of offline story lines without touching scalar caches."""
        if len(requests) != 2 or any(request.preview for request in requests):
            return [self.render(request).collect() for request in requests]
        self.playback_stop.clear()
        started = self.clock()
        prepared = [
            self._prepare_request(
                replace(request, cache_policy=SynthesisCachePolicy.BYPASS)
            )
            for request in requests
        ]

        def cancelled() -> bool:
            return (
                self._closed
                or self.playback_stop.is_set()
                or any(request.cancellation_requested() for request in requests)
            )

        try:
            with self.model_lock:
                self._ensure_server(cancelled)
                body: dict[str, object] = {
                    "requests": [self._body(item, batch=True) for item in prepared]
                }
                clips = list(
                    self._server.render(body, streaming=False, cancelled=cancelled)
                )
        except TTSInputError:
            raise
        except Exception as error:
            # Stories handles a failed native batch by retrying individual lines.
            raise TTSSynthesisError(str(error)) from error
        finally:
            self.startup_cancellation = None
            self.startup_progress = None
        generated = {
            i: (
                decode_pcm16(pcm),
                len(pcm) // (2 * _FRAME),
            )
            for i, pcm in enumerate(clips)
        }
        return self._batch_results(
            requests,
            prepared,
            generated,
            [item.max_tokens - 1 for item in prepared],
            started,
        )

    def _generate(
        self, prepared: MossTTSPreparedSpeech, request: SynthesisRequest
    ) -> Iterator[_FishChunk]:
        def cancelled() -> bool:
            return (
                self._closed
                or self.playback_stop.is_set()
                or request.cancellation_requested()
            )

        try:
            self._ensure_server(cancelled)
        except RuntimePreparationCancelled:
            if cancelled():
                return
            raise
        finally:
            self.startup_cancellation = None
            self.startup_progress = None
        body = self._body(prepared)
        streaming = request.preview or self.playback_active
        samples = 0
        # The audition player buffers its own first write. For direct live
        # playback, accumulate a small lead against jitter between CUDA frames.
        initial = bytearray() if self.playback_active and not request.preview else None
        with closing(
            self._server.render(
                body,
                streaming=streaming,
                cancelled=cancelled,
                queue_id_sha256=request.queue_id_sha256,
            )
        ) as chunks:
            for pcm in chunks:
                if initial is not None:
                    initial.extend(pcm)
                    if len(initial) < 3 * _FRAME * 2:
                        continue
                    pcm = bytes(initial)
                    initial = None
                audio = decode_pcm16(pcm, little_endian=streaming)
                samples += len(audio)
                yield _FishChunk(
                    audio,
                    generation_limited=samples >= (prepared.max_tokens - 1) * _FRAME,
                )

            if initial:
                yield _FishChunk(decode_pcm16(initial, little_endian=True))

    def warm_up(
        self, *, progress: ProgressCallback | None = None, text: str = "Voice ready."
    ) -> int:
        # Warm the live session only. Encoding every story voice would evict
        # almost all of them from the bounded native reference cache.
        if progress:
            progress(1, 1, "Narrator")
        self.render(SynthesisRequest("Narrator", text, preview=True)).collect()
        return 1

    def clear_runtime_cache(self) -> None:
        self.stop()
        self._server.stop()
        self.audio_cache.clear()
        self.prompt_audio_codes.clear()

    def shutdown(self) -> None:
        self._closed = True
        self.clear_runtime_cache()
