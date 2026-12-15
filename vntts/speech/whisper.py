"""Local Whisper transcription shared by voice tools and speech diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class _AsrInput(TypedDict):
    array: NDArray[np.float32]
    sampling_rate: int


class AsrError(RuntimeError):
    """Speech recognition or validation of its results failed."""


class WhisperDecodeLimit(AsrError):
    """Whisper ran out of decoding steps before completing this clip."""


class _WhisperDecodeBudget:
    def __init__(self, audio: _AsrInput) -> None:
        seconds = len(audio["array"]) / audio["sampling_rate"]
        # Allow fast speech, subword splits and timestamps, including the
        # fixed overhead of very short utterances. Each clip has its own budget.
        self.remaining = max(32, 16 + ceil(12 * seconds))

    def __call__(self, input_ids: object, scores: object) -> bool:
        # Returning True here would let the pipeline publish a partial transcript.
        self.remaining -= 1
        if self.remaining < 0:
            raise WhisperDecodeLimit(
                "Whisper could not finish checking this recording."
            )
        return False


class WhisperTranscriber:
    _pipeline: Callable[..., object]

    def __init__(self, model_directory: Path, *, device: str = "cpu") -> None:
        try:
            from transformers import (
                AutoModelForSpeechSeq2Seq,
                AutoProcessor,
                pipeline,
            )

            processor = AutoProcessor.from_pretrained(
                model_directory, local_files_only=True
            )
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_directory, local_files_only=True
            )
            model.eval()
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=model,
                tokenizer=processor.tokenizer,
                feature_extractor=processor.feature_extractor,
                device=device,
            )
        except Exception as error:
            raise AsrError(f"Unable to load local ASR model: {error}") from error

    @staticmethod
    def _input(payload: bytes) -> _AsrInput:
        import numpy as np
        from vntts_artifacts.audio import Pcm16MonoWavError

        from vntts.audio.pcm import decode_pcm16_mono_wav, pcm16_to_float32

        try:
            pcm, rate = decode_pcm16_mono_wav(payload)
        except Pcm16MonoWavError as error:
            raise AsrError(
                f"Unable to decode robustness WAV for ASR: {error}"
            ) from error
        samples = pcm16_to_float32(pcm)
        # Transformers 4.57.6 passes the source rate twice to torchaudio,
        # leaving non-16k audio unresampled. Supply Whisper's native rate.
        if rate != 16_000:
            from scipy.signal import resample_poly

            samples = np.asarray(resample_poly(samples, 16_000, rate), dtype=np.float32)
        return {"array": samples, "sampling_rate": 16_000}

    @staticmethod
    def _text(result: object) -> str:
        text = result.get("text") if isinstance(result, dict) else None
        if not isinstance(text, str):
            raise AsrError("ASR returned no transcript text")
        return text.strip()

    def __call__(self, payload: bytes) -> str:
        audio = self._input(payload)
        try:
            result = self._pipeline(
                audio,
                return_timestamps=True,
                generate_kwargs={"stopping_criteria": [_WhisperDecodeBudget(audio)]},
            )
        except WhisperDecodeLimit:
            raise
        except Exception as error:
            raise AsrError(f"Unable to transcribe robustness WAV: {error}") from error
        return self._text(result)

    def transcribe_many(self, payloads: Sequence[bytes]) -> list[str]:
        # Mixed-rate clips need independent preprocessing and decoding budgets.
        return [self(payload) for payload in payloads]
