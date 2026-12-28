"""Common input for local speech recognizers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

ASR_SAMPLE_RATE: Final = 16_000


class AsrError(RuntimeError):
    """Speech recognition or validation of its results failed."""


def asr_samples(payload: bytes) -> NDArray[np.float32]:
    """Decode a mono PCM16 WAV at the recognizers' native sample rate."""
    from vntts_artifacts.audio import Pcm16MonoWavError

    from vntts.audio.pcm import decode_pcm16_mono_wav, pcm16_to_float32

    try:
        pcm, rate = decode_pcm16_mono_wav(payload)
    except Pcm16MonoWavError as error:
        raise AsrError(f"Unable to decode WAV for ASR: {error}") from error
    samples = pcm16_to_float32(pcm)
    if rate == ASR_SAMPLE_RATE:
        return samples

    import numpy as np
    from scipy.signal import resample_poly

    return np.asarray(resample_poly(samples, ASR_SAMPLE_RATE, rate), dtype=np.float32)
