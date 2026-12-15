"""Decode signed PCM16 samples into normalized audio."""

import io
import wave
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from vntts_artifacts.audio import Pcm16MonoWavError


def pcm16_to_float32(samples: Sequence[int] | NDArray[np.int16]) -> NDArray[np.float32]:
    """Convert and scale in one pass without overwriting borrowed samples."""
    return np.multiply(samples, 1 / 32768, dtype=np.float32)


def decode_pcm16(
    frames: bytes | bytearray, *, little_endian: bool = False
) -> NDArray[np.float32]:
    """Python wave returns native frames, while raw streams can specify little endian."""
    pcm = np.frombuffer(frames, dtype="<i2" if little_endian else np.int16)
    return pcm16_to_float32(pcm)


def decode_pcm16_mono_wav(payload: bytes) -> tuple[NDArray[np.int16], int]:
    try:
        with wave.open(io.BytesIO(payload), "rb") as source:
            if (
                source.getcomptype() != "NONE"
                or source.getnchannels() != 1
                or source.getsampwidth() != 2
            ):
                raise Pcm16MonoWavError("Audio must be mono 16-bit PCM WAV")
            rate = source.getframerate()
            count = source.getnframes()
            samples: NDArray[np.int16] = np.frombuffer(
                source.readframes(count), dtype=np.int16
            )
    except Pcm16MonoWavError:
        raise
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as error:
        raise Pcm16MonoWavError(f"Unable to decode audio: {error}") from error
    if rate < 1 or len(samples) != count or count < 1:
        raise Pcm16MonoWavError("Audio WAV data is invalid")
    return samples, rate
