"""Decode signed PCM16 samples into normalized audio."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def pcm16_to_float32(samples: Sequence[int] | NDArray[np.int16]) -> NDArray[np.float32]:
    """Convert and scale in one pass without overwriting borrowed samples."""
    return np.multiply(samples, 1 / 32768, dtype=np.float32)


def decode_pcm16(
    frames: bytes | bytearray, *, little_endian: bool = False
) -> NDArray[np.float32]:
    """Python wave returns native frames, while raw streams can specify little endian."""
    pcm = np.frombuffer(frames, dtype="<i2" if little_endian else np.int16)
    return pcm16_to_float32(pcm)
