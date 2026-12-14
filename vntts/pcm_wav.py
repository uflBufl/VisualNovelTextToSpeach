"""Inspect PCM WAVs without decoding samples or measuring their peak."""

import wave
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

from vntts_artifacts.audio import Pcm16MonoWavError

from vntts.path_safety import open_regular_binary


class Pcm16MonoLayout(NamedTuple):
    sample_rate: int
    sample_count: int

    @property
    def duration_seconds(self) -> float:
        return self.sample_count / self.sample_rate


def has_complete_frames(audio: wave.Wave_read) -> bool:
    # Every PCM value is valid. Seek within the data chunk and read the last
    # declared frame, since a seek alone can succeed past EOF.
    count = audio.getnframes()
    if not count:
        return True
    audio.setpos(count - 1)
    return len(audio.readframes(1)) == audio.getnchannels() * audio.getsampwidth()


def pcm16_mono_layout(source: Path | bytes) -> Pcm16MonoLayout:
    """Use a regular file or the same bytes the caller already checksummed."""
    data = BytesIO(source) if isinstance(source, bytes) else open_regular_binary(source)
    try:
        with data as stream, wave.open(stream, "rb") as audio:
            if audio.getcomptype() != "NONE":
                raise Pcm16MonoWavError("compressed WAV is not supported")
            if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                raise Pcm16MonoWavError("expected mono 16-bit PCM WAV")
            rate = audio.getframerate()
            if rate < 1:
                raise Pcm16MonoWavError("WAV sample rate must be positive")
            if not has_complete_frames(audio):
                raise Pcm16MonoWavError("WAV sample data is incomplete")
            return Pcm16MonoLayout(rate, audio.getnframes())
    except (OSError, EOFError, wave.Error, RuntimeError) as error:
        # wave raises RuntimeError when a chunk extends beyond its RIFF parent.
        raise Pcm16MonoWavError(f"unreadable WAV: {error}") from error
