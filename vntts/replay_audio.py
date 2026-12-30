"""Receive the output of the real player without opening an audio device."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TypedDict

import numpy as np


class ReplayPlayback(TypedDict):
    sample_rate: int
    sample_count: int
    pcm_sha256: str


class ReplayAudioOutput:
    """Device-free output that still consumes exact generated PCM."""

    def __init__(self) -> None:
        self.played: list[ReplayPlayback] = []

    def query_devices(self, *, kind: str) -> dict[str, int]:
        return {"default_samplerate": 24_000}

    @contextmanager
    def OutputStream(
        self, *, samplerate: int, **_options: object
    ) -> Iterator[_ReplayPcmStream]:
        stream = _ReplayPcmStream()
        yield stream
        if stream.blocks and not stream.aborted:
            self.play(np.concatenate(stream.blocks), samplerate, latency="replay")

    def play(
        self,
        audio: object,
        sample_rate: int,
        *,
        latency: object,
    ) -> None:
        samples = np.asarray(audio, dtype="<f4")
        self.played.append(
            {
                "sample_rate": int(sample_rate),
                "sample_count": len(samples),
                "pcm_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
            }
        )

    def wait(self) -> None:
        return None

    def stop(self) -> None:
        return None


class _ReplayPcmStream:
    def __init__(self) -> None:
        self.aborted = False
        self.blocks: list[np.ndarray] = []

    def write(self, samples: object) -> bool:
        self.blocks.append(np.asarray(samples, dtype="<f4").copy())
        return False

    def abort(self) -> None:
        self.aborted = True
        self.blocks.clear()
