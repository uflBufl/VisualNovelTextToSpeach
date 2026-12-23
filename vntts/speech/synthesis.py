import re
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, TypeAlias

import numpy as np
from numpy.typing import NDArray

_SHORT_TRAILING_ELLIPSIS = re.compile(
    r"^\s*(?P<spoken>[\w'’]+(?:\s+[\w'’]+)?)\s*(?:\.{3}|…)\s*$"
)


def normalize_short_trailing_ellipsis(text: str | None) -> str:
    """Give one/two-word ellipses an audible terminal boundary for MOSS."""
    match = _SHORT_TRAILING_ELLIPSIS.fullmatch(str(text or ""))
    return str(text) if match is None else match.group("spoken") + "."


MAX_SPEECH_SECONDS = 90


def speech_audio_seconds(text: str | None) -> float:
    """Budget emitted audio, independent of how fast the device renders it."""
    words = len(re.findall(r"[\w']+", text or ""))
    if words <= 2:
        return 3.0
    # Allow a slow reading (90 words/minute) plus start and end pauses.
    # Keep a finite backstop even for unbounded input from outside the game.
    return min(float(MAX_SPEECH_SECONDS), 2.5 + words / 1.5)


def moss_generation_limits(text: str | None) -> tuple[int, float]:
    """MLX MOSS Local generates one 12.5 Hz frame or EOS per step."""
    seconds = speech_audio_seconds(text)
    return int(seconds * 12.5) + 1, seconds


class SynthesisCachePolicy(str, Enum):
    """Controls whether a render may read or write the speech caches."""

    USE = "use"
    REFRESH = "refresh"
    BYPASS = "bypass"


class SynthesisCompletion(str, Enum):
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    LIMITED = "limited"


class CancellationSignal(Protocol):
    def is_set(self) -> bool: ...


SynthesisCancellation: TypeAlias = Callable[[], bool] | CancellationSignal | None


@dataclass(frozen=True)
class SynthesisRequest:
    """All inputs that can change a rendered waveform."""

    voice: str
    text: str
    seed: int | None = None
    generation_profile: str = "stable"
    cancellation: SynthesisCancellation = field(
        default=None,
        compare=False,
        repr=False,
    )
    cache_policy: SynthesisCachePolicy = SynthesisCachePolicy.USE
    instruction: str | None = None
    # Host-only correlation with generation stalls. Never part of audio identity.
    queue_id_sha256: str | None = field(default=None, compare=False, repr=False)
    # Preview cancellation abandons only the utterance, not its loaded model.
    preview: bool = field(default=False, compare=False, repr=False)

    def cancellation_requested(self) -> bool:
        if self.cancellation is None:
            return False
        is_set = getattr(self.cancellation, "is_set", None)
        if callable(is_set):
            return bool(is_set())
        if callable(self.cancellation):
            return bool(self.cancellation())
        raise TypeError("Synthesis cancellation must be callable or Event-like")


@dataclass(frozen=True)
class SynthesisLimits:
    max_tokens: int | None
    max_audio_seconds: float | None


@dataclass(frozen=True)
class SynthesisTiming:
    first_chunk_ms: float | None
    total_ms: float


@dataclass(frozen=True)
class SynthesisDiagnostics:
    backend: str
    cache_source: str
    generation_profile: str
    seed: int | None
    chunk_count: int
    sample_count: int


@dataclass(frozen=True)
class SynthesisChunk:
    pcm: NDArray[np.float32]
    sample_rate: int
    index: int
    elapsed_ms: float


@dataclass(frozen=True)
class SynthesisResult:
    pcm: NDArray[np.float32]
    sample_rate: int
    completion: SynthesisCompletion
    limits: SynthesisLimits
    timing: SynthesisTiming
    diagnostics: SynthesisDiagnostics


class SynthesisChunkStream(Iterator[SynthesisChunk]):
    """A render iterator whose typed result becomes available after exhaustion."""

    def __init__(self, producer: Generator[SynthesisChunk, None, SynthesisResult]):
        self._producer = producer
        self._result: SynthesisResult | None = None

    def __iter__(self) -> Iterator[SynthesisChunk]:
        return self

    def __next__(self) -> SynthesisChunk:
        try:
            return next(self._producer)
        except StopIteration as stopped:
            if self._result is None:
                self._result = stopped.value
            raise

    @property
    def result(self) -> SynthesisResult:
        if self._result is None:
            raise RuntimeError(
                "Synthesis result is available only after stream exhaustion"
            )
        return self._result

    def collect(self) -> SynthesisResult:
        for _chunk in self:
            pass
        return self.result

    def close(self) -> None:
        self._producer.close()
