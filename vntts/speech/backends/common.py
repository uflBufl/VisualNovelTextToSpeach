"""Shared audio conversion, cache access and streaming timing."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

from vntts.audio.cache import PersistentAudioCache
from vntts.bounded_cache import BoundedCache
from vntts.numeric_values import optional_finite_number
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime import SpeechCacheKeyFactory
from vntts.speech.synthesis import SynthesisCachePolicy

PlaybackGuard = Callable[[], bool] | None
ProgressCallback = Callable[[int, int, str], object]
Clock = Callable[[], float]
AudioArray: TypeAlias = NDArray[np.float32]
_CacheKey = TypeVar("_CacheKey")


@dataclass(frozen=True)
class VoicePrompt:
    """One reference selection for both waveform and model-state caches."""

    voice_key: str
    source: str | Path | None
    source_identity: str

    @property
    def state_key(self) -> tuple[str, str]:
        return self.voice_key, self.source_identity

    def audio_key(self, keys: SpeechCacheKeyFactory, text: str, speed: float) -> str:
        return keys.key(
            voice_key=self.voice_key,
            source_identity=self.source_identity,
            text=text,
            speed=speed,
        )


def _read_cached_audio(
    memory: BoundedCache[_CacheKey, AudioArray],
    persistent: PersistentAudioCache,
    key: _CacheKey,
    persistent_key: str | None,
    policy: SynthesisCachePolicy,
) -> tuple[AudioArray | None, str]:
    if policy is not SynthesisCachePolicy.USE:
        return None, "fresh-generation"
    audio = memory.get(key)
    if audio is not None:
        return audio, "memory-cache"
    if persistent_key is None:
        return None, "fresh-generation"
    audio = (
        persistent.get(persistent_key)
        if persistent.max_entries > 0
        else persistent.get_existing(persistent_key)
    )
    if audio is not None:
        memory.put(key, audio)
        return audio, "persistent-cache"
    return None, "fresh-generation"


def _store_cached_audio(
    memory: BoundedCache[_CacheKey, AudioArray],
    persistent: PersistentAudioCache,
    key: _CacheKey,
    persistent_key: str | None,
    audio: AudioArray,
) -> None:
    memory.put(key, audio)
    if persistent_key is not None:
        persistent.put(persistent_key, audio)


def _to_float32_array(value: object) -> AudioArray:
    """Convert optional tensor-style backend values without exposing them upstream."""
    current = value
    for method_name in ("detach", "cpu", "numpy"):
        method = getattr(current, method_name, None)
        if callable(method):
            current = method()
    return np.asarray(current, dtype=np.float32)


def _finite_streaming_seconds(value: float, name: str) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TTSConfigurationError(f"{name} must be a finite number") from error
    if optional_finite_number(seconds) is None:
        raise TTSConfigurationError(f"{name} must be a finite number")
    return seconds


def _streaming_samples(sample_rate: int, seconds: float, name: str) -> int:
    try:
        return max(1, round(sample_rate * seconds))
    except OverflowError as error:
        raise TTSConfigurationError(f"{name} exceeds the sample count range") from error
