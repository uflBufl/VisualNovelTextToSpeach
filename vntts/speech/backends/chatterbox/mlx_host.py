"""Resolve app-owned voices and waveform caches for the isolated MLX worker."""

from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from vntts.application_directories import get_local_data_directory
from vntts.audio.cache import PersistentAudioCache
from vntts.bounded_cache import BoundedCache
from vntts.speech.backends.common import _read_cached_audio, _store_cached_audio
from vntts.speech.catalog import CHATTERBOX_REPO, PINNED_REVISIONS
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.runtime import SpeechCacheKeyFactory, resolved_file_identity
from vntts.speech.synthesis import SynthesisCachePolicy, SynthesisRequest
from vntts.voices import CharacterVoiceRegistry, is_narrator

MODEL_IDENTITY = (
    f"{CHATTERBOX_REPO}@{PINNED_REVISIONS[CHATTERBOX_REPO]}:chatterbox-mlx-1.3.3-fp16"
)
SAMPLE_RATE = 24000


class VoiceReference(TypedDict):
    chatterbox_reference: str | None
    chatterbox_reference_identity: str | None


def voice_reference(
    registry: CharacterVoiceRegistry, character: str, narrator: str | Path | None
) -> VoiceReference:
    voice = registry.resolve(character)
    if is_narrator(character) or voice is None:
        source = narrator
    elif voice.references:
        source = voice.references[0]
    else:
        raise TTSConfigurationError(
            f"Voice {voice.character!r} has no reference recording"
        )
    if not source:
        return VoiceReference(
            chatterbox_reference=None, chatterbox_reference_identity=None
        )
    path = Path(source).expanduser()
    if not path.is_file():
        raise TTSConfigurationError(
            f"Chatterbox voice reference does not exist: {path}"
        )
    path = path.resolve()
    return VoiceReference(
        chatterbox_reference=str(path),
        chatterbox_reference_identity=resolved_file_identity(path),
    )


class ChatterboxAudioCache:
    def __init__(self, options: Mapping[str, object]) -> None:
        size = options.get("audio_cache_size", 32)
        disk_limit = options.get("persistent_audio_cache_max_entries")
        self.memory: BoundedCache[str, NDArray[np.float32]] = BoundedCache(
            int(str(size))
        )
        self.disk = PersistentAudioCache(
            str(
                options.get("persistent_audio_cache_directory")
                or get_local_data_directory() / "audio-cache" / "chatterbox-nano"
            ),
            sample_rate=SAMPLE_RATE,
            max_entries=max(64, self.memory.max_entries * 8)
            if disk_limit is None
            else int(str(disk_limit)),
        )
        self.keys = SpeechCacheKeyFactory(
            self.disk,
            backend="chatterbox-nano",
            model=self,
            sample_rate=SAMPLE_RATE,
            model_identity=MODEL_IDENTITY,
        )

    def key(self, request: SynthesisRequest, reference: VoiceReference) -> str:
        if not request.text.strip():
            raise TTSSynthesisError("Chatterbox Nano received empty text")
        if request.generation_profile != "default":
            raise TTSConfigurationError(
                "Chatterbox Nano supports only the 'default' generation profile"
            )
        if request.seed is not None and type(request.seed) is not int:
            raise TTSConfigurationError(
                "Chatterbox Nano seed must be an integer or null"
            )
        path = reference["chatterbox_reference"]
        return self.keys.key(
            voice_key="reference" if path else "builtin",
            source_identity=reference["chatterbox_reference_identity"] or "default",
            text=request.text,
            speed=1.0,
            seed=request.seed,
        )

    def read(
        self, key: str, policy: SynthesisCachePolicy
    ) -> tuple[NDArray[np.float32] | None, str]:
        return _read_cached_audio(self.memory, self.disk, key, key, policy)

    def store(self, key: str, pcm: NDArray[np.float32]) -> None:
        _store_cached_audio(self.memory, self.disk, key, key, pcm)
