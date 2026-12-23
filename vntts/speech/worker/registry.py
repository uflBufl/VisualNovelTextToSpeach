"""Map isolated backends to their implementations and required runtime modules."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.speech.backends.moss.delay_backend import MossTTSDelayVoiceRouterBackend
    from vntts.speech.contracts import SpeechBackend


_COMMON_REQUIRED_MODULES = (
    "numpy",
    "scipy",
    "platformdirs",
    "vntts_artifacts",
    "durable_file",
)
_REQUIRED_MODULES = {
    "pocket-tts": _COMMON_REQUIRED_MODULES
    + ("pocket_tts", "torch", "safetensors", "tokenizers"),
    "chatterbox-nano": _COMMON_REQUIRED_MODULES
    + (
        "chatterbox",
        "torch",
        "torchaudio",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "moss-tts": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "mlx_audio",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "qwen-tts": _COMMON_REQUIRED_MODULES
    + (
        ("soundfile", "qwen_tts", "torch", "torchaudio")
        if sys.platform == "win32"
        else ("mlx.core", "mlx_audio", "transformers", "tokenizers", "safetensors")
    ),
    "fish-s2-pro": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "mlx_audio.tts.models.fish_qwen3_omni",
        "mlx_audio.tts.models.fish_drama3",
        "transformers",
        "tokenizers",
        "safetensors",
    ),
    "zonos3-mini": _COMMON_REQUIRED_MODULES
    + (
        "mlx.core",
        "torch",
        "zonos3",
        "zonos3_mlx",
        "gguf",
        "zyphra_textnorm",
        "soundfile",
    ),
    "moss-tts-delay": _COMMON_REQUIRED_MODULES
    + ("torch", "transformers", "tokenizers", "safetensors"),
}


def backend_class(
    backend: str,
) -> type[SpeechBackend] | type[MossTTSDelayVoiceRouterBackend]:
    """Import only the chosen implementation in the host or model process."""
    match backend:
        case "pocket-tts":
            from vntts.speech.backends.pocket.backend import PocketTTSVoiceRouterBackend

            return PocketTTSVoiceRouterBackend
        case "chatterbox-nano":
            from vntts.speech.backends.chatterbox.backend import (
                ChatterboxNanoVoiceRouterBackend,
            )

            return ChatterboxNanoVoiceRouterBackend
        case "moss-tts":
            from vntts.speech.backends.moss.backend import MossTTSVoiceRouterBackend

            return MossTTSVoiceRouterBackend
        case "qwen-tts":
            from vntts.speech.backends.qwen.backend import QwenTTSVoiceRouterBackend

            return QwenTTSVoiceRouterBackend
        case "fish-s2-pro":
            from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend

            return FishTTSVoiceRouterBackend
        case "zonos3-mini":
            from vntts.speech.backends.zonos.backend import ZonosTTSVoiceRouterBackend

            return ZonosTTSVoiceRouterBackend
        case "moss-tts-delay":
            from vntts.speech.backends.moss.delay_backend import (
                MossTTSDelayVoiceRouterBackend,
            )

            return MossTTSDelayVoiceRouterBackend
    raise KeyError(backend)
