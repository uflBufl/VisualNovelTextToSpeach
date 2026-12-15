"""Map isolated backends to their implementations and required runtime modules."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from vntts.fish_backend import FishTTSVoiceRouterBackend
from vntts.moss_delay_backend import MossTTSDelayVoiceRouterBackend
from vntts.qwen_backend import QwenTTSVoiceRouterBackend
from vntts.speech.backends import (
    ChatterboxNanoVoiceRouterBackend,
    MossTTSVoiceRouterBackend,
    PocketTTSVoiceRouterBackend,
)
from vntts.zonos_backend import ZonosTTSVoiceRouterBackend

if TYPE_CHECKING:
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
_BACKEND_CLASSES: dict[
    str, type[SpeechBackend] | type[MossTTSDelayVoiceRouterBackend]
] = {
    "pocket-tts": PocketTTSVoiceRouterBackend,
    "chatterbox-nano": ChatterboxNanoVoiceRouterBackend,
    "moss-tts": MossTTSVoiceRouterBackend,
    "qwen-tts": QwenTTSVoiceRouterBackend,
    "fish-s2-pro": FishTTSVoiceRouterBackend,
    "zonos3-mini": ZonosTTSVoiceRouterBackend,
    "moss-tts-delay": MossTTSDelayVoiceRouterBackend,
}
_CAPABILITIES = {
    name: backend.capabilities for name, backend in _BACKEND_CLASSES.items()
}
