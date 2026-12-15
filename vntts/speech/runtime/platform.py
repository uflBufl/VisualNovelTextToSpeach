"""Select isolated speech recipes without importing model dependencies."""

import platform
import sys

RUNTIME_ENVIRONMENT_VARIABLES = {
    "pocket-tts": "VNTTS_POCKET_TTS_RUNTIME",
    "chatterbox-nano": "VNTTS_CHATTERBOX_RUNTIME",
    "moss-tts": "VNTTS_MOSS_RUNTIME",
    "fish-s2-pro": "VNTTS_FISH_RUNTIME",
    "qwen-tts": "VNTTS_QWEN_RUNTIME",
    "zonos3-mini": "VNTTS_ZONOS_RUNTIME",
    "moss-tts-delay": "VNTTS_MOSS_DELAY_RUNTIME",
}


def is_windows_x64() -> bool:
    return sys.platform == "win32" and platform.machine().casefold() in {
        "amd64",
        "x86_64",
    }


def uses_chatterbox_mlx() -> bool:
    return sys.platform == "darwin" and platform.machine().casefold() in {
        "arm64",
        "aarch64",
    }


def runtime_project_name(backend: str) -> str:
    return (
        "chatterbox-nano-mlx"
        if backend == "chatterbox-nano" and uses_chatterbox_mlx()
        else backend
    )


def runtime_python_version(backend: str) -> str:
    return "3.12" if runtime_project_name(backend) == "chatterbox-nano-mlx" else "3.14"
