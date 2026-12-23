"""Speech backend availability for source and frozen application builds."""

import os
import platform
import sys

from vntts.application_bundle import get_bundle_root
from vntts.speech.runtime.paths import PathInput, find_bundled_speech_runtime
from vntts.speech.runtime.platform import is_windows_x64, uses_chatterbox_mlx

SPEECH_BACKEND_LABELS = {
    "pocket-tts": "Pocket TTS",
    "coqui-xtts": "XTTS",
    "chatterbox-nano": "Chatterbox Nano",
    "moss-tts": "MOSS-TTS Local v1.5",
    "qwen-tts": "Qwen3-TTS",
    "zonos3-mini": "ZONOS3-Mini",
    "fish-s2-pro": "Fish Audio",
}

POCKET_DEFAULT_MODEL = "english_2026-10"
POCKET_18M_MODEL = "english_18m_2026-10"
FISH_4BIT_CHOICE = "fish-s2-pro-4bit"
FISH_DRAMA_CHOICE = "fish-drama-3-3bit"
FISH_GGUF_CHOICE = "fish-s2-pro-gguf-q4-k"
FISH_GGUF_Q8_CHOICE = "fish-s2-pro-gguf-q8-0"
FISH_GGUF_CHOICES = (FISH_GGUF_CHOICE, FISH_GGUF_Q8_CHOICE)
SPEECH_MODEL_LABELS = {
    **SPEECH_BACKEND_LABELS,
    POCKET_18M_MODEL: "Pocket TTS 18M",
    "fish-s2-pro": "Fish S2 Pro (8-bit)",
    FISH_4BIT_CHOICE: "Fish S2 Pro (4-bit)",
    FISH_DRAMA_CHOICE: "Fish Drama 3 (3-bit)",
    FISH_GGUF_CHOICE: "Fish S2 Pro (GGUF Q4_K, 4-bit)",
    FISH_GGUF_Q8_CHOICE: "Fish S2 Pro (GGUF Q8_0, 8-bit)",
}


def speech_model_choice(backend: str, model_name: str | None) -> str:
    """Key of a concrete model in installed-model pickers and preparation."""
    if backend == "fish-s2-pro":
        from vntts.speech.backends.fish.model import fish_model_bits, fish_model_source

        # Also used to label archived audio. Keep its original model identity.
        source = fish_model_source(model_name)
        if source in FISH_GGUF_CHOICES:
            return source
        return {3: FISH_DRAMA_CHOICE, 4: FISH_4BIT_CHOICE}.get(
            fish_model_bits(source), backend
        )
    return (
        POCKET_18M_MODEL
        if backend == "pocket-tts" and model_name == POCKET_18M_MODEL
        else backend
    )


def speech_model_selection(
    choice: str, custom_model: str | None = None
) -> tuple[str, str | None]:
    if choice == POCKET_18M_MODEL:
        return "pocket-tts", POCKET_18M_MODEL
    if choice in FISH_GGUF_CHOICES:
        return "fish-s2-pro", choice
    if choice == FISH_DRAMA_CHOICE:
        from vntts.speech.backends.fish.model import (
            DRAMA_REPO,
            fish_model_source,
            is_fish_drama,
        )

        if is_fish_drama(custom_model):
            return "fish-s2-pro", fish_model_source(custom_model)
        return "fish-s2-pro", DRAMA_REPO
    if choice in {"fish-s2-pro", FISH_4BIT_CHOICE}:
        if is_windows_x64():
            return "fish-s2-pro", FISH_GGUF_CHOICE
        from vntts.speech.backends.fish.model import MODEL_4BIT_REPO, local_fish_bits

        four_bit = choice == FISH_4BIT_CHOICE
        if local_fish_bits(custom_model) == (4 if four_bit else 8):
            return "fish-s2-pro", custom_model
        return "fish-s2-pro", MODEL_4BIT_REPO if four_bit else None
    if choice in {"pocket-tts", "zonos3-mini"}:
        return choice, None
    return choice, custom_model


def speech_model_profile(backend: str, profile: str) -> str:
    if backend == "pocket-tts":
        return "default"
    return "stable" if backend in {"zonos3-mini", "fish-s2-pro"} else profile


def speech_model_language(backend: str, language: str | None) -> str | None:
    return "English" if backend == "zonos3-mini" else language


def _frozen_moss_backend_available() -> bool:
    if sys.platform == "win32" and platform.machine().casefold() in {"amd64", "x86_64"}:
        return True  # Windows x64 provisions the native runtime during setup.
    return bool(os.environ.get("VNTTS_MOSS_CPP_EXECUTABLE"))


def packaged_speech_backend_available(
    backend: str, bundle_root: PathInput | None = None
) -> bool:
    """Check a backend or a concrete picker choice before offering setup."""
    if backend in FISH_GGUF_CHOICES:
        # The native runtime is installed with the model, including in frozen builds.
        return is_windows_x64()
    if backend == "fish-s2-pro" and is_windows_x64():
        return True
    if backend in {FISH_4BIT_CHOICE, FISH_DRAMA_CHOICE}:
        backend = "fish-s2-pro"
    if backend == POCKET_18M_MODEL:
        backend = "pocket-tts"
    bundle_root = get_bundle_root() if bundle_root is None else bundle_root
    if backend in {"zonos3-mini", "fish-s2-pro"}:
        return (
            sys.platform == "darwin"
            and platform.machine().casefold() == "arm64"
            and (
                bundle_root is None
                or find_bundled_speech_runtime(backend, bundle_root) is not None
            )
        )
    if bundle_root is None:
        return backend in SPEECH_BACKEND_LABELS and (
            backend != "qwen-tts"
            or sys.platform == "darwin"
            and platform.machine().casefold() == "arm64"
            or sys.platform == "win32"
            and platform.machine().casefold() in {"amd64", "x86_64"}
        )
    if backend == "chatterbox-nano":
        return (
            uses_chatterbox_mlx()
            and find_bundled_speech_runtime(backend, bundle_root) is not None
        )
    if backend == "coqui-xtts":
        return True
    if backend == "moss-tts":
        return _frozen_moss_backend_available()
    if backend == "pocket-tts":
        return find_bundled_speech_runtime(backend, bundle_root) is not None
    if backend == "qwen-tts":
        return (
            sys.platform == "win32"
            and find_bundled_speech_runtime(backend, bundle_root) is not None
        )
    return False


def speech_backend_options(
    current_backend: str | None, bundle_root: PathInput | None = None
) -> tuple[tuple[str, str, bool], ...]:
    bundle_root = get_bundle_root() if bundle_root is None else bundle_root
    if bundle_root is None:
        return tuple(
            (label, backend, packaged_speech_backend_available(backend))
            for backend, label in SPEECH_BACKEND_LABELS.items()
        )
    options = [
        (label, backend, True)
        for backend, label in SPEECH_BACKEND_LABELS.items()
        if packaged_speech_backend_available(backend, bundle_root)
    ]
    if current_backend and not any(
        backend == current_backend for _label, backend, _available in options
    ):
        label = SPEECH_BACKEND_LABELS.get(current_backend, current_backend)
        options.append(
            (f"{label} (not included in this package)", current_backend, False)
        )
    return tuple(options)
