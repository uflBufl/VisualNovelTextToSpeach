"""Speech setup choices shared by local checks and background file operations."""

from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    FISH_DRAMA_CHOICE,
    FISH_GGUF_CHOICES,
    POCKET_18M_MODEL,
    SPEECH_MODEL_LABELS,
    speech_model_choice,
    speech_model_selection,
)
from vntts.speech.backends.coqui.models import DEFAULT_XTTS

QWEN_BACKEND = "qwen-tts"
POCKET_BACKEND = "pocket-tts"
MOSS_BACKEND = "moss-tts"
COQUI_BACKEND = "coqui-xtts"

POCKET_CLONING = "pocket-voice-cloning"
POCKET_CLONING_CHOICES = {
    POCKET_BACKEND: POCKET_CLONING,
    POCKET_18M_MODEL: "pocket-18m-voice-cloning",
}
POCKET_MODELS = tuple(POCKET_CLONING_CHOICES)
POCKET_CLONING_MODELS = {
    clone: speech_model_selection(choice)[1]
    for choice, clone in POCKET_CLONING_CHOICES.items()
}
FISH_CHOICES = ("fish-s2-pro", FISH_4BIT_CHOICE, FISH_DRAMA_CHOICE, *FISH_GGUF_CHOICES)
MANAGED_MODELS = (*POCKET_MODELS, QWEN_BACKEND)
CONFIGURED_MODELS = frozenset(
    (MOSS_BACKEND, COQUI_BACKEND, "chatterbox-nano", "zonos3-mini", *FISH_CHOICES)
)
MODEL_NAMES = {
    POCKET_BACKEND: "Pocket TTS built-in voices",
    POCKET_CLONING: "Pocket TTS voice cloning",
    POCKET_18M_MODEL: "Pocket TTS 18M built-in voices",
    POCKET_CLONING_CHOICES[POCKET_18M_MODEL]: "Pocket TTS 18M voice cloning",
    QWEN_BACKEND: "Qwen3-TTS",
    MOSS_BACKEND: "OpenMOSS (configured model)",
    COQUI_BACKEND: "XTTS (configured model)",
    "chatterbox-nano": "Chatterbox Nano",
    "zonos3-mini": "ZONOS3-Mini",
    **{choice: SPEECH_MODEL_LABELS[choice] for choice in FISH_CHOICES},
}


def setup_choice(backend: str, model_name: str | None) -> str:
    """Resolve the current runtime choice without changing archived model IDs."""
    if backend == "fish-s2-pro":
        from vntts.speech.backends.fish.model import fish_runtime_source

        model_name = fish_runtime_source(model_name)
    return speech_model_choice(backend, model_name)


def configured_selection(
    backend: str, model_name: str | None
) -> tuple[str, str | None]:
    """Use the same engine and source for local probes and file operations."""
    if backend == FISH_DRAMA_CHOICE:
        return speech_model_selection(backend, model_name)
    engine, default_model = speech_model_selection(backend)
    if backend == COQUI_BACKEND:
        return engine, model_name or DEFAULT_XTTS
    if backend == POCKET_18M_MODEL or backend in FISH_GGUF_CHOICES:
        return engine, default_model
    return engine, model_name if model_name is not None else default_model
