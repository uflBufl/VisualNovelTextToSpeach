"""Local speech model checks. These never start setup or acquire model files."""

from collections.abc import Container
from pathlib import Path

from vntts.model_catalog_assets import managed_model_removable
from vntts.release_backends import (
    FISH_4BIT_CHOICE,
    packaged_speech_backend_available,
    speech_model_selection,
)
from vntts.speech import catalog
from vntts.speech.backends.moss import cpp_installation
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.backends.qwen import model as qwen_model
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.model_choices import (
    CONFIGURED_MODELS,
    FISH_CHOICES,
    MANAGED_MODELS,
    MODEL_NAMES,
    POCKET_BACKEND,
    POCKET_CLONING_MODELS,
    POCKET_MODELS,
    QWEN_BACKEND,
    configured_selection,
    setup_choice,
)


def included_in_package(choice: str) -> bool:
    if choice in POCKET_CLONING_MODELS:
        choice = POCKET_BACKEND
    return packaged_speech_backend_available(choice)


def available_managed_models() -> dict[str, str]:
    """Choices offered for a request without a configured model source."""
    return {key: MODEL_NAMES[key] for key in MANAGED_MODELS if included_in_package(key)}


def supports_backend(
    backend: str | None, *, models: Container[str], configured_backend: str | None
) -> bool:
    if backend is None:
        return False
    if backend == "fish-s2-pro":
        # The generic engine key doubles as the MLX 8-bit picker entry.
        return included_in_package(FISH_4BIT_CHOICE)
    if backend in POCKET_CLONING_MODELS:
        return POCKET_BACKEND in models
    if backend in models:
        return True
    return (
        backend in CONFIGURED_MODELS
        and (backend == configured_backend or backend in FISH_CHOICES)
        and included_in_package(backend)
    )


def is_ready_for_use(
    backend: str | None,
    *,
    model_name: str | None = None,
    models: Container[str],
    cache_dir: Path,
    pocket_repair_required: bool = False,
) -> bool:
    """Check current local assets for an engine/source pair or a picker choice."""
    if backend is None:
        return False
    choice = setup_choice(backend, model_name)
    if choice in POCKET_CLONING_MODELS:
        return POCKET_BACKEND in models and pocket_model.pocket_model_ready(
            POCKET_CLONING_MODELS[choice]
        )
    if choice in MANAGED_MODELS and choice not in models:
        return False
    if choice in POCKET_MODELS:
        if pocket_repair_required:
            return False
        return pocket_model.pocket_public_assets_status(
            speech_model_selection(choice)[1]
        ).ready
    if choice == QWEN_BACKEND:
        return qwen_model.qwen_assets_status(cache_dir=cache_dir).ready
    engine, source = configured_selection(choice, model_name)
    return catalog.configured_speech_ready(engine, source)


def is_removable(backend: str, model_name: str | None, *, cache_dir: Path) -> bool:
    """Check the same concrete variant that the removal worker would receive."""
    engine, source = configured_selection(backend, model_name)
    if backend in MANAGED_MODELS:
        return managed_model_removable(engine, cache_dir, model_name=source)
    return catalog.configured_speech_removable(engine, source)


def moss_runtime_issue(model_name: str | None) -> str:
    try:
        cpp_installation.moss_cpp_paths(model_name)
    except (OSError, TTSConfigurationError) as error:
        return str(error)
    return ""
