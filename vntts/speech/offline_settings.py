"""Resolve an offline model choice without loading generation jobs."""

from vntts.settings import AppSettings
from vntts.speech.profiles import default_tts_profile, get_tts_profile


def resolve_pregeneration_settings(settings: AppSettings) -> AppSettings:
    """Use the selected offline engine without changing live preferences."""
    settings = settings.updated(
        speech_backend=settings.offline_speech_backend,
        tts_model=settings.offline_tts_model,
        tts_profile=settings.offline_tts_profile,
    )
    backend = settings.speech_backend
    if backend in {"pocket-tts", "chatterbox-nano"}:
        return settings.updated(
            tts_model=settings.effective_tts_model, tts_profile="default"
        )
    if backend in {"qwen-tts", "zonos3-mini", "fish-s2-pro"}:
        return settings.updated(
            tts_model=settings.effective_tts_model
            if backend == "fish-s2-pro"
            else None,
            tts_profile="stable",
            tts_language=settings.effective_tts_language,
        )
    if backend == "moss-tts":
        from vntts.speech.backends.moss.cpp_installation import moss_cpp_requested

        model = settings.tts_model
        if moss_cpp_requested(model) and not str(model or "").lower().endswith(".gguf"):
            settings = settings.updated(tts_model=None)
    try:
        get_tts_profile(settings.tts_profile)
    except ValueError:
        return settings.updated(tts_profile=default_tts_profile)
    return settings
