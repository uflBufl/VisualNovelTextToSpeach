"""MOSS-TTS model and generation profiles."""

from collections.abc import Mapping

from vntts.speech.profiles import resolve_generation_profile

default_moss_tts_model = "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8"

moss_tts_generation_profiles = {
    "stable": {
        "audio_temperature": 0.8,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
    "natural": {
        "audio_temperature": 1.2,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
    "expressive": {
        "audio_temperature": 1.7,
        "audio_top_p": 0.8,
        "audio_top_k": 25,
        "audio_repetition_penalty": 1.0,
    },
}


def get_moss_tts_generation_profile(
    name: object,
    *,
    profiles: Mapping[str, Mapping[str, float]] = moss_tts_generation_profiles,
) -> tuple[str, dict[str, float]]:
    return resolve_generation_profile(name, profiles=profiles, backend="MOSS-TTS")
