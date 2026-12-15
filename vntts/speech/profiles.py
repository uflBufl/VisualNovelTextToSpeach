"""Generation profiles and playback settings shared by speech backends."""

from vntts.speech.errors import TTSConfigurationError

tts_profiles: dict[str, dict[str, object]] = {
    "stable": {
        "temperature": 0.70,
        "top_p": 0.80,
        "top_k": 40,
        "repetition_penalty": 10.0,
        "speed": 1.0,
        "split_sentences": True,
        "sound_norm_refs": True,
    },
    "natural": {
        "temperature": 0.85,
        "top_p": 0.90,
        "top_k": 50,
        "repetition_penalty": 2.0,
        "speed": 0.98,
        "split_sentences": False,
        "sound_norm_refs": True,
    },
    "expressive": {
        "temperature": 0.95,
        "top_p": 0.95,
        "top_k": 60,
        "repetition_penalty": 2.0,
        "speed": 0.98,
        "split_sentences": False,
        "sound_norm_refs": True,
    },
}
default_tts_profile = "stable"


def get_tts_profile(name: str) -> dict[str, object]:
    try:
        return dict(tts_profiles[name])
    except KeyError as error:
        available = ", ".join(sorted(tts_profiles))
        raise TTSConfigurationError(
            f"Unknown TTS profile {name!r}; available profiles: {available}"
        ) from error


def validate_volume(volume: object) -> float:
    if isinstance(volume, bool) or not isinstance(volume, (int, float)):
        raise TTSConfigurationError("Volume must be a number from 0 to 1")
    if not 0 <= volume <= 1:
        raise TTSConfigurationError("Volume must be between 0 and 1")
    return float(volume)


def validate_speed(speed: object) -> float:
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise TTSConfigurationError("Speech speed must be a number")
    if not 0.5 <= speed <= 1.5:
        raise TTSConfigurationError("Speech speed must be between 0.5 and 1.5")
    return float(speed)
