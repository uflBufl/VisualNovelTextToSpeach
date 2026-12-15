"""Pocket voice sources and cache identities."""

from pathlib import Path

from vntts.speech.errors import TTSConfigurationError
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    _validate_voice_reference_ownership,
    is_narrator,
    pocket_tts_preset_voices,
)


def pocket_narrator_reference(
    voice: CharacterVoice | None, fallback: str | Path | None
) -> str | Path:
    if voice is None:
        return fallback or "alba"
    return voice.references[0] if voice.references else voice.speaker


def resolve_pocket_voice_source(
    registry: CharacterVoiceRegistry,
    narrator_reference: str | Path,
    character: str,
    *,
    voice: CharacterVoice | None = None,
) -> tuple[str, str | Path]:
    if voice is None:
        voice = registry.resolve(character)
    else:
        _validate_voice_reference_ownership(voice)
    if is_narrator(character) or voice is None:
        return "narrator", narrator_reference
    if not voice.references:
        if voice.speaker in pocket_tts_preset_voices:
            return voice.speaker, voice.speaker
        raise TTSConfigurationError(
            f"Voice {voice.character!r} has no reference recording"
        )
    return voice.speaker, voice.references[0]


def pocket_voice_reference_identifier(voice_key: str, source: str | Path) -> str:
    kind = "built-in" if source in pocket_tts_preset_voices else "reference-1"
    return f"voice:{voice_key}:{kind}"
