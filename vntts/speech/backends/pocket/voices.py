"""Pocket voice sources and cache identities."""

from dataclasses import dataclass
from itertools import chain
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


@dataclass(frozen=True)
class PocketVoiceSource:
    voice_key: str
    source: str | Path
    reference_root: Path | None = None
    resolved_path: Path | None = None

    @classmethod
    def from_prepared(
        cls, key: str, source: str, root: str | None
    ) -> "PocketVoiceSource":
        if root is None:
            return cls(key, source)
        # Recheck the captured owner, even if the current registry has changed.
        recording = CharacterVoice(key, key, Path(source), reference_root=Path(root))
        path = _validate_voice_reference_ownership(recording)
        return cls(key, source, recording.reference_root, path)

    @property
    def identifier(self) -> str:
        kind = "built-in" if self.source in pocket_tts_preset_voices else "reference-1"
        return f"voice:{self.voice_key}:{kind}"

    def document(self) -> dict[str, str]:
        # A check at preparation time cannot authorize a later worker read.
        data = {"voice_key": self.voice_key, "source": str(self.source)}
        if self.reference_root is not None:
            data["reference_root"] = str(self.reference_root)
        return data


def resolve_pocket_voice_source(
    registry: CharacterVoiceRegistry,
    narrator_reference: str | Path,
    character: str,
    *,
    voice: CharacterVoice | None = None,
    narrator_voice: CharacterVoice | None = None,
) -> PocketVoiceSource:
    if voice is None:
        voice, resolved = registry.resolve_with_reference(character)
    else:
        resolved = _validate_voice_reference_ownership(voice)
    if is_narrator(character) or voice is None:
        if narrator_reference in pocket_tts_preset_voices:
            return PocketVoiceSource("narrator", narrator_reference)
        # A configured narrator may be another character or an explicit
        # recording outside the registry. Never infer ownership from a role.
        path = Path(narrator_reference)
        for owner in chain(
            (
                voice,
                narrator_voice,
                registry.assignments.get("narrator"),
                registry.voices.get("narrator"),
            ),
            registry.assignments.values(),
            registry.voices.values(),
        ):
            if (
                owner is not None
                and owner.reference_root is not None
                and owner.references
                and owner.references[0] == path
            ):
                checked = (
                    resolved
                    if owner is voice
                    else _validate_voice_reference_ownership(owner)
                )
                return PocketVoiceSource(
                    "narrator", path, owner.reference_root, checked
                )
        return PocketVoiceSource("narrator", narrator_reference)
    if not voice.references:
        if voice.speaker in pocket_tts_preset_voices:
            return PocketVoiceSource(voice.speaker, voice.speaker)
        raise TTSConfigurationError(
            f"Voice {voice.character!r} has no reference recording"
        )
    return PocketVoiceSource(
        voice.speaker, voice.references[0], voice.reference_root, resolved
    )
