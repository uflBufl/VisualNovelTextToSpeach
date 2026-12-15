"""Explicit immutable authoring policy for unresolved named voice roles."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from vntts_artifacts import VoiceGenerationQueue
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.json_types import has_schema_version
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    CharacterVoice,
    CharacterVoiceRegistry,
    built_in_speakers,
    synthesis_character_for_line,
)

MISSING_VOICE_POLICY_VERSION = 1
BLOCK_MISSING_VOICE = "block"
NARRATOR_ROLES = "narrator_roles"
NARRATOR_ALL_UNRESOLVED = "narrator_all_unresolved"
MISSING_VOICE_POLICY_MODES = {
    BLOCK_MISSING_VOICE,
    NARRATOR_ROLES,
    NARRATOR_ALL_UNRESOLVED,
}


class MissingVoicePolicyError(ValueError):
    """A missing-voice policy is unsafe or malformed."""


@dataclass(frozen=True)
class MissingVoicePolicy:
    mode: str = BLOCK_MISSING_VOICE
    roles: tuple[str, ...] = ()
    _role_keys: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in MISSING_VOICE_POLICY_MODES:
            raise MissingVoicePolicyError(
                f"Unsupported missing-voice mode: {self.mode!r}"
            )
        normalized: dict[str, str] = {}
        for role in self.roles:
            if not isinstance(role, str) or not role.strip():
                raise MissingVoicePolicyError(
                    "Missing-voice roles must be non-empty text"
                )
            cleaned = role.strip()
            key = normalize_character_name(cleaned)
            if not key:
                raise MissingVoicePolicyError(
                    f"Missing-voice role is invalid: {role!r}"
                )
            previous = normalized.get(key)
            if previous is not None and previous != cleaned:
                raise MissingVoicePolicyError(
                    f"Missing-voice roles collide after normalization: {previous!r}, {cleaned!r}"
                )
            normalized[key] = cleaned
        canonical = tuple(sorted(normalized.values(), key=str.casefold))
        if self.mode == NARRATOR_ROLES and not canonical:
            raise MissingVoicePolicyError(
                "narrator_roles policy requires at least one exact role"
            )
        if self.mode != NARRATOR_ROLES and canonical:
            raise MissingVoicePolicyError(
                f"{self.mode} policy must not contain an exact role list"
            )
        object.__setattr__(self, "roles", canonical)
        object.__setattr__(self, "_role_keys", frozenset(normalized))

    @classmethod
    def from_document(cls, value: object) -> MissingVoicePolicy:
        if value is None:
            return cls()
        if not isinstance(value, dict) or set(value) != {
            "schema_version",
            "mode",
            "roles",
        }:
            raise MissingVoicePolicyError("Missing-voice policy document is malformed")
        if not has_schema_version(value, MISSING_VOICE_POLICY_VERSION):
            raise MissingVoicePolicyError(
                f"Unsupported missing-voice policy version: {value.get('schema_version')!r}"
            )
        roles = value.get("roles")
        mode = value.get("mode")
        if not isinstance(mode, str):
            raise MissingVoicePolicyError(f"Unsupported missing-voice mode: {mode!r}")
        if not isinstance(roles, list):
            raise MissingVoicePolicyError("Missing-voice policy roles must be a list")
        return cls(mode=mode, roles=tuple(roles))

    def to_document(self) -> dict[str, object]:
        return {
            "schema_version": MISSING_VOICE_POLICY_VERSION,
            "mode": self.mode,
            "roles": list(self.roles),
        }

    def applies_to(self, role: object) -> bool:
        if self.mode == BLOCK_MISSING_VOICE:
            return False
        key = normalize_character_name(str(role or ""))
        if self.mode == NARRATOR_ALL_UNRESOLVED:
            return bool(key) and key != "narrator"
        return key in self._role_keys


def generation_voice_configured(
    backend: str | None,
    speaker: str,
    references: Sequence[object],
    *,
    model_name: str | None = None,
) -> bool:
    return bool(references) or (
        speaker in built_in_speakers(backend or "", model_name)
        or backend == "zonos3-mini"
        and speaker == ZONOS_AUTO_SPEAKER
    )


def generation_voice_ready(
    voice: CharacterVoice | None,
    backend: str | None,
    reference_available: Callable[[Path], bool] = Path.is_file,
    *,
    model_name: str | None = None,
) -> bool:
    return (
        voice is not None
        and generation_voice_configured(
            backend, voice.speaker, voice.references, model_name=model_name
        )
        and all(reference_available(path) for path in voice.references)
    )


def narrator_fallback_overrides(
    queue: VoiceGenerationQueue | GenerationQueueIndex,
    registry: CharacterVoiceRegistry,
    narrator_voice: CharacterVoice | None,
    policy: MissingVoicePolicy,
    backend: str,
    reference_available: Callable[[Path], bool] = Path.is_file,
    *,
    model_name: str | None = None,
) -> dict[str, str]:
    if policy.mode == BLOCK_MISSING_VOICE:
        return {}
    if not (
        backend == "zonos3-mini"
        and narrator_voice is None
        or generation_voice_ready(
            narrator_voice, backend, reference_available, model_name=model_name
        )
    ):
        return {}
    requested_characters = (
        queue.characters
        if isinstance(queue, GenerationQueueIndex)
        else dict.fromkeys(
            synthesis_character_for_line(item.speaker, item.voice_character)
            for item in queue.items
        )
    )
    overrides = {}
    for requested in requested_characters:
        if requested == "Narrator" or not policy.applies_to(requested):
            continue
        voice = registry.resolve(requested)
        if voice is None or not generation_voice_configured(
            backend, voice.speaker, voice.references, model_name=model_name
        ):
            overrides[requested] = "Narrator"
    return overrides
