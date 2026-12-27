"""Match archived recordings against the current voice-library routing."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath

from vntts_artifacts.voice_manifest import (
    normalize_character_name,
    validate_voice_manifest,
)

from vntts.document_identity import is_lowercase_sha256
from vntts.generated_audio import GeneratedAudioEntryLike, recorded_voice_identity
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_bytes
from vntts.settings import AppSettings
from vntts.voice_library import (
    VoiceLibrary,
    VoiceLibraryReadSnapshot,
    voice_binding_original_references,
)
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    built_in_speakers,
    synthesis_character_for_line,
)


@dataclass(frozen=True)
class RecordedReferenceSources:
    """Original source hashes named by a checksum-verified preparation manifest."""

    voices: Mapping[str, tuple[str, str, tuple[str, ...]]]

    @classmethod
    def capture(cls, path: Path, expected_sha256: str) -> RecordedReferenceSources:
        payload = read_regular_bytes(path)
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("Archived voice manifest changed")
        document = decode_json(payload)
        voices = validate_voice_manifest(document)
        assert isinstance(document, dict)
        identities = {}
        for raw, voice in zip(document["voices"], voices, strict=True):
            references = tuple(PurePosixPath(value) for value in voice.references)
            if not references or any(
                value.parent != PurePosixPath("references")
                or value.suffix != ".wav"
                or not is_lowercase_sha256(value.stem)
                for value in references
            ):
                continue
            source = raw.get("vntts.source_character", voice.character)
            if not isinstance(source, str):
                continue
            identities[normalize_character_name(voice.character)] = (
                source,
                voice.speaker,
                (references[0].stem,),
            )
        return cls(identities)

    def for_entry(self, entry: GeneratedAudioEntryLike) -> tuple[str, ...] | None:
        recorded = recorded_voice_identity(entry)
        document = getattr(entry, "document", entry)
        if recorded is None or not isinstance(document, dict):
            return None
        character = document.get("voice_character")
        if not isinstance(character, str):
            return None
        identity = self.voices.get(normalize_character_name(character))
        if (
            identity is None
            or len(recorded["reference_sha256s"]) != 1
            or identity[0] != recorded["source_character"]
            or identity[1] != recorded["speaker"]
        ):
            return None
        return identity[2]


@dataclass(frozen=True)
class CurrentVoiceIdentity:
    reference_sha256s: tuple[str, ...]
    speaker: str | None = None
    original_reference_sha256s: tuple[str, ...] | None = None


@dataclass
class CurrentVoiceSnapshot:
    """One metadata-only routing projection shared by an entire archive scan."""

    library: VoiceLibraryReadSnapshot
    settings: AppSettings
    _identities: dict[str, CurrentVoiceIdentity | None] = field(default_factory=dict)

    @classmethod
    def capture(
        cls,
        library: VoiceLibrary,
        settings: AppSettings,
        previous: CurrentVoiceSnapshot | None = None,
    ) -> CurrentVoiceSnapshot:
        snapshot = library.read_snapshot(previous.library if previous else None)
        if previous and snapshot is previous.library and settings == previous.settings:
            return previous
        return cls(snapshot, settings)

    def identity(
        self, role: str, *, variant_key: str | None = None
    ) -> CurrentVoiceIdentity | None:
        """Resolve only CURRENT bindings; historical variants never supply a voice."""
        key = normalize_character_name(role)
        if key in self._identities:
            return self._identities[key]
        binding = self.library.binding(role, variant_key=variant_key)
        if key != "narrator" and (binding is None or binding.route == "narrator"):
            identity = self.identity("Narrator")
        elif binding is not None and binding.route == "voice":
            if binding.source_sha256s:
                # Cloning backends synthesize from the first reference in the pool.
                original = voice_binding_original_references(binding)
                identity = CurrentVoiceIdentity(
                    binding.source_sha256s[:1],
                    original_reference_sha256s=original[:1] if original else None,
                )
            elif binding.source_id and binding.source_id.startswith("preset:"):
                speaker = binding.source_id.removeprefix("preset:")
                identity = (
                    CurrentVoiceIdentity((), speaker)
                    if speaker
                    in (
                        *built_in_speakers("pocket-tts"),
                        *built_in_speakers("coqui-xtts"),
                    )
                    else None
                )
            else:
                identity = None
        elif binding is None and key == "narrator":
            speakers = built_in_speakers(
                self.settings.speech_backend, self.settings.effective_tts_model
            )
            candidates: tuple[str | None, ...] = (
                self.settings.narrator_speaker,
                self.settings.tts_speaker,
            )
            if self.settings.speech_backend == "pocket-tts":
                candidates += ("alba",)
            default_speaker = next(
                (value for value in candidates if value in speakers), None
            )
            identity = (
                CurrentVoiceIdentity((), default_speaker) if default_speaker else None
            )
        else:
            identity = None
        self._identities[key] = identity
        return identity

    @cached_property
    def _active_references(self) -> frozenset[str]:
        # A converted reference is also identified by its original source.
        return frozenset(
            hashes[0]
            for binding in self.library.bindings()
            if binding.route == "voice"
            for hashes in (
                binding.source_sha256s,
                voice_binding_original_references(binding),
            )
            if hashes
        )

    def may_match(
        self, entry: GeneratedAudioEntryLike, sources: RecordedReferenceSources | None
    ) -> bool:
        """Rule out impossible voices before resolving the story's actual role."""
        recorded = recorded_voice_identity(entry)
        if recorded is None:
            return False
        references = recorded["reference_sha256s"]
        if not references or references[0] in self._active_references:
            # Built-in voices and model defaults need the role-specific check.
            return True
        original = sources.for_entry(entry) if sources is not None else None
        return original is not None and original[0] in self._active_references

    def matches(
        self,
        entry: GeneratedAudioEntryLike,
        *,
        role: str | None = None,
        variant_key: str | None = None,
        reference_source_sha256s: tuple[str, ...] | None = None,
    ) -> bool:
        """Reject old or unverifiable voices without opening recording files."""
        recorded = recorded_voice_identity(entry)
        document = getattr(entry, "document", entry)
        if recorded is None or not isinstance(document, dict):
            return False
        if role is None:
            requested = document.get("requested_voice_character")
            speaker = document.get("speaker")
            voice = document.get("voice_character")
            if not isinstance(speaker, str):
                speaker = None
            if not isinstance(requested, str):
                requested = speaker or (voice if isinstance(voice, str) else None)
            role = synthesis_character_for_line(speaker, requested)
        if (
            document.get("provider") == "zonos3-mini"
            and recorded["speaker"] == ZONOS_AUTO_SPEAKER
        ):
            # The automatic voice is a model default, not a selectable preset.
            # Do not let a different live engine's default hide a Stories take.
            binding = self.library.binding(role, variant_key=variant_key)
            return (
                document.get("voice_character") == "Narrator"
                and not recorded["reference_sha256s"]
                and (binding is None or binding.route == "narrator")
                and self.library.binding("Narrator") is None
            )
        current = self.identity(role, variant_key=variant_key)
        if current is None:
            return False
        references = (
            reference_source_sha256s
            if reference_source_sha256s is not None
            else tuple(recorded["reference_sha256s"])
        )
        if references not in (
            current.reference_sha256s,
            current.original_reference_sha256s,
        ):
            return False
        if not current.reference_sha256s:
            if recorded["speaker"] != current.speaker:
                return False
            backend, model = document.get("provider"), document.get("model")
            if not isinstance(backend, str) or not isinstance(model, str):
                return False
            if current.speaker not in built_in_speakers(backend, model):
                return False
        return True
