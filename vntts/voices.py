import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from functools import cached_property
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Literal, Protocol

from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    validate_voice_manifest,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestError as VoiceManifestError,
)
from vntts_artifacts.voice_manifest import (
    normalize_character_name as normalize_character_name,
)

from vntts.application_directories import get_local_data_directory
from vntts.cleanup import cleanup_on_exit, temporary_directory
from vntts.document_identity import file_sha256, is_lowercase_sha256
from vntts.json_types import has_schema_version, is_json_object
from vntts.path_safety import open_regular_candidate, read_regular_text
from vntts.speech.backends.coqui.models import DEFAULT_XTTS, XTTS_V2_SPEAKERS
from vntts.voice_library import (
    VoiceBinding,
    VoiceBindingRollback,
    VoiceDiscovery,
    VoiceLibrary,
    VoiceLibraryReadSnapshot,
    VoiceSelection,
)

if TYPE_CHECKING:
    from vntts.reference_transcripts import ReferenceTranscriber

default_voice_choice_id = "default"
ZONOS_AUTO_SPEAKER = "ZONOS3-Mini default voice"
REFERENCE_SELECTION_EXTENSION = "vntts.authoring.reference_selection"
REFERENCE_SELECTION_SCHEMA_VERSION = 1
pocket_tts_preset_voices = (
    "alba",
    "anna",
    "azelma",
    "bill_boerst",
    "caro_davy",
    "charles",
    "cosette",
    "eponine",
    "estelle",
    "eve",
    "fantine",
    "george",
    "giovanni",
    "jane",
    "javert",
    "jean",
    "juergen",
    "lola",
    "marius",
    "mary",
    "michael",
    "paul",
    "peter_yearsley",
    "rafael",
    "stuart_bell",
    "vera",
)


def built_in_speakers(backend: str, model_name: str | None = None) -> tuple[str, ...]:
    if backend == "pocket-tts":
        return pocket_tts_preset_voices
    if backend == "coqui-xtts" and model_name in {None, DEFAULT_XTTS}:
        return XTTS_V2_SPEAKERS
    return ()


def built_in_speaker_label(speaker: str) -> str:
    if speaker in XTTS_V2_SPEAKERS:
        return speaker
    return speaker.replace("_", " ").title()


def reference_admission_policy(speech_backend: str) -> str:
    """Choose the evidence required to admit a recording for this engine."""
    return (
        "audio-only"
        if speech_backend in {"moss-tts", "zonos3-mini"}
        else "transcript-bound"
    )


def _unbound_selected_transcript_character(selection: object) -> str | None:
    """Older selection manifests kept the transcript of the original first WAV."""
    if not isinstance(selection, dict) or not has_schema_version(
        selection, REFERENCE_SELECTION_SCHEMA_VERSION
    ):
        return None
    character = selection.get("character")
    selected = selection.get("selected_reference")
    candidates = selection.get("candidate_references")
    if (
        isinstance(character, str)
        and isinstance(selected, str)
        and isinstance(candidates, list)
        and candidates
        and isinstance(candidates[0], dict)
        and isinstance(candidates[0].get("path"), str)
        and candidates[0]["path"] != selected
    ):
        return character
    return None


@dataclass(frozen=True)
class VoiceChoice:
    id: str
    label: str
    description: str = ""


@dataclass(frozen=True)
class CharacterVoice:
    character: str
    speaker: str
    reference: Path | None = None
    aliases: tuple[str, ...] = ()
    references: tuple[Path, ...] = ()
    reference_root: Path | None = None
    source_character: str | None = None
    reference_transcript: str | None = None
    pending_subtitles: tuple[VoiceBinding, "ReferenceTranscriber"] | None = field(
        default=None, repr=False, compare=False
    )

    @cached_property
    def conditioning_transcript(self) -> str | None:
        """Resolve an older or audio-only assignment only when it is actually read."""
        if self.reference_transcript is not None or self.pending_subtitles is None:
            return self.reference_transcript
        from vntts.pregeneration.jobs.voices import (
            VoiceCandidate,
            _reference_duration_seconds,
        )
        from vntts.reference_transcripts import resolve_candidate_transcript

        binding, transcriber = self.pending_subtitles
        source = self.references[0]
        candidate = VoiceCandidate(
            self.character,
            self.character,
            self.speaker,
            binding.source_sha256s,
            first_reference_duration_seconds=_reference_duration_seconds(source),
        ).with_binding(binding)
        return resolve_candidate_transcript(
            candidate,
            lambda: read_voice_reference_bytes(self, source),
            transcriber=transcriber,
        ).reference_transcript

    @property
    def known_transcript(self) -> str | None:
        """Read the cached result for this binding without starting recognition."""
        if "conditioning_transcript" in vars(self):
            return self.conditioning_transcript
        return self.reference_transcript

    @property
    def donor_name(self) -> str:
        return voice_source_label(self.source_character or self.character)

    @property
    def donor_id(self) -> str:
        return f"character:{normalize_character_name(self.donor_name)}"

    def choice(self) -> VoiceChoice:
        return VoiceChoice(
            f"character:{normalize_character_name(self.character)}",
            self.source_character or self.character,
            "Imported character voice",
        )

    def __post_init__(self) -> None:
        references = self.references
        if not references and self.reference is not None:
            references = (self.reference,)
        if references and self.reference is None:
            object.__setattr__(self, "reference", references[0])
        object.__setattr__(self, "references", tuple(references))


class CharacterVoiceRegistry:
    def __init__(self, voices: Sequence[CharacterVoice] = ()) -> None:
        self.voices: dict[str, CharacterVoice] = {}
        self.voice_names: dict[str, str] = {}
        self.assignments: dict[str, CharacterVoice | None] = {}
        self.assignment_names: dict[str, str] = {}
        for voice in voices:
            self._add_name(voice.character, voice)
            for alias in voice.aliases:
                self._add_name(alias, voice)

    @classmethod
    def from_file(cls, manifest_path: str | os.PathLike[str]) -> CharacterVoiceRegistry:
        manifest_path = Path(manifest_path).expanduser().resolve()
        # Building the registry resolves and checks each reference below.
        manifest, entries = _read_voice_entries(manifest_path, allow_legacy=True)
        return cls.from_validated_manifest(manifest, entries, manifest_path)

    @classmethod
    def from_document(
        cls, manifest: object, manifest_path: str | os.PathLike[str]
    ) -> CharacterVoiceRegistry:
        """Project captured data using the original manifest's reference root."""
        manifest_path = Path(manifest_path).expanduser().resolve()
        entries = validate_voice_manifest(manifest, allow_legacy=True)
        return cls.from_validated_manifest(manifest, entries, manifest_path)

    @classmethod
    def from_validated_manifest(
        cls,
        manifest: object,
        entries: Sequence[VoiceManifestEntry],
        manifest_path: Path,
    ) -> CharacterVoiceRegistry:
        if not isinstance(manifest, dict):
            raise VoiceManifestError("Voice manifest must be a JSON object")
        reference_root = manifest_path.parent
        unbound_transcript = _unbound_selected_transcript_character(
            manifest.get(REFERENCE_SELECTION_EXTENSION)
        )
        source_characters: list[str | None] = []
        for raw in manifest["voices"]:
            source = raw.get("vntts.source_character")
            if source is not None and (
                not isinstance(source, str) or not source.strip()
            ):
                raise VoiceManifestError(
                    "Source character display identity must be non-empty text"
                )
            source_characters.append(source.strip() if source else None)
        voices = [
            CharacterVoice(
                character=entry.character,
                speaker=entry.speaker,
                aliases=entry.aliases,
                references=tuple(
                    _contained_manifest_reference(
                        manifest_path,
                        reference,
                        entry_index=index,
                        reference_root=reference_root,
                    )
                    for reference in entry.references
                ),
                reference_root=reference_root,
                source_character=source_character,
                reference_transcript=(
                    str(raw["vntts.reference_transcript"]).strip()
                    if entry.character != unbound_transcript
                    and isinstance(raw.get("vntts.reference_transcript"), str)
                    and raw["vntts.reference_transcript"].strip()
                    else None
                ),
            )
            for index, (entry, source_character, raw) in enumerate(
                zip(entries, source_characters, manifest["voices"], strict=True)
            )
        ]
        return cls(voices)

    def _lookup(
        self, character: str | None, *, use_assignment: bool = True
    ) -> CharacterVoice | None:
        key = normalize_character_name(synthesis_character(character))
        if use_assignment and key in self.assignments:
            return self.assignments[key]
        return self.voices.get(key)

    def resolve(
        self, character: str | None, *, use_assignment: bool = True
    ) -> CharacterVoice | None:
        voice = self._lookup(character, use_assignment=use_assignment)
        if voice is not None:
            _validate_voice_reference_ownership(voice)
        return voice

    def prepare_transcript(self, character: str) -> None:
        """Resolve only the requested binding, falling back to the narrator."""
        voice = self._lookup(character) or self._lookup("Narrator")
        if voice is not None and voice.pending_subtitles is not None:
            _ = voice.conditioning_transcript

    def resolve_with_reference(
        self, character: str | None
    ) -> tuple[CharacterVoice | None, Path | None]:
        """Keep the first checked path for this request only."""
        voice = self._lookup(character)
        if voice is None or not voice.references:
            return voice, None
        source = _validate_voice_reference_ownership(voice)
        if source is None:
            # External recordings may be links. Follow their current target.
            source = voice.references[0].expanduser().resolve()
        return voice, source

    def resolve_source(self, source_id: str) -> CharacterVoice | None:
        if source_id == default_voice_choice_id:
            return None
        source_type, separator, value = (source_id or "").partition(":")
        if not separator or not value:
            raise VoiceManifestError(f"Invalid voice choice: {source_id!r}")
        if source_type == "preset":
            return CharacterVoice(value, value)
        if source_type == "character":
            voice = self.voices.get(normalize_character_name(value))
            if voice is None:
                raise VoiceManifestError(
                    f"The selected voice is no longer available: {value!r}"
                )
            _validate_voice_reference_ownership(voice)
            return voice
        raise VoiceManifestError(f"Unknown voice choice: {source_id!r}")

    def set_assignment(self, character: str, source_id: str) -> None:
        normalized_name = normalize_character_name(character)
        if not normalized_name:
            raise VoiceManifestError("Character name is required")
        voice = self.resolve_source(source_id)
        self.assignments[normalized_name] = voice
        self.assignment_names[normalized_name] = character.strip()

    def unique_voices(self) -> tuple[CharacterVoice, ...]:
        return tuple({id(voice): voice for voice in self.voices.values()}.values())

    def choices(self) -> tuple[VoiceChoice, ...]:
        return tuple(
            voice.choice()
            for voice in sorted(
                self.unique_voices(), key=lambda item: item.character.casefold()
            )
        )

    def resolve_closest_character(
        self, character: str | None, *, minimum_similarity: float = 0.78
    ) -> str | None:
        """Resolve a speaker name without replacing it with its assigned voice."""
        original = synthesis_character(character)
        normalized_name = normalize_character_name(original)
        if normalized_name in self.assignments:
            return self.assignment_names.get(normalized_name, str(original).strip())
        closest_name = self._closest_voice_name(normalized_name, minimum_similarity)
        return None if closest_name is None else self.voice_names[closest_name]

    def _closest_voice_name(
        self, normalized_name: str, minimum_similarity: float
    ) -> str | None:
        if normalized_name in self.voices:
            return normalized_name
        if len(normalized_name) < 3:
            return None

        best_similarity = 0.0
        best_name = None
        for configured_name in self.voices:
            if len(configured_name) < 3:
                continue
            similarity = SequenceMatcher(
                None,
                normalized_name,
                configured_name,
            ).ratio()
            if similarity > best_similarity:
                best_similarity = similarity
                best_name = configured_name
        if best_similarity < minimum_similarity:
            return None
        return best_name

    def _add_name(self, name: str, voice: CharacterVoice) -> None:
        normalized_name = normalize_character_name(name)
        existing_voice = self.voices.get(normalized_name)
        if existing_voice is not None and existing_voice != voice:
            raise VoiceManifestError(f"Duplicate voice name or alias: {name!r}")
        self.voices[normalized_name] = voice
        self.voice_names[normalized_name] = name


def application_voice_library() -> VoiceLibrary:
    return VoiceLibrary(get_local_data_directory() / "voice-library")


def voice_source_label(name: str) -> str:
    """Display the donor name without generated catalog identifiers."""
    name = name.strip()
    generated = re.fullmatch(r"Player candidate (.+) [0-9a-f]{12}", name)
    return generated.group(1) if generated else name


def compatible_voice_binding(
    binding: VoiceBinding | None, backend: str
) -> VoiceBinding | None:
    if (
        backend == "zonos3-mini"
        and binding
        and (binding.source_id or "").startswith("preset:")
    ):
        return None
    return binding


def voice_binding_label(binding: VoiceBinding | None) -> str | None:
    if binding is None:
        return None
    if binding.route == "narrator":
        return "Narrator"
    if binding.route == "live-fallback":
        return "Backend default live voice"
    source_id = binding.source_id
    if isinstance(source_id, str) and source_id.startswith("preset:"):
        return built_in_speaker_label(source_id.removeprefix("preset:"))
    evidence = binding.provenance.get("evidence")
    if isinstance(evidence, dict):
        source = evidence.get("source_character") or evidence.get("selected_character")
        if isinstance(source, str) and source.strip():
            return voice_source_label(source)
    if isinstance(source_id, str) and source_id:
        return source_id.removeprefix("character:").replace("_", " ").title()
    return voice_source_label(binding.role) if isinstance(binding.role, str) else None


def _binding_reference_transcript(binding: VoiceBinding) -> str | None:
    evidence = binding.provenance.get("evidence")
    text = evidence.get("reference_transcript") if isinstance(evidence, dict) else None
    return (text.strip() or None) if isinstance(text, str) else None


def voice_binding_source_id(binding: VoiceBinding | None) -> str | None:
    if binding is None:
        return None
    if binding.route != "voice":
        return default_voice_choice_id
    source_id = binding.source_id
    if isinstance(source_id, str):
        return source_id
    identity = hashlib.sha256("\0".join(binding.source_sha256s).encode("ascii"))
    transcript = _binding_reference_transcript(binding)
    if transcript:
        identity.update(b"\0reference_transcript\0" + transcript.encode("utf-8"))
    else:
        evidence = binding.provenance.get("evidence")
        if isinstance(evidence, dict) and evidence.get("reference_transcript") == "":
            # A role with an explicit clear must not inherit another role's subtitle.
            identity.update(b"\0reference_transcript\0")
    return f"character:voicelibrary{identity.hexdigest()[:16]}"


def is_voice_library_reference_character(character: str) -> bool:
    return re.fullmatch(r"voicelibrary[0-9a-f]{16}", character.casefold()) is not None


def voice_binding_matches_references(
    binding: VoiceBinding, checksums: tuple[str, ...]
) -> bool:
    """Match owned WAVs or the verified original audio they were converted from."""
    return checksums in (
        binding.source_sha256s,
        voice_binding_original_references(binding),
    )


def voice_binding_original_references(binding: VoiceBinding) -> tuple[str, ...] | None:
    evidence = binding.provenance.get("evidence")
    original = (
        evidence.get("source_reference_sha256s") if isinstance(evidence, dict) else None
    )
    if (
        bool(binding.source_sha256s)
        and isinstance(original, list)
        and len(original) == len(binding.source_sha256s)
        and all(is_lowercase_sha256(checksum) for checksum in original)
    ):
        return tuple(original)
    return None


def voice_binding_original_source_id(binding: VoiceBinding) -> str | None:
    evidence = binding.provenance.get("evidence")
    source_id = evidence.get("source_id") if isinstance(evidence, dict) else None
    return source_id if isinstance(source_id, str) else None


def voice_source_discoveries(
    voice: CharacterVoice | None,
    role: str,
    source_id: str,
    *,
    variant_key: str | None = None,
    method: Literal["automatic", "manual"] = "automatic",
    evidence: object | None = None,
    algorithm: str | None = None,
) -> tuple[VoiceDiscovery, ...]:
    if voice is None or not voice.references:
        return ()
    source_evidence = {
        "source_id": source_id,
        "source_character": voice.source_character or voice.character,
        "speaker": voice.speaker,
        "evidence": evidence,
    }
    return tuple(
        VoiceDiscovery(
            role,
            reference,
            variant_key=variant_key,
            method=method,
            evidence=source_evidence,
            algorithm=algorithm,
        )
        for reference in voice.references
    )


def remember_voice_binding(
    library: VoiceLibrary,
    registry: CharacterVoiceRegistry,
    role: str,
    source_id: str,
    *,
    variant_key: str | None = None,
    method: Literal["automatic", "manual"] = "manual",
    evidence: object | None = None,
    reference_transcript: str | None = None,
    source_excerpts: Sequence[str] = (),
    source_line_ids: Sequence[str] = (),
    source_bank: str | None = None,
    algorithm: str | None = None,
    only_if_unbound: bool = False,
    expected_binding: VoiceBinding | None = None,
    rollback: VoiceBindingRollback | None = None,
    expected_reference_sha256s: tuple[str, ...] | None = None,
) -> VoiceBinding:
    """Persist one role decision, copying game references into the library."""
    voice = registry.resolve_source(source_id)
    if expected_reference_sha256s is not None and len(
        expected_reference_sha256s
    ) != len(voice.references if voice else ()):
        raise VoiceManifestError(
            "Selected voice reference changed. Reopen the voice editor."
        )
    if source_id == default_voice_choice_id:
        return library.select(
            role,
            variant_key=variant_key,
            route="live-fallback" if is_narrator(role) else "narrator",
            method=method,
            evidence=evidence,
            algorithm=algorithm,
            only_if_unbound=only_if_unbound,
            expected_binding=expected_binding,
            rollback=rollback,
        )
    if voice is None:
        raise VoiceManifestError(f"Voice choice is unavailable: {source_id!r}")
    if not voice.references:
        return library.select(
            role,
            variant_key=variant_key,
            route="voice",
            source_id=source_id,
            method=method,
            evidence=evidence,
            algorithm=algorithm,
            only_if_unbound=only_if_unbound,
            expected_binding=expected_binding,
            rollback=rollback,
        )
    if expected_reference_sha256s is None and any(
        reference.suffix.casefold() != ".wav" for reference in voice.references
    ):
        expected_reference_sha256s = tuple(
            file_sha256(reference, error_type=VoiceManifestError)
            for reference in voice.references
        )
    discoveries = voice_source_discoveries(
        voice,
        role,
        source_id,
        variant_key=variant_key,
        method=method,
        evidence=evidence,
        algorithm=algorithm,
    )
    if expected_reference_sha256s is not None:
        discoveries = tuple(
            replace(discovery, expected_sha256=checksum)
            for discovery, checksum in zip(
                discoveries, expected_reference_sha256s, strict=True
            )
        )
    source_evidence = {
        "source_id": source_id,
        "source_character": voice.source_character or voice.character,
        "speaker": voice.speaker,
        "evidence": evidence,
    }
    if source_excerpts:
        source_evidence["source_excerpts"] = list(source_excerpts)
        if source_line_ids:
            source_evidence["source_line_ids"] = list(source_line_ids)
        if source_bank:
            source_evidence["source_bank"] = source_bank
    if reference_transcript is not None:
        source_evidence["reference_transcript"] = reference_transcript.strip()
        if method == "automatic":
            source_evidence["reference_transcript_from_source"] = True
    elif voice.reference_transcript:
        source_evidence["reference_transcript"] = voice.reference_transcript
        source_evidence["reference_transcript_from_source"] = True

    def selection_for(checksums: tuple[str, ...]) -> VoiceSelection:
        if (
            expected_reference_sha256s is not None
            and expected_reference_sha256s != checksums
        ):
            source_evidence["source_reference_sha256s"] = list(
                expected_reference_sha256s
            )
        return VoiceSelection(
            role,
            variant_key=variant_key,
            route="voice",
            source_sha256s=checksums,
            method=method,
            evidence=source_evidence,
            algorithm=algorithm,
            only_if_unbound=only_if_unbound,
            expected_binding=expected_binding,
        )

    return library.select_discovered(discoveries, selection_for, rollback=rollback)


def registry_with_voice_library(
    registry: CharacterVoiceRegistry,
    library: VoiceLibrary,
    *,
    role: str | None = None,
    backend: str | None = None,
    model_name: str | None = None,
) -> CharacterVoiceRegistry:
    """Project authoritative bindings into the in-memory routing registry."""
    if not isinstance(library, VoiceLibraryReadSnapshot):
        library = library.read_snapshot()
    bindings = library.bindings()
    aliases = library.person_aliases()
    archives = library.archived_bindings(role)
    if role is not None:
        canonical = normalize_character_name(
            aliases.get(normalize_character_name(role), role)
        )
        roles = {canonical}
        if canonical == "narrator":
            roles.update(
                normalize_character_name(binding.role)
                for binding in bindings
                if binding.route == "narrator"
            )
        elif any(
            normalize_character_name(binding.role) == canonical
            and binding.route == "narrator"
            for binding in bindings
        ):
            roles.add("narrator")
        bindings = tuple(
            binding
            for binding in bindings
            if normalize_character_name(binding.role) in roles
        )
        aliases = {
            alias: target
            for alias, target in aliases.items()
            if normalize_character_name(target) in roles
        }
    voices = {
        normalize_character_name(voice.character): voice
        for voice in registry.unique_voices()
    }
    _project_library_voices(library, archives, voices)
    sources = _project_library_voices(library, bindings, voices, backend=backend)
    if backend is not None:
        available = built_in_speakers(backend, model_name)
        # Custom Coqui models validate their named speakers against the loaded runtime.
        if backend != "coqui-xtts" or available:
            sources = {
                key: source
                for key, source in sources.items()
                if not source.startswith("preset:")
                or source.removeprefix("preset:") in available
            }
    projected = CharacterVoiceRegistry(tuple(voices.values()))
    narrator_source = sources.get(("narrator", None))
    for binding in bindings:
        if binding.variant_key is None:
            _project_binding(
                projected,
                binding,
                sources.get((normalize_character_name(binding.role), None)),
                narrator_source,
                binding.role,
            )
    for alias, canonical in aliases.items():
        alias_binding = library.binding(alias)
        if alias_binding is not None:
            _project_binding(
                projected,
                alias_binding,
                sources.get(
                    (
                        normalize_character_name(alias_binding.role),
                        alias_binding.variant_key,
                    )
                ),
                narrator_source,
                alias,
            )
        else:
            canonical_voice = projected.resolve(canonical)
            if canonical_voice is not None:
                projected.set_assignment(
                    alias,
                    f"character:{normalize_character_name(canonical_voice.character)}",
                )
    return projected


def recorded_library_voice(
    library: VoiceLibrary, binding: VoiceBinding, source_id: str
) -> CharacterVoice:
    """Project one owned recording, including an archived or alternative take."""
    name = source_id.removeprefix("character:").title()
    evidence = binding.provenance.get("evidence")
    metadata = evidence if isinstance(evidence, dict) else {}
    return CharacterVoice(
        name,
        str(metadata.get("speaker") or name),
        references=library.reference_paths(binding),
        reference_root=library.root,
        source_character=str(metadata.get("source_character") or binding.role),
        reference_transcript=_binding_reference_transcript(binding),
    )


def _project_library_voices(
    library: VoiceLibrary,
    bindings: tuple[VoiceBinding, ...],
    voices: dict[str, CharacterVoice],
    *,
    backend: str | None = None,
) -> dict[tuple[str, str | None], str]:
    from vntts.reference_transcripts import TRANSCRIPT_BACKENDS, ReferenceTranscriber

    sources: dict[tuple[str, str | None], str] = {}
    transcriber: ReferenceTranscriber | None = None
    for binding in bindings:
        key = (normalize_character_name(binding.role), binding.variant_key)
        if binding.route != "voice":
            continue
        if binding.source_id is not None:
            sources[key] = binding.source_id
            continue
        source_id = voice_binding_source_id(binding)
        if source_id is None:
            continue
        voice = recorded_library_voice(library, binding, source_id)
        evidence = binding.provenance.get("evidence")
        if (
            backend in TRANSCRIPT_BACKENDS
            and isinstance(evidence, dict)
            and "reference_transcript" not in evidence
            and evidence.get("source_excerpts")
        ):
            if transcriber is None:
                transcriber = ReferenceTranscriber()
            voice = replace(voice, pending_subtitles=(binding, transcriber))
        normalized_name = normalize_character_name(voice.character)
        # A current choice replaces a matching archive entry at the end.
        voices.pop(normalized_name, None)
        voices[normalized_name] = voice
        sources[key] = source_id
    return sources


def _project_binding(
    projected: CharacterVoiceRegistry,
    binding: VoiceBinding,
    source_id: str | None,
    narrator_source: str | None,
    role: str,
) -> None:
    if binding.route == "narrator":
        source_id = narrator_source
    key = normalize_character_name(role)
    if binding.route == "live-fallback" or source_id is None:
        projected.assignments[key] = None
        projected.assignment_names[key] = role
        return
    projected.set_assignment(role, source_id)


def load_voice_manifest(
    path: str | os.PathLike[str], *, allow_legacy: bool = True
) -> tuple[dict[str, object], tuple[VoiceManifestEntry, ...]]:
    """Load a regular manifest while retaining its reference-root validation."""
    requested = Path(path).expanduser()
    if requested.is_symlink():
        raise VoiceManifestError("Voice manifest cannot be a symlink")
    manifest_path = requested.resolve()
    manifest, entries = _read_voice_entries(manifest_path, allow_legacy=allow_legacy)
    for index, entry in enumerate(entries):
        for reference in entry.references:
            _contained_manifest_reference(
                manifest_path,
                reference,
                entry_index=index,
                reference_root=manifest_path.parent,
            )
    return manifest, entries


def _read_voice_entries(
    manifest_path: Path, *, allow_legacy: bool
) -> tuple[dict[str, object], tuple[VoiceManifestEntry, ...]]:
    """Decode and validate the schema. Callers must check reference containment."""
    try:
        manifest: object = json.loads(
            read_regular_text(manifest_path, encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise VoiceManifestError(
            f"Unable to read voice manifest {manifest_path}: {error}"
        ) from error
    if not is_json_object(manifest):
        raise VoiceManifestError("Voice manifest must be a JSON object")
    entries: tuple[VoiceManifestEntry, ...] = validate_voice_manifest(
        manifest, allow_legacy=allow_legacy
    )
    return manifest, entries


def voice_manifest_entries_at_path(
    document: object,
    manifest_path: str | os.PathLike[str],
    *,
    allow_legacy: bool = True,
) -> tuple[VoiceManifestEntry, ...]:
    """Validate captured manifest data and its original reference containment."""
    entries: tuple[VoiceManifestEntry, ...] = validate_voice_manifest(
        document, allow_legacy=allow_legacy
    )
    validate_voice_reference_paths(entries, manifest_path)
    return entries


def validate_voice_reference_paths(
    entries: Sequence[VoiceManifestEntry], manifest_path: str | os.PathLike[str]
) -> None:
    """Check reference containment against the current filesystem."""
    reference_root = Path(manifest_path).parent.resolve()
    for entry in entries:
        for reference in entry.references:
            _contained_manifest_reference(
                manifest_path, reference, reference_root=reference_root
            )


def _contained_manifest_reference(
    manifest_path: str | os.PathLike[str],
    reference: object,
    *,
    entry_index: int | None = None,
    reference_root: Path | None = None,
) -> Path:
    label = (
        f"Voice entry {entry_index} reference"
        if entry_index is not None
        else "Voice reference"
    )
    if (
        not isinstance(reference, str)
        or not reference.strip()
        or "\\" in reference
        or "\x00" in reference
    ):
        raise VoiceManifestError(f"{label} must be a safe POSIX-relative path")
    relative = PurePosixPath(reference.strip())
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise VoiceManifestError(f"{label} must be a safe POSIX-relative path")
    root = (
        reference_root
        if reference_root is not None
        else Path(manifest_path).parent.resolve()
    )
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink():
            raise VoiceManifestError(f"{label} must not use symlinks")
    # POSIX needs no further resolution below an already resolved root.
    if os.name == "posix":
        return current
    try:
        resolved = current.resolve()
        resolved.relative_to(root)
    except ValueError as error:
        raise VoiceManifestError(
            f"{label} must stay within the manifest directory"
        ) from error
    return resolved


def _validate_voice_reference_ownership(voice: CharacterVoice) -> Path | None:
    """Check all owned recordings and return the canonical first path, if any."""
    root = voice.reference_root
    if root is None:
        return None
    root = Path(root).resolve()
    first = None
    for reference in voice.references:
        lexical = Path(reference)
        try:
            relative = lexical.relative_to(root)
        except ValueError as error:
            raise VoiceManifestError(
                "Voice reference must stay within the manifest directory"
            ) from error
        current = root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise VoiceManifestError("Voice reference must not use symlinks")
        try:
            resolved = lexical.resolve()
            resolved.relative_to(root)
        except ValueError as error:
            raise VoiceManifestError(
                "Voice reference must stay within the manifest directory"
            ) from error
        if first is None:
            first = resolved
    return first


def find_default_voice_manifest(
    project_root: str | os.PathLike[str] | None = None,
) -> Path | None:
    project_root = (
        Path(__file__).resolve().parents[1]
        if project_root is None
        else Path(project_root).expanduser().resolve()
    )
    manifest_path = project_root / "data" / "voice-packs" / "default" / "manifest.json"
    if not manifest_path.is_file():
        return None

    try:
        registry = CharacterVoiceRegistry.from_file(manifest_path)
    except VoiceManifestError:
        return None

    voices = registry.unique_voices()
    if not voices or any(
        not reference.is_file() for voice in voices for reference in voice.references
    ):
        return None
    return manifest_path.resolve()


class VoiceEngine(Protocol):
    def speak(self, text: str, **kwargs: object) -> object: ...

    def synthesize(self, text: str, **kwargs: object) -> object: ...

    def prepare_synthesis(self, text: str, **kwargs: object) -> object: ...

    def play(self, audio: object, **kwargs: object) -> object: ...

    def play_prepared(self, prepared: object, **kwargs: object) -> object: ...

    def has_speaker(self, speaker: str) -> bool: ...


class CharacterVoiceRouter:
    def __init__(
        self,
        tts: VoiceEngine,
        registry: CharacterVoiceRegistry | None = None,
        *,
        narrator_speaker: str | None = None,
        narrator_voice: CharacterVoice | None = None,
        force_reference_audio: bool = False,
    ) -> None:
        self.tts = tts
        self.registry = registry or CharacterVoiceRegistry()
        self.narrator_speaker = narrator_speaker
        self.narrator_voice = narrator_voice
        self.force_reference_audio = bool(force_reference_audio)

    def speak(
        self, character: str | None, text: str, *, playback_guard: object | None = None
    ) -> object:
        with self._speech_arguments(character) as arguments:
            if playback_guard is not None:
                arguments["playback_guard"] = playback_guard
            return self.tts.speak(text, **arguments)

    def synthesize(
        self,
        character: str | None,
        text: str,
        *,
        synthesis_options: object | None = None,
        cache_policy: str = "use",
        cancellation: object | None = None,
    ) -> object:
        with self._speech_arguments(character) as arguments:
            return self.tts.synthesize(
                text,
                synthesis_options=synthesis_options,
                cache_policy=cache_policy,
                cancellation=cancellation,
                **arguments,
            )

    def prepare_playback(
        self,
        character: str | None,
        text: str,
        *,
        synthesis_options: object | None = None,
        cache_policy: str = "use",
        cancellation: object | None = None,
    ) -> object:
        with self._speech_arguments(character) as arguments:
            return self.tts.prepare_synthesis(
                text,
                synthesis_options=synthesis_options,
                cache_policy=cache_policy,
                cancellation=cancellation,
                **arguments,
            )

    def play(self, audio: object, *, playback_guard: object | None = None) -> object:
        return self.tts.play(audio, playback_guard=playback_guard)

    def play_prepared(
        self, prepared: object, *, playback_guard: object | None = None
    ) -> object:
        return self.tts.play_prepared(prepared, playback_guard=playback_guard)

    def warm_up(
        self,
        *,
        progress: Callable[[int, int, str], object] | None = None,
        text: str = "Voice ready.",
    ) -> int:
        progress = progress or (lambda _current, _total, _character: None)
        voices = sorted(
            (
                voice
                for voice in self.registry.unique_voices()
                if not is_narrator(voice.character)
            ),
            key=lambda voice: voice.character.casefold(),
        )
        characters = ["Narrator", *(voice.character for voice in voices)]
        for current, character in enumerate(characters, start=1):
            progress(current, len(characters), character)
            with self._speech_arguments(character) as arguments:
                self.tts.synthesize(text, **arguments)
        return len(characters)

    @contextmanager
    def _speech_arguments(self, character: str | None) -> Iterator[dict[str, object]]:
        voice = self.registry.resolve(character)
        if is_narrator(character) or voice is None:
            voice = self.narrator_voice
        if voice is None:
            yield {"speaker": self.narrator_speaker}
            return

        needs_reference = (
            self.force_reference_audio and bool(voice.references)
        ) or not self.tts.has_speaker(voice.speaker)
        if not needs_reference:
            yield {"speaker": voice.speaker, "speaker_wav": None}
            return
        if not voice.references:
            raise VoiceManifestError(
                f"Voice {voice.character!r} is not cached and has no references"
            )
        with _immutable_voice_reference_snapshots(voice) as references:
            speaker_wav = [str(reference) for reference in references]
            yield {
                "speaker": None if self.force_reference_audio else voice.speaker,
                "speaker_wav": speaker_wav[0] if len(speaker_wav) == 1 else speaker_wav,
            }


@contextmanager
def _immutable_voice_reference_snapshots(
    voice: CharacterVoice,
) -> Iterator[tuple[Path, ...]]:
    """Give a backend private bytes instead of a mutable manifest pathname."""
    if voice.reference_root is None:
        missing = [
            reference for reference in voice.references if not reference.is_file()
        ]
        if missing:
            raise VoiceManifestError(f"Voice reference does not exist: {missing[0]}")
        yield voice.references
        return

    with temporary_directory(prefix="vntts-voice-reference-") as directory:
        snapshots: list[Path] = []
        for index, reference in enumerate(voice.references):
            payload = _read_owned_voice_reference(voice.reference_root, reference)
            suffix = reference.suffix if reference.suffix else ".wav"
            destination = Path(directory) / f"reference-{index + 1}{suffix}"
            destination.write_bytes(payload)
            del payload
            snapshots.append(destination)
        yield tuple(snapshots)


def _read_owned_voice_reference(
    root: str | os.PathLike[str], reference: str | os.PathLike[str]
) -> bytes:
    root = Path(root).resolve()
    reference = Path(reference)
    try:
        reference.relative_to(root)
    except ValueError as error:
        raise VoiceManifestError(
            "Voice reference must stay within the manifest directory"
        ) from error
    # Windows text descriptors treat Ctrl-Z as EOF and translate CRLF in PCM.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        descriptor = open_regular_candidate(reference, flags)
    except FileNotFoundError as error:
        raise VoiceManifestError(
            f"Voice reference does not exist: {reference}"
        ) from error
    except OSError as error:
        raise VoiceManifestError(
            f"Voice reference could not be opened without following links: {reference}"
        ) from error
    with cleanup_on_exit(
        lambda: os.close(descriptor), description="Voice reference descriptor cleanup"
    ):
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode):
            raise VoiceManifestError("Voice reference must be a regular file")
        _validate_voice_reference_ownership(
            CharacterVoice(
                character="snapshot",
                speaker="snapshot",
                references=(reference,),
                reference_root=root,
            )
        )
        try:
            current = os.stat(reference, follow_symlinks=False)
        except OSError as error:
            raise VoiceManifestError(
                f"Voice reference changed while it was opened: {reference}"
            ) from error
        if (opened.st_dev, opened.st_ino) != (current.st_dev, current.st_ino):
            raise VoiceManifestError("Voice reference changed while it was opened")
        chunks: list[bytes] = []
        while True:
            try:
                chunk = os.read(descriptor, 1024 * 1024)
            except OSError as error:
                raise VoiceManifestError(
                    f"Voice reference became unreadable: {reference}"
                ) from error
            if not chunk:
                break
            chunks.append(chunk)
        finished = os.fstat(descriptor)
        if (
            opened.st_dev,
            opened.st_ino,
            opened.st_size,
            opened.st_mtime_ns,
        ) != (
            finished.st_dev,
            finished.st_ino,
            finished.st_size,
            finished.st_mtime_ns,
        ):
            raise VoiceManifestError("Voice reference changed while it was read")
        payload = b"".join(chunks)
        if len(payload) != opened.st_size:
            raise VoiceManifestError("Voice reference read returned incomplete bytes")
        return payload


def read_voice_reference_bytes(
    voice: CharacterVoice, reference: str | os.PathLike[str]
) -> bytes:
    """Read one declared reference without following or racing path links."""

    def canonical_parent_path(value: str | os.PathLike[str]) -> Path:
        value = Path(value).expanduser().absolute()
        return value.parent.resolve() / value.name

    reference = canonical_parent_path(reference)
    declared = tuple(canonical_parent_path(value) for value in voice.references)
    if reference not in declared:
        raise VoiceManifestError("Voice reference is not declared by this voice")
    root = voice.reference_root
    if root is None:
        root = reference.parent
    return _read_owned_voice_reference(root, reference)


def synthesis_character(character: str | None) -> str:
    """Return the voice identity used for live and authoring synthesis."""
    original = str(character or "Narrator").strip() or "Narrator"
    if len(original) > 2 and original[0] == original[-1] == '"':
        original = original[1:-1].strip()
    return "Narrator" if is_unattributed_speaker(original) else original


def is_unattributed_speaker(character: str | None) -> bool:
    return str(character or "").strip() == "???"


def synthesis_character_for_line(
    speaker: str | None, voice_character: str | None = None
) -> str:
    """Resolve a line voice while giving the exact `???` speaker priority."""
    if is_unattributed_speaker(speaker):
        return "Narrator"
    return synthesis_character(voice_character or speaker)


def is_narrator(character: str | None) -> bool:
    return str(normalize_character_name(synthesis_character(character))) == "narrator"


@dataclass(frozen=True)
class ResolvedVoiceReference:
    voice_key: str
    source: Path
    selected_voice: CharacterVoice | None

    def transcript(self, registry: CharacterVoiceRegistry) -> str | None:
        if self.selected_voice is not None:
            return (self.selected_voice.conditioning_transcript or "").strip() or None
        # An override may have no matching selected voice. Only
        # unambiguous metadata for the effective recording can be used.
        return reference_transcript_for_source(registry, self.source)


def resolve_narrator_reference(
    override: str | os.PathLike[str] | None,
    voice: CharacterVoice | None,
    primary: Path | None,
) -> Path | None:
    if override is None:
        return None
    path = Path(override).expanduser()
    if voice is not None and voice.references and path == voice.references[0]:
        return primary
    return path.resolve()


def resolve_required_voice_reference(
    registry: CharacterVoiceRegistry,
    character: str | None,
    narrator_reference: str | os.PathLike[str] | None,
    *,
    backend_name: str,
    missing_message: str,
    error_type: type[Exception] = ValueError,
    use_registry_narrator: bool = False,
) -> ResolvedVoiceReference:
    """Resolve the recording and retain its matching role for transcript users."""
    narrator = is_narrator(character)
    voice, primary = registry.resolve_with_reference(character)
    if voice is not None and not narrator:
        voice_key = voice.speaker
        source = primary
    else:
        voice_key = "narrator"
        if not narrator:
            # Unknown roles inherit the narrator's exact binding, including
            # an explicit choice to use audio only on a shared recording.
            voice, primary = registry.resolve_with_reference("Narrator")
        source = resolve_narrator_reference(narrator_reference, voice, primary)
        if source is None and use_registry_narrator:
            source = primary
    if source is None:
        raise error_type(missing_message)
    if not source.is_file():
        raise error_type(f"{backend_name} voice reference does not exist: {source}")
    return ResolvedVoiceReference(
        voice_key, source, voice if source == primary else None
    )


def reference_transcript_for_source(
    registry: CharacterVoiceRegistry,
    source: Path,
    *,
    voice_key: str | None = None,
) -> str | None:
    candidates = [
        voice
        for voice in (*registry.unique_voices(), *registry.assignments.values())
        if voice is not None
        and voice.references
        and (
            voice.references[0] == source
            or voice.references[0].expanduser().resolve() == source
        )
    ]
    preferred = [voice for voice in candidates if voice.speaker == voice_key]
    transcripts = {
        transcript.strip()
        for voice in preferred or candidates
        if (transcript := voice.conditioning_transcript) and transcript.strip()
    }
    # Ambiguous metadata cannot safely condition an exact reference transcript.
    return next(iter(transcripts)) if len(transcripts) == 1 else None
