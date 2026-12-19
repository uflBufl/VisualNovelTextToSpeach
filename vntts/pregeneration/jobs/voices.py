"""Checksum-bound voice routing for player-owned offline preparation jobs."""

from __future__ import annotations

import hashlib
import io
import wave
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from dataclasses import field as dataclass_field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path, PurePosixPath
from time import perf_counter, process_time
from typing import (
    TYPE_CHECKING,
    NamedTuple,
    NotRequired,
    Protocol,
    TypeAlias,
    TypedDict,
)
from uuid import uuid4

from vntts_artifacts.story_index import (
    StoryIndexError,
    StoryIndexRecord,
)
from vntts_artifacts.voice_generation_queue import (
    expected_voice_generation_queue_id,
    text_sha256,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestError,
    normalize_character_name,
    write_voice_manifest,
)

from vntts.application_directories import resolve_data_reference
from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.authoring.audio_events import voice_sample_text
from vntts.authoring.authority import AuthoringAuthorityError, capture_authority_file
from vntts.authoring.publication import (
    rename_directory_no_replace,
    staged_directory,
)
from vntts.authoring.source_reference_bindings import (
    SOURCE_REFERENCE_BINDINGS_FIELD,
    SourceReferenceBindingError,
    queue_voice_overrides_from_manifest,
)
from vntts.character_portraits import character_portraits
from vntts.cleanup import attempt_cleanup
from vntts.content_revision import (
    SourceSignature,
    reusable_directory_signature,
    reusable_file_signature,
)
from vntts.document_identity import (
    canonical_document_sha256,
    is_lowercase_sha256,
    is_sha256,
    sha256_file,
)
from vntts.json_types import decode_json, has_schema_version
from vntts.numeric_values import optional_finite_number
from vntts.path_safety import open_regular_binary, read_regular_text
from vntts.person_link_suggestions import (
    PersonLinkSuggestion,
    suggest_person_links,
)
from vntts.pregeneration.jobs.catalog import PreparationCatalog, PreparationCatalogError
from vntts.pregeneration.jobs.setup import (
    PregenerationJob,
    PregenerationJobStore,
    _PreparationDialogue,
)
from vntts.reference_quality import cloning_duration_rejection_reason
from vntts.reference_transcripts import (
    TRANSCRIPT_BACKENDS,
    ReferenceTranscriber,
    resolve_candidate_transcript,
)
from vntts.settings import AppSettings
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.profiles import default_tts_profile, get_tts_profile
from vntts.story_voice_references import (
    catalog_reference_exists,
    publish_voice_references,
    stage_managed_voice_reference,
    stage_voice_reference,
)
from vntts.support import performance_operation_id, record_background_operation
from vntts.voice_library import (
    VoiceBinding,
    VoiceBindingRollback,
    VoiceDiscovery,
    VoiceLibrary,
    VoiceLibraryReadSnapshot,
    VoiceSelection,
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    VoiceChoice,
    built_in_speakers,
    compatible_voice_binding,
    default_voice_choice_id,
    find_default_voice_manifest,
    is_narrator,
    read_voice_reference_bytes,
    reference_admission_policy,
    registry_with_voice_library,
    remember_voice_binding,
    synthesis_character_for_line,
    voice_binding_matches_references,
    voice_binding_original_source_id,
    voice_binding_source_id,
    voice_source_discoveries,
)

if TYPE_CHECKING:
    from vntts.games.reverse1999.importer import CoveringVoiceCatalog

JsonObject: TypeAlias = dict[str, object]


class ReferenceRanking(NamedTuple):
    preferred: str | None
    typical: str | None
    excluded: frozenset[str] = frozenset()


ReferenceSelector: TypeAlias = Callable[[str], ReferenceRanking]


class VariantEvidence(NamedTuple):
    portrait: str | None
    source_bank: str | None
    source_voice_id: str | None


PortraitSnapshot: TypeAlias = tuple[str | None, str | None]


class GroupValue(NamedTuple):
    record: StoryIndexRecord
    character: str
    evidence: VariantEvidence
    routing_role: str
    variant_key: str | None
    bound_source: str | None
    portrait_image: str | None
    portrait_image_sha256: str | None


class SynthesisControls(TypedDict):
    backend: str
    model: str | None
    language: str | None
    profile: str
    pocket_voice_cloning: bool | None
    xtts_terms_accepted: bool | None
    narrator_speaker: str | None
    narrator_reference: JsonObject | None
    model_identity: NotRequired[str]


class CandidateIdentity(TypedDict):
    source_id: str
    character: str
    speaker: str
    references: list[str]
    reference_transcript: NotRequired[str]


class Cancellation(Protocol):
    def is_set(self) -> bool: ...


class DeferredVoiceReference(Protocol):
    def __call__(
        self,
        plan: VoicePlan,
        group: VoiceGroup,
        source_id: str,
        *,
        for_cloning: bool,
        cancel_event: Cancellation | None = None,
    ) -> tuple[VoicePlan, VoiceGroup]: ...


voice_plan_schema_version = 5
voice_decisions_schema_version = 1
# Bump when automatic character reference ranking or qualification changes.
_REFERENCE_POLICY = "voice-plan-v4"
PLAYER_VOICE_CANDIDATES_FIELD = "vntts.player.voice_candidates"
PLAYER_VOICE_CANDIDATES_SCHEMA = "vntts.player-voice-candidates"
PLAYER_VOICE_CANDIDATES_VERSION = 7
UNLINKED_BANK_MEDIA = "exact_bank_unrouted_media"
STORY_LINE_ROUTE = "story_line_route"
UNLINKED_BANK_LABEL = "Unlinked game-bank audio; spoken text unknown"
_CLEAR_WINNER_SCORE = 80
_CLEAR_WINNER_MARGIN = 20
_MAX_AUDITION_CANDIDATES = 3
_MAX_AUTOMATIC_REFERENCE_SECONDS = 12.0


class PregenerationVoiceError(RuntimeError):
    """Offline preparation cannot establish trustworthy voice routes."""


class PregenerationVoiceCancelled(PregenerationVoiceError):
    """The player cancelled voice planning before publication."""


class _VoiceReferenceFacts:
    """Managed facts belong to one manifest. Measured facts follow file revisions."""

    def __init__(
        self,
        previous: Mapping[tuple[Path, Path], tuple[SourceSignature, str, float | None]]
        | None = None,
        library: VoiceLibraryReadSnapshot | None = None,
    ) -> None:
        self.measured: dict[
            tuple[Path, Path], tuple[SourceSignature, str, float | None]
        ] = {}
        self._previous = previous or {}
        if library is not None:
            self.measured.update(
                ((path, library.root), fact)
                for path, fact in library.validated_references.items()
            )
        self.bindings = (
            {
                voice_binding_source_id(binding): binding
                for binding in library.bindings()
                if binding.source_sha256s
            }
            if library
            else {}
        )
        self.transcriber = ReferenceTranscriber()
        self.variants_by_reference: dict[str, JsonObject] = {}
        self.files_read = self.bytes_read = 0
        self.catalog: dict[Path, tuple[str, float | None]] = {}
        self.choices: list[tuple[VoiceChoice, float | None]] = []
        self.catalog_voices: list[CharacterVoice] = []
        self._managed: dict[Path, tuple[str, float | None]] = {}

    def read(self, voice: CharacterVoice, path: Path) -> bytes:
        payload = read_voice_reference_bytes(voice, path)
        self.files_read += 1
        self.bytes_read += len(payload)
        return payload

    def with_transcript(
        self,
        candidate: VoiceCandidate,
        registry: CharacterVoiceRegistry,
        cancellation: Cancellation | None,
    ) -> VoiceCandidate:
        if candidate.reference_transcript is not None or not candidate.source_excerpts:
            return candidate

        def original() -> bytes:
            voice = _candidate_from_source(candidate.source_id, registry)
            if voice is None or not voice.references:
                raise PregenerationVoiceError("Selected reference is unavailable")
            return self.read(voice, voice.references[0])

        result = resolve_candidate_transcript(
            candidate, original, cancellation=cancellation, transcriber=self.transcriber
        )
        _raise_if_cancelled(cancellation)
        return result

    def remember_managed(
        self,
        registry: CharacterVoiceRegistry,
        variants: Iterable[JsonObject],
        speech_backend: str,
    ) -> None:
        for variant in variants:
            name = variant.get("voice_character")
            checksum = variant.get("reference_sha256")
            duration = optional_finite_number(variant.get("duration_seconds"))
            if (
                not isinstance(name, str)
                or not is_lowercase_sha256(checksum)
                or duration is None
            ):
                continue
            voice = registry.voices.get(normalize_character_name(name))
            if voice is None or len(voice.references) != 1:
                continue
            path = voice.references[0]
            if path.suffix.casefold() != ".wav":
                continue
            # Nano gates on exact duration, while the extractor rounds to milliseconds.
            if speech_backend == "chatterbox-nano" and duration == 5.0:
                duration = _reference_duration_seconds(path)
            self._managed[path] = checksum, duration

    def managed(self, path: Path) -> tuple[str, float | None] | None:
        return self._managed.get(path)

    def check_catalog(self, path: Path, checksum: str) -> None:
        published = self.catalog.get(path)
        if published is not None and published[0] != checksum:
            raise PregenerationVoiceError(
                "Voice reference changed while the catalog was prepared"
            )

    def reference(self, voice: CharacterVoice, path: Path) -> tuple[str, float | None]:
        if (managed := self.managed(path)) is not None:
            return managed
        if voice.reference_root is None:
            checksum = sha256_file(path)
            self.check_catalog(path, checksum)
            return checksum, _reference_duration_seconds(path)
        root = voice.reference_root.resolve()
        canonical = path.parent.resolve() / path.name
        if not path.is_relative_to(root) or not canonical.is_relative_to(root):
            raise VoiceManifestError(
                "Voice reference must stay within the manifest directory"
            )
        if canonical != path:
            raise VoiceManifestError("Voice reference must not use symlinks")
        key = canonical, root
        before = reusable_file_signature(canonical)
        cached = self.measured.get(key) or self._previous.get(key)
        if before is not None and cached is not None and cached[0] == before:
            self.check_catalog(path, cached[1])
            self.measured[key] = cached
            return cached[1], cached[2]
        _, checksum, duration = self.measure(voice, path, before)
        return checksum, duration

    def measure(
        self, voice: CharacterVoice, path: Path, before: SourceSignature | None
    ) -> tuple[bytes, str, float | None]:
        payload = self.read(voice, path)
        checksum = hashlib.sha256(payload).hexdigest()
        self.check_catalog(path, checksum)
        try:
            with wave.open(io.BytesIO(payload), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
        except EOFError, OSError, ValueError, wave.Error, ZeroDivisionError:
            duration = None
        if before is not None and voice.reference_root is not None:
            if before != reusable_file_signature(path):
                raise PregenerationVoiceError(
                    "Voice reference changed while the catalog was prepared"
                )
            self.measured[path, voice.reference_root] = before, checksum, duration
        return payload, checksum, duration


def _voice_catalog_call[**P, T](
    operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    try:
        return operation(*args, **kwargs)
    except PreparationCatalogError as error:
        raise PregenerationVoiceError(str(error)) from error


def _rollback_voice_bindings(
    library: VoiceLibrary,
    rollback: VoiceBindingRollback,
    *,
    primary_error: Exception,
) -> None:
    """Restore unchanged bindings while preserving the failed owner operation."""

    def restore() -> None:
        if not library.rollback_bindings(rollback):
            primary_error.add_note(
                "Voice bindings changed concurrently; rollback was skipped"
            )

    attempt_cleanup(
        restore,
        description="Unable to restore the previous voice bindings",
        primary_error=primary_error,
    )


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


def pregeneration_narrator_source_id(
    settings: AppSettings, *, voice_library: VoiceLibrary | None = None
) -> str:
    """Return the narrator source that self-service generation will use."""
    source_id = _effective_assignment_source(
        settings, "Narrator", library=voice_library
    )
    if source_id is not None:
        return source_id
    speakers = built_in_speakers(settings.speech_backend, settings.effective_tts_model)
    candidates: tuple[str | None, ...] = (
        settings.narrator_speaker,
        settings.tts_speaker,
    )
    if settings.speech_backend == "pocket-tts":
        candidates += ("alba",)
    speaker = next((value for value in candidates if value in speakers), None)
    return f"preset:{speaker}" if speaker else str(default_voice_choice_id)


@dataclass(frozen=True)
class VoiceCandidate:
    """One immutable synthesis source that may be auditioned for a group."""

    source_id: str
    source_character: str
    source_speaker: str
    reference_sha256s: tuple[str, ...]
    match_score: int = 0
    recommendation: str = "Available character voice"
    portrait: str | None = None
    source_bank: str | None = None
    source_voice_ids: tuple[str, ...] = ()
    source_line_ids: tuple[str, ...] = ()
    reference_duration_seconds: float | None = None
    source_excerpts: tuple[str, ...] = ()
    source_titles: tuple[str, ...] = ()
    candidate_origin: str | None = None
    reference_transcript: str | None = None
    # Nano conditions on the first clip. Keep its exact duration alongside the display total.
    first_reference_duration_seconds: float | None = None

    def with_binding(self, binding: VoiceBinding) -> VoiceCandidate:
        evidence = binding.provenance.get("evidence")
        if not isinstance(evidence, dict) or not voice_binding_matches_references(
            binding, self.reference_sha256s
        ):
            return self
        # An empty string records an explicit choice to use only the audio.
        return replace(
            self,
            reference_transcript=evidence.get(
                "reference_transcript", self.reference_transcript
            ),
            source_excerpts=self.source_excerpts
            or _text_values(evidence.get("source_excerpts")),
            source_line_ids=self.source_line_ids
            or _text_values(evidence.get("source_line_ids")),
            source_bank=self.source_bank
            or _optional_variant(evidence.get("source_bank")),
        )

    def supports_cloning_with(self, speech_backend: str) -> bool:
        return not cloning_duration_rejection_reason(
            speech_backend, self.first_reference_duration_seconds
        )

    def to_document(self) -> JsonObject:
        value = asdict(self)
        # The duration is derived anew from the reference WAV when planning.
        del value["first_reference_duration_seconds"]
        if value["reference_transcript"] is None:
            del value["reference_transcript"]
        for field in (
            "reference_sha256s",
            "source_voice_ids",
            "source_line_ids",
            "source_excerpts",
            "source_titles",
        ):
            value[field] = list(value[field])
        return value


def automatic_reference_candidates(
    candidates: tuple[VoiceCandidate, ...], route: str, resolution: str
) -> tuple[VoiceCandidate, ...]:
    """The same shortlist supplies original speech and the qualification previews."""
    if (
        candidates
        and not resolution.startswith("saved-")
        and (
            route == "voice"
            or (route == "needs-audition" and candidates[0].match_score >= 90)
        )
    ):
        return candidates[:_MAX_AUDITION_CANDIDATES]
    return ()


@dataclass(frozen=True)
class VoiceGroup:
    group_id: str
    character: str
    speakers: tuple[str, ...]
    portrait: str | None
    source_bank: str | None
    source_voice_id: str | None
    line_ids: tuple[str, ...]
    sample_text: str
    alternate_sample_text: str | None
    route: str
    source_id: str
    source_character: str | None
    source_speaker: str | None
    reference_sha256s: tuple[str, ...]
    decision_context_sha256: str
    control_sha256: str
    resolution: str
    candidates: tuple[VoiceCandidate, ...] = ()
    narrator_candidate: VoiceCandidate | None = None
    candidate_inventory: tuple[VoiceCandidate, ...] = ()
    anchor_source_id: str | None = None
    portrait_image: str | None = None
    portrait_image_sha256: str | None = None
    routing_role: str | None = None
    variant_key: str | None = None

    @cached_property
    def candidates_by_source(self) -> Mapping[str, VoiceCandidate]:
        return {
            candidate.source_id: candidate
            for candidate in (*self.candidates, *self.candidate_inventory)
        }

    def to_document(self) -> JsonObject:
        value = asdict(self)
        for field in ("speakers", "line_ids", "reference_sha256s"):
            value[field] = list(value[field])
        value["candidates"] = [candidate.to_document() for candidate in self.candidates]
        value["narrator_candidate"] = (
            None
            if self.narrator_candidate is None
            else self.narrator_candidate.to_document()
        )
        value["candidate_inventory"] = [
            candidate.to_document() for candidate in self.candidate_inventory
        ]
        return value


@dataclass(frozen=True)
class VoiceCatalog:
    """One manifest revision shared by Stories, the voice editor and its previews."""

    manifest: Path
    sha256: str
    signature: SourceSignature | None
    registry: CharacterVoiceRegistry
    # Only published story catalogs use content-addressed WAV names.
    published_rows: tuple[tuple[VoiceChoice, float | None], ...] | None = None
    player_candidates: object = None

    def matches(self, path: Path) -> bool:
        if self.manifest != path:
            return False
        try:
            if (
                self.signature is not None
                and reusable_file_signature(path) == self.signature
            ):
                return True
            # A link to an identical copy must not replace the admitted file.
            return (
                capture_authority_file(path, "character voice manifest").sha256
                == self.sha256
            )
        except (AuthoringAuthorityError, OSError) as error:
            raise PregenerationVoiceError(
                f"Unable to read voice manifest: {error}"
            ) from error

    def check_current(self) -> None:
        if not self.matches(self.manifest):
            raise PregenerationVoiceError("Character voice inventory changed")

    def published_hashes(self, voice: CharacterVoice) -> tuple[str, ...] | None:
        if self.published_rows is None:
            return None
        return tuple(path.stem for path in voice.references)

    def narrator_choices(self, backend: str) -> tuple[VoiceChoice, ...]:
        if self.published_rows is not None:
            return tuple(
                choice
                for choice, duration in self.published_rows
                if not cloning_duration_rejection_reason(backend, duration)
            )
        return tuple(
            choice
            for choice in self.registry.choices()
            if not self.narrator_duration_rejection_reason(choice.id, backend)
        )

    def narrator_duration_rejection_reason(
        self, source_id: str, backend: str
    ) -> str | None:
        if backend != "chatterbox-nano":
            return None
        voice = self.registry.resolve_source(source_id)
        if voice is None or not voice.references:
            return None
        return cloning_duration_rejection_reason(
            backend, _reference_duration_seconds(voice.references[0])
        )

    @cached_property
    def donors(self) -> Mapping[str, tuple[CharacterVoice, ...]]:
        voices: dict[str, list[CharacterVoice]] = {}
        for voice in self.registry.unique_voices():
            if voice.references:
                voices.setdefault(voice.donor_id, []).append(voice)
        return {key: tuple(group) for key, group in voices.items()}

    @cached_property
    def variant_metadata(self) -> Mapping[tuple[object, object], JsonObject]:
        player = self.player_candidates
        variants = player.get("variants") if isinstance(player, dict) else None
        if not isinstance(variants, list):
            return {}
        return {
            (row["voice_character"], row["reference_sha256"]): row
            for _, row in _checked_player_variants(variants)
        }


@dataclass(frozen=True)
class VoicePlan:
    job_id: str
    created_at: str
    story_index_sha256: str
    voice_manifest: str | None
    voice_manifest_sha256: str | None
    synthesis_backend: str
    synthesis_model: str | None
    synthesis_language: str | None
    synthesis_profile: str
    pocket_voice_cloning: bool
    synthesis_controls_sha256: str
    groups: tuple[VoiceGroup, ...]
    person_link_suggestions: tuple[PersonLinkSuggestion, ...] = ()
    xtts_terms_accepted: bool = False
    deferred_reference: DeferredVoiceReference | None = dataclass_field(
        default=None, repr=False, compare=False
    )
    catalog: VoiceCatalog | None = dataclass_field(
        default=None, repr=False, compare=False
    )
    speaker_announcement_mode: str = dataclass_field(default="off", compare=False)

    def prepared_catalog(self) -> VoiceCatalog | None:
        catalog = self.catalog
        if (
            catalog is None
            or str(catalog.manifest) != self.voice_manifest
            or catalog.sha256 != self.voice_manifest_sha256
        ):
            return None
        catalog.check_current()
        return catalog

    def prepared_registry(self) -> CharacterVoiceRegistry | None:
        catalog = self.prepared_catalog()
        return catalog.registry if catalog else None

    @property
    def recording_model(self) -> str | None:
        if self.synthesis_backend == "fish-s2-pro":
            from vntts.speech.backends.fish.model import fish_model_identity

            return fish_model_identity(self.synthesis_model)
        return self.synthesis_model

    @property
    def generation_line_count(self) -> int:
        return sum(len(group.line_ids) for group in self.groups)

    @property
    def audition_count(self) -> int:
        return sum(group.route == "needs-audition" for group in self.groups)

    @property
    def narrator_fallback_count(self) -> int:
        return sum(
            group.resolution == "automatic-narrator-fallback" for group in self.groups
        )

    def to_document(self) -> JsonObject:
        return {
            "job_id": self.job_id,
            "created_at": self.created_at,
            "story_index_sha256": self.story_index_sha256,
            "voice_manifest": self.voice_manifest,
            "voice_manifest_sha256": self.voice_manifest_sha256,
            "synthesis_backend": self.synthesis_backend,
            "synthesis_model": self.synthesis_model,
            "synthesis_language": self.synthesis_language,
            "synthesis_profile": self.synthesis_profile,
            "pocket_voice_cloning": self.pocket_voice_cloning,
            "xtts_terms_accepted": self.xtts_terms_accepted,
            "synthesis_controls_sha256": self.synthesis_controls_sha256,
            "groups": [group.to_document() for group in self.groups],
            "person_link_suggestions": [
                suggestion.to_document() for suggestion in self.person_link_suggestions
            ],
        }


class VoiceDecisionStore:
    """Reuse explicit player choices only under identical evidence and controls."""

    def __init__(
        self,
        path: str | Path,
        *,
        voice_library: VoiceLibrary | None = None,
        clock: Callable[[], datetime] | None = None,
        catalog: PreparationCatalog | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.catalog = catalog or PreparationCatalog(
            self.path.parent,
            filename=f"{self.path.name}.sqlite3",
        )
        self.voice_library: VoiceLibrary | None = voice_library
        self.clock: Callable[[], datetime] = clock or (
            lambda: datetime.now(timezone.utc)
        )

    def _check_catalog(self) -> None:
        if not self.catalog.path.exists() and (
            self.path.exists() or self.catalog.required_marker.exists()
        ):
            raise PregenerationVoiceError(
                "Voice decision catalog is missing; clear saved preparation data"
            )

    def choice_for(self, group_id: str, decision_context_sha256: str) -> str | None:
        self._check_catalog()
        return _voice_catalog_call(
            self.catalog.decision, _decision_key(group_id, decision_context_sha256)
        )

    def remember(self, group: VoiceGroup, source_id: str) -> None:
        self.remember_many(((group, source_id),))

    def remember_many(self, selections: Iterable[tuple[VoiceGroup, str]]) -> None:
        started, cpu_started = perf_counter(), process_time()
        selections = tuple(selections)
        if not selections:
            raise PregenerationVoiceError("At least one voice choice is required")
        decided_at = self.clock().astimezone(timezone.utc).isoformat()
        validated_selections = _validated_decision_selections(selections)
        library_selections = self._library_selections(validated_selections, decided_at)
        lock_path = self.path.with_name(f"{self.path.name}.lock")
        with exclusive_advisory_lock(lock_path, blocking=True):
            self._check_catalog()
            decisions: dict[str, JsonObject] = {}
            for group, source_id in validated_selections:
                decisions[
                    _decision_key(group.group_id, group.decision_context_sha256)
                ] = {
                    "group_id": group.group_id,
                    "decision_context_sha256": group.decision_context_sha256,
                    "source_id": source_id,
                    "decided_at": decided_at,
                }
            rollback = (
                self.voice_library.binding_rollback()
                if self.voice_library is not None
                else None
            )
            if self.voice_library is not None:
                self.voice_library.select_many(library_selections, rollback=rollback)
            try:
                _voice_catalog_call(self.catalog.save_decisions, decisions)
            except Exception as error:
                if self.voice_library is not None and rollback is not None:
                    _rollback_voice_bindings(
                        self.voice_library, rollback, primary_error=error
                    )
                raise
        _record_plan_phase("save-decision", started, cpu_started)

    def _library_selections(
        self,
        selections: Sequence[tuple[VoiceGroup, str]],
        decided_at: str,
    ) -> list[VoiceSelection]:
        if self.voice_library is None:
            return []
        return [
            _voice_library_selection(group, source_id, decided_at)
            for group, source_id in selections
        ]


def _validated_decision_selections(
    selections: Sequence[tuple[VoiceGroup, str]],
) -> list[tuple[VoiceGroup, str]]:
    observed_groups: set[str] = set()
    validated: list[tuple[VoiceGroup, str]] = []
    for group, source_id in selections:
        if group.group_id in observed_groups:
            raise PregenerationVoiceError("A voice group was selected more than once")
        observed_groups.add(group.group_id)
        source_id = _required_text(source_id, "voice source")
        if source_id not in _allowed_voice_sources(group):
            raise PregenerationVoiceError(
                "The selected voice is not part of this voice plan"
            )
        validated.append((group, source_id))
    return validated


def _allowed_voice_sources(group: VoiceGroup) -> set[str]:
    sources = {
        default_voice_choice_id,
        *(candidate.source_id for candidate in group.candidates),
        *(candidate.source_id for candidate in group.candidate_inventory),
    }
    if group.narrator_candidate is not None:
        sources.add(group.narrator_candidate.source_id)
    if group.source_id:
        sources.add(group.source_id)
    return sources


def _voice_library_selection(
    group: VoiceGroup, source_id: str, decided_at: str
) -> VoiceSelection:
    selected = next(
        (
            candidate
            for candidate in (*group.candidates, *group.candidate_inventory)
            if candidate.source_id == source_id
        ),
        None,
    )
    evidence: JsonObject = {"decision_context_sha256": group.decision_context_sha256}
    if selected is not None:
        evidence.update(
            {
                "source_id": selected.source_id,
                "source_character": selected.source_character,
                "speaker": selected.source_speaker,
            }
        )
        if selected.source_excerpts:
            evidence["source_excerpts"] = list(selected.source_excerpts)
            if selected.source_line_ids:
                evidence["source_line_ids"] = list(selected.source_line_ids)
            if selected.source_bank:
                evidence["source_bank"] = selected.source_bank
        if selected.reference_sha256s and selected.reference_transcript is not None:
            evidence["reference_transcript"] = selected.reference_transcript.strip()
    references = selected.reference_sha256s if selected is not None else ()
    return VoiceSelection(
        role=group.character,
        route="narrator" if source_id == default_voice_choice_id else "voice",
        source_sha256s=references,
        source_id=None
        if source_id == default_voice_choice_id or references
        else source_id,
        method="manual",
        evidence=evidence,
        algorithm="voice-audition-v1",
        timestamp=decided_at,
    )


@dataclass(frozen=True)
class ReferenceTrial:
    """Precomputed research choices, bound to the exact input voice catalog."""

    manifest_sha256: str
    selections: Mapping[str, str]
    typical_selections: Mapping[str, str] = dataclass_field(default_factory=dict)

    def choices_for(self, character: str) -> ReferenceRanking:
        key = normalize_character_name(character)

        def lookup(choices: Mapping[str, str]) -> str | None:
            return next(
                (
                    value
                    for name, value in choices.items()
                    if normalize_character_name(name) == key
                ),
                None,
            )

        return ReferenceRanking(
            lookup(self.selections), lookup(self.typical_selections)
        )


@dataclass(frozen=True)
class _GroupInputs:
    values: Sequence[GroupValue]
    controls: SynthesisControls
    binding: VoiceBinding | None
    assignment_source: str | None
    linked_names: tuple[str, ...]
    archived_sources: tuple[str, ...]
    variants: tuple[JsonObject, ...]
    narrator: VoiceCandidate | None
    defer_automatic_bindings: bool
    # A name may be backed by another role's binding, even for the same WAV.
    voices: dict[str, tuple[CharacterVoice, tuple[tuple[str, float | None], ...]]]


def _group_inputs(
    values: Sequence[GroupValue],
    settings: AppSettings,
    controls: SynthesisControls,
    registry: CharacterVoiceRegistry,
    snapshot: VoiceLibraryReadSnapshot | None,
    aliases: Mapping[str, str],
    variants_by_role: Mapping[str, list[tuple[int, JsonObject]]],
    narrator: VoiceCandidate | None,
    defer_automatic_bindings: bool,
    facts: _VoiceReferenceFacts,
    reusable: bool,
) -> _GroupInputs:
    first = values[0]
    character = first.character
    target = normalize_character_name(character)
    linked_names = (
        character,
        *(
            alias
            for alias, canonical in aliases.items()
            if normalize_character_name(canonical) == target
        ),
    )
    roles = {normalize_character_name(name) for name in linked_names}
    # Preserve manifest order when combining aliases and breaking score ties.
    variants = tuple(
        row
        for _, row in sorted(
            item for role in roles for item in variants_by_role.get(role, ())
        )
    )
    assignment = _effective_assignment_source(
        settings, first.routing_role, library=snapshot, catalog=(registry, facts)
    )
    binding = snapshot.binding(character) if snapshot is not None else None
    if binding is None and snapshot is not None and first.variant_key is not None:
        binding = snapshot.binding(first.routing_role)
    archived = tuple(
        source
        for entry in (snapshot.archived_bindings(character) if snapshot else ())
        if entry.route == "voice"
        and (source := voice_binding_source_id(entry)) is not None
    )
    voices = {}
    if reusable:
        names = {target}
        for source in (
            assignment,
            voice_binding_original_source_id(binding) if binding else None,
            narrator.source_id if narrator else None,
            *archived,
            *(value.bound_source for value in values),
        ):
            if source and source.startswith("character:"):
                names.add(normalize_character_name(source.removeprefix("character:")))
        names.update(
            normalize_character_name(name)
            for variant in variants
            if isinstance(name := variant.get("voice_character"), str)
        )
        for name in names:
            voice = registry.voices.get(name)
            if voice is not None:
                voices[name] = (
                    voice,
                    tuple(facts.catalog[path] for path in voice.references),
                )
    return _GroupInputs(
        values,
        controls,
        binding,
        assignment,
        linked_names,
        archived,
        variants,
        narrator,
        defer_automatic_bindings,
        voices,
    )


@dataclass
class _SourceCatalog:
    """Keep the last import separate from the plan's published voice catalog."""

    catalog: VoiceCatalog
    document: JsonObject
    directories: dict[Path, SourceSignature] | None
    checked_variants: tuple[tuple[int, JsonObject], ...] | None = None

    def paths_unchanged(self) -> bool:
        try:
            if self.directories is None or any(
                reusable_directory_signature(path) != signature
                for path, signature in self.directories.items()
            ):
                return False
            # A directory timestamp can lag the clock or span several entry
            # replacements. Check the leaves even when the parents still match.
            return all(
                not path.is_symlink()
                for voice in self.catalog.registry.unique_voices()
                for path in voice.references
            )
        except OSError:
            # Missing references may simply remove a candidate.
            return False


def _reference_directories(
    registry: CharacterVoiceRegistry,
) -> dict[Path, SourceSignature] | None:
    # Watch each directory once, including intermediate components. WAV contents
    # have separate checks in _VoiceReferenceFacts and at playback and generation.
    directories: dict[Path, SourceSignature] = {}
    for voice in registry.unique_voices():
        for path in voice.references:
            parent = path.parent
            while parent not in directories:
                try:
                    signature = reusable_directory_signature(parent)
                except OSError:
                    return None
                if signature is None:
                    return None
                directories[parent] = signature
                if parent == voice.reference_root:
                    break
                parent = parent.parent
    return directories


class VoicePlanStore:
    def __init__(
        self,
        job_store: PregenerationJobStore,
        *,
        decisions: VoiceDecisionStore | None = None,
        voice_library: VoiceLibrary | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.job_store = job_store
        self.decisions = decisions
        self.voice_library: VoiceLibrary | None = voice_library
        self._source_catalog: _SourceCatalog | None = None
        self._resolved_groups: dict[str, tuple[_GroupInputs, VoiceGroup]] = {}
        self._reference_measurements: dict[
            tuple[Path, Path], tuple[SourceSignature, str, float | None]
        ] = {}
        self.clock: Callable[[], datetime] = clock or (
            lambda: datetime.now(timezone.utc)
        )

    def _source_registry(self, path: Path | None) -> _SourceCatalog | None:
        previous = self._source_catalog
        if path is None:
            self._source_catalog = None
            return None
        try:
            if previous is not None and previous.catalog.matches(path):
                if previous.paths_unchanged():
                    return previous
                # On filesystems without reliable directory revisions, check
                # the paths again but keep the decoded manifest and variants.
                registry = CharacterVoiceRegistry.from_document(previous.document, path)
                if not previous.catalog.matches(path):
                    raise PregenerationVoiceError(
                        "Character voices changed while they were read"
                    )
                current = replace(
                    previous,
                    catalog=replace(previous.catalog, registry=registry),
                    directories=_reference_directories(registry),
                )
                self._source_catalog = current
                return current
            catalog, document = _import_catalog(path)
        except (OSError, VoiceManifestError, ValueError) as error:
            raise PregenerationVoiceError(
                f"Unable to read character voices: {error}"
            ) from error
        current = _SourceCatalog(
            catalog,
            document,
            _reference_directories(catalog.registry),
        )
        self._source_catalog = current
        return current

    def create(
        self,
        job: PregenerationJob,
        settings: AppSettings,
        *,
        manifest_path: str | Path | None = None,
        managed_catalog: bool = False,
        covering_catalog: CoveringVoiceCatalog | None = None,
        cancellation: Cancellation | None = None,
        ignore_decisions: bool = False,
        reference_qualifier: Callable[[VoicePlan], Mapping[str, str]] | None = None,
        reference_trial: ReferenceTrial | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> VoicePlan:
        operation_token = performance_operation_id.set(uuid4().hex)
        started, cpu_started = perf_counter(), process_time()
        outcome = "failed"
        rollback = (
            self.voice_library.binding_rollback()
            if self.voice_library is not None
            else None
        )
        try:
            plan = self._create(
                job,
                settings,
                manifest_path=manifest_path,
                managed_catalog=managed_catalog,
                covering_catalog=covering_catalog,
                cancellation=cancellation,
                ignore_decisions=ignore_decisions,
                rollback=rollback,
                reference_qualifier=reference_qualifier,
                reference_trial=reference_trial,
                progress=progress,
            )
            outcome = "complete"
            return plan
        except Exception as error:
            if isinstance(error, PregenerationVoiceCancelled):
                outcome = "cancelled"
            if self.voice_library is not None and rollback is not None:
                _rollback_voice_bindings(
                    self.voice_library, rollback, primary_error=error
                )
            raise
        finally:
            _record_plan_phase("total", started, cpu_started, outcome=outcome)
            performance_operation_id.reset(operation_token)

    def validate_saved_voice_access(
        self, job: PregenerationJob, settings: AppSettings
    ) -> None:
        """Reject unusable saved choices before expensive candidate extraction."""
        library = self.voice_library
        if library is None or not _public_pocket_mode(settings):
            return
        dialogue, _ = _load_bound_story(self.job_store, job)
        roles = {
            synthesis_character_for_line(record.speaker, record.voice_character)
            for record in dialogue.to_voice
        }
        for role in sorted(roles):
            _effective_assignment_source(
                settings,
                library.canonical_role(role),
                library=library,
            )

    def _create(
        self,
        job: PregenerationJob,
        settings: AppSettings,
        *,
        manifest_path: str | Path | None = None,
        managed_catalog: bool = False,
        covering_catalog: CoveringVoiceCatalog | None = None,
        cancellation: Cancellation | None = None,
        ignore_decisions: bool = False,
        rollback: VoiceBindingRollback | None = None,
        reference_qualifier: Callable[[VoicePlan], Mapping[str, str]] | None = None,
        reference_trial: ReferenceTrial | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> VoicePlan:
        _raise_if_cancelled(cancellation)
        phase_started, cpu_started = perf_counter(), process_time()
        dialogue, reused = _load_bound_story(self.job_store, job)
        to_voice = dialogue.to_voice
        _record_plan_phase(
            "story",
            phase_started,
            cpu_started,
            cache_state="memory" if reused else "miss",
            files_examined=0 if reused else 1,
            bytes_examined=0 if reused else _file_size(job.story_index),
        )
        _raise_if_cancelled(cancellation)
        phase_started, cpu_started = perf_counter(), process_time()
        manifest_path = _selected_manifest(settings, manifest_path)
        catalog: VoiceCatalog | None
        if covering_catalog is not None:
            if (
                not managed_catalog
                or manifest_path != covering_catalog.manifest
                or not covering_catalog.applies_to(job, settings.speech_backend)
            ):
                raise PregenerationVoiceError("Covering voice catalog changed")
            source = None
            catalog = covering_catalog.catalog
        else:
            source = self._source_registry(manifest_path)
            catalog = source.catalog if source else None
        source_registry = catalog.registry if catalog else CharacterVoiceRegistry()
        manifest_sha256 = catalog.sha256 if catalog else None
        manifest_document = source.document if source else {}
        if reference_trial is not None and (
            reference_trial.manifest_sha256 != manifest_sha256
            or not all(
                isinstance(character, str) and character.strip() and is_sha256(checksum)
                for choices in (
                    reference_trial.selections,
                    reference_trial.typical_selections,
                )
                for character, checksum in choices.items()
            )
        ):
            raise PregenerationVoiceError(
                "Reference trial does not match the voice catalog"
            )
        registry, library_snapshot = self._prepared_voice_library(
            source_registry,
            to_voice,
            settings,
            ignore_decisions,
            rollback,
            cancellation,
        )
        reference_facts = _VoiceReferenceFacts(
            self._reference_measurements, library_snapshot
        )
        queue_bindings = _manifest_queue_bindings(manifest_document, registry)
        player_catalog = (
            covering_catalog is not None
            or PLAYER_VOICE_CANDIDATES_FIELD in manifest_document
        )
        managed_catalog = managed_catalog and player_catalog
        candidate_variants = (
            covering_catalog.variants
            if covering_catalog is not None
            else _manifest_candidate_variants(
                manifest_document,
                registry,
                manifest_path,
                job.story_index_sha256,
                speech_backend=settings.speech_backend,
                reference_facts=reference_facts,
                verify_audio=not managed_catalog,
                source=source,
            )
        )
        if managed_catalog:
            reference_facts.remember_managed(
                source_registry, candidate_variants, settings.speech_backend
            )
        reference_selector: ReferenceSelector | None = None
        if reference_trial is not None and settings.speech_backend == "moss-tts":
            reference_selector = reference_trial.choices_for
        elif (
            manifest_path is not None
            and manifest_sha256 is not None
            and player_catalog
            and not _public_pocket_mode(settings)
        ):
            from vntts.reference_selection import make_reference_selector

            reference_selector = make_reference_selector(
                manifest_path,
                speech_backend=settings.speech_backend,
                expected_manifest_sha256=manifest_sha256,
                progress=progress,
                check_cancelled=lambda: _raise_if_cancelled(cancellation),
                catalog=(source_registry, candidate_variants)
                if managed_catalog
                else None,
                reference_facts=reference_facts if managed_catalog else None,
            )
        if self.voice_library is not None:
            manifest_path = _materialize_voice_catalog(
                self.job_store,
                job,
                registry,
                cancellation=cancellation,
                reference_facts=reference_facts,
            )
            signature = reusable_file_signature(manifest_path)
            try:
                snapshot = capture_authority_file(manifest_path, "story voice catalog")
                catalog_digest = _digest(snapshot.json_document("story voice catalog"))
            except AuthoringAuthorityError as error:
                raise PregenerationVoiceError(str(error)) from error
            if manifest_path.stem != f"manifest-{catalog_digest}":
                raise PregenerationVoiceError("Character voice inventory changed")
            manifest_sha256 = snapshot.sha256
            catalog = VoiceCatalog(
                manifest_path,
                manifest_sha256,
                signature,
                CharacterVoiceRegistry(reference_facts.catalog_voices),
                published_rows=tuple(reference_facts.choices),
            )
        _record_plan_phase(
            "voice-inventory",
            phase_started,
            cpu_started,
            files_examined=reference_facts.files_read + (1 if manifest_path else 0),
            bytes_examined=reference_facts.bytes_read + _file_size(manifest_path),
        )
        phase_started, cpu_started = perf_counter(), process_time()
        controls = _synthesis_controls(settings)
        saved_groups = (
            self._saved_independent_groups(controls)
            if self.voice_library is None and not ignore_decisions
            else ()
        )
        controls_sha256 = _digest(controls)
        _record_plan_phase("settings-context", phase_started, cpu_started)
        phase_started, cpu_started = perf_counter(), process_time()
        grouped = self._group_selected_lines(job, to_voice, queue_bindings)
        _record_plan_phase(
            "grouping",
            phase_started,
            cpu_started,
            group_count=len(grouped),
            count=len(dialogue.selected),
        )

        previous_bindings: dict[str, VoiceBinding] = {}
        resolved_groups: dict[str, tuple[_GroupInputs, VoiceGroup]] = {}
        groups, registry, person_aliases = self._resolve_groups(
            grouped,
            settings,
            registry,
            candidate_variants,
            controls,
            ignore_decisions,
            saved_groups,
            library_snapshot,
            rollback,
            cancellation,
            reference_qualifier is not None,
            reference_facts,
            reference_selector,
            previous_bindings,
            resolved_groups,
        )
        _raise_if_cancelled(cancellation)
        phase_started, cpu_started = perf_counter(), process_time()
        plan = VoicePlan(
            job_id=job.job_id,
            created_at=self.clock().astimezone(timezone.utc).isoformat(),
            story_index_sha256=job.story_index_sha256,
            voice_manifest=str(manifest_path) if manifest_path else None,
            voice_manifest_sha256=manifest_sha256,
            catalog=catalog,
            synthesis_backend=settings.speech_backend,
            synthesis_model=controls["model"],
            synthesis_language=settings.effective_tts_language,
            synthesis_profile=controls["profile"],
            pocket_voice_cloning=bool(controls["pocket_voice_cloning"]),
            xtts_terms_accepted=bool(controls["xtts_terms_accepted"]),
            synthesis_controls_sha256=controls_sha256,
            speaker_announcement_mode=settings.effective_speaker_announcement_mode,
            groups=tuple(groups),
            person_link_suggestions=suggest_person_links(
                dialogue.selected, person_aliases
            ),
        )
        _record_plan_phase(
            "assembly", phase_started, cpu_started, group_count=len(groups)
        )
        if reference_qualifier is not None:
            phase_started, cpu_started = perf_counter(), process_time()
            selections = reference_qualifier(plan)
            _record_plan_phase(
                "reference-qualification",
                phase_started,
                cpu_started,
                group_count=len(groups),
                count=len(selections),
            )
            _raise_if_cancelled(cancellation)
            phase_started, cpu_started = perf_counter(), process_time()
            plan = self._apply_automatic_references(
                plan,
                selections,
                registry,
                controls,
                rollback,
                cancellation,
                previous_bindings,
                reference_facts,
            )
            _record_plan_phase(
                "apply-choices", phase_started, cpu_started, count=len(selections)
            )
        _raise_if_cancelled(cancellation)
        result = self._persist_plan(job, plan)
        self._resolved_groups = resolved_groups
        self._reference_measurements = reference_facts.measured
        return result

    def _resolve_groups(
        self,
        grouped: Mapping[str, Sequence[GroupValue]],
        settings: AppSettings,
        registry: CharacterVoiceRegistry,
        candidate_variants: Sequence[JsonObject],
        controls: SynthesisControls,
        ignore_decisions: bool,
        saved_groups: Sequence[JsonObject],
        library_snapshot: VoiceLibraryReadSnapshot | None,
        rollback: VoiceBindingRollback | None,
        cancellation: Cancellation | None,
        defer_automatic_bindings: bool,
        reference_facts: _VoiceReferenceFacts,
        reference_selector: ReferenceSelector | None,
        previous_bindings: dict[str, VoiceBinding],
        resolved_groups: dict[str, tuple[_GroupInputs, VoiceGroup]],
    ) -> tuple[list[VoiceGroup], CharacterVoiceRegistry, dict[str, str]]:
        phase_started, cpu_started = perf_counter(), process_time()
        person_aliases = (
            library_snapshot.person_aliases() if library_snapshot is not None else {}
        )
        reusable = library_snapshot is not None and not ignore_decisions
        previous_groups = self._resolved_groups
        variants_by_role: dict[str, list[tuple[int, JsonObject]]] = {}
        for index, variant in enumerate(candidate_variants):
            if isinstance(variant, dict):
                key = normalize_character_name(variant.get("character", ""))
                variants_by_role.setdefault(key, []).append((index, variant))
        # A saved narrator can name the library copy of a catalog recording.
        if settings.speech_backend in TRANSCRIPT_BACKENDS:
            for variant in candidate_variants:
                digest = variant.get("reference_sha256")
                if isinstance(digest, str):
                    reference_facts.variants_by_reference[digest] = variant
        narrator: VoiceCandidate | None = None
        refresh_narrator = True
        cache_hits = cache_misses = registry_builds = 0
        groups: list[VoiceGroup] = []
        for group_id, values in grouped.items():
            _raise_if_cancelled(cancellation)
            if self.voice_library is not None and library_snapshot is not None:
                fresh = self.voice_library.read_snapshot(library_snapshot)
                if fresh is library_snapshot:
                    cache_hits += 1
                else:
                    cache_misses += 1
                    if not fresh.has_same_routing(library_snapshot):
                        registry = registry_with_voice_library(registry, fresh)
                        registry_builds += 1
                        # A concurrent edit can introduce sources absent from this catalog.
                        reusable = False
                        refresh_narrator = True
                    library_snapshot = fresh
                    person_aliases = fresh.person_aliases()
            if refresh_narrator:
                narrator = _narrator_candidate(
                    settings,
                    registry,
                    assignment_source=_effective_assignment_source(
                        settings,
                        "Narrator",
                        library=library_snapshot,
                        catalog=(registry, reference_facts),
                    ),
                    reference_facts=reference_facts,
                )
                if narrator is not None and not narrator.supports_cloning_with(
                    settings.speech_backend
                ):
                    narrator = None
                refresh_narrator = False
            inputs = _group_inputs(
                values,
                settings,
                controls,
                registry,
                library_snapshot,
                person_aliases,
                variants_by_role,
                narrator,
                defer_automatic_bindings,
                reference_facts,
                reusable,
            )
            previous = previous_groups.get(group_id) if reusable else None
            if previous is not None and previous[0] == inputs:
                group = previous[1]
                # Other actions can remove or move alternatives independently of a binding.
                if self.voice_library is not None and library_snapshot is not None:
                    self.voice_library.discover_many(
                        _group_voice_discoveries(
                            registry,
                            group.character,
                            group.variant_key,
                            group.candidate_inventory,
                            library_snapshot,
                            cancellation,
                            reference_facts,
                        ),
                        rollback=rollback,
                    )
            else:
                group = self._resolve_group(
                    group_id,
                    inputs,
                    settings,
                    registry,
                    ignore_decisions,
                    saved_groups,
                    rollback,
                    library_snapshot,
                    cancellation,
                    reference_facts,
                    reference_selector,
                    previous_bindings,
                )
            groups.append(group)
            # Never bypass a pending automatic decision, qualification or binding write.
            if (
                reusable
                and group_id not in previous_bindings
                and (
                    group.resolution.startswith("saved-")
                    or (
                        group.resolution == "automatic-narrator-fallback"
                        and not group.candidate_inventory
                    )
                )
            ):
                resolved_groups[group_id] = inputs, group
        if self.voice_library is not None:
            person_aliases = self.voice_library.read_snapshot(
                library_snapshot
            ).person_aliases()
        _record_plan_phase(
            "routing",
            phase_started,
            cpu_started,
            group_count=len(groups),
            candidate_count=sum(len(group.candidate_inventory) for group in groups),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            registry_builds=registry_builds,
        )
        return groups, registry, person_aliases

    def _apply_automatic_references(
        self,
        plan: VoicePlan,
        selections: Mapping[str, str],
        registry: CharacterVoiceRegistry,
        controls: SynthesisControls,
        rollback: VoiceBindingRollback | None,
        cancellation: Cancellation | None,
        previous_bindings: Mapping[str, VoiceBinding],
        reference_facts: _VoiceReferenceFacts,
    ) -> VoicePlan:
        groups: list[VoiceGroup] = []
        for group in plan.groups:
            _raise_if_cancelled(cancellation)
            source_id = selections.get(group.group_id)
            previous = previous_bindings.get(group.group_id)
            if source_id is None or group.resolution.startswith("saved-"):
                if previous is not None and self.voice_library is not None:
                    if group.route == "voice":
                        raise PregenerationVoiceError(
                            f"Missing automatic reference selection for {group.character!r}"
                        )
                    self.voice_library.clear(
                        previous.role,
                        variant_key=previous.variant_key,
                        expected_binding=previous,
                        rollback=rollback,
                    )
                groups.append(group)
                continue
            candidate = next(
                (value for value in group.candidates if value.source_id == source_id),
                None,
            )
            selected = _candidate_from_source(source_id, registry)
            identity = _candidate_identity(
                (source_id, selected) if selected else None, reference_facts
            )
            if (
                candidate is None
                or selected is None
                or identity is None
                or (tuple(identity["references"]) != candidate.reference_sha256s)
            ):
                raise PregenerationVoiceError("Qualified voice reference changed")
            if candidate.reference_transcript:
                identity["reference_transcript"] = candidate.reference_transcript
            resolution = (
                "automatic-content-suggestion"
                if source_id != group.candidates[0].source_id
                else "automatic-reference-selection"
            )
            if self.voice_library is not None:
                _save_automatic_reference(
                    self.voice_library,
                    registry,
                    group.character,
                    group.variant_key,
                    candidate,
                    resolution,
                    previous,
                    rollback,
                    algorithm=f"{_REFERENCE_POLICY}-qualified",
                )
            groups.append(
                replace(
                    group,
                    route="voice",
                    source_id=source_id,
                    source_character=selected.source_character or selected.character,
                    source_speaker=selected.speaker,
                    reference_sha256s=tuple(identity["references"]),
                    control_sha256=_digest(
                        {"controls": controls, "selected": identity}
                    ),
                    resolution=resolution,
                )
            )
        return replace(plan, groups=tuple(groups))

    def _group_selected_lines(
        self,
        job: PregenerationJob,
        records: Sequence[StoryIndexRecord],
        queue_bindings: Mapping[str, str],
    ) -> dict[str, list[GroupValue]]:
        library = (
            self.voice_library.read_snapshot()
            if self.voice_library is not None
            else None
        )
        # A selected-story snapshot contains the lines, but portraits stay
        # beside the original catalog.
        catalog = resolve_data_reference(job.catalog_story_index)
        portraits = character_portraits(catalog, job.catalog_story_index_sha256)
        # Reverse: 1999 scene heads include bystanders and are not speaker IDs.
        if portraits is None and "reverse1999" in (job.provider_id, job.game_id):
            portraits = {}
        portrait_snapshots: dict[str, PortraitSnapshot] = {}
        grouped: dict[str, list[GroupValue]] = {}
        role_cache: dict[str, str] = {}
        for record in records:
            role = synthesis_character_for_line(record.speaker, record.voice_character)
            if role not in role_cache:
                role_cache[role] = (
                    library.canonical_role(role) if library is not None else role
                )
            character = role_cache[role]
            evidence = _variant_evidence(record)
            bound_source = _bound_source_for_record(record, queue_bindings)
            if portraits is not None:
                portrait_image, portrait_image_sha256 = portraits.get(
                    normalize_character_name(character), (None, None)
                )
            else:
                portrait_image, portrait_image_sha256 = _portrait_snapshot(
                    catalog.parent, evidence.portrait, portrait_snapshots
                )
            identity = [
                normalize_character_name(character),
                normalize_character_name(character),
                None,
            ]
            group_id = _digest(identity)
            grouped.setdefault(group_id, []).append(
                GroupValue(
                    record=record,
                    character=character,
                    evidence=evidence,
                    routing_role=character,
                    variant_key=None,
                    bound_source=bound_source,
                    portrait_image=portrait_image,
                    portrait_image_sha256=portrait_image_sha256,
                )
            )

        return grouped

    def _persist_plan(self, job: PregenerationJob, plan: VoicePlan) -> VoicePlan:
        phase_started, cpu_started = perf_counter(), process_time()
        _voice_catalog_call(
            self.job_store.catalog.save_plan,
            plan.to_document(),
            voice_plan_schema_version,
        )
        _record_plan_phase(
            "write",
            phase_started,
            cpu_started,
            files_examined=1,
            bytes_examined=_file_size(self.job_store.catalog.path),
        )
        return plan

    def _prepared_voice_library(
        self,
        registry: CharacterVoiceRegistry,
        records: Iterable[StoryIndexRecord],
        settings: AppSettings,
        ignore_decisions: bool,
        rollback: VoiceBindingRollback | None,
        cancellation: Cancellation | None,
    ) -> tuple[CharacterVoiceRegistry, VoiceLibraryReadSnapshot | None]:
        if self.voice_library is None:
            return registry, None
        snapshot = self.voice_library.read_snapshot()
        if ignore_decisions:
            reset_roles = {
                normalize_character_name(
                    snapshot.canonical_role(
                        synthesis_character_for_line(
                            record.speaker, record.voice_character
                        )
                    )
                )
                for record in records
            }
            for binding in snapshot.bindings():
                _raise_if_cancelled(cancellation)
                if (
                    not is_narrator(binding.role)
                    and normalize_character_name(binding.role) in reset_roles
                ):
                    self.voice_library.clear(
                        binding.role,
                        variant_key=binding.variant_key,
                        expected_binding=binding,
                        rollback=rollback,
                    )
        snapshot = self.voice_library.read_snapshot(snapshot)
        for binding in snapshot.bindings():
            _raise_if_cancelled(cancellation)
            if (
                binding.route == "narrator"
                and binding.provenance.get("method") == "automatic"
            ):
                self.voice_library.clear(
                    binding.role,
                    variant_key=binding.variant_key,
                    expected_binding=binding,
                    rollback=rollback,
                )
        snapshot = self.voice_library.read_snapshot(snapshot)
        return registry_with_voice_library(registry, snapshot), snapshot

    def saved_documents(self) -> tuple[JsonObject, ...]:
        """Read saved voice plans from the preparation catalog."""
        documents = _voice_catalog_call(self.job_store.catalog.plan_documents)
        if any(
            document.get("schema_version") != voice_plan_schema_version
            for document in documents
        ):
            raise PregenerationVoiceError("Unsupported saved voice plan schema")
        return documents

    def _saved_independent_groups(
        self, controls: SynthesisControls
    ) -> tuple[JsonObject, ...]:
        if self.decisions is None:
            return ()
        groups: list[JsonObject] = []
        for plan in self.saved_documents():
            if (
                plan.get("synthesis_backend") != controls["backend"]
                or plan.get("synthesis_model") != controls["model"]
                or plan.get("synthesis_language") != controls["language"]
                or plan.get("synthesis_profile") != controls["profile"]
                or plan.get("pocket_voice_cloning")
                != bool(controls["pocket_voice_cloning"])
                or bool(plan.get("xtts_terms_accepted"))
                != bool(controls["xtts_terms_accepted"])
            ):
                continue
            plan_groups = plan.get("groups")
            if not isinstance(plan_groups, list):
                continue
            groups.extend(
                group
                for group in plan_groups
                if isinstance(group, dict) and group.get("route") == "voice"
            )
        return tuple(groups)

    def _resolve_group(
        self,
        group_id: str,
        inputs: _GroupInputs,
        settings: AppSettings,
        registry: CharacterVoiceRegistry,
        ignore_decisions: bool,
        saved_groups: Sequence[JsonObject],
        rollback: VoiceBindingRollback | None,
        library_snapshot: VoiceLibraryReadSnapshot | None,
        cancellation: Cancellation | None,
        reference_facts: _VoiceReferenceFacts,
        reference_selector: ReferenceSelector | None,
        previous_bindings: dict[str, VoiceBinding],
    ) -> VoiceGroup:
        values = inputs.values
        controls = inputs.controls
        defer_automatic_bindings = inputs.defer_automatic_bindings
        narrator_candidate = inputs.narrator
        records = tuple(value.record for value in values)
        character = values[0].character
        source_bank, source_voice_id = (
            values[0].evidence.source_bank,
            values[0].evidence.source_voice_id,
        )
        routing_role = values[0].routing_role
        variant_key = values[0].variant_key
        if any(value.evidence.source_bank != source_bank for value in values):
            source_bank = None
        if any(value.evidence.source_voice_id != source_voice_id for value in values):
            source_voice_id = None
        bound_sources = {value.bound_source for value in values}
        dialogue_source = next(iter(bound_sources)) if len(bound_sources) == 1 else None
        portrait_value = next(
            (value for value in values if value.portrait_image), values[0]
        )
        portrait = portrait_value.evidence.portrait
        portrait_image, portrait_image_sha256 = (
            portrait_value.portrait_image,
            portrait_value.portrait_image_sha256,
        )
        speakers = tuple(dict.fromkeys(record.speaker for record in records))
        assignment_source = inputs.assignment_source
        bound_source = assignment_source or dialogue_source
        binding = inputs.binding
        manually_selected_source = (
            assignment_source
            if binding is not None and binding.provenance.get("method") == "manual"
            else None
        )

        def inventory(
            assignment: str | None, bound: str | None
        ) -> tuple[VoiceCandidate, ...]:
            return _candidate_inventory(
                character,
                bound,
                settings,
                registry,
                inputs.variants,
                assignment_source=assignment,
                linked_names=inputs.linked_names,
                archived_sources=inputs.archived_sources,
                reference_facts=reference_facts,
            )

        candidate_inventory = inventory(assignment_source, bound_source)
        previous = None
        if (
            binding is not None
            and binding.route == "voice"
            and assignment_source
            and not assignment_source.startswith("preset:")
            and binding.provenance.get("method") == "automatic"
            and not is_narrator(character)
        ):
            ineligible = any(
                candidate.source_id == assignment_source
                and not _automatic_candidate_is_eligible(candidate)
                for candidate in candidate_inventory
            )
            algorithm = binding.provenance.get("algorithm")
            current = algorithm == f"{_REFERENCE_POLICY}-qualified" or (
                not defer_automatic_bindings and algorithm == _REFERENCE_POLICY
            )
            # A story catalog can omit this role. Keep its saved recording until
            # the algorithm has same-character evidence to rank again.
            if ineligible or not current:
                fresh_inventory = inventory(None, dialogue_source)
                if ineligible or any(
                    candidate.match_score >= _CLEAR_WINNER_SCORE
                    for candidate in _eligible_candidates(fresh_inventory)
                ):
                    previous = binding
                    previous_bindings[group_id] = binding
                    assignment_source = None
                    bound_source = dialogue_source
                    candidate_inventory = fresh_inventory
        if self.voice_library is not None and library_snapshot is not None:
            self.voice_library.discover_many(
                _group_voice_discoveries(
                    registry,
                    character,
                    variant_key,
                    candidate_inventory,
                    library_snapshot,
                    cancellation,
                    reference_facts,
                ),
                rollback=rollback,
            )
        eligible_candidates = _eligible_candidates(
            candidate_inventory,
            manually_selected_source=manually_selected_source,
        )
        decision_context_sha256 = _digest(
            {
                "group_id": group_id,
                "controls": controls,
                "candidates": [
                    _candidate_decision_identity(candidate)
                    for candidate in eligible_candidates
                ],
                "candidate_inventory": [
                    _candidate_decision_identity(candidate)
                    for candidate in candidate_inventory
                ],
                "narrator": (
                    None
                    if narrator_candidate is None
                    else narrator_candidate.to_document()
                ),
            }
        )
        prior_source = (
            self.decisions.choice_for(group_id, decision_context_sha256)
            if self.voice_library is None
            and self.decisions is not None
            and not ignore_decisions
            else None
        )
        if prior_source is None and self.voice_library is None:
            previous_choice = _matching_independent_choice(
                group_id, eligible_candidates, saved_groups, self.decisions
            )
            if previous_choice is not None:
                prior_source, decision_context_sha256 = previous_choice
        if (
            reference_selector is not None
            and any(c.candidate_origin == STORY_LINE_ROUTE for c in eligible_candidates)
            and prior_source is None
            and assignment_source is None
            and bound_source is None
            and not is_narrator(character)
        ):
            ranking = reference_selector(character)
            eligible_candidates = _eligible_candidates(
                tuple(
                    candidate
                    for candidate in candidate_inventory
                    if ranking.excluded.isdisjoint(candidate.reference_sha256s)
                ),
                preferred_reference_sha256=ranking.preferred,
                typical_reference_sha256=ranking.typical,
            )
        if prior_source is not None:
            if prior_source == default_voice_choice_id:
                selected = (
                    _candidate_from_source(narrator_candidate.source_id, registry)
                    if narrator_candidate is not None
                    else None
                )
            else:
                selected = _candidate_from_source(prior_source, registry)
            if selected is None and prior_source != default_voice_choice_id:
                raise PregenerationVoiceError(
                    f"Saved voice choice is no longer available for {character!r}"
                )
            route = "narrator" if prior_source == default_voice_choice_id else "voice"
            resolution = "saved-player-decision"
            source_id = prior_source
            candidate = selected
        elif is_narrator(character):
            route = "narrator"
            resolution = (
                "saved-narrator-assignment"
                if assignment_source is not None
                else "narrator-dialogue"
            )
            source_id = assignment_source or default_voice_choice_id
            candidate = (
                _candidate_from_source(candidate_inventory[0].source_id, registry)
                if candidate_inventory
                else None
            )
        elif assignment_source == default_voice_choice_id:
            route = "narrator"
            resolution = "saved-voice-assignment"
            source_id = default_voice_choice_id
            candidate = (
                _candidate_from_source(narrator_candidate.source_id, registry)
                if narrator_candidate is not None
                else None
            )
        elif eligible_candidates:
            selected_candidate = eligible_candidates[0]
            source_id = selected_candidate.source_id
            candidate = _candidate_from_source(source_id, registry)
            if assignment_source is None and _requires_audition(
                eligible_candidates, records
            ):
                route = "needs-audition"
                resolution = (
                    "linked-reference-needs-preview"
                    if selected_candidate.match_score < _CLEAR_WINNER_SCORE
                    else "ambiguous-voice-evidence"
                )
                source_id = default_voice_choice_id
                candidate = None
                if narrator_candidate is not None:
                    source_id = narrator_candidate.source_id
                    candidate = _candidate_from_source(source_id, registry)
            else:
                route = "voice"
                resolution = _selected_reference_resolution(
                    selected_candidate,
                    eligible_candidates,
                    assignment_source,
                    bound_source,
                    len(records),
                )
        else:
            route = "narrator"
            resolution = "automatic-narrator-fallback"
            source_id = default_voice_choice_id
            candidate = (
                _candidate_from_source(narrator_candidate.source_id, registry)
                if narrator_candidate is not None
                else None
            )
        resolved: dict[str, VoiceCandidate] = {}
        if settings.speech_backend in TRANSCRIPT_BACKENDS:
            targets = (
                automatic_reference_candidates(eligible_candidates, route, resolution)
                if defer_automatic_bindings
                else ()
            )
            if not targets:
                targets = tuple(
                    row for row in eligible_candidates if row.source_id == source_id
                )
            resolved = {
                row.source_id: reference_facts.with_transcript(
                    row, registry, cancellation
                )
                for row in targets
            }
            if narrator_candidate is not None and route in {
                "narrator",
                "needs-audition",
            }:
                narrator_candidate = reference_facts.with_transcript(
                    narrator_candidate, registry, cancellation
                )
                resolved[narrator_candidate.source_id] = narrator_candidate
            eligible_candidates = tuple(
                resolved.get(row.source_id, row) for row in eligible_candidates
            )
            candidate_inventory = tuple(
                resolved.get(row.source_id, row) for row in candidate_inventory
            )
        if self.voice_library is not None and assignment_source is None:
            if route == "voice" and not defer_automatic_bindings:
                _save_automatic_reference(
                    self.voice_library,
                    registry,
                    character,
                    variant_key,
                    eligible_candidates[0],
                    resolution,
                    previous,
                    rollback,
                    algorithm=_REFERENCE_POLICY,
                )
            elif previous is not None and not defer_automatic_bindings:
                self.voice_library.clear(
                    character,
                    variant_key=variant_key,
                    expected_binding=previous,
                    rollback=rollback,
                )
            elif route == "narrator" and is_narrator(character):
                if narrator_candidate is not None:
                    remember_voice_binding(
                        self.voice_library,
                        registry,
                        character,
                        narrator_candidate.source_id,
                        variant_key=variant_key,
                        method="automatic",
                        evidence={"resolution": resolution},
                        reference_transcript=narrator_candidate.reference_transcript,
                        source_excerpts=narrator_candidate.source_excerpts,
                        source_line_ids=narrator_candidate.source_line_ids,
                        source_bank=narrator_candidate.source_bank,
                        algorithm="voice-plan-v1",
                        expected_reference_sha256s=narrator_candidate.reference_sha256s,
                        only_if_unbound=True,
                        rollback=rollback,
                    )
                    source_id = narrator_candidate.source_id
                    candidate = _candidate_from_source(source_id, registry)
        if settings.speech_backend in TRANSCRIPT_BACKENDS and candidate is not None:
            effective = (
                narrator_candidate
                if route in {"narrator", "needs-audition"}
                else resolved.get(source_id)
            )
            if effective is not None:
                candidate = replace(
                    candidate,
                    reference_transcript=effective.reference_transcript or None,
                )
        selected_identity = _candidate_identity(
            (source_id, candidate) if candidate is not None else None, reference_facts
        )
        candidates = eligible_candidates
        if route == "narrator":
            candidates = ()
        anchor_source_id = (
            candidates[0].source_id
            if route == "needs-audition"
            and candidates
            and candidates[0].match_score >= 100
            else None
        )
        sample_text, alternate_sample_text = _sample_texts(
            records, settings.speech_backend
        )
        return VoiceGroup(
            group_id=group_id,
            character=character,
            speakers=speakers,
            portrait=portrait,
            source_bank=source_bank,
            source_voice_id=source_voice_id,
            line_ids=tuple(record.line_id for record in records),
            sample_text=sample_text,
            alternate_sample_text=alternate_sample_text,
            route=route,
            source_id=source_id,
            source_character=(
                candidate.source_character or candidate.character
                if candidate is not None
                else None
            ),
            source_speaker=candidate.speaker if candidate is not None else None,
            reference_sha256s=(
                tuple(selected_identity["references"])
                if selected_identity is not None
                else ()
            ),
            decision_context_sha256=decision_context_sha256,
            control_sha256=_digest(
                {"controls": controls, "selected": selected_identity}
            ),
            resolution=resolution,
            candidates=candidates,
            narrator_candidate=narrator_candidate,
            candidate_inventory=candidate_inventory,
            anchor_source_id=anchor_source_id,
            portrait_image=portrait_image,
            portrait_image_sha256=portrait_image_sha256,
            routing_role=routing_role,
            variant_key=variant_key,
        )


def _save_automatic_reference(
    library: VoiceLibrary,
    registry: CharacterVoiceRegistry,
    character: str,
    variant_key: str | None,
    candidate: VoiceCandidate,
    resolution: str,
    previous: VoiceBinding | None,
    rollback: VoiceBindingRollback | None,
    *,
    algorithm: str,
) -> None:
    saved = remember_voice_binding(
        library,
        registry,
        character,
        candidate.source_id,
        variant_key=variant_key,
        method="automatic",
        evidence={"resolution": resolution},
        source_excerpts=candidate.source_excerpts,
        source_line_ids=candidate.source_line_ids,
        source_bank=candidate.source_bank,
        reference_transcript=candidate.reference_transcript,
        algorithm=algorithm,
        expected_reference_sha256s=candidate.reference_sha256s,
        only_if_unbound=previous is None,
        expected_binding=previous,
        rollback=rollback,
    )
    if (
        saved.provenance.get("method") != "automatic"
        or saved.provenance.get("algorithm") != algorithm
        or not voice_binding_matches_references(saved, candidate.reference_sha256s)
        or (not saved.source_sha256s and saved.source_id != candidate.source_id)
    ):
        raise PregenerationVoiceError(
            "Saved voice choice changed during voice planning; retry matching"
        )


def _group_voice_discoveries(
    registry: CharacterVoiceRegistry,
    character: str,
    variant_key: str | None,
    candidates: Sequence[VoiceCandidate],
    snapshot: VoiceLibraryReadSnapshot,
    cancellation: Cancellation | None,
    reference_facts: _VoiceReferenceFacts,
) -> Iterator[VoiceDiscovery]:
    recorded = snapshot.recorded_checksums(character, variant_key=variant_key)
    for available in candidates:
        _raise_if_cancelled(cancellation)
        if not available.reference_sha256s:
            continue
        # A previously admitted WAV needs no new discovery or provenance copy.
        name = available.source_id.removeprefix("character:")
        voice = registry.voices.get(normalize_character_name(name))
        if voice is not None and all(
            path.suffix.casefold() == ".wav"
            and checksum in recorded
            and snapshot.has_recorded_reference(checksum)
            for path, checksum in zip(
                voice.references, available.reference_sha256s, strict=True
            )
        ):
            continue
        discoveries = voice_source_discoveries(
            registry.resolve_source(available.source_id),
            character,
            available.source_id,
            variant_key=variant_key,
            method="automatic",
            evidence={"recommendation": available.recommendation},
            algorithm="voice-plan-v1",
        )
        for discovery, checksum in zip(
            discoveries, available.reference_sha256s, strict=True
        ):
            _raise_if_cancelled(cancellation)
            if (
                checksum in recorded
                and Path(discovery.reference).suffix.casefold() == ".wav"
                and snapshot.has_recorded_reference(checksum)
            ):
                continue
            yield replace(
                discovery,
                expected_sha256=checksum,
                managed_reference=reference_facts.managed(Path(discovery.reference))
                is not None,
            )


def _load_bound_story(
    store: PregenerationJobStore, job: PregenerationJob
) -> tuple[_PreparationDialogue, bool]:
    try:
        return store._selected_dialogue(job)
    except (OSError, StoryIndexError, ValueError) as error:
        raise PregenerationVoiceError(
            f"Unable to read selected dialogue: {error}"
        ) from error


def _selected_manifest(
    settings: AppSettings, manifest_path: str | Path | None
) -> Path | None:
    value = manifest_path or settings.voice_manifest or find_default_voice_manifest()
    return Path(value).expanduser().resolve() if value else None


def _json_object(value: object, label: str) -> JsonObject:
    if not isinstance(value, dict):
        raise PregenerationVoiceError(f"{label} must be an object")
    result: JsonObject = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise PregenerationVoiceError(f"{label} keys must be text")
        result[key] = item
    return result


def _load_registry(
    manifest_path: Path,
) -> tuple[CharacterVoiceRegistry, str, JsonObject]:
    try:
        snapshot = capture_authority_file(manifest_path, "character voice manifest")
        manifest_document = _json_object(
            snapshot.json_document("character voice manifest"),
            "character voice manifest",
        )
        registry = CharacterVoiceRegistry.from_document(
            manifest_document, manifest_path
        )
        after = sha256_file(manifest_path)
    except (AuthoringAuthorityError, OSError, VoiceManifestError, ValueError) as error:
        raise PregenerationVoiceError(
            f"Unable to read character voices: {error}"
        ) from error
    if snapshot.sha256 != after:
        raise PregenerationVoiceError("Character voices changed while they were read")
    return registry, snapshot.sha256, manifest_document


def _materialize_voice_catalog(
    job_store: PregenerationJobStore,
    job: PregenerationJob,
    registry: CharacterVoiceRegistry,
    *,
    cancellation: Cancellation | None = None,
    reference_facts: _VoiceReferenceFacts | None = None,
) -> Path:
    voices: list[JsonObject] = []
    root = job_store.directory_for(job.job_id)
    jobs_root = root.parent
    root.mkdir(parents=True, exist_ok=True)
    catalog = root / "voice-catalog"
    references_dir = catalog / "references"
    for directory in (catalog, references_dir):
        if directory.is_symlink() or directory.is_junction():
            raise PregenerationVoiceError("Voice catalog directory must not redirect")
    reuse_catalog = catalog.is_dir()
    catalog_root = catalog.resolve()
    facts = reference_facts or _VoiceReferenceFacts()
    pending: dict[str, tuple[CharacterVoice, Path, str]] = {}
    linked_managed: set[str] = set()
    added: list[Path] = []
    with ExitStack() as stack:
        staging = (
            None
            if reuse_catalog
            else stack.enter_context(staged_directory(root, prefix=".voice-catalog-"))
        )
        for voice in sorted(
            registry.unique_voices(), key=lambda value: value.character.casefold()
        ):
            _raise_if_cancelled(cancellation)
            references: list[str] = []
            for reference in voice.references:
                _raise_if_cancelled(cancellation)
                payload = None
                if (managed := facts.managed(reference)) is not None:
                    checksum, duration = managed
                elif reuse_catalog and voice.reference_root is not None:
                    checksum, duration = facts.reference(voice, reference)
                else:
                    payload, checksum, duration = facts.measure(
                        voice, reference, reusable_file_signature(reference)
                    )
                facts.catalog[reference] = checksum, duration
                name = f"{checksum}{reference.suffix or '.wav'}"
                relative = f"references/{name}"
                references.append(relative)
                if staging is None or payload is None:
                    pending.setdefault(name, (voice, reference, checksum))
                elif not (staging / relative).is_file():
                    stage_voice_reference(
                        jobs_root, staging / relative, payload, checksum
                    )
                    added.append(references_dir / name)
                del payload
            facts.choices.append(
                (
                    voice.choice(),
                    facts.catalog[voice.references[0]][1] if voice.references else None,
                )
            )
            entry: JsonObject = {
                "character": voice.character,
                "speaker": voice.speaker,
                "aliases": [],
                "references": references,
            }
            if voice.source_character:
                entry["vntts.source_character"] = voice.source_character
            if voice.reference_transcript:
                entry["vntts.reference_transcript"] = voice.reference_transcript
            voices.append(entry)
            # Use the published paths, never the mutable import or library originals.
            facts.catalog_voices.append(
                CharacterVoice(
                    voice.character,
                    voice.speaker,
                    references=tuple(catalog_root / name for name in references),
                    reference_root=catalog_root,
                    source_character=voice.source_character,
                    reference_transcript=voice.reference_transcript,
                )
            )

        # A binding changes the manifest, not the immutable WAVs of this job.
        document = {"version": 2, "voices": voices}
        manifest = catalog / f"manifest-{_digest(document)}.json"
        _raise_if_cancelled(cancellation)
        if manifest.is_symlink():
            raise PregenerationVoiceError("Voice catalog manifest must not redirect")
        if manifest.is_file():
            return manifest
        if staging is None:
            staging = stack.enter_context(
                staged_directory(root, prefix=".voice-catalog-")
            )
        for name, (voice, reference, checksum) in pending.items():
            _raise_if_cancelled(cancellation)
            destination = references_dir / name
            if reuse_catalog and catalog_reference_exists(
                jobs_root, destination, checksum
            ):
                continue
            target = staging / "references" / name
            if target.is_file():
                continue
            if facts.managed(reference) is not None and stage_managed_voice_reference(
                jobs_root, target, reference, checksum
            ):
                linked_managed.add(name)
            else:
                payload = facts.read(voice, reference)
                if hashlib.sha256(payload).hexdigest() != checksum:
                    raise PregenerationVoiceError(
                        "Voice reference changed while the catalog was prepared"
                    )
                stage_voice_reference(jobs_root, target, payload, checksum)
                del payload
            added.append(destination)
        staged_manifest = staging / manifest.name
        write_voice_manifest(staged_manifest, document)
        with exclusive_advisory_lock(
            root / ".voice-catalog.guard",
            blocking=True,
            check_cancelled=lambda: _raise_if_cancelled(cancellation),
        ):
            _raise_if_cancelled(cancellation)
            if not catalog.exists():
                rename_directory_no_replace(staging, catalog)
            else:
                # The manifest is the commit point. Never replace a file in use by
                # an older plan or an audition, even with concurrent publishers.
                if added:
                    references_dir.mkdir(exist_ok=True)
                for destination in added:
                    if not catalog_reference_exists(
                        jobs_root, destination, destination.stem
                    ):
                        (staging / "references" / destination.name).replace(destination)
                if not manifest.is_file():
                    staged_manifest.replace(manifest)
            publish_voice_references(jobs_root, added, managed=linked_managed)
    return manifest


def _candidate_for(
    character: str,
    settings: AppSettings,
    registry: CharacterVoiceRegistry,
    *,
    assignment_source: str | None = None,
) -> tuple[str, CharacterVoice] | None:
    source_id = assignment_source
    if source_id is None:
        source_id = _effective_assignment_source(settings, character)
    if source_id == default_voice_choice_id:
        return None
    if source_id:
        if source_id.startswith("preset:") and source_id.removeprefix(
            "preset:"
        ) not in built_in_speakers(
            settings.speech_backend, settings.effective_tts_model
        ):
            return None
        candidate = _candidate_from_source(source_id, registry)
        if (
            settings.speech_backend == "zonos3-mini"
            and candidate is not None
            and not candidate.references
        ):
            return None
        return (source_id, candidate) if candidate is not None else None
    voice = registry.resolve(character, use_assignment=False)
    if voice is None or not _usable_voice(voice):
        return None
    if settings.speech_backend == "zonos3-mini" and not voice.references:
        return None
    if (
        settings.speech_backend == "pocket-tts"
        and not voice.references
        and voice.speaker
        not in built_in_speakers(settings.speech_backend, settings.effective_tts_model)
    ):
        return None
    return f"character:{normalize_character_name(voice.character)}", voice


def _candidate_inventory(
    character: str,
    bound_source: str | None,
    settings: AppSettings,
    registry: CharacterVoiceRegistry,
    candidate_variants: Sequence[JsonObject],
    *,
    assignment_source: str | None = None,
    linked_names: Sequence[str] = (),
    archived_sources: Sequence[str] = (),
    reference_facts: _VoiceReferenceFacts,
) -> tuple[VoiceCandidate, ...]:
    assignment = assignment_source
    candidates: dict[str, VoiceCandidate] = {}
    candidate_quality: dict[str, int] = {}
    target = normalize_character_name(character)
    linked_targets = {
        target,
        *(normalize_character_name(name) for name in linked_names),
    }
    variants_by_source = {}
    for variant in candidate_variants:
        if (
            not isinstance(variant, dict)
            or normalize_character_name(variant.get("character", ""))
            not in linked_targets
        ):
            continue
        voice_character = variant.get("voice_character")
        if isinstance(voice_character, str) and voice_character.strip():
            variants_by_source[
                f"character:{normalize_character_name(voice_character)}"
            ] = variant
    variants_by_reference = {
        variant["reference_sha256"]: variant
        for variant in variants_by_source.values()
        if isinstance(variant.get("reference_sha256"), str)
    }

    def add(
        source_id: str,
        score: int,
        recommendation: str,
        variant: Mapping[str, object] | None = None,
    ) -> None:
        previous = candidates.get(source_id)
        if previous is not None and previous.match_score >= score:
            return
        if source_id.startswith("preset:") and source_id.removeprefix(
            "preset:"
        ) not in built_in_speakers(
            settings.speech_backend, settings.effective_tts_model
        ):
            return
        voice = _candidate_from_source(source_id, registry)
        if (
            voice is None
            or settings.speech_backend == "zonos3-mini"
            and not voice.references
        ):
            return
        variant = variant or variants_by_source.get(source_id)
        if variant is None and len(voice.references) == 1:
            checksum = reference_facts.reference(voice, voice.references[0])[0]
            variant = variants_by_reference.get(checksum)
        variant = variant or {}
        candidate = _ranked_candidate(
            source_id,
            voice,
            score,
            recommendation,
            variant=variant,
            reference_facts=reference_facts,
        )
        if not candidate.supports_cloning_with(settings.speech_backend):
            return
        quality = variant.get("quality_score")
        quality_score = (
            quality
            if isinstance(quality, int) and not isinstance(quality, bool)
            else -1
        )
        duplicate = next(
            (
                existing
                for existing, value in candidates.items()
                if candidate.reference_sha256s
                and value.reference_sha256s == candidate.reference_sha256s
            ),
            None,
        )
        if duplicate is not None and duplicate != source_id:
            if candidates[duplicate].match_score >= candidate.match_score:
                return
            del candidates[duplicate]
            del candidate_quality[duplicate]
        candidates[source_id] = candidate
        candidate_quality[source_id] = quality_score

    if assignment and assignment != default_voice_choice_id:
        add(assignment, 120, "Your saved voice assignment")

    if _public_pocket_mode(settings):
        return tuple(candidates.values())

    if bound_source:
        add(bound_source, 120, "Exact voice binding for this dialogue")

    for source_id in _available_archived_sources(archived_sources, registry):
        add(source_id, 60, "Earlier voice under another name; preview before choosing")

    exact = _candidate_for(
        character,
        settings,
        registry,
        assignment_source=assignment,
    )
    if exact is not None:
        add(exact[0], 90, "Exact character name or known alias")

    for source_id, variant in variants_by_source.items():
        same_name = normalize_character_name(variant["character"]) == target
        bank_only = variant.get("candidate_origin") == UNLINKED_BANK_MEDIA
        add(
            source_id,
            40 if bank_only else 90 if same_name else 60,
            "Unlinked game-bank audio; listen before choosing"
            if bank_only
            else "Reviewed voice for this character"
            if same_name
            else "Reference from another name; preview before choosing",
            variant,
        )

    return tuple(
        sorted(
            candidates.values(),
            key=lambda value: (
                -value.match_score,
                -candidate_quality[value.source_id],
                value.source_character.casefold(),
                value.source_id,
            ),
        )
    )


def _narrator_candidate(
    settings: AppSettings,
    registry: CharacterVoiceRegistry,
    *,
    assignment_source: str | None = None,
    reference_facts: _VoiceReferenceFacts,
) -> VoiceCandidate | None:
    selected = _candidate_for(
        "Narrator",
        settings,
        registry,
        assignment_source=assignment_source,
    )
    if selected is not None:
        return _ranked_candidate(
            selected[0],
            selected[1],
            120,
            "Configured narrator voice",
            reference_facts=reference_facts,
        )
    if not built_in_speakers(settings.speech_backend, settings.effective_tts_model):
        voice = registry.resolve("Narrator", use_assignment=False)
        if voice is None or not _usable_voice(voice):
            return None
        if settings.speech_backend == "zonos3-mini" and not voice.references:
            return None
        return _ranked_candidate(
            f"character:{normalize_character_name(voice.character)}",
            voice,
            120,
            "Configured narrator voice",
            reference_facts=reference_facts,
        )
    source_id = pregeneration_narrator_source_id(settings)
    voice = _candidate_from_source(source_id, registry)
    if voice is None:
        return None
    return _ranked_candidate(
        source_id,
        voice,
        120,
        "Configured narrator voice",
        reference_facts=reference_facts,
    )


def _effective_assignment_source(
    settings: AppSettings,
    character: str,
    *,
    library: VoiceLibrary | None = None,
    catalog: tuple[CharacterVoiceRegistry, _VoiceReferenceFacts] | None = None,
) -> str | None:
    if library is not None:
        binding = compatible_voice_binding(
            library.binding(character), settings.speech_backend
        )
        if (
            binding is not None
            and binding.route == "narrator"
            and binding.provenance.get("method") == "automatic"
        ):
            binding = None
        source_id = voice_binding_source_id(binding) if binding is not None else None
        if (
            source_id is not None
            and source_id.startswith("preset:")
            and source_id.removeprefix("preset:")
            not in built_in_speakers(
                settings.speech_backend, settings.effective_tts_model
            )
        ):
            return None
        if (
            source_id
            and source_id != default_voice_choice_id
            and _public_pocket_mode(settings)
            and not source_id.startswith("preset:")
        ):
            raise PregenerationVoiceError(
                f"The saved game voice for {character!r} requires Pocket voice "
                "cloning access. Add voice cloning to Pocket TTS in Settings > Models, "
                "choose a built-in Pocket voice, or select another engine."
            )
        if binding is not None and catalog is not None:
            return _saved_original_source(binding, *catalog) or source_id
        return source_id
    return None


def _saved_original_source(
    binding: VoiceBinding,
    registry: CharacterVoiceRegistry,
    reference_facts: _VoiceReferenceFacts,
) -> str | None:
    """Prefer the original source when it preserves the saved voice choice."""
    if binding.route != "voice" or not binding.source_sha256s:
        return None
    evidence = binding.provenance.get("evidence")
    if not isinstance(evidence, dict):
        return None
    source_id = evidence.get("source_id")
    if not isinstance(source_id, str) or not source_id:
        return None
    try:
        voice = _candidate_from_source(source_id, registry)
    except PregenerationVoiceError:
        return None
    if voice is None:
        return None
    if evidence.get("reference_transcript") == "":
        # Keep the explicit audio-only choice even when the catalog has just a subtitle.
        return None
    saved = evidence.get("reference_transcript") or None
    if voice.reference_transcript != saved:
        # Edited text overrides the catalog.
        if (
            "reference_transcript" in evidence
            and evidence.get("reference_transcript_from_source") is not True
        ):
            return None
    elif (
        binding.provenance.get("method") == "automatic"
        or is_narrator(binding.role)
        or (not saved and evidence.get("source_excerpts"))
    ):
        # Keep the library identity stable when the conditioning is unchanged.
        return None
    try:
        if voice_binding_matches_references(
            binding,
            tuple(
                reference_facts.reference(voice, path)[0] for path in voice.references
            ),
        ):
            return source_id
    except OSError, VoiceManifestError:
        pass
    return None


def _public_pocket_mode(settings: AppSettings) -> bool:
    return bool(
        settings.speech_backend == "pocket-tts"
        and not pocket_model.pocket_model_ready(settings.effective_tts_model)
    )


def _text_values(value: object) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) for item in value
    ):
        raise PregenerationVoiceError("Voice candidate text values are invalid")
    return tuple(value)


def _source_excerpt_transcripts(value: object) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise PregenerationVoiceError("Voice candidate source excerpts are invalid")
    transcripts = []
    for excerpt in value:
        if not isinstance(excerpt, dict):
            raise PregenerationVoiceError("Voice candidate source excerpts are invalid")
        title, text = excerpt.get("title"), excerpt.get("text")
        if (
            title is not None
            and not isinstance(title, str)
            or not isinstance(text, str)
        ):
            raise PregenerationVoiceError("Voice candidate source excerpts are invalid")
        transcripts.append(text)
    return tuple(dict.fromkeys(transcripts))


def _ranked_candidate(
    source_id: str,
    voice: CharacterVoice,
    score: int = 0,
    recommendation: str = "Available character voice",
    *,
    variant: Mapping[str, object] | None = None,
    reference_facts: _VoiceReferenceFacts,
) -> VoiceCandidate:
    facts = [reference_facts.reference(voice, path) for path in voice.references]
    if variant is None and len(facts) == 1:
        variant = reference_facts.variants_by_reference.get(facts[0][0])
    variant = variant or {}
    source_excerpts = variant.get("source_excerpts", ())
    if not isinstance(source_excerpts, (list, tuple)):
        raise PregenerationVoiceError("Voice candidate source excerpts are invalid")
    duration = None
    if facts and all(value is not None for _checksum, value in facts):
        duration = round(
            sum(value for _checksum, value in facts if value is not None), 3
        )
    candidate = VoiceCandidate(
        source_id=source_id,
        source_character=voice.source_character or voice.character,
        source_speaker=voice.speaker,
        reference_sha256s=tuple(checksum for checksum, _duration in facts),
        match_score=score,
        recommendation=recommendation,
        portrait=_optional_variant(variant.get("portrait")),
        source_bank=_optional_variant(variant.get("source_bank")),
        source_voice_ids=_text_values(variant.get("source_voice_ids")),
        source_line_ids=_text_values(variant.get("source_line_ids")),
        reference_duration_seconds=duration,
        first_reference_duration_seconds=facts[0][1] if facts else None,
        source_excerpts=_source_excerpt_transcripts(source_excerpts),
        source_titles=tuple(
            dict.fromkeys(
                excerpt["title"]
                for excerpt in source_excerpts
                if isinstance(excerpt, dict)
                and isinstance(excerpt.get("title"), str)
                and excerpt["title"].strip()
            )
        ),
        candidate_origin=_optional_variant(variant.get("candidate_origin")),
        reference_transcript=voice.reference_transcript,
    )
    binding = reference_facts.bindings.get(source_id)
    return candidate.with_binding(binding) if binding is not None else candidate


def _reference_duration_seconds(reference: Path) -> float | None:
    try:
        with open_regular_binary(reference) as source, wave.open(source, "rb") as audio:
            return audio.getnframes() / audio.getframerate()
    except EOFError, OSError, ValueError, wave.Error, ZeroDivisionError:
        return None


def _import_catalog(path: Path) -> tuple[VoiceCatalog, JsonObject]:
    try:
        signature = reusable_file_signature(path)
    except OSError as error:
        raise PregenerationVoiceError(
            f"Unable to read voice manifest: {error}"
        ) from error
    registry, digest, document = _load_registry(path)
    return VoiceCatalog(
        path,
        digest,
        signature,
        registry,
        player_candidates=document.get(PLAYER_VOICE_CANDIDATES_FIELD),
    ), document


def voice_catalog_for_manifest(
    manifest: str | Path | VoiceCatalog, plan: VoicePlan | None = None
) -> VoiceCatalog:
    """Keep the editor on the revision used to choose this voice."""
    if isinstance(manifest, VoiceCatalog):
        manifest.check_current()
        return manifest
    path = Path(manifest).expanduser()
    expected = None
    if plan is not None and plan.voice_manifest == str(manifest):
        prepared = plan.prepared_catalog()
        if prepared is not None:
            return prepared
        expected = plan.voice_manifest_sha256
    try:
        catalog, _ = _import_catalog(path)
    except PregenerationVoiceError as error:
        raise ValueError(str(error)) from error.__cause__ or error
    if expected is not None and catalog.sha256 != expected:
        raise PregenerationVoiceError("Character voice inventory changed")
    return catalog


def imported_voice_candidates(
    catalog: VoiceCatalog, donor_id: str
) -> tuple[VoiceCandidate, ...]:
    metadata = catalog.variant_metadata
    facts = _VoiceReferenceFacts()
    candidates = []
    for voice in catalog.donors.get(donor_id, ()):
        if not _usable_voice(voice):
            continue
        variant = None
        if metadata and len(voice.references) == 1:
            checksum, _duration = facts.reference(voice, voice.references[0])
            variant = metadata.get((voice.character, checksum))
        candidate = _ranked_candidate(
            f"character:{normalize_character_name(voice.character)}",
            voice,
            variant=variant,
            reference_facts=facts,
        )
        expected = catalog.published_hashes(voice)
        if expected is not None and candidate.reference_sha256s != expected:
            raise PregenerationVoiceError("Selected voice reference changed")
        candidates.append(candidate)
    return tuple(candidates)


def _file_size(path: str | Path | None) -> int:
    if path is None:
        return 0
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _record_plan_phase(
    name: str,
    started: float,
    cpu_started: float,
    *,
    outcome: str = "complete",
    **details: object,
) -> None:
    record_background_operation(
        f"pregeneration-voice-plan-{name}",
        (perf_counter() - started) * 1000,
        outcome,
        cpu_ms=(process_time() - cpu_started) * 1000,
        operation_id=performance_operation_id.get(),
        parent_operation="pregeneration-voice-plan-total" if name != "total" else None,
        timing_scope="inclusive"
        if name in {"total", "reference-qualification"}
        else "disjoint",
        **details,
    )


def _candidate_decision_identity(candidate: VoiceCandidate) -> JsonObject:
    return {
        "source_id": candidate.source_id,
        "source_character": candidate.source_character,
        "source_speaker": candidate.source_speaker,
        "reference_sha256s": list(candidate.reference_sha256s),
        "match_score": candidate.match_score,
    }


def _matching_independent_choice(
    group_id: str,
    candidates: Sequence[VoiceCandidate],
    saved_groups: Sequence[JsonObject],
    decisions: VoiceDecisionStore | None,
) -> tuple[str, str] | None:
    """Reuse an explicit voice choice when only narrator evidence changed."""
    if decisions is None or not candidates:
        return None
    candidate_identities = [_candidate_decision_identity(value) for value in candidates]
    source_ids = {value.source_id for value in candidates}
    for previous in reversed(saved_groups):
        previous_candidates = previous.get("candidates", ())
        if (
            previous.get("group_id") != group_id
            or not isinstance(previous_candidates, list)
            or not previous_candidates
            or not all(isinstance(value, dict) for value in previous_candidates)
        ):
            continue
        if [
            {key: value.get(key) for key in candidate_identities[0]}
            for value in previous_candidates
        ] != candidate_identities:
            continue
        context = previous.get("decision_context_sha256")
        if not isinstance(context, str) or not is_sha256(context):
            continue
        source = decisions.choice_for(group_id, context)
        if (
            source is not None
            and source != default_voice_choice_id
            and source in source_ids
        ):
            return source, context
    return None


def _selected_reference_resolution(
    selected: VoiceCandidate,
    candidates: tuple[VoiceCandidate, ...],
    assignment_source: str | None,
    bound_source: str | None,
    line_count: int,
) -> str:
    if selected != candidates[0]:
        return "automatic-content-suggestion"
    if assignment_source:
        return "saved-voice-assignment"
    if bound_source == selected.source_id:
        return "exact-source-voice-binding"
    if line_count == 1 and len(candidates) > 1:
        return "automatic-incidental-role"
    return "known-character-voice"


def _requires_audition(
    candidates: Sequence[VoiceCandidate], records: Sequence[StoryIndexRecord]
) -> bool:
    if candidates and candidates[0].match_score < _CLEAR_WINNER_SCORE:
        return True
    if candidates and all(
        candidate.candidate_origin == STORY_LINE_ROUTE for candidate in candidates
    ):
        return False
    if len(candidates) < 2 or len(records) <= 1:
        return False
    first, second = candidates[:2]
    return not (
        first.match_score >= _CLEAR_WINNER_SCORE
        and first.match_score - second.match_score >= _CLEAR_WINNER_MARGIN
    )


def is_playable_main_voice_source(source_bank: object, source_line_ids: object) -> bool:
    if not isinstance(source_bank, str) or not isinstance(
        source_line_ids, (list, tuple)
    ):
        return False
    bank = source_bank.replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".bnk")
    return (bank.startswith("mianvoc_hero") or bank.endswith("_mainvoc")) and any(
        isinstance(line_id, str) and line_id.startswith("playable-voice:")
        for line_id in source_line_ids
    )


def _eligible_candidates(
    candidates: tuple[VoiceCandidate, ...],
    *,
    manually_selected_source: str | None = None,
    preferred_reference_sha256: str | None = None,
    typical_reference_sha256: str | None = None,
) -> tuple[VoiceCandidate, ...]:
    candidates = tuple(
        candidate
        for candidate in candidates
        if candidate.source_id == manually_selected_source
        or _automatic_candidate_is_eligible(candidate)
    )
    if len(candidates) < 2:
        return candidates
    best_score = candidates[0].match_score
    eligible = tuple(
        candidate
        for candidate in candidates
        if best_score - candidate.match_score < _CLEAR_WINNER_MARGIN
    )
    # Promote in reverse order so the selected reference retains first priority.
    for checksum in (typical_reference_sha256, preferred_reference_sha256):
        if checksum is None:
            continue
        preferred = next(
            (
                candidate
                for candidate in eligible
                if candidate.reference_sha256s == (checksum,)
                and candidate.candidate_origin == STORY_LINE_ROUTE
                and candidate.match_score == best_score
            ),
            None,
        )
        if preferred is not None:
            eligible = (
                preferred,
                *(candidate for candidate in eligible if candidate != preferred),
            )
    shortlist = list((eligible or candidates[:1])[:_MAX_AUDITION_CANDIDATES])
    playable = next(
        (
            candidate
            for candidate in eligible
            if is_playable_main_voice_source(
                candidate.source_bank, candidate.source_line_ids
            )
        ),
        None,
    )
    if playable is not None and playable not in shortlist:
        shortlist[-1] = playable
    return tuple(shortlist)


def _automatic_candidate_is_eligible(candidate: VoiceCandidate) -> bool:
    return automatic_voice_reference_is_eligible(
        candidate_origin=candidate.candidate_origin,
        source_bank=candidate.source_bank,
        source_line_ids=candidate.source_line_ids,
        duration_seconds=candidate.reference_duration_seconds,
    )


def automatic_voice_reference_is_eligible(
    *,
    candidate_origin: str | None,
    source_bank: object,
    source_line_ids: object,
    duration_seconds: float | None,
) -> bool:
    """Apply the same automatic admission rules to prepared and live voices."""
    return candidate_origin != UNLINKED_BANK_MEDIA and (
        not is_playable_main_voice_source(source_bank, source_line_ids)
        or duration_seconds is None
        or duration_seconds <= _MAX_AUTOMATIC_REFERENCE_SECONDS
    )


def _manifest_queue_bindings(
    manifest_document: JsonObject, registry: CharacterVoiceRegistry
) -> dict[str, str]:
    if (
        not manifest_document
        or SOURCE_REFERENCE_BINDINGS_FIELD not in manifest_document
    ):
        return {}
    try:
        bindings = queue_voice_overrides_from_manifest(
            manifest_document,
            voices=registry.unique_voices(),
        )
        if not isinstance(bindings, dict) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in bindings.items()
        ):
            raise PregenerationVoiceError("Character voice bindings are invalid")
        return {str(key): str(value) for key, value in bindings.items()}
    except SourceReferenceBindingError as error:
        raise PregenerationVoiceError(
            f"Character voice evidence is invalid: {error}"
        ) from error


def _validate_player_voice_variant(variant: object, index: int) -> JsonObject:
    fields = {
        "variant_id",
        "character",
        "portrait",
        "portrait_image_sha256",
        "source_bank",
        "source_voice_ids",
        "voice_character",
        "reference_sha256",
        "source_line_ids",
        "source_excerpts",
        "candidate_origin",
        "source_event_ids",
        "duration_seconds",
        "quality_score",
    }
    if not isinstance(variant, dict) or set(variant) != fields:
        raise PregenerationVoiceError(f"Player voice candidate {index} is malformed")
    character = variant.get("character")
    portrait = variant.get("portrait")
    source_bank = variant.get("source_bank")
    voice_character = variant.get("voice_character")
    source_event_ids = variant.get("source_event_ids")
    duration = variant.get("duration_seconds")
    quality = variant.get("quality_score")
    checks = (
        ("variant_id", is_sha256(variant.get("variant_id"))),
        ("character", isinstance(character, str) and bool(character.strip())),
        (
            "portrait",
            portrait is None or isinstance(portrait, str) and bool(portrait.strip()),
        ),
        ("source_bank", isinstance(source_bank, str) and bool(source_bank.strip())),
        (
            "voice_character",
            isinstance(voice_character, str) and bool(voice_character.strip()),
        ),
        ("reference_sha256", is_sha256(variant.get("reference_sha256"))),
        (
            "source_voice_ids",
            _canonical_texts(variant.get("source_voice_ids"), allow_empty=True),
        ),
        (
            "source_line_ids",
            _canonical_texts(variant.get("source_line_ids"), allow_empty=True),
        ),
        (
            "source_event_ids",
            _canonical_nonnegative_ints(source_event_ids),
        ),
        (
            "duration_seconds",
            not isinstance(duration, bool)
            and isinstance(duration, (int, float))
            and optional_finite_number(duration) is not None
            and duration > 0,
        ),
        (
            "quality_score",
            not isinstance(quality, bool)
            and isinstance(quality, int)
            and 0 <= quality <= 100,
        ),
        (
            "portrait_image_sha256",
            variant.get("portrait_image_sha256") is None
            or is_sha256(variant["portrait_image_sha256"]),
        ),
        (
            "candidate_origin",
            variant.get("candidate_origin") in {UNLINKED_BANK_MEDIA, STORY_LINE_ROUTE}
            and (
                bool(variant.get("source_line_ids"))
                == (variant.get("candidate_origin") == STORY_LINE_ROUTE)
            ),
        ),
        (
            "source_excerpts",
            isinstance(variant.get("source_excerpts"), list)
            and isinstance(variant.get("source_line_ids"), list)
            and bool(variant["source_excerpts"])
            == (variant.get("candidate_origin") == STORY_LINE_ROUTE)
            and all(
                isinstance(value, dict)
                and set(value) == {"line_id", "title", "text"}
                and isinstance(value["line_id"], str)
                and value["line_id"] in variant["source_line_ids"]
                and (value["title"] is None or isinstance(value["title"], str))
                and isinstance(value["text"], str)
                and bool(value["text"].strip())
                for value in variant["source_excerpts"]
            ),
        ),
    )
    invalid = next((field for field, valid in checks if not valid), None)
    if invalid is not None:
        raise PregenerationVoiceError(
            f"Player voice candidate {index} has invalid {invalid}"
        )
    return variant


def _record_rejected_player_voice_candidate(reason: str) -> None:
    from vntts.support import record_game_import

    record_game_import(
        "voice-candidate-validation",
        outcome="rejected",
        reason=str(reason),
    )


def _checked_player_variants(values: list[object]) -> Iterator[tuple[int, JsonObject]]:
    for index, variant in enumerate(values):
        try:
            row = _validate_player_voice_variant(variant, index)
        except PregenerationVoiceError as error:
            _record_rejected_player_voice_candidate(str(error))
            continue
        yield index, row


def _manifest_candidate_variants(
    manifest_document: JsonObject,
    registry: CharacterVoiceRegistry,
    manifest_path: Path | None,
    story_index_sha256: str,
    *,
    speech_backend: str = "",
    reference_facts: _VoiceReferenceFacts | None = None,
    verify_audio: bool = True,
    source: _SourceCatalog | None = None,
) -> tuple[JsonObject, ...]:
    bindings = manifest_document.get(SOURCE_REFERENCE_BINDINGS_FIELD, {})
    variants = list(
        bindings.get("selected_variants", ()) if isinstance(bindings, dict) else ()
    )
    player = manifest_document.get(PLAYER_VOICE_CANDIDATES_FIELD)
    if player is None:
        return tuple(variants)
    if isinstance(player, dict) and (
        not has_schema_version(player, PLAYER_VOICE_CANDIDATES_VERSION)
        or player.get("reference_admission_policy")
        != reference_admission_policy(speech_backend)
    ):
        raise PregenerationVoiceError(
            "Game voice references need refreshing before automatic selection "
            "for the selected speech engine"
        )
    expected_fields = {
        "schema",
        "schema_version",
        "story_index_sha256",
        "candidate_report",
        "candidate_report_sha256",
        "variants",
        "reference_admission_policy",
    }
    if (
        not isinstance(player, dict)
        or set(player) != expected_fields
        or player.get("schema") != PLAYER_VOICE_CANDIDATES_SCHEMA
        or not has_schema_version(player, PLAYER_VOICE_CANDIDATES_VERSION)
        or player.get("story_index_sha256") != story_index_sha256
        or manifest_path is None
    ):
        raise PregenerationVoiceError("Player voice candidate evidence is invalid")
    report_relative = player.get("candidate_report")
    if (
        not isinstance(report_relative, str)
        or not report_relative.strip()
        or "\\" in report_relative
        or "\x00" in report_relative
    ):
        raise PregenerationVoiceError("Player voice candidate report path is invalid")
    relative = PurePosixPath(report_relative)
    if relative.is_absolute() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise PregenerationVoiceError("Player voice candidate report path is unsafe")
    report = (manifest_path.parent / Path(*relative.parts)).resolve()
    try:
        report.relative_to(manifest_path.parent.resolve())
    except ValueError as error:
        raise PregenerationVoiceError(
            "Player voice candidate report escapes its manifest"
        ) from error
    if (
        report.is_symlink()
        or not report.is_file()
        or not is_sha256(player.get("candidate_report_sha256"))
        or sha256_file(report) != player["candidate_report_sha256"]
    ):
        raise PregenerationVoiceError("Player voice candidate report changed")
    values = player.get("variants")
    if not isinstance(values, list) or not values:
        raise PregenerationVoiceError("Player voice candidate inventory is empty")
    # Only the row schema is a property of the manifest. Usable voices,
    # duplicate priority and reference audio depend on the current plan.
    rows = source.checked_variants if source is not None else None
    if rows is None:
        rows = tuple(_checked_player_variants(values))
        if source is not None:
            source.checked_variants = rows
    seen = set()
    for index, variant in rows:
        variant_id = variant["variant_id"]
        if variant_id in seen:
            _record_rejected_player_voice_candidate(
                f"Player voice candidate {index} duplicates an earlier candidate"
            )
            continue
        voice_character = variant["voice_character"]
        reference_sha256 = variant["reference_sha256"]
        name = normalize_character_name(voice_character)
        if verify_audio:
            voice = _candidate_from_source(f"character:{name}", registry)
        else:
            # The captured manifest already checked every reference's containment.
            voice = registry.voices.get(name)
            if voice is not None and not _usable_voice(voice):
                voice = None
        checksums = (
            tuple(
                reference_facts.reference(voice, path)[0]
                if reference_facts is not None
                else sha256_file(path)
                for path in voice.references
            )
            if verify_audio and voice is not None
            else ()
        )
        if (
            voice is None
            or len(voice.references) != 1
            or (verify_audio and checksums != (reference_sha256,))
        ):
            _record_rejected_player_voice_candidate(
                f"Player voice candidate {index} reference is invalid"
            )
            continue
        seen.add(variant_id)
        variants.append(dict(variant))
    return tuple(variants)


def player_voice_catalog_is_current(
    manifest_path: Path | str,
    *,
    speech_backend: str = "",
    prepared_by: VoicePlanStore | None = None,
) -> bool:
    """Return whether a cached catalog uses the current candidate-admission policy."""
    try:
        path = Path(manifest_path)
        previous = prepared_by._source_catalog if prepared_by is not None else None
        if previous is not None and path != previous.catalog.manifest:
            path = path.parent.resolve() / path.name
        document = (
            previous.document
            if previous is not None and previous.catalog.matches(path)
            else decode_json(read_regular_text(path, encoding="utf-8"))
        )
    except OSError, ValueError, TypeError, PregenerationVoiceError:
        return False
    if not isinstance(document, dict):
        return False
    player = document.get(PLAYER_VOICE_CANDIDATES_FIELD)
    return player is None or (
        isinstance(player, dict)
        and has_schema_version(player, PLAYER_VOICE_CANDIDATES_VERSION)
        and player.get("reference_admission_policy")
        == reference_admission_policy(speech_backend)
    )


def validated_player_voice_candidates(
    manifest_path: Path,
    *,
    speech_backend: str = "",
    verify_audio: bool = True,
) -> tuple[CharacterVoiceRegistry, tuple[JsonObject, ...]]:
    """Validate the catalog. Browsing may defer WAV verification until use."""
    catalog, variants = validated_player_voice_catalog(
        manifest_path, speech_backend=speech_backend, verify_audio=verify_audio
    )
    return catalog.registry, variants


def validated_player_voice_catalog(
    manifest_path: Path,
    *,
    speech_backend: str,
    verify_audio: bool,
) -> tuple[VoiceCatalog, tuple[JsonObject, ...]]:
    catalog, document = _import_catalog(manifest_path)
    player = _json_object(
        document.get(PLAYER_VOICE_CANDIDATES_FIELD), "player voice candidates"
    )
    story_sha256 = player.get("story_index_sha256")
    if not isinstance(story_sha256, str) or not is_sha256(story_sha256):
        raise PregenerationVoiceError(
            "Player voice candidate story checksum is invalid"
        )
    return catalog, _manifest_candidate_variants(
        document,
        catalog.registry,
        manifest_path,
        story_sha256,
        speech_backend=speech_backend,
        verify_audio=verify_audio,
    )


def _canonical_texts(values: object, *, allow_empty: bool = False) -> bool:
    if (
        not isinstance(values, list)
        or (not values and not allow_empty)
        or any(not isinstance(value, str) or not value.strip() for value in values)
    ):
        return False
    return values == sorted(set(values), key=str.casefold)


def _canonical_nonnegative_ints(values: object) -> bool:
    return (
        isinstance(values, list)
        and all(
            not isinstance(value, bool) and isinstance(value, int) and value >= 0
            for value in values
        )
        and values == sorted(set(values))
    )


def _bound_source_for_record(
    record: StoryIndexRecord, bindings: Mapping[str, str]
) -> str | None:
    if not bindings:
        return None
    queue_id = expected_voice_generation_queue_id(
        record.line_id,
        text_sha256(record.text),
    )
    voice_character = bindings.get(queue_id)
    if not voice_character:
        return None
    return f"character:{normalize_character_name(voice_character)}"


def _available_archived_sources(
    sources: Sequence[str], registry: CharacterVoiceRegistry
) -> tuple[str, ...]:
    return tuple(
        source_id
        for source_id in sources
        if not source_id.startswith("character:")
        or normalize_character_name(source_id.removeprefix("character:"))
        in registry.voices
    )


def _candidate_from_source(
    source_id: str, registry: CharacterVoiceRegistry
) -> CharacterVoice | None:
    try:
        voice = registry.resolve_source(source_id)
    except VoiceManifestError as error:
        raise PregenerationVoiceError(str(error)) from error
    return voice if voice is not None and _usable_voice(voice) else None


def _usable_voice(voice: CharacterVoice) -> bool:
    if voice.reference_root is None and not voice.references:
        return True
    return bool(voice.references) and all(path.is_file() for path in voice.references)


def _candidate_identity(
    candidate: tuple[str, CharacterVoice] | None,
    reference_facts: _VoiceReferenceFacts,
) -> CandidateIdentity | None:
    if candidate is None:
        return None
    source_id, voice = candidate
    identity: CandidateIdentity = {
        "source_id": source_id,
        "character": voice.character,
        "speaker": voice.speaker,
        "references": [
            reference_facts.reference(voice, path)[0] for path in voice.references
        ],
    }
    if voice.reference_transcript:
        identity["reference_transcript"] = voice.reference_transcript
    return identity


def _variant_evidence(record: StoryIndexRecord) -> VariantEvidence:
    return VariantEvidence(
        portrait=_optional_variant(record.producer_fields.get("portrait")),
        source_bank=_optional_variant(record.producer_fields.get("source_bank")),
        source_voice_id=_optional_variant(
            record.producer_fields.get("source_voice_id")
        ),
    )


def _portrait_snapshot(
    content_root: str | Path,
    portrait: str | None,
    cache: dict[str, PortraitSnapshot],
) -> PortraitSnapshot:
    if portrait is None:
        return None, None
    text = str(portrait).strip()
    if not text or "\\" in text or Path(text).name != text or text in {".", ".."}:
        return None, None
    cached = cache.get(text)
    if cached is not None:
        return cached
    root = Path(content_root).resolve()
    names = (text,) if Path(text).suffix else (text, f"{text}.png")
    result: PortraitSnapshot = (None, None)
    for name in names:
        candidate = root / "portraits" / name
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root):
            continue
        before = sha256_file(resolved)
        if sha256_file(resolved) != before:
            raise PregenerationVoiceError(
                f"Character portrait changed while it was read: {text}"
            )
        result = str(resolved), before
        break
    cache[text] = result
    return result


def _optional_variant(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        text = str(value).strip()
        return text or None
    return _digest(value)


def _sample_texts(
    records: Sequence[StoryIndexRecord],
    backend: str,
) -> tuple[str, str | None]:
    phrases = (voice_sample_text(record.text, backend).strip() for record in records)
    eligible = list(dict.fromkeys(text for text in phrases if text))
    if not eligible:
        return "Voice preview.", None
    ranked = sorted(eligible, key=lambda value: (abs(len(value) - 90), len(value)))
    return ranked[0], ranked[1] if len(ranked) > 1 else None


def _synthesis_controls(settings: AppSettings) -> SynthesisControls:
    controls: SynthesisControls = {
        "backend": settings.speech_backend,
        "model": settings.effective_tts_model,
        "language": settings.effective_tts_language,
        "profile": (
            "default"
            if settings.speech_backend in {"pocket-tts", "chatterbox-nano"}
            else settings.tts_profile
        ),
        "pocket_voice_cloning": (
            pocket_model.pocket_model_ready(settings.effective_tts_model)
            if settings.speech_backend == "pocket-tts"
            else None
        ),
        "xtts_terms_accepted": (
            settings.xtts_terms_accepted
            if settings.speech_backend == "coqui-xtts"
            else None
        ),
        "narrator_speaker": settings.narrator_speaker,
        "narrator_reference": _path_identity(settings.tts_speaker_wav),
    }
    if settings.speech_backend == "fish-s2-pro":
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_REPO,
            MODEL_REPO,
            fish_gguf_requested,
            fish_model_identity,
            fish_model_source,
        )

        controls["profile"] = settings.effective_tts_profile
        model = fish_model_source(settings.effective_tts_model)
        identity = fish_model_identity(model)
        controls["model"] = (
            identity
            if model in {MODEL_REPO, MODEL_4BIT_REPO} or fish_gguf_requested(model)
            else model
        )
        controls["model_identity"] = identity
    if settings.speech_backend == "zonos3-mini":
        from vntts.speech.backends.zonos.model import ZONOS_MODEL_IDENTITY

        controls["model_identity"] = ZONOS_MODEL_IDENTITY
    if settings.speech_backend == "chatterbox-nano":
        from vntts.speech.runtime.platform import uses_chatterbox_mlx

        if uses_chatterbox_mlx():
            from vntts.speech.backends.chatterbox.mlx_host import MODEL_IDENTITY

            controls["model_identity"] = MODEL_IDENTITY
    return controls


def _path_identity(value: str | Path | None) -> JsonObject | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return {
        "path": str(path),
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def _decision_key(group_id: str, decision_context_sha256: str) -> str:
    if not is_sha256(group_id) or not is_sha256(decision_context_sha256):
        raise PregenerationVoiceError("Voice decision identity is invalid")
    return _digest([group_id, decision_context_sha256])


def _digest(value: object) -> str:
    return canonical_document_sha256(value, allow_nan=True)


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value.strip()


def _raise_if_cancelled(cancellation: Cancellation | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise PregenerationVoiceCancelled("Offline voice matching was cancelled")


__all__ = [
    "PregenerationVoiceCancelled",
    "PregenerationVoiceError",
    "ReferenceTrial",
    "VoiceDecisionStore",
    "VoiceCandidate",
    "VoiceGroup",
    "VoicePlan",
    "VoicePlanStore",
    "pregeneration_narrator_source_id",
    "resolve_pregeneration_settings",
]
