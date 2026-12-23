"""Materialize private generation inputs from a player-facing voice plan."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, process_time
from typing import Protocol, TypeAlias, TypedDict

import numpy as np
import soundfile as sf
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
    write_story_index,
)
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestError,
    normalize_character_name,
    validate_voice_manifest,
    write_voice_manifest,
)

from vntts.advisory_lock import exclusive_advisory_lock
from vntts.anecdote_speech import (
    ANECDOTE_LINE_PREFIX,
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
    anecdote_parts_for_line,
)
from vntts.application_directories import resolve_data_reference
from vntts.audio.events import (
    FISH_AUDIO_EVENTS_TRANSFORMS,
    FISH_AUDIO_EVENTS_VERSION,
    audio_event_plan_for_record,
    fish_audio_event_renderable,
    fish_literal_text,
    stale_fish_text,
)
from vntts.audio.store import (
    SharedAudioStore,
    _sync_directory,
    _sync_regular_file,
    link_shared_audio,
    stage_shared_audio,
)
from vntts.authoring.generation_lease import GenerationLease
from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.authoring.generation_state import (
    AUDIO_EVENT_OMISSION_REASON,
    AUDIO_EVENT_OMISSION_SCHEMA,
    AUDIO_EVENT_OMISSION_VERSION,
    LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED,
    STATE_SCHEMA,
    STATE_VERSION,
    BulkGenerationError,
    StateItems,
    ValidatedRecordings,
    generation_item_status,
    generation_state_file,
    generation_state_items,
    generation_state_sha256,
    generation_state_snapshot,
    load_generation_queue_snapshot,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
    validate_recording_locations,
    write_generation_state,
)
from vntts.authoring.queue_builder import (
    GenerationQueueBuildError,
    inspect_generation_queue,
    publish_generation_queue,
    voice_queue_metadata,
)
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.directory_publication import (
    AtomicPublicationError,
    rename_directory_no_replace,
    staged_directory,
)
from vntts.document_identity import (
    canonical_document_sha256,
    is_lowercase_sha256,
    sha256_file,
)
from vntts.games.reverse1999.source_audio import pack_supplies_audio_policy
from vntts.generation_database import (
    read_state,
    recorded_queue_ids,
    require_registered_output,
    validate_database_path,
)
from vntts.generation_database import (
    state_path as generation_state_path,
)
from vntts.path_safety import read_regular_bytes
from vntts.pregeneration.jobs.setup import (
    PregenerationJob,
    PregenerationJobStore,
    _PreparationDialogue,
)
from vntts.pregeneration.jobs.voice_confirmation import (
    confirmation_matches,
    generation_input_schema_version,
    unconfirmed_voice_groups,
    voice_groups,
    voice_input_identity,
)
from vntts.pregeneration.jobs.voices import VoiceGroup, VoicePlan
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.catalog import PreparationCatalog
from vntts.process_status import process_is_alive
from vntts.reading.sequence.cursor import load_live_sequence_snapshot
from vntts.reading.sequence.prepare import (
    PreparedSequenceCancelled,
    PreparedSequenceError,
    SequencePreparation,
    SequenceSnapshot,
    stage_context_sequence,
)
from vntts.reading.sequence.status import SequenceUnavailableReason
from vntts.recording_index import RecordingIndex
from vntts.source_audio_semantics import (
    SourceAudioSemanticEvidenceError,
    load_source_audio_semantic_evidence,
    project_source_audio_semantics,
    source_audio_semantic_reuse_identities,
)
from vntts.speech.backends.fish.context import (
    FISH_CONTEXT_INSTRUCTION_FIELD,
    FISH_CONTEXT_VERSION,
    fish_context_instructions,
    validate_fish_instruction,
)
from vntts.speech.backends.fish.model import fish_supports_scene_instructions
from vntts.speech.voice_candidate import PregenerationVoiceError, VoiceCandidate
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.support import record_background_operation
from vntts.versioned_json import write_versioned_json
from vntts.voices import (
    ZONOS_AUTO_SPEAKER,
    CharacterVoice,
    CharacterVoiceRegistry,
    built_in_speakers,
    read_voice_reference_bytes,
    synthesis_character_for_line,
)

RECORDING_REVIEW_RECEIPTS = ("accepted_failure", "story_retake", "reused_recording")
VoiceChoice: TypeAlias = tuple[CharacterVoice | None, tuple[str, ...], str]
StoryRecordDocument: TypeAlias = dict[str, object]
QueueItemReuseIdentity: TypeAlias = tuple[dict[str, object], str | None]
_ReusableRecordings: TypeAlias = dict[str, tuple[Path, dict[str, object]]]
_SemanticReuseIndex: TypeAlias = tuple[dict[str, str], dict[str, StoryRecordDocument]]
_SemanticReuseCache: TypeAlias = dict[tuple[str, str], _SemanticReuseIndex]


class EffectiveVoiceRoutes(TypedDict):
    routes: dict[str, VoiceChoice]
    narrator_roles: tuple[str, ...]
    line_voice_characters: dict[str, str]
    extra_narrator_sha256: str | None
    anecdote_speech_version: int | None


class _Cancellation(Protocol):
    def is_set(self) -> bool: ...


class PregenerationQueueError(RuntimeError):
    """Resolved voices cannot yet produce safe private generation inputs."""


class PregenerationQueueCancelled(PregenerationQueueError):
    """The player cancelled private input materialization."""


def _verify_prepared_file(path: Path, digest: str, label: str) -> None:
    try:
        if sha256_file(path) != digest:
            raise PregenerationQueueError(f"Prepared {label} changed")
    except (OSError, ValueError) as error:
        raise PregenerationQueueError(f"Prepared {label} is unavailable") from error


@dataclass
class _QueueCache:
    queue: VoiceGenerationQueue | None = None
    index: GenerationQueueIndex | None = None


@dataclass(frozen=True)
class PregenerationInput:
    identity: str
    directory: Path
    story_index: Path
    voice_manifest: Path
    queue: Path
    queue_sha256: str
    queue_items: int
    ready_items: int
    narrator_fallback_roles: tuple[str, ...]
    story_index_sha256: str
    voice_manifest_sha256: str
    source_audio_semantic_evidence_sha256: str | None
    audio_event_projection_queue_ids: tuple[str, ...] = ()
    audio_event_omission_queue_ids: tuple[str, ...] = ()
    source_audio_semantic_evidence: Path | None = None
    fish_context_plan_sha256: str | None = None
    story_effects_sha256: str | None = None
    # A replaced input may point at a different file or digest.
    _queue_cache: _QueueCache = field(
        default_factory=_QueueCache, init=False, compare=False, repr=False
    )

    def checked_queue(self) -> VoiceGenerationQueue:
        """Reuse parsed rows only while the file still matches this input."""
        queue = self._queue_cache.queue
        if queue is None:
            queue, digest = load_stable_generation_queue(self.queue)
        else:
            try:
                digest = sha256_file(self.queue)
            except OSError as error:
                raise BulkGenerationError(str(error)) from error
        if digest != self.queue_sha256:
            raise ValueError("Preparation queue changed")
        self._queue_cache.queue = queue
        return queue

    def checked_queue_index(self) -> GenerationQueueIndex:
        queue = self.checked_queue()
        index = self._queue_cache.index
        if index is None or index.queue is not queue:
            index = GenerationQueueIndex(queue)
            self._queue_cache.index = index
        return index

    def load_state(
        self,
        path: Path,
        *,
        validate_files: bool,
        selected_queue_ids: frozenset[str] | None = None,
    ) -> dict[str, object]:
        """Read current generation evidence against this input's admitted queue."""
        index = self.checked_queue_index()
        state = None
        if selected_queue_ids is not None:
            state = read_state(
                path,
                selected_queue_ids=selected_queue_ids,
                allowed_queue_ids=index.ids,
            )
        return load_generation_state_from_snapshot(
            path,
            index,
            self.queue_sha256,
            state_document=state,
            validate_files=validate_files,
        )

    @property
    def progress_items(self) -> int:
        return self.ready_items + len(self.audio_event_omission_queue_ids)

    @property
    def output_directory(self) -> Path:
        return Path(self.directory).parent / f"generation-output-{self.identity[:16]}"

    def verify_files(self) -> None:
        """Check immutable inputs before committing a choice or publishing a pack."""
        files = [
            (self.story_index, self.story_index_sha256, "story index"),
            (self.voice_manifest, self.voice_manifest_sha256, "voice manifest"),
            (self.queue, self.queue_sha256, "generation queue"),
        ]
        if self.fish_context_plan_sha256 is not None:
            files.append(
                (
                    self.directory / "live-sequence.json",
                    self.fish_context_plan_sha256,
                    "Fish scene sequence",
                )
            )
        if self.source_audio_semantic_evidence is not None:
            if self.source_audio_semantic_evidence_sha256 is None:
                raise PregenerationQueueError(
                    "Prepared source-audio semantic evidence changed"
                )
            files.append(
                (
                    self.source_audio_semantic_evidence,
                    self.source_audio_semantic_evidence_sha256,
                    "source-audio semantic evidence",
                )
            )
        elif self.source_audio_semantic_evidence_sha256 is not None:
            raise PregenerationQueueError(
                "Prepared source-audio semantic evidence changed"
            )
        for path, digest, label in files:
            _verify_prepared_file(path, digest, label)


@dataclass(frozen=True)
class _FishGenerationContext:
    instructions: dict[str, str]
    plan_payload: bytes | None = None
    sequence: SequenceSnapshot | None = None
    audio_events: int = 1

    @property
    def source_sha256(self) -> str | None:
        return self.sequence.source_sha256 if self.sequence else None

    @property
    def story_sha256(self) -> str | None:
        return self.sequence.story_sha256 if self.sequence else None

    @property
    def plan_sha256(self) -> str | None:
        return self.sequence.sha256 if self.sequence else None

    @cached_property
    def sha256(self) -> str:
        return canonical_document_sha256(
            {
                "version": FISH_CONTEXT_VERSION,
                "plan_sha256": self.plan_sha256,
                "instructions": self.instructions,
            }
        )


@dataclass
class _InputReferences:
    """Only keep the files selected for the last successful preparation."""

    admitted: dict[Path, tuple[SourceSignature, str]] = field(default_factory=dict)
    normalized: dict[str, Path] = field(default_factory=dict)

    @classmethod
    def for_routes(
        cls, effective: EffectiveVoiceRoutes, previous: _InputReferences | None
    ) -> _InputReferences:
        selected = cls()
        if previous is not None:
            for voice, hashes, _speaker in effective["routes"].values():
                if voice is None:
                    continue
                for path, digest in zip(voice.references, hashes, strict=True):
                    if path in previous.admitted:
                        selected.admitted[path] = previous.admitted[path]
                    if digest in previous.normalized:
                        selected.normalized[digest] = previous.normalized[digest]
        return selected

    def admit(
        self, voice: CharacterVoice, path: Path, digest: str, character: str
    ) -> bytes | None:
        signature = reusable_file_signature(path)
        if signature is not None and self.admitted.get(path) == (signature, digest):
            return None
        payload = _read_reference(voice, path, digest, character)
        if signature is not None:
            self.admitted[path] = signature, digest
        return payload


@dataclass
class _RecordingScan:
    """Only keep the last selection's decisions, never entire historical queues."""

    revision: tuple[object, ...]
    checked: frozenset[str]
    available: frozenset[str] = frozenset()
    allowed: frozenset[str] = frozenset()
    compatible: tuple[str, ...] = ()
    remaining: VoiceGenerationQueue | None = None
    characters: dict[str, str] = field(default_factory=dict)
    voices: CharacterVoiceRegistry | None = None
    recordings: _ReusableRecordings = field(default_factory=dict)
    controls: dict[str, object] = field(default_factory=dict)


@dataclass
class _RecordingHistory:
    model: str | None
    profile: str | None
    active_voices: CharacterVoiceRegistry | None = None
    identities: dict[str, QueueItemReuseIdentity] | None = None
    sources: dict[Path, _RecordingScan] = field(default_factory=dict)
    previous_queue: tuple[str, VoiceGenerationQueue] | None = None
    validated: ValidatedRecordings | None = None
    state_revision: tuple[object, ...] | None = None

    def remember(
        self,
        queue: VoiceGenerationQueue,
        items: StateItems,
        revision: tuple[object, ...] | None,
    ) -> None:
        self.validated = ValidatedRecordings(
            {item.queue_id: item for item in queue.items}, items
        )
        self.state_revision = revision

    def current_items(
        self, output: Path, revision: tuple[object, ...] | None
    ) -> StateItems | None:
        if (
            revision is None
            or revision != self.state_revision
            or self.validated is None
        ):
            return None
        items = self.validated.items
        validate_recording_locations(output, items.items())
        return items


@dataclass(frozen=True)
class _PreparedDialogue:
    job: PregenerationJob
    effective: EffectiveVoiceRoutes
    backend: str
    context: _FishGenerationContext | None
    prepared: PregenerationInput
    queue: VoiceGenerationQueue
    references: _InputReferences
    context_version: int
    effect_line_ids: frozenset[str]
    input_before_effects: str | None
    history: _RecordingHistory
    playback: SequencePreparation
    pending_plan: VoicePlan | None = None

    def matches(
        self,
        job: PregenerationJob,
        effective: EffectiveVoiceRoutes,
        backend: str,
        effect_line_ids: frozenset[str],
    ) -> bool:
        # A voice's samples and transcript live in the manifest. The queue only
        # names roles. A split role can, however, change the projected story.
        return (
            self.job.job_id == job.job_id
            and self.job.game_id == job.game_id
            and self.job.story_index_sha256 == job.story_index_sha256
            and self.job.selected_line_ids == job.selected_line_ids
            and self.job.created_at == job.created_at
            and self.backend == backend
            and self.context_version == FISH_CONTEXT_VERSION
            and self.effect_line_ids == effect_line_ids
            and self.effective["line_voice_characters"]
            == effective["line_voice_characters"]
            and self.effective["routes"].keys() == effective["routes"].keys()
            and self.effective["narrator_roles"] == effective["narrator_roles"]
            and self.effective["anecdote_speech_version"]
            == effective["anecdote_speech_version"]
        )


class PregenerationInputStore:
    def __init__(self, job_store: PregenerationJobStore) -> None:
        self.job_store = job_store
        self._previous: _PreparedDialogue | None = None

    def sequence_preparation(self, prepared: PregenerationInput) -> SequencePreparation:
        previous = self._previous
        if previous is not None and previous.prepared == prepared:
            return previous.playback
        return SequencePreparation(cache_root=self.job_store.root / "synthesis-cache")

    def resume_snapshot(
        self,
        prepared: PregenerationInput,
        *,
        cancellation: _Cancellation | None = None,
        projection: StoryIndexDocument | None = None,
    ) -> tuple[VoiceGenerationQueue, StateItems] | None:
        """Share one preparation with its forecast while both files are current."""
        previous = self._previous
        if previous is None or previous.prepared != prepared:
            return None
        if projection is not None:
            previous.playback.use_projection(prepared.story_index_sha256, projection)
        try:
            if sha256_file(prepared.queue) != prepared.queue_sha256:
                return None
        except OSError, ValueError:
            return None
        if previous.pending_plan is not None:
            if previous.history.active_voices is not None:
                _verify_prepared_file(
                    prepared.voice_manifest,
                    prepared.voice_manifest_sha256,
                    "voice manifest",
                )
            selection = _inspect_completed_audio(
                prepared,
                previous.queue,
                previous.pending_plan,
                self.job_store,
                previous.history,
                cancellation,
                projection=projection,
            )
            # Only the forecast consumes these records. Their WAV paths still
            # belong to the original outputs until generation is requested.
            return previous.queue, selection.forecast()
        state = generation_state_path(prepared.output_directory)
        if not state.exists():
            return previous.queue, {}
        items = previous.history.current_items(
            prepared.output_directory, _resume_revision(state)
        )
        if items is None:
            return None
        return previous.queue, items

    def prepare_output(
        self, prepared: PregenerationInput, *, cancellation: _Cancellation | None = None
    ) -> None:
        """Publish only the chosen output, using the latest generator and review decisions."""
        previous = self._previous
        if previous is None or previous.prepared != prepared:
            raise PregenerationQueueError(
                "The selected voices changed before generation"
            )
        if previous.pending_plan is None:
            return
        _raise_if_cancelled(cancellation)
        prepared.verify_files()
        require_registered_output(prepared.output_directory)
        _reuse_completed_audio(
            prepared,
            previous.queue,
            previous.pending_plan,
            self.job_store,
            previous.history,
            previous.job.created_at,
            cancellation=cancellation,
        )
        if self._previous is previous:
            self._previous = replace(previous, pending_plan=None)

    def load_for_review(self, job_id: str, identity: str) -> PregenerationInput:
        if not is_lowercase_sha256(identity):
            raise PregenerationQueueError("Invalid generation input identity")
        directory = (
            self.job_store.directory_for(job_id) / f"generation-input-{identity[:16]}"
        )
        if any(
            path.is_symlink() or path.is_junction()
            for path in (directory, directory.parent)
        ):
            raise PregenerationQueueError("Generation input directory is linked")
        prepared, queue, _manifest = _load_existing(directory, identity, None)
        prepared._queue_cache.queue = queue
        return prepared

    def has_saved_confirmation(self, job: PregenerationJob) -> bool:
        """Hint for showing the voice picker while the exact input is validated."""
        return any(
            self.job_store.directory_for(job.job_id).glob(
                "generation-input-*/voice-confirmation.json"
            )
        )

    def unconfirmed_voice_groups(
        self, job: PregenerationJob, plan: VoicePlan, *, story_ids: Collection[str]
    ) -> frozenset[str] | None:
        if any(
            line_id.startswith(ANECDOTE_LINE_PREFIX)
            for line_id in job.selected_line_ids
        ):
            dialogue, _ = self.job_store._selected_dialogue(job)
            if _anecdote_speech_version(dialogue) is not None:
                # The Narrator used within a line can be absent from the cast groups.
                # Confirm both voices against the exact materialized input.
                return None
        return unconfirmed_voice_groups(
            self.job_store,
            job,
            plan,
            story_ids=story_ids,
        )

    def was_confirmed(self, prepared: PregenerationInput) -> bool:
        """Match explicit voice approval against already validated inputs."""
        if confirmation_matches(prepared.directory, _voice_confirmation(prepared)):
            return True
        previous = self._previous
        if (
            previous is None
            or previous.prepared != prepared
            or previous.input_before_effects is None
        ):
            return False
        identity = previous.input_before_effects
        directory = prepared.directory.with_name(f"generation-input-{identity[:16]}")
        if (
            directory.is_symlink()
            or directory.is_junction()
            or not (directory / "voice-confirmation.json").is_file()
        ):
            return False
        try:
            original, queue, _manifest = _load_existing(
                directory, identity, previous.effective, previous.context
            )
        except PregenerationQueueError:
            return False
        if not confirmation_matches(directory, _voice_confirmation(original)):
            return False
        expected = _voice_confirmation(prepared)
        expected.update(identity=identity, queue_sha256=original.queue_sha256)
        return (
            _voice_confirmation(original) == expected
            and original.fish_context_plan_sha256 == prepared.fish_context_plan_sha256
            and original.narrator_fallback_roles == prepared.narrator_fallback_roles
            and tuple(
                item
                for item in queue.items
                if item.line_id not in previous.effect_line_ids
            )
            == previous.queue.items
        )

    def confirm(self, prepared: PregenerationInput) -> None:
        """Persist explicit approval separately from immutable input metadata."""
        if not confirmation_matches(prepared.directory, _voice_confirmation(prepared)):
            write_versioned_json(
                prepared.directory / "voice-confirmation.json",
                1,
                _voice_confirmation(prepared),
            )

    def materialize(
        self,
        job: PregenerationJob,
        plan: VoicePlan,
        *,
        cancellation: _Cancellation | None = None,
        defer_recordings: bool = False,
    ) -> PregenerationInput:
        """Publish immutable inputs. The voice picker can forecast audio before committing it."""
        _validate_plan_for_job(job, plan)
        dialogue, registry = self._load_materialize_sources(job, plan, cancellation)
        phase_started, cpu_started = perf_counter(), process_time()
        story, selected = dialogue.story, dialogue.selected
        effect_line_ids = dialogue.effect_line_ids
        prior = self._previous
        effective = _effective_voice_routes(
            plan, registry, anecdote_speech_version=_anecdote_speech_version(dialogue)
        )
        references = _InputReferences.for_routes(
            effective, prior.references if prior else None
        )
        if prior is not None and not prior.matches(
            job, effective, plan.synthesis_backend, effect_line_ids
        ):
            prior = None
        # A cancelled playback worker may still be running for the prior input.
        playback = (
            replace(prior.playback)
            if prior
            else SequencePreparation(cache_root=self.job_store.root / "synthesis-cache")
        )
        context = None
        projection = None
        if plan.synthesis_backend == "fish-s2-pro":
            # Keep audio event tags even when the model takes only spoken text.
            if not fish_supports_scene_instructions(plan.synthesis_model):
                context = _FishGenerationContext({})
            else:
                context, projection = _prepare_fish_generation_context(
                    self.job_store.directory_for(job.job_id),
                    story,
                    selected,
                    effective,
                    cancellation,
                    game_id=job.game_id,
                    playback=playback,
                    previous=prior.context if prior else None,
                )
            # Keep the existing input unless the text sent to Fish has changed.
            if any(
                fish_literal_text(row.text) != row.text for row in dialogue.to_voice
            ):
                context = replace(context, audio_events=FISH_AUDIO_EVENTS_VERSION)
            if context.sequence is not None:
                playback.sequence = context.sequence
            if prior is not None and context != prior.context:
                prior = None

        def finish(
            result: PregenerationInput,
            queue: VoiceGenerationQueue,
            active_voices: CharacterVoiceRegistry | None = None,
        ) -> PregenerationInput:
            result._queue_cache.queue = queue
            history = _RecordingHistory(
                plan.recording_model, plan.synthesis_profile, active_voices
            )
            if (
                prior is not None
                and prior.history.model == history.model
                and prior.history.profile == history.profile
                and prior.prepared.story_index_sha256 == result.story_index_sha256
                and prior.prepared.source_audio_semantic_evidence_sha256
                == result.source_audio_semantic_evidence_sha256
                and queue.items is prior.queue.items
            ):
                history.identities = prior.history.identities
                history.sources = prior.history.sources.copy()
                history.validated = prior.history.validated
                history.previous_queue = prior.prepared.queue_sha256, prior.queue
            if not defer_recordings:
                _reuse_completed_audio(
                    result,
                    queue,
                    plan,
                    self.job_store,
                    history,
                    job.created_at,
                    cancellation=cancellation,
                )
            if (
                projection is not None
                and projection.story_index_sha256 == result.story_index_sha256
            ):
                playback.use_projection(result.story_index_sha256, projection.document)
            self._previous = _PreparedDialogue(
                job,
                effective,
                plan.synthesis_backend,
                context,
                result,
                queue,
                references,
                FISH_CONTEXT_VERSION,
                effect_line_ids,
                input_before_effects,
                history,
                playback,
                plan if defer_recordings else None,
            )
            return result

        effects_sha256 = (
            canonical_document_sha256(sorted(effect_line_ids))
            if effect_line_ids
            else None
        )
        identity = _generation_input_identity(
            job,
            plan,
            fish_context=context,
            extra_narrator_sha256=effective["extra_narrator_sha256"],
            anecdote_speech_version=effective["anecdote_speech_version"],
            story_effects_sha256=effects_sha256,
        )
        input_before_effects = (
            _generation_input_identity(
                job,
                plan,
                fish_context=context,
                extra_narrator_sha256=effective["extra_narrator_sha256"],
                anecdote_speech_version=effective["anecdote_speech_version"],
            )
            if effects_sha256 is not None
            else None
        )
        _record_input_phase("identity", phase_started, cpu_started)
        transcripts = {
            character: voice.reference_transcript if voice else None
            for character, (voice, _hashes, _speaker) in effective["routes"].items()
        }
        for isolated_transcripts in (False, True):
            destination = self.job_store.directory_for(job.job_id) / (
                f"generation-input-{identity[:16]}"
            )
            try:
                if self.job_store.catalog.input_staging(destination) is not None:
                    load_generation_input_metadata(destination)
            except (AtomicPublicationError, OSError, ValueError) as error:
                raise PregenerationQueueError(
                    f"Saved offline generation inputs are invalid: {error}"
                ) from error
            if not destination.is_dir():
                break
            phase_started, cpu_started = perf_counter(), process_time()
            result, queue, manifest = _load_existing(
                destination, identity, effective, context, prior
            )
            _record_input_phase("reuse", phase_started, cpu_started, cache_state="disk")
            saved_voices = _active_voices(result, manifest)
            if transcripts == {
                voice.character: voice.reference_transcript
                for voice in saved_voices.unique_voices()
            }:
                for character, (voice, hashes, _speaker) in effective["routes"].items():
                    if voice is not None:
                        for path, digest in zip(voice.references, hashes, strict=True):
                            references.admit(voice, path, digest, character)
                return finish(result, queue, saved_voices)
            if isolated_transcripts:
                raise PregenerationQueueError(
                    "Saved offline generation input voice transcripts changed"
                )
            # Old inputs omitted transcripts from their identity; keep them immutable.
            identity = canonical_document_sha256(
                {"legacy_identity": identity, "reference_transcripts": transcripts}
            )
        root = destination.parent
        root.mkdir(parents=True, exist_ok=True)
        try:
            with staged_directory(root, prefix=".generation-input-") as staging:
                story_path = staging / "story-index.jsonl"
                voice_path = staging / "voice-manifest.json"
                queue_path = staging / "queue.jsonl"
                projected = prior.prepared if prior is not None else projection
                if projected is None:
                    projected = _write_projected_story(
                        staging,
                        story_path,
                        story,
                        selected,
                        effective,
                        game_id=job.game_id,
                    )
                    projection = projected
                else:
                    _copy_projected_story(story, projected, staging)
                evidence_digest = projected.source_audio_semantic_evidence_sha256
                semantic_evidence = (
                    staging / "source-audio-semantic-evidence.json"
                    if evidence_digest is not None
                    else None
                )
                if context is not None and context.plan_payload is not None:
                    (staging / "live-sequence.json").write_bytes(context.plan_payload)
                _raise_if_cancelled(cancellation)
                phase_started, cpu_started = perf_counter(), process_time()
                voices = _write_effective_voices(staging, effective, references)
                write_voice_manifest(
                    voice_path,
                    {"version": 2, "voices": voices},
                )
                _record_input_phase(
                    "voice-copy",
                    phase_started,
                    cpu_started,
                    files_examined=sum(
                        len(value[1]) for value in effective["routes"].values()
                    ),
                    bytes_examined=sum(
                        _file_size(path)
                        for voice, _hashes, _speaker in effective["routes"].values()
                        if voice is not None
                        for path in voice.references
                    ),
                )
                phase_started, cpu_started = perf_counter(), process_time()
                if prior is not None:
                    queue, queue_digest = _rebind_queue(
                        prior, queue_path, destination, voice_path, voices
                    )
                    projection_ids = prior.prepared.audio_event_projection_queue_ids
                    omission_ids = prior.prepared.audio_event_omission_queue_ids
                    ready_items = prior.prepared.ready_items
                else:
                    assert projection is not None
                    queue_plan = inspect_generation_queue(
                        story_path,
                        voice_path,
                        story_snapshot=(
                            projection.document,
                            projection.story_index_sha256,
                        ),
                        backend=plan.synthesis_backend,
                        model_name=plan.synthesis_model,
                        unknown_action="resolve_audio",
                        generated_at=job.created_at,
                    )
                    if context is not None:
                        queue_plan = replace(
                            queue_plan,
                            items=tuple(
                                {
                                    **item,
                                    **(
                                        {
                                            FISH_CONTEXT_INSTRUCTION_FIELD: context.instructions[
                                                str(item["line_id"])
                                            ]
                                        }
                                        if item["line_id"] in context.instructions
                                        else {}
                                    ),
                                }
                                for item in queue_plan.items
                            ),
                        )
                    queue_plan.metadata.update(
                        source_story_index=str(destination / story_path.name),
                        source_voice_manifest=str(destination / voice_path.name),
                    )
                    publish_generation_queue(queue_plan, queue_path)
                    queue, queue_digest = load_stable_generation_queue(queue_path)
                    projection_ids, omission_ids, ready_items = (
                        _generation_queue_routes(
                            queue, effective, backend=plan.synthesis_backend
                        )
                    )
                _record_input_phase(
                    "queue-build",
                    phase_started,
                    cpu_started,
                    files_examined=3,
                    bytes_examined=_file_size(story_path)
                    + _file_size(voice_path)
                    + _file_size(queue_path),
                )
                _raise_if_cancelled(cancellation)
                phase_started, cpu_started = perf_counter(), process_time()
                story_digest = projected.story_index_sha256
                _verify_prepared_file(queue_path, queue_digest, "generation queue")
                _verify_prepared_file(story_path, story_digest, "story index")
                voice_digest = str(queue.metadata["source_voice_manifest_sha256"])
                _verify_prepared_file(voice_path, voice_digest, "voice manifest")
                if evidence_digest is not None:
                    assert semantic_evidence is not None
                    _verify_prepared_file(
                        semantic_evidence,
                        evidence_digest,
                        "source-audio semantic evidence",
                    )
                # The prompts and graph were admitted together. Check the actual
                # staging files against that snapshot before publishing them.
                if (
                    context is not None
                    and context.sequence is not None
                    and (
                        context.story_sha256 != story_digest
                        or context.plan_sha256
                        != sha256_file(staging / "live-sequence.json")
                    )
                ):
                    raise PregenerationQueueError("Fish scene context changed")
                document: dict[str, object] = {
                    "schema_version": generation_input_schema_version,
                    "identity": identity,
                    "job_id": job.job_id,
                    "source_story_index_sha256": job.story_index_sha256,
                    **(
                        {"story_effects_sha256": effects_sha256}
                        if effects_sha256 is not None
                        else {}
                    ),
                    "voice_plan_controls_sha256": plan.synthesis_controls_sha256,
                    "voice_groups": voice_groups(plan),
                    **(
                        {"extra_narrator_sha256": effective["extra_narrator_sha256"]}
                        if effective["extra_narrator_sha256"] is not None
                        else {}
                    ),
                    **(
                        {
                            "anecdote_speech_version": effective[
                                "anecdote_speech_version"
                            ]
                        }
                        if effective["anecdote_speech_version"] is not None
                        else {}
                    ),
                    "story_index_sha256": story_digest,
                    "voice_manifest_sha256": voice_digest,
                    "queue_sha256": queue_digest,
                    "queue_items": len(queue.items),
                    "ready_items": ready_items,
                    "narrator_fallback_roles": list(effective["narrator_roles"]),
                    "audio_event_projection_queue_ids": list(projection_ids),
                    "audio_event_omission_queue_ids": list(omission_ids),
                    **(
                        {
                            "fish_audio_events": context.audio_events,
                            "fish_context_version": FISH_CONTEXT_VERSION,
                            "fish_context_sha256": context.sha256,
                            "fish_context_plan_sha256": context.plan_sha256,
                        }
                        if plan.synthesis_backend == "fish-s2-pro"
                        and context is not None
                        else {}
                    ),
                    "source_audio_semantic_evidence_sha256": evidence_digest,
                }
                if _publish_input(
                    self.job_store.catalog, job.job_id, document, staging, destination
                ):
                    queue = replace(
                        queue, path=(destination / queue_path.name).resolve()
                    )
                    result = PregenerationInput(
                        identity=identity,
                        directory=destination,
                        story_index=destination / story_path.name,
                        voice_manifest=destination / voice_path.name,
                        queue=destination / queue_path.name,
                        queue_sha256=str(document["queue_sha256"]),
                        queue_items=len(queue.items),
                        ready_items=ready_items,
                        narrator_fallback_roles=effective["narrator_roles"],
                        story_index_sha256=str(document["story_index_sha256"]),
                        voice_manifest_sha256=str(document["voice_manifest_sha256"]),
                        source_audio_semantic_evidence_sha256=evidence_digest,
                        source_audio_semantic_evidence=destination
                        / semantic_evidence.name
                        if semantic_evidence
                        else None,
                        audio_event_projection_queue_ids=projection_ids,
                        audio_event_omission_queue_ids=omission_ids,
                        fish_context_plan_sha256=context.plan_sha256
                        if context
                        else None,
                        story_effects_sha256=effects_sha256,
                    )
                else:
                    # Another publisher won the race. Its actual files are authoritative.
                    result, queue, _manifest = _load_existing(
                        destination, identity, effective, context, prior
                    )
                finish(result, queue)
                _record_input_phase(
                    "publish",
                    phase_started,
                    cpu_started,
                    files_examined=3,
                    bytes_examined=sum(
                        _file_size(destination / name)
                        for name in (
                            "story-index.jsonl",
                            "voice-manifest.json",
                            "queue.jsonl",
                        )
                    ),
                )
                return result
        except (
            AtomicPublicationError,
            BulkGenerationError,
            GenerationQueueBuildError,
            OSError,
            SourceAudioSemanticEvidenceError,
            StoryIndexError,
            VoiceManifestError,
            ValueError,
        ) as error:
            raise PregenerationQueueError(
                f"Unable to prepare offline generation inputs: {error}"
            ) from error

    def reuse_approved_recordings(
        self,
        prepared: PregenerationInput,
        *,
        line_ids: frozenset[str],
        cancellation: _Cancellation | None = None,
    ) -> frozenset[str]:
        """Repair selected saved failures using their original synthesis settings."""
        _raise_if_cancelled(cancellation)
        if not line_ids:
            return frozenset()
        prepared.verify_files()
        queue = prepared.checked_queue()
        # The editable plan can have changed since this pack was published.
        history = _RecordingHistory(None, None)
        selected = _inspect_completed_audio(
            prepared,
            queue,
            None,
            self.job_store,
            history,
            cancellation,
            line_ids=line_ids,
        )
        if not selected.recordings:
            return frozenset()
        return _publish_reused_recordings(
            prepared, queue, selected, history, cancellation=cancellation
        )

    def _load_materialize_sources(
        self,
        job: PregenerationJob,
        plan: VoicePlan,
        cancellation: _Cancellation | None,
    ) -> tuple[_PreparationDialogue, CharacterVoiceRegistry]:
        _raise_if_cancelled(cancellation)
        phase_started, cpu_started = perf_counter(), process_time()
        try:
            dialogue, reused = self.job_store._selected_dialogue(job)
        except (OSError, StoryIndexError, ValueError) as error:
            raise PregenerationQueueError(
                f"Unable to read selected dialogue: {error}"
            ) from error
        registry = _load_source_registry(plan)
        _record_input_phase(
            "load",
            phase_started,
            cpu_started,
            cache_state="memory" if reused else "miss",
            files_examined=int(not reused) + int(bool(plan.voice_manifest)),
            bytes_examined=(0 if reused else _file_size(job.story_index))
            + _file_size(plan.voice_manifest),
        )
        return dialogue, registry


def _voice_confirmation(prepared: PregenerationInput) -> dict[str, object]:
    return {
        "schema_version": 1,
        "confirmed": True,
        "identity": prepared.identity,
        "story_index_sha256": prepared.story_index_sha256,
        "voice_manifest_sha256": prepared.voice_manifest_sha256,
        "queue_sha256": prepared.queue_sha256,
        "source_audio_semantic_evidence_sha256": (
            prepared.source_audio_semantic_evidence_sha256
        ),
    }


def _validate_plan_for_job(job: PregenerationJob, plan: VoicePlan) -> None:
    if not isinstance(plan, VoicePlan) or plan.job_id != job.job_id:
        raise PregenerationQueueError("Voice plan does not belong to this preparation")
    if plan.story_index_sha256 != job.story_index_sha256:
        raise PregenerationQueueError("Voice plan dialogue identity changed")


def _may_have_saved_recordings(
    job_store: PregenerationJobStore,
    directory: Path,
    state: Path,
    document: dict[str, object],
    current: dict[str, VoiceGenerationQueueItem],
) -> bool:
    index = RecordingIndex(job_store.catalog.path.parent)
    if not index.path.exists() and not index.path.is_symlink():
        return True
    generation_state_file(state)
    validate_database_path(state)
    paths = (directory / "queue.jsonl", state)
    before = tuple(_recording_fingerprint(path) for path in paths)
    source = (
        sha256_file(paths[0]),
        sha256_file(state),
        canonical_document_sha256(document),
    )
    indexed = index.load(
        directory, source, {item.line_id: item.text_sha256 for item in current.values()}
    )
    validate_database_path(state)
    if tuple(_recording_fingerprint(path) for path in paths) != before:
        raise PregenerationQueueError("Saved generation state changed while inspected")
    return indexed is None or bool(indexed[0] or indexed[1])


def _recording_fingerprint(path: Path) -> tuple[int, ...]:
    info = path.stat(follow_symlinks=False)
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _admitted_bytes(path: Path, expected: str | None) -> bytes:
    payload = read_regular_bytes(path)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise PregenerationQueueError(f"Prepared {path.name} changed")
    return payload


@dataclass(frozen=True)
class _StoryProjection:
    """Carry one projection between staging directories for this preparation only."""

    document: StoryIndexDocument
    payload: bytes
    evidence: bytes | None

    @cached_property
    def story_index_sha256(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()

    @property
    def source_audio_semantic_evidence_sha256(self) -> str | None:
        binding = self.document.metadata.get("source_audio_semantics")
        return str(binding["evidence_sha256"]) if isinstance(binding, dict) else None


def _copy_projected_story(
    story: StoryIndexDocument,
    prepared: PregenerationInput | _StoryProjection,
    staging: Path,
) -> None:
    binding = story.metadata.get("source_audio_semantics")
    if isinstance(binding, dict):
        source = story.path.parent / "source-audio-semantic-evidence.json"
        if sha256_file(source) != binding.get("evidence_sha256"):
            raise PregenerationQueueError(
                "Selected source-audio semantic evidence changed"
            )
    if isinstance(prepared, _StoryProjection):
        payload, evidence = prepared.payload, prepared.evidence
    else:
        payload = _admitted_bytes(prepared.story_index, prepared.story_index_sha256)
        path = prepared.source_audio_semantic_evidence
        evidence = (
            _admitted_bytes(path, prepared.source_audio_semantic_evidence_sha256)
            if path is not None
            else None
        )
    (staging / "story-index.jsonl").write_bytes(payload)
    if evidence is not None:
        (staging / "source-audio-semantic-evidence.json").write_bytes(evidence)


def _queue_header(metadata: dict[str, object]) -> bytes:
    return json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()


def _queue_header_end(payload: bytes) -> int:
    # Match the full reader's universal newlines, preserving the separator.
    separator = re.search(rb"[\r\n]", payload)
    return separator.start() if separator else len(payload)


def _load_input_queue(
    path: Path,
    document: dict[str, object],
    previous: tuple[str, VoiceGenerationQueue] | None,
) -> tuple[VoiceGenerationQueue, str]:
    expected = _required_text(document.get("queue_sha256"), "queue SHA-256")
    if previous is None:
        queue, digest = load_stable_generation_queue(path)
        if digest != expected:
            raise ValueError("queue changed")
        return queue, digest
    digest, queue = previous
    if digest == expected:
        if sha256_file(path) != expected:
            raise ValueError("queue changed")
        return replace(queue, path=path.resolve()), digest
    payload = read_regular_bytes(path)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("queue changed")
    rebound = _reuse_queue_rows(payload, path, document, queue, digest)
    if rebound is None:
        rebound = load_generation_queue_snapshot(path, payload)
    return rebound, expected


def _reuse_queue_rows(
    payload: bytes,
    path: Path,
    document: dict[str, object],
    previous: VoiceGenerationQueue,
    previous_sha256: str,
) -> VoiceGenerationQueue | None:
    """Prove the destination rows against the last admitted queue, including its header."""
    # Legacy queues can omit the entire story binding. A new source path
    # requires a source hash that the previous reader already validated.
    if previous.metadata.get("source_story_index_sha256") is None:
        return None
    end = _queue_header_end(payload)
    header = json.loads(payload[:end].decode("utf-8"))
    if not isinstance(header, dict):
        return None
    # Only source bindings may vary. Compare the encoded header so that e.g.
    # true cannot pass for schema version 1. Older encodings use the full reader.
    metadata = previous.metadata.copy()
    for key in ("source_story_index", "source_voice_manifest"):
        value = header.get(key)
        if not isinstance(value, str) or not value.strip():
            return None
        metadata[key] = value
    entries = header.get("source_voice_manifest_entries_sha256")
    if not is_lowercase_sha256(entries):
        return None
    metadata["source_voice_manifest_entries_sha256"] = entries
    metadata["source_voice_manifest_sha256"] = document.get("voice_manifest_sha256")
    if _queue_header(metadata) != payload[:end]:
        return None
    # Reconstruct the old digest without rereading the old file or retaining
    # another copy of the dialogue. Even a single changed row forces a full load.
    original = hashlib.sha256(_queue_header(previous.metadata))
    original.update(memoryview(payload)[end:])
    if original.hexdigest() != previous_sha256:
        return None
    return VoiceGenerationQueue(path.resolve(), metadata, previous.items)


def _rebind_queue(
    previous: _PreparedDialogue,
    queue_path: Path,
    destination: Path,
    voice_path: Path,
    voices: list[dict[str, object]],
) -> tuple[VoiceGenerationQueue, str]:
    """Keep the exact admitted JSONL rows. Only the source binding changes."""
    prepared = previous.prepared
    payload = _admitted_bytes(prepared.queue, prepared.queue_sha256)
    entries = validate_voice_manifest({"version": 2, "voices": voices})
    metadata = {
        **previous.queue.metadata,
        **voice_queue_metadata(tuple(entries), voice_path),
        "source_story_index": str(destination / prepared.story_index.name),
        "source_story_index_sha256": prepared.story_index_sha256,
        "source_voice_manifest": str(destination / voice_path.name),
    }
    header = _queue_header(metadata)
    rows = memoryview(payload)[_queue_header_end(payload) :]
    with queue_path.open("wb") as stream:
        stream.write(header)
        stream.write(rows)
    digest = hashlib.sha256(header)
    digest.update(rows)
    return VoiceGenerationQueue(
        queue_path, metadata, previous.queue.items
    ), digest.hexdigest()


def _write_projected_story(
    staging: Path,
    story_path: Path,
    story: StoryIndexDocument,
    selected: Sequence[StoryIndexRecord],
    effective: EffectiveVoiceRoutes,
    *,
    game_id: str | None,
) -> _StoryProjection:
    phase_started, cpu_started = perf_counter(), process_time()
    routed_records = _routed_story_records(
        selected,
        effective["line_voice_characters"],
    )
    story_metadata, selected_records, semantic_evidence = (
        project_source_audio_semantics(
            story,
            routed_records,
            staging,
        )
    )
    story_metadata = dict(story_metadata)
    story_metadata.pop("selection_origin", None)
    if pack_supplies_audio_policy(story_metadata, game_id):
        # Only the private generation input is detached from its pack.
        story_metadata["game_id"] = game_id
    story_metadata["line_count"] = len(selected_records)
    write_story_index(story_path, story_metadata, selected_records)
    # Parse the captured bytes exactly once. The publisher reads a file, so a
    # replacement between writing and capture must not change the selected text.
    payload = read_regular_bytes(story_path)
    projection = load_story_index_snapshot(story_path, payload)
    if projection.metadata != story_metadata or any(
        line.document != selected_record
        for line, selected_record in zip(
            projection.records, selected_records, strict=True
        )
    ):
        raise PregenerationQueueError("Projected story changed during preparation")
    evidence = None
    if semantic_evidence is not None:
        evidence = read_regular_bytes(semantic_evidence)
        load_source_audio_semantic_evidence(
            semantic_evidence, projection, payload=evidence
        )
    _record_input_phase(
        "story-projection",
        phase_started,
        cpu_started,
        files_examined=1 + (1 if semantic_evidence is not None else 0),
        bytes_examined=len(payload) + len(evidence or b""),
    )
    return _StoryProjection(projection, payload, evidence)


def _fish_context_snapshot(
    plan_path: Path,
    story_path: Path,
    expected_sha256: str | None = None,
    *,
    apply_context_policy: bool = True,
    projection: _StoryProjection | None = None,
) -> _FishGenerationContext:
    plan_payload = read_regular_bytes(plan_path)
    digest = hashlib.sha256(plan_payload).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise PregenerationQueueError("Prepared Fish sequence changed")
    story_payload = (
        projection.payload if projection is not None else read_regular_bytes(story_path)
    )
    sequence = load_live_sequence_snapshot(
        plan_path, story_path, plan_payload, story_payload
    )
    instructions = {}
    if apply_context_policy:
        story = (
            projection.document
            if projection is not None
            else load_story_index_snapshot(story_path, story_payload)
        )
        instructions = fish_context_instructions(sequence, story.records)
    return _FishGenerationContext(
        instructions, plan_payload, SequenceSnapshot.from_plan(digest, sequence)
    )


def _check_fish_file(path: Path, payload: bytes, label: str) -> None:
    try:
        if read_regular_bytes(path) != payload:
            raise PregenerationQueueError(f"Prepared Fish {label} changed")
    except (OSError, ValueError) as error:
        raise PregenerationQueueError(
            f"Prepared Fish {label} is unavailable"
        ) from error


def _prepare_fish_generation_context(
    root: Path,
    story: StoryIndexDocument,
    selected: Sequence[StoryIndexRecord],
    effective: EffectiveVoiceRoutes,
    cancellation: _Cancellation | None,
    *,
    playback: SequencePreparation,
    game_id: str | None,
    previous: _FishGenerationContext | None = None,
) -> tuple[_FishGenerationContext, _StoryProjection | None]:
    """Retry unavailable sequence preparation, reusing verified immutable plans."""
    root.mkdir(parents=True, exist_ok=True)
    source_bundle = story.metadata.get("source_bundle")
    source_sha256 = None
    source = None
    if isinstance(source_bundle, str) and source_bundle.strip():
        source = Path(source_bundle).expanduser()
        try:
            source_sha256 = playback.source_digest(source)
        except PreparedSequenceError as error:
            if error.reason == SequenceUnavailableReason.INCOMPATIBLE_SOURCE:
                raise PregenerationQueueError(str(error)) from error
    if (
        previous is not None
        and previous.plan_payload is not None
        and (source_sha256 is None or previous.source_sha256 == source_sha256)
    ):
        return previous, None
    saved: list[tuple[Path, dict[str, object]]] = []
    for candidate in sorted(root.glob("generation-input-*")):
        try:
            document = load_generation_input_metadata(candidate)
        except OSError, ValueError:
            continue
        if document.get("fish_context_plan_sha256") is not None:
            saved.append((candidate, document))
    if not saved and source_sha256 is None:
        return _FishGenerationContext({}), None
    with staged_directory(root, prefix=".fish-context-") as staging:
        story_path = staging / "story-index.jsonl"
        projection = _write_projected_story(
            staging, story_path, story, selected, effective, game_id=game_id
        )
        for directory, document in saved:
            if document.get("story_index_sha256") != projection.story_index_sha256:
                continue
            expected = document.get("fish_context_plan_sha256")
            if not isinstance(expected, str) or not is_lowercase_sha256(expected):
                raise PregenerationQueueError(
                    "Prepared Fish sequence identity is invalid"
                )
            context = _fish_context_snapshot(
                directory / "live-sequence.json",
                story_path,
                expected,
                projection=projection,
            )
            if source_sha256 is None or context.source_sha256 == source_sha256:
                return context, projection
        if source_sha256 is None or source is None:
            return _FishGenerationContext({}), projection
        plan_path = staging / "live-sequence.json"
        try:
            staged = stage_context_sequence(
                projection.document,
                source_sha256,
                plan_path,
                cancellation=cancellation,
                cache_root=playback.cache_root,
                story_sha256=projection.story_index_sha256,
            )
        except PreparedSequenceCancelled as error:
            raise PregenerationQueueCancelled(str(error)) from error
        except PreparedSequenceError as error:
            if error.reason == SequenceUnavailableReason.INCOMPATIBLE_SOURCE:
                raise PregenerationQueueError(str(error)) from error
            staged = None
        _raise_if_cancelled(cancellation)
        try:
            if playback.source_digest(source) != source_sha256:
                raise PregenerationQueueError(
                    "Fish scene source changed during preparation"
                )
        except PreparedSequenceError as error:
            raise PregenerationQueueError(str(error)) from error
        _check_fish_file(story_path, projection.payload, "story")
        if staged is None:
            return _FishGenerationContext({}), projection
        if staged.snapshot.story_sha256 != projection.story_index_sha256:
            raise PregenerationQueueError("Prepared Fish story changed")
        _check_fish_file(plan_path, staged.payload, "sequence")
        instructions = fish_context_instructions(
            staged.plan, projection.document.records
        )
        return _FishGenerationContext(
            instructions, staged.payload, staged.snapshot
        ), projection


@dataclass(frozen=True)
class _RecordingReuse:
    existing: StateItems | None
    recordings: _ReusableRecordings
    controls: dict[str, object]
    line_ids: frozenset[str] | None = None

    def forecast(self) -> StateItems:
        return (self.existing or {}) | {
            key: result for key, (_source, result) in self.recordings.items()
        }


def _inspect_completed_audio(
    current: PregenerationInput,
    queue: VoiceGenerationQueue,
    plan: VoicePlan | None,
    job_store: PregenerationJobStore,
    history: _RecordingHistory,
    cancellation: _Cancellation | None,
    *,
    projection: StoryIndexDocument | None = None,
    line_ids: frozenset[str] | None = None,
) -> _RecordingReuse:
    """Select reusable takes without creating or changing any output."""
    state_path = generation_state_path(current.output_directory)
    queue_sha256 = current.queue_sha256
    existing = None
    if state_path.exists():
        revision = _resume_revision(state_path)
        existing = history.current_items(current.output_directory, revision)
        if existing is None:
            state = load_generation_state_from_snapshot(
                state_path,
                queue,
                queue_sha256,
                selected_line_ids=line_ids,
                validate_files=False,
                validated_recordings=history.validated,
            )
            existing = generation_state_items(state)
            for key in current.audio_event_omission_queue_ids:
                if key in existing:
                    _check_saved_omission(current, key, existing[key])
            if state.get("active") is not None:
                return _RecordingReuse(existing, {}, {})
            if line_ids is None:
                history.remember(queue, existing, revision)
    recordings, controls = _select_reusable_recordings(
        current,
        plan,
        job_store,
        queue,
        existing or {},
        history,
        cancellation,
        projection=projection,
        line_ids=line_ids,
    )
    return _RecordingReuse(existing, recordings, controls, line_ids)


def _reuse_completed_audio(
    current: PregenerationInput,
    queue: VoiceGenerationQueue,
    plan: VoicePlan,
    job_store: PregenerationJobStore,
    history: _RecordingHistory,
    decided_at: str,
    *,
    cancellation: _Cancellation | None = None,
) -> None:
    """Refresh mutable sources before publishing the chosen recordings."""
    selected = _inspect_completed_audio(
        current, queue, plan, job_store, history, cancellation
    )
    _raise_if_cancelled(cancellation)
    if selected.recordings:
        _publish_reused_recordings(
            current,
            queue,
            selected,
            history,
            decided_at=decided_at,
            cancellation=cancellation,
        )
        if selected.existing is None:
            return
    elif selected.existing is not None and all(
        key in selected.existing for key in current.audio_event_omission_queue_ids
    ):
        return
    _initialize_audio_event_omissions(current, queue, decided_at=decided_at)


def _generation_controls_match(
    document: Mapping[str, object], plan: VoicePlan, *, model: str | None = None
) -> bool:
    if model is None:
        model = plan.recording_model
    return (
        document.get("provider") == plan.synthesis_backend
        and document.get("generation_profile") == plan.synthesis_profile
        and (model is None or document.get("model") == model)
    )


def _active_voices(
    current: PregenerationInput, manifest: bytes | None = None
) -> CharacterVoiceRegistry:
    try:
        if manifest is None:
            manifest = _admitted_bytes(
                current.voice_manifest, current.voice_manifest_sha256
            )
        return CharacterVoiceRegistry.from_document(
            json.loads(manifest.decode("utf-8")), current.voice_manifest
        )
    except (OSError, ValueError, VoiceManifestError) as error:
        raise PregenerationQueueError(
            f"Invalid prepared voice manifest: {error}"
        ) from error


def _replaceable_failure(result: Mapping[str, object]) -> bool:
    status = generation_item_status(result)
    if status == "failed":
        return result.get("fish_retry_pending") is not True
    fallback = result.get("live_fallback")
    return (
        status == "live_fallback"
        and isinstance(fallback, dict)
        and fallback.get("reason") == LIVE_FALLBACK_AUTOMATIC_RECOVERY_EXHAUSTED
    )


def _approved_replacement(
    previous: Mapping[str, object], candidate: Mapping[str, object]
) -> bool:
    return candidate.get("status") == "approved" and all(
        previous.get(field) is not None and previous[field] == candidate.get(field)
        for field in ("provider", "model", "generation_profile", "voice_character")
    )


def _select_reusable_recordings(
    current: PregenerationInput,
    plan: VoicePlan | None,
    job_store: PregenerationJobStore,
    queue: VoiceGenerationQueue,
    existing: StateItems,
    history: _RecordingHistory,
    cancellation: _Cancellation | None,
    *,
    projection: StoryIndexDocument | None,
    line_ids: frozenset[str] | None,
) -> tuple[_ReusableRecordings, dict[str, object]]:
    pending = {
        item.queue_id: item
        for item in queue.items
        if (line_ids is None or item.line_id in line_ids)
        and (
            _replaceable_failure(existing[item.queue_id])
            if item.queue_id in existing
            else plan is not None
        )
    }
    if not pending:
        return {}, {}
    if history.active_voices is None:
        history.active_voices = _active_voices(current)
    selection = _RecordingSelection(
        current,
        plan,
        job_store,
        queue,
        pending,
        history,
        history.active_voices,
        projection=projection,
    )
    recordings: _ReusableRecordings = {}
    controls: dict[str, object] = {}
    try:
        previous_inputs = job_store.generation_input_directories(
            line_ids={item.line_id for item in pending.values()}
        )
    except PregenerationSetupError as error:
        raise PregenerationQueueError(
            f"Unable to find saved offline audio: {error}"
        ) from error
    current_directory = current.directory.resolve()
    prior_sources, history.sources = history.sources, {}
    for previous in previous_inputs:
        _raise_if_cancelled(cancellation)
        if previous == current_directory or not previous.is_dir():
            continue
        previous_state = generation_state_path(
            previous.with_name(
                previous.name.replace("generation-input-", "generation-output-", 1)
            )
        )
        if not previous_state.is_file():
            continue
        try:
            document = load_generation_input_metadata(previous)
            revision = _recording_revision(previous, previous_state, document)
            saved = prior_sources.get(previous)
            if saved is not None and saved.revision != revision:
                saved = None
            scan, eligible = selection.from_source(
                previous, previous_state, document, revision, saved
            )
            history.sources[previous] = scan
            # Destination failures can change independently of the cached source.
            # Leave them pending until an approved take matches the original run.
            for key in eligible & existing.keys():
                if not _approved_replacement(existing[key], scan.recordings[key][1]):
                    eligible.remove(key)
            if eligible:
                # Preserve source order for the SQLite snapshot used by omissions.
                for key in scan.compatible:
                    if key not in eligible:
                        continue
                    recordings[key] = scan.recordings[key]
                    del pending[key]
                controls.update(scan.controls)
            if not pending:
                break
        except (
            BulkGenerationError,
            OSError,
            ValueError,
            VoiceManifestError,
            SourceAudioSemanticEvidenceError,
            StoryIndexError,
        ) as error:
            raise PregenerationQueueError(
                f"Unable to reuse saved offline audio: {error}"
            ) from error
    return recordings, controls


def _recording_revision(
    directory: Path, state: Path, document: dict[str, object]
) -> tuple[object, ...]:
    files = [
        directory / name
        for name in ("queue.jsonl", "story-index.jsonl", "voice-manifest.json")
    ]
    if document.get("source_audio_semantic_evidence_sha256") is not None:
        files.append(directory / "source-audio-semantic-evidence.json")
    return (
        document,
        *(reusable_file_signature(path) or sha256_file(path) for path in files),
        *_state_revision(state),
    )


def _state_revision(state: Path) -> tuple[object, ...]:
    validate_database_path(state)
    files = [state]
    files.extend(
        sidecar
        for suffix in ("-wal", "-shm", "-journal")
        if (sidecar := state.with_name(state.name + suffix)).exists()
    )
    return tuple(reusable_file_signature(path) or sha256_file(path) for path in files)


def _resume_revision(state: Path) -> tuple[object, ...] | None:
    # Leave an in-progress transaction or disappearing journal to SQLite.
    try:
        revision = _state_revision(state)
    except OSError, ValueError:
        return None
    return revision if len(revision) == 1 else None


@dataclass
class _RecordingSelection:
    """Compare saved takes in catalog order, sharing work across source inputs."""

    current: PregenerationInput
    plan: VoicePlan | None
    job_store: PregenerationJobStore
    queue: VoiceGenerationQueue
    pending: dict[str, VoiceGenerationQueueItem]
    history: _RecordingHistory
    voices: CharacterVoiceRegistry
    projection: StoryIndexDocument | None = None
    voice_identities: dict[str, object] = field(default_factory=dict)
    semantic_cache: _SemanticReuseCache = field(default_factory=dict)

    @cached_property
    def selected(self) -> dict[str, VoiceGenerationQueueItem]:
        return {item.queue_id: item for item in self.queue.items}

    def _source_queue(
        self, previous: Path, document: dict[str, object]
    ) -> tuple[VoiceGenerationQueue, str]:
        candidate = self.history.previous_queue
        if candidate is None or candidate[0] != document.get("queue_sha256"):
            candidate = (
                (self.current.queue_sha256, self.queue)
                if self.current.story_index_sha256 == document.get("story_index_sha256")
                else None
            )
        return _load_input_queue(previous / "queue.jsonl", document, candidate)

    def from_source(
        self,
        previous: Path,
        state: Path,
        document: dict[str, object],
        revision: tuple[object, ...],
        saved: _RecordingScan | None,
    ) -> tuple[_RecordingScan, set[str]]:
        scan = saved or _RecordingScan(revision, frozenset())
        unseen = self.pending.keys() - scan.checked
        if unseen:
            scan = replace(
                scan, checked=scan.checked | unseen, characters=scan.characters.copy()
            )
            self._find_candidates(previous, state, document, scan, unseen)
        matching = self.matching(scan)
        retained = matching.intersection(scan.recordings)
        if retained:
            validate_recording_locations(
                state.parent, ((key, scan.recordings[key][1]) for key in retained)
            )
        needed = matching - retained
        if needed:
            if scan is saved:
                scan = replace(scan, characters=scan.characters.copy())
            self._load_recordings(previous, state, document, scan, needed)
        if (unseen or needed) and revision != _recording_revision(
            previous, state, document
        ):
            raise PregenerationQueueError(
                "Saved recording source changed during inspection"
            )
        # Keep other voices for undo, but offer only the current matches.
        return scan, matching.intersection(scan.recordings)

    def _find_candidates(
        self,
        previous: Path,
        state: Path,
        document: dict[str, object],
        scan: _RecordingScan,
        unseen: set[str],
    ) -> None:
        # A recording must use the requested voice even when it comes from
        # another selection. Check that before opening its queue and story.
        if scan.voices is None and not scan.available:
            if not _may_have_saved_recordings(
                self.job_store,
                previous,
                state,
                document,
                {key: self.pending[key] for key in unseen},
            ):
                return
            scan.available = frozenset(
                recorded_queue_ids(state).intersection(self.selected)
            )
            if not scan.available:
                scan.checked = frozenset(self.selected)
                return
        candidates = unseen.intersection(scan.available)
        if not candidates:
            return
        if scan.voices is None:
            manifest = previous / "voice-manifest.json"
            if sha256_file(manifest) != document.get("voice_manifest_sha256"):
                raise ValueError("Previous voice_manifest changed")
            scan.voices = CharacterVoiceRegistry.from_file(manifest)
        old_roles = document.get("narrator_fallback_roles")
        if not isinstance(old_roles, list):
            raise ValueError("Previous narrator roles are invalid")
        for key in candidates:
            item = self.pending[key]
            requested = synthesis_character_for_line(item.speaker, item.voice_character)
            old = "Narrator" if requested in old_roles else requested
            current = (
                "Narrator"
                if requested in self.current.narrator_fallback_roles
                else requested
            )
            if old == current:
                scan.characters[key] = old

    def _admit_queue(
        self,
        previous: Path,
        document: dict[str, object],
        scan: _RecordingScan,
        needed: set[str],
    ) -> tuple[VoiceGenerationQueue, str] | None:
        old_queue, old_sha256 = self._source_queue(previous, document)
        scan.allowed = frozenset(item.queue_id for item in old_queue.items)
        if any(
            old_queue.metadata.get(field) != self.queue.metadata.get(field)
            for field in ("game", "game_id", "language")
        ) or scan.allowed.isdisjoint(scan.available):
            scan.available = frozenset()
            scan.characters.clear()
            return None
        story_path = previous / "story-index.jsonl"
        story_payload: bytes | StoryIndexDocument
        if (
            self.projection is not None
            and document.get("story_index_sha256") == self.current.story_index_sha256
        ):
            story_digest = sha256_file(story_path)
            story_payload = self.projection
        else:
            story_payload = read_regular_bytes(story_path)
            story_digest = hashlib.sha256(story_payload).hexdigest()
        if story_digest != document.get("story_index_sha256"):
            raise ValueError("Previous story_index changed")
        if self.history.identities is None:
            self.history.identities = _queue_item_reuse_identities(
                self.current.directory,
                self.queue,
                semantic_cache=self.semantic_cache,
                story_snapshot=(self.projection, self.current.story_index_sha256)
                if self.projection is not None
                else None,
            )
        previous_reuse = _queue_item_reuse_identities(
            previous,
            old_queue,
            semantic_cache=self.semantic_cache,
            story_snapshot=(story_payload, story_digest),
        )
        scan.compatible = tuple(
            key
            for key in previous_reuse
            if key in scan.available
            and self.history.identities.get(key) == previous_reuse[key]
        )
        scan.available = frozenset(scan.compatible)
        scan.characters = {
            key: role for key, role in scan.characters.items() if key in scan.available
        }
        # Only keep rows from this selection that may become eligible on
        # another edit. Preserve the exact historical semantic annotations.
        remaining = scan.available - needed
        if remaining:
            scan.remaining = replace(
                old_queue,
                items=tuple(
                    self.selected[item.queue_id]
                    if self.selected[item.queue_id] == item
                    else item
                    for item in old_queue.items
                    if item.queue_id in remaining
                ),
            )
        return old_queue, old_sha256

    def _load_recordings(
        self,
        previous: Path,
        previous_state: Path,
        document: dict[str, object],
        scan: _RecordingScan,
        needed: set[str],
    ) -> None:
        old_queue = None
        if not scan.allowed:
            admitted = self._admit_queue(previous, document, scan, needed)
            if admitted is None:
                return
            old_queue, old_sha256 = admitted
        compatible = needed.intersection(scan.available)
        if not compatible:
            return
        state = read_state(
            previous_state,
            selected_line_ids=frozenset(
                self.pending[queue_id].line_id for queue_id in compatible
            ),
            allowed_queue_ids=scan.allowed,
        )
        old_items = generation_state_items(state)
        if old_queue is None and scan.remaining is not None:
            remaining_queue = scan.remaining
            # Active attempts, waveform ledgers and failures without line IDs
            # can require rows outside the selected state.
            if (
                state.get("active") is None
                and "reviewed_waveform_publication" not in state
                and old_items.keys() <= compatible
            ):
                old_queue = remaining_queue
                old_sha256 = _required_text(document["queue_sha256"], "queue SHA-256")
            remaining_items = tuple(
                item
                for item in remaining_queue.items
                if item.queue_id not in compatible
            )
            scan.remaining = (
                replace(remaining_queue, items=remaining_items)
                if remaining_items
                else None
            )
        eligible = set()
        for key in compatible:
            item = self.pending[key]
            result = old_items.get(key)
            if (
                not isinstance(result, dict)
                or result.get("status") not in {"generated", "approved"}
                or result.get("voice_character") != scan.characters[key]
                or not _anecdote_recording_matches(item, result)
                or stale_fish_text(
                    item.text, result.get("provider"), result.get("text_transform")
                )
                or "audio_event_composition" in result
                or (
                    self.plan is not None
                    and not _generation_controls_match(
                        result, self.plan, model=self.history.model
                    )
                )
                or (
                    result.get("provider") == "fish-s2-pro"
                    and item.queue_id
                    not in self.current.audio_event_projection_queue_ids
                    and fish_audio_event_renderable(item)
                    and result.get("text_transform") not in FISH_AUDIO_EVENTS_TRANSFORMS
                )
            ):
                del scan.characters[key]
                continue
            eligible.add(key)
        if eligible:
            if old_queue is None:
                old_queue, old_sha256 = self._source_queue(previous, document)
            load_generation_state_from_snapshot(
                previous_state,
                old_queue,
                old_sha256,
                state_document=state,
                validate_files=False,
                validated_recordings=self.history.validated,
            )
            scan.recordings = scan.recordings.copy()
            for queue_id in eligible:
                result = old_items[queue_id]
                scan.recordings[queue_id] = (
                    previous_state.parent / str(result["path"]),
                    result,
                )
            controls = state.get("synthesis_controls")
            if isinstance(controls, dict):
                scan.controls = controls

    def matching(self, scan: _RecordingScan) -> set[str]:
        voices = scan.voices
        if voices is None:
            return set()
        matching: dict[str, bool] = {}

        def voice_matches(character: str) -> bool:
            if character not in matching:
                if character not in self.voice_identities:
                    self.voice_identities[character] = _voice_content_identity(
                        self.voices, character
                    )
                identity = self.voice_identities[character]
                matching[character] = (
                    identity is not None
                    and _voice_content_identity(voices, character) == identity
                )
            return matching[character]

        return {
            key
            for key, character in scan.characters.items()
            if key in self.pending
            and voice_matches(character)
            and (
                ANECDOTE_SPEECH_FIELD not in self.pending[key].document
                or voice_matches("Narrator")
            )
        }


def _anecdote_recording_matches(
    item: VoiceGenerationQueueItem, result: Mapping[str, object]
) -> bool:
    version = item.document.get(ANECDOTE_SPEECH_FIELD)
    if version is None:
        return ANECDOTE_SPEECH_FIELD not in result
    speech = result.get(ANECDOTE_SPEECH_FIELD)
    return isinstance(speech, dict) and speech.get("schema_version") == version


def _publish_reused_recordings(
    current: PregenerationInput,
    queue: VoiceGenerationQueue,
    selected: _RecordingReuse,
    history: _RecordingHistory,
    *,
    decided_at: str | None = None,
    cancellation: _Cancellation | None,
) -> frozenset[str]:
    output = current.output_directory
    queue_sha256 = current.queue_sha256
    try:
        with staged_directory(output.parent, prefix=".generation-reuse-") as staging:
            items = {}
            with stage_shared_audio(staging) as link:
                for queue_id, (source, result) in selected.recordings.items():
                    _raise_if_cancelled(cancellation)
                    relative = link(source, str(result["file_sha256"]))
                    item = {**result, "path": relative}
                    # A review receipt belongs only to its original queue and outcome.
                    for receipt in RECORDING_REVIEW_RECEIPTS:
                        item.pop(receipt, None)
                    items[queue_id] = item
            if selected.existing is None:
                # The selected takes were already admitted against these exact
                # dialogue and synthesis identities. Finish in private staging.
                state = {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": queue_sha256,
                    "game": queue.metadata.get("game"),
                    "language": queue.metadata.get("language"),
                    "items": items,
                    "active": None,
                    "synthesis_controls": selected.controls,
                }
                staged_state = generation_state_path(staging)
                write_generation_state(staged_state, state)
                if current.audio_event_omission_queue_ids:
                    assert decided_at is not None
                    changed = _apply_omissions(
                        current,
                        queue,
                        decided_at,
                        generation_state_sha256(staged_state),
                        state,
                    )
                    write_generation_state(
                        staged_state,
                        state,
                        changed_items=changed,
                        controls_unchanged=True,
                    )
                revision = _resume_revision(staged_state)
                _raise_if_cancelled(cancellation)
                rename_directory_no_replace(staging, output)
                _sync_directory(output.parent)
                history.remember(queue, items, revision)
                return frozenset()
            _raise_if_cancelled(cancellation)
            with GenerationLease(
                output,
                queue_sha256,
                process_checker=process_is_alive,
            ):
                state_path = generation_state_path(output)
                latest = load_generation_state_from_snapshot(
                    state_path,
                    queue,
                    queue_sha256,
                    selected_line_ids=selected.line_ids,
                    validate_files=False,
                    validated_recordings=history.validated,
                )
                _raise_if_cancelled(cancellation)
                if latest.get("active") is not None:
                    return frozenset()
                latest_items = generation_state_items(latest)
                audio = output / "audio"
                if audio.is_symlink() or audio.is_junction():
                    raise PregenerationQueueError("Saved audio directory is linked")
                changed_ids = []
                for queue_id, result in items.items():
                    previous = selected.existing.get(queue_id)
                    latest_item = latest_items.get(queue_id)
                    if previous is None:
                        if latest_item is not None:
                            continue
                    else:
                        expected = canonical_document_sha256(previous)
                        if (
                            latest_item is None
                            or canonical_document_sha256(latest_item) != expected
                        ):
                            continue
                        result["reused_recording"] = {
                            "schema_version": 1,
                            "queue_sha256": queue_sha256,
                            "result_sha256": expected,
                            "audio_sha256": result["file_sha256"],
                            "previous_result": previous,
                        }
                    relative = str(result["path"])
                    link_shared_audio(
                        staging / relative,
                        output / relative,
                        expected_sha256=str(result["file_sha256"]),
                    )
                    latest_items[queue_id] = result
                    changed_ids.append(queue_id)
                if not changed_ids:
                    return frozenset()
                # Identical synthesis inputs can have different paths in each job.
                latest_controls = latest.get("synthesis_controls")
                latest["synthesis_controls"] = (
                    selected.controls | latest_controls
                    if isinstance(latest_controls, dict)
                    else selected.controls
                )
                write_generation_state(
                    state_path, latest, changed_items=tuple(changed_ids)
                )
                if selected.line_ids is None:
                    history.remember(queue, latest_items, _resume_revision(state_path))
                return frozenset(str(items[key]["line_id"]) for key in changed_ids)
    except (AtomicPublicationError, BulkGenerationError, OSError, ValueError) as error:
        raise PregenerationQueueError(
            f"Unable to reuse saved offline audio: {error}"
        ) from error


def _queue_item_reuse_identities(
    directory: Path,
    queue: VoiceGenerationQueue,
    *,
    semantic_cache: _SemanticReuseCache | None = None,
    story_snapshot: tuple[bytes | StoryIndexDocument, str] | None = None,
) -> dict[str, QueueItemReuseIdentity]:
    semantic: dict[str, str] = {}
    semantic_records: dict[str, StoryRecordDocument] = {}
    if any(
        "source_audio_semantic_evidence_id" in item.document for item in queue.items
    ):
        semantic, semantic_records = _load_reuse_semantics(
            directory, story_snapshot, {} if semantic_cache is None else semantic_cache
        )
    identities = {}
    for item in queue.items:
        binding = semantic.get(item.line_id)
        document = item.document
        if binding is not None:
            if any(
                document.get(field) != semantic_records[item.line_id].get(field)
                for field in (
                    "source_audio_semantic_evidence_id",
                    "source_audio_semantic_evidence_entry_id",
                )
            ):
                raise SourceAudioSemanticEvidenceError(
                    f"Generation queue semantic binding changed for {item.line_id}"
                )
            # The envelope belongs to the selection; semantic authority belongs to the line.
            document = {
                key: value
                for key, value in document.items()
                if key != "source_audio_semantic_evidence_id"
            }
        identities[item.queue_id] = document, binding
    return identities


def _load_reuse_semantics(
    directory: Path,
    story_snapshot: tuple[bytes | StoryIndexDocument, str] | None,
    cache: _SemanticReuseCache,
) -> _SemanticReuseIndex:
    story_path = directory / "story-index.jsonl"
    if story_snapshot is None:
        story_payload = read_regular_bytes(story_path)
        story_digest = hashlib.sha256(story_payload).hexdigest()
    else:
        story_payload, story_digest = story_snapshot
    evidence_path = directory / "source-audio-semantic-evidence.json"
    try:
        evidence_payload = read_regular_bytes(evidence_path)
    except OSError as error:
        raise SourceAudioSemanticEvidenceError(
            f"Unable to read source-audio semantic evidence {evidence_path}: {error}"
        ) from error
    key = story_digest, hashlib.sha256(evidence_payload).hexdigest()
    if key not in cache:
        story = (
            story_payload
            if isinstance(story_payload, StoryIndexDocument)
            else load_story_index_snapshot(story_path, story_payload)
        )
        evidence = load_source_audio_semantic_evidence(
            evidence_path, story, payload=evidence_payload
        )
        semantic = source_audio_semantic_reuse_identities(story, evidence)
        semantic_records = {
            line.line_id: line.document
            for line in story.records
            if line.line_id in semantic
        }
        cache[key] = semantic, semantic_records
    return cache[key]


def initialize_audio_event_omissions(
    generation_input: PregenerationInput, *, decided_at: str
) -> None:
    """Persist exact silent decisions before any live playback or model startup."""
    _initialize_audio_event_omissions(generation_input, None, decided_at=decided_at)


def _initialize_audio_event_omissions(
    generation_input: PregenerationInput,
    queue: VoiceGenerationQueue | None,
    *,
    decided_at: str,
) -> None:
    if not generation_input.audio_event_omission_queue_ids:
        return
    output = generation_input.output_directory
    try:
        require_registered_output(output)
        queue_sha256 = generation_input.queue_sha256
        if queue is None:
            queue, observed_sha256 = load_stable_generation_queue(
                generation_input.queue
            )
            if observed_sha256 != queue_sha256:
                raise PregenerationQueueError(
                    "Generation queue changed before omission"
                )
        output.mkdir(parents=True, exist_ok=True)
        with GenerationLease(
            output, queue_sha256, process_checker=process_is_alive
        ) as lease:
            if sha256_file(generation_input.queue) != queue_sha256:
                raise PregenerationQueueError(
                    "Generation queue changed before omission"
                )
            state_path = generation_state_path(output)
            if not state_path.exists():
                write_generation_state(
                    state_path,
                    {
                        "schema": STATE_SCHEMA,
                        "schema_version": STATE_VERSION,
                        "queue_sha256": queue_sha256,
                        "game": queue.metadata.get("game"),
                        "language": queue.metadata.get("language"),
                        "items": {},
                        "active": None,
                        "synthesis_controls": {},
                    },
                )
            state, state_sha256, _payload = generation_state_snapshot(state_path)
            state = load_generation_state_from_snapshot(
                state_path,
                queue,
                queue_sha256,
                state_document=state,
                validate_files=False,
            )
            changed = _apply_omissions(
                generation_input, queue, decided_at, state_sha256, state
            )
            lease.assert_owned()
            if sha256_file(generation_input.queue) != queue_sha256:
                raise PregenerationQueueError(
                    "Generation queue changed before omission publication"
                )
            if changed:
                write_generation_state(
                    state_path,
                    state,
                    changed_items=changed,
                    controls_unchanged=True,
                )
    except (BulkGenerationError, OSError, ValueError) as error:
        raise PregenerationQueueError(
            f"Unable to prepare audio-event omissions: {error}"
        ) from error


def _check_saved_omission(
    generation_input: PregenerationInput, queue_id: str, existing: dict[str, object]
) -> None:
    if existing.get("status") != "omitted":
        raise PregenerationQueueError(
            f"Omission cannot replace an existing result: {queue_id!r}"
        )
    saved_decision = existing["audio_event_omission"]
    assert isinstance(saved_decision, dict)
    authority = saved_decision["authority"]
    assert isinstance(authority, dict)
    if (
        authority["queue_sha256"] != generation_input.queue_sha256
        or authority["base_workspace_sha256"] != generation_input.identity
        or authority["base_workspace_id"] != f"self-service:{generation_input.identity}"
    ):
        raise PregenerationQueueError("Saved audio-event omission authority changed")


def _apply_omissions(
    generation_input: PregenerationInput,
    queue: VoiceGenerationQueue,
    decided_at: str,
    state_sha256: str,
    state: dict[str, object],
) -> tuple[str, ...]:
    items = generation_state_items(state)
    changed = []
    for record in _self_service_omission_decisions(
        decided_at, generation_input, state_sha256, queue
    ):
        queue_id = record["queue_id"]
        assert isinstance(queue_id, str)
        existing = items.get(queue_id)
        if existing is not None:
            _check_saved_omission(generation_input, queue_id, existing)
            continue
        items[queue_id] = {
            "status": "omitted",
            "review_status": "omitted",
            "attempts": 0,
            "line_id": record["line_id"],
            "text_sha256": record["text_sha256"],
            "speaker": record["speaker"],
            "audio_event_omission": record,
            "updated_at": decided_at,
        }
        changed.append(queue_id)
    return tuple(changed)


def _self_service_omission_decisions(
    decided_at: str,
    generation_input: PregenerationInput,
    state_sha256: str,
    queue: VoiceGenerationQueue,
) -> list[dict[str, object]]:
    queue_by_id = {item.queue_id: item for item in queue.items}
    queue_ids = tuple(sorted(generation_input.audio_event_omission_queue_ids))
    batch_id = canonical_document_sha256(
        {
            "schema_version": 1,
            "generation_input_identity": generation_input.identity,
            "state_sha256": state_sha256,
            "queue_sha256": generation_input.queue_sha256,
            "queue_ids": list(queue_ids),
        }
    )
    authority = {
        "batch_id": batch_id,
        "base_workspace_id": f"self-service:{generation_input.identity}",
        "base_workspace_sha256": generation_input.identity,
        "base_state_sha256": state_sha256,
        "queue_sha256": generation_input.queue_sha256,
    }
    records: list[dict[str, object]] = []
    for queue_id in queue_ids:
        item = queue_by_id.get(queue_id)
        plan = None if item is None else audio_event_plan_for_record(item)
        if (
            item is None
            or item.action not in {"generate", "prefer_source_audio"}
            or (
                item.action == "prefer_source_audio"
                and item.source_audio_status
                not in {"configured_unavailable", "unavailable"}
            )
            or not isinstance(plan, dict)
            or not plan.get("requires_composition")
            or plan.get("spoken_text") != ""
        ):
            raise PregenerationQueueError(
                f"Offline audio-event omission is invalid: {queue_id!r}"
            )
        decision = {
            "schema": AUDIO_EVENT_OMISSION_SCHEMA,
            "schema_version": AUDIO_EVENT_OMISSION_VERSION,
            "reason": AUDIO_EVENT_OMISSION_REASON,
            "queue_id": queue_id,
            "line_id": item.line_id,
            "text_sha256": item.text_sha256,
            "speaker": item.speaker,
            "plan_sha256": plan["plan_sha256"],
            "spoken_text_sha256": plan["spoken_text_sha256"],
            "decided_at": decided_at,
            "authority": copy.deepcopy(authority),
        }
        records.append(decision)
    return records


def _voice_content_identity(registry: CharacterVoiceRegistry, character: str) -> object:
    voice = registry.resolve(character)
    if voice is None:
        return None
    return (
        voice.speaker,
        voice.reference_transcript,
        tuple(sha256_file(path) for path in voice.references),
    )


def _load_source_registry(plan: VoicePlan) -> CharacterVoiceRegistry:
    if not plan.voice_manifest:
        if plan.synthesis_backend in {"pocket-tts", "zonos3-mini"}:
            return CharacterVoiceRegistry()
        raise PregenerationQueueError(
            "Choose a narrator voice before generating offline audio"
        )
    path = resolve_data_reference(plan.voice_manifest)
    try:
        prepared = plan.prepared_registry()
        if prepared is not None:
            return prepared
        before = sha256_file(path)
        if before != plan.voice_manifest_sha256:
            raise PregenerationQueueError("Character voice inventory changed")
        registry = CharacterVoiceRegistry.from_file(path)
        if sha256_file(path) != before:
            raise PregenerationQueueError(
                "Character voice inventory changed while read"
            )
        return registry
    except PregenerationQueueError:
        raise
    except (OSError, PregenerationVoiceError, VoiceManifestError, ValueError) as error:
        raise PregenerationQueueError(
            f"Unable to read character voices: {error}"
        ) from error


def _generation_input_identity(
    job: PregenerationJob,
    plan: VoicePlan,
    *,
    fish_context: _FishGenerationContext | None = None,
    extra_narrator_sha256: str | None = None,
    anecdote_speech_version: int | None = None,
    story_effects_sha256: str | None = None,
) -> str:
    return voice_input_identity(
        job,
        voice_groups(plan),
        fish_context_version=(
            FISH_CONTEXT_VERSION if plan.synthesis_backend == "fish-s2-pro" else None
        ),
        fish_context_sha256=fish_context.sha256 if fish_context else None,
        fish_audio_events=fish_context.audio_events if fish_context else None,
        extra_narrator_sha256=extra_narrator_sha256,
        anecdote_speech_version=anecdote_speech_version,
        story_effects_sha256=story_effects_sha256,
    )


def _anecdote_speech_version(dialogue: _PreparationDialogue) -> int | None:
    if any(
        record.line_id.startswith(ANECDOTE_LINE_PREFIX) for record in dialogue.selected
    ) and any(
        anecdote_parts_for_line(record.line_id, record.speaker, record.text)
        for record in dialogue.to_voice
    ):
        return ANECDOTE_SPEECH_VERSION
    return None


def _effective_voice_routes(
    plan: VoicePlan,
    registry: CharacterVoiceRegistry,
    *,
    anecdote_speech_version: int | None = None,
) -> EffectiveVoiceRoutes:
    selections: list[tuple[VoiceGroup, str, VoiceChoice]] = []
    narrator_roles: dict[str, str] = {}
    for group in plan.groups:
        # An optional review without a concrete voice uses the backend's
        # narrator, just like an explicit narrator assignment.
        if group.route == "needs-audition" and not group.source_character:
            group = replace(group, route="narrator")
        target = "Narrator" if group.route == "narrator" else group.character
        if group.route == "narrator" and group.character != "Narrator":
            key = normalize_character_name(group.character)
            previous_role = narrator_roles.get(key)
            if previous_role is None or len(group.character) < len(previous_role):
                narrator_roles[key] = group.character
        selected = (
            group.narrator_candidate
            if group.route == "narrator" and group.narrator_candidate is not None
            else group
        )
        selections.append(
            (group, target, _voice_choice(target, selected, plan, registry))
        )

    routes, line_voice_characters = _collect_effective_routes(selections)
    # A cast with only dedicated voices has no narrator group. The backend
    # can still need that voice for its setup or to announce speaker names.
    extra_narrator_sha256 = None
    narrator = plan.groups[0].narrator_candidate if plan.groups else None
    if "Narrator" not in routes and (
        anecdote_speech_version is not None
        or (
            plan.groups
            and plan.speaker_announcement_mode == "all-speakers"
            and (
                narrator is not None
                or plan.synthesis_backend in {"pocket-tts", "zonos3-mini"}
            )
        )
        or (
            narrator is not None
            and plan.synthesis_backend in {"moss-tts", "fish-s2-pro", "qwen-tts"}
        )
    ):
        choice = _voice_choice("Narrator", narrator, plan, registry)
        routes["Narrator"] = choice
        voice, hashes, speaker = choice
        extra_narrator_sha256 = canonical_document_sha256(
            {
                "source_id": narrator.source_id if narrator else None,
                "speaker": speaker,
                "references": hashes,
                "reference_transcript": voice.reference_transcript if voice else None,
            }
        )
    return {
        "routes": routes,
        "narrator_roles": tuple(sorted(narrator_roles.values(), key=str.casefold)),
        "line_voice_characters": line_voice_characters,
        "extra_narrator_sha256": extra_narrator_sha256,
        "anecdote_speech_version": anecdote_speech_version,
    }


def _voice_choice(
    character: str,
    selected: VoiceGroup | VoiceCandidate | None,
    plan: VoicePlan,
    registry: CharacterVoiceRegistry,
) -> VoiceChoice:
    if selected is None or not selected.source_character:
        if character == "Narrator" and plan.synthesis_backend == "pocket-tts":
            return (None, (), "alba")
        if character == "Narrator" and plan.synthesis_backend == "zonos3-mini":
            return (None, (), ZONOS_AUTO_SPEAKER)
        if character == "Narrator":
            raise PregenerationQueueError(
                "Choose a narrator voice before generating offline audio"
            )
        raise PregenerationQueueError(
            f"Choose a voice for {character} before generating offline audio"
        )
    try:
        voice = registry.resolve_source(selected.source_id)
    except VoiceManifestError as error:
        raise PregenerationQueueError(
            f"The selected voice for {character} is no longer available"
        ) from error
    if voice is None or not voice.references:
        embedded = _embedded_voice(selected, plan)
        if embedded is None:
            raise PregenerationQueueError(
                f"The selected voice for {character} has no usable reference"
            )
        return (voice, (), embedded)
    if len(voice.references) != len(selected.reference_sha256s):
        raise PregenerationQueueError(
            f"The selected voice reference changed for {character}"
        )
    candidate: VoiceCandidate | None
    if isinstance(selected, VoiceCandidate):
        candidate = selected
    elif selected.route in {"narrator", "needs-audition"}:
        candidate = selected.narrator_candidate
    else:
        candidate = selected.candidates_by_source.get(selected.source_id)
    if candidate is not None and candidate.reference_transcript is not None:
        voice = replace(
            voice,
            reference_transcript=candidate.reference_transcript or None,
            pending_subtitles=None,
        )
    return (voice, selected.reference_sha256s, voice.speaker)


def _read_reference(
    voice: CharacterVoice, path: Path, expected: str, character: str
) -> bytes:
    payload = read_voice_reference_bytes(voice, path)
    if hashlib.sha256(payload).hexdigest() != expected:
        raise PregenerationQueueError(
            f"The selected voice reference changed for {character}"
        )
    return payload


def _collect_effective_routes(
    selections: Sequence[tuple[VoiceGroup, str, VoiceChoice]],
) -> tuple[dict[str, VoiceChoice], dict[str, str]]:
    choices_by_target: dict[str, list[tuple[VoiceGroup, VoiceChoice]]] = {}
    for group, target, choice in selections:
        choices_by_target.setdefault(target, []).append((group, choice))

    routes: dict[str, VoiceChoice] = {}
    line_voice_characters: dict[str, str] = {}
    for target, values in choices_by_target.items():
        identities = [
            (
                choice[2],
                choice[1],
                choice[0].reference_transcript if choice[0] else None,
            )
            for _group, choice in values
        ]
        distinct = set(identities)
        if target == "Narrator" and len(distinct) > 1:
            raise PregenerationQueueError("Choose one narrator voice before generation")
        canonical = identities[0]
        for (group, choice), identity in zip(values, identities, strict=True):
            effective_target = (
                target
                if len(distinct) == 1 or identity == canonical
                else f"{target}__vntts_{group.group_id[:12]}"
            )
            routes[effective_target] = choice
            if effective_target != group.character and group.route != "narrator":
                line_voice_characters.update(
                    {line_id: effective_target for line_id in group.line_ids}
                )
    return routes, line_voice_characters


def _routed_story_records(
    records: Sequence[StoryIndexRecord], line_voice_characters: Mapping[str, str]
) -> list[StoryRecordDocument]:
    result: list[StoryRecordDocument] = []
    for record in records:
        value = record.to_record()
        if target := line_voice_characters.get(record.line_id):
            value["voice_character"] = target
        result.append(value)
    return result


def _write_effective_voices(
    staging: Path,
    effective: EffectiveVoiceRoutes,
    prepared: _InputReferences | None = None,
) -> list[dict[str, object]]:
    prepared = prepared or _InputReferences()
    references = staging / "references"
    references.mkdir()
    copied: dict[str, str] = {}
    store = SharedAudioStore(staging.parent.parent / "audio-store")
    entries: list[dict[str, object]] = []
    for character, (voice, expected_hashes, speaker) in sorted(
        effective["routes"].items(), key=lambda item: item[0].casefold()
    ):
        relative_references = []
        for source, expected in zip(
            voice.references if voice else (), expected_hashes, strict=True
        ):
            if voice is None:
                raise PregenerationQueueError(
                    f"The selected voice for {character} has no reference source"
                )
            payload = prepared.admit(voice, source, expected, character)
            relative = copied.get(expected)
            if relative is None:
                relative = f"references/{expected}.wav"
                saved = prepared.normalized.get(expected)
                if saved is None:
                    saved = _normalized_reference_wav(
                        voice,
                        source,
                        character,
                        store=store,
                        raw_sha256=expected,
                        payload=payload,
                    )
                    prepared.normalized[expected] = saved
                link_shared_audio(saved, staging / relative)
                copied[expected] = relative
            relative_references.append(relative)
        entry: dict[str, object] = {
            "character": character,
            "speaker": speaker,
            "vntts.source_character": (
                voice.source_character or voice.character if voice else speaker
            ),
            "aliases": [],
            "references": relative_references,
        }
        if voice is not None and voice.reference_transcript:
            entry["vntts.reference_transcript"] = voice.reference_transcript
        entries.append(entry)
    return entries


def _embedded_voice(
    selected: VoiceGroup | VoiceCandidate, plan: VoicePlan
) -> str | None:
    speakers = built_in_speakers(plan.synthesis_backend, plan.synthesis_model)
    source_id = selected.source_id
    if source_id.startswith("preset:"):
        speaker = source_id.removeprefix("preset:")
        return speaker if speaker in speakers else None
    return selected.source_speaker if selected.source_speaker in speakers else None


def _generation_queue_routes(
    queue: VoiceGenerationQueue,
    effective: EffectiveVoiceRoutes,
    *,
    backend: str | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    roles = set(effective["routes"]) | set(effective["narrator_roles"])
    projections: list[str] = []
    omissions: list[str] = []
    ready_items = 0
    for item in queue.items:
        plan = audio_event_plan_for_record(item)
        spoken = False
        if isinstance(plan, dict) and plan.get("requires_composition"):
            fish_cues = backend == "fish-s2-pro" and fish_audio_event_renderable(item)
            spoken = fish_cues or bool(plan.get("spoken_text"))
            if not fish_cues:
                (projections if spoken else omissions).append(item.queue_id)
        if (
            item.action == "generate"
            and (spoken or not isinstance(plan, dict))
            and synthesis_character_for_line(item.speaker, item.voice_character)
            in roles
            and (ANECDOTE_SPEECH_FIELD not in item.document or "Narrator" in roles)
        ):
            ready_items += 1
    return tuple(sorted(projections)), tuple(sorted(omissions)), ready_items


def _normalized_reference_wav(
    voice: CharacterVoice,
    source: Path,
    character: str,
    *,
    store: SharedAudioStore,
    raw_sha256: str,
    payload: bytes | None,
) -> Path:
    key = f"reference-pcm16-v1-{raw_sha256}"
    store.directory.mkdir(parents=True, exist_ok=True)
    with exclusive_advisory_lock(
        store.directory / ".reference-normalization.guard", blocking=True
    ):
        store.initialize()
        saved = store.get(key)
        if saved is None:
            if payload is None:
                payload = _read_reference(voice, source, raw_sha256, character)
            with NamedTemporaryFile(
                suffix=".wav", dir=store.directory, delete=False
            ) as output:
                temporary = Path(output.name)
            try:
                _normalize_reference_wav(temporary, payload, character)
                saved = store.put(key, temporary)
            finally:
                temporary.unlink(missing_ok=True)
    return saved


def _normalize_reference_wav(path: Path, payload: bytes, character: str) -> None:
    try:
        samples, sample_rate = sf.read(
            io.BytesIO(payload), dtype="float32", always_2d=True
        )
    except (RuntimeError, TypeError, ValueError) as error:
        raise PregenerationQueueError(
            f"Unable to decode the selected voice for {character}: {error}"
        ) from error
    if samples.size == 0 or sample_rate <= 0 or not np.isfinite(samples).all():
        raise PregenerationQueueError(
            f"The selected voice for {character} contains invalid audio"
        )
    mono = samples.mean(axis=1, dtype=np.float64)
    write_pcm16_wav(path, mono, int(sample_rate))


def _publish_input(
    catalog: PreparationCatalog,
    job_id: str,
    document: dict[str, object],
    staging: Path,
    destination: Path,
) -> bool:
    _sync_input_directory(staging)
    with exclusive_advisory_lock(_input_publication_lock(destination), blocking=True):
        _recover_input_publication(catalog, destination)
        if not destination.exists():
            try:
                catalog.save_input(job_id, document, destination, staging=staging)
                rename_directory_no_replace(staging, destination)
                _sync_directory(destination.parent)
            except BaseException:
                if not destination.exists():
                    catalog.discard_unpublished_input(destination)
                raise
            catalog.save_input(job_id, document, destination)
            return True
    return False


def _input_publication_lock(directory: Path) -> Path:
    return directory.parent / f".{directory.name}.guard"


def _sync_input_directory(directory: Path) -> None:
    paths = tuple(directory.rglob("*"))
    for path in paths:
        if path.is_symlink() or path.is_junction():
            raise ValueError("Generation input assets must not be links")
        if path.is_file():
            _sync_regular_file(path)
    for path in reversed(paths):
        if path.is_dir():
            _sync_directory(path)
    _sync_directory(directory)


def _validate_input_publication(
    directory: Path, document: dict[str, object], *, assets: Path | None = None
) -> str:
    assets = assets or directory
    if document.get("schema_version") != generation_input_schema_version:
        raise ValueError("Unsupported offline generation input schema")
    identity = _required_text(document.get("identity"), "Generation input identity")
    if directory.name != f"generation-input-{identity[:16]}":
        raise ValueError("Generation input directory identity changed")
    job_id = _required_text(document.get("job_id"), "Generation input job")
    if directory.parent.name != job_id:
        raise ValueError("Generation input job directory changed")
    for name, suffix in (
        ("story_index", "story-index.jsonl"),
        ("voice_manifest", "voice-manifest.json"),
        ("queue", "queue.jsonl"),
        ("source_audio_semantic_evidence", "source-audio-semantic-evidence.json"),
        ("fish_context_plan", "live-sequence.json"),
    ):
        expected = document.get(f"{name}_sha256")
        if (
            name in {"source_audio_semantic_evidence", "fish_context_plan"}
            and expected is None
        ):
            continue
        if sha256_file(assets / suffix) != expected:
            raise ValueError(f"Generation input {name} changed")
    for name in ("queue_items", "ready_items"):
        _nonnegative_int(document.get(name), name)
    roles = document.get("narrator_fallback_roles")
    if not isinstance(roles, list) or any(
        not isinstance(role, str) or not role.strip() for role in roles
    ):
        raise ValueError("Generation input narrator roles are malformed")
    return job_id


def _recover_input_publication(catalog: PreparationCatalog, directory: Path) -> None:
    staging = catalog.input_staging(directory)
    if staging is None:
        return
    if (
        directory.parent.parent.resolve() != catalog.path.parent.resolve()
        or staging.parent != directory.parent.resolve()
        or not staging.name.startswith(".generation-input-")
        or any(
            path.is_symlink() or path.is_junction()
            for path in (directory, directory.parent, staging)
        )
    ):
        raise ValueError(
            "Generation input publication leaves its preparation directory"
        )
    document = catalog.input_document(directory)
    if document is None:
        raise ValueError("Generation input publication lost its catalog metadata")
    if not directory.exists():
        if not staging.is_dir():
            raise ValueError("Generation input publication lost its staged assets")
        _validate_input_publication(directory, document, assets=staging)
        rename_directory_no_replace(staging, directory)
        _sync_directory(directory.parent)
    job_id = _validate_input_publication(directory, document)
    catalog.save_input(job_id, document, directory)


def load_generation_input_metadata(directory: Path) -> dict[str, object]:
    """Read SQL metadata, completing a durable pending publication if necessary."""
    catalog = PreparationCatalog(directory.parent.parent, owned_root=True)
    if catalog.input_staging(directory) is not None:
        with exclusive_advisory_lock(_input_publication_lock(directory), blocking=True):
            _recover_input_publication(catalog, directory)
    document = catalog.input_document(directory)
    if document is None:
        raise ValueError(
            "Generation input metadata is missing from preparation.sqlite3; "
            "restore the catalog or clear saved preparation data"
        )
    if document.get("schema_version") != generation_input_schema_version:
        raise ValueError("Unsupported offline generation input schema")
    return document


def _load_existing(
    directory: Path,
    identity: str,
    effective: EffectiveVoiceRoutes | None,
    prepared_context: _FishGenerationContext | None = None,
    previous: _PreparedDialogue | None = None,
) -> tuple[PregenerationInput, VoiceGenerationQueue, bytes]:
    try:
        document = load_generation_input_metadata(directory)
        if document.get("identity") != identity:
            raise ValueError("generation input identity changed")
        paths = {
            "story_index": directory / "story-index.jsonl",
            "voice_manifest": directory / "voice-manifest.json",
            "queue": directory / "queue.jsonl",
        }
        queue, queue_sha256 = _load_input_queue(
            paths["queue"],
            document,
            (previous.prepared.queue_sha256, previous.queue)
            if previous is not None
            else None,
        )
        if sha256_file(paths["story_index"]) != document.get("story_index_sha256"):
            raise ValueError("story index changed")
        manifest = read_regular_bytes(paths["voice_manifest"])
        if hashlib.sha256(manifest).hexdigest() != document.get(
            "voice_manifest_sha256"
        ):
            raise ValueError("voice manifest changed")
        context_sha256 = document.get("fish_context_sha256")
        plan_sha256 = document.get("fish_context_plan_sha256")
        # V1 bound its exact prompts to the queue without a separate version field.
        context_version = document.get("fish_context_version", 1)
        if context_sha256 is not None and (
            not isinstance(context_sha256, str)
            or not is_lowercase_sha256(context_sha256)
            or context_version not in {1, FISH_CONTEXT_VERSION}
        ):
            raise ValueError("Fish scene context identity is invalid")
        historical_context = (
            context_sha256 is not None and context_version != FISH_CONTEXT_VERSION
        )
        context = _FishGenerationContext({})
        if plan_sha256 is not None:
            if not isinstance(plan_sha256, str) or not is_lowercase_sha256(plan_sha256):
                raise ValueError("Fish scene sequence identity is invalid")
            sequence_path = directory / "live-sequence.json"
            if (
                not historical_context
                and prepared_context is not None
                and prepared_context.story_sha256 == document["story_index_sha256"]
                and prepared_context.plan_sha256 == plan_sha256
            ):
                if read_regular_bytes(sequence_path) != prepared_context.plan_payload:
                    raise PregenerationQueueError("Prepared Fish sequence changed")
                context = prepared_context
            else:
                context = _fish_context_snapshot(
                    sequence_path,
                    paths["story_index"],
                    plan_sha256,
                    apply_context_policy=not historical_context,
                )
        if (
            context_sha256 is not None
            and not historical_context
            and context_sha256 != context.sha256
        ):
            raise ValueError("Fish scene context identity changed")
        for item in queue.items:
            instruction = validate_fish_instruction(
                item.document.get(FISH_CONTEXT_INSTRUCTION_FIELD)
            )
            if not historical_context and instruction != context.instructions.get(
                item.line_id
            ):
                raise ValueError("Fish scene queue context changed")
        roles = document.get("narrator_fallback_roles")
        if not isinstance(roles, list) or not all(
            isinstance(value, str) and value.strip() for value in roles
        ):
            raise ValueError("narrator fallback roles are invalid")
        if effective is not None and set(roles) != set(effective["narrator_roles"]):
            raise ValueError("narrator fallback roles changed")
        if (
            effective is not None
            and document.get("anecdote_speech_version")
            != effective["anecdote_speech_version"]
        ):
            raise ValueError("anecdote speech version changed")
        if effective is None:
            # Review uses published routes independently of today's voice choices.
            projection_ids = omission_ids = expected_ready = None
        elif document.get("fish_audio_events") != (
            prepared_context.audio_events if prepared_context else None
        ):
            raise ValueError("Fish audio event policy changed")
        elif previous is not None and queue.items is previous.queue.items:
            # matches() already established equal roles and backend.
            projection_ids = previous.prepared.audio_event_projection_queue_ids
            omission_ids = previous.prepared.audio_event_omission_queue_ids
            expected_ready = previous.prepared.ready_items
        else:
            projection_ids, omission_ids, expected_ready = _generation_queue_routes(
                queue,
                effective,
                backend="fish-s2-pro" if prepared_context is not None else None,
            )
        review_ids = (
            {item.queue_id for item in queue.items} if effective is None else set()
        )
        event_routes = {}
        for name, expected in zip(
            ("audio_event_projection_queue_ids", "audio_event_omission_queue_ids"),
            (projection_ids, omission_ids),
            strict=True,
        ):
            values = document.get(name)
            if (
                not isinstance(values, list)
                or not all(isinstance(value, str) and value.strip() for value in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f"{name.replace('_', ' ')} are invalid")
            matches = (
                set(values).issubset(review_ids)
                if expected is None
                else set(values) == set(expected)
            )
            if not matches:
                raise ValueError(f"{name.replace('_', ' ')} changed")
            event_routes[name] = tuple(values)
        queue_items = _nonnegative_int(document.get("queue_items"), "queue items")
        ready_items = _nonnegative_int(document.get("ready_items"), "ready items")
        if (
            queue_items != len(queue.items)
            or ready_items > queue_items
            or (expected_ready is not None and ready_items != expected_ready)
        ):
            raise ValueError("queue item counts changed")
        semantic_sha256 = document.get("source_audio_semantic_evidence_sha256")
        semantic_path = None
        if semantic_sha256 is not None:
            semantic_path = directory / "source-audio-semantic-evidence.json"
            if sha256_file(semantic_path) != semantic_sha256:
                raise ValueError("source audio semantic evidence changed")
        effects_sha256 = document.get("story_effects_sha256")
        if effects_sha256 is not None and not is_lowercase_sha256(effects_sha256):
            raise ValueError("source audio effect identity is invalid")
        prepared = PregenerationInput(
            identity=identity,
            directory=directory,
            story_index=paths["story_index"],
            voice_manifest=paths["voice_manifest"],
            queue=paths["queue"],
            queue_sha256=queue_sha256,
            queue_items=queue_items,
            ready_items=ready_items,
            narrator_fallback_roles=tuple(roles),
            story_index_sha256=_required_text(
                document.get("story_index_sha256"), "story index SHA-256"
            ),
            voice_manifest_sha256=_required_text(
                document.get("voice_manifest_sha256"), "voice manifest SHA-256"
            ),
            source_audio_semantic_evidence_sha256=(
                None
                if semantic_sha256 is None
                else _required_text(
                    semantic_sha256, "source audio semantic evidence SHA-256"
                )
            ),
            audio_event_projection_queue_ids=event_routes[
                "audio_event_projection_queue_ids"
            ],
            audio_event_omission_queue_ids=event_routes[
                "audio_event_omission_queue_ids"
            ],
            source_audio_semantic_evidence=semantic_path,
            fish_context_plan_sha256=plan_sha256,
            story_effects_sha256=effects_sha256,
        )
        return prepared, queue, manifest
    except (BulkGenerationError, OSError, TypeError, ValueError) as error:
        raise PregenerationQueueError(
            f"Saved offline generation inputs are invalid: {error}"
        ) from error


def _nonnegative_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _raise_if_cancelled(cancellation: _Cancellation | None) -> None:
    if cancellation is not None and cancellation.is_set():
        raise PregenerationQueueCancelled("Offline preparation was cancelled")


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text")
    return value


def _file_size(path: str | Path | None) -> int:
    if path is None:
        return 0
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _record_input_phase(
    name: str, started: float, cpu_started: float, **details: object
) -> None:
    record_background_operation(
        f"pregeneration-input-{name}",
        (perf_counter() - started) * 1000,
        "complete",
        cpu_ms=(process_time() - cpu_started) * 1000,
        **details,
    )


__all__ = [
    "PregenerationInput",
    "PregenerationInputStore",
    "PregenerationQueueCancelled",
    "PregenerationQueueError",
    "initialize_audio_event_omissions",
]
