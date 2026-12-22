"""Atomic portable game-pack publication for self-service pregeneration."""

from __future__ import annotations

import copy
import hashlib
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import perf_counter, process_time
from typing import Protocol, cast

from vntts_artifacts.game_pack import GamePackError, write_game_pack
from vntts_artifacts.generated_audio import (
    GeneratedAudioDocument,
    GeneratedAudioManifestError,
    load_generated_audio_document,
    write_generated_audio_manifest,
)
from vntts_artifacts.live_sequence import (
    LiveSequencePlan,
    LiveSequencePlanError,
    write_live_sequence_plan,
)
from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
    write_story_index_document,
)
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
    write_voice_manifest,
)

from vntts.audio.store import SharedAudioStore, link_shared_audio
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_manifest import (
    RecordingPaths,
    approved_manifest_entries,
    audio_event_omission_entries,
)
from vntts.authoring.generation_state import (
    generation_item_status,
    generation_state_file,
    generation_state_snapshot,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
)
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
from vntts.game_pack import GamePackImport, import_game_pack
from vntts.games.reverse1999.source_audio import has_full_main_story_source_audio
from vntts.generated_audio import GeneratedAudioLibrary, speaker_recordings
from vntts.generation_database import (
    read_audio_paths,
    require_registered_output,
    validate_database_path,
)
from vntts.generation_database import state_path as generation_state_path
from vntts.json_types import decode_json
from vntts.path_safety import copy_regular_file, read_regular_bytes, safe_relative_path
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.generation import (
    _generation_output,
    validate_offline_generation_result,
)
from vntts.pregeneration.jobs.queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueError,
    load_generation_input_metadata,
)
from vntts.pregeneration.jobs.setup import (
    GenerationResourceEstimate,
    PregenerationJob,
    PregenerationJobStore,
    generation_resources_from_snapshot,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.original_speech import (
    GAME_EFFECT,
    has_authoritative_source_audio,
    read_source_audio_evidence_bytes,
    validated_source_audio_coverage,
)
from vntts.reading.content.story_content import GameContent, story_game_id
from vntts.reading.content.story_index import load_verified_story_records
from vntts.reading.content.story_source import load_verified_story_index_document
from vntts.reading.sequence.cursor import load_live_sequence_snapshot
from vntts.reading.sequence.status import (
    SequenceUnavailableReason,
    reason_from_extension,
)
from vntts.recording_index import RecordingIndex
from vntts.source_audio_semantics import (
    SourceAudioSemanticEvidence,
    SourceAudioSemanticEvidenceError,
    load_source_audio_semantic_evidence,
    merge_source_audio_semantics,
    source_audio_asr_needs_migration,
)
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.support import record_background_operation
from vntts.voices import is_narrator, load_voice_manifest

JsonObject = dict[str, object]
JsonRecords = list[JsonObject]
GenerationState = JsonObject


class Cancellation(Protocol):
    def is_set(self) -> bool: ...


class OfflinePackError(OfflineGenerationError):
    """A validated self-service result could not be published portably."""


@dataclass(frozen=True)
class OfflinePackResult:
    identity: str
    directory: Path
    manifest: Path
    imported: GamePackImport
    approved: int
    live_fallbacks: int
    story_lines: int = 0
    omissions: int = 0
    ready_line_ids: tuple[str, ...] = ()
    original_audio_lines: int = 0
    fallback_line_ids: frozenset[str] = frozenset()
    line_routes: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    narrator_line_ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class OfflinePreparationChanges:
    reused: int
    new: int
    failed: int
    live_fallbacks: int
    omissions: int
    original: int
    replacement_candidates: int
    preserved: int
    resources: GenerationResourceEstimate | None = None


@dataclass(frozen=True)
class StoryAudioCoverage:
    title: str
    manifest: Path | None
    original: int = 0
    generated: int = 0
    live: int = 0
    omitted: int = 0
    non_spoken: int = 0
    missing: int = 0
    has_prepared_narrator: bool = False


@dataclass(frozen=True)
class _StoryAudioPack:
    manifest: Path | None
    explicit: bool
    story: StoryIndexDocument | None
    records: dict[str, StoryIndexRecord]
    source_audio_coverage: dict[str, str]
    library: GeneratedAudioLibrary | None


@dataclass
class _SavedGenerationInput:
    files: dict[Path, tuple[int, ...]]
    queue: VoiceGenerationQueue
    queue_sha256: str
    recordings: dict[str, list[tuple[Path, str]]] = field(default_factory=dict)
    validated_line_ids: set[str] = field(default_factory=set)
    uncacheable_line_ids: set[str] = field(default_factory=set)


class StoryAudioInspector:
    """Inspect source and durable recording receipts, rechecking WAV bytes on use."""

    def __init__(
        self,
        content: GameContent,
        job_store: PregenerationJobStore,
        *,
        cancel_event: Cancellation | None = None,
        selection_ids: Iterable[str] = (),
    ) -> None:
        self.content = content
        self.job_store = job_store
        self.cancel_event = cancel_event
        self._batch_selection_ids = frozenset(selection_ids)
        self._packs: dict[Path, _StoryAudioPack | Exception] = {}
        self._source: tuple[StoryIndexDocument, dict[str, str]] | None = None
        self._source_records: dict[str, StoryIndexRecord] = {}
        self._saved_generation_inputs: dict[Path, _SavedGenerationInput] = {}
        self._recording_sources: dict[
            Path, tuple[dict[Path, tuple[int, ...]], tuple[str, str, str]]
        ] = {}

    def _source_snapshot(
        self, line_ids: Iterable[str] = ()
    ) -> tuple[StoryIndexDocument, dict[str, str]]:
        requested = tuple(line_ids)
        if self._source is None and self._batch_selection_ids:
            # Admit one source snapshot for all requested stories in this UI batch.
            batch_lines = (
                line
                for selection in self.content.selections
                if selection.selection_id in self._batch_selection_ids
                for line in selection.line_ids
            )
            requested = tuple(dict.fromkeys((*batch_lines, *requested)))
        if self._source is None or any(
            line not in self._source_records for line in requested
        ):
            try:
                source = load_verified_story_records(
                    self.content.story_index, self.content.story_index_sha256, requested
                )
            except (OSError, StoryIndexError, ValueError) as error:
                raise OfflinePackError(
                    "Story content changed. Refresh the story list and retry."
                ) from error
            _raise_if_cancelled(self.cancel_event)
            authorized = validated_source_audio_coverage(
                self.content.story_index, source, game_id=self.content.game_id
            )
            if self._source is None:
                self._source = (source, authorized)
            else:
                self._source = (self._source[0], self._source[1] | authorized)
            self._source_records.update(
                (record.line_id, record) for record in source.records
            )
        return self._source

    def _saved_generation_recordings(
        self, line_ids: Iterable[str]
    ) -> dict[str, list[tuple[Path, str]]]:
        selected = set(line_ids)
        recordings: dict[str, list[tuple[Path, str]]] = {}
        jobs = {
            job.job_id: job for job in self.job_store.jobs_for_content(self.content)
        }
        for directory in self.job_store.generation_input_directories(
            self.content.catalog_story_index_sha256
        ):
            job = jobs.get(directory.parent.name)
            if job is None:
                continue
            _raise_if_cancelled(self.cancel_event)
            state_path = generation_state_path(
                directory.with_name(
                    directory.name.replace("generation-input-", "generation-output-", 1)
                )
            )
            require_registered_output(state_path.parent)
            if not state_path.is_file():
                continue
            queue_path = directory / "queue.jsonl"
            if not queue_path.is_file():
                continue
            try:
                document = load_generation_input_metadata(directory)
            except FileNotFoundError:
                continue
            indexed = self._saved_input_recordings(
                directory, job, document, selected, queue_path, state_path
            )
            for line_id, values in indexed.items():
                recordings.setdefault(line_id, []).extend(values)
        return recordings

    def _recording_source(
        self,
        directory: Path,
        document: JsonObject,
        paths: tuple[Path, Path],
        before: dict[Path, tuple[int, ...]],
    ) -> tuple[str, str, str]:
        locations = RecordingPaths(paths[1].parent)
        for relative in read_audio_paths(paths[1]):
            locations.resolve(
                safe_relative_path(relative, "Saved recording"),
                "Saved recording",
            )
        previous = self._recording_sources.get(directory)
        if previous is not None and previous[0] == before:
            return previous[1]
        source = (
            sha256_file(paths[0]),
            sha256_file(paths[1]),
            canonical_document_sha256(document),
        )
        self._check_saved_input(directory, document, paths, before)
        self._recording_sources[directory] = (before, source)
        return source

    @staticmethod
    def _check_saved_input(
        directory: Path,
        document: JsonObject,
        paths: tuple[Path, Path],
        before: dict[Path, tuple[int, ...]],
    ) -> None:
        validate_database_path(paths[1])
        if any(
            _file_fingerprint(path) != before[path] for path in paths
        ) or canonical_document_sha256(
            load_generation_input_metadata(directory)
        ) != canonical_document_sha256(document):
            raise OfflinePackError("Saved generation state changed while inspected")

    def _saved_input_recordings(
        self,
        directory: Path,
        job: PregenerationJob,
        document: JsonObject,
        selected: set[str],
        queue_path: Path,
        state_path: Path,
    ) -> dict[str, list[tuple[Path, str]]]:
        if document.get("source_story_index_sha256") != job.story_index_sha256:
            raise OfflinePackError("Saved generation input belongs to changed dialogue")
        generation_state_file(state_path)
        validate_database_path(state_path)
        paths = (queue_path, state_path)
        before = {path: _file_fingerprint(path) for path in paths}
        before[self.job_store.catalog.path] = tuple(
            bytes.fromhex(canonical_document_sha256(document))
        )
        source = self._recording_source(directory, document, paths, before)
        requested = {
            line_id: self._source_records[line_id].text_sha256
            for line_id in selected
            if line_id in self._source_records
        }
        index = RecordingIndex(self.job_store.catalog.path.parent)
        indexed = (
            index.load(directory, source, requested) if source is not None else None
        )
        if indexed is not None and not indexed[1]:
            self._check_saved_input(directory, document, paths, before)
            locations = RecordingPaths(state_path.parent)
            return {
                line_id: [
                    (
                        locations.resolve(
                            audio.relative_to(state_path.parent),
                            "Saved recording",
                        ),
                        digest,
                    )
                ]
                for line_id, (audio, digest) in indexed[0].items()
            }
        cached = self._saved_generation_inputs.get(directory)
        if cached is None or cached.files != before:
            queue, digest = load_stable_generation_queue(queue_path)
            if digest != document.get("queue_sha256"):
                raise OfflinePackError("Saved generation queue changed")
            story = self._source_snapshot()[0]
            if any(
                queue.metadata.get(field) != story.metadata.get(field)
                for field in ("game", "language")
            ):
                raise OfflinePackError(
                    "Saved generation queue belongs to different content"
                )
            cached = _SavedGenerationInput(before, queue, digest)
            self._saved_generation_inputs[directory] = cached
        relevant = frozenset(
            item.line_id
            for item in cached.queue.items
            if requested.get(item.line_id) == item.text_sha256
        )
        unchecked = relevant - cached.validated_line_ids
        if unchecked:
            self._validate_saved_recordings(
                directory, document, paths, before, cached, unchecked
            )
        index.save(
            directory,
            source,
            {item.line_id: item.text_sha256 for item in cached.queue.items},
            {
                line_id: next(iter(cached.recordings.get(line_id, ())), None)
                for line_id in cached.validated_line_ids - cached.uncacheable_line_ids
            },
        )
        self._check_saved_input(directory, document, paths, before)
        return {line_id: cached.recordings.get(line_id, []) for line_id in relevant}

    def _validate_saved_recordings(
        self,
        directory: Path,
        document: JsonObject,
        paths: tuple[Path, Path],
        before: dict[Path, tuple[int, ...]],
        cached: _SavedGenerationInput,
        requested: frozenset[str],
    ) -> None:
        state_path = paths[1]
        state = load_generation_state_from_snapshot(
            state_path,
            cached.queue,
            cached.queue_sha256,
            state_document=None,
            selected_line_ids=requested,
            validate_files=False,
        )
        self._check_saved_input(directory, document, paths, before)
        state_items = _state_items(state)
        for item in cached.queue.items:
            if item.line_id not in requested:
                continue
            result = state_items.get(item.queue_id)
            if result is not None and "audio_event_composition" in result:
                # Composition dependencies require their original validator on restart.
                cached.uncacheable_line_ids.add(item.line_id)
            if result is not None and result.get("status") in {"generated", "approved"}:
                cached.recordings.setdefault(item.line_id, []).append(
                    (
                        state_path.parent / str(result["path"]),
                        str(result["file_sha256"]),
                    )
                )
        cached.validated_line_ids.update(requested)

    def inspect(
        self,
        selection_id: str,
        *,
        manifest: str | Path | None = None,
        imported_pack: GamePackImport | None = None,
    ) -> StoryAudioCoverage:
        content = self.content
        cancel_event = self.cancel_event
        _raise_if_cancelled(cancel_event)
        selection = next(
            value for value in content.selections if value.selection_id == selection_id
        )
        source, source_audio_coverage = self._source_snapshot(selection.line_ids)
        pack = _story_audio_pack(
            content,
            selection.line_ids,
            self.job_store,
            manifest=manifest,
            imported_pack=imported_pack,
            cancel_event=cancel_event,
            pack_cache=self._packs,
        )
        _raise_if_cancelled(cancel_event)
        counts = dict(
            original=0,
            generated=0,
            live=0,
            omitted=0,
            non_spoken=0,
            missing=0,
        )
        saved_recordings: dict[str, list[tuple[Path, str]]] | None = None
        unpublished_recordings = False
        has_prepared_narrator = False
        for line_id in selection.line_ids:
            _raise_if_cancelled(cancel_event)
            record = self._source_records.get(line_id)
            if record is None:
                raise OfflinePackError(
                    "Selected story lines changed. Refresh the story list and retry."
                )
            saved = pack.records.get(record.line_id)
            if saved is not None and saved.text_sha256 != record.text_sha256:
                raise OfflinePackError(
                    "Saved story text differs from the selected content. Prepare this story again."
                )
            route = _story_audio_route(
                record, saved, source, source_audio_coverage, pack
            )
            if route == "missing" and not pack.explicit:
                try:
                    if saved_recordings is None:
                        saved_recordings = self._saved_generation_recordings(
                            selection.line_ids
                        )
                    recordings = saved_recordings.get(line_id, ())
                    if recordings:
                        route = "generated"
                        unpublished_recordings = True
                except (
                    BulkGenerationError,
                    OSError,
                    ValueError,
                    PregenerationSetupError,
                ) as error:
                    raise OfflinePackError(
                        f"Unable to inspect saved recordings: {error}"
                    ) from error
            counts[route] += 1
            if route == "generated" and is_narrator(record.speaker):
                has_prepared_narrator = True
        _raise_if_cancelled(cancel_event)
        return StoryAudioCoverage(
            selection.title,
            None if unpublished_recordings else pack.manifest,
            **counts,
            has_prepared_narrator=has_prepared_narrator,
        )


def _file_fingerprint(path: Path) -> tuple[int, ...]:
    value = path.stat(follow_symlinks=False)
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def inspect_story_audio(
    content: GameContent,
    selection_id: str,
    job_store: PregenerationJobStore,
    *,
    manifest: str | Path | None = None,
    imported_pack: GamePackImport | None = None,
    cancel_event: Cancellation | None = None,
) -> StoryAudioCoverage:
    """Verify one story against current saved files in a fresh inspection batch."""
    return StoryAudioInspector(content, job_store, cancel_event=cancel_event).inspect(
        selection_id, manifest=manifest, imported_pack=imported_pack
    )


def _story_audio_pack(
    content: GameContent,
    selection_line_ids: Iterable[str],
    job_store: PregenerationJobStore,
    *,
    manifest: str | Path | None,
    imported_pack: GamePackImport | None,
    pack_cache: dict[Path, _StoryAudioPack | Exception],
    cancel_event: Cancellation | None = None,
) -> _StoryAudioPack:
    _raise_if_cancelled(cancel_event)
    explicit = manifest is not None or imported_pack is not None
    if imported_pack is not None:
        manifest_path = imported_pack.pack.manifest_path
    elif manifest is not None:
        manifest_path = Path(manifest).expanduser().resolve()
    else:
        selected = set(selection_line_ids)
        manifests: list[Path] = []
        for job in job_store.jobs_for_content(content):
            _raise_if_cancelled(cancel_event)
            if selected.issubset(job.selected_line_ids):
                manifests.extend(job_store.published_packs(job))
        manifest_path = max(
            manifests,
            key=lambda path: (path.stat().st_mtime_ns, str(path)),
            default=None,
        )
    if manifest_path is None:
        return _StoryAudioPack(None, explicit, None, {}, {}, None)
    _raise_if_cancelled(cancel_event)
    cache_key = manifest_path.resolve()
    cached = pack_cache.get(cache_key)
    if isinstance(cached, Exception):
        raise cached
    if cached is not None:
        return replace(cached, explicit=explicit)
    try:
        imported = imported_pack or import_game_pack(manifest_path)
        _raise_if_cancelled(cancel_event)
        story = load_verified_story_index_document(
            imported.story_index, imported.pack.story_index.sha256
        )
        library = (
            GeneratedAudioLibrary(
                load_generated_audio_document(imported.generated_audio_manifest),
                cache_size=1,
            )
            if imported.generated_audio_manifest is not None
            else None
        )
        result = _StoryAudioPack(
            manifest_path,
            explicit,
            story,
            {record.line_id: record for record in story.records},
            validated_source_audio_coverage(
                imported.story_index, story, game_id=imported.pack.game_id
            ),
            library,
        )
    except (
        GamePackError,
        GeneratedAudioManifestError,
        OSError,
        StoryIndexError,
        ValueError,
    ) as error:
        pack_cache[cache_key] = error
        raise
    pack_cache[cache_key] = result
    return result


def _story_audio_route(
    record: StoryIndexRecord,
    saved: StoryIndexRecord | None,
    source: StoryIndexDocument,
    source_audio_coverage: Mapping[str, str],
    pack: _StoryAudioPack,
) -> str:
    if pack.explicit and saved is None:
        return "missing"
    effective = saved or record
    source_matches = saved is not None and (
        record.line_id,
        record.text_sha256,
        record.speaker,
        record.chapter,
    ) == (saved.line_id, saved.text_sha256, saved.speaker, saved.chapter)
    coverage = (
        pack.source_audio_coverage if saved is not None else source_audio_coverage
    )
    if effective.speakable and (
        coverage.get(record.line_id) == GAME_EFFECT
        or (source_matches and source_audio_coverage.get(record.line_id) == GAME_EFFECT)
    ):
        return "original"
    library = pack.library
    if library and library.find_audio_event_omission(
        record.line_id, record.text_sha256
    ):
        return "omitted"
    if not effective.speakable:
        return "non_spoken"
    if source_matches and has_authoritative_source_audio(
        record,
        source.metadata.get("source_audio_completion"),
        source_audio_coverage,
    ):
        return "original"
    completion_document = (
        pack.story if saved is not None and pack.story is not None else source
    )
    if has_authoritative_source_audio(
        effective, completion_document.metadata.get("source_audio_completion"), coverage
    ):
        return "original"
    if library and library.has_entry(record.line_id, record.text_sha256):
        return "generated"
    if library and library.find_live_fallback(record.line_id, record.text_sha256):
        return "live"
    return "missing"


def _checked_pack_queue(
    generation_input: PregenerationInput, before: str
) -> VoiceGenerationQueue:
    try:
        return generation_input.checked_queue()
    except ValueError as error:
        raise OfflinePackError(f"Generation queue changed before {before}") from error


def _load_publication_sources(
    generation_input: PregenerationInput, generation_result: OfflineGenerationResult
) -> tuple[StoryIndexDocument, JsonObject, str]:
    try:
        _verify_prepared_inputs(generation_input)
        story = load_verified_story_index_document(
            generation_input.story_index, generation_input.story_index_sha256
        )
        state_document, state_sha256, state_payload = generation_state_snapshot(
            generation_result.state
        )
        del state_payload
    except (
        BulkGenerationError,
        OSError,
        StoryIndexError,
        ValueError,
    ) as error:
        raise OfflinePackError(f"Unable to inspect prepared audio: {error}") from error
    return story, state_document, state_sha256


@dataclass
class _ForecastStory:
    sha256: str
    document: StoryIndexDocument
    _original: tuple[tuple[str, str | None, str | None], frozenset[str]] | None = None

    def original_lines(
        self, *, game_id: str, story_effects_sha256: str | None
    ) -> frozenset[str]:
        story = self.document
        evidence = (
            read_source_audio_evidence_bytes(story.path)
            if "source_audio_semantics" in story.metadata
            else None
        )
        digest = hashlib.sha256(evidence).hexdigest() if evidence is not None else None
        key = game_id, digest, story_effects_sha256
        previous = self._original
        if previous is not None and previous[0] == key:
            return previous[1]
        coverage = validated_source_audio_coverage(
            story.path, story, evidence_payload=evidence, game_id=game_id
        )
        completion = story.metadata.get("source_audio_completion")
        original = frozenset(
            record.line_id
            for record in story.records
            if record.speakable
            and has_authoritative_source_audio(record, completion, coverage)
        )
        self._original = key, original
        return original


class OfflinePackPublisher:
    def __init__(self, *, base_pack: str | Path | None = None) -> None:
        self.base_pack = Path(base_pack).expanduser().resolve() if base_pack else None
        self._projection: _ForecastStory | None = None

    def _forecast_story(
        self, prepared: PregenerationInput, prepared_by: PregenerationInputStore | None
    ) -> _ForecastStory:
        # Voice edits write identical projected rows to different directories.
        # Only the current bytes identify the projection and its annotations.
        path = prepared.story_index.resolve()
        previous = self._projection
        digest = prepared.story_index_sha256
        if prepared_by is not None and (previous is None or previous.sha256 != digest):
            projection = prepared_by.sequence_preparation(prepared).projection_for(
                digest
            )
            if projection is not None:
                previous = _ForecastStory(digest, projection)
        if previous is not None and previous.sha256 == digest:
            if sha256_file(path) != digest:
                raise OfflinePackError("Prepared story index changed")
            if previous.document.path != path:
                previous = replace(
                    previous, document=replace(previous.document, path=path)
                )
            self._projection = previous
            return previous
        self._projection = None
        payload = read_regular_bytes(path)
        if hashlib.sha256(payload).hexdigest() != digest:
            raise OfflinePackError("Prepared story index changed")
        story = load_story_index_snapshot(path, payload)
        if sha256_file(path) != digest:
            raise OfflinePackError("Prepared story index changed")
        result = _ForecastStory(digest, story)
        # A snapshot with an origin must re-admit the external catalog on every load.
        if "selection_origin" not in story.metadata:
            self._projection = result
        return result

    def inspect_changes(
        self,
        job: PregenerationJob,
        generation_input: PregenerationInput,
        cancel_event: Cancellation | None = None,
        *,
        prepared_by: PregenerationInputStore | None = None,
    ) -> OfflinePreparationChanges:
        """Read-only forecast using the same validated base and resume state as publication."""
        _raise_if_cancelled(cancel_event)
        phase_started, cpu_started = perf_counter(), process_time()
        try:
            projection = self._forecast_story(generation_input, prepared_by)
            story = projection.document
        except (OSError, StoryIndexError, ValueError) as error:
            raise OfflinePackError("Prepared story index changed") from error
        base, _source = _load_incremental_base(self.base_pack, job, story)
        _record_acceptance_phase("base-load", phase_started, cpu_started)
        phase_started, cpu_started = perf_counter(), process_time()
        state_path = generation_state_path(_generation_output(generation_input))
        snapshot = (
            prepared_by.resume_snapshot(
                generation_input, cancellation=cancel_event, projection=story
            )
            if prepared_by is not None
            else None
        )
        if snapshot is not None:
            queue, state_items = snapshot
        else:
            queue = _checked_pack_queue(generation_input, before="confirmation")
            state = (
                load_generation_state_from_snapshot(
                    state_path,
                    queue,
                    generation_input.queue_sha256,
                    validate_files=False,
                )
                if state_path.exists()
                else {"items": {}}
            )
            state_items = _state_items(state)
        _record_acceptance_phase("resume-state", phase_started, cpu_started)
        results = tuple(state_items.values())
        saved = {
            result["line_id"]: result["file_sha256"]
            for result in results
            if result.get("status") in {"generated", "approved"}
        }
        failed = sum(generation_item_status(result) == "failed" for result in results)
        live = sum(result.get("status") == "live_fallback" for result in results)
        omitted = set(generation_input.audio_event_omission_queue_ids) | {
            queue_id
            for queue_id, result in state_items.items()
            if result.get("status") in {"omitted", "not_reproducible"}
        }
        replacements = preserved = 0
        phase_started, cpu_started = perf_counter(), process_time()
        if base is not None and base.generated_audio_manifest is not None:
            selected = {record.line_id for record in story.records}
            document = load_generated_audio_document(base.generated_audio_manifest)
            for record in document.records:
                _raise_if_cancelled(cancel_event)
                if record.line_id not in selected:
                    preserved += 1
                elif saved.get(record.line_id) != record.audio_sha256:
                    replacements += 1
            _record_acceptance_phase(
                "base-records",
                phase_started,
                cpu_started,
                files_examined=len(document.records),
                bytes_examined=sum(
                    _file_size(record.audio) for record in document.records
                ),
            )
        phase_started, cpu_started = perf_counter(), process_time()
        queued = {item.line_id for item in queue.items}
        game_id = _publication_game_id(job, story)
        original = len(
            projection.original_lines(
                game_id=game_id,
                story_effects_sha256=generation_input.story_effects_sha256,
            )
            - queued
        )
        _record_acceptance_phase("source-coverage", phase_started, cpu_started)
        _raise_if_cancelled(cancel_event)
        phase_started, cpu_started = perf_counter(), process_time()
        resources = generation_resources_from_snapshot(
            queue, state_items, generation_input.audio_event_omission_queue_ids
        )
        _record_acceptance_phase("resource-estimate", phase_started, cpu_started)
        return OfflinePreparationChanges(
            reused=len(saved),
            new=max(0, generation_input.ready_items - len(saved) - failed - live),
            failed=failed,
            live_fallbacks=live,
            omissions=len(omitted),
            original=original,
            replacement_candidates=replacements,
            preserved=preserved,
            resources=resources,
        )

    def publish(
        self,
        job: PregenerationJob,
        generation_input: PregenerationInput,
        generation_result: OfflineGenerationResult,
        cancel_event: Cancellation | None = None,
        live_sequence_plan: Path | None = None,
        sequence_unavailable_reason: SequenceUnavailableReason | None = None,
    ) -> OfflinePackResult:
        _validate_inputs(job, generation_input, generation_result, cancel_event)
        phase_started, cpu_started = perf_counter(), process_time()
        story, state_document, state_sha256 = _load_publication_sources(
            generation_input, generation_result
        )
        base, source_story = _load_incremental_base(self.base_pack, job, story)
        game_id = _publication_game_id(job, story)
        game_version = job.game_version or "local"
        base_identity = (
            None
            if base is None
            else base.pack.extensions["vntts.self-service"]["identity"]
        )
        if generation_input.fish_context_plan_sha256 is not None:
            live_sequence_plan = (
                live_sequence_plan or generation_input.directory / "live-sequence.json"
            )
            _verify_prepared_file(
                live_sequence_plan,
                generation_input.fish_context_plan_sha256,
                "Fish scene sequence",
            )
        sequence_document, sequence_reason = _prepare_live_sequence(
            base,
            live_sequence_plan,
            generation_input.story_index,
            source_story or story,
            game_id=game_id,
            unavailable_reason=sequence_unavailable_reason,
            current_story_sha256=generation_input.story_index_sha256,
            retain_context_graph=generation_input.fish_context_plan_sha256 is not None,
        )
        identity = _identity(
            generation_input,
            state_sha256,
            base_identity,
            sequence_document,
            sequence_reason,
            game_id=game_id,
            game_version=game_version,
        )
        destination = (
            generation_input.directory.parent / "game-packs" / (f"pack-{identity[:24]}")
        )
        _record_publication_phase("identity", phase_started, cpu_started)
        if destination.is_dir():
            phase_started, cpu_started = perf_counter(), process_time()
            result = _load_existing(
                destination, identity, game_id=game_id, game_version=game_version
            )
            _record_publication_phase(
                "reuse", phase_started, cpu_started, cache_state="disk"
            )
            return result
        phase_started, cpu_started = perf_counter(), process_time()
        state, voice_document, voices, current_omissions = _load_terminal_generation(
            generation_input,
            generation_result,
            state_document=state_document,
        )
        _verify_prepared_inputs(generation_input)
        _record_publication_phase("terminal-load", phase_started, cpu_started)
        phase_started, cpu_started = perf_counter(), process_time()
        _ensure_pack_disk_space(
            destination.parent,
            base,
            story,
            state,
            generation_result,
            generation_input,
            voice_document,
            voices,
        )
        _record_publication_phase("disk-preflight", phase_started, cpu_started)
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with staged_directory(
                destination.parent, prefix=f".{destination.name}."
            ) as staging:
                _raise_if_cancelled(cancel_event)
                story_copy = staging / "story" / "story-index.jsonl"
                voice_copy = staging / "voices" / "voice-manifest.json"
                generated_copy = staging / "generated" / "manifest.json"
                sequence_copy = staging / "story" / "live-sequence.json"
                phase_started, cpu_started = perf_counter(), process_time()
                if base is None:
                    _copy_prepared_file(
                        generation_input.story_index,
                        story_copy,
                        generation_input.story_index_sha256,
                        "story index",
                    )
                    _copy_prepared_file(
                        generation_input.voice_manifest,
                        voice_copy,
                        generation_input.voice_manifest_sha256,
                        "voice manifest",
                    )
                    _copy_voice_references(
                        generation_input.voice_manifest,
                        voice_copy,
                        voice_document,
                        voices,
                        cancel_event=cancel_event,
                    )
                    published_story = story
                else:
                    published_story, semantic_copy, semantic_document = (
                        _write_cumulative_story(
                            base,
                            source_story,
                            generation_input,
                            story_copy,
                            catalog_sha256=job.catalog_story_index_sha256,
                        )
                    )
                    _write_cumulative_voices(
                        base,
                        generation_input.voice_manifest,
                        voice_document,
                        voices,
                        voice_copy,
                        cancel_event=cancel_event,
                    )
                _verify_prepared_inputs(generation_input)
                staged_sequence = _write_prepared_sequence(
                    sequence_document, story_copy, sequence_copy, game_id=game_id
                )
                _record_publication_phase(
                    "story-and-voices", phase_started, cpu_started
                )
                _raise_if_cancelled(cancel_event)
                phase_started, cpu_started = perf_counter(), process_time()
                generated_records, live_fallbacks, omissions, names = (
                    _write_cumulative_routes(
                        base,
                        story,
                        state,
                        generation_result,
                        generated_copy,
                        current_omissions,
                        cancel_event=cancel_event,
                        audio_store_directory=(
                            generation_input.directory.parent.parent
                            if generation_input.directory.parent.name == job.job_id
                            else generation_input.directory.parent
                        )
                        / "audio-store",
                    )
                )
                _raise_if_cancelled(cancel_event)
                _write_route_manifest(
                    generated_copy,
                    published_story,
                    generation_input.queue_sha256,
                    base_identity,
                    generated_records,
                    live_fallbacks,
                    omissions,
                    names,
                )
                _record_publication_phase(
                    "audio-routes",
                    phase_started,
                    cpu_started,
                    files_examined=len(generated_records),
                    bytes_examined=sum(
                        _file_size(
                            generated_copy.parent
                            / Path(
                                *_safe_relative(
                                    record.get("audio"), "Generated WAV"
                                ).parts
                            )
                        )
                        for record in generated_records
                    ),
                )
                phase_started, cpu_started = perf_counter(), process_time()
                if base is None:
                    semantic_copy, semantic_document = _copy_semantic_evidence(
                        generation_input,
                        staging,
                        story_copy,
                    )
                components = {
                    "story_index": story_copy,
                    "voice_manifest": voice_copy,
                    "generated_audio": generated_copy,
                }
                if staged_sequence is not None:
                    components["live_sequence_plan"] = staged_sequence
                pack_metadata = {
                    "game": {
                        "id": game_id,
                        "version": game_version,
                    },
                    "producers": [{"name": "vntts-self-service", "version": "1"}],
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "vntts.self-service": {
                        "schema_version": 1,
                        "identity": identity,
                        "job_id": job.job_id,
                        "generation_input_identity": generation_input.identity,
                        "source_queue_sha256": generation_input.queue_sha256,
                        "source_state_sha256": state_sha256,
                        "approved_count": len(generated_records),
                        "live_fallback_count": len(live_fallbacks),
                        "omission_count": len(omissions),
                        "story_line_count": len(published_story.records),
                        "base_pack_identity": base_identity,
                    },
                }
                if sequence_reason is not None:
                    cast(JsonObject, pack_metadata["vntts.self-service"])[
                        "sequence_unavailable_reason"
                    ] = sequence_reason.value
                if semantic_copy is not None:
                    if semantic_document is None:
                        raise OfflinePackError(
                            "Source-audio semantic evidence is missing"
                        )
                    semantic_entries = semantic_document.get("entries")
                    if not isinstance(semantic_entries, list):
                        raise OfflinePackError(
                            "Source-audio semantic evidence entries are invalid"
                        )
                    pack_metadata["vntts.authoring"] = {
                        "source_audio_semantic_evidence": {
                            "path": "story/source-audio-semantic-evidence.json",
                            "sha256": sha256_file(semantic_copy),
                            "evidence_id": semantic_document["evidence_id"],
                            "entry_count": len(semantic_entries),
                        }
                    }
                pack_manifest = staging / "game-pack.json"
                write_game_pack(pack_manifest, pack_metadata, components)
                import_game_pack(pack_manifest)
                GeneratedAudioLibrary(load_generated_audio_document(generated_copy))
                _record_publication_phase(
                    "staged-validation", phase_started, cpu_started
                )
                _raise_if_cancelled(cancel_event)
                phase_started, cpu_started = perf_counter(), process_time()
                _verify_catalog_source(job, cumulative=base is not None)
                try:
                    rename_directory_no_replace(staging, destination)
                except AtomicPublicationError:
                    if destination.is_dir():
                        return _load_existing(
                            destination,
                            identity,
                            game_id=game_id,
                            game_version=game_version,
                        )
                    raise
                _record_publication_phase("atomic-publish", phase_started, cpu_started)
                phase_started, cpu_started = perf_counter(), process_time()
                result = _load_existing(
                    destination, identity, game_id=game_id, game_version=game_version
                )
                _record_publication_phase(
                    "published-validation", phase_started, cpu_started
                )
                return result
        except OfflineGenerationCancelled:
            raise
        except (
            AtomicPublicationError,
            BulkGenerationError,
            GamePackError,
            GeneratedAudioManifestError,
            LiveSequencePlanError,
            OSError,
            SourceAudioSemanticEvidenceError,
            StoryIndexError,
            ValueError,
            VoiceManifestError,
        ) as error:
            raise OfflinePackError(
                f"Unable to publish offline pack: {error}"
            ) from error


def load_saved_pack(manifest: str | Path) -> OfflinePackResult:
    """Load one self-service pack only after its published identity validates."""
    try:
        imported = import_game_pack(manifest)
        extension = imported.pack.extensions.get("vntts.self-service")
        identity = extension.get("identity") if isinstance(extension, dict) else None
        if not isinstance(identity, str) or not is_lowercase_sha256(identity):
            raise OfflinePackError("Saved offline pack identity is invalid")
        return _load_existing(
            imported.pack.manifest_path.parent, identity, imported=imported
        )
    except OfflinePackError:
        raise
    except (GamePackError, OSError, ValueError) as error:
        raise OfflinePackError(f"Unable to load saved offline pack: {error}") from error


def _ensure_pack_disk_space(
    destination_parent: Path,
    base: GamePackImport | None,
    story: StoryIndexDocument,
    state: GenerationState,
    generation_result: OfflineGenerationResult,
    generation_input: PregenerationInput,
    voice_document: JsonObject,
    voices: tuple[VoiceManifestEntry, ...],
) -> None:
    try:
        required = _pack_staging_bytes(
            base,
            story,
            state,
            generation_result,
            generation_input,
            voice_document,
            voices,
        )
        free = shutil.disk_usage(_existing_parent(destination_parent)).free
    except OSError as error:
        raise OfflinePackError(
            f"Unable to inspect files needed for offline pack publication: {error}"
        ) from error
    if free < required:
        raise OfflinePackError(
            "Not enough free disk space to publish the offline pack: "
            f"need about {_megabytes(required)} MB for staging, have "
            f"{_megabytes(free)} MB. Free space or choose fewer stories, then "
            "retry; saved work stays."
        )


def _pack_staging_bytes(
    base: GamePackImport | None,
    story: StoryIndexDocument,
    state: GenerationState,
    generation_result: OfflineGenerationResult,
    generation_input: PregenerationInput,
    voice_document: JsonObject,
    voices: tuple[VoiceManifestEntry, ...],
) -> int:
    copies: dict[str, Path] = {}
    metadata = [generation_input.story_index, generation_input.voice_manifest]
    if generation_input.source_audio_semantic_evidence is not None:
        metadata.append(generation_input.source_audio_semantic_evidence)
    _add_voice_reference_copies(
        copies,
        generation_input.voice_manifest,
        voice_document,
        voices,
        portable=base is not None,
    )
    if base is not None:
        metadata.extend((base.story_index, base.voice_manifest))
        base_evidence = base.story_index.parent / "source-audio-semantic-evidence.json"
        if base_evidence.is_file():
            metadata.append(base_evidence)
        base_document, base_voices = load_voice_manifest(
            base.voice_manifest,
            allow_legacy=False,
        )
        _add_voice_reference_copies(
            copies,
            base.voice_manifest,
            base_document,
            base_voices,
            portable=True,
        )
    return int(
        1_048_576
        + sum(path.stat().st_size for path in copies.values())
        + sum(path.stat().st_size for path in dict.fromkeys(metadata))
    )


def _add_voice_reference_copies(
    copies: dict[str, Path],
    source_manifest: Path,
    document: JsonObject,
    voices: tuple[VoiceManifestEntry, ...],
    *,
    portable: bool,
) -> None:
    raw_voices = document.get("voices")
    if not isinstance(raw_voices, list) or len(raw_voices) != len(voices):
        raise OfflinePackError("Offline voice manifest changed")
    for raw, voice in zip(raw_voices, voices, strict=True):
        if tuple(raw.get("references") or ()) != voice.references:
            raise OfflinePackError("Offline voice manifest changed")
        for configured in voice.references:
            relative = _safe_relative(configured, "Voice reference")
            source = source_manifest.parent / Path(*relative.parts)
            target = (
                _portable_reference_path(relative, source)
                if portable
                else str(relative)
            )
            copies[target] = source


def _megabytes(value: int) -> int:
    return max(1, (value + 999_999) // 1_000_000)


def _existing_parent(path: str | Path) -> Path:
    path = Path(path)
    while not path.exists():
        path = path.parent
    return path


def _load_terminal_generation(
    generation_input: PregenerationInput,
    generation_result: OfflineGenerationResult,
    *,
    state_document: GenerationState,
) -> tuple[
    GenerationState,
    JsonObject,
    tuple[VoiceManifestEntry, ...],
    JsonRecords,
]:
    try:
        queue = _checked_pack_queue(generation_input, before="publication")
        state = load_generation_state_from_snapshot(
            generation_result.state,
            queue,
            generation_input.queue_sha256,
            state_document=state_document,
        )
        voice_document, voices = load_voice_manifest(
            generation_input.voice_manifest,
            allow_legacy=False,
        )
        omissions = audio_event_omission_entries(state)
        if {value["queue_id"] for value in omissions} != set(
            generation_input.audio_event_omission_queue_ids
        ):
            raise OfflinePackError("Offline audio-event omission state is incomplete")
        omission_queue_ids: set[str] = set()
        for value in omissions:
            queue_id = value.get("queue_id")
            if not isinstance(queue_id, str):
                raise OfflinePackError("Offline omission queue identity is invalid")
            omission_queue_ids.add(queue_id)
        _require_terminal_generation(
            state,
            queue,
            omission_queue_ids=omission_queue_ids,
        )
        return state, voice_document, voices, omissions
    except (
        BulkGenerationError,
        GamePackError,
        GeneratedAudioManifestError,
        OSError,
        StoryIndexError,
        ValueError,
        VoiceGenerationQueueError,
        VoiceManifestError,
    ) as error:
        raise OfflinePackError(f"Unable to inspect prepared audio: {error}") from error


def _validate_inputs(
    job: PregenerationJob,
    generation_input: PregenerationInput,
    generation_result: OfflineGenerationResult,
    cancel_event: Cancellation | None = None,
) -> None:
    if not isinstance(job, PregenerationJob):
        raise OfflinePackError("Offline preparation job is invalid")
    validate_offline_generation_result(
        generation_input, generation_result, "pack", error_type=OfflinePackError
    )
    _raise_if_cancelled(cancel_event)
    _verify_catalog_source(job)


def _require_terminal_generation(
    state: GenerationState,
    queue: VoiceGenerationQueue,
    *,
    omission_queue_ids: Iterable[str] = (),
) -> None:
    if state.get("active") is not None:
        raise OfflinePackError("Offline generation is still active")
    expected = {item.queue_id for item in queue.items if item.action == "generate"}
    items = _state_items(state)
    actual = set(items)
    omission_queue_ids = set(omission_queue_ids)
    if actual != expected | omission_queue_ids:
        raise OfflinePackError("Offline generation does not cover the selected queue")
    for queue_id in sorted(actual):
        item = items[queue_id]
        status = generation_item_status(item)
        review = item.get("review_status")
        allowed = (
            {("omitted", "omitted")}
            if queue_id in omission_queue_ids
            else {("approved", "approved"), ("live_fallback", "live_fallback")}
        )
        if (status, review) not in allowed:
            raise OfflinePackError(
                f"Offline generation item is not terminal: {queue_id!r}"
            )


def _state_items(state: JsonObject) -> dict[str, JsonObject]:
    raw_items = state.get("items")
    if not isinstance(raw_items, dict) or any(
        not isinstance(queue_id, str) or not isinstance(item, dict)
        for queue_id, item in raw_items.items()
    ):
        raise OfflinePackError("Offline generation state items are malformed")
    return {
        queue_id: item
        for queue_id, item in raw_items.items()
        if isinstance(queue_id, str) and isinstance(item, dict)
    }


def _identity(
    generation_input: PregenerationInput,
    state_sha256: str,
    base_pack_identity: str | None = None,
    sequence_document: JsonObject | None = None,
    sequence_reason: SequenceUnavailableReason | None = None,
    *,
    game_id: str,
    game_version: str,
) -> str:
    payload = {
        "schema_version": 3,
        "game_id": game_id,
        "game_version": game_version,
        "generation_input_identity": generation_input.identity,
        "queue_sha256": generation_input.queue_sha256,
        "state_sha256": state_sha256,
        "story_index_sha256": generation_input.story_index_sha256,
        "voice_manifest_sha256": generation_input.voice_manifest_sha256,
        "semantic_evidence_sha256": generation_input.source_audio_semantic_evidence_sha256,
    }
    if base_pack_identity is not None:
        payload["base_pack_identity"] = base_pack_identity
    if sequence_document is not None:
        payload["live_sequence_sha256"] = canonical_document_sha256(sequence_document)
    if sequence_reason is not None:
        payload["sequence_unavailable_reason"] = sequence_reason.value
    return canonical_document_sha256(payload)


def _prepare_live_sequence(
    base: GamePackImport | None,
    current_path: Path | None,
    current_story: Path,
    published_story: StoryIndexDocument,
    *,
    game_id: str | None = None,
    unavailable_reason: SequenceUnavailableReason | None = None,
    current_story_sha256: str | None = None,
    retain_context_graph: bool = False,
) -> tuple[JsonObject | None, SequenceUnavailableReason | None]:
    """Resolve optional compatibility once, before the publication cache lookup."""
    if current_path is None:
        return None, unavailable_reason
    documents: list[JsonObject] = []
    plans: list[LiveSequencePlan] = []
    sequence_reason = None
    sources = [(current_path, current_story, current_story_sha256)]
    if base is not None and base.live_sequence_plan is not None:
        sources.append(
            (base.live_sequence_plan, base.story_index, base.pack.story_index.sha256)
        )
    for path, story_index, expected_story_sha256 in sources:
        try:
            document, plan = _safe_sequence_document(path, story_index, game_id=game_id)
        except OSError:
            return None, SequenceUnavailableReason.SOURCE_UNAVAILABLE
        except ValueError, LiveSequencePlanError:
            return None, SequenceUnavailableReason.INVALID_PLAN
        if (
            expected_story_sha256 is not None
            and plan.story_index_sha256 != expected_story_sha256
        ):
            return None, SequenceUnavailableReason.INVALID_PLAN
        if any(event.control == "manual" for event in plan.events.values()):
            sequence_reason = SequenceUnavailableReason.MANUAL_BOUNDARY
        elif sequence_reason is None and any(
            event.control != "terminal" and len(event.successors) != 1
            for event in plan.events.values()
        ):
            sequence_reason = SequenceUnavailableReason.NONLINEAR
        if sequence_reason is not None and not retain_context_graph:
            return None, sequence_reason
        documents.insert(0, document)
        plans.insert(0, plan)
    if base is not None and base.live_sequence_plan is None:
        return None, (
            reason_from_extension(base.pack.extensions.get("vntts.self-service"))
            or SequenceUnavailableReason.INCOMPLETE_COVERAGE
        )
    if len(plans) > 1:
        if plans[0].source_extract_sha256 != plans[1].source_extract_sha256:
            return None, SequenceUnavailableReason.INCOMPATIBLE_SOURCE
        if {chapter.chapter for chapter in plans[0].chapters} & {
            chapter.chapter for chapter in plans[1].chapters
        }:
            return None, SequenceUnavailableReason.OVERLAPPING_CHAPTERS
    if {chapter.chapter for plan in plans for chapter in plan.chapters} != {
        record.chapter for record in published_story.records
    }:
        return None, SequenceUnavailableReason.INCOMPLETE_COVERAGE
    events = [event for plan in plans for event in plan.events.values()]
    chapters_by_line = {
        record.line_id: record.chapter for record in published_story.records
    }
    if len({event.event_id for event in events}) != len(events) or any(
        event.line_id is not None
        and chapters_by_line.get(event.line_id) != event.chapter
        for event in events
    ):
        return None, SequenceUnavailableReason.INVALID_PLAN
    document = copy.deepcopy(documents[0])
    document["chapters"] = [
        chapter
        for source in documents
        for chapter in cast(list[object], source["chapters"])
    ]
    return document, sequence_reason


def _write_prepared_sequence(
    document: JsonObject | None,
    staged_story: Path,
    destination: Path,
    *,
    game_id: str | None = None,
) -> Path | None:
    if document is None:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_live_sequence_plan(destination, document, staged_story)
    _safe_sequence_document(destination, staged_story, game_id=game_id)
    return destination


def _safe_sequence_document(
    path: Path,
    story_index: Path,
    *,
    game_id: str | None = None,
) -> tuple[JsonObject, LiveSequencePlan]:
    payload = read_regular_bytes(path)
    document = decode_json(payload)
    if not isinstance(document, dict) or not isinstance(document.get("chapters"), list):
        raise LiveSequencePlanError("Live sequence plan document is malformed")
    plan = load_live_sequence_snapshot(
        path, story_index, payload, read_regular_bytes(story_index)
    )
    if game_id is not None and plan.game_id != game_id:
        raise OfflinePackError("Live sequence plan belongs to a different game")
    return document, plan


def _load_incremental_base(
    path: Path | None,
    job: PregenerationJob,
    selected_story: StoryIndexDocument,
) -> tuple[GamePackImport | None, StoryIndexDocument | None]:
    if path is None or not path.is_file():
        return None, None
    try:
        imported = import_game_pack(path)
        extension = imported.pack.extensions.get("vntts.self-service")
        if not isinstance(extension, dict) or not is_lowercase_sha256(
            extension.get("identity")
        ):
            return None, None
        if imported.pack.game_id != _publication_game_id(
            job, selected_story
        ) or imported.pack.game_version != (job.game_version or "local"):
            return None, None
        base_story = load_verified_story_index_document(
            imported.story_index, imported.pack.story_index.sha256
        )
        source_path = Path(job.catalog_story_index).expanduser().resolve()
        try:
            source = load_verified_story_records(
                source_path,
                job.catalog_story_index_sha256,
                tuple(
                    dict.fromkeys(
                        record.line_id
                        for document in (base_story, selected_story)
                        for record in document.records
                    )
                ),
                source_order=True,
            )
        except ValueError as error:
            raise OfflinePackError("Selected source story changed") from error
    except (GamePackError, OSError, StoryIndexError, ValueError) as error:
        raise OfflinePackError(
            f"Unable to inspect the active offline pack: {error}"
        ) from error
    if (
        source.game != selected_story.game
        or source.language != selected_story.language
        or base_story.game != source.game
        or base_story.language != source.language
    ):
        return None, None
    if (
        _publication_game_id(job, source) != imported.pack.game_id
        or _publication_game_id(job, base_story) != imported.pack.game_id
    ):
        return None, None
    source_by_id = {record.line_id: record for record in source.records}
    if any(
        record.line_id not in source_by_id
        or source_by_id[record.line_id].text_sha256 != record.text_sha256
        for record in base_story.records
    ):
        return None, None
    selected_ids = {record.line_id for record in selected_story.records}
    if source_audio_asr_needs_migration(base_story) and any(
        record.line_id not in selected_ids
        and not has_full_main_story_source_audio(record.document, reverse_story=True)
        and record.document.get("source_audio_completeness") == "full"
        and record.document.get("source_audio_semantic_evidence_entry_id") is not None
        for record in base_story.records
    ):
        raise OfflinePackError(
            "The existing pack has older source-audio verification for other stories. "
            "Select the previously prepared stories together with the new stories "
            "and prepare again. Your existing pack remains unchanged."
        )
    return imported, source


def _publication_game_id(job: PregenerationJob, story: StoryIndexDocument) -> str:
    try:
        source_id = story_game_id(story, provider_id=job.provider_id)
    except PregenerationSetupError as error:
        raise OfflinePackError(str(error)) from error
    if job.game_id is not None and source_id is not None and job.game_id != source_id:
        raise OfflinePackError(
            "Saved canonical game identity conflicts with story content"
        )
    return source_id or job.game_id or story.game or job.game


def _write_cumulative_story(
    base: GamePackImport,
    source_story: StoryIndexDocument,
    generation_input: PregenerationInput,
    story_copy: Path,
    *,
    catalog_sha256: str | None = None,
) -> tuple[StoryIndexDocument, Path | None, SourceAudioSemanticEvidence | None]:
    base_story = load_verified_story_index_document(
        base.story_index, base.pack.story_index.sha256
    )
    current_story = load_verified_story_index_document(
        generation_input.story_index, generation_input.story_index_sha256
    )
    selected_ids = {
        *(record.line_id for record in base_story.records),
        *(record.line_id for record in current_story.records),
    }
    selected_records = {record.line_id: record for record in base_story.records}
    selected_records.update(
        (record.line_id, record) for record in current_story.records
    )
    records = [
        selected_records[record.line_id].to_record()
        for record in source_story.records
        if record.line_id in selected_ids
    ]
    if {record["line_id"] for record in records} != selected_ids:
        raise OfflinePackError("Cumulative story selection changed")
    story_copy.parent.mkdir(parents=True, exist_ok=True)
    metadata, records, semantic_copy = merge_source_audio_semantics(
        source_story,
        (base_story, current_story),
        records,
        story_copy.parent,
        expected_catalog_sha256=catalog_sha256,
    )
    published_story = write_story_index_document(story_copy, metadata, records)
    semantic_document = (
        None
        if semantic_copy is None
        else load_source_audio_semantic_evidence(semantic_copy, story_copy)
    )
    return published_story, semantic_copy, semantic_document


def _write_cumulative_voices(
    base: GamePackImport,
    current_manifest: Path,
    current_document: JsonObject,
    current_voices: tuple[VoiceManifestEntry, ...],
    target_manifest: Path,
    *,
    cancel_event: Cancellation | None,
) -> None:
    base_document, base_voices = load_voice_manifest(
        base.voice_manifest,
        allow_legacy=False,
    )
    merged = _portable_voice_entries(
        base.voice_manifest,
        target_manifest,
        base_document,
        base_voices,
        cancel_event=cancel_event,
    )
    for candidate in _portable_voice_entries(
        current_manifest,
        target_manifest,
        current_document,
        current_voices,
        cancel_event=cancel_event,
    ):
        _raise_if_cancelled(cancel_event)
        names = {normalize_character_name(value) for value in _voice_names(candidate)}
        merged = [
            existing
            for existing in merged
            if names.isdisjoint(
                normalize_character_name(value) for value in _voice_names(existing)
            )
        ]
        merged.append(candidate)
    merged.sort(key=lambda value: _voice_names(value)[0].casefold())
    write_voice_manifest(target_manifest, {"version": 2, "voices": merged})


def _voice_names(entry: JsonObject) -> tuple[str, ...]:
    character = entry.get("character")
    aliases = entry.get("aliases", [])
    if (
        not isinstance(character, str)
        or not isinstance(aliases, list)
        or any(not isinstance(value, str) for value in aliases)
    ):
        raise OfflinePackError("Offline voice identity is malformed")
    return character, *aliases


def _portable_voice_entries(
    source_manifest: Path,
    target_manifest: Path,
    document: JsonObject,
    voices: tuple[VoiceManifestEntry, ...],
    *,
    cancel_event: Cancellation | None,
) -> JsonRecords:
    raw_voices = document.get("voices")
    if not isinstance(raw_voices, list) or len(raw_voices) != len(voices):
        raise OfflinePackError("Offline voice manifest changed")
    result: JsonRecords = []
    for raw, voice in zip(raw_voices, voices, strict=True):
        _raise_if_cancelled(cancel_event)
        if tuple(raw.get("references") or ()) != voice.references:
            raise OfflinePackError("Offline voice references changed")
        candidate = copy.deepcopy(raw)
        candidate.pop("reference", None)
        candidate["references"] = []
        for configured in voice.references:
            _raise_if_cancelled(cancel_event)
            relative = _safe_relative(configured, "Voice reference")
            source = source_manifest.parent / Path(*relative.parts)
            portable = _portable_reference_path(relative, source)
            _copy_file(source, target_manifest.parent / portable)
            candidate["references"].append(portable)
        result.append(candidate)
    return result


def _portable_reference_path(relative: PurePosixPath, source: Path) -> str:
    # Preparation names normalized WAVs by the original voice-library source hash.
    if (
        relative.parent == PurePosixPath("references")
        and relative.suffix == ".wav"
        and is_lowercase_sha256(relative.stem)
    ):
        return str(relative)
    return f"references/{sha256_file(source)}.wav"


def _write_route_manifest(
    manifest: Path,
    story: StoryIndexDocument,
    queue_sha256: str,
    base_identity: str | None,
    generated: JsonRecords,
    fallback: JsonRecords,
    omissions: JsonRecords,
    names: JsonObject,
) -> None:
    write_generated_audio_manifest(
        manifest,
        {
            "game": story.game,
            "language": story.language,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            **({"vntts.speaker_announcements": names} if names else {}),
            "vntts.self-service.incremental": {
                "schema_version": 1,
                "base_pack_identity": base_identity,
                "current_queue_sha256": queue_sha256,
            },
            "vntts.authoring.live_fallback": {
                "schema_version": 1,
                "mode": "explicit",
                "entries": fallback,
            },
            "vntts.authoring.audio_event_omission": {
                "schema_version": 1,
                "mode": "explicit",
                "entries": omissions,
            },
        },
        generated,
    )


def _write_cumulative_routes(
    base: GamePackImport | None,
    current_story: StoryIndexDocument,
    state: GenerationState,
    generation_result: OfflineGenerationResult,
    generated_copy: Path,
    current_omissions: JsonRecords,
    *,
    cancel_event: Cancellation | None,
    audio_store_directory: Path | None = None,
) -> tuple[JsonRecords, JsonRecords, JsonRecords, JsonObject]:
    current_line_ids = {record.line_id for record in current_story.records}
    records: JsonRecords = []
    live_fallbacks: JsonRecords = []
    omissions: JsonRecords = []
    announcements = speaker_recordings(
        generation_result.state, state.get("speaker_announcements")
    )
    audio_store = SharedAudioStore(
        audio_store_directory or generation_result.output.parent / "audio-store"
    )
    if base is not None:
        if base.generated_audio_manifest is None:
            raise OfflinePackError("Active self-service pack has no audio routes")
        base_generated = load_generated_audio_document(base.generated_audio_manifest)
        previous = speaker_recordings(
            base.generated_audio_manifest,
            base_generated.metadata.get("vntts.speaker_announcements"),
        )
        announcements = previous | announcements
        for record in base_generated.records:
            _raise_if_cancelled(cancel_event)
            if sha256_file(record.audio) != record.audio_sha256:
                raise OfflinePackError("Existing recording changed before publication")
            canonical = audio_store.put(
                record.audio_sha256, record.audio, expected_sha256=record.audio_sha256
            )
            _link_verified_file(canonical, record.audio, record.audio_sha256)
            if record.line_id not in current_line_ids:
                records.append(
                    _portable_generated_record(
                        record.to_record(),
                        record.audio,
                        generated_copy,
                        audio_store=audio_store,
                    )
                )
        live_fallbacks.extend(
            value
            for value in _document_records(
                base_generated,
                "vntts.authoring.live_fallback",
                "live fallback",
            )
            if value.get("line_id") not in current_line_ids
        )
        omissions.extend(
            value
            for value in _document_records(
                base_generated,
                "vntts.authoring.audio_event_omission",
                "audio-event omission",
            )
            if value.get("line_id") not in current_line_ids
        )
    for record in approved_manifest_entries(
        state, generation_result.output, validate_files=False
    ):
        _raise_if_cancelled(cancel_event)
        relative = _safe_relative(record["audio"], "Generated WAV")
        records.append(
            _portable_generated_record(
                record,
                generation_result.output / Path(*relative.parts),
                generated_copy,
                audio_store=audio_store,
            )
        )
    live_fallbacks.extend(_live_fallback_records(state))
    omissions.extend(copy.deepcopy(current_omissions))
    records.sort(key=lambda value: (value["line_id"], value["text_sha256"]))
    live_fallbacks.sort(key=lambda value: (value["line_id"], value["text_sha256"]))
    omissions.sort(key=lambda value: (value["line_id"], value["text_sha256"]))
    # These are optional assets of the manifest extension. They never enter
    # the pack's dialogue bindings or change its story coverage.
    names: JsonObject = {}
    for label, announcement in announcements.items():
        _raise_if_cancelled(cancel_event)
        try:
            names[label] = _portable_generated_record(
                announcement.to_record(), announcement.audio, generated_copy
            )
        except OfflinePackError:
            # A missing optional name falls back to live narration on playback.
            continue
    return records, live_fallbacks, omissions, names


def _portable_generated_record(
    record: JsonObject,
    source: Path,
    generated_copy: Path,
    *,
    audio_store: SharedAudioStore | None = None,
) -> JsonObject:
    candidate = copy.deepcopy(record)
    portable = f"audio/{candidate['audio_sha256']}.wav"
    destination = generated_copy.parent / portable
    digest = candidate.get("audio_sha256")
    if not isinstance(digest, str):
        raise OfflinePackError("Generated audio digest is invalid")
    try:
        if sha256_file(source) != digest:
            raise OfflinePackError("Generated recording changed before publication")
        if audio_store is not None:
            canonical = audio_store.put(digest, source, expected_sha256=digest)
            _link_verified_file(canonical, source, digest)
            source = canonical
        _link_verified_file(source, destination, digest)
    except (OSError, ValueError) as error:
        raise OfflinePackError(
            f"Unable to link generated recording: {error}"
        ) from error
    candidate["audio"] = portable
    return candidate


def _document_records(
    document: GeneratedAudioDocument, field: str, label: str
) -> JsonRecords:
    extension = document.producer_metadata.get(field)
    if extension is None:
        return []
    entries = extension.get("entries") if isinstance(extension, dict) else None
    if not isinstance(entries, list):
        raise OfflinePackError(f"Active pack {label} ledger is malformed")
    return copy.deepcopy(entries)


def _live_fallback_records(state: GenerationState) -> JsonRecords:
    records: JsonRecords = []
    for item in _state_items(state).values():
        decision = item.get("live_fallback")
        if not isinstance(decision, dict):
            continue
        records.append(
            {
                **copy.deepcopy(decision),
                "decision_sha256": canonical_document_sha256(decision),
            }
        )
    return records


def _copy_voice_references(
    source_manifest: Path,
    target_manifest: Path,
    document: JsonObject,
    voices: tuple[VoiceManifestEntry, ...],
    *,
    cancel_event: Cancellation | None,
) -> None:
    raw_voices = document.get("voices")
    if not isinstance(raw_voices, list) or len(raw_voices) != len(voices):
        raise OfflinePackError("Offline voice manifest changed")
    for raw, voice in zip(raw_voices, voices, strict=True):
        _raise_if_cancelled(cancel_event)
        if tuple(raw.get("references") or ()) != voice.references:
            raise OfflinePackError("Offline voice references changed")
        for configured in voice.references:
            _raise_if_cancelled(cancel_event)
            relative = _safe_relative(configured, "Voice reference")
            _copy_file(
                source_manifest.parent / Path(*relative.parts),
                target_manifest.parent / Path(*relative.parts),
            )


def _copy_semantic_evidence(
    generation_input: PregenerationInput, staging: Path, story_copy: Path
) -> tuple[Path | None, SourceAudioSemanticEvidence | None]:
    source = generation_input.source_audio_semantic_evidence
    if source is None:
        return None, None
    destination = staging / "story" / "source-audio-semantic-evidence.json"
    expected = generation_input.source_audio_semantic_evidence_sha256
    if expected is None:
        raise OfflinePackError("Prepared source-audio semantic evidence changed")
    _copy_prepared_file(source, destination, expected, "source-audio semantic evidence")
    return destination, load_source_audio_semantic_evidence(destination, story_copy)


def _verify_prepared_inputs(generation_input: PregenerationInput) -> None:
    try:
        generation_input.verify_files()
    except PregenerationQueueError as error:
        raise OfflinePackError(str(error)) from error


def _copy_prepared_file(
    source: Path, destination: Path, expected_sha256: str, label: str
) -> None:
    if _copy_file(source, destination) != expected_sha256:
        raise OfflinePackError(f"Prepared staged {label} changed")


def _verify_catalog_source(job: PregenerationJob, *, cumulative: bool = False) -> None:
    if job.source_story_index is not None or cumulative:
        _verify_prepared_file(
            Path(job.catalog_story_index),
            job.catalog_story_index_sha256,
            "source story catalog",
        )


def _verify_prepared_file(path: Path, expected_sha256: str, label: str) -> None:
    try:
        actual_sha256 = sha256_file(path)
    except OSError as error:
        raise OfflinePackError(f"Prepared {label} is unavailable") from error
    if actual_sha256 != expected_sha256:
        raise OfflinePackError(f"Prepared {label} changed")


def _copy_file(source: str | Path, destination: Path) -> str:
    source = Path(source)
    if not source.is_file() or source.is_symlink():
        raise OfflinePackError(f"Offline pack source is unsafe: {source}")
    source = source.resolve()
    before = sha256_file(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(destination) != before:
            raise OfflinePackError(f"Offline pack destination conflicts: {destination}")
    else:
        copy_regular_file(source, destination)
    if sha256_file(source) != before or sha256_file(destination) != before:
        raise OfflinePackError(f"Offline pack source changed: {source}")
    return before


def _link_verified_file(
    source: str | Path, destination: Path, expected_sha256: str
) -> None:
    try:
        link_shared_audio(Path(source), destination, expected_sha256=expected_sha256)
    except (OSError, ValueError) as error:
        raise OfflinePackError(f"Unable to link offline pack audio: {error}") from error


def _safe_relative(value: object, label: str) -> PurePosixPath:
    return PurePosixPath(
        *safe_relative_path(value, label, error_type=OfflinePackError).parts
    )


def _load_existing(
    destination: Path,
    identity: str,
    *,
    imported: GamePackImport | None = None,
    game_id: str | None = None,
    game_version: str | None = None,
) -> OfflinePackResult:
    imported = imported or import_game_pack(destination / "game-pack.json")
    extension = imported.pack.extensions.get("vntts.self-service")
    if not isinstance(extension, dict) or extension.get("identity") != identity:
        raise OfflinePackError("Existing offline pack identity changed")
    if (game_id is not None and imported.pack.game_id != game_id) or (
        game_version is not None and imported.pack.game_version != game_version
    ):
        raise OfflinePackError("Existing offline pack game identity changed")
    story = load_verified_story_index_document(
        imported.story_index, imported.pack.story_index.sha256
    )
    story_lines = len(story.records)
    declared_story_lines = extension.get("story_line_count", story_lines)
    if type(declared_story_lines) is not int or declared_story_lines != story_lines:
        raise OfflinePackError("Existing offline pack coverage changed")
    generated = load_generated_audio_document(imported.generated_audio_manifest)
    library = GeneratedAudioLibrary(generated)
    for declared, actual in (
        (extension.get("approved_count"), len(generated.records)),
        (extension.get("live_fallback_count"), len(library.live_fallbacks)),
        (extension.get("omission_count", 0), len(library.audio_event_omissions)),
    ):
        if type(declared) is not int or declared != actual:
            raise OfflinePackError("Existing offline pack route counts changed")
    source_audio_coverage = validated_source_audio_coverage(
        imported.story_index, story, game_id=imported.pack.game_id
    )
    pack = _StoryAudioPack(
        imported.pack.manifest_path,
        True,
        story,
        {record.line_id: record for record in story.records},
        source_audio_coverage,
        library,
    )
    routes = {
        record.line_id: _story_audio_route(
            record, record, story, source_audio_coverage, pack
        )
        for record in story.records
    }
    ready_line_ids = tuple(
        line_id
        for line_id, route in routes.items()
        if route in {"original", "generated", "non_spoken", "omitted"}
    )
    fallback_line_ids = frozenset(
        line_id for line_id, route in routes.items() if route == "live"
    )
    return OfflinePackResult(
        identity=identity,
        directory=destination,
        manifest=imported.pack.manifest_path,
        imported=imported,
        approved=sum(route == "generated" for route in routes.values()),
        live_fallbacks=len(fallback_line_ids),
        story_lines=story_lines,
        omissions=sum(route == "omitted" for route in routes.values()),
        ready_line_ids=ready_line_ids,
        original_audio_lines=sum(route == "original" for route in routes.values()),
        fallback_line_ids=fallback_line_ids,
        line_routes=routes,
        narrator_line_ids=frozenset(
            record.line_id for record in story.records if is_narrator(record.speaker)
        ),
    )


def _raise_if_cancelled(cancel_event: Cancellation | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise OfflineGenerationCancelled("Offline pack publication was cancelled")


def _file_size(path: str | Path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _record_publication_phase(
    name: str, started: float, cpu_started: float, **details: object
) -> None:
    record_background_operation(
        f"pregeneration-publication-{name}",
        (perf_counter() - started) * 1000,
        "complete",
        cpu_ms=(process_time() - cpu_started) * 1000,
        **details,
    )


def _record_acceptance_phase(
    name: str, started: float, cpu_started: float, **details: object
) -> None:
    record_background_operation(
        f"pregeneration-acceptance-{name}",
        (perf_counter() - started) * 1000,
        "complete",
        cpu_ms=(process_time() - cpu_started) * 1000,
        **details,
    )


__all__ = [
    "OfflinePackError",
    "OfflinePackPublisher",
    "OfflinePackResult",
    "load_saved_pack",
]
