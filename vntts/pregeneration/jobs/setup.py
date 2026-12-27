"""Player-facing content selection and durable self-service preparation state."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import cached_property, lru_cache
from pathlib import Path
from string import hexdigits
from typing import TYPE_CHECKING

from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
)
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
)

from vntts.application_directories import (
    get_local_data_directory,
    resolve_data_reference,
)
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_queue import GenerationQueueIndex
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_fields import (
    nonnegative_int,
    optional_text,
    required_text,
    string_mapping,
    text_tuple,
)
from vntts.document_identity import is_sha256, sha256_file
from vntts.games import reverse1999
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.generation_database import read_completed_queue_ids
from vntts.generation_database import state_path as generation_state_path
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.content.original_speech import (
    GAME_EFFECT,
    available_effect_lines,
    has_authoritative_source_audio,
    read_source_audio_evidence_bytes,
    validated_source_audio_coverage,
)
from vntts.reading.content.story_content import GameContent
from vntts.reading.content.story_index import (
    inspect_story_index,
    load_verified_story_records,
)
from vntts.reading.content.story_selections import legacy_map_selection_replacement
from vntts.reading.content.story_source import (
    PathInput,
    StoryContentChanged,
    has_selection_origin,
)
from vntts.settings import AppSettings

if TYPE_CHECKING:
    from vntts.pregeneration.jobs.queue import PregenerationInput

job_schema_version = 1
# ponytail: assumes 12 text chars/sec and PCM16 mono 24 kHz; upgrade with measured
# durations and the selected backend's output format if storage estimates matter.
ROUGH_SPEECH_CHARACTERS_PER_SECOND = 12
PCM16_MONO_24KHZ_BYTES_PER_SECOND = 48_000


class GenerationQueueUnavailable(PregenerationSetupError):
    """The input queue could not be read for a storage estimate."""


@dataclass(frozen=True)
class ContentDiscovery:
    content: tuple[GameContent, ...]
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreparationEstimate:
    selected_lines: int
    original_audio_lines: int
    generation_lines: int
    speaker_count: int
    estimated_generation_minutes: int
    estimated_disk_bytes: int
    generation_text_characters: int = 0
    rough_audio_seconds: int = 0


@dataclass(frozen=True)
class GenerationResourceEstimate:
    total_items: int
    remaining_items: int
    total_text_characters: int
    remaining_text_characters: int
    rough_audio_seconds: int
    remaining_rough_audio_seconds: int
    estimated_disk_bytes: int
    remaining_disk_bytes: int


@dataclass(frozen=True)
class PregenerationJob:
    job_id: str
    created_at: str
    updated_at: str
    status: str
    provider_id: str
    game: str
    game_version: str | None
    story_index: str
    story_index_sha256: str
    selected_story_ids: tuple[str, ...]
    selected_line_ids: tuple[str, ...]
    estimate: PreparationEstimate
    source_story_index: str | None = None
    source_story_index_sha256: str | None = None
    game_id: str | None = None

    @property
    def catalog_story_index(self) -> str:
        return self.source_story_index or self.story_index

    @property
    def catalog_story_index_sha256(self) -> str:
        return self.source_story_index_sha256 or self.story_index_sha256

    @classmethod
    def from_document(cls, document: Mapping[str, object]) -> PregenerationJob:
        estimate = document.get("estimate")
        if not isinstance(estimate, Mapping):
            raise PregenerationSetupError("Saved preparation estimate is invalid")
        estimate = string_mapping(estimate)
        try:
            source_story_index = (
                required_text(document, "source_story_index")
                if "source_story_index" in document
                else None
            )
            source_story_index_sha256 = (
                _sha256_text(document, "source_story_index_sha256")
                if "source_story_index_sha256" in document
                else None
            )
            if (source_story_index is None) != (source_story_index_sha256 is None):
                raise ValueError("Saved source story identity is incomplete")
            return cls(
                job_id=required_text(document, "job_id"),
                created_at=required_text(document, "created_at"),
                updated_at=required_text(document, "updated_at"),
                status=required_text(document, "status"),
                provider_id=required_text(document, "provider_id"),
                game=required_text(document, "game"),
                game_id=required_text(document, "game_id")
                if "game_id" in document
                else None,
                game_version=optional_text(document.get("game_version")),
                story_index=required_text(document, "story_index"),
                story_index_sha256=_sha256_text(document, "story_index_sha256"),
                selected_story_ids=text_tuple(document, "selected_story_ids"),
                selected_line_ids=text_tuple(document, "selected_line_ids"),
                source_story_index=source_story_index,
                source_story_index_sha256=source_story_index_sha256,
                estimate=PreparationEstimate(
                    selected_lines=nonnegative_int(estimate, "selected_lines"),
                    original_audio_lines=nonnegative_int(
                        estimate, "original_audio_lines"
                    ),
                    generation_lines=nonnegative_int(estimate, "generation_lines"),
                    speaker_count=nonnegative_int(estimate, "speaker_count"),
                    estimated_generation_minutes=nonnegative_int(
                        estimate, "estimated_generation_minutes"
                    ),
                    estimated_disk_bytes=nonnegative_int(
                        estimate, "estimated_disk_bytes"
                    ),
                    generation_text_characters=_optional_nonnegative_int(
                        estimate, "generation_text_characters"
                    ),
                    rough_audio_seconds=_optional_nonnegative_int(
                        estimate, "rough_audio_seconds"
                    ),
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise PregenerationSetupError(
                f"Saved preparation state is invalid: {error}"
            ) from error

    def to_document(self) -> dict[str, object]:
        document: dict[str, object] = {
            "job_id": self.job_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "provider_id": self.provider_id,
            "game": self.game,
            "game_version": self.game_version,
            "story_index": self.story_index,
            "story_index_sha256": self.story_index_sha256,
            "selected_story_ids": list(self.selected_story_ids),
            "selected_line_ids": list(self.selected_line_ids),
            "estimate": asdict(self.estimate),
        }
        if self.source_story_index is not None:
            document["source_story_index"] = self.source_story_index
            document["source_story_index_sha256"] = self.source_story_index_sha256
        if self.game_id is not None:
            document["game_id"] = self.game_id
        return document


@lru_cache(maxsize=8)
def _cached_story_index(
    path: str,
    provider_id: str,
    expected_sha256: str,
    evidence_sha256: str,
    extractor_available: bool,
    game_id: str | None = None,
) -> GameContent:
    evidence_payload = read_source_audio_evidence_bytes(path)
    if hashlib.sha256(evidence_payload).hexdigest() != evidence_sha256:
        raise PregenerationSetupError(
            "Story audio evidence changed while it was being inspected. Refresh to retry."
        )
    content = inspect_story_index(
        path,
        provider_id=provider_id,
        game_id=game_id,
        source_audio_evidence_payload=evidence_payload,
    )
    if content.story_index_sha256 != expected_sha256:
        raise PregenerationSetupError(
            "Story content changed while it was being inspected. Refresh to retry."
        )
    return content


def discover_game_content(
    settings: AppSettings | object,
    *,
    environment: Mapping[str, str] | None = None,
    extra_paths: Iterable[PathInput] = (),
) -> ContentDiscovery:
    """Discover bounded, known story-index locations without scanning user files."""
    environment = os.environ if environment is None else environment
    candidates: list[tuple[PathInput, str]] = []
    if isinstance(settings, AppSettings) and settings.story_index:
        candidates.append((settings.story_index, "configured-story-index"))
    candidates.extend((path, "selected-story-index") for path in extra_paths)
    known_indexes = reverse_catalog.index_paths(
        get_local_data_directory() / "game-content", environment
    )
    trusted_game_paths = {path.resolve() for path in known_indexes}
    candidates.extend((path, reverse1999.GAME_ID) for path in known_indexes)

    discovered: list[GameContent] = []
    errors: list[str] = []
    seen: set[Path] = set()
    for raw_path, provider_id in candidates:
        path = Path(raw_path).expanduser().resolve()
        if path in seen:
            continue
        if not path.is_file():
            if provider_id == "configured-story-index":
                logging.getLogger(__name__).error(
                    "Configured story content was not found: %s", path
                )
            continue
        seen.add(path)
        if reverse_catalog.is_outdated(path):
            logging.getLogger(__name__).warning(
                "Ignoring outdated Reverse: 1999 story index %s", path
            )
            errors.append(
                "Outdated Reverse: 1999 story content was ignored. Import the "
                "installed game again to rebuild its story catalog."
            )
            continue
        try:
            provider_id = (
                reverse1999.GAME_ID if path in trusted_game_paths else provider_id
            )
            checksum = sha256_file(path)
            game_id = _configured_pack_game_id(settings, path, checksum)
            if has_selection_origin(path):
                content = inspect_story_index(
                    path, provider_id=provider_id, game_id=game_id
                )
                if content.story_index_sha256 != checksum:
                    raise StoryContentChanged("Selected story changed during discovery")
            else:
                content = _cached_story_index(
                    str(path),
                    provider_id,
                    checksum,
                    hashlib.sha256(read_source_audio_evidence_bytes(path)).hexdigest(),
                    reverse1999.extractor_available(),
                    game_id,
                )
            discovered.append(content)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).exception(
                "Unable to discover story content %s (provider %s)", path, provider_id
            )
            errors.append(str(error))
        except PregenerationSetupError as error:
            errors.append(str(error))
    discovered.sort(key=lambda content: len(content.selections), reverse=True)
    return ContentDiscovery(tuple(discovered), tuple(errors))


def _configured_pack_game_id(
    settings: AppSettings | object,
    path: Path,
    checksum: str,
) -> str | None:
    if (
        isinstance(settings, AppSettings)
        and settings.game_pack
        and settings.story_index
        and path == Path(settings.story_index).expanduser().resolve()
    ):
        from vntts.game_pack import GamePackError, import_game_pack

        try:
            imported = import_game_pack(settings.game_pack)
            if (
                imported.story_index == path
                and imported.pack.story_index.sha256 == checksum
            ):
                game_id: str = imported.pack.game_id
                return game_id
        except (
            GamePackError,
            OSError,
            ValueError,
        ) as error:
            logging.getLogger(__name__).exception(
                "Unable to admit configured game pack %s for story index %s",
                settings.game_pack,
                path,
            )
            raise PregenerationSetupError(
                f"Configured game pack is invalid: {error}"
            ) from error
    return None


def estimate_preparation(
    content: GameContent, selected_story_ids: Iterable[object]
) -> PreparationEstimate:
    selected_ids = _normalized_selection_ids(content, selected_story_ids)
    selected_id_set = set(selected_ids)
    selected = tuple(
        value for value in content.selections if value.selection_id in selected_id_set
    )
    generation_lines = sum(value.generation_lines for value in selected)
    speakers: set[str] = set()
    for value in selected:
        if value.generation_lines:
            speakers.update(value.speakers)
    text_characters = sum(value.generation_text_characters for value in selected)
    rough_audio_seconds = _rough_audio_seconds(text_characters)
    return PreparationEstimate(
        selected_lines=sum(value.line_count for value in selected),
        original_audio_lines=sum(value.original_audio_lines for value in selected),
        generation_lines=generation_lines,
        speaker_count=max(
            len(speakers), max((value.speaker_count for value in selected), default=0)
        ),
        # Retained for saved-job compatibility. Runtime duration depends on the
        # selected model and hardware, so callers should present text and storage only.
        estimated_generation_minutes=0,
        estimated_disk_bytes=rough_audio_seconds * PCM16_MONO_24KHZ_BYTES_PER_SECOND,
        generation_text_characters=text_characters,
        rough_audio_seconds=rough_audio_seconds,
    )


def estimate_generation_resources(
    generation_input: PregenerationInput,
) -> GenerationResourceEstimate:
    """Estimate remaining PCM WAV storage from the exact private queue."""
    try:
        index = generation_input.checked_queue_index()
    except ValueError as error:
        raise GenerationQueueUnavailable(
            "Generation queue changed before estimating storage"
        ) from error
    except (BulkGenerationError, OSError, VoiceGenerationQueueError) as error:
        raise GenerationQueueUnavailable(
            f"Unable to estimate remaining offline audio storage: {error}"
        ) from error
    try:
        state_path = generation_state_path(generation_input.output_directory)
        completed = (
            read_completed_queue_ids(
                state_path,
                queue_sha256=generation_input.queue_sha256,
                allowed_queue_ids=index.ids,
            )
            if state_path.exists()
            else set()
        )
    except (OSError, ValueError) as error:
        raise PregenerationSetupError(
            f"Unable to estimate remaining offline audio storage: {error}"
        ) from error
    return _indexed_generation_resources(
        index, completed, generation_input.audio_event_omission_queue_ids
    )


def _indexed_generation_resources(
    index: GenerationQueueIndex,
    completed: Iterable[str],
    omissions: Collection[str],
) -> GenerationResourceEstimate:
    # The checked queue already accounts for all generated text. Only saved
    # and explicitly omitted entries can change the remaining space.
    total_items = index.count({"generate"})
    total_characters = index.generation_text_characters
    omitted = set(omissions)
    for queue_id in omitted:
        item = index.by_id.get(queue_id)
        if item is not None and item.action == "generate":
            total_items -= 1
            total_characters -= len(item.text)
    remaining_items = total_items
    remaining_characters = total_characters
    for queue_id in completed:
        saved = index.by_id[queue_id]
        if saved.action == "generate" and queue_id not in omitted:
            remaining_items -= 1
            remaining_characters -= len(saved.text)
    return _resource_estimate(
        total_items, total_characters, remaining_items, remaining_characters
    )


def generation_resources_from_snapshot(
    queue: VoiceGenerationQueue | GenerationQueueIndex,
    state_items: Mapping[str, Mapping[str, object]],
    omission_queue_ids: Collection[str],
) -> GenerationResourceEstimate:
    """Estimate remaining PCM WAV storage from a captured queue and state."""
    terminal = {"generated", "approved", "live_fallback", "omitted", "not_reproducible"}

    if isinstance(queue, GenerationQueueIndex):
        completed = (
            key
            for key, result in state_items.items()
            if result.get("status") in terminal
        )
        return _indexed_generation_resources(queue, completed, omission_queue_ids)

    # A read-only pack forecast can use raw rows without building an index.
    omissions = set(omission_queue_ids)
    total_items = remaining_items = 0
    total_characters = remaining_characters = 0
    for item in queue.items:
        if item.action != "generate" or item.queue_id in omissions:
            continue
        length = len(item.text)
        total_items += 1
        total_characters += length
        saved = state_items.get(item.queue_id)
        if saved is None or saved.get("status") not in terminal:
            remaining_items += 1
            remaining_characters += length
    return _resource_estimate(
        total_items, total_characters, remaining_items, remaining_characters
    )


def _resource_estimate(
    total_items: int,
    total_characters: int,
    remaining_items: int,
    remaining_characters: int,
) -> GenerationResourceEstimate:
    total_seconds = _rough_audio_seconds(total_characters)
    remaining_seconds = _rough_audio_seconds(remaining_characters)
    return GenerationResourceEstimate(
        total_items=total_items,
        remaining_items=remaining_items,
        total_text_characters=total_characters,
        remaining_text_characters=remaining_characters,
        rough_audio_seconds=total_seconds,
        remaining_rough_audio_seconds=remaining_seconds,
        estimated_disk_bytes=total_seconds * PCM16_MONO_24KHZ_BYTES_PER_SECOND,
        remaining_disk_bytes=remaining_seconds * PCM16_MONO_24KHZ_BYTES_PER_SECOND,
    )


@dataclass(frozen=True)
class _DialogueRevision:
    path: Path
    sha256: str
    game_id: str | None
    line_ids: tuple[str, ...]
    origin: tuple[Path, str] | None
    files: tuple[SourceSignature | str | None, ...]

    @classmethod
    def capture(cls, job: PregenerationJob, path: Path) -> _DialogueRevision | None:
        origin = None
        if job.source_story_index and job.source_story_index_sha256:
            origin = (
                resolve_data_reference(job.source_story_index),
                job.source_story_index_sha256,
            )
        # A selected snapshot depends on both its own annotations and the
        # original catalog, including the absence of an evidence file.
        files: list[SourceSignature | str | None] = []
        try:
            for index in (path, origin[0]) if origin else (path,):
                files.append(reusable_file_signature(index) or sha256_file(index))
                evidence = index.with_name("source-audio-semantic-evidence.json")
                try:
                    files.append(
                        reusable_file_signature(evidence) or sha256_file(evidence)
                    )
                except FileNotFoundError:
                    files.append(None)
        except OSError, ValueError:
            return None
        return cls(
            path,
            job.story_index_sha256,
            job.game_id,
            job.selected_line_ids,
            origin,
            tuple(files),
        )


@dataclass(frozen=True)
class _PreparationDialogue:
    story: StoryIndexDocument
    selected: tuple[StoryIndexRecord, ...]
    evidence: bytes | None
    game_id: str | None

    @cached_property
    def source_audio_coverage(self) -> dict[str, str]:
        return validated_source_audio_coverage(
            self.story.path,
            self.story,
            evidence_payload=self.evidence,
            game_id=self.game_id,
        )

    @cached_property
    def effect_line_ids(self) -> frozenset[str]:
        return frozenset(
            record.line_id
            for record in self.selected
            if record.speakable
            and self.source_audio_coverage.get(record.line_id) == GAME_EFFECT
        )

    @cached_property
    def to_voice(self) -> tuple[StoryIndexRecord, ...]:
        coverage = self.source_audio_coverage
        completion = self.story.metadata.get("source_audio_completion")
        return tuple(
            record
            for record in self.selected
            if record.speakable
            and not has_authoritative_source_audio(record, completion, coverage)
        )


class PregenerationJobStore(PreparedAudioStore):
    def __init__(
        self,
        root: PathInput | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        super().__init__(root)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._dialogue: tuple[_DialogueRevision, _PreparationDialogue] | None = None

    def _selected_dialogue(
        self, job: PregenerationJob
    ) -> tuple[_PreparationDialogue, bool]:
        """Share only the current selection between voice planning and queue creation."""
        from vntts.selected_story_snapshot import selected_story_origin

        path = resolve_data_reference(job.story_index)
        revision = _DialogueRevision.capture(job, path)
        previous = self._dialogue
        if previous is not None and previous[0] == revision:
            dialogue = previous[1]
            # Only the selected captions can change this queue between resumes.
            if dialogue.effect_line_ids != available_effect_lines(
                dialogue.selected, dialogue.story.metadata, game_id=job.game_id
            ):
                dialogue = replace(dialogue)
                self._dialogue = previous[0], dialogue
            return dialogue, True
        self._dialogue = None
        story = load_verified_story_records(
            path, job.story_index_sha256, job.selected_line_ids
        )
        by_id = {record.line_id: record for record in story.records}
        try:
            selected = tuple(by_id[line_id] for line_id in job.selected_line_ids)
        except KeyError as error:
            raise StoryContentChanged(
                "Selected dialogue changed after offline preparation was planned"
            ) from error
        binding = story.metadata.get("source_audio_semantics")
        evidence = (
            read_source_audio_evidence_bytes(path)
            if isinstance(binding, dict)
            else None
        )
        bound = evidence is None or hashlib.sha256(evidence).hexdigest() == binding.get(
            "evidence_sha256"
        )
        if not bound and "selection_origin" in story.metadata:
            raise StoryContentChanged("Selected story evidence changed while read")
        dialogue = _PreparationDialogue(story, selected, evidence, job.game_id)
        if (
            revision is not None
            and bound
            and revision.origin == selected_story_origin(story)
            and revision == _DialogueRevision.capture(job, path)
        ):
            self._dialogue = revision, dialogue
        return dialogue, False

    def selection_for_content(self, content: GameContent) -> tuple[str, ...] | None:
        saved = self._catalog_call(
            self.catalog.selection, content.catalog_story_index_sha256
        )
        if not saved:
            return saved
        return _normalized_selection_ids(content, saved, restore_legacy_map_ids=True)

    def save_selection(
        self, content: GameContent, selected_story_ids: Iterable[object]
    ) -> None:
        requested = tuple(selected_story_ids)
        selected = _normalized_selection_ids(content, requested) if requested else ()
        self._catalog_call(
            self.catalog.save_selection, content.catalog_story_index_sha256, selected
        )

    def create_or_resume(
        self, content: GameContent, selected_story_ids: Iterable[object]
    ) -> PregenerationJob:
        selected_ids = _normalized_selection_ids(content, selected_story_ids)
        selected_id_set = set(selected_ids)
        selected = tuple(
            value
            for value in content.selections
            if value.selection_id in selected_id_set
        )
        line_ids = tuple(line_id for value in selected for line_id in value.line_ids)
        identity = hashlib.sha256()
        identity.update(content.story_index_sha256.encode("ascii"))
        if content.audio_policy_binding is not None:
            # The same bytes opened standalone can require a different queue.
            identity.update(b"\0pack-audio\0" + content.audio_policy_binding.encode())
        for selection_id in selected_ids:
            identity.update(b"\0")
            identity.update(selection_id.encode("utf-8"))
        job_id = identity.hexdigest()[:24]
        job = self._find_job(job_id)
        if job is not None and not content.shares_audio_policy(job.game_id):
            # Older pack jobs used the unqualified key. Preserve their recordings
            # while giving the standalone story its own resumable job.
            identity.update(b"\0standalone")
            job_id = identity.hexdigest()[:24]
            job = self._find_job(job_id)
        if job is not None:
            if (
                job.story_index_sha256 != content.story_index_sha256
                or job.selected_story_ids != selected_ids
                or job.selected_line_ids != line_ids
                or job.catalog_story_index_sha256 != content.catalog_story_index_sha256
                or Path(job.catalog_story_index).expanduser().resolve()
                != content.catalog_story_index.expanduser().resolve()
            ):
                raise PregenerationSetupError(
                    "Saved preparation identity conflicts with the selected story"
                )
            if (
                job.game_id is not None
                and content.game_id is not None
                and job.game_id != content.game_id
            ):
                raise PregenerationSetupError(
                    "Saved canonical game identity conflicts with the selected story"
                )
            if (
                job.provider_id != content.provider_id
                and content.provider_id == reverse1999.GAME_ID
            ) or (job.game_id is None and content.game_id is not None):
                job = replace(
                    job,
                    provider_id=content.provider_id
                    if content.provider_id == reverse1999.GAME_ID
                    else job.provider_id,
                    game_id=content.game_id or job.game_id,
                )
                self._catalog_call(self.catalog.save_job, job.to_document())
            if job.status == "cleared":
                job = replace(job, status="planned")
                self._catalog_call(self.catalog.save_job, job.to_document())
            return job
        timestamp = self.clock().astimezone(timezone.utc).isoformat()
        job = PregenerationJob(
            job_id=job_id,
            created_at=timestamp,
            updated_at=timestamp,
            status="planned",
            provider_id=content.provider_id,
            game=content.game,
            game_id=content.game_id,
            game_version=content.game_version,
            story_index=str(content.story_index),
            story_index_sha256=content.story_index_sha256,
            selected_story_ids=selected_ids,
            selected_line_ids=line_ids,
            estimate=estimate_preparation(content, selected_ids),
            source_story_index=str(content.source_story_index)
            if content.source_story_index is not None
            else None,
            source_story_index_sha256=content.source_story_index_sha256,
        )
        self._catalog_call(self.catalog.save_job, job.to_document(), replace=False)
        return self.load(job_id)

    def selected_content(self, job: PregenerationJob) -> GameContent:
        """Prepare strict, source-bound dialogue inside a background worker."""
        from vntts.selected_story_snapshot import create_selected_story_snapshot

        self._catalog_call(self.catalog.initialize)
        snapshot_identity = hashlib.sha256(
            json.dumps(
                [job.story_index_sha256, job.selected_story_ids, job.selected_line_ids],
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()[:24]
        try:
            snapshot = create_selected_story_snapshot(
                resolve_data_reference(job.story_index),
                job.story_index_sha256,
                job.selected_line_ids,
                job.selected_story_ids,
                self.root / "story-snapshots" / snapshot_identity,
            )
            content = inspect_story_index(
                snapshot, provider_id=job.provider_id, game_id=job.game_id
            )
        except (OSError, StoryIndexError, ValueError) as error:
            raise PregenerationSetupError(
                f"Unable to prepare selected story snapshot: {error}"
            ) from error
        if set(job.selected_line_ids) != {
            line_id
            for selection in content.selections
            for line_id in selection.line_ids
        }:
            raise PregenerationSetupError("Selected story snapshot changed its lines")
        return content

    def _find_job(self, job_id: str) -> PregenerationJob | None:
        self.directory_for(job_id)
        document = self._catalog_call(self.catalog.load_job, job_id)
        return (
            PregenerationJob.from_document(document) if document is not None else None
        )

    def load(self, job_id: str) -> PregenerationJob:
        job = self._find_job(job_id)
        if job is None:
            raise PregenerationSetupError("Offline audio preparation was not found")
        if job.job_id != job_id:
            raise PregenerationSetupError("Saved preparation identity changed")
        return job

    def latest_for_content(self, content: GameContent) -> PregenerationJob | None:
        return max(
            self.jobs_for_content(content),
            key=lambda value: value.updated_at,
            default=None,
        )

    def _saved_jobs(self) -> Iterator[PregenerationJob]:
        for document in self._catalog_call(self.catalog.jobs):
            yield PregenerationJob.from_document(document)

    def jobs_for_content(self, content: GameContent) -> tuple[PregenerationJob, ...]:
        jobs = (
            PregenerationJob.from_document(document)
            for document in self._catalog_call(
                self.catalog.jobs, content.catalog_story_index_sha256
            )
        )
        return tuple(job for job in jobs if content.shares_audio_policy(job.game_id))

    def remember_story_source(self, path: PathInput) -> None:
        self._catalog_call(
            self.catalog.remember_story_source, str(Path(path).expanduser().resolve())
        )

    def source_story_indexes(self) -> tuple[Path, ...]:
        sources = (
            *(
                resolve_data_reference(job.catalog_story_index)
                for job in self._saved_jobs()
            ),
            *(
                resolve_data_reference(path)
                for path in self._catalog_call(self.catalog.story_sources)
            ),
        )
        return tuple(dict.fromkeys(source for source in sources if source.is_file()))

    def prepared_story_ids(self, content: GameContent) -> frozenset[str]:
        return frozenset(
            selection_id
            for selection_id, status in self.story_statuses(content).items()
            if status == "ready"
        )

    def story_statuses(self, content: GameContent) -> dict[str, str]:
        checksum = content.catalog_story_index_sha256
        statuses: dict[str, str] = {}
        for job in self._catalog_call(self.catalog.story_jobs, checksum):
            if job.status == "cleared":
                continue
            for selection_id in job.selected_story_ids:
                if job.status == "prepared":
                    statuses[selection_id] = "ready"
                else:
                    statuses.setdefault(selection_id, "in_progress")
        for row in self._catalog_call(self.catalog.story_audio, checksum):
            if row["job_id"] and row["source"] != row["job_id"] and row["missing"] == 0:
                statuses[row["story_id"]] = "ready"
        return statuses

    def published_packs(self, job: PregenerationJob) -> tuple[Path, ...]:
        job_directory = self.directory_for(job.job_id)
        root = job_directory / "game-packs"
        if not root.is_dir() or any(
            path.is_symlink() or path.is_junction() for path in (job_directory, root)
        ):
            return ()
        manifests: list[Path] = []
        for manifest in root.glob("pack-*/game-pack.json"):
            identity = manifest.parent.name.removeprefix("pack-")
            if (
                len(identity) == 24
                and manifest.is_file()
                and not any(
                    path.is_symlink() or path.is_junction()
                    for path in (manifest.parent, manifest)
                )
            ):
                if not all(character in hexdigits for character in identity):
                    continue
                manifests.append(manifest)
        return tuple(manifests)

    def mark_prepared(self, job: PregenerationJob) -> PregenerationJob:
        if not isinstance(job, PregenerationJob):
            raise PregenerationSetupError("Preparation job is invalid")
        current = self.load(job.job_id)
        if (
            current.story_index_sha256 != job.story_index_sha256
            or current.selected_story_ids != job.selected_story_ids
            or current.selected_line_ids != job.selected_line_ids
            or current.catalog_story_index_sha256 != job.catalog_story_index_sha256
            or current.catalog_story_index != job.catalog_story_index
        ):
            raise PregenerationSetupError("Saved preparation identity changed")
        prepared = replace(
            current,
            status="prepared",
            updated_at=self.clock().astimezone(timezone.utc).isoformat(),
        )
        self._catalog_call(self.catalog.save_job, prepared.to_document())
        return prepared


def _rough_audio_seconds(text_characters: int) -> int:
    return (
        text_characters + ROUGH_SPEECH_CHARACTERS_PER_SECOND - 1
    ) // ROUGH_SPEECH_CHARACTERS_PER_SECOND


def _normalized_selection_ids(
    content: GameContent,
    selected_story_ids: Iterable[object],
    *,
    restore_legacy_map_ids: bool = False,
) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(str(value).strip() for value in selected_story_ids))
    if not requested or any(not value for value in requested):
        raise PregenerationSetupError("Select at least one story, stage, or chapter")
    declared = {value.selection_id for value in content.selections}
    if restore_legacy_map_ids:
        requested = tuple(
            merged_id
            if value not in declared
            and (merged_id := legacy_map_selection_replacement(value)) is not None
            and merged_id in declared
            else value
            for value in requested
        )
    unknown = tuple(value for value in requested if value not in declared)
    if unknown:
        raise PregenerationSetupError(f"Unknown story selection: {', '.join(unknown)}")
    requested_ids = set(requested)
    return tuple(
        value.selection_id
        for value in content.selections
        if value.selection_id in requested_ids
    )


def _sha256_text(document: Mapping[str, object], name: str) -> str:
    value = required_text(document, name)
    if not is_sha256(value):
        raise ValueError(f"{name} must be SHA-256 text")
    return value


def _optional_nonnegative_int(document: Mapping[str, object], name: str) -> int:
    return 0 if name not in document else nonnegative_int(document, name)


__all__ = [
    "ContentDiscovery",
    "GenerationQueueUnavailable",
    "GenerationResourceEstimate",
    "PreparationEstimate",
    "PregenerationJob",
    "PregenerationJobStore",
    "discover_game_content",
    "estimate_generation_resources",
    "estimate_preparation",
    "generation_resources_from_snapshot",
]
