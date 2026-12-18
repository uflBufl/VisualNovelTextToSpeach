"""Player-facing content selection and durable self-service preparation state."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import cached_property, lru_cache
from pathlib import Path
from string import hexdigits
from time import perf_counter, process_time
from typing import TYPE_CHECKING

from platformdirs import user_data_path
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
from vntts.chapter_voice_preload import (
    _has_authoritative_source_audio,
    _source_audio_evidence_payload,
    _validated_source_audio_coverage,
)
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import is_sha256, sha256_file
from vntts.generation_database import read_completed_queue_ids
from vntts.generation_database import state_path as generation_state_path
from vntts.json_types import decode_json
from vntts.path_safety import open_regular_binary, open_regular_text, read_regular_bytes
from vntts.pregeneration.jobs.catalog import PreparationCatalog, PreparationCatalogError
from vntts.settings import AppSettings
from vntts.story_catalog import LazyLineIds, StoryCatalog, StoryCatalogError
from vntts.story_index_snapshot import load_story_index_snapshot

if TYPE_CHECKING:
    from vntts.pregeneration.jobs.queue import PregenerationInput
    from vntts.reading.content.catalog import ReadingCatalog

job_schema_version = 1
story_catalog_schema_version = 17
story_catalog_minimum_bytes = 8 * 1024 * 1024
_MAP_CONTENT_TITLES = {"note": "Map notes", "dialogue": "Map conversations"}
# ponytail: assumes 12 text chars/sec and PCM16 mono 24 kHz; upgrade with measured
# durations and the selected backend's output format if storage estimates matter.
ROUGH_SPEECH_CHARACTERS_PER_SECOND = 12
PCM16_MONO_24KHZ_BYTES_PER_SECOND = 48_000
PathInput = str | os.PathLike[str]
type _StoryGroup = tuple[
    str, str, str, int, tuple[StoryIndexRecord, ...], str | None, str | None
]


class PregenerationSetupError(RuntimeError):
    """Player-selected story content cannot be prepared safely."""


class GenerationQueueUnavailable(PregenerationSetupError):
    """The input queue could not be read for a storage estimate."""


class StoryContentChanged(ValueError):
    """The selected story index was replaced after its job was created."""


@dataclass(frozen=True)
class StorySelection:
    selection_id: str
    title: str
    kind: str
    order: int
    line_ids: Sequence[str]
    line_count: int
    speakable_lines: int
    original_audio_lines: int
    generation_lines: int
    speaker_count: int
    speakers: tuple[str, ...]
    playback_speakers: tuple[str, ...]
    generation_text_characters: int
    episode_titles: tuple[str, ...] = ()
    character_names: tuple[str, ...] = ()
    parent_story_id: str | None = None
    parent_story_title: str | None = None

    @property
    def is_map_content(self) -> bool:
        return self.parent_story_id is not None and self.selection_id.startswith(
            f"{self.parent_story_id}:map:"
        )

    @property
    def is_stage(self) -> bool:
        return (
            self.parent_story_id is not None
            and self.selection_id != self.parent_story_id
            and not self.is_map_content
        )


@dataclass(frozen=True)
class GameContent:
    provider_id: str
    game: str
    game_version: str | None
    story_index: Path
    story_index_sha256: str
    selections: tuple[StorySelection, ...]
    source_story_index: Path | None = None
    source_story_index_sha256: str | None = None
    game_id: str | None = None

    @property
    def catalog_story_index(self) -> Path:
        return self.source_story_index or self.story_index

    @property
    def catalog_story_index_sha256(self) -> str:
        return self.source_story_index_sha256 or self.story_index_sha256

    @property
    def display_name(self) -> str:
        version = f" {self.game_version}" if self.game_version else ""
        return f"{self.game}{version}"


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
        estimate = _string_mapping(estimate)
        try:
            source_story_index = (
                _required_text(document, "source_story_index")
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
                job_id=_required_text(document, "job_id"),
                created_at=_required_text(document, "created_at"),
                updated_at=_required_text(document, "updated_at"),
                status=_required_text(document, "status"),
                provider_id=_required_text(document, "provider_id"),
                game=_required_text(document, "game"),
                game_id=_required_text(document, "game_id")
                if "game_id" in document
                else None,
                game_version=_optional_text(document.get("game_version")),
                story_index=_required_text(document, "story_index"),
                story_index_sha256=_sha256_text(document, "story_index_sha256"),
                selected_story_ids=_text_tuple(document, "selected_story_ids"),
                selected_line_ids=_text_tuple(document, "selected_line_ids"),
                source_story_index=source_story_index,
                source_story_index_sha256=source_story_index_sha256,
                estimate=PreparationEstimate(
                    selected_lines=_nonnegative_int(estimate, "selected_lines"),
                    original_audio_lines=_nonnegative_int(
                        estimate, "original_audio_lines"
                    ),
                    generation_lines=_nonnegative_int(estimate, "generation_lines"),
                    speaker_count=_nonnegative_int(estimate, "speaker_count"),
                    estimated_generation_minutes=_nonnegative_int(
                        estimate, "estimated_generation_minutes"
                    ),
                    estimated_disk_bytes=_nonnegative_int(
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


def _adapter_game_id(game: str | None, provider_id: str | None) -> str | None:
    # Only the installed-game adapter owns this mapping; generic providers do not.
    if provider_id == "reverse1999" and game == "Reverse: 1999":
        return "reverse1999"
    return None


def story_game_id(
    document: StoryIndexDocument, *, provider_id: str | None = None
) -> str | None:
    """Resolve explicit producer metadata or a supported installed-game adapter."""
    value = document.metadata.get("game_id")
    if "game_id" in document.metadata:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise PregenerationSetupError("Story canonical game identity is invalid")
    adapter_id = _adapter_game_id(document.game, provider_id)
    if value is not None and adapter_id is not None and value != adapter_id:
        raise PregenerationSetupError(
            "Story canonical game identity conflicts with its adapter"
        )
    return value if isinstance(value, str) else adapter_id


def _with_game_id(content: GameContent, game_id: str | None) -> GameContent:
    if game_id is None:
        return content
    if (
        not isinstance(game_id, str)
        or not game_id.strip()
        or game_id != game_id.strip()
    ):
        raise PregenerationSetupError("Canonical game identity is invalid")
    if content.game_id is not None and content.game_id != game_id:
        raise PregenerationSetupError(
            "Canonical game identity conflicts with story content"
        )
    return replace(content, game_id=game_id)


def inspect_story_index(
    path: PathInput,
    *,
    provider_id: str = "local-story-index",
    source_audio_evidence_payload: bytes | None = None,
    game_id: str | None = None,
    catalog_progress: Callable[[int, int], None] | None = None,
) -> GameContent:
    content, _ = _inspect_story_index(
        path,
        provider_id=provider_id,
        source_audio_evidence_payload=source_audio_evidence_payload,
        game_id=game_id,
        catalog_progress=catalog_progress,
    )
    return content


def _inspect_story_index(
    path: PathInput,
    *,
    provider_id: str,
    game_id: str | None,
    source_audio_evidence_payload: bytes | None = None,
    catalog_progress: Callable[[int, int], None] | None = None,
) -> tuple[GameContent, StoryIndexDocument | None]:
    """Return the admitted parse for immediate reuse, or None on a catalog hit."""
    started = perf_counter()
    cpu_started = process_time()
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        logging.getLogger(__name__).error("Story content was not found: %s", path)
        raise PregenerationSetupError(f"Story content was not found: {path}")
    try:
        size = path.stat().st_size
        checksum = sha256_file(path)
        if source_audio_evidence_payload is None:
            source_audio_evidence_payload = _source_audio_evidence_payload(path)
        evidence_sha256 = hashlib.sha256(source_audio_evidence_payload).hexdigest()
        selected_snapshot = _has_selection_origin(path)
        persistent_cache = size >= story_catalog_minimum_bytes and not selected_snapshot
        content = (
            _load_story_catalog(path, checksum, provider_id, evidence_sha256)
            if persistent_cache
            else None
        )
        cache_state = "disk" if content is not None else "miss"
        document = None
        if content is None:
            cache_hits = _cached_story_index_document.cache_info().hits
            document = (
                load_verified_story_index_document(path, checksum)
                if selected_snapshot
                else load_story_index_snapshot(path, read_regular_bytes(path))
                if persistent_cache
                else _cached_story_index_document(str(path), checksum)
            )
            selections = _story_selections(
                document,
                _validated_source_audio_coverage(
                    path, document, evidence_payload=source_audio_evidence_payload
                ),
            )
            if not selections:
                raise PregenerationSetupError(
                    "Story content has no selectable dialogue"
                )
            metadata = document.metadata
            from vntts.selected_story_snapshot import selected_story_origin

            origin = selected_story_origin(document)
            version = metadata.get("game_version")
            content = GameContent(
                provider_id=provider_id,
                game=document.game or "Visual novel",
                game_id=story_game_id(document),
                game_version=version.strip()
                if isinstance(version, str) and version.strip()
                else None,
                story_index=path,
                story_index_sha256=checksum,
                selections=selections,
                source_story_index=origin[0] if origin else None,
                source_story_index_sha256=origin[1] if origin else None,
            )
            cache_state = (
                "memory"
                if _cached_story_index_document.cache_info().hits > cache_hits
                else "miss"
            )
            if persistent_cache:
                _save_story_catalog(
                    content, evidence_sha256, document, progress=catalog_progress
                )
        content = _with_game_id(content, _adapter_game_id(content.game, provider_id))
        content = _with_game_id(content, game_id)
    except (OSError, StoryIndexError, ValueError, PregenerationSetupError) as error:
        logging.getLogger(__name__).exception(
            "Unable to inspect story index %s (provider %s)", path, provider_id
        )
        if isinstance(error, PregenerationSetupError):
            raise
        raise PregenerationSetupError(f"Story content is invalid: {error}") from error
    from vntts.support import record_background_operation

    details: dict[str, object] = {
        "cpu_ms": round((process_time() - cpu_started) * 1000, 3),
        "files_examined": 1,
        "cache_state": cache_state,
    }
    details["bytes_examined"] = size
    record_background_operation(
        "story-index-inspection",
        (perf_counter() - started) * 1000,
        "complete",
        **details,
    )
    return content, document


def _story_catalog_path(checksum: str, evidence_sha256: str) -> Path:
    identity = hashlib.sha256(f"{checksum}:{evidence_sha256}".encode()).hexdigest()
    return (
        Path(get_local_data_directory())
        / "pregeneration"
        / "story-catalogs"
        / f"{identity}-v{story_catalog_schema_version}.sqlite3"
    )


def open_reading_catalog(
    path: PathInput,
    *,
    provider_id: str = "local-story-index",
    game_id: str | None = None,
    audio_root: Path | None = None,
) -> ReadingCatalog:
    """Admit once, then query the derived index without loading the whole corpus."""
    from vntts.chapter_voice_preload import ChapterVoicePreloader
    from vntts.content_revision import ContentRevision, source_signature
    from vntts.dialogue_search import IndexedDialogueStore, MemoryDialogueStore
    from vntts.reading.content.catalog import ReadingCatalog

    path = Path(path).expanduser().absolute()
    signature = source_signature(path)
    content, document = _inspect_story_index(
        path, provider_id=provider_id, game_id=game_id
    )
    evidence_sha256 = hashlib.sha256(_source_audio_evidence_payload(path)).hexdigest()
    if path.stat().st_size >= story_catalog_minimum_bytes:
        catalog = StoryCatalog(
            _story_catalog_path(content.story_index_sha256, evidence_sha256)
        )
        if (
            _has_selection_origin(path)
            and catalog.load(
                content.story_index_sha256,
                evidence_sha256,
                story_catalog_schema_version,
            )
            is None
        ):
            # Admit the selection itself; the parent index must never widen its scope.
            assert document is not None
            _save_story_catalog(content, evidence_sha256, document)
        owner = catalog.open_dialogue(
            path,
            content.story_index_sha256,
            evidence_sha256,
            cache_version=story_catalog_schema_version,
        )
        if owner.signature != signature:
            owner.close()
            raise StoryContentChanged("Story content changed during reading admission")
        return ReadingCatalog(
            content.game_id or "",
            content.game,
            ContentRevision.from_catalog(owner),
            IndexedDialogueStore(owner),
            audio_root,
        )
    payload = read_regular_bytes(path)
    if hashlib.sha256(payload).hexdigest() != content.story_index_sha256:
        raise StoryContentChanged("Story content changed during reading admission")
    assert document is not None
    store = MemoryDialogueStore(
        ChapterVoicePreloader.dialogue_from_story_index(path, document),
        voice_roles={
            record.line_id: record.voice_character for record in document.records
        },
    )
    return ReadingCatalog(
        content.game_id or "",
        content.game,
        ContentRevision.capture(path, payload, document, signature=signature),
        store,
        audio_root,
    )


def _load_story_catalog(
    path: Path, checksum: str, provider_id: str, evidence_sha256: str
) -> GameContent | None:
    catalog = _story_catalog_path(checksum, evidence_sha256)
    try:
        document = StoryCatalog(catalog).load(
            checksum, evidence_sha256, story_catalog_schema_version
        )
        if document is None:
            return None
        if (
            set(document)
            != {
                "schema_version",
                "source_story_index_sha256",
                "source_audio_semantic_evidence_sha256",
                "game",
                "game_version",
                "game_id",
                "selections",
            }
            or document["source_story_index_sha256"] != checksum
            or document["source_audio_semantic_evidence_sha256"] != evidence_sha256
        ):
            raise ValueError("story catalog cache identity changed")
        raw_selections = document["selections"]
        if not isinstance(raw_selections, list) or not raw_selections:
            raise ValueError("story catalog cache selections are invalid")
        selections = tuple(_cached_story_selection(value) for value in raw_selections)
        if len({value.selection_id for value in selections}) != len(selections):
            raise ValueError("story catalog cache selection identities overlap")
        for selection in selections:
            if isinstance(selection.line_ids, LazyLineIds):
                selection.line_ids.recover = (
                    lambda selection_id=selection.selection_id: (
                        _recover_story_catalog_line_ids(
                            path, checksum, evidence_sha256, selection_id
                        )
                    )
                )
        content = GameContent(
            provider_id=provider_id,
            game=_required_text(document, "game"),
            game_id=_required_text(document, "game_id")
            if document["game_id"] is not None
            else None,
            game_version=_optional_text(document.get("game_version")),
            story_index=path,
            story_index_sha256=checksum,
            selections=selections,
        )
        return content
    except OSError, KeyError, TypeError, ValueError:
        logging.getLogger(__name__).warning(
            "Unable to load derived story catalog %s for %s; rebuilding",
            catalog,
            path,
            exc_info=True,
        )
        return None


def _recover_story_catalog_line_ids(
    path: Path, checksum: str, evidence_sha256: str, selection_id: str
) -> tuple[str, ...]:
    evidence_payload = _source_audio_evidence_payload(path)
    if hashlib.sha256(evidence_payload).hexdigest() != evidence_sha256:
        raise StoryContentChanged(
            "Source audio evidence changed; refresh story content"
        )
    document = load_verified_story_index_document(path, checksum)
    selections = _story_selections(
        document,
        _validated_source_audio_coverage(
            path, document, evidence_payload=evidence_payload
        ),
    )
    for selection in selections:
        if selection.selection_id == selection_id:
            return tuple(selection.line_ids)
    raise StoryContentChanged("Story selection changed; refresh story content")


def _save_story_catalog(
    content: GameContent,
    evidence_sha256: str,
    story: StoryIndexDocument | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    try:
        catalog = _story_catalog_path(content.story_index_sha256, evidence_sha256)
        catalog.parent.mkdir(parents=True, exist_ok=True)
        StoryCatalog(catalog).save(
            {
                "schema_version": story_catalog_schema_version,
                "source_story_index_sha256": content.story_index_sha256,
                "source_audio_semantic_evidence_sha256": evidence_sha256,
                "game": content.game,
                "game_id": content.game_id,
                "game_version": content.game_version,
                "selections": [asdict(value) for value in content.selections],
            },
            story=story,
            source_semantics_valid=_story_semantics_valid(story, evidence_sha256),
            progress=progress,
        )
    except OSError, ValueError:
        logging.getLogger(__name__).warning(
            "Unable to save derived story catalog for %s",
            content.story_index,
            exc_info=True,
        )


def _story_semantics_valid(
    story: StoryIndexDocument | None, evidence_sha256: str
) -> bool:
    if story is None or "source_audio_semantics" not in story.metadata:
        return True
    from vntts.source_audio_semantics import (
        SourceAudioSemanticEvidenceError,
        load_source_audio_semantic_evidence,
    )

    payload = _source_audio_evidence_payload(story.path)
    if hashlib.sha256(payload).hexdigest() != evidence_sha256:
        return False
    try:
        load_source_audio_semantic_evidence(
            story.path.with_name("source-audio-semantic-evidence.json"),
            story,
            payload=payload,
        )
    except OSError, ValueError, SourceAudioSemanticEvidenceError:
        return False
    return True


def _cached_story_selection(document: object) -> StorySelection:
    fields = {
        "selection_id",
        "title",
        "kind",
        "order",
        "line_ids",
        "line_count",
        "speakable_lines",
        "original_audio_lines",
        "generation_lines",
        "speaker_count",
        "speakers",
        "playback_speakers",
        "generation_text_characters",
        "episode_titles",
        "character_names",
        "parent_story_id",
        "parent_story_title",
    }
    if not isinstance(document, Mapping):
        raise ValueError("story catalog cache selection is malformed")
    document = _string_mapping(document)
    if set(document) != fields:
        raise ValueError("story catalog cache selection is malformed")
    raw_line_ids = document["line_ids"]
    line_ids = (
        raw_line_ids
        if isinstance(raw_line_ids, LazyLineIds)
        else _text_tuple(document, "line_ids")
    )
    speakers = _text_tuple(document, "speakers", allow_empty=True)
    selection = StorySelection(
        selection_id=_required_text(document, "selection_id"),
        title=_required_text(document, "title"),
        kind=_required_text(document, "kind"),
        order=_nonnegative_int(document, "order"),
        line_ids=line_ids,
        line_count=_nonnegative_int(document, "line_count"),
        speakable_lines=_nonnegative_int(document, "speakable_lines"),
        original_audio_lines=_nonnegative_int(document, "original_audio_lines"),
        generation_lines=_nonnegative_int(document, "generation_lines"),
        speaker_count=_nonnegative_int(document, "speaker_count"),
        speakers=speakers,
        playback_speakers=_text_tuple(document, "playback_speakers", allow_empty=True),
        generation_text_characters=_nonnegative_int(
            document, "generation_text_characters"
        ),
        episode_titles=_text_tuple(document, "episode_titles", allow_empty=True),
        character_names=_text_tuple(document, "character_names", allow_empty=True),
        parent_story_id=_optional_text(document.get("parent_story_id")),
        parent_story_title=_optional_text(document.get("parent_story_title")),
    )
    if (
        selection.line_count != len(line_ids)
        or selection.speakable_lines
        != selection.original_audio_lines + selection.generation_lines
        or selection.speakable_lines > selection.line_count
        or selection.speaker_count != len(speakers)
        or (selection.parent_story_id is None) != (selection.parent_story_title is None)
    ):
        raise ValueError("story catalog cache selection counts changed")
    return selection


@lru_cache(maxsize=8)
def _cached_story_index_document(path: str, expected_sha256: str) -> StoryIndexDocument:
    from vntts.selected_story_snapshot import remember_parsed_story_source

    payload = read_regular_bytes(Path(path))
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    document = load_story_index_snapshot(path, payload)
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    remember_parsed_story_source(document, payload, expected_sha256)
    return document


def load_verified_story_index_document(
    path: PathInput, expected_sha256: str
) -> StoryIndexDocument:
    """Reuse an immutable parse while still checking the current file bytes."""
    path = Path(path).expanduser().resolve()
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content checksum changed")
    if _has_selection_origin(path):
        payload = read_regular_bytes(path)
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise StoryContentChanged("Story content changed while it was being read")
        document = load_story_index_snapshot(path, payload)
        if sha256_file(path) != expected_sha256:
            raise StoryContentChanged("Story content changed while it was being read")
        return document
    return _cached_story_index_document(str(path), expected_sha256)


def load_verified_story_records(
    path: PathInput,
    expected_sha256: str,
    line_ids: Iterable[str],
    *,
    source_order: bool = False,
) -> StoryIndexDocument:
    """Use SQL row locations as hints, parsing only original selected source bytes."""
    path = Path(path).expanduser().resolve()
    selected = tuple(line_ids)
    if len(set(selected)) != len(selected):
        raise StoryContentChanged("Selected dialogue contains duplicate identities")
    if path.stat().st_size >= story_catalog_minimum_bytes and not _has_selection_origin(
        path
    ):
        evidence = _source_audio_evidence_payload(path)
        evidence_sha256 = hashlib.sha256(evidence).hexdigest()
        try:
            locations = StoryCatalog(
                _story_catalog_path(expected_sha256, evidence_sha256)
            ).record_locations(expected_sha256, evidence_sha256, selected)
            if locations is not None:
                if source_order:
                    locations = tuple(sorted(locations, key=lambda row: row[1]))
                document = _read_selected_story_rows(path, locations, expected_sha256)
                observed = tuple(record.line_id for record in document.records)
                if set(observed) != set(selected) or observed != (
                    tuple(row[0] for row in locations) if source_order else selected
                ):
                    raise StoryCatalogError("Story catalog selected identities changed")
                _assert_story_records_current(path, expected_sha256, evidence_sha256)
                return document
        except StoryContentChanged:
            raise
        except OSError, ValueError, StoryIndexError:
            # A derived index never replaces canonical admission after a damaged hint.
            pass
        document = load_verified_story_index_document(path, expected_sha256)
        _assert_story_records_current(path, expected_sha256, evidence_sha256)
        content = inspect_story_index(path)
        _save_story_catalog(content, evidence_sha256, document)
        _assert_story_records_current(path, expected_sha256, evidence_sha256)
        return document
    return load_verified_story_index_document(path, expected_sha256)


def _capture_story_rows(
    path: Path,
    locations: tuple[tuple[str, int, int, str], ...],
    expected_sha256: str,
) -> tuple[bytes, list[bytes]]:
    captured = {}
    selected_offsets = {offset for _line, offset, _length, _digest in locations}
    with open_regular_binary(path) as stream:
        header = stream.readline()
        digest = hashlib.sha256(header)
        offset = len(header)
        for raw in stream:
            digest.update(raw)
            if offset in selected_offsets:
                captured[offset] = raw
            offset += len(raw)
        if digest.hexdigest() != expected_sha256:
            raise StoryContentChanged("Story content checksum changed")
    rows = []
    for _line, offset, length, row_digest in locations:
        selected_raw = captured.get(offset)
        if (
            selected_raw is None
            or len(selected_raw) != length
            or hashlib.sha256(selected_raw).hexdigest() != row_digest
        ):
            raise StoryCatalogError("Story catalog source row changed")
        rows.append(
            selected_raw if selected_raw.endswith(b"\n") else selected_raw + b"\n"
        )
    return header, rows


def _read_selected_story_rows(
    path: Path,
    locations: tuple[tuple[str, int, int, str], ...],
    expected_sha256: str,
) -> StoryIndexDocument:
    header, rows = _capture_story_rows(path, locations, expected_sha256)
    metadata = decode_json(header.decode("utf-8"))
    if not isinstance(metadata, dict) or type(metadata.get("line_count")) is not int:
        raise StoryCatalogError("Story catalog source metadata changed")
    metadata["line_count"] = len(rows)
    selected_payload = (
        json.dumps(metadata, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode() + b"".join(rows)
    document = load_story_index_snapshot(path, selected_payload)
    binding = document.metadata.get("source_audio_semantics")
    if isinstance(binding, dict):
        count = sum(
            record.document.get("source_audio_semantic_evidence_entry_id") is not None
            for record in document.records
        )
        if count:
            binding["applied_count"] = count
        else:
            document.metadata.pop("source_audio_semantics", None)
            document.producer_metadata.pop("source_audio_semantics", None)
    return document


def _assert_story_records_current(
    path: Path, expected_sha256: str, evidence_sha256: str
) -> None:
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    if (
        hashlib.sha256(_source_audio_evidence_payload(path)).hexdigest()
        != evidence_sha256
    ):
        raise StoryContentChanged(
            "Story audio evidence changed while it was being read"
        )


def _has_selection_origin(path: Path) -> bool:
    with open_regular_text(path, encoding="utf-8") as stream:
        metadata = decode_json(stream.readline())
    return isinstance(metadata, dict) and "selection_origin" in metadata


@lru_cache(maxsize=8)
def _cached_story_index(
    path: str, provider_id: str, expected_sha256: str, evidence_sha256: str
) -> GameContent:
    evidence_payload = _source_audio_evidence_payload(path)
    if hashlib.sha256(evidence_payload).hexdigest() != evidence_sha256:
        raise PregenerationSetupError(
            "Story audio evidence changed while it was being inspected. Refresh to retry."
        )
    content = inspect_story_index(
        path,
        provider_id=provider_id,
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
    configured_extractor_root = environment.get("R1999_EXTRACTOR_DATA")
    extractor_root: Path = (
        Path(configured_extractor_root).expanduser()
        if configured_extractor_root
        else Path(user_data_path("Reverse1999Extractor", appauthor=False))
    )
    installed_story = (
        get_local_data_directory()
        / "game-content"
        / "reverse1999"
        / "reverse1999"
        / "story-index.jsonl"
    )
    extractor_story = extractor_root / "reverse1999" / "story-index.jsonl"
    trusted_game_paths = {installed_story.resolve(), extractor_story.resolve()}
    candidates.append(
        (
            installed_story,
            "reverse1999",
        )
    )
    candidates.append((extractor_story, "reverse1999"))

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
        if _is_outdated_reverse1999_index(path):
            logging.getLogger(__name__).warning(
                "Ignoring outdated Reverse: 1999 story index %s", path
            )
            errors.append(
                "Outdated Reverse: 1999 story content was ignored. Import the "
                "installed game again to rebuild its story catalog."
            )
            continue
        try:
            provider_id = "reverse1999" if path in trusted_game_paths else provider_id
            if _has_selection_origin(path):
                content = inspect_story_index(path, provider_id=provider_id)
            else:
                content = _cached_story_index(
                    str(path),
                    provider_id,
                    sha256_file(path),
                    hashlib.sha256(_source_audio_evidence_payload(path)).hexdigest(),
                )
            content = _configured_game_pack_content(settings, path, content)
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


def _configured_game_pack_content(
    settings: AppSettings | object,
    path: Path,
    content: GameContent,
) -> GameContent:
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
                and imported.pack.story_index.sha256 == content.story_index_sha256
            ):
                content = _with_game_id(content, imported.pack.game_id)
        except (
            GamePackError,
            OSError,
            ValueError,
            PregenerationSetupError,
        ) as error:
            logging.getLogger(__name__).exception(
                "Unable to admit configured game pack %s for story index %s",
                settings.game_pack,
                path,
            )
            if isinstance(error, PregenerationSetupError):
                raise
            raise PregenerationSetupError(
                f"Configured game pack is invalid: {error}"
            ) from error
    return content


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
            path, job.story_index_sha256, job.selected_line_ids, origin, tuple(files)
        )


@dataclass(frozen=True)
class _PreparationDialogue:
    story: StoryIndexDocument
    selected: tuple[StoryIndexRecord, ...]
    evidence: bytes | None

    @cached_property
    def to_voice(self) -> tuple[StoryIndexRecord, ...]:
        coverage = _validated_source_audio_coverage(
            self.story.path, self.story, evidence_payload=self.evidence
        )
        completion = self.story.metadata.get("source_audio_completion")
        return tuple(
            record
            for record in self.selected
            if record.speakable
            and not _has_authoritative_source_audio(record, completion, coverage)
        )


class PregenerationJobStore:
    def __init__(
        self,
        root: PathInput | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = Path(
            root or get_local_data_directory() / "pregeneration" / "jobs"
        ).expanduser()
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.catalog = PreparationCatalog(self.root, owned_root=True)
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
            return previous[1], True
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
            _source_audio_evidence_payload(path) if isinstance(binding, dict) else None
        )
        bound = evidence is None or hashlib.sha256(evidence).hexdigest() == binding.get(
            "evidence_sha256"
        )
        if not bound and "selection_origin" in story.metadata:
            raise StoryContentChanged("Selected story evidence changed while read")
        dialogue = _PreparationDialogue(story, selected, evidence)
        if (
            revision is not None
            and bound
            and revision.origin == selected_story_origin(story)
            and revision == _DialogueRevision.capture(job, path)
        ):
            self._dialogue = revision, dialogue
        return dialogue, False

    def _catalog_call[**P, T](
        self, operation: Callable[P, T], *args: P.args, **kwargs: P.kwargs
    ) -> T:
        try:
            return operation(*args, **kwargs)
        except PreparationCatalogError as error:
            logging.getLogger(__name__).exception(
                "Preparation catalog operation %s failed at %s",
                getattr(operation, "__name__", "unknown"),
                self.catalog.path,
            )
            raise PregenerationSetupError(str(error)) from error

    def selection_for_content(self, content: GameContent) -> tuple[str, ...] | None:
        saved = self._catalog_call(
            self.catalog.selection, content.catalog_story_index_sha256
        )
        if saved is not None:
            return _normalized_selection_ids(content, saved) if saved else ()
        return None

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
        for selection_id in selected_ids:
            identity.update(b"\0")
            identity.update(selection_id.encode("utf-8"))
        job_id = identity.hexdigest()[:24]
        document = self._load_job_document(job_id)
        if document is not None:
            job = PregenerationJob.from_document(document)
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
                and content.provider_id == "reverse1999"
            ) or (job.game_id is None and content.game_id is not None):
                job = replace(
                    job,
                    provider_id=content.provider_id
                    if content.provider_id == "reverse1999"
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

    def _load_job_document(self, job_id: str) -> dict[str, object] | None:
        self.directory_for(job_id)
        return self._catalog_call(self.catalog.load_job, job_id)

    def load(self, job_id: str) -> PregenerationJob:
        document = self._load_job_document(job_id)
        if document is None:
            raise PregenerationSetupError("Offline audio preparation was not found")
        job = PregenerationJob.from_document(document)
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
        return tuple(
            PregenerationJob.from_document(document)
            for document in self._catalog_call(
                self.catalog.jobs, content.catalog_story_index_sha256
            )
        )

    def generation_input_directories(
        self,
        content_hash: str | None = None,
        *,
        line_ids: Collection[str] | None = None,
    ) -> tuple[Path, ...]:
        """Query immutable input metadata from the preparation catalog."""
        directories = tuple(
            path if path.exists() else resolve_data_reference(path)
            for path in self._catalog_call(
                self.catalog.input_directories, content_hash, line_ids=line_ids
            )
        )
        root = self.root.resolve()
        if any(
            path.parent.parent.resolve() != root
            or path.is_symlink()
            or path.is_junction()
            or path.parent.is_symlink()
            or path.parent.is_junction()
            for path in directories
        ):
            raise PregenerationSetupError(
                "Saved generation input leaves its preparation directory"
            )
        return tuple(path.resolve() for path in directories)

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

    def directory_for(self, job_id: str) -> Path:
        if (
            not isinstance(job_id, str)
            or len(job_id) != 24
            or not all(character in hexdigits for character in job_id)
        ):
            raise PregenerationSetupError("Preparation identity is invalid")
        return self.root / job_id


def _story_selections(
    document: StoryIndexDocument,
    authoritative_source_lines: Mapping[str, str] | None = None,
) -> tuple[StorySelection, ...]:
    metadata = getattr(document, "metadata", {})
    raw_completion_contract = metadata.get("source_audio_completion")
    completion_contract = (
        raw_completion_contract if isinstance(raw_completion_contract, str) else None
    )
    groups: list[_StoryGroup] = []
    if document.collections:
        origin = metadata.get("selection_origin")
        origin_selection_ids = (
            frozenset(origin["selected_story_ids"])
            if isinstance(origin, dict)
            else frozenset()
        )
        records_by_collection: dict[str | None, list[StoryIndexRecord]] = {}
        map_records: dict[tuple[str | None, str], list[StoryIndexRecord]] = {}
        for record in document.records:
            map_kind = getattr(record, "document", {}).get("map_content_kind")
            if isinstance(map_kind, str) and map_kind in _MAP_CONTENT_TITLES:
                map_records.setdefault((record.collection_id, map_kind), []).append(
                    record
                )
            else:
                records_by_collection.setdefault(record.collection_id, []).append(
                    record
                )
        for collection in document.collections:
            collection_id = collection.collection_id
            records = tuple(records_by_collection.get(collection_id, ()))
            supplements = [
                (
                    f"{collection_id}:map:{map_kind}",
                    f"{collection.title} - {label}",
                    collection.kind,
                    collection.order,
                    tuple(map_rows),
                    collection_id,
                    collection.title,
                )
                for map_kind, label in _MAP_CONTENT_TITLES.items()
                if (map_rows := map_records.get((collection_id, map_kind)))
            ]
            if records:
                groups.extend(
                    _collection_stage_groups(
                        collection_id,
                        collection.title,
                        collection.kind,
                        collection.order,
                        records,
                        force_stages=bool(origin_selection_ids)
                        and any(
                            f"{collection_id}:stage:{record.chapter}"
                            in origin_selection_ids
                            for record in records
                        ),
                        grouped=bool(supplements),
                    )
                )
            groups.extend(supplements)
    if not document.collections or metadata.get("group_uncollected_by_chapter"):
        records_by_chapter: dict[str, list[StoryIndexRecord]] = {}
        for record in document.records:
            if document.collections and record.collection_id is not None:
                continue
            records_by_chapter.setdefault(record.chapter, []).append(record)
        groups.extend(
            (
                f"chapter:{chapter}",
                f"Chapter {chapter}",
                "chapter",
                order,
                tuple(records),
                None,
                None,
            )
            for order, (chapter, records) in enumerate(
                sorted(records_by_chapter.items())
            )
        )
    return tuple(
        _selection_from_records(
            selection_id,
            title,
            kind,
            order,
            records,
            parent_story_id=parent_story_id,
            parent_story_title=parent_story_title,
            completion_contract=completion_contract,
            authoritative_source_lines=authoritative_source_lines,
        )
        for selection_id, title, kind, order, records, parent_story_id, parent_story_title in groups
        if records
    )


def _collection_stage_groups(
    collection_id: str,
    title: str,
    kind: str,
    order: int,
    records: tuple[StoryIndexRecord, ...],
    *,
    force_stages: bool = False,
    grouped: bool = False,
) -> tuple[_StoryGroup, ...]:
    """Split a collection only when its source story-step IDs prove stages."""
    whole_story = (
        collection_id,
        title,
        kind,
        order,
        records,
        collection_id if grouped else None,
        title if grouped else None,
    )
    chapters = {
        chapter
        for record in records
        if isinstance(chapter := getattr(record, "chapter", None), str)
    }
    by_chapter: dict[str, list[StoryIndexRecord]] = {}
    stage_order: list[str] = []
    for record in records:
        chapter = getattr(record, "chapter", None)
        if not isinstance(chapter, str) or not chapter.strip():
            return (whole_story,)
        episode_start = getattr(record, "document", {}).get("episode_start_chapter")
        if (
            isinstance(episode_start, str)
            and episode_start != chapter
            and episode_start in chapters
        ):
            by_chapter.setdefault(episode_start, []).append(record)
            continue
        by_chapter.setdefault(chapter, []).append(record)
        if not stage_order or stage_order[-1] != chapter:
            stage_order.append(chapter)
    if len(by_chapter) < 2 and not force_stages:
        return (whole_story,)
    if len(stage_order) != len(by_chapter):
        return (whole_story,)
    stage_label = "Episode" if kind in {"main_story", "main-story"} else "Stage"
    return tuple(
        (
            f"{collection_id}:stage:{chapter}",
            f"{title} - {stage_label} {position}",
            kind,
            order,
            tuple(sorted(stage_records, key=lambda record: record.chapter != chapter)),
            collection_id,
            title,
        )
        for position, chapter in enumerate(stage_order, start=1)
        for stage_records in (by_chapter[chapter],)
    )


def _is_outdated_reverse1999_index(path: Path) -> bool:
    try:
        with open_regular_text(path, encoding="utf-8") as stream:
            metadata = decode_json(next(stream))
    except OSError, UnicodeError, StopIteration, json.JSONDecodeError:
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("game") == "Reverse: 1999"
        and not metadata.get("collections")
        and not metadata.get("map_content_version")
    )


def _selection_from_records(
    selection_id: str,
    title: str,
    kind: str,
    order: int,
    records: Sequence[StoryIndexRecord],
    *,
    parent_story_id: str | None = None,
    parent_story_title: str | None = None,
    completion_contract: str | None = None,
    authoritative_source_lines: Mapping[str, str] | None = None,
) -> StorySelection:
    speakable = tuple(record for record in records if record.speakable)
    coverage = authoritative_source_lines or {}
    original = tuple(
        record
        for record in speakable
        if _has_authoritative_source_audio(record, completion_contract, coverage)
    )
    original_ids = {record.line_id for record in original}
    generation = tuple(
        record for record in speakable if record.line_id not in original_ids
    )
    speakers = {
        (record.voice_character or record.speaker).strip()
        for record in generation
        if (record.voice_character or record.speaker).strip()
    }
    playback_speakers = {
        (record.voice_character or record.speaker).strip()
        for record in speakable
        if (record.voice_character or record.speaker).strip()
    }
    selection = StorySelection(
        selection_id=selection_id,
        title=title,
        kind=kind,
        order=order,
        line_ids=tuple(record.line_id for record in records),
        line_count=len(records),
        speakable_lines=len(speakable),
        original_audio_lines=len(original),
        generation_lines=len(generation),
        speaker_count=len(speakers),
        speakers=tuple(sorted(speakers)),
        playback_speakers=tuple(sorted(playback_speakers)),
        generation_text_characters=sum(
            len(getattr(record, "text", "")) for record in generation
        ),
        episode_titles=tuple(
            dict.fromkeys(
                episode_title.strip()
                for record in records
                for field in ("episode_title", "map_marker_title")
                if isinstance(
                    episode_title := getattr(record, "document", {}).get(field), str
                )
                and episode_title.strip()
            )
        ),
        character_names=tuple(
            dict.fromkeys(
                record.speaker.strip() for record in speakable if record.speaker.strip()
            )
        ),
        parent_story_id=parent_story_id,
        parent_story_title=parent_story_title,
    )
    return selection


def _rough_audio_seconds(text_characters: int) -> int:
    return (
        text_characters + ROUGH_SPEECH_CHARACTERS_PER_SECOND - 1
    ) // ROUGH_SPEECH_CHARACTERS_PER_SECOND


def _normalized_selection_ids(
    content: GameContent, selected_story_ids: Iterable[object]
) -> tuple[str, ...]:
    requested = tuple(dict.fromkeys(str(value).strip() for value in selected_story_ids))
    if not requested or any(not value for value in requested):
        raise PregenerationSetupError("Select at least one story, stage, or chapter")
    declared = {value.selection_id for value in content.selections}
    unknown = tuple(value for value in requested if value not in declared)
    if unknown:
        raise PregenerationSetupError(f"Unknown story selection: {', '.join(unknown)}")
    requested_ids = set(requested)
    return tuple(
        value.selection_id
        for value in content.selections
        if value.selection_id in requested_ids
    )


def _required_text(document: Mapping[str, object], name: str) -> str:
    value = document[name]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value.strip()


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("optional text must be null or non-empty")
    return value.strip()


def _sha256_text(document: Mapping[str, object], name: str) -> str:
    value = _required_text(document, name)
    if not is_sha256(value):
        raise ValueError(f"{name} must be SHA-256 text")
    return value


def _text_tuple(
    document: Mapping[str, object], name: str, *, allow_empty: bool = False
) -> tuple[str, ...]:
    values = document[name]
    if not isinstance(values, list) or not values and not allow_empty:
        raise ValueError(
            f"{name} must be a{' non-empty' if not allow_empty else ''} list"
        )
    result = tuple(value for value in values if isinstance(value, str))
    if len(result) != len(values) or not all(value.strip() for value in result):
        raise ValueError(f"{name} must contain non-empty text")
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates")
    return result


def _nonnegative_int(document: Mapping[str, object], name: str) -> int:
    value = document[name]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _optional_nonnegative_int(document: Mapping[str, object], name: str) -> int:
    return 0 if name not in document else _nonnegative_int(document, name)


def _string_mapping(value: Mapping[object, object]) -> Mapping[str, object]:
    if not all(isinstance(key, str) for key in value):
        raise ValueError("document keys must be text")
    return {str(key): item for key, item in value.items()}


__all__ = [
    "ContentDiscovery",
    "GameContent",
    "GenerationQueueUnavailable",
    "GenerationResourceEstimate",
    "PreparationEstimate",
    "PregenerationJob",
    "PregenerationJobStore",
    "PregenerationSetupError",
    "StorySelection",
    "discover_game_content",
    "estimate_generation_resources",
    "estimate_preparation",
    "generation_resources_from_snapshot",
    "inspect_story_index",
]
