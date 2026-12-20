"""Admit story indexes for indexed reading and selected story preparation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter, process_time
from typing import Literal

from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexRecord,
)

from vntts.application_directories import get_local_data_directory
from vntts.chapter_voice_preload import (
    ChapterVoicePreloader,
    _has_authoritative_source_audio,
    _source_audio_evidence_payload,
    _validated_source_audio_coverage,
)
from vntts.content_revision import ContentRevision, source_signature
from vntts.dialogue_search import IndexedDialogueStore, MemoryDialogueStore
from vntts.document_identity import sha256_file
from vntts.games import reverse1999
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.games.reverse1999.source_audio import (
    pack_supplies_audio_policy,
    uses_source_audio_policy,
)
from vntts.json_types import decode_json
from vntts.path_safety import open_regular_binary, open_regular_text, read_regular_bytes
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.catalog import ReadingCatalog
from vntts.story_catalog import LazyLineIds, StoryCatalog, StoryCatalogError
from vntts.story_index_snapshot import load_story_index_snapshot

story_catalog_schema_version = 18
story_catalog_minimum_bytes = 8 * 1024 * 1024
_MAP_CONTENT_TITLES = {"note": "Map notes", "dialogue": "Map conversations"}
PathInput = str | os.PathLike[str]
type _StoryGroup = tuple[
    str, str, str, int, tuple[StoryIndexRecord, ...], str | None, str | None
]


class StoryContentChanged(ValueError):
    """Story content changed after it was selected or while it was being admitted."""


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
    audio_policy_source: Literal["story", "pack"] | None = None

    @property
    def audio_policy_binding(self) -> str | None:
        return self.game_id if self.audio_policy_source == "pack" else None

    def shares_audio_policy(self, job_game_id: str | None) -> bool:
        """A job for the same bytes may have been prepared without the pack."""
        if self.audio_policy_source == "story":
            return True
        return pack_supplies_audio_policy({}, job_game_id) == (
            self.audio_policy_source == "pack"
        )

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


def story_game_id(
    document: StoryIndexDocument, *, provider_id: str | None = None
) -> str | None:
    """Resolve explicit producer metadata or a supported installed-game adapter."""
    value = document.metadata.get("game_id")
    if "game_id" in document.metadata:
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise PregenerationSetupError("Story canonical game identity is invalid")
    adapter_id = reverse_catalog.adapter_game_id(document.game, provider_id)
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
        header = _story_header(path)
        selected_snapshot = "selection_origin" in header
        binding = game_id if pack_supplies_audio_policy(header, game_id) else None
        persistent_cache = size >= story_catalog_minimum_bytes and not selected_snapshot
        content = (
            _load_story_catalog(path, checksum, provider_id, evidence_sha256, binding)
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
                    path,
                    document,
                    evidence_payload=source_audio_evidence_payload,
                    game_id=binding,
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
                audio_policy_source="pack" if binding else None,
                game_version=version.strip()
                if isinstance(version, str) and version.strip()
                else None,
                story_index=path,
                story_index_sha256=checksum,
                selections=selections,
                source_story_index=origin[0] if origin else None,
                source_story_index_sha256=origin[1] if origin else None,
            )
            content = _with_game_id(content, binding)
            cache_state = (
                "memory"
                if _cached_story_index_document.cache_info().hits > cache_hits
                else "miss"
            )
            if persistent_cache:
                _save_story_catalog(
                    content, evidence_sha256, document, progress=catalog_progress
                )
        content = _with_game_id(
            content, reverse_catalog.adapter_game_id(content.game, provider_id)
        )
        content = _with_game_id(content, game_id)
        if uses_source_audio_policy(header):
            content = replace(content, audio_policy_source="story")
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


def _story_catalog_path(
    checksum: str, evidence_sha256: str, binding: str | None = None
) -> Path:
    # SQLite stores original-speech decisions. After removing the provider, a
    # cache hit must not bypass admission of a source that needs its policy.
    key = f"{checksum}:{evidence_sha256}"
    if binding is not None:
        key += f":pack:{binding}"
    if not reverse1999.extractor_available():
        key += ":text-only"
    identity = hashlib.sha256(key.encode()).hexdigest()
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
    path = Path(path).expanduser().absolute()
    signature = source_signature(path)
    content, document = _inspect_story_index(
        path, provider_id=provider_id, game_id=game_id
    )
    evidence_sha256 = hashlib.sha256(_source_audio_evidence_payload(path)).hexdigest()
    if path.stat().st_size >= story_catalog_minimum_bytes:
        catalog = StoryCatalog(
            _story_catalog_path(
                content.story_index_sha256,
                evidence_sha256,
                content.audio_policy_binding,
            )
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
        ChapterVoicePreloader.dialogue_from_story_index(
            path, document, game_id=content.game_id
        ),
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
    path: Path,
    checksum: str,
    provider_id: str,
    evidence_sha256: str,
    binding: str | None = None,
) -> GameContent | None:
    catalog = _story_catalog_path(checksum, evidence_sha256, binding)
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
            or (binding is not None and document["game_id"] != binding)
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
                            path, checksum, evidence_sha256, selection_id, binding
                        )
                    )
                )
        content = GameContent(
            provider_id=provider_id,
            game=_required_text(document, "game"),
            audio_policy_source="pack" if binding else None,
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
    path: Path,
    checksum: str,
    evidence_sha256: str,
    selection_id: str,
    binding: str | None = None,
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
            path, document, evidence_payload=evidence_payload, game_id=binding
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
        catalog = _story_catalog_path(
            content.story_index_sha256, evidence_sha256, content.audio_policy_binding
        )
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


def _story_header(path: Path) -> Mapping[str, object]:
    with open_regular_text(path, encoding="utf-8") as stream:
        metadata = decode_json(stream.readline())
    return metadata if isinstance(metadata, dict) else {}


def _has_selection_origin(path: Path) -> bool:
    return "selection_origin" in _story_header(path)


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


def _string_mapping(value: Mapping[object, object]) -> Mapping[str, object]:
    if not all(isinstance(key, str) for key in value):
        raise ValueError("document keys must be text")
    return {str(key): item for key, item in value.items()}
