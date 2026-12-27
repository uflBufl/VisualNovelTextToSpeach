"""Admit story indexes for indexed reading and selected story preparation."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

from vntts_artifacts.story_index import StoryIndexDocument, StoryIndexError

from vntts.content_revision import ContentRevision, source_signature
from vntts.dialogue_search import (
    DialogueStore,
    IndexedDialogueStore,
    MemoryDialogueStore,
)
from vntts.document_identity import sha256_file
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.games.reverse1999.source_audio import (
    pack_supplies_audio_policy,
    uses_source_audio_policy,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content import story_cache, story_source
from vntts.reading.content.catalog import CatalogBindings, ReadingCatalog
from vntts.reading.content.dialogue_projection import (
    dialogue_from_story_index,
    load_optional_dialogue,
)
from vntts.reading.content.original_speech import read_source_audio_evidence_bytes
from vntts.reading.content.story_content import (
    GameContent,
    content_from_document,
    with_game_id,
)
from vntts.reading.content.story_source import PathInput, StoryContentChanged


def inspect_story_index(
    path: PathInput,
    *,
    provider_id: str = "local-story-index",
    source_audio_evidence_payload: bytes | None = None,
    game_id: str | None = None,
    catalog_progress: Callable[[int, int], None] | None = None,
) -> GameContent:
    content, _, _ = _inspect_story_index(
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
    bindings: CatalogBindings | None = None,
    source_audio_evidence_payload: bytes | None = None,
    catalog_progress: Callable[[int, int], None] | None = None,
) -> tuple[GameContent, StoryIndexDocument | None, story_cache.IndexedStory | None]:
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
            source_audio_evidence_payload = read_source_audio_evidence_bytes(path)
        evidence_sha256 = hashlib.sha256(source_audio_evidence_payload).hexdigest()
        header = story_source.story_header(path)
        if bindings is not None and game_id is None:
            game_id = bindings.game_for(checksum, header)
        selected_snapshot = "selection_origin" in header
        binding = game_id if pack_supplies_audio_policy(header, game_id) else None
        index = (
            story_cache.IndexedStory.from_header(
                checksum, evidence_sha256, header, binding
            )
            if size >= story_cache.story_catalog_minimum_bytes
            else None
        )
        content = (
            story_cache.load_story_catalog(path, index, provider_id)
            if index is not None and not selected_snapshot
            else None
        )
        cache_state = "disk" if content is not None else "miss"
        document = None
        if content is None:
            document, cache_state = story_source.read_for_inspection(
                path, checksum, selected=selected_snapshot, indexed=index is not None
            )
            content = content_from_document(
                document,
                checksum,
                provider_id=provider_id,
                evidence_payload=source_audio_evidence_payload,
                binding=binding,
            )
            if index is not None and not selected_snapshot:
                story_cache.save_story_catalog(
                    content, index, document, progress=catalog_progress
                )
        content = with_game_id(
            content, reverse_catalog.adapter_game_id(content.game, provider_id)
        )
        content = with_game_id(content, game_id)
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
    return content, document, index


def load_optional_store(path: str | Path) -> DialogueStore:
    """Keep small stories in memory and query large stories through the catalog."""
    try:
        indexed = Path(path).stat().st_size >= story_cache.story_catalog_minimum_bytes
    except OSError:
        indexed = False
    if indexed:
        return open_reading_catalog(path).store
    metadata, rows = load_optional_dialogue(path)
    return MemoryDialogueStore(rows, metadata=metadata)


def open_reading_catalog(
    path: PathInput,
    *,
    game_id: str | None = None,
    bindings: CatalogBindings | None = None,
    audio_root: Path | None = None,
) -> ReadingCatalog:
    """Admit once, then query the derived index without loading the whole corpus."""
    path = Path(path).expanduser().absolute()
    signature = source_signature(path)
    content, document, index = _inspect_story_index(
        path,
        provider_id=bindings.provider_id if bindings else "local-story-index",
        game_id=game_id,
        bindings=bindings,
    )
    if index is not None:
        # DialogueCatalog verifies the sidecar against the admitted evidence digest.
        owner = story_cache.open_indexed_dialogue(path, index, content, document)
        if owner.signature != signature:
            owner.close()
            raise StoryContentChanged("Story content changed during reading admission")
        return ReadingCatalog(
            content.game_id or "",
            content.game,
            ContentRevision.from_catalog(owner),
            IndexedDialogueStore(owner, game_id=content.game_id),
            audio_root,
            bindings=bindings,
        )
    payload = story_source.verified_payload(path, content.story_index_sha256)
    assert document is not None
    store = MemoryDialogueStore(
        dialogue_from_story_index(path, document, game_id=content.game_id),
        metadata=document.metadata,
        game_id=content.game_id,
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
        bindings=bindings,
    )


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
    if path.stat().st_size < story_cache.story_catalog_minimum_bytes:
        return story_source.load_verified_story_index_document(path, expected_sha256)
    header = story_source.story_header(path)
    if "selection_origin" in header:
        return story_source.load_verified_story_index_document(path, expected_sha256)

    evidence = read_source_audio_evidence_bytes(path)
    evidence_sha256 = hashlib.sha256(evidence).hexdigest()
    index = story_cache.IndexedStory.from_header(
        expected_sha256, evidence_sha256, header
    )
    try:
        locations = index.catalog.record_locations(
            expected_sha256, evidence_sha256, selected
        )
        if locations is not None:
            document = story_source.read_selected_story_rows(
                path, locations, expected_sha256, selected, source_order=source_order
            )
            story_source.assert_story_records_current(
                path, expected_sha256, evidence_sha256
            )
            return document
    except StoryContentChanged:
        raise
    except OSError, ValueError, StoryIndexError:
        # Damaged hints require canonical admission of the entire story.
        pass

    document = story_source.load_verified_story_index_document(path, expected_sha256)
    story_source.assert_story_records_current(path, expected_sha256, evidence_sha256)
    # Rebuild from the document we just verified, without reopening the bad catalog.
    content = content_from_document(
        document,
        expected_sha256,
        provider_id="local-story-index",
        evidence_payload=evidence,
        binding=None,
    )
    story_cache.save_story_catalog(content, index, document)
    story_source.assert_story_records_current(path, expected_sha256, evidence_sha256)
    return document
