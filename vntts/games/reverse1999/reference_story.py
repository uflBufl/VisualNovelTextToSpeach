"""Identify original main-story and voiced event references for transcription."""

import hashlib
import json
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from vntts_artifacts.story_index import StoryIndexError

from vntts.application_directories import get_local_data_directory
from vntts.content_revision import SourceSignature, source_signature
from vntts.games.reverse1999 import extractor_available
from vntts.path_safety import open_regular_binary
from vntts.reading.content.original_speech import read_source_audio_evidence_bytes
from vntts.reading.content.story_cache import story_catalog_path
from vntts.reading.content.story_source import story_header
from vntts.story_catalog import StoryCatalog
from vntts.voices import is_narrator, synthesis_character_for_line


def _voiced_event(row: Mapping[str, object], source: Mapping[str, object]) -> bool:
    from r1999extractor.source_audio_policy import classify_story_audio_cue

    if (
        row.get("source_audio_completeness") == "partial"
        or classify_story_audio_cue(source) != "voice_candidate"
    ):
        return False
    collection = row.get("collection_kind")
    if collection is not None:
        return collection in {"event", "event_story", "college"}
    # The current extractor leaves the json_episode event assets ungrouped.
    # Its "activity_story" sources are character stories, even with ActivityVoc.
    chapter = row.get("chapter")
    return (
        row.get("source_kind") == "story"
        and isinstance(chapter, str)
        and re.fullmatch(r"20[0-9]{4,5}", chapter) is not None
        and row.get("source") == f"json_story_step_{chapter}"
    )


def _reference(raw: bytes) -> tuple[str, str, str] | None:
    from r1999extractor.source_audio_policy import (
        effective_source_audio,
        has_full_main_story_source_audio,
    )

    row = json.loads(raw)
    if row.get("record_type") != "line":
        return None
    source = effective_source_audio(row)
    if source is None or len(source.get("source_media_ids", ())) != 1:
        return None
    if not has_full_main_story_source_audio(row) and not _voiced_event(row, source):
        return None
    if is_narrator(
        synthesis_character_for_line(row.get("speaker"), row.get("voice_character"))
    ):
        return None
    return row["line_id"], source["source_bank"], row["text"].strip()


@lru_cache(maxsize=1)
def _unindexed_references(
    path: Path, signature: SourceSignature
) -> set[tuple[str, str, str]]:
    # Reading can open a freshly imported game before Stories builds its catalog.
    with open_regular_binary(path) as stream:
        return {key for raw in stream if (key := _reference(raw)) is not None}


@lru_cache(maxsize=2)
def _catalog(path: Path, signature: SourceSignature) -> tuple[StoryCatalog, str, str]:
    from r1999extractor.index_checksums import verified_index_sha256

    checksum = verified_index_sha256(path, signature)
    evidence = hashlib.sha256(read_source_audio_evidence_bytes(path)).hexdigest()
    catalog = story_catalog_path(checksum, evidence, story_header(path))
    return StoryCatalog(catalog), checksum, evidence


def is_voiced_story_reference(
    line_ids: tuple[str, ...],
    source_bank: str | None,
    subtitle: str,
    *,
    root: Path | None = None,
) -> bool:
    """Match one exact original independently of the story being synthesized."""
    if (
        len(line_ids) != 1
        or line_ids[0].startswith("playable-voice:")
        or not source_bank
        or not subtitle.strip()
        or not extractor_available()
    ):
        return False
    if root is None:
        root = (
            get_local_data_directory() / "game-content" / "reverse1999" / "reverse1999"
        )
    path = root / "story-index.jsonl"
    key = line_ids[0], source_bank, subtitle.strip()
    try:
        signature = source_signature(path)
        catalog, checksum, evidence = _catalog(path, signature)
        locations = catalog.record_locations(checksum, evidence, line_ids)
        if locations is None:
            if catalog.path.exists():
                # An obsolete recording may refer to a line absent from this import.
                return False
            found = key in _unindexed_references(path, signature)
        else:
            _, offset, length, digest = locations[0]
            with open_regular_binary(path) as stream:
                stream.seek(offset)
                raw = stream.read(length)
            found = hashlib.sha256(raw).hexdigest() == digest and _reference(raw) == key
        return found and source_signature(path) == signature
    except OSError, StoryIndexError, ValueError, TypeError, KeyError, AttributeError:
        return False
