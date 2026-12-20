"""Read story documents and selected source rows against an expected revision."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from vntts_artifacts.story_index import StoryIndexDocument

from vntts.document_identity import sha256_file
from vntts.json_types import decode_json
from vntts.path_safety import open_regular_binary, open_regular_text, read_regular_bytes
from vntts.reading.content.original_speech import read_source_audio_evidence_bytes
from vntts.story_index_snapshot import load_story_index_snapshot

PathInput = str | os.PathLike[str]
type RowLocation = tuple[str, int, int, str]


class StoryContentChanged(ValueError):
    """Story content changed after it was selected or while it was being admitted."""


def story_header(path: Path) -> Mapping[str, object]:
    with open_regular_text(path, encoding="utf-8") as stream:
        metadata = decode_json(stream.readline())
    return metadata if isinstance(metadata, dict) else {}


def has_selection_origin(path: Path) -> bool:
    return "selection_origin" in story_header(path)


def verified_payload(path: Path, expected_sha256: str) -> bytes:
    payload = read_regular_bytes(path)
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    return payload


def _parse_document(
    path: Path, expected_sha256: str, *, remember: bool
) -> StoryIndexDocument:
    payload = verified_payload(path, expected_sha256)
    document = load_story_index_snapshot(path, payload)
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    if remember:
        from vntts.selected_story_snapshot import remember_parsed_story_source

        remember_parsed_story_source(document, payload, expected_sha256)
    return document


@lru_cache(maxsize=8)
def cached_story_index_document(path: str, expected_sha256: str) -> StoryIndexDocument:
    return _parse_document(Path(path), expected_sha256, remember=True)


def load_verified_story_index_document(
    path: PathInput, expected_sha256: str
) -> StoryIndexDocument:
    """Reuse an immutable parse while still checking the current file bytes."""
    path = Path(path).expanduser().resolve()
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content checksum changed")
    if has_selection_origin(path):
        return _parse_document(path, expected_sha256, remember=False)
    return cached_story_index_document(str(path), expected_sha256)


def read_for_inspection(
    path: Path, checksum: str, *, selected: bool, indexed: bool
) -> tuple[StoryIndexDocument, str]:
    """Only plain, small sources may retain a parsed document between inspections."""
    if selected:
        # Membership must be verified against the current parent on every read.
        return _parse_document(path, checksum, remember=False), "miss"
    if indexed:
        # SQL publication checks the on-disk source again while indexing its rows.
        return load_story_index_snapshot(path, verified_payload(path, checksum)), "miss"
    hits = cached_story_index_document.cache_info().hits
    document = cached_story_index_document(str(path), checksum)
    state = "memory" if cached_story_index_document.cache_info().hits > hits else "miss"
    return document, state


def _capture_story_rows(
    path: Path,
    locations: tuple[RowLocation, ...],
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
            raise ValueError("Story catalog source row changed")
        rows.append(
            selected_raw if selected_raw.endswith(b"\n") else selected_raw + b"\n"
        )
    return header, rows


def read_selected_story_rows(
    path: Path,
    locations: tuple[RowLocation, ...],
    expected_sha256: str,
    selected: tuple[str, ...],
    *,
    source_order: bool,
) -> StoryIndexDocument:
    """Verify the requested identities against the rows at the suggested offsets."""
    if source_order:
        locations = tuple(sorted(locations, key=lambda row: row[1]))
    header, rows = _capture_story_rows(path, locations, expected_sha256)
    metadata = decode_json(header.decode("utf-8"))
    if not isinstance(metadata, dict) or type(metadata.get("line_count")) is not int:
        raise ValueError("Story catalog source metadata changed")
    metadata["line_count"] = len(rows)
    selected_payload = (
        json.dumps(metadata, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode() + b"".join(rows)
    document = load_story_index_snapshot(path, selected_payload)
    observed = tuple(record.line_id for record in document.records)
    expected = tuple(row[0] for row in locations) if source_order else selected
    if observed != expected or (source_order and set(observed) != set(selected)):
        raise ValueError("Story catalog selected identities changed")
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


def assert_story_records_current(
    path: Path, expected_sha256: str, evidence_sha256: str
) -> None:
    if sha256_file(path) != expected_sha256:
        raise StoryContentChanged("Story content changed while it was being read")
    if (
        hashlib.sha256(read_source_audio_evidence_bytes(path)).hexdigest()
        != evidence_sha256
    ):
        raise StoryContentChanged(
            "Story audio evidence changed while it was being read"
        )
