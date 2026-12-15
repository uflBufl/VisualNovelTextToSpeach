"""Reusable Reverse: 1999 chapter graphs for overlapping story selections."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from vntts_artifacts.atomic_io import atomic_output_path
from vntts_artifacts.live_sequence import (
    LIVE_SEQUENCE_SCHEMA,
    LIVE_SEQUENCE_SCHEMA_VERSION,
)
from vntts_artifacts.story_index import StoryIndexDocument

from vntts.document_identity import canonical_document_sha256
from vntts.path_safety import read_regular_bytes

_EXTRACTOR = "reverse1999-extractor"


def _cache_available(directory: Path) -> bool:
    return not any(
        path.is_symlink() or path.is_junction()
        for path in (directory.parent, directory)
    )


def _installed_extractor(command: Sequence[str]) -> tuple[str, str] | None:
    # An external CLI on PATH can use a different installation. The same package
    # version has shipped both numeric transitions and explicit story-group edges.
    if len(command) == 1:
        executable = Path(command[0])
        if (
            executable.is_symlink()
            or executable.stem != "r1999-live-sequence"
            or (executable.parent.resolve() != Path(sys.executable).parent.resolve())
        ):
            return None
    elif tuple(command) not in (
        (sys.executable, "-m", "r1999extractor.live_sequence"),
        (sys.executable, "--prepared-sequence-worker"),
    ):
        return None
    try:
        package = distribution(_EXTRACTOR)
        origin = json.loads(package.read_text("direct_url.json") or "{}")
        revision = origin["vcs_info"]["commit_id"]
        version = package.version
    except (
        PackageNotFoundError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RecursionError,
    ):
        return None
    if (
        not version
        or version == "0+unknown"
        or not isinstance(revision, str)
        or not revision
    ):
        return None
    return version, revision


@dataclass(frozen=True)
class ChapterSelection:
    root: Path
    story_sha256: str
    lines: dict[str, str]

    @classmethod
    def from_story(
        cls, root: Path, story_sha256: str, story: StoryIndexDocument
    ) -> ChapterSelection:
        # The extractor decides speech versus wait from membership in this set.
        lines: dict[str, list[str]] = defaultdict(list)
        for record in story.records:
            lines[record.chapter].append(record.line_id)
        return cls(
            root,
            story_sha256,
            {
                name: canonical_document_sha256(sorted(ids))
                for name, ids in lines.items()
            },
        )


@dataclass(frozen=True)
class ChapterCache:
    directory: Path
    selection: ChapterSelection
    source_sha256: str
    version: str
    keys: dict[str, str]

    @classmethod
    def for_selection(
        cls,
        selection: ChapterSelection,
        publisher: Sequence[str],
        source_sha256: str,
    ) -> ChapterCache | None:
        producer = _installed_extractor(publisher)
        if producer is None:
            return None
        directory = selection.root / "sequence-chapters"
        if not _cache_available(directory):
            return None
        keys = {
            chapter: canonical_document_sha256(
                [
                    LIVE_SEQUENCE_SCHEMA,
                    LIVE_SEQUENCE_SCHEMA_VERSION,
                    _EXTRACTOR,
                    producer,
                    source_sha256,
                    chapter,
                    selection.lines[chapter],
                ]
            )
            for chapter in sorted(selection.lines)
        }
        return cls(directory, selection, source_sha256, producer[0], keys)

    def _matches(self, name: str, chapter: dict[str, object]) -> bool:
        events = chapter["events"]
        if not isinstance(events, list) or chapter["chapter"] != name:
            return False
        ids = sorted(event["line_id"] for event in events if event["kind"] == "speech")
        return canonical_document_sha256(ids) == self.selection.lines[name]

    def assemble(self, check_cancelled: Callable[[], None]) -> bytes | None:
        chapters = []
        for name, key in self.keys.items():
            check_cancelled()
            path = self.directory / f"{key}.chapter"
            try:
                if path.is_symlink():
                    return None
                data = read_regular_bytes(path)
                checksum, payload = data[:32], data[32:]
                if hashlib.sha256(key.encode() + payload).digest() != checksum:
                    return None
                chapter = json.loads(payload)
                if not self._matches(name, chapter):
                    return None
            except OSError, ValueError, KeyError, TypeError, RecursionError:
                return None
            chapters.append(chapter)
        # Match the publisher's field order and JSON encoding. The exact plan
        # digest is part of the Fish queue identity.
        document = {
            "schema": LIVE_SEQUENCE_SCHEMA,
            "schema_version": LIVE_SEQUENCE_SCHEMA_VERSION,
            "game_id": "reverse1999",
            "producer": {"name": _EXTRACTOR, "version": self.version},
            "story_index_sha256": self.selection.story_sha256,
            "source_extract_sha256": self.source_sha256,
            "chapters": chapters,
        }
        try:
            return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode()
        except ValueError, RecursionError:
            return None

    def remember(self, payload: bytes, check_cancelled: Callable[[], None]) -> None:
        """Only fresh, admitted publisher output can populate the disposable cache."""
        # The cache directory may have changed while the extractor was running.
        if not _cache_available(self.directory):
            return
        document = json.loads(payload)
        if document["producer"] != {"name": _EXTRACTOR, "version": self.version}:
            return
        for chapter in document["chapters"]:
            check_cancelled()
            name = chapter["chapter"]
            if name not in self.keys or not self._matches(name, chapter):
                continue
            key = self.keys[name]
            body = json.dumps(
                chapter, ensure_ascii=False, separators=(",", ":")
            ).encode()
            checksum = hashlib.sha256(key.encode() + body).digest()
            try:
                with atomic_output_path(self.directory / f"{key}.chapter") as temporary:
                    temporary.write_bytes(checksum + body)
            except OSError:
                # Read-only or full cache storage must not block playback.
                return
