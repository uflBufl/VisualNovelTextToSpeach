"""Character identities published alongside an imported story index."""

import logging
import re
from pathlib import Path
from typing import NamedTuple

from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.application_directories import get_local_data_directory
from vntts.document_identity import is_lowercase_sha256
from vntts.json_types import decode_json, has_schema_version
from vntts.path_safety import read_regular_text


class CharacterPortrait(NamedTuple):
    path: str
    sha256: str


def character_portraits(
    index: Path, story_sha256: str, *, upgrade: bool = False
) -> dict[str, CharacterPortrait] | None:
    """Use only the character map for this revision, never scene co-occurrences."""
    directory = index.parent / "portraits"
    manifest = directory / "characters.json"
    try:
        if directory.is_symlink() or manifest.is_symlink():
            return None
        portraits = _read_catalog(manifest, story_sha256)
        if portraits is not None or not upgrade:
            return portraits
        # Backfill only app-owned imports. Never run the extractor on a
        # selected pack, a user-supplied catalog or an arbitrary source path.
        installed = get_local_data_directory() / "game-content" / "reverse1999"
        if (
            index != installed / "reverse1999" / "story-index.jsonl"
            or index.is_symlink()
        ):
            return None
        from r1999extractor.story_portraits import prepare_story_portraits

        prepare_story_portraits(index)
        return _read_catalog(manifest, story_sha256)
    except OSError, ValueError, RuntimeError:
        logging.getLogger(__name__).warning(
            "Could not import character portraits", exc_info=True
        )
        return None


def _read_catalog(
    manifest: Path, story_sha256: str
) -> dict[str, CharacterPortrait] | None:
    try:
        data = decode_json(read_regular_text(manifest, encoding="utf-8"))
    except OSError, ValueError:
        return None
    if (
        not isinstance(data, dict)
        or data.get("schema") != "r1999.story-portraits"
        or not has_schema_version(data, 1)
        or data.get("story_index_sha256") != story_sha256
        or not isinstance(files := data.get("portraits"), dict)
        or not isinstance(names := data.get("characters"), dict)
    ):
        return None

    portraits: dict[str, CharacterPortrait] = {}
    ambiguous: set[str] = set()
    for name, filename in names.items():
        identity = normalize_character_name(name)
        if (
            not identity
            or identity == "narrator"
            or not isinstance(filename, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+\.png", filename)
            or not is_lowercase_sha256(digest := files.get(filename))
        ):
            continue
        portrait = CharacterPortrait(str(manifest.parent / filename), digest)
        if portraits.setdefault(identity, portrait) != portrait:
            ambiguous.add(identity)
    for identity in ambiguous:
        portraits.pop(identity)
    return portraits
