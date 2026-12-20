"""Character identities published alongside an imported story index."""

import hashlib
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from vntts_artifacts.story_index import StoryIndexRecord
from vntts_artifacts.voice_manifest import normalize_character_name

from vntts.application_directories import get_local_data_directory
from vntts.document_identity import is_lowercase_sha256
from vntts.json_types import decode_json, has_schema_version
from vntts.path_safety import open_regular_binary, read_regular_text


class CharacterPortrait(NamedTuple):
    path: str
    sha256: str


def character_portraits(
    index: Path,
    story_sha256: str,
    *,
    upgrade: bool = False,
    story_lines: Sequence[StoryIndexRecord] = (),
) -> dict[str, CharacterPortrait] | None:
    """Keep scene-based suggestions local to the requested Stories voice plan."""
    directory = index.parent / "portraits"
    manifest = directory / "characters.json"
    try:
        if directory.is_symlink() or manifest.is_symlink():
            return None
        portraits = _read_catalog(manifest, index, story_sha256, story_lines)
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
        return _read_catalog(manifest, index, story_sha256, story_lines)
    except OSError, ValueError, RuntimeError:
        logging.getLogger(__name__).warning(
            "Could not import character portraits", exc_info=True
        )
        return None


def _read_catalog(
    manifest: Path,
    index: Path,
    story_sha256: str,
    story_lines: Sequence[StoryIndexRecord],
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
    reserved: set[str] = set()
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
        reserved.add(digest)
        portrait = CharacterPortrait(str(manifest.parent / filename), digest)
        if portraits.setdefault(identity, portrait) != portrait:
            ambiguous.add(identity)
    groups: dict[str, set[str]] = defaultdict(set)
    for line in story_lines:
        identity = normalize_character_name(line.voice_character or line.speaker)
        if identity and identity != "narrator" and identity not in portraits:
            # Do not transfer a picture between different names sharing a voice.
            same_name = identity == normalize_character_name(line.speaker)
            groups[identity].add((line.collection_id or "") if same_name else "")
    if groups:
        for name, filename in _selected_scene_portraits(
            index, story_sha256, groups, files
        ).items():
            digest = files.get(filename)
            if is_lowercase_sha256(digest) and digest not in reserved:
                portraits[name] = CharacterPortrait(
                    str(manifest.parent / filename), digest
                )
    for identity in ambiguous:
        portraits.pop(identity)
    return portraits


def _selected_scene_portraits(
    index: Path,
    story_sha256: str,
    groups: dict[str, set[str]],
    files: dict[str, object],
) -> dict[str, str]:
    # The game can publish identical portraits under different asset IDs.
    # Only aliases affect the scan. Verify the selected file on every plan.
    by_digest: dict[str, str] = {}
    aliases = []
    for filename, digest in files.items():
        if isinstance(digest, str) and re.fullmatch(
            r"story-[a-zA-Z0-9_-]+\.png", filename
        ):
            original = by_digest.setdefault(digest, filename)
            if original != filename:
                aliases.append((filename, original))
    try:
        scenes = _scene_portraits(index, story_sha256, tuple(aliases))
    except OSError, ValueError:
        return {}
    selected = {}
    for identity, collections in groups.items():
        # A combined job may contain unrelated casts with the same role name.
        matches = {scenes.get((key, identity)) for key in collections}
        if len(matches) == 1 and (match := matches.pop()):
            selected[identity] = match
    return selected


@lru_cache(maxsize=2)
def _scene_portraits(
    index: Path, story_sha256: str, aliases: tuple[tuple[str, str], ...]
) -> dict[tuple[str, str], str]:
    """Use the complete story, including original speech and unselected stages."""
    filenames = dict(aliases)
    images: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
    checksum = hashlib.sha256()
    with open_regular_binary(index) as stream:
        for raw in stream:
            checksum.update(raw)
            if b'"portrait"' not in raw or b'.png"' not in raw:
                continue
            row = decode_json(raw)
            if not isinstance(row, dict):
                continue
            collection = row.get("collection_id")
            portrait = row.get("portrait")
            speaker = row.get("speaker")
            if (
                not isinstance(collection, str)
                or not collection
                or not isinstance(portrait, str)
                or not re.fullmatch(r"[a-zA-Z0-9_-]+\.png", portrait)
                or not isinstance(speaker, str)
                or row.get("kind") != "dialogue"
                or not row.get("speakable", True)
            ):
                continue
            name = normalize_character_name(speaker)
            if not name or name == "narrator":
                continue
            filename = f"story-{portrait}"
            filename = filenames.get(filename, filename)
            images[collection, name][filename] += 1
            owners[collection, filename].add(name)
    if checksum.hexdigest() != story_sha256:
        raise ValueError("Story changed while matching portraits")
    result = {}
    for (collection, name), counts in images.items():
        portrait, count = counts.most_common(1)[0]
        # A scene can show a listener. Require repeated, majority evidence
        # for the speaker and no other named speaker using this face.
        if (
            count >= 2
            and count * 2 > counts.total()
            and len(owners[collection, portrait]) == 1
        ):
            result[collection, name] = portrait
    return result
