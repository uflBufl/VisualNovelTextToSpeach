"""Validate file bindings in a prepared game pack."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vntts_artifacts.game_pack import (
    GAME_PACK_SCHEMA,
    SUPPORTED_GAME_PACK_SCHEMA_VERSIONS,
)

from vntts import path_safety
from vntts.document_identity import is_lowercase_sha256
from vntts.path_safety import contained_path, safe_relative_path
from vntts.reading.content.story_source import story_header


@dataclass(frozen=True)
class PackFiles:
    game_id: str
    story_index: Path
    story_sha256: str
    voice_manifest: Path
    voice_sha256: str
    generated_manifest: Path | None
    sequence: Path | None
    sequence_sha256: str | None


def _document(path: Path) -> dict[str, object]:
    if path.is_symlink() or path.is_junction():
        raise ValueError("Prepared manifest must not be a link")
    value = json.loads(path_safety.read_regular_bytes(path))
    if not isinstance(value, dict):
        raise ValueError("Prepared manifest must be an object")
    return value


def _bound_component(root: Path, binding: object) -> tuple[Path, str]:
    if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
        raise ValueError("Prepared pack component binding is invalid")
    checksum = binding["sha256"]
    if not is_lowercase_sha256(checksum):
        raise ValueError("Prepared pack component checksum is invalid")
    relative = safe_relative_path(binding["path"], "Prepared pack component")
    current = root
    for part in relative.parts:
        current /= part
        if current.is_symlink() or current.is_junction():
            raise ValueError("Prepared pack component must not be a link")
    path = contained_path(root, relative, "Prepared pack component")
    if hashlib.sha256(path_safety.read_regular_bytes(path)).hexdigest() != checksum:
        raise ValueError("Prepared pack component checksum changed")
    return path, checksum


def read_pack(
    path: Path,
    *,
    expected_game: str,
    explicit: bool,
    warn: Callable[[str], object],
    fallback_name: str | None = None,
) -> PackFiles | None:
    document = _document(path)
    version = document.get("schema_version")
    if (
        document.get("schema") != GAME_PACK_SCHEMA
        or type(version) is not int
        or version not in SUPPORTED_GAME_PACK_SCHEMA_VERSIONS
    ):
        raise ValueError("Unsupported prepared game pack")
    game_metadata = document.get("game")
    if not isinstance(game_metadata, dict) or not isinstance(
        game_metadata.get("id"), str
    ):
        raise ValueError("Prepared pack has no game identity")
    pack_game = game_metadata["id"]
    if expected_game and expected_game != pack_game:
        raise ValueError("Prepared pack game identity changed")
    components = document.get("components")
    if not isinstance(components, dict):
        raise ValueError("Prepared game pack components are invalid")
    if not explicit and "generated_audio" not in components:
        return None
    story, story_hash = _bound_component(path.parent, components.get("story_index"))
    if not expected_game and (
        "vntts.self-service" in document or pack_game == fallback_name
    ):
        # Stories publishes a display name as the portable ID for anonymous
        # jobs. This also applies to exported packs outside the job archive.
        header = story_header(story)
        if "game_id" not in header and pack_game == (
            header.get("game") or fallback_name
        ):
            pack_game = ""
    voices, voice_hash = _bound_component(path.parent, components.get("voice_manifest"))
    manifest = None
    sequence_path = None
    sequence_hash = None
    if "generated_audio" in components:
        generated = components["generated_audio"]
        if not isinstance(generated, dict) or set(generated) != {"manifest", "wavs"}:
            raise ValueError("Prepared generated-audio component is invalid")
        manifest, _ = _bound_component(path.parent, generated["manifest"])
        if components.get("live_sequence_plan") is not None:
            try:
                sequence_path, sequence_hash = _bound_component(
                    path.parent, components["live_sequence_plan"]
                )
            except (OSError, ValueError) as error:
                warn(f"Prepared dialogue context ignored: {error}")
    return PackFiles(
        game_id=pack_game,
        story_index=story,
        story_sha256=story_hash,
        voice_manifest=voices,
        voice_sha256=voice_hash,
        generated_manifest=manifest,
        sequence=sequence_path,
        sequence_sha256=sequence_hash,
    )
