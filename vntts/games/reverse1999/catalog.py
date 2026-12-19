"""Trusted catalog locations and legacy index detection for Reverse: 1999."""

import json
from collections.abc import Mapping
from pathlib import Path

from platformdirs import user_data_path

from vntts.games.reverse1999 import GAME_ID, GAME_NAME
from vntts.json_types import decode_json
from vntts.path_safety import open_regular_text


def adapter_game_id(game: str | None, provider_id: str | None) -> str | None:
    # Only the installed-game adapter owns this mapping; generic providers do not.
    if provider_id == GAME_ID and game == GAME_NAME:
        return GAME_ID
    return None


def index_paths(data_root: Path, environment: Mapping[str, str]) -> tuple[Path, Path]:
    configured_extractor_root = environment.get("R1999_EXTRACTOR_DATA")
    extractor_root: Path = (
        Path(configured_extractor_root).expanduser()
        if configured_extractor_root
        else Path(user_data_path("Reverse1999Extractor", appauthor=False))
    )
    installed_story = (
        data_root / "game-content" / GAME_ID / GAME_ID / "story-index.jsonl"
    )
    extractor_story = extractor_root / GAME_ID / "story-index.jsonl"
    return installed_story, extractor_story


def is_outdated(path: Path) -> bool:
    try:
        with open_regular_text(path, encoding="utf-8") as stream:
            metadata = decode_json(next(stream))
    except OSError, UnicodeError, StopIteration, json.JSONDecodeError:
        return False
    return (
        isinstance(metadata, dict)
        and metadata.get("game") == GAME_NAME
        and not metadata.get("collections")
        and not metadata.get("map_content_version")
    )
