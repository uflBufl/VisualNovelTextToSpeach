"""Load Reverse: 1999's source-audio policy only for records that use it."""

from collections.abc import Mapping
from types import ModuleType
from typing import cast

from vntts_artifacts.story_index import StoryIndexError

from vntts.games.reverse1999 import extractor_available

SOURCE_AUDIO_SUPPORT_REQUIRED = (
    "Install optional Reverse: 1999 support to verify original source audio."
)


def require_source_audio_support() -> None:
    if not extractor_available():
        raise StoryIndexError(SOURCE_AUDIO_SUPPORT_REQUIRED)


def declares_source_audio(record: Mapping[str, object]) -> bool:
    return (
        record.get("source_audio_status") == "available"
        or record.get("audio_status") == "installed"
        or record.get("story_audio_cues", ()) not in ((), [])
    )


def _extractor_policy() -> ModuleType:
    try:
        from r1999extractor import source_audio_policy
    except ModuleNotFoundError as error:
        if error.name != "r1999extractor":
            raise
        raise StoryIndexError(SOURCE_AUDIO_SUPPORT_REQUIRED) from error
    return cast(ModuleType, source_audio_policy)


def effective_source_audio(record: Mapping[str, object]) -> Mapping[str, object] | None:
    if not declares_source_audio(record):
        return None
    return cast(
        Mapping[str, object] | None, _extractor_policy().effective_source_audio(record)
    )


def has_full_main_story_source_audio(record: Mapping[str, object]) -> bool:
    if not declares_source_audio(record):
        return False
    return bool(_extractor_policy().has_full_main_story_source_audio(record))


def apply_main_story_source_audio_policy(
    metadata: dict[str, object], records: list[dict[str, object]]
) -> bool:
    if not any(declares_source_audio(record) for record in records):
        return False
    return bool(
        _extractor_policy().apply_main_story_source_audio_policy(metadata, records)
    )
