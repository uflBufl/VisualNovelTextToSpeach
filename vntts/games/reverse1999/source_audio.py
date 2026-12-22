"""Load Reverse: 1999's source-audio policy only for records that use it."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

from vntts_artifacts.story_index import StoryIndexError

from vntts.application_directories import get_config_directory
from vntts.document_identity import canonical_document_sha256
from vntts.games.reverse1999 import GAME_ID, GAME_NAME, extractor_available
from vntts.path_safety import read_regular_bytes

if TYPE_CHECKING:
    from r1999extractor.story_effects import StoryEffect

SOURCE_AUDIO_SUPPORT_REQUIRED = (
    "Install optional Reverse: 1999 support to verify original source audio."
)
_import_audio_directory: ContextVar[Path | None] = ContextVar(
    "reverse1999_import_audio_directory", default=None
)


def require_source_audio_support() -> None:
    if not extractor_available():
        raise StoryIndexError(SOURCE_AUDIO_SUPPORT_REQUIRED)


@contextmanager
def importing_story_effects(audio_directory: Path | None) -> Iterator[None]:
    """Inspect an import against its own audio before publishing the installation."""
    token = _import_audio_directory.set(audio_directory)
    try:
        yield
    finally:
        _import_audio_directory.reset(token)


def _saved_audio_directory() -> Path | None:
    try:
        saved = json.loads(
            read_regular_bytes(get_config_directory() / "reverse1999-installation.json")
        )
        audio = Path(saved["audio_directory"])
    except OSError, KeyError, TypeError, ValueError:
        return None
    return audio if audio.is_absolute() else None


def _effect_resources() -> tuple[Path, Path] | None:
    """Use only the locally selected game and an already installed decoder."""
    audio = _import_audio_directory.get() or _saved_audio_directory()
    if audio is None:
        return None
    from vntts.game_audio_decoder import find_game_decoder

    decoder = find_game_decoder()
    return (audio, decoder) if decoder is not None else None


def story_effect_revision() -> str:
    """The same story index can acquire or lose common banks between imports."""
    resources = _effect_resources()
    if resources is None or not extractor_available():
        return ""
    from r1999extractor.story_effects import effect_bank_stamp

    audio, decoder = resources
    return canonical_document_sha256(
        (str(audio), str(decoder), effect_bank_stamp(audio))
    )


def native_story_effect(
    record: Mapping[str, object], *, reverse_story: bool
) -> StoryEffect | None:
    if not reverse_story or not record.get("story_audio_cues"):
        return None
    require_source_audio_support()
    from r1999extractor.effect_captions import matched_story_cue

    cue = matched_story_cue(record)
    if cue is None or (resources := _effect_resources()) is None:
        return None
    from r1999extractor.story_effects import story_effect

    audio, decoder = resources
    return story_effect(cue, audio, decoder=decoder)


def uses_source_audio_policy(
    metadata: Mapping[str, object], *, game_id: str | None = None
) -> bool:
    """Keep legacy extractor indexes separate from canonical game registration."""
    identity = metadata.get("game_id") or metadata.get("game")
    return (
        game_id in (GAME_ID, GAME_NAME)
        or identity in (GAME_ID, GAME_NAME)
        or "source_audio_semantics" in metadata
        or metadata.get("source_audio_completeness_policy")
        == "main-story-available-source-audio-v2"
    )


def pack_supplies_audio_policy(
    metadata: Mapping[str, object], game_id: str | None
) -> bool:
    """Only a binding that changes the story's policy needs its own derived data."""
    return game_id in (GAME_ID, GAME_NAME) and not uses_source_audio_policy(metadata)


def _legacy_source(record: Mapping[str, object]) -> bool:
    if str(record.get("line_id", "")).startswith(f"{GAME_ID}:"):
        return True
    cues = record.get("story_audio_cues")
    return isinstance(cues, list) and any(
        isinstance(cue, Mapping)
        and str(cue.get("source_bank", "")).casefold().startswith("plotvoc_")
        and str(cue.get("source_event", "")).casefold().startswith("play_plotvoc_")
        for cue in cues
    )


def declares_source_audio(record: Mapping[str, object], *, reverse_story: bool) -> bool:
    return (
        record.get("source_audio_status") == "available"
        or record.get("audio_status") == "installed"
        or record.get("story_audio_cues", ()) not in ((), [])
    ) and (reverse_story or _legacy_source(record))


def _extractor_policy() -> ModuleType:
    try:
        from r1999extractor import source_audio_policy
    except ModuleNotFoundError as error:
        if error.name != "r1999extractor":
            raise
        raise StoryIndexError(SOURCE_AUDIO_SUPPORT_REQUIRED) from error
    return cast(ModuleType, source_audio_policy)


def _can_project_cues(record: Mapping[str, object]) -> bool:
    """A primary recording is independent of the optional fallback cue list."""
    if record.get("source_audio_status") == "available":
        return True
    cues = record.get("story_audio_cues", ())
    if not isinstance(cues, (list, tuple)) or any(
        not isinstance(cue, Mapping) for cue in cues
    ):
        return False
    if not cues:
        return True
    # Only the selected voice cue needs an identity. Effects can omit these fields.
    selected = _extractor_policy().effective_source_audio(record)
    if selected is None:
        return True
    audio_id = selected.get("source_audio_id")
    index = selected.get("cue_index")
    return (
        isinstance(audio_id, str)
        and bool(audio_id.strip())
        and type(index) is int
        and index > 0
    )


def project_source_audio(
    record: Mapping[str, object], *, reverse_story: bool
) -> tuple[Mapping[str, object], bool]:
    """Resolve the effective cue and its main-story status together."""
    if not declares_source_audio(
        record, reverse_story=reverse_story
    ) or not _can_project_cues(record):
        return record, False
    policy = _extractor_policy()
    source = policy.effective_source_audio(record)
    if source is None:
        return record, False
    if source is not record:
        projected = dict(record)
        policy.apply_main_story_source_audio_policy({}, [projected])
        record = projected
    return record, bool(policy.has_full_main_story_source_audio(record))


def has_full_main_story_source_audio(
    record: Mapping[str, object], *, reverse_story: bool
) -> bool:
    if not declares_source_audio(
        record, reverse_story=reverse_story
    ) or not _can_project_cues(record):
        return False
    return bool(_extractor_policy().has_full_main_story_source_audio(record))


def is_event_episode_source(record: Mapping[str, object]) -> bool:
    order = record.get("event_episode_order")
    chapter = record.get("chapter")
    return (
        record.get("collection_kind") in ("event", "college")
        and type(order) is int
        and order >= 0
        and record.get("source_kind") == "story"
        and isinstance(chapter, str)
        and bool(chapter)
        and record.get("source") == f"json_story_step_{chapter}"
    )


def has_event_episode_original(record: Mapping[str, object]) -> bool:
    """Recognize installed speech on a story row attributed to an event episode."""
    if (
        not is_event_episode_source(record)
        or record.get("source_audio_completeness") == "partial"
        or not declares_source_audio(record, reverse_story=True)
        or not _can_project_cues(record)
    ):
        return False
    policy = _extractor_policy()
    source = policy.effective_source_audio(record)
    if source is None or policy.classify_story_audio_cue(source) != "voice_candidate":
        return False
    audio_id = source.get("source_audio_id")
    media_ids = source.get("source_media_ids")
    return (
        isinstance(audio_id, str)
        and bool(audio_id.strip())
        and isinstance(media_ids, list)
        and len(media_ids) == 1
        and type(media_ids[0]) is int
        and media_ids[0] > 0
        and media_ids == source.get("available_media_ids")
    )


def has_full_story_source_audio(
    record: Mapping[str, object], *, reverse_story: bool
) -> bool:
    return has_full_main_story_source_audio(record, reverse_story=reverse_story) or (
        reverse_story and has_event_episode_original(record)
    )


def apply_main_story_source_audio_policy(
    metadata: dict[str, object], records: list[dict[str, object]]
) -> bool:
    reverse_story = uses_source_audio_policy(metadata)
    if not reverse_story:
        records = [record for record in records if _legacy_source(record)]
    if not any(declares_source_audio(record, reverse_story=True) for record in records):
        return False
    if any(not _can_project_cues(record) for record in records):
        raise StoryIndexError("Invalid source audio cue in story index")
    return bool(
        _extractor_policy().apply_main_story_source_audio_policy(metadata, records)
    )
