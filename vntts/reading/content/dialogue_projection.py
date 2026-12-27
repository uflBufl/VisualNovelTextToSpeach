"""Convert imported story records and legacy dialogue documents to reading lines."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from vntts_artifacts.story_index import (
    StoryIndexDocument,
    StoryIndexError,
    StoryIndexLine,
    StoryIndexRecord,
    load_story_index,
    load_story_index_document,
)

from vntts.reading.content.original_speech import UNKNOWN_AUDIO, SourceAudioPolicy
from vntts.reading.dialogue import ChapterDialogue


def dialogue_from_document(
    document: Mapping[str, object],
) -> tuple[ChapterDialogue, ...]:
    rows: list[ChapterDialogue] = []
    policy = SourceAudioPolicy(document)
    dialogue = document.get("dialogue", ())
    for raw_entry in dialogue if isinstance(dialogue, Sequence) else ():
        if not isinstance(raw_entry, Mapping):
            continue
        entry = _string_mapping(raw_entry)
        chapter = str(entry.get("chapter", "")).strip()
        speaker = str(entry.get("speaker_name") or "").strip()
        text = str(entry.get("text") or "").strip()
        if not chapter or not speaker or not text:
            continue
        sequence_value = entry.get("sequence", 0)
        try:
            sequence = (
                int(sequence_value)
                if isinstance(sequence_value, int | float | str | bytes | bytearray)
                else 0
            )
        except ValueError:
            sequence = 0
        line_id = str(entry.get("line_id") or "").strip() or None
        text_hash = str(entry.get("text_sha256") or "").strip() or None
        audio = policy.project(entry)
        rows.append(
            ChapterDialogue(
                line_id,
                chapter,
                sequence,
                speaker,
                text,
                text_hash,
                source_audio_status=audio.status,
                source_audio_id=audio.audio_id,
                source_audio_duration_seconds=audio.wait_seconds,
                source_audio_completeness=audio.completeness,
                source_audio_authoritative=audio.authoritative,
                story_order=_story_order(entry.get("story_order")),
                episode_start_chapter=_episode_start_chapter(
                    entry.get("episode_start_chapter")
                ),
            )
        )
    return tuple(rows)


def load_optional_dialogue(
    path: str | Path,
) -> tuple[Mapping[str, object], tuple[ChapterDialogue, ...]]:
    try:
        document = load_story_index_document(path)
    except StoryIndexError, ValueError:
        try:
            metadata, lines = load_story_index(path)
        except StoryIndexError:
            return {}, ()
        return metadata, _index_dialogue(path, metadata, lines, None)
    return document.metadata, dialogue_from_story_index(path, document)


def dialogue_from_story_index(
    path: str | Path,
    document: StoryIndexDocument,
    *,
    game_id: str | None = None,
) -> tuple[ChapterDialogue, ...]:
    return _index_dialogue(
        path, document.metadata, document.records, document, game_id=game_id
    )


def _index_dialogue(
    path: str | Path,
    metadata: Mapping[str, object],
    indexed_lines: Sequence[StoryIndexLine],
    document: StoryIndexDocument | None,
    *,
    game_id: str | None = None,
) -> tuple[ChapterDialogue, ...]:
    policy = SourceAudioPolicy(metadata, game_id=game_id)
    audio_by_id = policy.index(path, indexed_lines, document)
    collections = metadata.get("collections")
    story_titles = {
        str(collection.get("collection_id") or "").strip(): str(
            collection.get("title") or ""
        ).strip()
        for raw_collection in (collections if isinstance(collections, Sequence) else ())
        if isinstance(raw_collection, Mapping)
        for collection in (_string_mapping(raw_collection),)
    }

    def rows() -> Iterable[ChapterDialogue]:
        for line in indexed_lines:
            fields = line.document if isinstance(line, StoryIndexRecord) else {}
            audio = audio_by_id.get(line.line_id, UNKNOWN_AUDIO)
            status, audio_id = audio.status, audio.audio_id
            collection_id = getattr(line, "collection_id", None)
            if document is None:
                # Older readers omit optional fields. Keep audio recovered from the file.
                status = getattr(line, "source_audio_status", status)
                audio_id = getattr(line, "source_audio_id", None) or audio_id
            yield ChapterDialogue(
                line.line_id,
                line.chapter,
                line.sequence,
                line.speaker,
                line.text,
                line.text_sha256,
                source_audio_status=status,
                source_audio_id=audio_id,
                source_audio_duration_seconds=audio.wait_seconds,
                source_audio_completeness=audio.completeness,
                story_title=story_titles.get(collection_id or ""),
                source_audio_authoritative=audio.authoritative,
                story_order=_story_order(fields.get("story_order")),
                source_audio_main_story=document is not None
                and audio.main_story_original,
                episode_start_chapter=_episode_start_chapter(
                    fields.get("episode_start_chapter")
                ),
            )

    return tuple(rows())


def _story_order(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _episode_start_chapter(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _string_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): item for key, item in value.items()}
