"""Group story-index records and summarize each selectable story."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from vntts_artifacts.story_index import StoryIndexDocument, StoryIndexRecord

from vntts.reading.content.original_speech import has_authoritative_source_audio

_MAP_CONTENT_TITLES = {"note": "Map notes", "dialogue": "Map conversations"}


def legacy_map_selection_replacement(selection_id: str) -> str | None:
    parent, _, kind = selection_id.rpartition(":map:")
    return f"{parent}:map:all" if parent and kind in _MAP_CONTENT_TITLES else None


@dataclass(frozen=True)
class StorySelection:
    selection_id: str
    title: str
    kind: str
    order: int
    line_ids: Sequence[str]
    line_count: int
    speakable_lines: int
    original_audio_lines: int
    generation_lines: int
    speaker_count: int
    speakers: tuple[str, ...]
    playback_speakers: tuple[str, ...]
    generation_text_characters: int
    episode_titles: tuple[str, ...] = ()
    character_names: tuple[str, ...] = ()
    parent_story_id: str | None = None
    parent_story_title: str | None = None
    release_label: str | None = None
    release_order: int = 0

    @property
    def is_map_content(self) -> bool:
        return self.parent_story_id is not None and self.selection_id.startswith(
            f"{self.parent_story_id}:map:"
        )

    @property
    def is_stage(self) -> bool:
        return (
            self.parent_story_id is not None
            and self.selection_id != self.parent_story_id
            and not self.is_map_content
        )


@dataclass(frozen=True)
class _StoryGroup:
    selection_id: str
    title: str
    kind: str
    order: int
    records: tuple[StoryIndexRecord, ...]
    parent_story_id: str | None = None
    parent_story_title: str | None = None


def story_selections(
    document: StoryIndexDocument,
    authoritative_source_lines: Mapping[str, str] | None = None,
    *,
    legacy_map_sections: bool = False,
) -> tuple[StorySelection, ...]:
    metadata = getattr(document, "metadata", {})
    raw_completion_contract = metadata.get("source_audio_completion")
    completion_contract = (
        raw_completion_contract if isinstance(raw_completion_contract, str) else None
    )
    groups: list[_StoryGroup] = []
    if document.collections:
        origin = metadata.get("selection_origin")
        origin_selection_ids = (
            frozenset(origin["selected_story_ids"])
            if isinstance(origin, dict)
            else frozenset()
        )
        groups.extend(
            _collection_groups(document, origin_selection_ids, legacy_map_sections)
        )

    if not document.collections or metadata.get("group_uncollected_by_chapter"):
        records_by_chapter: dict[str, list[StoryIndexRecord]] = {}
        for record in document.records:
            if document.collections and record.collection_id is not None:
                continue
            records_by_chapter.setdefault(record.chapter, []).append(record)
        groups.extend(
            _StoryGroup(
                f"chapter:{chapter}",
                f"Chapter {chapter}",
                "chapter",
                order,
                tuple(records),
            )
            for order, (chapter, records) in enumerate(
                sorted(records_by_chapter.items())
            )
        )

    releases = metadata.get("story_releases")
    return tuple(
        _selection_from_records(
            group,
            release=releases.get(group.parent_story_id or group.selection_id)
            if isinstance(releases, dict)
            else None,
            completion_contract=completion_contract,
            authoritative_source_lines=authoritative_source_lines,
        )
        for group in groups
    )


def _collection_groups(
    document: StoryIndexDocument,
    origin_selection_ids: frozenset[str],
    legacy_map_sections: bool,
) -> Iterator[_StoryGroup]:
    records_by_collection: dict[str | None, list[StoryIndexRecord]] = {}
    map_records: dict[str | None, list[StoryIndexRecord]] = {}
    for record in document.records:
        map_kind = getattr(record, "document", {}).get("map_content_kind")
        if isinstance(map_kind, str) and map_kind in _MAP_CONTENT_TITLES:
            map_records.setdefault(record.collection_id, []).append(record)
        else:
            records_by_collection.setdefault(record.collection_id, []).append(record)

    for collection in document.collections:
        collection_id = collection.collection_id
        records = tuple(records_by_collection.get(collection_id, ()))
        map_rows = tuple(map_records.get(collection_id, ()))
        if collection.kind == "college":
            yield from _college_groups(
                collection_id, collection.title, collection.order, records, map_rows
            )
            continue
        split_map = legacy_map_sections or any(
            f"{collection_id}:map:{map_kind}" in origin_selection_ids
            for map_kind in _MAP_CONTENT_TITLES
        )
        if split_map:
            map_sections = tuple(
                (
                    map_kind,
                    label,
                    tuple(
                        row
                        for row in map_rows
                        if row.document["map_content_kind"] == map_kind
                    ),
                )
                for map_kind, label in _MAP_CONTENT_TITLES.items()
            )
        else:
            map_sections = (("all", "Map notes", map_rows),)
        supplements = [
            _StoryGroup(
                selection_id=f"{collection_id}:map:{map_kind}",
                title=f"{collection.title} - {label}",
                kind=collection.kind,
                order=collection.order,
                records=rows,
                parent_story_id=collection_id,
                parent_story_title=collection.title,
            )
            for map_kind, label, rows in map_sections
            if rows
        ]
        if records:
            force_stages = bool(origin_selection_ids) and any(
                f"{collection_id}:stage:{record.chapter}" in origin_selection_ids
                for record in records
            )
            yield from _collection_stage_groups(
                collection_id,
                collection.title,
                collection.kind,
                collection.order,
                records,
                force_stages=force_stages,
                grouped=bool(supplements),
            )
        yield from supplements


def _college_groups(
    collection_id: str,
    title: str,
    order: int,
    scenes: tuple[StoryIndexRecord, ...],
    map_rows: tuple[StoryIndexRecord, ...],
) -> Iterator[_StoryGroup]:
    """The reading club interleaves documents, conversations and story scenes."""
    nodes: dict[tuple[int, str], list[StoryIndexRecord]] = {}
    for scene in scenes:
        position = scene.document["event_episode_order"]
        nodes.setdefault((position, f"stage:{scene.chapter}"), []).append(scene)
    for row in map_rows:
        position = row.document["story_node_order"]
        marker = row.document["map_marker_id"]
        nodes.setdefault((position, f"map:node:{marker}"), []).append(row)
    for (position, suffix), rows in sorted(nodes.items()):
        fields = rows[0].document
        name = fields.get("map_marker_title") or fields.get("episode_title")
        yield _StoryGroup(
            selection_id=f"{collection_id}:{suffix}",
            title=f"{title} - {name or f'Story {position}'}",
            kind="college",
            order=order,
            records=tuple(rows),
            parent_story_id=collection_id,
            parent_story_title=title,
        )


def _collection_stage_groups(
    collection_id: str,
    title: str,
    kind: str,
    order: int,
    records: tuple[StoryIndexRecord, ...],
    *,
    force_stages: bool = False,
    grouped: bool = False,
) -> tuple[_StoryGroup, ...]:
    """Split a collection only when its source story-step IDs prove stages."""
    if kind == "event" or "episode_order" in getattr(records[0], "document", {}):
        episodes = _linked_episode_groups(collection_id, title, kind, order, records)
        if (
            kind == "branch_game"
            and len(episodes) == 1
            and not force_stages
            and not grouped
        ):
            # A single story needs only its own checkbox. A snapshot of one
            # selected scene must still retain that scene's original ID.
            return (
                _StoryGroup(collection_id, title, kind, order, episodes[0].records),
            )
        if episodes:
            return episodes
        grouped = grouped or kind == "event"

    whole_story = _StoryGroup(
        selection_id=collection_id,
        title=f"{title} - Episode 1" if kind == "event" else title,
        kind=kind,
        order=order,
        records=records,
        parent_story_id=collection_id if grouped else None,
        parent_story_title=title if grouped else None,
    )
    chapters = {
        chapter
        for record in records
        if isinstance(chapter := getattr(record, "chapter", None), str)
    }
    by_chapter: dict[str, list[StoryIndexRecord]] = {}
    stage_order: list[str] = []
    for record in records:
        chapter = getattr(record, "chapter", None)
        if not isinstance(chapter, str) or not chapter.strip():
            return (whole_story,)
        episode_start = getattr(record, "document", {}).get("episode_start_chapter")
        if (
            isinstance(episode_start, str)
            and episode_start != chapter
            and episode_start in chapters
        ):
            by_chapter.setdefault(episode_start, []).append(record)
            continue
        by_chapter.setdefault(chapter, []).append(record)
        if not stage_order or stage_order[-1] != chapter:
            stage_order.append(chapter)

    if len(by_chapter) < 2 and not force_stages:
        return (whole_story,)
    if len(stage_order) != len(by_chapter):
        return (whole_story,)

    stage_label = (
        "Episode" if kind in {"main_story", "main-story", "event"} else "Stage"
    )
    return tuple(
        _StoryGroup(
            selection_id=f"{collection_id}:stage:{chapter}",
            title=f"{title} - {stage_label} {position}",
            kind=kind,
            order=order,
            records=tuple(
                sorted(
                    by_chapter[chapter], key=lambda record: record.chapter != chapter
                )
            ),
            parent_story_id=collection_id,
            parent_story_title=title,
        )
        for position, chapter in enumerate(stage_order, start=1)
    )


def _linked_episode_groups(
    collection_id: str,
    title: str,
    kind: str,
    order: int,
    records: tuple[StoryIndexRecord, ...],
) -> tuple[_StoryGroup, ...]:
    label = {"event": "Episode", "main_story": "Episode", "branch_game": "Scene"}.get(
        kind, "Stage"
    )
    by_episode: dict[tuple[int, str], list[StoryIndexRecord]] = {}
    for record in records:
        fields = getattr(record, "document", {})
        position = fields.get("episode_order", fields.get("event_episode_order"))
        if type(position) is not int or position < 0:
            return ()
        episode_start = fields.get("episode_start_chapter")
        chapter = episode_start if isinstance(episode_start, str) else record.chapter
        by_episode.setdefault((position, chapter), []).append(record)

    return tuple(
        _StoryGroup(
            selection_id=f"{collection_id}:stage:{chapter}",
            title=f"{title} - " + (f"{label} {position}" if position else "Prologue"),
            kind=kind,
            order=order,
            records=tuple(
                sorted(
                    rows,
                    key=lambda row: row.document.get(
                        "episode_part", row.chapter != chapter
                    ),
                )
            ),
            parent_story_id=collection_id,
            parent_story_title=title,
        )
        for (position, chapter), rows in sorted(by_episode.items())
    )


def _selection_from_records(
    group: _StoryGroup,
    *,
    release: object,
    completion_contract: str | None,
    authoritative_source_lines: Mapping[str, str] | None,
) -> StorySelection:
    records = group.records
    label = release.get("label") if isinstance(release, dict) else None
    position = release.get("order") if isinstance(release, dict) else None
    if (
        not isinstance(label, str)
        or not label.strip()
        or type(position) is not int
        or position < 1
    ):
        label, position = None, 0
    speakable = tuple(record for record in records if record.speakable)
    coverage = authoritative_source_lines or {}
    original = tuple(
        record
        for record in speakable
        if has_authoritative_source_audio(record, completion_contract, coverage)
    )
    original_ids = {record.line_id for record in original}
    generation = tuple(
        record for record in speakable if record.line_id not in original_ids
    )
    speakers = {
        speaker
        for record in generation
        if (speaker := (record.voice_character or record.speaker).strip())
    }
    playback_speakers = {
        speaker
        for record in speakable
        if (speaker := (record.voice_character or record.speaker).strip())
    }
    return StorySelection(
        selection_id=group.selection_id,
        title=group.title,
        kind=group.kind,
        order=group.order,
        release_label=label,
        release_order=position,
        line_ids=tuple(record.line_id for record in records),
        line_count=len(records),
        speakable_lines=len(speakable),
        original_audio_lines=len(original),
        generation_lines=len(generation),
        speaker_count=len(speakers),
        speakers=tuple(sorted(speakers)),
        playback_speakers=tuple(sorted(playback_speakers)),
        generation_text_characters=sum(
            len(getattr(record, "text", "")) for record in generation
        ),
        episode_titles=tuple(
            dict.fromkeys(
                episode_title.strip()
                for record in records
                for field in ("episode_title", "map_marker_title")
                if isinstance(
                    episode_title := getattr(record, "document", {}).get(field), str
                )
                and episode_title.strip()
            )
        ),
        character_names=tuple(
            dict.fromkeys(
                record.speaker.strip() for record in speakable if record.speaker.strip()
            )
        ),
        parent_story_id=group.parent_story_id,
        parent_story_title=group.parent_story_title,
    )
