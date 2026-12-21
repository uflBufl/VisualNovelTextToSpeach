"""Resolve the game links for Anecdotes and character event episodes."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from vntts.games.reverse1999.story_episodes import (
    Tables,
    _clean,
    _Episode,
    _Parent,
)
from vntts.games.reverse1999.story_parts import StoryParts

# Character events had individual episode formats before activity 220.
# Each entry gives the localized stage name and the ordered AVG fields.
_CHARACTER_EPISODE_COLUMNS = {
    109: (5, (11,)),
    120: (5, (12, 13)),
    122: (5, (12, 13)),
    130: (5, (7, 8)),
    131: (5, (7, 8)),
    142: (5, (15, 16)),
    163: (3, (4, 5)),
    164: (2, (6,)),
    167: (3, (11, 12)),
    168: (5, (7,)),
    179: (5, (8, 9)),
    180: (3, (4, 5)),
    184: (4, (5,)),
    185: (3, (4,)),
    188: (3, (4,)),
    190: (4, (5, 7)),
    192: (5, (6, 7)),
    194: (3, (4, 6)),
    203: (4, (5, 7)),
    210: (4, (5, 7)),
    211: (4, (5, 7)),
    # Field 7 is the minigame ID. Its closing scene is in field 8.
    220: (4, (5, 8)),
}
SIDE_TABLES = {
    "json_activity",
    "json_chapter",
    "json_episode",
    "json_hero_story",
    "json_activity108_story",
    "json_activity115_tooth",
    "json_activity120_story",
    "json_activity122_story",
    "json_activity144_story",
    *(f"json_activity{kind}_episode" for kind in _CHARACTER_EPISODE_COLUMNS),
}


def _title(language: Mapping[str, str], key: str, fallback: str = "") -> str:
    return " ".join(_clean(language.get(key) or fallback).split())


def _character_parent(kind: int, activity_id: int, title: str) -> _Parent:
    return _Parent(
        f"reverse1999:character-story:activity{kind}:{activity_id}",
        title or f"Character story {activity_id}",
        "character_story",
        activity_id,
    )


def _activity_title(language: Mapping[str, str], activity: list[Any] | None) -> str:
    return (
        (_title(language, activity[1]) or _title(language, activity[2]))
        if activity
        else ""
    )


def level_scripts(tables: Tables) -> Iterator[list[int]]:
    for row in tables.get("json_episode", ()):
        yield row[7:10:2]
    for kind, (_, columns) in _CHARACTER_EPISODE_COLUMNS.items():
        for row in tables.get(f"json_activity{kind}_episode", ()):
            yield [row[index] for index in columns if index < len(row)]


def _game_stages(tables: Tables, parts: StoryParts) -> dict[int, list[str]]:
    # In activity 168 the playable levels have only a board ID. Resolve their
    # STAGE numbers when the surrounding linked scenes agree on the series.
    by_activity: dict[int, dict[int, list[Any]]] = defaultdict(dict)
    for row in tables.get("json_activity168_episode", []):
        if len(row) > 8 and (match := re.fullmatch(r"STAGE (\d+)", str(row[4]))):
            by_activity[row[0]][int(match[1])] = row
    games = {}
    for stages in by_activity.values():
        anchors = {
            number: parts.stage.get(str(row[7]))
            for number, row in stages.items()
            if row[7]
        }
        if len(anchors) < 2:
            continue
        first = anchors[min(anchors)]
        if not first or any(stage != (first[0], n) for n, stage in anchors.items()):
            continue
        for number, row in stages.items():
            if (
                min(anchors) < number < max(anchors)
                and row[6]
                and not row[7]
                and not row[8]
            ):
                games[row[1]] = parts.parts.get((first[0], number), [])
    return games


def side_episodes(
    tables: Tables,
    language: Mapping[str, str],
    available: set[str],
    parts: StoryParts | None = None,
) -> dict[str, _Episode]:
    """Keep each available script under a single player-visible episode."""
    episodes = tables.get("json_episode", [])
    episodes_by_id = {row[0]: row for row in episodes}
    activities = {row[0]: row for row in tables.get("json_activity", [])}
    links: dict[str, _Episode] = {}
    prologues: dict[str, _Episode] = {}
    positions: Counter[str] = Counter()
    parts = parts or StoryParts({})
    games = _game_stages(tables, parts)

    def add(parent: _Parent, title: str, assets: Sequence[int | str]) -> None:
        scripts = [
            script
            for script in parts.expand(assets)
            if script in available and script not in links
        ]
        if scripts:
            positions[parent.id] += 1
            for part, script in enumerate(scripts):
                links[script] = _Episode(
                    parent, title, positions[parent.id], scripts[0], part
                )

    def remember_prologue(parent: _Parent, activity: list[Any] | None) -> None:
        if (
            activity
            and len(activity) > 19
            and (script := str(activity[19])) in available
        ):
            prologues.setdefault(script, _Episode(parent, "", 0, script))

    anecdotes = {
        row[1]: _Parent(
            f"reverse1999:anecdote:{row[1]}",
            _title(language, row[8], row[9] or "") or f"Anecdote {row[1]}",
            "anecdote",
            position,
        )
        for position, row in enumerate(tables.get("json_hero_story", []), 1)
        if len(row) > 9 and row[1]
    }
    for row in episodes:
        if len(row) > 7 and (parent := anecdotes.get(row[1])):
            add(parent, _title(language, row[3], row[4] or ""), row[7:10:2])

    # Activity 151 uses the shared chapter and episode tables. The others
    # have their own episode tables, even when shared chapters exist.
    legacy: dict[int, _Parent] = {}
    for row in tables.get("json_chapter", []):
        if (
            len(row) <= 26
            or not (activity := activities.get(row[26]))
            or activity[6] != 151
        ):
            continue
        title = _activity_title(language, activity) or _title(
            language, row[1], row[5] or ""
        )
        if title:
            legacy[row[0]] = _character_parent(151, row[26], title)
    for row in episodes:
        if len(row) > 9 and (parent := legacy.get(row[1])):
            remember_prologue(parent, activities[parent.order])
            add(parent, _title(language, row[3], row[4] or ""), row[7:10:2])

    for kind, (title_index, script_indices) in _CHARACTER_EPISODE_COLUMNS.items():
        story_scripts: dict[int, list[int]] = defaultdict(list)
        if kind in (120, 122):
            for row in tables.get(f"json_activity{kind}_story", []):
                story_scripts[row[0]].append(row[1])

        for row in tables.get(f"json_activity{kind}_episode", []):
            scripts = [row[index] for index in script_indices if index < len(row)]
            if kind == 168 and len(row) > 8:
                if episode := episodes_by_id.get(row[8]):
                    scripts.extend(episode[7:10:2])
                else:
                    scripts.extend(games.get(row[1], []))
            if len(row) <= title_index or not any(scripts):
                continue
            activity_id = row[0]
            activity = activities.get(activity_id)
            parent = _character_parent(
                kind, activity_id, _activity_title(language, activity)
            )
            remember_prologue(parent, activity)
            if kind in (120, 122):
                # The dedicated replay table lists optional encounters between
                # the episode's opening and closing scenes in playback order.
                replay = story_scripts[activity_id]
                if scripts[0] in replay and scripts[-1] in replay:
                    first, last = replay.index(scripts[0]), replay.index(scripts[-1])
                    if first <= last:
                        scripts = replay[first : last + 1]
            add(parent, _title(language, row[title_index]), scripts)

    # This format has a single global replay list without activity IDs.
    # Multiple entries in one replay chapter keep their listed play order.
    early_events = [
        row for row in activities.values() if len(row) > 6 and row[6] == 108
    ]
    if len(early_events) == 1:
        activity = early_events[0]
        parent = _character_parent(
            108, activity[0], _activity_title(language, activity)
        )
        replay_chapters: dict[int, list[int]] = defaultdict(list)
        for row in tables.get("json_activity108_story", []):
            replay_chapters[row[3]].append(row[2])
        for scripts in replay_chapters.values():
            add(parent, "", scripts)

    # These events have replay lists that name each story explicitly.
    for kind, table, title_index, script_index in (
        (115, "json_activity115_tooth", 2, 4),
        (144, "json_activity144_story", 2, 1),
    ):
        for row in tables.get(table, []):
            activity_id = row[0]
            activity = activities.get(activity_id)
            parent = _character_parent(
                kind, activity_id, _activity_title(language, activity)
            )
            add(parent, _title(language, row[title_index]), (row[script_index],))
    return prologues | links
