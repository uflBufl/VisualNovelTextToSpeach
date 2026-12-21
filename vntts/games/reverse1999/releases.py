"""First releases of the English client's main chapters and event campaigns."""

import re
from collections import defaultdict
from collections.abc import Mapping
from datetime import date

from vntts.games.reverse1999.story_episodes import (
    Row,
    Tables,
    _Episode,
    _main_parent,
    _Parent,
)

_MAP_VERSION = re.compile(r"v(\d+)a(\d+)_")
_SCRIPT_VERSION = re.compile(r"【(\d+\.\d+|S\d+)(?:下篇)?】")


def _first_tasks(tables: Tables) -> dict[int, date]:
    # Episode-specific battle pass tasks are scheduled in the local client.
    # Reruns can add later dates for the same campaign.
    chapters = {str(r[0]): r[1] for r in tables.get("json_episode", ())}
    starts: dict[int, date] = {}
    for task in tables.get("json_bp_task", ()):
        if len(task) <= 17 or task[7] != "EpisodeFinish" or not task[17]:
            continue
        chapter = chapters.get(str(task[8]))
        if chapter is None:
            continue
        try:
            year, month, day = map(int, str(task[17]).partition(" ")[0].split("-"))
            start = date(year, month, day)
        except ValueError:
            continue
        starts[chapter] = min(starts.get(chapter, start), start)
    return starts


def story_releases(
    tables: Tables,
    language: Mapping[str, str],
    parents: Mapping[str, _Parent],
    episodes: Mapping[str, _Episode],
    labels: Mapping[str, str],
) -> dict[str, Row]:
    versions: dict[str, set[str]] = defaultdict(set)
    chapter_ids: dict[str, int] = {}
    for key, episode in episodes.items():
        if episode.parent.kind == "event" and episode.order:
            parent = episode.parent
            chapter_ids[parent.id] = parent.order
            if match := _SCRIPT_VERSION.match(labels.get(key, "")):
                versions[parent.id].add(match[1])

    # The launch chapters predate versioned map paths. The prologue has
    # only a replay entry and no map at all.
    for number in range(5):
        versions[f"reverse1999:main-story:{number}"].add("1.0")
    chapters = {r[0]: r for r in tables.get("json_chapter", ()) if len(r) > 9}
    for chapter in chapters.values():
        if chapter[9] != 1:
            continue
        previous = chapters.get(chapter[14]) if len(chapter) > 14 else None
        special = previous is not None and previous[4] == chapter[4]
        main = _main_parent(chapter, language, special=special)
        chapter_ids[main.id] = chapter[0]

    maps: dict[int, set[str]] = defaultdict(set)
    for row in tables.get("json_chapter_map", ()):
        if len(row) > 3 and (match := _MAP_VERSION.match(str(row[3]))):
            maps[row[1]].add(f"{match[1]}.{match[2]}")
    for key, chapter_id in chapter_ids.items():
        if not versions.get(key):
            versions[key].update(maps[chapter_id])

    starts = _first_tasks(tables)
    regular: dict[str, tuple[int, int]] = {}
    specials: dict[str, date] = {}
    for key in parents:
        choices = versions.get(key)
        if not choices or len(choices) != 1:
            continue
        label = next(iter(choices))
        if label.startswith("S"):
            if (start := starts.get(chapter_ids[key])) is not None:
                specials[key] = start
        else:
            major, minor = label.split(".")
            regular[key] = (int(major), int(minor))

    # Collabs have their own version IDs. Insert them after the last
    # preceding local patch, not at their position in the asset bundle.
    dated = [
        (starts[chapter_ids[key]], version)
        for key, version in regular.items()
        if key in chapter_ids and chapter_ids[key] in starts
    ]
    order = {
        key: (version, date.min, parents[key].order) for key, version in regular.items()
    }
    for key, start in specials.items():
        preceding = [version for day, version in dated if day <= start]
        if preceding:
            order[key] = (max(preceding), start, parents[key].order)
    return {
        key: {"label": next(iter(versions[key])), "order": index}
        for index, key in enumerate(sorted(order, key=order.__getitem__), 1)
    }
