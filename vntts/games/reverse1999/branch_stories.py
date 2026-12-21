"""Resolve the individual scenes in the activity 114 school schedule."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from typing import Any

from vntts.games.reverse1999.story_episodes import Tables, _clean, _Episode, _Parent

BRANCH_TABLES = {
    "json_activity",
    "json_activity114_event",
    "json_activity114_round",
    "json_activity114_travel",
    "json_activity114_meeting",
    "json_guide_step",
}


def _ids(field: str | int) -> list[str]:
    return [key for key in str(field).split("#") if key and key != "0"]


def _event_scripts(event: list[Any]) -> list[str]:
    # The opening and all possible results belong to a single encounter.
    return _ids(event[2]) + _ids(event[13]) + _ids(event[15])


def _schedule_scenes(
    rounds: list[list[Any]],
    events: Mapping[str, list[Any]],
    guides: Mapping[str, list[str]],
    language: Mapping[str, str],
) -> Iterator[tuple[str, list[str]]]:
    for row in sorted(rounds, key=lambda row: (row[1], row[2])):
        day, name = row[1], row[4]
        title = _clean(language.get(name, name))
        if day:
            title = f"Day {day} - {title}"
        scheduled = _ids(row[7])
        for position, event_id in enumerate(scheduled, 1):
            if event := events.get(event_id):
                event_title = (
                    f"{title} - Scene {position}" if len(scheduled) > 1 else title
                )
                yield event_title, _event_scripts(event)
        if row[9]:
            yield title, [str(row[9])]
        if str(row[8]).startswith("1#"):
            guide_id = row[8].removeprefix("1#")
            scripts = guides.get(guide_id, [])
            for number, script in enumerate(scripts, 1):
                suffix = f" {number}" if len(scripts) > 1 else ""
                yield f"{title} - Tutorial{suffix}", [script]
        elif row[8]:
            yield f"{title} - Interlude", [str(row[8])]


def _optional_scenes(
    tables: Tables,
    activity_id: int,
    events: Mapping[str, list[Any]],
    language: Mapping[str, str],
) -> Iterator[tuple[str, list[str]]]:
    for event in events.values():
        if event[3] == 1:
            # The different classes share the same pool of success/failure scenes.
            yield "Classes", _event_scripts(event)
        elif event[3] == 4:
            yield f"Evening Rest - Scene {event[4]}", _event_scripts(event)
    for table, heading, indices in (
        ("json_activity114_travel", "Visit", (4, 5)),
        ("json_activity114_meeting", "Meeting", (6,)),
    ):
        for row in tables.get(table, ()):
            if row[0] != activity_id:
                continue
            name = _clean(language.get(row[2]) or row[3])
            event_ids = [key for index in indices for key in _ids(row[index])]
            for position, event_id in enumerate(event_ids, 1):
                if encounter := events.get(event_id):
                    title = f"{name} - {heading} {position}"
                    if action := encounter[5]:
                        title = f"{title} - {_clean(language.get(action, action))}"
                    yield title, _event_scripts(encounter)


def branch_episodes(
    tables: Tables,
    language: Mapping[str, str],
    available: set[str],
    labels: Mapping[str, str] | None = None,
) -> dict[str, _Episode]:
    """Keep each scheduled or optional encounter together with its outcomes."""
    rounds: dict[int, list[list[Any]]] = defaultdict(list)
    for row in tables.get("json_activity114_round", ()):
        rounds[row[0]].append(row)
    events: dict[int, dict[str, list[Any]]] = defaultdict(dict)
    for row in tables.get("json_activity114_event", ()):
        events[row[0]][str(row[1])] = row
    guides: dict[str, list[str]] = defaultdict(list)
    for row in sorted(tables.get("json_guide_step", ()), key=lambda row: row[:2]):
        if row[20].startswith("101#"):
            guides[str(row[0])].append(row[20].removeprefix("101#"))

    links: dict[str, _Episode] = {}
    for activity in tables.get("json_activity", ()):
        if activity[6] != 114:
            continue
        activity_id, name = activity[0], activity[2]
        if not (title := _clean(language.get(name) or activity[3])):
            continue
        parent = _Parent(
            f"reverse1999:branch-game:activity114:{activity_id}",
            title,
            "branch_game",
            activity_id,
        )
        order = 0
        scenes = (
            _schedule_scenes(
                rounds[activity_id], events[activity_id], guides, language
            ),
            _optional_scenes(tables, activity_id, events[activity_id], language),
        )
        for group in scenes:
            for title, scripts in group:
                parts = [
                    key
                    for key in dict.fromkeys(scripts)
                    if key in available and key not in links
                ]
                if not parts:
                    continue
                order += 1
                for part, script in enumerate(parts):
                    links[script] = _Episode(parent, title, order, parts[0], part)
    if links and labels:
        _additional_scenes(links, available, labels)
    return links


def _additional_scenes(
    links: dict[str, _Episode], available: set[str], labels: Mapping[str, str]
) -> None:
    # Some gameplay triggers live outside the schedule. The authoring series
    # identifies their owner, but its numbers are not calendar days or routes.
    series: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key, label in labels.items():
        if key in available and (
            match := re.fullmatch(r"(.+【主框】)(\d+(?:\.\d+)?)", label)
        ):
            series[match[1]].append((match[2], key))
    positions = Counter(ep.parent for ep in links.values() if ep.part == 0)
    for scenes in series.values():
        anchors = [links[key].parent for _, key in scenes if key in links]
        if len(anchors) < 2 or len(set(anchors)) != 1:
            continue
        owner = anchors[0]
        numbers = Counter(number for number, _ in scenes)
        for number, key in sorted(
            scenes, key=lambda pair: tuple(map(int, pair[0].split(".")))
        ):
            if key not in links and numbers[number] == 1:
                positions[owner] += 1
                links[key] = _Episode(
                    owner, f"Additional scene {number}", positions[owner], key
                )
