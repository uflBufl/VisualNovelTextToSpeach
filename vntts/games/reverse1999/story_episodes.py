"""Game table links between player-visible stories and their ordered scripts."""

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from html import unescape
from typing import Any

type Tables = Mapping[str, list[list[Any]]]
type Row = dict[str, Any]


def _clean(text: str) -> str:
    text = re.sub(r"█+\.?", "...", text.replace("\u200b", ""))
    text = re.sub(r"<br\s*/?>|\{p\}|\{img\}", "\n", text, flags=re.I)
    text = re.sub(r"<space=[^>]+>", " ", text, flags=re.I)
    return unescape(
        re.sub(
            r"</?(?:b|i|u|s|nobr|size|color|voffset|align|line-height|#[a-f0-9]+)(?:=[^>]+)?>",
            "",
            text,
            flags=re.I,
        )
    ).strip()


@dataclass(frozen=True)
class _Parent:
    id: str
    title: str
    kind: str
    order: int

    def collection(self) -> Row:
        return {
            "collection_id": self.id,
            "title": self.title,
            "kind": self.kind,
            "order": self.order,
        }

    def fields(self) -> Row:
        return {
            "collection_id": self.id,
            "collection_title": self.title,
            "collection_kind": self.kind,
            "collection_order": self.order,
        }


def _chapter_parent(chapter: list[Any], language: Mapping[str, str]) -> _Parent | None:
    name = _clean(language.get(chapter[1], ""))
    if not name:
        return None
    kind = "main_story" if chapter[9] == 1 else "event"
    return _Parent(f"reverse1999:{kind}:chapter:{chapter[0]}", name, kind, chapter[0])


@dataclass(frozen=True)
class _Episode:
    parent: _Parent
    title: str
    order: int
    start: str
    part: int = 0

    def annotate(self, line: Row) -> None:
        line.update(
            self.parent.fields(),
            story_group=self.parent.id,
            story_title=self.parent.title,
            episode_title=self.title,
            episode_start_chapter=self.start,
            episode_part=self.part,
        )
        if self.parent.kind in {"event", "college"}:
            line["event_episode_order"] = self.order
        else:
            line["episode_order"] = self.order


def _main_parent(
    chapter: list[Any], language: Mapping[str, str], *, special: bool = False
) -> _Parent:
    name = _clean(language.get(chapter[1]) or chapter[5] or "")
    label = str(chapter[4])
    # Player-facing chapter labels distinguish e.g. 5TH from 5SP. Neither
    # script numbers nor the archive's sequence number have this property.
    if match := re.fullmatch(r"(\d+)(ST|ND|RD|TH|SP)", label):
        number, suffix = match.groups()
        special = special or suffix == "SP"
        key = f"{number}SP" if special else number
        heading = key if special else f"Chapter {number}"
        return _Parent(
            f"reverse1999:main-story:{key}",
            f"{heading}: {name}" if name else heading,
            "main_story",
            int(number) * 2 + special,
        )
    return _Parent(
        f"reverse1999:main-story:chapter:{chapter[0]}",
        name or label,
        "main_story",
        chapter[0],
    )


def main_episodes(
    tables: Tables, language: Mapping[str, str], available: set[str]
) -> dict[str, _Episode]:
    """Join named levels to their replay scripts, including legacy battle links."""
    chapters = {
        row[0]: _main_parent(row, language)
        for row in tables.get("json_chapter", ())
        if len(row) > 9 and row[9] == 1
    }
    episodes = {r[0]: r for r in tables.get("json_episode", ()) if len(r) > 9}
    archive = {
        row[0]: _clean(language.get(row[3]) or row[4] or "")
        for row in tables.get("json_handbook_story_chapter", ())
        if len(row) > 4 and row[1] in (0, 1)
    }
    links: dict[str, _Episode] = {}
    positions: Counter[str] = Counter()

    def add(parent: _Parent, title: str, scripts: list[str]) -> None:
        positions[parent.id] += 1
        parts = [s for s in dict.fromkeys(scripts) if s in available]
        for part, script in enumerate(parts):
            links[script] = _Episode(
                parent, title, positions[parent.id], parts[0], part
            )

    # The replay archive lists extra interludes, sometimes between the
    # opening and continuation. The prologue has no corresponding level.
    replay: dict[int, list[str]] = {}
    for group in tables.get("json_handbook_story_group", ()):
        if len(group) <= 9 or group[2] not in archive:
            continue
        scripts = str(group[9]).split("#")
        if group[3]:
            replay[group[3]] = scripts
        else:
            title = _clean(language.get(group[4]) or group[5] or "")
            prologue = _Parent(
                "reverse1999:main-story:0",
                f"Prologue: {archive[group[2]]}",
                "main_story",
                0,
            )
            add(prologue, title, scripts)

    for row in episodes.values():
        if (parent := chapters.get(row[1])) is None:
            continue
        source = episodes.get(row[45], row) if len(row) > 45 else row
        scripts = replay.get(row[0]) or replay.get(source[0]) or []
        # A newly released level may not have a replay entry yet.
        assets = [str(x) for x in (source[7], source[9]) if x]
        title = _clean(language.get(row[3]) or row[4] or "")
        add(parent, title, scripts + assets)
    return links
