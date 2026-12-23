"""Game table links between player-visible stories and their ordered scripts."""

import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from html import unescape
from math import ceil
from typing import Any

from vntts_artifacts.hashing import text_sha256

type Tables = Mapping[str, list[list[Any]]]
type Row = dict[str, Any]


def _layout_lines(text: str) -> str:
    return re.sub(r"<br\s*/?>|\{p\}|\{img\}", "\n", text, flags=re.I)


def _clean(text: str) -> str:
    text = re.sub(r"█+\.?", "...", _layout_lines(text).replace("\u200b", ""))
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


_NARRATION_TARGET = 280
_MIN_CLAUSE_LENGTH = _NARRATION_TARGET // 3
_SENTENCE_BOUNDARY = re.compile(
    r"""(?P<mark>[.!?…]+)["'”’]*(?P<space>\s+)(?=["'“‘(\[]*(?P<next>[^\W_]))"""
)
_NONTERMINAL_PERIOD = re.compile(
    r"\b(?:(?i:Capt|Col|Dr|Fr|Gen|Hon|Jr|Lt|Mr|Mrs|Ms|Prof|Rev|Sgt|Sr|St|e\.g|i\.e)\."
    r"|(?:[A-Z]\.)+)\Z"
)
_NUMBER_PREFIX = re.compile(r"\bNo\.\Z", re.I)
_CLAUSE_BOUNDARY = re.compile(r"""(?P<mark>[,;:—–])["'”’)\]}]*\s+|\n""")


def _narration_sentences(paragraph: str) -> Iterator[str]:
    start = 0
    for boundary in _SENTENCE_BOUNDARY.finditer(paragraph):
        following = boundary["next"]
        if following.islower():
            continue
        if boundary["mark"] == ".":
            period = boundary.end("mark")
            if _NONTERMINAL_PERIOD.search(paragraph, 0, period) or (
                following.isdecimal() and _NUMBER_PREFIX.search(paragraph, 0, period)
            ):
                continue
        yield paragraph[start : boundary.start("space")]
        start = boundary.end()
    if start < len(paragraph):
        yield paragraph[start:]


def _long_sentence_parts(sentence: str) -> Iterator[str]:
    # Each newline occupies the same space as the one space used in the output.
    pauses = [
        (
            boundary.end(),
            boundary["mark"] in {";", ":"}
            or (boundary["mark"] is not None and "\n" in boundary[0]),
        )
        for boundary in _CLAUSE_BOUNDARY.finditer(sentence)
    ]
    start = 0
    while len(sentence) - start > _NARRATION_TARGET:
        remaining = len(sentence) - start
        part_count = ceil(remaining / _NARRATION_TARGET)
        target_end = start + remaining / part_count
        # Favor balanced parts, especially a pause marked by both punctuation
        # and a line break. A near-end pause would strand a short fragment.
        end, _ = min(
            (
                (position, strong_pause)
                for position, strong_pause in pauses
                if start + _MIN_CLAUSE_LENGTH
                <= position
                <= len(sentence) - _MIN_CLAUSE_LENGTH
            ),
            key=lambda pause: (
                pause[0] - start > _NARRATION_TARGET + 1,
                abs(pause[0] - target_end)
                + (0 if pause[1] else _MIN_CLAUSE_LENGTH / 3),
            ),
            default=(start, False),
        )
        if end == start:
            break
        yield sentence[start:end].rstrip().replace("\n", " ")
        start = end
    yield sentence[start:].replace("\n", " ")


def _paragraphs(
    text: str,
    *,
    too_long: Callable[[str], bool] = lambda part: len(part) > _NARRATION_TARGET,
) -> Iterator[str]:
    # Keep layout wraps inside prose and reserve clause breaks for longer sentences.
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = "\n".join(
            " ".join(line.split()) for line in paragraph.splitlines()
        ).strip()
        buffer = ""
        for sentence in _narration_sentences(paragraph):
            parts = (
                _long_sentence_parts(sentence)
                if too_long(sentence)
                else (sentence.replace("\n", " "),)
            )
            for part in parts:
                combined = f"{buffer} {part}".strip()
                if buffer and too_long(combined):
                    yield buffer
                    buffer = part
                else:
                    buffer = combined
        if buffer:
            yield buffer


def narration_lines(
    episode: _Episode, chapter: str, source: str, key: int, body: str
) -> Iterator[Row]:
    """Index narrated passages stored in game tables alongside Unity scenes."""
    from r1999extractor.story_index import classify_speakable_english

    parts = [
        text
        for text in _paragraphs(_clean(body))
        if classify_speakable_english(text, chapter)[0]
    ]
    for index, text in enumerate(parts):
        row: Row = {
            "record_type": "line",
            "source": source,
            "source_kind": "structured_dialogue",
            "chapter": chapter,
            "line_id": f"reverse1999:{source}:{key}:{index + 1}",
            "sequence": index + 1,
            "story_order": index + 1,
            "speaker": "Narrator",
            "voice_character": "Narrator",
            "kind": "narration",
            "text": text,
            "text_sha256": text_sha256(text),
            "previous_text": parts[index - 1] if index else None,
            "next_text": parts[index + 1] if index + 1 < len(parts) else None,
            "speakable": True,
            "audio_status": "no_audio",
            "source_audio_status": "absent",
            "audio_reason": "no_voice",
        }
        episode.annotate(row)
        yield row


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
