"""Join Reverse: 1999 event scenes and map objects to their story collections."""

import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from durable_file import atomic_output_path
from vntts_artifacts.hashing import text_sha256

from vntts.games.reverse1999.branch_stories import BRANCH_TABLES, branch_episodes
from vntts.games.reverse1999.map_chapters import (
    DIALOGUE_PREFIX,
    DIALOGUE_STEPS,
    NOTE_PREFIX,
    PANEL_LABELS,
)
from vntts.games.reverse1999.releases import story_releases
from vntts.games.reverse1999.roguelike_stories import (
    ROGUELIKE_TABLES,
    roguelike_content,
)
from vntts.games.reverse1999.side_stories import (
    SIDE_TABLES,
    level_scripts,
    side_episodes,
)
from vntts.games.reverse1999.special_maps import SPECIAL_MAP_TABLES, special_episodes
from vntts.games.reverse1999.story_episodes import (
    Row,
    Tables,
    _chapter_parent,
    _clean,
    _Episode,
    _layout_lines,
    _paragraphs,
    _Parent,
    main_episodes,
)
from vntts.games.reverse1999.story_parts import StoryParts, story_labels
from vntts.games.reverse1999.urban_legends import URBAN_TABLES, urban_lines
from vntts.path_safety import open_regular_binary
from vntts.speech.synthesis import MAX_SPEECH_SECONDS, speech_audio_seconds

MAP_CONTENT_VERSION = 8
_TABLES = {
    "json_activity",
    "json_bp_task",
    "json_handbook_story_group",
    "json_handbook_story_chapter",
    *SIDE_TABLES,
    *BRANCH_TABLES,
    *ROGUELIKE_TABLES,
    *SPECIAL_MAP_TABLES,
    *URBAN_TABLES,
    "json_chapter",
    "json_chapter_map",
    "json_chapter_map_element",
    "json_chapter_map_fragment",
    "json_episode",
    "json_dialog",
    "json_dialog_group",
    DIALOGUE_STEPS,
    "json_explore_story",
    "json_college_story_theme",
    "json_college_story_node",
    "json_college_story_dialog",
}
_FRAGMENT = "json_chapter_map_fragment"
_EXPLORE = "json_explore_story"
_COLLEGE = "json_college_story_dialog"
# Story campaigns and the alternate campaign format used by Drama in Athens.
_EVENT_ACTIVITIES = (113, 202)


def _load_tables(root: Path) -> tuple[dict[str, str], Tables]:
    from r1999extractor.reverse1999_config import (
        load_encrypted_json,
        parse_data_document,
        parse_language_document,
    )

    tables: dict[str, list[list[Any]]] = {}
    for path in sorted(root.glob("datacfg_*.dat")):
        raw = load_encrypted_json(path)
        if isinstance(raw, dict):
            tables.update(
                parse_data_document({k: raw[k] for k in _TABLES & raw.keys()})
            )
    language = parse_language_document(
        load_encrypted_json(root / "language/json_language_en.json.dat")
    )
    return language, tables


def _event_episodes(
    tables: Tables, language: Mapping[str, str], available: set[str], parts: StoryParts
) -> dict[str, _Episode]:
    # The same activity can own several difficulty maps. Only its story
    # episodes refer to scripts. Preserve table order, not numeric asset order.
    activities = {
        row[0]: row
        for row in tables.get("json_activity", [])
        if len(row) > 6 and row[6] in _EVENT_ACTIVITIES
    }
    chapters = {
        row[0]: row
        for row in tables.get("json_chapter", [])
        if len(row) > 26 and row[9] != 1 and row[26] in activities
    }
    links: dict[str, _Episode] = {}
    positions: Counter[str] = Counter()
    for row in tables.get("json_episode", []):
        if len(row) <= 9 or (chapter := chapters.get(row[1])) is None:
            continue
        scripts = [
            asset
            for asset in parts.expand((row[7], row[9]))
            if asset in available and asset not in links
        ]
        if not scripts or not (parent := _chapter_parent(chapter, language)):
            continue
        positions[parent.id] += 1
        title = _clean(language.get(row[3]) or row[4] or "")
        for part, script in enumerate(scripts):
            links[script] = _Episode(
                parent, title, positions[parent.id], scripts[0], part
            )
        activity = activities[chapter[26]]
        if len(activity) > 19 and (opening := str(activity[19])) in available:
            # Linked events may share an introduction. Give it one owner.
            links.setdefault(opening, _Episode(parent, "", 0, opening))
    return links


_ENTRY = re.compile(r"(?:No\.\s+\d|[0-2]?\d:[0-5]\d\s|[\w .’'-]{1,40}:(?:\s|$))")
_HEADING = re.compile(r"<b>[^<>]+</b>", re.I)
_DATE_LINE = re.compile(r"Month (?:\d+|[xX]) Day (?:\d+|[xX])\b")
_ASIDE = re.compile(r"^\[[^]]+\](?= |$)|(?:^|(?<=[.!?…]) +)\([^()]+\)$")


def _note_paragraphs(raw: str) -> Iterator[str]:
    """Keep document structure while folding ordinary layout wraps."""
    lines: list[str] = []
    for source in _layout_lines(raw).splitlines():
        source = source.strip()
        line = _clean(source)
        if _HEADING.fullmatch(source) or _DATE_LINE.match(line):
            lines.extend(("", line, ""))
        else:
            if _ENTRY.match(line):
                lines.append("")
            if "<i>" in source.lower():
                line = _ASIDE.sub(r"\n\n\g<0>\n\n", line)
            lines.append(line)
    body = "\n".join(lines).strip()
    # A purely numeric date cannot be spoken on its own by the English filter.
    body = re.sub(r"(?m)^(\d{4}(?:[-.]\d{1,2}[-.]\d{1,2})?)\n+", r"\1 ", body)
    # Keep a short salutation attached to the letter, even across a blank line.
    body = re.sub(r"\A([^\n]{1,48}[,:])\n+", r"\1 ", body)
    yield from _paragraphs(
        body, too_long=lambda text: speech_audio_seconds(text) >= MAX_SPEECH_SECONDS
    )


@dataclass(frozen=True)
class _Object:
    parent: _Parent
    marker: int
    title: str
    action: str = ""
    node_order: int | None = None

    def node_fields(self) -> Row:
        return (
            {"story_node_order": self.node_order} if self.node_order is not None else {}
        )

    def note(
        self, source: str, key: int, body: str, *, heading: str = ""
    ) -> Iterator[Row]:
        from r1999extractor.story_index import classify_speakable_english

        chapter = f"{NOTE_PREFIX}{source}:{key}"
        parts = [
            text
            for text in _note_paragraphs(body)
            if classify_speakable_english(text, chapter)[0]
        ]
        if not parts:
            return
        title = " ".join((heading or self.title).split())
        has_heading = bool(
            title
            and title != parts[0]
            and classify_speakable_english(title, chapter)[0]
        )
        if has_heading:
            parts.insert(0, title)
        for position, text in enumerate(parts):
            sequence = position if has_heading else position + 1
            row = self.line(chapter, source, sequence, "Narrator", text, "note")
            # The replay list and the opened document can use different names.
            if position == 0 and self.title:
                row["map_marker_title"] = self.title
            yield row | {
                "story_title": title,
                "episode_title": title,
                "previous_text": parts[position - 1] if position else None,
                "next_text": parts[position + 1] if position + 1 < len(parts) else None,
            }

    def line(
        self,
        chapter: str,
        source: str,
        sequence: int,
        speaker: str,
        text: str,
        kind: str,
    ) -> Row:
        return {
            "record_type": "line",
            "source": source,
            "source_kind": "map_note" if kind == "note" else "structured_dialogue",
            "chapter": chapter,
            "story_group": chapter,
            "story_title": self.title,
            "episode_title": self.title,
            "map_content_kind": kind,
            "map_marker_id": self.marker,
            **self.node_fields(),
            "line_id": f"reverse1999:{chapter}:{sequence}",
            "sequence": sequence,
            "speaker": speaker,
            "voice_character": speaker,
            "kind": "narration" if speaker == "Narrator" else "dialogue",
            "text": text,
            "text_sha256": text_sha256(text),
            "speakable": True,
            "audio_status": "no_audio",
            "source_audio_status": "absent",
            "audio_reason": "map_document" if kind == "note" else "map_dialogue",
            "story_order": sequence,
            **self.parent.fields(),
        }


def _map_objects(
    tables: Tables, language: Mapping[str, str], assets: Mapping[str, _Parent]
) -> Iterator[tuple[_Object, list[Any]]]:
    chapters = {row[0]: row for row in tables.get("json_chapter", []) if len(row) > 9}
    maps = {
        row[0]: row[1] for row in tables.get("json_chapter_map", []) if len(row) > 1
    }
    episodes = {row[0]: row for row in tables.get("json_episode", []) if len(row) > 9}
    for marker in tables.get("json_chapter_map_element", []):
        if len(marker) <= 25 or (chapter := chapters.get(maps.get(marker[1]))) is None:
            continue
        episode = episodes.get(marker[1])
        if episode and len(episode) > 45 and episode[45]:
            episode = episodes.get(episode[45], episode)
        # The unlock condition can refer to an earlier chapter. Use the actual
        # map episode's opening/continuation asset, including legacy episodes.
        parent = (
            next(
                (
                    assets[str(asset)]
                    for asset in (episode[7], episode[9])
                    if asset and str(asset) in assets
                ),
                None,
            )
            if episode
            else None
        )
        if parent is None:
            parent = _chapter_parent(chapter, language)
            if parent is None:
                continue
        yield (
            _Object(
                parent,
                marker[0],
                _clean(language.get(marker[15], "")),
                _clean(language.get(marker[18], "")),
            ),
            marker,
        )


def _content(
    tables: Tables,
    language: Mapping[str, str],
    assets: Mapping[str, _Parent],
    available: set[str],
    episodes: dict[str, _Episode],
) -> tuple[list[Row], dict[str, _Object], list[tuple[str, str]]]:
    from r1999extractor.story_index import classify_speakable_english

    fragments = {row[0]: row for row in tables.get(_FRAGMENT, []) if len(row) > 4}
    groups = {
        str(row[0]) for row in tables.get("json_dialog_group", []) if len(row) > 1
    }
    dialogs = {
        str(row[0]): str(row[1])
        for row in tables.get("json_dialog", [])
        if len(row) > 1 and str(row[1]) in groups
    }
    replays, additions = roguelike_content(
        tables, language, available - episodes.keys()
    )
    episodes.update(replays)
    additions.extend(urban_lines(tables, language))
    controls: list[tuple[str, str]] = []

    def add_fragment(item: _Object, key: int) -> None:
        if fragment := fragments.get(key):
            # The fragment format describes the layout, not voice playback.
            # A note needs a readable body before its title can be spoken.
            heading = _clean(language.get(fragment[1], ""))
            rows = list(
                item.note(
                    _FRAGMENT,
                    fragment[0],
                    language.get(fragment[4], ""),
                    heading=heading,
                )
            )
            if rows:
                additions.extend(rows)
            elif heading:
                controls.append((heading, ""))

    conversations: dict[str, _Object] = {}
    college: dict[str, _Object] = {}
    for item, marker in _map_objects(tables, language, assets):
        # Only action 18 opens the two-sided conversation. Action 4 opens
        # a different player with its own voices, prompts and choices.
        if item.title and item.action and (marker[25] or marker[11] == 18):
            controls.append((item.title, item.action))
        if marker[11] == 4:
            continue
        add_fragment(item, marker[25])
        parameter = str(marker[12])
        if marker[11] == 18 and parameter in dialogs:
            conversations[dialogs[parameter]] = item

    # The college event has its own map. Its action determines which table
    # owns the target id, just like a regular map marker.
    themes = {
        row[0]: language.get(row[1], "")
        for row in tables.get("json_college_story_theme", [])
        if len(row) > 1
    }
    for position, node in enumerate(tables.get("json_college_story_node", []), 1):
        if len(node) <= 10 or not (theme := themes.get(node[1])):
            continue
        parent = _Parent(
            f"reverse1999:event:college:{node[1]}", theme, "college", node[1]
        )
        item = _Object(
            parent, node[0], _clean(language.get(node[2], "")), node_order=position
        )
        action = node[9].partition("#")[0]
        target = str(node[10])
        if action == "fragment":
            add_fragment(item, node[10])
        elif action == "chessDialogue" and target in dialogs:
            conversations[dialogs[target]] = item
        elif action == "imageText1":
            college[target] = item
        elif action == "avg" and target in available and target not in episodes:
            episodes[target] = _Episode(parent, item.title, position, target)

    for turn in tables.get(_COLLEGE, []):
        if len(turn) < 7 or turn[6] != 1 or not (owner := college.get(str(turn[0]))):
            continue
        speaker = _clean(language.get(turn[4], "")) or "Narrator"
        text = _clean(language.get(turn[5], ""))
        chapter_id = f"{DIALOGUE_PREFIX}{_COLLEGE}:{turn[0]}"
        if text and classify_speakable_english(text, chapter_id)[0]:
            additions.append(
                owner.line(chapter_id, _COLLEGE, turn[1], speaker, text, "dialogue")
            )
    names = {
        row[0]: language.get(row[1], "")
        for row in tables.get("json_chapter", [])
        if len(row) > 1
    }
    for row in tables.get(_EXPLORE, []):
        if len(row) > 6 and (name := names.get(row[0])):
            parent = _Parent(
                f"reverse1999:exploration:{row[0]}", name, "exploration", row[0]
            )
            note = _Object(parent, row[1], _clean(language.get(row[2], "")))
            additions.extend(note.note(_EXPLORE, row[1], language.get(row[6], "")))
    # Multiple markers can reopen the same text. Preserve one stable identity.
    return (
        list({row["line_id"]: row for row in additions}.values()),
        conversations,
        controls,
    )


def _encode(row: Row) -> bytes:
    return (
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def include_map_content(
    index: Path, configs: Path, *, resource_root: Path | None = None
) -> bool:
    """Extend a fresh managed index and report whether its revision changed."""
    with open_regular_binary(index) as stream:
        metadata = json.loads(stream.readline())
        if (
            not isinstance(metadata, dict)
            or metadata.get("game") != "Reverse: 1999"
            or metadata.get("language") != "en"
            or metadata.get("map_content_version")
        ):
            return False
        language, tables = _load_tables(configs)
        parents = {
            c["collection_id"]: _Parent(
                c["collection_id"], c["title"], c["kind"], c["order"]
            )
            for c in metadata.get("collections") or ()
        }
        assets: dict[str, _Parent] = {}
        scripts: Counter[str] = Counter()
        previous_groups: dict[str, str] = {}
        available: set[str] = set()
        dialogue: list[Row] = []
        for raw in stream:
            if b'"json_story_step_' in raw:
                line = json.loads(raw)
                chapter = line["chapter"]
                if line.get("source") != f"json_story_step_{chapter}":
                    continue
                scripts[chapter] += 1
                if line.get("story_group"):
                    previous_groups[chapter] = line["story_group"]
                parent = parents.get(line.get("collection_id"))
                if parent and parent.kind in ("main_story", "event"):
                    assets[line["chapter"]] = parent
                elif not line.get("collection_id"):
                    available.add(chapter)
            elif b'"json_dialog_step"' in raw:
                dialogue.append(json.loads(raw))
        labels = story_labels(resource_root or configs.parent)
        parts = StoryParts(labels, set(scripts), level_scripts(tables))
        episodes = main_episodes(tables, language, set(scripts))
        episodes.update(
            special_episodes(tables, language, scripts.keys() - episodes.keys())
        )
        episodes.update(
            _event_episodes(tables, language, available - episodes.keys(), parts)
        )
        episodes.update(
            side_episodes(tables, language, scripts.keys() - episodes.keys(), parts)
        )
        episodes.update(
            branch_episodes(tables, language, available - episodes.keys(), labels)
        )
        assets.update({key: ep.parent for key, ep in episodes.items()})
        additions, conversations, controls = _content(
            tables, language, assets, available, episodes
        )
        for key, episode in episodes.items():
            parents[episode.parent.id] = episode.parent
            if (groups := metadata.get("story_group_counts")) is not None:
                if previous := previous_groups.get(key):
                    groups[previous] -= scripts[key]
                    if not groups[previous]:
                        del groups[previous]
                group = episode.parent.id
                groups[group] = groups.get(group, 0) + scripts[key]
        spoken = {
            (str(row[0]), row[1])
            for row in tables.get(DIALOGUE_STEPS, [])
            if len(row) > 2 and row[2] in (1, 2)
        }
        replacements: dict[str, bytes] = {}
        for line in dialogue:
            source, group = line["source"], line["chapter"]
            item = conversations.get(group)
            if (
                not item
                or not line.get("speakable", True)
                or line["audio_status"] != "no_audio"
                or line.get("source_audio_status") != "absent"
                or source != DIALOGUE_STEPS
                or (group, line["sequence"]) not in spoken
            ):
                continue
            parents[item.parent.id] = item.parent
            line.update(
                item.parent.fields(),
                **item.node_fields(),
                map_marker_id=item.marker,
                map_content_kind="dialogue",
                story_title=item.title,
                episode_title=item.title,
                chapter=f"{DIALOGUE_PREFIX}{source}:{group}",
            )
            replacements[line["line_id"]] = _encode(line)
    for row in additions:
        parents.setdefault(
            row["collection_id"],
            _Parent(
                row["collection_id"],
                row["collection_title"],
                row["collection_kind"],
                row["collection_order"],
            ),
        )
    metadata["map_content_version"] = MAP_CONTENT_VERSION
    metadata["story_releases"] = story_releases(
        tables, language, parents, episodes, labels
    )
    metadata[PANEL_LABELS] = controls
    if parents:
        # A flat catalog uses chapters for ordinary rows. Adding the first
        # map collection must not remove those chapters from Stories.
        if not metadata.get("collections"):
            metadata["group_uncollected_by_chapter"] = True
        metadata["collections"] = [p.collection() for p in parents.values()]
    metadata["line_count"] += len(additions)
    if "speakable_count" in metadata:
        metadata["speakable_count"] += len(additions)
    for key in ("audio_status", "source_kind", "story_group"):
        if (counts := metadata.get(key + "_counts")) is not None:
            totals: Counter[str] = Counter(counts)
            totals.update(row[key] for row in additions)
            metadata[key + "_counts"] = dict(totals)
    # Copy unchanged records byte-for-byte, closing the source before the
    # atomic rename on Windows. Do not retain the entire catalog in memory.
    with (
        atomic_output_path(index) as staged,
        open_regular_binary(index) as stream,
        staged.open("wb") as output,
    ):
        next(stream)
        output.write(_encode(metadata))
        for raw in stream:
            if b'"json_dialog_step"' in raw:
                raw = replacements.get(json.loads(raw)["line_id"], raw)
            elif episodes and b'"json_story_step_' in raw:
                line = json.loads(raw)
                if (linked_episode := episodes.get(line["chapter"])) and line.get(
                    "source"
                ) == f"json_story_step_{line['chapter']}":
                    linked_episode.annotate(line)
                    raw = _encode(line)
            output.write(raw)
        for row in additions:
            output.write(_encode(row))
    return True
