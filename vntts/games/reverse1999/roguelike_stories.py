"""Resolve roguelike replay lists, including illustrated passages and endings."""

from collections.abc import Iterator, Mapping

from vntts.games.reverse1999.story_episodes import (
    Row,
    Tables,
    _clean,
    _Episode,
    _Parent,
    narration_lines,
)

_ILLUSTRATIONS = "json_rouge2_illustration_list"
# The client uses three different spellings and replay formats. Reruns of
# the same mode share an OpenFunction even when the activity ID changes.
_MODES = {
    "OpenFunction=72": "rogue",
    "OpenFunction=74": "rouge",
    "OpenFunction=85": "rouge2",
}
ROGUELIKE_TABLES = {
    "json_activity",
    "json_rogue_const",
    "json_rogue_ending",
    "json_rouge_story_list",
    "json_rouge_ending",
    "json_rouge2_story_list",
    "json_rouge2_ending",
    _ILLUSTRATIONS,
}


def _replay(tables: Tables, mode: str) -> Iterator[tuple[str, str]]:
    if mode == "rogue":
        # The first mode stores its opening and interludes in constant slots.
        for slot, script, *_ in sorted(tables.get("json_rogue_const", ())):
            if 9 <= slot <= 12:
                yield "script", str(script)
    elif mode == "rouge":
        for row in sorted(tables.get("json_rouge_story_list", ()), key=lambda r: r[1]):
            for script in row[2].split("#"):
                yield "script", script
    else:
        for row in sorted(tables.get("json_rouge2_story_list", ()), key=lambda r: r[0]):
            # Illustrated entries reuse a placeholder script from the previous
            # mode. The illustration ID selects the actual narrated passage.
            if row[2]:
                yield "illustration", str(row[2])
            else:
                yield "script", str(row[1])

    # The replay list may already include some or all of these scripts.
    for row in tables.get(f"json_{mode}_ending", ()):
        yield "script", str(row[3] if mode == "rouge" else row[2])


def roguelike_content(
    tables: Tables, language: Mapping[str, str], available: set[str]
) -> tuple[dict[str, _Episode], list[Row]]:
    """One selectable story per mode, with every script in replay order."""
    titles: dict[str, _Parent] = {}
    for row in sorted(tables.get("json_activity", ()), key=lambda r: r[0]):
        if len(row) <= 9 or not (mode := _MODES.get(row[9])) or mode in titles:
            continue
        if title := _clean(language.get(row[2]) or row[3]):
            titles[mode] = _Parent(
                f"reverse1999:branch-game:{mode}", title, "branch_game", row[0]
            )

    illustrations = {
        str(row[0]): language.get(row[6], "") for row in tables.get(_ILLUSTRATIONS, ())
    }
    episodes: dict[str, _Episode] = {}
    additions: list[Row] = []
    for mode, parent in titles.items():
        start = ""
        for part, (kind, key) in enumerate(dict.fromkeys(_replay(tables, mode))):
            if kind == "script":
                if key not in available or key in episodes:
                    continue
                start = start or key
                episodes[key] = _Episode(parent, parent.title, 1, start, part)
            elif body := illustrations.get(key):
                chapter = f"{_ILLUSTRATIONS}:{key}"
                start = start or chapter
                episode = _Episode(parent, parent.title, 1, start, part)
                additions.extend(
                    narration_lines(episode, chapter, _ILLUSTRATIONS, int(key), body)
                )
    return episodes, additions
