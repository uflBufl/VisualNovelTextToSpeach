"""Join map-only main story invitations to their original Unity scripts."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Set
from operator import itemgetter

from vntts.games.reverse1999.story_episodes import (
    Tables,
    _clean,
    _Episode,
    _main_parent,
)

SPECIAL_MAP_TABLES = {"json_hero_invitation", "json_skin", "json_dialog_step"}
_INVITATION_ACTION = 904


def special_episodes(
    tables: Tables, language: Mapping[str, str], available: Set[str]
) -> dict[str, _Episode]:
    """Keep initial and repeat visits independent, with their original choices."""
    invitations = tables.get("json_hero_invitation", ())
    if not invitations:
        return {}
    with_levels = {row[1] for row in tables.get("json_episode", ()) if len(row) > 1}
    parents = {
        row[0]: _main_parent(row, language, special=True)
        for row in tables.get("json_chapter", ())
        if len(row) > 9 and row[9] == 1 and row[0] not in with_levels
    }
    maps = {
        row[0]: parents[row[1]]
        for row in tables.get("json_chapter_map", ())
        if len(row) > 1 and row[1] in parents
    }
    owners = {
        row[0]: maps[row[1]]
        for row in tables.get("json_chapter_map_element", ())
        if len(row) > 11 and row[11] == _INVITATION_ACTION and row[1] in maps
    }
    skin_names = {
        str(row[0]): language.get(row[1], "")
        for row in tables.get("json_skin", ())
        if len(row) > 1
    }
    # NPCs can have a dialogue portrait without a playable character skin.
    portraits: dict[str, set[str]] = defaultdict(set)
    for step in tables.get("json_dialog_step", ()):
        if len(step) > 5 and step[5] and (speaker := language.get(step[4])):
            portraits[str(step[5])].add(speaker)
    episodes: dict[str, _Episode] = {}
    positions: Counter[str] = Counter()
    # Invitation IDs follow the map's unlock chain. The marker's action
    # parameter is reused across encounters and does not identify a script.
    for row in sorted(invitations, key=itemgetter(0)):
        if len(row) <= 6 or (parent := owners.get(row[4])) is None:
            continue
        portrait = str(row[2])
        names = portraits.get(portrait)
        fallback = next(iter(names)) if names and len(names) == 1 else str(row[1])
        title = _clean(skin_names.get(portrait) or fallback)
        for asset, name in ((row[5], title), (row[6], f"{title} (Talk Again)")):
            script = str(asset)
            positions[parent.id] += 1
            if script in available:
                episodes[script] = _Episode(parent, name, positions[parent.id], script)
    return episodes
