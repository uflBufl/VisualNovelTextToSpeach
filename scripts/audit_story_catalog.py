"""Cross-check a managed Stories catalog against the game's English tables."""

from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path

from r1999extractor.reverse1999_config import load_config_directory
from r1999extractor.story_index import enrich_story_sources
from vntts_artifacts.story_index import load_story_index_document

from vntts.games.reverse1999.map_content import _content
from vntts.games.reverse1999.releases import _first_tasks
from vntts.games.reverse1999.side_stories import level_scripts
from vntts.games.reverse1999.story_episodes import _Parent
from vntts.games.reverse1999.story_parts import StoryParts
from vntts.reading.content.story_selections import story_selections


def audit_catalog(
    path: Path,
    configs: Path,
    issue: Callable[[str, str], None],
    *,
    include_non_speakable: bool = False,
    empty_scripts: frozenset[str] = frozenset(),
    labels: Mapping[str, str] | None = None,
) -> None:
    language, tables = load_config_directory(configs)
    document = load_story_index_document(path)
    selections = story_selections(document)
    records = {row.line_id: row for row in document.records}
    if len(records) != len(document.records):
        issue("Duplicate index line IDs", str(path))
    membership = Counter(key for selection in selections for key in selection.line_ids)
    parents = {
        row.collection_id: _Parent(row.collection_id, row.title, row.kind, row.order)
        for row in document.collections
    }
    assets: dict[str, _Parent] = {}
    unassigned: Counter[str] = Counter()
    config_rows = {}
    for key, row in records.items():
        source = row.document["source"]
        if membership[key] != int(row.collection_id is not None):
            issue("Inconsistent selection membership", key)
        if row.collection_id is None:
            unassigned[row.source_kind] += 1
        if source.startswith("json_story_step_"):
            if row.collection_id:
                assets[row.chapter] = parents[row.collection_id]
        else:
            config_rows[key] = (row.speaker, row.text)

    # Re-extract the original config rows separately from the map additions.
    # Joining a conversation to a map can change its chapter, never its lines.
    expected = {
        row.line_id: (row.speaker, row.text)
        for row in enrich_story_sources(
            [], language, tables, include_non_speakable=include_non_speakable
        )
    }
    additions, _, _ = _content(tables, language, assets, set(), {})
    expected.update(
        {row["line_id"]: (row["speaker"], row["text"]) for row in additions}
    )
    for key, value in expected.items():
        if config_rows.pop(key, None) != value:
            issue("Missing or different config line", key)
    for key in config_rows:
        issue("Unexpected config line", key)

    # Compare against independent replay boundaries, not importer-produced
    # episode numbers. A split or incorrectly ordered continuation must fail
    # even if every line was imported exactly once.
    def playable(values: list) -> tuple[str, ...]:
        # A battle may link an actual Unity graph with no English dialogue.
        # Only the bundle audit can prove that a missing script was empty.
        return tuple(
            str(x) for x in values if x and f"json_story_step_{x}" not in empty_scripts
        )

    actual: dict[str, tuple[str, ...]] = {}
    college: dict[str, list[str]] = defaultdict(list)
    episode_lists: dict[str, list[str]] = defaultdict(list)
    hero_groups: dict[str, list[str]] = defaultdict(list)
    for selection in selections:
        if selection.kind == "college" and selection.parent_story_id:
            college[selection.parent_story_id].append(selection.selection_id)
        if selection.is_map_content:
            continue
        # A hero_story_plot group can share a number with a Unity script.
        parts = tuple(
            dict.fromkeys(
                records[key].chapter
                for key in selection.line_ids
                if records[key].document["source"].startswith("json_story_step_")
            )
        )
        if parts and selection.parent_story_id:
            episode_lists[selection.parent_story_id].append(parts[0])
        if selection.kind == "anecdote" and selection.parent_story_id and not parts:
            hero_groups[selection.parent_story_id].extend(
                dict.fromkeys(records[key].chapter for key in selection.line_ids)
            )
        for script in parts:
            if script in actual:
                issue("Script split across selections", script)
            actual[script] = parts

    archive = {
        row[0] for row in tables["json_handbook_story_chapter"] if row[1] in (0, 1)
    }
    replay_chapters: dict[int, list[str]] = defaultdict(list)
    for row in tables["json_handbook_story_group"]:
        if row[2] not in archive:
            continue
        scripts = playable(row[9].split("#"))
        if not scripts:
            continue
        replay_chapters[row[2]].append(scripts[0])
        if actual.get(scripts[0]) != scripts or any(
            key not in assets or assets[key].kind != "main_story" for key in scripts
        ):
            issue("Main story differs from replay", str(row[0]))

    for chapter, starts in replay_chapters.items():
        owner = assets.get(starts[0])
        if owner and episode_lists[owner.id] != starts:
            issue("Main chapter order differs from replay", str(chapter))

    visits: dict[str, list[str]] = defaultdict(list)
    for row in sorted(tables.get("json_hero_invitation", []), key=lambda r: r[0]):
        for key in playable([row[5], row[6]]):
            owner = assets.get(key)
            if not owner or owner.kind != "main_story" or actual.get(key) != (key,):
                issue("Missing or merged invitation", key)
            else:
                visits[owner.id].append(key)
    for parent, invitation_scripts in visits.items():
        if episode_lists[parent] != invitation_scripts:
            issue("Invitation map order differs from the game", parent)

    for event in tables.get("json_activity114_event", []):
        branches = [event[2], *str(event[13]).split("#"), event[15]]
        scripts = tuple(dict.fromkeys(playable([k for k in branches if k != "0"])))
        parent = f"reverse1999:branch-game:activity114:{event[0]}"
        if scripts and (
            actual.get(scripts[0]) != scripts
            or any(assets.get(key) != parents.get(parent) for key in scripts)
        ):
            issue("Missing or split activity outcomes", str(event[1]))

    for mode, column in (("rogue", 2), ("rouge", 3), ("rouge2", 2)):
        endings = playable([r[column] for r in tables.get(f"json_{mode}_ending", [])])
        if not endings:
            continue
        parent = f"reverse1999:branch-game:{mode}"
        replay = actual.get(endings[0], ())
        if any(
            key not in replay or assets.get(key) != parents.get(parent)
            for key in endings
        ):
            issue("Missing or split roguelike endings", mode)

    legends = {r[1]: r[0] for r in tables.get("json_activity165_story", [])}
    for ending in tables.get("json_activity165_ending", []):
        story_id, step = ending[1:3]
        legend = f"activity165:{legends.get(story_id)}:{story_id}"
        line = records.get(f"reverse1999:json_activity165_step:{step}:1")
        if (
            not line
            or line.chapter != legend
            or line.collection_id
            != f"reverse1999:branch-game:activity165:{legends.get(story_id)}"
        ):
            issue("Unassigned urban legend ending", str(step))

    if "story_releases" in document.metadata:
        releases = {
            s.parent_story_id or s.selection_id: s.release_order
            for s in selections
            if s.kind in {"main_story", "event"}
        }
        for parent, rank in releases.items():
            if not rank:
                issue("Unknown campaign release", parent)
        if len(set(releases.values())) != len(releases):
            issue("Duplicate release positions", str(path))
        # Compare actual first-appearance dates across version and collab IDs.
        dates = _first_tasks(tables)
        levels = {r[0]: r for r in tables["json_episode"]}
        dated = {}
        for row in levels.values():
            if row[1] not in dates:
                continue
            level = levels.get(row[45], row) if len(row) > 45 else row
            for key in playable([level[7], level[9]]):
                owner = assets.get(key)
                if owner and owner.id in releases:
                    dated[releases[owner.id]] = dates[row[1]]
        if [dated[rank] for rank in sorted(dated)] != sorted(dated.values()):
            issue("Release order differs from the client schedule", str(path))

    hero_stories: dict[str, list[str]] = defaultdict(list)
    for row in tables.get("json_hero_story_plot_group", []):
        hero_stories[f"reverse1999:anecdote:hero-story:{row[1]}"].append(str(row[0]))
    for story, groups in hero_stories.items():
        if hero_groups[story] != groups:
            issue("Interactive anecdote stages differ from plot groups", story)

    authored = StoryParts(
        labels or {}, set(playable(list(labels or {}))), level_scripts(tables)
    )
    # A numbered part may be triggered by gameplay, with no reference in the
    # level's opening or closing fields. Check all anchored series, including
    # historical character activities with their own table layouts.
    for (series, number), group in authored.parts.items():
        playable_parts = playable(group)
        if not playable_parts:
            continue
        owners = {assets[k] for k in playable_parts if k in assets}
        if any(p.kind in {"character_story", "event", "anecdote"} for p in owners):
            selection_parts = actual.get(playable_parts[0], ())
            if tuple(k for k in selection_parts if k in group) != playable_parts:
                issue("Missing or reordered authored scene", f"{series} {number}")

    activities = {r[0] for r in tables["json_activity"] if r[6] in (113, 202)}
    campaigns = {
        r[0] for r in tables["json_chapter"] if r[9] != 1 and r[26] in activities
    }
    character_activities = {r[0] for r in tables["json_activity"] if r[6] == 151}
    character_chapters = {
        r[0] for r in tables["json_chapter"] if r[26] in character_activities
    }
    anecdotes = {r[1] for r in tables["json_hero_story"] if r[1]}
    for row in tables["json_episode"]:
        if (
            row[1] not in campaigns
            and row[1] not in anecdotes
            and row[1] not in character_chapters
        ):
            continue
        scripts = playable(authored.expand([row[7], row[9]]))
        if scripts and actual.get(scripts[0]) != scripts:
            issue("Story scripts differ from level", str(row[0]))
    for row in tables.get("json_activity220_episode", []):
        scripts = playable(authored.expand([row[5], row[8]]))
        if scripts and actual.get(scripts[0]) != scripts:
            issue("Character story differs from level", str(row[1]))

    nodes: dict[str, list[str]] = defaultdict(list)
    for row in tables.get("json_college_story_node", []):
        parent = f"reverse1999:event:college:{row[1]}"
        suffix = (
            f"stage:{row[10]}" if row[9].startswith("avg#") else f"map:node:{row[0]}"
        )
        nodes[parent].append(f"{parent}:{suffix}")
    for parent in nodes.keys() | college.keys():
        if nodes[parent] != college[parent]:
            issue("Reading Club entries differ from the map", parent)
    print(
        f"Checked {len(expected):,} config lines and {len(selections):,} catalog selections."
    )
    print(
        "Rows outside selectable collections (including game UI and tutorials)",
        dict(unassigned),
    )
