"""Import the branching stories in Column 77: Urban Legends."""

import re
from collections.abc import Iterator, Mapping
from typing import Any

from vntts.games.reverse1999.story_episodes import (
    Row,
    Tables,
    _clean,
    _Episode,
    _Parent,
    narration_lines,
)

_STORIES = "json_activity165_story"
_STEPS = "json_activity165_step"
_ENDINGS = "json_activity165_ending"
URBAN_TABLES = {"json_activity", _STORIES, _STEPS, _ENDINGS}


def _reachable_steps(start: int, steps: Mapping[int, list[Any]]) -> Iterator[list[Any]]:
    pending = [start]
    seen = {start}
    for step_id in pending:
        step = steps[step_id]
        yield step
        # Each rule lists its target followed by the keyword ids. The next
        # column restricts routes based on choices made in earlier steps.
        for rule in step[3].split("|"):
            target = int(rule.partition("#")[0] or 0)
            if target in steps and target not in seen:
                seen.add(target)
                pending.append(target)


def _passage_key(text: str) -> str:
    # The book wraps endings in quotes and can use different dialogue quotes.
    text = re.sub(r"""["“”]|(?<!\w)['‘’]|['‘’](?!\w)""", "", text)
    return " ".join(text.split())


def _story_passages(
    steps: list[list[Any]],
    endings: Mapping[int, list[Any]],
    language: Mapping[str, str],
) -> Iterator[tuple[str, int, str]]:
    seen: set[str] = set()
    for step in sorted(steps, key=lambda step: step[0] in endings):
        text = _clean(language.get(step[5], ""))
        if (key := _passage_key(text)) and key not in seen:
            seen.add(key)
            yield _STEPS, step[0], text
    for step in steps:
        if ending := endings.get(step[0]):
            book = _clean(language.get(ending[3], ""))
            if (key := _passage_key(book)) and key not in seen:
                seen.add(key)
                yield _ENDINGS, ending[0], book


def urban_lines(tables: Tables, language: Mapping[str, str]) -> Iterator[Row]:
    """Keep routes and their endings together in one episode per legend."""
    parents = {
        row[0]: _Parent(
            f"reverse1999:branch-game:activity165:{row[0]}",
            _clean(language.get(row[2]) or row[3]),
            "branch_game",
            row[0],
        )
        for row in tables.get("json_activity", ())
        if row[6] == 165
    }
    for story in tables.get(_STORIES, ()):
        activity_id, story_id = story[:2]
        parent = parents.get(activity_id)
        title = _clean(language.get(story[9], ""))
        start = story[8]
        steps = {row[0]: row for row in tables.get(_STEPS, ()) if row[1] == story_id}
        if not parent or not parent.title or not title or start not in steps:
            continue
        endings = {
            row[2]: row for row in tables.get(_ENDINGS, ()) if row[1] == story_id
        }
        chapter = f"activity165:{activity_id}:{story_id}"
        episode = _Episode(parent, title, story_id, chapter)
        passages = _story_passages(
            list(_reachable_steps(start, steps)), endings, language
        )
        lines = (
            row
            for source, key, text in passages
            for row in narration_lines(episode, chapter, source, key, text)
        )
        for sequence, row in enumerate(lines, 1):
            row.update(sequence=sequence, story_order=sequence)
            yield row
