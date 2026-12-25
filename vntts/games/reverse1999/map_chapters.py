"""Names and panel metadata shared by the map importer and reader."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.dialogue_search import DialogueStore
    from vntts.games.reverse1999.map_text import MapTextIndex
    from vntts.reading.dialogue import ChapterDialogue

NOTE_PREFIX = "map:note:"
DIALOGUE_PREFIX = "map:dialogue:"
DIALOGUE_STEPS = "json_dialog_step"
PANEL_LABELS = "map_panel_labels"


def is_map_chapter(chapter: str) -> bool:
    """Map rows need panel evidence even when regular story text is identical."""
    return chapter.startswith("map:")


def allows_caption(
    selected: ChapterDialogue | None, equivalents: tuple[ChapterDialogue, ...]
) -> bool:
    """A selected map row needs its panel even if an ordinary copy exists."""
    if selected is not None and is_map_chapter(selected.chapter):
        return False
    # Ambiguous speech can lack a selected row. A genuine story occurrence
    # must independently support the caption even when map reading is off.
    return not equivalents or any(
        not is_map_chapter(row.chapter) for row in equivalents
    )


def map_index(store: DialogueStore) -> MapTextIndex | None:
    # A screen capture has no game title. Use the catalog to detect support.
    chapters = tuple(
        name
        for name in store.chapter_ids()
        if name.startswith((NOTE_PREFIX, DIALOGUE_PREFIX))
    )
    if not chapters:
        return None
    from vntts.games.reverse1999.map_text import MapTextIndex

    return MapTextIndex.from_chapters(store, chapters)


def panel_labels(store: DialogueStore) -> Iterator[tuple[str, str]]:
    for labels in store.metadata_values(PANEL_LABELS):
        if not isinstance(labels, list):
            continue
        for pair in labels:
            if (
                isinstance(pair, list)
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
            ):
                yield pair[0], pair[1]
