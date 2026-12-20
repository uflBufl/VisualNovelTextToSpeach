"""Names and panel metadata shared by the map importer and reader."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.dialogue_search import DialogueStore
    from vntts.games.reverse1999.map_text import MapTextIndex

NOTE_PREFIX = "map:note:"
DIALOGUE_PREFIX = "map:dialogue:"
PANEL_LABELS = "map_panel_labels"


def is_map_chapter(chapter: str) -> bool:
    """Map rows need panel evidence even when regular story text is identical."""
    return chapter.startswith("map:")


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
