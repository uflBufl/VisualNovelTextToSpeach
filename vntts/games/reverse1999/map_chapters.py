"""Names and panel metadata shared by the map importer and reader."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from vntts.games.reverse1999 import GAME_ID, GAME_NAME

if TYPE_CHECKING:
    from vntts.dialogue_search import DialogueOrigin, DialogueStore
    from vntts.games.reverse1999.map_text import MapTextIndex
    from vntts.reading.dialogue import ChapterDialogue

NOTE_PREFIX = "map:note:"
DIALOGUE_PREFIX = "map:dialogue:"
DIALOGUE_STEPS = "json_dialog_step"
PANEL_LABELS = "map_panel_labels"


def _reverse(origin: DialogueOrigin) -> bool:
    # Early extractor files have the display name but no canonical ID.
    header = origin.metadata
    identity = origin.game_id or header.get("game_id", header.get("game"))
    return identity in (GAME_ID, GAME_NAME)


def is_map_row(store: DialogueStore, row: ChapterDialogue) -> bool:
    return row.chapter.startswith((NOTE_PREFIX, DIALOGUE_PREFIX)) and _reverse(
        store.origin_for(row)
    )


def superseded_note(
    row: ChapterDialogue,
    origin: DialogueOrigin,
    owner: DialogueStore | None,
    catalogs: tuple[tuple[DialogueOrigin, DialogueStore], ...],
) -> bool:
    """A later Reverse catalog can combine a note and retire its trailing IDs."""
    if not row.chapter.startswith(NOTE_PREFIX) or not _reverse(origin):
        return False
    for source, catalog in reversed(catalogs):
        if catalog is owner:
            break
        if _reverse(source) and catalog.has_chapter(row.chapter):
            return True
    return False


def allows_caption(
    store: DialogueStore,
    selected: ChapterDialogue | None,
    equivalents: tuple[ChapterDialogue, ...],
) -> bool:
    """A selected map row needs its panel even if an ordinary copy exists."""
    if selected is not None and is_map_row(store, selected):
        return False
    # Ambiguous speech can lack a selected row. A genuine story occurrence
    # must independently support the caption even when map reading is off.
    return not equivalents or any(not is_map_row(store, row) for row in equivalents)


def map_index(store: DialogueStore) -> MapTextIndex | None:
    # A full-screen capture has no game title. Only open map chapters
    # contributed by a Reverse catalog, even in a mixed library.
    chapters = dict.fromkeys(
        name
        for origin, source in store.catalog_sources()
        if _reverse(origin)
        for name in source.chapter_ids()
        if name.startswith((NOTE_PREFIX, DIALOGUE_PREFIX))
    )
    if not chapters:
        return None
    from vntts.games.reverse1999.map_text import MapTextIndex

    return MapTextIndex.from_chapters(store, tuple(chapters))


def panel_labels(store: DialogueStore) -> Iterator[tuple[str, str]]:
    for origin, _ in store.catalog_sources():
        if not _reverse(origin):
            continue
        labels = origin.metadata.get(PANEL_LABELS)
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
