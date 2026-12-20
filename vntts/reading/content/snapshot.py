"""Scope an admitted Reading inventory to the selected game or story."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

from vntts.chapter_voice_preload import ChapterVoicePreloader
from vntts.current_voice import CurrentVoiceSnapshot
from vntts.dialogue_search import DialogueStore
from vntts.generated_audio import GeneratedAudioEntryLike
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.dialogue_store import PreparedDialogueStore
from vntts.reading.content.recordings import DiscoveredAudioLibrary, PreparedAudioSource
from vntts.settings import AppSettings

type PathSignature = tuple[int, int, int, int, int, int, frozenset[str] | None] | None
type Signatures = tuple[tuple[Path, PathSignature], ...]


def path_signature(path: Path) -> PathSignature:
    try:
        info = path.lstat()
        names = frozenset(os.listdir(path)) if stat.S_ISDIR(info.st_mode) else None
        return (
            info.st_dev,
            info.st_ino,
            info.st_mode,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_size,
            names,
        )
    except OSError:
        return None


def name_key(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def matches_title(game_name: str, title_key: str) -> bool:
    """Require the complete game name, even in a longer window title."""
    name = name_key(game_name)
    return bool(name) and f" {name} " in f" {title_key} "


@dataclass(frozen=True)
class PreparedAudioSnapshot:
    sources: tuple[PreparedAudioSource, ...] = ()
    watched_paths: Signatures = ()
    catalogs: tuple[ReadingCatalog, ...] = ()
    metadata_signatures: Signatures = ()

    def changed(self) -> bool:
        return any(
            path_signature(path) != signature for path, signature in self.watched_paths
        )

    @cached_property
    def dialogue_scope(self) -> frozenset[str | tuple[Path, str]]:
        """Only carry a reading position across the same game or local revision."""
        return frozenset(source.game_id for source in self.sources) | frozenset(
            catalog.game_id or (catalog.story_index, catalog.revision.source_sha256)
            for catalog in self.catalogs
        )

    def scoped(
        self, *, game_id: str | None = None, content_sha256: str | None = None
    ) -> PreparedAudioSnapshot:
        return PreparedAudioSnapshot(
            tuple(
                source
                for source in self.sources
                if (game_id is None or source.game_id == game_id)
                and (content_sha256 is None or source.content_sha256 == content_sha256)
            ),
            self.watched_paths,
            tuple(
                catalog
                for catalog in self.catalogs
                if game_id is None or catalog.game_id == game_id
            ),
            self.metadata_signatures,
        )

    @property
    def _entries(self) -> tuple[PreparedAudioSource | ReadingCatalog, ...]:
        return (*self.sources, *self.catalogs)

    def for_settings(self, settings: AppSettings) -> PreparedAudioSnapshot:
        """Bind the current capture to one known game without guessing from OCR."""
        if settings.game_pack:
            path = Path(settings.game_pack).expanduser().resolve()
            games = {
                entry.game_id
                for entry in self._entries
                if entry.pack_manifest is not None
                and entry.pack_manifest.resolve() == path
            }
        elif settings.story_index:
            path = Path(settings.story_index).expanduser().resolve()
            matching = tuple(
                catalog
                for catalog in self.catalogs
                if catalog.story_index.resolve() == path
            )
            games = {
                source.game_id
                for source in self.sources
                if source.story_index.resolve() == path
                or (
                    source.catalog_story_index is not None
                    and source.catalog_story_index.resolve() == path
                )
            }
            if len(matching) == 1 and not matching[0].game_id:
                # A local story without an identity owns just this file.
                return replace(self, sources=(), catalogs=matching)
            games.update(catalog.game_id for catalog in matching)
        else:
            title = name_key(settings.game_window_title or "")
            games = {
                entry.game_id
                for entry in self._entries
                if entry.game_id and matches_title(entry.game_name, title)
            }
        if len(games) == 1:
            return self.scoped(game_id=next(iter(games)))
        return PreparedAudioSnapshot((), self.watched_paths)

    @cached_property
    def preloader(self) -> ChapterVoicePreloader:
        return ChapterVoicePreloader.from_store(
            PreparedDialogueStore(
                tuple(
                    dict.fromkeys(
                        (source.game_id, source.preloader.store)
                        for source in self.sources
                    )
                ),
                tuple(dict.fromkeys(catalog.store for catalog in self.catalogs)),
            )
        )

    def pack_story_store(self, settings: AppSettings) -> DialogueStore | None:
        """A sequence can only use the exact story bound to its configured pack."""
        if not settings.game_pack or not settings.story_index:
            return None
        pack = Path(settings.game_pack).expanduser().resolve()
        story = Path(settings.story_index).expanduser().resolve()
        for entry in self._entries:
            if (
                entry.pack_manifest is not None
                and entry.pack_manifest.resolve() == pack
                and entry.story_index.resolve() == story
            ):
                return (
                    entry.store
                    if isinstance(entry, ReadingCatalog)
                    else entry.preloader.store
                )
        return None

    def library_for(
        self,
        entry_filter: CurrentVoiceSnapshot | Callable[[GeneratedAudioEntryLike], bool],
        *,
        game_id: str | None = None,
        content_sha256: str | None = None,
    ) -> DiscoveredAudioLibrary:
        scoped = self.scoped(game_id=game_id, content_sha256=content_sha256)
        return DiscoveredAudioLibrary(
            scoped.sources, entry_filter, catalogs=scoped.catalogs
        )
