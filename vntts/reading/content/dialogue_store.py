"""Resolve archived and current dialogue only for requested candidates."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

from vntts.bounded_cache import BoundedCache
from vntts.dialogue_search import DialogueOrigin, DialogueStore
from vntts.games.reverse1999.map_chapters import superseded_note
from vntts.reading.content.catalog import DialogueScope
from vntts.reading.dialogue import (
    ChapterDialogue,
    StoryMatchingCancelled,
    story_position,
)


def canonical_identity(line: ChapterDialogue) -> tuple[object, ...]:
    return line.line_id, line.text_sha256, line.speaker, line.text, line.chapter


def same_source_audio(line: ChapterDialogue, other: ChapterDialogue) -> bool:
    return (
        line.source_audio_id == other.source_audio_id
        and line.source_audio_status == other.source_audio_status
        and canonical_identity(line) == canonical_identity(other)
    )


def with_archived_timing(
    current: ChapterDialogue, recordings: Iterable[ChapterDialogue]
) -> ChapterDialogue:
    """Keep story placement and main-story policy from the current catalog."""
    if (
        current.source_audio_authoritative
        and current.source_audio_duration_seconds is not None
    ):
        return current
    timed = None
    for row in recordings:
        if (
            not row.source_audio_authoritative
            or row.source_audio_duration_seconds is None
            or not same_source_audio(current, row)
        ):
            continue
        if row.has_full_source_audio:
            timed = row
            break
        if timed is None and not current.has_original_speech:
            timed = row
    if timed is None or timed is current:
        return current
    enriched = replace(
        current,
        source_audio_duration_seconds=timed.source_audio_duration_seconds,
        source_audio_completeness=timed.source_audio_completeness,
        source_audio_authoritative=timed.source_audio_authoritative,
    )
    # Keep sharing the admitted row when only timing was missing.
    return timed if timed == enriched else enriched


@dataclass(frozen=True, slots=True)
class _ResolvedLine:
    line: ChapterDialogue
    origin: DialogueOrigin


@dataclass(frozen=True, slots=True)
class _ResolvedChapter:
    rows: tuple[ChapterDialogue, ...]
    origins: dict[str | None, DialogueOrigin]


class PreparedDialogueStore(DialogueStore):
    def __init__(
        self,
        sources: tuple[tuple[DialogueScope, DialogueStore], ...],
        catalogs: tuple[DialogueStore, ...],
    ) -> None:
        self.sources = sources
        self.stores = tuple(
            dict.fromkeys((*[store for _game, store in sources], *catalogs))
        )
        self._origins = {store: store.origin for store in self.stores}
        for game, store in sources:
            if isinstance(game, str):
                self._origins[store] = store.origin.bound_to(game)
        self._catalogs = tuple((self._origins[store], store) for store in catalogs)
        self._cached_line = lru_cache(maxsize=512)(self._resolve_line)
        self._chapters: BoundedCache[str, _ResolvedChapter] = BoundedCache(2)

        self._query_cancellation: ContextVar[Callable[[], bool] | None] = ContextVar(
            "prepared_dialogue_query_cancellation", default=None
        )

    def catalog_sources(self) -> Iterator[tuple[DialogueOrigin, DialogueStore]]:
        for store in self.stores:
            yield self._origins[store], store

    def origin_for(self, row: ChapterDialogue) -> DialogueOrigin:
        self.ensure_open()
        chapter = self._chapters.get(row.chapter)
        if chapter is not None and row.line_id in chapter.origins:
            return chapter.origins[row.line_id]
        resolved = self._cached_line(row.line_id) if row.line_id else None
        return resolved.origin if resolved is not None else self.origin

    def ensure_open(self) -> None:
        cancelled = self._query_cancellation.get()
        if cancelled is not None and cancelled():
            raise StoryMatchingCancelled
        for store in self.stores:
            store.ensure_open()

    @contextmanager
    def query(self, cancelled: Callable[[], bool] | None = None) -> Iterator[None]:
        inherited = self._query_cancellation.get()
        with self._query_cancellation.set(cancelled or inherited), ExitStack() as stack:
            for store in self.stores:
                stack.enter_context(store.query(cancelled))
            yield

    def line_for_id(self, line_id: str) -> ChapterDialogue | None:
        self.ensure_open()
        resolved = self._cached_line(line_id)
        return resolved.line if resolved is not None else None

    def _resolve_line(self, line_id: str) -> _ResolvedLine | None:
        archived = (
            (game, store, line)
            for game, store in self.sources
            if (line := store.line_for_id(line_id)) is not None
        )
        owner, current = next(
            (
                (store, line)
                for _, store in reversed(self._catalogs)
                if (line := store.line_for_id(line_id)) is not None
            ),
            (None, None),
        )
        if current is not None and owner is not None:
            origin = self._origins[owner]
            line = with_archived_timing(
                current, (row for _game, _store, row in archived)
            )
        else:
            candidates = list(archived)
            if not candidates or len({game for game, _, _ in candidates}) != 1:
                return None
            if len({canonical_identity(line) for _, _, line in candidates}) != 1:
                return None
            _, source, line = max(
                candidates,
                key=lambda item: (
                    item[2].has_original_speech,
                    item[2].has_full_source_audio,
                ),
            )
            origin = self._origins[source]
        if superseded_note(line, origin, owner, self._catalogs):
            return None
        return _ResolvedLine(line, origin)

    def _resolved(
        self, query: Callable[[DialogueStore], tuple[ChapterDialogue, ...]]
    ) -> tuple[ChapterDialogue, ...]:
        return tuple(entry.line for entry in self._resolved_entries(query))

    def _resolved_entries(
        self, query: Callable[[DialogueStore], tuple[ChapterDialogue, ...]]
    ) -> Iterator[_ResolvedLine]:
        with self.query():
            candidates = tuple(line for store in self.stores for line in query(store))
            identities = {canonical_identity(line) for line in candidates}
            # A pack and its progress snapshots often contain the same chapter.
            # Resolve each ID once, retaining source order and all identity witnesses.
            ids = dict.fromkeys(row.line_id for row in candidates if row.line_id)
            for line_id in ids:
                resolved = self._cached_line(line_id)
                if (
                    resolved is not None
                    and canonical_identity(resolved.line) in identities
                ):
                    yield resolved

    def __len__(self) -> int:
        return sum(1 for _line in self.iter_rows())

    @property
    def has_dialogue(self) -> bool:
        return any(self.chapter_rows(chapter) for chapter in self.chapter_ids())

    def iter_rows(self) -> Iterator[ChapterDialogue]:
        seen: set[str] = set()
        for store in self.stores:
            for candidate in store.iter_rows():
                if not candidate.line_id or candidate.line_id in seen:
                    continue
                seen.add(candidate.line_id)
                line = self.line_for_id(candidate.line_id)
                if line is not None:
                    yield line

    def iter_original_rows(self) -> Iterator[ChapterDialogue]:
        seen: set[str] = set()
        with self.query():
            for store in self.stores:
                for candidate in store.iter_original_rows():
                    if not candidate.line_id or candidate.line_id in seen:
                        continue
                    seen.add(candidate.line_id)
                    line = self.line_for_id(candidate.line_id)
                    if line is not None and line.has_original_speech:
                        yield line

    def chapter_ids(self) -> tuple[str, ...]:
        self.ensure_open()
        return self._chapter_ids

    @cached_property
    def _chapter_ids(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                chapter for store in self.stores for chapter in store.chapter_ids()
            )
        )

    def chapter_rows(self, chapter: str) -> tuple[ChapterDialogue, ...]:
        self.ensure_open()
        result = self._chapters.get(chapter)
        if result is None:
            # A chapter can outlive every entry in the individual line cache.
            # Keep its origins for exactly as long as its merged rows.
            entries = tuple(
                self._resolved_entries(lambda store: store.chapter_rows(chapter))
            )
            rows = tuple(sorted((entry.line for entry in entries), key=story_position))
            result = _ResolvedChapter(
                rows, {entry.line.line_id: entry.origin for entry in entries}
            )
            self._chapters.put(chapter, result)
        return result.rows

    def speakers(self) -> Mapping[str, str]:
        return {
            key: name
            for store in reversed(self.stores)
            for key, name in store.speakers().items()
        }

    def exact_rows(
        self, text: object, *, speaker: str | None = None, normalized: bool = False
    ) -> tuple[ChapterDialogue, ...]:
        return self._resolved(
            lambda store: store.exact_rows(text, speaker=speaker, normalized=normalized)
        )

    def candidates(
        self,
        text: object,
        *,
        chapter: str | None = None,
        distance: int | None = None,
        prefix: bool = True,
        original: bool | None = None,
    ) -> tuple[ChapterDialogue, ...]:
        return tuple(
            self.iter_candidates(
                text,
                chapter=chapter,
                distance=distance,
                prefix=prefix,
                original=original,
            )
        )

    def iter_candidates(
        self,
        text: object,
        *,
        chapter: str | None = None,
        distance: int | None = None,
        prefix: bool = True,
        original: bool | None = None,
    ) -> Iterator[ChapterDialogue]:
        seen: set[str] = set()
        for store in self.stores:
            for candidate in store.iter_candidates(
                text,
                chapter=chapter,
                distance=distance,
                prefix=prefix,
                original=original,
            ):
                if not candidate.line_id or candidate.line_id in seen:
                    continue
                line = self.line_for_id(candidate.line_id)
                if (
                    line is not None
                    and canonical_identity(line) == canonical_identity(candidate)
                    and (original is None or line.has_original_speech == original)
                ):
                    seen.add(candidate.line_id)
                    yield line

    @property
    def has_original_speech(self) -> bool:
        return any(store.has_original_speech for store in self.stores)

    @property
    def has_full_source_audio(self) -> bool:
        return any(store.has_full_source_audio for store in self.stores)

    def voice_role_for_id(self, line_id: str) -> str | None:
        return next(
            (
                role
                for store in reversed(self.stores)
                if (role := store.voice_role_for_id(line_id))
            ),
            None,
        )
