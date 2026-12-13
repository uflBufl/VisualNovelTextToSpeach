"""Per-episode playback state. Only publication and one-time imports read packs."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from vntts.document_identity import is_lowercase_sha256
from vntts.game_pack import import_game_pack
from vntts.generation_database import recorded_line_ids, state_path
from vntts.pregeneration_pack import (
    OfflinePackResult,
    StoryAudioCoverage,
    StoryAudioInspector,
    load_saved_pack,
)
from vntts.pregeneration_setup import (
    GameContent,
    PregenerationJob,
    PregenerationJobStore,
    load_verified_story_index_document,
)
from vntts.preparation_catalog import PreparationCatalogError, StoryAudioRow, StoryJob
from vntts.story_catalog import LazyLineIds

type StoryAudioState = tuple[
    StoryAudioCoverage | None, StoryAudioCoverage | None, Exception | str | None
]


def _source(store: PregenerationJobStore, manifest: Path) -> str:
    path = manifest.expanduser().absolute()
    root = store.root.absolute()
    if not path.is_relative_to(root):
        # The importer returns a canonical path even when the data root has an alias.
        root = root.resolve()
        path = path.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


def _matching_lines(
    content: GameContent, lines: Collection[str]
) -> dict[str, list[str]]:
    if not lines or not content.selections:
        return {}
    first = content.selections[0].line_ids
    if isinstance(first, LazyLineIds):
        return first.catalog.matching_lines(
            first.story_sha256, first.evidence_sha256, tuple(lines)
        )
    return {
        item.selection_id: matches
        for item in content.selections
        if (matches := [line for line in item.line_ids if line in lines])
    }


def _pack_rows(
    content: GameContent,
    result: OfflinePackResult,
    reviewed: frozenset[str] = frozenset(),
) -> list[StoryAudioRow]:
    lengths = {item.selection_id: item.line_count for item in content.selections}
    rows: list[StoryAudioRow] = []
    for key, lines in _matching_lines(content, result.line_routes.keys()).items():
        routes = Counter(
            "generated" if line in reviewed else result.line_routes[line]
            for line in lines
        )
        rows.append(
            (
                key,
                routes["original"],
                routes["generated"],
                routes["live"],
                routes["omitted"],
                routes["non_spoken"],
                lengths[key] - len(lines) + routes["missing"],
                any(
                    line in result.narrator_line_ids
                    and (result.line_routes[line] == "generated" or line in reviewed)
                    for line in lines
                ),
            )
        )
    return rows


def _reviewed_lines(result: OfflinePackResult, directory: Path) -> frozenset[str]:
    """Old packs keep later approvals and retakes in the generation database."""
    if result.fallback_line_ids:
        metadata = result.imported.pack.extensions.get("vntts.self-service")
        identity = (
            metadata.get("generation_input_identity")
            if isinstance(metadata, dict)
            else None
        )
        if isinstance(identity, str) and is_lowercase_sha256(identity):
            database = state_path(directory / f"generation-output-{identity[:16]}")
            if database.is_file():
                return result.fallback_line_ids.intersection(
                    recorded_line_ids(database)
                )
    return frozenset()


def record_publication(
    store: PregenerationJobStore,
    content: GameContent,
    job_id: str,
    result: OfflinePackResult,
    *,
    reviewed: frozenset[str] | None = None,
) -> None:
    """Reuse the routes computed at publication, including any earlier episodes."""
    if not result.line_routes:
        return
    try:
        store.catalog.save_story_audio(
            content.catalog_story_index_sha256,
            _source(store, result.manifest),
            job_id,
            _pack_rows(content, result, reviewed or frozenset()),
            published=reviewed is None,
        )
    except OSError, ValueError:
        # The pack is already durable. A missing receipt triggers recovery on reopen.
        logging.getLogger(__name__).exception(
            "Unable to record published story coverage"
        )


def _save_progress(
    store: PregenerationJobStore, content: GameContent, job: PregenerationJob | StoryJob
) -> None:
    checksum = content.catalog_story_index_sha256
    lines: set[str] = set()
    for folder in store.generation_input_directories(checksum):
        if folder.parent.name != job.job_id:
            continue
        output = folder.with_name(
            folder.name.replace("generation-input-", "generation-output-", 1)
        )
        database = state_path(output)
        if database.is_file():
            lines.update(recorded_line_ids(database))

    partial: list[StoryAudioRow] = []
    matches = _matching_lines(content, lines)
    for item in content.selections:
        count = len(matches.get(item.selection_id, ()))
        if count:
            partial.append(
                (
                    item.selection_id,
                    item.original_audio_lines,
                    count,
                    0,
                    0,
                    item.line_count - item.speakable_lines,
                    max(0, item.generation_lines - count),
                    False,
                )
            )
    store.catalog.save_story_audio(checksum, job.job_id, job.job_id, partial)


def record_interruption(
    store: PregenerationJobStore, content: GameContent, job: PregenerationJob
) -> None:
    try:
        _save_progress(store, content, job)
    except OSError, RuntimeError, ValueError:
        logging.getLogger(__name__).exception(
            "Unable to record interrupted generation progress"
        )


@dataclass
class StoryAudioIndex:
    entries: dict[str, StoryAudioState] = field(default_factory=dict)
    manifests: dict[str, list[Path]] = field(default_factory=dict)
    pending_jobs: list[StoryJob] = field(default_factory=list)
    pending_active: Path | None = None
    sources: set[str] = field(default_factory=set)

    @classmethod
    def read(
        cls,
        content: GameContent,
        store: PregenerationJobStore,
        jobs: tuple[StoryJob, ...],
        active: str | None,
    ) -> StoryAudioIndex:
        index = cls()
        selections = {item.selection_id: item for item in content.selections}
        active_key = _source(store, Path(active)) if active else None
        for row in store.catalog.story_audio(content.catalog_story_index_sha256):
            source, owner, key = row["source"], row["job_id"], row["story_id"]
            index.sources.add(source)
            if key not in selections or (owner is None and source != active_key):
                continue
            path = None if source == owner else store.root / source
            coverage = StoryAudioCoverage(
                selections[key].title,
                path,
                row["original"],
                row["generated"],
                row["live"],
                row["omitted"],
                row["non_spoken"],
                row["missing"],
                bool(row["prepared_narrator"]),
            )
            previous, playing, _ = index.entries.get(key, (None, None, None))
            if source == active_key:
                playing = coverage
            if path and not coverage.missing:
                index.manifests.setdefault(key, []).append(path)
                previous = coverage
            elif previous is None or (
                (not previous.manifest or previous.missing)
                and coverage.generated >= previous.generated
            ):
                previous = coverage
            index.entries[key] = (previous, playing, None)
        index.pending_jobs = [
            job
            for job in jobs
            if job.status != "cleared" and job.job_id not in index.sources
        ]
        if active and active_key not in index.sources:
            # Paths inside this catalogue belong to their job, never to an
            # independent external import that could survive its owner's cleanup.
            if active_key and Path(active_key).is_absolute():
                index.pending_active = Path(active)
        return index

    def migrate(
        self, content: GameContent, store: PregenerationJobStore, cancel: Event
    ) -> dict[str, Exception]:
        """Run once for pre-index packs or interrupted generation, independently of selection."""
        checksum = content.catalog_story_index_sha256
        errors: dict[str, Exception] = {}
        for job in self.pending_jobs:
            if cancel.is_set():
                return {}
            try:
                packs = store.published_packs(store.load(job.job_id))
                incomplete = False
                for path in sorted(packs, key=lambda p: p.stat().st_mtime_ns):
                    source = _source(store, path)
                    if source in self.sources:
                        continue
                    if cancel.is_set():
                        return {}
                    try:
                        result = load_saved_pack(path)
                        reviewed = _reviewed_lines(
                            result, store.directory_for(job.job_id)
                        )
                        rows = _pack_rows(content, result, reviewed)
                    except (OSError, RuntimeError, ValueError) as error:
                        incomplete = True
                        errors.update(dict.fromkeys(job.selected_story_ids, error))
                        continue
                    if cancel.is_set():
                        return {}
                    store.catalog.save_story_audio(checksum, source, job.job_id, rows)
                if incomplete:
                    continue
                if packs:
                    store.catalog.save_story_audio(checksum, job.job_id, job.job_id, [])
                elif not cancel.is_set():
                    _save_progress(store, content, job)
            except PreparationCatalogError:
                raise
            except (OSError, RuntimeError, ValueError) as error:
                errors.update(dict.fromkeys(job.selected_story_ids, error))
        if self.pending_active and not cancel.is_set():
            self._import_active(content, store, cancel)
        return errors

    def _import_active(
        self, content: GameContent, store: PregenerationJobStore, cancel: Event
    ) -> None:
        assert self.pending_active
        imported = import_game_pack(self.pending_active)
        story = load_verified_story_index_document(
            imported.story_index, imported.pack.story_index.sha256
        )
        lines = {record.line_id for record in story.records}
        ids = tuple(_matching_lines(content, lines))
        inspector = StoryAudioInspector(
            content, store, cancel_event=cancel, selection_ids=ids
        )
        rows: list[StoryAudioRow] = []
        for key in ids:
            coverage = inspector.inspect(key, imported_pack=imported)
            rows.append(
                (
                    key,
                    coverage.original,
                    coverage.generated,
                    coverage.live,
                    coverage.omitted,
                    coverage.non_spoken,
                    coverage.missing,
                    coverage.has_prepared_narrator,
                )
            )
        if not cancel.is_set():
            store.catalog.save_story_audio(
                content.catalog_story_index_sha256,
                _source(store, self.pending_active),
                None,
                rows,
            )
