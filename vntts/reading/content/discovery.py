"""Discover Reading content in known locations without scanning archived audio."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from vntts_artifacts.generated_audio import GeneratedAudioManifestError
from vntts_artifacts.story_index import StoryIndexError

from vntts.application_directories import get_local_data_directory
from vntts.document_identity import is_lowercase_sha256
from vntts.games import reverse1999
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.generation_database import state_path as generation_state_path
from vntts.path_safety import open_regular_text
from vntts.prepared_audio import PregenerationSetupError
from vntts.prepared_audio.catalog import PreparationCatalogError
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.content import story_index as stories
from vntts.reading.content.catalog import CatalogBindings, DialogueScope, ReadingCatalog
from vntts.reading.content.discovery_cache import DiscoveryCache
from vntts.reading.content.recordings import PreparedAudioSource
from vntts.reading.content.snapshot import (
    PreparedAudioSnapshot,
    matches_title,
    name_key,
)
from vntts.reading.content.source_loader import SourceLoader


def _component_path(raw: str | Path) -> Path:
    # Normalize directory aliases without following a link in the file itself.
    path = Path(raw).expanduser()
    return path.parent.resolve() / path.name


def discover_prepared_audio(
    store: PreparedAudioStore | None = None,
    *,
    game_pack: str | Path | None = None,
    story_index: str | Path | None = None,
    generated_audio_manifest: str | Path | None = None,
    warn: Callable[[str], object] | None = None,
    previous: PreparedAudioSnapshot | None = None,
    catalog_root: Path | None = None,
    game_window_title: str | None = None,
    revalidate_previous: bool = False,
) -> PreparedAudioSnapshot:
    """Capture known pack/progress metadata once; never recurse or read WAVs."""
    warn = warn or (lambda _message: None)
    root = catalog_root or (
        store.root.parent.parent / "game-content" if store else None
    )
    previous = previous or PreparedAudioSnapshot()
    cache = DiscoveryCache(previous, revalidate=revalidate_previous)
    loader = SourceLoader(previous, cache, catalog_root=root, warn=warn)
    if store is not None:
        with _report_invalid(warn):
            _discover_archive(store, loader)
    pack = Path(game_pack).expanduser().absolute() if game_pack else None
    if pack is not None:
        with _report_invalid(warn):
            loader.add_pack(pack, explicit=True)
    configured = _component_path(story_index) if story_index else None
    if configured is not None and generated_audio_manifest:
        manifest = _component_path(generated_audio_manifest)
        if manifest not in loader.sources:
            with _report_invalid(warn):
                loader.add_source(configured, manifest)

    catalogs = _discover_catalogs(
        root,
        loader,
        previous,
        configured=configured,
        pack=pack,
        title=game_window_title if not (game_pack or story_index) else None,
    )
    return PreparedAudioSnapshot(
        sources=tuple(loader.sources.values()),
        watched_paths=cache.watched_paths(),
        catalogs=catalogs,
        metadata_signatures=cache.metadata_signatures(),
    )


@contextmanager
def _report_invalid(warn: Callable[[str], object]) -> Iterator[None]:
    """One unavailable archive entry must not hide the rest of the library."""
    try:
        yield
    except (
        OSError,
        UnicodeError,
        ValueError,
        GeneratedAudioManifestError,
        StoryIndexError,
        PreparationCatalogError,
        PregenerationSetupError,
    ) as error:
        warn(f"Prepared audio discovery ignored: {error}")


def _job_story_index(job: Mapping[str, object]) -> Path:
    return _component_path(str(job["source_story_index"] or job["story_index"]))


def _discover_archive(store: PreparedAudioStore, loader: SourceLoader) -> None:
    cache = loader.cache
    database = store.catalog.path
    cache.watch(database, database.with_name(database.name + "-wal"))
    jobs = {job["job_id"]: job for job in store.catalog.playback_jobs()}
    for job in jobs.values():
        directory = store.directory_for(str(job["job_id"]))
        root = directory / "game-packs"
        if any(path.is_symlink() or path.is_junction() for path in (directory, root)):
            continue
        cache.watch_directory(root)
        for path in sorted(root.glob("pack-*/game-pack.json")):
            if path.parent.is_symlink() or path.parent.is_junction():
                continue
            with _report_invalid(loader.warn):
                loader.add_pack(
                    path,
                    game=str(job["game_id"] or ""),
                    fallback_name=str(job.get("game") or ""),
                    content_hash=str(job["catalog_story_index_sha256"]),
                    catalog_story_index=_job_story_index(job),
                )

    for directory in store.generation_input_directories():
        metadata = store.catalog.input_document(directory)
        if metadata is None:
            continue
        job_id = metadata.get("job_id")
        input_job = jobs.get(job_id) if isinstance(job_id, str) else None
        identity = metadata.get("identity")
        if input_job is None or not is_lowercase_sha256(identity):
            continue
        if directory.name != f"generation-input-{identity[:16]}":
            continue
        manifest = generation_state_path(
            directory.parent / f"generation-output-{identity[:16]}"
        )
        cache.watch(manifest)
        if (
            not manifest.is_file()
            or manifest.parent.is_symlink()
            or manifest.parent.is_junction()
        ):
            continue
        expected_game = str(input_job["game_id"] or "")
        catalog_story_index = _job_story_index(input_job)
        if not expected_game:
            games = {
                source.game_id
                for source in loader.sources.values()
                if source.catalog_story_index == catalog_story_index
                and source.content_sha256 == input_job["catalog_story_index_sha256"]
            }
            if len(games) == 1:
                expected_game = next(iter(games))
        with _report_invalid(loader.warn):
            loader.add_source(
                directory / "story-index.jsonl",
                manifest,
                game=expected_game,
                content_hash=str(input_job["catalog_story_index_sha256"]),
                story_hash=str(metadata.get("story_index_sha256")),
                queue_hash=str(metadata.get("queue_sha256")),
                live_sequence_plan=directory / "live-sequence.json",
                live_sequence_sha256=(
                    str(metadata["fish_context_plan_sha256"])
                    if metadata.get("fish_context_plan_sha256") is not None
                    else None
                ),
                catalog_story_index=catalog_story_index,
                voice_manifest=directory / "voice-manifest.json",
                voice_manifest_sha256=str(metadata.get("voice_manifest_sha256")),
            )


def _catalog_owners(
    sources: Collection[PreparedAudioSource],
) -> dict[Path, dict[str, DialogueScope | None]]:
    """A job refers to one source revision, never to future files at its path."""
    owners: dict[Path, dict[str, DialogueScope | None]] = {}
    direct: dict[Path, dict[str, DialogueScope | None]] = {}
    for source in sources:
        for bindings, path, digest in (
            (direct, source.story_index, source.story_sha256),
            (owners, source.catalog_story_index, source.content_sha256),
        ):
            if path is None or digest is None:
                continue
            revisions = bindings.setdefault(path, {})
            if revisions.setdefault(digest, source.owner) != source.owner:
                revisions[digest] = None
    for path, revisions in direct.items():
        owners.setdefault(path, {}).update(revisions)
    return owners


def _catalog_matches_title(path: Path, title_key: str) -> bool:
    with open_regular_text(path, encoding="utf-8") as stream:
        header = json.loads(stream.readline())
    if not isinstance(header, dict):
        raise ValueError("Imported story metadata must be an object")
    game = header.get("game", "")
    if not isinstance(game, str):
        raise ValueError("Imported story game name must be text")
    return matches_title(game, title_key)


def _discover_catalogs(
    root: Path | None,
    loader: SourceLoader,
    previous: PreparedAudioSnapshot,
    *,
    configured: Path | None,
    pack: Path | None,
    title: str | None,
) -> tuple[ReadingCatalog, ...]:
    cache = loader.cache
    sources = loader.sources.values()
    paths = {
        source.catalog_story_index for source in sources if source.catalog_story_index
    }
    if root is not None:
        cache.watch_directory(root)
        for provider in root.glob("*"):
            if provider.is_dir():
                directory = provider / provider.name
                cache.watch_directory(directory)
                index = directory / "story-index.jsonl"
                if index.is_file():
                    paths.add(_component_path(index))
    if configured is not None:
        paths.add(configured)
    if pack is not None and paths:
        # A selected pack has priority over other catalogs of the same game.
        selected = pack.resolve()
        paths.update(
            source.story_index
            for source in sources
            if source.pack_manifest and source.pack_manifest.resolve() == selected
        )

    catalogs = list(loader.pack_catalogs)
    if not paths:
        return tuple(catalogs)
    bound_paths = {catalog.story_index.resolve() for catalog in catalogs}
    prior_catalogs = {
        catalog.story_index: catalog
        for catalog in previous.catalogs
        if catalog.pack_manifest is None
    }
    owners = _catalog_owners(sources)
    direct_stories = {source.story_index for source in sources}
    installed = {
        index.resolve()
        for index in reverse_catalog.index_paths(
            root or get_local_data_directory() / "game-content", os.environ
        )
    }
    window = name_key(title) if title else None
    for path in sorted(paths):
        path = path.absolute()
        with _report_invalid(loader.warn):
            if path in bound_paths:
                continue
            old = prior_catalogs.get(path)
            cache.admit(
                path, path.with_name("source-audio-semantic-evidence.json"), path.parent
            )
            bindings = CatalogBindings(
                provider_id=reverse1999.GAME_ID
                if path in installed
                else "local-story-index",
                standalone=pack is None and path == configured,
                revisions=owners.get(path, {}),
            )
            match_title = window if path not in direct_stories else None
            if (
                old is not None
                and bindings == old.bindings
                and cache.reusable_story(path, old.store)
            ):
                if match_title is None or matches_title(old.game_name, match_title):
                    catalogs.append(old)
                continue
            if match_title is not None and not _catalog_matches_title(
                path, match_title
            ):
                continue
            catalog = stories.open_reading_catalog(path, bindings=bindings)
            owner = bindings.revisions.get(catalog.revision.source_sha256)
            if catalog.game_id or path == configured or isinstance(owner, tuple):
                audio_root = (
                    root / catalog.game_id
                    if root is not None and catalog.game_id
                    else None
                )
                catalogs.append(replace(catalog, audio_root=audio_root))
    return tuple(catalogs)
