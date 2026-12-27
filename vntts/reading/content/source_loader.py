"""Admit recording sources from validated packs or live generation progress."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from vntts.current_voice import RecordedReferenceSources
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.generation_database import require_registered_output
from vntts.reading.content import story_index
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.discovery_cache import DiscoveryCache
from vntts.reading.content.pack import read_pack
from vntts.reading.content.recordings import PreparedAudioSource
from vntts.reading.content.snapshot import PreparedAudioSnapshot
from vntts.reading.sequence.cursor import LiveSequencePlanError


class SourceLoader:
    """Collect independently playable sources, keyed by their recording manifest."""

    def __init__(
        self,
        previous: PreparedAudioSnapshot,
        cache: DiscoveryCache,
        *,
        catalog_root: Path | None,
        warn: Callable[[str], object],
    ) -> None:
        self.cache = cache
        self.warn = warn
        self._catalog_root = catalog_root
        self.sources: dict[Path, PreparedAudioSource] = {}
        self.pack_catalogs: list[ReadingCatalog] = []
        self._prior_catalogs = {
            catalog.pack_manifest: catalog
            for catalog in previous.catalogs
            if catalog.pack_manifest is not None
        }
        self._prior_sources = {
            source.library.manifest_path: source for source in previous.sources
        }
        self._prior_packs = {
            source.pack_manifest: source
            for source in previous.sources
            if source.pack_manifest is not None
        }

    def add_pack(
        self,
        path: Path,
        *,
        game: str = "",
        fallback_name: str | None = None,
        content_hash: str = "",
        catalog_story_index: Path | None = None,
        explicit: bool = False,
    ) -> None:
        self.cache.admit(path)
        old_catalog = self._prior_catalogs.get(path) if explicit else None
        if old_catalog is not None and self.cache.reusable(
            old_catalog.metadata_paths, old_catalog.store
        ):
            self.pack_catalogs.append(old_catalog)
            self.cache.admit(*old_catalog.metadata_paths)
            return
        old = self._prior_packs.get(path)
        if (
            old is not None
            and old.catalog_story_index == catalog_story_index
            and game == old.job_game_id
            and (not content_hash or content_hash == old.content_sha256)
            and self.cache.reusable(old.metadata_paths, old.store)
        ):
            self.sources[old.library.manifest_path] = old
            self.cache.admit(*old.metadata_paths)
            return
        pack = read_pack(
            path,
            expected_game=game,
            explicit=explicit,
            warn=self.warn,
            fallback_name=fallback_name,
        )
        if pack is None:
            return
        if pack.generated_manifest is None:
            # The selected pack owns dialogue even without generated recordings.
            paths = self.cache.admit_components(
                pack.story_index, path, pack.voice_manifest
            )
            root = self._catalog_root
            catalog = story_index.open_reading_catalog(
                pack.story_index,
                game_id=pack.game_id or None,
                audio_root=root / pack.game_id
                if root is not None and pack.game_id
                else None,
            )
            if catalog.revision.source_sha256 != pack.story_sha256:
                raise ValueError("Prepared story checksum changed")
            self.pack_catalogs.append(
                replace(catalog, pack_manifest=path, metadata_paths=paths)
            )
            return
        # A selected pack may share a generated component with a different
        # manifest. The selected story and voice bindings take precedence.
        if prior := self.sources.get(pack.generated_manifest):
            if not explicit or (
                prior.pack_manifest and prior.pack_manifest.resolve() == path.resolve()
            ):
                return
        self.add_source(
            pack.story_index,
            pack.generated_manifest,
            game=game,
            pack_game=pack.game_id,
            content_hash=content_hash,
            story_hash=pack.story_sha256,
            pack_manifest=path,
            catalog_story_index=catalog_story_index,
            voice_manifest=pack.voice_manifest,
            voice_manifest_sha256=pack.voice_sha256,
            live_sequence_plan=pack.sequence,
            live_sequence_sha256=pack.sequence_sha256,
        )

    def add_source(
        self,
        story: Path,
        manifest: Path,
        *,
        game: str = "",
        pack_game: str | None = None,
        content_hash: str = "",
        story_hash: str | None = None,
        queue_hash: str | None = None,
        pack_manifest: Path | None = None,
        catalog_story_index: Path | None = None,
        voice_manifest: Path | None = None,
        voice_manifest_sha256: str | None = None,
        live_sequence_plan: Path | None = None,
        live_sequence_sha256: str | None = None,
    ) -> None:
        manifest = manifest.absolute()
        cache = self.cache
        if pack_manifest is None:
            cache.watch(manifest)
            if live_sequence_plan is not None:
                cache.watch(live_sequence_plan)
        metadata_paths = cache.admit_components(
            story, pack_manifest, manifest, voice_manifest, live_sequence_plan
        )
        if manifest.suffix == ".sqlite3":
            require_registered_output(manifest.parent)
        old = self._prior_sources.get(manifest.resolve())
        # Progress can change while its story remains reusable.
        same_story = (
            old is not None
            and old.story_index == story
            and old.pack_manifest == pack_manifest
            and old.job_game_id == game
            and (pack_game is None or old.game_id == pack_game)
            and (not content_hash or old.content_sha256 == content_hash)
            and (story_hash is None or old.story_sha256 == story_hash)
        )
        if (
            old is not None
            and same_story
            and old.catalog_story_index == catalog_story_index
            and old.voice_manifest == voice_manifest
            and old.voice_manifest_sha256 == voice_manifest_sha256
            and cache.reusable(old.metadata_paths, old.store)
            and (
                live_sequence_plan is None
                or pack_manifest is not None
                or cache.unchanged(live_sequence_plan)
            )
            and (pack_manifest is not None or cache.unchanged(manifest))
            and (
                queue_hash is None
                or old.library.index.metadata.get("source_queue_sha256") == queue_hash
            )
        ):
            self.sources[manifest] = old
            return
        if old is not None and same_story and cache.reusable_story(story, old.store):
            actual_hash = old.story_sha256
            store = old.store
            canonical_game = old.game_id
            game_name = old.game_name
            voice_roles = old.voice_roles
        else:
            catalog = cache.admit_story(story, pack_game or game, story_hash)
            actual_hash = catalog.revision.source_sha256
            canonical_game = catalog.game_id
            game_name = catalog.game_name
            store = catalog.store
            voice_roles = {}
        if story_hash is not None and actual_hash != story_hash:
            raise ValueError("Prepared story checksum changed")
        if canonical_game and game and canonical_game != game:
            raise ValueError("Prepared story game identity changed")
        library = (
            old.library
            if old is not None
            and old.pack_manifest == pack_manifest
            and cache.component_unchanged(manifest)
            else GeneratedAudioLibrary.load_optional(
                manifest, warn=self.warn, follow_updates=pack_manifest is None
            )
        )
        if library is None:
            return
        reference_sources = None
        if voice_manifest is not None:
            if (
                old is not None
                and old.voice_manifest == voice_manifest
                and old.voice_manifest_sha256 == voice_manifest_sha256
                and cache.component_unchanged(voice_manifest)
            ):
                reference_sources = old.reference_sources
            elif voice_manifest_sha256 is not None:
                reference_sources = RecordedReferenceSources.capture(
                    voice_manifest, voice_manifest_sha256
                )
        if (
            queue_hash is not None
            and library.index.metadata.get("source_queue_sha256") != queue_hash
        ):
            raise ValueError("Prepared progress queue identity changed")
        if not store.contains_texts(
            (entry.line_id, entry.text_sha256) for entry in library.iter_entries()
        ):
            raise ValueError("Prepared audio does not belong to its story")
        context_plan = None
        if live_sequence_plan is not None and live_sequence_plan.is_file():
            try:
                context_plan = cache.sequence(
                    canonical_game or game,
                    story,
                    actual_hash,
                    live_sequence_plan,
                    live_sequence_sha256,
                )
            except (OSError, ValueError, LiveSequencePlanError) as error:
                self.warn(f"Prepared dialogue context ignored: {error}")
        self.sources[manifest] = PreparedAudioSource(
            game_id=canonical_game,
            job_game_id=game,
            content_sha256=content_hash or str(actual_hash),
            story_index=story,
            store=store,
            library=library,
            game_name=game_name,
            pack_manifest=pack_manifest,
            catalog_story_index=catalog_story_index,
            voice_manifest=voice_manifest,
            voice_manifest_sha256=voice_manifest_sha256,
            voice_roles=voice_roles,
            story_sha256=actual_hash,
            reference_sources=reference_sources,
            context_plan=context_plan,
            metadata_paths=metadata_paths,
        )
