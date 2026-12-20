"""File observations and verified dialogue shared during one discovery pass."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

from vntts import path_safety
from vntts.content_revision import source_signature
from vntts.dialogue_search import DialogueStore, MemoryDialogueStore
from vntts.document_identity import sha256_file
from vntts.reading.content import snapshot, story_index
from vntts.reading.content.catalog import ReadingCatalog
from vntts.reading.content.original_speech import read_source_audio_evidence_bytes
from vntts.reading.content.story_source import has_selection_origin
from vntts.reading.sequence.cursor import LiveSequencePlan, load_live_sequence_snapshot
from vntts.story_catalog import StoryCatalogError


class DiscoveryCache:
    """Track dynamic progress separately from metadata frozen until the next setup."""

    def __init__(
        self, previous: snapshot.PreparedAudioSnapshot, *, revalidate: bool
    ) -> None:
        self._revalidate = revalidate
        self._previous = dict((*previous.watched_paths, *previous.metadata_signatures))
        self._observed: dict[Path, snapshot.PathSignature] = {}
        self._watched: set[Path] = set()
        self._directories: dict[Path, snapshot.PathSignature] = {}
        self._admitted: dict[Path, snapshot.PathSignature] = {}
        self._stories: dict[tuple[str, str, str], ReadingCatalog] = {}
        self._plans: dict[tuple[str, str, str], LiveSequencePlan] = {}

    def _observe(self, path: Path) -> snapshot.PathSignature:
        if path not in self._observed:
            self._observed[path] = snapshot.path_signature(path)
        return self._observed[path]

    def watch(self, *paths: Path) -> None:
        self._watched.update(paths)

    def watch_directory(self, path: Path) -> None:
        # Stamp the directory before enumerating it so a concurrent import is visible.
        self._directories[path] = snapshot.path_signature(path)

    def watched_paths(self) -> snapshot.Signatures:
        paths = self._directories.copy()
        paths.update((path, self._observe(path)) for path in self._watched)
        return tuple(sorted(paths.items()))

    def metadata_signatures(self) -> snapshot.Signatures:
        return tuple(sorted(self._admitted.items()))

    def admit(self, *paths: Path) -> None:
        for path in paths:
            if (
                not self._revalidate
                and path not in self._watched
                and path in self._previous
            ):
                self._admitted[path] = self._previous[path]
            else:
                self._admitted[path] = self._observe(path)

    def admit_components(
        self, story: Path, pack_manifest: Path | None, *components: Path | None
    ) -> tuple[Path, ...]:
        paths = {story, story.with_name("source-audio-semantic-evidence.json")}
        paths.update(path for path in (pack_manifest, *components) if path is not None)
        # A replaced parent may turn an admitted component into a link while
        # preserving the target file's metadata.
        paths.update(path.parent for path in tuple(paths))
        if pack_manifest is not None:
            root = pack_manifest.parent.resolve()
            for path in tuple(paths):
                if path.is_relative_to(root):
                    paths.update(
                        parent for parent in path.parents if parent.is_relative_to(root)
                    )
        self.admit(*paths)
        return tuple(sorted(paths))

    def unchanged(self, path: Path) -> bool:
        return path in self._previous and self._observe(path) == self._previous[path]

    def component_unchanged(self, path: Path) -> bool:
        return self.unchanged(path) and self.unchanged(path.parent)

    def reusable(
        self, metadata_paths: tuple[Path, ...], dialogue: DialogueStore
    ) -> bool:
        if self._revalidate and (
            not metadata_paths
            or not all(self.unchanged(path) for path in metadata_paths)
        ):
            return False
        try:
            dialogue.ensure_open()
            return True
        except StoryCatalogError:
            return False

    def reusable_story(self, story: Path, dialogue: DialogueStore) -> bool:
        return self.reusable(
            (
                story,
                story.parent,
                story.with_name("source-audio-semantic-evidence.json"),
            ),
            dialogue,
        )

    def admit_story(
        self, path: Path, game: str, expected_hash: str | None
    ) -> ReadingCatalog:
        if expected_hash is None:
            return story_index.open_reading_catalog(path, game_id=game or None)
        signature = source_signature(path)
        evidence = path.with_name("source-audio-semantic-evidence.json")
        evidence_signature = snapshot.path_signature(evidence)
        evidence_payload = read_source_audio_evidence_bytes(path)
        key = game, expected_hash, hashlib.sha256(evidence_payload).hexdigest()
        catalog = self._stories.get(key)
        if catalog is None:
            catalog = story_index.open_reading_catalog(path, game_id=game or None)
            # Indexed owners and selected snapshots need path-specific admission.
            if not isinstance(
                catalog.store, MemoryDialogueStore
            ) or has_selection_origin(path):
                return catalog
            actual_hash = catalog.revision.source_sha256
        else:
            # The manifest digest is only a lookup hint until this copy is verified.
            actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ValueError("Prepared story checksum changed")
        if (
            source_signature(path) != signature
            or snapshot.path_signature(evidence) != evidence_signature
        ):
            raise ValueError("Prepared story changed during admission")
        self._stories[key] = catalog
        return catalog

    def sequence(
        self,
        game_id: str,
        story: Path,
        story_sha256: str | None,
        plan: Path,
        plan_sha256: str | None,
    ) -> LiveSequencePlan:
        sequence_payload = path_safety.read_regular_bytes(plan)
        story_payload = path_safety.read_regular_bytes(story)
        story_digest = hashlib.sha256(story_payload).hexdigest()
        sequence_digest = hashlib.sha256(sequence_payload).hexdigest()
        if (
            plan_sha256 is not None and sequence_digest != plan_sha256
        ) or story_digest != story_sha256:
            raise ValueError("Prepared dialogue context checksum changed")
        key = game_id, story_digest, sequence_digest
        cached = self._plans.get(key)
        if cached is not None:
            return replace(cached, path=plan, story_index_path=story)
        result = load_live_sequence_snapshot(
            plan, story, sequence_payload, story_payload
        )
        self._plans[key] = result
        return result
