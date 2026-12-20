import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vntts_artifacts import write_story_index_document
from vntts_artifacts.game_pack import write_game_pack
from vntts_artifacts.story_index import load_story_index_document

from tests.story_fixtures import (
    write_story_index,
    write_synthetic_game_pack,
)
from tests.symlink_support import symlink_or_skip
from vntts.dialogue_search import IndexedDialogueStore, MemoryDialogueStore
from vntts.games.reverse1999 import catalog as reverse_catalog
from vntts.pregeneration.jobs.setup import (
    PregenerationJob,
    PregenerationJobStore,
    _cached_story_index,
    discover_game_content,
    estimate_preparation,
)
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_index import inspect_story_index, open_reading_catalog
from vntts.reading.content.story_selections import story_selections
from vntts.reading.content.story_source import (
    cached_story_index_document,
    load_verified_story_index_document,
)
from vntts.settings import AppSettings
from vntts.versioned_json import write_versioned_json


class PregenerationSetupTest(unittest.TestCase):
    def test_removing_game_support_cannot_reuse_cached_original_speech(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.get_local_data_directory",
                    return_value=root,
                ),
            ):
                admitted = inspect_story_index(source)
                settings = AppSettings(story_index=str(source))
                self.assertTrue(discover_game_content(settings, environment={}).content)
                with patch.dict("sys.modules", {"r1999extractor": None}):
                    with self.assertRaisesRegex(
                        PregenerationSetupError, "Reverse: 1999"
                    ):
                        open_reading_catalog(source)
                    discovery = discover_game_content(settings, environment={})
                    self.assertNotIn(
                        source, [item.story_index for item in discovery.content]
                    )
                    self.assertIn("Reverse: 1999", " ".join(discovery.errors))
                self.assertEqual(inspect_story_index(source).game_id, admitted.game_id)

    def test_canonical_identity_roundtrips_through_jobs_and_selected_content(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            story = load_story_index_document(source)
            write_story_index_document(
                source,
                story.metadata | {"game_id": "custom-import"},
                [record.to_record() for record in story.records],
            )
            content = inspect_story_index(source)
            self.assertEqual(content.provider_id, "local-story-index")
            self.assertEqual(content.game_id, "custom-import")
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("main-1",))
            self.assertEqual(store.load(job.job_id).game_id, "custom-import")
            selected = store.selected_content(job)
            self.assertEqual(selected.game_id, "custom-import")
            self.assertEqual(
                store.create_or_resume(selected, ("main-1",)).game_id, "custom-import"
            )
            with self.assertRaisesRegex(
                PregenerationSetupError, "canonical game identity conflicts"
            ):
                store.create_or_resume(replace(content, game_id="foreign"), ("main-1",))

    def test_legacy_adapter_job_resumes_without_changing_its_source_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            content = inspect_story_index(source, provider_id="reverse1999")
            source_store = PregenerationJobStore(root / "source-jobs")
            job = source_store.create_or_resume(content, ("main-1",))
            store = PregenerationJobStore(root / "jobs")
            document = job.to_document()
            document.pop("game_id")
            store.catalog.save_job(document)
            legacy = store.load(job.job_id)
            self.assertIsNone(legacy.game_id)
            before = source.read_bytes()
            resumed = store.create_or_resume(content, ("main-1",))
            self.assertEqual(resumed.game_id, "reverse1999")
            self.assertEqual(resumed.job_id, legacy.job_id)
            self.assertEqual(resumed.story_index_sha256, legacy.story_index_sha256)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(store.selected_content(legacy).game_id, "reverse1999")

    def test_catalog_cache_keeps_adapter_provenance_out_of_generic_imports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=root / "catalog.sqlite3",
                ),
            ):
                adapter = inspect_story_index(source, provider_id="reverse1999")
                cached_story_index_document.cache_clear()
                with patch(
                    "vntts.reading.content.story_source.cached_story_index_document",
                    side_effect=AssertionError("cached catalog was parsed"),
                ):
                    generic = inspect_story_index(source)
            self.assertEqual(adapter.game_id, "reverse1999")
            self.assertIsNone(generic.game_id)
            self.assertEqual(generic.game, "Reverse: 1999")

    def test_explicit_identity_survives_the_catalog_cache_and_conflicts_with_adapter(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            story = load_story_index_document(source)
            write_story_index_document(
                source,
                story.metadata | {"game_id": "foreign-game"},
                [record.to_record() for record in story.records],
            )
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=root / "catalog.sqlite3",
                ),
            ):
                first = inspect_story_index(source)
                cached_story_index_document.cache_clear()
                second = inspect_story_index(source)
                self.assertEqual(first.game_id, "foreign-game")
                self.assertEqual(second.game_id, "foreign-game")
                with self.assertRaisesRegex(
                    PregenerationSetupError, "identity conflicts"
                ):
                    inspect_story_index(source, provider_id="reverse1999")

    def test_discovery_preserves_the_configured_source_pack_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, *_ = write_synthetic_game_pack(root / "pack")
            source = manifest.parent / "story-index.jsonl"
            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=root / "appdata",
            ):
                discovery = discover_game_content(
                    AppSettings(story_index=str(source), game_pack=str(manifest)),
                    environment={"R1999_EXTRACTOR_DATA": str(root / "unused")},
                )
            self.assertEqual(discovery.errors, ())
            self.assertEqual(len(discovery.content), 1)
            self.assertEqual(discovery.content[0].game_id, "synthetic-game")
            self.assertEqual(discovery.content[0].game, "Synthetic Game")

    @staticmethod
    def _pack_with_original_and_side_dialogue(root):
        manifest, original_id, *_ = write_synthetic_game_pack(
            root / "pack", include_generated=False
        )
        source = manifest.with_name("story-index.jsonl")
        story = load_story_index_document(source)
        main_line = story.records[0].to_record() | {
            "collection_kind": "main_story",
            "source_audio_status": "available",
            "source_audio_id": "123",
        }
        side_id = "synthetic:chapter-1:line-8"
        side_line = main_line | {
            "line_id": side_id,
            "sequence": 8,
            "speaker": "Narrator",
            "collection_kind": "character_story",
            "source_audio_id": "456",
        }
        write_story_index_document(source, story.metadata, [main_line, side_line])
        write_game_pack(
            manifest,
            {
                "game": {"id": "reverse1999", "version": "1.0"},
                "producers": [{"name": "synthetic-extractor", "version": "1.0"}],
                "created_at": "2026-08-16T12:05:00Z",
            },
            {
                "story_index": source,
                "voice_manifest": manifest.with_name("voice-manifest.json"),
            },
        )
        return manifest, original_id, side_id

    def test_pack_only_game_identity_applies_to_original_audio(self):
        for persistent, pack_first in product((False, True), repeat=2):
            with (
                self.subTest(persistent=persistent, pack_first=pack_first),
                TemporaryDirectory() as directory,
            ):
                self._check_pack_and_standalone(
                    Path(directory).resolve(), persistent, pack_first
                )

    def _check_pack_and_standalone(self, root, persistent, pack_first):
        manifest, original_id, side_id = self._pack_with_original_and_side_dialogue(
            root
        )
        source = manifest.with_name("story-index.jsonl")
        source_bytes = source.read_bytes()
        environment = {"R1999_EXTRACTOR_DATA": str(root / "extractor")}
        store = PregenerationJobStore(root / "jobs")
        jobs = []
        with (
            patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=root / "data",
            ),
            patch(
                "vntts.reading.content.story_cache.get_local_data_directory",
                return_value=root / "data",
            ),
            patch(
                "vntts.reading.content.story_cache.story_catalog_minimum_bytes",
                0 if persistent else 10**9,
            ),
        ):
            for use_pack in (pack_first, not pack_first):
                settings = AppSettings(
                    story_index=str(source),
                    game_pack=str(manifest) if use_pack else None,
                )
                game_id = "reverse1999" if use_pack else None
                original_ids = (original_id,) if use_pack else ()
                discovery = discover_game_content(settings, environment=environment)
                self.assertEqual(discovery.errors, ())
                (content,) = discovery.content
                self.assertEqual(content.game_id, game_id)
                self.assertEqual(content.game, "Synthetic Game")
                (selection,) = content.selections
                self.assertEqual(tuple(selection.line_ids), (original_id, side_id))
                selection_ids = (selection.selection_id,)
                estimate = estimate_preparation(content, selection_ids)
                self.assertEqual(estimate.original_audio_lines, len(original_ids))
                self.assertEqual(estimate.generation_lines, 2 - len(original_ids))

                reading = open_reading_catalog(source, game_id=game_id)
                try:
                    self.assertIsInstance(
                        reading.store,
                        IndexedDialogueStore if persistent else MemoryDialogueStore,
                    )
                    self.assertEqual(reading.game_id, game_id or "")
                    self.assertEqual(
                        tuple(
                            row.line_id for row in reading.store.iter_original_rows()
                        ),
                        original_ids,
                    )
                    self.assertEqual(
                        reading.by_line_id[original_id].has_original_speech,
                        use_pack,
                    )
                    self.assertFalse(reading.by_line_id[side_id].has_original_speech)
                finally:
                    if isinstance(reading.store, IndexedDialogueStore):
                        reading.store.catalog.close()

                job = store.create_or_resume(content, selection_ids)
                self.assertTrue(
                    all(
                        saved.game_id == game_id
                        for saved in store.jobs_for_content(content)
                    )
                )
                self.assertEqual(job.game_id, game_id)
                self.assertEqual(job.estimate, estimate)
                selected = store.selected_content(job)
                self.assertEqual(selected.game_id, game_id)
                self.assertEqual(selected.catalog_story_index, source)
                self.assertEqual(
                    estimate_preparation(selected, selection_ids), estimate
                )
                selected_job = store.create_or_resume(selected, selection_ids)
                self.assertEqual(selected_job.game_id, game_id)
                self.assertEqual(selected_job.estimate, estimate)
                self.assertEqual(selected_job.selected_line_ids, (original_id, side_id))
                jobs.extend((job, selected_job))
        for job in jobs:
            self.assertEqual(store.load(job.job_id), job)
        self.assertEqual(source.read_bytes(), source_bytes)

    def test_preexisting_pack_job_cannot_claim_a_standalone_index(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack, *_ = write_synthetic_game_pack(
                root / "content", pack_game_id="reverse1999", main_story_original=True
            )
            story = pack.with_name("story-index.jsonl")
            content = inspect_story_index(story)
            selected = (content.selections[0].selection_id,)
            jobs = PregenerationJobStore(root / "jobs")
            legacy = replace(
                jobs.create_or_resume(content, selected), game_id="reverse1999"
            )
            jobs.catalog.save_job(legacy.to_document())
            standalone = jobs.create_or_resume(content, selected)
            self.assertIsNone(standalone.game_id)
            self.assertEqual(jobs.latest_for_content(content), standalone)
            self.assertEqual(jobs.create_or_resume(content, selected), standalone)
            self.assertEqual(jobs.load(legacy.job_id), legacy)

    def test_invalid_canonical_metadata_is_rejected(self):
        for identity in (None, "", " padded ", 42):
            with self.subTest(identity=identity), TemporaryDirectory() as directory:
                source = write_story_index(Path(directory))
                story = load_story_index_document(source)
                write_story_index_document(
                    source,
                    story.metadata | {"game_id": identity},
                    [record.to_record() for record in story.records],
                )
                with self.assertRaisesRegex(
                    PregenerationSetupError, "identity is invalid"
                ):
                    inspect_story_index(source)

    def test_outdated_index_detector_ignores_invalid_encoding(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            path.write_bytes(b"\xff")
            self.assertFalse(reverse_catalog.is_outdated(path))

    def test_verified_story_parse_is_reused_by_checksum(self):
        with TemporaryDirectory() as temporary_directory:
            path = write_story_index(Path(temporary_directory))
            cached_story_index_document.cache_clear()
            with patch(
                "vntts.story_index_snapshot.load_story_index_document",
                wraps=load_story_index_document,
            ) as load:
                content = inspect_story_index(path)
                document = load_verified_story_index_document(
                    path, content.story_index_sha256
                )

            self.assertEqual(load.call_count, 1)
            self.assertEqual(len(document.records), 3)

    def test_large_story_catalog_summary_survives_process_cache_reset(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = write_story_index(root / "content")
            catalog = root / "cache" / "catalog.sqlite3"
            cached_story_index_document.cache_clear()
            with (
                patch(
                    "vntts.reading.content.story_cache.story_catalog_minimum_bytes", 0
                ),
                patch(
                    "vntts.reading.content.story_cache.story_catalog_path",
                    return_value=catalog,
                ),
            ):
                first = inspect_story_index(path, provider_id="first")
                cached_story_index_document.cache_clear()
                with patch(
                    "vntts.reading.content.story_source.cached_story_index_document",
                    side_effect=AssertionError("source catalog was parsed again"),
                ):
                    second = inspect_story_index(path, provider_id="second")
                self.assertIn(b"Generate me.", catalog.read_bytes())
                catalog.write_bytes(b"invalid cache")
                cached_story_index_document.cache_clear()
                rebuilt = inspect_story_index(path, provider_id="rebuilt")

            self.assertTrue(catalog.is_file())
            self.assertEqual(catalog.read_bytes(), b"invalid cache")
            self.assertEqual(first.selections, second.selections)
            self.assertEqual(first.selections, rebuilt.selections)
            self.assertEqual(second.provider_id, "second")

    def test_story_catalog_caches_follow_current_semantic_evidence(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent), TemporaryDirectory() as directory:
                root = Path(directory)
                story = write_story_index(root / "content")
                evidence = story.parent / "source-audio-semantic-evidence.json"
                payload = evidence.read_bytes()
                settings = AppSettings(story_index=str(story))
                environment = {"R1999_EXTRACTOR_DATA": str(root / "extractor")}
                _cached_story_index.cache_clear()
                self.addCleanup(_cached_story_index.cache_clear)
                with (
                    patch(
                        "vntts.pregeneration.jobs.setup.get_local_data_directory",
                        return_value=root / "data",
                    ),
                    patch(
                        "vntts.reading.content.story_cache.get_local_data_directory",
                        return_value=root / "data",
                    ),
                    patch(
                        "vntts.reading.content.story_cache.story_catalog_minimum_bytes",
                        0 if persistent else 10**9,
                    ),
                ):
                    for state, originals in (
                        ("valid", 1),
                        ("missing", 0),
                        ("corrupt", 0),
                        ("restored", 1),
                    ):
                        if state == "missing":
                            evidence.unlink()
                        elif state == "corrupt":
                            evidence.write_bytes(b"invalid evidence")
                        elif state == "restored":
                            evidence.write_bytes(payload)
                        discovered = discover_game_content(
                            settings, environment=environment
                        )
                        self.assertEqual(discovered.errors, ())
                        content = discovered.content[0]
                        direct = inspect_story_index(story)
                        for value in (content, direct):
                            self.assertEqual(
                                sum(
                                    selection.original_audio_lines
                                    for selection in value.selections
                                ),
                                originals,
                            )
                            self.assertEqual(
                                sum(
                                    selection.generation_lines
                                    for selection in value.selections
                                ),
                                3 - originals,
                            )
                    other = root / "other"
                    other.mkdir()
                    other_story = other / story.name
                    other_story.write_bytes(story.read_bytes())
                    self.assertEqual(
                        sum(
                            selection.original_audio_lines
                            for selection in inspect_story_index(other_story).selections
                        ),
                        0,
                    )

    def test_story_catalog_validates_the_evidence_bytes_it_captured(self):
        with TemporaryDirectory() as directory:
            story = write_story_index(Path(directory))
            evidence = story.parent / "source-audio-semantic-evidence.json"
            from vntts.reading.content.original_speech import (
                read_source_audio_evidence_bytes,
            )

            def capture_then_replace(path):
                captured = read_source_audio_evidence_bytes(path)
                evidence.write_bytes(b"replacement after acquisition")
                return captured

            with patch(
                "vntts.reading.content.story_index.read_source_audio_evidence_bytes",
                side_effect=capture_then_replace,
            ):
                captured = inspect_story_index(story)
            current = inspect_story_index(story)
            self.assertEqual(
                sum(
                    selection.original_audio_lines for selection in captured.selections
                ),
                1,
            )
            self.assertEqual(
                sum(selection.original_audio_lines for selection in current.selections),
                0,
            )

    def test_discovery_retries_evidence_changed_during_a_cache_miss(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            story = write_story_index(root / "content")
            evidence = story.parent / "source-audio-semantic-evidence.json"
            payload = evidence.read_bytes()
            from vntts.reading.content.original_speech import (
                read_source_audio_evidence_bytes,
            )

            captures = 0

            def capture_then_remove(path):
                nonlocal captures
                captures += 1
                captured = read_source_audio_evidence_bytes(path)
                if captures == 1:
                    evidence.unlink()
                return captured

            settings = AppSettings(story_index=str(story))
            environment = {"R1999_EXTRACTOR_DATA": str(root / "extractor")}
            _cached_story_index.cache_clear()
            self.addCleanup(_cached_story_index.cache_clear)
            with (
                patch(
                    "vntts.pregeneration.jobs.setup.get_local_data_directory",
                    return_value=root / "data",
                ),
                patch(
                    "vntts.pregeneration.jobs.setup.read_source_audio_evidence_bytes",
                    side_effect=capture_then_remove,
                ),
            ):
                interrupted = discover_game_content(settings, environment=environment)
            self.assertEqual(interrupted.content, ())
            self.assertEqual(len(interrupted.errors), 1)
            self.assertIn("Refresh to retry", interrupted.errors[0])
            evidence.write_bytes(payload)
            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=root / "data",
            ):
                restored = discover_game_content(settings, environment=environment)
            self.assertEqual(restored.errors, ())
            self.assertEqual(
                sum(
                    selection.original_audio_lines
                    for selection in restored.content[0].selections
                ),
                1,
            )

    def test_discovery_keeps_other_content_when_a_source_disappears(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            removed = write_story_index(root / "removed")
            retained = write_story_index(root / "retained")
            from vntts.pregeneration.jobs.setup import sha256_file

            def remove_at_checksum(path):
                if path == removed:
                    path.unlink()
                return sha256_file(path)

            with (
                patch(
                    "vntts.pregeneration.jobs.setup.get_local_data_directory",
                    return_value=root / "data",
                ),
                patch(
                    "vntts.pregeneration.jobs.setup.sha256_file",
                    side_effect=remove_at_checksum,
                ),
            ):
                discovered = discover_game_content(
                    AppSettings(story_index=str(removed)),
                    extra_paths=(retained,),
                    environment={"R1999_EXTRACTOR_DATA": str(root / "extractor")},
                )
            self.assertEqual(
                tuple(content.story_index for content in discovered.content),
                (retained,),
            )
            self.assertEqual(len(discovered.errors), 1)
            self.assertIn(repr(str(removed)), discovered.errors[0])

    def test_saved_job_queries_skip_damage_and_read_current_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            story = write_story_index(root / "content")
            content = inspect_story_index(story)
            store = PregenerationJobStore(root / "jobs")
            self.assertEqual(store.jobs_for_content(content), ())
            self.assertEqual(store.source_story_indexes(), ())
            first = store.create_or_resume(content, ("main-1",))
            store.create_or_resume(content, ("rhiannon",))
            damaged = store.directory_for("d" * 24) / "job.json"
            damaged.parent.mkdir()
            damaged.write_text("invalid job", encoding="utf-8")
            self.assertEqual(len(store.jobs_for_content(content)), 2)
            self.assertEqual(store.source_story_indexes(), (story,))
            store.mark_prepared(first)
            self.assertEqual(store.latest_for_content(content).status, "prepared")
            story.unlink()
            self.assertEqual(store.source_story_indexes(), ())
            self.assertEqual(len(store.jobs_for_content(content)), 2)

    def test_selected_jobs_keep_one_complete_catalog_for_status_and_discovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = write_story_index(root / "content")
            content = inspect_story_index(source)
            store = PregenerationJobStore(root / "jobs")
            first = store.create_or_resume(
                store.selected_content(store.create_or_resume(content, ("main-1",))),
                ("main-1",),
            )
            second = store.create_or_resume(
                store.selected_content(store.create_or_resume(content, ("rhiannon",))),
                ("rhiannon",),
            )
            self.assertNotEqual(first.story_index, second.story_index)
            self.assertNotEqual(first.story_index_sha256, content.story_index_sha256)
            self.assertEqual(first.catalog_story_index, str(source))
            self.assertEqual(
                second.catalog_story_index_sha256, content.story_index_sha256
            )
            self.assertEqual(
                tuple(
                    record.line_id
                    for record in load_verified_story_index_document(
                        first.story_index, first.story_index_sha256
                    ).records
                ),
                first.selected_line_ids,
            )
            self.assertEqual(store.load(first.job_id), first)
            self.assertEqual(store.source_story_indexes(), (source,))
            store.mark_prepared(first)
            self.assertEqual(
                store.story_statuses(content),
                {"main-1": "ready", "rhiannon": "in_progress"},
            )
            selected_content = inspect_story_index(first.story_index)
            store.save_selection(selected_content, first.selected_story_ids)
            self.assertEqual(store.selection_for_content(content), ("main-1",))

    def test_catalog_job_creation_defers_snapshot_work_to_the_worker(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            with patch(
                "vntts.selected_story_snapshot.create_selected_story_snapshot",
                side_effect=AssertionError(
                    "Snapshot preparation belongs in the worker"
                ),
            ):
                job = store.create_or_resume(content, ("main-1",))
            self.assertEqual(job.story_index, str(content.story_index))
            self.assertFalse((store.root / "story-snapshots").exists())

    def test_selected_job_revalidates_origin_and_does_not_share_mutable_parse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = write_story_index(root / "content")
            content = inspect_story_index(source)
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(
                store.selected_content(store.create_or_resume(content, ("main-1",))),
                ("main-1",),
            )
            first = load_verified_story_index_document(
                job.story_index, job.story_index_sha256
            )
            first.metadata["game"] = "Forged metadata"
            second = load_verified_story_index_document(
                job.story_index, job.story_index_sha256
            )
            self.assertEqual(second.metadata["game"], content.game)
            self.assertIsNot(first, second)
            write_story_index(root / "content", generated_text="Changed source.")
            with self.assertRaisesRegex(
                (ValueError, RuntimeError), "[Cc]hang|[Ss]ource|[Oo]rigin"
            ):
                load_verified_story_index_document(
                    job.story_index, job.story_index_sha256
                )

    def test_selected_discovery_rechecks_the_origin_after_a_cache_hit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = write_story_index(root / "content")
            content = inspect_story_index(source)
            store = PregenerationJobStore(root / "jobs")
            selected = store.selected_content(
                store.create_or_resume(content, ("rhiannon",))
            )
            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=root / "app-data",
            ):
                settings = AppSettings(story_index=str(selected.story_index))
                environment = {"R1999_EXTRACTOR_DATA": str(root / "extractor")}
                first = discover_game_content(settings, environment=environment)
                self.assertEqual(len(first.content), 1)
                write_story_index(
                    root / "content", generated_text="Changed unselected line."
                )
                second = discover_game_content(settings, environment=environment)
            self.assertEqual(second.content, ())
            self.assertEqual(len(second.errors), 1)

    def test_legacy_job_source_identity_defaults_and_rejects_partial_new_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(
                store.selected_content(store.create_or_resume(content, ("main-1",))),
                ("main-1",),
            )
            document = job.to_document()
            document.pop("source_story_index")
            document.pop("source_story_index_sha256")
            legacy = PregenerationJob.from_document(document)
            self.assertEqual(legacy.catalog_story_index, legacy.story_index)
            self.assertEqual(
                legacy.catalog_story_index_sha256, legacy.story_index_sha256
            )
            for field, value in (
                ("source_story_index", str(content.story_index)),
                ("source_story_index_sha256", content.story_index_sha256),
            ):
                with (
                    self.subTest(field=field),
                    self.assertRaises(PregenerationSetupError),
                ):
                    PregenerationJob.from_document(document | {field: value})

    def test_story_records_are_grouped_in_one_pass(self):
        class CountingRecords(tuple):
            iterations = 0

            def __iter__(self):
                self.iterations += 1
                return super().__iter__()

        class Record(SimpleNamespace):
            def __init__(self, line_id, collection_id, status):
                super().__init__(
                    collection_id=collection_id,
                    line_id=line_id,
                    speakable=True,
                    source_audio_status=status,
                    voice_character=line_id,
                    speaker=line_id,
                )

            def __eq__(self, _other):
                raise AssertionError("story partitioning must not search by equality")

        collections = tuple(
            SimpleNamespace(
                collection_id=value,
                title=value.title(),
                kind="character-story",
                order=index,
            )
            for index, value in enumerate(("first", "second"), start=1)
        )
        records = CountingRecords(
            (
                Record("original", "first", "available"),
                Record("generated", "first", "absent"),
                Record("other", "second", "absent"),
            )
        )

        selections = story_selections(
            SimpleNamespace(collections=collections, records=records)
        )

        self.assertEqual(records.iterations, 1)
        self.assertEqual(len(selections), 2)
        self.assertEqual(selections[0].original_audio_lines, 0)
        self.assertEqual(selections[0].generation_lines, 2)

    def test_legacy_chapter_records_are_grouped_in_one_pass(self):
        class CountingRecords(tuple):
            iterations = 0

            def __iter__(self):
                self.iterations += 1
                return super().__iter__()

        records = CountingRecords(
            (
                SimpleNamespace(
                    chapter="2",
                    speakable=True,
                    source_audio_status="absent",
                    voice_character="Rhiannon",
                    speaker="Rhiannon",
                    line_id="second",
                ),
                SimpleNamespace(
                    chapter="1",
                    speakable=True,
                    source_audio_status="available",
                    voice_character="Centurion",
                    speaker="Centurion",
                    line_id="first",
                ),
            )
        )

        selections = story_selections(SimpleNamespace(collections=(), records=records))

        self.assertEqual(records.iterations, 1)
        self.assertEqual(
            [(selection.selection_id, selection.line_ids) for selection in selections],
            [("chapter:1", ("first",)), ("chapter:2", ("second",))],
        )

    def test_non_contiguous_story_steps_stay_in_their_collection(self):
        collection = SimpleNamespace(
            collection_id="story",
            title="A Story",
            kind="main_story",
            order=1,
        )
        records = tuple(
            SimpleNamespace(
                chapter=chapter,
                speakable=True,
                source_audio_status="absent",
                voice_character="Ada",
                speaker="Ada",
                line_id=line_id,
                text="Line",
                collection_id="story",
            )
            for line_id, chapter in (
                ("first", "1001"),
                ("second", "1002"),
                ("third", "1001"),
            )
        )

        selections = story_selections(
            SimpleNamespace(collections=(collection,), records=records)
        )

        self.assertEqual(
            [(selection.selection_id, selection.line_ids) for selection in selections],
            [("story", ("first", "second", "third"))],
        )

    def test_story_content_reports_player_level_collection_coverage(self):
        with TemporaryDirectory() as temporary_directory:
            path = write_story_index(Path(temporary_directory))

            content = inspect_story_index(path, provider_id="reverse1999")

        self.assertEqual(content.display_name, "Reverse: 1999 3.7")
        self.assertEqual(len(content.selections), 2)
        main = content.selections[0]
        self.assertEqual(main.title, "Main Story 1")
        self.assertEqual(main.line_count, 2)
        self.assertEqual(main.original_audio_lines, 1)
        self.assertEqual(main.generation_lines, 1)
        self.assertEqual(main.speakers, ("Rhiannon",))

    def test_collection_story_steps_are_selectable_as_stages(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = root / "story-index.jsonl"
            write_story_index_document(
                path,
                {
                    "game": "Synthetic Game",
                    "language": "en",
                    "collections": [
                        {
                            "collection_id": "story",
                            "title": "A Story",
                            "kind": "main_story",
                            "order": 1,
                        }
                    ],
                },
                [
                    {
                        "record_type": "line",
                        "line_id": "stage-one",
                        "chapter": "1001",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "First stage.",
                        "kind": "dialogue",
                        "collection_id": "story",
                        "source_audio_status": "absent",
                    },
                    {
                        "record_type": "line",
                        "line_id": "stage-two",
                        "chapter": "1002",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "Second stage.",
                        "kind": "dialogue",
                        "collection_id": "story",
                        "source_audio_status": "absent",
                    },
                ],
            )
            content = inspect_story_index(path)
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("story:stage:1002",))
            selected = store.selected_content(job)
            self.assertEqual(
                tuple(selection.selection_id for selection in selected.selections),
                ("story:stage:1002",),
            )
            selected_job = store.create_or_resume(selected, job.selected_story_ids)
            resumed = store.create_or_resume(
                store.selected_content(selected_job), selected_job.selected_story_ids
            )
            self.assertEqual(resumed, selected_job)
            self.assertEqual(selected_job.selected_line_ids, ("stage-two",))

        self.assertEqual(
            [
                (selection.selection_id, selection.title, selection.line_ids)
                for selection in content.selections
            ],
            [
                ("story:stage:1001", "A Story - Episode 1", ("stage-one",)),
                ("story:stage:1002", "A Story - Episode 2", ("stage-two",)),
            ],
        )
        self.assertEqual(
            [
                (selection.parent_story_id, selection.parent_story_title)
                for selection in content.selections
            ],
            [("story", "A Story"), ("story", "A Story")],
        )
        self.assertEqual(job.selected_line_ids, ("stage-two",))

    def test_linked_episode_continuations_share_the_opening_stage_selection(self):
        for include_opening in (True, False):
            with (
                self.subTest(include_opening=include_opening),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                path = root / "story-index.jsonl"
                records = [
                    {
                        "record_type": "line",
                        "line_id": line_id,
                        "chapter": chapter,
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "A line.",
                        "collection_id": "story",
                        **(
                            {"episode_start_chapter": "315702"}
                            if chapter == "315703"
                            else {}
                        ),
                    }
                    for line_id, chapter in (
                        ("first", "315701"),
                        ("opening", "315702"),
                        ("next", "315704"),
                        ("continuation", "315703"),
                    )
                    if include_opening or chapter != "315702"
                ]
                write_story_index_document(
                    path,
                    {
                        "game": "Synthetic Game",
                        "language": "en",
                        "collections": [
                            {
                                "collection_id": "story",
                                "title": "A Story",
                                "kind": "character_story",
                                "order": 1,
                            }
                        ],
                    },
                    records,
                )
                content = inspect_story_index(path)
                chapter = "315702" if include_opening else "315703"
                selector = f"story:stage:{chapter}"
                expected_lines = (
                    ("opening", "continuation")
                    if include_opening
                    else ("continuation",)
                )
                expected_stages = [
                    ("story:stage:315701", ("first",)),
                    ("story:stage:315704", ("next",)),
                ]
                expected_stages.insert(
                    1 if include_opening else 2, (selector, expected_lines)
                )
                self.assertEqual(
                    [
                        (selection.selection_id, selection.line_ids)
                        for selection in content.selections
                    ],
                    expected_stages,
                )
                store = PregenerationJobStore(root / "jobs")
                job = store.create_or_resume(content, (selector,))
                self.assertEqual(job.selected_line_ids, expected_lines)
                selected = store.selected_content(job)
                self.assertEqual(
                    [
                        (selection.selection_id, selection.line_ids)
                        for selection in selected.selections
                    ],
                    [(selector, expected_lines)],
                )
                selected_document = load_story_index_document(selected.story_index)
                self.assertEqual(
                    tuple(record.chapter for record in selected_document.records),
                    ("315702", "315703") if include_opening else ("315703",),
                )
                resumed = store.create_or_resume(selected, (selector,))
                self.assertEqual(resumed.selected_line_ids, expected_lines)

    def test_subset_preserves_legacy_chapter_and_whole_collection_selectors(self):
        for collections, chapters, selector in (
            ([], ("1", "2"), "chapter:2"),
            (
                [
                    {
                        "collection_id": "story",
                        "title": "A Story",
                        "kind": "story",
                        "order": 1,
                    }
                ],
                ("1", "2", "1"),
                "story",
            ),
        ):
            with self.subTest(selector=selector), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "story-index.jsonl"
                write_story_index_document(
                    path,
                    {
                        "game": "Synthetic",
                        "language": "en",
                        **({"collections": collections} if collections else {}),
                    },
                    [
                        {
                            "record_type": "line",
                            "line_id": f"line-{index}",
                            "chapter": chapter,
                            "sequence": index,
                            "speaker": "Ada",
                            "text": "A line.",
                            **({"collection_id": "story"} if collections else {}),
                        }
                        for index, chapter in enumerate(chapters)
                    ],
                )
                content = inspect_story_index(path)
                store = PregenerationJobStore(root / "jobs")
                job = store.create_or_resume(content, (selector,))
                selected = store.selected_content(job)
                self.assertEqual(
                    tuple(selection.selection_id for selection in selected.selections),
                    (selector,),
                )
                selected_job = store.create_or_resume(selected, (selector,))
                self.assertEqual(selected_job.selected_line_ids, job.selected_line_ids)

    def test_discovery_reuses_unchanged_catalog_and_reloads_changed_bytes(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            path = write_story_index(root / "content")
            settings = AppSettings(story_index=str(path))
            environment = {"R1999_EXTRACTOR_DATA": str(root / "extractor")}

            with (
                patch(
                    "vntts.pregeneration.jobs.setup.get_local_data_directory",
                    return_value=root / "app-data",
                ),
                patch(
                    "vntts.pregeneration.jobs.setup.inspect_story_index",
                    wraps=inspect_story_index,
                ) as inspect,
            ):
                discover_game_content(settings, environment=environment)
                discover_game_content(settings, environment=environment)
                self.assertEqual(inspect.call_count, 1)

                write_story_index(root / "content", generated_text="Generate again.")
                discover_game_content(settings, environment=environment)

            self.assertEqual(inspect.call_count, 2)

    def test_discovery_uses_configured_app_import_and_extractor_locations(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            configured = write_story_index(root / "configured")
            app_data = root / "LocalAppData" / "VisualNovelTextToSpeech"
            app_story = (
                app_data
                / "game-content"
                / "reverse1999"
                / "reverse1999"
                / "story-index.jsonl"
            )
            app_story.parent.mkdir(parents=True)
            app_story.write_bytes(configured.read_bytes())
            extractor = root / "extractor"
            extractor_story = extractor / "reverse1999" / "story-index.jsonl"
            extractor_story.parent.mkdir(parents=True)
            extractor_story.write_bytes(configured.read_bytes())

            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=app_data,
            ):
                discovery = discover_game_content(
                    AppSettings(story_index=str(configured)),
                    environment={"R1999_EXTRACTOR_DATA": str(extractor)},
                )

        self.assertEqual(len(discovery.content), 3)
        self.assertEqual(discovery.errors, ())
        self.assertEqual(
            [value.provider_id for value in discovery.content],
            ["configured-story-index", "reverse1999", "reverse1999"],
        )

    def test_saved_path_cannot_downgrade_installed_game_provider(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            app_data = root / "app-data"
            installed = write_story_index(
                app_data / "game-content" / "reverse1999" / "reverse1999"
            )
            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=app_data,
            ):
                discovery = discover_game_content(
                    AppSettings(story_index=str(installed)),
                    environment={"R1999_EXTRACTOR_DATA": str(root / "extractor")},
                    extra_paths=(installed,),
                )

        self.assertEqual(len(discovery.content), 1)
        self.assertEqual(discovery.content[0].provider_id, "reverse1999")

    def test_discovery_rejects_outdated_reverse1999_index_before_full_parse(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story-index.jsonl"
            write_story_index_document(
                path,
                {
                    "game": "Reverse: 1999",
                    "language": "en",
                },
                [
                    {
                        "record_type": "line",
                        "line_id": "legacy:1",
                        "chapter": "1001",
                        "sequence": 1,
                        "speaker": "Rhiannon",
                        "text": "Legacy line.",
                        "kind": "dialogue",
                    }
                ],
            )
            with (
                patch("vntts.pregeneration.jobs.setup.inspect_story_index") as inspect,
                patch(
                    "vntts.pregeneration.jobs.setup.get_local_data_directory",
                    return_value=path.parent / "unused-app-data",
                ),
            ):
                discovery = discover_game_content(
                    AppSettings(story_index=str(path)),
                    environment={"R1999_EXTRACTOR_DATA": str(path.parent / "unused")},
                )

        self.assertEqual(discovery.content, ())
        self.assertIn("Outdated Reverse: 1999", discovery.errors[0])
        inspect.assert_not_called()

    def test_large_story_selection_uses_linear_membership_work(self):
        class CountedId(str):
            comparisons = 0
            __hash__ = str.__hash__

            def __eq__(self, other):
                type(self).comparisons += 1
                return super().__eq__(other)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            selections = tuple(
                replace(
                    content.selections[0],
                    selection_id=CountedId(f"story-{index}"),
                    line_ids=(f"line-{index}",),
                    line_count=1,
                    generation_text_characters=index + 1,
                )
                for index in range(256)
            )
            content = replace(content, selections=selections)
            requested = tuple(str(value.selection_id) for value in reversed(selections))
            CountedId.comparisons = 0
            estimate = estimate_preparation(content, requested)
            job = PregenerationJobStore(root / "jobs").create_or_resume(
                content, requested
            )
            comparisons = CountedId.comparisons
            self.assertEqual(estimate, job.estimate)
            self.assertEqual(job.selected_story_ids, tuple(reversed(requested)))
            self.assertEqual(
                job.selected_line_ids, tuple(f"line-{i}" for i in range(256))
            )
            self.assertEqual(estimate.generation_text_characters, sum(range(1, 257)))
            self.assertLess(comparisons, 8 * len(selections))

    def test_preparation_estimate_and_job_are_checksum_bound_and_resumable(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(
                root / "jobs",
                clock=lambda: datetime(2026, 8, 31, tzinfo=timezone.utc),
            )

            estimate = estimate_preparation(content, ("main-1", "rhiannon"))
            first = store.create_or_resume(content, ("rhiannon", "main-1"))
            second = store.create_or_resume(content, ("main-1", "rhiannon"))

            self.assertEqual(estimate.selected_lines, 3)
            self.assertEqual(estimate.original_audio_lines, 1)
            self.assertEqual(estimate.generation_lines, 2)
            self.assertEqual(estimate.speaker_count, 2)
            self.assertEqual(first, second)
            self.assertEqual(first.selected_story_ids, ("main-1", "rhiannon"))
            self.assertEqual(
                first.selected_line_ids,
                ("reverse1999:1", "reverse1999:2", "reverse1999:3"),
            )
            self.assertEqual(store.latest_for_content(content), first)
            self.assertTrue(store.catalog.path.is_file())
            self.assertFalse((store.directory_for(first.job_id) / "job.json").exists())

    def test_resumed_installed_game_job_uses_current_provider(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(
                write_story_index(root / "content"), provider_id="reverse1999"
            )
            store = PregenerationJobStore(root / "jobs")
            older = store.create_or_resume(
                replace(content, provider_id="selected-story-index"), ("main-1",)
            )

            resumed = store.create_or_resume(content, ("main-1",))

            self.assertEqual(resumed.job_id, older.job_id)
            self.assertEqual(resumed.provider_id, "reverse1999")
            self.assertEqual(store.load(resumed.job_id).provider_id, "reverse1999")

    def test_empty_and_unknown_selections_fail_before_writing(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")

            with self.assertRaisesRegex(PregenerationSetupError, "at least one"):
                store.create_or_resume(content, ())
            with self.assertRaisesRegex(PregenerationSetupError, "Unknown story"):
                store.create_or_resume(content, ("missing",))

            self.assertFalse((root / "jobs").exists())

    def test_saved_job_rejects_integer_syntax_in_sha256(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("main-1",))
            for digest in ("a" * 64, "A" * 64):
                with closing(sqlite3.connect(store.catalog.path)) as connection:
                    connection.execute(
                        "UPDATE jobs SET story_index_sha256 = ?, catalog_story_index_sha256 = ? WHERE job_id = ?",
                        (digest, digest, job.job_id),
                    )
                    connection.commit()
                self.assertEqual(store.load(job.job_id).story_index_sha256, digest)
            for digest in (
                "+" + "a" * 63,
                "-" + "a" * 63,
                "0x" + "a" * 62,
                "a_" + "b" * 62,
                "０" * 64,
            ):
                with closing(sqlite3.connect(store.catalog.path)) as connection:
                    connection.execute(
                        "UPDATE jobs SET story_index_sha256 = ?, catalog_story_index_sha256 = ? WHERE job_id = ?",
                        (digest, digest, job.job_id),
                    )
                    connection.commit()
                with (
                    self.subTest(digest=digest),
                    self.assertRaisesRegex(PregenerationSetupError, "SHA-256"),
                ):
                    store.load(job.job_id)

    def test_preparation_and_pack_ids_require_ascii_hex_digits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("main-1",))
            packs = store.directory_for(job.job_id) / "game-packs"
            valid = ("a" * 24, "B" * 24)
            invalid = (
                "+" + "a" * 23,
                "-" + "a" * 23,
                "0x" + "a" * 22,
                "a_" + "b" * 22,
                "０" * 24,
            )
            manifests = []
            for identity in (*valid, *invalid):
                manifest = packs / f"pack-{identity}" / "game-pack.json"
                manifest.parent.mkdir(parents=True)
                manifest.write_text("{}", encoding="utf-8")
                if identity in valid:
                    self.assertEqual(
                        store.directory_for(identity), store.root / identity
                    )
                    manifests.append(manifest)
                else:
                    with (
                        self.subTest(identity=identity),
                        self.assertRaisesRegex(PregenerationSetupError, "identity"),
                    ):
                        store.directory_for(identity)
            self.assertCountEqual(store.published_packs(job), manifests)

    def test_saved_job_rejects_non_text_selected_line_id(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("main-1",))
            with closing(sqlite3.connect(store.catalog.path)) as connection:
                with self.assertRaises(sqlite3.IntegrityError):
                    connection.execute(
                        "UPDATE job_lines SET line_id = ? WHERE job_id = ?",
                        (sqlite3.Binary(b"non-text"), job.job_id),
                    )
            self.assertEqual(store.load(job.job_id), job)

            legacy = PregenerationJobStore(root / "legacy")
            legacy.directory_for(job.job_id).mkdir(parents=True)
            document = job.to_document()
            document["selected_line_ids"] = [job.selected_line_ids[0], 7]
            write_versioned_json(
                (legacy.directory_for(job.job_id) / "job.json"), 1, document
            )
            with self.assertRaisesRegex(PregenerationSetupError, "back up"):
                legacy.load(job.job_id)
            with self.assertRaisesRegex(
                PregenerationSetupError, "selected_line_ids must contain non-empty text"
            ):
                type(job).from_document(document)

    def test_prepared_story_coverage_accumulates_across_jobs(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            main = store.create_or_resume(content, ("main-1",))
            rhiannon = store.create_or_resume(content, ("rhiannon",))

            self.assertEqual(
                store.story_statuses(content),
                {"main-1": "in_progress", "rhiannon": "in_progress"},
            )

            store.mark_prepared(main)
            self.assertEqual(store.prepared_story_ids(content), {"main-1"})
            self.assertEqual(
                store.story_statuses(content),
                {"main-1": "ready", "rhiannon": "in_progress"},
            )

            store.mark_prepared(rhiannon)
            self.assertEqual(store.prepared_story_ids(content), {"main-1", "rhiannon"})

    def test_published_packs_reject_symlinked_path_components(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            job = store.create_or_resume(content, ("main-1",))
            job_directory = store.directory_for(job.job_id)
            game_packs = job_directory / "game-packs"
            pack_directory = game_packs / f"pack-{'a' * 24}"
            manifest = pack_directory / "game-pack.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}", encoding="utf-8")

            self.assertEqual(store.published_packs(job), (manifest,))
            for path, target_is_directory in (
                (job_directory, True),
                (game_packs, True),
                (pack_directory, True),
                (manifest, False),
            ):
                outside = root / f"outside-{path.name}"
                path.rename(outside)
                symlink_or_skip(path, outside, target_is_directory=target_is_directory)
                self.assertEqual(store.published_packs(job), ())
                path.unlink()
                outside.rename(path)

            self.assertEqual(store.published_packs(job), (manifest,))
