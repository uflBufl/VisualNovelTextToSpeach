import os
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QEventLoop, QPoint, Qt  # noqa: E402
from PySide6.QtGui import QHelpEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QToolTip,
)
from vntts_artifacts import write_story_index_document  # noqa: E402
from vntts_artifacts.story_index import load_story_index_document  # noqa: E402

from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.pocket_model_fixtures import (  # noqa: E402
    installed_speech_models,
    pocket_model_readiness,
)
from tests.pregeneration.job_fixtures import fixture  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.story_fixtures import (  # noqa: E402
    write_story_episodes,
    write_story_index,
    write_synthetic_game_pack,
)
from tests.symlink_support import symlink_or_skip  # noqa: E402
from vntts.game_content_importer import (  # noqa: E402
    GameContentImportCancelled,
    ImporterAvailability,
    Reverse1999GameImporter,
)
from vntts.pregeneration.contract import (  # noqa: E402
    OfflineGenerationCancelled,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.generation import (  # noqa: E402
    OfflineGenerationProgress,
    OfflineGenerationWorker,
    runtime_generation_state_path,
)
from vntts.pregeneration.jobs.pack import (  # noqa: E402
    OfflinePackPublisher,
    OfflinePackResult,
    OfflinePreparationChanges,
    StoryAudioCoverage,
)
from vntts.pregeneration.jobs.queue import (  # noqa: E402
    PregenerationInput,
    PregenerationQueueCancelled,
)
from vntts.pregeneration.jobs.recovery import OfflineRecoveryResult  # noqa: E402
from vntts.pregeneration.jobs.setup import (  # noqa: E402
    ContentDiscovery,
    PregenerationJob,
    PregenerationJobStore,
    PregenerationSetupError,
    _cached_story_index,
    _cached_story_index_document,
    _is_outdated_reverse1999_index,
    _story_selections,
    discover_game_content,
    estimate_preparation,
    inspect_story_index,
    load_verified_story_index_document,
)
from vntts.pregeneration.jobs.voices import (  # noqa: E402
    PregenerationVoiceCancelled,
    VoicePlan,
    resolve_pregeneration_settings,
)
from vntts.pregeneration.playback.audition import (
    VoiceAuditionPreviewService,  # noqa: E402
)
from vntts.pregeneration.playback.coordinator import (
    VoiceAuditionCoordinator,  # noqa: E402
)
from vntts.pregeneration.state import PreparationStage  # noqa: E402
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.pregeneration.ui.results import StoryGenerationSummary  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.source_audio_progress import SourceAudioProgress  # noqa: E402
from vntts.ui_text import plain_label_text  # noqa: E402
from vntts.versioned_json import write_versioned_json  # noqa: E402
from vntts.voice_library import VoiceLibrary  # noqa: E402


def empty_voice_plan() -> VoicePlan:
    return VoicePlan(
        job_id="a" * 24,
        created_at="2026-09-22T00:00:00+00:00",
        story_index_sha256="b" * 64,
        voice_manifest=None,
        voice_manifest_sha256=None,
        synthesis_backend="pocket-tts",
        synthesis_model=None,
        synthesis_language="en",
        synthesis_profile="default",
        pocket_voice_cloning=False,
        synthesis_controls_sha256="c" * 64,
        groups=(),
    )


def story_filter_content(content):
    return replace(
        content,
        selections=(
            replace(
                content.selections[1],
                selection_id="character-1",
                title="Rhiannon's Story",
                kind="character_story",
                speakers=("Rhiannon",),
                playback_speakers=("Rhiannon",),
                episode_titles=("The Wandering Child",),
            ),
            replace(
                content.selections[0],
                kind="main_story",
                speakers=("Centurion",),
                playback_speakers=("Centurion",),
                episode_titles=("The Storm",),
            ),
            replace(
                content.selections[1],
                selection_id="anecdote-1",
                title="An Anecdote",
                kind="anecdote",
                speakers=("Druvis III",),
                playback_speakers=("Druvis III",),
                episode_titles=("Tea at Dawn",),
            ),
        ),
    )


class PregenerationSetupTest(unittest.TestCase):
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
                patch("vntts.pregeneration.jobs.setup.story_catalog_minimum_bytes", 0),
                patch(
                    "vntts.pregeneration.jobs.setup._story_catalog_path",
                    return_value=root / "catalog.sqlite3",
                ),
            ):
                adapter = inspect_story_index(source, provider_id="reverse1999")
                _cached_story_index_document.cache_clear()
                with patch(
                    "vntts.pregeneration.jobs.setup._cached_story_index_document",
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
                patch("vntts.pregeneration.jobs.setup.story_catalog_minimum_bytes", 0),
                patch(
                    "vntts.pregeneration.jobs.setup._story_catalog_path",
                    return_value=root / "catalog.sqlite3",
                ),
            ):
                first = inspect_story_index(source)
                _cached_story_index_document.cache_clear()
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
            self.assertFalse(_is_outdated_reverse1999_index(path))

    def test_verified_story_parse_is_reused_by_checksum(self):
        with TemporaryDirectory() as temporary_directory:
            path = write_story_index(Path(temporary_directory))
            _cached_story_index_document.cache_clear()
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
            _cached_story_index_document.cache_clear()
            with (
                patch("vntts.pregeneration.jobs.setup.story_catalog_minimum_bytes", 0),
                patch(
                    "vntts.pregeneration.jobs.setup._story_catalog_path",
                    return_value=catalog,
                ),
            ):
                first = inspect_story_index(path, provider_id="first")
                _cached_story_index_document.cache_clear()
                with patch(
                    "vntts.pregeneration.jobs.setup._cached_story_index_document",
                    side_effect=AssertionError("source catalog was parsed again"),
                ):
                    second = inspect_story_index(path, provider_id="second")
                self.assertIn(b"Generate me.", catalog.read_bytes())
                catalog.write_bytes(b"invalid cache")
                _cached_story_index_document.cache_clear()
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
                        "vntts.pregeneration.jobs.setup.story_catalog_minimum_bytes",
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
            from vntts.chapter_voice_preload import _source_audio_evidence_payload

            def capture_then_replace(path):
                captured = _source_audio_evidence_payload(path)
                evidence.write_bytes(b"replacement after acquisition")
                return captured

            with patch(
                "vntts.pregeneration.jobs.setup._source_audio_evidence_payload",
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
            from vntts.chapter_voice_preload import _source_audio_evidence_payload

            captures = 0

            def capture_then_remove(path):
                nonlocal captures
                captures += 1
                captured = _source_audio_evidence_payload(path)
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
                    "vntts.pregeneration.jobs.setup._source_audio_evidence_payload",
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

        selections = _story_selections(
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

        selections = _story_selections(SimpleNamespace(collections=(), records=records))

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

        selections = _story_selections(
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

    @installed_speech_models()
    def test_story_summary_escapes_visible_names_and_copies_plain_details(self):
        with TemporaryDirectory() as temporary_directory:
            application = QApplication.instance() or QApplication([])
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            content = replace(
                content,
                game="Reverse <1999>",
                selections=(
                    replace(content.selections[0], title="Main <story>"),
                    *content.selections[1:],
                ),
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)

            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            self.assertIn("&lt;1999&gt;", dialog.story_context.text())
            self.assertIn("&lt;story&gt;", dialog.story_context.text())
            self.assertIn(
                "Source: Reverse <1999>", plain_label_text(dialog.story_context)
            )
            dialog._show_waiting_phase("Checking", "Please wait", "Saved work")
            dialog.copy_progress_configuration.click()
            copied = application.clipboard().text()
            self.assertIn("Source: Reverse <1999>", copied)
            self.assertIn("Stories: Main <story>", copied)
            self.assertNotIn("&lt;", copied)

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


class OfflineAudioPreparationDialogTest(unittest.TestCase):
    def test_story_worker_reserves_the_shared_audition_service_with_dialog_cancellation(
        self,
    ):
        with TemporaryDirectory() as directory:
            service = VoiceAuditionPreviewService(Path(directory) / "previews")
            owner = VoiceAuditionCoordinator(service)
            self.addCleanup(owner.close)
            worker = OfflineGenerationWorker()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
                audition_service=owner.session(),
                generator=worker,
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.close)
            with patch.object(
                service,
                "reserve_generation_backend",
                wraps=service.reserve_generation_backend,
            ) as reserve:
                with worker._reserve_backend("fish-s2-pro"):
                    pass
                reserve.assert_called_once_with(
                    "fish-s2-pro", cancel_event=dialog.voice_cancel_event
                )

    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(installed_speech_models())
        self._voice_library_directory = TemporaryDirectory()
        self._voice_library = VoiceLibrary(
            Path(self._voice_library_directory.name) / "library"
        )
        self._voice_library_patch = patch(
            "vntts.pregeneration.ui.dialog.application_voice_library",
            return_value=self._voice_library,
        )
        self._importer_patch = patch(
            "vntts.pregeneration.ui.dialog.Reverse1999GameImporter",
            side_effect=lambda: Reverse1999GameImporter(
                output_root=Path(self._voice_library_directory.name) / "game-content",
                installation_file=Path(self._voice_library_directory.name)
                / "installation.json",
            ),
        )
        self._voice_library_patch.start()
        self._importer_patch.start()
        self._data_directory_patches = [
            patch(
                f"vntts.{module}.get_local_data_directory",
                return_value=Path(self._voice_library_directory.name) / "app-data",
            )
            for module in ("pregeneration.jobs.setup", "pregeneration.ui.dialog")
        ]
        for data_directory_patch in self._data_directory_patches:
            data_directory_patch.start()

    def tearDown(self):
        for data_directory_patch in reversed(self._data_directory_patches):
            data_directory_patch.stop()
        self._importer_patch.stop()
        self._voice_library_patch.stop()
        self._voice_library_directory.cleanup()

    def test_inaccessible_saved_voice_returns_to_stories_without_loading(self):
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.voices import VoicePlanStore
        from vntts.voices import CharacterVoiceRegistry, remember_voice_binding

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Rhiannon",
                "character:centurion",
            )
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_source_audio_semantics.return_value = None
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(voice_manifest=str(manifest)),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=VoicePlanStore(jobs, voice_library=library),
                voice_library=library,
                importer=importer,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))
            self.assertTrue(
                dialog.continue_button.isEnabled(), dialog.selection_status.text()
            )
            dialog.continue_button.click()
            self.assertTrue(pool.tasks, dialog.selection_status.text())
            self.run_next_task(pool)

            importer.prepare_voice_candidates.assert_not_called()
            self.assertEqual(dialog.step.text(), "Story library")
            self.assertTrue(dialog.selection_panel.isVisible())
            self.assertFalse(dialog.content_scroll.isVisible())
            self.assertFalse(dialog.progress_panel.isVisible())
            self.assertTrue(dialog.selection_status.isVisible())
            self.assertTrue(dialog.copy_resume_error.isVisible())
            self.assertIn(
                "Rhiannon' requires Pocket voice cloning access",
                dialog.selection_status.text(),
            )

    def test_worker_callbacks_fail_closed_on_malformed_success_payloads(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            thread_pool=ManualThreadPool(),
        )
        self.addCleanup(dialog.deleteLater)

        dialog._discovery_finished(object(), None)
        self.assertIn("invalid result", dialog.source_status.text())

        dialog.workflow.stage = PreparationStage.IMPORTING
        dialog._import_finished(object(), None)
        self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
        self.assertIn("invalid content", dialog.source_status.text())

        dialog.workflow.stage = PreparationStage.PREPARING_INPUTS
        dialog._generation_input_finished(object(), None)
        self.assertIsNot(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
        self.assertIn("invalid input", dialog.resume_status.text())

        dialog.workflow.stage = PreparationStage.PLANNING_VOICES
        dialog._voice_plan_finished(object(), None)
        self.assertFalse(dialog.workflow.matching_voices)
        self.assertIn("invalid voice plan", dialog.resume_status.text())

        dialog.workflow.stage = PreparationStage.GENERATING
        dialog._generation_finished(object(), None)
        self.assertIsNot(dialog.workflow.stage, PreparationStage.GENERATING)
        self.assertIn("invalid result", dialog.resume_status.text())

        dialog.workflow.stage = PreparationStage.RECOVERING
        dialog._recovery_finished(object(), None)
        self.assertIsNot(dialog.workflow.stage, PreparationStage.RECOVERING)
        self.assertIn("invalid result", dialog.resume_status.text())

        dialog.workflow.stage = PreparationStage.PUBLISHING_PACK
        dialog._publication_finished(object(), None)
        self.assertIsNot(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
        self.assertIn("invalid result", dialog.resume_status.text())

    def run_next_task(self, pool):
        pool.tasks.pop().run()
        self.application.processEvents()

    def test_offline_pocket_variants_preserve_live_model_and_missing_selection(self):
        small = "english_18m_2026-10"
        ready = {"pocket-tts": "Pocket TTS", small: "Pocket TTS 18M"}
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.model_download_ui.ModelSetup.ready_models", return_value=ready
            ),
        ):
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(
                    speech_backend="moss-tts",
                    tts_model="custom-live.gguf",
                    offline_speech_backend="pocket-tts",
                ),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            for choice in (small, "pocket-tts", small):
                dialog.engine_choice.setCurrentIndex(
                    dialog.engine_choice.findData(choice)
                )
                selected = resolve_pregeneration_settings(dialog.settings)
                self.assertEqual(selected.live_model_choice, choice)
                self.assertEqual(dialog.settings.tts_model, "custom-live.gguf")
                self.assertEqual(dialog.settings.speech_backend, "moss-tts")
                self.assertTrue(dialog._generation_engine_available())
                self.assertEqual(dialog.pocket_setup.model_name, selected.tts_model)
            with patch.object(
                dialog.model_setup,
                "ready_models",
                return_value={"pocket-tts": "Pocket TTS"},
            ):
                dialog._models_changed()
                self.assertEqual(dialog.engine_choice.currentIndex(), -1)
                self.assertFalse(dialog._generation_engine_available())
                self.assertEqual(dialog.settings.offline_tts_model, small)
            dialog._models_changed()
            self.assertEqual(dialog.engine_choice.currentData(), small)

    def test_configured_model_path_survives_refresh_and_shared_settings_save(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            model = str(root / "models" / "custom-model.gguf")
            settings = AppSettings(
                offline_speech_backend="moss-tts", offline_tts_model=model
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)

            self.assertEqual(dialog.engine_controls.findChildren(QLineEdit), [])
            dialog._models_changed()
            self.assertEqual(dialog.settings.offline_tts_model, model)
            self.assertEqual(dialog.engine_choice.currentData(), "moss-tts")
            self.assertEqual(
                dialog.engine_choice.currentText(), "MOSS custom-model.gguf"
            )
            self.assertIn(model, dialog._full_narrator_configuration())
            self.assertTrue(dialog._generation_engine_available())

            replacement = str(root / "models" / "replacement-model.gguf")
            dialog.apply_narrator_settings(
                settings.updated(offline_tts_model=replacement)
            )
            self.assertEqual(dialog.settings.offline_tts_model, replacement)
            self.assertEqual(dialog.engine_choice.currentData(), "moss-tts")
            self.assertEqual(
                dialog.engine_choice.currentText(), "MOSS replacement-model.gguf"
            )
            self.assertIn(replacement, dialog._full_narrator_configuration())

    def test_selection_estimate_and_engine_remedy_are_visible_in_the_shared_flow(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            chooser = Mock(return_value=None)
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
                game_narrator_chooser=chooser,
            )
            self.addCleanup(dialog.deleteLater)
            self.assertEqual(
                [
                    dialog.engine_choice.itemData(i)
                    for i in range(dialog.engine_choice.count())
                ],
                [
                    "pocket-tts",
                    "coqui-xtts",
                    "chatterbox-nano",
                    "moss-tts",
                    "qwen-tts",
                    "zonos3-mini",
                    "fish-s2-pro",
                ],
            )
            dialog.engine_choice.setCurrentIndex(
                dialog.engine_choice.findData("moss-tts")
            )
            self.assertEqual(dialog.settings.speech_backend, "pocket-tts")
            self.assertEqual(dialog.settings.offline_speech_backend, "moss-tts")
            dialog.story_selection_header.checkbox.click()
            dialog.resize(620, 440)
            dialog.show()
            self.application.processEvents()
            self.assertTrue(dialog.selection_line_count.isVisibleTo(dialog))
            self.assertEqual(dialog.selection_line_count.text(), "3 lines")
            self.assertTrue(dialog.selection_notice_scroll.isHidden())
            with patch.object(dialog.model_setup, "ready_models", return_value={}):
                dialog._models_changed()
                self.application.processEvents()
                self.assertEqual(dialog.engine_choice.currentIndex(), -1)
                self.assertEqual(dialog.engine_choice.count(), 0)
                self.assertEqual(dialog.settings.offline_speech_backend, "moss-tts")
                self.assertTrue(dialog.selection_status.isVisibleTo(dialog))
                self.assertIn(
                    "A speech model is required to generate story audio.",
                    plain_label_text(dialog.selection_status),
                )
                self.assertFalse(dialog.continue_button.isEnabled())
                self.assertTrue(dialog.selection_notice_scroll.isVisibleTo(dialog))
                self.assertFalse(dialog.narrator_panel.isVisibleTo(dialog))
                self.assertTrue(dialog.models_button.isVisibleTo(dialog))
                self.assertEqual(dialog.models_button.text(), "Add model…")
                chooser.assert_not_called()

    def test_default_discovery_runs_after_the_window_opens(self):
        with TemporaryDirectory() as temporary_directory:
            content = inspect_story_index(
                write_story_index(Path(temporary_directory) / "content")
            )
            pool = ManualThreadPool()
            with patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((content,)),
            ) as discovery:
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    job_store=PregenerationJobStore(Path(temporary_directory) / "jobs"),
                    thread_pool=pool,
                )

                self.assertFalse(discovery.called)
                dialog.show()
                self.application.processEvents()
                self.assertEqual(len(pool.tasks), 1)
                self.assertEqual(dialog.stories.count(), 0)
                self.assertTrue(dialog.discovery_panel.isVisible())
                self.assertFalse(dialog.selection_panel.isVisible())
                self.assertFalse(dialog.continue_button.isEnabled())
                self.assertTrue(dialog.cancel_button.isEnabled())
                self.assertEqual(dialog.discovery_progress.minimum(), 0)
                self.assertEqual(dialog.discovery_progress.maximum(), 0)

                self.run_next_task(pool)

                self.assertFalse(dialog.discovery_panel.isVisible())
                self.assertTrue(dialog.selection_panel.isVisible())
                dialog.story_selection_header.checkbox.click()
                self.assertTrue(dialog.continue_button.isEnabled())
                dialog._prepared_voice_manifest = Path("stale-voices.json")
                dialog._prepared_voice_job = "stale-job"
                dialog.refresh_sources.click()
                self.assertIsNone(dialog._prepared_voice_manifest)
                self.assertIsNone(dialog._prepared_voice_job)
                self.assertEqual(len(pool.tasks), 1)
                self.assertFalse(dialog.discovery_panel.isVisible())
                self.assertTrue(dialog.selection_panel.isVisible())
                self.assertFalse(dialog.refresh_sources.isEnabled())
                self.assertFalse(dialog.continue_button.isEnabled())
                self.assertTrue(dialog.cancel_button.isEnabled())

                self.run_next_task(pool)

            self.assertEqual(dialog.stories.count(), 2)
            self.assertFalse(dialog.discovery_panel.isVisible())
            self.assertTrue(dialog.selection_panel.isVisible())
            self.assertTrue(dialog.refresh_sources.isEnabled())
            dialog.close()
            dialog.deleteLater()

    def test_installed_stories_survive_unavailable_preparation_after_reopening(self):
        for damaged in (False, True):
            with self.subTest(damaged=damaged), TemporaryDirectory() as directory:
                root = Path(directory)
                app_data = root / "app-data"
                path = write_story_index(
                    app_data / "game-content" / "reverse1999" / "reverse1999"
                ).resolve()
                content = inspect_story_index(path)
                jobs_root = app_data / "pregeneration" / "jobs"
                saved = (
                    jobs_root / "preparation.sqlite3"
                    if damaged
                    else jobs_root / "old-job" / "job.json"
                )
                saved.parent.mkdir(parents=True)
                saved.write_bytes(b"not a usable preparation catalog")
                original = saved.read_bytes()
                with (
                    patch(
                        "vntts.pregeneration.jobs.setup.get_local_data_directory",
                        return_value=app_data,
                    ),
                    patch.dict(
                        os.environ, {"R1999_EXTRACTOR_DATA": str(root / "unused")}
                    ),
                    patch("vntts.pregeneration.ui.dialog.record_game_import") as record,
                ):
                    for reopened in (False, True):
                        pool = ManualThreadPool()
                        store = PregenerationJobStore(jobs_root)
                        dialog = OfflineAudioPreparationDialog(
                            AppSettings(), job_store=store, thread_pool=pool
                        )
                        self.addCleanup(dialog.deleteLater)
                        dialog.show()
                        self.application.processEvents()
                        self.run_next_task(pool)
                        self.assertEqual(dialog.current_content().story_index, path)
                        self.assertEqual(
                            dialog.stories.count(), len(content.selections)
                        )
                        self.assertIn(
                            "Unable to restore", dialog.selection_status.text()
                        )
                        self.assertEqual(dialog.selected_story_ids(), ())
                        self.assertFalse(dialog.continue_button.isEnabled())
                        self.assertFalse(dialog.edit_story_voices.isEnabled())
                        self.assertTrue(
                            all(
                                dialog.stories.item(row).text(1) == "Needs attention"
                                for row in range(dialog.stories.count())
                            )
                        )
                        dialog.stories.setCurrentItem(dialog.stories.item(0))
                        self.assertTrue(dialog.story_audio_status.isHidden())
                        record.assert_any_call(
                            "preparation-catalog",
                            outcome="failed",
                            reason=str(dialog._preparation_catalog_error),
                        )
                        with patch.object(store, "create_or_resume") as create:
                            dialog._continue_requested()
                            dialog._edit_story_voices_requested()
                        create.assert_not_called()
                        self.assertFalse(dialog.audio_index_runner.active)
                        if not reopened:
                            dialog._import_finished(content, None)
                            self.assertEqual(
                                dialog.stories.count(), len(content.selections)
                            )
                            self.assertIn(
                                "Unable to restore", dialog.selection_status.text()
                            )
                            dialog.refresh()
                            self.run_next_task(pool)
                            self.assertEqual(dialog.current_content().story_index, path)
                        dialog.close()
                        self.assertEqual(saved.read_bytes(), original)
                        if not damaged:
                            self.assertFalse(store.catalog.path.exists())

    def test_selection_change_during_refresh_waits_for_the_new_catalog(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_story_index(root / "content"))
        pool = ManualThreadPool()
        jobs = PregenerationJobStore(root / "jobs")
        jobs.create_or_resume(content, ("main-1",))
        self.enterContext(
            patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((content,)),
            )
        )
        dialog = OfflineAudioPreparationDialog(
            AppSettings(), job_store=jobs, thread_pool=pool
        )
        self.addCleanup(dialog.deleteLater)
        self.application.processEvents()
        self.run_next_task(pool)
        dialog.stories.item(0).setCheckState(0, Qt.CheckState.Unchecked)
        dialog.refresh()
        dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
        self.assertTrue(dialog.discovery_runner.active)
        self.assertFalse(dialog.continue_button.isEnabled())
        self.assertTrue(dialog.edit_story_voices.isHidden())
        dialog.continue_button.click()
        self.assertFalse(dialog.has_pending_work())

        self.run_next_task(pool)
        self.assertIn("main-1", dialog.selected_story_ids())
        self.assertTrue(dialog.continue_button.isEnabled())
        self.assertFalse(dialog.edit_story_voices.isHidden())
        dialog.continue_button.click()
        self.assertTrue(dialog.voice_runner.active)

    def test_catalog_failure_has_one_error_and_async_refresh_restores_normal_details(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            store = PregenerationJobStore(root / "jobs")
            with patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((content,)),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(), job_store=store, thread_pool=pool
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                self.application.processEvents()
                self.run_next_task(pool)
                dialog.story_selection_header.checkbox.click()
                selected = dialog.selected_story_ids()
                error = PermissionError("Saved preparation catalog cannot be read")
                with patch.object(store.catalog, "story_jobs", side_effect=error):
                    dialog.refresh()
                    self.run_next_task(pool)
                dialog.stories.setCurrentItem(dialog.stories.item(0))

                self.assertEqual(dialog.selected_story_ids(), selected)
                self.assertIn(str(error), dialog.selection_status.text())
                self.assertTrue(dialog.selection_status.isVisibleTo(dialog))
                self.assertEqual(
                    [
                        label
                        for label in dialog.findChildren(QLabel)
                        if label.isVisibleTo(dialog)
                        and str(error) in plain_label_text(label)
                    ],
                    [dialog.selection_status],
                )
                self.assertEqual(dialog.resume_status.text(), "")
                self.assertTrue(dialog.story_audio_status.isHidden())
                self.assertFalse(dialog.continue_button.isEnabled())
                self.assertFalse(dialog.edit_story_voices.isEnabled())
                self.assertFalse(pool.tasks)

                dialog.refresh()
                self.run_next_task(pool)

                self.assertIsNone(dialog._preparation_catalog_error)
                self.assertFalse(dialog.selection_status.isVisibleTo(dialog))
                self.assertNotIn(str(error), dialog.resume_status.text())
                self.assertEqual(dialog.selection_line_count.text(), "3 lines")
                self.assertTrue(dialog.continue_button.isEnabled())
                dialog.stories.setCurrentItem(dialog.stories.item(0))
                self.assertNotIn(str(error), dialog.story_audio_status.text())
                self.assertTrue(dialog.story_audio_status.isVisibleTo(dialog))
                dialog.close()

    def test_story_timing_separates_catalog_work_queue_and_user_wait(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.installed_story_changed.return_value = True
            importer.import_installed.return_value = content
            importer.output_root = root / "import"
            pool = ManualThreadPool()
            clock = [100.0]
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.monotonic",
                    side_effect=lambda: clock[0],
                ),
                patch(
                    "vntts.pregeneration.ui.dialog.discover_game_content",
                    return_value=ContentDiscovery((content,)),
                ),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    importer=importer,
                    job_store=PregenerationJobStore(root / "jobs"),
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                self.application.processEvents()
                populate = dialog._populate_stories

                def slow_catalog(value):
                    populate(value)
                    clock[0] += 3

                clock[0] = 102
                with patch.object(
                    dialog, "_populate_stories", side_effect=slow_catalog
                ):
                    self.run_next_task(pool)
                events = [
                    (call.args[0], call.kwargs)
                    for call in importer._record.call_args_list
                ]
                stages = [stage for stage, _ in events]
                order = [
                    stages.index(stage)
                    for stage in (
                        "stories-discovery-queued",
                        "stories-discovery-worker",
                        "stories-discovery-result",
                        "stories-discovery-received",
                        "stories-catalog-application",
                        "stories-import-queued",
                    )
                ]
                self.assertEqual(order, sorted(order))
                worker = next(
                    details
                    for stage, details in events
                    if stage == "stories-discovery-worker"
                )
                self.assertEqual(worker["elapsed_ms"], 2000)
                catalog = next(
                    details
                    for stage, details in events
                    if stage == "stories-catalog-application"
                    and details["outcome"] == "complete"
                )
                self.assertEqual(catalog["elapsed_ms"], 3000)
                self.assertIn(
                    ("stories-intent", {"outcome": "automatic-import"}), events
                )
                self.assertNotIn("stories-user-action", stages)
                clock[0] = 109
                self.run_next_task(pool)
                worker = next(
                    call.kwargs
                    for call in importer._record.call_args_list
                    if call.args[0] == "stories-import-worker"
                )
                self.assertEqual(worker["elapsed_ms"], 4000)
                clock[0] = 120
                dialog._voice_editor_open = True
                dialog._continue_requested()
                self.assertIn(
                    unittest.mock.call(
                        "stories-user-action", outcome="continue", elapsed_ms=11000
                    ),
                    importer._record.call_args_list,
                )
                dialog._voice_editor_open = False
                dialog.close()

    def test_changed_installed_game_imports_automatically_and_replaces_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = inspect_story_index(write_story_index(root / "content"))
            updated = replace(original, story_index_sha256="f" * 64)
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.installed_story_changed.return_value = True
            importer.import_installed.return_value = updated
            importer.output_root = root / "import"
            obsolete_cache = (
                importer.output_root / "reverse1999" / "voice-candidates" / ("a" * 24)
            )
            obsolete_cache.mkdir(parents=True)
            (obsolete_cache / "manifest.json").write_text("{}")
            pool = ManualThreadPool()
            with patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((original,)),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    importer=importer,
                    job_store=PregenerationJobStore(root / "jobs"),
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                self.application.processEvents()
                importer.installed_story_changed.assert_not_called()
                self.run_next_task(pool)
                self.assertIs(dialog.workflow.stage, PreparationStage.IMPORTING)
                self.assertTrue(dialog.discovery_panel.isVisible())
                self.assertIn("Updating", dialog.discovery_message.text())
                self.assertEqual(dialog.discovery_progress.maximum(), 0)
                dialog.importProgress.emit(
                    SourceAudioProgress("banks", 100, 1000, "analyzing")
                )
                self.assertEqual(dialog.discovery_progress.maximum(), 1000)
                self.assertEqual(dialog.discovery_progress.value(), 100)
                self.assertIn(
                    "100 of 1,000 audio bank files", dialog.discovery_message.text()
                )
                dialog.importProgress.emit(
                    SourceAudioProgress("catalog", 0, 0, "analyzing")
                )
                self.assertEqual(dialog.discovery_progress.maximum(), 0)
                self.assertIn(
                    "Building the Stories catalog", dialog.discovery_message.text()
                )
                self.assertEqual(len(pool.tasks), 1)
                self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.current_content().story_index_sha256, "f" * 64)
            self.assertFalse(obsolete_cache.exists())
            importer.import_installed.assert_called_once()

    def test_unchanged_installed_game_does_not_start_import(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.installed_story_changed.return_value = False
            pool = ManualThreadPool()
            with patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((content,)),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    importer=importer,
                    job_store=PregenerationJobStore(root / "jobs"),
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                self.application.processEvents()
                self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertEqual(len(self._source_actions(dialog)), 1)
            importer.import_installed.assert_not_called()

    def test_failed_automatic_update_keeps_catalog_and_enables_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.installed_story_changed.return_value = True
            importer.import_installed.side_effect = RuntimeError("update failed")
            pool = ManualThreadPool()
            with patch(
                "vntts.pregeneration.ui.dialog.discover_game_content",
                return_value=ContentDiscovery((content,)),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    importer=importer,
                    job_store=PregenerationJobStore(root / "jobs"),
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                self.application.processEvents()
                self.run_next_task(pool)
                self.run_next_task(pool)

            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.current_content(), content)
            self.assertIn("update failed", dialog.source_status.text())
            self.assertTrue(dialog.source_status.isVisibleTo(dialog))
            self.assertTrue(dialog.detect_game_action.isEnabled())

    def test_reimport_preserves_still_available_story_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = inspect_story_index(write_story_index(root / "content"))
            updated = replace(original, story_index_sha256="f" * 64)
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((original,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            selected = dialog.selected_story_ids()

            dialog._select_content(updated, "Updated stories")

            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.selected_story_ids(), selected)

            reduced = replace(
                updated,
                story_index_sha256="e" * 64,
                selections=updated.selections[:1],
            )
            dialog._select_content(reduced, "Updated stories")
            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.selected_story_ids(), selected[:1])
            self.assertIn("no longer available", dialog.source_status.text())
            self.assertTrue(dialog.source_status.isVisibleTo(dialog))

    def test_reimport_remembers_selection_after_closing_and_reopening(self):
        for changed in (False, True):
            for already_saved in (False, True):
                with (
                    self.subTest(changed=changed, already_saved=already_saved),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    path = write_story_index(root / "content")
                    original = inspect_story_index(path)
                    jobs = PregenerationJobStore(root / "jobs")
                    dialog = OfflineAudioPreparationDialog(
                        AppSettings(),
                        discovery=lambda: ContentDiscovery((original,)),
                        job_store=jobs,
                        thread_pool=ManualThreadPool(),
                    )
                    self.addCleanup(dialog.deleteLater)
                    dialog.story_selection_header.checkbox.click()
                    selected = dialog.selected_story_ids()
                    if already_saved:
                        self.assertTrue(dialog._save_story_selection_drafts())
                    if changed:
                        write_story_index(root / "content", generated_text="Updated.")
                    updated = inspect_story_index(path)

                    dialog._select_content(updated, "Updated stories")
                    dialog.reject()

                    self.assertEqual(jobs.selection_for_content(updated), selected)
                    reopened = OfflineAudioPreparationDialog(
                        AppSettings(),
                        discovery=lambda: ContentDiscovery((updated,)),
                        job_store=jobs,
                        thread_pool=ManualThreadPool(),
                    )
                    self.addCleanup(reopened.deleteLater)
                    self.assertEqual(reopened.selected_story_ids(), selected)
                    reopened.reject()

    def test_browsed_source_and_selection_survive_refresh_and_reopening(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = write_story_index(root / "content")
            jobs = PregenerationJobStore(root / "jobs")
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(False, "Offline")
            pool = ManualThreadPool()
            with patch.dict(
                os.environ, {"R1999_EXTRACTOR_DATA": str(root / "absent-extractor")}
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(), job_store=jobs, importer=importer, thread_pool=pool
                )
                self.addCleanup(dialog.deleteLater)
                self.application.processEvents()
                self.run_next_task(pool)
                with patch(
                    "vntts.pregeneration.ui.dialog.QFileDialog.getOpenFileName",
                    return_value=(str(path), ""),
                ):
                    dialog.browse()
                dialog.story_selection_header.checkbox.click()
                selected = dialog.selected_story_ids()
                self.assertTrue(selected)
                original_checksum = dialog.current_content().story_index_sha256
                write_story_index(root / "content", generated_text="Refreshed line.")

                dialog.refresh()
                self.run_next_task(pool)

                self.assertEqual(dialog.current_content().story_index, path)
                self.assertNotEqual(
                    dialog.current_content().story_index_sha256, original_checksum
                )
                self.assertEqual(dialog.selected_story_ids(), selected)
                dialog.reject()
                self.assertEqual(jobs.source_story_indexes(), (path,))
                reopened = OfflineAudioPreparationDialog(
                    AppSettings(), job_store=jobs, importer=importer, thread_pool=pool
                )
                self.addCleanup(reopened.deleteLater)
                self.application.processEvents()
                self.run_next_task(pool)
                self.assertEqual(reopened.current_content().story_index, path)
                self.assertEqual(reopened.selected_story_ids(), selected)
                self.assertEqual(jobs.jobs_for_content(reopened.current_content()), ())
                reopened.reject()

    def test_browsed_source_stays_usable_when_remembering_it_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_story_index(root / "content")
            jobs = PregenerationJobStore(root / "jobs")
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=jobs,
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.QFileDialog.getOpenFileName",
                    return_value=(str(path), ""),
                ),
                patch.object(
                    jobs, "remember_story_source", side_effect=OSError("read only")
                ),
            ):
                dialog.browse()

            dialog.story_selection_header.checkbox.click()
            self.assertTrue(dialog.selected_story_ids())
            self.assertIn(
                "Unable to remember this source: read only", dialog.source_status.text()
            )
            dialog.reject()

    def test_manual_game_folder_can_replace_discovery_while_it_is_loading(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.import_installed.return_value = content
            pool = ManualThreadPool()
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.discover_game_content",
                    return_value=ContentDiscovery(()),
                ),
                patch(
                    "vntts.pregeneration.ui.dialog.QFileDialog.getExistingDirectory",
                    return_value="/selected/game",
                ),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    importer=importer,
                    job_store=PregenerationJobStore(root / "jobs"),
                    thread_pool=pool,
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                self.application.processEvents()

                self.assertTrue(dialog.game_source_button.isVisibleTo(dialog))
                self.assertEqual(len(pool.tasks), 1)
                dialog.import_game_folder_action.trigger()

            self.assertFalse(dialog.discovery_runner.active)
            self.assertIs(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertTrue(dialog.discovery_panel.isVisible())
            self.assertTrue(dialog.continue_button.isHidden())
            self.assertEqual(len(pool.tasks), 2)
            pool.tasks.pop(1).run()
            self.application.processEvents()
            self.assertEqual(len(self._source_actions(dialog)), 1)
            pool.tasks.pop(0).run()
            self.application.processEvents()
            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(
                importer.import_installed.call_args.args[1], "/selected/game"
            )

    def test_story_filters_preserve_selection_across_refresh_and_sources(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            other = replace(content, story_index_sha256="b" * 64, game="Other game")
            store = PregenerationJobStore(root / "jobs")
            job = store.mark_prepared(store.create_or_resume(content, ("rhiannon",)))
            store.catalog.save_story_audio(
                content.catalog_story_index_sha256,
                "pack/game-pack.json",
                job.job_id,
                [("rhiannon", 0, 1, 0, 0, 0, 0, False)],
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content, other)),
                job_store=store,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_search.setText("MAIN STORY")
            self.assertFalse(dialog.stories.item(0).isHidden())
            self.assertTrue(dialog.stories.item(1).isHidden())
            self.assertIn(
                "1 selected story is hidden", dialog.hidden_story_notice.text()
            )
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            dialog.story_search.clear()
            dialog.story_filter.setCurrentIndex(dialog.story_filter.findData("ready"))
            self.assertTrue(dialog.stories.item(0).isHidden())
            self.assertFalse(dialog.stories.item(1).isHidden())
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.selected_story_ids(), ())
            dialog.refresh_sources.click()
            self.assertEqual(dialog.selected_story_ids(), ())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIn(
                "Stories: No stories selected.", plain_label_text(dialog.story_context)
            )

            self._source_actions(dialog)[1].trigger()
            dialog.story_filter.setCurrentIndex(dialog.story_filter.findData(None))
            dialog.story_selection_header.checkbox.click()
            dialog.story_filter.setCurrentIndex(dialog.story_filter.findData("ready"))
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))
            self.assertIn("0/2 shown", dialog.story_filter_status.text())
            self.assertIn(
                "2 selected stories are hidden", dialog.hidden_story_notice.text()
            )
            self._source_actions(dialog)[0].trigger()
            self.assertEqual(dialog.selected_story_ids(), ())
            dialog.story_filter.setCurrentIndex(
                dialog.story_filter.findData("not_started")
            )
            self.assertFalse(dialog.stories.item(0).isHidden())
            self.assertTrue(dialog.stories.item(1).isHidden())
            dialog.story_selection_header.checkbox.click()
            dialog.refresh_sources.click()
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))
            self.assertIn("1/2 shown · 1 selected", dialog.story_filter_status.text())
            dialog.story_search.setText("missing story")
            self.assertFalse(dialog.no_matching_stories.isHidden())
            self.assertFalse(dialog.clear_story_filters.isHidden())
            self.assertFalse(dialog.hidden_story_notice.isHidden())
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))
            dialog.clear_story_filters.click()
            self.assertTrue(dialog.no_matching_stories.isHidden())
            self.assertTrue(dialog.clear_story_filters.isHidden())
            self.assertTrue(dialog.hidden_story_notice.isHidden())
            self.assertEqual(dialog.story_search.text(), "")
            self.assertIsNone(dialog.story_filter.currentData())
            self.assertFalse(dialog.stories.item(0).isHidden())
            self.assertFalse(dialog.stories.item(1).isHidden())
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))

    def test_story_header_selection_is_tristate_keyboard_and_filter_aware(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            checkbox = dialog.story_selection_header.checkbox
            self.assertEqual(checkbox.checkState(), Qt.CheckState.Unchecked)
            self.assertFalse(dialog.clear_story_selection_button.isEnabled())
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(checkbox.checkState(), Qt.CheckState.PartiallyChecked)
            QTest.keyClick(checkbox, Qt.Key.Key_Space)
            self.assertEqual(checkbox.checkState(), Qt.CheckState.Checked)
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))
            dialog.story_search.setText("Main Story")
            self.assertEqual(checkbox.checkState(), Qt.CheckState.Checked)
            QTest.keyClick(checkbox, Qt.Key.Key_Space)
            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            self.assertEqual(checkbox.checkState(), Qt.CheckState.Unchecked)
            dialog.story_search.setText("no such story")
            self.assertFalse(checkbox.isEnabled())
            self.assertFalse(dialog.expand_stories_button.isEnabled())
            self.assertTrue(dialog.clear_story_selection_button.isEnabled())
            dialog.clear_story_selection_button.click()
            self.assertEqual(dialog.selected_story_ids(), ())
            dialog.story_search.clear()
            self.assertTrue(checkbox.isEnabled())
            self.assertEqual(checkbox.checkState(), Qt.CheckState.Unchecked)

    @staticmethod
    def _source_actions(dialog):
        return [
            action
            for action in dialog.game_source_menu.actions()
            if action.data() is not None
        ]

    def test_source_menu_preserves_story_selection_and_switches_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = replace(
                inspect_story_index(write_story_index(root / "content")),
                game="Original game",
            )
            other = replace(content, story_index_sha256="b" * 64, game="Other game")
            store = PregenerationJobStore(root / "jobs")
            store.mark_prepared(store.create_or_resume(content, ("rhiannon",)))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content, other)),
                job_store=store,
            )
            self.addCleanup(dialog.deleteLater)
            self.addCleanup(dialog.close)
            dialog.show()
            self.application.processEvents()
            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            actions = self._source_actions(dialog)
            self.assertEqual([action.data() for action in actions], [content, other])
            self.assertTrue(actions[0].isChecked())
            self.assertFalse(actions[1].isChecked())
            self.assertIn(content.display_name, dialog.game_source_button.text())
            self.assertFalse(dialog.game_source_menu.isVisible())

            with patch.object(
                dialog, "_populate_stories", wraps=dialog._populate_stories
            ) as populate:
                actions[0].trigger()
                self.assertEqual(dialog.current_content(), content)
                self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
                populate.assert_not_called()

                menu = dialog.game_source_menu
                search = menu.search
                menu.popup(dialog.game_source_button.mapToGlobal(QPoint(0, 0)))
                self.application.processEvents()
                QTest.keyClicks(search, "oThEr")
                self.assertFalse(actions[0].isVisible())
                self.assertTrue(actions[1].isVisible())
                QTest.keyClick(search, Qt.Key.Key_Escape)
                self.assertFalse(menu.isVisible())
                self.assertEqual(dialog.current_content(), content)
                self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))

                menu.popup(dialog.game_source_button.mapToGlobal(QPoint(0, 0)))
                self.application.processEvents()
                self.assertEqual(search.text(), "")
                QTest.keyClicks(search, "missing")
                QTest.keyClick(search, Qt.Key.Key_Return)
                self.assertEqual(dialog.current_content(), content)
                populate.assert_not_called()
                search.setText("oThEr")
                QTest.keyClick(search, Qt.Key.Key_Return)
                self.assertEqual(dialog.current_content(), other)
                self.assertTrue(actions[1].isChecked())
                self.assertFalse(actions[0].isChecked())
                self.assertIn(other.display_name, dialog.game_source_button.text())
                dialog.story_selection_header.checkbox.click()
                actions[0].trigger()
                self.assertEqual(dialog.current_content(), content)
                self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))

    def test_refresh_does_not_restore_current_story_hidden_by_filter(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_filter.setCurrentIndex(
                dialog.story_filter.findData("not_started")
            )
            dialog.stories.setCurrentItem(dialog.stories.item(0))
            job = jobs.mark_prepared(jobs.create_or_resume(content, ("main-1",)))
            jobs.catalog.save_story_audio(
                content.catalog_story_index_sha256,
                "pack/game-pack.json",
                job.job_id,
                [("main-1", 1, 1, 0, 0, 0, 0, False)],
            )

            dialog.refresh_sources.click()

            self.assertTrue(dialog.stories.item(0).isHidden())
            self.assertIsNone(dialog.stories.current_story_item())
            self.assertEqual(dialog.selected_story_ids(), ())

    def test_story_types_are_collapsible_selectable_groups(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = story_filter_content(
                inspect_story_index(write_story_index(root / "content"))
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)

            groups = [dialog.stories.topLevelItem(row) for row in range(3)]
            self.assertEqual(
                [group.text(0) for group in groups],
                ["Main story", "Anecdotes", "Character stories"],
            )
            self.assertEqual([group.childCount() for group in groups], [1, 1, 1])
            self.assertEqual(dialog.stories.columnCount(), 2)
            self.assertEqual(dialog.story_selection_header.checkbox.text(), "Story")
            self.assertEqual(dialog.stories.headerItem().text(1), "Audio status")
            self.assertEqual(dialog.stories.item(0).text(0), "Main Story 1: The Storm")
            self.assertIn("Main Story 1", dialog.stories.item(0).toolTip(0))
            self.assertIn("The Storm", dialog.stories.item(0).toolTip(0))
            self.assertNotEqual(groups[0].child(0).text(0), groups[1].child(0).text(0))
            self.assertEqual(dialog.stories.item(0).text(1), "Audio needed")
            dialog.stories.setCurrentItem(dialog.stories.item(0))
            dialog._story_audio_changed()
            self.assertTrue(dialog.story_audio_status.isHidden())
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(
                dialog.selected_story_ids(), ("main-1", "anecdote-1", "character-1")
            )
            groups[2].setExpanded(False)
            self.assertFalse(groups[2].isExpanded())
            self.assertEqual(len(dialog.selected_story_ids()), 3)
            dialog.story_search.setText("Rhiannon's Story")
            self.assertEqual(
                [dialog.stories.item(row).isHidden() for row in range(3)],
                [True, True, False],
            )
            self.assertTrue(groups[2].isExpanded())
            self.assertTrue(groups[0].isHidden())
            self.assertFalse(groups[2].child(0).isHidden())
            dialog.story_search.clear()
            self.assertFalse(
                any(dialog.stories.item(row).isHidden() for row in range(3))
            )
            self.assertFalse(groups[2].isExpanded())
            groups[2].setCheckState(0, Qt.CheckState.Unchecked)
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "anecdote-1"))
            dialog.stories.setCurrentItem(groups[2])

    def _nested_stage_dialog(self, root, *, thread_pool=None):
        content = inspect_story_index(write_story_index(root / "content"))
        stages = tuple(
            replace(
                selection,
                selection_id=f"story:stage:{index}",
                title=f"A Story - Episode {index}",
                kind="main_story",
                order=1,
                parent_story_id="story",
                parent_story_title="A Story",
            )
            for index, selection in enumerate(content.selections, start=1)
        )
        content = replace(content, selections=stages)
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=PregenerationJobStore(root / "jobs"),
            thread_pool=thread_pool,
        )
        self.addCleanup(dialog.deleteLater)
        return content, dialog

    def test_voice_confirmation_names_the_checked_story_and_its_episodes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, dialog = self._nested_stage_dialog(
            root, thread_pool=ManualThreadPool()
        )
        parent = dialog.stories.topLevelItem(0).child(0)
        parent.setCheckState(0, Qt.CheckState.Checked)
        dialog._job = dialog.job_store.create_or_resume(
            content, dialog.selected_story_ids()
        )
        dialog._show_voice_confirmation(empty_voice_plan())
        self.assertEqual(dialog.voice_scope.accessibleName(), "A Story · 2 episodes")
        self.assertEqual(dialog.voice_scope.toolTip(), "A Story · 2 episodes")

    def test_story_title_toggles_expansion_without_changing_checked_episodes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        _, dialog = self._nested_stage_dialog(root)
        dialog.show()
        self.application.processEvents()
        tree = dialog.stories
        story = tree.topLevelItem(0).child(0)
        self.assertFalse(story.isExpanded())
        QTest.mouseClick(
            tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=tree.visualRect(tree.indexFromItem(story, 0)).center(),
        )
        self.assertTrue(story.isExpanded())
        self.assertEqual(dialog.selected_story_ids(), ())
        second = story.child(1)
        second.setCheckState(0, Qt.CheckState.Checked)
        QTest.mouseClick(
            tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=tree.visualRect(tree.indexFromItem(story, 0)).center(),
        )
        self.assertFalse(story.isExpanded())
        self.assertEqual(dialog.selected_story_ids(), ("story:stage:2",))
        self.assertIsNone(dialog.job())

    def test_stages_are_nested_under_their_story(self):
        with TemporaryDirectory() as temporary_directory:
            _content, dialog = self._nested_stage_dialog(Path(temporary_directory))

            category = dialog.stories.topLevelItem(0)
            self.assertIn("1 story", dialog.source_summary.text())
            story = category.child(0)
            first, second = story.child(0), story.child(1)
            self.assertEqual(category.childCount(), 1)
            self.assertEqual(story.text(0), "A Story")
            self.assertEqual(
                [first.text(0), second.text(0)],
                ["Episode 1: The Storm", "Episode 2: The Wandering Child"],
            )
            self.assertEqual(dialog.stories.count(), 2)
            dialog.stories.setCurrentItem(story)

            story.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(
                dialog.selected_story_ids(), ("story:stage:1", "story:stage:2")
            )
            first.setCheckState(0, Qt.CheckState.Unchecked)
            self.assertEqual(story.checkState(0), Qt.CheckState.PartiallyChecked)
            first.setData(0, Qt.ItemDataRole.UserRole + 2, "ready")
            dialog._filter_stories()
            self.assertEqual(story.text(1), "1/2 ready")
            self.assertEqual(category.text(1), "1/2 ready")

            dialog.story_search.setText("Episode 2")
            self.assertTrue(first.isHidden())
            self.assertFalse(story.isHidden())
            self.assertFalse(category.isHidden())
            self.assertTrue(story.isExpanded())
            story.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(
                dialog.selected_story_ids(), ("story:stage:1", "story:stage:2")
            )
            dialog.stories.setCurrentItem(second)
            story.setExpanded(False)
            self.assertIs(dialog.stories.currentItem(), story)

    def test_episode_titles_label_stages_search_refresh_tooltip_and_readiness(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            first, second = content.selections
            first = replace(
                first,
                title="A Story - Stage 1",
                kind="main_story",
                parent_story_id="story",
                parent_story_title="A Story",
                episode_titles=(
                    "A Hundred Thousand Billion Sketches",
                    "The Final Sketch",
                    "a story - stage 1",
                    "stage 1",
                    "A Hundred Thousand Billion Sketches",
                ),
            )
            second = replace(
                second,
                title="A Story - Stage 2",
                kind="main_story",
                parent_story_id="story",
                parent_story_title="A Story",
                episode_titles=(),
            )
            content = replace(content, selections=(first, second))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)

            stage = dialog.stories.topLevelItem(0).child(0).child(0)
            self.assertEqual(
                stage.text(0),
                "Stage 1: A Hundred Thousand Billion Sketches; The Final Sketch",
            )
            self.assertIn("A Story - Stage 1", stage.toolTip(0))
            self.assertIn("A Hundred Thousand Billion Sketches", stage.toolTip(0))
            self.assertEqual(
                dialog.stories.topLevelItem(0).child(0).child(1).text(0),
                "Stage 2",
            )

            dialog.story_search.setText("Sketches")
            self.assertFalse(stage.isHidden())
            self.assertTrue(dialog.stories.topLevelItem(0).child(0).child(1).isHidden())
            stage.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(dialog.selected_story_ids(), (first.selection_id,))
            self.assertIn("A Story - Stage 1", plain_label_text(dialog.story_context))
            self.assertIn(
                "A Hundred Thousand Billion Sketches; The Final Sketch",
                plain_label_text(dialog.story_context),
            )
            long_title_label = stage.text(0)
            dialog._stories_with_jobs.add(first.selection_id)
            dialog._refresh_story_statuses()
            self.assertEqual(stage.text(0), long_title_label)
            self.assertEqual(stage.text(1), "Audio needed")
            self.assertIn("A Hundred Thousand Billion Sketches", stage.toolTip(0))
            dialog.story_search.clear()

            dialog.refresh_sources.click()
            refreshed_stage = dialog.stories.topLevelItem(0).child(0).child(0)
            self.assertEqual(refreshed_stage.text(0), long_title_label)
            self.assertEqual(dialog.selected_story_ids(), (first.selection_id,))

            dialog._job = dialog.job_store.create_or_resume(
                content, (first.selection_id,)
            )
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._show_phase(
                "Generating offline audio", "", "Finished lines are saved."
            )
            dialog._progress_snapshot = OfflineGenerationProgress()
            dialog._render_progress_story_readiness()
            progress_stage = dialog.progress_story_readiness.topLevelItem(0).child(0)
            self.assertEqual(progress_stage.text(0), refreshed_stage.text(0))
            self.assertIn("A Story - Stage 1", progress_stage.toolTip(0))
            dialog.workflow.finish()
            dialog.close()

    def test_stage_tree_expansion_survives_filter_and_refresh(self):
        with TemporaryDirectory() as temporary_directory:
            content, dialog = self._nested_stage_dialog(Path(temporary_directory))

            category = dialog.stories.topLevelItem(0)
            story = category.child(0)
            self.assertTrue(category.isExpanded())
            self.assertFalse(story.isExpanded())
            self.assertEqual(dialog.expand_stories_button.text(), "Expand all")
            dialog.expand_stories_button.click()
            self.assertEqual(dialog.expand_stories_button.text(), "Collapse all")
            self.assertTrue(category.isExpanded())
            self.assertTrue(story.isExpanded())
            dialog.expand_stories_button.click()
            self.assertFalse(category.isExpanded())
            self.assertFalse(story.isExpanded())

            story.setCheckState(0, Qt.CheckState.Checked)
            selected = ("story:stage:1", "story:stage:2")
            self.assertEqual(dialog.selected_story_ids(), selected)
            dialog.expand_stories_button.click()
            self.assertEqual(dialog.selected_story_ids(), selected)

            dialog.expand_stories_button.click()
            dialog.story_search.setText("Episode 2")
            self.assertTrue(story.isExpanded())
            self.assertEqual(dialog.expand_stories_button.text(), "Collapse all")
            dialog.expand_stories_button.click()
            self.assertFalse(story.isExpanded())
            dialog.story_selection_header.checkbox.click()
            self.assertFalse(category.isExpanded())
            self.assertFalse(story.isExpanded())
            dialog._refresh_story_statuses()
            self.assertFalse(story.isExpanded())
            dialog.story_search.clear()
            self.assertFalse(story.isExpanded())
            dialog._populate_stories(content)
            self.assertFalse(dialog.stories.topLevelItem(0).child(0).isExpanded())
            dialog.expand_stories_button.click()
            dialog._populate_stories(content)
            self.assertTrue(dialog.stories.topLevelItem(0).child(0).isExpanded())

    def test_restored_stages_are_revealed_without_resetting_later_navigation(self):
        for asynchronous, catalog_error in (
            (False, False),
            (True, False),
            (False, True),
        ):
            with (
                self.subTest(asynchronous=asynchronous, catalog_error=catalog_error),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                content = inspect_story_index(write_story_index(root / "content"))
                stages = tuple(
                    replace(
                        content.selections[0],
                        selection_id=f"story:stage:{index}",
                        title=f"A Story - Episode {index}",
                        kind="main_story",
                        order=index,
                        parent_story_id="story",
                        parent_story_title="A Story",
                    )
                    for index in range(1, 31)
                )
                content = replace(content, selections=stages)
                selected_ids = (stages[25].selection_id, stages[29].selection_id)
                jobs = PregenerationJobStore(root / "jobs")
                jobs.save_selection(content, selected_ids)
                pool = ManualThreadPool()
                with (
                    patch(
                        "vntts.pregeneration.ui.dialog.discover_game_content",
                        return_value=ContentDiscovery((content,)),
                    ),
                    patch.object(
                        jobs.catalog,
                        "story_jobs",
                        wraps=jobs.catalog.story_jobs,
                        side_effect=OSError("Catalog temporarily unavailable")
                        if catalog_error
                        else None,
                    ) as latest,
                ):
                    dialog = OfflineAudioPreparationDialog(
                        AppSettings(),
                        discovery=(
                            None
                            if asynchronous
                            else lambda: ContentDiscovery((content,))
                        ),
                        job_store=jobs,
                        thread_pool=pool,
                    )
                    self.addCleanup(dialog.deleteLater)
                    dialog.resize(620, 440)
                    dialog.show()
                    self.application.processEvents()
                    if asynchronous:
                        self.run_next_task(pool)
                    if catalog_error:
                        self.assertIsInstance(
                            dialog._preparation_catalog_error, OSError
                        )
                        self.assertEqual(dialog.selected_story_ids(), ())
                        latest.side_effect = None
                        dialog.refresh_sources.click()
                        self.application.processEvents()

                tree = dialog.stories
                category = tree.topLevelItem(0)
                story = category.child(0)
                selected = story.child(25)
                self.assertEqual(dialog.selected_story_ids(), selected_ids)
                self.assertTrue(dialog.story_selection_header.checkbox.isVisible())
                self.assertIs(tree.currentItem(), selected)
                self.assertTrue(category.isExpanded())
                self.assertTrue(story.isExpanded())
                rectangle = tree.visualItemRect(selected)
                self.assertFalse(rectangle.isEmpty())
                self.assertTrue(tree.viewport().rect().contains(rectangle))
                self.assertGreater(tree.verticalScrollBar().value(), 0)

                tree.verticalScrollBar().setValue(0)
                dialog._refresh_story_statuses()
                self.application.processEvents()
                self.assertEqual(tree.verticalScrollBar().value(), 0)
                self.assertTrue(story.isExpanded())

                with patch(
                    "vntts.pregeneration.ui.dialog.discover_game_content",
                    return_value=ContentDiscovery((content,)),
                ):
                    for collapsed in (False, True):
                        with self.subTest(collapsed=collapsed):
                            if collapsed:
                                story.setExpanded(False)
                                dialog._refresh_story_statuses()
                                self.assertFalse(story.isExpanded())
                            else:
                                tree.setCurrentItem(story.child(14))
                                tree.verticalScrollBar().setValue(
                                    tree.verticalScrollBar().maximum() // 2
                                )
                                self.assertGreater(tree.verticalScrollBar().value(), 0)
                            scroll_position = tree.verticalScrollBar().value()
                            dialog.refresh_sources.click()
                            if asynchronous:
                                self.run_next_task(pool)
                            else:
                                self.application.processEvents()
                            story = tree.topLevelItem(0).child(0)
                            self.assertEqual(
                                tree.verticalScrollBar().value(), scroll_position
                            )
                            self.assertEqual(story.isExpanded(), not collapsed)
                            if not collapsed:
                                self.assertIs(tree.currentItem(), story.child(14))
                            self.assertEqual(dialog.selected_story_ids(), selected_ids)
                dialog.close()

    def test_story_search_matches_visible_character_and_episode_title(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)

            for query in ("Aderyn", "Wandering Child"):
                dialog.story_search.setText(query)
                self.assertEqual(
                    [not dialog.stories.item(row).isHidden() for row in range(2)],
                    [False, True],
                )

    def test_story_group_checkbox_and_filtered_bulk_selection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = story_filter_content(
                inspect_story_index(write_story_index(root / "content"))
            )
            second_character = replace(
                content.selections[0],
                selection_id="character-2",
                title="A Second Character Story",
                order=3,
            )
            content = replace(
                content, selections=(*content.selections, second_character)
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            group = dialog.stories.topLevelItem(2)

            with patch.object(
                dialog, "_selection_changed", wraps=dialog._selection_changed
            ) as selection_changed:
                group.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(selection_changed.call_count, 1)
            self.assertEqual(
                dialog.selected_story_ids(), ("character-1", "character-2")
            )
            dialog.story_search.setText("A Second Character Story")
            self.assertEqual(
                dialog.clear_story_selection_button.text(), "Clear selection"
            )
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.selected_story_ids(), ("character-1",))
            self.assertEqual(group.checkState(0), Qt.CheckState.Unchecked)
            group.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(group.checkState(0), Qt.CheckState.Checked)
            group.setCheckState(0, Qt.CheckState.Unchecked)
            self.assertEqual(dialog.selected_story_ids(), ("character-1",))
            dialog.clear_story_selection_button.click()
            group.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(dialog.selected_story_ids(), ("character-2",))
            dialog.story_search.clear()
            self.assertEqual(group.checkState(0), Qt.CheckState.PartiallyChecked)
            group.setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(
                dialog.selected_story_ids(), ("character-1", "character-2")
            )
            dialog.story_search.clear()
            self.assertEqual(group.checkState(0), Qt.CheckState.Checked)

    def test_story_group_keyboard_and_refresh_preserve_expansion(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = story_filter_content(
                inspect_story_index(write_story_index(root / "content"))
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            group = dialog.stories.topLevelItem(2)
            dialog.stories.setCurrentItem(group)
            dialog.stories.setFocus()
            QTest.keyClick(dialog.stories, Qt.Key.Key_Left)
            self.assertFalse(group.isExpanded())
            QTest.keyClick(dialog.stories, Qt.Key.Key_Right)
            self.assertTrue(group.isExpanded())
            QTest.keyClick(dialog.stories, Qt.Key.Key_Space)
            self.assertEqual(dialog.selected_story_ids(), ("character-1",))
            group.setExpanded(False)
            dialog._populate_stories(content)
            self.assertFalse(dialog.stories.topLevelItem(2).isExpanded())
            self.assertEqual(dialog.selected_story_ids(), ("character-1",))

    def _open_story_library(self, *, prepared=False):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        if prepared:
            job = jobs.mark_prepared(jobs.create_or_resume(content, ("main-1",)))
            jobs.catalog.save_story_audio(
                content.catalog_story_index_sha256,
                "active.json",
                job.job_id,
                [("main-1", 1, 1, 0, 0, 0, 0, False)],
            )
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            AppSettings(
                game_pack=str(jobs.root / "active.json") if prepared else None,
                audio_source_policy="prefer-generated",
            ),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            thread_pool=pool,
        )
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        return dialog, pool

    def test_filtered_category_limits_the_job_but_story_checkbox_includes_all_episodes(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, dialog = self._nested_stage_dialog(
            root, thread_pool=ManualThreadPool()
        )
        category = dialog.stories.topLevelItem(0)
        story = category.child(0)
        dialog.story_search.setText("Wandering Child")
        self.assertTrue(story.child(0).isHidden())
        category.setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual(category.checkState(0), Qt.CheckState.Checked)
        self.assertEqual(story.checkState(0), Qt.CheckState.PartiallyChecked)
        self.assertEqual(dialog.selected_story_ids(), ("story:stage:2",))
        story.setCheckState(0, Qt.CheckState.Checked)
        self.assertEqual(
            dialog.selected_story_ids(), ("story:stage:1", "story:stage:2")
        )
        category.setCheckState(0, Qt.CheckState.Unchecked)
        self.assertEqual(dialog.selected_story_ids(), ("story:stage:1",))
        dialog.clear_story_selection_button.click()
        category.setCheckState(0, Qt.CheckState.Checked)
        dialog.continue_button.click()
        self.assertEqual(dialog.job().selected_story_ids, ("story:stage:2",))
        self.assertEqual(
            dialog.job().selected_line_ids, tuple(content.selections[1].line_ids)
        )

    def test_checking_a_collapsed_story_prepares_all_its_episodes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, dialog = self._nested_stage_dialog(
            root, thread_pool=ManualThreadPool()
        )
        dialog.show()
        self.application.processEvents()
        tree = dialog.stories
        story = tree.topLevelItem(0).child(0)
        cell = tree.visualRect(tree.indexFromItem(story, 0))
        QTest.mouseClick(
            tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=QPoint(cell.left() + tree.indentation() // 2, cell.center().y()),
        )
        self.assertFalse(story.isExpanded())
        self.assertEqual(story.checkState(0), Qt.CheckState.Checked)
        self.assertEqual(dialog.story_filter_status.text(), "2 of 2 episodes selected")
        dialog.story_search.setText("Wandering Child")
        self.assertTrue(story.child(0).isHidden())
        self.assertIn("1 selected episode is hidden", dialog.hidden_story_notice.text())
        dialog.hidden_story_notice.click()
        self.assertEqual(dialog.story_filter.currentData(), "selected")
        self.assertFalse(story.child(0).isHidden())
        self.assertFalse(story.child(1).isHidden())
        dialog.continue_button.click()
        self.assertEqual(
            dialog.job().selected_story_ids,
            tuple(episode.selection_id for episode in content.selections),
        )

    def test_parent_story_selection_and_partial_choice_prepare_checked_episodes(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, dialog = self._nested_stage_dialog(
            root, thread_pool=ManualThreadPool()
        )
        dialog.show()
        self.application.processEvents()
        tree = dialog.stories
        story = tree.topLevelItem(0).child(0)
        first, second = story.child(0), story.child(1)
        self.assertTrue(dialog.story_selection_header.checkbox.isVisible())
        self.assertTrue(first.flags() & Qt.ItemFlag.ItemIsUserCheckable)
        self.assertTrue(second.flags() & Qt.ItemFlag.ItemIsUserCheckable)
        QTest.mouseClick(
            tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=tree.visualRect(tree.indexFromItem(story, 0)).center(),
        )
        self.assertTrue(story.isExpanded())
        self.assertEqual(dialog.selected_story_ids(), ())
        QTest.keyClick(tree, Qt.Key.Key_Space)
        self.assertEqual(
            dialog.selected_story_ids(), ("story:stage:1", "story:stage:2")
        )
        self.assertEqual(story.checkState(0), Qt.CheckState.Checked)
        self.assertTrue(story.isExpanded())
        tree.setCurrentItem(first)
        QTest.keyClick(tree, Qt.Key.Key_Space)
        self.assertEqual(dialog.selected_story_ids(), ("story:stage:2",))
        self.assertEqual(dialog.story_filter_status.text(), "1 of 2 episodes selected")
        self.assertEqual(story.checkState(0), Qt.CheckState.PartiallyChecked)
        self.assertEqual(
            dialog.story_selection_header.checkbox.checkState(),
            Qt.CheckState.PartiallyChecked,
        )

        for item, column in ((second, 0), (first, 1)):
            QTest.mouseClick(
                tree.viewport(),
                Qt.MouseButton.LeftButton,
                pos=tree.visualRect(tree.indexFromItem(item, column)).center(),
            )
            self.assertEqual(dialog.selected_story_ids(), ("story:stage:2",))
            self.assertEqual(dialog.viewed_story.toolTip(), item.toolTip(0))
        self.assertEqual(dialog.viewed_selection.text(), "Not selected")
        self.assertIsNone(dialog.job())
        self.assertTrue(dialog.continue_button.isEnabled())
        dialog.continue_button.click()
        self.assertEqual(dialog.job().selected_story_ids, ("story:stage:2",))
        self.assertEqual(dialog.job().selected_line_ids, content.selections[1].line_ids)

    def test_search_return_focuses_a_result_without_changing_checked_stories(self):
        from vntts.dashboard_ui import ControlDashboard

        dialog, _ = self._open_story_library()
        dashboard = ControlDashboard(AppSettings())
        self.addCleanup(dashboard.deleteLater)
        dashboard.embed_preparation(dialog)
        dashboard.show()
        dashboard.activateWindow()
        self.application.processEvents()
        dialog.stories.setCurrentRow(0)
        QTest.keyClick(dialog.stories, Qt.Key.Key_Space)
        self.assertTrue(dialog.continue_button.isEnabled())
        dialog.continue_button.setDefault(True)
        pressed = Mock()
        dialog.continue_button.pressed.connect(pressed)
        search = dialog.story_search
        # Rhiannon also speaks in the first story, so that search has two matches.
        for query, expected_row in (("Wandering Child", 1), ("Rhiannon", 0)):
            search.setFocus()
            search.setText(query)
            QTest.keyClick(search, Qt.Key.Key_Return)
            self.assertTrue(dialog.stories.hasFocus())
            self.assertIs(
                dialog.stories.current_story_item(), dialog.stories.item(expected_row)
            )
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))
            self.assertIsNone(dialog.job())
            pressed.assert_not_called()
        search.setFocus()
        search.setText("no matches")
        QTest.keyClick(search, Qt.Key.Key_Return)
        self.assertTrue(search.hasFocus())
        self.assertEqual(dialog.selected_story_ids(), ("main-1",))
        self.assertIsNone(dialog.job())
        pressed.assert_not_called()

    def test_ready_checked_story_remains_readable_when_hidden_by_status_filter(self):
        dialog, pool = self._open_story_library(prepared=True)
        self.assertEqual(pool.tasks, [])
        self.assertEqual(dialog.continue_button.text(), "Start reading")
        dialog.story_filter.setCurrentIndex(dialog.story_filter.findData("not_started"))
        item = dialog.stories.item(0)
        self.assertTrue(item.isHidden())
        self.assertTrue(dialog.hidden_story_notice.isVisible())
        self.assertEqual(dialog.selected_story_ids(), ("main-1",))
        self.assertTrue(dialog.story_details.isHidden())
        self.assertTrue(dialog.continue_button.isEnabled())
        self.assertEqual(dialog.continue_button.text(), "Start reading")

    def test_fresh_catalog_starts_with_no_story_selected(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)

            self.assertEqual(dialog.selected_story_ids(), ())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertTrue(dialog.edit_story_voices.isHidden())
            self.assertIn(
                "Stories: No stories selected.", plain_label_text(dialog.story_context)
            )

    def test_preparing_one_story_creates_job_for_only_that_story(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)

            self.assertIsNone(dialog.job())
            self.assertFalse(dialog.has_pending_work())
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(dialog.continue_button.text(), "Choose voices")
            self.assertTrue(dialog.edit_story_voices.isHidden())
            self.assertEqual(
                dialog.continue_button.property("vnttsActionIcon"), "wand-sparkles"
            )
            dialog.continue_button.click()
            self.assertEqual(dialog.job().selected_story_ids, ("main-1",))

    def _assert_compact_story_layout_at_font_sizes(self, dialog, dashboard):
        default_font = dashboard.font()
        for large_text in (False, True):
            font = dashboard.font()
            font.setPointSize(22 if large_text else default_font.pointSize())
            dashboard.setFont(font)
            for notice in (False, True):
                with self.subTest(large_text=large_text, notice=notice):
                    if notice:
                        dialog._set_resume_error(
                            "Unable to save preparation", "unbroken-error-" * 30
                        )
                    else:
                        dialog._clear_resume_error()
                    dashboard.resize(480, 340)
                    # A wrapped row can post another resize to the dashboard stack.
                    self.application.processEvents(
                        QEventLoop.ProcessEventsFlag.AllEvents, 1000
                    )
                    row_height = dialog.stories.visualItemRect(
                        dialog.stories.topLevelItem(0)
                    ).height()
                    self.assertGreaterEqual(
                        dialog.stories.viewport().height(), 5 * row_height
                    )
                    self.assertLess(
                        dialog.stories.geometry().bottom(),
                        dialog.story_details.geometry().top(),
                    )
                    self.assertGreaterEqual(
                        dialog.story_filter_status.width(),
                        dialog.story_filter_status.minimumSizeHint().width(),
                    )
                    for widget in (
                        dialog.engine_choice,
                        dialog.viewed_story,
                        dialog.viewed_selection,
                        dialog.story_audio_status,
                        dialog.selection_line_count,
                        dialog.stories,
                        dialog.story_selection_header.checkbox,
                        dialog.story_filter_status,
                        dialog.clear_story_selection_button,
                        dialog.buttons,
                    ):
                        self.assertTrue(widget.isVisibleTo(dashboard))
                        origin = widget.mapTo(dashboard, QPoint(0, 0))
                        self.assertGreaterEqual(origin.x(), 0)
                        self.assertGreaterEqual(origin.y(), 0)
                        self.assertLessEqual(
                            origin.x() + widget.width(), dashboard.width()
                        )
                        self.assertLessEqual(
                            origin.y() + widget.height(), dashboard.height()
                        )

    def test_story_controls_are_compact_and_copy_full_details(self):
        from vntts.dashboard_ui import ControlDashboard

        with TemporaryDirectory() as temporary_directory:
            content = story_filter_content(
                inspect_story_index(write_story_index(Path(temporary_directory)))
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(Path(temporary_directory) / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog.stories.setCurrentRow(0)
            coverage = StoryAudioCoverage("Main story", None, missing=2)
            dialog._audio_index.entries["main-1"] = (
                coverage,
                None,
                None,
            )
            dialog._story_audio_changed()
            dashboard = ControlDashboard(AppSettings())
            dashboard.embed_preparation(dialog)
            self.addCleanup(dashboard.deleteLater)
            dashboard.resize(620, 440)
            dashboard.show()
            self.application.processEvents()

            self.assertFalse(dialog.game_source_menu.isVisible())
            self.assertTrue(dialog.selection_notice_scroll.isHidden())
            for widget in (
                dialog.model_label,
                dialog.engine_choice,
                dialog.models_button,
                dialog.story_audio_status,
            ):
                self.assertTrue(widget.isVisibleTo(dashboard))
                self.assertFalse(dialog.selection_notice_scroll.isAncestorOf(widget))
            self.assertEqual(
                dialog.model_label.mapTo(dashboard, QPoint(0, 0)).x(),
                dialog.game_source_button.mapTo(dashboard, QPoint(0, 0)).x(),
            )
            self.assertGreaterEqual(
                dialog.story_audio_status.mapTo(dialog, QPoint(0, 0)).y(),
                dialog.stories.mapTo(dialog, QPoint(0, 0)).y()
                + dialog.stories.height(),
            )
            self.assertTrue(dialog.engine_choice.currentText())
            self.assertFalse(dialog.narrator_panel.isVisibleTo(dashboard))
            self.assertFalse(dialog.content_scroll.isVisibleTo(dashboard))
            row_height = dialog.stories.visualItemRect(
                dialog.stories.topLevelItem(0)
            ).height()
            self.assertGreater(row_height, 0)
            self.assertGreaterEqual(dialog.stories.viewport().height(), 5 * row_height)
            self.assertNotIn("story-index", dialog.source_summary.text())
            dialog.story_selection_header.checkbox.click()
            self.application.processEvents()
            self.assertTrue(dialog.selection_line_count.isVisibleTo(dashboard))
            self.assertFalse(dialog.rematch_voices.isVisibleTo(dashboard))
            self.assertTrue(dialog.engine_choice.isVisibleTo(dashboard))
            self.assertTrue(
                dialog.story_filter_status.textInteractionFlags()
                & Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            self.assertTrue(
                dialog.story_audio_status.textInteractionFlags()
                & Qt.TextInteractionFlag.TextSelectableByMouse
            )
            self.assertTrue(
                all(
                    "Audio needed" in dialog.stories.item(row).text(1)
                    for row in range(dialog.stories.count())
                )
            )
            error = "unbroken-error-" * 12
            dialog._set_resume_error("Unable to save preparation", error)
            self.application.processEvents()
            self.assertTrue(dialog.selection_notice_scroll.isVisibleTo(dashboard))
            error_origin = dialog.selection_status.mapTo(
                dialog.selection_notice_scroll.viewport(), QPoint(0, 0)
            )
            self.assertGreaterEqual(error_origin.y(), 0)
            self.assertLess(
                error_origin.y(), dialog.selection_notice_scroll.viewport().height()
            )
            self.assertEqual(
                dialog.resume_status.text(), f"Unable to save preparation: {error}"
            )
            dialog.copy_resume_error.click()
            self.assertEqual(
                self.application.clipboard().text(),
                f"Unable to save preparation: {error}",
            )

            self._assert_compact_story_layout_at_font_sizes(dialog, dashboard)

    def test_story_rows_and_actions_stay_visible_when_error_notice_scrolls(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = story_filter_content(
                inspect_story_index(write_story_index(root / "content"))
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog.stories.setCurrentRow(0)
            coverage = StoryAudioCoverage("Main story", None, missing=2)
            dialog._audio_index.entries["main-1"] = (
                coverage,
                None,
                None,
            )
            dialog._story_audio_changed()
            default_font = dialog.font()
            dialog.stories.expandAll()
            dialog.show()

            def assert_fixed_controls_visible():
                self.application.processEvents(
                    QEventLoop.ProcessEventsFlag.AllEvents, 1000
                )
                for widget in (
                    dialog.engine_choice,
                    dialog.story_audio_status,
                    dialog.selection_line_count,
                    dialog.stories.viewport(),
                    dialog.story_selection_header.checkbox,
                    dialog.clear_story_selection_button,
                    dialog.continue_button,
                    dialog.cancel_button,
                ):
                    with self.subTest(
                        widget=widget.accessibleName() or widget.objectName()
                    ):
                        self.assertTrue(widget.isVisibleTo(dialog))
                        origin = widget.mapTo(dialog, QPoint(0, 0))
                        self.assertGreaterEqual(origin.x(), 0)
                        self.assertGreaterEqual(origin.y(), 0)
                        self.assertLessEqual(
                            origin.x() + widget.width(), dialog.width()
                        )
                        self.assertLessEqual(
                            origin.y() + widget.height(), dialog.height()
                        )
                index = dialog.stories.model().index(0, 0)
                row_heights = []
                for _ in range(5):
                    self.assertTrue(index.isValid())
                    rectangle = dialog.stories.visualRect(index)
                    self.assertGreater(rectangle.height(), 0)
                    row_heights.append(rectangle.height())
                    self.assertLess(
                        rectangle.bottom(), dialog.stories.viewport().height()
                    )
                    index = dialog.stories.indexBelow(index)
                self.assertGreaterEqual(
                    dialog.stories.viewport().height(), sum(row_heights)
                )

            for width, height, large_text in (
                (860, 560, False),
                (620, 440, False),
                (480, 340, False),
                (620, 440, True),
            ):
                with self.subTest(size=(width, height), large_text=large_text):
                    font = dialog.font()
                    font.setPointSize(22 if large_text else default_font.pointSize())
                    dialog.setFont(font)
                    dialog.resize(width, height)
                    dialog.stories.verticalScrollBar().setValue(0)
                    self.application.processEvents()
                    assert_fixed_controls_visible()

                    dialog._set_resume_error(
                        "Unable to save preparation", "Preparation details\n" * 24
                    )
                    self.application.processEvents()
                    self.assertTrue(dialog.selection_notice_scroll.isVisibleTo(dialog))
                    assert_fixed_controls_visible()
                    scroll = dialog.selection_notice_scroll.verticalScrollBar()
                    self.assertGreater(scroll.maximum(), 0)
                    self.assertLessEqual(
                        dialog.selection_notice_scroll.height(),
                        dialog.selection_notice_scroll.maximumHeight(),
                    )
                    scroll.setValue(scroll.maximum())
                    self.application.processEvents()
                    self.assertEqual(scroll.value(), scroll.maximum())
                    self.assertFalse(
                        dialog.selection_notice_scroll.isAncestorOf(
                            dialog.story_audio_status
                        )
                    )
                    assert_fixed_controls_visible()
                    dialog._clear_resume_error()
                    self.application.processEvents()
                    self.assertTrue(dialog.selection_notice_scroll.isHidden())

    def test_unstarted_story_selection_survives_close_without_creating_jobs(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            other = replace(content, story_index_sha256="b" * 64, game="Other game")

            def reopen():
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: ContentDiscovery((content, other)),
                    job_store=PregenerationJobStore(root / "jobs"),
                )
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                return dialog

            first = reopen()
            first.clear_story_selection_button.click()
            self._source_actions(first)[1].trigger()
            first.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            first.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
            first.close()
            second = reopen()
            self.assertEqual(second.selected_story_ids(), ())
            self.assertFalse(second.continue_button.isEnabled())
            self._source_actions(second)[1].trigger()
            self.assertEqual(second.selected_story_ids(), ("main-1",))
            self.assertEqual(second.job_store.jobs_for_content(content), ())
            self.assertEqual(second.job_store.story_statuses(other), {})
            second.close()

    def test_continue_shows_selection_save_failure_and_allows_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=store,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            dialog.story_selection_header.checkbox.click()
            self.assertTrue(dialog.continue_button.isEnabled())
            with patch.object(
                store, "save_selection", side_effect=OSError("Disk is full")
            ):
                dialog.continue_button.click()
            self.application.processEvents()
            self.assertIsNone(dialog.job())
            self.assertTrue(dialog.selection_status.isVisibleTo(dialog))
            self.assertIn("Disk is full", dialog.selection_status.text())
            dialog.continue_button.click()
            self.assertIsNotNone(dialog.job())
            self.assertFalse(dialog.selection_status.isVisibleTo(dialog))
            dialog.voice_runner.cancel()
            dialog.workflow.finish()
            dialog.close()

    def test_voice_confirmation_failure_is_visible_with_retry_action(self):
        with TemporaryDirectory() as directory:
            content = inspect_story_index(
                write_story_index(Path(directory) / "content")
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(), discovery=lambda: ContentDiscovery((content,))
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            dialog.workflow.stage = PreparationStage.PLANNING_VOICES
            dialog._show_waiting_phase(
                "Matching voices", "Please wait", "Nothing has been generated."
            )
            dialog.workflow.finish()
            dialog.show()
            with patch.object(
                dialog,
                "_voice_choices",
                side_effect=OSError("Voice data could not be read"),
            ):
                dialog._show_voice_confirmation(empty_voice_plan())
            self.application.processEvents()
            self.assertTrue(dialog.selection_status.isVisibleTo(dialog))
            self.assertIn(
                "Voice data could not be read", dialog.selection_status.text()
            )
            self.assertEqual(dialog.continue_button.text(), "Retry voice matching")
            self.assertEqual(
                dialog.continue_button.property("vnttsActionIcon"), "refresh-cw"
            )
            self.assertTrue(dialog.continue_button.isVisibleTo(dialog))
            self.assertTrue(dialog.continue_button.isEnabled())
            self.assertFalse(dialog.progress_panel.isVisibleTo(dialog))
            self.assertFalse(dialog.content_scroll.isVisibleTo(dialog))
            dialog.close()

    def test_selection_save_failure_keeps_previous_draft_and_allows_retry(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            store.save_selection(content, ("rhiannon",))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=store,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            dialog.clear_story_selection_button.click()
            with patch.object(
                store, "save_selection", side_effect=PermissionError("read only")
            ):
                dialog._continue_requested()
                self.assertIsNone(dialog.job())
                self.assertIn("Unable to save", dialog.selection_status.text())
                self.assertTrue(dialog.selection_status.isVisibleTo(dialog))
                with patch(
                    "vntts.pregeneration.ui.dialog.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Cancel,
                ):
                    dialog.close()
                self.assertTrue(dialog.isVisible())
                self.assertFalse(dialog.audition_service._closed)
                self.assertEqual(store.selection_for_content(content), ("rhiannon",))
            dialog.close()
            self.assertFalse(dialog.isVisible())
            self.assertEqual(store.selection_for_content(content), ())
            dialog.show()
            dialog.story_selection_header.checkbox.click()
            with (
                patch.object(
                    store, "save_selection", side_effect=PermissionError("read only")
                ),
                patch(
                    "vntts.pregeneration.ui.dialog.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Discard,
                ) as prompt,
            ):
                dialog.close()
            prompt.assert_called_once()
            self.assertFalse(dialog.isVisible())
            self.assertEqual(store.selection_for_content(content), ())

    def test_damaged_story_selection_is_visible_and_does_not_select_every_story(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            path = (
                store.root / "selections" / f"{content.catalog_story_index_sha256}.json"
            )
            write_versioned_json(path, 2, {"selected_story_ids": ["rhiannon"]})
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=store,
            )
            self.addCleanup(dialog.deleteLater)
            self.assertEqual(dialog.selected_story_ids(), ())
            self.assertEqual(dialog.stories.count(), len(content.selections))
            self.assertIn("Unable to restore", dialog.selection_status.text())
            self.assertIn("back up", dialog.selection_status.text())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertFalse(dialog.edit_story_voices.isEnabled())
            dialog._continue_requested()
            self.assertFalse(store.catalog.path.exists())
            dialog.close()
            with self.assertRaises(PregenerationSetupError):
                store.selection_for_content(content)

    def test_viewed_story_audio_is_separate_from_the_checked_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            main_story, character = content.selections
            title = "Rhiannon " + "A long story title " * 20
            content = replace(
                content, selections=(main_story, replace(character, title=title))
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            main, other = dialog.stories.item(0), dialog.stories.item(1)
            main.setCheckState(0, Qt.CheckState.Checked)
            dialog._audio_index.entries["rhiannon"] = (
                StoryAudioCoverage("Rhiannon", None, generated=1),
                None,
                None,
            )
            dialog._refresh_story_statuses()
            action = dialog.continue_button.text()
            lines = dialog.selection_line_count.text()
            dialog.stories.setCurrentItem(other, 1)
            self.application.processEvents()
            self.assertTrue(dialog.story_details.isVisible())
            self.assertIn(other.text(0), dialog.viewed_story.accessibleName())
            self.assertIn(title, dialog.viewed_story.toolTip())
            self.assertNotIn(title, dialog.viewed_story.text())
            self.assertEqual(dialog.viewed_selection.text(), "Not selected")
            self.assertIn("1 saved recording", dialog.story_audio_status.text())
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))
            self.assertEqual(dialog.selection_line_count.text(), lines)
            self.assertEqual(dialog.continue_button.text(), action)

            QTest.keyClick(dialog.stories, Qt.Key.Key_Space)
            self.assertEqual(dialog.viewed_selection.text(), "Selected")
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))
            dialog.story_search.setText("MAIN STORY")
            self.assertTrue(dialog.story_details.isHidden())
            self.assertIn(
                "1 selected story is hidden", dialog.hidden_story_notice.text()
            )
            dialog.stories.setCurrentItem(main)
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.viewed_selection.text(), "Not selected")
            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            dialog.clear_story_selection_button.click()
            self.assertEqual(dialog.selected_story_ids(), ())
            self.assertFalse(dialog.continue_button.isEnabled())
            dialog.stories.setCurrentItem(main.parent())
            self.assertTrue(dialog.story_details.isHidden())

    def test_highlighting_unchecked_stories_does_not_queue_audio_checks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.show()
            for row in range(dialog.stories.count()):
                dialog.stories.setCurrentRow(row)
                QTest.qWait(1)
                self.assertEqual(pool.tasks, [])
                self.assertFalse(dialog.audio_index_runner.active)
                self.assertTrue(dialog.story_audio_status.isHidden())
            self.assertEqual(dialog.selected_story_ids(), ())
            self.assertFalse(dialog.continue_button.isEnabled())
            self.assertIsNone(dialog.job())

    def test_preparation_error_is_not_mislabeled_as_damaged_saved_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog._job = dialog.job_store.create_or_resume(content, ("main-1",))
            error = RuntimeError("Qwen could not prepare the reference")
            dialog._set_resume_error("Unable to prepare", error)
            dialog._preparation_paused("Preparation paused", error)
            self.assertEqual(dialog._audio_index.entries, {})
            self.assertIn(str(error), dialog.resume_status.text())
            self.assertNotIn(
                "Saved audio needs attention", dialog.selection_status.text()
            )

    def test_ready_filter_and_actions_use_catalog_even_without_a_previous_selection(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(content, ("main-1", "rhiannon"))
        jobs.save_selection(content, ())
        checksum = content.catalog_story_index_sha256
        path = jobs.root / job.job_id / "game-packs" / "pack-a" / "game-pack.json"
        jobs.catalog.save_story_audio(
            checksum,
            path.relative_to(jobs.root).as_posix(),
            job.job_id,
            [
                ("main-1", 1, 1, 0, 0, 0, 0, True),
                ("rhiannon", 0, 0, 1, 0, 0, 0, False),
            ],
        )
        pool = ManualThreadPool()
        with patch.object(
            jobs, "published_packs", side_effect=AssertionError("unexpected scan")
        ):
            dialog = OfflineAudioPreparationDialog(
                AppSettings(audio_source_policy="prefer-game-audio"),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            self.assertEqual(dialog.selected_story_ids(), ())
            dialog.story_filter.setCurrentIndex(dialog.story_filter.findData("ready"))
            first, second = dialog.stories.item(0), dialog.stories.item(1)
            self.assertFalse(first.isHidden())
            self.assertFalse(second.isHidden())
            self.assertEqual(second.text(1), "Ready with live speech")
            with patch.object(
                jobs.catalog,
                "story_audio",
                side_effect=AssertionError("selection query"),
            ):
                dialog.stories.setCurrentItem(second)
                self.assertIn(
                    "1 line uses live speech", dialog.story_audio_status.text()
                )
                dialog.story_selection_header.checkbox.click()
                self.assertEqual(dialog.continue_button.text(), "View results")
                first.setCheckState(0, Qt.CheckState.Unchecked)
                first.setCheckState(0, Qt.CheckState.Checked)
                self.assertEqual(dialog.continue_button.text(), "View results")
            settings = dialog.settings.updated(game_pack=str(path))
            dialog.apply_playback_settings(settings)
            self.assertEqual(dialog.continue_button.text(), "Start reading")
            dialog.apply_playback_settings(settings.updated(force_live_narrator=True))
            self.assertEqual(first.text(1), "Needs attention")
            self.assertEqual(dialog.continue_button.text(), "View results")
            dialog.apply_playback_settings(settings)
            self.assertEqual(dialog.continue_button.text(), "Start reading")
            dialog.apply_playback_settings(dialog.settings)
            self.assertEqual(dialog.continue_button.text(), "View results")
            self.application.processEvents()
            self.assertEqual(pool.tasks, [])

    def test_overlapping_packs_require_one_common_manifest_and_survive_owner_cleanup(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        first = jobs.create_or_resume(content, ("main-1",))
        other = jobs.create_or_resume(content, ("rhiannon",))
        checksum = content.catalog_story_index_sha256
        main = ("main-1", 1, 1, 0, 0, 0, 0, False)
        character = ("rhiannon", 0, 1, 0, 0, 0, 0, False)
        jobs.catalog.save_story_audio(
            checksum, "both.json", other.job_id, [main, character]
        )
        jobs.catalog.save_story_audio(checksum, "main.json", first.job_id, [main])
        jobs.save_selection(content, ("main-1", "rhiannon"))
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            thread_pool=ManualThreadPool(),
        )
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(
            dialog._saved_manifest_for_selection(), jobs.root / "both.json"
        )
        jobs.catalog.mark_audio_cleared({first.job_id})
        dialog.refresh()
        self.assertEqual(dialog.continue_button.text(), "View results")
        jobs.catalog.mark_audio_cleared({other.job_id})
        dialog.refresh()
        self.assertEqual(dialog.continue_button.text(), "Choose voices")
        self.assertEqual(dialog.stories.item(0).text(1), "Audio needed")

    def test_incomplete_recordings_offer_resume_even_if_every_line_has_a_take(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_story_index(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(content, ("main-1",))
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((content,)),
            job_store=jobs,
            thread_pool=ManualThreadPool(),
        )
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(dialog.stories.item(0).text(1), "Audio needed")
        jobs.catalog.save_story_audio(
            content.catalog_story_index_sha256,
            job.job_id,
            job.job_id,
            [("main-1", 1, 1, 0, 0, 0, 0, False)],
        )
        dialog.refresh()
        self.assertEqual(dialog.stories.item(0).text(1), "Some audio saved")
        self.assertEqual(dialog.continue_button.text(), "Resume generation")

    def test_active_preparation_and_shared_progress_report_saved_counts_and_failure(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            self.assertEqual(dialog.continue_button.text(), "Choose voices")
            updates = []
            dialog.phaseChanged.connect(updates.append)
            dialog.continue_button.click()
            self.assertTrue(dialog.continue_button.isHidden())
            self.assertTrue(
                all("Preparing" in dialog.stories.item(row).text(1) for row in range(2))
            )
            dialog._generation_input = SimpleNamespace(progress_items=3)
            dialog._render_generation_progress(
                OfflineGenerationProgress(generated=1, failed=1)
            )
            self.assertIn("2 of 3 lines processed", updates[-1])
            self.assertIn("Failed: 1", updates[-1])
            self.assertEqual(dialog.progress_story_readiness.topLevelItemCount(), 2)
            self.assertEqual(
                dialog.progress_story_readiness.topLevelItem(0).text(1), "-"
            )
            dialog._voice_plan_finished(
                None, ValueError("No character references. Import the game again.")
            )
            self.application.processEvents()
            self.assertIn("Audio needed", dialog.stories.item(0).text(1))
            self.assertIn("No character references", updates[-1])
            self.assertEqual(dialog.continue_button.text(), "Resume generation")
            self.assertEqual(
                dialog.continue_button.property("vnttsActionIcon"), "wand-sparkles"
            )
            dialog.voice_runner.cancel()

    def test_active_chapter_reports_playable_prefix_from_current_line(self):
        with TemporaryDirectory() as directory:
            content = inspect_story_index(
                write_story_index(Path(directory) / "content")
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(Path(directory) / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = dialog.job_store.create_or_resume(content, ("main-1",))
            dialog._generation_input = SimpleNamespace(progress_items=2)
            dialog._progress_snapshot = OfflineGenerationProgress(
                ready_line_ids=("reverse1999:2",)
            )
            dialog.workflow.stage = PreparationStage.GENERATING

            dialog.readingLineObserved.emit("reverse1999:2", "unused")
            self.application.processEvents()

            self.assertIn(
                "all remaining lines are playable from the current line",
                dialog.progress_story_readiness.topLevelItem(0).toolTip(1),
            )
            self.assertIn(
                "all remaining lines are playable from the current line",
                dialog.progress_story_readiness.topLevelItem(0).toolTip(1),
            )

    def test_unreported_readiness_uses_placeholders_for_stories_and_chapters(self):
        with TemporaryDirectory() as directory:
            content, dialog = self._nested_stage_dialog(Path(directory))
            dialog._job = dialog.job_store.create_or_resume(
                content, tuple(chapter.selection_id for chapter in content.selections)
            )
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._show_phase(
                "Generating offline audio", "", "Finished lines are saved."
            )
            parent = dialog.progress_story_readiness.topLevelItem(0)
            self.assertEqual(parent.text(1), "-")
            self.assertEqual(parent.child(0).text(1), "-")
            self.assertEqual(parent.child(0).text(2), "")
            self.assertIn("not been reported", parent.toolTip(1))
            self.assertEqual(
                dialog.progress_story_readiness_label.text(), "Reading availability"
            )
            self.assertTrue(dialog.progress_read_hint.isHidden())
            dialog.workflow.finish()
            dialog.close()

    def test_progress_groups_chapters_and_retains_expansion_focus_and_totals(self):
        with TemporaryDirectory() as directory:
            content, dialog = self._nested_stage_dialog(Path(directory))
            selected = tuple(chapter.selection_id for chapter in content.selections)
            first, second = content.selections
            dialog._job = dialog.job_store.create_or_resume(content, selected)
            dialog._generation_input = SimpleNamespace(progress_items=3)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._show_phase(
                "Generating offline audio", "", "Finished lines are saved."
            )
            dialog._progress_snapshot = OfflineGenerationProgress(
                ready_line_ids=(first.line_ids[0], second.line_ids[0])
            )
            dialog._render_progress_story_readiness()
            tree = dialog.progress_story_readiness
            self.assertEqual(tree.topLevelItemCount(), 1)
            parent = tree.topLevelItem(0)
            self.assertEqual(parent.text(0), "A Story")
            self.assertEqual(parent.text(1), "2/3")
            self.assertEqual(parent.text(2), "1 from selected start")
            self.assertEqual(parent.childCount(), 2)
            self.assertEqual(parent.child(0).text(0), "Episode 1: The Storm")
            self.assertEqual(parent.child(0).text(1), "1/2")
            self.assertEqual(parent.child(1).text(1), "1/1")
            self.assertTrue(parent.isExpanded())
            self.assertEqual(
                dialog.progress_story_readiness_label.text(), "1 of 2 chapters ready"
            )
            self.assertEqual(dialog.progress_game_title.text(), content.display_name)
            self.assertEqual(dialog.progress_selected_stories.text(), "1 story")
            self.assertEqual(dialog.progress_selected_chapters.text(), "2 chapters")
            dialog.show()
            tree.setFocus()
            tree.setCurrentItem(parent)
            QTest.keyClick(tree, Qt.Key.Key_Left)
            dialog._render_progress_story_readiness()
            self.assertFalse(parent.isExpanded())
            QTest.keyClick(tree, Qt.Key.Key_Right)
            self.assertTrue(parent.isExpanded())
            child = parent.child(1)
            tree.setCurrentItem(child)
            dialog._progress_snapshot = OfflineGenerationProgress(
                ready_line_ids=first.line_ids
            )
            dialog._render_progress_story_readiness()
            self.assertIs(tree.topLevelItem(0), parent)
            self.assertIs(tree.currentItem(), child)
            self.assertTrue(parent.isExpanded())
            self.assertEqual(parent.text(2), "2 from selected start")
            dialog._progress_snapshot = OfflineGenerationProgress(
                ready_line_ids=second.line_ids
            )
            dialog.readingLineObserved.emit(second.line_ids[0], "unused")
            self.application.processEvents()
            self.assertEqual(parent.text(2), "1 from current line")
            parent.setExpanded(False)
            dialog._pack_result = Mock(
                spec=OfflinePackResult,
                ready_line_ids=first.line_ids + second.line_ids,
            )
            dialog._render_progress_story_readiness()
            self.assertIs(tree.topLevelItem(0), parent)
            self.assertFalse(parent.isExpanded())
            self.assertEqual(parent.text(1), "3/3")
            self.assertEqual(parent.text(2), "All selected lines")
            self.assertEqual(parent.child(0).text(1), "2/2")
            dialog.workflow.finish()
            dialog.close()

    def test_read_during_generation_uses_the_whole_story_even_with_partial_chapters(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory()))
        content, dialog = self._nested_stage_dialog(
            root, thread_pool=ManualThreadPool()
        )
        first, second = content.selections
        parent = dialog.stories.topLevelItem(0).child(0)
        parent.setCheckState(0, Qt.CheckState.Checked)
        selected = dialog.selected_story_ids()
        dialog._job = dialog.job_store.create_or_resume(content, selected)
        _job, prepared, _generated, _items = fixture(root / "runtime")
        dialog._generation_input = replace(
            prepared,
            story_index=content.story_index,
            story_index_sha256=content.story_index_sha256,
        )
        dialog.workflow.stage = PreparationStage.GENERATING
        dialog._start_generation_progress()
        dialog.progress_timer.stop()
        reading = Mock()
        dialog.readingRequested.connect(reading)
        dialog._progress_finished(
            OfflineGenerationProgress(generated=2, ready_line_ids=first.line_ids[1:]),
            None,
        )
        tree = dialog.progress_story_readiness
        story = tree.topLevelItem(0)
        self.assertEqual(
            dialog.progress_story_readiness_label.text(), "0 of 2 chapters ready"
        )
        self.assertEqual(story.child(0).text(2), "Waiting at start")
        self.assertIn("may pause", dialog.progress_read_hint.text())
        self.assertTrue(dialog.play_ready_button.isEnabled())
        dialog._progress_finished(
            OfflineGenerationProgress(generated=2, ready_line_ids=second.line_ids), None
        )
        self.assertEqual(
            dialog.progress_story_readiness_label.text(), "1 of 2 chapters ready"
        )
        self.assertIn("generation continues", dialog.progress_read_hint.text())
        self.assertEqual(story.text(2), "Waiting at selected start")
        self.assertEqual(story.child(1).text(2), "All lines")
        self.assertFalse(story.child(1).icon(1).isNull())
        tree.setCurrentItem(story.child(1))
        dialog.play_ready_button.click()
        reading.assert_called_once_with(True)
        self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)
        self.assertEqual(dialog.job().selected_story_ids, selected)
        dialog.readingLineObserved.emit(second.line_ids[0], "digest")
        self.application.processEvents()
        self.assertEqual(story.text(2), "1 from current line")
        self.assertIn("Reading in progress", dialog.progress_read_hint.text())
        dialog._progress_finished(OfflineGenerationProgress(available=False), None)
        self.assertEqual(story.text(1), "-")
        self.assertFalse(dialog.play_ready_button.isEnabled())
        self.assertTrue(dialog.progress_read_hint.isHidden())
        dialog.workflow.finish()
        dialog._stop_generation_progress()

    def test_completed_readiness_uses_published_routes_not_the_last_progress_poll(self):
        for live in (1, 0):
            with self.subTest(live=live), TemporaryDirectory() as directory:
                content, dialog = self._nested_stage_dialog(Path(directory))
                first, second = content.selections
                dialog._job = dialog.job_store.create_or_resume(
                    content,
                    tuple(chapter.selection_id for chapter in content.selections),
                )
                ready = (
                    (first.line_ids[0], second.line_ids[0])
                    if live
                    else first.line_ids + second.line_ids
                )
                dialog._progress_snapshot = (
                    OfflineGenerationProgress(
                        ready_line_ids=first.line_ids + second.line_ids
                    )
                    if live
                    else None
                )
                pack = OfflinePackResult(
                    "id",
                    Path(directory),
                    Path(directory) / "game-pack.json",
                    Mock(pack=Mock(extensions={})),
                    len(ready),
                    live,
                    story_lines=3,
                    ready_line_ids=ready,
                )
                reading = Mock()
                dialog.readingRequested.connect(reading)
                dialog._show_generation_results(pack)

                parent = dialog.progress_story_readiness.topLevelItem(0)
                reading.assert_not_called()
                self.assertTrue(dialog.play_ready_button.isVisibleTo(dialog))
                self.assertNotIn(
                    "generation continues", dialog.play_ready_button.toolTip()
                )
                dialog.play_ready_button.click()
                reading.assert_called_once_with(False)
                self.assertEqual(parent.text(1), f"{len(ready)}/3")
                self.assertEqual(
                    dialog.progress_story_readiness_label.text(),
                    f"{2 - live} of 2 chapters ready",
                )
                self.assertTrue(dialog.progress_read_hint.isHidden())
                self.assertEqual(
                    parent.text(2),
                    "1 from selected start" if live else "All selected lines",
                )
                self.assertEqual(parent.child(0).text(1), "1/2" if live else "2/2")
                self.assertEqual(
                    parent.child(0).text(2), "1 from start" if live else "All lines"
                )
                self.assertEqual(parent.child(1).text(1), "1/1")
                self.assertEqual(parent.child(1).text(2), "All lines")
                dialog.readingLineObserved.emit(second.line_ids[0], "unused")
                self.application.processEvents()
                self.assertEqual(
                    parent.text(2),
                    "1 from current line" if live else "All selected lines",
                )
                dialog.close()

    def test_generation_error_keeps_one_progress_view_and_an_explicit_settings_action(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                generator=Mock(),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            dialog._job = dialog.job_store.create_or_resume(
                content, dialog.selected_story_ids()
            )
            dialog._generation_input = Mock(progress_items=3)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress_timer.stop()
            dialog.resize(620, 440)
            dialog.show()
            dialog._generation_finished(None, OSError("Disk is full"))
            self.application.processEvents()
            self.assertFalse(dialog.selection_panel.isVisibleTo(dialog))
            self.assertTrue(dialog.progress_panel.isVisibleTo(dialog))
            self.assertTrue(dialog.resume_status.isVisibleTo(dialog))
            self.assertIn("Disk is full", dialog.resume_status.text())
            self.assertTrue(
                dialog.content_scroll.viewport()
                .rect()
                .contains(
                    dialog.resume_status.mapTo(
                        dialog.content_scroll.viewport(),
                        dialog.resume_status.rect().bottomRight(),
                    )
                )
            )
            self.assertTrue(dialog.copy_resume_error.isVisibleTo(dialog))
            self.assertTrue(dialog.progress_change_selection.isVisibleTo(dialog))
            self.assertEqual(dialog.continue_button.text(), "Resume generation")
            self.assertEqual(
                dialog.continue_button.property("vnttsActionIcon"), "wand-sparkles"
            )
            saved_job = dialog.job().job_id
            dialog.progress_change_selection.click()
            self.assertTrue(dialog.selection_panel.isVisibleTo(dialog))
            self.assertFalse(dialog.progress_panel.isVisibleTo(dialog))
            self.assertIsNone(dialog.generation_input())
            self.assertEqual(dialog.job().job_id, saved_job)
            self.assertEqual(dialog.job_store.load(saved_job).job_id, saved_job)
            dialog.close()

    def test_progress_story_totals_include_only_selected_chapters(self):
        with TemporaryDirectory() as directory:
            content, dialog = self._nested_stage_dialog(Path(directory))
            second = content.selections[1]
            dialog._job = dialog.job_store.create_or_resume(
                content, (second.selection_id,)
            )
            dialog._progress_snapshot = OfflineGenerationProgress(
                ready_line_ids=second.line_ids
            )
            dialog._render_progress_story_readiness()
            parent = dialog.progress_story_readiness.topLevelItem(0)
            self.assertEqual(parent.text(1), "1/1")
            self.assertEqual(parent.childCount(), 1)
            self.assertEqual(parent.child(0).text(0), "Episode 2: The Wandering Child")
            self.assertIn("only the selected chapters", parent.toolTip(1))

    def test_edit_voices_keeps_story_scope_and_reuses_voice_decisions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            jobs.mark_prepared(jobs.create_or_resume(content, ("main-1",)))
            jobs.mark_prepared(jobs.create_or_resume(content, ("rhiannon",)))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(
                    game_pack=str(jobs.root / "active.json"),
                    audio_source_policy="prefer-game-audio",
                ),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
            ready = StoryAudioCoverage(
                "Main Story 1", jobs.root / "active.json", original=1, generated=1
            )
            dialog._audio_index.entries["main-1"] = (
                ready,
                ready,
                None,
            )
            dialog._refresh_story_statuses()
            dialog._selection_changed()
            self.assertEqual(dialog.continue_button.text(), "Start reading")
            self.assertEqual(dialog.continue_button.property("vnttsActionIcon"), "play")
            self.assertTrue(dialog.edit_story_voices.isVisibleTo(dialog))
            self.assertIs(dialog.edit_story_voices.parentWidget(), dialog.buttons)
            self.assertEqual(dialog.edit_story_voices.text(), "Edit voices…")
            dialog._set_discovery_loading(True)
            self.assertTrue(dialog.edit_story_voices.isHidden())
            dialog._set_discovery_loading(False)
            self.assertTrue(dialog.edit_story_voices.isVisibleTo(dialog))
            dialog.stories.item(1).setCheckState(0, Qt.CheckState.Checked)
            self.assertEqual(dialog.continue_button.text(), "Resume generation")
            self.assertTrue(dialog.edit_story_voices.isVisibleTo(dialog))
            dialog.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
            key = "main-1"
            dialog._audio_index.entries[key] = (ready, None, None)
            dialog._selection_changed()
            self.assertEqual(dialog.continue_button.text(), "View results")
            self.assertTrue(dialog.edit_story_voices.isVisibleTo(dialog))
            dialog._audio_index.entries[key] = (ready, ready, None)
            dialog._selection_changed()
            self.assertTrue(dialog.edit_story_voices.isVisibleTo(dialog))
            self.assertIn(
                "new audio for the selected stories", dialog.edit_story_voices.toolTip()
            )
            reading = Mock()
            dialog.readingRequested.connect(reading)
            with (
                patch.object(dialog, "_story_action") as action,
                patch.object(
                    dialog,
                    "_create_voice_plan",
                    side_effect=PregenerationVoiceCancelled("Paused after scope check"),
                ) as prepare,
            ):
                dialog.edit_story_voices.click()
                action.assert_called_once_with("edit-voices")
                self.assertFalse(dialog.edit_story_voices.isVisibleTo(dialog))
                self.run_next_task(pool)
                self.assertEqual(
                    prepare.call_args.args[0].selected_story_ids, ("main-1",)
                )
                self.assertFalse(prepare.call_args.args[1])
            reading.assert_not_called()
            self.assertIn("rhiannon", jobs.prepared_story_ids(content))

    def test_checked_pack_keeps_artifact_evidence_but_respects_live_reading_overrides(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            jobs.catalog.save_story_audio(
                content.catalog_story_index_sha256,
                str((root / "active.json").resolve()),
                None,
                [("main-1", 1, 1, 0, 0, 0, 0, True)],
            )
            settings = AppSettings(
                game_pack=str(root / "active.json"),
                audio_source_policy="prefer-game-audio",
            )
            generation = settings.updated(audio_source_policy="live-tts-only")
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                generation,
                playback_settings=settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
            dialog.stories.setCurrentRow(0)
            key = "main-1"
            ready = dialog._audio_index.entries[key][1]
            library = VoiceLibrary(root / "voice-library")
            dialog.voice_library = library
            recover = Mock()
            dialog.preparedNarratorRequested.connect(recover)
            for changed, binding, blocked in (
                ({"audio_source_policy": "live-tts-only"}, None, True),
                ({"audio_source_policy": "prefer-generated"}, None, False),
                ({"speech_rate_percent": 120}, None, True),
                ({}, "Centurion", False),
                ({"force_live_narrator": True}, "Narrator", True),
                ({"force_live_narrator": False}, "Narrator", False),
                ({}, "Unrelated", False),
            ):
                with self.subTest(changed=changed, binding=binding):
                    for role in ("Centurion", "Narrator", "Unrelated"):
                        library.clear(role)
                    if binding is not None:
                        library.select(binding, route="voice", source_id="preset:alba")
                    with patch(
                        "vntts.pregeneration.jobs.pack.StoryAudioInspector.inspect"
                    ) as inspect:
                        dialog.apply_playback_settings(settings.updated(**changed))
                        QTest.qWait(1)
                    inspect.assert_not_called()
                    self.assertEqual(pool.tasks, [])
                    self.assertIs(dialog.settings, generation)
                    self.assertEqual(dialog._can_start_reading(), not blocked)
                    self.assertEqual(
                        dialog.stories.item(0).data(0, Qt.ItemDataRole.UserRole + 2),
                        "attention" if blocked else "ready",
                    )
                    if blocked:
                        self.assertNotIn(
                            "No live speech needed", dialog.story_audio_status.text()
                        )
                        if changed.get("audio_source_policy") == "live-tts-only":
                            warning = 'Select "Prepared audio, then live TTS"'
                        elif changed.get("speech_rate_percent"):
                            warning = "Set speech speed to 100%"
                        else:
                            warning = "live speech for the narrator"
                        self.assertIn(warning, dialog.story_audio_status.text())
                    self.assertIs(dialog._audio_index.entries[key][1], ready)
                    self.assertEqual(
                        dialog.use_prepared_narrator.isHidden(),
                        not changed.get("force_live_narrator"),
                    )
                    if changed.get("force_live_narrator"):
                        dialog.use_prepared_narrator.click()
                        recover.assert_called_once_with()
            dialog.apply_playback_settings(
                settings.updated(audio_source_policy="live-tts-only")
            )
            original_only = StoryAudioCoverage(
                "Main Story 1", root / "active.json", original=2
            )
            self.assertFalse(dialog._reading_override_reason(original_only))
            dialog.apply_playback_settings(settings.updated(force_live_narrator=True))
            generated_for_other_roles = replace(ready, has_prepared_narrator=False)
            dialog._render_story_audio(
                generated_for_other_roles, generated_for_other_roles, None
            )
            self.assertTrue(dialog.use_prepared_narrator.isHidden())
            dialog.close()

    def test_changed_character_default_prepares_new_inputs_only_for_selected_story(
        self,
    ):
        from tests.voice_manifest_fixtures import write_manifest

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            jobs.mark_prepared(jobs.create_or_resume(content, ("main-1",)))
            settings = AppSettings(voice_manifest=str(write_manifest(root / "voices")))
            library = VoiceLibrary(root / "voice-library")
            library.select("Rhiannon", route="voice", source_id="preset:alba")
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_library=library,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.edit_story_voices.click()
            for _ in range(5):
                if (
                    dialog.workflow.awaiting_confirmation
                    and dialog.workflow.stage is not PreparationStage.PREPARING_INPUTS
                ):
                    break
                pool.tasks.pop(0).run()
                self.application.processEvents()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            first = dialog.generation_input()
            self.assertEqual(dialog.voice_plan().groups[0].source_id, "preset:alba")
            other = jobs.create_or_resume(content, ("rhiannon",))
            other_plan = dialog.voice_plan_store.create(other, settings)
            other_input = dialog.input_store.materialize(other, other_plan)
            other_bytes = other_input.voice_manifest.read_bytes()
            library.select("Rhiannon", route="voice", source_id="preset:jean")
            dialog.apply_narrator_settings(settings, voice_changed=True)
            dialog.edit_story_voices.click()
            for _ in range(5):
                if (
                    dialog.workflow.awaiting_confirmation
                    and dialog.workflow.stage is not PreparationStage.PREPARING_INPUTS
                ):
                    break
                pool.tasks.pop(0).run()
                self.application.processEvents()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertEqual(dialog.selected_story_ids(), ("main-1",))
            self.assertEqual(dialog.voice_plan().audition_count, 0)
            self.assertEqual(dialog.voice_plan().groups[0].source_id, "preset:jean")
            self.assertNotEqual(dialog.generation_input().identity, first.identity)
            self.assertTrue(first.directory.is_dir())
            self.assertEqual(other_input.voice_manifest.read_bytes(), other_bytes)

    def test_voice_edits_reuse_selected_story_and_refresh_only_stale_candidates(self):
        from tests.voice_manifest_fixtures import write_manifest

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(
                write_story_index(root / "content"), provider_id="reverse1999"
            )
            jobs = PregenerationJobStore(root / "jobs")
            importer = Mock(provider_id=content.provider_id, display_name=content.game)
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_source_audio_semantics.return_value = None
            manifest = write_manifest(root / "voices")
            importer.prepare_voice_candidates.return_value = manifest
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                importer=importer,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            dialog.edit_story_voices.click()
            self.run_next_task(pool)
            self.run_next_task(pool)
            job = dialog.job()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertNotEqual(job.story_index, str(content.story_index))
            self.assertEqual(dialog._prepared_voice_manifest, manifest)
            with (
                patch(
                    "vntts.pregeneration.jobs.setup.load_verified_story_records"
                ) as reload_dialogue,
                patch(
                    "vntts.pregeneration.jobs.setup._validated_source_audio_coverage"
                ) as recheck_audio,
                patch.object(
                    jobs, "create_or_resume", wraps=jobs.create_or_resume
                ) as create,
                patch.object(
                    jobs, "selected_content", wraps=jobs.selected_content
                ) as select,
                patch.object(
                    dialog, "_selection_changed", wraps=dialog._selection_changed
                ) as refresh,
            ):
                dialog.voice_library.select(
                    "Rhiannon", route="voice", source_id="preset:jean"
                )
                dialog.apply_narrator_settings(dialog.settings, voice_changed=True)
                self.assertIsNone(dialog.generation_input())
                self.assertIsNone(dialog.voice_plan())
                self.assertFalse(dialog.continue_button.isEnabled())
                self.run_next_task(pool)
                self.run_next_task(pool)
                self.assertIs(dialog.job(), job)
                self.assertEqual(dialog.voice_plan().groups[0].source_id, "preset:jean")
                self.assertIsNotNone(dialog.generation_input())
                importer.prepare_voice_candidates.assert_called_once()
                refresh.assert_not_called()

                manifest.unlink()
                replacement = write_manifest(root / "replacement")
                importer.prepare_voice_candidates.return_value = replacement
                dialog._replan_voice_choices(ignore_decisions=True)
                self.run_next_task(pool)
                self.run_next_task(pool)
                self.assertEqual(dialog._prepared_voice_manifest, replacement)
                self.assertEqual(importer.prepare_voice_candidates.call_count, 2)
                self.assertTrue(dialog.workflow.awaiting_confirmation)
                importer.prepare_source_audio_semantics.assert_called_once()
                create.assert_not_called()
                select.assert_not_called()
                reload_dialogue.assert_not_called()
                recheck_audio.assert_not_called()

    def test_saving_unchanged_voice_settings_keeps_current_confirmation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            settings = AppSettings()
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            plan = SimpleNamespace(
                synthesis_backend="pocket-tts", synthesis_model="pocket-tts"
            )
            prepared_input = object()
            configuration = (settings, "Narrator")
            dialog._voice_plan = plan
            dialog._generation_input = prepared_input
            dialog._generation_configuration = configuration
            dialog.workflow.awaiting_confirmation = True
            dialog.voice_confirmation.show()
            dialog.selection_panel.hide()
            dialog.apply_narrator_settings(
                settings.updated(
                    onboarding_completed=True,
                    capture_mode="window",
                    game_window_title="Game",
                    speech_rate_percent=125,
                    audio_source_policy="live-tts-only",
                )
            )
            self.assertIs(dialog.voice_plan(), plan)
            self.assertIs(dialog.generation_input(), prepared_input)
            self.assertIs(dialog._generation_configuration, configuration)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.voice_confirmation.isHidden())
            self.assertTrue(dialog.selection_panel.isHidden())
            self.assertEqual(dialog.selected_story_ids(), ("main-1", "rhiannon"))

    def test_model_setup_preserves_voice_plan_while_generation_is_running(self):
        with TemporaryDirectory() as directory:
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(directory),
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            plan = empty_voice_plan()
            dialog._voice_plan = plan
            dialog.workflow.stage = PreparationStage.GENERATING
            with pocket_model_readiness(True):
                dialog.pocket_setup.refresh()
            self.assertIs(dialog.voice_plan(), plan)
            dialog.workflow.finish()

    def test_voice_generation_changes_invalidate_completed_preparation(self):
        changes = (
            {"speaker_announcement_mode": "all-speakers"},
            {"offline_speech_backend": "moss-tts"},
            {"offline_tts_model": "another-model"},
            {"offline_tts_profile": "natural"},
            {"narrator_speaker": "another-speaker"},
            {"tts_speaker_wav": "another-reference.wav"},
            {"xtts_terms_accepted": True},
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            settings = AppSettings(
                offline_speech_backend="coqui-xtts", offline_tts_profile="stable"
            )
            for change in changes:
                with self.subTest(change=change):
                    dialog = OfflineAudioPreparationDialog(
                        settings,
                        discovery=lambda: ContentDiscovery((content,)),
                        job_store=PregenerationJobStore(root / "jobs"),
                    )
                    self.addCleanup(dialog.deleteLater)
                    dialog._voice_plan = object()
                    dialog._generation_input = object()
                    dialog._generation_configuration = (settings, "Narrator")
                    dialog.apply_narrator_settings(settings.updated(**change))
                    self.assertIsNone(dialog.voice_plan())
                    self.assertIsNone(dialog.generation_input())
                    self.assertIsNone(dialog._generation_configuration)

    def test_saved_settings_refresh_story_readiness_without_changing_active_job_snapshot(
        self,
    ):
        from vntts.app import TrayApplication

        self.enterContext(isolated_application_error_log())
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            original = AppSettings(
                game_pack=str(root / "active.json"),
                audio_source_policy="prefer-game-audio",
            )
            preparation = OfflineAudioPreparationDialog(
                original,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
            )
            self.addCleanup(preparation.deleteLater)
            self.assertIs(preparation.playback_settings, original)
            preparation.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            preparation.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
            preparation.stories.setCurrentRow(0)
            ready = StoryAudioCoverage(
                "Main Story 1", root / "active.json", original=1, generated=1
            )
            preparation._audio_index.entries["main-1"] = (
                ready,
                ready,
                None,
            )
            preparation._refresh_story_statuses()
            preparation._selection_changed()
            self.assertTrue(preparation._can_start_reading())
            controller = Mock(settings=original, is_ready=False, is_live_running=False)
            with patch.dict(
                os.environ, {"VNTTS_SETTINGS_FILE": str(root / "settings.json")}
            ):
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
            tray.pregeneration_dialog = preparation
            pool = ManualThreadPool()
            tray.configuration_runner.thread_pool = pool
            candidate = original.updated(audio_source_policy="live-tts-only")
            settings_dialog = Mock()
            settings_dialog.exec.return_value = QDialog.DialogCode.Accepted
            settings_dialog.settings.return_value = candidate
            with (
                patch("vntts.app.SettingsDialog", return_value=settings_dialog),
                patch.object(tray, "start_hotkeys"),
            ):
                tray.open_settings()
                self.assertIn(
                    '"audio_source_policy": "live-tts-only"',
                    (root / "settings.json").read_text(),
                )
                self.assertEqual(
                    preparation.settings.audio_source_policy, "live-tts-only"
                )
                self.assertFalse(preparation._can_start_reading())
                preparation._story_audio_changed()
                self.assertIn(
                    'Select "Prepared audio, then live TTS"',
                    preparation.story_audio_status.text(),
                )
                self.run_next_task(pool)
                plan = SimpleNamespace(
                    synthesis_backend="pocket-tts", synthesis_model=None
                )
                preparation._voice_plan = plan
                preparation.workflow.awaiting_confirmation = True
                tray.dashboard.show_voices()
                tray._refresh_preparation_settings()
                self.assertIs(preparation.voice_plan(), plan)
                self.assertTrue(preparation.workflow.awaiting_confirmation)
                snapshot = preparation.settings
                prepared_input = object()
                preparation._generation_input = prepared_input
                configuration = (snapshot, "Saved narrator")
                preparation._generation_configuration = configuration
                selected = preparation.selected_story_ids()
                preparation.publisher.base_pack = root / "generation-base.json"
                base_pack = preparation.publisher.base_pack
                for stage, rate in (
                    (PreparationStage.PLANNING_VOICES, 110),
                    (PreparationStage.PREPARING_INPUTS, 115),
                    (PreparationStage.GENERATING, 120),
                ):
                    with self.subTest(stage=stage):
                        preparation.workflow.stage = stage
                        tray.settings = tray.settings.updated(speech_rate_percent=rate)
                        tray._refresh_preparation_settings()
                        self.assertIs(preparation.settings, snapshot)
                        self.assertEqual(
                            preparation.playback_settings.speech_rate_percent, rate
                        )
                        self.assertIs(preparation.voice_plan(), plan)
                        self.assertIs(preparation.generation_input(), prepared_input)
                        self.assertIs(
                            preparation._generation_configuration, configuration
                        )
                        self.assertEqual(preparation.selected_story_ids(), selected)
                        self.assertEqual(preparation.publisher.base_pack, base_pack)
                        self.assertTrue(preparation.workflow.awaiting_confirmation)
                        self.assertFalse(preparation.voice_cancel_event.is_set())
                        preparation.workflow.finish()
                self.assertIs(tray.open_pregeneration(), preparation)
                self.assertEqual(preparation.settings.speech_rate_percent, 120)
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_reopen_prefers_saved_full_source_over_active_one_story_pack(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_path = write_story_index(root / "full-source")
            source = inspect_story_index(source_path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(source, ("rhiannon",))
            published = (
                jobs.directory_for(job.job_id)
                / "game-packs"
                / f"pack-{'1' * 24}"
                / "game-pack.json"
            )
            published.parent.mkdir(parents=True)
            published.write_text("{}", encoding="utf-8")
            pack_path = root / "active-pack" / "story-index.jsonl"
            write_story_index_document(
                pack_path,
                {
                    "game": "Reverse: 1999",
                    "language": "en",
                    "collections": [
                        {
                            "collection_id": "rhiannon",
                            "title": "Rhiannon",
                            "kind": "character-story",
                            "order": 2,
                        }
                    ],
                },
                [
                    {
                        "record_type": "line",
                        "line_id": "reverse1999:3",
                        "chapter": "2",
                        "sequence": 1,
                        "speaker": "Aderyn",
                        "voice_character": "Rhiannon child",
                        "text": "A child line.",
                        "kind": "dialogue",
                        "collection_id": "rhiannon",
                        "source_audio_status": "absent",
                        "speakable": True,
                    }
                ],
            )
            pool = ManualThreadPool()
            app_data = root / "app-data"
            with (
                patch.dict(
                    os.environ,
                    {"R1999_EXTRACTOR_DATA": str(root / "unused-extractor")},
                ),
                patch(
                    "vntts.pregeneration.jobs.setup.get_local_data_directory",
                    return_value=app_data,
                ),
            ):
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(story_index=str(pack_path)),
                    job_store=jobs,
                    thread_pool=pool,
                )
                dialog.show()
                self.application.processEvents()
                self.run_next_task(pool)

            self.assertEqual(len(self._source_actions(dialog)), 2)
            self.assertEqual(
                dialog.current_content().story_index, source_path.resolve()
            )
            self.assertIn("2 stories", dialog.source_summary.text())
            self.assertEqual(dialog.stories.count(), 2)
            self.assertIn("Audio needed", dialog.stories.item(0).text(1))
            self.assertIn(
                "Audio needed",
                dialog.stories.item(1).text(1),
            )
            dialog.close()
            dialog.deleteLater()

    def test_default_path_selects_content_and_saves_resumable_player_choice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            pool = ManualThreadPool()
            generation_result = OfflineGenerationResult(
                root / "output",
                root / "state.json",
                generated=2,
                failed=0,
                other_terminal=0,
            )
            generator = Mock()
            generator.generate.return_value = generation_result
            recovery = Mock()
            recovery.generate_and_recover.return_value = OfflineRecoveryResult(
                generation_result,
                attempted_actions=0,
                recovered=0,
                remaining_failed=0,
                remaining_action_counts=(),
            )
            pack_result = OfflinePackResult(
                identity="f" * 64,
                directory=root / "pack",
                manifest=root / "pack" / "game-pack.json",
                imported=Mock(),
                approved=2,
                live_fallbacks=0,
                story_lines=3,
            )
            publisher = Mock(wraps=OfflinePackPublisher())
            publisher.publish.return_value = pack_result
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=store,
                generator=generator,
                recovery=recovery,
                publisher=publisher,
                thread_pool=pool,
            )
            dialog.show()
            self.application.processEvents()

            self.assertEqual(dialog.stories.count(), 2)
            dialog.story_selection_header.checkbox.click()
            self.assertTrue(
                all(
                    dialog.stories.item(row).checkState(0) == Qt.CheckState.Checked
                    for row in range(dialog.stories.count())
                )
            )
            self.assertEqual(dialog.selection_line_count.text(), "3 lines")
            self.assertTrue(dialog.selection_notice_scroll.isHidden())

            dialog.continue_button.click()
            self.assertTrue(dialog.workflow.matching_voices)
            self.assertFalse(dialog.stories.isEnabled())
            self.assertEqual(dialog.cancel_button.text(), "Cancel voice matching")
            self.assertEqual(
                dialog.progress_phase.text(), "Checking generation progress"
            )
            self.run_next_task(pool)

            self.assertFalse(dialog.workflow.matching_voices)
            self.assertIs(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertEqual(dialog.cancel_button.text(), "Cancel preparation")
            self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertEqual(
                dialog._generation_values["To generate"][1].text(), "2 lines"
            )
            generator.generate.assert_not_called()
            with patch.object(
                dialog.input_store, "confirm", side_effect=OSError("Disk is full")
            ):
                dialog.continue_button.click()
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.GENERATING)
            self.assertIn(
                "Disk is full", dialog.voice_confirmation_status.toPlainText()
            )
            dialog.continue_button.click()
            self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)
            self.assertEqual(dialog.cancel_button.text(), "Cancel generation")
            with patch.object(
                dialog.input_store,
                "prepare_output",
                wraps=dialog.input_store.prepare_output,
            ) as output:
                dialog._poll_generation_progress()
                self.assertFalse(dialog.progress_runner.active)
                self.assertFalse(dialog.play_ready_button.isEnabled())
                output.assert_not_called()
                self.run_next_task(pool)
                output.assert_called_once_with(
                    dialog.generation_input(), cancellation=dialog.voice_cancel_event
                )
                recovery.generate_and_recover.assert_called_once()

            self.assertIs(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            self.assertEqual(dialog.cancel_button.text(), "Cancel final save")
            self.run_next_task(pool)

            self.assertIsNotNone(dialog.job())
            self.assertIsNotNone(dialog.voice_plan())
            self.assertIsNotNone(dialog.generation_input())
            self.assertIs(dialog.generation_result(), generation_result)
            self.assertFalse(dialog.workflow.matching_voices)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.GENERATING)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            self.assertIs(dialog.pack_result(), pack_result)
            self.assertEqual(store.load(dialog.job().job_id), dialog.job())
            self.assertTrue(store.catalog.has_plan(dialog.job().job_id))
            dialog.deleteLater()

    def test_episode_switch_only_prompts_for_new_or_changed_voices(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = write_story_episodes(root, ("Rhiannon", "Rhiannon", "Guest"))
        content = inspect_story_index(path)
        self._voice_library.select("Narrator", route="voice", source_id="preset:alba")
        self._voice_library.select("Rhiannon", route="voice", source_id="preset:marius")
        self._voice_library.select("Guest", route="voice", source_id="preset:jean")

        def open_chapters(*chapters, edit=False):
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            for index in range(dialog.stories.count()):
                dialog.stories.item(index).setCheckState(
                    0,
                    Qt.CheckState.Checked
                    if index + 1 in chapters
                    else Qt.CheckState.Unchecked,
                )
            with patch.object(dialog.summary_voice_preview, "prepare") as previews:
                (dialog.edit_story_voices if edit else dialog.continue_button).click()
                self.run_next_task(pool)
                self.run_next_task(pool)
                self.assertIsNotNone(
                    dialog.generation_input(), dialog.resume_status.text()
                )
                if not dialog.workflow.awaiting_confirmation:
                    previews.assert_not_called()
                    self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)
            return dialog, pool

        first, _ = open_chapters(1, 2)
        self.assertTrue(first.workflow.awaiting_confirmation)
        first.input_store.confirm(first.generation_input())
        first.close()
        subset, pool = open_chapters(1)
        self.assertFalse(subset.workflow.awaiting_confirmation)
        subset.cancel_button.click()
        self.run_next_task(pool)
        subset.close()
        expanded, pool = open_chapters(1, 2, 3)
        self.assertTrue(expanded.workflow.awaiting_confirmation)
        self.assertEqual(expanded.voice_routes.count(), 1)
        self.assertEqual(
            expanded.voice_routes.item(0).data(Qt.ItemDataRole.UserRole), "Guest"
        )
        self.assertTrue(expanded.narrator_panel.isHidden())
        self._voice_library.select("Guest", route="voice", source_id="preset:marius")
        with patch.object(expanded.summary_voice_preview, "prepare"):
            expanded.apply_narrator_settings(expanded.settings, voice_changed=True)
            self.run_next_task(pool)
            self.run_next_task(pool)
        self.assertTrue(expanded.workflow.awaiting_confirmation)
        self.assertEqual(expanded.voice_routes.count(), 1)
        self.assertEqual(
            expanded.voice_routes.item(0).data(Qt.ItemDataRole.UserRole), "Guest"
        )
        expanded.input_store.confirm(expanded.generation_input())
        expanded.close()
        self._voice_library.select("Rhiannon", route="voice", source_id="preset:alba")
        changed, _ = open_chapters(1, 3)
        self.assertTrue(changed.workflow.awaiting_confirmation)
        self.assertEqual(changed.voice_routes.count(), 1)
        self.assertEqual(
            changed.voice_routes.item(0).data(Qt.ItemDataRole.UserRole), "Rhiannon"
        )
        changed.close()
        editor, _ = open_chapters(1, 3, edit=True)
        self.assertEqual(editor.voice_routes.count(), 2)
        self.assertFalse(editor.narrator_panel.isHidden())
        editor.close()

    def test_reopened_preparation_reuses_only_confirmed_unchanged_inputs(self):
        for reason in (
            "unchanged",
            "unconfirmed",
            "missing",
            "damaged",
            "settings",
            "voice",
            "content",
            "edit-voices",
            "rematch",
        ):
            with self.subTest(reason=reason), TemporaryDirectory() as directory:
                root = Path(directory)
                source = write_story_index(root / "content")
                content = inspect_story_index(source)
                jobs = PregenerationJobStore(root / "jobs")
                settings = AppSettings(audio_source_policy="prefer-game-audio")

                def open_preparation(content, settings, *, edit=False, rematch=False):
                    pool = ManualThreadPool()
                    recovery = Mock()
                    recovery.generate_and_recover.side_effect = (
                        OfflineGenerationCancelled("cancelled")
                    )
                    dialog = OfflineAudioPreparationDialog(
                        settings,
                        discovery=lambda: ContentDiscovery((content,)),
                        job_store=jobs,
                        recovery=recovery,
                        thread_pool=pool,
                    )
                    self.addCleanup(dialog.deleteLater)
                    dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
                    dialog.stories.item(1).setCheckState(0, Qt.CheckState.Unchecked)
                    with patch.object(dialog.summary_voice_preview, "prepare"):
                        if rematch:
                            ready = StoryAudioCoverage(
                                "Main story", None, original=1, generated=1
                            )
                            dialog._audio_index.entries["main-1"] = (ready, ready, None)
                            dialog._selection_changed()
                            self.assertEqual(
                                dialog.continue_button.text(), "Start reading"
                            )
                            dialog.edit_story_voices.click()
                        elif edit:
                            self.assertEqual(
                                dialog.continue_button.text(), "Resume generation"
                            )
                            self.assertTrue(
                                dialog.edit_story_voices.isVisibleTo(dialog)
                            )
                            dialog.edit_story_voices.click()
                        else:
                            dialog.continue_button.click()
                        self.run_next_task(pool)
                        self.run_next_task(pool)
                        if rematch:
                            dialog.more_voice_actions_toggle.click()
                            with patch(
                                "vntts.pregeneration.ui.dialog.QMessageBox.question",
                                return_value=QMessageBox.StandardButton.Yes,
                            ):
                                dialog.rematch_voices.click()
                            self.run_next_task(pool)
                            self.run_next_task(pool)
                    return dialog, pool

                first, _ = open_preparation(content, settings)
                self.assertTrue(first.workflow.awaiting_confirmation)
                prepared = first.generation_input()
                if reason != "unconfirmed":
                    first.input_store.confirm(prepared)
                first.close()
                receipt = prepared.directory / "voice-confirmation.json"
                if reason == "missing":
                    receipt.unlink()
                elif reason == "damaged":
                    receipt.write_bytes(b"invalid")
                elif reason == "settings":
                    settings = settings.updated(narrator_speaker="marius")
                elif reason == "voice":
                    self._voice_library.select(
                        "Rhiannon", route="voice", source_id="preset:jean"
                    )
                elif reason == "content":
                    write_story_index(
                        root / "content", generated_text="Changed dialogue."
                    )
                    content = inspect_story_index(source)
                second, second_pool = open_preparation(
                    content,
                    settings,
                    edit=reason == "edit-voices",
                    rematch=reason == "rematch",
                )
                self.assertEqual(
                    second.workflow.awaiting_confirmation, reason != "unchanged"
                )
                self.assertEqual(
                    second.workflow.stage is PreparationStage.GENERATING,
                    reason == "unchanged",
                )
                if reason == "edit-voices":
                    self.assertEqual(second.step.text(), "Choose voices")
                    self.assertEqual(
                        second._generation_values["To generate"][1].text(), "1 line"
                    )
                    second.recovery.generate_and_recover.assert_not_called()
                    second.continue_button.click()
                    self.assertIs(second.workflow.stage, PreparationStage.GENERATING)
                if second.workflow.stage is PreparationStage.GENERATING:
                    second.cancel_button.click()
                    self.run_next_task(second_pool)
                second.close()
                self._voice_library.clear("Rhiannon")

    def test_app_import_and_story_selection_restore_after_restart(self):
        with TemporaryDirectory() as temporary_directory:
            app_data = (
                Path(temporary_directory) / "LocalAppData" / "VisualNovelTextToSpeech"
            )
            write_story_index(app_data / "game-content" / "reverse1999" / "reverse1999")
            jobs = PregenerationJobStore(app_data / "pregeneration" / "jobs")
            with patch(
                "vntts.pregeneration.jobs.setup.get_local_data_directory",
                return_value=app_data,
            ):
                environment = {"R1999_EXTRACTOR_DATA": str(app_data / "unused")}
                content = discover_game_content(
                    AppSettings(), environment=environment
                ).content[0]
                jobs.create_or_resume(content, ("rhiannon",))
                dialog = OfflineAudioPreparationDialog(
                    AppSettings(),
                    discovery=lambda: discover_game_content(
                        AppSettings(), environment=environment
                    ),
                    job_store=jobs,
                )

            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            self.assertIn("Audio needed", dialog.stories.item(1).text(1))
            dialog.deleteLater()

    def test_progress_card_polls_durable_counts_during_slow_generation(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            generator = Mock()
            generator.inspect_progress.side_effect = (
                OfflineGenerationProgress(
                    ready_line_ids=("reverse1999:1",),
                    active_phase="generating",
                    runtime_status="GPU: RTX 2070 SUPER; auxiliary: CPU",
                ),
                OfflineGenerationProgress(
                    generated=2,
                    failed=1,
                    active_phase="validating",
                ),
            )
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                generator=generator,
                thread_pool=pool,
            )
            _job, generation_input, _generated, _items = fixture(root / "runtime")
            dialog._generation_input = replace(
                generation_input,
                story_index=content.story_index,
                story_index_sha256=content.story_index_sha256,
                ready_items=4,
            )
            dialog.workflow.stage = PreparationStage.GENERATING
            reading = Mock()
            dialog.readingRequested.connect(reading)
            dialog.show()

            dialog._start_generation_progress()
            generator.inspect_progress.assert_not_called()
            self.assertFalse(dialog.progress_counts.isVisibleTo(dialog))
            self.assertFalse(dialog.progress_counts.text())
            self.assertIn("Waiting for progress", dialog.progress_timing.text())
            self.assertEqual(dialog.progress_bar.maximum(), 0)
            dialog._poll_generation_progress()
            self.assertEqual(len(pool.tasks), 1)
            self.run_next_task(pool)
            self.assertEqual(dialog.results_summary.counts["Queued"], 4)
            self.assertIn("0 of 4", plain_label_text(dialog.progress_counts))
            self.assertIn("saved", dialog.progress_cancel_consequence.text())
            self.assertIn("RTX 2070 SUPER", dialog.progress_runtime.text())
            self.assertFalse(dialog.progress_runtime.isVisible())
            dialog.progress_details_toggle.click()
            self.assertTrue(dialog.progress_runtime.isVisible())
            dialog.progress_details_toggle.click()
            self.assertFalse(dialog.progress_runtime.isVisible())
            self.assertEqual(dialog.play_ready_button.text(), "Read")
            self.assertEqual(
                dialog.play_ready_button.accessibleName(),
                "Start reading selected story",
            )
            self.assertIn("generation continues", dialog.play_ready_button.toolTip())
            self.assertIn("may pause", dialog.play_ready_button.toolTip())
            self.assertTrue(dialog.play_ready_button.isEnabled())
            dialog.play_ready_button.click()
            reading.assert_called_once_with(True)

            dialog._poll_generation_progress()
            self.run_next_task(pool)

            self.assertEqual(dialog.results_summary.counts["Queued"], 1)
            self.assertEqual(dialog.progress_phase.text(), "Checking generated audio")
            self.assertIn(
                "Last confirmed compute: GPU: RTX 2070 SUPER",
                dialog.progress_runtime.text(),
            )
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 2)
            self.assertEqual(dialog.results_summary.counts["Failed"], 1)
            self.assertIn(
                "only unfinished lines", dialog.progress_cancel_consequence.text()
            )
            dialog.workflow.finish()
            dialog.progress_timer.stop()
            dialog.close()
            dialog.deleteLater()

    def test_progress_reading_requires_generation_database_and_selected_ready_line(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            _job, generation_input, _generated, _items = fixture(root / "runtime")
            generation_input = replace(
                generation_input,
                story_index=content.story_index,
                story_index_sha256=content.story_index_sha256,
            )
            database = runtime_generation_state_path(generation_input)
            unpublished_output = generation_input.output_directory.rename(
                root / "unpublished-output"
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(game_pack=str(root / "previous-game-pack.json")),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
                generator=Mock(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = dialog.job_store.create_or_resume(content, ("main-1",))
            dialog._generation_input = generation_input
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress_timer.stop()
            ready_original = OfflineGenerationProgress(
                ready_line_ids=("reverse1999:1",)
            )

            dialog._progress_finished(ready_original, None)

            self.assertIsNone(dialog.runtime_playback_settings())
            self.assertFalse(dialog.play_ready_button.isEnabled())
            reading = Mock()
            dialog.readingRequested.connect(reading)
            dialog.play_ready_button.click()
            reading.assert_not_called()

            unpublished_output.rename(generation_input.output_directory)
            dialog._progress_finished(ready_original, None)

            self.assertEqual(
                dialog.runtime_playback_settings().generated_audio_manifest,
                str(database),
            )
            self.assertTrue(dialog.play_ready_button.isEnabled())
            dialog.play_ready_button.click()
            reading.assert_called_once_with(True)

            dialog._progress_finished(
                OfflineGenerationProgress(
                    generated=2, ready_line_ids=("reverse1999:3",)
                ),
                None,
            )

            self.assertFalse(dialog.play_ready_button.isEnabled())
            dialog.play_ready_button.click()
            reading.assert_called_once_with(True)
            dialog.workflow.finish()
            dialog._stop_generation_progress()
            dialog.close()

    def test_runtime_history_survives_per_line_workers_and_resets_with_session(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            thread_pool=ManualThreadPool(),
            generator=Mock(),
        )
        self.addCleanup(dialog.deleteLater)
        dialog._generation_input = SimpleNamespace(progress_items=32)
        dialog.workflow.stage = PreparationStage.GENERATING
        dialog._start_generation_progress()
        dialog.progress_timer.stop()

        def report(runtime=None, *, phase=None):
            dialog._progress_finished(
                OfflineGenerationProgress(
                    generated=12, runtime_status=runtime, active_phase=phase
                ),
                None,
            )

        report()
        self.assertIn("confirm CPU/GPU", dialog.progress_runtime.text())
        for unconfirmed in (
            "Loading MOSS Local v1.5: GPU backbone; audio model/codec on CPU.",
            "Compute device: unknown (not reported by the engine yet).",
            "Compute: engine not running (or still loading).",
            "MOSS C++: managed placement unconfirmed",
        ):
            with self.subTest(unconfirmed=unconfirmed):
                report(unconfirmed)
                self.assertEqual(dialog.progress_runtime.text(), unconfirmed)
                report()
                self.assertIn("confirm CPU/GPU", dialog.progress_runtime.text())

        # Real Qwen state alternates METAL, active=None, then a new worker PID.
        report("Compute: METAL", phase="generating")
        expected = "Last confirmed compute: METAL"
        self.assertEqual(dialog.progress_runtime.text(), expected)
        report()
        self.assertEqual(dialog.progress_runtime.text(), expected)
        report(phase="generating")
        self.assertEqual(dialog.progress_runtime.text(), expected)
        report("Compute: CPU (fallback: GPU allocation failed)")
        self.assertEqual(
            dialog.progress_runtime.text(),
            "Last confirmed compute: CPU (fallback: GPU allocation failed)",
        )
        report()
        self.assertIn("fallback: GPU allocation failed", dialog.progress_runtime.text())
        dialog._progress_finished(None, OSError("cannot read current progress"))
        self.assertEqual(
            dialog.progress_runtime.text(), "Generation device: report unavailable."
        )
        report()
        self.assertIn("confirm CPU/GPU", dialog.progress_runtime.text())

        report("GPU: RTX test (37 GPU layers); auxiliary: CPU")
        self.assertNotIn("37 GPU layers", dialog.progress_runtime.text())
        self.assertIn("37 GPU layers", dialog.progress_runtime.toolTip())
        dialog._stop_generation_progress()
        self.assertFalse(dialog.progress_runtime.text())
        dialog._generation_input = SimpleNamespace(progress_items=4)
        dialog._start_generation_progress()
        dialog.progress_timer.stop()
        report()
        self.assertIn("confirm CPU/GPU", dialog.progress_runtime.text())
        self.assertNotIn("RTX test", dialog.progress_runtime.text())
        dialog.workflow.finish()
        dialog._stop_generation_progress()
        dialog.close()

    def test_eight_story_progress_keeps_reading_and_stop_actions_visible(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            template = content.selections[0]
            selections = tuple(
                replace(
                    template,
                    selection_id=f"story-{i}",
                    title=f"Story {i}",
                    order=i,
                    line_ids=tuple(f"{i}:{line_id}" for line_id in template.line_ids),
                )
                for i in range(8)
            )
            content = replace(content, selections=selections)
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
                generator=Mock(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            dialog._job = dialog.job_store.create_or_resume(
                content, tuple(s.selection_id for s in selections)
            )
            _job, generation_input, _generated, _items = fixture(root / "runtime")
            dialog._generation_input = replace(
                generation_input,
                story_index=content.story_index,
                story_index_sha256=content.story_index_sha256,
                ready_items=80,
            )
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress_timer.stop()
            progress = OfflineGenerationProgress(
                generated=12, ready_line_ids=selections[0].line_ids[:1]
            )
            dialog._render_generation_progress(progress)
            dialog.resize(620, 440)
            dialog.show()
            self.application.processEvents()
            self.assertEqual(dialog.progress_story_readiness.topLevelItemCount(), 8)
            self.assertGreater(dialog.progress_counts.width(), 0)
            self.assertGreater(dialog.progress_game_title.width(), 0)
            self.assertTrue(
                dialog.results_summary.labels["Fallback to live TTS"].isHidden()
            )
            self.assertTrue(dialog.progress_bar.isHidden())
            self.assertEqual(
                plain_label_text(dialog.progress_counts).count("12 of 80"), 1
            )
            self.assertFalse(dialog.results_summary.isHidden())
            self.assertFalse(dialog.resume_status.isVisibleTo(dialog))
            self.assertFalse(dialog.progress_configuration.isVisibleTo(dialog))
            self.assertTrue(dialog.play_ready_button.isVisibleTo(dialog))
            self.assertTrue(dialog.play_ready_button.isEnabled())
            for action in (dialog.play_ready_button, dialog.cancel_button):
                self.assertTrue(
                    dialog.rect().contains(
                        action.mapTo(dialog, action.rect().bottomRight())
                    )
                )
            self.assertTrue(dialog.progress_cancel_consequence.isVisibleTo(dialog))
            self.assertFalse(
                dialog.content_scroll.isAncestorOf(dialog.progress_cancel_consequence)
            )
            row = dialog.progress_story_readiness.topLevelItem(4)
            dialog.progress_story_readiness.setCurrentItem(row)
            dialog._render_generation_progress(progress)
            self.assertIs(dialog.progress_story_readiness.currentItem(), row)
            dialog.progress_details_toggle.click()
            self.application.processEvents()
            self.assertTrue(dialog.progress_configuration.isVisibleTo(dialog))
            dialog.workflow.finish()
            dialog._return_to_story_selection()
            self.assertFalse(dialog.progress_cancel_consequence.isVisibleTo(dialog))
            self.assertFalse(dialog.play_ready_button.isVisibleTo(dialog))
            self.assertFalse(dialog.cancel_button.toolTip())
            dialog.close()

    def test_cancellation_and_runtime_details_do_not_keep_stale_phase_information(self):
        with TemporaryDirectory() as directory:
            content = inspect_story_index(
                write_story_index(Path(directory) / "content")
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                thread_pool=ManualThreadPool(),
                generator=Mock(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog._generation_input = SimpleNamespace(progress_items=4)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress_timer.stop()
            dialog._progress_finished(
                OfflineGenerationProgress(
                    runtime_status="GPU: RTX test (37 GPU layers)",
                    active_phase="generating",
                ),
                None,
            )
            self.assertIn("37 GPU layers", dialog._full_generation_details())
            self.assertNotIn("37 GPU layers", dialog.progress_runtime.text())
            dialog._progress_finished(None, ValueError("temporary report failure"))
            self.assertNotIn("RTX test", dialog._full_generation_details())
            dialog._cancel_or_reject()
            dialog.show()
            self.application.processEvents()
            self.assertFalse(dialog.resume_status.isVisibleTo(dialog))
            self.assertIn("Cancelling generation", dialog.progress_phase.text())
            self.assertEqual(dialog.progress_bar.maximum(), 0)
            self.assertFalse(dialog.cancel_button.isEnabled())
            self.assertNotIn("RTX test", dialog._full_generation_details())
            dialog.workflow.finish()
            dialog.workflow.consume_stop()
            dialog.close()

    def test_recovery_does_not_show_generation_completion_as_its_progress(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(), discovery=lambda: ContentDiscovery(()), thread_pool=pool
            )
            self.addCleanup(dialog.deleteLater)
            dialog._generation_input = Mock(progress_items=3)
            dialog.workflow.stage = PreparationStage.GENERATING
            result = OfflineGenerationResult(
                root / "output", root / "state.json", 2, 1, 0
            )
            dialog._generation_finished(result, None)
            self.assertEqual(dialog.progress_phase.text(), "Recovering failed lines")
            self.assertTrue(dialog.progress_bar.isHidden())
            self.assertEqual(dialog.progress_counts.text(), "3 of 3 lines processed")
            self.assertEqual(dialog.results_summary.counts["Failed"], 1)

            dialog._progress_finished(
                OfflineGenerationProgress(generated=2, failed=1), None
            )

            self.assertTrue(dialog.progress_bar.isHidden())
            self.assertIn("3 of 3 lines processed", dialog.progress_counts.text())
            self.assertEqual(dialog.results_summary.counts["Failed"], 1)
            self.assertNotIn("final checks", plain_label_text(dialog.progress_timing))

            dialog._progress_finished(OfflineGenerationProgress(generated=3), None)

            self.assertTrue(dialog.progress_bar.isHidden())
            self.assertEqual(
                plain_label_text(dialog.progress_counts), "3 of 3 lines processed"
            )
            self.assertTrue(dialog.results_summary.labels["Failed"].isHidden())
            self.assertNotIn("final checks", plain_label_text(dialog.progress_timing))
            dialog.workflow.finish()
            dialog.close()

    def test_final_save_replaces_generation_progress_and_explains_retry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            publisher = Mock()
            publisher.publish.side_effect = OSError("Disk is full")
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
                publisher=publisher,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.story_selection_header.checkbox.click()
            dialog._job = dialog.job_store.create_or_resume(
                content, dialog.selected_story_ids()
            )
            _job, generation_input, _generated, _items = fixture(root / "runtime")
            dialog._generation_input = replace(
                generation_input,
                story_index=content.story_index,
                story_index_sha256=content.story_index_sha256,
                ready_items=3,
            )
            dialog._generation_configuration = dialog._narrator_configuration_values()
            dialog._progress_snapshot = OfflineGenerationProgress(
                generated=3, ready_line_ids=("reverse1999:1",)
            )
            dialog._render_generation_progress(dialog._progress_snapshot)
            dialog._set_progress_timing(
                "Generation processed; final checks may still be needed."
            )
            result = OfflineGenerationResult(
                root / "output", root / "state.json", 3, 0, 0
            )
            dialog.show()

            dialog._generation_finished(result, None)

            self.assertEqual(dialog.progress_phase.text(), "Saving generated audio")
            self.assertEqual(dialog.progress_bar.maximum(), 0)
            self.assertTrue(dialog.progress_bar.isVisibleTo(dialog))
            for label in (
                dialog.progress_counts,
                dialog.progress_timing,
            ):
                self.assertFalse(label.isVisibleTo(dialog))
                self.assertFalse(label.text())
            self.assertTrue(dialog.play_ready_button.isEnabled())
            self.assertIn("1/", dialog.progress_story_readiness.topLevelItem(0).text(1))
            self.run_next_task(pool)

            self.assertEqual(dialog.progress_phase.text(), "Final save paused")
            self.assertFalse(dialog.progress_bar.isVisibleTo(dialog))
            self.assertIn("Disk is full", dialog.resume_status.text())
            self.assertIn(
                "retry the final save", dialog.progress_cancel_consequence.text()
            )
            self.assertNotIn("Cancel stops", dialog.progress_cancel_consequence.text())
            self.assertEqual(dialog.cancel_button.text(), "Close")
            self.assertEqual(dialog.continue_button.text(), "Resume generation")
            self.assertEqual(
                dialog.continue_button.property("vnttsActionIcon"), "wand-sparkles"
            )
            self.assertTrue(dialog.continue_button.isEnabled())
            self.assertTrue(dialog.play_ready_button.isEnabled())
            dialog.close()

    def test_generation_results_summarize_routes_and_allow_review_without_activation(
        self,
    ):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(), discovery=lambda: ContentDiscovery(())
        )
        self.addCleanup(dialog.deleteLater)
        dialog._show_generation_results(
            OfflinePackResult(
                "id",
                Path("pack"),
                Path("pack/game-pack.json"),
                Mock(),
                approved=2,
                live_fallbacks=1,
                story_lines=5,
                omissions=1,
                original_audio_lines=1,
            )
        )
        self.assertTrue(dialog.continue_button.isHidden())
        self.assertEqual(dialog.cancel_button.text(), "Close")
        self.assertEqual(dialog.results_summary.total.text(), "5 lines")
        self.assertEqual(
            list(dialog.results_summary.counts.items()),
            [
                ("Game audio", 1),
                ("Skipped audio events", 1),
                ("Generated audio", 2),
                ("Fallback to live TTS", 1),
            ],
        )
        self.assertIn(
            "Sound-only events",
            dialog.results_summary.labels["Skipped audio events"].toolTip(),
        )
        self.assertFalse(dialog.results_summary.isHidden())
        self.assertTrue(dialog.results_summary.labels["Queued"].isHidden())
        dialog.close()

    def test_progress_eta_errors_and_stale_results_do_not_mislead(self):
        with (
            TemporaryDirectory() as directory,
            patch("vntts.pregeneration.ui.dialog.monotonic") as clock,
        ):
            clock.return_value = 0
            content = inspect_story_index(
                write_story_index(Path(directory) / "content")
            )
            pool = ManualThreadPool()
            generator = Mock()
            generator.inspect_progress.side_effect = (
                OfflineGenerationProgress(generated=50),
                OfflineGenerationProgress(generated=52),
                OSError("cannot read progress"),
                OfflineGenerationProgress(available=False),
                OfflineGenerationProgress(generated=60),
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                generator=generator,
                thread_pool=pool,
            )
            dialog._generation_input = Mock(progress_items=60)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            self.run_next_task(pool)
            self.assertTrue(dialog.progress_timing.isHidden())
            self.assertNotIn(
                "Last progress change", plain_label_text(dialog.progress_timing)
            )
            clock.return_value = 31
            dialog._refresh_progress_timing()
            self.assertIn("31s ago", plain_label_text(dialog.progress_timing))
            self.assertFalse(dialog.progress_timing.isHidden())
            clock.return_value = 60
            dialog._poll_generation_progress()
            self.run_next_task(pool)
            self.assertIn("4 min", plain_label_text(dialog.progress_timing))
            dialog._poll_generation_progress()
            self.run_next_task(pool)
            self.assertIn(
                "Progress unavailable", plain_label_text(dialog.progress_timing)
            )
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 52)
            dialog._poll_generation_progress()
            self.run_next_task(pool)
            self.assertIn(
                "Waiting for progress", plain_label_text(dialog.progress_timing)
            )
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 52)
            dialog._poll_generation_progress()
            dialog._stop_generation_progress()
            dialog.workflow.finish()
            self.run_next_task(pool)
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 52)
            self.assertEqual(plain_label_text(dialog.progress_timing), "")
            dialog.deleteLater()

    def test_reused_lines_keep_one_overall_counter_and_eta_starts_at_first_poll(self):
        with patch("vntts.pregeneration.ui.dialog.monotonic") as clock:
            clock.return_value = 0
            pool = ManualThreadPool()
            generator = Mock()
            generator.inspect_progress.side_effect = (
                OfflineGenerationProgress(generated=192),
                OfflineGenerationProgress(generated=290),
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                generator=generator,
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog._generation_input = SimpleNamespace(progress_items=497)
            dialog.workflow.stage = PreparationStage.GENERATING
            dialog._start_generation_progress()
            dialog.progress_timer.stop()

            clock.return_value = 120
            self.run_next_task(pool)

            self.assertEqual(dialog.results_summary.counts["Queued"], 305)
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 192)
            self.assertEqual(
                plain_label_text(dialog.progress_counts), "192 of 497 lines processed"
            )
            self.assertNotIn("reused", plain_label_text(dialog.progress_counts).lower())
            self.assertNotIn("About", plain_label_text(dialog.progress_timing))

            clock.return_value = 180
            dialog._poll_generation_progress()
            self.run_next_task(pool)

            self.assertEqual(dialog.results_summary.counts["Generated audio"], 290)
            self.assertEqual(
                plain_label_text(dialog.progress_counts), "290 of 497 lines processed"
            )
            self.assertIn(
                "About 2 min of generation left",
                plain_label_text(dialog.progress_timing),
            )
            dialog.workflow.finish()
            dialog._stop_generation_progress()
            dialog.close()

    def test_processed_omission_does_not_hide_pending_speech_in_overall_progress(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            thread_pool=ManualThreadPool(),
            generator=Mock(),
        )
        self.addCleanup(dialog.deleteLater)
        dialog._generation_input = SimpleNamespace(ready_items=3, progress_items=4)
        dialog.workflow.stage = PreparationStage.GENERATING
        dialog._start_generation_progress()
        dialog.progress_timer.stop()

        dialog._progress_finished(
            OfflineGenerationProgress(generated=2, other_terminal=1), None
        )

        self.assertEqual(dialog.results_summary.counts["Queued"], 1)
        self.assertIn(
            "3 of 4 lines processed", plain_label_text(dialog.progress_counts)
        )
        self.assertNotIn("final checks", plain_label_text(dialog.progress_timing))

        dialog._progress_finished(
            OfflineGenerationProgress(generated=3, other_terminal=1), None
        )

        self.assertEqual(dialog.results_summary.counts["Queued"], 0)
        self.assertIn(
            "4 of 4 lines processed", plain_label_text(dialog.progress_counts)
        )
        self.assertEqual(dialog.results_summary.counts["Skipped audio events"], 1)
        self.assertIn("final checks", plain_label_text(dialog.progress_timing))
        dialog.workflow.finish()
        dialog._stop_generation_progress()
        dialog.close()

    def test_progress_divides_the_selection_into_distinct_audio_routes(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            thread_pool=ManualThreadPool(),
            generator=Mock(),
        )
        self.addCleanup(dialog.deleteLater)
        dialog._generation_input = SimpleNamespace(progress_items=7)
        dialog._preparation_changes = OfflinePreparationChanges(
            reused=2,
            new=2,
            failed=1,
            live_fallbacks=1,
            omissions=1,
            original=3,
            replacement_candidates=0,
            preserved=0,
        )
        dialog.workflow.stage = PreparationStage.GENERATING
        dialog._start_generation_progress()
        dialog.progress_timer.stop()
        summary = dialog.results_summary
        dialog.resize(620, 440)
        dialog.show()
        self.application.processEvents()
        for caption in summary.labels.values():
            self.assertGreaterEqual(
                caption.height(), caption.heightForWidth(caption.width())
            )
        self.assertTrue(dialog.progress_bar.isHidden())
        self.assertEqual(dialog.progress_counts.text(), "8 of 10 lines processed")
        self.assertEqual(
            summary.counts,
            {
                "Game audio": 3,
                "Skipped audio events": 1,
                "Generated audio": 2,
                "Fallback to live TTS": 1,
                "Failed": 1,
                "Queued": 2,
            },
        )
        for name, count in summary.counts.items():
            label = summary.labels[name]
            self.assertEqual(
                plain_label_text(label).split(), [str(count), *name.split()]
            )
            self.assertTrue(label.toolTip())
            self.assertEqual(label.toolTip(), label.accessibleDescription())
            self.assertNotIn(name, label.toolTip())
            self.assertEqual(label.accessibleName(), f"{name}: {count}")
            self.assertTrue(
                label.textInteractionFlags()
                & Qt.TextInteractionFlag.TextSelectableByMouse
            )
            # The count, gap and caption all dispatch tooltip events to the same widget.
            for x in (12, label.width() // 2, label.width() - 2):
                point = label.mapTo(summary, QPoint(x, label.height() // 2))
                self.assertIs(summary.childAt(point), label)
        self.assertEqual(
            [summary.bar.stretch(i) for i in range(summary.bar.count())],
            [3, 1, 2, 1, 1, 2],
        )

        dialog._progress_finished(
            OfflineGenerationProgress(generated=3, other_terminal=3, live_fallbacks=2),
            None,
        )

        self.assertEqual(dialog.progress_counts.text(), "9 of 10 lines processed")
        self.assertEqual(summary.counts["Skipped audio events"], 1)
        self.assertEqual(summary.counts["Fallback to live TTS"], 2)
        self.assertEqual(summary.counts["Generated audio"], 3)
        self.assertEqual(summary.counts["Queued"], 1)
        self.assertTrue(summary.labels["Failed"].isHidden())
        dialog.workflow.finish()
        dialog._stop_generation_progress()
        dialog.close()

    def test_audio_count_keeps_its_tooltip_and_layout_as_the_number_grows(self):
        summary = StoryGenerationSummary()
        self.addCleanup(summary.close)
        self.addCleanup(QToolTip.hideText)
        summary.resize(620, 220)

        def update(generated):
            summary.update_counts(
                total=20_000,
                original=3,
                skipped=1,
                generated=generated,
                fallback=0,
                queued=19_996 - generated,
            )
            self.application.processEvents()
            return [summary.labels[name].geometry() for name in summary.counts]

        def hover(label, x):
            point = QPoint(x, label.height() // 2)
            self.assertIs(summary.childAt(label.mapTo(summary, point)), label)
            QTest.mouseMove(label, point)
            self.application.sendEvent(
                label, QHelpEvent(QEvent.Type.ToolTip, point, label.mapToGlobal(point))
            )
            self.assertEqual(QToolTip.text(), label.toolTip())
            return next(
                widget
                for widget in self.application.topLevelWidgets()
                if widget.windowType() == Qt.WindowType.ToolTip and widget.isVisible()
            )

        initial = update(9)
        label = summary.labels["Generated audio"]
        tooltip = hover(label, label.contentsRect().left() + 3)
        position = tooltip.pos()
        self.assertEqual(update(10_000), initial)
        self.assertEqual(
            plain_label_text(label).split(), ["10,000", "Generated", "audio"]
        )
        self.assertIs(hover(label, label.contentsRect().center().x()), tooltip)
        self.assertEqual(tooltip.pos(), position)

    def test_reopening_restores_the_last_story_selection(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            store = PregenerationJobStore(root / "jobs")
            store.create_or_resume(content, ("main-1",))
            store.mark_prepared(store.create_or_resume(content, ("rhiannon",)))

            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=store,
                thread_pool=ManualThreadPool(),
            )

            self.assertEqual(dialog.selected_story_ids(), ("rhiannon",))
            self.assertIn(
                "Audio needed",
                dialog.stories.item(1).text(1),
            )
            self.assertIn("Audio needed", dialog.stories.item(0).text(1))
            dialog.deleteLater()

    def test_each_dialogue_is_recovered_before_pack_publication(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            final = OfflineGenerationResult(
                root / "output",
                root / "state.json",
                generated=2,
                failed=0,
                other_terminal=1,
            )
            recovery_result = OfflineRecoveryResult(
                final,
                attempted_actions=2,
                recovered=1,
                remaining_failed=0,
                remaining_action_counts=(),
                live_fallbacks=1,
            )
            generator = Mock()
            recovery = Mock()
            recovery.generate_and_recover.return_value = recovery_result
            pack_result = OfflinePackResult(
                identity="f" * 64,
                directory=root / "pack",
                manifest=root / "pack" / "game-pack.json",
                imported=Mock(),
                approved=2,
                live_fallbacks=1,
                story_lines=4,
                omissions=0,
                original_audio_lines=1,
            )
            publisher = Mock(wraps=OfflinePackPublisher())
            publisher.publish.return_value = pack_result
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                generator=generator,
                recovery=recovery,
                publisher=publisher,
                thread_pool=pool,
            )

            dialog.story_selection_header.checkbox.click()
            dialog.continue_button.click()
            self.run_next_task(pool)
            self.run_next_task(pool)
            dialog.continue_button.click()
            self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.RECOVERING)
            self.assertIs(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            recovery.generate_and_recover.assert_called_once()
            self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            self.assertIs(dialog.generation_result(), final)
            self.assertIs(dialog.recovery_result(), recovery_result)
            self.assertIs(dialog.pack_result(), pack_result)
            self.assertEqual(dialog.job().status, "prepared")
            self.assertTrue(
                all(
                    "Audio needed" in dialog.stories.item(row).text(1)
                    for row in range(dialog.stories.count())
                )
            )
            self.assertTrue(dialog.selection_panel.isHidden())
            self.assertEqual(dialog.step.text(), "Generation results")
            self.assertEqual(
                dialog.progress_phase.text(),
                "Audio saved",
            )
            self.assertEqual(dialog.results_summary.counts["Game audio"], 1)
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 2)
            self.assertEqual(dialog.results_summary.counts["Fallback to live TTS"], 1)
            self.assertTrue(dialog.results_summary.labels["Queued"].isHidden())
            self.assertTrue(dialog.continue_button.isHidden())
            self.assertFalse(dialog.progress_counts.text())
            self.assertFalse(dialog.progress_runtime.toolTip())
            dialog.cancel_button.click()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            dialog.deleteLater()

    def test_remaining_safe_repair_keeps_preparation_incomplete(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=ManualThreadPool(),
                generator=Mock(),
            )
            dialog.story_selection_header.checkbox.click()
            dialog._job = dialog.job_store.create_or_resume(
                content, dialog.selected_story_ids()
            )
            _job, generation_input, _generated, _items = fixture(root / "runtime")
            dialog._generation_input = replace(
                generation_input,
                story_index=content.story_index,
                story_index_sha256=content.story_index_sha256,
                ready_items=3,
            )
            dialog.workflow.stage = PreparationStage.RECOVERING
            dialog._start_generation_progress()
            dialog._progress_finished(
                OfflineGenerationProgress(
                    generated=2, failed=1, ready_line_ids=("reverse1999:1",)
                ),
                None,
            )
            self.assertTrue(dialog.play_ready_button.isEnabled())
            generation = OfflineGenerationResult(
                root / "output",
                root / "state.json",
                generated=2,
                failed=1,
                other_terminal=0,
            )
            result = OfflineRecoveryResult(
                generation=generation,
                attempted_actions=1,
                recovered=1,
                remaining_failed=1,
                remaining_action_counts=(("safe_resume", 1),),
            )

            dialog._recovery_finished(result, None)

            self.assertEqual(dialog.progress_phase.text(), "Automatic recovery paused")
            self.assertIn("not complete", dialog.resume_status.text())
            self.assertEqual(dialog.results_summary.counts["Generated audio"], 2)
            self.assertIsNot(dialog.workflow.stage, PreparationStage.PUBLISHING_PACK)
            self.assertTrue(dialog.play_ready_button.isEnabled())
            reading = Mock()
            dialog.readingRequested.connect(reading)
            dialog.play_ready_button.click()
            reading.assert_called_once_with(True)
            dialog.deleteLater()

    def test_missing_content_keeps_recovery_actions_in_source_menu(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery((), ("Importer is not installed",)),
            job_store=PregenerationJobStore(Path("unused")),
        )
        self.addCleanup(dialog.deleteLater)

        self.assertTrue(dialog.game_source_button.isVisibleTo(dialog))
        self.assertEqual(self._source_actions(dialog), [])
        for action in (
            dialog.detect_game_action,
            dialog.import_game_folder_action,
            dialog.import_index_action,
        ):
            self.assertIn(action, dialog.game_source_menu.actions())
            self.assertTrue(action.isVisible())
        self.assertTrue(dialog.source_status.isVisibleTo(dialog))
        self.assertIn("Importer is not installed", dialog.source_status.text())
        self.assertFalse(dialog.continue_button.isEnabled())
        self.assertTrue(dialog.import_index_action.isEnabled())

    def test_installed_game_import_runs_off_ui_thread_and_adds_content(self):
        with TemporaryDirectory() as temporary_directory:
            content = inspect_story_index(
                write_story_index(Path(temporary_directory) / "content")
            )
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.import_installed.return_value = content
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery(()),
                job_store=PregenerationJobStore(Path(temporary_directory) / "jobs"),
                importer=importer,
                thread_pool=pool,
            )

            with patch(
                "vntts.pregeneration.ui.dialog.QFileDialog.getExistingDirectory",
                return_value="/selected/game",
            ):
                dialog._prepared_voice_manifest = Path("stale-voices.json")
                dialog._prepared_voice_job = "stale-job"
                dialog.import_game_folder_action.trigger()
            self.assertIs(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertFalse(dialog.game_source_button.isEnabled())
            self.assertEqual(dialog.cancel_button.text(), "Cancel import")
            self.assertEqual(len(pool.tasks), 1)

            self.run_next_task(pool)

            self.assertEqual(
                importer.import_installed.call_args.args[1],
                "/selected/game",
            )
            self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
            self.assertIsNone(dialog._prepared_voice_manifest)
            self.assertIsNone(dialog._prepared_voice_job)
            self.assertEqual(len(self._source_actions(dialog)), 1)
            self.assertEqual(dialog.stories.count(), 2)
            self.assertIn("successfully", dialog.source_status.text())
            dialog.deleteLater()

    def test_import_cancel_waits_for_worker_terminal_result(self):
        importer = Mock()
        importer.availability.return_value = ImporterAvailability(True, "Ready")

        def import_installed(cancel_event, installation_root, *, progress):
            self.assertIsNone(installation_root)
            if cancel_event.is_set():
                raise GameContentImportCancelled("cancelled")
            raise AssertionError("cancel event was not delivered")

        importer.import_installed.side_effect = import_installed
        pool = ManualThreadPool()
        dialog = OfflineAudioPreparationDialog(
            AppSettings(),
            discovery=lambda: ContentDiscovery(()),
            importer=importer,
            thread_pool=pool,
        )

        dialog.detect_game_action.trigger()
        dialog.cancel_button.click()

        self.assertIs(dialog.workflow.stage, PreparationStage.IMPORTING)
        self.assertIn("Cancelling", dialog.source_status.text())
        self.run_next_task(pool)

        self.assertIsNot(dialog.workflow.stage, PreparationStage.IMPORTING)
        self.assertEqual(dialog.source_status.text(), "Game import cancelled.")
        dialog.deleteLater()

    def test_voice_matching_cancel_waits_for_worker_and_closes_cleanly(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            voice_plan_store = Mock()

            def create(
                _job, _settings, *, cancellation, ignore_decisions=False, **_options
            ):
                self.assertFalse(ignore_decisions)
                self.assertTrue(cancellation.is_set())
                raise PregenerationVoiceCancelled("cancelled")

            voice_plan_store.create.side_effect = create
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_plan_store=voice_plan_store,
                thread_pool=pool,
            )

            dialog.story_selection_header.checkbox.click()
            dialog.continue_button.click()
            dialog.cancel_button.click()

            self.assertTrue(dialog.workflow.matching_voices)
            self.assertIn("Cancelling voice", dialog.progress_phase.text())
            self.run_next_task(pool)

            self.assertFalse(dialog.workflow.matching_voices)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
        dialog.deleteLater()

    def test_voice_matching_uses_candidates_prepared_by_game_importer(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(
                write_story_index(root / "content"),
                provider_id="reverse1999",
            )
            job = PregenerationJobStore(root / "jobs").create_or_resume(
                content,
                tuple(selection.selection_id for selection in content.selections),
            )
            manifest = root / "candidate-manifest.json"
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_source_audio_semantics.return_value = None

            def prepare_candidates(*_args, scan_progress, **_kwargs):

                scan_progress(SourceAudioProgress("portraits", 1, 1, "publishing"))
                self.assertEqual(
                    dialog.progress_phase.text(), "Finding character portraits"
                )
                return manifest

            importer.prepare_voice_candidates.side_effect = prepare_candidates
            voice_plan = Mock()
            voice_plan_store = Mock()
            voice_plan_store.create.return_value = voice_plan
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                importer=importer,
                job_store=PregenerationJobStore(root / "other-jobs"),
                voice_plan_store=voice_plan_store,
            )

            dialog.workflow.stage = PreparationStage.PLANNING_VOICES

            def match_voices(*_args, **_kwargs):
                dialog.decoderProgress.emit("Checking preview speech for Tennant...")
                self.assertEqual(
                    dialog.progress_phase.text(),
                    "Checking preview speech for Tennant...",
                )
                return voice_plan

            voice_plan_store.create.side_effect = match_voices
            effective_settings = AppSettings(
                speech_backend="pocket-tts", tts_profile="default"
            )
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.find_default_voice_manifest",
                    return_value=None,
                ),
                patch(
                    "vntts.pregeneration.ui.dialog.resolve_pregeneration_settings",
                    return_value=effective_settings,
                ),
            ):
                result = dialog._create_voice_plan(job)

            self.assertIs(result.plan, voice_plan)
            self.assertEqual(
                result.job.catalog_story_index_sha256, content.story_index_sha256
            )
            self.assertEqual(dialog.current_content(), content)
            importer.prepare_voice_candidates.assert_called_once_with(
                result.job,
                dialog.voice_cancel_event,
                speech_backend=effective_settings.speech_backend,
                progress=dialog.decoderProgress.emit,
                scan_progress=dialog.sourceAudioProgress.emit,
            )
            self.assertEqual(
                voice_plan_store.create.call_args.kwargs["manifest_path"],
                manifest,
            )
            self.assertIs(voice_plan_store.create.call_args.args[1], effective_settings)
            dialog.deleteLater()

    def test_voice_preparation_shows_current_action_and_elapsed_time_until_cancelled(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            updates = []
            dialog.phaseChanged.connect(updates.append)
            with patch("vntts.pregeneration.ui.dialog.monotonic", return_value=100):
                dialog.story_selection_header.checkbox.click()
                dialog.continue_button.click()
            self.assertTrue(dialog.progress_timer.isActive())
            self.assertFalse(dialog.progress_timing.isHidden())
            message = (
                "Checking voice 2 of 17: Tennant. Reference 1 of 3: "
                "Starting the preview model. First use also loads its weights..."
            )
            with patch("vntts.pregeneration.ui.dialog.monotonic", return_value=120):
                dialog.decoderProgress.emit(message)
            self.assertEqual(dialog.progress_phase.text(), message)
            self.assertEqual(updates[-1], message)
            self.assertIn("20s elapsed", dialog.progress_timing.text())
            self.assertIn("Last update 0s ago", dialog.progress_timing.text())
            self.assertEqual(dialog.progress_bar.maximum(), 0)
            self.assertTrue(dialog.progress_phase.wordWrap())
            with patch("vntts.pregeneration.ui.dialog.monotonic", return_value=190):
                dialog._poll_generation_progress()
            self.assertIn("90s elapsed", dialog.progress_timing.text())
            self.assertIn("Last update 70s ago", dialog.progress_timing.text())
            with patch("vntts.pregeneration.ui.dialog.monotonic", return_value=195):
                dialog.decoderProgress.emit(
                    "Checking voice 2 of 17: Tennant. Generating preview audio..."
                )
            self.assertIn("Last update 0s ago", dialog.progress_timing.text())
            dialog._cancel_or_reject()
            phase = dialog.progress_phase.text()
            dialog.decoderProgress.emit("Late progress after cancel")
            self.assertEqual(dialog.progress_phase.text(), phase)
            dialog._voice_plan_finished(None, PregenerationVoiceCancelled("cancelled"))
            self.assertFalse(dialog.progress_timer.isActive())
            self.assertTrue(dialog.progress_timing.isHidden())
            dialog.voice_runner.cancel()

    def test_semantic_successor_replaces_job_only_after_voice_plan_succeeds(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = inspect_story_index(
                write_story_index(root / "source", generated_text="Original."),
                provider_id="reverse1999",
            )
            successor = inspect_story_index(
                write_story_index(root / "successor", generated_text="Successor."),
                provider_id="reverse1999",
            )
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(source, ("main-1",))
            importer = Mock(provider_id="reverse1999", display_name="Reverse: 1999")
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_source_audio_semantics.return_value = successor
            importer.prepare_voice_candidates.return_value = None
            plans = Mock()
            plans.create.return_value = empty_voice_plan()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((source,)),
                importer=importer,
                job_store=jobs,
                voice_plan_store=plans,
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = job

            with patch(
                "vntts.pregeneration.ui.dialog.find_default_voice_manifest",
                return_value=None,
            ):
                result = dialog._create_voice_plan(job, semantic_enabled=True)

            self.assertNotEqual(result.job.story_index_sha256, job.story_index_sha256)
            self.assertEqual(
                plans.create.call_args.args[0].story_index_sha256,
                result.job.story_index_sha256,
            )
            with patch.object(dialog, "_start_generation_input") as start_input:
                dialog._voice_plan_finished(result, None)

        self.assertEqual(dialog.job(), result.job)
        start_input.assert_called_once_with(result.plan)

    def test_generation_input_cancel_waits_for_its_worker(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            voice_plan = empty_voice_plan()
            voice_plan_store = Mock()
            voice_plan_store.create.return_value = voice_plan
            input_store = Mock()

            def materialize(_job, selected_plan, *, cancellation, defer_recordings):
                self.assertIs(selected_plan, voice_plan)
                self.assertTrue(defer_recordings)
                self.assertTrue(cancellation.is_set())
                raise PregenerationQueueCancelled("cancelled")

            input_store.materialize.side_effect = materialize
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_plan_store=voice_plan_store,
                input_store=input_store,
                thread_pool=pool,
            )

            dialog.story_selection_header.checkbox.click()
            dialog.continue_button.click()
            self.run_next_task(pool)
            dialog.continue_button.click()
            self.assertIs(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)

            dialog.cancel_button.click()
            self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.PREPARING_INPUTS)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            dialog.deleteLater()

    def test_rematch_voices_requires_confirmation_in_the_voice_step(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            selected = dialog.selected_story_ids()
            self.assertFalse(dialog.rematch_voices.isVisibleTo(dialog))
            dialog.continue_button.click()
            self.run_next_task(pool)
            self.run_next_task(pool)
            self.assertTrue(dialog.workflow.awaiting_confirmation)
            self.assertFalse(dialog.rematch_voices.isVisibleTo(dialog))
            dialog.more_voice_actions_toggle.click()
            self.assertTrue(dialog.rematch_voices.isVisibleTo(dialog))
            plan = dialog.voice_plan()

            with patch(
                "vntts.pregeneration.ui.dialog.QMessageBox.question",
                return_value=QMessageBox.StandardButton.No,
            ):
                dialog.rematch_voices.click()
            self.assertIs(dialog.voice_plan(), plan)
            self.assertEqual(pool.tasks, [])
            self.assertIsNone(dialog._prepared_voice_manifest)

            with (
                patch(
                    "vntts.pregeneration.ui.dialog.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Yes,
                ),
                patch.object(
                    dialog.voice_plan_store,
                    "create",
                    wraps=dialog.voice_plan_store.create,
                ) as create,
                patch.object(dialog.importer, "prepare_voice_candidates") as prepare,
            ):
                dialog.rematch_voices.click()
                self.run_next_task(pool)
                self.run_next_task(pool)
            prepare.assert_not_called()
            self.assertTrue(create.call_args.kwargs["ignore_decisions"])
            self.assertEqual(create.call_args.args[0].selected_story_ids, selected)
            self.assertEqual(dialog.selected_story_ids(), selected)
            self.assertFalse(dialog.workflow.rematch)
            self.assertTrue(dialog.workflow.awaiting_confirmation)

    def test_failed_voice_rematch_does_not_change_the_selection_or_stick_on_retry(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                thread_pool=pool,
            )
            self.addCleanup(dialog.deleteLater)
            dialog.stories.item(0).setCheckState(0, Qt.CheckState.Checked)
            selected = dialog.selected_story_ids()
            dialog.continue_button.click()
            self.run_next_task(pool)
            self.run_next_task(pool)
            with (
                patch(
                    "vntts.pregeneration.ui.dialog.QMessageBox.question",
                    return_value=QMessageBox.StandardButton.Yes,
                ),
                patch.object(
                    dialog.voice_plan_store,
                    "create",
                    side_effect=ValueError("candidate import failed"),
                ),
            ):
                dialog.more_voice_actions_toggle.click()
                dialog.rematch_voices.click()
                self.run_next_task(pool)
            self.assertFalse(dialog.workflow.rematch)
            self.assertEqual(dialog.selected_story_ids(), selected)
            self.assertIn("candidate import failed", dialog.resume_status.text())
            with patch.object(
                dialog.voice_plan_store,
                "create",
                wraps=dialog.voice_plan_store.create,
            ) as create:
                dialog.continue_button.click()
                self.run_next_task(pool)
            self.assertFalse(create.call_args.kwargs["ignore_decisions"])

    def test_offline_qwen_confirmation_uses_saved_narrator_with_live_public_pocket(
        self,
    ):
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.voices import (
            VoicePlanStore,
            resolve_pregeneration_settings,
        )
        from vntts.voices import CharacterVoiceRegistry, remember_voice_binding

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("main-1", "rhiannon"))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            settings = AppSettings(
                voice_manifest=str(manifest),
                speech_backend="pocket-tts",
                offline_speech_backend="qwen-tts",
            )
            plans = VoicePlanStore(jobs, voice_library=library)
            plan = plans.create(
                job, resolve_pregeneration_settings(settings), manifest_path=manifest
            )
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=plans,
                voice_library=library,
                thread_pool=ManualThreadPool(),
            )
            self.addCleanup(dialog.deleteLater)
            dialog._job = job
            dialog._voice_plan = plan
            dialog.show()
            dialog.content_scroll.show()
            dialog._show_voice_confirmation(plan)

            self.assertTrue(dialog.voice_confirmation.isVisible())
            self.assertIn("Centurion", dialog.confirmed_narrator.text())
            self.assertIn("Qwen", dialog.confirmed_narrator.toolTip())
            self.assertIsNotNone(dialog.narrator_choice.currentData())
            self.assertGreater(dialog.voice_routes.count(), 0)
            self.assertTrue(dialog.voice_routes.isVisible())
            self.assertFalse(dialog._voice_plan_needs_update())
            self.assertTrue(dialog.continue_button.isEnabled())
            self.assertEqual(dialog.continue_button.text(), "Generate audio")
            with patch.object(dialog, "_start_generation_input") as prepare_input:
                dialog.continue_button.click()
            prepare_input.assert_called_once_with(plan)
            self.assertEqual(dialog.settings.speech_backend, "pocket-tts")

    def test_narrator_draft_stays_visible_and_rolls_back_when_replan_fails(self):
        readiness = self.enterContext(pocket_model_readiness(True))
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.voices import VoicePlanStore

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("main-1",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:alba")
            settings = AppSettings(
                voice_manifest=str(manifest),
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                settings,
                manifest_path=manifest,
            )
            pool = ManualThreadPool()
            failing_store = Mock()
            failing_store.create.side_effect = ValueError("replan failed")
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((content,)),
                job_store=jobs,
                voice_plan_store=failing_store,
                voice_library=library,
                thread_pool=pool,
            )
            dialog._job = job
            dialog._voice_plan = plan
            dialog._show_voice_confirmation(plan)

            marius = dialog.narrator_choice.findData("preset:marius")
            self.assertGreaterEqual(marius, 0)
            dialog.narrator_choice.setCurrentIndex(marius)
            self.assertIn("Marius", dialog.confirmed_narrator.text())
            readiness.return_value = False
            dialog.pocket_setup.refresh()
            self.assertEqual(dialog.narrator_choice.currentData(), "preset:marius")
            readiness.return_value = True
            dialog.pocket_setup.refresh()
            with patch(
                "vntts.pregeneration.ui.dialog.CharacterVoiceRegistry.from_file"
            ) as load:
                dialog.continue_button.click()
                load.assert_not_called()
            self.assertEqual(library.binding("Narrator").source_id, "preset:marius")

            self.run_next_task(pool)

            self.assertEqual(library.binding("Narrator").source_id, "preset:alba")
            self.assertIn("replan failed", dialog.resume_status.text())
            dialog.deleteLater()

    @pocket_model_readiness(True)
    def test_voice_choice_replans_against_reimported_story_content(self):
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.voices import VoicePlanStore

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story_index = write_story_index(root / "content")
            content = inspect_story_index(story_index)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("main-1",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:alba")
            settings = AppSettings(voice_manifest=str(manifest))
            plans = VoicePlanStore(jobs, voice_library=library)
            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_source_audio_semantics.return_value = None
            importer.prepare_voice_candidates.return_value = manifest
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=lambda: ContentDiscovery((inspect_story_index(story_index),)),
                job_store=jobs,
                voice_plan_store=plans,
                voice_library=library,
                importer=importer,
                input_store=Mock(),
                thread_pool=pool,
            )
            prepared = dialog._create_voice_plan(job)
            dialog._job = prepared.job
            dialog._show_voice_confirmation(prepared.plan)
            self.assertEqual(dialog._prepared_voice_job, prepared.job.job_id)
            write_story_index(root / "content", generated_text="Updated game dialogue.")
            library.select("Narrator", route="voice", source_id="preset:marius")

            dialog.apply_narrator_settings(settings, voice_changed=True)
            self.run_next_task(pool)  # Old job detects the replaced index.
            self.run_next_task(pool)  # Refreshes content and creates a new job.
            self.run_next_task(pool)  # Replans with the saved voice.

            self.assertNotEqual(dialog.job().job_id, prepared.job.job_id)
            self.assertEqual(dialog.job().selected_story_ids, ("main-1",))
            self.assertEqual(
                dialog.job().catalog_story_index_sha256,
                inspect_story_index(story_index).story_index_sha256,
            )
            self.assertEqual(library.binding("Narrator").source_id, "preset:marius")
            self.assertEqual(dialog.step.text(), "Choose voices")
            self.assertFalse(dialog.selection_panel.isVisible())
            dialog.deleteLater()

    @pocket_model_readiness(True)
    def test_changed_story_selection_requires_explicit_review(self):
        from tests.voice_manifest_fixtures import write_manifest
        from vntts.pregeneration.jobs.voices import VoicePlanStore

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story_index = write_story_index(root / "content")
            content = inspect_story_index(story_index)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("main-1",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:alba")
            settings = AppSettings(voice_manifest=str(manifest))
            plans = VoicePlanStore(jobs, voice_library=library)
            plan = plans.create(job, settings, manifest_path=manifest)
            missing_story = False

            def discovery():
                refreshed = inspect_story_index(story_index)
                if missing_story:
                    refreshed = replace(
                        refreshed,
                        selections=tuple(
                            selection
                            for selection in refreshed.selections
                            if selection.selection_id != "main-1"
                        ),
                    )
                return ContentDiscovery((refreshed,))

            importer = Mock()
            importer.availability.return_value = ImporterAvailability(True, "Ready")
            importer.prepare_voice_candidates.return_value = manifest
            pool = ManualThreadPool()
            dialog = OfflineAudioPreparationDialog(
                settings,
                discovery=discovery,
                job_store=jobs,
                voice_plan_store=plans,
                voice_library=library,
                importer=importer,
                thread_pool=pool,
            )
            dialog._job = job
            dialog._voice_plan = plan
            dialog._show_voice_confirmation(plan)
            write_story_index(root / "content", generated_text="Updated game dialogue.")
            missing_story = True
            marius = dialog.narrator_choice.findData("preset:marius")
            self.assertGreaterEqual(marius, 0)
            dialog.narrator_choice.setCurrentIndex(marius)
            dialog.continue_button.click()
            self.run_next_task(pool)
            self.run_next_task(pool)

            self.assertEqual(dialog.job().job_id, job.job_id)
            self.assertIn("no longer contains", dialog.resume_status.text())
            self.assertFalse(dialog.workflow.matching_voices)
            self.assertEqual(library.binding("Narrator").source_id, "preset:marius")
            dialog.deleteLater()

    def test_cancel_during_changed_story_refresh_closes_dialog(self):
        dialog = OfflineAudioPreparationDialog(
            AppSettings(), discovery=lambda: ContentDiscovery(())
        )
        dialog.workflow.stage = PreparationStage.PLANNING_VOICES
        dialog.cancel_button.click()

        dialog._stale_voice_job_finished(None, None)

        self.assertFalse(dialog.workflow.matching_voices)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
        dialog.deleteLater()

    def test_generation_cancel_terminates_before_dialog_closes(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_story_index(root / "content"))
            pool = ManualThreadPool()
            voice_plan = empty_voice_plan()
            voice_plan_store = Mock()
            voice_plan_store.create.return_value = voice_plan
            generation_input = PregenerationInput(
                identity="d" * 64,
                directory=root / "generation-input",
                story_index=root / "story-index.jsonl",
                voice_manifest=root / "voice-manifest.json",
                queue=root / "queue.jsonl",
                queue_sha256="e" * 64,
                queue_items=2,
                ready_items=2,
                narrator_fallback_roles=(),
                story_index_sha256="f" * 64,
                voice_manifest_sha256="0" * 64,
                source_audio_semantic_evidence_sha256=None,
            )
            input_store = Mock()
            input_store.materialize.return_value = generation_input
            input_store.was_confirmed.return_value = False
            generator = Mock()

            def generate(selected_input, selected_plan, cancellation):
                self.assertIs(selected_input, generation_input)
                self.assertIs(selected_plan, voice_plan)
                self.assertTrue(cancellation.is_set())
                raise OfflineGenerationCancelled("cancelled")

            generator.generate.side_effect = generate
            publisher = Mock()
            publisher.inspect_changes.return_value = OfflinePreparationChanges(
                0, 2, 0, 0, 0, 0, 0, 0
            )
            dialog = OfflineAudioPreparationDialog(
                AppSettings(),
                discovery=lambda: ContentDiscovery((content,)),
                job_store=PregenerationJobStore(root / "jobs"),
                voice_plan_store=voice_plan_store,
                input_store=input_store,
                generator=generator,
                publisher=publisher,
                thread_pool=pool,
            )

            dialog.story_selection_header.checkbox.click()
            dialog.continue_button.click()
            self.run_next_task(pool)
            self.run_next_task(pool)
            dialog.continue_button.click()
            self.assertIs(dialog.workflow.stage, PreparationStage.GENERATING)

            dialog.cancel_button.click()
            self.assertIn("Cancelling generation", dialog.progress_phase.text())
            self.run_next_task(pool)

            self.assertIsNot(dialog.workflow.stage, PreparationStage.GENERATING)
            self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            dialog.deleteLater()


if __name__ == "__main__":
    unittest.main()
