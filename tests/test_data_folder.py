import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.pregeneration.job_fixtures import fixture
from tests.story_fixtures import write_story_index
from vntts import data_folder
from vntts.application_directories import get_local_data_directory
from vntts.game_pack import import_game_pack
from vntts.pregeneration.jobs.pack import OfflinePackPublisher
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.reading.content.story_index import inspect_story_index
from vntts.selected_story_snapshot import create_selected_story_snapshot
from vntts.settings import AppSettings, load_app_settings


def published_pack(root):
    job, inputs, generated, _items = fixture(root)
    return OfflinePackPublisher().publish(job, inputs, generated)


class DataFolderMoveTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.original = self.root / "VNTTS"
        self.original.mkdir()
        self.enterContext(
            patch(
                "vntts.application_directories.default_data_directory",
                return_value=self.original,
            )
        )
        self.enterContext(
            patch.object(
                data_folder, "default_data_directory", return_value=self.original
            )
        )
        self.audio = self.original / "pregeneration" / "line.wav"
        self.audio.parent.mkdir()
        self.audio.write_bytes(b"prepared audio")
        self.destination = self.root / "Chosen folder"
        self.destination.mkdir()

    def move(self, destination: Path) -> None:
        data_folder.request_data_folder_move(destination)
        with data_folder.desktop_storage_lock():
            data_folder.apply_pending_data_folder_move()

    def test_move_preserves_old_references_and_hard_links_across_repeated_moves(self):
        duplicate = self.audio.with_name("another.wav")
        os.link(self.audio, duplicate)
        self.assertEqual(
            data_folder.data_folder_size(self.original), self.audio.stat().st_size
        )
        self.move(self.destination)

        self.assertEqual(get_local_data_directory(), self.destination)
        current_audio = self.destination / self.audio.relative_to(self.original)
        self.assertEqual(current_audio.read_bytes(), b"prepared audio")
        self.assertTrue(self.audio.samefile(current_audio))
        self.assertTrue(self.audio.samefile(duplicate))
        self.assertIsNone(data_folder.get_pending_data_folder_move())
        self.assertFalse(any(self.root.glob(".vntts-move-*")))

        next_destination = self.root / "Another folder"
        next_destination.mkdir()
        self.move(next_destination)
        next_audio = next_destination / self.audio.relative_to(self.original)
        self.assertEqual(get_local_data_directory(), next_destination)
        self.assertTrue(self.audio.samefile(next_audio))
        self.assertTrue(current_audio.samefile(next_audio))

    def test_interrupted_publication_restores_the_original(self):
        data_folder.request_data_folder_move(self.destination)
        rename = Path.rename

        def interrupt_publication(path, target):
            if path.name.endswith("-next"):
                raise KeyboardInterrupt
            return rename(path, target)

        with patch.object(Path, "rename", interrupt_publication):
            with self.assertRaises(KeyboardInterrupt):
                data_folder.apply_pending_data_folder_move()
        # Emulate cancelling a pending request and starting a fresh process.
        data_folder.cancel_data_folder_move()
        data_folder.apply_pending_data_folder_move()
        self.assertEqual(get_local_data_directory(), self.original)
        self.assertEqual(self.audio.read_bytes(), b"prepared audio")
        self.assertFalse(any(self.root.glob(".vntts-move-*")))

    def test_existing_prepared_pack_opens_from_the_new_folder(self):
        pack = published_pack(self.original / "pregeneration" / "fixture")
        settings = AppSettings(game_window_title="Fixture", capture_mode="window")

        self.move(self.destination)

        restored = import_game_pack(pack.manifest).apply_to(settings)
        self.assertIsNotNone(restored.generated_audio_manifest)
        self.assertTrue(
            Path(restored.generated_audio_manifest)
            .resolve()
            .is_relative_to(self.destination)
        )

    def test_prepared_audio_does_not_need_the_previous_drive(self):
        self.move(self.destination)
        pack = published_pack(self.destination / "pregeneration" / "fixture")
        settings = AppSettings(game_window_title="Fixture", capture_mode="window")
        next_destination = self.root / "Another folder"
        next_destination.mkdir()

        self.move(next_destination)
        data_folder._unlink_redirect(self.destination)

        moved_manifest = next_destination / pack.manifest.relative_to(self.destination)
        restored = import_game_pack(moved_manifest).apply_to(settings)
        self.assertIsNotNone(restored.generated_audio_manifest)
        self.assertTrue(
            Path(restored.generated_audio_manifest)
            .resolve()
            .is_relative_to(next_destination)
        )

    def test_desktop_uses_the_common_folder_for_new_diagnostics(self):
        external = self.root / "External diagnostics"
        external.mkdir()
        history = external / "saved.txt"
        history.write_text("diagnostic", encoding="utf-8")
        settings_path = self.original / "settings.json"
        AppSettings(ocr_diagnostics_directory=str(external)).save(settings_path)
        self.move(self.destination)
        settings = load_app_settings(settings_path, environment={}, managed_output=True)
        self.assertEqual(
            Path(settings.ocr_diagnostics_directory),
            self.destination / "ocr-diagnostics",
        )
        self.assertEqual(history.read_text(encoding="utf-8"), "diagnostic")

    def test_selected_story_snapshot_still_admits_its_original_rows(self):
        source = write_story_index(self.original / "game-content")
        content = inspect_story_index(source)
        store = PregenerationJobStore(self.original / "jobs")
        job = store.create_or_resume(content, (content.selections[0].selection_id,))
        snapshot = create_selected_story_snapshot(
            source,
            content.story_index_sha256,
            job.selected_line_ids,
            job.selected_story_ids,
            self.original / "snapshots",
        )
        self.move(self.destination)
        moved = inspect_story_index(
            self.destination / snapshot.relative_to(self.original)
        )
        self.assertEqual(
            moved.source_story_index,
            self.destination / source.relative_to(self.original),
        )

    def test_copy_failure_leaves_original_and_selected_folder_usable(self):
        with patch.object(data_folder, "_copy_folder", side_effect=OSError("No space")):
            with self.assertRaisesRegex(OSError, "No space"):
                self.move(self.destination)
        self.assertEqual(get_local_data_directory(), self.original)
        self.assertEqual(self.audio.read_bytes(), b"prepared audio")
        self.assertEqual(list(self.destination.iterdir()), [])
        self.assertFalse(any(self.root.glob(".vntts-move-*")))

    def test_does_not_schedule_a_nonempty_or_nested_folder(self):
        nested = self.original / "subdirectory"
        nested.mkdir()
        existing = self.destination / "user-file"
        existing.write_text("keep", encoding="utf-8")
        for destination in (nested, self.destination, self.original.parent):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                data_folder.request_data_folder_move(destination)
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep")
        self.assertIsNone(data_folder.get_pending_data_folder_move())
