import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.audio import write_pcm16_wav

from tests.bulk_generation_fixtures import audio_samples
from tests.story_fixtures import write_story_index
from tests.symlink_support import symlink_or_skip
from vntts.application_directories import data_folder_control_directory
from vntts.audio.store import SharedAudioStore
from vntts.data_folder import data_folder_size, request_data_folder_move
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.prepared_audio.catalog import PreparationCatalog, PreparationCatalogError
from vntts.reading.content.story_index import inspect_story_index
from vntts.storage import (
    apply_pending_cleanup,
    cancel_cleanup,
    cleanup_pending,
    inspect_storage,
    schedule_cleanup,
    scheduled_cleanup,
)


class StorageTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.root = self.base / "data"
        self.enterContext(
            patch(
                "vntts.application_directories.default_data_directory",
                return_value=self.root,
            )
        )
        self.live = self.root / "audio-cache"
        self.previews = self.root / "pregeneration/voice-auditions"
        self.jobs = self.root / "pregeneration/jobs"

    def write(self, path, data=b"recording"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_optional_scan_and_undo_keep_all_files(self):
        self.assertFalse(inspect_storage(self.root).items)
        audio = self.write(self.live / "speech.wav")
        report = inspect_storage(self.root)
        schedule_cleanup(report, {"live"})
        self.assertEqual(set(scheduled_cleanup()), {"live"})
        self.assertTrue(audio.exists())
        cancel_cleanup()
        with patch("vntts.storage.inspect_storage") as scan:
            apply_pending_cleanup()
            scan.assert_not_called()
        self.assertTrue(audio.exists())
        (self.base / "new").mkdir()
        request_data_folder_move(self.base / "new")
        with self.assertRaisesRegex(ValueError, "move"):
            schedule_cleanup(report, {"live"})

    def test_unique_cost_and_shared_object_survive_until_last_consumer(self):
        self.live.mkdir(parents=True)
        self.previews.mkdir(parents=True)
        store = SharedAudioStore(self.jobs / "audio-store")
        source = self.base / "seed.wav"
        write_pcm16_wav(source, audio_samples(), 16000)
        obj = store.put("saved", source)
        size = obj.stat().st_size
        source.unlink()
        os.link(obj, self.live / "a.wav")
        os.link(obj, self.live / "b.wav")
        os.link(obj, self.previews / "c.wav")
        report = inspect_storage(self.root)
        self.assertEqual(sum(report.categories.values()), data_folder_size(self.root))
        self.assertEqual(report.reclaimable({"live"}), 0)
        self.assertEqual(report.reclaimable({"previews"}), 0)
        self.assertEqual(report.reclaimable({"live", "previews"}), size)
        self.assertEqual([item.size for item in report.items], [size, size])
        schedule_cleanup(report, {"live"})
        apply_pending_cleanup()
        self.assertFalse(self.live.exists())
        self.assertTrue((self.previews / "c.wav").samefile(obj))
        self.assertIn("saved", dict(store.iter_bindings()))
        report = inspect_storage(self.root)
        self.assertEqual(report.reclaimable({"previews"}), size)
        schedule_cleanup(report, {"previews"})
        apply_pending_cleanup()
        self.assertFalse(obj.exists())
        self.assertFalse(dict(store.iter_bindings()))

    def test_protected_and_external_links_are_not_counted_as_released(self):
        self.live.mkdir(parents=True)
        voice = self.write(self.root / "voice-library/voice.wav")
        external = self.write(self.base / "recording.wav")
        os.link(voice, self.live / "voice.wav")
        os.link(external, self.live / "external.wav")
        model = self.write(self.root / "models/model")
        game = self.write(self.root / "game-content/story-index.jsonl")
        unrelated = self.write(self.jobs / "abc/generation-output-001/line.wav")
        self.write(self.live / "generated.wav", b"new")
        report = inspect_storage(self.root)
        self.assertEqual(report.reclaimable({"live"}), 3)
        self.assertEqual([i.key for i in report.items], ["live"])
        schedule_cleanup(report, {"live"})
        apply_pending_cleanup()
        for path in (voice, external, model, game, unrelated):
            self.assertEqual(path.read_bytes(), b"recording")

    def prepare_story(self, jobs, story, content, selection_id, digit, combined=False):
        job = jobs.create_or_resume(content, (selection_id,))
        folder = self.jobs / job.job_id
        source = folder / f"generation-input-{digit * 16}"
        jobs.catalog.save_input(
            job.job_id, {"identity": digit * 64, "queue_sha256": "a" * 64}, source
        )
        index = Path(jobs.selected_content(job).story_index).read_bytes()
        self.write(source / "story-index.jsonl", index)
        self.write(folder / f"generation-output-{digit * 16}" / "progress.json")
        pack = folder / "game-packs" / f"pack-{digit * 24}"
        self.write(
            pack / "story/story-index.jsonl",
            story.read_bytes() if combined else index,
        )
        self.write(
            pack / "game-pack.json",
            json.dumps(
                {
                    "vntts.self-service": {
                        "identity": digit * 64,
                        "job_id": job.job_id,
                        "generation_input_identity": digit * 64,
                    }
                }
            ).encode(),
        )
        return jobs.mark_prepared(job), pack

    def test_restart_reconciles_retired_story_with_the_sqlite_commit(self):
        story = write_story_index(self.root / "game-content")
        content = inspect_story_index(story)
        jobs = PregenerationJobStore(self.jobs)
        job, pack = self.prepare_story(jobs, story, content, "main-1", "1")
        output = self.jobs / job.job_id / ("generation-output-" + "1" * 16)
        original = self.write(pack / "line.wav")
        os.link(original, output / "line.wav")
        mark_cleared = jobs.catalog.mark_audio_cleared

        for committed in (False, True):
            with self.subTest(committed=committed):

                def interrupt(batch):
                    if committed:
                        mark_cleared(batch)
                    raise SystemExit

                schedule_cleanup(inspect_storage(self.root), {job.job_id})
                with (
                    patch.object(
                        PreparationCatalog, "mark_audio_cleared", side_effect=interrupt
                    ),
                    self.assertRaises(SystemExit),
                ):
                    apply_pending_cleanup()
                self.assertFalse(output.exists())
                self.assertFalse(pack.exists())
                self.assertTrue(cleanup_pending())
                apply_pending_cleanup()
                apply_pending_cleanup()
                self.assertFalse(cleanup_pending())
                reopened = PregenerationJobStore(self.jobs)
                if committed:
                    self.assertFalse(output.exists())
                    self.assertFalse(pack.exists())
                    self.assertFalse(reopened.published_packs(job))
                    self.assertNotIn("main-1", reopened.story_statuses(content))
                    self.assertEqual(
                        [i.key for i in inspect_storage(self.root).items], ["retired"]
                    )
                else:
                    self.assertTrue(original.samefile(output / "line.wav"))
                    self.assertTrue(reopened.published_packs(job))
                    self.assertEqual(
                        reopened.story_statuses(content), {"main-1": "ready"}
                    )

    def test_interrupted_staging_and_recovery_preserve_newer_audio(self):
        old = self.write(self.live / "old.wav", b"longer recording")
        preview = self.write(self.previews / "preview.wav")
        schedule_cleanup(inspect_storage(self.root), {"live", "previews"})
        rename = Path.rename

        def interrupt(path, destination):
            if path == self.previews:
                raise SystemExit
            return rename(path, destination)

        with patch.object(Path, "rename", interrupt), self.assertRaises(SystemExit):
            apply_pending_cleanup()
        self.assertFalse(old.exists())
        self.assertTrue(preview.exists())
        with (
            patch.object(Path, "rename", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            apply_pending_cleanup()
        self.assertTrue(cleanup_pending())
        new = self.write(self.live / "new.wav")
        apply_pending_cleanup()
        self.assertFalse(cleanup_pending())
        self.assertTrue(new.exists())
        self.assertTrue(preview.exists())
        self.assertFalse(old.exists())
        self.assertEqual(
            {row.key for row in inspect_storage(self.root).items},
            {"retired", "live", "previews"},
        )

    def test_interrupted_cleanup_refuses_redirected_restore_paths(self):
        self.write(self.previews / "preview.wav")
        schedule_cleanup(inspect_storage(self.root), {"previews"})
        with (
            patch.object(
                PreparationCatalog, "mark_audio_cleared", side_effect=SystemExit
            ),
            self.assertRaises(SystemExit),
        ):
            apply_pending_cleanup()
        other = self.base / "other"
        other.mkdir()
        (self.root / "pregeneration").rename(self.base / "moved")
        symlink_or_skip(self.root / "pregeneration", other, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "source directory changed"):
            apply_pending_cleanup()
        self.assertTrue(cleanup_pending())
        self.assertFalse(list(other.iterdir()))

    def test_combined_pack_discloses_earlier_story_and_preserves_its_separate_copy(
        self,
    ):
        story = write_story_index(self.root / "game-content")
        content = inspect_story_index(story)
        jobs = PregenerationJobStore(self.jobs)

        old, original = self.prepare_story(jobs, story, content, "main-1", "1", False)
        new, combined = self.prepare_story(jobs, story, content, "rhiannon", "2", True)
        saved = self.write(original / "line.wav")
        os.link(saved, combined / "copy.wav")
        report = inspect_storage(self.root)
        item = next(row for row in report.items if row.key == new.job_id)
        self.assertEqual(item.title, "Rhiannon + 1 more")
        self.assertIn("Main Story 1 · The Storm", item.contents)
        self.assertIn("Rhiannon · The Wandering Child", item.contents)
        self.assertEqual(
            report.reclaimable({new.job_id}), item.size - saved.stat().st_size
        )
        external_catalog = self.base / "other.sqlite3"
        os.link(jobs.catalog.path, external_catalog)
        schedule_cleanup(report, {new.job_id})
        with self.assertRaisesRegex(PreparationCatalogError, "hard links"):
            apply_pending_cleanup()
        self.assertTrue(jobs.published_packs(new))
        self.assertTrue(saved.exists())
        external_catalog.unlink()
        schedule_cleanup(inspect_storage(self.root), {new.job_id})
        apply_pending_cleanup()
        self.assertTrue(saved.exists())
        self.assertTrue(jobs.published_packs(old))
        self.assertFalse(combined.exists())
        self.assertEqual(jobs.story_statuses(content), {"main-1": "ready"})
        self.assertEqual(
            jobs.create_or_resume(content, ("rhiannon",)).status, "planned"
        )

    def test_changed_selection_invalidates_entire_request(self):
        old = self.write(self.live / "speech.wav")
        preview = self.write(self.previews / "preview.wav")
        schedule_cleanup(inspect_storage(self.root), {"live", "previews"})
        new = self.write(self.live / "new.wav")
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_pending_cleanup()
        self.assertFalse(cleanup_pending())
        self.assertTrue(all(path.exists() for path in (new, old, preview)))

    def test_redirected_folder_and_nested_links_are_never_removed(self):
        preview = self.write(self.previews / "a.wav")
        live = self.write(self.live / "b.wav")
        schedule_cleanup(inspect_storage(self.root), {"live", "previews"})
        moved = self.base / "moved"
        self.live.rename(moved)
        symlink_or_skip(self.live, moved, target_is_directory=True)
        symlink_or_skip(self.previews / "external", moved, target_is_directory=True)
        self.assertFalse(inspect_storage(self.root).items)
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_pending_cleanup()
        self.assertTrue(live.exists())
        self.assertTrue(preview.exists())

    def test_lease_and_untrusted_request_paths_cannot_trigger_cleanup(self):
        audio = self.write(self.live / "speech.wav")
        self.write(self.live / ".generation-lease.json")
        self.assertFalse(inspect_storage(self.root).items)
        target = self.write(self.base / "outside/file")
        self.write(
            data_folder_control_directory() / "audio-cleanup.json",
            json.dumps({"../outside": "fake"}).encode(),
        )
        with self.assertRaisesRegex(ValueError, "changed"):
            apply_pending_cleanup()
        self.assertTrue(target.exists())
        self.assertTrue(audio.exists())

    def test_interrupted_removal_is_visible_and_retry_does_not_remove_fresh_audio(self):
        self.write(self.live / "old.wav")
        schedule_cleanup(inspect_storage(self.root), {"live"})
        with (
            patch("vntts.storage.shutil.rmtree", side_effect=PermissionError("busy")),
            self.assertRaises(PermissionError),
        ):
            apply_pending_cleanup()
        self.assertFalse(cleanup_pending())
        new = self.write(self.live / "new.wav")
        report = inspect_storage(self.root)
        self.assertEqual({row.key for row in report.items}, {"live", "retired"})
        schedule_cleanup(report, {"retired"})
        apply_pending_cleanup()
        self.assertTrue(new.exists())
        self.assertEqual(
            [row.key for row in inspect_storage(self.root).items], ["live"]
        )

    def test_failed_staging_restores_the_first_folder(self):
        a = self.write(self.live / "speech.wav", b"longer recording")
        b = self.write(self.previews / "preview.wav")
        schedule_cleanup(inspect_storage(self.root), {"live", "previews"})
        rename = Path.rename

        def fail_second(path, destination):
            if path == self.previews:
                raise PermissionError("locked")
            return rename(path, destination)

        with (
            patch.object(Path, "rename", fail_second),
            self.assertRaises(PermissionError),
        ):
            apply_pending_cleanup()
        self.assertTrue(a.exists())
        self.assertTrue(b.exists())
        self.assertFalse(cleanup_pending())
