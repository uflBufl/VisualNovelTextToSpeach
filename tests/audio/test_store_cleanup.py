import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.audio import write_pcm16_wav

from tests.bulk_generation_fixtures import audio_samples
from tests.symlink_support import symlink_or_skip
from vntts.audio.store import AudioCatalogError, SharedAudioStore, SharedAudioStoreError


class AudioStoreCleanupTest(unittest.TestCase):
    def save(self, store, root, key, scale=1):
        source = root / f"{key}.wav"
        write_pcm16_wav(source, audio_samples() * scale, 16000)
        saved = store.put(key, source)
        source.unlink()
        return saved

    def test_removes_all_selected_bindings_and_allows_synthesis_again(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            selected = self.save(store, root, "first")
            store.put("second", selected)
            store.put(f"wav-{selected.stem}", selected)
            kept = self.save(store, root, "kept", 0.5)
            size = selected.stat().st_size
            with closing(sqlite3.connect(store.catalog_path)) as connection:
                connection.executemany(
                    "INSERT INTO unavailable_keys VALUES (?, ?)",
                    [("first", "old error"), ("unrelated", "keep this error")],
                )
                connection.commit()

            self.assertEqual(store.discard_unlinked(frozenset({selected.stem})), size)

            reopened = SharedAudioStore(store.directory)
            self.assertFalse(selected.exists())
            self.assertEqual(dict(reopened.iter_bindings()), {"kept": kept.stem})
            for key in ("first", "second", f"wav-{selected.stem}"):
                self.assertIsNone(reopened.get(key))
            with self.assertRaisesRegex(AudioCatalogError, "keep this error"):
                reopened.get("unrelated")
            self.assertEqual(self.save(reopened, root, "first"), selected)
            self.assertEqual(reopened.get("first"), selected)
            self.assertEqual(reopened.get("kept"), kept)

    def test_preserves_other_links_and_unselected_objects(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            linked = self.save(store, root, "linked")
            unselected = self.save(store, root, "unselected", 0.5)
            output = root / "another-job.wav"
            os.link(linked, output)
            before = dict(store.iter_bindings())

            self.assertEqual(store.discard_unlinked(frozenset({linked.stem})), 0)
            self.assertEqual(dict(store.iter_bindings()), before)
            self.assertTrue(linked.samefile(output))
            self.assertTrue(unselected.exists())

            output.unlink()
            size = linked.stat().st_size
            self.assertEqual(store.discard_unlinked(frozenset({linked.stem})), size)
            self.assertEqual(
                dict(store.iter_bindings()), {"unselected": unselected.stem}
            )

    def test_missing_and_empty_selections_do_not_create_store(self):
        with TemporaryDirectory() as directory:
            store = SharedAudioStore(Path(directory) / "absent")
            self.assertEqual(store.discard_unlinked(frozenset()), 0)
            self.assertEqual(store.discard_unlinked(frozenset({"a" * 64})), 0)
            self.assertFalse(store.directory.exists())

    def test_rejects_unsafe_selection_before_removing_bindings(self):
        for unsafe in ("digest", "directory", "symlink", "objects-symlink"):
            with self.subTest(unsafe=unsafe), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                saved = self.save(store, root, "saved")
                invalid = store.directory / "objects" / f"{'f' * 64}.wav"
                selected = {saved.stem, invalid.stem}
                if unsafe == "digest":
                    selected.add("../outside")
                elif unsafe == "directory":
                    invalid.mkdir()
                elif unsafe == "symlink":
                    symlink_or_skip(invalid, saved)
                else:
                    objects = store.directory / "objects"
                    objects.rename(root / "outside")
                    symlink_or_skip(objects, root / "outside", target_is_directory=True)
                with self.assertRaises(SharedAudioStoreError):
                    store.discard_unlinked(frozenset(selected))
                self.assertEqual(dict(store.iter_bindings()), {"saved": saved.stem})
                self.assertTrue(saved.exists())

    def test_catalog_commit_failure_preserves_objects_and_bindings(self):
        class FailingCommit(sqlite3.Connection):
            def commit(self):
                raise sqlite3.OperationalError("commit failed")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            saved = self.save(store, root, "saved")
            store.put("alias", saved)
            connect = sqlite3.connect

            def failing_connect(*args, **kwargs):
                return connect(*args, **kwargs, factory=FailingCommit)

            with patch(
                "vntts.audio.store.sqlite3.connect", side_effect=failing_connect
            ):
                with self.assertRaisesRegex(AudioCatalogError, "commit failed"):
                    store.discard_unlinked(frozenset({saved.stem}))
            self.assertTrue(saved.exists())
            self.assertEqual(store.get("saved"), saved)
            self.assertEqual(store.get("alias"), saved)

    def test_refuses_linked_catalog_and_sidecars(self):
        for suffix in ("", "-journal", "-wal", "-shm"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                saved = self.save(store, root, "saved")
                candidate = Path(str(store.catalog_path) + suffix)
                if suffix:
                    candidate.write_bytes(b"outside file")
                os.link(candidate, root / "outside")
                with self.assertRaisesRegex(AudioCatalogError, "other hard links"):
                    store.discard_unlinked(frozenset({saved.stem}))
                if suffix:
                    candidate.unlink()
                self.assertTrue(saved.exists())
                self.assertEqual(store.get("saved"), saved)

    def test_refuses_junction_store_paths(self):
        for location in ("store", "objects", "object", "catalog"):
            with self.subTest(location=location), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                saved = self.save(store, root, "saved")
                junction = {
                    "store": store.directory,
                    "objects": saved.parent,
                    "object": saved,
                    "catalog": store.catalog_path,
                }[location]
                with patch.object(Path, "is_junction", lambda path: path == junction):
                    with self.assertRaises(SharedAudioStoreError):
                        store.discard_unlinked(frozenset({saved.stem}))
                self.assertTrue(saved.exists())
                self.assertEqual(store.get("saved"), saved)

    def test_unlink_failure_or_interruption_leaves_no_dangling_bindings(self):
        for error in (OSError("unlink failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error)), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                saved = self.save(store, root, "saved")
                store.put("alias", saved)
                with patch.object(Path, "unlink", side_effect=error):
                    with self.assertRaises(type(error)):
                        store.discard_unlinked(frozenset({saved.stem}))
                self.assertTrue(saved.exists())
                reopened = SharedAudioStore(store.directory)
                self.assertIsNone(reopened.get("saved"))
                self.assertIsNone(reopened.get("alias"))
                self.assertEqual(self.save(reopened, root, "saved"), saved)

    def test_directory_sync_failure_leaves_no_dangling_bindings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            saved = self.save(store, root, "saved")
            with patch(
                "vntts.audio.store._sync_directory", side_effect=OSError("sync failed")
            ):
                with self.assertRaisesRegex(OSError, "sync failed"):
                    store.discard_unlinked(frozenset({saved.stem}))
            self.assertFalse(saved.exists())
            self.assertIsNone(SharedAudioStore(store.directory).get("saved"))

    def test_partial_unlink_failure_syncs_removed_objects_without_dangling_keys(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            first = self.save(store, root, "first")
            second = self.save(store, root, "second", 0.5)
            paths = sorted((first, second))
            unlink = Path.unlink

            def failing_unlink(path, *args, **kwargs):
                if path == paths[1]:
                    raise OSError("second unlink failed")
                return unlink(path, *args, **kwargs)

            with (
                patch.object(Path, "unlink", failing_unlink),
                patch("vntts.audio.store._sync_directory") as sync,
            ):
                with self.assertRaisesRegex(OSError, "second unlink failed"):
                    store.discard_unlinked(frozenset({first.stem, second.stem}))
                sync.assert_called_once_with(first.parent)
            self.assertFalse(paths[0].exists())
            self.assertTrue(paths[1].exists())
            self.assertIsNone(store.get("first"))
            self.assertIsNone(store.get("second"))


if __name__ == "__main__":
    unittest.main()
