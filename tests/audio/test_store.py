import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import unittest
import wave
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts_artifacts.audio import write_pcm16_wav

from tests.bulk_generation_fixtures import (
    SyntheticRenderer,
    audio_samples,
    queue_item,
    write_queue,
)
from tests.symlink_support import symlink_or_skip
from vntts.audio.store import (
    AudioCatalogError,
    SharedAudioStore,
    SharedAudioStoreError,
    link_shared_audio,
    stage_shared_audio,
)
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.authoring.publication import staged_directory
from vntts.path_safety import open_regular_binary
from vntts.speech.synthesis import SynthesisCompletion


class SharedAudioStoreTest(unittest.TestCase):
    def audio(self, path):
        write_pcm16_wav(path, audio_samples(), 16000)
        return path

    def test_bindings_and_versions_share_one_recording_after_reopen(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "old.wav")
            original = source.read_bytes()
            store = SharedAudioStore(root / "store")
            saved = store.put("first", source)
            self.assertEqual(store.put("second", source), saved)
            first, second = root / "version-1.wav", root / "version-2.wav"
            link_shared_audio(saved, first)
            link_shared_audio(SharedAudioStore(store.directory).get("second"), second)
            self.assertTrue(first.samefile(second))
            self.assertTrue(first.samefile(saved))
            self.assertEqual(len(list((store.directory / "objects").glob("*.wav"))), 1)
            first.unlink()
            source.unlink()
            self.assertEqual(second.read_bytes(), original)

    def test_put_rejects_changed_expected_bytes_before_binding_or_linking(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "paid.wav")
            original = source.read_bytes()
            expected = hashlib.sha256(original).hexdigest()
            store = SharedAudioStore(root / "store")
            paid = store.put("paid", source, expected_sha256=expected)
            source.unlink()
            write_pcm16_wav(source, audio_samples() * 0.5, 16000)
            changed = source.read_bytes()
            for key in ("paid", "new-preview"):
                with self.subTest(key=key), patch("vntts.audio.store.os.link") as link:
                    with self.assertRaisesRegex(
                        SharedAudioStoreError, "checksum changed"
                    ):
                        store.put(key, source, expected_sha256=expected)
                    link.assert_not_called()
            self.assertEqual(paid.read_bytes(), original)
            self.assertEqual(store.get("paid").read_bytes(), original)
            self.assertIsNone(store.get("new-preview"))
            self.assertEqual(source.read_bytes(), changed)
            self.assertEqual(len(tuple((store.directory / "objects").glob("*.wav"))), 1)

    def test_verified_legacy_copy_is_relinked_without_changing_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "original.wav")
            duplicate = root / "copy.wav"
            duplicate.write_bytes(source.read_bytes())
            store = SharedAudioStore(root / "store")
            saved = store.put("key", source)
            link_shared_audio(saved, duplicate)
            self.assertTrue(saved.samefile(source))
            self.assertTrue(saved.samefile(duplicate))

    def test_fresh_verified_audio_repairs_corrupt_object_without_rewriting_old_links(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            expected = source.read_bytes()
            store = SharedAudioStore(root / "store")
            saved = store.put("key", source)
            old_output = root / "old-output.wav"
            link_shared_audio(saved, old_output)
            old_output.write_bytes(b"corrupt saved audio")
            replacement = root / "replacement.wav"
            replacement.write_bytes(expected)

            repaired = store.put(
                "key",
                replacement,
                expected_sha256=hashlib.sha256(expected).hexdigest(),
            )

            self.assertEqual(repaired.read_bytes(), expected)
            self.assertEqual(store.get("key").read_bytes(), expected)
            self.assertEqual(old_output.read_bytes(), b"corrupt saved audio")
            self.assertFalse(old_output.samefile(repaired))
            self.assertEqual(list((store.directory / "objects").glob("*.repair")), [])

    def test_catalog_lookup_trusts_saved_path_without_reading_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            saved = store.put("key", self.audio(root / "source.wav"))
            with patch(
                "vntts.audio.store.open_regular_binary",
                side_effect=AssertionError("saved WAV reread"),
            ):
                self.assertEqual(SharedAudioStore(store.directory).get("key"), saved)
                self.assertEqual(store.put("alias", saved), saved)
            self.assertEqual(store.get("alias"), saved)

    def test_missing_registered_recording_keeps_catalog_binding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            saved = store.put("key", self.audio(root / "source.wav"))
            saved.unlink()
            with self.assertRaises(AudioCatalogError):
                store.get("key")
            self.assertEqual(dict(store.iter_bindings()), {"key": saved.stem})

    def test_link_failure_leaves_existing_recording_unchanged(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            target = root / "target.wav"
            target.write_bytes(source.read_bytes())
            before = target.read_bytes()
            with patch(
                "vntts.audio.store.os.link", side_effect=OSError("cross-device")
            ):
                with self.assertRaises(SharedAudioStoreError):
                    link_shared_audio(source, target)
            self.assertEqual(target.read_bytes(), before)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(list(root.glob("*.link")), [])

    def test_publication_reads_new_wav_once_without_reading_links(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            store = SharedAudioStore(root / "store")
            destination = root / "published.wav"
            with patch(
                "vntts.audio.store.open_regular_binary", wraps=open_regular_binary
            ) as opened:
                saved = store.put("key", source)
                link_shared_audio(saved, destination, saved.stem)
            self.assertEqual(opened.call_count, 1)
            self.assertTrue(destination.samefile(saved))

    def test_link_trusts_saved_source_without_a_checksum_or_wav_read(self):
        for known_checksum in (False, True):
            with (
                self.subTest(known_checksum=known_checksum),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                source = self.audio(root / "source.wav")
                destination = root / "published.wav"
                with (
                    patch(
                        "vntts.audio.store.open_regular_binary",
                        side_effect=AssertionError("saved WAV reread"),
                    ),
                    patch("vntts.audio.store.os.link", wraps=os.link) as links,
                ):
                    link_shared_audio(
                        source, destination, "0" * 64 if known_checksum else None
                    )
                    link_shared_audio(
                        source, destination, "0" * 64 if known_checksum else None
                    )
                links.assert_called_once_with(source.resolve(), destination.resolve())
                self.assertTrue(destination.samefile(source))

    def test_link_preserves_different_existing_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            destination = root / "published.wav"
            destination.write_bytes(b"other saved recording")
            with self.assertRaisesRegex(SharedAudioStoreError, "different content"):
                link_shared_audio(source, destination)
            self.assertEqual(destination.read_bytes(), b"other saved recording")
            self.assertEqual(list(root.glob(".*.link")), [])

    def test_private_stage_links_saved_audio_and_syncs_once_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            staging = root / "staging"
            staging.mkdir()
            first = self.audio(root / "first.wav")
            second = root / "second.wav"
            write_pcm16_wav(second, [0.125, -0.25], 16000)
            sources = (first, second, first)
            digests = [
                hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
            ]
            with (
                patch("vntts.audio.store._sync_directory") as sync,
                patch("vntts.audio.store.open_regular_binary") as opened,
                patch("vntts.audio.store.os.link", wraps=os.link) as linked,
                patch.object(Path, "resolve", side_effect=AssertionError("resolve")),
            ):
                with stage_shared_audio(staging) as link:
                    for source, digest in zip(sources, digests, strict=True):
                        relative = link(source, digest)
                        self.assertEqual(relative, f"audio/{digest}.wav")
                        self.assertTrue(source.samefile(staging / relative))
                    sync.assert_not_called()
                sync.assert_called_once_with(staging / "audio")
                self.assertEqual(linked.call_count, len(set(digests)))
                opened.assert_not_called()

    def test_private_stage_checks_independent_copies_sharing_a_digest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "first.wav")
            duplicate = root / "copy.wav"
            duplicate.write_bytes(source.read_bytes())
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with stage_shared_audio(root) as link:
                relative = link(source, digest)
                self.assertEqual(link(duplicate, digest), relative)
                duplicate.write_bytes(b"other saved recording")
                with self.assertRaisesRegex(SharedAudioStoreError, "different content"):
                    link(duplicate, digest)
                self.assertTrue(source.samefile(root / relative))
                self.assertEqual(duplicate.read_bytes(), b"other saved recording")

    def test_private_stage_rejects_unsafe_digest_and_symlink_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "first.wav")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with stage_shared_audio(root) as link:
                with self.assertRaisesRegex(SharedAudioStoreError, "digest"):
                    link(source, "../escaped")
                self.assertFalse((root / "escaped.wav").exists())
                alias = root / "alias.wav"
                symlink_or_skip(alias, source)
                with self.assertRaises(SharedAudioStoreError):
                    link(alias, digest)
                destination = root / "audio" / f"{digest}.wav"
                symlink_or_skip(destination, source)
                with self.assertRaises(SharedAudioStoreError):
                    link(source, digest)
                self.assertTrue(destination.is_symlink())

    def test_failed_private_stage_discards_links_and_preserves_saved_recordings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "first.wav")
            original = source.read_bytes()
            digest = hashlib.sha256(original).hexdigest()
            other = root / "other.wav"
            other.write_bytes(b"different")
            hard_link = os.link

            def swapped_source(_source, destination, **kwargs):
                hard_link(other, destination, **kwargs)

            for operation, failure in (
                ("os.link", OSError("cross-device")),
                ("os.link", swapped_source),
                ("_sync_directory", OSError("failed sync")),
            ):
                with (
                    self.subTest(operation=operation, failure=failure),
                    patch(f"vntts.audio.store.{operation}", side_effect=failure),
                    self.assertRaises(OSError),
                    staged_directory(root, prefix=".reuse-") as staging,
                    stage_shared_audio(staging) as link,
                ):
                    link(source, digest)
                self.assertFalse(staging.exists())
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(other.read_bytes(), b"different")

    def test_link_does_not_overwrite_destination_created_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            destination = root / "published.wav"
            link = os.link

            def create_destination(original, target):
                if target.name == destination.name:
                    destination.write_bytes(b"other saved recording")
                link(original, target)

            with patch("vntts.audio.store.os.link", side_effect=create_destination):
                with self.assertRaises(SharedAudioStoreError):
                    link_shared_audio(source, destination)
            self.assertEqual(destination.read_bytes(), b"other saved recording")
            self.assertEqual(list(root.glob(".*.link")), [])

    def test_link_refuses_symlink_source_or_destination(self):
        for source_link in (False, True):
            with (
                self.subTest(source_link=source_link),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                source = self.audio(root / "source.wav")
                destination = root / "published.wav"
                if source_link:
                    symlink_or_skip(root / "alias.wav", source)
                    source = root / "alias.wav"
                else:
                    symlink_or_skip(destination, source)
                original = (root / "source.wav").read_bytes()
                with self.assertRaises(SharedAudioStoreError):
                    link_shared_audio(source, destination)
                self.assertEqual((root / "source.wav").read_bytes(), original)

    def test_link_preserves_generic_verified_bytes_without_wav_admission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.wav"
            source.write_bytes(b"invalid WAV")
            destination = root / "published.wav"
            link_shared_audio(
                source, destination, hashlib.sha256(source.read_bytes()).hexdigest()
            )
            self.assertTrue(destination.samefile(source))

    def test_sync_failure_does_not_publish_binding(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            original = source.read_bytes()
            store = SharedAudioStore(root / "store")
            with patch(
                "vntts.audio.store.os.fsync", side_effect=OSError("failed sync")
            ):
                with self.assertRaises(OSError):
                    store.put("key", source)
            self.assertIsNone(store.get("key"))
            self.assertEqual(source.read_bytes(), original)

    def test_windows_flush_uses_write_capable_handle_without_changing_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            before = source.read_bytes()
            store = SharedAudioStore(root / "store")
            windows = Mock(wraps=os)
            windows.name = "nt"
            with (
                patch("vntts.audio.store.os", windows),
                patch("vntts.audio.store.open", wraps=open, create=True) as opened,
            ):
                saved = store.put("key", source)
            self.assertTrue(opened.called)
            self.assertTrue(
                all(call.args[1] == "r+b" for call in opened.call_args_list)
            )
            self.assertGreaterEqual(windows.fsync.call_count, 1)
            self.assertEqual(saved.read_bytes(), before)
            self.assertTrue(saved.samefile(source))
            self.assertEqual(store.get("key"), saved)

    def test_store_refuses_symlink_objects_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            store.directory.mkdir()
            outside = root / "outside"
            outside.mkdir()
            symlink_or_skip(
                store.directory / "objects", outside, target_is_directory=True
            )
            with self.assertRaises(SharedAudioStoreError):
                store.put("key", self.audio(root / "source.wav"))
            self.assertEqual(list(outside.iterdir()), [])

    def test_declared_wav_size_is_rejected_before_reading_samples(self):
        import struct

        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            payload = bytearray(source.read_bytes())
            offset = payload.index(b"data") + 4
            struct.pack_into("<I", payload, offset, 0x7FFFFFFE)
            source.write_bytes(payload)
            with patch(
                "wave.Wave_read.readframes",
                side_effect=AssertionError("unbounded read"),
            ):
                with self.assertRaises(SharedAudioStoreError):
                    SharedAudioStore(root / "store").put("key", source)

    def test_store_checks_only_the_last_frame_of_nonempty_mono_and_stereo(self):
        readframes = wave.Wave_read.readframes
        reads = []

        def capture(audio, count):
            reads.append((audio.tell(), count))
            return readframes(audio, count)

        for channels in (1, 2):
            with self.subTest(channels=channels), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                source = root / "source.wav"
                with wave.open(str(source), "wb") as stream:
                    stream.setnchannels(channels)
                    stream.setsampwidth(2)
                    stream.setframerate(24000)
                    stream.writeframes(bytes(48000 * channels * 2))
                payload = source.read_bytes()
                reads.clear()
                with patch.object(wave.Wave_read, "readframes", capture):
                    saved = store.put("good", source)
                self.assertEqual(reads, [(47999, 1)])
                self.assertEqual(saved.read_bytes(), payload)
                bad = root / "truncated.wav"
                bad.write_bytes(payload[:-1])
                with self.assertRaises(SharedAudioStoreError):
                    store.put("bad", bad)
                self.assertIsNone(store.get("bad"))

    def legacy_binding(self, store, key, source):
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        objects = store.directory / "objects"
        objects.mkdir(parents=True, exist_ok=True)
        saved = objects / f"{digest}.wav"
        if not saved.exists():
            os.link(source, saved)
        bindings = store.directory / "bindings"
        bindings.mkdir(exist_ok=True)
        binding = bindings / f"{key}.json"
        binding.write_text(json.dumps({"schema_version": 1, "audio_sha256": digest}))
        return binding, saved

    def test_missing_lookup_does_not_create_storage(self):
        with TemporaryDirectory() as directory:
            store = SharedAudioStore(Path(directory) / "missing")
            self.assertIsNone(store.get("missing"))
            self.assertEqual(list(store.iter_bindings()), [])
            self.assertFalse(store.has_saved_entries())
            self.assertFalse(store.directory.exists())

    def test_uncataloged_store_is_refused_without_changing_originals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            source = self.audio(root / "source.wav")
            binding, saved = self.legacy_binding(store, "paid", source)
            original = binding.read_bytes()
            with self.assertRaises(AudioCatalogError):
                store.get("paid")
            self.assertEqual(binding.read_bytes(), original)
            self.assertTrue(saved.samefile(source))
            self.assertFalse(store.catalog_path.exists())

    def test_sqlite_lookup_never_opens_binding_json(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            saved = store.put("paid", self.audio(root / "source.wav"))
            bindings = store.directory / "bindings"
            bindings.mkdir()
            (bindings / "paid.json").write_text("corrupt")
            with patch("json.loads", side_effect=AssertionError("legacy JSON read")):
                reopened = SharedAudioStore(store.directory)
                self.assertEqual(reopened.get("paid"), saved)
                self.assertEqual(list(reopened.iter_bindings()), [("paid", saved.stem)])

    def test_refresh_updates_mapping_and_preserves_old_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            first = store.put("key", self.audio(root / "first.wav"))
            original = first.read_bytes()
            source = root / "second.wav"
            write_pcm16_wav(source, [0.125, -0.25], 16000)
            second = store.put("key", source)
            self.assertNotEqual(first, second)
            self.assertEqual(store.get("key"), second)
            self.assertEqual(first.read_bytes(), original)
            self.assertTrue(first.samefile(root / "first.wav"))

    def test_failed_commit_rolls_back_mapping_without_losing_either_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            first = store.put("key", self.audio(root / "first.wav"))
            source = root / "second.wav"
            write_pcm16_wav(source, [0.125, -0.25], 16000)
            originals = {path: path.read_bytes() for path in (first, source)}
            connect = sqlite3.connect

            class FailedCommit(sqlite3.Connection):
                def commit(self):
                    raise sqlite3.OperationalError("failed commit")

            def failing_connection(*args, **kwargs):
                return connect(*args, **kwargs, factory=FailedCommit)

            with patch(
                "vntts.audio.store.sqlite3.connect", side_effect=failing_connection
            ):
                with self.assertRaises(SharedAudioStoreError):
                    store.put("key", source)
            self.assertEqual(store.get("key"), first)
            self.assertEqual({path: path.read_bytes() for path in originals}, originals)
            recordings = tuple((store.directory / "objects").glob("*.wav"))
            self.assertEqual(len(recordings), 2)
            self.assertEqual(
                {path.read_bytes() for path in recordings}, set(originals.values())
            )

    def test_concurrent_process_publication_keeps_every_binding_and_one_inode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.audio(root / "source.wav")
            store = SharedAudioStore(root / "store")
            program = "from vntts.audio.store import SharedAudioStore; import sys; SharedAudioStore(sys.argv[1]).put(sys.argv[2], sys.argv[3])"
            children = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        program,
                        str(store.directory),
                        f"key-{index}",
                        str(source),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                for index in range(6)
            ]
            try:
                for child in children:
                    _stdout, stderr = child.communicate(timeout=30)
                    self.assertEqual(child.returncode, 0, stderr.decode())
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.communicate()
            self.assertEqual(len(list(store.iter_bindings())), 6)
            for index in range(6):
                self.assertTrue(store.get(f"key-{index}").samefile(source))
            self.assertEqual(len(list((store.directory / "objects").glob("*.wav"))), 1)
            self.assertEqual(list(store.directory.glob(".audio-catalog.*")), [])

    def test_concurrent_initializer_winner_is_validated_and_reused(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            store = SharedAudioStore(root / "store")
            winner = SharedAudioStore(store.directory)
            source = self.audio(root / "source.wav")
            empty = store._require_empty_store

            def publish_winner():
                winner.put("first", source)
                empty()

            with patch.object(
                store, "_require_empty_store", side_effect=publish_winner
            ):
                saved = store.put("second", source)
            self.assertTrue(saved.samefile(winner.get("first")))
            self.assertEqual(
                dict(store.iter_bindings()), {"first": saved.stem, "second": saved.stem}
            )

    def test_corrupt_or_future_catalog_is_never_replaced(self):
        for damage in ("corrupt", "future", "empty"):
            with self.subTest(damage=damage), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                source = self.audio(root / "source.wav")
                store.directory.mkdir()
                if damage == "corrupt":
                    store.catalog_path.write_bytes(b"saved damaged catalog")
                elif damage == "empty":
                    store.catalog_path.touch()
                else:
                    with closing(sqlite3.connect(store.catalog_path)) as connection:
                        connection.execute("PRAGMA user_version = 999")
                before = store.catalog_path.read_bytes()
                for operation in (
                    lambda: store.get("key"),
                    lambda: store.put("key", source),
                    store.has_saved_entries,
                ):
                    with self.assertRaises(SharedAudioStoreError):
                        operation()
                    self.assertEqual(store.catalog_path.read_bytes(), before)

    def test_catalog_and_journal_symlinks_are_rejected_without_touching_target(self):
        for suffix in ("", "-journal", "-wal", "-shm"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory)
                store = SharedAudioStore(root / "store")
                store.directory.mkdir()
                outside = root / "outside"
                outside.write_bytes(b"preserved")
                symlink_or_skip(Path(str(store.catalog_path) + suffix), outside)
                with self.assertRaises(SharedAudioStoreError):
                    store.get("key")
                self.assertEqual(outside.read_bytes(), b"preserved")


class _KeyedRenderer(SyntheticRenderer):
    def synthesis_key(self, request):
        return hashlib.sha256(
            json.dumps(
                [request.voice, request.text, request.seed, request.generation_profile]
            ).encode()
        ).hexdigest()


class FinalWavReuseTest(unittest.TestCase):
    def generate(self, queue, output, renderer, **kwargs):
        return run_bulk_generation(
            queue,
            output,
            renderer,
            provider="synthetic",
            model="synthetic-v1",
            retries=0,
            synthesis_cache_policy="use",
            **kwargs,
        )

    def test_reopened_renderer_reuses_exact_final_wav_without_render_or_requantization(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            first_renderer, reopened_renderer = _KeyedRenderer(), _KeyedRenderer()
            self.generate(queue, root / "first", first_renderer)
            self.generate(queue, root / "second", reopened_renderer)
            first = next((root / "first/audio").rglob("*.wav"))
            second = next((root / "second/audio").rglob("*.wav"))
            self.assertEqual(len(first_renderer.requests), 1)
            self.assertEqual(reopened_renderer.requests, [])
            self.assertTrue(first.samefile(second))
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(list(root.rglob("*.npy")), [])

    def test_cancelled_shared_reuse_does_not_publish_and_can_resume(self):
        for phase in ("generating", "validating", "publishing"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(root / "queue.jsonl", [queue_item()])
                self.generate(queue, root / "first", _KeyedRenderer())
                original = next((root / "first/audio").rglob("*.wav"))
                original_bytes = original.read_bytes()
                cancellation = threading.Event()

                def cancel(state):
                    active = state.get("active")
                    if isinstance(active, dict) and active.get("phase") == phase:
                        cancellation.set()

                renderer = _KeyedRenderer()
                result = self.generate(
                    queue,
                    root / "second",
                    renderer,
                    cancellation=cancellation,
                    progress_callback=cancel,
                )
                self.assertTrue(cancellation.is_set())
                self.assertTrue(result.cancelled)
                self.assertEqual(result.generated, 0)
                self.assertEqual(renderer.requests, [])
                self.assertEqual(list((root / "second").rglob("*.wav")), [])
                self.assertEqual(original.read_bytes(), original_bytes)
                resumed = _KeyedRenderer()
                result = self.generate(queue, root / "second", resumed)
                self.assertFalse(result.cancelled)
                self.assertEqual(result.generated, 1)
                self.assertEqual(resumed.requests, [])
                published = next((root / "second/audio").rglob("*.wav"))
                self.assertTrue(original.samefile(published))

    def test_changed_seed_does_not_reuse_different_synthesis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            self.generate(queue, root / "first", _KeyedRenderer(), seed=0)
            changed = _KeyedRenderer()
            self.generate(queue, root / "second", changed, seed=1)
            self.assertEqual(len(changed.requests), 1)

    def test_incomplete_render_does_not_become_a_reusable_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            self.generate(
                queue, root / "failed", _KeyedRenderer([SynthesisCompletion.LIMITED])
            )
            self.assertEqual(list((root / "audio-store").rglob("*.wav")), [])
            self.assertEqual(
                tuple(SharedAudioStore(root / "audio-store").iter_bindings()), ()
            )
            retried = _KeyedRenderer()
            result = self.generate(queue, root / "retry", retried)
            self.assertEqual(len(retried.requests), 1)
            self.assertEqual(result.generated, 1)
