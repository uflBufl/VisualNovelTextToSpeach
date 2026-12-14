import hashlib
import io
import json
import os
import shutil
import stat
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import patch

import vntts.voice_library as voice_library
from tests.authoring_fixtures import tree_hashes
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts.voice_library import (
    VoiceDiscovery,
    VoiceLibrary,
    VoiceLibraryError,
    VoiceSelection,
)


def write_wav(path: Path, frames: bytes) -> None:
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(24_000)
        output.writeframes(frames)


def library_hashes(root: Path) -> dict[str, str]:
    return {
        name: digest
        for name, digest in tree_hashes(root).items()
        if name != ".voice-library.lock"
    }


class _CopySnapshotProbe:
    def __init__(self, source: VoiceLibrary, new_reference: Path) -> None:
        self.source = source
        self.new_reference = new_reference
        self.copytree_started = Event()
        self.writer_finished = Event()
        self.writer_reached = Event()
        self.writer_completed = Event()
        self.writer_errors: list[BaseException] = []
        self.worker: Thread | None = None

    def __enter__(self):
        if self._lock.acquire(blocking=False):
            if self.copytree_started.is_set():
                self.writer_completed.set()
                self.writer_reached.set()
        else:
            self.writer_reached.set()
            self._lock.acquire()
        return self

    def __exit__(self, *args) -> None:
        self._lock.release()

    def start(self) -> None:
        self._lock = voice_library.RLock()

        def writer() -> None:
            try:
                self.copytree_started.wait(5)
                self.source.discover("Role", self.new_reference)
            except BaseException as error:  # pragma: no cover - surfaced below
                self.writer_errors.append(error)
            finally:
                self.writer_finished.set()

        self.worker = Thread(target=writer)
        self.worker.start()

    def finish(self) -> None:
        self.copytree_started.set()
        if not self.writer_finished.wait(5):
            raise AssertionError("writer did not finish")
        assert self.worker is not None
        self.worker.join(5)

    def copytree(self, source_path, destination_path, *args, **kwargs):
        del args, kwargs
        source_path = Path(source_path)
        destination_path = Path(destination_path)
        snapshot = {
            path.relative_to(source_path): path.read_bytes()
            for path in source_path.rglob("*")
            if path.is_file()
            and path.name not in {"voice-library.json", ".voice-library.lock"}
        }
        self.copytree_started.set()
        if not self.writer_reached.wait(5):
            raise AssertionError("writer did not reach the source lock")
        destination_path.mkdir(parents=True)
        for relative, payload in snapshot.items():
            target = destination_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        if self.writer_completed.is_set() and not self.writer_finished.wait(5):
            raise AssertionError("writer did not finish publishing")
        (destination_path / "voice-library.json").write_bytes(
            (source_path / "voice-library.json").read_bytes()
        )
        return destination_path


class VoiceLibraryTest(unittest.TestCase):
    def test_managed_discovery_links_admitted_wav_without_reading_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            checksum = hashlib.sha256(reference.read_bytes()).hexdigest()
            library = VoiceLibrary(root / "library")
            discovery = VoiceDiscovery(
                "Role", reference, expected_sha256=checksum, managed_reference=True
            )
            with (
                patch.object(
                    voice_library, "_read_reference", side_effect=AssertionError("read")
                ),
                patch.object(
                    library, "_validate_blob", side_effect=AssertionError("rehash")
                ),
                patch.object(
                    voice_library.hashlib,
                    "sha256",
                    side_effect=AssertionError("rehash"),
                ),
            ):
                first = library.discover_many((discovery,))[0]
                self.assertEqual(library.discover_many((discovery,)), (first,))
            self.assertEqual(first.sha256, checksum)
            self.assertTrue(first.path.samefile(reference))
            reference.unlink()
            self.assertTrue(first.path.is_file())

    def test_managed_discovery_falls_back_to_checked_copy_without_hardlinks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            checksum = hashlib.sha256(reference.read_bytes()).hexdigest()
            library = VoiceLibrary(root / "library")
            discovery = VoiceDiscovery(
                "Role", reference, expected_sha256=checksum, managed_reference=True
            )
            with (
                patch.object(
                    voice_library.os, "link", side_effect=OSError("cross-device")
                ),
                patch.object(
                    voice_library,
                    "_read_reference",
                    wraps=voice_library._read_reference,
                ) as read,
            ):
                result = library.discover_many((discovery,))[0]
                read.assert_called_once_with(reference, expected_sha256=checksum)
                self.assertFalse(result.path.samefile(reference))
                self.assertEqual(result.path.read_bytes(), reference.read_bytes())
                write_wav(reference, b"\1\0" * 24)
                with self.assertRaisesRegex(VoiceLibraryError, "reference changed"):
                    VoiceLibrary(root / "stale-library").discover_many((discovery,))

    def test_managed_discovery_requires_a_digest_and_regular_wav_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            library = VoiceLibrary(root / "library")
            for checksum in (None, "../escape", "A" * 64):
                with (
                    self.subTest(checksum=checksum),
                    self.assertRaises(VoiceLibraryError),
                ):
                    library.discover_many(
                        (
                            VoiceDiscovery(
                                "Role",
                                reference,
                                expected_sha256=checksum,
                                managed_reference=True,
                            ),
                        )
                    )
            unsafe = root / "unsafe.wav"
            try:
                unsafe.symlink_to(reference)
            except OSError:
                self.skipTest("Symlinks are unavailable")
            with self.assertRaisesRegex(VoiceLibraryError, "regular file"):
                library.discover_many(
                    (
                        VoiceDiscovery(
                            "Role",
                            unsafe,
                            expected_sha256="0" * 64,
                            managed_reference=True,
                        ),
                    )
                )
            self.assertFalse(library.path.exists())

    def test_failed_managed_batch_discards_only_unpublished_links(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            original = reference.read_bytes()
            checksum = hashlib.sha256(original).hexdigest()
            library = VoiceLibrary(root / "library")
            library.select("Existing", route="narrator")
            before = library.path.read_bytes()
            rollback = library.binding_rollback()
            with self.assertRaises(VoiceLibraryError):
                library.discover_many(
                    (
                        VoiceDiscovery(
                            "Role",
                            reference,
                            expected_sha256=checksum,
                            managed_reference=True,
                            bind_if_missing=True,
                        ),
                        VoiceDiscovery("Invalid", root / "missing.wav"),
                    ),
                    rollback=rollback,
                )
            self.assertEqual(library.path.read_bytes(), before)
            self.assertFalse(tuple(library.blobs_path.glob("*.wav")))
            self.assertEqual(reference.read_bytes(), original)
            self.assertTrue(library.rollback_bindings(rollback))

    def test_discovery_batch_reads_once_and_only_publishes_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            references = tuple(root / f"reference-{index}.wav" for index in range(6))
            for index, path in enumerate(references):
                write_wav(path, bytes((index, 0)) * 24)
            library = VoiceLibrary(root / "library")
            requests = tuple(VoiceDiscovery("Role", path) for path in references)
            with (
                patch.object(
                    library, "_read_document", wraps=library._read_document
                ) as load,
                patch.object(library, "_write", wraps=library._write) as write,
            ):
                first = library.discover_many(requests)
                load.assert_called_once()
                write.assert_called_once()
                load.reset_mock()
                write.reset_mock()
                self.assertEqual(library.discover_many(requests), first)
                load.assert_called_once()
                write.assert_not_called()

    def test_discovery_batch_failure_rolls_back_choices_and_unpublished_blobs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            library = VoiceLibrary(root / "library")
            library.select("Existing", route="narrator")
            before = library.path.read_bytes()
            rollback = library.binding_rollback()
            requests = (
                VoiceDiscovery("Role", reference, bind_if_missing=True),
                VoiceDiscovery("Invalid", root / "missing.wav"),
            )
            with self.assertRaises(VoiceLibraryError):
                library.discover_many(requests, rollback=rollback)
            self.assertEqual(library.path.read_bytes(), before)
            self.assertFalse(tuple(library.blobs_path.glob("*.wav")))
            self.assertTrue(library.rollback_bindings(rollback))
            self.assertEqual(library.path.read_bytes(), before)

    def test_failed_batch_cleans_new_blobs_with_one_fresh_index_read(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = VoiceLibrary(root / "library")
            requests = []
            for index in range(6):
                reference = root / f"reference-{index}.wav"
                write_wav(reference, index.to_bytes(2, "little") * 24)
                requests.append(VoiceDiscovery("Role", reference))
            requests.append(VoiceDiscovery("Role", root / "missing.wav"))
            with patch.object(
                library, "_read_document", wraps=library._read_document
            ) as load:
                with self.assertRaises(VoiceLibraryError):
                    library.discover_many(requests)
                self.assertEqual(load.call_count, 2)  # admission and guarded cleanup
            self.assertFalse(library.path.exists())
            self.assertFalse(tuple(library.blobs_path.glob("*.wav")))

    def test_read_snapshot_reuses_validation_and_detects_choices_and_corruption(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            with (
                patch.dict(voice_library._INDEX_READS, clear=True),
                patch.object(
                    library, "_decode_index", wraps=library._decode_index
                ) as decode,
            ):
                first = library.read_snapshot()
                self.assertIs(library.read_snapshot(first), first)
                decode.assert_called_once()
            with self.assertRaisesRegex(VoiceLibraryError, "read-only"):
                first.clear("Role")
            library.select("Role", route="live-fallback")
            updated = library.read_snapshot(first)
            self.assertIsNot(updated, first)
            self.assertFalse(updated.has_same_routing(first))
            self.assertEqual(updated.binding("Role").route, "live-fallback")
            library.path.write_text("invalid JSON", encoding="utf-8")
            with self.assertRaises(VoiceLibraryError):
                library.read_snapshot(updated)

    def test_snapshot_provenance_cannot_be_changed_through_returned_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            library = VoiceLibrary(root / "library")
            alternative = library.discover(
                "Role", reference, evidence={"label": "original"}
            )
            alternative.discovery["evidence"]["label"] = "changed"
            library.select("Role", route="narrator", evidence={"label": "original"})
            snapshot = library.read_snapshot()
            snapshot.binding("Role").provenance["evidence"]["label"] = "changed"
            snapshot.alternatives("Role")[0].discovery["evidence"]["label"] = "changed"
            self.assertEqual(
                snapshot.binding("Role").provenance["evidence"], {"label": "original"}
            )
            self.assertEqual(
                snapshot.alternatives("Role")[0].discovery["evidence"],
                {"label": "original"},
            )

    def test_deep_library_json_reports_read_error_without_rewriting(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            payload = b"[0]"
            library.path.write_bytes(payload)
            decoder_error = RecursionError("native parser limit")
            with (
                patch(
                    "vntts.json_types.json.loads", side_effect=decoder_error
                ) as decode,
                self.assertRaisesRegex(
                    VoiceLibraryError, "Unable to read voice library"
                ) as caught,
            ):
                library.bindings()
            decode.assert_called_once_with(payload.decode("utf-8"))
            self.assertIsInstance(caught.exception.__cause__, json.JSONDecodeError)
            self.assertIs(caught.exception.__cause__.__cause__, decoder_error)
            self.assertEqual(library.path.read_bytes(), payload)

    def test_invalid_index_encoding_preserves_domain_error(self) -> None:
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.path.write_bytes(b"\xff")
            with self.assertRaisesRegex(
                VoiceLibraryError, "Unable to read voice library"
            ):
                library.bindings()

    def test_thread_lock_creates_one_shared_lock_per_path(self) -> None:
        with (
            patch.object(voice_library, "_THREAD_LOCKS", {}),
            patch.object(voice_library, "RLock", wraps=voice_library.RLock) as create,
        ):
            first = voice_library._thread_lock(Path("first"))
            self.assertIs(voice_library._thread_lock(Path("first")), first)
            self.assertIsNot(voice_library._thread_lock(Path("second")), first)
            self.assertEqual(create.call_count, 2)

    def test_truncated_wav_uses_library_error_for_input_and_blob(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "truncated.wav"
            reference.write_bytes(b"RIFF")
            library = VoiceLibrary(root / "library")

            with self.assertRaisesRegex(VoiceLibraryError, "not a WAV file"):
                library.discover("Role", reference)

            checksum = hashlib.sha256(b"RIFF").hexdigest()
            library.blobs_path.mkdir(parents=True)
            library._blob_path(checksum).write_bytes(b"RIFF")
            with self.assertRaisesRegex(VoiceLibraryError, "not a WAV file"):
                library._validate_blob(checksum)

    def test_ogg_reference_error_identifies_character_file_and_recovery(self) -> None:
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "lucy.ogg"
            reference.write_bytes(b"OggS")

            with self.assertRaises(VoiceLibraryError) as caught:
                VoiceLibrary(Path(directory) / "library").discover("Lucy", reference)

            message = str(caught.exception)
            self.assertIn("'Lucy'", message)
            self.assertIn(str(reference), message)
            self.assertIn("convert this audio to WAV", message)
            self.assertIsInstance(caught.exception.__cause__, VoiceLibraryError)

    def test_existing_m4a_reference_keeps_original_and_explains_conversion(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.m4a"
            reference.write_bytes(b"existing m4a")
            library = VoiceLibrary(root / "library")
            with self.assertRaisesRegex(VoiceLibraryError, "convert this audio to WAV"):
                library.discover("Role", reference)
            self.assertEqual(reference.read_bytes(), b"existing m4a")
            self.assertFalse(library.path.exists())

    def test_batch_selection_is_atomic_when_a_later_choice_is_invalid(self) -> None:
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "library")

            with self.assertRaisesRegex(VoiceLibraryError, "exactly one source"):
                library.select_many(
                    (
                        VoiceSelection("Alice", "narrator"),
                        VoiceSelection("Bob", "voice"),
                    )
                )

            self.assertEqual(library.bindings(), ())

    def test_selection_replaces_only_the_observed_binding_and_can_roll_back(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            previous = library.select(
                "Role", route="voice", source_id="preset:old", method="automatic"
            )
            rollback = library.binding_rollback()

            selected = library.select(
                "Role",
                route="voice",
                source_id="preset:new",
                method="automatic",
                expected_binding=previous,
                rollback=rollback,
            )

            self.assertEqual(selected.source_id, "preset:new")
            self.assertEqual(library.binding("Role"), selected)
            self.assertTrue(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Role"), previous)

    def test_selection_conflict_preserves_changed_or_removed_binding(self):
        for change in ("manual", "evidence", "timestamp", "clear"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                library = VoiceLibrary(directory)
                previous = library.select(
                    "Role",
                    route="voice",
                    source_id="preset:old",
                    method="automatic",
                    evidence={"selected": "old"},
                    timestamp="initial",
                )
                peer = VoiceLibrary(directory)
                if change == "clear":
                    peer.clear("Role")
                else:
                    peer.select(
                        "Role",
                        route="voice",
                        source_id="preset:old",
                        method="manual" if change == "manual" else "automatic",
                        evidence={
                            "selected": change if change == "evidence" else "old"
                        },
                        timestamp="changed" if change == "timestamp" else "initial",
                    )
                unchanged = library_hashes(library.root)
                rollback = library.binding_rollback()

                with self.assertRaisesRegex(VoiceLibraryError, "Voice binding changed"):
                    library.select_many(
                        (
                            VoiceSelection("Other", "narrator"),
                            VoiceSelection(
                                "Role",
                                "voice",
                                source_id="preset:new",
                                expected_binding=previous,
                            ),
                        ),
                        rollback=rollback,
                    )

                self.assertEqual(library_hashes(library.root), unchanged)
                self.assertTrue(library.rollback_bindings(rollback))
                self.assertEqual(library_hashes(library.root), unchanged)

    def test_guarded_clear_preserves_newer_binding_and_clears_observed_binding(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            previous = library.select("Role", route="narrator", method="automatic")
            newer = VoiceLibrary(directory).select("Role", route="live-fallback")
            unchanged = library_hashes(library.root)

            with self.assertRaisesRegex(VoiceLibraryError, "Voice binding changed"):
                library.clear("Role", expected_binding=previous)

            self.assertEqual(library_hashes(library.root), unchanged)
            self.assertEqual(library.binding("Role"), newer)
            rollback = library.binding_rollback()
            self.assertTrue(
                library.clear("Role", expected_binding=newer, rollback=rollback)
            )
            self.assertIsNone(library.binding("Role"))
            with self.assertRaisesRegex(VoiceLibraryError, "Voice binding changed"):
                library.clear("Role", expected_binding=newer)
            self.assertTrue(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Role"), newer)

    def test_missing_required_document_fields_are_rejected_without_rewriting(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            choice = library.discover("Role", reference, bind_if_missing=True)
            original = library.path.read_text()
            for version in (1, 2, 3):
                for collection in ("alternatives", "bindings"):
                    for field in json.loads(original)[collection]["role:"]:
                        with self.subTest(
                            version=version, collection=collection, field=field
                        ):
                            document = json.loads(original)
                            document["version"] = version
                            if version < 3:
                                document.pop("person_link_migrations")
                            if version == 1:
                                document.pop("person_aliases")
                            del document[collection]["role:"][field]
                            library.path.write_text(json.dumps(document))
                            index = library.path.read_bytes()
                            for read in (
                                library.validate,
                                library.bindings,
                                lambda: library.alternatives("Role"),
                            ):
                                with self.assertRaises(VoiceLibraryError):
                                    read()
                                self.assertEqual(library.path.read_bytes(), index)
            document = json.loads(original)
            document["alternatives"]["role:"]["extra"] = "retained"
            document["bindings"]["role:"]["extra"] = "retained"
            library.path.write_text(json.dumps(document))
            library.validate()
            self.assertIsNone(library.binding("Role").variant_key)
            self.assertIsNone(library.binding("Role").source_id)
            self.assertEqual(library.alternatives("Role")[0].sha256, choice.sha256)

    def test_persisted_person_names_use_writer_identity_validation(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Aderyn", route="narrator")
            library.link_person("Rhiannon", "Aderyn")
            original = library.path.read_text()
            for alias, canonical, variant in (
                ("", "Rhiannon", None),
                ("aderyn", "!!!", None),
                ("aderyn", "Rhiannon", ""),
                ("aderyn", "Rhiannon", "!!!"),
            ):
                with self.subTest(alias=alias, canonical=canonical, variant=variant):
                    document = json.loads(original)
                    document["person_aliases"] = {alias: canonical}
                    document["person_link_migrations"] = {
                        alias: [
                            {
                                "role": alias,
                                "variant_key": variant,
                                "linked_variant_key": voice_library._linked_variant_key(
                                    alias, variant
                                ),
                            }
                        ]
                    }
                    library.path.write_text(json.dumps(document))
                    index = library.path.read_bytes()
                    for read in (
                        library.validate,
                        lambda: library.canonical_role("Aderyn"),
                        lambda: library.unlink_person("Aderyn"),
                    ):
                        with self.assertRaises(VoiceLibraryError):
                            read()
                        self.assertEqual(library.path.read_bytes(), index)
            library.path.write_text(original)
            library.validate()
            self.assertTrue(library.unlink_person("Aderyn"))
            self.assertEqual(library.binding("Aderyn").route, "narrator")

    def test_boolean_document_version_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            root.mkdir()
            (root / "voice-library.json").write_text(
                json.dumps({"version": True, "alternatives": {}, "bindings": {}}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(VoiceLibraryError, "Unsupported"):
                VoiceLibrary(root).bindings()

    def test_reader_rejects_alias_chains_that_writer_cannot_create(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            root.mkdir()
            document = {
                "version": 3,
                "alternatives": {},
                "bindings": {},
                "person_aliases": {"a": "B", "b": "C"},
                "person_link_migrations": {
                    key: [
                        {
                            "role": key,
                            "variant_key": None,
                            "linked_variant_key": f"story-name:{key}",
                        }
                    ]
                    for key in ("a", "b")
                },
            }
            (root / "voice-library.json").write_text(json.dumps(document))

            with self.assertRaisesRegex(VoiceLibraryError, "must not form a chain"):
                VoiceLibrary(root).canonical_role("A")

    def test_malformed_alternative_checksum_uses_library_error(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            library.discover("Role", reference)
            document = json.loads(library.path.read_text(encoding="utf-8"))
            group = next(iter(document["alternatives"].values()))
            group["items"][0]["sha256"] = {}
            library.path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(VoiceLibraryError, "checksum is invalid"):
                library.alternatives("Role")

    def test_concurrent_role_updates_are_both_retained(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            first = VoiceLibrary(root)
            second = VoiceLibrary(root)
            first_loaded = Event()
            release_first = Event()
            second_loaded = Event()
            original_first_load = first._read_document
            original_second_load = second._read_document

            def blocked_first_load():
                document = original_first_load()
                first_loaded.set()
                release_first.wait(1)
                return document

            def observed_second_load():
                document = original_second_load()
                second_loaded.set()
                return document

            first._read_document = blocked_first_load
            second._read_document = observed_second_load
            with ThreadPoolExecutor(max_workers=2) as workers:
                first_write = workers.submit(first.select, "Alice", route="narrator")
                try:
                    self.assertTrue(first_loaded.wait(1))
                    second_write = workers.submit(
                        second.select, "Bob", route="narrator"
                    )
                    second_loaded.wait(0.1)
                finally:
                    release_first.set()
                self.assertEqual(first_write.result(timeout=1).role, "Alice")
                self.assertEqual(second_write.result(timeout=1).role, "Bob")
            self.assertEqual(
                {binding.role for binding in VoiceLibrary(root).bindings()},
                {"Alice", "Bob"},
            )

    def test_validate_reads_each_unique_blob_once_and_checks_unbound_alternatives(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shared, unused = root / "shared.wav", root / "unused.wav"
            write_wav(shared, b"\x00\x00")
            write_wav(unused, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            first = library.discover("Alice", shared, bind_if_missing=True)
            library.discover("Bob", shared, bind_if_missing=True)
            other = library.discover("Unbound", unused)
            index = library.path.read_bytes()
            payloads = [first.path.read_bytes(), other.path.read_bytes()]
            with (
                patch.object(
                    voice_library,
                    "read_regular_bytes",
                    wraps=voice_library.read_regular_bytes,
                ) as capture,
                patch.object(
                    voice_library.hashlib, "sha256", wraps=voice_library.hashlib.sha256
                ) as hashing,
                patch.object(
                    voice_library.wave, "open", wraps=voice_library.wave.open
                ) as headers,
            ):
                library.validate()
            self.assertEqual(
                [call.args[0] for call in capture.call_args_list],
                [first.path, other.path],
            )
            self.assertEqual(
                [call.args[0] for call in hashing.call_args_list], payloads
            )
            self.assertEqual(headers.call_count, 2)
            for alternative in (first, other):
                with self.subTest(role=alternative.role):
                    payload = alternative.path.read_bytes()
                    try:
                        alternative.path.write_bytes(b"corrupted")
                        with self.assertRaisesRegex(
                            VoiceLibraryError, "checksum failed"
                        ):
                            library.validate()
                    finally:
                        alternative.path.write_bytes(payload)
                    self.assertEqual(library.path.read_bytes(), index)
            library.validate()

    def test_validate_rejects_bound_checksum_missing_from_inventory_before_blob_reads(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            library.discover("Role", reference, bind_if_missing=True)
            document = json.loads(library.path.read_bytes())
            document["alternatives"]["role:"]["items"] = []
            library.path.write_text(json.dumps(document))
            index = library.path.read_bytes()
            with (
                patch.object(voice_library, "read_regular_bytes") as capture,
                patch.object(voice_library.hashlib, "sha256") as hashing,
                self.assertRaisesRegex(VoiceLibraryError, "not an alternative"),
            ):
                library.validate()
            capture.assert_not_called()
            hashing.assert_not_called()
            self.assertEqual(library.path.read_bytes(), index)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_copy_to_refuses_fifo_members_and_recovers_after_caller_cleanup(self):
        for member in ("index", "blob", "extra"):
            with self.subTest(member=member), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                reference = root / "reference.wav"
                write_wav(reference, b"\x01\x00")
                source = VoiceLibrary(root / "source" / "custom.json")
                alternative = source.discover("Role", reference, bind_if_missing=True)
                extra = source.root / "extra.txt"
                extra.write_bytes(b"complete-library extra")
                selected = {
                    "index": source.path,
                    "blob": alternative.path,
                    "extra": extra,
                }[member]
                before = library_hashes(source.root)
                destination = root / "copy"
                original_copy = voice_library.copy_regular_file
                refused = []

                def copy(original, target, **kwargs):
                    if Path(original) != selected:
                        return original_copy(original, target, **kwargs)
                    gate: RegularFileGate = {"path": selected, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original_copy(original, target, **kwargs)
                    self.assertFalse(Path(target).exists())
                    refused.append((Path(target), caught.exception))
                    raise caught.exception

                with (
                    patch.object(voice_library, "copy_regular_file", copy),
                    self.assertRaises(shutil.Error) as caught,
                ):
                    source.copy_to(destination / "renamed.json")
                self.assertEqual(len(refused), 1)
                failed_target, error = refused[0]
                self.assertEqual(
                    caught.exception.args[0],
                    [(str(selected), str(failed_target), str(error))],
                )
                self.assertIsNone(caught.exception.__cause__)
                self.assertTrue(destination.is_dir())
                self.assertFalse(failed_target.exists())
                self.assertEqual(library_hashes(source.root), before)
                source.validate()
                shutil.rmtree(destination)
                recovered = source.copy_to(destination / "renamed.json")
                recovered.validate()
                expected = before.copy()
                expected["renamed.json"] = expected.pop("custom.json")
                self.assertEqual(library_hashes(destination), expected)
                self.assertEqual(recovered.binding("Role"), source.binding("Role"))
                self.assertEqual(library_hashes(source.root), before)
                with self.assertRaisesRegex(VoiceLibraryError, "already exists"):
                    source.copy_to(destination / "renamed.json")
                self.assertEqual(library_hashes(destination), expected)

    def test_copy_to_preserves_interrupt_and_caller_owned_partial_tree(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = VoiceLibrary(root / "source")
            source.select("Role", route="narrator")
            before = library_hashes(source.root)
            destination = root / "copy"
            original_copy = voice_library.copy_regular_file
            interrupt = KeyboardInterrupt("copy interrupted")
            copied_members = []

            def copy(original, target, **kwargs):
                original_copy(original, target, **kwargs)
                copied_members.append(Path(target))
                raise interrupt

            with (
                patch.object(voice_library, "copy_regular_file", copy),
                self.assertRaises(KeyboardInterrupt) as caught,
            ):
                source.copy_to(destination)
            self.assertIs(caught.exception, interrupt)
            self.assertEqual(len(copied_members), 1)
            self.assertTrue(copied_members[0].is_file())
            self.assertEqual(library_hashes(source.root), before)
            shutil.rmtree(destination)
            copied = source.copy_to(destination)
            copied.validate()
            self.assertEqual(library_hashes(copied.root), before)

    def test_copy_to_skips_held_root_guard_and_retains_nested_guard_names(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = VoiceLibrary(root / "source")
            source.select("Role", route="narrator")
            guard = source.root / ".voice-library.lock"
            nested = source.root / "extra" / guard.name
            nested.parent.mkdir()
            nested.write_bytes(b"ordinary library member")
            original_copy = voice_library.copy_regular_file

            def copy(original, target, **kwargs):
                if Path(original) == guard:
                    raise PermissionError("held Windows byte-range lock")
                return original_copy(original, target, **kwargs)

            with patch.object(voice_library, "copy_regular_file", copy):
                copied = source.copy_to(root / "copy")
            self.assertFalse((copied.root / guard.name).exists())
            self.assertEqual(
                (copied.root / "extra" / guard.name).read_bytes(), nested.read_bytes()
            )
            copied.select("Another role", route="narrator")
            self.assertTrue((copied.root / guard.name).is_file())
            copied.validate()

    def test_copy_to_preserves_complete_tree_metadata_and_person_aliases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            write_wav(reference, b"\x01\x00")
            source = VoiceLibrary(root / "source")
            source.discover("Role", reference, bind_if_missing=True)
            source.link_person("Role", "Alias")
            extra_directory = source.root / "extra" / "nested"
            extra_directory.mkdir(parents=True)
            (extra_directory / "payload.bin").write_bytes(b"extra member")
            metadata = {}
            for member in (source.root, *source.root.rglob("*")):
                if member == source.root / ".voice-library.lock":
                    continue
                member.chmod(0o750 if member.is_dir() else 0o600)
                os.utime(member, ns=(1_700_000_000_000_000_000,) * 2)
                captured = member.stat()
                metadata[member.relative_to(source.root)] = (
                    stat.S_IMODE(captured.st_mode),
                    captured.st_mtime_ns,
                )
            before = library_hashes(source.root)
            copied = source.copy_to(root / "copy")
            self.assertEqual(library_hashes(copied.root), before)
            self.assertEqual(copied.person_aliases(), source.person_aliases())
            self.assertEqual(copied.binding("Alias"), source.binding("Alias"))
            copied.validate()
            for relative, expected in metadata.items():
                with self.subTest(member=relative):
                    original = (source.root / relative).stat()
                    staged = (copied.root / relative).stat()
                    self.assertEqual(
                        (stat.S_IMODE(original.st_mode), original.st_mtime_ns), expected
                    )
                    self.assertEqual(
                        (stat.S_IMODE(staged.st_mode), staged.st_mtime_ns), expected
                    )
            self.assertEqual(library_hashes(source.root), before)

    def test_copy_to_follows_extra_symlinks_and_aggregates_dangling_errors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = VoiceLibrary(root / "source")
            source.select("Role", route="narrator")
            external = root / "external"
            external.mkdir()
            payload = external / "payload.bin"
            payload.write_bytes(b"external member contents")
            file_alias = source.root / "file-alias"
            directory_alias = source.root / "directory-alias"
            try:
                file_alias.symlink_to(payload)
                directory_alias.symlink_to(external, target_is_directory=True)
            except OSError as error:
                if os.name != "nt" or error.winerror != 1314:
                    raise
                self.skipTest(f"Symlink creation requires Windows privilege: {error}")
            copied = source.copy_to(root / "copy")
            self.assertFalse((copied.root / file_alias.name).is_symlink())
            self.assertFalse((copied.root / directory_alias.name).is_symlink())
            self.assertEqual(
                (copied.root / file_alias.name).read_bytes(), payload.read_bytes()
            )
            self.assertEqual(
                (copied.root / directory_alias.name / payload.name).read_bytes(),
                payload.read_bytes(),
            )
            copied.validate()
            dangling = source.root / "dangling"
            dangling.symlink_to(root / "missing-member")
            destination = root / "partial"
            with self.assertRaises(shutil.Error) as caught:
                source.copy_to(destination)
            failures = caught.exception.args[0]
            self.assertEqual(len(failures), 1)
            self.assertEqual(
                failures[0][:2], (str(dangling), str(destination / dangling.name))
            )
            self.assertFalse((destination / dangling.name).exists())
            self.assertEqual(
                (destination / file_alias.name).read_bytes(), payload.read_bytes()
            )
            self.assertTrue(dangling.is_symlink())
            self.assertEqual(payload.read_bytes(), b"external member contents")

    def test_copy_to_missing_index_creates_neither_tree(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = VoiceLibrary(root / "missing")
            copied = source.copy_to(root / "copy")
            self.assertFalse(source.root.exists())
            self.assertFalse(copied.root.exists())
            self.assertEqual(copied.bindings(), ())

    def test_copy_to_keeps_index_and_blobs_from_one_snapshot(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old_reference = root / "old.wav"
            new_reference = root / "new.wav"
            write_wav(old_reference, b"\x00\x00")
            write_wav(new_reference, b"\x01\x00")
            source = VoiceLibrary(root / "source")
            source.discover("Role", old_reference)
            destination = root / "copy"
            lock_path = source.root / ".voice-library.lock"
            probe = _CopySnapshotProbe(source, new_reference)
            with (
                patch.object(
                    voice_library,
                    "_THREAD_LOCKS",
                    {lock_path: probe},
                ),
                patch.object(voice_library.shutil, "copytree", probe.copytree),
            ):
                probe.start()
                try:
                    copied = source.copy_to(destination)
                finally:
                    probe.finish()
            assert probe.worker is not None
            self.assertFalse(probe.worker.is_alive())
            self.assertEqual(probe.writer_errors, [])
            copied.validate()

    def test_copy_to_preserves_a_custom_index_path(self) -> None:
        for source_name, destination in (
            ("custom.json", "copy"),
            ("voice-library.json", "copy/renamed.json"),
            ("custom.json", "copy/other.json"),
        ):
            with self.subTest(source=source_name, destination=destination):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    reference = root / "reference.wav"
                    write_wav(reference, b"\x01\x00")
                    source = VoiceLibrary(root / "source" / source_name)
                    source.discover("Role", reference, bind_if_missing=True)
                    source.path.chmod(0o600)
                    os.utime(source.path, ns=(1_700_000_000_000_000_000,) * 2)
                    before = source.path.stat()
                    copied = source.copy_to(root / destination)
                    after = copied.path.stat()
                    self.assertEqual(
                        stat.S_IMODE(after.st_mode), stat.S_IMODE(before.st_mode)
                    )
                    self.assertEqual(after.st_mtime_ns, before.st_mtime_ns)
                    self.assertEqual(copied.binding("Role"), source.binding("Role"))
                    self.assertEqual(
                        tuple(item.sha256 for item in copied.alternatives("Role")),
                        tuple(item.sha256 for item in source.alternatives("Role")),
                    )
                    self.assertTrue(source.path.is_file())
                    self.assertTrue(copied.path.is_file())
                    copied.validate()

    def test_rollback_restores_only_unchanged_roles(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            library = VoiceLibrary(root)
            rollback = library.binding_rollback()

            library.select("Alice", route="narrator", rollback=rollback)
            VoiceLibrary(root).select("Bob", route="live-fallback")

            self.assertTrue(library.rollback_bindings(rollback))
            self.assertIsNone(library.binding("Alice"))
            self.assertEqual(library.binding("Bob").route, "live-fallback")

    def test_rollback_does_not_overwrite_a_newer_choice_for_the_same_role(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            library = VoiceLibrary(root)
            rollback = library.binding_rollback()

            library.select("Alice", route="narrator", rollback=rollback)
            VoiceLibrary(root).select("Alice", route="live-fallback")

            self.assertFalse(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Alice").route, "live-fallback")

    def test_rollback_preserves_a_peer_choice_between_own_writes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            library = VoiceLibrary(root)
            rollback = library.binding_rollback()

            library.select("Alice", route="narrator", rollback=rollback)
            VoiceLibrary(root).select("Alice", route="live-fallback")
            library.select("Alice", route="narrator", rollback=rollback)

            self.assertTrue(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Alice").route, "live-fallback")

    def test_rollback_tracks_a_duplicate_role_batch_once(self) -> None:
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "library")
            rollback = library.binding_rollback()

            library.select_many(
                (
                    VoiceSelection("Alice", "narrator"),
                    VoiceSelection("Alice", "live-fallback"),
                ),
                rollback=rollback,
            )

            self.assertTrue(library.rollback_bindings(rollback))
            self.assertIsNone(library.binding("Alice"))

    def test_reused_rollback_token_preserves_original_choice_across_duplicate_batch(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "library"
            library = VoiceLibrary(root)
            for peer_before_batch in (False, True):
                with self.subTest(peer_before_batch=peer_before_batch):
                    library.clear("Alice")
                    rollback = library.binding_rollback()
                    library.select(
                        "Alice", route="narrator", timestamp="first", rollback=rollback
                    )
                    expected = (
                        VoiceLibrary(root).select(
                            "Alice", route="voice", source_id="preset:alba"
                        )
                        if peer_before_batch
                        else None
                    )
                    results = library.select_many(
                        (
                            VoiceSelection("Alice", "narrator", timestamp="second"),
                            VoiceSelection("Alice", "live-fallback", timestamp="third"),
                        ),
                        rollback=rollback,
                    )
                    self.assertEqual(
                        tuple(item.route for item in results),
                        ("narrator", "live-fallback"),
                    )
                    self.assertTrue(library.rollback_bindings(rollback))
                    self.assertEqual(library.binding("Alice"), expected)

    def test_reference_descriptor_cleanup_preserves_read_error(self) -> None:
        native_close, native_fstat = os.close, os.fstat
        for primary_type in (OSError, KeyboardInterrupt, None):
            with self.subTest(primary=primary_type), TemporaryDirectory() as directory:
                root = Path(directory)
                reference = root / "voice.wav"
                write_wav(reference, b"\x00\x00")
                primary = (
                    primary_type("reference read failed") if primary_type else None
                )
                if primary is not None:
                    primary.add_note("original read note")
                cleanup_error = OSError("descriptor close failed")
                cleanup_error.add_note("nested close note")

                def fail_close(descriptor):
                    native_close(descriptor)
                    raise cleanup_error

                with (
                    patch("vntts.cleanup.logging.getLogger"),
                    patch(
                        "vntts.voice_library.os.close", side_effect=fail_close
                    ) as close,
                    patch(
                        "vntts.voice_library.os.fstat",
                        wraps=native_fstat,
                        side_effect=primary,
                    ),
                    self.assertRaises(primary_type or OSError) as raised,
                ):
                    VoiceLibrary(root / "library").discover("Role", reference)

                self.assertIs(raised.exception, primary or cleanup_error)
                close.assert_called_once()
                if primary is not None:
                    self.assertEqual(
                        primary.__notes__,
                        [
                            "original read note",
                            "Voice reference descriptor cleanup failed: "
                            "descriptor close failed",
                            "nested close note",
                        ],
                    )

    def test_windows_reference_is_opened_in_binary_mode(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x1a\r\n")
            real_open = os.open
            native_binary_flag = getattr(os, "O_BINARY", 0)
            binary_flag = 0x40000000
            flags_seen = 0

            def windows_open(path, flags, *args):
                nonlocal flags_seen
                if Path(path) == reference:
                    flags_seen = flags
                flags = flags & ~binary_flag | native_binary_flag
                return real_open(path, flags, *args)

            with (
                patch("vntts.voice_library.os.O_BINARY", binary_flag, create=True),
                patch("vntts.voice_library.os.open", side_effect=windows_open),
            ):
                VoiceLibrary(root / "library").discover("Role", reference)

            self.assertEqual(flags_seen & binary_flag, binary_flag)

    def test_windows_cross_stat_identity_does_not_reject_stable_reference(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            real_fstat = os.fstat

            def windows_fstat(descriptor):
                value = real_fstat(descriptor)
                return SimpleNamespace(
                    st_mode=value.st_mode,
                    st_dev=value.st_dev + 1,
                    st_ino=value.st_ino + 1,
                    st_size=value.st_size,
                    st_mtime_ns=value.st_mtime_ns,
                    st_ctime_ns=value.st_ctime_ns,
                )

            with (
                patch("vntts.voice_library._CROSS_STAT_IDENTITY_RELIABLE", False),
                patch("vntts.voice_library.os.fstat", side_effect=windows_fstat),
            ):
                result = VoiceLibrary(root / "library").discover("Role", reference)

            self.assertTrue(result.path.is_file())

    def test_discovery_deduplicates_blobs_and_does_not_replace_binding(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "fixed-library.json")
            selected = library.discover("Mrs. Owen", first)
            library.discover("Mrs. Owen", first, bind_if_missing=True)
            with patch.object(library, "_write", wraps=library._write) as write:
                duplicate = library.discover("Mrs. Owen", first)
                write.assert_not_called()
            library.discover("Mrs. Owen", second, bind_if_missing=True)

            self.assertEqual(selected.sha256, duplicate.sha256)
            self.assertEqual(len(library.alternatives("Mrs Owen")), 2)
            self.assertEqual(library.binding("Mrs Owen").source_sha256, selected.sha256)
            self.assertEqual(library.resolve_source_path("Mrs Owen"), selected.path)
            self.assertEqual(len(list(library.blobs_path.glob("*.wav"))), 2)

    def test_failed_discovery_publication_removes_only_unreferenced_blob(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old, new = root / "old.wav", root / "new.wav"
            write_wav(old, b"\x00\x00")
            write_wav(new, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            original = library.discover("Ada", old)
            prior_index = library.path.read_bytes()

            with self.assertRaisesRegex(VoiceLibraryError, "JSON data"):
                library.discover("Ada", new, evidence=object())
            self.assertEqual(list(library.blobs_path.glob("*.wav")), [original.path])

            original_store = library._store_blob

            def store_then_fail(checksum, payload):
                original_store(checksum, payload)
                raise OSError("post-store failure")

            with (
                patch.object(library, "_store_blob", side_effect=store_then_fail),
                self.assertRaisesRegex(OSError, "post-store failure"),
            ):
                library.discover("Ada", new)
            self.assertEqual(list(library.blobs_path.glob("*.wav")), [original.path])

            with (
                patch.object(library, "_write", side_effect=OSError("disk full")),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                library.discover("Ada", new)

            self.assertEqual(library.path.read_bytes(), prior_index)
            self.assertEqual(list(library.blobs_path.glob("*.wav")), [original.path])

            original_write = library._write

            def publish_then_fail(document):
                original_write(document)
                raise OSError("post-publish failure")

            with (
                patch.object(library, "_write", side_effect=publish_then_fail),
                self.assertRaisesRegex(OSError, "post-publish failure"),
            ):
                library.discover("Ada", new)

            self.assertEqual(len(library.alternatives("Ada")), 2)
            self.assertEqual(len(list(library.blobs_path.glob("*.wav"))), 2)

    def test_explicit_routes_replace_canonical_binding_and_support_presets(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            alternative = library.discover("Sonetto", reference, variant_key="young")
            library.select(
                "Sonetto",
                variant_key="young",
                route="voice",
                source_sha256=alternative.sha256,
                method="automatic",
                algorithm="matcher-v1",
                evidence={"score": 0.9},
            )
            library.select(
                "Sonetto",
                variant_key="old",
                route="voice",
                source_id="preset:alba",
            )
            library.select("Narrator", route="narrator")
            library.select("Unknown", route="live-fallback")

            self.assertEqual(
                library.binding("Sonetto", variant_key="old").source_id, "preset:alba"
            )
            self.assertIsNone(library.resolve_source_path("Sonetto", variant_key="old"))
            self.assertEqual(library.binding("Narrator").route, "narrator")
            self.assertEqual(library.binding("Unknown").route, "live-fallback")
            self.assertEqual(len(library.bindings()), 3)
            self.assertTrue(library.clear("Unknown"))
            self.assertIsNone(library.binding("Unknown"))
            self.assertFalse(library.clear("Unknown"))

    def test_linked_person_shares_binding_and_retains_variant_alternatives(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            adult, child = root / "adult.wav", root / "child.wav"
            write_wav(adult, b"\x00\x00")
            write_wav(child, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            adult_choice = library.discover("Rhiannon", adult, variant_key="adult")
            child_choice = library.discover("Rhiannon", child, variant_key="child")
            library.select(
                "Rhiannon",
                variant_key="adult",
                route="voice",
                source_sha256=adult_choice.sha256,
            )
            library.select(
                "Rhiannon",
                variant_key="child",
                route="voice",
                source_sha256=child_choice.sha256,
            )

            library.link_person("Rhiannon", "Aderyn")

            self.assertEqual(library.canonical_role("Aderyn"), "Rhiannon")
            self.assertEqual(
                library.binding("Aderyn", variant_key="adult"),
                library.binding("Rhiannon"),
            )
            self.assertEqual(
                library.binding("Aderyn", variant_key="child"),
                library.binding("Rhiannon"),
            )
            self.assertEqual(
                library.binding("Rhiannon", variant_key="child").source_sha256,
                child_choice.sha256,
            )
            self.assertTrue(library.unlink_person("Aderyn"))
            self.assertIsNone(library.binding("Aderyn", variant_key="adult"))
            self.assertEqual(
                library.binding("Rhiannon", variant_key="adult").source_sha256,
                child_choice.sha256,
            )

    def test_linked_names_share_active_voice_and_restore_prior_choice_on_unlink(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            adult, child = root / "adult.wav", root / "child.wav"
            write_wav(adult, b"\x00\x00")
            write_wav(child, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            adult_choice = library.discover("Rhiannon", adult, bind_if_missing=True)
            child_choice = library.discover("Aderyn", child, bind_if_missing=True)
            child_variant = library.discover("Aderyn", child, variant_key="child")
            library.select(
                "Aderyn",
                variant_key="child",
                route="voice",
                source_sha256=child_variant.sha256,
            )
            library.link_person("Rhiannon", "Aderyn")

            self.assertEqual(
                library.binding("Rhiannon").source_sha256, adult_choice.sha256
            )
            self.assertEqual(library.linked_variant_key("Aderyn"), "story-name:aderyn")
            self.assertEqual(
                library.binding("Aderyn").source_sha256, adult_choice.sha256
            )
            self.assertEqual(
                library.binding(
                    "Aderyn", variant_key="story-name:aderyn"
                ).source_sha256,
                adult_choice.sha256,
            )
            self.assertEqual(
                library.binding(
                    "Rhiannon", variant_key="story-name:aderyn"
                ).source_sha256,
                adult_choice.sha256,
            )
            self.assertEqual(
                library.binding("Aderyn", variant_key="child").source_sha256,
                adult_choice.sha256,
            )
            self.assertTrue(library.unlink_person("Aderyn"))
            self.assertEqual(
                library.binding("Aderyn").source_sha256, child_choice.sha256
            )

    def test_invalid_legacy_migration_cannot_be_published_as_a_current_index(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            legacy = {
                "version": 2,
                "alternatives": {},
                "bindings": {},
                "person_aliases": {"alias": "Role"},
                "person_link_migrations": {},
            }
            library.path.write_text(json.dumps(legacy), encoding="utf-8")
            with self.assertRaisesRegex(VoiceLibraryError, "migrations"):
                library.select("Other", route="narrator")
            self.assertEqual(json.loads(library.path.read_bytes()), legacy)

    def test_v2_link_migration_restores_alias_display_on_unlink(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            library.discover("Aderyn", reference, bind_if_missing=True)
            library.link_person("Rhiannon", "Aderyn")
            legacy = json.loads(library.path.read_text(encoding="utf-8"))
            legacy["version"] = 2
            legacy.pop("person_link_migrations")
            library.path.write_text(json.dumps(legacy), encoding="utf-8")

            library.select("Bob", route="narrator")
            self.assertTrue(library.unlink_person("Aderyn"))

            self.assertEqual(library.binding("Aderyn").role, "Aderyn")
            self.assertEqual(library.alternatives("Aderyn")[0].role, "Aderyn")

    def test_old_variants_migrate_once_with_manual_choice_and_stay_cleared(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="voice", source_id="manual")
            document = json.loads(library.path.read_text())
            manual = document["bindings"].pop("role:")
            manual["variant_key"] = "young"
            manual["provenance"]["timestamp"] = "2020-01-01T00:00:00+00:00"
            automatic = json.loads(json.dumps(manual))
            automatic["variant_key"] = "old"
            automatic["source_id"] = "automatic"
            automatic["provenance"].update(
                method="automatic", timestamp="2030-01-01T00:00:00+00:00"
            )
            document.update(
                version=3, bindings={"role:young": manual, "role:old": automatic}
            )
            document.pop("archived_bindings")
            library.path.write_text(json.dumps(document))
            original = library.path.read_bytes()

            self.assertEqual(
                library.binding("Role", variant_key="old").source_id, "manual"
            )
            self.assertEqual(library.path.read_bytes(), original)
            self.assertEqual(len(library.bindings()), 1)
            self.assertTrue(library.clear("Role", variant_key="young"))
            self.assertIsNone(
                VoiceLibrary(directory).binding("Role", variant_key="old")
            )
            migrated = json.loads(library.path.read_text())
            self.assertEqual(migrated["version"], voice_library.VOICE_LIBRARY_VERSION)
            self.assertEqual(len(migrated["archived_bindings"]), 2)
            library.select("Other", route="narrator")
            self.assertEqual(
                json.loads(library.path.read_text())["archived_bindings"],
                migrated["archived_bindings"],
            )

    def test_legacy_canonical_base_beats_newer_manual_variant(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="voice", source_id="base", method="automatic")
            document = json.loads(library.path.read_text())
            variant = json.loads(json.dumps(document["bindings"]["role:"]))
            variant["variant_key"] = "young"
            variant["source_id"] = "variant"
            variant["provenance"].update(method="manual", timestamp="2999-01-01")
            document["bindings"]["role:young"] = variant
            document["version"] = 3
            document.pop("archived_bindings")
            library.path.write_text(json.dumps(document))

            self.assertEqual(
                library.binding("Role", variant_key="young").source_id, "base"
            )
            library.select("Role", variant_key="young", route="voice", source_id="new")
            self.assertEqual(library.binding("Role").source_id, "new")
            self.assertEqual(len(library.bindings()), 1)

    def test_same_person_variants_share_selection_clear_and_guarded_rollback(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select(
                "Role", variant_key="young", route="voice", source_id="manual"
            )
            library.link_person("Role", "Alias")
            kept = library.select(
                "Alias",
                variant_key="old",
                route="narrator",
                only_if_unbound=True,
                method="automatic",
            )
            self.assertEqual(kept.source_id, "manual")
            rollback = library.binding_rollback()
            library.clear("Alias", variant_key="old", rollback=rollback)
            self.assertIsNone(library.binding("Role", variant_key="young"))
            self.assertTrue(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Alias").source_id, "manual")
            rollback = library.binding_rollback()
            library.select(
                "Role", variant_key="young", route="narrator", rollback=rollback
            )
            VoiceLibrary(directory).select(
                "Alias", variant_key="old", route="live-fallback"
            )
            self.assertFalse(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Role").route, "live-fallback")

    def test_wavs_from_all_variants_and_linked_archives_are_selectable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            alternative = library.discover(
                "Alias", reference, variant_key="young", bind_if_missing=True
            )
            library.select("Role", route="narrator")
            library.link_person("Role", "Alias")
            self.assertEqual(len(library.bindings()), 1)
            self.assertEqual(
                library.binding("Alias", variant_key="young").route, "narrator"
            )
            self.assertEqual(
                library.binding("Role", variant_key="story-name:alias:young").route,
                "narrator",
            )
            library.select(
                "Alias",
                variant_key="other-story",
                route="voice",
                source_sha256=alternative.sha256,
            )
            self.assertEqual(library.resolve_source_paths("Role"), (alternative.path,))
            library.validate()
            self.assertTrue(library.unlink_person("Alias"))
            self.assertEqual(library.binding("Alias").source_sha256, alternative.sha256)
            self.assertEqual(library.binding("Role").source_sha256, alternative.sha256)
            self.assertEqual(
                library.alternatives("Alias", variant_key="young")[0].sha256,
                alternative.sha256,
            )
            library.validate()

    def test_discovery_only_binds_one_canonical_choice_across_variants(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            chosen = library.discover(
                "Role", first, variant_key="young", bind_if_missing=True
            )
            library.link_person("Role", "Alias")
            discovered = library.discover(
                "Alias", second, variant_key="old", bind_if_missing=True
            )
            self.assertNotEqual(chosen.sha256, discovered.sha256)
            self.assertEqual(
                library.binding("Alias", variant_key="old").source_sha256, chosen.sha256
            )
            self.assertEqual(len(library.bindings()), 1)
            self.assertIsNone(library.bindings()[0].variant_key)
            library.select("Role", route="voice", source_sha256=discovered.sha256)
            self.assertEqual(library.binding("Alias").source_sha256, discovered.sha256)

    def test_linked_variant_discovery_retains_inventory_and_unlinks_without_collision(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            previous = library.discover("Alias", first, variant_key="young")
            library.link_person("Role", "Alias")
            self.assertEqual(
                library.alternatives("Alias", variant_key="young")[0].sha256,
                previous.sha256,
            )
            discovered = library.discover("Alias", second, variant_key="young")
            new_variant = library.discover("Alias", second, variant_key="old")
            self.assertTrue(library.unlink_person("Alias"))
            self.assertEqual(
                {
                    item.sha256
                    for item in library.alternatives("Alias", variant_key="young")
                },
                {previous.sha256, discovered.sha256},
            )
            self.assertEqual(
                library.alternatives("Alias", variant_key="old")[0].sha256,
                new_variant.sha256,
            )
            library.validate()

    def test_legacy_variant_wav_promotes_selected_metadata_without_losing_inventory(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            choice = library.discover(
                "Role", reference, variant_key="young", bind_if_missing=True
            )
            document = json.loads(library.path.read_text())
            binding = document["bindings"].pop("role:")
            binding["variant_key"] = "young"
            document["bindings"]["role:young"] = binding
            del document["alternatives"]["role:"]
            document["version"] = 3
            document.pop("archived_bindings")
            library.path.write_text(json.dumps(document))

            self.assertEqual(library.resolve_source_paths("Role"), (choice.path,))
            self.assertEqual(
                library.alternatives("Role", variant_key="young")[0].sha256,
                choice.sha256,
            )
            self.assertEqual(library.alternatives("Role")[0].sha256, choice.sha256)
            library.select("Other", route="narrator")
            library.validate()
            self.assertEqual(
                len(json.loads(library.path.read_text())["archived_bindings"]), 1
            )
            self.assertEqual(list(library.blobs_path.glob("*.wav")), [choice.path])

    def test_legacy_linked_alias_inventory_remains_visible_after_rediscovery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            previous = library.discover("Alias", first, variant_key="young")
            document = json.loads(library.path.read_text())
            document["version"] = 3
            document.pop("archived_bindings")
            document["person_aliases"] = {"alias": "Role"}
            document.pop("person_link_restores")
            document["person_link_migrations"] = {
                "alias": [
                    {
                        "role": "Alias",
                        "variant_key": None,
                        "linked_variant_key": "story-name:alias",
                    }
                ]
            }
            library.path.write_text(json.dumps(document))
            discovered = library.discover("Alias", second, variant_key="young")
            self.assertEqual(
                {
                    item.sha256
                    for item in library.alternatives("Alias", variant_key="young")
                },
                {previous.sha256, discovered.sha256},
            )
            self.assertTrue(library.unlink_person("Alias"))
            self.assertEqual(len(library.alternatives("Alias", variant_key="young")), 2)
            library.validate()

    def test_archived_reference_inventory_is_inert_validated_and_survives_unlink(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference, foreign = root / "voice.wav", root / "foreign.wav"
            write_wav(reference, b"\x00\x00")
            write_wav(foreign, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            chosen = library.discover("Alias", reference, bind_if_missing=True)
            library.select("Role", route="narrator")
            library.link_person("Role", "Alias")
            archived = library.archived_bindings("Alias")
            self.assertEqual(archived, library.archived_bindings("Role"))
            self.assertEqual(archived, library.archived_bindings())
            self.assertEqual(library.archived_bindings("Other"), ())
            self.assertEqual(library.reference_paths(archived[0]), (chosen.path,))
            library.clear("Role")
            self.assertEqual(library.bindings(), ())
            self.assertEqual(library.reference_paths(archived[0]), (chosen.path,))
            self.assertTrue(library.unlink_person("Alias"))
            self.assertEqual(library.archived_bindings("Role"), ())
            self.assertEqual(library.reference_paths(archived[0]), (chosen.path,))
            foreign_checksum = hashlib.sha256(foreign.read_bytes()).hexdigest()
            library._blob_path(foreign_checksum).write_bytes(foreign.read_bytes())
            foreign_binding = voice_library.VoiceBinding(
                "Alias", None, "voice", (foreign_checksum,), None, {}
            )
            with self.assertRaisesRegex(VoiceLibraryError, "not recorded"):
                library.reference_paths(foreign_binding)
            chosen.path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(VoiceLibraryError, "checksum failed"):
                library.reference_paths(archived[0])

    def test_legacy_variant_timestamp_order_normalizes_offsets_and_falls_back_stably(
        self,
    ):
        for first_timestamp, second_timestamp, expected in (
            ("2026-10-15T10:00:00+03:00", "2026-10-15T08:30:00+00:00", "second"),
            ("2026-10-15T10:00:00+03:00", "2026-10-15T07:00:00Z", "second"),
            ("2026-10-15T10:00:00", "2026-10-15T08:30:00", "first"),
            ("earlier", "later", "second"),
        ):
            with (
                self.subTest(first=first_timestamp, second=second_timestamp),
                TemporaryDirectory() as directory,
            ):
                library = VoiceLibrary(directory)
                library.select("Role", route="voice", source_id="first")
                document = json.loads(library.path.read_text())
                first = document["bindings"].pop("role:")
                first["variant_key"] = "first"
                first["provenance"]["timestamp"] = first_timestamp
                second = json.loads(json.dumps(first))
                second["variant_key"] = "second"
                second["source_id"] = "second"
                second["provenance"]["timestamp"] = second_timestamp
                document.update(
                    version=3, bindings={"role:first": first, "role:second": second}
                )
                document.pop("archived_bindings")
                library.path.write_text(json.dumps(document))
                self.assertEqual(library.binding("Role").source_id, expected)
                self.assertEqual(len(library.archived_bindings("Role")), 2)

    def test_repeated_links_restore_only_the_choice_captured_by_that_link(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Alias", route="voice", source_id="preset:alba")
            library.select("Role", route="voice", source_id="preset:marius")
            library.link_person("Role", "Alias")
            library.unlink_person("Alias")
            self.assertEqual(library.binding("Alias").source_id, "preset:alba")
            library.clear("Alias")
            library.link_person("Role", "Alias")
            library.select("Alias", route="voice", source_id="preset:anna")
            library.unlink_person("Alias")
            self.assertIsNone(library.binding("Alias"))
            self.assertEqual(library.binding("Role").source_id, "preset:anna")
            archive_count = len(library.archived_bindings())
            library.link_person("Role", "Alias")
            library.unlink_person("Alias")
            self.assertIsNone(library.binding("Alias"))
            self.assertEqual(len(library.archived_bindings()), archive_count)
            library.select("Alias", route="voice", source_id="preset:jean")
            library.link_person("Role", "Alias")
            library.select("Role", route="voice", source_id="preset:cosette")
            library.unlink_person("Alias")
            self.assertEqual(library.binding("Alias").source_id, "preset:jean")
            self.assertEqual(library.binding("Role").source_id, "preset:cosette")

    def test_rollback_does_not_restore_an_alias_after_it_became_linked(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Alias", route="voice", source_id="preset:alba")
            library.select("Role", route="voice", source_id="preset:marius")
            rollback = library.binding_rollback()
            library.clear("Alias", rollback=rollback)
            VoiceLibrary(directory).link_person("Role", "Alias")
            self.assertFalse(library.rollback_bindings(rollback))
            self.assertEqual(library.binding("Alias").source_id, "preset:marius")
            library.unlink_person("Alias")
            self.assertIsNone(library.binding("Alias"))

    def test_legacy_current_link_restore_is_inferred_without_old_history(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Alias", route="voice", source_id="preset:alba")
            library.select("Role", route="voice", source_id="preset:marius")
            library.link_person("Role", "Alias")
            document = json.loads(library.path.read_text())
            document["version"] = 3
            document.pop("person_link_restores")
            archived = document.pop("archived_bindings")
            document["bindings"]["role:storynamealias"] = archived[0]
            library.path.write_text(json.dumps(document))
            self.assertTrue(library.unlink_person("Alias"))
            self.assertEqual(library.binding("Alias").source_id, "preset:alba")
            library.clear("Alias")
            library.link_person("Role", "Alias")
            library.unlink_person("Alias")
            self.assertIsNone(library.binding("Alias"))

    def test_invalid_current_link_restore_is_rejected_without_rewriting(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Alias", route="voice", source_id="preset:alba")
            library.link_person("Role", "Alias")
            original = json.loads(library.path.read_text())
            for index in (True, -1, 100, "0"):
                with self.subTest(index=index):
                    document = json.loads(json.dumps(original))
                    document["person_link_restores"]["alias"] = index
                    library.path.write_text(json.dumps(document))
                    before = library.path.read_bytes()
                    with self.assertRaisesRegex(VoiceLibraryError, "restore"):
                        library.unlink_person("Alias")
                    self.assertEqual(library.path.read_bytes(), before)

    def test_composite_selection_keeps_all_selected_references_in_order(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            first_choice = library.discover("Dobharchu", first)
            second_choice = library.discover("Dobharchu", second)
            binding = library.select(
                "Dobharchu",
                route="voice",
                source_sha256s=(second_choice.sha256, first_choice.sha256),
            )

            self.assertEqual(
                binding.source_sha256s, (second_choice.sha256, first_choice.sha256)
            )
            self.assertIsNone(binding.source_sha256)
            self.assertEqual(
                library.resolve_source_paths("Dobharchu"),
                (second_choice.path, first_choice.path),
            )
            self.assertIsNone(library.resolve_source_path("Dobharchu"))

    def test_direct_batch_selection_rejects_repeated_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            checksum = library.discover("Role", reference).sha256
            selection = VoiceSelection(
                "Role", "voice", source_sha256s=(checksum, checksum)
            )
            with self.assertRaises(VoiceLibraryError):
                library.select_many((selection,))
            self.assertIsNone(library.binding("Role"))
            library.select("Role", route="narrator")
            with self.assertRaises(VoiceLibraryError):
                library.select(
                    "Role", route="voice", source_sha256="bad", only_if_unbound=True
                )

    def test_equal_looking_evidence_keeps_its_json_type_after_selection(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            rollback = library.binding_rollback()
            old = library.select(
                "Role",
                route="narrator",
                evidence={"value": True},
                timestamp="t",
                rollback=rollback,
            )
            VoiceLibrary(directory).select(
                "Role", route="narrator", evidence={"value": 1}, timestamp="t"
            )
            self.assertFalse(library.rollback_bindings(rollback))
            with self.assertRaisesRegex(VoiceLibraryError, "binding changed"):
                library.clear("Role", expected_binding=old)
            self.assertIs(
                type(library.binding("Role").provenance["evidence"]["value"]), int
            )
            saved = json.loads(library.path.read_bytes())["bindings"]["role:"]
            self.assertIs(type(saved["provenance"]["evidence"]["value"]), int)

    def test_missing_unselected_blob_does_not_break_selected_resolution(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            selected, unused = root / "selected.wav", root / "unused.wav"
            write_wav(selected, b"\x00\x00")
            write_wav(unused, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            choice = library.discover("Role", selected, bind_if_missing=True)
            other = library.discover("Role", unused)
            snapshot = library.read_snapshot()
            with patch.object(snapshot, "_validate_blob", side_effect=AssertionError):
                self.assertTrue(snapshot.has_recorded_reference(other.sha256))
            other.path.write_bytes(b"damaged recording")
            with self.assertRaisesRegex(VoiceLibraryError, "checksum failed"):
                library.select("Role", route="voice", source_sha256s=(other.sha256,))
            other.path.unlink()
            self.assertFalse(snapshot.has_recorded_reference(other.sha256))

            self.assertEqual(library.resolve_source_path("Role"), choice.path)
            with self.assertRaisesRegex(VoiceLibraryError, "missing or unsafe"):
                library.validate()

    def test_selection_rejects_unknown_or_invalid_sources(self) -> None:
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "library")
            with self.assertRaisesRegex(VoiceLibraryError, "not an alternative"):
                library.select(
                    "Role",
                    route="voice",
                    source_sha256=hashlib.sha256(b"missing").hexdigest(),
                )
            with self.assertRaisesRegex(
                VoiceLibraryError, "cannot have a voice source"
            ):
                library.select("Role", route="narrator", source_id="preset:alba")

    def test_blob_header_uses_checksum_bound_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "voice.wav"
            write_wav(reference, b"\x00\x00")
            library = VoiceLibrary(root / "library")
            alternative = library.discover("Role", reference)
            index = library.path.read_bytes()
            open_wav = wave.open

            def replace_before_header(source, mode):
                alternative.path.write_bytes(b"replaced after checksum")
                return open_wav(source, mode)

            with patch.object(wave, "open", side_effect=replace_before_header):
                self.assertEqual(
                    library._validate_blob(alternative.sha256), alternative.path
                )
            self.assertEqual(library.path.read_bytes(), index)
            with self.assertRaisesRegex(VoiceLibraryError, "checksum failed"):
                library.validate()
            self.assertEqual(library.path.read_bytes(), index)

    def test_blob_header_accepts_stereo_and_non_pcm16_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            library = VoiceLibrary(root / "library")
            for channels, width in ((2, 1), (1, 3)):
                with self.subTest(channels=channels, width=width):
                    reference = root / f"voice-{channels}-{width}.wav"
                    with wave.open(str(reference), "wb") as output:
                        output.setnchannels(channels)
                        output.setsampwidth(width)
                        output.setframerate(24_000)
                        output.writeframes(b"\0" * channels * width * 4)
                    alternative = library.discover(
                        f"Role {channels}-{width}", reference
                    )
                    self.assertEqual(
                        library._validate_blob(alternative.sha256), alternative.path
                    )
                    with wave.open(
                        io.BytesIO(alternative.path.read_bytes()), "rb"
                    ) as audio:
                        self.assertEqual(audio.getnchannels(), channels)
                        self.assertEqual(audio.getsampwidth(), width)
            library.validate()


class VoiceLibraryReadCacheTest(unittest.TestCase):
    def test_save_and_rollback_refresh_the_narrator_and_story_snapshot_without_decode(
        self,
    ):
        from vntts.settings import AppSettings
        from vntts.speech_presentation import narrator_voice_label

        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            settings = AppSettings(speech_backend="pocket-tts")
            library.select("Narrator", route="voice", source_id="preset:alba")
            snapshot = library.read_snapshot()
            writer = VoiceLibrary(library.path)
            rollback = writer.binding_rollback()

            def refresh(previous, expected):
                with patch.object(
                    library, "_read_index", wraps=library._read_index
                ) as read:
                    self.assertEqual(narrator_voice_label(settings, library), expected)
                    current = library.read_snapshot(previous)
                    if voice_library.reusable_file_signature(library.path) is not None:
                        read.assert_not_called()
                    return current

            with patch.object(
                VoiceLibrary, "_decode_index", side_effect=AssertionError("decode")
            ):
                writer.select_many(
                    (
                        VoiceSelection("Narrator", "voice", source_id="preset:marius"),
                        VoiceSelection("Alice", "narrator"),
                    ),
                    rollback=rollback,
                )
                selected = refresh(snapshot, "Marius")
                self.assertIsNone(snapshot.binding("Alice"))
                self.assertTrue(writer.rollback_bindings(rollback))
                restored = refresh(selected, "Alba")
                self.assertEqual(selected.binding("Alice").route, "narrator")
                self.assertIsNone(restored.binding("Alice"))

    def test_replacement_before_cache_admission_wins_over_the_written_document(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            publish = voice_library.atomic_write_text

            def replace_after_publication(path, payload):
                publish(path, payload)
                publish(path, payload.replace("before", "after!"))

            with patch.object(
                voice_library, "atomic_write_text", replace_after_publication
            ):
                library.select("Role", route="narrator", timestamp="before")
            self.assertEqual(library.binding("Role").provenance["timestamp"], "after!")

    def test_cache_error_after_publication_does_not_break_rollback(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            rollback = library.binding_rollback()
            publish = voice_library.atomic_write_text

            def publish_then_fail_stat(path, payload):
                publish(path, payload)
                self.enterContext(
                    patch.object(library, "_index_signature", side_effect=OSError)
                )

            with patch.object(
                voice_library, "atomic_write_text", publish_then_fail_stat
            ):
                library.select("Role", route="narrator", rollback=rollback)
            peer = VoiceLibrary(directory)
            self.assertEqual(peer.binding("Role").route, "narrator")
            self.assertTrue(peer.rollback_bindings(rollback))
            self.assertIsNone(peer.binding("Role"))

    def test_snapshots_reuse_only_a_verified_blob_revision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            library = VoiceLibrary(root / "library")
            audio = library.discover("Role", reference, bind_if_missing=True)
            binding = library.binding("Role")
            original = audio.path.stat()
            signature = voice_library.reusable_file_signature(audio.path)
            with patch.object(
                voice_library,
                "read_regular_bytes",
                wraps=voice_library.read_regular_bytes,
            ) as read:
                for _ in range(2):
                    snapshot = library.read_snapshot()
                    self.assertEqual(snapshot.reference_paths(binding), (audio.path,))
                self.assertEqual(read.call_count, 1 if signature else 2)
            write_wav(audio.path, b"\1\0" * 24)
            os.utime(audio.path, ns=(original.st_atime_ns, original.st_mtime_ns))
            with self.assertRaisesRegex(VoiceLibraryError, "checksum failed"):
                snapshot.reference_paths(binding)

    def test_read_paths_share_an_admitted_index_across_instances(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            write_wav(reference, b"\0\0" * 24)
            library = VoiceLibrary(root / "library")
            alternative = library.discover("Role", reference, bind_if_missing=True)
            library.link_person("Role", "Alias")
            if voice_library.reusable_file_signature(library.path) is None:
                self.skipTest("filesystem metadata cannot safely skip reads")
            snapshot = library.read_snapshot()
            with (
                patch.object(
                    VoiceLibrary, "_read_index", side_effect=AssertionError("reread")
                ),
                patch.object(
                    VoiceLibrary, "_decode_index", side_effect=AssertionError("decode")
                ),
            ):
                peer = VoiceLibrary(library.path)
                binding = peer.binding("Alias")
                self.assertEqual(binding.source_sha256, alternative.sha256)
                self.assertEqual(peer.bindings(), (binding,))
                self.assertEqual(peer.archived_bindings(), ())
                self.assertEqual(peer.alternatives("Role"), (alternative,))
                self.assertEqual(peer.canonical_role("Alias"), "Role")
                self.assertEqual(peer.person_aliases(), {"alias": "Role"})
                self.assertEqual(peer.linked_variant_key("Alias"), "story-name:alias")
                self.assertEqual(peer.reference_paths(binding), (alternative.path,))
                self.assertEqual(peer.resolve_source_path("Alias"), alternative.path)
                peer.validate()
                self.assertIs(peer.read_snapshot(snapshot), snapshot)

    def test_unreliable_metadata_rereads_text_but_reuses_validation(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            with (
                patch.dict(voice_library._INDEX_READS, clear=True),
                patch.object(
                    voice_library, "reusable_file_signature", return_value=None
                ),
                patch.object(
                    VoiceLibrary,
                    "_decode_index",
                    autospec=True,
                    side_effect=VoiceLibrary._decode_index,
                ) as decode,
                patch.object(
                    VoiceLibrary,
                    "_read_index",
                    autospec=True,
                    side_effect=VoiceLibrary._read_index,
                ) as read,
            ):
                library.select("Other", route="live-fallback")
                read.assert_called_once()  # Load for mutation, no post-write read.
                first = library.read_snapshot()
                peer = VoiceLibrary(directory)
                self.assertEqual(peer.binding("Role").route, "narrator")
                self.assertIs(peer.read_snapshot(first), first)
                self.assertEqual(read.call_count, 4)
                decode.assert_called_once()
                library.path.write_text("invalid JSON", encoding="utf-8")
                with self.assertRaises(VoiceLibraryError):
                    peer.bindings()

    def test_writes_and_failed_batches_cannot_change_cached_readers(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            original = library.select(
                "Role", route="narrator", evidence={"nested": ["original"]}
            )
            snapshot = library.read_snapshot()
            peer = VoiceLibrary(directory)
            with self.assertRaises(VoiceLibraryError):
                peer.select_many(
                    (
                        VoiceSelection("Role", "live-fallback"),
                        VoiceSelection("Other", "voice"),
                    )
                )
            self.assertEqual(peer.binding("Role"), original)
            self.assertIsNone(peer.binding("Other"))
            with patch.object(
                peer, "_write", side_effect=OSError("publication failed")
            ):
                with self.assertRaises(OSError):
                    peer.clear("Role")
            self.assertEqual(library.binding("Role"), original)
            rollback = peer.binding_rollback()
            peer.select("Role", route="live-fallback", rollback=rollback)
            selected = peer.read_snapshot()
            self.assertEqual(library.binding("Role").route, "live-fallback")
            self.assertEqual(snapshot.binding("Role"), original)
            self.assertTrue(peer.rollback_bindings(rollback))
            self.assertEqual(library.binding("Role"), original)
            self.assertEqual(selected.binding("Role").route, "live-fallback")
            peer.binding("Role").provenance["evidence"]["nested"].append("changed")
            peer.bindings()[0].provenance["evidence"]["nested"].append("changed")
            self.assertEqual(library.binding("Role"), original)
            self.assertEqual(snapshot.binding("Role"), original)

    def test_linked_discoveries_isolate_cached_groups_and_unlink_migrations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.wav", root / "second.wav"
            write_wav(first, b"\x00\x00")
            write_wav(second, b"\x01\x00")
            library = VoiceLibrary(root / "library")
            original = library.discover("Role", first)
            library.discover("Alias", first, variant_key="young")
            library.link_person("Role", "Alias")
            snapshot = library.read_snapshot()
            before = json.loads(library.path.read_text(encoding="utf-8"))
            writer = VoiceLibrary(library.path)
            requests = (
                VoiceDiscovery(
                    "Alias", second, variant_key="young", bind_if_missing=True
                ),
                VoiceDiscovery("Alias", second, variant_key="old"),
            )

            with self.assertRaises(VoiceLibraryError):
                writer.discover_many(
                    (*requests, VoiceDiscovery("Other", root / "missing.wav"))
                )
            self.assertEqual(snapshot._read_document(), before)
            self.assertEqual(library._read_document(), before)

            added, other = writer.discover_many(requests)
            self.assertEqual(snapshot._read_document(), before)
            self.assertEqual(library.binding("Alias").source_sha256, added.sha256)
            self.assertEqual(
                {item.sha256 for item in library.alternatives("Role")},
                {original.sha256, added.sha256},
            )
            self.assertTrue(writer.unlink_person("Alias"))
            self.assertEqual(
                library.alternatives("Alias", variant_key="old")[0].sha256, other.sha256
            )

    def test_linked_selection_isolates_cached_inventory_and_rollback_state(self):
        for existing in (False, True):
            with self.subTest(existing=existing), TemporaryDirectory() as directory:
                root = Path(directory)
                first, second = root / "first.wav", root / "second.wav"
                write_wav(first, b"\x00\x00")
                write_wav(second, b"\x01\x00")
                library = VoiceLibrary(root / "library")
                if existing:
                    library.discover("Role", first)
                candidate = library.discover("Alias", second, variant_key="young")
                library.link_person("Role", "Alias")
                previous = library.select("Role", route="narrator")
                snapshot = library.read_snapshot()
                original = snapshot.recorded_checksums("Role")
                writer = VoiceLibrary(library.path)
                rollback = writer.binding_rollback()
                choice = VoiceSelection(
                    "Alias", "voice", source_sha256s=(candidate.sha256,)
                )

                with self.assertRaises(VoiceLibraryError):
                    writer.select_many(
                        (choice, VoiceSelection("Other", "voice")), rollback=rollback
                    )
                self.assertEqual(library.binding("Role"), previous)
                self.assertEqual(snapshot.recorded_checksums("Role"), original)
                self.assertEqual(snapshot.binding("Alias"), previous)
                self.assertEqual(
                    library.read_snapshot().recorded_checksums("Role"), original
                )

                peer = library.select("Role", route="live-fallback")
                peer_snapshot = library.read_snapshot()
                writer.select_many((choice,), rollback=rollback)
                self.assertEqual(peer_snapshot.recorded_checksums("Role"), original)
                self.assertEqual(peer_snapshot.binding("Alias"), peer)
                self.assertEqual(
                    library.read_snapshot().recorded_checksums("Role"),
                    original | {candidate.sha256},
                )
                self.assertTrue(writer.rollback_bindings(rollback))
                self.assertEqual(library.binding("Alias"), peer)

    def test_external_rewrite_with_restored_size_and_mtime_is_fresh(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator", timestamp="before")
            snapshot = library.read_snapshot()
            before = library.path.stat()
            payload = library.path.read_text(encoding="utf-8")
            library.path.write_text(
                payload.replace("before", "after!"), encoding="utf-8"
            )
            os.utime(library.path, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(library.path.stat().st_size, before.st_size)
            peer = VoiceLibrary(directory)
            self.assertEqual(peer.binding("Role").provenance["timestamp"], "after!")
            self.assertEqual(snapshot.binding("Role").provenance["timestamp"], "before")
            library.path.unlink()
            self.assertEqual(peer.bindings(), ())
            library.select("Other", route="live-fallback")
            self.assertEqual(tuple(item.role for item in peer.bindings()), ("Other",))

    def test_warm_cache_still_refuses_unsafe_or_invalid_index(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            library.read_snapshot()
            saved = library.path.with_name("saved.json")
            library.path.replace(saved)
            symlink_or_skip(library.path, saved)
            with self.assertRaisesRegex(VoiceLibraryError, "symlink"):
                VoiceLibrary(directory).bindings()
            library.path.unlink()
            library.path.mkdir()
            with self.assertRaisesRegex(VoiceLibraryError, "Unable to read"):
                library.bindings()
            library.path.rmdir()
            library.path.write_bytes(b"\xff")
            with self.assertRaisesRegex(VoiceLibraryError, "Unable to read"):
                library.bindings()
            library.path.write_text('{"version": 999}', encoding="utf-8")
            with self.assertRaisesRegex(VoiceLibraryError, "Unsupported"):
                library.bindings()
            saved.replace(library.path)
            self.assertEqual(library.binding("Role").route, "narrator")

    def test_replacement_during_read_is_not_cached_as_the_new_revision(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            original_open = voice_library.open_regular_text

            @contextmanager
            def replace_after_read(path, **kwargs):
                with original_open(path, **kwargs) as source:
                    yield source
                payload = library.path.read_text(encoding="utf-8")
                replacement = library.path.with_name("replacement.json")
                replacement.write_text(
                    payload.replace('"narrator"', '"live-fallback"'),
                    encoding="utf-8",
                )
                replacement.replace(library.path)

            with patch.dict(voice_library._INDEX_READS, clear=True):
                with patch.object(
                    voice_library, "open_regular_text", replace_after_read
                ):
                    old = library.read_snapshot()
                self.assertEqual(old.binding("Role").route, "narrator")
                self.assertEqual(
                    VoiceLibrary(directory).binding("Role").route, "live-fallback"
                )

    def test_concurrent_instances_decode_one_revision_once(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            with (
                patch.dict(voice_library._INDEX_READS, clear=True),
                patch.object(
                    VoiceLibrary,
                    "_decode_index",
                    autospec=True,
                    side_effect=VoiceLibrary._decode_index,
                ) as decode,
            ):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    bindings = tuple(
                        executor.map(
                            lambda _: VoiceLibrary(directory).binding("Role"), range(12)
                        )
                    )
                self.assertTrue(all(item.route == "narrator" for item in bindings))
                decode.assert_called_once()

    def test_retained_snapshot_reuses_its_document_after_a_different_cached_version(
        self,
    ):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select("Role", route="narrator")
            snapshot = library.read_snapshot()
            payload = library.path.read_bytes()
            library.select("Role", route="live-fallback")
            self.assertEqual(library.binding("Role").route, "live-fallback")
            library.path.write_bytes(payload)
            with patch.object(
                library, "_decode_index", side_effect=AssertionError("decode")
            ):
                self.assertIs(library.read_snapshot(snapshot), snapshot)

    def test_cache_evicts_old_indexes_and_does_not_retain_oversized_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            libraries = tuple(VoiceLibrary(root / f"library-{i}") for i in range(3))
            for library in libraries:
                library.select("Role", route="narrator")
            with (
                patch.object(
                    voice_library, "_INDEX_READS", voice_library.OrderedDict()
                ),
                patch.object(voice_library, "_INDEX_READS_LIMIT", 2),
                patch.object(
                    VoiceLibrary,
                    "_decode_index",
                    autospec=True,
                    side_effect=VoiceLibrary._decode_index,
                ) as decode,
            ):
                first = libraries[0].read_snapshot()
                libraries[1].bindings()
                libraries[0].bindings()
                libraries[2].bindings()
                decode.reset_mock()
                libraries[0].bindings()
                decode.assert_not_called()
                libraries[1].bindings()
                decode.assert_called_once()
                self.assertEqual(first.binding("Role").route, "narrator")
            text_limit = sum(
                len(library.path.read_text(encoding="utf-8"))
                for library in libraries[:2]
            )
            with (
                patch.object(
                    voice_library, "_INDEX_READS", voice_library.OrderedDict()
                ),
                patch.object(voice_library, "_INDEX_READS_TEXT_LIMIT", text_limit),
                patch.object(
                    VoiceLibrary,
                    "_decode_index",
                    autospec=True,
                    side_effect=VoiceLibrary._decode_index,
                ) as decode,
            ):
                for library in libraries:
                    library.bindings()
                decode.reset_mock()
                libraries[0].bindings()
                decode.assert_called_once()
            with (
                patch.object(
                    voice_library, "_INDEX_READS", voice_library.OrderedDict()
                ),
                patch.object(voice_library, "_INDEX_READS_TEXT_LIMIT", 1),
                patch.object(
                    VoiceLibrary,
                    "_decode_index",
                    autospec=True,
                    side_effect=VoiceLibrary._decode_index,
                ) as decode,
            ):
                libraries[0].bindings()
                libraries[0].bindings()
                self.assertEqual(decode.call_count, 2)
                retained = libraries[0].read_snapshot()
                decode.reset_mock()
                self.assertIs(libraries[0].read_snapshot(retained), retained)
                decode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
