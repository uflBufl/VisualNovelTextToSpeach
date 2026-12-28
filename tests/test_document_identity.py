import hashlib
import json
import os
import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.pregeneration.job_fixtures import clean_wav_bytes
from tests.symlink_support import symlink_or_skip
from vntts import (
    asset_integrity,
    document_identity,
    model_assets,
    voice_packs,
)
from vntts.authoring import bulk_generation, publication
from vntts.authoring.generation_lease import GenerationLease
from vntts.speech import cache as speech_cache
from vntts.speech import managed_model_installation as managed
from vntts.voices import CharacterVoiceRegistry


class ChecksumAdmissionTest(unittest.TestCase):
    def test_regular_file_hash_and_missing_file_error_contract(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            for payload in (b"", b"verified" * 100000):
                path.write_bytes(payload)
                expected = hashlib.sha256(payload).hexdigest()
                self.assertEqual(document_identity.file_sha256(path), expected)
                self.assertEqual(document_identity.file_sha256(str(path)), expected)
                self.assertEqual(document_identity.sha256_file(path), expected)
                self.assertEqual(path.read_bytes(), payload)
            path.unlink()
            for error_type in (ValueError, RuntimeError, OSError):
                with self.subTest(error_type=error_type):
                    with self.assertRaises(error_type) as raised:
                        document_identity.file_sha256(path, error_type=error_type)
                    self.assertIsInstance(raised.exception.__cause__, FileNotFoundError)

    def test_raw_hash_retains_chunk_contract_and_follows_regular_file_aliases(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            payload = b"verified chunks" * 100
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            for chunk_size in (1, 7, 1024 * 1024):
                with self.subTest(chunk_size=chunk_size):
                    self.assertEqual(
                        document_identity.sha256_file(path, chunk_size=chunk_size),
                        expected,
                    )
            self.assertEqual(document_identity.sha256_file(str(path)), expected)
            link = path.with_name("alias")
            symlink_or_skip(link, path)
            self.assertEqual(document_identity.sha256_file(link), expected)
            self.assertEqual(path.read_bytes(), payload)

    def test_raw_hash_rejects_invalid_chunk_size_before_acquisition(self):
        with patch.object(document_identity, "open_regular_binary") as acquire:
            for chunk_size in (0, -1):
                with self.subTest(chunk_size=chunk_size):
                    with self.assertRaisesRegex(
                        ValueError, "chunk_size must be positive"
                    ):
                        document_identity.sha256_file("absent", chunk_size=chunk_size)
            acquire.assert_not_called()

    def test_raw_hash_preserves_filesystem_exception_and_domain_cause(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "absent"
            with self.assertRaises(FileNotFoundError) as missing:
                document_identity.sha256_file(path)
            self.assertEqual(missing.exception.filename, str(path))
            self.assertIsNone(missing.exception.__cause__)
            denied = PermissionError(13, "denied", str(path))
            with patch("vntts.path_safety.os.open", side_effect=denied):
                with self.assertRaises(PermissionError) as raw:
                    document_identity.sha256_file(path)
                self.assertIs(raw.exception, denied)
                self.assertIsNone(raw.exception.__cause__)
                with self.assertRaises(ValueError) as translated:
                    document_identity.file_sha256(path)
                self.assertIs(translated.exception.__cause__, denied)

    def _assert_fifo_admission(self, path, invoke, error_type):
        payload = path.read_bytes()
        native_open, native_path_open = os.open, Path.open
        original_admit = document_identity.open_regular_binary
        descriptors = []
        acquiring_target = False

        def admit(candidate):
            nonlocal acquiring_target
            if Path(candidate) == path:
                acquiring_target = True
            return original_admit(candidate)

        def swap_and_open(candidate, flags, mode=0o777, *, dir_fd=None):
            if acquiring_target and Path(candidate) == path:
                self.assertTrue(flags & os.O_NONBLOCK)
                path.unlink()
                os.mkfifo(path)
            descriptor = native_open(candidate, flags, mode, dir_fd=dir_fd)
            if acquiring_target and Path(candidate) == path:
                descriptors.append(descriptor)
            return descriptor

        def reject_plain_open(candidate, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if Path(candidate) == path and "b" in mode:
                self.fail("verified hashing must not use blocking Path.open")
            return native_path_open(candidate, *args, **kwargs)

        try:
            with (
                patch.object(
                    document_identity, "open_regular_binary", side_effect=admit
                ),
                patch("vntts.path_safety.os.open", side_effect=swap_and_open),
                patch.object(Path, "open", reject_plain_open),
            ):
                if error_type is None:
                    self.assertEqual(invoke(), str(path))
                else:
                    with self.assertRaisesRegex(error_type, "regular file"):
                        invoke()
            self.assertEqual(len(descriptors), 1)
            with self.assertRaises(OSError):
                os.fstat(descriptors[0])
        finally:
            path.unlink(missing_ok=True)
            path.write_bytes(payload)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_successor_snapshot_acquisition_refuses_publication_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base = root / "base"
            output = base / "generated-audio"
            output.mkdir(parents=True)
            path = base / "workspace.json"
            path.write_bytes(b"original authority")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            staging = root / "staging"
            staging.mkdir()
            (staging / "result").write_bytes(b"successor")
            destination = root / "published"
            publish = partial(
                publication.publish_single_base_successor,
                staging,
                destination,
                base,
                "0" * 64,
                [(path, digest)],
                label="Test",
                publish_label="test",
                error_type=ValueError,
            )
            with (
                patch.object(GenerationLease, "mark_committed") as commit,
                patch.object(publication, "rename_directory_no_replace") as rename,
            ):
                self._assert_fifo_admission(path, publish, OSError)
                commit.assert_not_called()
                rename.assert_not_called()
            self.assertEqual(path.read_bytes(), b"original authority")
            self.assertTrue(staging.is_dir())
            self.assertFalse(destination.exists())
            self.assertFalse((output / ".generation-lease.json").exists())
            publish()
            self.assertFalse(staging.exists())
            self.assertEqual((destination / "result").read_bytes(), b"successor")
            self.assertEqual(path.read_bytes(), b"original authority")
            self.assertFalse((output / ".generation-lease.json").exists())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_generation_control_hash_and_inventory_refuse_swaps_and_recover(self):
        for owner in ("file", "tree", "inventory"):
            with self.subTest(owner=owner), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                path = root / "model.bin"
                path.write_bytes(b"control")
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if owner == "file":
                    invoke = partial(bulk_generation.sha256_control_path, path)
                    expected = digest
                elif owner == "tree":
                    invoke = partial(bulk_generation.sha256_control_path, root)
                    name = path.name.encode("utf-8")
                    expected = hashlib.sha256(
                        len(name).to_bytes(8, "big") + name + bytes.fromhex(digest)
                    ).hexdigest()
                else:
                    invoke = partial(bulk_generation._control_directory_files, root)
                    expected = [{"path": path.name, "sha256": digest}]
                self._assert_fifo_admission(
                    path, invoke, bulk_generation.BulkGenerationError
                )
                self.assertEqual(invoke(), expected)

    def test_generation_control_tree_retains_empty_unicode_and_inventory_framing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            self.assertEqual(
                bulk_generation.sha256_control_path(root), hashlib.sha256().hexdigest()
            )
            empty_digest = hashlib.sha256().hexdigest()
            empty = bulk_generation.snapshot_generation_control_files(
                {"model": (root, empty_digest)}
            )[0]
            self.assertEqual(empty["kind"], "directory")
            self.assertEqual(empty["sha256"], empty_digest)
            self.assertEqual(empty["files"], [])
            (root / "nested").mkdir()
            entries = {"config.json": b"{}", "nested/weights-é.bin": b"weights"}
            expected = hashlib.sha256()
            records = []
            for name, payload in entries.items():
                path = root / name
                path.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                encoded = name.encode("utf-8")
                expected.update(len(encoded).to_bytes(8, "big"))
                expected.update(encoded)
                expected.update(bytes.fromhex(digest))
                records.append({"path": name, "sha256": digest})
            self.assertEqual(
                bulk_generation.sha256_control_path(root), expected.hexdigest()
            )
            self.assertEqual(managed.model_tree_sha256(root), expected.hexdigest())
            with (
                patch.object(bulk_generation, "can_reuse_stat", return_value=True),
                patch.object(
                    bulk_generation, "file_sha256", wraps=bulk_generation.file_sha256
                ) as read_file,
            ):
                control = bulk_generation.snapshot_generation_control_files(
                    {"model": (root, expected.hexdigest())}
                )[0]
            self.assertEqual(
                [call.args[0] for call in read_file.call_args_list],
                [root / name for name in entries],
            )
            self.assertEqual(control["files"], records)
            self.assertEqual(control["sha256"], expected.hexdigest())
            self.assertEqual(control["kind"], "directory")

    def test_generation_control_snapshot_refuses_tree_membership_changes(self):
        for change in ("add", "remove"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                weights = root / "weights.bin"
                weights.write_bytes(b"weights")

                def hash_and_change(path, *, error_type):
                    digest = document_identity.file_sha256(path, error_type=error_type)
                    if change == "add":
                        (root / "added.bin").write_bytes(b"new")
                    else:
                        weights.unlink()
                    return digest

                with (
                    patch.object(bulk_generation, "can_reuse_stat", return_value=True),
                    patch.object(
                        bulk_generation, "file_sha256", side_effect=hash_and_change
                    ),
                    self.assertRaisesRegex(
                        bulk_generation.BulkGenerationSourceChangedError,
                        "changed while it was inventoried",
                    ),
                ):
                    bulk_generation.snapshot_generation_control_files({"model": root})

    def test_generation_control_snapshot_compares_bytes_with_unreliable_ctime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            weights = root / "weights.bin"
            weights.write_bytes(b"AAAA")
            stat_before = weights.stat()

            def hash_and_change(path, *, error_type):
                digest = document_identity.file_sha256(path, error_type=error_type)
                weights.write_bytes(b"BBBB")
                os.utime(weights, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
                return digest

            with (
                patch.object(bulk_generation, "can_reuse_stat", return_value=False),
                patch.object(
                    bulk_generation, "file_sha256", side_effect=hash_and_change
                ) as read_file,
                self.assertRaisesRegex(
                    bulk_generation.BulkGenerationSourceChangedError,
                    "weights.bin changed while it was inventoried",
                ),
            ):
                bulk_generation.snapshot_generation_control_files({"model": root})
            self.assertEqual(
                [call.args[0] for call in read_file.call_args_list], [weights, weights]
            )

    def test_generation_control_symlinks_to_regular_files_remain_supported(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            target = root / "weights.bin"
            target.write_bytes(b"weights")
            model = root / "model"
            model.mkdir()
            link = model / "linked.bin"
            symlink_or_skip(link, target)
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            name = link.name.encode("utf-8")
            expected = hashlib.sha256(
                len(name).to_bytes(8, "big") + name + bytes.fromhex(digest)
            ).hexdigest()
            self.assertEqual(bulk_generation.sha256_control_path(link), digest)
            self.assertEqual(bulk_generation.sha256_control_path(model), expected)
            self.assertEqual(
                bulk_generation._control_directory_files(model),
                [{"path": link.name, "sha256": digest}],
            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_shared_and_binary_integrity_hashes_reject_swaps_and_recover(self):
        for owner in (
            "shared",
            "raw shared",
            "model asset",
            "managed file",
            "managed tree",
            "source identity",
        ):
            with self.subTest(owner=owner), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                path = root / "model.bin"
                payload = b"verified binary"
                path.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                model = managed.ManagedModelFiles(
                    "test",
                    "repo",
                    "rev",
                    (path.name,),
                    file_sha256s={path.name: digest},
                )
                if owner in {"shared", "raw shared"}:
                    checksum, error_type = {
                        "shared": (document_identity.file_sha256, ValueError),
                        "raw shared": (document_identity.sha256_file, OSError),
                    }[owner]
                    invoke = partial(checksum, path)
                elif owner == "model asset":
                    manager = model_assets.ModelAssetManager(root / "models")
                    invoke = partial(
                        manager._validate_model_file,
                        path,
                        path.name,
                        {"size": len(payload), "sha256": digest},
                    )
                    error_type = asset_integrity.ModelIntegrityError
                elif owner == "managed file":
                    invoke = partial(managed._verify, root, model)
                    error_type = OSError
                elif owner == "managed tree":
                    invoke = partial(managed.model_tree_sha256, root)
                    error_type = OSError
                else:
                    speech_cache._file_content_identity.cache_clear()
                    self.addCleanup(speech_cache._file_content_identity.cache_clear)
                    invoke = partial(speech_cache._source_identity, path)
                    error_type = None
                self._assert_fifo_admission(path, invoke, error_type)
                result = invoke()
                if owner in {"shared", "raw shared"}:
                    self.assertEqual(result, digest)
                elif owner == "source identity":
                    self.assertEqual(result, f"sha256:{digest}:{len(payload)}")
                elif owner == "managed file":
                    self.assertEqual(result, (None, None, {path.name: digest}))
                elif owner == "managed tree":
                    name = path.name.encode()
                    expected = hashlib.sha256(
                        len(name).to_bytes(8, "big") + name + bytes.fromhex(digest)
                    ).hexdigest()
                    self.assertEqual(result, expected)
                else:
                    self.assertIsNone(result)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_model_adoption_rejects_hash_swap_before_manifest_publication(self):
        with TemporaryDirectory() as directory:
            manager = model_assets.ModelAssetManager(
                Path(directory).resolve() / "models"
            )
            asset = model_assets.ModelAsset(
                "test", ("https://models.invalid/model.bin",)
            )
            model = manager.model_path(asset.name)
            model.mkdir(parents=True)
            path = model / "model.bin"
            payload = b"adopted model"
            path.write_bytes(payload)
            invoke = partial(manager.validate, asset.name, asset=asset)
            self._assert_fifo_admission(
                path, invoke, asset_integrity.ModelIntegrityError
            )
            manifest = model / asset_integrity.asset_manifest_name
            self.assertFalse(manifest.exists())
            self.assertEqual(invoke(), model)
            self.assertEqual(
                json.loads(manifest.read_bytes()),
                {
                    "version": 1,
                    "model": asset.name,
                    "files": {
                        path.name: {
                            "size": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    },
                },
            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_voice_checksum_writing_preserves_prior_manifest_on_hash_refusal(self):
        for target in ("manifest", "retained reference"):
            with self.subTest(target=target), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                source = root / "source.wav"
                source.write_bytes(clean_wav_bytes())
                manager = voice_packs.VoicePackManager(root / "packs")
                manifest = manager.import_voice("Ada", [source])
                pack = manifest.parent
                registry = CharacterVoiceRegistry.from_file(manifest)
                reference = registry.unique_voices()[0].references[0]
                checksum = pack / asset_integrity.asset_manifest_name
                previous = checksum.read_bytes()
                path = manifest if target == "manifest" else reference
                invoke = partial(
                    manager._write_voice_checksums, pack, manifest, registry
                )
                self._assert_fifo_admission(
                    path, invoke, asset_integrity.ModelIntegrityError
                )
                self.assertEqual(checksum.read_bytes(), previous)
                invoke()
                self.assertEqual(
                    json.loads(checksum.read_bytes()), json.loads(previous)
                )
                self.assertEqual(manager.validate(manifest), manifest)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_voice_pack_manifest_and_reference_hashes_reject_swaps_and_recover(self):
        for target in ("manifest", "reference"):
            with self.subTest(target=target), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                source = root / "source.wav"
                source.write_bytes(clean_wav_bytes())
                manager = voice_packs.VoicePackManager(root / "packs")
                manifest = manager.import_voice("Ada", [source])
                reference = next((manifest.parent / "references").iterdir())
                path = manifest if target == "manifest" else reference
                invoke = partial(manager.validate, manifest)
                self._assert_fifo_admission(
                    path, invoke, asset_integrity.ModelIntegrityError
                )
                self.assertEqual(invoke(), manifest)
