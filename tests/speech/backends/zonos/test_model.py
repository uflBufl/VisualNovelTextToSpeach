import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from vntts.asset_integrity import model_file_identity
from vntts.huggingface_assets import AssetProgress
from vntts.speech.backends.zonos.model import (
    MODEL_REPO,
    MODEL_REVISION,
    zonos_assets_size,
    zonos_files_match_record,
    zonos_model_files,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.runtime.preparation import RuntimePreparationCancelled


class ZonosModelTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.managed, self.shared = root / "managed", root / "shared"
        self.enterContext(
            patch(
                "vntts.speech.backends.zonos.model.cache_roots",
                return_value=(self.managed, self.shared),
            )
        )
        self.weights = {
            "gguf/backbone-ptq.gguf": b"backbone",
            "gguf/spk-encoder.gguf": b"speaker",
            "gguf/zac-keep2.gguf": b"codec",
        }
        self.enterContext(
            patch(
                "vntts.speech.backends.zonos.model.MODEL_FILES",
                tuple(
                    (name, sha256(data).hexdigest(), len(data))
                    for name, data in self.weights.items()
                ),
            )
        )

    def put(self, name, cache=None, data=None):
        path = (
            (cache or self.shared)
            / f"models--{MODEL_REPO.replace('/', '--')}"
            / "snapshots"
            / MODEL_REVISION
            / name
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.weights[name] if data is None else data)
        return path

    def test_reuses_verified_generic_cache_without_a_transfer_or_copy(self):
        for name in self.weights:
            self.put(name)
        with patch("vntts.model_download_worker.download_model_snapshot") as transfer:
            files = zonos_model_files(allow_download=True)
        transfer.assert_not_called()
        self.assertEqual(set(files), {Path(name).name for name in self.weights})
        self.assertTrue(
            all(path.is_relative_to(self.shared) for path in files.values())
        )
        self.assertFalse(self.managed.exists())
        size = zonos_assets_size()
        self.assertEqual(size.remaining_bytes, 0)
        self.assertEqual(size.cached_files, size.total_files)

    def test_same_size_corruption_and_removal_invalidate_previous_admission(self):
        for name in self.weights:
            self.put(name)
        files = zonos_model_files()
        corrupted = files["backbone-ptq.gguf"]
        corrupted.write_bytes(b"corrupt!")
        with patch("vntts.model_download_worker.download_model_snapshot") as transfer:
            with self.assertRaisesRegex(TTSConfigurationError, "missing or damaged"):
                zonos_model_files()
        transfer.assert_not_called()
        self.assertEqual(zonos_assets_size().remaining_bytes, len(b"backbone"))
        self.put("gguf/backbone-ptq.gguf")
        self.assertTrue(zonos_model_files())
        files["spk-encoder.gguf"].unlink()
        with self.assertRaises(TTSConfigurationError):
            zonos_model_files()

    @patch("vntts.asset_integrity.os_name", "nt")
    def test_windows_rechecks_weights_when_file_metadata_is_unchanged(self):
        paths = {name: self.put(name) for name in self.weights}
        path = paths["gguf/backbone-ptq.gguf"]
        unchanged = model_file_identity(path)
        with patch(
            "vntts.speech.backends.zonos.model.model_file_identity",
            side_effect=lambda candidate: (
                unchanged if candidate == path else model_file_identity(candidate)
            ),
        ):
            verified = {}
            self.assertTrue(zonos_model_files(verified=verified))
            path.write_bytes(b"corrupt!")
            with self.assertRaisesRegex(TTSConfigurationError, "missing or damaged"):
                zonos_model_files()
            self.assertFalse(zonos_files_match_record(verified))
            self.put("gguf/backbone-ptq.gguf")
            self.assertTrue(zonos_model_files())

    @patch("vntts.asset_integrity.os_name", "posix")
    def test_chooser_admits_only_previously_verified_unchanged_files_without_hashing(
        self,
    ):
        for name in self.weights:
            self.put(name)
        verified = {}
        self.assertFalse(zonos_files_match_record(verified))

        def precise_identity(path):
            return model_file_identity(path)._replace(ctime_ns=123456789)

        with patch(
            "vntts.speech.backends.zonos.model.model_file_identity",
            side_effect=precise_identity,
        ):
            files = zonos_model_files(verified=verified)
            with patch(
                "vntts.speech.backends.zonos.model.model_file_sha256",
                side_effect=AssertionError("UI read weights"),
            ):
                self.assertTrue(zonos_files_match_record(verified))
                path = files["backbone-ptq.gguf"]
                original_mtime = path.stat().st_mtime
                path.write_bytes(b"corrupt!")
                os.utime(path, (original_mtime, original_mtime - 10))
                self.assertFalse(zonos_files_match_record(verified))

    def test_explicit_download_fetches_only_missing_or_damaged_files(self):
        self.put("gguf/spk-encoder.gguf")
        self.put("gguf/backbone-ptq.gguf", self.managed, b"corrupt!")
        progress = Mock()
        cancellation = Event()

        def download(source, **options):
            self.assertEqual(source, MODEL_REPO)
            self.assertEqual(options["revision"], MODEL_REVISION)
            self.assertEqual(options["cache_dir"], self.managed)
            self.assertIs(options["cancelled"], cancellation)
            self.assertEqual(
                options["allow_patterns"],
                ["gguf/backbone-ptq.gguf"]
                if options["force_download"]
                else ["gguf/zac-keep2.gguf"],
            )
            options["progress"](
                AssetProgress(
                    "downloading", "Model", completed_bytes=1, reconstructed_bytes=1
                )
            )
            for name in options["allow_patterns"]:
                self.put(name, self.managed)

        with patch(
            "vntts.model_download_worker.download_model_snapshot", side_effect=download
        ):
            files = zonos_model_files(
                allow_download=True, cancellation=cancellation, progress=progress
            )
        self.assertTrue(files["spk-encoder.gguf"].is_relative_to(self.shared))
        self.assertTrue(files["backbone-ptq.gguf"].is_relative_to(self.managed))
        self.assertEqual(progress.call_count, 2)
        self.assertIsNotNone(progress.call_args.args[0].model_bytes)

    def test_failed_transfer_is_not_admitted(self):
        with patch("vntts.model_download_worker.download_model_snapshot"):
            with self.assertRaisesRegex(TTSConfigurationError, "verification failed"):
                zonos_model_files(allow_download=True)

    def test_cancellation_prevents_hashing_or_transfer(self):
        with patch("vntts.speech.backends.zonos.model._cached_files") as local:
            with self.assertRaises(RuntimePreparationCancelled):
                zonos_model_files(allow_download=True, cancellation=lambda: True)
        local.assert_not_called()
