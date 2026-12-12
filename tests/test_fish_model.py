import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vntts.fish_model import (
    LICENSE_URL,
    MODEL_IDENTITY,
    MODEL_REPO,
    MODEL_REVISION,
    fish_assets_size,
    fish_model_directory,
)
from vntts.services.tts_engine import TTSConfigurationError
from vntts.speech_catalog import (
    configured_speech_ready,
    configured_speech_removable,
    prepare_configured_speech,
    speech_catalog_entries,
    speech_model_details,
)


class FishModelTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.files = {
            "config.json": b"{}",
            "model.safetensors": b"model",
            "codec.safetensors": b"codec",
        }
        self.sizes = {name: len(data) for name, data in self.files.items()}
        self.enterContext(patch("vntts.fish_model.MODEL_FILES", self.sizes))
        self.enterContext(
            patch(
                "vntts.fish_model.MODEL_SHA256",
                {
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in self.files.items()
                },
            )
        )

    def model(self):
        directory = self.root / "weights"
        directory.mkdir()
        for name, data in self.files.items():
            (directory / name).write_bytes(data)
        return directory

    def test_local_model_requires_codec_and_rechecks_modified_weights(self):
        directory = self.model()
        self.assertEqual(fish_model_directory(str(directory)), directory)
        (directory / "model.safetensors").write_bytes(b"other")
        # A same-size edit must be caught after a successful cached hash.
        with self.assertRaises(TTSConfigurationError):
            fish_model_directory(str(directory))
        (directory / "model.safetensors").write_bytes(b"model")
        (directory / "codec.safetensors").unlink()
        with self.assertRaises(TTSConfigurationError):
            fish_model_directory(str(directory), verify=False)

    def test_default_model_is_local_only_and_unknown_remote_source_is_rejected(self):
        directory = self.model()
        with patch(
            "vntts.speech_catalog.cached_remote_model", return_value=directory
        ) as cached:
            self.assertEqual(fish_model_directory(), directory)
            cached.assert_called_once_with(MODEL_REPO)
            cached.reset_mock()
            self.assertEqual(fish_model_directory(MODEL_IDENTITY), directory)
            cached.assert_called_once_with(MODEL_REPO)
            cached.reset_mock()
            with self.assertRaises(TTSConfigurationError):
                fish_model_directory("another/fish-model")
            cached.assert_not_called()

    def test_size_counts_only_complete_pinned_files_without_hashing(self):
        cache = self.root / "hub"
        snapshot = (
            cache
            / f"models--{MODEL_REPO.replace('/', '--')}"
            / "snapshots"
            / MODEL_REVISION
        )
        snapshot.mkdir(parents=True)
        for name, data in self.files.items():
            (snapshot / name).write_bytes(data)
        (snapshot / "codec.safetensors").write_bytes(b"partial")
        with (
            patch("vntts.speech_catalog.hub_cache", return_value=cache),
            patch("vntts.pocket_model.cache_roots", return_value=(cache,)),
            patch(
                "vntts.fish_model._digest",
                side_effect=AssertionError("UI must not hash weights"),
            ),
        ):
            status = fish_assets_size()
        self.assertEqual(status.total_bytes, sum(self.sizes.values()))
        self.assertEqual(status.remaining_bytes, self.sizes["codec.safetensors"])
        self.assertEqual(status.cached_files, len(self.files) - 1)

    def test_split_snapshots_are_not_counted_as_one_complete_model(self):
        caches = self.root / "app-hub", self.root / "shared-hub"
        for cache, files in zip(
            caches,
            (("config.json", "model.safetensors"), ("codec.safetensors",)),
            strict=True,
        ):
            snapshot = (
                cache
                / f"models--{MODEL_REPO.replace('/', '--')}"
                / "snapshots"
                / MODEL_REVISION
            )
            snapshot.mkdir(parents=True)
            for name in files:
                (snapshot / name).write_bytes(self.files[name])
        with (
            patch("vntts.speech_catalog.hub_cache", return_value=caches[0]),
            patch("vntts.pocket_model.cache_roots", return_value=caches),
        ):
            self.assertEqual(
                fish_assets_size().remaining_bytes, self.sizes["codec.safetensors"]
            )

    def test_catalogue_ready_requires_runtime_and_complete_model(self):
        with (
            patch(
                "vntts.speech_catalog.packaged_speech_backend_available",
                return_value=True,
            ),
            patch("vntts.speech_worker.resolve_speech_runtime_paths") as runtime,
            patch("vntts.speech_catalog.fish_model_directory") as model,
            patch("vntts.speech_catalog.is_windows_x64", return_value=False) as windows,
        ):
            self.assertTrue(configured_speech_ready("fish-s2-pro"))
            model.assert_called_once_with(None, verify=False)
            windows.return_value = True
            runtime.return_value = self.root, self.root / "python.exe", self.root
            self.assertFalse(configured_speech_ready("fish-s2-pro"))
            include = self.root / "nvidia/cuda_runtime/include"
            include.mkdir(parents=True)
            for name in ("cuda_fp8.h", "cuda_fp8.hpp"):
                (include / name).touch()
            self.assertTrue(configured_speech_ready("fish-s2-pro"))
            runtime.side_effect = TTSConfigurationError("runtime missing")
            self.assertFalse(configured_speech_ready("fish-s2-pro"))

    def test_catalogue_preparation_explicitly_downloads_and_verifies_model(self):
        from threading import Event
        from unittest.mock import Mock

        cancelled, progress = Event(), Mock()
        with (
            patch("vntts.runtime_installation.ensure_speech_runtime") as runtime,
            patch("vntts.speech_catalog._prepare_remote") as download,
            patch("vntts.speech_catalog.fish_model_directory") as model,
            patch("vntts.speech_catalog.configured_speech_ready", return_value=True),
        ):
            prepare_configured_speech("fish-s2-pro", None, cancelled, progress)
            runtime.assert_called_once()
            self.assertEqual(runtime.call_args.args, ("fish-s2-pro",))
            download.assert_called_once_with(
                MODEL_REPO, cancelled, progress, whole_model=True
            )
            model.assert_called_once_with(MODEL_REPO)
            download.reset_mock()
            prepare_configured_speech(
                "fish-s2-pro", MODEL_IDENTITY, cancelled, progress
            )
            download.assert_called_once_with(
                MODEL_REPO, cancelled, progress, whole_model=True
            )
            download.reset_mock()
            prepare_configured_speech(
                "fish-s2-pro", "local-weights", cancelled, progress
            )
            download.assert_not_called()
            self.assertEqual(model.call_args.args, ("local-weights",))

    def test_catalogue_has_pinned_model_license_and_restricts_removal_to_owned_snapshot(
        self,
    ):
        with patch(
            "vntts.speech_catalog.packaged_speech_backend_available", return_value=True
        ):
            self.assertEqual(speech_catalog_entries()["fish-s2-pro"][1], MODEL_REPO)
        details = speech_model_details("fish-s2-pro", None)
        self.assertEqual(details.attribution, "Built with Fish Audio")
        self.assertEqual(details.license_url, LICENSE_URL)
        with patch(
            "vntts.model_catalog_assets.managed_model_removable", return_value=True
        ) as removable:
            self.assertTrue(configured_speech_removable("fish-s2-pro"))
            self.assertTrue(configured_speech_removable("fish-s2-pro", MODEL_IDENTITY))
            self.assertEqual(
                removable.call_args.kwargs["snapshots"], {(MODEL_REPO, MODEL_REVISION)}
            )
            self.assertFalse(
                configured_speech_removable("fish-s2-pro", "local-weights")
            )


if __name__ == "__main__":
    unittest.main()
