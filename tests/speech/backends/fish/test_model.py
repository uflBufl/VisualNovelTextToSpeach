import hashlib
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from vntts.asset_integrity import model_file_identity
from vntts.document_identity import sha256_file
from vntts.huggingface_assets import AssetProgress
from vntts.release_backends import FISH_4BIT_CHOICE
from vntts.settings import AppSettings
from vntts.speech.backends.fish.model import (
    CODEC_FILE,
    CODEC_REVISION,
    LICENSE_URL,
    MODEL_4BIT_IDENTITY,
    MODEL_4BIT_REPO,
    MODEL_4BIT_REVISION,
    MODEL_IDENTITY,
    MODEL_REPO,
    MODEL_REVISION,
    fish_assets_size,
    fish_load_directory,
    fish_model_directory,
    fish_model_identity,
)
from vntts.speech.backends.model_cache import asset_path
from vntts.speech.catalog import (
    configured_speech_ready,
    configured_speech_removable,
    prepare_configured_speech,
    speech_catalog_entries,
    speech_model_details,
    speech_model_throughput,
)
from vntts.speech.errors import TTSConfigurationError


class FishModelTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("sys.platform", "darwin"))
        self.enterContext(patch("platform.machine", return_value="arm64"))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.files = {
            "config.json": b"{}",
            "model.safetensors": b"model",
            "codec.safetensors": b"codec",
        }
        self.sizes = {name: len(data) for name, data in self.files.items()}
        self.enterContext(
            patch("vntts.speech.backends.fish.model.MODEL_FILES", self.sizes)
        )
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.model.MODEL_SHA256",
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

    def test_digest_reuse_requires_reliable_file_change_times(self):
        directory = self.model()
        weights = directory / "model.safetensors"
        for system, ctime, reusable in (
            ("nt", 123456789, False),
            ("posix", 123000000, False),
            ("posix", 123456789, True),
        ):
            weights.write_bytes(b"model")
            unchanged = model_file_identity(weights)._replace(inode=1, ctime_ns=ctime)
            with (
                self.subTest(system=system, ctime=ctime),
                patch("vntts.asset_integrity.os_name", system),
                patch(
                    "vntts.speech.backends.fish.model.model_file_identity",
                    side_effect=lambda path: (
                        unchanged if path == weights else model_file_identity(path)
                    ),
                ),
                patch("vntts.asset_integrity.sha256_file", wraps=sha256_file) as read,
            ):
                self.assertEqual(fish_model_directory(str(directory)), directory)
                read.reset_mock()
                if reusable:
                    self.assertEqual(fish_model_directory(str(directory)), directory)
                    self.assertNotIn(
                        weights, [call.args[0] for call in read.call_args_list]
                    )
                else:
                    weights.write_bytes(b"other")
                    with self.assertRaisesRegex(
                        TTSConfigurationError, "missing or damaged"
                    ):
                        fish_model_directory(str(directory))

    def test_default_model_is_local_only_and_unknown_remote_source_is_rejected(self):
        directory = self.model()
        with patch(
            "vntts.speech.catalog.cached_remote_model", return_value=directory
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
            patch("vntts.speech.catalog.hub_cache", return_value=cache),
            patch(
                "vntts.speech.backends.model_cache.cache_roots", return_value=(cache,)
            ),
            patch(
                "vntts.speech.backends.fish.model.model_file_sha256",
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
            patch("vntts.speech.catalog.hub_cache", return_value=caches[0]),
            patch("vntts.speech.backends.model_cache.cache_roots", return_value=caches),
        ):
            self.assertEqual(
                fish_assets_size().remaining_bytes, self.sizes["codec.safetensors"]
            )

    def test_catalogue_ready_requires_runtime_and_complete_model(self):
        with (
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            ),
            patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths") as runtime,
            patch("vntts.speech.catalog.fish_model_directory") as model,
        ):
            self.assertTrue(configured_speech_ready("fish-s2-pro"))
            model.assert_called_once_with(MODEL_REPO, verify=False)
            model.side_effect = TTSConfigurationError("weights missing")
            self.assertFalse(configured_speech_ready("fish-s2-pro"))
            model.side_effect = None
            runtime.side_effect = TTSConfigurationError("runtime missing")
            self.assertFalse(configured_speech_ready("fish-s2-pro"))

    def test_catalogue_preparation_explicitly_downloads_and_verifies_model(self):
        from threading import Event
        from unittest.mock import Mock

        cancelled, progress = Event(), Mock()
        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as runtime,
            patch("vntts.speech.catalog.hub_cache", return_value=self.root),
            patch("vntts.speech.catalog.prepare_fish_model") as download,
            patch("vntts.speech.catalog.fish_model_directory") as model,
            patch("vntts.speech.catalog.configured_speech_ready", return_value=True),
        ):
            prepare_configured_speech("fish-s2-pro", None, cancelled, progress)
            runtime.assert_called_once()
            self.assertEqual(runtime.call_args.args, ("fish-s2-pro",))
            download.assert_called_once_with(MODEL_REPO, self.root, cancelled, progress)
            model.assert_called_once_with(MODEL_REPO)
            download.reset_mock()
            prepare_configured_speech(
                "fish-s2-pro", MODEL_IDENTITY, cancelled, progress
            )
            download.assert_called_once_with(MODEL_REPO, self.root, cancelled, progress)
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
            "vntts.speech.catalog.packaged_speech_backend_available", return_value=True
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

    def test_catalogue_keeps_both_models_with_legacy_and_pinned_selections(self):
        old = AppSettings(
            speech_backend="fish-s2-pro",
            tts_model="stale-model",
            offline_speech_backend="fish-s2-pro",
            offline_tts_model=MODEL_4BIT_IDENTITY,
        )
        with patch(
            "vntts.speech.catalog.packaged_speech_backend_available", return_value=True
        ):
            entries = speech_catalog_entries(old)
        self.assertEqual(entries["fish-s2-pro"], ("Fish S2 Pro (8-bit)", MODEL_REPO))
        self.assertEqual(
            entries[FISH_4BIT_CHOICE], ("Fish S2 Pro (4-bit)", MODEL_4BIT_REPO)
        )
        details = speech_model_details("fish-s2-pro", MODEL_4BIT_REPO)
        self.assertIn("4.5 GB", details.size)
        self.assertIsNone(details.memory)
        self.assertIsNone(speech_model_throughput("fish-s2-pro", MODEL_4BIT_IDENTITY))


class FourBitFishInstallTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.files = {
            "model.safetensors": b"four-bit",
            "config.json": b'{"bits":4}',
            CODEC_FILE: b"converted MLX codec",
        }
        self.total = sum(map(len, self.files.values()))
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.model.MODEL_4BIT_FILES",
                {name: len(data) for name, data in self.files.items()},
            )
        )
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.model.MODEL_4BIT_SHA256",
                {
                    name: hashlib.sha256(data).hexdigest()
                    for name, data in self.files.items()
                },
            )
        )
        self.enterContext(
            patch("vntts.speech.catalog.hub_cache", return_value=self.cache)
        )
        self.enterContext(
            patch(
                "vntts.speech.backends.model_cache.cache_roots",
                return_value=(self.cache,),
            )
        )
        self.enterContext(
            patch("vntts.speech.runtime.installation.ensure_speech_runtime")
        )
        self.enterContext(
            patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths")
        )
        self.enterContext(
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            )
        )
        self.enterContext(patch("sys.platform", "darwin"))
        self.download = self.enterContext(
            patch(
                "vntts.model_download_worker.download_model_snapshot",
                side_effect=self.transfer,
            )
        )
        self.progress = []

    def transfer(
        self, repo, *, revision, cache_dir, progress, allow_patterns, **kwargs
    ):
        received = 0
        for name in allow_patterns:
            path = asset_path(cache_dir, (repo, revision, name))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.files[name])
            received += len(self.files[name])
            progress(AssetProgress("downloading", repo, reconstructed_bytes=received))

    def install(self):
        prepare_configured_speech(
            "fish-s2-pro", MODEL_4BIT_IDENTITY, Event(), self.progress.append
        )
        return fish_model_directory(MODEL_4BIT_REPO)

    def test_uses_only_mlx_codec_and_separate_weights_in_one_load_directory(self):
        model = self.install()
        self.assertEqual(
            [
                (
                    call.args[0],
                    call.kwargs["revision"],
                    set(call.kwargs["allow_patterns"]),
                )
                for call in self.download.call_args_list
            ],
            [
                (
                    MODEL_4BIT_REPO,
                    MODEL_4BIT_REVISION,
                    {"model.safetensors", "config.json"},
                ),
                (MODEL_REPO, CODEC_REVISION, {CODEC_FILE}),
            ],
        )
        self.assertFalse(configured_speech_ready("fish-s2-pro", MODEL_REPO))
        self.assertEqual(self.progress[-1].model_bytes, (self.total, self.total))
        self.assertEqual(fish_assets_size(MODEL_4BIT_IDENTITY).remaining_bytes, 0)
        self.assertFalse((model / CODEC_FILE).exists())
        with fish_load_directory(model) as view:
            self.assertEqual(
                {p.name: p.read_bytes() for p in view.iterdir()}, self.files
            )
        self.assertFalse(view.exists())
        self.assertTrue(model.is_dir())
        self.download.reset_mock()
        self.install()
        self.download.assert_not_called()

    def test_missing_codec_is_resumed_and_corrupt_codec_is_rejected(self):
        self.install()
        codec = asset_path(self.cache, (MODEL_REPO, CODEC_REVISION, CODEC_FILE))
        codec.unlink()
        self.assertFalse(configured_speech_ready("fish-s2-pro", MODEL_4BIT_REPO))
        self.assertEqual(
            fish_assets_size(MODEL_4BIT_REPO).remaining_bytes,
            len(self.files[CODEC_FILE]),
        )
        self.download.reset_mock()
        self.install()
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs["allow_patterns"], [CODEC_FILE])
        codec.write_bytes(b"X" * len(self.files[CODEC_FILE]))
        with self.assertRaisesRegex(TTSConfigurationError, "4-bit"):
            fish_model_directory(MODEL_4BIT_IDENTITY)
        self.download.reset_mock()
        self.install()
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs["allow_patterns"], [CODEC_FILE])
        self.assertTrue(self.download.call_args.kwargs["force_download"])

    def test_load_copies_files_when_symlinks_are_unavailable(self):
        model = self.install()
        with (
            patch.object(Path, "symlink_to", side_effect=OSError("unsupported")),
            fish_load_directory(model) as view,
        ):
            self.assertFalse((view / "config.json").samefile(model / "config.json"))
            self.assertEqual((view / CODEC_FILE).read_bytes(), self.files[CODEC_FILE])
        self.assertFalse(view.exists())

    def test_complete_local_copy_needs_no_download_or_temporary_view(self):
        local = self.cache / "local"
        local.mkdir()
        for name, data in self.files.items():
            (local / name).write_bytes(data)
        self.assertEqual(fish_model_identity(str(local)), MODEL_4BIT_IDENTITY)
        prepare_configured_speech(
            "fish-s2-pro", str(local), Event(), self.progress.append
        )
        self.download.assert_not_called()
        with fish_load_directory(fish_model_directory(str(local))) as view:
            self.assertEqual(view, local)


if __name__ == "__main__":
    unittest.main()
