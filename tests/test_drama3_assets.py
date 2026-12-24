import hashlib
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from vntts.release_backends import FISH_DRAMA_CHOICE
from vntts.speech.backends.fish.model import (
    DRAMA_FILES,
    DRAMA_IDENTITY,
    DRAMA_LICENSE_URL,
    DRAMA_REPO,
    DRAMA_REVISION,
    MODEL_REPO,
    MODEL_REVISION,
    fish_assets_size,
    fish_load_directory,
    fish_model_bits,
    fish_model_directory,
    fish_model_identity,
    fish_runtime_source,
    is_fish_drama,
)
from vntts.speech.backends.model_cache import asset_path
from vntts.speech.catalog import (
    configured_speech_ready,
    configured_speech_removable,
    prepare_configured_speech,
    remove_configured_speech,
    speech_catalog_entries,
    speech_model_details,
    speech_model_throughput,
)
from vntts.speech.errors import TTSConfigurationError


class Drama3CatalogTest(unittest.TestCase):
    def test_selects_distinct_drama_sources_and_catalogue_metadata(self):
        with (
            patch("sys.platform", "darwin"),
            patch("platform.machine", return_value="arm64"),
        ):
            entries = speech_catalog_entries()
        self.assertEqual(
            entries[FISH_DRAMA_CHOICE], ("Fish Drama 3 (3-bit)", DRAMA_REPO)
        )
        self.assertEqual(entries["fish-s2-pro"][1], MODEL_REPO)
        for source in (FISH_DRAMA_CHOICE, DRAMA_REPO, DRAMA_IDENTITY):
            with self.subTest(source=source):
                self.assertTrue(is_fish_drama(source))
                self.assertEqual(fish_model_bits(source), 3)
                self.assertEqual(fish_model_identity(source), DRAMA_IDENTITY)
                self.assertIsNone(speech_model_throughput("fish-s2-pro", source))
        details = speech_model_details("fish-s2-pro", DRAMA_IDENTITY)
        self.assertEqual(details.license_url, DRAMA_LICENSE_URL)
        self.assertIn("Nav8ha", details.attribution)

        with (
            patch("sys.platform", "win32"),
            patch("platform.machine", return_value="AMD64"),
        ):
            self.assertNotIn(FISH_DRAMA_CHOICE, speech_catalog_entries())
            self.assertEqual(fish_runtime_source(DRAMA_IDENTITY), DRAMA_REPO)
            self.assertFalse(configured_speech_ready("fish-s2-pro", DRAMA_IDENTITY))
            with self.assertRaisesRegex(TTSConfigurationError, "Apple Silicon"):
                prepare_configured_speech(
                    "fish-s2-pro", DRAMA_IDENTITY, Event(), Mock()
                )


class Drama3AssetsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cache = self.root / "models" / "huggingface" / "hub"
        self.shared = self.root / "shared-hub"
        self.files = {name: name.encode() for name in DRAMA_FILES}
        self.sizes = {name: len(data) for name, data in self.files.items()}
        # Hub cache operations must see the host platform when importing dependencies.
        self.enterContext(
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            )
        )
        self.enterContext(
            patch("vntts.speech.backends.fish.model.DRAMA_FILES", self.sizes)
        )
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.model.DRAMA_SHA256",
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
                return_value=(self.cache, self.shared),
            )
        )
        for module in ("speech.catalog", "model_catalog_assets"):
            self.enterContext(
                patch(
                    f"vntts.{module}.get_local_data_directory", return_value=self.root
                )
            )
        self.enterContext(
            patch("vntts.speech.runtime.paths.resolve_speech_runtime_paths")
        )

    def snapshot(self, cache=None, *, source=DRAMA_REPO, revision=DRAMA_REVISION):
        return asset_path(cache or self.cache, (source, revision, "config.json")).parent

    def write_model(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (directory / name).write_bytes(data)

    def test_requires_full_pinned_files_in_one_cache_and_validates_checksums(self):
        managed, shared = self.snapshot(), self.snapshot(self.shared)
        for directory in (managed, shared):
            self.write_model(directory)
        shard = "model-00005.safetensors"
        (managed / shard).unlink()
        (shared / "NOTICE").unlink()

        self.assertFalse(configured_speech_ready("fish-s2-pro", DRAMA_REPO))
        self.assertEqual(
            fish_assets_size(DRAMA_IDENTITY).remaining_bytes, self.sizes["NOTICE"]
        )
        (shared / "NOTICE").write_bytes(self.files["NOTICE"])
        self.assertEqual(fish_model_directory(DRAMA_IDENTITY), shared)
        self.assertTrue(configured_speech_ready("fish-s2-pro", DRAMA_REPO))
        (shared / shard).write_bytes(b"!" * self.sizes[shard])
        with self.assertRaisesRegex(TTSConfigurationError, "Fish Drama 3"):
            fish_model_directory(DRAMA_IDENTITY)

    def test_local_copy_stages_verified_files_only(self):
        directory = self.root / "manual"
        self.write_model(directory)
        (directory / "extra.safetensors").write_bytes(b"unverified")
        self.assertEqual(fish_model_bits(str(directory)), 3)
        self.assertEqual(fish_model_identity(str(directory)), DRAMA_IDENTITY)
        self.assertEqual(fish_assets_size(str(directory)).remaining_bytes, 0)
        self.assertFalse(configured_speech_removable("fish-s2-pro", str(directory)))
        with fish_load_directory(fish_model_directory(str(directory))) as staged:
            self.assertEqual(
                {path.name: path.read_bytes() for path in staged.iterdir()}, self.files
            )
        self.assertFalse(staged.exists())

    def test_install_pins_drama_files_and_reuses_the_existing_download(self):
        def download(source, *, cache_dir, revision, allow_patterns, **kwargs):
            self.assertEqual(
                (source, revision, cache_dir), (DRAMA_REPO, DRAMA_REVISION, self.cache)
            )
            self.assertEqual(set(allow_patterns), self.files.keys())
            self.write_model(self.snapshot())

        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as runtime,
            patch(
                "vntts.model_download_worker.download_model_snapshot",
                side_effect=download,
            ) as worker,
        ):
            prepare_configured_speech("fish-s2-pro", FISH_DRAMA_CHOICE, Event(), Mock())
            runtime.assert_called_once()
            self.assertEqual(runtime.call_args.args, ("fish-s2-pro",))
            prepare_configured_speech("fish-s2-pro", DRAMA_IDENTITY, Event(), Mock())
            worker.assert_called_once()

    def test_explicit_reinstall_repairs_only_damaged_shards_and_resumes_missing(self):
        managed = self.snapshot()
        self.write_model(managed)
        shard = "model-00005.safetensors"
        (managed / shard).write_bytes(b"!" * self.sizes[shard])
        (managed / "NOTICE").unlink()

        def download(source, *, allow_patterns, force_download, cache_dir, **kwargs):
            self.assertEqual(source, DRAMA_REPO)
            self.assertEqual(cache_dir, self.cache)
            for name in allow_patterns:
                self.assertEqual(force_download, name == shard)
                (managed / name).write_bytes(self.files[name])

        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime"),
            patch(
                "vntts.model_download_worker.download_model_snapshot",
                side_effect=download,
            ) as worker,
        ):
            prepare_configured_speech("fish-s2-pro", DRAMA_REPO, Event(), Mock())
            self.assertCountEqual(
                [call.kwargs["allow_patterns"] for call in worker.call_args_list],
                [[shard], ["NOTICE"]],
            )
        self.assertEqual(fish_model_directory(DRAMA_REPO), managed)

    def test_explicit_install_reuses_verified_shared_model_without_copying(self):
        self.write_model(self.snapshot(self.shared))
        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime"),
            patch("vntts.model_download_worker.download_model_snapshot") as download,
        ):
            prepare_configured_speech("fish-s2-pro", DRAMA_REPO, Event(), Mock())
            download.assert_not_called()
        self.assertFalse(self.snapshot().exists())

    def test_removal_preserves_s2_pro_and_shared_drama_weights(self):
        managed, shared = self.snapshot(), self.snapshot(self.shared)
        s2 = self.snapshot(source=MODEL_REPO, revision=MODEL_REVISION)
        for directory in (managed, shared, s2):
            self.write_model(directory)
        self.assertTrue(configured_speech_removable("fish-s2-pro", DRAMA_IDENTITY))
        remove_configured_speech("fish-s2-pro", DRAMA_IDENTITY)
        self.assertFalse(managed.exists())
        self.assertTrue(s2.exists())
        self.assertEqual(fish_model_directory(DRAMA_REPO), shared)
        self.assertFalse(configured_speech_removable("fish-s2-pro", DRAMA_REPO))
