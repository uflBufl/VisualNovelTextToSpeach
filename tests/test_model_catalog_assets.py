import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vntts.model_catalog_assets import (
    managed_model_removable,
    managed_snapshot_removal,
    remove_managed_model,
)
from vntts.speech.backends.qwen.model import QWEN_MODEL, QWEN_REVISION


class ModelCatalogAssetsTest(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.local = Path(temporary)
        self.cache = self.local / "models" / "huggingface" / "hub"
        self.enterContext(
            patch(
                "vntts.model_catalog_assets.get_local_data_directory",
                return_value=self.local,
            )
        )

    def snapshot(
        self,
        repo=QWEN_MODEL,
        revision=QWEN_REVISION,
        blob="weight",
        filename="model.bin",
    ):
        directory = self.cache / f"models--{repo.replace('/', '--')}"
        snapshot = directory / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        blobs = directory / "blobs"
        blobs.mkdir(exist_ok=True)
        target = blobs / blob
        target.write_bytes(b"model")
        path = snapshot / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(target, path.parent))
        return snapshot, target

    def test_zonos_removal_preserves_other_revisions_and_external_cache(self):
        from vntts.speech.backends.zonos.model import MODEL_REPO, MODEL_REVISION

        snapshot, _blob = self.snapshot(MODEL_REPO, MODEL_REVISION)
        retained, _shared = self.snapshot(MODEL_REPO, "f" * 40, blob="retained")
        external = self.local / "external-hub" / "model.gguf"
        external.parent.mkdir()
        external.write_bytes(b"user weights")
        self.assertTrue(managed_model_removable("zonos3-mini", self.cache))
        self.assertFalse(managed_model_removable("zonos3-mini", external.parent))
        remove_managed_model("zonos3-mini", self.cache)
        self.assertFalse(snapshot.exists())
        self.assertTrue(retained.exists())
        self.assertTrue(external.exists())

    def test_fish_removal_keeps_other_quantization_and_external_weights(self):
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_REPO,
            MODEL_REPO,
            fish_model_snapshots,
        )

        for selected, retained in (
            (MODEL_4BIT_REPO, MODEL_REPO),
            (MODEL_REPO, MODEL_4BIT_REPO),
        ):
            with self.subTest(model=selected):
                selected_snapshots = fish_model_snapshots(selected)
                retained_snapshots = fish_model_snapshots(retained)
                for source, revision in selected_snapshots | retained_snapshots:
                    directory = (
                        self.cache
                        / f"models--{source.replace('/', '--')}"
                        / "snapshots"
                        / revision
                    )
                    if not directory.exists():
                        self.snapshot(source, revision, blob=revision)
                self.assertTrue(
                    managed_model_removable(
                        "fish-s2-pro", self.cache, model_name=selected
                    )
                )
                remove_managed_model("fish-s2-pro", self.cache, model_name=selected)
                for source, revision in retained_snapshots - selected_snapshots:
                    directory = (
                        self.cache
                        / f"models--{source.replace('/', '--')}"
                        / "snapshots"
                        / revision
                    )
                    self.assertTrue(directory.is_dir())
                self.assertFalse(
                    managed_model_removable(
                        "fish-s2-pro", self.cache, model_name=selected
                    )
                )
        external = self.local / "external-fish"
        external.mkdir()
        (external / "model.safetensors").write_bytes(b"user weights")
        self.assertFalse(
            managed_model_removable("fish-s2-pro", self.cache, model_name=str(external))
        )
        self.assertTrue((external / "model.safetensors").exists())

    def test_display_eligibility_never_scans_the_hub_cache(self):
        self.snapshot()
        with patch(
            "huggingface_hub.scan_cache_dir",
            side_effect=AssertionError("Display must not scan"),
        ):
            self.assertTrue(managed_model_removable("qwen-tts", self.cache))
            self.assertFalse(managed_model_removable("pocket-tts", self.cache))
            self.assertFalse(
                managed_model_removable("qwen-tts", self.local / "shared-hub")
            )

    def test_display_eligibility_rejects_aliased_revision_directory(self):
        directory = (
            self.cache
            / f"models--{QWEN_MODEL.replace('/', '--')}"
            / "snapshots"
            / QWEN_REVISION
        )
        directory.parent.mkdir(parents=True)
        external = self.local / "user-snapshot"
        external.mkdir()
        directory.symlink_to(external, target_is_directory=True)
        self.assertFalse(managed_model_removable("qwen-tts", self.cache))
        self.assertIsNone(managed_snapshot_removal("qwen-tts", self.cache))

    def test_pocket_removal_preserves_other_variant_shared_files_and_external_cache(
        self,
    ):
        from vntts.speech.backends.model_cache import asset_path
        from vntts.speech.backends.pocket.model import (
            POCKET_18M_MODEL,
            POCKET_DEFAULT_MODEL,
            model_assets,
            public_model_assets,
        )

        for selected, retained in (
            (POCKET_DEFAULT_MODEL, POCKET_18M_MODEL),
            (POCKET_18M_MODEL, POCKET_DEFAULT_MODEL),
        ):
            with self.subTest(model=selected):
                selected_assets = set(
                    (*model_assets(selected), *public_model_assets(selected))
                )
                retained_assets = set(
                    (*model_assets(retained), *public_model_assets(retained))
                )
                for index, asset in enumerate(
                    sorted(selected_assets | retained_assets)
                ):
                    repo, revision, filename = asset
                    path = asset_path(self.cache, asset)
                    if not path.exists():
                        self.snapshot(
                            repo, revision, blob=f"asset-{index}", filename=filename
                        )
                repo, revision, filename = public_model_assets(selected)[0]
                selected_path = asset_path(self.cache, (repo, revision, filename))
                shared_blob = selected_path.parent / selected_path.readlink()
                shared_file = selected_path.parents[2] / "shared-file.bin"
                shared_file.symlink_to(os.path.relpath(shared_blob, shared_file.parent))
                external = self.local / "shared-hub" / selected / "model.safetensors"
                external.parent.mkdir(parents=True, exist_ok=True)
                external.write_bytes(b"user model")
                with patch(
                    "huggingface_hub.scan_cache_dir",
                    side_effect=AssertionError("Display must not scan"),
                ):
                    self.assertTrue(
                        managed_model_removable(
                            "pocket-tts", self.cache, model_name=selected
                        )
                    )
                remove_managed_model("pocket-tts", self.cache, model_name=selected)
                self.assertTrue(
                    all(not asset_path(self.cache, a).exists() for a in selected_assets)
                )
                self.assertTrue(
                    all(asset_path(self.cache, a).exists() for a in retained_assets)
                )
                self.assertTrue(shared_file.exists())
                self.assertTrue(shared_blob.exists())
                self.assertTrue(external.exists())
                self.assertFalse(
                    managed_model_removable(
                        "pocket-tts", self.cache, model_name=selected
                    )
                )
                shared_file.unlink()

    def test_pocket_removal_rejects_an_aliased_language_directory(self):
        from vntts.speech.backends.pocket.model import model_assets

        repo, revision, _filename = model_assets()[0]
        snapshot, _blob = self.snapshot(repo, revision)
        language = snapshot / "languages" / "english"
        language.parent.mkdir()
        external = self.local / "external-language"
        external.mkdir()
        user_weight = external / "model.safetensors"
        user_weight.write_bytes(b"user-owned")
        language.symlink_to(external, target_is_directory=True)
        self.assertFalse(managed_model_removable("pocket-tts", self.cache))
        self.assertIsNone(managed_snapshot_removal("pocket-tts", self.cache))
        self.assertTrue(user_weight.exists())

    def test_removal_preserves_other_revisions_and_shared_blobs(self):
        selected, blob = self.snapshot()
        other, _ = self.snapshot(revision="a" * 40)
        unrelated, _ = self.snapshot(repo="other/model")
        remove_managed_model("qwen-tts", self.cache)
        self.assertFalse(selected.exists())
        self.assertTrue(blob.exists())
        self.assertTrue(other.exists())
        self.assertTrue(unrelated.exists())

    def test_shared_cache_is_never_removed(self):
        self.snapshot()
        self.assertIsNone(
            managed_snapshot_removal("qwen-tts", self.local / "shared-cache")
        )
        with self.assertRaises(ValueError):
            remove_managed_model("qwen-tts", self.local / "shared-cache")

    def test_snapshot_with_blob_outside_cache_is_never_removed(self):
        snapshot, blob = self.snapshot()
        outside = self.local / "user-model"
        outside.write_bytes(b"user-owned")
        (snapshot / "model.bin").unlink()
        (snapshot / "model.bin").symlink_to(outside)
        self.assertIsNone(managed_snapshot_removal("qwen-tts", self.cache))
        self.assertTrue(outside.exists())
        self.assertTrue(blob.exists())

    def test_aliased_managed_cache_is_never_removed(self):
        actual = self.local / "shared-cache"
        actual.mkdir()
        self.cache.parent.mkdir(parents=True)
        self.cache.symlink_to(actual, target_is_directory=True)
        self.assertIsNone(managed_snapshot_removal("qwen-tts", self.cache))
