import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vntts.model_catalog_assets import (
    managed_model_removable,
    managed_snapshot_removal,
    remove_managed_model,
)
from vntts.qwen_backend import QWEN_MODEL, QWEN_REVISION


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

    def snapshot(self, repo=QWEN_MODEL, revision=QWEN_REVISION, blob="weight"):
        directory = self.cache / f"models--{repo.replace('/', '--')}"
        snapshot = directory / "snapshots" / revision
        snapshot.mkdir(parents=True)
        blobs = directory / "blobs"
        blobs.mkdir(exist_ok=True)
        target = blobs / blob
        target.write_bytes(b"model")
        (snapshot / "model.bin").symlink_to(target)
        return snapshot, target

    def test_display_eligibility_never_scans_the_hub_cache(self):
        self.snapshot()
        with patch(
            "vntts.model_catalog_assets.scan_cache_dir",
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

    def test_pocket_removal_includes_owned_cloning_but_preserves_external_copies(self):
        from vntts.pocket_model import (
            MODEL_REPO,
            MODEL_REVISION,
            PUBLIC_REPO,
            PUBLIC_REVISION,
        )

        gated, _ = self.snapshot(MODEL_REPO, MODEL_REVISION)
        public, _ = self.snapshot(PUBLIC_REPO, PUBLIC_REVISION)
        external = (
            self.local
            / "shared-hub"
            / f"models--{MODEL_REPO.replace('/', '--')}"
            / "snapshots"
            / MODEL_REVISION
        )
        external.mkdir(parents=True)
        user_weight = external / "model.safetensors"
        user_weight.write_bytes(b"user model")
        self.assertTrue(managed_model_removable("pocket-tts", self.cache))
        remove_managed_model("pocket-tts", self.cache)
        self.assertFalse(gated.exists())
        self.assertFalse(public.exists())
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
