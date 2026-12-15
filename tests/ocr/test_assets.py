import shutil
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.model_assets import ModelAsset, ModelAssetManager
from vntts.ocr.assets import (
    _source_staging_directory,
    recognition_repair_hint,
    stage_recognition_assets,
)
from vntts.ocr.detection import (
    _DETECTOR_FILENAME,
    StoryTextModelRequired,
    cached_text_detection_models,
)
from vntts.ocr.sparse import _RECOGNIZER_FILENAME, cached_sparse_ocr_model


class PackagedRecognitionTest(unittest.TestCase):
    def test_source_build_stages_models_under_the_project_root(self):
        project = Path(__file__).resolve().parents[2]
        self.assertEqual(_source_staging_directory(), project / "build" / "ocr-assets")

    def test_release_stages_verified_models_for_a_clean_offline_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            build = root / "build"
            bundle = root / "bundle"
            profile = ModelAssetManager(root / "empty-profile")
            recognizer = root / "rapidocr" / "models" / "PP-OCRv6_rec_small.onnx"
            recognizer.parent.mkdir(parents=True)
            recognizer.write_bytes(b"recognizer")
            detector, sparse = (
                ModelAsset(
                    name,
                    (f"https://models.invalid/{filename}",),
                    sha256={filename: sha256(filename.encode()).hexdigest()},
                )
                for name, filename in (
                    ("rapidocr/test-det", _DETECTOR_FILENAME),
                    ("rapidocr/test-rec", _RECOGNIZER_FILENAME),
                )
            )
            manager = ModelAssetManager(build)
            for asset, filename in (
                (detector, _DETECTOR_FILENAME),
                (sparse, _RECOGNIZER_FILENAME),
            ):
                folder = manager.model_path(asset.name)
                folder.mkdir(parents=True)
                (folder / filename).write_bytes(filename.encode())
                manager.validate(asset.name, asset=asset)
            with (
                patch("vntts.ocr.detection._DETECTOR_ASSET", detector),
                patch("vntts.ocr.sparse._RECOGNIZER_ASSET", sparse),
                patch(
                    "vntts.ocr.detection._bundled_recognizer_path",
                    return_value=recognizer,
                ),
            ):
                for file, target in stage_recognition_assets(build):
                    dest = bundle / target
                    dest.mkdir(parents=True, exist_ok=True)
                    shutil.copy(file, dest)
                with (
                    patch(
                        "vntts.ocr.assets._source_staging_directory", return_value=build
                    ),
                    patch(
                        "vntts.model_assets.get_local_data_directory",
                        return_value=profile.storage_root,
                    ),
                    patch.object(
                        ModelAssetManager,
                        "download",
                        side_effect=AssertionError("unexpected download"),
                    ),
                ):
                    self.assertTrue(
                        cached_text_detection_models()[0].is_relative_to(build)
                    )
                    self.assertTrue(cached_sparse_ocr_model().is_relative_to(build))
                with (
                    patch("vntts.ocr.assets.get_bundle_root", return_value=bundle),
                    patch.object(
                        ModelAssetManager,
                        "download",
                        side_effect=AssertionError("network at runtime"),
                    ),
                ):
                    det, base = cached_text_detection_models(profile)
                    self.assertTrue(det.is_relative_to(bundle))
                    self.assertEqual(base, recognizer)
                    self.assertTrue(
                        cached_sparse_ocr_model(profile).is_relative_to(bundle)
                    )
                    det.write_bytes(b"broken")
                    with self.assertRaisesRegex(
                        StoryTextModelRequired, "Reinstall VNTTS"
                    ):
                        cached_text_detection_models(profile)
                    self.assertIn("Reinstall", recognition_repair_hint())
                self.assertFalse(profile.storage_root.exists())
