import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from vntts.ocr.regions import DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.package_ocr_probe import probe_caption_ocr, probe_dialogue_ocr


class PackageOCRProbeTests(unittest.TestCase):
    def test_dialogue_checks_real_result_and_closes_worker(self):
        worker = Mock()
        worker.recognize.return_value = OCRResult(
            "Alice", "The package is ready.", 95, "sauvola", 1
        )
        with patch("vntts.package_ocr_probe.PersistentOCR", return_value=worker):
            self.assertEqual(probe_dialogue_ocr()["speaker"], "Alice")
        image = worker.recognize.call_args.args[0]
        self.assertIsNotNone(image.getbbox())
        self.assertIn("ocr_regions", worker.recognize.call_args.kwargs)
        worker.close.assert_called_once_with()

    def test_dialogue_rejects_wrong_text_or_speaker_and_low_confidence(self):
        for speaker, text, confidence in (
            ("Alice", "Wrong text", 95),
            ("Bob", "The package is ready.", 95),
            ("Alice", "The package is ready.", 10),
        ):
            with self.subTest(speaker=speaker, text=text, confidence=confidence):
                worker = Mock()
                worker.recognize.return_value = OCRResult(
                    speaker, text, confidence, "sauvola", 1
                )
                with patch(
                    "vntts.package_ocr_probe.PersistentOCR", return_value=worker
                ):
                    with self.assertRaisesRegex(RuntimeError, "expected text"):
                        probe_dialogue_ocr()
                worker.close.assert_called_once_with()

    def test_caption_resolves_default_assets_and_selects_recognized_text(self):
        worker = Mock()
        worker.detect.return_value = ScreenTextDetection(
            (TextLine(DialogRegion(0.1, 0.3, 0.6, 0.1), "The package is ready.", 95),)
        )
        paths = (Path("/bundle/det.onnx"), Path("/bundle/rec.onnx"))
        with (
            patch(
                "vntts.package_ocr_probe.cached_text_detection_models",
                return_value=paths,
            ) as cached,
            patch(
                "vntts.package_ocr_probe.get_bundle_root", return_value=Path("/bundle")
            ),
            patch(
                "vntts.package_ocr_probe.TextDetectionWorker", return_value=worker
            ) as factory,
        ):
            report = probe_caption_ocr()
        cached.assert_called_once_with()
        factory.assert_called_once_with(*paths)
        self.assertEqual(report["text"], "The package is ready.")
        self.assertEqual(report["profile"], "caption-ppocr")
        worker.close.assert_called_once_with()

    def test_caption_requires_detection_and_recognition(self):
        for lines in (
            (),
            (TextLine(DialogRegion(0.1, 0.3, 0.6, 0.1), "Wrong text", 95),),
        ):
            with self.subTest(lines=lines):
                worker = Mock()
                worker.detect.return_value = ScreenTextDetection(lines)
                with (
                    patch(
                        "vntts.package_ocr_probe.cached_text_detection_models",
                        return_value=(Path("det"), Path("rec")),
                    ),
                    patch("vntts.package_ocr_probe.get_bundle_root", return_value=None),
                    patch(
                        "vntts.package_ocr_probe.TextDetectionWorker",
                        return_value=worker,
                    ),
                ):
                    with self.assertRaises(RuntimeError):
                        probe_caption_ocr()
                worker.close.assert_called_once_with()

    def test_caption_rejects_external_assets_in_frozen_build(self):
        with (
            patch(
                "vntts.package_ocr_probe.cached_text_detection_models",
                return_value=(Path("/bundle/det"), Path("/outside/rec")),
            ),
            patch(
                "vntts.package_ocr_probe.get_bundle_root", return_value=Path("/bundle")
            ),
            patch("vntts.package_ocr_probe.TextDetectionWorker") as factory,
        ):
            with self.assertRaisesRegex(RuntimeError, "outside the frozen bundle"):
                probe_caption_ocr()
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
