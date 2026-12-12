import os
import time
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QPoint, QSize  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

from vntts.calibration import CalibrationReviewDialog  # noqa: E402
from vntts.dialog_capture import ShortDialogueModelRequired  # noqa: E402
from vntts.ocr import OCRResult  # noqa: E402
from vntts.text_detection import StoryTextModelRequired  # noqa: E402


class CalibrationReviewPreviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.application.processEvents()
            if predicate():
                return
            QTest.qWait(5)
        self.fail("Timed out waiting for calibration layout")

    def review(self, image, **kwargs):
        dialog = CalibrationReviewDialog(
            image,
            recognizer=lambda _image: OCRResult("Name", "A line.", 95, "gray", 1),
            **kwargs,
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        return dialog

    @staticmethod
    def fills_width(preview):
        pixmap = preview.pixmap()
        return (
            pixmap is not None
            and abs(pixmap.width() / pixmap.devicePixelRatio() - preview.width()) <= 1
        )

    def test_first_dialogue_and_story_capture_use_width_without_enlarging_dialog(self):
        for story_area, image_size in ((False, (1200, 360)), (True, (1920, 1080))):
            with self.subTest(story_area=story_area):
                dialog = self.review(
                    Image.new("RGB", image_size), story_area=story_area
                )
                original_size = QSize(760, 560 if story_area else 380)
                for width, height in (
                    (760, original_size.height()),
                    (980, 700),
                    (600, 320),
                    (760, original_size.height()),
                ):
                    dialog.resize(width, height)
                    self.wait_for(lambda: self.fills_width(dialog.preview))
                    for _ in range(5):
                        self.application.processEvents()
                    self.assertEqual(dialog.size(), QSize(width, height))
                    self.assertGreater(dialog.preview.pixmap().width(), 500)
                    self.assertAlmostEqual(
                        dialog.preview.height() / dialog.preview.width(),
                        image_size[1] / image_size[0],
                        delta=0.005,
                    )
                    for button in (
                        dialog.save_button,
                        dialog.retry_button,
                        dialog.cancel_button,
                    ):
                        self.assertTrue(
                            dialog.rect().contains(
                                button.rect().translated(button.mapTo(dialog, QPoint()))
                            )
                        )

    def test_detected_story_crop_tracks_width_and_keeps_native_source_after_resizing(
        self,
    ):
        crop = Image.new("RGB", (1400, 180), "white")
        draw = ImageDraw.Draw(crop)
        for x in range(0, crop.width, 3):
            draw.line((x, 0, x, crop.height), fill="black")
        result = OCRResult(
            "Narrator", "A story phrase.", 95, "caption-ppocr", 1, processed_image=crop
        )
        dialog = self.review(
            Image.new("RGB", (1920, 1080)),
            story_area=True,
            story_preview=lambda _cancelled: result,
        )
        dialog.check_story_button.click()
        self.wait_for(lambda: not dialog.story_text_preview.isHidden())
        self.wait_for(lambda: self.fills_width(dialog.story_text_preview))
        initial = dialog.story_text_preview.pixmap().toImage()
        for width in (980, 580, 760):
            dialog.resize(width, 560)
            self.wait_for(lambda: self.fills_width(dialog.story_text_preview))
            self.assertEqual(dialog.size(), QSize(width, 560))
        self.assertEqual(dialog.story_text_preview.pixmap().toImage(), initial)
        self.assertEqual(dialog.story_preview_pixmap.size(), QSize(*crop.size))

    def test_high_density_preview_retains_physical_pixels(self):
        dialog = self.review(Image.new("RGB", (1400, 300)))
        self.wait_for(lambda: self.fills_width(dialog.preview))
        with (
            patch.object(dialog.preview, "devicePixelRatioF", return_value=2.0),
            patch.object(
                dialog.preview, "setPixmap", wraps=dialog.preview.setPixmap
            ) as setter,
        ):
            dialog._scale_preview()
        pixmap = setter.call_args.args[0] if setter.called else dialog.preview.pixmap()
        self.assertEqual(pixmap.devicePixelRatio(), 2.0)
        self.assertEqual(pixmap.width(), dialog.preview.width() * 2)
        self.assertEqual(dialog.preview_pixmap.size(), QSize(1400, 300))

    def test_review_keeps_the_end_visible_only_if_already_scrolled_there(self):
        dialog = self.review(Image.new("RGB", (1200, 250)))
        self.wait_for(
            lambda: not dialog.runner.active and self.fills_width(dialog.preview)
        )
        text = dialog.result_text
        text.setPlainText("\n".join(f"Dialogue line {i}" for i in range(80)))
        scroll = text.verticalScrollBar()
        self.wait_for(lambda: scroll.maximum() > 0)
        scroll.setValue(scroll.maximum())
        previous = scroll.maximum()
        dialog.resize(dialog.width(), dialog.height() - 50)
        self.wait_for(lambda: scroll.maximum() > previous)
        self.assertEqual(scroll.value(), scroll.maximum())
        scroll.setValue(scroll.maximum() // 2)
        previous = scroll.maximum()
        dialog.resize(dialog.width(), dialog.height() + 50)
        self.wait_for(lambda: scroll.maximum() < previous)
        self.assertGreater(scroll.value(), 0)
        self.assertLess(scroll.value(), scroll.maximum())

    def test_missing_ocr_files_offer_desktop_recovery_and_still_allow_save(self):
        for story_area, error in (
            (
                False,
                ShortDialogueModelRequired("Missing files. Run `developer-command`."),
            ),
            (True, StoryTextModelRequired("Missing files. Run `developer-command`.")),
        ):
            with self.subTest(story_area=story_area):
                setup = Mock()
                dialog = self.review(
                    Image.new("RGB", (1200, 300)),
                    story_area=story_area,
                    model_setup=setup,
                )
                self.wait_for(lambda: not dialog.runner.active)
                dialog._recognition_finished(None, error)
                text = dialog.result_text.toPlainText()
                self.assertIn("Install a VNTTS desktop build", text)
                self.assertIn("check the area again", text)
                self.assertNotIn("developer-command", text)
                setup.request_ready.assert_not_called()
                self.assertTrue(dialog.save_button.isEnabled())
                dialog.save_button.click()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_tall_story_capture_keeps_actions_visible_and_result_reachable(self):
        dialog = self.review(Image.new("RGB", (700, 1600)), story_area=True)
        dialog.resize(600, 380)
        dialog._recognition_finished(
            OCRResult("Narrator", "Readable story phrase.", 95, "caption-ppocr", 1),
            None,
        )
        self.wait_for(
            lambda: (
                self.fills_width(dialog.preview)
                and dialog.body_scroll.verticalScrollBar().maximum() > 0
            )
        )
        self.assertEqual(dialog.size(), QSize(600, 380))

        def result_reachable():
            scroll = dialog.body_scroll.verticalScrollBar()
            scroll.setValue(scroll.maximum())
            result_bounds = dialog.result_text.rect().translated(
                dialog.result_text.mapTo(dialog.body_scroll.viewport(), QPoint())
            )
            return dialog.body_scroll.viewport().rect().contains(result_bounds)

        self.wait_for(result_reachable)
        self.assertIn("Readable story phrase.", dialog.result_text.toPlainText())
        for button in (dialog.save_button, dialog.retry_button, dialog.cancel_button):
            self.assertTrue(
                dialog.rect().contains(
                    button.rect().translated(button.mapTo(dialog, QPoint()))
                )
            )

    def test_missing_short_dialogue_files_reported_by_ocr_result_offer_recovery(self):
        dialog = self.review(Image.new("RGB", (1400, 300)))
        self.wait_for(lambda: not dialog.runner.active)
        dialog._recognition_finished(
            OCRResult("Narrator", "", 0, "gray", 1, sparse_model_needed=True),
            None,
        )
        self.assertIn("Install a VNTTS desktop build", dialog.result_text.toPlainText())
        self.assertEqual(dialog.save_button.text(), "Save without OCR")
        self.assertTrue(dialog.save_button.isEnabled())
