import os
import unittest
from threading import Event
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QPoint, QSize, Qt, QThreadPool  # noqa: E402
from PySide6.QtGui import QAccessible  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QScrollArea  # noqa: E402

from tests.qt_task_fixtures import release_and_wait_for_pool  # noqa: E402
from tests.test_calibration import CalibrationEditorCase  # noqa: E402
from vntts.dialog_capture import ShortDialogueModelRequired  # noqa: E402
from vntts.ocr.detection import StoryTextModelRequired  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.ocr.result import OCRResult  # noqa: E402


class CalibrationPreviewTest(CalibrationEditorCase):
    def preview(self, **options):
        dialog = self.editor(**options)
        self.wait_for(dialog.save_button.isEnabled)
        return dialog

    def test_scrolling_page_previews_its_scene_directly_and_on_resize(self):
        dialogue = Mock(side_effect=AssertionError("Unexpected dialogue OCR"))
        recognize = Mock(
            side_effect=[
                OCRResult("Narrator", "First view.", 97, "screen-page", 1),
                OCRResult("Narrator", "Edited view.", 96, "screen-page", 1),
            ]
        )
        save = Mock()
        dialog = self.preview(
            read_screen_pages=True,
            discover_text_layouts=False,
            story_region=None,
            recognizer=dialogue,
            story_recognizer=recognize,
            save_areas=save,
        )
        original = dialog.canvas.areas
        self.assertTrue(original.enabled and dialog.canvas.active_scene)
        self.assertTrue(original.scene.contains(original.dialogue))
        self.assertFalse(dialog.scene_toggle.isVisible())
        self.assertIn("First view.", dialog.result_text.toPlainText())
        self.assertEqual(recognize.call_args.args[1], original.scene)
        QTest.keyClick(
            dialog.canvas, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier
        )
        self.assertFalse(dialog.save_button.isEnabled())
        self.wait_for(dialog.save_button.isEnabled)
        edited = dialog.canvas.areas
        self.assertNotEqual(edited.scene, original.scene)
        self.assertEqual(edited.dialogue, original.dialogue)
        self.assertEqual(recognize.call_args.args[1:3], (edited.scene, edited.dialogue))
        self.assertIn("Edited view.", dialog.result_text.toPlainText())
        dialogue.assert_not_called()
        save.assert_not_called()
        dialog.save_button.click()
        save.assert_called_once_with(edited)

    def test_empty_page_preserves_the_saved_scene_and_allows_explicit_save(self):
        scene = DialogRegion(0.05, 0.1, 0.9, 0.9)
        dialog = self.preview(
            read_screen_pages=True,
            story_region=scene,
            story_recognizer=Mock(
                return_value=OCRResult("Narrator", "", 0, "screen-page", 1)
            ),
        )
        self.assertIn("No readable page text", dialog.result_text.toPlainText())
        self.assertFalse(dialog.save_button.isDefault())
        dialog.save_button.click()
        self.assertEqual(dialog.saved_areas.scene, scene)

    def test_dialogue_preview_is_literal_selectable_and_shows_both_confidences(self):
        result = OCRResult(
            "<b>Marcus</b>",
            "A line with <tags> & numbers.",
            68,
            "gray",
            1,
            speaker_confidence=0,
            dialogue_confidence=96.2,
        )
        dialog = self.preview(recognizer=lambda _image: result)
        text = dialog.result_text.toPlainText()
        self.assertIn(result.character, text)
        self.assertIn(result.text, text)
        self.assertIn("96.2%", text)
        self.assertIn("0.0%", text)
        self.assertEqual(dialog.save_button.shortcut().toString(), "Ctrl+Return")
        self.assertTrue(dialog.result_text.isReadOnly())
        self.assertTrue(dialog.result_text.tabChangesFocus())
        dialog.result_text.selectAll()
        self.assertTrue(dialog.result_text.textCursor().hasSelection())
        for widget in (
            dialog.canvas,
            dialog.scene_toggle,
            dialog.undo_button,
            dialog.enlarge_button,
            dialog.result_text,
            dialog.save_button,
            dialog.cancel_button,
        ):
            interface = QAccessible.queryAccessibleInterface(widget)
            self.assertTrue(interface.text(QAccessible.Text.Name), widget)

    def test_failed_or_empty_ocr_requires_explicit_save_and_keeps_speaker_warning(self):
        note = "Visible name could not be read"
        for recognizer, message, draft in (
            (Mock(side_effect=OSError("OCR unavailable")), "OCR unavailable", False),
            (
                Mock(
                    return_value=OCRResult(
                        "Narrator", "", 0, "gray", 1, speaker_note=note
                    )
                ),
                note,
                True,
            ),
        ):
            with self.subTest(message=message):
                save = Mock()
                dialog = self.preview(
                    recognizer=recognizer, save_areas=save, draft=draft
                )
                self.assertIn(message, dialog.result_text.toPlainText())
                self.assertNotIn("Speaker: Narrator", dialog.result_text.toPlainText())
                self.assertEqual(
                    dialog.save_button.text(),
                    "Use areas" if draft else "Save areas",
                )
                self.assertFalse(dialog.save_button.isDefault())
                self.assertFalse(dialog.progress.isVisible())
                QTest.keyClick(dialog.canvas, Qt.Key.Key_Return)
                save.assert_not_called()
                QTest.keySequence(dialog.canvas, "Ctrl+Return")
                self.wait_for(lambda: not dialog.isVisible())
                save.assert_called_once_with(dialog.canvas.areas)
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    @patch("vntts.model_download_ui.ModelSetup.request_ready")
    def test_missing_ocr_files_offer_desktop_recovery_without_speech_model_download(
        self,
        request_ready,
    ):
        message = "Missing files. Run `developer-command`."
        for source in ("dialogue", "sparse", "scene"):
            with self.subTest(source=source):
                options = {}
                if source == "scene":
                    options["story_recognizer"] = Mock(
                        side_effect=StoryTextModelRequired(message)
                    )
                elif source == "sparse":
                    options["recognizer"] = Mock(
                        return_value=OCRResult(
                            "Narrator", "", 0, "gray", 1, sparse_model_needed=True
                        )
                    )
                else:
                    options["recognizer"] = Mock(
                        side_effect=ShortDialogueModelRequired(message)
                    )
                dialog = self.preview(**options)
                if source == "scene":
                    dialog.check_scene_button.click()
                    self.wait_for(lambda: not dialog.runner.active)
                else:
                    self.assertEqual(dialog.save_button.text(), "Save areas")
                text = dialog.result_text.toPlainText()
                self.assertIn("Install a VNTTS desktop build", text)
                self.assertIn("check the area again", text)
                self.assertNotIn("developer-command", text)
                request_ready.assert_not_called()
                self.assertTrue(dialog.save_button.isEnabled())
                dialog.save_button.click()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_switching_scene_keeps_frame_fixed_and_reuses_dialogue_ocr(self):
        recognize = Mock(return_value=OCRResult("Mira", "Hello.", 95, "gray", 1))
        dialog = self.preview(recognizer=recognize, story_recognizer=Mock())
        for width in (820, 520):
            dialog.resize(width, 650)
            QTest.qWait(20)
            frame = dialog.canvas.geometry()
            dialog.scene_toggle.click()
            QTest.qWait(20)
            self.assertEqual(frame, dialog.canvas.geometry())
            self.assertFalse(dialog.check_scene_button.isVisible())
            dialog.undo_button.click()
            QTest.qWait(20)
            self.assertEqual(frame, dialog.canvas.geometry())
            self.assertTrue(dialog.check_scene_button.isVisible())
            self.assertFalse(dialog._debounce.isActive())
        recognize.assert_called_once()

    def test_scene_check_is_explicit_and_receives_frozen_frame_with_both_areas(self):
        image = Image.new("RGB", (1600, 900), "navy")
        crop = Image.new("RGB", (1400, 180), "white")
        draw = ImageDraw.Draw(crop)
        for x in range(0, crop.width, 3):
            draw.line((x, 0, x, crop.height), fill="black")
        recognize = Mock(
            return_value=OCRResult(
                "Narrator",
                "A scene phrase.",
                95,
                "caption-ppocr",
                1,
                processed_image=crop,
            )
        )
        save = Mock()
        dialog = self.preview(
            background=image,
            recognizer=lambda _image: OCRResult("Narrator", "", 0, "gray", 1),
            story_recognizer=recognize,
            save_areas=save,
        )
        self.application.processEvents()
        frame = dialog.canvas.geometry()
        recognize.assert_not_called()
        self.assertTrue(dialog.check_scene_button.isVisible())
        dialog.check_scene_button.click()
        self.wait_for(lambda: "A scene phrase." in dialog.result_text.toPlainText())
        frozen, scene, dialogue, cancelled = recognize.call_args.args
        self.assertEqual(frozen, image)
        self.assertEqual(scene, dialog.canvas.areas.scene)
        self.assertEqual(dialogue, dialog.canvas.areas.dialogue)
        self.assertFalse(cancelled.is_set())
        preview = dialog.story_text_preview
        self.assertTrue(preview.isVisible())

        def fits_preview():
            pixmap = preview.pixmap()
            if pixmap.isNull():
                return False
            actual = pixmap.deviceIndependentSize()
            expected = QSize(*crop.size).scaled(
                preview.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio
            )
            return (
                abs(actual.width() - expected.width()) <= 1
                and abs(actual.height() - expected.height()) <= 1
            )

        self.wait_for(fits_preview)
        self.assertEqual(dialog.canvas.geometry(), frame)
        self.assertEqual(dialog.save_button.text(), "Save areas")
        original = dialog.size()
        initial = preview.pixmap().toImage()
        for size in (QSize(980, 710), QSize(520, 460), original):
            dialog.resize(size)
            self.wait_for(fits_preview)
            self.assertEqual(
                preview.pixmap().devicePixelRatio(), preview.devicePixelRatioF()
            )
        self.assertEqual(preview.pixmap().toImage(), initial)
        save.assert_not_called()
        dialog.save_button.click()
        save.assert_called_once_with(dialog.canvas.areas)
        self.assertTrue(cancelled.is_set())

    def test_optional_scene_results_explain_why_no_phrase_was_selected(self):
        recognize = Mock(
            side_effect=[
                OCRResult("Narrator", "", 0, "story-area-empty", 0),
                OCRResult("Narrator", "", 0, "dialogue-active", 0),
                OCRResult("Narrator", "", 0, "layout-pending", 0),
                OSError("model unavailable"),
            ]
        )
        dialog = self.preview(story_recognizer=recognize)
        for message in (
            "No scene text is visible",
            "takes priority",
            "multiple text blocks",
            "model unavailable",
        ):
            with self.subTest(message=message):
                dialog.check_scene_button.click()
                self.wait_for(lambda: not dialog.runner.active)
                self.assertIn(message, dialog.result_text.toPlainText())
                self.assertTrue(dialog.story_text_preview.isHidden())
                self.assertTrue(dialog.save_button.isEnabled())
                self.assertTrue(dialog.check_scene_button.isEnabled())

    def test_scene_check_can_be_interrupted_without_applying_a_late_result(self):
        for action in ("disable", "save", "cancel"):
            with self.subTest(action=action):
                started, release = Event(), Event()

                def recognize(_image, _scene, _dialogue, _cancelled):
                    started.set()
                    release.wait(5)
                    return OCRResult("Narrator", "Late phrase.", 99, "caption-ppocr", 1)

                pool = QThreadPool()
                check, save = Mock(side_effect=recognize), Mock()
                with release_and_wait_for_pool(pool, release):
                    dialog = self.preview(
                        story_recognizer=check, save_areas=save, thread_pool=pool
                    )
                    dialog.check_scene_button.click()
                    self.wait_for(started.is_set)
                    self.assertFalse(dialog.check_scene_button.isEnabled())
                    if action == "disable":
                        dialog.scene_toggle.click()
                        self.assertFalse(dialog.canvas.areas.enabled)
                        self.assertFalse(dialog.check_scene_button.isVisible())
                        self.assertTrue(dialog.save_button.isEnabled())
                    elif action == "save":
                        dialog.save_button.click()
                    else:
                        dialog.cancel_button.click()
                    self.assertTrue(check.call_args.args[-1].is_set())
                    self.assertFalse(dialog.runner.active)
                self.application.processEvents()
                self.assertNotIn("Late phrase.", dialog.result_text.toPlainText())
                self.assertEqual(dialog.isVisible(), action == "disable")
                if action == "disable":
                    self.assertIn("Hello.", dialog.result_text.toPlainText())
                if action == "save":
                    save.assert_called_once_with(dialog.canvas.areas)
                else:
                    save.assert_not_called()

    def test_full_size_capture_preserves_pixels_and_closes_with_editor(self):
        image = Image.new("RGB", (1200, 900), "black")
        dialog = self.preview(
            background=image,
            capture_region=DialogRegion(0, 0, 1, 1),
            discover_text_layouts=False,
        )
        dialog.enlarge_button.click()
        self.application.processEvents()
        enlarged = dialog.capture_preview
        self.assertTrue(enlarged.isVisible())
        scroll = enlarged.findChild(QScrollArea)
        self.assertEqual(scroll.widget().pixmap().size().toTuple(), image.size)
        self.assertGreater(scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        QTest.keyClick(enlarged, Qt.Key.Key_Escape)
        self.assertFalse(enlarged.isVisible())
        self.assertTrue(dialog.isVisible())
        dialog.enlarge_button.click()
        dialog.reject()
        self.assertFalse(dialog.capture_preview.isVisible())
        self.assertFalse(dialog.runner.active)

    def test_wide_and_tall_frames_keep_preview_reachable_and_actions_visible(self):
        for size in ((1920, 600), (700, 1600)):
            with self.subTest(size=size):
                dialog = self.preview(background=Image.new("RGB", size))
                font = dialog.font()
                font.setPointSize(18)
                dialog.setFont(font)
                dialog.resize(700, 470)
                self.application.processEvents()
                self.assertTrue(dialog.canvas.isVisible())
                self.assertGreater(dialog.canvas.height(), 0)
                dialog.body_scroll.ensureWidgetVisible(dialog.result_text)
                self.application.processEvents()
                viewport = dialog.body_scroll.viewport()
                result = dialog.result_text
                result_bounds = result.rect().translated(
                    result.mapTo(viewport, QPoint())
                )
                self.assertTrue(viewport.rect().intersects(result_bounds))
                for button in (
                    dialog.save_button,
                    dialog.undo_button,
                    dialog.cancel_button,
                ):
                    self.assertTrue(button.isVisible())
                    self.assertTrue(
                        dialog.rect().contains(
                            button.rect().translated(button.mapTo(dialog, QPoint()))
                        )
                    )
                dialog.close()

    def test_long_ocr_result_can_scroll_to_the_last_line(self):
        text = "\n".join(f"Dialogue line {i}" for i in range(80))
        result = OCRResult("Mira", text, 95, "gray", 1)
        dialog = self.preview(recognizer=lambda _image: result)
        self.assertIn("Dialogue line 79", dialog.result_text.toPlainText())
        scroll = dialog.result_text.verticalScrollBar()
        self.wait_for(lambda: scroll.maximum() > 0)
        dialog.result_text.setFocus()
        QTest.keyClick(dialog.result_text, Qt.Key.Key_End)
        self.wait_for(lambda: scroll.value() == scroll.maximum())
        self.assertTrue(dialog.save_button.isVisible())
        self.assertTrue(dialog.cancel_button.isVisible())


if __name__ == "__main__":
    unittest.main()
