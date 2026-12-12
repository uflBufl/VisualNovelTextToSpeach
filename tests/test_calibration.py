import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    QCoreApplication,
    QEvent,
    QPoint,
    QRect,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
)
from PySide6.QtGui import QKeySequence, QTextCursor  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QLabel,
    QScrollArea,
    QTextEdit,
    QWidget,
)

from tests.native_capture_fixtures import native_frame  # noqa: E402
from tests.qt_task_fixtures import release_and_wait_for_pool  # noqa: E402
from vntts.calibration import (  # noqa: E402
    CalibrationReviewDialog,
    CaptureWindowVisibility,
    DialogRegionOverlay,
    capture_calibration_preview,
    show_calibration_overlay,
)
from vntts.diagnostics import DiagnosticSnapshot  # noqa: E402
from vntts.diagnostics_ui import DiagnosticsDialog  # noqa: E402
from vntts.native_capture import CaptureError  # noqa: E402
from vntts.ocr import DialogRegion, OCRResult  # noqa: E402
from vntts.window_capture import (  # noqa: E402
    DisplayCaptureTarget,
    MacOSWindowBackend,
    WindowCaptureError,
    WindowCaptureTarget,
    WindowGeometry,
    WindowInfo,
)


class CalibrationCaptureTest(unittest.TestCase):
    def setUp(self):
        self.window = WindowInfo(123, "Selected game", 42)
        self.backend = Mock()
        self.backend.list_windows.return_value = [self.window]
        self.backend.get_window.return_value = self.window
        self.geometry = WindowGeometry(100, 100, 400, 300)
        self.backend.get_client_geometry.return_value = self.geometry
        self.target = WindowCaptureTarget("Selected game", self.backend)
        self.frame = native_frame(
            Image.new("RGB", (800, 600), "navy"),
            desktop_bounds=(100, 100, 400, 300),
            window_id=123,
        )
        capture = patch.object(
            DisplayCaptureTarget, "capture_native", return_value=self.frame
        )
        self.capture = capture.start()
        self.addCleanup(capture.stop)

    def test_native_window_preview_accepts_negative_and_offscreen_desktop_bounds(self):
        for bounds in (
            (-700, 50, 400, 300),
            (1600, 0, 400, 300),
            (-100, -100, 400, 300),
        ):
            with self.subTest(bounds=bounds):
                self.capture.return_value = native_frame(
                    Image.new("RGB", (800, 600)), desktop_bounds=bounds
                )
                geometry, image = capture_calibration_preview(self.target)
                self.assertEqual(geometry, WindowGeometry(*bounds))
                self.assertEqual(image.size, (800, 600))
        self.backend.get_client_geometry.assert_not_called()

    def test_screen_mode_uses_explicit_native_display_source(self):
        self.capture.return_value = native_frame(
            Image.new("RGB", (800, 600)), window_id=None, pid=None
        )
        geometry, image = capture_calibration_preview()
        self.assertIsNone(geometry)
        self.assertEqual(image.size, (800, 600))
        self.capture.assert_called_once_with(cancel=None)

    def test_unsupported_source_cannot_fall_back_to_desktop_capture(self):
        with self.assertRaisesRegex(WindowCaptureError, "Select a game window"):
            capture_calibration_preview(object())
        self.capture.assert_not_called()

    def test_preview_geometry_and_scaled_pixels_come_from_one_native_frame(self):
        self.backend.get_client_geometry.return_value = WindowGeometry(
            900, 900, 200, 150
        )
        geometry, image = capture_calibration_preview(self.target)
        self.assertEqual(geometry, self.geometry)
        self.assertEqual(image.size, (800, 600))
        self.backend.get_client_geometry.assert_not_called()

    def test_preview_removes_native_padding_before_region_selection(self):
        image = Image.new("RGB", (6, 4), "red")
        image.paste("navy", (1, 1, 5, 3))
        self.capture.return_value = native_frame(image, content_rect=(1, 1, 4, 2))
        _geometry, preview = capture_calibration_preview(self.target)
        self.assertEqual(preview.size, (4, 2))
        self.assertEqual(preview.getcolors(), [(8, (0, 0, 128))])

    def test_native_failures_preserve_cause_and_close_source_before_retry(self):
        for code in (
            "layout_changed",
            "identity_changed",
            "target_closed",
            "target_unavailable",
        ):
            failure = CaptureError("Native capture failed", code=code)
            self.capture.side_effect = failure
            with patch.object(self.target, "close") as close:
                with self.assertRaises(CaptureError) as caught:
                    capture_calibration_preview(self.target)
                self.assertIs(caught.exception, failure)
                close.assert_called_once_with()
        self.capture.side_effect = None
        _geometry, image = capture_calibration_preview(self.target)
        self.assertEqual(image.size, (800, 600))

    def test_macos_preview_rejects_window_motion_resize_and_stale_frame_then_retries(
        self,
    ):
        for final, frame_bounds in (
            (WindowGeometry(120, 100, 400, 300), (100, 100, 400, 300)),
            (WindowGeometry(100, 100, 500, 300), (100, 100, 400, 300)),
            (self.geometry, (120, 100, 400, 300)),
            (WindowGeometry(120, 100, 400, 300), (120, 100, 400, 300)),
        ):
            with self.subTest(final=final, frame_bounds=frame_bounds):
                backend = Mock(spec=MacOSWindowBackend)
                backend.get_window.return_value = self.window
                backend._window_is_on_display.return_value = True
                backend.get_client_geometry.side_effect = [self.geometry, final]
                target = WindowCaptureTarget(self.window.title, backend)
                target.bind_window(self.window)
                self.capture.return_value = native_frame(
                    Image.new("RGB", (800, 600)), desktop_bounds=frame_bounds
                )
                with (
                    patch.object(target, "prepare_calibration"),
                    patch.object(target, "_check_process_identity"),
                    patch.object(target, "close", wraps=target.close) as close,
                ):
                    with self.assertRaisesRegex(WindowCaptureError, "moved or resized"):
                        capture_calibration_preview(target)
                    close.assert_called_once_with()
                    self.assertEqual(target.selected_window, self.window)
                    backend.get_client_geometry.side_effect = None
                    backend.get_client_geometry.return_value = self.geometry
                    self.capture.return_value = self.frame
                    geometry, image = capture_calibration_preview(target)
                self.assertEqual(geometry, self.geometry)
                self.assertEqual(image.size, (800, 600))

    def test_macos_preview_rejects_window_that_becomes_partially_visible(self):
        backend = Mock(spec=MacOSWindowBackend)
        backend.get_window.return_value = self.window
        backend._window_is_on_display.side_effect = [True, False]
        backend.get_client_geometry.return_value = self.geometry
        target = WindowCaptureTarget(self.window.title, backend)
        target.bind_window(self.window)
        with (
            patch.object(target, "prepare_calibration"),
            patch.object(target, "_check_process_identity"),
            patch.object(target, "close") as close,
            self.assertRaisesRegex(WindowCaptureError, "entire game window"),
        ):
            capture_calibration_preview(target)
        close.assert_called_once_with()


class _ReviewDecision(QDialog):
    def __init__(self, decision):
        super().__init__()
        self.decision = decision

    def open(self):
        super().open()
        self.done(self.decision)


class DialogRegionOverlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def wait_for(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.application.processEvents()
            if predicate():
                return
            QTest.qWait(5)
        self.fail("Timed out waiting for calibration OCR")

    def test_story_review_confirms_bounds_without_recognizing_a_large_crop(self):
        recognizer = Mock()
        review = CalibrationReviewDialog(
            Image.new("RGB", (800, 450)), recognizer=recognizer, story_area=True
        )
        self.addCleanup(review.deleteLater)
        self.addCleanup(review.close)
        recognizer.assert_not_called()
        self.assertTrue(review.save_button.isEnabled())
        self.assertIn("before a caption appears", review.guidance_note.text())
        self.assertTrue(review.result_text.isHidden())
        self.assertEqual(review.save_button.text(), "Confirm story area")

    def test_story_review_uses_frozen_full_frame_and_saves_only_after_confirmation(
        self,
    ):
        background = Image.new("RGB", (800, 600), "navy")
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.25)
        crop = Image.new("RGB", (200, 40), "white")
        recognize = Mock(
            return_value=OCRResult(
                "Narrator",
                "A central story phrase.",
                96,
                "caption-ppocr",
                1,
                processed_image=crop,
            )
        )
        save = Mock()
        overlay = DialogRegionOverlay(
            background=background,
            story_dialogue_region=dialogue,
            story_recognizer=recognize,
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 600)
        overlay._review_rectangle(QRect(0, 60, 800, 540))
        review = overlay._review
        recognize.assert_not_called()
        self.assertTrue(review.save_button.isEnabled())
        review.check_story_button.click()
        self.wait_for(
            lambda: "A central story phrase." in review.result_text.toPlainText()
        )
        frozen, selected, covered, cancelled = recognize.call_args.args
        self.assertIsNot(frozen, background)
        self.assertEqual(frozen.size, background.size)
        self.assertEqual(selected, DialogRegion(0, 0.1, 1, 0.9))
        self.assertEqual(covered, dialogue)
        self.assertFalse(cancelled.is_set())
        self.assertIn("A central story phrase.", review.result_text.toPlainText())
        self.assertFalse(review.story_text_preview.isHidden())
        preview = review.story_text_preview
        self.assertAlmostEqual(
            preview.pixmap().deviceIndependentSize().width(), preview.width(), delta=1
        )
        review.show_enlarged_capture()
        self.assertIn("story area", review.capture_preview.windowTitle())
        save.assert_not_called()
        review.accept()
        save.assert_called_once_with(selected)
        self.assertTrue(cancelled.is_set())

    def test_story_preview_explains_empty_ambiguous_and_failed_results(self):
        for result, error, expected in (
            (
                OCRResult("Narrator", "", 0, "story-area-empty", 0),
                None,
                "This is normal",
            ),
            (
                OCRResult("Narrator", "", 0, "dialogue-active", 0),
                None,
                "Reading gives it priority",
            ),
            (
                OCRResult("Narrator", "", 0, "layout-pending", 0),
                None,
                "Multiple text blocks",
            ),
            (None, OSError("model unavailable"), "model unavailable"),
        ):
            with self.subTest(expected=expected):
                review = CalibrationReviewDialog(
                    Image.new("RGB", (800, 450)),
                    story_area=True,
                )
                self.addCleanup(review.deleteLater)
                self.addCleanup(review.close)
                review._recognition_finished(result, error)
                self.assertIn(expected, review.result_text.toPlainText())
                self.assertTrue(review.save_button.isEnabled())
                self.assertTrue(review.story_text_preview.isHidden())

    def test_story_preview_cancel_discards_late_result_without_saving(self):
        entered, release, cancelled = Event(), Event(), []
        pool = QThreadPool()
        self.enterContext(release_and_wait_for_pool(pool, release))

        def recognize(stop):
            cancelled.append(stop)
            entered.set()
            release.wait(3)
            return OCRResult("Narrator", "Late phrase.", 99, "caption-ppocr", 1)

        review = CalibrationReviewDialog(
            Image.new("RGB", (800, 450)),
            story_area=True,
            story_preview=recognize,
            thread_pool=pool,
        )
        self.addCleanup(review.deleteLater)
        self.addCleanup(review.close)
        review.check_story_button.click()
        self.wait_for(entered.is_set)
        self.assertTrue(review.save_button.isEnabled())
        review.reject()
        self.assertTrue(cancelled[0].is_set())
        release.set()
        self.assertTrue(pool.waitForDone(3000))
        self.application.processEvents()
        self.assertNotIn("Late phrase.", review.result_text.toPlainText())

    def test_missing_story_assets_do_not_open_a_speech_model_download(self):
        from vntts.text_detection import StoryTextModelRequired

        setup, recognize = Mock(), Mock()
        review = CalibrationReviewDialog(
            Image.new("RGB", (800, 450)),
            story_area=True,
            story_preview=recognize,
            model_setup=setup,
        )
        self.addCleanup(review.deleteLater)
        review._recognition_finished(None, StoryTextModelRequired("Missing detector"))
        setup.request_ready.assert_not_called()
        self.assertIn("desktop build", review.result_text.toPlainText())
        review.reject()
        self.assertFalse(review.runner.active)
        recognize.assert_not_called()

    def test_story_selection_must_keep_dialogue_and_only_save_after_confirmation(self):
        saved = []
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.25)
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 600)),
            story_dialogue_region=dialogue,
            reviewer=lambda _image: QDialog(),
            save_region=saved.append,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 600)
        self.assertIsNone(overlay.saved_region)
        overlay._review_rectangle(QRect(80, 60, 640, 360))
        self.assertIn("include the entire dialogue", overlay.save_error)
        self.assertIsNone(overlay._review)
        self.assertEqual(saved, [])
        overlay._review_rectangle(QRect(0, 60, 800, 540))
        overlay._review.done(CalibrationReviewDialog.DrawAgain)
        self.assertEqual(saved, [])
        overlay._review_rectangle(QRect(0, 60, 800, 540))
        overlay._review.accept()
        self.assertEqual(saved, [DialogRegion(0, 0.1, 1, 0.9)])
        self.assertEqual(overlay.saved_region, saved[0])

    def test_cancelling_story_review_keeps_existing_permission(self):
        save = Mock()
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 600)),
            story_dialogue_region=DialogRegion(0, 0.7, 1, 0.3),
            reviewer=lambda _image: QDialog(),
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 600)
        overlay._review_rectangle(QRect(0, 60, 800, 540))
        overlay._review.reject()
        save.assert_not_called()
        self.assertIsNone(overlay.saved_region)

    def test_suggested_story_bounds_round_outwards_to_keep_the_dialogue(self):
        dialogue = DialogRegion(0.01, 0.68, 0.98, 0.32)
        overlay = DialogRegionOverlay(
            capture_region=dialogue, story_dialogue_region=dialogue
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(853, 1079)
        overlay._set_suggested_keyboard_region()
        region = overlay._region_from_rectangle(QRect(overlay.origin, overlay.current))
        self.assertTrue(region.contains(dialogue))
        self.assertEqual(region, DialogRegion(0, 0, 1, 1))
        self.assertIsNone(overlay.saved_region)

    def test_capture_visibility_restores_only_surviving_owned_windows_without_activation(
        self,
    ):
        owner, visible, hidden, closed, destroyed, stale = (QWidget() for _ in range(6))
        for window in (visible, closed, destroyed, stale):
            window.show()
        restored_attributes = []
        show = visible.show

        def observe_show():
            restored_attributes.append(
                visible.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            )
            show()

        try:
            visibility = CaptureWindowVisibility(
                owner, may_restore=lambda window: window is not stale
            )
            self.assertFalse(visible.isVisible())
            closed.close()
            destroyed.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            with (
                patch.object(visible, "show", side_effect=observe_show),
                patch.object(visible, "activateWindow") as activate,
                patch.object(visible, "raise_") as raise_window,
            ):
                visibility.restore()
                visibility.restore()
            self.assertTrue(visible.isVisible())
            self.assertFalse(hidden.isVisible())
            self.assertFalse(closed.isVisible())
            self.assertFalse(stale.isVisible())
            self.assertEqual(restored_attributes, [True])
            self.assertFalse(
                visible.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            )
            activate.assert_not_called()
            raise_window.assert_not_called()
        finally:
            for window in (owner, visible, hidden, closed, stale):
                window.close()
                window.deleteLater()

    def test_capture_visibility_respects_shutdown_after_pixels_are_acquired(self):
        owner, visible = QWidget(), QWidget()
        visible.show()
        active = True
        visibility = CaptureWindowVisibility(owner, may_restore=lambda _window: active)
        active = False
        visibility.restore()
        self.assertFalse(visible.isVisible())
        owner.deleteLater()
        visible.deleteLater()

    def test_capture_visibility_preserves_concealed_diagnostics_without_late_reopening(
        self,
    ):
        owner = QWidget()
        dialog = DiagnosticsDialog(refresh_timeout_ms=60_000)
        dialog.show()
        dialog.request_refresh()
        generation = dialog.refresh_generation
        dialog.conceal_for_capture()
        try:
            with (
                patch.object(dialog, "activateWindow") as activate,
                patch.object(dialog, "raise_") as raise_window,
            ):
                visibility = CaptureWindowVisibility(
                    owner, may_restore=lambda _window: True
                )
                self.assertIn(dialog, visibility.windows)
                self.assertFalse(dialog.refresh_in_flight)
                self.assertFalse(dialog.refresh_timer.isActive())
                dialog._refresh_timed_out(generation)
                dialog.set_snapshot(DiagnosticSnapshot(None, text="Late capture"))
                self.assertFalse(dialog.isVisible())
                visibility.restore()
                self.assertTrue(dialog.isVisible())
                activate.assert_not_called()
                raise_window.assert_not_called()
        finally:
            dialog.close()
            dialog.deleteLater()
            owner.deleteLater()

    def test_exact_bounds_editor_clamps_and_reviews_frozen_pixels(self):
        saved = []
        reviewer = Mock(return_value=_ReviewDecision(QDialog.DialogCode.Accepted))
        background = Image.new("RGB", (800, 450), "navy")
        overlay = DialogRegionOverlay(
            background=background, reviewer=reviewer, save_region=saved.append
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay.show()
        self.assertTrue(overlay.bounds_editor.isVisible())
        for name, value in (
            ("Left", 80),
            ("Top", 270),
            ("Width", 640),
            ("Height", 144),
        ):
            control = overlay.bounds_inputs[name]
            self.assertIn("pixels", control.accessibleName())
            control.setValue(value)
        self.assertEqual(
            QRect(overlay.origin, overlay.current), QRect(80, 270, 640, 144)
        )
        overlay._review_bounds()
        self.assertEqual(reviewer.call_args.args[0].size, (640, 144))
        self.assertEqual(saved, [DialogRegion(0.1, 0.6, 0.8, 0.32)])
        self.assertFalse(overlay.bounds_editor.isVisible())

    def test_exact_bounds_editor_enforces_minimum_and_cancel_keeps_saved_region(self):
        save = Mock()
        overlay = DialogRegionOverlay(save_region=save)
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay.show()
        for name in ("Left", "Top", "Width", "Height"):
            overlay.bounds_inputs[name].setValue(10000)
        self.assertEqual(
            QRect(overlay.origin, overlay.current), QRect(780, 430, 20, 20)
        )
        QTest.keyClick(overlay, Qt.Key.Key_Left)
        self.assertEqual(overlay.bounds_inputs["Left"].value(), 775)
        QTest.keyClick(overlay, Qt.Key.Key_Left, Qt.KeyboardModifier.AltModifier)
        self.assertEqual(overlay.bounds_inputs["Left"].value(), 774)
        QTest.keyClick(
            overlay,
            Qt.Key.Key_Right,
            Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier,
        )
        self.assertEqual(overlay.bounds_inputs["Width"].value(), 21)
        QTest.keyClick(overlay, Qt.Key.Key_Escape)
        self.assertFalse(overlay.bounds_editor.isVisible())
        save.assert_not_called()

    def test_small_drag_restores_reviewable_bounds_at_enlarged_font(self):
        region = DialogRegion(0.1, 0.6, 0.8, 0.32)
        saved = []
        overlay = DialogRegionOverlay(capture_region=region, save_region=saved.append)
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        font = overlay.font()
        font.setPointSize(26)
        overlay.bounds_editor.setFont(font)
        overlay.resize(800, 450)
        overlay.show()
        self.application.processEvents()
        for control in overlay.bounds_inputs.values():
            editor = control.lineEdit()
            self.assertGreaterEqual(editor.height(), editor.fontMetrics().height())
        QTest.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=QPoint(35, 45))
        self.assertEqual(
            [control.value() for control in overlay.bounds_inputs.values()],
            [80, 270, 640, 144],
        )
        overlay._review_bounds()
        self.assertEqual(saved, [region])

    def test_exact_bounds_error_is_visible_until_bounds_change_or_reset(self):
        save = Mock(
            side_effect=OSError(
                "disk <full>: The story area must include the entire dialogue region"
            )
        )
        failed = Mock()
        overlay = DialogRegionOverlay(
            save_region=save, capture_region=DialogRegion(0.1, 0.5, 0.8, 0.4)
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.save_failed.connect(failed)
        overlay.resize(800, 450)
        overlay.show()
        font = overlay.bounds_error.font()
        font.setPointSize(20)
        overlay.bounds_error.setFont(font)

        overlay._review_bounds()
        self.application.processEvents()
        self.assertTrue(overlay.bounds_error.isVisible())
        self.assertEqual(overlay.bounds_error.text(), overlay.save_error)
        self.assertIn("disk <full>", overlay.bounds_error.text())
        self.assertEqual(overlay.bounds_error.textFormat(), Qt.TextFormat.PlainText)
        self.assertTrue(overlay.bounds_error.wordWrap())
        self.assertGreater(
            overlay.bounds_error.height(), overlay.bounds_error.fontMetrics().height()
        )
        self.assertGreaterEqual(
            overlay.bounds_error.height(),
            overlay.bounds_error.heightForWidth(overlay.bounds_error.width()),
        )
        self.assertTrue(overlay.bounds_error.accessibleName())
        failed.assert_called_once_with(overlay.save_error)

        overlay._review_bounds()
        self.assertTrue(overlay.bounds_error.isVisible())
        self.assertEqual(failed.call_count, 2)
        overlay.bounds_inputs["Left"].setValue(0)
        self.assertIsNone(overlay.save_error)
        self.assertTrue(overlay.bounds_error.isHidden())

        overlay._review_bounds()
        self.assertTrue(overlay.bounds_error.isVisible())
        overlay._reset_selection()
        self.assertIsNone(overlay.save_error)
        self.assertTrue(overlay.bounds_error.isHidden())

        overlay._review_bounds()
        save.side_effect = None
        overlay._review_bounds()
        self.assertIsNone(overlay.save_error)
        self.assertTrue(overlay.bounds_error.isHidden())
        self.assertIsNotNone(overlay.saved_region)

    def test_story_numeric_bounds_allow_exact_dialogue_edge_after_correction(self):
        saved = []
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (1051, 816)),
            capture_region=DialogRegion(0, 0, 1, 1),
            story_dialogue_region=DialogRegion(
                200 / 1051, 555 / 816, 750 / 1051, 160 / 816
            ),
            reviewer=lambda _image: QDialog(),
            save_region=saved.append,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(1051, 816)
        overlay.show()
        for name, value in (
            ("Left", 80),
            ("Top", 220),
            ("Width", 869),
            ("Height", 500),
        ):
            overlay.bounds_inputs[name].setValue(value)

        overlay._review_bounds()
        self.assertIn("include the entire dialogue", overlay.bounds_error.text())
        self.assertTrue(overlay.bounds_error.isVisible())
        self.assertEqual(saved, [])

        overlay.bounds_inputs["Width"].setValue(870)
        self.assertIsNone(overlay.save_error)
        self.assertTrue(overlay.bounds_error.isHidden())
        overlay._review_bounds()
        self.assertIsNotNone(overlay._review)
        overlay._review.accept()
        self.assertEqual(
            saved, [DialogRegion(80 / 1051, 220 / 816, 870 / 1051, 500 / 816)]
        )

    def test_one_selection_reviews_and_saves_the_whole_capture(self):
        save = Mock()
        reviewer = Mock(return_value=_ReviewDecision(QDialog.DialogCode.Accepted))
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450)),
            reviewer=reviewer,
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay.show()
        overlay._review_rectangle(QRect(80, 270, 640, 144))
        reviewer.assert_called_once()
        self.assertEqual(reviewer.call_args.args[0].size, (640, 144))
        save.assert_called_once_with(DialogRegion(0.1, 0.6, 0.8, 0.32))
        self.assertFalse(overlay.isVisible())

    def test_review_failure_keeps_selection_visible_and_retryable(self):
        for stage in ("construction", "execution"):
            with self.subTest(stage=stage):
                reviewer = Mock(return_value=QDialog())
                if stage == "construction":
                    reviewer.side_effect = RuntimeError("review failed")
                else:
                    reviewer.return_value.open = Mock(
                        side_effect=RuntimeError("review failed")
                    )
                save = Mock()
                overlay = DialogRegionOverlay(
                    background=Image.new("RGB", (800, 450), "black"),
                    reviewer=reviewer,
                    save_region=save,
                )
                self.addCleanup(overlay.deleteLater)
                self.addCleanup(overlay.close)
                overlay.resize(800, 450)
                overlay.origin = QPoint(80, 270)
                overlay.current = QPoint(720, 414)
                overlay.show()

                overlay._review_rectangle(QRect(80, 270, 640, 144))

                self.assertTrue(overlay.isVisible())
                self.assertIn("review failed", overlay.save_error)
                self.assertEqual(overlay.origin, QPoint(80, 270))
                save.assert_not_called()
                overlay.reviewer = Mock(
                    return_value=_ReviewDecision(QDialog.DialogCode.Accepted)
                )
                overlay._review_rectangle(QRect(80, 270, 640, 144))
                save.assert_called_once()
                self.assertFalse(overlay.isVisible())

    def test_selection_clipped_below_minimum_reports_error_and_can_be_retried(self):
        for frozen_preview in (False, True):
            with self.subTest(frozen_preview=frozen_preview):
                reviewer = Mock(
                    return_value=_ReviewDecision(QDialog.DialogCode.Accepted)
                )
                save = Mock()
                overlay = DialogRegionOverlay(
                    background=Image.new("RGB", (800, 450)) if frozen_preview else None,
                    reviewer=reviewer,
                    save_region=save,
                )
                self.addCleanup(overlay.deleteLater)
                self.addCleanup(overlay.close)
                failures = []
                overlay.save_failed.connect(failures.append)
                overlay.resize(800, 450)
                overlay.origin = QPoint(795, 200)
                overlay.current = QPoint(850, 250)
                overlay.show()

                overlay._review_rectangle(QRect(overlay.origin, overlay.current))

                self.assertTrue(overlay.isVisible())
                self.assertIn("at least 20 by 20 pixels", failures[0])
                reviewer.assert_not_called()
                save.assert_not_called()
                overlay._review_rectangle(QRect(80, 270, 640, 144))
                save.assert_called_once()
                self.assertFalse(overlay.isVisible())

    def test_closing_overlay_during_review_prevents_late_save(self):
        save = Mock()
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450), "black"),
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        overlay.resize(800, 450)
        overlay.show()

        def finish_after_close():
            overlay.close()
            review.accept()

        review = QDialog()
        review.open = Mock(side_effect=finish_after_close)
        overlay.reviewer = Mock(return_value=review)
        overlay._review_rectangle(QRect(80, 270, 640, 144))

        save.assert_not_called()
        self.assertFalse(overlay.isVisible())
        self.assertIsNone(overlay.saved_region)

    def test_old_review_completion_cannot_save_or_retire_current_review(self):
        saved = []
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450)),
            reviewer=lambda _image: QDialog(),
            save_region=saved.append,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay._review_rectangle(QRect(80, 270, 640, 144))
        old = overlay._review
        old.done(CalibrationReviewDialog.DrawAgain)
        overlay._review_rectangle(QRect(160, 180, 400, 200))
        current = overlay._review
        old.accept()
        self.assertIs(overlay._review, current)
        self.assertTrue(current.isVisible())
        self.assertFalse(overlay._closed)
        self.assertEqual(saved, [])
        self.assertIsNone(overlay.saved_region)
        current.accept()
        self.assertEqual(saved, [DialogRegion(0.2, 0.4, 0.5, 200 / 450)])
        self.assertTrue(overlay._closed)
        self.assertEqual(overlay.saved_region, saved[0])

    def test_async_review_returns_immediately_and_keeps_owner_on_save_error(self):
        save = Mock(side_effect=OSError("disk full"))
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450)),
            reviewer=lambda _image: QDialog(),
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay.origin, overlay.current = QPoint(80, 270), QPoint(719, 413)
        overlay.show()
        overlay._review_bounds()
        review = overlay._review
        self.assertIsNotNone(review)
        self.assertIs(review.parent(), overlay)
        self.assertTrue(review.isVisible())
        self.assertFalse(overlay.isVisible())
        save.assert_not_called()
        review.accept()
        self.assertTrue(overlay.isVisible())
        self.assertIn("disk full", overlay.save_error)
        self.assertIsNone(overlay._review)
        save.side_effect = None
        overlay._review_bounds()
        overlay._review.accept()
        self.assertFalse(overlay.isVisible())
        self.assertEqual(save.call_count, 2)

    def test_closing_overlay_rejects_its_async_review_and_cancels_ocr(self):
        reviews = []

        def reviewer(image):
            review = CalibrationReviewDialog(
                image, recognizer=lambda _image: OCRResult("", "", 0, "gray", 1)
            )
            reviews.append(review)
            self.addCleanup(review.deleteLater)
            return review

        save = Mock()
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450), "black"),
            reviewer=reviewer,
            save_region=save,
        )
        self.addCleanup(overlay.deleteLater)
        overlay.resize(800, 450)
        overlay.show()
        overlay._review_rectangle(QRect(80, 270, 640, 144))
        self.assertIs(overlay._review, reviews[0])
        self.assertTrue(reviews[0].isVisible())
        save.assert_not_called()
        overlay.close()

        self.assertTrue(reviews[0]._ocr_cancelled.is_set())
        self.assertFalse(reviews[0].runner.active)
        self.assertEqual(reviews[0].result(), QDialog.DialogCode.Rejected)
        save.assert_not_called()

    def test_macos_overlay_remains_visible_when_application_loses_focus(self):
        with TemporaryDirectory() as temporary_directory:
            overlay = DialogRegionOverlay(
                Path(temporary_directory) / "region.json",
                platform="darwin",
            )

            self.assertTrue(
                overlay.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
            )
            overlay.deleteLater()

    def test_other_platforms_do_not_enable_macos_window_behavior(self):
        with TemporaryDirectory() as temporary_directory:
            overlay = DialogRegionOverlay(
                Path(temporary_directory) / "region.json",
                platform="win32",
            )

            self.assertFalse(
                overlay.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
            )
            overlay.deleteLater()

    def test_calibration_review_previews_ocr_without_speaking(self):
        result = OCRResult("Selone", "I have returned.", 94.5, "gray", 1)
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (640, 180), "black"),
            recognizer=lambda _image: result,
        )
        self.wait_for(lambda: not dialog.runner.active)

        rendered = dialog.findChild(QTextEdit).toPlainText()

        self.assertIn("Selone", rendered)
        self.assertIn("94.5%", rendered)
        self.assertTrue(dialog.save_button.isEnabled())
        self.assertTrue(dialog.progress.isHidden())
        dialog.deleteLater()

    def test_slow_calibration_ocr_keeps_qt_responsive(self):
        started = Event()
        release = Event()
        result = OCRResult("Selone", "I have returned.", 94.5, "gray", 1)

        def slow_recognizer(_image):
            started.set()
            release.wait(3)
            return result

        heartbeat = []
        QTimer.singleShot(0, lambda: heartbeat.append("painted"))
        before = time.monotonic()
        pool = QThreadPool()
        with release_and_wait_for_pool(pool, release):
            dialog = CalibrationReviewDialog(
                Image.new("RGB", (640, 180), "black"),
                recognizer=slow_recognizer,
                thread_pool=pool,
            )
            elapsed = time.monotonic() - before
            self.wait_for(lambda: started.is_set() and bool(heartbeat))

            self.assertLess(elapsed, 0.1)
            self.assertTrue(dialog.runner.active)
            self.assertFalse(dialog.save_button.isEnabled())
            self.assertIn("Recognizing", dialog.result_text.toPlainText())

            release.set()
            self.wait_for(lambda: not dialog.runner.active)
            self.assertTrue(dialog.save_button.isEnabled())
            self.assertIn("Selone", dialog.result_text.toPlainText())
            dialog.deleteLater()

    def test_cancel_and_draw_again_invalidate_pending_ocr(self):
        for outcome in ("cancel", "draw-again"):
            with self.subTest(outcome=outcome):
                started = Event()
                release = Event()

                def slow_recognizer(_image):
                    started.set()
                    release.wait(3)
                    return OCRResult("Selone", "Late text", 94.5, "gray", 1)

                pool = QThreadPool()
                with release_and_wait_for_pool(pool, release):
                    dialog = CalibrationReviewDialog(
                        Image.new("RGB", (640, 180), "black"),
                        recognizer=slow_recognizer,
                        thread_pool=pool,
                    )
                    self.wait_for(started.is_set)
                    if outcome == "cancel":
                        dialog.reject()
                    else:
                        dialog.done(CalibrationReviewDialog.DrawAgain)
                    self.assertFalse(dialog.runner.active)
                    release.set()
                    self.assertTrue(dialog.runner.thread_pool.waitForDone(3_000))
                    self.application.processEvents()
                    self.assertNotIn("Late text", dialog.result_text.toPlainText())
                    dialog.deleteLater()

    def test_cancelled_review_releases_stalled_ocr_worker(self):
        from tests.test_ocr_worker import hanging_worker
        from vntts import ocr_worker

        ocr_worker.close_ocr_worker()
        ocr_worker.open_ocr_worker()
        self.addCleanup(ocr_worker.open_ocr_worker)
        self.addCleanup(ocr_worker.close_ocr_worker)
        pool = QThreadPool()
        pool.setMaxThreadCount(1)
        try:
            with patch.object(ocr_worker, "_worker_main", hanging_worker):
                dialog = CalibrationReviewDialog(
                    Image.new("RGB", (320, 100), "black"), thread_pool=pool
                )
                self.wait_for(
                    lambda: (
                        ocr_worker._service is not None
                        and ocr_worker._service.pid is not None
                    )
                )
                dialog.reject()
                self.assertFalse(dialog.runner.active)
                self.assertTrue(pool.waitForDone(3_000))
                self.assertEqual(pool.activeThreadCount(), 0)
                self.assertIsNone(ocr_worker._service.pid)
                dialog.deleteLater()
        finally:
            ocr_worker.cancel_pending_ocr()
            pool.waitForDone(6_000)

    def test_accept_close_and_escape_cancel_pending_recognition(self):
        for outcome in ("accept", "close", "escape"):
            with self.subTest(outcome=outcome):
                started = Event()
                release = Event()

                def slow_recognizer(_image):
                    started.set()
                    release.wait(3)
                    return OCRResult("Selone", "Late text", 94.5, "gray", 1)

                pool = QThreadPool()
                with release_and_wait_for_pool(pool, release):
                    dialog = CalibrationReviewDialog(
                        Image.new("RGB", (640, 180)),
                        recognizer=slow_recognizer,
                        thread_pool=pool,
                    )
                    self.addCleanup(dialog.deleteLater)
                    self.addCleanup(dialog.close)
                    self.addCleanup(release.set)
                    dialog.show()
                    self.wait_for(started.is_set)
                    if outcome == "escape":
                        QTest.keyClick(dialog, Qt.Key.Key_Escape)
                    else:
                        getattr(dialog, outcome)()

                    self.assertTrue(dialog._ocr_cancelled.is_set())
                    self.assertFalse(dialog.runner.active)
                    release.set()
                    self.assertTrue(dialog.runner.thread_pool.waitForDone(3_000))
                    self.application.processEvents()
                    self.assertNotIn("Late text", dialog.result_text.toPlainText())

    def test_failed_ocr_requires_explicit_capture_only_save(self):
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (640, 180), "black"),
            recognizer=lambda _image: (_ for _ in ()).throw(OSError("OCR unavailable")),
        )
        self.wait_for(lambda: not dialog.runner.active)

        self.assertIn("OCR preview failed", dialog.result_text.toPlainText())
        self.assertEqual(dialog.save_button.text(), "Save without OCR")
        self.assertTrue(dialog.save_button.isEnabled())
        self.assertTrue(dialog.progress.isHidden())
        self.assertTrue(dialog.retry_button.isDefault())
        self.assertEqual(dialog.save_button.shortcut(), QKeySequence("Ctrl+Return"))
        dialog.deleteLater()

    def test_short_review_shows_literal_speaker_line_and_confidence_without_scrolling(
        self,
    ):
        result = OCRResult(
            "<b>Marcus</b>",
            "A line with <tags> & numbers.",
            68,
            "gray",
            1,
            speaker_confidence=0,
            dialogue_confidence=96.2,
        )
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (1200, 250)), recognizer=lambda _image: result
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        self.wait_for(
            lambda: not dialog.runner.active and dialog.preview.pixmap() is not None
        )
        self.application.processEvents()
        text = dialog.result_text.toPlainText()
        self.assertTrue(text.startswith(f"{result.character}\n{result.text}\n"))
        self.assertIn("96.2%", text)
        self.assertIn("0.0%", text)
        self.assertEqual(dialog.body_scroll.verticalScrollBar().maximum(), 0)
        self.assertEqual(dialog.result_text.verticalScrollBar().maximum(), 0)
        self.assertTrue(dialog.result_text.tabChangesFocus())
        self.assertTrue(dialog.save_button.isDefault())

    def test_review_keeps_unreadable_name_warning_and_requires_explicit_empty_save(
        self,
    ):
        result = OCRResult(
            "Narrator",
            "",
            0.0,
            "gray",
            1,
            speaker_note="Visible name could not be read",
        )
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (1200, 240), "black"),
            recognizer=lambda _image: result,
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        self.wait_for(lambda: not dialog.runner.active)
        self.assertIn(result.speaker_note, dialog.result_text.toPlainText())
        self.assertNotIn("Speaker: Narrator", dialog.result_text.toPlainText())
        self.assertIn("No dialogue recognized", dialog.result_text.toPlainText())
        self.assertIn("Draw again", dialog.result_text.toPlainText())
        self.assertTrue(dialog.retry_button.isDefault())
        self.assertEqual(dialog.save_button.text(), "Save without OCR")
        font = dialog.font()
        font.setPointSize(20)
        dialog.setFont(font)
        dialog.resize(620, 430)
        dialog.show()
        self.application.processEvents()
        self.application.processEvents()
        self.assertEqual(
            dialog.size(), QSize(620, 430).expandedTo(dialog.minimumSizeHint())
        )
        self.assertLessEqual(dialog.preview.pixmap().width(), dialog.preview.width())
        self.assertLessEqual(dialog.preview.pixmap().height(), dialog.preview.height())
        for button in (dialog.save_button, dialog.retry_button, dialog.cancel_button):
            rect = button.rect().translated(
                button.mapTo(dialog, button.rect().topLeft())
            )
            self.assertTrue(dialog.rect().contains(rect))
        dialog.save_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)

    def test_full_size_capture_preserves_pixels_and_closes_with_review(self):
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (1200, 900), "black"),
            recognizer=lambda _image: OCRResult("Selone", "A line.", 94.5, "gray", 1),
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        dialog.enlarge_button.click()
        self.application.processEvents()
        enlarged = dialog.capture_preview
        self.assertTrue(enlarged.isVisible())
        scroll = enlarged.findChild(QScrollArea)
        self.assertEqual(scroll.widget().pixmap().size().toTuple(), (1200, 900))
        self.assertGreater(scroll.horizontalScrollBar().maximum(), 0)
        self.assertGreater(scroll.verticalScrollBar().maximum(), 0)
        QTest.keyClick(enlarged, Qt.Key.Key_Escape)
        self.assertFalse(enlarged.isVisible())
        self.assertTrue(dialog.isVisible())
        dialog.enlarge_button.click()
        self.assertIs(dialog.capture_preview, enlarged)
        dialog.reject()
        self.assertFalse(enlarged.isVisible())
        self.assertFalse(dialog.runner.active)

    def test_long_review_can_scroll_to_last_line_with_actions_visible(self):
        text = "\n".join(f"Dialogue line {index}." for index in range(50))
        result = OCRResult("Selone", text + "\nFinal dialogue line.", 94.5, "gray", 1)
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (1200, 720), "black"), recognizer=lambda _image: result
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        font = dialog.font()
        font.setPointSize(20)
        dialog.setFont(font)
        dialog.resize(620, 430)
        dialog.show()
        self.wait_for(lambda: not dialog.runner.active)
        dialog.result_text.setFocus()
        self.wait_for(lambda: dialog.result_text.verticalScrollBar().maximum() > 0)
        QTest.keyClick(dialog.result_text, Qt.Key.Key_End)
        self.application.processEvents()
        scroll = dialog.result_text.verticalScrollBar()
        self.assertGreater(scroll.maximum(), 0)
        self.assertEqual(scroll.value(), scroll.maximum())
        cursor = dialog.result_text.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.assertTrue(
            dialog.result_text.viewport()
            .rect()
            .intersects(dialog.result_text.cursorRect(cursor))
        )
        for button in (dialog.save_button, dialog.retry_button, dialog.cancel_button):
            self.assertTrue(
                dialog.rect().contains(
                    button.rect().translated(button.mapTo(dialog, QPoint()))
                )
            )

    def test_review_guidance_fits_wrapped_text_after_resize_and_font_change(self):
        for story_area in (False, True):
            with self.subTest(story_area=story_area):
                dialog = CalibrationReviewDialog(
                    Image.new("RGB", (800, 450)),
                    story_area=story_area,
                    recognizer=lambda _image: OCRResult(
                        "Name", "Dialogue", 99, "gray", 1
                    ),
                )
                self.addCleanup(dialog.deleteLater)
                self.addCleanup(dialog.close)
                note = dialog.guidance_note
                reference = QLabel(note.text())
                self.addCleanup(reference.deleteLater)
                reference.setWordWrap(True)
                dialog.show()
                for font_size, width in ((26, 760), (26, 620), (26, 940), (13, 940)):
                    with self.subTest(font_size=font_size, width=width):
                        font = dialog.font()
                        font.setPointSize(font_size)
                        dialog.setFont(font)
                        reference.setFont(font)
                        dialog.resize(width, 380)
                        self.wait_for(
                            lambda: (
                                note.height() == reference.heightForWidth(note.width())
                            )
                        )

    def test_keyboard_suggestion_uses_current_capture_and_reviews_once(self):
        region = DialogRegion(0.1, 0.5, 0.8, 0.4)
        save = Mock()
        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450)),
            save_region=save,
            capture_region=region,
            reviewer=Mock(
                return_value=_ReviewDecision(CalibrationReviewDialog.DrawAgain)
            ),
        )
        self.addCleanup(overlay.deleteLater)
        self.addCleanup(overlay.close)
        overlay.resize(800, 450)
        overlay.show()
        QTest.keyClick(overlay, Qt.Key.Key_Return)
        self.assertEqual(
            QRect(overlay.origin, overlay.current), QRect(80, 225, 640, 180)
        )
        self.assertIn("Enter: Review", overlay.accessibleDescription())
        overlay.save_error = "disk full"
        QTest.keyClick(overlay, Qt.Key.Key_Return)
        overlay.reviewer.assert_called_once()
        save.assert_not_called()
        self.assertIsNone(overlay.save_error)
        self.assertIsNone(overlay.origin)
        self.assertTrue(overlay.isVisible())

    def test_review_actions_have_keyboard_and_accessibility_contract(self):
        result = OCRResult("Selone", "I have returned.", 94.5, "gray", 1)
        dialog = CalibrationReviewDialog(
            Image.new("RGB", (640, 180), "black"),
            recognizer=lambda _image: result,
        )
        self.wait_for(lambda: not dialog.runner.active)

        self.assertEqual(dialog.save_button.shortcut().toString(), "Ctrl+Return")
        self.assertEqual(dialog.retry_button.shortcut().toString(), "Ctrl+R")
        for button in (dialog.save_button, dialog.retry_button):
            self.assertIn(
                button.shortcut().toString(QKeySequence.SequenceFormat.NativeText),
                button.toolTip(),
            )
        for widget in (
            dialog.preview,
            dialog.result_text,
            dialog.progress,
            dialog.save_button,
            dialog.retry_button,
            dialog.cancel_button,
        ):
            self.assertTrue(widget.accessibleName())
        finished = []
        dialog.finished.connect(finished.append)
        dialog.show()
        dialog.retry_button.click()
        self.application.processEvents()

        self.assertEqual(finished, [CalibrationReviewDialog.DrawAgain])
        dialog.deleteLater()

    def test_overlay_can_select_adjust_retry_and_accept_with_keyboard(self):
        decisions = iter(
            [CalibrationReviewDialog.DrawAgain, QDialog.DialogCode.Accepted]
        )
        crop_sizes = []

        class Reviewer(_ReviewDecision):
            def __init__(self, image):
                super().__init__(next(decisions))
                crop_sizes.append(image.size)

        with TemporaryDirectory() as temporary_directory:
            selected = []
            overlay = DialogRegionOverlay(
                Path(temporary_directory) / "region.json",
                background=Image.new("RGB", (1600, 900), "black"),
                reviewer=Reviewer,
                capture_region=DialogRegion(0.08, 0.62, 0.84, 0.28),
            )
            overlay.selected.connect(selected.append)
            overlay.resize(800, 450)
            overlay.show()
            overlay.activateWindow()
            overlay.setFocus()
            self.application.processEvents()

            QTest.keyClick(overlay, Qt.Key.Key_Return)
            self.assertIsNotNone(overlay.origin)
            QTest.keyClick(
                overlay,
                Qt.Key.Key_Right,
                Qt.KeyboardModifier.ControlModifier,
            )
            QTest.keyClick(
                overlay,
                Qt.Key.Key_Down,
                Qt.KeyboardModifier.ShiftModifier,
            )
            QTest.keyClick(overlay, Qt.Key.Key_Return)
            self.assertIsNone(overlay.origin)

            QTest.keyClick(overlay, Qt.Key.Key_Return)
            QTest.keyClick(overlay, Qt.Key.Key_Return)
            self.application.processEvents()

            self.assertEqual(len(crop_sizes), 2)
            self.assertEqual(len(selected), 1)
            self.assertAlmostEqual(selected[0].left, 0.08, places=2)
            self.assertAlmostEqual(selected[0].top, 0.62, places=2)
            self.assertTrue(Path(temporary_directory, "region.json").is_file())
            overlay.deleteLater()

    def test_review_cancel_closes_the_calibration_flow(self):
        class Reviewer(_ReviewDecision):
            def __init__(self, _image):
                super().__init__(QDialog.DialogCode.Rejected)

        with TemporaryDirectory() as temporary_directory:
            overlay = DialogRegionOverlay(
                Path(temporary_directory) / "region.json",
                background=Image.new("RGB", (1600, 900), "black"),
                reviewer=Reviewer,
            )
            selected = []
            closed = []
            overlay.selected.connect(selected.append)
            overlay.closed.connect(lambda: closed.append(True))
            overlay.resize(800, 450)
            overlay.show()

            overlay._review_rectangle(QRect(80, 270, 640, 144))
            self.application.processEvents()

            self.assertEqual(selected, [])
            self.assertEqual(closed, [True])
            self.assertFalse(overlay.isVisible())
            self.assertIsNone(overlay.saved_region)
            overlay.deleteLater()

    def test_region_save_failure_keeps_selection_visible_and_retryable(self):
        class Reviewer(_ReviewDecision):
            def __init__(self, _image):
                super().__init__(QDialog.DialogCode.Accepted)

        overlay = DialogRegionOverlay(
            background=Image.new("RGB", (800, 450), "black"),
            reviewer=Reviewer,
            save_region=lambda _region: (_ for _ in ()).throw(OSError("disk full")),
        )
        selected = []
        failures = []
        results_at_close = []
        overlay.selected.connect(selected.append)
        overlay.save_failed.connect(failures.append)
        overlay.closed.connect(
            lambda: results_at_close.append((overlay.saved_region, overlay.save_error))
        )
        overlay.resize(800, 450)
        overlay.origin = QPoint(80, 270)
        overlay.current = QPoint(720, 414)
        overlay.show()
        overlay._review_rectangle(QRect(80, 270, 640, 144))
        self.application.processEvents()

        self.assertTrue(overlay.isVisible())
        self.assertEqual(selected, [])
        self.assertIsNone(overlay.saved_region)
        self.assertEqual(results_at_close, [])
        self.assertIn("disk full", overlay.save_error)
        self.assertIn("disk full", failures[0])
        self.assertIsNotNone(overlay.origin)
        overlay.save_region = lambda _region: None
        overlay._review_rectangle(QRect(80, 270, 640, 144))
        self.application.processEvents()
        self.assertEqual(len(selected), 1)
        self.assertFalse(overlay.isVisible())
        self.assertEqual(overlay.saved_region, selected[0])
        self.assertEqual(results_at_close, [(selected[0], None)])
        overlay.deleteLater()

    def test_offscreen_window_preview_fits_visible_screen_and_keeps_scaled_region(self):
        background = Image.new("RGB", (1600, 900), "black")
        geometry = WindowGeometry(-1600, -100, 800, 450)
        origin = self.application.primaryScreen().availableGeometry().topLeft()
        screen = Mock()
        screen.geometry.return_value = QRect(origin, QSize(1000, 800))
        available = QRect(origin + QPoint(40, 30), QSize(960, 770))
        screen.availableGeometry.return_value = available
        with (
            patch.object(QApplication, "screens", return_value=[screen]),
            patch.object(QApplication, "primaryScreen", return_value=screen),
        ):
            overlay = show_calibration_overlay(geometry, background=background)
        self.application.processEvents()

        region = overlay._region_from_rectangle(QRect(80, 270, 640, 144))
        crop = region.crop(background)

        self.assertEqual(overlay.geometry().size().width(), 800)
        self.assertEqual(overlay.geometry().size().height(), 450)
        self.assertEqual(overlay.geometry().topLeft(), available.topLeft())
        self.assertAlmostEqual(region.left, 0.1)
        self.assertAlmostEqual(region.top, 0.6)
        self.assertAlmostEqual(region.width, 0.8)
        self.assertAlmostEqual(region.height, 0.32)
        self.assertEqual(crop.size, (1280, 288))
        self.assertTrue(overlay.accessibleName())
        self.assertIn("Enter: Use suggested area", overlay.accessibleDescription())
        self.assertEqual(overlay.minimumSize(), overlay.maximumSize())
        QTest.keyClick(overlay, Qt.Key.Key_Return)
        self.assertIn("Shift + arrows: Resize", overlay.accessibleDescription())
        overlay.close()
        overlay.deleteLater()

    def test_drag_from_window_edge_reviews_the_same_retina_pixels_in_both_modes(self):
        image = Image.new("RGB", (800, 600), "navy")
        image.paste("gold", (0, 100, 222, 282))
        for dialogue in (None, DialogRegion(0.02, 0.2, 0.1, 0.12)):
            with self.subTest(story=dialogue is not None):
                overlay = show_calibration_overlay(
                    WindowGeometry(20, 40, 400, 300),
                    background=image,
                    story_dialogue_region=dialogue,
                    save_region=Mock(),
                )
                self.addCleanup(overlay.deleteLater)
                self.addCleanup(overlay.close)
                reviewer = Mock(return_value=QDialog())
                overlay.reviewer = reviewer
                initial = overlay.geometry()
                overlay.resize(300, 300)
                QTest.mousePress(overlay, Qt.MouseButton.LeftButton, pos=QPoint(0, 50))
                QTest.mouseMove(overlay, QPoint(110, 140))
                QTest.mouseRelease(
                    overlay, Qt.MouseButton.LeftButton, pos=QPoint(110, 140)
                )
                self.assertEqual(overlay.geometry(), initial)
                crop = reviewer.call_args.args[0]
                self.assertEqual(crop.size, (222, 182))
                self.assertEqual(
                    crop.tobytes(), image.crop((0, 100, 222, 282)).tobytes()
                )
                overlay.close()


if __name__ == "__main__":
    unittest.main()
