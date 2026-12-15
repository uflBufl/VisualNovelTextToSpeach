import os
import time
import unittest
from threading import Event
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    QCoreApplication,
    QEvent,
    QRect,
    Qt,
    QThreadPool,
    QTimer,
)
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QDialog,
    QWidget,
)

from tests.capture.native_fixtures import native_frame  # noqa: E402
from tests.qt_task_fixtures import release_and_wait_for_pool  # noqa: E402
from vntts.calibration import (  # noqa: E402
    CaptureWindowVisibility,
    DialogRegionOverlay,
    capture_calibration_preview,
    show_calibration_overlay,
)
from vntts.capture.backends.macos import MacOSWindowBackend  # noqa: E402
from vntts.capture.native import CaptureError  # noqa: E402
from vntts.capture.targets import (  # noqa: E402
    DisplayCaptureTarget,
    WindowCaptureTarget,
)
from vntts.capture.window import (  # noqa: E402
    WindowCaptureError,
    WindowGeometry,
    WindowInfo,
)
from vntts.diagnostics import DiagnosticSnapshot  # noqa: E402
from vntts.diagnostics_ui import DiagnosticsDialog  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.ocr.result import OCRResult  # noqa: E402
from vntts.reading.ui.areas import ReadingAreas  # noqa: E402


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


class CalibrationEditorCase(unittest.TestCase):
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

    def editor(self, **options):
        if "background" not in options:
            options["background"] = Image.new("RGB", (800, 600), "navy")
        options.setdefault("capture_region", DialogRegion(0.1, 0.7, 0.8, 0.25))
        options.setdefault("story_region", DialogRegion(0, 0.1, 1, 0.9))
        options.setdefault(
            "recognizer", lambda _image: OCRResult("Mira", "Hello.", 95, "gray", 1)
        )
        dialog = DialogRegionOverlay(**options)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        return dialog


class DialogRegionOverlayTest(CalibrationEditorCase):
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

    def test_dialogue_preview_uses_native_pixels_and_saves_both_areas_together(self):
        image = Image.new("RGB", (1600, 900), "navy")
        image.paste("gold", (160, 540, 1440, 828))
        dialogue = DialogRegion(0.1, 0.6, 0.8, 0.32)
        scene = DialogRegion(0, 0.1, 1, 0.9)
        expected = ReadingAreas(dialogue, scene, True)
        recognize = Mock(return_value=OCRResult("Mira", "Hello.", 95, "gray", 1))
        check_scene, save = Mock(), Mock()
        dialog = show_calibration_overlay(
            WindowGeometry(-1600, -100, 800, 450),
            background=image,
            capture_region=dialogue,
            story_region=scene,
            recognizer=recognize,
            story_recognizer=check_scene,
            save_areas=save,
        )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        selected, closed = [], []
        dialog.selected.connect(selected.append)
        dialog.closed.connect(lambda: closed.append(dialog.saved_areas))
        self.wait_for(dialog.save_button.isEnabled)
        self.assertTrue(dialog.isVisible())
        self.assertTrue(dialog.screen().availableGeometry().contains(dialog.geometry()))
        self.assertNotEqual(dialog.minimumSize(), dialog.maximumSize())
        self.assertEqual(dialog.canvas.areas, expected)
        self.assertTrue(dialog.scene_toggle.isChecked())
        recognize.assert_called_once()
        self.assertEqual(recognize.call_args.args[0], image.crop((160, 540, 1440, 828)))
        check_scene.assert_not_called()
        save.assert_not_called()
        self.assertIsNone(dialog.saved_areas)
        self.assertEqual(dialog.save_button.text(), "Save areas")
        dialog.save_button.click()
        save.assert_called_once_with(expected)
        self.assertEqual(selected, [expected])
        self.assertEqual(closed, [expected])
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertFalse(dialog.isVisible())

    def test_narrow_screen_keeps_save_accessible_with_scene_checks_enabled(self):
        screen = Mock()
        available = QRect(0, 0, 400, 400)
        screen.availableGeometry.return_value = available
        with patch.object(QApplication, "primaryScreen", return_value=screen):
            dialog = show_calibration_overlay(
                background=Image.new("RGB", (1920, 1080)),
                story_region=DialogRegion(0, 0, 1, 1),
                recognizer=lambda _image: OCRResult("Mira", "Hello.", 95, "gray", 1),
                story_recognizer=Mock(),
            )
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        self.wait_for(dialog.save_button.isEnabled)
        self.assertTrue(dialog.check_scene_button.isVisible())
        self.assertTrue(available.contains(dialog.geometry()), dialog.geometry())
        for button in (dialog.undo_button, dialog.cancel_button, dialog.save_button):
            rect = button.rect().translated(button.mapToGlobal(button.rect().topLeft()))
            self.assertTrue(available.contains(rect), rect)

    def test_scene_toggle_and_undo_restore_saved_bounds_in_draft(self):
        dialog = self.editor(discover_text_layouts=False, draft=True)
        selected = []
        dialog.selected.connect(selected.append)
        original = dialog.canvas.areas
        self.assertFalse(original.enabled)
        self.assertEqual(original.scene, DialogRegion(0, 0.1, 1, 0.9))
        self.assertFalse(dialog.scene_toggle.isChecked())
        self.assertFalse(dialog.undo_button.isEnabled())
        dialog.scene_toggle.click()
        self.assertEqual(
            dialog.canvas.areas, ReadingAreas(original.dialogue, original.scene, True)
        )
        self.assertTrue(dialog.undo_button.isEnabled())
        dialog.undo_button.click()
        self.assertEqual(dialog.canvas.areas, original)
        self.assertFalse(dialog.scene_toggle.isChecked())
        self.assertFalse(dialog.undo_button.isEnabled())
        self.assertEqual(selected, [])
        self.wait_for(dialog.save_button.isEnabled)
        self.assertEqual(dialog.save_button.text(), "Use areas")
        dialog.save_button.click()
        self.assertEqual(selected, [original])

    def test_first_scene_opt_in_proposes_bounds_without_running_scene_ocr(self):
        check_scene = Mock()
        dialog = self.editor(story_region=None, story_recognizer=check_scene)
        self.wait_for(dialog.save_button.isEnabled)
        self.assertFalse(dialog.scene_toggle.isChecked())
        self.assertFalse(dialog.check_scene_button.isVisible())
        self.assertIsNone(dialog.canvas.areas.scene)
        dialog.scene_toggle.click()
        areas = dialog.canvas.areas
        self.assertTrue(areas.enabled)
        self.assertTrue(areas.scene.contains(areas.dialogue))
        self.assertTrue(dialog.check_scene_button.isVisible())
        self.assertTrue(dialog.check_scene_button.isEnabled())
        check_scene.assert_not_called()
        dialog.undo_button.click()
        self.assertFalse(dialog.check_scene_button.isVisible())
        self.assertIsNone(dialog.canvas.areas.scene)

    def test_failed_save_keeps_edits_and_retries_without_another_preview(self):
        recognize = Mock(return_value=OCRResult("Mira", "Hello.", 95, "gray", 1))
        save = Mock(side_effect=[OSError("disk <full>"), None])
        dialog = self.editor(recognizer=recognize, save_areas=save)
        selected, failures, closed = [], [], []
        dialog.selected.connect(selected.append)
        dialog.save_failed.connect(failures.append)
        dialog.closed.connect(
            lambda: closed.append((dialog.saved_areas, dialog.save_error))
        )
        dialog.scene_toggle.click()
        self.wait_for(dialog.save_button.isEnabled)
        areas = dialog.canvas.areas
        dialog.save_button.click()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.canvas.areas, areas)
        self.assertFalse(areas.enabled)
        self.assertIsNone(dialog.saved_areas)
        self.assertIn("disk <full>", dialog.save_error)
        self.assertTrue(dialog.warning.isVisible())
        self.assertEqual(dialog.warning.text(), dialog.save_error)
        self.assertEqual(dialog.warning.textFormat(), Qt.TextFormat.PlainText)
        self.assertEqual(failures, [dialog.save_error])
        self.assertEqual(selected, [])
        self.assertEqual(closed, [])
        self.assertTrue(dialog.save_button.isEnabled())
        dialog.save_button.click()
        self.assertEqual(
            [call.args for call in save.call_args_list], [(areas,), (areas,)]
        )
        self.assertEqual(selected, [areas])
        self.assertEqual(closed, [(areas, None)])
        self.assertFalse(dialog.isVisible())
        recognize.assert_called_once()

    def test_slow_ocr_keeps_qt_responsive_and_prevents_premature_save(self):
        started, release, heartbeat = Event(), Event(), Event()

        def recognize(_image):
            started.set()
            release.wait(5)
            return OCRResult("Mira", "Hello.", 95, "gray", 1)

        pool = QThreadPool()
        save = Mock()
        with release_and_wait_for_pool(pool, release):
            dialog = self.editor(
                thread_pool=pool, recognizer=recognize, save_areas=save
            )
            self.assertFalse(dialog.save_button.isEnabled())
            self.wait_for(started.is_set)
            QTimer.singleShot(0, heartbeat.set)
            self.wait_for(heartbeat.is_set)
            self.assertTrue(dialog.runner.active)
            self.assertTrue(dialog.progress.isVisible())
            self.assertFalse(dialog.save_button.isEnabled())
            dialog.save_button.click()
            dialog.accept()
            self.assertTrue(dialog.isVisible())
            save.assert_not_called()
            release.set()
            self.wait_for(dialog.save_button.isEnabled)
            self.assertFalse(dialog.progress.isVisible())
            self.assertIn("Hello.", dialog.result_text.toPlainText())
            save.assert_not_called()

    def test_edits_debounce_native_crops_and_supersede_a_running_preview(self):
        image = Image.new("RGB", (800, 600), "navy")
        image.paste("gold", (80, 420, 83, 570))
        started, release = Event(), Event()
        crops = []

        def recognize(crop):
            crops.append(crop)
            if len(crops) == 1:
                started.set()
                release.wait(5)
                return OCRResult("Mira", "Old line.", 95, "gray", 1)
            return OCRResult("Mira", "Updated line.", 95, "gray", 1)

        pool = QThreadPool()
        pool.setMaxThreadCount(2)
        with release_and_wait_for_pool(pool, release):
            dialog = self.editor(
                thread_pool=pool,
                background=image,
                recognizer=recognize,
                discover_text_layouts=False,
            )
            self.wait_for(started.is_set)
            for _ in range(3):
                QTest.keyClick(
                    dialog.canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier
                )
                self.assertFalse(dialog.save_button.isEnabled())
            self.wait_for(dialog.save_button.isEnabled)
            self.assertEqual(
                crops,
                [image.crop((80, 420, 720, 570)), image.crop((83, 420, 723, 570))],
            )
            self.assertIn("Updated line.", dialog.result_text.toPlainText())
        self.application.processEvents()
        self.assertIn("Updated line.", dialog.result_text.toPlainText())
        self.assertNotIn("Old line.", dialog.result_text.toPlainText())

    def test_close_cancels_debounced_preview_before_it_reaches_the_worker(self):
        recognize = Mock(return_value=OCRResult("Mira", "Hello.", 95, "gray", 1))
        dialog = self.editor(recognizer=recognize, discover_text_layouts=False)
        self.wait_for(dialog.save_button.isEnabled)
        QTest.keyClick(dialog.canvas, Qt.Key.Key_Right)
        self.assertFalse(dialog.save_button.isEnabled())
        self.assertNotIn("Hello.", dialog.result_text.toPlainText())
        dialog.close()
        self.assertFalse(dialog._debounce.isActive())
        recognize.assert_called_once()

    def test_cancel_close_and_escape_discard_pending_results_and_edits(self):
        for action in ("cancel", "close", "escape"):
            with self.subTest(action=action):
                started, release = Event(), Event()

                def recognize(_image):
                    started.set()
                    release.wait(5)
                    return OCRResult("Mira", "Late text", 95, "gray", 1)

                pool = QThreadPool()
                save, selected, closed = Mock(), Mock(), Mock()
                with release_and_wait_for_pool(pool, release):
                    dialog = self.editor(
                        thread_pool=pool, recognizer=recognize, save_areas=save
                    )
                    dialog.selected.connect(selected)
                    dialog.closed.connect(closed)
                    dialog.scene_toggle.click()
                    self.wait_for(started.is_set)
                    if action == "escape":
                        QTest.keyClick(dialog.canvas, Qt.Key.Key_Escape)
                    elif action == "cancel":
                        dialog.cancel_button.click()
                    else:
                        dialog.close()
                    self.assertFalse(dialog.runner.active)
                    self.assertFalse(dialog.isVisible())
                self.application.processEvents()
                self.assertNotIn("Late text", dialog.result_text.toPlainText())
                self.assertIsNone(dialog.saved_areas)
                closed.assert_called_once_with()
                selected.assert_not_called()
                save.assert_not_called()

    def test_cancelled_editor_releases_stalled_ocr_worker(self):
        from tests.ocr.test_worker import hanging_worker
        from vntts.ocr import worker as ocr_worker

        ocr_worker.close_ocr_worker()
        ocr_worker.open_ocr_worker()
        self.addCleanup(ocr_worker.open_ocr_worker)
        self.addCleanup(ocr_worker.close_ocr_worker)
        pool = QThreadPool()
        pool.setMaxThreadCount(1)
        try:
            with patch.object(ocr_worker, "_worker_main", hanging_worker):
                dialog = DialogRegionOverlay(
                    background=Image.new("RGB", (800, 450)), thread_pool=pool
                )
                self.addCleanup(dialog.deleteLater)
                self.addCleanup(dialog.close)
                dialog.show()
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
        finally:
            ocr_worker.cancel_pending_ocr()
            pool.waitForDone(6_000)

    def test_macos_editor_remains_visible_when_application_loses_focus(self):
        for platform in ("darwin", "win32"):
            with self.subTest(platform=platform):
                dialog = self.editor(platform=platform)
                self.assertEqual(
                    dialog.testAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow),
                    platform == "darwin",
                )
                dialog.close()


if __name__ == "__main__":
    unittest.main()
