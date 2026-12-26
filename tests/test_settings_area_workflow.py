import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEventLoop, QObject, QPoint, Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.pocket_model_fixtures import pocket_model_readiness  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from vntts.application_lifecycle import ApplicationLifecycle  # noqa: E402
from vntts.calibration import show_calibration_overlay  # noqa: E402
from vntts.capture.window import (  # noqa: E402
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
)
from vntts.configuration_apply import ConfigurationApplyMixin  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.ocr.result import OCRResult  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.reading.ui.calibration import ReadingCalibration  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402
from vntts.settings_ui.dialog import SettingsDialog  # noqa: E402


class WorkflowOwner(ConfigurationApplyMixin, QObject):
    def __init__(self):
        super().__init__()
        self.application = QApplication.instance()
        self.lifecycle = ApplicationLifecycle(Mock())
        self.live_diagnostics = Mock(dialog=None)
        self.readiness_dialog = None
        self.controller = Mock(is_live_running=False)
        self.settings = AppSettings()
        self.set_status = Mock()
        self.show_error = Mock()
        self._accept_settings = Mock()
        self.live_stop_runner = Mock(active=False)
        self._needs_modal_stop = Mock(return_value=False)
        self._create_settings_dialog = Mock()
        self.reading_calibration = ReadingCalibration(self)
        self.pool = ManualThreadPool()
        self.reading_calibration.runner.thread_pool = self.pool


class SettingsAreaWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.enterContext(pocket_model_readiness(False))
        self.original = DialogRegion(0.1, 0.7, 0.8, 0.2)
        self.dialog = SettingsDialog(
            AppSettings(screenshot_directory=directory, discover_text_layouts=False),
            dialogue_region=self.original,
        )
        self.addCleanup(self.dialog.deleteLater)
        self.owner = WorkflowOwner()
        self.calibration = self.owner.reading_calibration
        self.addCleanup(self.calibration.shutdown)
        self.capture_preview = self.enterContext(
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(
                    WindowGeometry(100, 100, 640, 480),
                    Image.new("RGB", (640, 480), "white"),
                ),
            )
        )
        self.timer = self.enterContext(patch("vntts.reading.ui.calibration.QTimer"))
        self.timer.singleShot.side_effect = self._settle

    def _settle(self, delay, receiver, callback):
        if delay:
            callback()
            self.owner.pool.run_next()
        else:
            QTimer.singleShot(0, receiver, callback)

    def test_settings_keeps_the_same_draft_until_the_queued_return(self):
        for outcome in ("cancel", "capture-error", "busy"):
            with (
                self.subTest(outcome=outcome),
                patch.object(self.owner, "_edit_settings") as reopen,
                patch(
                    "vntts.reading.ui.calibration.show_calibration_overlay"
                ) as factory,
            ):
                self.timer.singleShot.side_effect = None
                self.owner.lifecycle.busy = outcome == "busy"
                self.calibration.edit_settings(self.dialog)
                if outcome != "busy":
                    self.timer.singleShot.call_args.args[-1]()
                    if outcome == "capture-error":
                        with patch(
                            "vntts.reading.ui.calibration.capture_calibration_preview",
                            side_effect=RuntimeError("capture failed"),
                        ):
                            self.owner.pool.run_next()
                        factory.assert_not_called()
                        self.owner.show_error.assert_called_once_with(
                            "Unable to capture the game image: capture failed"
                        )
                    else:
                        self.owner.pool.run_next()
                        factory.return_value.closed.connect.call_args.args[0]()
                resume = self.timer.singleShot.call_args.args[-1]
                self.owner.lifecycle.busy = False
                self.owner.open_settings()
                self.owner._create_settings_dialog.assert_not_called()
                reopen.assert_not_called()
                resume()
                resume()
                reopen.assert_called_once_with(
                    self.dialog, areas=self.dialog.area_edits
                )
                self.assertFalse(self.calibration.active)

    def test_changed_duplicate_window_discards_queued_capture_result(self):
        self.timer.singleShot.side_effect = None
        mode = self.dialog.capture_mode
        mode.setCurrentIndex(mode.findData("window"))
        windows = [WindowInfo(1, "Game", 10), WindowInfo(2, "Game", 20)]
        with patch("vntts.settings_ui.dialog.list_windows", return_value=windows):
            self.dialog.refresh_windows()
        picker = self.dialog.game_window
        for error in (None, WindowNotFoundError("The previous window closed")):
            with (
                self.subTest(error=error),
                patch.object(self.owner, "_edit_settings"),
                patch(
                    "vntts.reading.ui.calibration.show_calibration_overlay"
                ) as editor,
            ):
                self.capture_preview.side_effect = error
                self.owner.show_error.reset_mock()
                picker.setCurrentIndex(0)
                self.assertEqual(picker.selected_window(), windows[0])
                self.calibration.edit_settings(self.dialog)
                self.timer.singleShot.call_args.args[-1]()
                picker.setCurrentIndex(1)
                self.assertEqual(picker.selected_window(), windows[1])
                self.owner.pool.run_next()
                editor.assert_not_called()
                self.owner.show_error.assert_called_once_with(
                    "Unable to capture the game image: The selected game changed. "
                    "Edit the reading areas again."
                )
                self.assertEqual(self.dialog.area_edits, {})
                self.timer.singleShot.call_args.args[-1]()

    def test_quit_waits_for_stories_before_reopening_the_settings_draft(self):
        self.timer.singleShot.side_effect = None
        self.calibration.edit_settings(self.dialog)
        self.timer.singleShot.call_args.args[-1]()
        lifecycle = self.owner.lifecycle
        lifecycle.advance_quit(voices_open=False, stories_open=True)
        with (
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor,
            patch.object(self.owner, "_edit_settings") as reopen,
        ):
            self.owner.pool.run_next()
            editor.assert_not_called()
            self.assertTrue(self.calibration.settings_pending)
            reopen.assert_not_called()
            self.assertTrue(lifecycle.stories_close_cancelled())
            self.calibration.resume_settings()
            self.timer.singleShot.call_args.args[-1]()
            reopen.assert_called_once_with(self.dialog, areas={})

    def test_shutdown_retires_queued_settings_return(self):
        self.timer.singleShot.side_effect = None
        self.owner.lifecycle.busy = True
        self.calibration.edit_settings(self.dialog)
        resume = self.timer.singleShot.call_args.args[-1]
        with (
            patch.object(self.dialog, "reject") as reject,
            patch.object(self.owner, "_edit_settings") as reopen,
        ):
            self.owner.lifecycle.begin_shutdown()
            self.calibration.shutdown()
            resume()
            reject.assert_called_once_with()
            reopen.assert_not_called()
        self.assertFalse(self.calibration.active)

    def test_changed_capture_source_rejects_stale_editor_draft(self):
        owner = self.owner
        with patch("vntts.reading.ui.calibration.show_calibration_overlay") as factory:
            owner.reading_calibration.edit_settings(self.dialog)
        mode = self.dialog.capture_mode
        mode.setCurrentIndex(mode.findData("window"))
        self.dialog.game_window.setCurrentText("Another game")
        with self.assertRaisesRegex(ValueError, "selected game changed"):
            factory.call_args.kwargs["save_areas"](
                ReadingAreas(self.original, None, False)
            )
        self.assertEqual(self.dialog.area_edits, {})

    def test_scene_preview_uses_unsaved_scrolling_page_mode(self):
        self.dialog.read_screen_pages.setChecked(True)
        self.assertFalse(self.owner.settings.read_screen_pages)
        with patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor:
            self.calibration.edit_settings(self.dialog)

        self.assertTrue(editor.call_args.kwargs["read_screen_pages"])
        recognize = editor.call_args.kwargs["story_recognizer"]
        recognize(Image.new("RGB", (640, 480)), self.original, self.original, None)
        self.assertTrue(
            self.owner.controller.preview_story_area.call_args.kwargs[
                "read_screen_pages"
            ]
        )

    def test_cancel_and_use_areas_return_to_same_settings_until_explicit_save(self):
        dialog = self.dialog
        owner = self.owner
        loop = QEventLoop()
        button = dialog.area_summary.edit_button
        errors = []

        def show_editor(*args, **kwargs):
            self.assertEqual(kwargs["language"], "jpn")
            return show_calibration_overlay(
                *args,
                **kwargs,
                recognizer=lambda image: OCRResult(
                    "Mira", "At midnight.", 96, "test", 1
                ),
            )

        def start():
            dialog.ocr_language.set_code("jpn")
            button.setFocus()
            button.click()
            QTimer.singleShot(0, cancel)

        def cancel():
            editor = owner.reading_calibration.overlay
            editor.scene_toggle.click()
            QTest.keyClick(editor.canvas, Qt.Key.Key_Escape)
            QTimer.singleShot(0, after_cancel)

        def check_return():
            self.assertIsNone(owner.reading_calibration.overlay)
            self.assertTrue(dialog.isVisible())
            self.assertEqual(dialog.navigation.current_section, "Capture and OCR")
            self.assertEqual(dialog.ocr_language.code(), "jpn")
            self.assertIs(dialog.focusWidget(), button)
            owner._accept_settings.assert_not_called()

        def after_cancel():
            check_return()
            self.assertEqual(dialog.area_edits, {})
            self.assertEqual(dialog.capture_areas(), (self.original, None))
            self.assertFalse(dialog.settings().discover_text_layouts)
            button.click()
            QTimer.singleShot(0, edit)

        def edit():
            editor = owner.reading_calibration.overlay
            canvas = editor.canvas
            self.assertFalse(editor.scene_toggle.isChecked())
            center = canvas._box(False).center().toPoint()
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=center)
            QTest.mouseRelease(
                canvas, Qt.MouseButton.LeftButton, pos=center - QPoint(0, 10)
            )
            QTest.keyClick(canvas, Qt.Key.Key_Right, Qt.KeyboardModifier.AltModifier)
            editor.scene_toggle.click()
            self.assertFalse(editor.save_button.isEnabled())
            self.assertEqual(dialog.area_edits, {})
            editor.runner.finished.connect(use_areas)

        def use_areas():
            editor = owner.reading_calibration.overlay
            self.assertIn("At midnight.", editor.result_text.toPlainText())
            self.assertEqual(editor.save_button.text(), "Use areas")
            self.assertTrue(editor.save_button.isEnabled())
            editor.save_button.click()
            QTimer.singleShot(0, finish)

        def finish():
            check_return()
            dialogue, scene = dialog.capture_areas()
            self.assertAlmostEqual(dialogue.left, self.original.left + 1 / 640)
            self.assertLess(dialogue.top, self.original.top)
            self.assertTrue(scene.contains(dialogue))
            self.assertTrue(dialog.settings().discover_text_layouts)
            self.assertEqual(
                dialog.area_summary.status.text(), "Dialogue and scene text"
            )
            dialog.validate_and_accept()
            loop.quit()

        def abort(error):
            errors.append(error)
            owner.lifecycle.shutting_down = True
            if owner.reading_calibration.overlay is not None:
                owner.reading_calibration.overlay.close()
            dialog.reject()
            loop.quit()

        QTimer.singleShot(0, lambda: owner._edit_settings(dialog))
        QTimer.singleShot(0, start)
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        watchdog.timeout.connect(
            lambda: abort(AssertionError("Settings workflow timed out"))
        )
        watchdog.start(5000)
        with (
            patch(
                "vntts.reading.ui.calibration.show_calibration_overlay",
                side_effect=show_editor,
            ),
            patch("sys.excepthook", lambda kind, error, trace: abort(error)),
        ):
            loop.exec()
        watchdog.stop()
        if errors:
            raise errors[0]
        self.assertEqual(
            dialog.area_edits,
            {("screen", None): ReadingAreas(*dialog.capture_areas(), True)},
        )
        owner._accept_settings.assert_called_once_with(dialog, dialog.area_edits)
        owner.show_error.assert_not_called()
