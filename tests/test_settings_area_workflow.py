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
from vntts.app import SettingsDialog, TrayApplication  # noqa: E402
from vntts.application_lifecycle import ApplicationLifecycle  # noqa: E402
from vntts.calibration import show_calibration_overlay  # noqa: E402
from vntts.capture.window import WindowGeometry  # noqa: E402
from vntts.configuration_apply import ConfigurationApplyMixin  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.ocr.result import OCRResult  # noqa: E402
from vntts.reading.ui.areas import ReadingAreas  # noqa: E402
from vntts.settings import AppSettings  # noqa: E402


class WorkflowOwner(QObject):
    _edit_settings = ConfigurationApplyMixin._edit_settings
    _pick_settings_area = TrayApplication._pick_settings_area
    _open_calibration_overlay = TrayApplication._open_calibration_overlay
    _calibration_overlay_closed = TrayApplication._calibration_overlay_closed
    restore_control_window = TrayApplication.restore_control_window

    def __init__(self):
        super().__init__()
        self.application = QApplication.instance()
        self._calibration_capture_pending = False
        self.calibration_overlay = None
        self.lifecycle = ApplicationLifecycle(Mock())
        self._calibration_visibility = None
        self._settings_area_dialog = None
        self.diagnostics_dialog = None
        self.controller = Mock()
        self.settings = AppSettings()
        self.set_status = Mock()
        self.show_error = Mock()
        self._accept_settings = Mock()

    def _begin_calibration(self, capture_mode):
        self._open_calibration_overlay(
            WindowGeometry(100, 100, 640, 480), Image.new("RGB", (640, 480), "white")
        )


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

    def test_changed_capture_source_rejects_stale_editor_draft(self):
        owner = WorkflowOwner()
        with patch("vntts.app.show_calibration_overlay") as factory:
            owner._pick_settings_area(self.dialog)
        mode = self.dialog.capture_mode
        mode.setCurrentIndex(mode.findData("window"))
        self.dialog.game_window.setCurrentText("Another game")
        with self.assertRaisesRegex(ValueError, "selected game changed"):
            factory.call_args.kwargs["save_areas"](
                ReadingAreas(self.original, None, False)
            )
        self.assertEqual(self.dialog.area_edits, {})

    def test_cancel_and_use_areas_return_to_same_settings_until_explicit_save(self):
        dialog = self.dialog
        owner = WorkflowOwner()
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
            editor = owner.calibration_overlay
            editor.scene_toggle.click()
            QTest.keyClick(editor.canvas, Qt.Key.Key_Escape)
            QTimer.singleShot(0, after_cancel)

        def check_return():
            self.assertIsNone(owner.calibration_overlay)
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
            editor = owner.calibration_overlay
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
            editor = owner.calibration_overlay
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
            if owner.calibration_overlay is not None:
                owner.calibration_overlay.close()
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
            patch("vntts.app.show_calibration_overlay", side_effect=show_editor),
            patch("sys.excepthook", lambda kind, error, trace: abort(error)),
        ):
            loop.exec()
        watchdog.stop()
        if errors:
            raise errors[0]
        self.assertEqual(dialog.area_edits, {("screen", None): dialog.capture_areas()})
        owner._accept_settings.assert_called_once_with(dialog, dialog.area_edits)
        owner.show_error.assert_not_called()
