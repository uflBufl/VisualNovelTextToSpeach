"""Live diagnostics coordinates one capture with the active reading source."""

from threading import Event
from unittest.mock import Mock, patch

from PIL import Image

from tests.qt_task_fixtures import ManualThreadPool
from tests.reading.ui.test_preparation_lifecycle import ReadingTrayTestCase
from vntts.app import TrayApplication
from vntts.capture.native import capture_cancelled
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.diagnostics import DiagnosticSnapshot
from vntts.ocr.regions import CaptureRegionNeedsCalibration, DialogRegion
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.areas import ReadingAreas
from vntts.settings import AppSettings


class LiveDiagnosticsTest(ReadingTrayTestCase):
    def _open(self, *, mode="screen", controller=None, saved=None):
        settings = AppSettings(
            capture_mode=mode, game_window_title="Game", onboarding_completed=True
        )
        if controller is None:
            controller = Mock(
                settings=settings,
                is_ready=False,
                is_live_running=False,
                is_one_shot_read_running=False,
            )
            controller.runtime_control_snapshot.return_value = {}
            controller.get_latest_diagnostic.return_value = None
            controller.inspect_current_dialog.return_value = DiagnosticSnapshot(
                None, text="New frame"
            )
            controller.commit_diagnostic_snapshot.side_effect = lambda value: value

        tray = TrayApplication(
            self.application,
            saved or settings,
            controller_factory=Mock(return_value=controller),
        )
        self.trays.append(tray)
        tray.speech_runtime_timer.stop()
        self.pool = ManualThreadPool()
        tray.live_diagnostics.runner.thread_pool = self.pool
        tray.configuration_runner.thread_pool = self.pool
        self.enterContext(
            patch(
                "vntts.reading.ui.diagnostics.macos_permission_warnings",
                return_value=[],
            )
        )
        self.enterContext(
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True},
            )
        )
        self.timer = self.enterContext(patch("vntts.reading.ui.diagnostics.QTimer"))
        tray.live_diagnostics.open()
        dialog = tray.live_diagnostics.dialog
        self.panels.append(dialog)
        return tray, dialog

    def _queue(self, dialog):
        dialog.request_refresh()
        self.timer.singleShot.call_args.args[-1]()
        self.assertTrue(dialog.refresh_in_flight)

    def test_reload_restores_a_concealed_screen_and_retires_queued_work(self):
        tray, dialog = self._open(
            saved=AppSettings(capture_mode="window", game_window_title="Game")
        )
        self._queue(dialog)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(self.timer.singleShot.call_args.args[0], 200)
        generation = dialog.refresh_generation
        token = tray._begin_controller_lifecycle()
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.refresh_in_flight)
        self.assertFalse(dialog.refresh_timer.isActive())
        self.assertFalse(dialog.refresh_button.isEnabled())
        self.pool.run_next()
        tray.controller.inspect_current_dialog.assert_not_called()
        self.assertTrue(tray._finish_controller_lifecycle(token))
        self._queue(dialog)
        dialog._refresh_timed_out(generation)
        self.pool.run_next()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.text.text(), "New frame")

    def test_timeout_and_close_do_not_capture_from_a_retired_queue(self):
        tray, dialog = self._open()
        self._queue(dialog)
        dialog._refresh_timed_out(dialog.refresh_generation)
        self.assertFalse(tray.live_diagnostics.runner.active)
        self.assertTrue(dialog.isVisible())
        self._queue(dialog)
        dialog.reject()
        tray.live_diagnostics.open()
        self._queue(dialog)
        self.pool.run_next()
        self.pool.run_next()
        tray.controller.inspect_current_dialog.assert_not_called()
        self.assertTrue(dialog.refresh_in_flight)
        self.pool.run_next()
        self.assertEqual(dialog.text.text(), "New frame")
        tray.controller.commit_diagnostic_snapshot.assert_called_once()

    def test_warning_during_screen_delay_aborts_the_capture(self):
        tray, dialog = self._open()
        dialog.request_refresh()
        delayed = self.timer.singleShot.call_args.args[-1]
        dialog.set_warning("Unable to stop reading.")
        delayed()
        self.assertTrue(dialog.isVisible())
        self.assertTrue(dialog.refresh_button.isEnabled())
        self.assertEqual(self.pool.tasks, [])
        tray.controller.inspect_current_dialog.assert_not_called()

    def test_permission_and_commit_errors_allow_retry_without_losing_last_frame(self):
        tray, dialog = self._open()
        dialog.set_snapshot(DiagnosticSnapshot(None, text="Previous frame"))
        with patch(
            "vntts.reading.ui.diagnostics.get_macos_permission_status",
            side_effect=RuntimeError("Could not check permissions"),
        ):
            dialog.request_refresh()
        self.timer.singleShot.assert_not_called()
        self.assertIn("Could not check permissions", dialog.warning.toPlainText())
        self.assertTrue(dialog.refresh_button.isEnabled())
        tray.controller.commit_diagnostic_snapshot.side_effect = [
            RuntimeError("Unable to store this result"),
            DiagnosticSnapshot(None, text="Retry succeeded"),
        ]
        self._queue(dialog)
        self.pool.run_next()
        self.assertTrue(dialog.isVisible())
        self.assertIn("Unable to store this result", dialog.warning.toPlainText())
        self.assertEqual(dialog.text.text(), "Previous frame")
        self._queue(dialog)
        self.pool.run_next()
        self.assertTrue(dialog.warning.isHidden())
        self.assertEqual(dialog.text.text(), "Retry succeeded")

    def test_screen_calibration_holds_the_concealed_window_until_restoration(self):
        tray, dialog = self._open()
        tray.support_dialog = Mock()
        self._queue(dialog)
        with patch("vntts.reading.ui.calibration.QTimer"):
            tray.reading_calibration.start()
            self.assertFalse(dialog.refresh_in_flight)
            self.assertFalse(tray.live_diagnostics.runner.active)
            tray.open_support_diagnostics()
            launcher = tray.support_dialog.set_launcher_result
            self.assertEqual(launcher.call_args.args[:2], ("diagnostics", False))
            self.assertFalse(dialog.isVisible())
            self.pool.run_next()
            tray.controller.inspect_current_dialog.assert_not_called()
            tray.reading_calibration.cancel()
        self.assertTrue(dialog.isVisible())
        self.assertTrue(dialog.refresh_button.isEnabled())
        tray.open_support_diagnostics()
        self.assertEqual(launcher.call_args.args[:2], ("diagnostics", True))

    def test_window_calibration_retries_after_scene_settings_are_applied(self):
        tray, dialog = self._open(mode="window")
        self._queue(dialog)
        self.assertTrue(dialog.isVisible())
        calibration = tray.reading_calibration
        calibration.runner.thread_pool = self.pool
        areas = ReadingAreas(
            DialogRegion(0, 0.7, 1, 0.3),
            DialogRegion(0, 0, 1, 1),
            not tray.settings.discover_text_layouts,
        )
        with (
            patch("vntts.reading.ui.calibration.QTimer") as timer,
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(None, Image.new("RGB", (640, 480))),
            ),
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor,
            patch.object(tray, "_save_settings_candidate"),
        ):
            calibration.start()
            self.assertFalse(dialog.refresh_in_flight)
            timer.singleShot.call_args.args[-1]()
            self.pool.run_next()
            self.pool.run_next()
            tray.controller.inspect_current_dialog.assert_not_called()
            editor.call_args.kwargs["save_areas"](areas)
            editor.return_value.saved_areas = areas
            editor.return_value.closed.connect.call_args.args[0]()
            self.assertTrue(tray.configuration_runner.active)
            self.assertFalse(dialog.refresh_in_flight)
            self.timer.singleShot.reset_mock()
            self.pool.run_next()
            self.timer.singleShot.assert_called_once()
            self.timer.singleShot.call_args.args[-1]()
            self.pool.run_next()
        tray.controller.inspect_current_dialog.assert_called_once()
        self.assertEqual(dialog.text.text(), "New frame")

    def test_calibration_error_offers_the_area_editor_then_allows_a_retry(self):
        tray, dialog = self._open()
        tray.controller.inspect_current_dialog.side_effect = [
            CaptureRegionNeedsCalibration("The saved capture area needs calibration."),
            DiagnosticSnapshot(None, text="Retry"),
        ]
        self._queue(dialog)
        self.pool.run_next()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(dialog.warning_remediation, "story-area")
        with patch.object(tray.reading_calibration, "start") as calibrate:
            dialog.warning_action.click()
            calibrate.assert_called_once_with()
        self._queue(dialog)
        self.pool.run_next()
        self.assertTrue(dialog.warning.isHidden())
        self.assertEqual(dialog.text.text(), "Retry")

    def test_apply_clears_the_previous_games_snapshot_and_late_notification(self):
        settings = AppSettings(
            capture_mode="window", game_window_title="Game", onboarding_completed=True
        )
        controller = AppController(settings)
        controller.select_game_window(WindowInfo(1, "Game", 10), bind_current=True)
        snapshot = controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(
                Image.new("RGB", (40, 20)), text="First game", confidence=95
            )
        )
        tray, dialog = self._open(mode="window", controller=controller)
        tray.live_diagnostics.update(snapshot)
        self.assertEqual(dialog.text.text(), "First game")
        controller.select_game_window(WindowInfo(2, "Game", 20))
        tray._start_configuration_apply(
            settings, progress_status=None, success_status=None
        )
        self.pool.run_next()
        self.assertIsNone(controller.get_latest_diagnostic())
        tray.signals.diagnostics_changed.emit(snapshot)
        self.assertIsNone(dialog.source_pixmap)
        self.assertEqual(dialog.text.text(), "")
        self.assertNotIn("OCR confidence", tray.dashboard._report)
        dialog.close()
        tray.live_diagnostics.open()
        self.assertIsNone(dialog.last_capture_time)
        self.assertFalse(dialog.enlarge_button.isEnabled())

    def test_in_place_retry_retires_the_frame_queued_by_the_previous_window(self):
        settings = AppSettings(
            capture_mode="window", game_window_title="Game", onboarding_completed=True
        )
        first, second = WindowInfo(1, "Game", 10), WindowInfo(2, "Game", 20)
        backend = Mock()
        backend.get_window.return_value = first
        backend.list_windows.return_value = [second]
        controller = AppController(
            settings,
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        controller.select_game_window(first, bind_current=True)
        tray, dialog = self._open(mode="window", controller=controller)
        inspect = controller.inspect_current_dialog = Mock(
            side_effect=[
                DiagnosticSnapshot(None, text="First game"),
                DiagnosticSnapshot(None, text="Old queued frame"),
                DiagnosticSnapshot(None, text="Second game"),
            ]
        )
        self._queue(dialog)
        self.assertTrue(tray.reading_startup.window_available(settings))
        self.pool.run_next()
        self.assertEqual(dialog.text.text(), "First game")
        self.assertFalse(inspect.call_args.kwargs["cancel"].is_set())

        # A ready reader can retry after OCR completes, before Qt delivers it.
        self._queue(dialog)
        backend.get_window.return_value = None
        tray.reading_startup.retry_settings = settings

        def rebind(active):
            if not active:
                tray.reading_startup.window_available(settings)

        runner = tray.live_diagnostics.runner
        runner.activeChanged.connect(rebind)
        self.pool.run_next()
        runner.activeChanged.disconnect(rebind)
        self.assertEqual(controller.selected_game_window, second)
        self.assertTrue(inspect.call_args.kwargs["cancel"].is_set())
        self.assertIsNone(controller.get_latest_diagnostic())
        self.assertFalse(dialog.refresh_in_flight)
        self.assertEqual(dialog.text.text(), "")
        self.assertNotIn("OCR confidence", tray.dashboard._report)
        self._queue(dialog)
        self.pool.run_next()
        self.assertEqual(dialog.text.text(), "Second game")

    def test_source_change_during_concealment_restores_window_without_capture(self):
        tray, dialog = self._open()
        dialog.request_refresh()
        self.assertFalse(dialog.isVisible())
        tray.controller.capture.identity.return_value = object()
        self.timer.singleShot.call_args.args[-1]()
        self.assertFalse(dialog.refresh_in_flight)
        self.assertTrue(dialog.isVisible())
        self.assertEqual(self.pool.tasks, [])

    def test_cancel_during_ocr_does_not_resolve_a_story_line_or_publish_it(self):
        controller = AppController(AppSettings(discover_text_layouts=False))
        self.addCleanup(controller.shutdown)
        cancelled = Event()

        def recognize(*args, **kwargs):
            signal = capture.call_args.kwargs["cancel"]
            self.assertFalse(capture_cancelled(signal))
            self.assertFalse(kwargs["cancelled"]())
            cancelled.set()
            self.assertTrue(capture_cancelled(signal))
            self.assertTrue(kwargs["cancelled"]())
            return OCRResult("Ada", "Obsolete line", 98, "dialogue", 1)

        with (
            patch(
                "vntts.dialog_capture.capture_dialog",
                return_value=(Image.new("RGB", (80, 40)), None),
            ) as capture,
            patch(
                "vntts.dialog_capture.recognize_dialog_image_result",
                side_effect=recognize,
            ),
            patch.object(controller.recognition, "resolve_text") as resolve,
        ):
            with self.assertRaises(OCRPreviewCancelled):
                controller.inspect_current_dialog(cancel=cancelled)
        resolve.assert_not_called()
        self.assertIsNone(controller.get_latest_diagnostic())
