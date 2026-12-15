"""Reading retries belong to the requested story and capture target."""

from threading import Thread
from unittest.mock import call, patch

from tests.qt_task_fixtures import ManualThreadPool
from tests.reading.ui.test_preparation_lifecycle import ReadingTrayTestCase
from vntts.capture.window import WindowNotFoundError


class ReadingStartupTest(ReadingTrayTestCase):
    def _window_tray(self):
        tray, controller, panel, saved = self._tray()
        tray.settings = controller.settings = saved.updated(
            capture_mode="window", game_window_title="Game"
        )
        panel.current_settings = panel.current_settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        tray.set_ready(True)
        return tray, controller, panel

    def test_saved_story_start_supersedes_failed_progressive_start(self):
        tray, controller, panel = self._window_tray()
        saved = self._progress_settings("saved", tray.settings)
        tray.settings = controller.settings = saved
        controller.check_reading_window.side_effect = [WindowNotFoundError(), None]
        with patch.object(tray.live_scope, "start", return_value=True) as start:
            tray._read_prepared_story(True)
            start.assert_not_called()
            self.assertIsNotNone(tray.reading_controls.state().window_hint)
            panel.current_settings = None
            tray._read_prepared_story(False)
        start.assert_called_once_with()
        self.assertEqual(controller.settings, saved)
        self.assertIsNone(tray.preparation_reading.selected)
        self.assertIsNone(tray.reading_controls.state().window_hint)

    def test_new_target_is_checked_before_allowing_window_rebinding(self):
        tray, controller, panel = self._window_tray()
        controller.check_reading_window.side_effect = WindowNotFoundError()
        tray._read_prepared_story(True)
        panel.current_settings = panel.current_settings.updated(
            game_window_title="Another game"
        )
        tray._read_prepared_story(True)
        tray.dashboard.live_button.click()
        self.assertEqual(
            controller.check_reading_window.call_args_list,
            [
                call("Game", retry=False),
                call("Another game", retry=False),
                call("Another game", retry=True),
            ],
        )
        controller.toggle_live.assert_not_called()

    def test_window_lost_during_warm_attachment_retries_the_requested_story(self):
        tray, controller, panel = self._window_tray()
        # A change in the voice manifest would require a cold start.
        controller.settings = controller.settings.updated(
            voice_manifest=panel.current_settings.voice_manifest
        )
        apply = controller.apply_settings.side_effect
        controller.apply_settings.side_effect = WindowNotFoundError("Window closed")
        with (
            patch.object(tray, "show_error") as generic_error,
            patch.object(tray.live_scope, "start", return_value=True) as start,
        ):
            tray._read_prepared_story(True)
            start.assert_not_called()
            controller.apply_settings.assert_called_once()
            generic_error.assert_not_called()
            self.assertIsNotNone(tray.reading_controls.state().window_hint)
            controller.apply_settings.side_effect = apply
            tray.dashboard.live_button.click()
        start.assert_called_once_with()
        self.assertEqual(controller.settings, panel.current_settings)
        self.assertIsNone(tray.reading_controls.state().window_hint)

    def test_reported_window_failure_before_settings_apply_keeps_requested_story(self):
        tray, controller, panel = self._window_tray()
        controller.is_ready = False
        tray.set_ready(False)
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool

        def fail_before_apply(*_args, **_kwargs):
            tray.report_controller_error(WindowNotFoundError("Window closed"))
            return False

        controller.apply_settings.side_effect = fail_before_apply
        tray._read_prepared_story(True)
        pool.run_next()
        self.application.processEvents()
        self.assertIsNotNone(tray.reading_controls.state().window_hint)
        self.assertEqual(controller.settings, tray.settings)
        tray.dashboard.live_button.click()
        self.assertEqual(tray.lifecycle.reading_start.settings, panel.current_settings)
        controller.toggle_live.assert_not_called()

    def test_screen_start_retires_window_error_before_checking_model(self):
        tray, controller, _panel = self._window_tray()
        controller.check_reading_window.side_effect = WindowNotFoundError()
        tray._read_prepared_story(True)
        self.assertIsNotNone(tray.reading_controls.state().window_hint)
        screen = tray.settings.updated(capture_mode="screen", live_model_selected=False)
        tray.prepare_reading(start_live=True, reading_settings=screen)
        self.assertIsNone(tray.reading_controls.state().window_hint)
        self.assertIsNone(tray.last_controller_error)
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_queued_window_error_cannot_block_new_screen_capture(self):
        tray, controller, _panel = self._window_tray()
        pool = ManualThreadPool()
        tray.configuration_runner.thread_pool = pool
        worker = Thread(
            target=tray.report_controller_error, args=(WindowNotFoundError(),)
        )
        worker.start()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        tray.settings = tray.settings.updated(capture_mode="screen")
        tray._start_configuration_apply(
            tray.settings, progress_status=None, success_status=None
        )
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(controller.settings.capture_mode, "screen")
        state = tray.reading_controls.state()
        self.assertIsNone(state.window_hint)
        self.assertTrue(state.can_read)
        self.assertIsNone(tray.last_controller_error)
