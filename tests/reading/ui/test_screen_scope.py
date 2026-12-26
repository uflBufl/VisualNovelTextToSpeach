import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from PySide6.QtCore import QObject

from vntts.app import AppSignals
from vntts.capture.targets import DisplayCaptureTarget
from vntts.reading.ui.scope import LiveScopeController
from vntts.settings import AppSettings


class ScreenLiveScopeTest(unittest.TestCase):
    def setUp(self):
        self.controller = SimpleNamespace(
            settings=AppSettings(capture_mode="screen", game_window_title=None),
            capture_target=DisplayCaptureTarget(),
            observation_serial=0,
            live_scope_identification_failure=None,
            capture=Mock(
                is_game_focused=Mock(side_effect=AssertionError("Window focus"))
            ),
            prepare_live_scope=Mock(),
            unresolved_live_speakers=Mock(return_value=()),
        )
        self.tray = QObject()
        self.tray.controller = self.controller
        self.tray.signals = AppSignals()
        self.tray.suspend_voice_auditions = Mock()
        self.tray.session_owner = SimpleNamespace(generation=0)
        self.tray.lifecycle = Mock(may_continue=Mock(return_value=True))
        self.tray.reading_controls = Mock()
        self.tray._toggle_controller_live = Mock()
        self.tray.set_status = Mock()
        self.scope = LiveScopeController(self.tray)
        self.scope.runner = Mock(active=False)
        self.scope.identify()
        self.match = Mock(accept=Mock(return_value=True))

    def test_completed_screen_scope_starts_without_window_focus(self):
        self.scope.finished(self.match, None)
        self.match.accept.assert_called_once_with()
        self.tray._toggle_controller_live.assert_called_once_with()
        self.controller.capture.is_game_focused.assert_not_called()
        self.assertFalse(self.scope.waiting_for_focus)

    def test_screen_scope_retry_never_waits_for_window_focus(self):
        self.scope.runner.start.reset_mock()
        self.scope.retry_when_focused()
        self.scope.runner.start.assert_called_once_with(
            self.controller.prepare_live_scope,
            cancellation=self.scope.request.cancellation,
        )
        self.controller.capture.is_game_focused.assert_not_called()
        self.assertFalse(self.scope.waiting_for_focus)

    def test_cancelled_screen_scope_cannot_start(self):
        self.scope.request.cancellation.set()
        self.scope.finished(self.match, None)
        self.match.accept.assert_not_called()
        self.tray._toggle_controller_live.assert_not_called()
        self.tray.set_status.assert_called_with("Live reading start cancelled")

    def test_replaced_display_source_cannot_start(self):
        self.controller.capture_target = DisplayCaptureTarget()
        self.scope.finished(self.match, None)
        self.match.accept.assert_not_called()
        self.tray._toggle_controller_live.assert_not_called()
        self.assertIn("capture source changed", self.tray.set_status.call_args.args[0])
