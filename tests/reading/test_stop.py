import unittest
from unittest.mock import Mock, call

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.application_lifecycle import ApplicationLifecycle
from vntts.player_session import PlayerSessionOwner
from vntts.reading.stop import ReadingStopCoordinator, stop_reading


class ReadingStopTest(unittest.TestCase):
    def setUp(self):
        self.controller = Mock(is_live_running=False, is_one_shot_read_running=False)
        self.session = PlayerSessionOwner(self.controller)
        self.lifecycle = ApplicationLifecycle(self.session)
        self.stop = ReadingStopCoordinator(self.lifecycle)

    def test_old_timer_cannot_consume_reused_callback(self):
        open_window, cancelled = Mock(), Mock()
        first = self.stop.before_action(open_window, on_failure=cancelled)
        self.stop.finish(True, None)
        second = self.stop.before_action(open_window)
        self.stop.finish(True, None)
        self.assertFalse(self.stop.dispatch(first))
        cancelled.assert_called_once_with(None)
        open_window.assert_not_called()
        self.assertTrue(self.stop.dispatch(second))
        self.assertFalse(self.stop.dispatch(second))
        open_window.assert_called_once_with()

    def test_dispatch_consumes_action_before_reentrant_stop(self):
        def open_window():
            self.stop.before_action(next_action)

        next_action = Mock()
        first = self.stop.before_action(open_window)
        self.stop.finish(True, None)
        self.assertTrue(self.stop.dispatch(first))
        second = self.stop.finish(True, None)
        self.assertTrue(self.stop.dispatch(second))
        next_action.assert_called_once_with()

    def test_reentrant_cancellation_keeps_the_newer_stop(self):
        open_window, refused = Mock(), Mock()
        self.stop.before_action(
            Mock(), on_failure=lambda _: self.stop.before_action(open_window)
        )
        self.stop.finish(True, None)
        self.assertIsNone(self.stop.before_action(Mock(), on_failure=refused))
        refused.assert_called_once_with(None)
        current = self.stop.finish(True, None)
        self.assertTrue(self.stop.dispatch(current))
        open_window.assert_called_once_with()

    def test_capture_only_wait_cannot_clear_a_failed_speech_drain(self):
        failed = Mock()
        self.stop.before_action(Mock(), on_failure=failed)
        error = TimeoutError()
        self.stop.finish(None, error)
        failed.assert_called_once_with(error)
        capture = self.stop.before_action(Mock(), include_speech=False)
        self.stop.finish(True, None)
        self.assertTrue(self.stop.dispatch(capture))
        self.assertTrue(self.stop.needs_stop(speaking=False, queued=False))
        self.stop.interrupt()
        self.stop.finish(True, None)
        self.assertFalse(self.stop.needs_stop(speaking=False, queued=False))

    def test_stop_reusing_completed_action_does_not_require_another_worker(self):
        reader = self.controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        action = Mock()
        request = self.stop.before_action(action)
        self.assertIsNone(self.stop.interrupt())
        self.assertFalse(reader.resume_after_emergency())
        reader.emergency_stop()
        self.assertIs(self.stop.finish(True, None), request)
        self.assertIsNone(self.stop.interrupt())
        self.assertTrue(self.stop.dispatch(request))
        action.assert_called_once_with()
        self.assertTrue(reader.resume_after_emergency())

    def test_stale_worker_never_interrupts_or_drains_the_next_session(self):
        cancelled = Mock()
        request = self.stop.before_action(Mock(), on_failure=cancelled)
        self.lifecycle.begin()
        self.assertFalse(
            stop_reading(self.session, request.generation, request.include_speech)
        )
        self.assertIsNone(self.stop.finish(False, None))
        self.controller.emergency_stop.assert_not_called()
        self.controller.wait_for_reading.assert_not_called()
        self.stop.shutdown()
        cancelled.assert_called_once_with(None)

    def test_full_stop_also_drains_one_shot_work_without_live_reader(self):
        self.controller.live_reader = None
        self.controller.is_one_shot_read_running = True
        self.assertTrue(self.stop.needs_stop(speaking=False, queued=False))
        request = self.stop.interrupt()
        self.assertTrue(
            stop_reading(self.session, request.generation, request.include_speech)
        )
        self.assertEqual(
            self.controller.method_calls,
            [
                call.schedule_dialog_read.request_cancel(),
                call.emergency_stop(),
                call.wait_for_reading(timeout_seconds=5.0, include_speech=True),
            ],
        )
