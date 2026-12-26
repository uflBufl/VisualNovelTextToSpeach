import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

from tests.reading.test_shutdown import create_reader
from vntts.capture.targets import DisplayCaptureTarget
from vntts.controller import AppController
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings


class ReadingSessionStopTest(unittest.TestCase):
    def configure(self, *, running=True):
        self.status = Mock()
        self.app = AppController(AppSettings(), status_handler=self.status)
        self.ocr_cancel = Mock()
        self.content_cancel = Mock()
        self.app.ocr.cancel_pending = self.ocr_cancel
        self.app.reading_content.cancel_pending = self.content_cancel
        self.reader = self.app.live_reader = create_reader()
        self.app.live_reader_session_id = "previous"
        if running:
            self.reader.workers.capture_future = Future()

    def replace_session(self):
        self.replacement = self.app.live_reader = create_reader()
        self.replacement.workers.capture_future = Future()
        self.assertIsNotNone(
            self.replacement.speech.admit(SpeechChunk(0, "Ada", "Next line."))
        )
        self.app.live_reader_session_id = "replacement"
        self.capture = self.app.capture_target = Mock(spec=DisplayCaptureTarget)
        self.schedule = self.app.schedule_dialog_read = Mock()
        self.backend = self.app.speech_backend = Mock()
        self.app.allow_unscoped_live_reading = True
        self.app.narrator_fallback_names["Ada"] = "Ada"
        self.app.narrator_fallback_speakers.add("Ada")
        self.status("Replacement reading started")
        self.ocr_cancels_at_replacement = self.ocr_cancel.call_count
        self.content_cancels_at_replacement = self.content_cancel.call_count

    def assert_replacement_untouched(self):
        self.assertIs(self.app.live_reader, self.replacement)
        self.assertFalse(self.replacement.stop_event.is_set())
        self.assertFalse(self.replacement.emergency_stopped)
        self.assertTrue(self.replacement.runtime_control_snapshot()["queued"])
        self.capture.close.assert_not_called()
        self.schedule.cancel.assert_not_called()
        self.backend.set_live_mode_active.assert_not_called()
        self.assertEqual(self.ocr_cancel.call_count, self.ocr_cancels_at_replacement)
        self.assertEqual(
            self.content_cancel.call_count, self.content_cancels_at_replacement
        )
        self.assertTrue(self.app.allow_unscoped_live_reading)
        self.assertEqual(self.app.narrator_fallback_names, {"Ada": "Ada"})
        self.assertEqual(self.app.narrator_fallback_speakers, {"Ada"})
        self.assertEqual(self.status.call_args.args, ("Replacement reading started",))

    def test_return_from_old_reader_does_not_stop_replacement(self):
        for command, reader_method in (
            ("stop_live", "stop"),
            ("emergency_stop", "emergency_stop"),
        ):
            for running in (True, False):
                with self.subTest(command=command, running=running):
                    self.configure(running=running)
                    stop_reader = getattr(self.reader, reader_method)

                    def stop_then_replace():
                        stopped = stop_reader()
                        self.replace_session()
                        return stopped

                    with patch.object(self.reader, reader_method, stop_then_replace):
                        self.assertIs(getattr(self.app, command)(), running)

                    self.assertIs(
                        self.reader.emergency_stopped, command == "emergency_stop"
                    )
                    self.assert_replacement_untouched()

    def test_content_cancellation_does_not_redirect_stop_to_replacement(self):
        for command in ("stop_live", "emergency_stop"):
            with self.subTest(command=command):
                self.configure()

                def replace_once():
                    self.content_cancel.side_effect = None
                    self.replace_session()

                self.content_cancel.side_effect = replace_once

                self.assertIs(getattr(self.app, command)(), False)

                self.assert_replacement_untouched()

    def test_emergency_stop_keeps_success_from_cancelled_old_one_shot(self):
        self.configure(running=False)
        schedule = self.app.schedule_dialog_read = Mock()

        def cancel_then_replace():
            self.replace_session()
            return True

        schedule.cancel.side_effect = cancel_then_replace

        self.assertIs(self.app.emergency_stop(), True)

        schedule.cancel.assert_called_once_with()
        self.assert_replacement_untouched()

    def test_stop_report_can_restart_the_same_reader_without_losing_live_mode(self):
        for command in ("stop_live", "emergency_stop", "start_live_from_ocr"):
            with self.subTest(command=command):
                self.configure()
                backend = self.app.speech_backend = Mock()
                previous = self.reader.run_id
                workers = self.reader.workers
                workers.ocr_executor.submit.return_value = Future()
                workers.capture_executor.submit.return_value = Future()

                def restart(stage, *_args, **_details):
                    if stage == "reading-control":
                        self.reader.pipeline.handler = None
                        workers.capture_future.set_result(None)
                        self.app.start_live_from_ocr(paused=True)

                self.reader.pipeline.handler = restart
                # The live toggle returns False on its stop branch.
                self.assertIs(
                    getattr(self.app, command)(), command != "start_live_from_ocr"
                )

                self.reader.report_error.assert_not_called()
                self.assertNotEqual(previous, self.reader.run_id)
                self.assertTrue(self.reader.paused)
                self.assertTrue(self.app.allow_unscoped_live_reading)
                backend.set_live_mode_active.assert_called_once_with(True)
                self.assertEqual(self.status.call_args.args, ("Reading paused",))

    def test_stop_cancels_pending_content_once_even_when_deactivating_backend(self):
        for command in ("stop_live", "emergency_stop"):
            with self.subTest(command=command):
                self.configure()
                backend = self.app.speech_backend = Mock()
                self.assertTrue(getattr(self.app, command)())
                self.content_cancel.assert_called_once_with()
                backend.set_live_mode_active.assert_called_once_with(False)
