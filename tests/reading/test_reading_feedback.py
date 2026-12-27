import unittest
from unittest.mock import Mock, patch

from tests.reading.test_live import QueuedExecutor
from vntts.controller import AppController
from vntts.diagnostics import DiagnosticSnapshot
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.reading.status import FOCUS_LOST_WITH_ADVANCE
from vntts.settings import AppSettings


class ReadingFeedbackTest(unittest.TestCase):
    def setUp(self):
        self.status = Mock()
        self.diagnostic_handler = Mock()
        self.errors = Mock()
        self.controller = AppController(
            AppSettings(
                capture_mode="window",
                auto_advance_enabled=True,
                live_sequence_mode="off",
            ),
            capture_target_factory=Mock(),
            status_handler=self.status,
            diagnostic_handler=self.diagnostic_handler,
            error_handler=self.errors,
        )
        self.enterContext(patch.object(self.controller.ocr, "configure_native"))
        self.controller.thread_pool_executor_factory = Mock(
            side_effect=lambda **_options: QueuedExecutor()
        )

    def construct_reader(self):
        self.controller.runtime_lifecycle._construct_live_runtime()
        return self.controller.live_reader

    def test_ocr_status_needs_current_evidence_even_with_an_empty_queue(self):
        reader = self.construct_reader()
        feedback = self.controller.reading_feedback
        image = object()

        def capture():
            reader.frames.publish_locked(
                image,
                fingerprint="pixels",
                captured_at=None,
                visible=True,
                complete=True,
            )

        with reader.state_lock:
            capture()
            before_clear = feedback.ocr_uncertain_locked(reader, 21, 60)
        reader.clear_queue()
        with reader.state_lock:
            before_capture = feedback.ocr_uncertain_locked(reader, 22, 60)
            capture()
            before_resync = feedback.ocr_uncertain_locked(reader, 23, 60)
        self.controller.recognition.invalidate()
        with reader.state_lock:
            before_stop = feedback.ocr_uncertain_locked(reader, 24, 60)
        reader.workers.request_stop()
        with reader.state_lock:
            current = feedback.ocr_uncertain_locked(reader, 25, 60)

        before_clear()
        before_capture()
        before_resync()
        before_stop()
        self.status.assert_not_called()
        current()
        self.status.assert_called_once()
        self.assertIn("OCR uncertain: 25%", self.status.call_args.args[0])

    def test_retired_reader_cannot_change_feedback_for_the_same_generation(self):
        retired = self.construct_reader()
        retired._set_generation(1)
        with retired.state_lock:
            delayed_failure = retired.advance.state_report_locked("failed", 1, 2)
        current = self.construct_reader()
        current._set_generation(retired.active_generation)
        generation = current.active_generation
        current.notices.set_message(generation, "Current line notice")
        lease = SequenceEventLease("current", 1)
        self.controller.navigation.advance.dispatch_lease = lease
        diagnostics = self.controller.diagnostics
        snapshot = diagnostics.publish(DiagnosticSnapshot(image=None), notify=False)

        retired.capture.notify_state(False, 1.6)
        delayed_failure()

        self.assertIs(diagnostics.latest(), snapshot)
        self.assertTrue(diagnostics.focused)
        self.assertIs(self.controller.navigation.advance.dispatch_lease, lease)
        self.assertEqual(
            current.runtime_control_snapshot()["reading_notice"], "Current line notice"
        )
        self.diagnostic_handler.assert_not_called()
        self.status.assert_not_called()

        with current.state_lock:
            report_failure = current.advance.state_report_locked(
                "failed", generation, 2
            )
        report_failure()
        self.assertIn("after two attempts", self.status.call_args.args[0])
        self.assertIn(
            "Advance manually", current.runtime_control_snapshot()["reading_notice"]
        )
        self.status.reset_mock()

        current.capture.notify_state(False, 1.6)
        self.assertFalse(diagnostics.focused)
        self.assertEqual(diagnostics.latest().capture_interval_ms, 1600)
        self.assertIsNone(self.controller.navigation.advance.dispatch_lease)
        self.diagnostic_handler.assert_called_once_with(diagnostics.latest())
        self.status.assert_called_once_with(FOCUS_LOST_WITH_ADVANCE)
        self.errors.assert_not_called()

    def test_capture_callback_cannot_continue_feedback_after_session_replacement(self):
        retired = self.construct_reader()
        diagnostics = self.controller.diagnostics
        diagnostics.publish(DiagnosticSnapshot(image=None), notify=False)
        lease = SequenceEventLease("current", 1)

        def replace_session(_snapshot):
            self.diagnostic_handler.side_effect = None
            current = self.construct_reader()
            current.capture.notify_state(True, 0.2)
            self.controller.navigation.advance.dispatch_lease = lease
            self.status.reset_mock()

        self.diagnostic_handler.side_effect = replace_session

        retired.capture.notify_state(False, 1.6)

        self.assertIsNot(self.controller.live_reader, retired)
        self.assertTrue(diagnostics.focused)
        self.assertEqual(diagnostics.latest().capture_interval_ms, 200)
        self.assertIs(self.controller.navigation.advance.dispatch_lease, lease)
        self.status.assert_not_called()
        self.errors.assert_not_called()

    def test_preparation_failure_reports_outside_reader_and_navigation_locks(self):
        reader = self.construct_reader()
        reader.prepare_chunk = Mock(side_effect=RuntimeError("Audio unavailable"))
        lock_states = []

        def report_status(_message):
            lock_states.append(
                (
                    reader.state_lock._is_owned(),
                    self.controller.navigation.lock._is_owned(),
                )
            )

        self.status.side_effect = report_status

        self.assertTrue(reader.requests.enqueue_line("Ada", "Hello."))
        reader.speech_executor.run_next().result()

        self.assertIn("Audio preparation failed", self.status.call_args.args[0])
        self.assertIn(
            "could not be prepared", reader.runtime_control_snapshot()["reading_notice"]
        )
        self.assertEqual(lock_states, [(False, False)])

    def test_clear_while_resolving_a_choice_suppresses_the_old_prompt(self):
        reader = self.construct_reader()
        reader._set_generation(1)
        cursor = self.controller.navigation.cursor = Mock()

        def find_choice():
            reader.clear_queue()
            return None

        cursor.deterministic_manual_successor.side_effect = find_choice
        with reader.state_lock:
            report = reader.advance.state_report_locked("failed", 1, 1)
        report()

        cursor.deterministic_manual_successor.assert_called_once_with()
        self.assertFalse(reader.notices.has_notice)
        self.status.assert_not_called()
        self.errors.assert_not_called()

    def test_stopping_capture_keeps_failure_status_for_already_accepted_speech(self):
        reader = self.construct_reader()
        reader.prepare_chunk = Mock(side_effect=RuntimeError("Audio unavailable"))
        self.assertTrue(reader.requests.enqueue_line("Ada", "Hello."))
        reader.workers.request_stop()
        reader.speech_executor.run_next().result()

        self.assertIn("Audio preparation failed", self.status.call_args.args[0])
        self.assertFalse(reader.notices.has_notice)
