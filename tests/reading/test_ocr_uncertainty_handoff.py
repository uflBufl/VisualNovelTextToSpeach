import unittest
from unittest.mock import Mock, patch

from tests.reading.test_live import QueuedExecutor
from vntts.controller import AppController
from vntts.dialog_capture import OCRUncertainError
from vntts.ocr.result import OCRResult
from vntts.reading.frames import FrameContext, FrameSnapshot
from vntts.reading.live_ocr.recognition import LiveOCRCheck, recognize_current_frame
from vntts.reading.sequence.contracts import SequenceEventLease
from vntts.settings import AppSettings


class OCRUncertaintyHandoffTest(unittest.TestCase):
    def setUp(self):
        self.status = Mock()
        self.pipeline = Mock()
        self.errors = Mock()
        target = Mock()
        target.is_focused.return_value = True
        self.controller = AppController(
            AppSettings(capture_mode="window", live_sequence_mode="off"),
            capture_target_factory=Mock(return_value=target),
            status_handler=self.status,
            pipeline_event_handler=self.pipeline,
            error_handler=self.errors,
        )
        self.enterContext(patch.object(self.controller.ocr, "configure_native"))
        self.controller.thread_pool_executor_factory = Mock(
            side_effect=lambda **_options: QueuedExecutor()
        )
        self.error = OCRUncertainError(OCRResult("Ada", "Noise", 23, "test", 1), 60)

    def construct_reader(self):
        self.controller.runtime_lifecycle._construct_live_runtime()
        return self.controller.live_reader

    @staticmethod
    def check_for(reader):
        snapshot = FrameSnapshot(object(), visible=True, version=1)
        reader.frames.latest = snapshot
        return LiveOCRCheck(
            reader,
            snapshot,
            reader.run_id,
            reader.frames.epoch,
            reader.ocr_purpose(),
            reader.stable_frame_owner(),
        )

    def test_focus_probe_cannot_invalidate_navigation_for_replacement_reader(self):
        reader = self.construct_reader()
        check = self.check_for(reader)
        navigation = self.controller.navigation
        serial = self.controller.observation_serial
        lease = SequenceEventLease("current", 1)

        def replace_reader():
            self.construct_reader()
            navigation.advance.dispatch_lease = lease
            return True

        reader.capture.focus_probe = Mock(side_effect=replace_reader)

        reader.ocr_uncertain(self.error, check)

        reader.capture.focus_probe.assert_called_once_with()
        self.assertIsNot(self.controller.live_reader, reader)
        self.assertEqual(self.controller.observation_serial, serial)
        self.assertIs(navigation.advance.dispatch_lease, lease)
        self.assertFalse(reader.frames.uncertain)
        self.pipeline.assert_not_called()
        self.status.assert_not_called()
        self.errors.assert_not_called()

    def test_refused_uncertainty_does_not_change_capture_timing(self):
        for reason in ("ocr-focus-lost", "ocr-owner-changed"):
            with self.subTest(reason=reason):
                self.pipeline.reset_mock()
                reader = self.construct_reader()
                check = self.check_for(reader)
                serial = self.controller.observation_serial
                reader.recognize_frame = Mock(side_effect=self.error)
                reader.capture.observe = Mock()

                def final_focus_probe():
                    if reason == "ocr-focus-lost":
                        return False
                    reader.stable_frame_owner = lambda: "replacement-event"
                    return True

                def after_preview(_observation):
                    reader.capture.focus_probe = final_focus_probe

                reader.screen_observed = after_preview
                with reader.state_lock:
                    context = FrameContext.capture_locked(reader)
                self.assertIsNone(
                    recognize_current_frame(reader, context, check.purpose)
                )

                (attempt,) = [
                    event
                    for event in self.pipeline.call_args_list
                    if event.args[0] == "ocr-attempt"
                ]
                self.assertEqual(attempt.kwargs["outcome"], "stale")
                self.assertEqual(attempt.kwargs["reason"], reason)
                reader.capture.observe.assert_not_called()
                self.assertFalse(reader.frames.uncertain)
                self.assertEqual(self.controller.observation_serial, serial)
                self.status.assert_not_called()
                self.errors.assert_not_called()

    def test_invalidation_event_outlives_status_for_replaced_line_or_session(self):
        for change in ("line", "session"):
            with self.subTest(change=change):
                self.pipeline.reset_mock(side_effect=True)
                reader = self.construct_reader()
                self.assertTrue(reader.requests.enqueue_line("Ada", "Previous line."))
                check = self.check_for(reader)
                generation = reader.active_generation
                session_id = self.controller.live_reader_session_id
                serial = self.controller.observation_serial
                self.status.reset_mock()

                def continue_reading(stage, _generation, _occurred_at, **_details):
                    if stage == "observation-invalidated":
                        current = (
                            self.construct_reader() if change == "session" else reader
                        )
                        current.requests.enqueue_line("Ada", "Current line.")
                        self.status("Reading continued.")

                self.pipeline.side_effect = continue_reading

                reader.ocr_uncertain(self.error, check)

                (invalidation,) = [
                    event
                    for event in self.pipeline.call_args_list
                    if event.args[0] == "observation-invalidated"
                ]
                self.assertEqual(invalidation.args[1], generation)
                self.assertEqual(invalidation.kwargs["session_id"], session_id)
                self.assertEqual(invalidation.kwargs["reason"], "ocr-uncertain")
                self.assertEqual(invalidation.kwargs["ocr_confidence"], 23)
                self.assertEqual(invalidation.kwargs["minimum_confidence"], 60)
                self.assertEqual(self.controller.observation_serial, serial + 1)
                current = self.controller.live_reader
                if change == "session":
                    self.assertIsNot(current, reader)
                    self.assertEqual(current.active_generation, generation)
                else:
                    self.assertIs(current, reader)
                    self.assertGreater(current.active_generation, generation)
                self.status.assert_called_once_with("Reading continued.")
                self.errors.assert_not_called()
