import unittest
from itertools import repeat
from time import monotonic
from unittest.mock import patch

from tests.reading.test_live import AutoAdvanceFakeFrameHarness, FakeDialogueFrame
from vntts.reading.live_ocr.contracts import RecognizedDialog


class AdvanceReadinessTest(unittest.TestCase):
    def setUp(self):
        self.harness = AutoAdvanceFakeFrameHarness()
        self.addCleanup(self.assertEqual, self.harness.errors, [])
        self.reader = self.harness.reader
        self.advance = self.reader.advance
        self.reader.active_generation = self.advance.ready_generation = 1
        self.dialog = RecognizedDialog("Alice", "Hello.", None)
        self.enterContext(
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=self.harness.timer_scheduler.create,
            )
        )

    def publish_frame(self):
        frame = FakeDialogueFrame(
            character=self.dialog.character, text=self.dialog.text
        )
        with self.reader.state_lock:
            return self.reader.frames.publish_locked(
                frame,
                fingerprint=self.dialog.text,
                captured_at=monotonic(),
                visible=True,
                complete=True,
            )

    def observe_frame(self, snapshot):
        self.advance.observe_frame(snapshot, retry=None, dialog=self.dialog)

    def request_frame(self):
        self.publish_frame()
        self.assertTrue(self.reader.bind_current_frame_route())
        self.advance.maybe_schedule()
        self.harness.timer_scheduler.fire_next("request")
        snapshot = self.publish_frame()
        self.assertTrue(self.reader.bind_current_frame_route())
        return snapshot

    def interrupt_first_focus_probe(self, interrupt):
        def focus_results():
            interrupt()
            yield from repeat(True)

        return patch.object(
            self.reader.capture, "focus_probe", side_effect=focus_results()
        )

    def test_new_capture_during_first_focus_probe_cannot_use_previous_ocr(self):
        accepted = self.request_frame()

        with self.interrupt_first_focus_probe(self.publish_frame):
            self.observe_frame(accepted)

        replacement = self.reader.frames.latest
        self.assertGreater(replacement.version, accepted.version)
        self.assertEqual(self.harness.advance_calls, [])
        self.assertIsNone(self.advance.pending_generation)

        self.assertTrue(self.reader.bind_current_frame_route())
        self.observe_frame(replacement)
        self.observe_frame(replacement)
        self.assertEqual(self.harness.advance_calls, [1])
        self.assertEqual(self.advance.pending_generation, 1)

    def test_focus_round_trip_during_first_probe_revokes_accepted_frame(self):
        accepted = self.request_frame()
        frame_epoch = self.reader.frames.epoch

        def lose_and_regain_focus():
            self.reader.capture.notify_state(False, 0.1)
            self.reader.capture.notify_state(True, 0.1)

        with self.interrupt_first_focus_probe(lose_and_regain_focus):
            self.observe_frame(accepted)

        self.assertGreater(self.reader.frames.epoch, frame_epoch)
        self.assertEqual(self.harness.advance_calls, [])
        self.assertIsNone(self.advance.pending_generation)

    def test_owner_change_inside_focus_probe_cannot_inherit_the_request(self):
        accepted = self.request_frame()

        def move_cursor():
            self.assertFalse(self.reader.state_lock._is_owned())
            self.harness.frame_owner = "event-2"

        with self.interrupt_first_focus_probe(move_cursor):
            self.observe_frame(accepted)

        self.assertEqual(self.harness.advance_calls, [])
        self.assertIsNone(self.advance.pending_generation)

    def test_clearing_queue_during_frame_comparison_revokes_advance(self):
        accepted = self.request_frame()

        def compare_after_clear(_routed, _latest):
            self.reader.clear_queue()
            return True

        with patch.object(self.reader, "frame_equivalent", compare_after_clear):
            self.observe_frame(accepted)

        self.assertEqual(self.harness.advance_calls, [])
        self.assertEqual(self.reader.suppressed_generation, 1)
        self.assertIsNone(self.advance.frame_request)
        self.assertIsNone(self.advance.pending_generation)
        self.assertIsNone(self.advance.timers.current)

    def test_cancelled_sender_does_not_probe_focus_after_returning_false(self):
        accepted = self.request_frame()

        def refuse_after_clear():
            self.assertFalse(self.reader.state_lock._is_owned())
            self.reader.clear_queue()
            focus.reset_mock()
            return False

        self.advance.callback = refuse_after_clear
        with patch.object(
            self.reader.capture, "focus_probe", return_value=True
        ) as focus:
            self.observe_frame(accepted)
        self.assertEqual(self.reader.suppressed_generation, 1)
        focus.assert_not_called()
        self.assertIsNone(self.advance.failed_generation)

    def test_pause_resume_during_direct_request_keeps_replacement_timer(self):
        self.advance.require_visible = False

        def pause_and_resume():
            self.assertTrue(self.reader.toggle_pause())
            self.assertFalse(self.reader.toggle_pause())

        with self.interrupt_first_focus_probe(pause_and_resume):
            self.advance.request(1)

        self.assertEqual(self.harness.advance_calls, [])
        self.assertIsNone(self.advance.pending_generation)
        self.harness.timer_scheduler.fire_next("request")
        self.assertEqual(self.harness.advance_calls, [1])
        self.assertEqual(self.advance.pending_generation, 1)
