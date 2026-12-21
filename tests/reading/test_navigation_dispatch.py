import unittest
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as sequence_fixtures
from tests.reading.test_live import AutoAdvanceFakeFrameHarness, FakeDialogueFrame
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live_ocr.contracts import RecognizedDialog


class NavigationDispatchTest(unittest.TestCase):
    def setUp(self):
        advancer = self.enterContext(patch("vntts.controller.DialogueAdvancer"))
        self.send_key = advancer.return_value.advance
        self.send_key.return_value = True

    def session(self):
        controller, lines = (
            sequence_fixtures.ControllerTransitionObservationTest().controller()
        )
        controller.settings = controller.settings.updated(
            auto_advance_enabled=True, capture_mode="window"
        )
        controller.capture_target = SimpleNamespace(is_focused=lambda: True)
        controller.status_handler = Mock()
        controller.dialog_handler = Mock()
        controller.pipeline_event_handler = Mock()
        harness = AutoAdvanceFakeFrameHarness()
        reader = harness.reader
        reader.capture_future = Future()
        reader.stable_frame_owner = controller.navigation.transitions.stable_frame_owner
        reader.accept_chunk = controller.navigation.playback.accept_chunk
        reader.reject_chunk = controller.navigation.playback.reject_chunk
        controller.live_reader = reader

        def finish_sequence_playback(chunk, _audio):
            lease = controller.navigation.playback.begin(chunk)
            return controller.navigation.playback.finish(
                lease,
                PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live"),
            )

        reader.play_prepared = finish_sequence_playback
        self.enterContext(
            patch(
                "vntts.reading.advance.coordinator.Timer",
                side_effect=harness.timer_scheduler.create,
            )
        )
        self.select_visible_event(controller, harness, "event-1", lines[0])
        return controller, harness, lines

    def select_visible_event(self, controller, harness, event_id, line):
        reader = harness.reader
        with reader.state_lock:
            reader.frames.latest = FrameSnapshot(
                FakeDialogueFrame(character=line.speaker, text=line.text),
                fingerprint=line.text,
                visible=True,
                version=reader.frames.latest.version + 1,
            )
        self.assertTrue(controller.resync_live_sequence(event_id))
        harness.finish_playback()
        self.assertTrue(controller.navigation.cursor.can_auto_advance)
        reader.advance.ready_generation = reader.active_generation

    def dispatch(self, controller, harness, line, around_callback):
        reader = harness.reader
        callback = controller.navigation.advance.callback()
        self.assertIsNotNone(callback)
        reader.advance.callback = lambda *args, **kwargs: around_callback(
            lambda: callback(*args, **kwargs)
        )
        reader.advance.request(reader.active_generation)
        reader.advance.dispatch(
            reader.active_generation,
            reader.advance.timer_serial,
            dialog=RecognizedDialog(line.speaker, line.text, line.line_id),
        )
        self.assertEqual(harness.errors, [])

    def test_control_cancellation_does_not_rearm_confirmation_after_a_key(self):
        for action in ("toggle_speech_pause", "stop_live"):
            with self.subTest(action=action):
                controller, harness, lines = self.session()
                self.send_key.reset_mock()

                def cancel_after_send(callback):
                    result = callback()
                    self.assertTrue(result.dispatched)
                    self.assertTrue(getattr(controller, action)())
                    return result

                self.dispatch(controller, harness, lines[0], cancel_after_send)

                self.send_key.assert_called_once_with()
                self.assertEqual(
                    harness.timer_scheduler.pending("_confirmation_expired"),
                    [],
                )
                self.assertIsNone(harness.reader.advance.retry)
                if action == "stop_live":
                    self.assertIsNone(harness.reader.advance.pending_generation)
                else:
                    self.assertFalse(harness.reader.toggle_pause())
                    self.assertEqual(
                        harness.reader.advance.pending_generation,
                        harness.reader.active_generation,
                    )
                    self.assertTrue(
                        harness.timer_scheduler.pending("_confirmation_expired")
                    )
                    self.assertIsNone(harness.reader.advance.retry)
                    self.send_key.assert_called_once_with()

    def test_diagnostic_failure_after_a_key_preserves_its_confirmation(self):
        controller, harness, lines = self.session()
        failure = RuntimeError("Timeline unavailable")

        def broken_sink(stage, *args, **details):
            if stage == "sequence-key-dispatch-authorized":
                raise failure

        controller.pipeline_event_handler.side_effect = broken_sink
        controller.error_handler = Mock(
            side_effect=RuntimeError("Reporter unavailable")
        )
        self.dispatch(controller, harness, lines[0], lambda send: send())

        controller.error_handler.assert_called_once_with(failure)
        advance = harness.reader.advance
        self.assertEqual(advance.pending_generation, harness.reader.active_generation)
        self.assertTrue(advance.confirm_pending())
        self.assertFalse(harness.timer_scheduler.pending("_confirmation_expired"))
        self.send_key.assert_called_once_with()

    def test_replacing_sender_revokes_an_in_flight_sequence_request(self):
        controller, harness, lines = self.session()
        reader = harness.reader
        original = controller.navigation.cursor.snapshot()
        replacement = Mock(return_value=True)

        def replace_before_send(callback):
            reader.advance.set_callback(replacement)
            return callback()

        self.dispatch(controller, harness, lines[0], replace_before_send)
        self.send_key.assert_not_called()
        replacement.assert_not_called()
        self.assertEqual(controller.navigation.cursor.snapshot(), original)
        self.assertIsNone(reader.advance.pending)
        self.assertIsNone(reader.advance.frame_request)
        self.assertTrue(harness.timer_scheduler.pending("request"))

    def test_replacing_sender_during_receipt_still_monitors_the_sent_key(self):
        controller, harness, lines = self.session()
        advance = harness.reader.advance
        replacement = Mock(return_value=True)

        def replace_after_send(callback):
            receipt = callback()
            self.assertTrue(receipt.dispatched)
            advance.set_callback(replacement)
            return receipt

        self.dispatch(controller, harness, lines[0], replace_after_send)
        self.assertEqual(advance.pending_generation, harness.reader.active_generation)
        self.assertIsNone(advance.retry)
        self.assertFalse(harness.timer_scheduler.pending("request"))
        harness.timer_scheduler.fire_next("_confirmation_expired")
        self.assertTrue(advance.confirm_pending())
        self.assertFalse(harness.timer_scheduler.pending("_confirmation_expired"))
        self.send_key.assert_called_once_with()
        replacement.assert_not_called()

    def test_new_visible_frame_requires_its_own_accepted_observation(self):
        controller, harness, lines = self.session()
        reader = harness.reader
        original = controller.navigation.cursor.snapshot()

        def replace_before_send(callback):
            # The next capture looks identical, but has no accepted OCR yet.
            with reader.state_lock:
                latest = reader.frames.latest
                reader.frames.latest = replace(
                    latest,
                    frame=FakeDialogueFrame(
                        character=lines[0].speaker, text=lines[0].text
                    ),
                    version=latest.version + 1,
                )
            return callback()

        self.dispatch(controller, harness, lines[0], replace_before_send)
        self.send_key.assert_not_called()
        self.assertEqual(controller.navigation.cursor.snapshot(), original)
        self.assertIsNone(reader.advance.failed_generation)
        self.assertIsNone(reader.advance.pending_generation)

    def test_rebinding_the_same_frame_before_input_revokes_the_request(self):
        controller, harness, lines = self.session()
        reader = harness.reader
        original = controller.navigation.cursor.snapshot()
        latest = reader.frames.latest
        routed_frame = reader.frames.routed.frame
        epoch = reader.frames.epoch

        def rebind_before_send(callback):
            self.assertTrue(reader.bind_current_frame_route())
            self.assertIs(reader.frames.latest, latest)
            self.assertIs(reader.frames.routed.frame, routed_frame)
            self.assertGreater(reader.frames.epoch, epoch)
            return callback()

        self.dispatch(controller, harness, lines[0], rebind_before_send)

        self.send_key.assert_not_called()
        self.assertEqual(controller.navigation.cursor.snapshot(), original)
        self.assertFalse(controller.navigation.advance_leases)
        self.assertIsNone(reader.advance.failed_generation)
        self.assertIsNone(reader.advance.pending_generation)

    def test_rebinding_the_same_frame_after_input_preserves_confirmation(self):
        controller, harness, lines = self.session()
        reader = harness.reader

        def rebind_after_send(callback):
            receipt = callback()
            self.assertTrue(receipt.dispatched)
            latest = reader.frames.latest
            routed_frame = reader.frames.routed.frame
            epoch = reader.frames.epoch
            self.assertTrue(reader.bind_current_frame_route())
            self.assertIs(reader.frames.latest, latest)
            self.assertIs(reader.frames.routed.frame, routed_frame)
            self.assertGreater(reader.frames.epoch, epoch)
            return receipt

        self.dispatch(controller, harness, lines[0], rebind_after_send)

        self.assertEqual(reader.advance.pending_generation, reader.active_generation)
        self.assertTrue(harness.timer_scheduler.pending("_confirmation_expired"))
        self.assertTrue(reader.advance.confirm_pending())
        self.assertFalse(harness.timer_scheduler.pending("_confirmation_expired"))
        self.send_key.assert_called_once_with()

    def test_late_refusal_cannot_block_a_resumed_dialogue(self):
        controller, harness, lines = self.session()
        reader = harness.reader

        def pause_before_failure(_callback):
            self.assertTrue(controller.toggle_speech_pause())
            return False

        self.dispatch(controller, harness, lines[0], pause_before_failure)
        self.assertFalse(reader.toggle_pause())
        self.assertIsNone(reader.advance.failed_generation)
        self.assertIsNone(reader.advance.pending_generation)
        self.assertTrue(controller.navigation.cursor.can_auto_advance)

    def test_repeat_before_input_keeps_the_selected_occurrence(self):
        controller, harness, lines = self.session()
        original = controller.navigation.cursor.snapshot()

        def replay_before_send(callback):
            self.assertTrue(controller.repeat_last_speech())
            return callback()

        self.dispatch(controller, harness, lines[0], replay_before_send)
        self.send_key.assert_not_called()
        self.assertEqual(controller.navigation.cursor.snapshot(), original)
        self.assertIsNone(harness.reader.advance.pending_generation)

    def test_manual_selection_does_not_inherit_the_previous_event_key_request(self):
        controller, harness, lines = self.session()
        selected_positions = []

        def select_before_send(callback):
            self.select_visible_event(controller, harness, "event-2", lines[1])
            selected_positions.append(controller.navigation.cursor.snapshot())
            return callback()

        self.dispatch(controller, harness, lines[0], select_before_send)

        self.assertEqual(controller.navigation.cursor.snapshot(), selected_positions[0])
        self.send_key.assert_not_called()
        self.assertFalse(
            any(
                call.args[0] == "sequence-key-dispatch-authorized"
                for call in controller.pipeline_event_handler.call_args_list
            )
        )


if __name__ == "__main__":
    unittest.main()
