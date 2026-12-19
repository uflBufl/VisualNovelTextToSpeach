import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as sequence_fixtures
from tests.reading.test_live import AutoAdvanceFakeFrameHarness, FakeDialogueFrame
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.reading.live import RecognizedDialog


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
                "vntts.reading.live.Timer", side_effect=harness.timer_scheduler.create
            )
        )
        self.select_visible_event(controller, harness, "event-1", lines[0])
        return controller, harness, lines

    def select_visible_event(self, controller, harness, event_id, line):
        reader = harness.reader
        reader.latest_frame = FakeDialogueFrame(character=line.speaker, text=line.text)
        reader.latest_frame_fingerprint = line.text
        reader.latest_frame_visible = True
        reader.frame_version += 1
        self.assertTrue(controller.resync_live_sequence(event_id))
        harness.finish_playback()
        self.assertTrue(controller.navigation.cursor.can_auto_advance)
        reader.dialog_ready_generation = reader.active_generation

    def dispatch(self, controller, harness, line, around_callback):
        reader = harness.reader
        callback = controller.navigation.advance.callback()
        self.assertIsNotNone(callback)
        reader.auto_advance = lambda *args, **kwargs: around_callback(
            lambda: callback(*args, **kwargs)
        )
        reader._run_auto_advance(reader.active_generation)
        reader._dispatch_auto_advance(
            reader.active_generation,
            reader._auto_advance_timer_serial,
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
                    harness.timer_scheduler.pending(
                        "_auto_advance_confirmation_expired"
                    ),
                    [],
                )
                self.assertIsNone(harness.reader._advance_retry)
                if action == "stop_live":
                    self.assertIsNone(harness.reader.pending_auto_advance_generation)
                else:
                    self.assertFalse(harness.reader.toggle_pause())
                    self.assertEqual(
                        harness.reader.pending_auto_advance_generation,
                        harness.reader.active_generation,
                    )
                    self.assertTrue(
                        harness.timer_scheduler.pending(
                            "_auto_advance_confirmation_expired"
                        )
                    )
                    self.assertIsNone(harness.reader._advance_retry)
                    self.send_key.assert_called_once_with()

    def test_new_visible_frame_requires_its_own_accepted_observation(self):
        controller, harness, lines = self.session()
        reader = harness.reader
        original = controller.navigation.cursor.snapshot()

        def replace_before_send(callback):
            # The next capture looks identical, but has no accepted OCR yet.
            reader.latest_frame = FakeDialogueFrame(
                character=lines[0].speaker, text=lines[0].text
            )
            reader.frame_version += 1
            return callback()

        self.dispatch(controller, harness, lines[0], replace_before_send)
        self.send_key.assert_not_called()
        self.assertEqual(controller.navigation.cursor.snapshot(), original)
        self.assertIsNone(reader.failed_auto_advance_generation)
        self.assertIsNone(reader.pending_auto_advance_generation)

    def test_late_refusal_cannot_block_a_resumed_dialogue(self):
        controller, harness, lines = self.session()
        reader = harness.reader

        def pause_before_failure(_callback):
            self.assertTrue(controller.toggle_speech_pause())
            return False

        self.dispatch(controller, harness, lines[0], pause_before_failure)
        self.assertFalse(reader.toggle_pause())
        self.assertIsNone(reader.failed_auto_advance_generation)
        self.assertIsNone(reader.pending_auto_advance_generation)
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
        self.assertIsNone(harness.reader.pending_auto_advance_generation)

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
