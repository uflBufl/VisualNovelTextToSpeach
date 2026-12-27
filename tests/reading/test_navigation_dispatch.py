import unittest
from concurrent.futures import Future
from dataclasses import replace
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests import test_controller_transition_observation as sequence_fixtures
from tests.audio.output_fixtures import FakeAudioOutput
from tests.reading.test_live import AutoAdvanceFakeFrameHarness, FakeDialogueFrame
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routes import SourceAudioRoute
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.tracking import IncrementalDialogTracker


class NavigationDispatchTest(unittest.TestCase):
    def setUp(self):
        advancer = self.enterContext(
            patch("vntts.reading.advance.input.DialogueAdvancer")
        )
        self.send_key = advancer.return_value.advance
        self.send_key.return_value = True

    def session(self):
        controller, harness, lines = self.make_session()
        self.select_visible_event(controller, harness, "event-1", lines[0])
        return controller, harness, lines

    def make_session(self):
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
        reader.workers.capture_future = Future()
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
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            )
        )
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
        self.assertTrue(controller.live_sequence_picker().select(event_id))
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
            reader.advance.timers.serial,
            dialog=RecognizedDialog(line.speaker, line.text, line.line_id),
        )
        self.assertEqual(harness.errors, [])

    def test_focus_authority_stays_with_the_original_window_and_reader(self):
        for mode in ("off", "audio-auto"):
            for change in ("target", "binding", "reader", "disabled"):
                with self.subTest(mode=mode, change=change):
                    controller, harness, _ = self.session()
                    controller.settings = controller.settings.updated(
                        live_sequence_mode=mode, game_window_title="Game"
                    )
                    first = WindowInfo(11, "Game", 1)
                    backend = Mock()
                    backend.get_window.return_value = first
                    target = WindowCaptureTarget("Game", backend)
                    controller.capture_target = target
                    controller.select_game_window(first, bind_current=True)
                    callback = controller.navigation.advance.callback()

                    def foreground():
                        self.assertFalse(harness.reader.state_lock._is_owned())
                        if change == "target":
                            controller.capture_target = SimpleNamespace(
                                is_focused=lambda: False
                            )
                        elif change == "binding":
                            controller.select_game_window(
                                WindowInfo(22, "Game", 2), bind_current=True
                            )
                        elif change == "reader":
                            controller.live_reader = None
                        else:
                            controller.settings = controller.settings.updated(
                                auto_advance_enabled=False
                            )
                        return first.handle

                    backend.get_foreground_handle.side_effect = foreground
                    result = callback()
                    self.assertFalse(result)
                    self.assertEqual(result.reason, "reading-control-barrier")
                    backend.get_foreground_handle.assert_called_once_with()
                    self.send_key.assert_not_called()
                    self.assertIsNone(controller.navigation.advance.last_dispatched)
                    self.assertTrue(controller.navigation.cursor.can_auto_advance)

    def test_title_lookup_cannot_authorize_another_window_of_the_same_process(self):
        controller, _, _ = self.session()
        first = WindowInfo(11, "Game", 1)
        replacement = WindowInfo(22, "Game", 1)
        backend = Mock()
        backend.list_windows.side_effect = [[first], [replacement]]
        backend.get_foreground_handle.side_effect = [first.handle, replacement.handle]
        backend.get_window.return_value = None
        target = controller.capture_target = WindowCaptureTarget("Game", backend)
        self.assertTrue(target.is_focused())
        self.assertIsNone(target.selected_window)
        result = controller.navigation.advance.dispatch()
        self.assertIs(target.last_window, replacement)
        self.assertEqual(result.reason, "reading-control-barrier")
        self.assertIsNone(controller.navigation.advance.last_dispatched)
        self.send_key.assert_not_called()

    def test_saved_ordinary_callback_cannot_skip_sequence_or_page_controls(self):
        controller, _, _ = self.session()
        ordinary = controller.settings.updated(live_sequence_mode="off")
        controller.settings = ordinary
        callback = controller.navigation.advance.callback()
        for settings in (
            ordinary.updated(live_sequence_mode="audio-auto"),
            ordinary.updated(live_sequence_mode="audio-manual"),
            ordinary.updated(read_screen_pages=True),
            ordinary.updated(capture_mode="screen"),
        ):
            controller.settings = settings
            self.assertFalse(callback())
        self.send_key.assert_not_called()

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
                self.assertIsNone(harness.reader.advance.confirmation.retry)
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
                    self.assertIsNone(harness.reader.advance.confirmation.retry)
                    self.send_key.assert_called_once_with()

    def test_pause_during_original_wait_advances_once_after_resume_and_focus(self):
        for sequence, lose_focus, stop in (
            (False, False, False),
            (True, True, False),
            (True, False, True),
        ):
            with self.subTest(sequence=sequence, lose_focus=lose_focus, stop=stop):
                controller, harness, lines = self.make_session()
                reader = harness.reader
                controller.capture_target.is_focused = lambda: harness.focused
                if sequence:
                    controller.navigation.cursor.anchor_event("event-1")
                else:
                    controller.settings = controller.settings.updated(
                        live_sequence_mode="off"
                    )
                line = replace(
                    lines[0],
                    source_audio_status="available",
                    source_audio_completeness="full",
                    source_audio_duration_seconds=10.0,
                    source_audio_authoritative=True,
                )
                tracker = IncrementalDialogTracker(clock=harness.clock)
                chunks = tracker.observe_canonical(
                    line.speaker, line.text, line.line_id
                )
                harness.clock.advance(2.0)
                output = FakeAudioOutput()
                backend = GeneratedAudioFallbackBackend(
                    None,
                    None,
                    DialogueMatcher([line]),
                    audio_output=output,
                    clock=harness.clock,
                )
                route = backend.prepare_route(
                    line.speaker,
                    line.text,
                    line_id=line.line_id,
                    first_observed_at=chunks[0].first_observed_at,
                )
                self.assertIsInstance(route, SourceAudioRoute)
                remaining = route.prepared.completion_deadline - harness.clock()
                self.assertGreater(remaining, 0)
                self.assertLess(remaining, route.prepared.completion_seconds)
                controller.speech_backend = backend
                reader.interrupt_speech = backend.stop
                reader.prepare_chunk = Mock(return_value=route)
                reader.play_prepared = Mock(wraps=controller.dialogue_playback.play)
                callback = controller.navigation.advance.callback()
                reader.advance.set_callback(callback)
                reader.frames.latest = FrameSnapshot(
                    FakeDialogueFrame(character=line.speaker, text=line.text),
                    fingerprint=line.text,
                    visible=True,
                    complete=True,
                    version=1,
                )
                self.assertTrue(reader.bind_current_frame_route())
                reader.requests.schedule_tracked(tracker, chunks)
                generation = reader.active_generation
                self.send_key.reset_mock()
                transitions = []
                reader.playback.state_changed = lambda: transitions.append(
                    reader.runtime_control_snapshot()
                )

                def pause_during_wait(seconds):
                    self.assertTrue(transitions[-1]["game_audio"])
                    self.assertFalse(transitions[-1]["speaking"])
                    self.assertTrue(controller.toggle_speech_pause())
                    controller.status_handler.assert_called_with("Reading paused")
                    self.assertTrue(reader.runtime_control_snapshot()["game_audio"])
                    if lose_focus:
                        harness.focused = False
                        reader.capture.notify_state(
                            False, reader.capture.interval_seconds
                        )
                    harness.clock.advance(seconds)
                    self.assertFalse(harness.timer_scheduler.pending("request"))
                    return False

                real_wait = reader.playback.wait_until_playable

                def act_after_deadline(chunk):
                    if reader.paused:
                        self.send_key.assert_not_called()
                        self.assertFalse(harness.timer_scheduler.pending("request"))
                        if sequence:
                            self.assertTrue(controller.navigation.visits.active)
                            self.assertIsNone(controller.navigation.visits.terminal)
                        if stop:
                            self.assertTrue(controller.emergency_stop())
                        else:
                            self.assertFalse(controller.toggle_speech_pause())
                            controller.status_handler.assert_called_with(
                                "Reading resumed"
                            )
                    return real_wait(chunk)

                with (
                    patch.object(
                        backend.playback_owner.source_audio_completion_stop,
                        "wait",
                        side_effect=pause_during_wait,
                    ) as audio_wait,
                    patch.object(
                        reader.playback,
                        "wait_until_playable",
                        side_effect=act_after_deadline,
                    ),
                    patch(
                        "vntts.reading.commands.system_output_available",
                        return_value=True,
                    ),
                ):
                    harness.finish_playback()

                audio_wait.assert_called_once_with(remaining)
                reader.play_prepared.assert_called_once()
                self.assertFalse(output.plays)
                self.assertFalse(harness.errors)
                self.assertFalse(transitions[-1]["game_audio"])
                if stop:
                    self.assertFalse(harness.timer_scheduler.pending("request"))
                    self.assertIsNone(reader.playback.last_completed)
                    self.assertFalse(controller.navigation.visits.active)
                    self.assertIsNone(controller.navigation.visits.terminal)
                    self.send_key.assert_not_called()
                    continue

                self.assertEqual(reader.playback.last_completed.generation, generation)
                self.assertFalse(transitions[-1]["queued"])
                self.assertEqual(transitions[-1]["speaking_text"], line.text)
                harness.timer_scheduler.fire_next("request")
                for focused in (False, True) if lose_focus else (True,):
                    harness.focused = focused
                    frame = replace(
                        reader.frames.latest,
                        captured_at=monotonic(),
                        version=reader.frames.latest.version + 1,
                    )
                    reader.frames.latest = frame
                    self.assertTrue(reader.bind_current_frame_route())
                    reader.advance.observe_frame(
                        frame,
                        retry=None,
                        dialog=RecognizedDialog(line.speaker, line.text, line.line_id),
                    )
                    if not focused:
                        self.send_key.assert_not_called()
                self.send_key.assert_called_once_with()
                self.assertEqual(reader.advance.pending_generation, generation)
                self.assertTrue(reader.advance.confirm_pending())
                reader.advance.request(generation)
                self.assertIsNone(reader.advance.frame_request)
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
        self.assertIsNone(reader.advance.confirmation.pending)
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
        self.assertIsNone(advance.confirmation.retry)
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
        self.assertIsNone(controller.navigation.advance.last_dispatched)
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
