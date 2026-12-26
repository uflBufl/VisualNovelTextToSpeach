import unittest
from contextlib import contextmanager
from unittest.mock import patch

from tests.reading.test_live import AutoAdvanceFakeFrameHarness


class AdvanceConfirmationLifecycleTest(unittest.TestCase):
    @contextmanager
    def ready_dialogue(self):
        harness = AutoAdvanceFakeFrameHarness()
        with patch(
            "vntts.reading.advance.timers.Timer",
            side_effect=harness.timer_scheduler.create,
        ):
            harness.start()
            try:
                harness.prepare_ready_dialogue()
                harness.finish_playback()
                yield harness
                self.assertEqual(harness.errors, [])
            finally:
                harness.stop()

    def pending_timers(self, harness):
        return [
            timer
            for timer in harness.timer_scheduler.timers
            if timer.started and not timer.cancelled and not timer.fired
        ]

    def current_timer(self, harness):
        timers = self.pending_timers(harness)
        self.assertEqual(len(timers), 1)
        return timers[0]

    def push_original(self, harness, background):
        harness.push("Rhiannon", "I, erhm ...", background=background)

    def test_withheld_event_cannot_prompt_for_a_cleared_or_replaced_line(self):
        for action in ("clear", "replace"):
            with self.subTest(action=action), self.ready_dialogue() as harness:
                reader = harness.reader
                reader.advance.set_callback(lambda: False)
                events = []

                def on_event(stage, generation, _time, **details):
                    if (
                        stage != "auto-advance-withheld"
                        or details["reason"] != "callback-blocked"
                    ):
                        return
                    events.append(generation)
                    if action == "clear":
                        reader.clear_queue()
                    else:
                        reader.requests.enqueue_line("Ada", "Next line.")

                reader.pipeline.handler = on_event
                harness.fire_advance()

                self.assertEqual(events, [1])
                self.assertEqual(harness.states, [])
                if action == "clear":
                    self.assertEqual(reader.active_generation, 1)
                    self.assertFalse(self.pending_timers(harness))
                else:
                    self.assertEqual(reader.active_generation, 2)

    def test_timeout_does_not_prompt_after_listener_clears_the_queue(self):
        with self.ready_dialogue() as harness:
            reader = harness.reader
            harness.fire_advance()
            self.assertTrue(self.current_timer(harness).fire())
            before_timeout = list(harness.states)
            self.assertEqual(before_timeout[-1], ("waiting", 1, 1))
            cleared = []

            def on_event(stage, generation, _time, **_details):
                if stage == "auto-advance-timeout":
                    reader.clear_queue()
                    cleared.append(generation)

            reader.pipeline.handler = on_event
            self.assertTrue(self.current_timer(harness).fire())
            self.assertEqual(cleared, [1])
            self.assertEqual(harness.states, before_timeout)
            self.assertFalse(self.pending_timers(harness))

    def test_duplicate_dispatch_does_not_detach_the_confirmation_timer(self):
        with self.ready_dialogue() as harness:
            harness.fire_advance()
            reader = harness.reader
            original = self.current_timer(harness)
            reader.advance.dispatch(reader.active_generation)
            reader.toggle_pause()
            self.assertTrue(original.cancelled)
            reader.toggle_pause()
            self.assertTrue(self.current_timer(harness).fire())
            self.assertEqual(harness.advance_calls, [1])
            self.assertEqual(harness.states[-1], ("waiting", 1, 1))

    def test_running_terminal_timeout_cannot_fail_a_sent_retry(self):
        with self.ready_dialogue() as harness:
            harness.fire_advance()
            self.assertTrue(self.current_timer(harness).fire())
            self.push_original(harness, "first-retry-frame")
            self.assertEqual(harness.advance_calls, [1])
            terminal = self.current_timer(harness)

            def focus_during_timeout():
                # The terminal callback has started but hasn't resolved the press.
                with patch.object(
                    harness.reader.capture, "is_focused", return_value=True
                ):
                    self.push_original(harness, "second-retry-frame")
                self.assertEqual(harness.states[-1], ("dispatched", 1, 2))
                return True

            with patch.object(
                harness.reader.capture, "is_focused", side_effect=focus_during_timeout
            ):
                self.assertTrue(terminal.fire())

            self.assertEqual(harness.states[-1], ("dispatched", 1, 2))
            self.assertEqual(harness.advance_calls, [1, 1])
            self.assertTrue(self.current_timer(harness).fire())
            self.assertEqual(harness.states[-1], ("waiting", 1, 2))

    def test_owner_change_during_retry_comparison_preserves_original_deadline(self):
        with self.ready_dialogue() as harness:
            harness.fire_advance()
            self.assertTrue(self.current_timer(harness).fire())
            self.push_original(harness, "first-retry-frame")
            terminal = self.current_timer(harness)
            original_owner = harness.frame_owner
            compare_frames = harness.reader.frame_equivalent

            def change_owner(before, after):
                harness.frame_owner = "event-2"
                return compare_frames(before, after)

            with patch.object(harness.reader, "frame_equivalent", change_owner):
                self.push_original(harness, "second-retry-frame")
            self.assertEqual(harness.frame_owner, "event-2")
            harness.frame_owner = original_owner
            self.push_original(harness, "returned")
            self.push_original(harness, "held")

            self.assertEqual(harness.advance_calls, [1])
            self.assertIs(self.current_timer(harness), terminal)
            self.assertTrue(terminal.fire())
            self.assertEqual(harness.states[-1], ("failed", 1, 1))

    def test_pause_resume_before_receipt_keeps_confirmation_of_sent_attempt(self):
        for interrupted_attempt in (1, 2):
            with (
                self.subTest(attempt=interrupted_attempt),
                self.ready_dialogue() as harness,
            ):
                reader = harness.reader
                pause_states = []
                premature_timers = []

                def send():
                    result = harness._advance()
                    if len(harness.advance_calls) == interrupted_attempt:
                        pause_states.extend(
                            (reader.toggle_pause(), reader.toggle_pause())
                        )
                        premature_timers.extend(self.pending_timers(harness))
                    return result

                reader.advance.set_callback(send)
                harness.fire_advance()
                if interrupted_attempt == 2:
                    self.assertTrue(self.current_timer(harness).fire())
                    self.push_original(harness, "first-retry-frame")
                    self.push_original(harness, "second-retry-frame")

                self.assertEqual(pause_states, [True, False])
                self.assertFalse(premature_timers)
                self.assertEqual(harness.advance_calls, [1] * interrupted_attempt)
                self.assertTrue(self.current_timer(harness).fire())
                self.assertEqual(
                    harness.states[-1], ("waiting", 1, interrupted_attempt)
                )
                for background in ("successor-first", "successor-stable"):
                    harness.push("Hotelier", "The next line.", background=background)

                self.assertEqual(
                    harness.states[-1], ("confirmed", 1, interrupted_attempt)
                )
                self.assertEqual(harness.advance_calls, [1] * interrupted_attempt)

    def test_only_a_definite_refusal_reopens_input_after_pause(self):
        for unknown in (False, True):
            with self.subTest(unknown=unknown), self.ready_dialogue() as harness:
                reader = harness.reader
                error = RuntimeError("Missing input receipt")

                def send():
                    reader.toggle_pause()
                    reader.toggle_pause()
                    if unknown:
                        raise error
                    return False

                reader.advance.set_callback(send)
                harness.fire_advance()
                if unknown:
                    self.assertEqual(harness.errors, [error])
                    harness.errors.clear()
                    self.assertEqual(harness.states[-1], ("blocked", 1, 0))
                    self.push_original(harness, "unchanged")
                    self.assertFalse(self.pending_timers(harness))
                else:
                    self.assertTrue(self.current_timer(harness).fire())
                    self.assertIsNotNone(reader.advance.frame_request)
