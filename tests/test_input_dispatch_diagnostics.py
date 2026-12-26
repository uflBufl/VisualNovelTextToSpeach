import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import UUID

from PIL import Image
from pynput import keyboard

from tests import test_controller_transition_observation as sequence_fixtures
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.dialog_capture import CapturedDialogFrame
from vntts.reading.auto_advance import DialogueAdvancer
from vntts.reading.frames import FrameSnapshot
from vntts.settings import AppSettings
from vntts.support import GenerationTimelineLog


class InputDispatchDiagnosticsTest(unittest.TestCase):
    @contextmanager
    def ordinary(self, *, broken_probe=False, broken_sink=False):
        harness = AutoAdvanceFakeFrameHarness()
        events, keys = [], []
        state = {"pressed": False, "foreground_pid": 11}
        timeline = GenerationTimelineLog()

        def snapshot():
            if broken_probe:
                raise RuntimeError("PRIVATE focus failure")
            return {
                "selected_window_id": 7,
                "selected_pid": 11,
                "foreground_pid": state["foreground_pid"],
                "focused": state["foreground_pid"] == 11,
            }

        def record(stage, generation, occurred_at, **details):
            if stage == "key-input":
                self.assertFalse(state["pressed"])
                self.assertFalse(harness.reader.state_lock._is_owned())
                if broken_sink:
                    raise RuntimeError("PRIVATE diagnostic sink failure")
            events.append((stage, generation, details))
            timeline.record(stage, generation, occurred_at, **details)

        def press(key):
            state["pressed"] = True
            keys.append(("press", key))
            state["foreground_pid"] = 22

        def release(key):
            keys.append(("release", key))
            state["pressed"] = False

        def advancer(key, **options):
            return DialogueAdvancer(
                key,
                platform="linux",
                controller_factory=lambda: SimpleNamespace(
                    press=press, release=release
                ),
                **options,
            )

        controller = AppController(
            AppSettings(
                capture_mode="window",
                auto_advance_enabled=True,
                auto_advance_key="enter",
            ),
            pipeline_event_handler=record,
        )
        controller.capture_target = SimpleNamespace(
            input_focus_snapshot=snapshot, is_focused=lambda: True
        )
        controller.live_reader = harness.reader
        harness.reader.advance.callback = controller.navigation.advance.dialogue
        harness.reader.pipeline.handler = record
        with (
            patch(
                "vntts.reading.advance.timers.Timer",
                side_effect=harness.timer_scheduler.create,
            ),
            patch("vntts.reading.advance.input.DialogueAdvancer", side_effect=advancer),
        ):
            harness.start()
            try:
                harness.prepare_ready_dialogue()
                harness.finish_playback()
                yield controller, harness, events, keys, timeline
            finally:
                harness.stop()

    def test_input_dispatch_and_confirmation_share_id_with_native_focus(self):
        with self.ordinary() as (_, harness, events, keys, timeline):
            harness.fire_advance()
            self.assertTrue(harness.reader.advance.confirm_pending())
            relevant = [
                event
                for event in events
                if event[0] in {"key-input", "key-dispatch", "confirmed-next-dialogue"}
            ]
            self.assertEqual(
                [e[0] for e in relevant],
                ["key-input", "key-dispatch", "confirmed-next-dialogue"],
            )
            ids = {e[2]["dispatch_id"] for e in relevant}
            self.assertEqual(len(ids), 1)
            UUID(next(iter(ids)))
            native = relevant[0][2]
            self.assertEqual(native["before_foreground_pid"], 11)
            self.assertEqual(native["after_foreground_pid"], 22)
            self.assertTrue(native["before_focused"])
            self.assertFalse(native["after_focused"])
            self.assertEqual(native["input_origin"], "automatic")
            self.assertLessEqual(
                native["press_completed_monotonic"], native["release_started_monotonic"]
            )
            self.assertEqual(
                keys, [("press", keyboard.Key.enter), ("release", keyboard.Key.enter)]
            )
            stored = [
                e
                for t in timeline.snapshot()
                for e in t["events"]
                if e["stage"]
                in {"key-input", "key-dispatch", "confirmed-next-dialogue"}
            ]
            self.assertEqual({e["dispatch_id"] for e in stored}, ids)
            self.assertEqual(harness.errors, [])

    def test_lost_focus_before_key_down_waits_for_a_new_frame_and_sends_once(self):
        with self.ordinary() as (controller, harness, events, keys, _):
            target = controller.capture_target
            snapshot = target.input_focus_snapshot
            target.input_focus_snapshot = lambda: {"focused": False}
            harness.fire_advance()
            self.assertEqual(keys, [])
            self.assertFalse(harness.reader.advance.confirm_pending())
            self.assertTrue(
                any(state == "focus-wait" for state, _, _ in harness.states)
            )
            blocked = next(data for stage, _, data in events if stage == "key-input")
            self.assertFalse(blocked["before_focused"])
            self.assertFalse(blocked["success"])
            self.assertNotIn("press_started_monotonic", blocked)
            self.assertNotIn("release_started_monotonic", blocked)
            target.input_focus_snapshot = snapshot
            # The delay already expired. Only a fresh OCR observation is missing.
            self.assertIsNotNone(harness.reader.advance.frame_request)
            self.assertFalse(harness.timer_scheduler.pending("request"))
            frame = harness.reader.frames.latest.frame
            harness.push(frame["character"], frame["text"], background="refocused")
            self.assertEqual(
                keys, [("press", keyboard.Key.enter), ("release", keyboard.Key.enter)]
            )
            self.assertTrue(harness.reader.advance.confirm_pending())
            self.assertEqual(harness.errors, [])

    def test_final_focus_snapshot_cannot_transfer_permission_to_a_new_target(self):
        with self.ordinary() as (controller, harness, _, keys, _):

            def reselect():
                controller.capture_target = SimpleNamespace(is_focused=lambda: True)
                return {"focused": True}

            controller.capture_target.input_focus_snapshot = reselect
            harness.fire_advance()
            self.assertEqual(keys, [])
            self.assertFalse(harness.reader.advance.confirm_pending())
            self.assertEqual(harness.errors, [])

    def test_title_lookup_must_still_resolve_the_original_window_at_key_down(self):
        first = WindowInfo(11, "Game", 1)
        other = WindowInfo(22, "Game", 1)
        for final in (first, other, None):
            with (
                self.subTest(final=final),
                self.ordinary() as (controller, harness, _, keys, _),
            ):
                backend = Mock()
                backend.list_windows.side_effect = [[first], [other] if final else []]
                backend.get_window.return_value = first if final == first else None
                backend.get_foreground_handle.side_effect = [
                    first.handle,
                    final.handle if final else 0,
                    0,
                ]
                controller.capture_target = WindowCaptureTarget("Game", backend)
                harness.fire_advance()
                self.assertEqual(bool(keys), final == first)
                self.assertEqual(
                    harness.reader.advance.confirm_pending(), final == first
                )
                self.assertEqual(harness.errors, [])

    def test_equivalent_text_in_a_different_window_does_not_authorize_a_press(self):
        with self.ordinary() as (controller, harness, _, keys, _):
            window = WindowInfo(22, "Game", 1)
            backend = Mock()
            backend.get_window.return_value = window
            backend.get_foreground_handle.return_value = window.handle
            target = controller.capture_target = WindowCaptureTarget("Game", backend)
            target.bind_window(window)
            reader = harness.reader
            reader.frame_equivalent = lambda _a, _b: True

            def captured(handle):
                return FrameSnapshot(
                    CapturedDialogFrame(
                        Image.new("RGB", (32, 24)),
                        1.0,
                        provenance=SimpleNamespace(
                            window_id=handle, owner_pid=window.process_id
                        ),
                    ),
                    visible=True,
                )

            for routed, latest in ((11, 22), (22, 11)):
                reader.frames.routed = captured(routed)
                reader.frames.latest = captured(latest)
                result = controller.navigation.advance.dialogue()
                self.assertEqual(result.reason, "reading-control-barrier")
            self.assertEqual(keys, [])
            self.assertEqual(harness.errors, [])

    def test_confirmation_keeps_dispatch_when_a_new_line_listener_resets_advance(self):
        with self.ordinary() as (_, harness, events, _, _):
            harness.fire_advance()
            reader = harness.reader
            original = reader.pipeline.handler
            dispatch = next(
                data for stage, _, data in events if stage == "key-dispatch"
            )

            def reset_on_successor(stage, *args, **details):
                if stage == "stable-text":
                    with reader.state_lock:
                        reader.advance.restart_locked()
                original(stage, *args, **details)

            reader.pipeline.handler = reset_on_successor
            reader._set_generation(reader.active_generation + 1)
            confirmed = next(
                data for stage, _, data in events if stage == "confirmed-next-dialogue"
            )
            self.assertEqual(confirmed["dispatch_id"], dispatch["dispatch_id"])
            self.assertEqual(confirmed["playback_id"], dispatch["playback_id"])
            self.assertEqual(harness.errors, [])

    def test_timeout_keeps_native_dispatch_id_without_a_second_key(self):
        with self.ordinary() as (_, harness, events, keys, _):
            harness.fire_advance()
            harness.timer_scheduler.fire_next("_confirmation_expired")
            harness.timer_scheduler.fire_next("_confirmation_expired")
            native = next(e[2] for e in events if e[0] == "key-input")
            timeout = next(e[2] for e in events if e[0] == "auto-advance-timeout")
            self.assertEqual(timeout["dispatch_id"], native["dispatch_id"])
            self.assertEqual(len(keys), 2)

    def test_operator_request_cancels_timer_and_still_requires_fresh_ocr(self):
        with self.ordinary() as (_, harness, events, keys, _):
            reader = harness.reader
            timer = harness.timer_scheduler.pending("request")[0]
            reader.advance.request(
                reader.active_generation,
                reader.advance.timers.serial,
                input_origin="user-diagnostic",
            )
            self.assertTrue(timer.cancelled)
            self.assertEqual(keys, [])
            timer.function(*timer.args)
            self.assertEqual(reader.advance.input_origin, "user-diagnostic")
            frame = reader.frames.latest.frame
            harness.push(frame["character"], frame["text"], background="fresh")
            native = next(e[2] for e in events if e[0] == "key-input")
            self.assertEqual(native["input_origin"], "user-diagnostic")
            self.assertEqual(len(keys), 2)

    def test_probe_and_sink_errors_do_not_change_input_or_enable_retries(self):
        for broken_probe, broken_sink in ((True, False), (False, True)):
            with self.subTest(probe=broken_probe, sink=broken_sink):
                with self.ordinary(
                    broken_probe=broken_probe, broken_sink=broken_sink
                ) as (_, harness, events, keys, _):
                    harness.fire_advance()
                    frame = harness.reader.frames.latest.frame
                    harness.push(frame["character"], frame["text"], background="later")
                    self.assertEqual(len(keys), 2)
                    self.assertEqual(
                        harness.reader.advance.last_dispatched_generation, 1
                    )
                    if broken_probe:
                        native = next(e[2] for e in events if e[0] == "key-input")
                        self.assertEqual(
                            native["before_focus_error_type"], "RuntimeError"
                        )
                        self.assertEqual(
                            native["after_focus_error_type"], "RuntimeError"
                        )

    def test_diagnostic_request_preserves_reading_and_mode_barriers(self):
        for barrier in ("pause", "stop", "disabled", "audio-manual", "screen"):
            with self.subTest(barrier=barrier):
                with self.ordinary() as (controller, harness, _, keys, _):
                    reader = harness.reader
                    if barrier == "pause":
                        reader.playback_pause.set_paused(True)
                    elif barrier == "stop":
                        reader.stop_event.set()
                    else:
                        controller.settings = controller.settings.updated(
                            auto_advance_enabled=barrier != "disabled",
                            capture_mode="screen" if barrier == "screen" else "window",
                            live_sequence_mode="audio-manual"
                            if barrier == "audio-manual"
                            else "off",
                        )
                        reader.advance.set_callback(
                            controller.navigation.advance.callback()
                        )
                    reader.advance.request(
                        reader.active_generation, input_origin="user-diagnostic"
                    )
                    self.assertIsNone(reader.advance.frame_request)
                    self.assertEqual(keys, [])

    def test_sequence_sender_and_authorization_share_id(self):
        fixture = sequence_fixtures.ControllerTransitionObservationTest()
        controller, lines = fixture.controller()
        controller.settings = controller.settings.updated(
            auto_advance_enabled=True, capture_mode="window"
        )
        chunk = fixture.accept(controller, lines[0])
        lease = controller.navigation.playback.begin(chunk)
        controller.navigation.playback.finish(
            lease, PlaybackOutcome(PlaybackStatus.COMPLETED, 1.0, audio_source="live")
        )
        controller.capture.is_game_focused = lambda: True
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        reader.advance.require_visible = False
        events = []
        locks = []

        def record(*args, **details):
            locks.append(
                (reader.state_lock._is_owned(), controller.navigation.lock._is_owned())
            )
            events.append((args, details))

        controller.pipeline_event_handler = reader.pipeline.handler = record

        def construct(_key, **options):
            def advance():
                options["diagnostic_handler"](
                    {"completed_monotonic": 1.0, "success": True}
                )
                return True

            return SimpleNamespace(advance=advance)

        with patch(
            "vntts.reading.advance.input.DialogueAdvancer", side_effect=construct
        ):
            outcome = controller.navigation.advance.dispatch()
        self.assertTrue(outcome)
        matching = [
            e
            for e in events
            if e[0][0] in {"key-input", "sequence-key-dispatch-authorized"}
        ]
        self.assertEqual(
            [event[0][0] for event in matching],
            ["key-input", "sequence-key-dispatch-authorized"],
        )
        self.assertEqual(set(locks), {(False, False)})
        self.assertEqual({e[1]["dispatch_id"] for e in matching}, {outcome.dispatch_id})


if __name__ == "__main__":
    unittest.main()
