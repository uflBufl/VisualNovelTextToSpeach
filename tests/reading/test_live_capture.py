"""Capture timing, focus, cancellation and serial handoff to live OCR."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

from tests.reading.test_live import FakeClock
from tests.reading.test_shutdown import create_reader
from vntts.reading.advance.request import FrameRequest
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live_ocr.capture import AdaptiveCapturePolicy
from vntts.reading.tracking import SpeechChunk


class AdaptiveCapturePolicyTest(unittest.TestCase):
    def test_capture_accelerates_while_text_changes_and_slows_when_stable(self):
        policy = AdaptiveCapturePolicy(
            base_interval=0.2,
            fast_interval=0.08,
            idle_interval=0.7,
            unchanged_frames=2,
        )

        self.assertEqual(policy.observe("Alice", "H"), 0.08)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.08)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.2)
        self.assertEqual(policy.observe("Alice", "Hello"), 0.7)

    def test_unfocused_game_uses_slowest_interval(self):
        policy = AdaptiveCapturePolicy(
            base_interval=0.2,
            unfocused_interval=1.8,
        )

        self.assertEqual(policy.observe(None, None, focused=False), 1.8)
        self.assertEqual(policy.observe("Alice", "Welcome", focused=True), 0.1)

    def test_default_unfocused_probe_is_bounded_for_fast_focus_return(self):
        policy = AdaptiveCapturePolicy(base_interval=0.2)

        self.assertEqual(policy.observe(None, None, focused=False), 0.5)


class LiveCaptureTest(unittest.TestCase):
    def run_until_stopped(self, reader, stop):
        def acknowledge_frame(timeout=None):
            self.assertIsNone(timeout)
            if not reader.frames.pending:
                self.fail("Expected the capture callback to stop the loop")
            reader.frames.processed_version = reader.frames.latest.version

        with patch.object(
            reader.pause_condition, "wait", side_effect=acknowledge_frame
        ):
            reader.capture.run(stop)

    def test_focus_probe_failure_is_fail_closed_and_reported_once(self):
        error = RuntimeError("focus unavailable")
        report_error = Mock()
        reader = create_reader(
            focus_probe=Mock(side_effect=error),
            report_error=report_error,
        )

        self.assertFalse(reader.capture.is_focused())
        self.assertFalse(reader.capture.is_focused())

        report_error.assert_called_once_with(error)

    def test_unfocused_game_skips_capture_and_reports_adaptive_interval(self):
        stop_event = Event()
        capture_state_changed = Mock()
        capture_frame = Mock()
        reader = create_reader(
            capture_frame=capture_frame,
            focus_probe=Mock(return_value=False),
            capture_state_changed=capture_state_changed,
        )

        with patch.object(
            stop_event, "wait", side_effect=lambda _: stop_event.set()
        ) as wait:
            reader.capture.run(stop_event)

        capture_frame.assert_not_called()
        capture_state_changed.assert_called_once_with(False, 0.0025)
        wait.assert_called_once_with(0.0025)

    def test_initial_focus_wait_prepares_layout_before_the_first_focused_frame(self):
        stop = Event()
        calls = []
        focus = iter((False, False, True))

        def capture():
            calls.append("capture")
            return "frame"

        def state_changed(focused, _interval):
            calls.append(focused)
            if focused:
                stop.set()

        reader = create_reader(
            capture_frame=capture,
            focus_probe=lambda: next(focus),
            capture_state_changed=state_changed,
            prepare_layout=lambda event: calls.append(event),
        )
        self.run_until_stopped(reader, stop)
        self.assertEqual(calls, [False, stop, False, "capture", True])

    def test_stop_during_layout_preparation_never_captures(self):
        reader = create_reader(
            capture_frame=Mock(),
            focus_probe=Mock(return_value=False),
            prepare_layout=Event.set,
        )
        reader.capture.run(reader.stop_event)
        reader.capture.capture_frame.assert_not_called()
        reader.capture.focus_probe.assert_called_once()

    def test_capture_state_callback_failure_does_not_stop_capture(self):
        stop_event = Event()
        failure = RuntimeError("capture status failed")

        def changed(focused, _interval):
            if not focused:
                raise failure
            stop_event.set()

        capture_state_changed = Mock(side_effect=changed)
        capture_frame = Mock(return_value="next frame")
        report_error = Mock()
        reader = create_reader(
            capture_frame=capture_frame,
            capture_state_changed=capture_state_changed,
            focus_probe=Mock(side_effect=[False, True]),
            report_error=report_error,
        )
        with patch.object(stop_event, "wait"):
            self.run_until_stopped(reader, stop_event)
        capture_frame.assert_called_once_with()
        self.assertEqual(capture_state_changed.call_count, 2)
        report_error.assert_called_once_with(failure)

    def test_capture_continues_while_speech_is_active(self):
        stop_event = Event()
        capture_frame = Mock(return_value="next frame")
        reader = create_reader(
            capture_frame=capture_frame,
            interval_seconds=0.2,
            capture_state_changed=lambda *_: stop_event.set(),
        )
        chunk = reader.playback.current = SpeechChunk(1, "Alice", "Speaking now.")
        self.run_until_stopped(reader, stop_event)
        capture_frame.assert_called_once_with()
        self.assertEqual(reader.frames.latest.frame, "next frame")
        self.assertIs(reader.playback.current, chunk)

    def test_fresh_advance_request_skips_one_wait_then_pending_request_keeps_cadence(
        self,
    ):
        clock = FakeClock()
        clock.now = 10
        stop_event = Event()
        captures, waits = [], []

        def capture():
            captures.append(clock.now)
            clock.advance(0.05)
            if len(captures) > 2:
                stop_event.set()
            return "unchanged dialogue"

        reader = create_reader(capture_frame=capture, interval_seconds=0.2)
        reader.capture.next_interval = 0.6

        def wait(timeout=None):
            waits.append(timeout)
            if reader.frames.processed_version < reader.frames.latest.version:
                clock.advance(0.15)
                reader.frames.processed_version = reader.frames.latest.version
                if len(captures) == 1:
                    reader.advance.frame_request = FrameRequest(
                        1, clock.now, reader.frames.routed.frame
                    )
            else:
                stop_event.set()

        reader.capture.state_changed = lambda *_: clock.advance(0.001)
        with (
            patch("vntts.reading.live_ocr.capture.monotonic", clock),
            patch.object(reader.pause_condition, "wait", side_effect=wait),
        ):
            reader.capture.run(stop_event)
        self.assertEqual(len(captures), 2)
        self.assertEqual(len(waits), 3)
        self.assertAlmostEqual(waits[-1], 0.399)

    def test_capture_interval_includes_ocr_cycle_time_independent_of_pixels(self):
        for previous, current, visible in (
            ("same", "same", True),
            ("old", "new", True),
            ("old", "new", False),
        ):
            with self.subTest(previous=previous, current=current, visible=visible):
                stop_event = Event()
                clock = FakeClock()
                waits = []

                def capture():
                    clock.advance(0.05)
                    return current

                reader = create_reader(
                    interval_seconds=0.2,
                    capture_frame=capture,
                    frame_fingerprint=lambda frame: frame,
                    frame_presence=lambda _frame: visible,
                )
                reader.frames.latest = FrameSnapshot(fingerprint=previous)
                reader.capture.next_interval = 0.6

                def wait(timeout=None):
                    waits.append(timeout)
                    if reader.frames.processed_version < reader.frames.latest.version:
                        clock.advance(0.15)
                        reader.frames.processed_version = reader.frames.latest.version
                    else:
                        stop_event.set()

                with (
                    patch("vntts.reading.live_ocr.capture.monotonic", clock),
                    patch.object(reader.pause_condition, "wait", side_effect=wait),
                ):
                    reader.capture.run(stop_event)
                self.assertEqual(len(waits), 2)
                self.assertIsNone(waits[0])
                self.assertAlmostEqual(waits[1], 0.4)

    def test_focus_return_accelerates_unchanged_ocr_and_restart_resets_the_policy(self):
        intervals = []
        focused = True

        def state_changed(has_focus, interval):
            nonlocal focused
            intervals.append((has_focus, interval))
            if len(intervals) == 2:
                focused = False
            elif not has_focus:
                focused = True
            elif len(intervals) == 4:
                reader.stop()

        factory = Mock(wraps=AdaptiveCapturePolicy)
        with ThreadPoolExecutor(max_workers=2) as workers:
            reader = create_reader(
                workers,
                focus_probe=lambda: focused,
                capture_state_changed=state_changed,
                adaptive_policy_factory=factory,
                adaptive_options=dict(
                    fast_interval=0.001,
                    idle_interval=0.002,
                    unfocused_interval=0.003,
                    unchanged_frames=1,
                ),
            )
            try:
                reader.start()
                reader.wait(timeout_seconds=2)
                self.assertEqual(
                    intervals,
                    [(True, 0.001), (True, 0.002), (False, 0.003), (True, 0.001)],
                )
                self.assertEqual(factory.call_count, 1)
                first = reader.capture.policy
                reader.capture.interval_seconds = 0.02
                reader.capture.state_changed = lambda *_: reader.stop()
                reader.start()
                reader.wait(timeout_seconds=2)
                self.assertIsNot(reader.capture.policy, first)
                self.assertEqual(reader.capture.policy.base_interval, 0.02)
                self.assertEqual(factory.call_count, 2)
                reader.report_error.assert_not_called()
            finally:
                reader.stop()

    def test_speech_notifications_keep_the_deadline_and_a_new_advance_wakes_capture(
        self,
    ):
        clock = FakeClock()
        clock.now = 10
        reader = create_reader(auto_advance=Mock(), require_visible_auto_advance=True)
        reader.active_generation = reader.advance.ready_generation = 1
        waits = []

        def wait(timeout=None):
            waits.append(timeout)
            clock.advance(0.1)
            if len(waits) == 1:
                reader.speech.dispatch()
            elif len(waits) == 2:
                reader.advance.request(1)
            else:
                self.fail("A fresh request should end the wait")

        with (
            patch("vntts.reading.live_ocr.capture.monotonic", clock),
            patch("vntts.reading.advance.coordinator.monotonic", clock),
            patch.object(reader.pause_condition, "wait", side_effect=wait),
        ):
            reader.capture._wait_for_next_frame(reader.stop_event, clock.now, 0.6)
        self.assertIsNotNone(reader.advance.frame_request)
        self.assertEqual(len(waits), 2)
        self.assertAlmostEqual(waits[0], 0.6)
        self.assertAlmostEqual(waits[1], 0.5)
        reader.advance.callback.assert_not_called()

    def test_stop_during_probe_capture_or_frame_analysis_discards_unfinished_work(self):
        for stage in ("focus", "capture", "completion"):
            with self.subTest(stage=stage):

                def cancel_at(current):
                    if stage == current:
                        reader.stop_event.set()
                    return True

                grab = Mock(side_effect=lambda: cancel_at("capture"))
                analyse = Mock(side_effect=lambda _: cancel_at("completion"))
                changed = Mock()
                reader = create_reader(
                    focus_probe=lambda: cancel_at("focus"),
                    capture_frame=grab,
                    frame_completion=analyse,
                    capture_state_changed=changed,
                )
                reader.capture.run(reader.stop_event)
                self.assertEqual(grab.called, stage != "focus")
                self.assertEqual(analyse.called, stage == "completion")
                self.assertFalse(reader.frames.pending)
                self.assertEqual(reader.pipeline.snapshot().captured_frames, 0)
                reader.report_error.assert_not_called()
                changed.assert_not_called()
