"""Live cadence and queue settings stay valid before worker or timer acquisition."""

import sys
import unittest
from concurrent.futures import Future, TimeoutError
from threading import TIMEOUT_MAX
from unittest.mock import Mock, patch

from vntts.controller import AppController
from vntts.diagnostics import DiagnosticSnapshot
from vntts.live_replay_capture import main as capture_main
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.capture import AdaptiveCapturePolicy
from vntts.reading.speech_queue.capacity import AdaptiveSpeechBackpressure
from vntts.settings import AppSettings


def make_reader(**overrides):
    options = dict(
        capture_executor=Mock(),
        ocr_executor=Mock(),
        speech_executor=Mock(),
        playback_executor=Mock(),
        capture_frame=Mock(),
        recognize_frame=Mock(),
        prepare_chunk=Mock(),
        play_prepared=Mock(),
        report_error=Mock(),
    )
    options.update(overrides)
    return LiveDialogReader(**options)


class LiveConfigurationTest(unittest.TestCase):
    def test_capture_cli_rejects_unrepresentable_interval_before_acquisition(self):
        with (
            patch(
                "vntts.live_replay_capture.load_app_settings",
                return_value=AppSettings(),
            ),
            patch("vntts.live_replay_capture.GameProfileStore.load") as profiles,
            patch("vntts.live_replay_capture.capture_replay_session") as capture,
            patch("vntts.live_replay_capture.cli_error", return_value=1) as report,
        ):
            for value, message in (
                (0, "interval-ms must be positive"),
                (10**400, "interval-ms cannot be represented in seconds"),
            ):
                with self.subTest(value=value):
                    self.assertEqual(
                        capture_main(["unused-output", "--interval-ms", str(value)]), 1
                    )
                    self.assertEqual(str(report.call_args.args[0]), message)
            profiles.assert_not_called()
            capture.assert_not_called()

    def test_nonfinite_timings_are_rejected_by_each_owner(self):
        owners = (
            (AdaptiveSpeechBackpressure, ("cooldown_seconds",)),
            (
                AdaptiveCapturePolicy,
                (
                    "base_interval",
                    "fast_interval",
                    "idle_interval",
                    "unfocused_interval",
                ),
            ),
            (
                make_reader,
                (
                    "interval_seconds",
                    "auto_advance_delay_seconds",
                    "auto_advance_confirmation_timeout_seconds",
                    "auto_advance_terminal_timeout_seconds",
                ),
            ),
        )
        for factory, names in owners:
            for name in names:
                for value in (float("nan"), float("inf"), -float("inf"), 10**400):
                    with self.subTest(
                        owner=factory.__name__,
                        field=name,
                        value_type=type(value).__name__,
                    ):
                        with self.assertRaisesRegex(
                            ValueError, name + " must be finite"
                        ):
                            factory(**{name: value})

    def test_capture_intervals_require_positive_explicit_values(self):
        for name in (
            "base_interval",
            "fast_interval",
            "idle_interval",
            "unfocused_interval",
        ):
            for value in (0, -1, TIMEOUT_MAX + 1):
                with self.subTest(field=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        AdaptiveCapturePolicy(**{name: value})

    def test_counts_must_be_positive_integral_numbers(self):
        for factory, name in (
            (AdaptiveSpeechBackpressure, "normal_jobs"),
            (AdaptiveCapturePolicy, "unchanged_frames"),
            (make_reader, "max_speech_jobs"),
        ):
            for value in (0, -1, 1.5, float("nan"), float("inf")):
                with self.subTest(owner=factory.__name__, field=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        factory(**{name: value})

    def test_counts_keep_exact_large_ints_and_integral_compatibility(self):
        for factory, name in (
            (AdaptiveSpeechBackpressure, "normal_jobs"),
            (AdaptiveCapturePolicy, "unchanged_frames"),
            (make_reader, "max_speech_jobs"),
        ):
            for value, expected in ((True, 1), (2.0, 2), (10**400, 10**400)):
                result = factory(**{name: value})
                with self.subTest(
                    owner=factory.__name__, field=name, value_type=type(value).__name__
                ):
                    count = (
                        result.speech.max_jobs
                        if factory is make_reader
                        else getattr(result, name)
                    )
                    self.assertEqual(count, expected)
                    self.assertIs(type(count), int)

    def test_runtime_updates_reject_invalid_values_without_replacing_state(self):
        reader = make_reader()
        for owner, name, values in (
            (
                reader.capture,
                "interval_seconds",
                (float("nan"), float("inf"), 0, TIMEOUT_MAX + 1),
            ),
            (
                reader.advance,
                "delay_seconds",
                (float("nan"), float("inf"), -1, TIMEOUT_MAX + 1),
            ),
            (reader.speech, "max_jobs", (float("nan"), 1.5, 0)),
        ):
            previous = getattr(owner, name)
            for value in values:
                with self.subTest(field=name, value=value):
                    field = "max_speech_jobs" if owner is reader.speech else name
                    with self.assertRaisesRegex(ValueError, field):
                        setattr(owner, name, value)
                    self.assertEqual(getattr(owner, name), previous)
        reader.capture.interval_seconds = 0.001
        reader.advance.delay_seconds = 0
        reader.speech.max_jobs = 3
        self.assertEqual(
            (
                reader.capture.interval_seconds,
                reader.advance.delay_seconds,
                reader.speech.max_jobs,
            ),
            (0.001, 0, 3),
        )

    def test_timer_bounds_follow_actual_confirmation_and_terminal_delays(self):
        for options in (
            {"auto_advance_delay_seconds": TIMEOUT_MAX + 1},
            {"auto_advance_confirmation_timeout_seconds": TIMEOUT_MAX + 1},
            {"auto_advance_terminal_timeout_seconds": TIMEOUT_MAX + 3},
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "thread timeout range"),
            ):
                make_reader(**options)
        reader = make_reader(
            auto_advance_delay_seconds=0,
            auto_advance_terminal_timeout_seconds=TIMEOUT_MAX + 2,
        )
        self.assertEqual(
            reader.advance.confirmation.terminal_timeout_seconds
            - reader.advance.confirmation.interval_seconds,
            TIMEOUT_MAX,
        )
        make_reader(
            auto_advance_confirmation_timeout_seconds=TIMEOUT_MAX,
            auto_advance_terminal_timeout_seconds=2 * TIMEOUT_MAX,
        )

    def test_wait_rejects_nonfinite_and_unrepresentable_timeouts(self):
        reader = make_reader()
        for value in (
            float("nan"),
            float("inf"),
            -float("inf"),
            10**400,
            TIMEOUT_MAX + 1,
        ):
            with (
                self.subTest(value_type=type(value).__name__),
                self.assertRaisesRegex(ValueError, "timeout_seconds"),
            ):
                reader.wait(timeout_seconds=value)

    def test_wait_preserves_unbounded_string_and_negative_timeout_contracts(self):
        reader = make_reader()
        completed = Future()
        completed.set_result(None)
        reader.workers.capture_future = completed
        reader.wait()
        reader.wait(timeout_seconds="1")
        reader.wait(timeout_seconds=TIMEOUT_MAX)
        with self.assertRaises(TimeoutError):
            reader.wait(timeout_seconds=-1)

    def test_backpressure_cooldown_does_not_receive_a_thread_limit(self):
        maximum = sys.float_info.max
        policy = AdaptiveSpeechBackpressure(cooldown_seconds=maximum)
        self.assertEqual(policy.cooldown_seconds, maximum)

    def test_bool_timings_keep_existing_numeric_and_zero_contracts(self):
        self.assertEqual(
            AdaptiveSpeechBackpressure(cooldown_seconds=True).cooldown_seconds, 1
        )
        self.assertEqual(AdaptiveCapturePolicy(base_interval=True).base_interval, 1)
        reader = make_reader(
            interval_seconds=True,
            auto_advance_delay_seconds=False,
        )
        self.assertEqual(reader.capture.interval_seconds, 1)
        self.assertEqual(reader.advance.delay_seconds, 0)
        for factory, name in (
            (AdaptiveSpeechBackpressure, "cooldown_seconds"),
            (AdaptiveCapturePolicy, "base_interval"),
            (make_reader, "interval_seconds"),
        ):
            with (
                self.subTest(field=name),
                self.assertRaisesRegex(ValueError, "must be positive"),
            ):
                factory(**{name: False})

    def test_controller_uses_admitted_cadence_for_initial_diagnostics(self):
        controller = AppController(
            AppSettings(live_interval_ms=10**400),
            profile_store=Mock(),
            voice_library=Mock(),
            correction_store=Mock(),
            history=Mock(),
            dialogue_matcher=Mock(),
            model_asset_manager_factory=Mock(),
        )
        snapshot = controller.commit_diagnostic_snapshot(DiagnosticSnapshot(None))
        self.assertEqual(snapshot.capture_interval_ms, 200)

    def test_default_and_equal_capture_cadences_keep_existing_policy(self):
        policy = AdaptiveCapturePolicy(base_interval=0.001)
        self.assertEqual(
            (
                policy.base_interval,
                policy.fast_interval,
                policy.idle_interval,
                policy.unfocused_interval,
            ),
            (0.001, 0.05, 0.003, 0.0025),
        )
        policy = AdaptiveCapturePolicy(
            base_interval=0.1,
            fast_interval=0.1,
            idle_interval=0.1,
            unfocused_interval=0.1,
        )
        self.assertEqual(policy.observe("Alice", "hello"), 0.1)
        self.assertEqual(policy.observe(None, None, focused=False), 0.1)

    def test_reader_does_not_construct_or_constrain_custom_policy_options(self):
        tracker, policy = Mock(), Mock()
        tracker_options = {"custom": "tracker"}
        policy_options = {"custom": "policy"}
        reader = make_reader(
            tracker_factory=tracker,
            adaptive_policy_factory=policy,
            tracker_options=tracker_options,
            adaptive_options=policy_options,
        )
        tracker.assert_not_called()
        policy.assert_not_called()
        self.assertIs(reader.ocr.tracker_options, tracker_options)
        self.assertIs(reader.capture.policy_options, policy_options)
