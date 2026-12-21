import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts.dialog_capture import OCRUncertainError
from vntts.ocr.result import OCRResult
from vntts.ocr.timeout import OCRPreviewCancelled
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.live_ocr.contracts import RecognizedDialog
from vntts.reading.pipeline.ocr import TrackerAdmissionDiagnostics
from vntts.reading.tracking import IncrementalDialogTracker


class OCRAttemptDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.clock = patch(
            "vntts.reading.pipeline.ocr.monotonic", side_effect=lambda: self.now
        )
        self.clock.start()
        self.addCleanup(self.clock.stop)
        self.events = []
        self.screen_observations = []
        self.focused = True
        self.purpose = "legacy"
        self.owner = None
        self.reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=lambda _: ("Narrator", "private dialogue"),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            focus_probe=lambda: self.focused,
            ocr_purpose=lambda: self.purpose,
            stable_frame_owner=lambda: self.owner,
            pipeline_event_handler=lambda *a, **kw: self.events.append((a, kw)),
            screen_observed=self.screen_observations.append,
        )
        self.frame = SimpleNamespace(
            provenance=SimpleNamespace(
                capture_id="capture-one",
                completed_monotonic=9.5,
            )
        )
        self.snapshot = FrameSnapshot(
            self.frame, fingerprint="pixels", visible=True, version=7, captured_at=9.6
        )
        self.reader.frames.latest = self.snapshot
        self.policy = Mock(observe=Mock(return_value=0.1))

    def recognize(self, *, purpose="legacy"):
        return self.reader._recognize_current_frame(
            self.reader.frames.latest, purpose, self.policy
        )

    def event(self):
        attempts = [e for e in self.events if e[0][0] == "ocr-attempt"]
        self.assertEqual(len(attempts), 1)
        return attempts[0]

    def test_current_attempt_before_first_generation_keeps_capture_age_and_no_text(
        self,
    ):
        def recognize(_):
            self.now += 0.25
            return "Narrator", "private dialogue"

        self.reader.recognize_frame = recognize
        self.assertEqual(self.recognize(), ("Narrator", "private dialogue"))
        args, event = self.event()
        self.assertEqual(args[1], 0)
        self.assertEqual(event["outcome"], "accepted")
        self.assertEqual(event["frame_version"], 7)
        self.assertEqual(event["capture_id"], "capture-one")
        self.assertEqual(event["frame_age_ms"], 500)
        self.assertEqual(event["ocr_call_ms"], 250)
        self.assertEqual(event["attempt_ms"], 250)
        self.assertNotIn("private dialogue", repr(event))
        self.assertNotIn("Narrator", repr(event))
        observation = self.screen_observations[-1]
        self.assertEqual(observation.text, "private dialogue")
        self.assertFalse(observation.uncertain)
        self.assertTrue(observation.is_active())

    def test_screen_prefix_does_not_replace_canonical_speech_or_its_identity(self):
        canonical = RecognizedDialog(
            "Ada", "A complete prepared sentence.", "line", observed_text="A complete"
        )
        self.reader.recognize_frame = Mock(return_value=canonical)
        result = self.recognize()
        self.assertIs(result.dialog, canonical)
        self.assertEqual(self.screen_observations[-1].text, "A complete")
        self.assertEqual(
            canonical,
            RecognizedDialog("Ada", canonical.text, "line", observed_text="A"),
        )
        self.reader.speech_executor.submit.assert_not_called()

    def test_delayed_screen_observations_expire_on_replacement_and_session_changes(
        self,
    ):
        self.recognize()
        previous = self.screen_observations[-1]
        self.events.clear()
        self.recognize()
        self.assertFalse(previous.is_active())
        self.assertTrue(self.screen_observations[-1].is_active())
        for barrier in ("clear", "pause", "stop", "run"):
            with self.subTest(barrier=barrier):
                self.reader.playback_pause.set_paused(False)
                self.reader.stop_event.clear()
                self.events.clear()
                self.recognize()
                observation = self.screen_observations[-1]
                if barrier == "clear":
                    self.reader.clear_queue()
                elif barrier == "pause":
                    self.reader.playback_pause.set_paused(True)
                elif barrier == "stop":
                    self.reader.stop_event.set()
                else:
                    self.reader.run_id = "new-run"
                self.assertFalse(observation.is_active())

    def test_late_results_keep_old_run_and_never_enter_tracker(self):
        for barrier, reason in (
            ("stop", "ocr-stopped"),
            ("pause", "ocr-paused"),
            ("emergency", "ocr-emergency-stopped"),
            ("shutdown", "ocr-shutting-down"),
            ("focus", "ocr-focus-lost"),
            ("purpose", "ocr-purpose-changed"),
            ("owner", "ocr-owner-changed"),
            ("epoch", "ocr-epoch-changed"),
            ("run", "ocr-run-changed"),
            ("visibility", "ocr-visibility-changed"),
            ("unavailable", "ocr-capture-replaced-during-validation"),
            ("replacement", "ocr-capture-replaced-during-validation"),
            ("republished", "ocr-capture-replaced-during-validation"),
        ):
            with self.subTest(barrier=barrier):
                self.events.clear()
                self.screen_observations.clear()
                self.reader.stop_event.clear()
                self.reader.playback_pause.set_paused(False)
                self.reader.resume_after_emergency()
                self.reader.shutdown_requested.clear()
                self.focused = True
                self.purpose = "legacy"
                self.owner = None
                self.reader.frames.latest = self.snapshot
                run_id = self.reader.run_id

                def recognize(_):
                    if barrier == "stop":
                        self.reader.stop_event.set()
                    elif barrier == "pause":
                        self.reader.playback_pause.set_paused(True)
                    elif barrier == "emergency":
                        self.reader.emergency_stop()
                        # Isolate the emergency latch from capture cancellation.
                        self.reader.stop_event.clear()
                    elif barrier == "shutdown":
                        self.reader.shutdown_requested.set()
                    elif barrier == "focus":
                        self.focused = False
                    elif barrier == "purpose":
                        self.purpose = "another-purpose"
                    elif barrier == "owner":
                        self.owner = "another-owner"
                    elif barrier == "epoch":
                        self.reader.frames.invalidate_locked()
                    elif barrier == "run":
                        self.reader.run_id = "new-run"
                    elif barrier == "visibility":
                        self.reader.frames.latest = replace(
                            self.snapshot, visible=False
                        )
                    elif barrier == "republished":
                        with self.reader.state_lock:
                            self.reader.frames.publish_locked(
                                self.frame,
                                fingerprint="pixels",
                                captured_at=10.0,
                                visible=True,
                                complete=False,
                            )
                    else:
                        self.reader.frames.latest = replace(
                            self.snapshot,
                            frame=None if barrier == "unavailable" else object(),
                            fingerprint="replacement",
                        )
                    return "Narrator", "private dialogue"

                self.reader.recognize_frame = recognize
                self.assertIsNone(self.recognize())
                self.assertEqual(self.screen_observations, [])
                event = self.event()[1]
                self.assertEqual(event["outcome"], "stale")
                self.assertEqual(event["reason"], reason)
                self.assertEqual(event["run_id"], run_id)
                if barrier == "republished":
                    self.assertEqual(event["frame_version"], 7)
                    self.assertEqual(event["latest_frame_version"], 8)

    def test_hidden_expected_prefix_keeps_visibility_refusal(self):
        self.purpose = "expected-successor-prefix"
        self.reader.frames.latest = replace(self.snapshot, visible=False)
        self.assertIsNone(self.recognize(purpose=self.purpose))
        self.assertEqual(self.event()[1]["reason"], "ocr-frame-not-visible")

    def test_uncertainty_reports_confidence_but_stale_uncertainty_is_not_admitted(self):
        error = OCRUncertainError(
            OCRResult("Name", "private dialogue", 39, "sauvola", 1), 60
        )
        self.reader.recognize_frame = Mock(side_effect=error)
        self.reader.ocr_uncertain = Mock()
        self.assertIsNone(self.recognize())
        self.reader.ocr_uncertain.assert_called_once()
        self.assertEqual(self.screen_observations[-1].text, error.result.text)
        self.assertTrue(self.screen_observations[-1].uncertain)
        event = self.event()[1]
        self.assertEqual(
            (event["outcome"], event["ocr_confidence"], event["minimum_confidence"]),
            ("uncertain", 39, 60),
        )
        self.events.clear()
        self.screen_observations.clear()
        self.reader.ocr_uncertain.reset_mock()
        self.focused = False
        self.assertIsNone(self.recognize())
        self.reader.ocr_uncertain.assert_not_called()
        self.assertEqual(self.screen_observations, [])
        self.assertEqual(self.event()[1]["outcome"], "stale")

    def test_cancel_and_error_always_record_one_terminal_outcome(self):
        for error, outcome in [
            (OCRPreviewCancelled(), "cancelled"),
            (RuntimeError("private error text"), "error"),
        ]:
            with self.subTest(outcome=outcome):
                self.events.clear()
                self.reader.recognize_frame = Mock(side_effect=error)
                if outcome == "cancelled":
                    self.assertIsNone(self.recognize())
                else:
                    with self.assertRaises(RuntimeError) as caught:
                        self.recognize()
                    self.assertIs(caught.exception, error)
                event = self.event()[1]
                self.assertEqual(event["outcome"], outcome)
                self.assertEqual(event["error_type"], type(error).__name__)
                self.assertNotIn("private error text", repr(event))

    def test_broken_diagnostics_and_error_reporter_preserve_result_and_error(self):
        self.reader.pipeline.handler = Mock(side_effect=ValueError("sink"))
        self.reader.screen_observed = Mock(side_effect=ValueError("screen sink"))
        self.reader.report_error = Mock(side_effect=ValueError("reporter"))
        self.assertEqual(self.recognize(), ("Narrator", "private dialogue"))
        error = RuntimeError("recognition failed")
        self.reader.recognize_frame = Mock(side_effect=error)
        with self.assertRaises(RuntimeError) as caught:
            self.recognize()
        self.assertIs(caught.exception, error)

    def test_unavailable_capture_metadata_does_not_mask_result_or_error(self):
        class BrokenFrame:
            @property
            def provenance(self):
                raise ValueError("unavailable")

        for frame in (Mock(), BrokenFrame()):
            with self.subTest(frame=type(frame).__name__):
                self.frame = frame
                self.reader.frames.latest = replace(self.snapshot, frame=frame)
                self.events.clear()
                self.reader.recognize_frame = Mock(return_value=("Narrator", "text"))
                self.assertEqual(self.recognize(), ("Narrator", "text"))
                self.assertIsNone(self.event()[1]["capture_id"])
                self.events.clear()
                failure = RuntimeError("recognition error")
                self.reader.recognize_frame = Mock(side_effect=failure)
                with self.assertRaises(RuntimeError) as caught:
                    self.recognize()
                self.assertIs(caught.exception, failure)
                self.assertEqual(self.event()[1]["outcome"], "error")

    def test_custom_tracker_and_failing_diagnostic_sink_cannot_abort_admission(self):
        for tracker in (Mock(), SimpleNamespace(admission_reason="empty")):
            reporter = TrackerAdmissionDiagnostics(Mock(side_effect=ValueError("sink")))
            reporter.observe(
                tracker,
                "run",
                "visual",
                FrameSnapshot(self.frame, version=7),
                "visual-only",
            )
            reporter.finish()
        tracker = IncrementalDialogTracker()
        reporter.observe(tracker, "run", "ocr", FrameSnapshot(self.frame, version=7))
        reporter.observe(tracker, "run", "ocr", FrameSnapshot(self.frame, version=8))
        reporter.finish()

    def test_tracker_wait_coalesces_cached_observations_and_flushes_once(self):
        tracker = IncrementalDialogTracker(clock=lambda: self.now)
        tracker.observe("Narrator", "private dialogue")
        reporter = TrackerAdmissionDiagnostics(self.reader.pipeline.report)
        for i in range(2000):
            self.now = 10 + i * 0.1
            reporter.observe(
                tracker,
                self.reader.run_id,
                "cached",
                FrameSnapshot(self.frame, version=i),
            )
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.events[0][1]["phase"], "started")
        reporter.finish()
        reporter.finish()
        self.assertEqual(len(self.events), 2)
        summary = self.events[1][1]
        self.assertEqual(summary["observations"], 2000)
        self.assertAlmostEqual(summary["span_ms"], 199900)
        self.assertNotIn("private dialogue", repr(summary))
        self.assertEqual(summary["frame_version"], 1999)

    def test_tracker_run_and_route_changes_are_separate_spans(self):
        tracker = IncrementalDialogTracker(clock=lambda: self.now)
        tracker.observe("Narrator", "private dialogue")
        reporter = TrackerAdmissionDiagnostics(self.reader.pipeline.report)
        for run_id, route in [
            ("first", "ocr"),
            ("first", "cached"),
            ("second", "cached"),
        ]:
            reporter.observe(
                tracker, run_id, route, FrameSnapshot(self.frame, version=7)
            )
        self.assertEqual(len(self.events), 3)
        self.assertEqual(
            [e[1]["run_id"] for e in self.events], ["first", "first", "second"]
        )

    def test_loop_stop_flushes_repeated_wait_without_scheduling_new_speech(self):
        tracker = IncrementalDialogTracker(clock=lambda: self.now)
        self.reader.tracker_factory = lambda **_: tracker
        self.reader.adaptive_policy_factory = lambda **_: self.policy

        def update_policy(*_args, **_kwargs):
            if self.reader.frames.latest.version == self.snapshot.version:
                self.now += 1
                with self.reader.pause_condition:
                    self.reader.frames.publish_locked(
                        self.frame,
                        fingerprint="pixels",
                        visible=True,
                        complete=False,
                        captured_at=self.now,
                    )
            else:
                self.reader.stop_event.set()
            return 0.1

        self.policy.observe.side_effect = update_policy
        self.reader.dialog_observed = Mock(return_value=False)
        self.reader.report_error.side_effect = lambda _: self.reader.stop_event.set()
        self.reader._schedule_tracked_chunks = Mock()
        self.reader._run_ocr(self.reader.stop_event)
        self.reader.report_error.assert_not_called()
        self.assertFalse(self.reader.frames.pending)
        self.reader._schedule_tracked_chunks.assert_not_called()
        self.assertEqual(self.events[-1][0][0], "tracker-admission")
        self.assertEqual(self.events[-1][1]["phase"], "summary")
        self.assertEqual(self.events[-1][1]["reason"], "routing-held")
        self.assertEqual(self.events[-1][1]["observations"], 2)
