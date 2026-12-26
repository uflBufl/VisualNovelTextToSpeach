import json
import unittest
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from tests.reading.test_live import process_advance_ocr
from vntts.reading.advance.request import AutoAdvanceAttempt
from vntts.reading.frames import FrameSnapshot
from vntts.reading.live import LiveDialogReader
from vntts.reading.tracking import SpeechChunk
from vntts.support import GenerationTimelineLog
from vntts.support_timeline_acquisition import TimelineAcquisition


class ReadingGateDiagnosticsTest(unittest.TestCase):
    def reader(self, **overrides):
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
            auto_advance=Mock(return_value=True),
            require_visible_auto_advance=True,
            pipeline_event_handler=Mock(),
        )
        options.update(overrides)
        reader = LiveDialogReader(**options)
        reader.active_generation = reader.advance.ready_generation = 3
        reader.frames.latest = FrameSnapshot(
            visible=True, complete=True, fingerprint=b"latest", version=25
        )
        reader.frames.routed = FrameSnapshot(fingerprint=b"routed")
        reader.frames.processed_version = 24
        reader.frames.epoch = 4
        reader.last_observation = ("Alice", "Hello.")
        return reader

    def set_distinct_frames(self, reader):
        reader.frames.routed = replace(reader.frames.routed, frame=object())
        reader.frames.latest = replace(reader.frames.latest, frame=object())
        return reader.frames.routed.frame, reader.frames.latest.frame

    def test_exact_visual_refusal_has_branch_state_without_changing_dispatch(self):
        events = []
        reader = self.reader(
            pipeline_event_handler=lambda *args, **details: events.append(
                (args, details)
            )
        )
        with patch("vntts.reading.advance.timers.Timer"):
            reader.advance.request(3)
            process_advance_ocr(reader)
        reader.advance.callback.assert_not_called()
        events = [
            event
            for event in events
            if event[0][0] == "auto-advance-withheld"
            and event[1].get("reason") != "schedule-precondition"
        ]
        self.assertEqual(len(events), 1)
        args, event = events[0]
        self.assertEqual(args[:2], ("auto-advance-withheld", 3))
        self.assertEqual(event["reason"], "owned-frame-not-visible-and-stable")
        self.assertIs(event["routed_latest_equal"], True)
        self.assertIs(event["visible"], True)
        self.assertIs(event["completion_cue"], True)
        self.assertIs(event["focused"], True)
        self.assertEqual(event["frame_version"], 26)
        self.assertEqual(event["processed_frame_version"], 24)
        self.assertEqual(event["frame_route_epoch"], 5)

    def test_fresh_equivalent_ocr_compares_original_request_anchor(self):
        reader = self.reader(frame_equivalent=Mock(return_value=True))
        anchor, latest = self.set_distinct_frames(reader)
        with patch("vntts.reading.advance.timers.Timer"):
            reader.advance.request(3)
            process_advance_ocr(reader)
        reader.frame_equivalent.assert_called_once_with(anchor, latest)
        reader.advance.callback.assert_called_once()
        self.assertIs(reader.frames.routed.frame, latest)
        self.assertEqual(reader.frames.routed.fingerprint, b"latest")
        event = reader.pipeline.handler.call_args.kwargs
        self.assertIs(event["routed_frame_equivalent"], True)
        self.assertGreaterEqual(event["frame_equivalence_ms"], 0)

    def test_equivalence_cannot_accept_stale_or_unowned_frame(self):
        def cancel_running_preparation(reader):
            running = Future()
            running.set_running_or_notify_cancel()
            reader.speech_executor.submit.return_value = running
            chunk = reader.speech.admit(SpeechChunk(3, "Ada", "Preparing."))
            reader.speech.dispatch()
            with ExitStack() as cleanup, reader.state_lock:
                reader.speech.cancel_locked(chunk, cleanup)

        for mutation in (
            lambda reader: setattr(
                reader.frames,
                "latest",
                replace(reader.frames.latest, version=reader.frames.latest.version + 1),
            ),
            lambda reader: reader.frames.invalidate_locked(),
            lambda reader: setattr(reader, "run_id", "new-run"),
            lambda reader: setattr(reader, "stable_frame_owner", lambda: "new-owner"),
            lambda reader: setattr(
                reader.frames, "latest", replace(reader.frames.latest, frame=object())
            ),
            lambda reader: setattr(reader.frames, "uncertain", True),
            lambda reader: reader.playback_pause.set_paused(True),
            lambda reader: reader.request_emergency_stop(),
            lambda reader: reader.shutdown_requested.set(),
            lambda reader: setattr(reader.playback, "current", object()),
            lambda reader: reader.speech.admit(SpeechChunk(3, "Ada", "Queued.")),
            cancel_running_preparation,
            lambda reader: setattr(reader.advance, "ready_generation", None),
            lambda reader: setattr(reader, "suppressed_generation", 3),
            lambda reader: reader.stop_event.set(),
            lambda reader: setattr(reader.capture, "focus_probe", lambda: False),
        ):
            with self.subTest(mutation=mutation):
                reader = self.reader()
                self.set_distinct_frames(reader)

                def compare(*frames):
                    self.assertFalse(reader.state_lock._is_owned())
                    mutation(reader)
                    return True

                reader.frame_equivalent = compare
                with patch("vntts.reading.advance.timers.Timer"):
                    reader.advance.request(3)
                    process_advance_ocr(reader)
                reader.advance.callback.assert_not_called()

    def test_failed_key_callback_is_not_retried_by_later_ocr(self):
        error = RuntimeError("ambiguous key failure")
        reader = self.reader(
            frame_equivalent=Mock(return_value=True),
            auto_advance=Mock(side_effect=error),
        )
        self.set_distinct_frames(reader)
        with patch("vntts.reading.advance.timers.Timer"):
            reader.advance.request(3)
            process_advance_ocr(reader)
            process_advance_ocr(reader)
            process_advance_ocr(reader)
        reader.advance.callback.assert_called_once()
        reader.report_error.assert_called_once_with(error)
        self.assertIsNone(reader.advance.frame_request)
        self.assertEqual(reader.advance.failed_generation, 3)

    def test_focus_lost_during_comparison_reports_focus_wait(self):
        reader = self.reader()
        self.set_distinct_frames(reader)

        def lose_focus(*_frames):
            reader.capture.focus_probe = lambda: False
            return True

        reader.frame_equivalent = lose_focus
        with patch("vntts.reading.advance.timers.Timer"):
            reader.advance.request(3)
            process_advance_ocr(reader)
        reader.advance.callback.assert_not_called()
        event = reader.pipeline.handler.call_args.kwargs
        self.assertEqual(event["reason"], "game-focus-lost-before-dispatch")
        self.assertIs(event["focused"], False)

    def test_changed_glyphs_and_comparison_errors_keep_visual_barrier(self):
        for comparator in (Mock(return_value=False), Mock(side_effect=ValueError)):
            with self.subTest(comparator=comparator):
                reader = self.reader(frame_equivalent=comparator)
                self.set_distinct_frames(reader)
                with patch("vntts.reading.advance.timers.Timer"):
                    reader.advance.request(3)
                    process_advance_ocr(reader)
                reader.advance.callback.assert_not_called()

    def test_stale_timer_keeps_current_timer_without_requesting_ocr(self):
        reader = self.reader()
        pending = reader.advance.timers.current = Mock()
        reader.advance.timers.serial = 6
        reader.advance.request(3, 5)
        self.assertIs(reader.advance.timers.current, pending)
        reader.advance.callback.assert_not_called()
        self.assertIsNone(reader.advance.frame_request)

    def test_scheduler_barrier_reports_why_no_timer_was_created(self):
        reader = self.reader()
        reader.frames.uncertain = True
        with (
            patch("vntts.reading.advance.timers.Timer") as timer,
            patch("vntts.reading.pipeline.advance.monotonic", return_value=10.0),
            patch.object(
                reader.speech,
                "gate_details_locked",
                wraps=reader.speech.gate_details_locked,
            ) as snapshot,
        ):
            reader.advance.maybe_schedule()
            reader.advance.maybe_schedule()
        timer.assert_not_called()
        snapshot.assert_called_once_with()
        reader.advance.callback.assert_not_called()
        event = reader.pipeline.handler.call_args.kwargs
        self.assertEqual(event["reason"], "schedule-precondition")
        self.assertIs(event["observation_uncertain"], True)
        self.assertEqual(event["dialog_ready_generation"], 3)

    def test_repeated_wait_is_sampled_once_per_second_and_outside_state_lock(self):
        reader = self.reader()
        events = []

        def record(*args, **details):
            self.assertFalse(reader.state_lock._is_owned())
            if (
                args[0] == "auto-advance-withheld"
                and details.get("reason") != "schedule-precondition"
            ):
                events.append(details)

        reader.pipeline.handler = record
        with (
            patch("vntts.reading.advance.timers.Timer"),
            patch("vntts.reading.pipeline.advance.monotonic") as clock,
        ):
            for now in (10.0, 10.1, 10.9, 11.0):
                clock.return_value = now
                reader.advance.request(3)
                process_advance_ocr(reader)
        self.assertEqual(len(events), 2)
        reader.advance.callback.assert_not_called()

    def test_typed_control_and_prefix_barriers_are_preserved(self):
        for refusal, reason in (
            ("reading-control-barrier", "reading-control-barrier"),
            ("visual-wait", "canonical-full-text-not-confirmed"),
        ):
            with self.subTest(refusal=refusal):
                reader = self.reader(
                    auto_advance=Mock(return_value=AutoAdvanceAttempt(False, refusal))
                )
                reader.frames.routed = replace(
                    reader.frames.routed, fingerprint=reader.frames.latest.fingerprint
                )
                reader.frame_equivalent = lambda *_: True
                with patch("vntts.reading.advance.timers.Timer"):
                    reader.advance.request(3)
                    process_advance_ocr(reader)
                self.assertIsNone(reader.advance.pending_generation)
                self.assertIsNone(reader.advance.failed_generation)
                self.assertEqual(
                    reader.pipeline.handler.call_args.kwargs["reason"], reason
                )

    def test_visual_wait_evidence_survives_ordinary_timeline_eviction(self):
        log = GenerationTimelineLog(maximum_entries=1)
        reader = self.reader(pipeline_event_handler=log.record)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reading.jsonl"
            log.start_acquisition(path)
            with patch("vntts.reading.advance.timers.Timer"):
                reader.advance.request(3)
                process_advance_ocr(reader)
            log.record("capture", 4, 30.0)
            log.stop_acquisition()
            events = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(log.snapshot()[0]["generation"], 4)
        event = next(
            e
            for e in events
            if e.get("stage") == "auto-advance-withheld"
            and e.get("reason") == "owned-frame-not-visible-and-stable"
        )
        self.assertEqual(event["reason"], "owned-frame-not-visible-and-stable")
        self.assertEqual(event["generation"], 3)
        self.assertEqual(event["run_id"], reader.run_id)
        self.assertIs(event["routed_latest_equal"], True)
        self.assertEqual(event["frame_version"], 26)
        self.assertEqual(event["processed_frame_version"], 24)

    def test_partial_click_reason_survives_refusal_and_timeline_sanitizing(self):
        reason = "click-mouse-up-uncertain"
        log = GenerationTimelineLog()
        reader = self.reader(
            auto_advance=Mock(return_value=AutoAdvanceAttempt(False, reason)),
            frame_equivalent=Mock(return_value=True),
            pipeline_event_handler=log.record,
        )
        self.set_distinct_frames(reader)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reading.jsonl"
            log.start_acquisition(path)
            with patch("vntts.reading.advance.timers.Timer"):
                reader.advance.request(3)
                process_advance_ocr(reader)
                process_advance_ocr(reader)
            log.record("auto-advance-withheld", 3, 30.0, reason="click-PRIVATE-reason")
            log.stop_acquisition()

            reader.advance.callback.assert_called_once()
            raw = path.read_text()
            self.assertNotIn("PRIVATE", raw)
            journal_reasons = [
                json.loads(line).get("reason") for line in raw.splitlines()
            ]
            self.assertIn(reason, journal_reasons)
            in_memory_reasons = [
                event.get("reason")
                for timeline in log.snapshot()
                for event in timeline["events"]
            ]
            self.assertIn(reason, in_memory_reasons)
            self.assertNotIn("click-PRIVATE-reason", in_memory_reasons)

    def test_journal_retains_known_reasons_and_hashes_owner_without_private_text(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reading.jsonl"
            journal = TimelineAcquisition(path)
            journal.record(
                {
                    "stage": "stable-frame-gate",
                    "reason": "prefix-render-not-quiet",
                    "owner": "PRIVATEowner",
                    "fingerprint": sha256(b"PRIVATEpixels").hexdigest()[:16],
                    "candidate_frames": 2,
                    "text": "PRIVATEdialogue",
                }
            )
            journal.record(
                {
                    "reason": "PRIVATEreason",
                    "fingerprint": "PRIVATEfingerprint",
                    "source_sha256": "PRIVATEsource",
                    "PRIVATE numeric key": 12,
                    "PRIVATEkey": 13,
                    "text": 14,
                    "path": "PRIVATEpath",
                }
            )
            journal.stop()
            raw = path.read_text()
            events = [
                json.loads(line)
                for line in raw.splitlines()
                if json.loads(line)["kind"] == "event"
            ]
        self.assertNotIn("PRIVATE", raw)
        self.assertEqual(events[0]["reason"], "prefix-render-not-quiet")
        self.assertEqual(events[0]["owner"], sha256(b"PRIVATEowner").hexdigest()[:16])
        self.assertEqual(events[0]["candidate_frames"], 2)
        self.assertNotIn("reason", events[1])
        self.assertNotIn("text", events[1])

    def test_queue_cancellation_and_ocr_uncertainty_keep_causal_evidence(self):
        log = GenerationTimelineLog()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "timeline.jsonl"
            log.start_acquisition(path)
            for stage, reason in (
                ("observation-invalidated", "ocr-uncertain"),
                ("queue-cancelled", "clear-queue"),
                ("queue-cancelled", "emergency-stop"),
                ("queue-cancelled", "explicit-sequence-replacement"),
            ):
                log.record(
                    stage,
                    3,
                    12.5,
                    reason=reason,
                    ocr_confidence=42.5,
                    minimum_confidence=60,
                    playback_id="prepared-7",
                    current_chunk_present=True,
                    speech_future_count=2,
                    text="PRIVATEdialogue",
                    worker_path="PRIVATEpath",
                )
            log.stop_acquisition()
            raw = path.read_text()
            events = [
                json.loads(line)
                for line in raw.splitlines()
                if json.loads(line)["kind"] == "event"
            ]
        self.assertEqual(len(events), 4)
        self.assertEqual(events[0]["stage"], "observation-invalidated")
        self.assertEqual(events[0]["reason"], "ocr-uncertain")
        self.assertEqual(events[0]["ocr_confidence"], 42.5)
        self.assertEqual(events[0]["minimum_confidence"], 60)
        self.assertEqual(events[0]["playback_id"], "prepared-7")
        self.assertEqual(events[0]["speech_future_count"], 2)
        self.assertIs(events[0]["current_chunk_present"], True)
        self.assertEqual(
            [event["reason"] for event in events[1:]],
            ["clear-queue", "emergency-stop", "explicit-sequence-replacement"],
        )
        self.assertNotIn("PRIVATE", raw)

    def test_native_and_generation_lanes_keep_only_bounded_schema(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.jsonl"
            journal = TimelineAcquisition(path)
            journal.record(
                {
                    "category": "audio",
                    "operation": "rust-worker-finished",
                    "backend": "rust",
                    "callback_count": 10,
                    "callback_timing_max_gap_seconds": 0.3,
                    "dac_timing_max_offset_position_frames": 20,
                    "source_sha256": "a" * 64,
                    "model": "PRIVATE-model",
                    "device_name": "PRIVATE-device",
                }
            )
            journal.record(
                {
                    "category": "generation",
                    "operation": "generation-published",
                    "provider": "moss-tts",
                    "completion": "complete",
                    "cache_source": "fresh-generation",
                    "chunk_count": 4,
                    "sample_count": 48000,
                }
            )
            journal.stop()
            raw = path.read_text()
            events = [
                json.loads(line)
                for line in raw.splitlines()
                if json.loads(line)["kind"] == "event"
            ]
        self.assertNotIn("PRIVATE", raw)
        self.assertEqual(events[0]["callback_timing_max_gap_seconds"], 0.3)
        self.assertEqual(events[0]["source_sha256"], "a" * 64)
        self.assertEqual(events[1]["provider"], "moss-tts")
        self.assertEqual(events[1]["chunk_count"], 4)

    def test_callback_refusal_cannot_inject_private_reason_into_timeline(self):
        reader = self.reader(
            auto_advance=Mock(return_value=AutoAdvanceAttempt(False, "PRIVATEreason"))
        )
        reader.frames.routed = replace(
            reader.frames.routed, fingerprint=reader.frames.latest.fingerprint
        )
        reader.frame_equivalent = lambda *_: True
        reader.advance.request(3)
        process_advance_ocr(reader)
        event = reader.pipeline.handler.call_args.kwargs
        self.assertEqual(event["reason"], "callback-blocked")
        self.assertNotIn("PRIVATE", repr(event))
        self.assertEqual(reader.advance.failed_generation, 3)
