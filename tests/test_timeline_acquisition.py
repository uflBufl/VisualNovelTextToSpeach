import json
import logging
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch
from uuid import uuid4

from tests.error_logging_fixtures import isolated_application_error_log
from vntts.support import GenerationTimelineLog


def read_journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class TimelineAcquisitionTest(unittest.TestCase):
    def test_capture_and_ocr_share_reading_identity_and_keep_safe_geometry(self):
        from dataclasses import replace
        from unittest.mock import Mock

        from vntts.capture.provenance import CaptureProvenance
        from vntts.controller import AppController
        from vntts.reading.capture import ReadingCapture
        from vntts.reading.live import LiveDialogReader

        session_id, capture_session_id, capture_id = (uuid4().hex for _ in range(3))
        log = GenerationTimelineLog()
        controller = AppController.__new__(AppController)
        controller._pipeline_event_sink = log.record
        controller.pipeline_event_handler = controller._record_pipeline_event
        controller.live_reader_session_id = session_id
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            pipeline_event_handler=controller.pipeline_event_handler,
        )
        controller.live_reader = reader
        reader.active_generation = 1
        bounds = {"left": 10, "top": 20, "width": 300, "height": 140}
        provenance = CaptureProvenance(
            capture_id=capture_id,
            run_id=reader.run_id,
            started_monotonic=1.0,
            completed_monotonic=1.1,
            requested_window_title="PRIVATE requested title",
            window_id=12,
            window_title="PRIVATE title",
            owner_pid=42,
            window_bounds={**bounds, "extra": {"text": "PRIVATE nested"}},
            capture_bounds=bounds,
            output_dimensions=(600, 280),
            success=True,
            session_id=capture_session_id,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log.start_acquisition(path)
            capture = ReadingCapture(controller)
            capture.record_provenance(reader, replace(provenance, run_id="retired"))
            capture.record_provenance(Mock(run_id=reader.run_id), provenance)
            capture.record_provenance(reader, provenance)
            reader.pipeline.report("ocr-attempt", 1, 1.2, capture_id=capture_id)
            log.stop_acquisition()
            journal = [
                entry for entry in read_journal(path) if entry["kind"] == "event"
            ]
            self.assertNotIn("PRIVATE", path.read_text())

        timelines = log.snapshot()
        self.assertEqual(len(timelines), 1)
        timeline = timelines[0]
        self.assertEqual(
            (timeline["session_id"], timeline["run_id"]), (session_id, reader.run_id)
        )
        events = timeline["events"]
        self.assertEqual(
            [event["stage"] for event in events], ["capture", "ocr-attempt"]
        )
        for capture in (events[0], journal[0]):
            self.assertEqual(capture["capture_session_id"], capture_session_id)
            self.assertEqual(capture["window_bounds"], bounds)
            self.assertEqual(capture["capture_bounds"], bounds)
            self.assertEqual(capture["output_dimensions"], [600, 280])
            self.assertNotIn("PRIVATE", repr(capture))
        for event in journal:
            self.assertEqual(
                (event["session_id"], event["run_id"]), (session_id, reader.run_id)
            )
            self.assertEqual(event["capture_id"], capture_id)

    def test_journal_omits_invalid_capture_geometry(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            log.acquisition.record(
                {
                    "stage": "capture",
                    "window_bounds": {
                        "left": 1,
                        "top": 2,
                        "width": "PRIVATE",
                        "height": 4,
                    },
                    "capture_bounds": {"left": 1, "top": 2, "width": True, "height": 4},
                    "output_dimensions": [1, {"text": "PRIVATE"}],
                }
            )
            log.acquisition.record(
                {
                    "stage": "capture",
                    "window_bounds": "{'left': 1, 'top': 2, 'width': 3, 'height': 4}",
                    "output_dimensions": "(6, 8)",
                }
            )
            log.stop_acquisition()
            events = [entry for entry in read_journal(path) if entry["kind"] == "event"]
            self.assertNotIn("PRIVATE", path.read_text())
        for field in ("window_bounds", "capture_bounds", "output_dimensions"):
            self.assertNotIn(field, events[0])
        self.assertEqual(
            events[1]["window_bounds"], {"left": 1, "top": 2, "width": 3, "height": 4}
        )
        self.assertEqual(events[1]["output_dimensions"], [6, 8])

    def test_borrowed_recording_keeps_audio_identity_without_chapter_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            log.record(
                "route-decision",
                1,
                1.0,
                line_id=None,
                audio_line_id="other-story:47",
                effective_source="generated",
            )
            log.stop_acquisition()
            event = next(
                entry for entry in read_journal(path) if entry["kind"] == "event"
            )
            self.assertEqual(event["audio_line_id"], "other-story:47")
            self.assertNotIn("line_id", event)
            self.assertEqual(
                log.snapshot()[0]["events"][0]["audio_line_id"], "other-story:47"
            )

    def test_input_dispatch_fields_and_correlation_survive_acquisition(self):
        dispatch_id = str(uuid4())
        details = {
            "dispatch_id": dispatch_id,
            "input_origin": "user-diagnostic",
            "mechanism": "sendinput",
            "input_key": "enter",
            "key_code": 13,
            "started_monotonic": 1.0,
            "completed_monotonic": 1.3,
            "press_started_monotonic": 1.01,
            "press_completed_monotonic": 1.02,
            "release_started_monotonic": 1.1,
            "release_completed_monotonic": 1.2,
            "batch_started_monotonic": 1.01,
            "batch_completed_monotonic": 1.2,
            "batch_error_type": "OSError",
            "input_events_requested": 2,
            "input_events_sent": 1,
            "cleanup_events_sent": 1,
            "native_error_code": 5,
            "success": False,
            "error_type": "OSError",
            "press_error_type": "OSError",
            "release_error_type": "RuntimeError",
            "before_selected_window_id": 20,
            "before_selected_pid": 42,
            "before_foreground_window_id": 20,
            "before_foreground_pid": 42,
            "before_focused": True,
            "after_selected_window_id": 20,
            "after_selected_pid": 42,
            "after_foreground_window_id": 30,
            "after_foreground_pid": 43,
            "after_focused": False,
            "before_focus_error_type": "OSError",
            "after_focus_error_type": "RuntimeError",
            "line_id": "story:47",
            "event_id": "story:47:dialogue",
            "occurrence_id": 7,
            "playback_id": str(uuid4()),
            "capture_id": str(uuid4()),
            "run_started_at": 0.5,
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            log.record(
                "key-input",
                1,
                1.3,
                **details,
                text="PRIVATE text",
                window_title="PRIVATE title",
            )
            log.record("key-dispatch", 1, 1.3, dispatch_id=dispatch_id)
            # Exercise the journal's own trust boundary independently of the timeline.
            log.acquisition.record(
                {
                    "stage": "key-input",
                    "dispatch_id": "PRIVATE ID",
                    "input_key": "PRIVATE key",
                    "release_error_type": "PRIVATE exception",
                    "key_code": True,
                }
            )
            log.stop_acquisition()
            events = [entry for entry in read_journal(path) if entry["kind"] == "event"]
            in_memory_input = next(
                event
                for event in log.snapshot()[0]["events"]
                if event["stage"] == "key-input"
            )
            for key, value in details.items():
                self.assertEqual(in_memory_input[key], value)
            self.assertNotIn("PRIVATE", path.read_text())
        for key, value in details.items():
            self.assertEqual(events[0][key], value)
        self.assertEqual(events[1]["dispatch_id"], dispatch_id)
        self.assertEqual(set(events[2]), {"kind", "acquisition_id", "stage"})

    def test_game_click_outcomes_are_allowlisted_and_typed(self):
        outcomes = (
            ("anecdote-click", "click-button-held-after-hover", False, True),
            ("anecdote-click", "click-mouse-up-uncertain", False, False),
            ("anecdote-click", "click-mouse-up-recovered", True, False),
            ("map-click", "click-mouse-up-recovered", True, False),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "click.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            expected = []
            for method, reason, dispatched, retryable in outcomes:
                details = {
                    "input_method": method,
                    "reason": reason,
                    "dispatched": dispatched,
                    "retryable_before_dispatch": retryable,
                }
                expected.append(details)
                log.record("key-input", 1, 1.0, **details)
            unsafe = {
                "input_method": "PRIVATE-method",
                "reason": "click-PRIVATE-reason",
                "dispatched": 1,
                "retryable_before_dispatch": "false",
            }
            log.record("key-input", 1, 1.0, **unsafe)
            log.acquisition.record({"stage": "key-input", **unsafe})
            log.stop_acquisition()

            in_memory = log.snapshot()[0]["events"]
            journal = [
                entry for entry in read_journal(path) if entry["kind"] == "event"
            ]
            for events in (in_memory, journal):
                for event, details in zip(
                    events[: len(expected)], expected, strict=True
                ):
                    for field, value in details.items():
                        self.assertEqual(event[field], value)
                        self.assertIs(type(event[field]), type(value))
                for event in events[len(expected) :]:
                    self.assertTrue(unsafe.keys().isdisjoint(event))
            self.assertNotIn("PRIVATE", path.read_text())

    def test_opt_out_and_early_evidence_survives_memory_eviction(self):
        log = GenerationTimelineLog(maximum_entries=1)
        self.assertNotIn("acquisition", log.report())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "capture.jsonl"
            log.start_acquisition(path)
            for generation in range(1, 2002):
                log.record("capture", generation, float(generation))
            status = log.stop_acquisition()
            records = read_journal(path)
        self.assertFalse(status["writer_running"])
        self.assertEqual(log.snapshot()[0]["generation"], 2001)
        self.assertEqual(records[0]["kind"], "start")
        self.assertIs(records[0]["complete"], False)
        events = [entry for entry in records if entry["kind"] == "event"]
        self.assertEqual(events[0]["event_sequence"], 1)
        self.assertEqual(events[0]["generation"], 1)
        self.assertEqual(records[-1]["kind"], "stop")
        self.assertEqual(records[-1]["written_events"], len(events))
        self.assertEqual(status["accepted_events"] + status["dropped_events"], 2001)
        self.assertEqual(status["written_events"], status["accepted_events"])
        self.assertFalse(records[-1]["complete"])
        self.assertEqual(records[-1]["status"], "cutoff-written")
        self.assertTrue(status["file_closed"])

    def test_restart_requires_new_file_and_keeps_identity_and_privacy(self):
        session, run, playback, capture = [uuid4().hex for _ in range(4)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "first.jsonl"
            log = GenerationTimelineLog()
            first = log.start_acquisition(path)
            with self.assertRaisesRegex(RuntimeError, "already running"):
                log.start_acquisition(Path(directory) / "duplicate.jsonl")
            log.record(
                "route-decision",
                1,
                10.5,
                session_id=session,
                run_id=run,
                playback_id=playback,
                capture_id=capture,
                line_id="reverse1999:47",
                occurrence_id=7,
                text="PRIVATE dialogue",
                pixels=b"PRIVATE pixels",
                reason="PRIVATE reason",
                window_title="PRIVATE title",
            )
            log.stop_acquisition()
            original = path.read_bytes()
            restarted = GenerationTimelineLog()
            with self.assertRaises(FileExistsError):
                restarted.start_acquisition(path)
            self.assertEqual(path.read_bytes(), original)
            next_path = Path(directory) / "second.jsonl"
            second = restarted.start_acquisition(next_path)
            restarted.record("capture", 1, 20.0, session_id=session, run_id=uuid4().hex)
            restarted.stop_acquisition()
            event = read_journal(path)[1]
        self.assertNotEqual(first["acquisition_id"], second["acquisition_id"])
        self.assertNotIn(b"PRIVATE", original)
        self.assertEqual(event["session_id"], session)
        self.assertEqual(event["run_id"], run)
        self.assertEqual(event["playback_id"], playback)
        self.assertEqual(event["capture_id"], capture)
        self.assertEqual(event["occurrence_id"], 7)
        self.assertEqual(event["clock_origin"], 10.5)

    def test_event_and_byte_caps_preserve_prefix_and_report_drops(self):
        for limits in ({"maximum_events": 2}, {"maximum_bytes": 4096}):
            with self.subTest(limits=limits), TemporaryDirectory() as directory:
                path = Path(directory) / "journal.jsonl"
                log = GenerationTimelineLog()
                log.start_acquisition(path, **limits)
                for generation in range(1, 50):
                    log.record("capture", generation, float(generation))
                status = log.stop_acquisition()
                records = read_journal(path)
                self.assertLessEqual(
                    path.stat().st_size, limits.get("maximum_bytes", 8 * 1024 * 1024)
                )
            self.assertTrue(status["capped"])
            self.assertGreater(status["dropped_events"], 0)
            self.assertEqual(records[1]["event_sequence"], 1)
            self.assertFalse(records[-1]["complete"])
            if "maximum_events" in limits:
                self.assertEqual(status["written_events"], 2)

    def test_blocked_writer_never_blocks_record_or_bounded_stop(self):
        entered, release = Event(), Event()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            acquisition = log.acquisition
            original_write = acquisition._write

            def blocked(payload):
                entered.set()
                self.assertTrue(release.wait(5))
                original_write(payload)

            try:
                with patch.object(acquisition, "_write", side_effect=blocked):
                    log.record("capture", 1, 1.0)
                    self.assertTrue(entered.wait(1))
                    producer = Thread(
                        target=lambda: [
                            log.record("capture", 1, 2.0) for _ in range(130)
                        ]
                    )
                    producer.start()
                    producer.join(1)
                    self.assertFalse(producer.is_alive())
                    before = time.monotonic()
                    status = log.stop_acquisition(timeout=0.01)
                    self.assertLess(time.monotonic() - before, 0.5)
                    self.assertTrue(status["writer_running"])
                    self.assertGreater(status["pending_events"], 0)
                    self.assertGreater(status["dropped_events"], 0)
                    self.assertEqual(read_journal(path)[-1]["kind"], "start")
                    release.set()
                    log.stop_acquisition()
            finally:
                release.set()
                log.stop_acquisition()

    def test_stop_does_not_wait_for_existing_timeline_persistence(self):
        entered, release = Event(), Event()
        with TemporaryDirectory() as directory:
            log = GenerationTimelineLog(path=Path(directory) / "timelines.json")
            self.addCleanup(log.close)
            log.start_acquisition(Path(directory) / "journal.jsonl")
            original_write = log._write_snapshot

            def blocked(report):
                entered.set()
                self.assertTrue(release.wait(5))
                original_write(report)

            producer = Thread(target=lambda: log.record("capture", 1, 2.0))
            try:
                with patch.object(log, "_write_snapshot", side_effect=blocked):
                    log.record("capture", 1, 1.0)
                    self.assertTrue(entered.wait(1))
                    producer.start()
                    producer.join(1)
                    self.assertFalse(producer.is_alive())
                    self.assertTrue(log.persistence_status()["writer_running"])
                    before = time.monotonic()
                    log.stop_acquisition(timeout=0.01)
                    self.assertLess(time.monotonic() - before, 0.5)
                    self.assertTrue(log.persistence_status()["writer_running"])
                    release.set()
                    self.assertFalse(log.close()["pending"])
            finally:
                release.set()
                if producer.ident is not None:
                    producer.join(1)
                log.stop_acquisition()
                log.close()

    def test_write_failure_stays_incomplete_and_does_not_abort_timeline(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            with patch.object(
                log.acquisition, "_write", side_effect=OSError("PRIVATE path")
            ):
                self.assertTrue(log.record("capture", 1, 1.0))
                status = log.stop_acquisition()
            self.assertEqual(status["error_type"], "OSError")
            self.assertFalse(status["writer_running"])
            self.assertEqual(status["pending_events"], 1)
            self.assertEqual(read_journal(path)[-1]["kind"], "start")
            self.assertNotIn("PRIVATE", repr(log.report()))
        self.assertEqual(log.snapshot()[0]["generation"], 1)

    def test_close_failure_cannot_make_standalone_file_claim_completion(self):
        from unittest.mock import Mock

        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            original = log.acquisition.file
            wrapped = Mock(wraps=original)
            wrapped.close.side_effect = OSError("PRIVATE close failure")
            log.acquisition.file = wrapped
            try:
                log.record("capture", 1, 1.0)
                status = log.stop_acquisition()
                final = read_journal(path)[-1]
                self.assertFalse(final["complete"])
                self.assertEqual(final["file_close"], "unobserved")
                self.assertEqual(status["error_type"], "OSError")
                self.assertFalse(status["file_closed"])
                self.assertNotIn("PRIVATE", repr(log.report()))
            finally:
                original.close()

    def test_stop_is_cutoff_and_late_events_are_visible_only_in_live_status(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "journal.jsonl"
            log = GenerationTimelineLog()
            log.start_acquisition(path)
            log.record("capture", 1, 1.0)
            log.stop_acquisition()
            stopped = path.read_bytes()
            log.record("capture", 2, 2.0)
            self.assertEqual(path.read_bytes(), stopped)
            self.assertEqual(log.report()["acquisition"]["late_rejected_events"], 1)
            self.assertEqual(
                read_journal(path)[-1]["scope"], "explicit-acquisition-cutoff"
            )

    def test_invalid_caps_cannot_disable_limits(self):
        log = GenerationTimelineLog()
        for limits in (
            {"maximum_events": 0},
            {"maximum_bytes": 4095},
            {"maximum_events": float("nan")},
            {"maximum_bytes": True},
            {"maximum_events": 10**400},
            {"maximum_bytes": 10**400},
        ):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                log.start_acquisition("unused.jsonl", **limits)


class TimelineAcquisitionEntrypointTest(unittest.TestCase):
    def setUp(self):
        self.data_directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(isolated_application_error_log())
        self.enterContext(
            patch(
                "vntts.app.get_local_data_directory", return_value=self.data_directory
            )
        )
        self.enterContext(
            patch(
                "vntts.data_folder.data_folder_control_directory",
                return_value=self.data_directory / "storage",
            )
        )

    def run_main(self, arguments, *, fail_start=False):
        from unittest.mock import Mock

        from vntts import app

        application = Mock(spec=app.QApplication)
        # A fresh Qt application returns None for unset dynamic properties.
        application.property.return_value = None
        application.exec.return_value = 17
        tray = Mock()
        if fail_start:
            failure = FileExistsError("existing")
            tray.generation_timelines.start_acquisition.side_effect = failure
        with (
            patch.object(app, "configure_bundled_dependencies"),
            patch.object(app, "configure_fatal_crash_log"),
            patch.object(app, "enable_windows_dpi_awareness"),
            patch.object(app.QApplication, "instance", return_value=application),
            patch("vntts.audio.ui.devices.initialize_audio_device_monitor"),
            patch.object(app, "TrayApplication", return_value=tray),
        ):
            if fail_start:
                with self.assertRaises(FileExistsError) as raised:
                    app.main(arguments)
                self.assertIs(raised.exception, failure)
            else:
                self.assertEqual(app.main(arguments), 17)
        return application, tray

    def test_cli_opt_in_starts_before_gui_and_stops_at_explicit_cutoff(self):
        application, tray = self.run_main(["--timeline-journal", "new.jsonl"])
        tray.generation_timelines.start_acquisition.assert_called_once_with("new.jsonl")
        tray.start.assert_called_once_with()
        application.exec.assert_called_once_with()
        tray.shutdown.assert_called_once_with()
        tray.generation_timelines.stop_acquisition.assert_called_once_with(timeout=0.25)

    def test_cli_defaults_to_no_acquisition(self):
        _, tray = self.run_main([])
        tray.generation_timelines.start_acquisition.assert_not_called()

    def test_acquisition_start_failure_cleans_constructed_application(self):
        application, tray = self.run_main(
            ["--timeline-journal", "existing.jsonl"], fail_start=True
        )
        tray.start.assert_not_called()
        application.exec.assert_not_called()
        tray.shutdown.assert_called_once_with()
        tray.generation_timelines.stop_acquisition.assert_called_once_with(timeout=0.25)
        text = (self.data_directory / "errors.log").read_text(encoding="utf-8")
        self.assertIn("FileExistsError", text)
        self.assertIn("existing", text)

    def test_package_mode_never_starts_journal_or_desktop(self):
        from types import SimpleNamespace

        from vntts import app

        with (
            patch.object(app, "configure_bundled_dependencies"),
            patch.object(
                app, "run_package_self_test", return_value=SimpleNamespace(exit_code=0)
            ),
            patch.object(app, "TrayApplication") as tray,
        ):
            self.assertEqual(
                app.main(["--package-self-test", "--timeline-journal", "unused.jsonl"]),
                0,
            )
        tray.assert_not_called()

    def test_startup_failure_does_not_capture_later_test_errors(self):
        with isolated_application_error_log():
            self.run_main(["--timeline-journal", "new.jsonl"], fail_start=True)
            path = self.data_directory / "errors.log"
            original = path.read_bytes()
        logging.getLogger(__name__).error("Later test cleanup failure")
        self.assertEqual(path.read_bytes(), original)
