import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from tests.qt_task_fixtures import flush_deferred_deletes  # noqa: E402
from vntts.capture.provenance import CaptureProvenance  # noqa: E402
from vntts.capture.targets import WindowCaptureTarget  # noqa: E402
from vntts.capture.window import WindowGeometry, WindowInfo  # noqa: E402
from vntts.dialog_capture import CapturedDialogFrame  # noqa: E402
from vntts.reading_diagnostics import (  # noqa: E402
    DiagnosticSessionEntry,
    ReadingDiagnosticSession,
    SavedDiagnosticSession,
    _session_report,
    _write_json,
    arm_audio_worker_recording,
    delete_saved_diagnostic_session,
    finish_audio_worker_recording,
    record_diagnostic_event,
    retain_diagnostic_source,
    retain_visual_wait_frames,
    selected_recording_target,
)
from vntts.support import GenerationTimelineLog  # noqa: E402
from vntts.support_timeline_acquisition import TimelineAcquisition  # noqa: E402
from vntts.support_ui import SupportCenterDialog  # noqa: E402


class ReadingDiagnosticSessionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.timelines = GenerationTimelineLog(maximum_entries=2)
        self.settings = SimpleNamespace(generated_audio_manifest=None)

    def session(self, **kwargs):
        session = ReadingDiagnosticSession(self.root, self.timelines, **kwargs)
        self.addCleanup(session.stop, 3)
        return session

    def test_audio_worker_arming_is_disabled_without_explicit_media_recording(self):
        identity = {"worker_pid": 123, "worker_path": "/worker", "worker_id": "first"}
        interrupted = Mock(return_value=False)
        arm_audio_worker_recording(identity, interrupted)
        session = self.session()
        arm_audio_worker_recording(identity, interrupted)
        interrupted.assert_not_called()
        session.stop(3)
        self.assertNotIn(
            "rust-recording-arm", (session.directory / "runtime.jsonl").read_text()
        )

    def test_audio_worker_arming_routes_only_to_current_explicit_recorder(self):
        identity = {"worker_pid": 123, "worker_path": "/worker", "worker_id": "first"}
        interrupted = Mock(return_value=False)
        recorder = Mock()
        recorder.wait_for_worker.return_value = False, "capture-failed"
        session = Mock(recording=recorder)
        session._accepting_evidence.return_value = True
        with (
            patch("vntts.reading_diagnostics._active", session),
            patch("vntts.reading_diagnostics.record_diagnostic_event") as record,
        ):
            arm_audio_worker_recording(identity, interrupted)
            recorder.wait_for_worker.assert_called_once_with(identity, interrupted)
            self.assertEqual(record.call_args.kwargs["reason"], "capture-failed")
            self.assertFalse(record.call_args.kwargs["ready"])
            session._accepting_evidence.return_value = False
            arm_audio_worker_recording(identity, interrupted)
            self.assertEqual(recorder.wait_for_worker.call_count, 1)

    def test_unexpected_recorder_error_preserves_playback_and_records_failure(self):
        recorder = Mock()
        recorder.wait_for_worker.side_effect = OSError("metadata unavailable")
        session = Mock(recording=recorder)
        session._accepting_evidence.return_value = True
        with (
            patch("vntts.reading_diagnostics._active", session),
            patch("vntts.reading_diagnostics.record_diagnostic_event") as record,
        ):
            self.assertTrue(
                arm_audio_worker_recording({"worker_id": "first"}, lambda: False)
            )
        recorder._fail_capture.assert_called_once()
        self.assertEqual(record.call_args.kwargs["reason"], "capture-failed")

    def test_worker_retirement_is_disabled_without_media_and_survives_finalizing(self):
        identity = {"worker_pid": 123, "worker_path": "/worker", "worker_id": "first"}
        with patch("vntts.reading_diagnostics._active", None):
            finish_audio_worker_recording(identity)
        recorder = Mock()
        recorder.finish_worker.return_value = True, "finalized"
        session = SimpleNamespace(recording=recorder, phase="finalizing")
        with (
            patch("vntts.reading_diagnostics._active", session),
            patch("vntts.reading_diagnostics.record_diagnostic_event") as record,
        ):
            finish_audio_worker_recording(identity)
        recorder.finish_worker.assert_called_once_with(identity)
        self.assertEqual(record.call_args.kwargs["reason"], "finalized")

    def test_retirement_recorder_error_cannot_prevent_audio_worker_cleanup(self):
        recorder = Mock()
        recorder.finish_worker.side_effect = OSError("finalization unavailable")
        recorder._fail_capture.side_effect = OSError("report unavailable")
        with (
            patch(
                "vntts.reading_diagnostics._active", SimpleNamespace(recording=recorder)
            ),
            patch("vntts.reading_diagnostics.record_diagnostic_event") as record,
        ):
            finish_audio_worker_recording({"worker_id": "first"})
        recorder._fail_capture.assert_called_once()
        self.assertFalse(record.call_args.kwargs["ready"])

    def test_early_evidence_survives_eviction_and_runtime_is_allowlisted(self):
        session = self.session()
        for generation in range(1, 9):
            self.timelines.record(
                "capture", generation=generation, occurred_at=generation + 1
            )
        record_diagnostic_event(
            "generation",
            "generation-render-result",
            line_id="line-1",
            synthesis_ms=34.5,
            text="SECRET DIALOGUE",
            path="/private/SECRET",
            cache_source="generated",
        )
        session.stop(3)
        self.assertTrue(session.finished.is_set())
        events = [
            json.loads(line)
            for line in (session.directory / "timeline.jsonl").read_text().splitlines()
        ]
        self.assertEqual(sum(e.get("stage") == "capture" for e in events), 8)
        runtime = (session.directory / "runtime.jsonl").read_text()
        self.assertIn("34.5", runtime)
        self.assertNotIn("SECRET", runtime)
        self.assertEqual(session.status()["media_status"], "disabled")
        privacy = json.loads((session.directory / "session.json").read_text())[
            "privacy"
        ]
        self.assertIn("Log-only session", privacy)
        self.assertIn("recognized text", privacy)
        self.assertIn("excluded", privacy)
        self.assertTrue(session.export_entries())

    def test_media_failure_keeps_journals_accepting_until_explicit_stop(self):
        failed = threading.Event()
        recorder = Mock(status="failed", error_message="process tap failed")
        recorder.target = {"pid": 50}
        recorder.run.side_effect = failed.set
        recorder.report.return_value = {"status": "failed"}
        with patch(
            "vntts.reading_diagnostics.NativeDiagnosticRecording", return_value=recorder
        ):
            session = self.session(target={"pid": 50})
        self.assertTrue(failed.wait(1))
        self.assertFalse(session.finished.is_set())
        self.assertFalse(session.runtime.stop_requested.is_set())
        self.assertFalse(session.timeline.stop_requested.is_set())
        self.assertEqual(session.status()["media_error"], "process tap failed")
        self.timelines.record("capture", generation=99, occurred_at=100)
        record_diagnostic_event("audio", "after-capture-failure", worker_pid=456)
        with patch("vntts.reading_diagnostics_analysis.analyze_session"):
            session.stop(3)
        self.assertTrue(session.finished.is_set())
        privacy = json.loads((session.directory / "session.json").read_text())[
            "privacy"
        ]
        self.assertIn("Media recording was selected", privacy)
        self.assertIn("recognized text and matched story dialogue", privacy)
        self.assertIn("even if media recording fails", privacy)
        self.assertIn(
            "after-capture-failure", (session.directory / "runtime.jsonl").read_text()
        )
        self.assertIn(
            '"generation":99', (session.directory / "timeline.jsonl").read_text()
        )

    def test_original_deadline_closes_journals_before_slow_media_finalization(self):
        entered, finalizing, release = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        recorder = Mock(status="preparing", error_message=None)
        recorder.target = {"pid": 50}
        recorder.cancelled = threading.Event()
        recorder.report.return_value = {"status": "stopped"}

        def run():
            entered.set()
            recorder.cancelled.wait(3)
            finalizing.set()
            release.wait(3)
            recorder.status = "stopped"

        recorder.run.side_effect = run
        with (
            patch(
                "vntts.reading_diagnostics.NativeDiagnosticRecording",
                return_value=recorder,
            ) as create,
            patch("vntts.reading_diagnostics_analysis.analyze_session"),
        ):
            session = self.session(seconds=1, target={"pid": 50})
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(1))
            self.assertEqual(
                create.call_args.kwargs["deadline"], session.started_monotonic + 1
            )
            self.assertTrue(finalizing.wait(2))
            self.assertEqual(session.phase, "finalizing")
            self.assertTrue(session.timeline.stop_requested.is_set())
            self.assertTrue(session.runtime.stop_requested.is_set())
            self.assertFalse(session.finished.is_set())
            with self.assertRaisesRegex(RuntimeError, "already active"):
                self.session()
            with self.assertRaisesRegex(RuntimeError, "finalization"):
                session.export_entries()
            release.set()
            self.assertTrue(session.finished.wait(2))

    def test_single_owner_and_no_export_while_running(self):
        session = self.session()
        with self.assertRaisesRegex(RuntimeError, "already active"):
            self.session()
        with self.assertRaisesRegex(RuntimeError, "Stop"):
            session.export_entries()
        session.stop(3)
        self.session().stop(3)

    def test_stop_and_deadline_reject_evidence_while_persistence_is_blocked(self):
        target = {"pid": 2, "window_id": 1}
        source = self.root / "source.wav"
        source.write_bytes(b"admitted PCM")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        frame = CapturedDialogFrame(
            Image.new("RGB", (1, 1)),
            1,
            provenance=CaptureProvenance(
                "capture",
                "run",
                100,
                100,
                "Game",
                1,
                "Game",
                2,
                None,
                None,
                (1, 1),
                True,
            ),
        )
        original_persist = ReadingDiagnosticSession._persist
        for cutoff in ("stop", "deadline"):
            with self.subTest(cutoff=cutoff):
                blocked, release = threading.Event(), threading.Event()
                clock = [100.0]
                recorder = Mock(status="stopped", error_message=None, target=target)
                recorder.cancelled = threading.Event()
                recorder.report.return_value = {"status": "stopped"}

                def persist(session, *, finished=False):
                    if (
                        threading.current_thread() is getattr(session, "thread", None)
                        and not finished
                    ):
                        blocked.set()
                        release.wait(5)
                    original_persist(session, finished=finished)

                with (
                    patch(
                        "vntts.reading_diagnostics.monotonic",
                        side_effect=lambda: clock[0],
                    ),
                    patch(
                        "vntts.reading_diagnostics.NativeDiagnosticRecording",
                        return_value=recorder,
                    ),
                    patch.object(ReadingDiagnosticSession, "_persist", persist),
                    patch("vntts.reading_diagnostics_analysis.analyze_session"),
                ):
                    session = self.session(seconds=10, target=target)
                    try:
                        self.assertTrue(blocked.wait(2))
                        self.timelines.record("capture", 1, clock[0])
                        record_diagnostic_event("audio", "before-cutoff")
                        retain_diagnostic_source("before", source, digest)
                        retain_visual_wait_frames(
                            frame, frame, run_id="run", generation=1, frame_version=1
                        )
                        if cutoff == "stop":
                            session.stop()
                        else:
                            clock[0] = 110.0
                        self.assertEqual(session.status()["status"], "stopping")
                        self.assertTrue(arm_audio_worker_recording({}, lambda: False))
                        recorder.wait_for_worker.assert_not_called()
                        self.timelines.record("capture", 2, clock[0])
                        record_diagnostic_event("audio", "after-cutoff")
                        retain_diagnostic_source("after", source, digest)
                        retain_visual_wait_frames(
                            frame, frame, run_id="run", generation=2, frame_version=2
                        )
                        self.assertFalse(session.finished.is_set())
                    finally:
                        release.set()
                    self.assertTrue(session.finished.wait(2))

                timeline = (session.directory / "timeline.jsonl").read_text()
                runtime = (session.directory / "runtime.jsonl").read_text()
                sources = json.loads((session.directory / "sources.json").read_text())
                visual_waits = json.loads(
                    (session.directory / "visual-waits" / "frames.json").read_text()
                )
                self.assertIn('"generation":1', timeline)
                self.assertNotIn('"generation":2', timeline)
                self.assertIn("before-cutoff", runtime)
                self.assertNotIn("after-cutoff", runtime)
                self.assertEqual(
                    [entry["line_id"] for entry in sources["entries"]], ["before"]
                )
                self.assertEqual(
                    [entry["generation"] for entry in visual_waits["entries"]], [1]
                )

    def test_failed_acquisition_does_not_replace_existing_writer(self):
        self.timelines.start_acquisition(self.root / "existing.jsonl")
        self.addCleanup(self.timelines.stop_acquisition)
        with self.assertRaises(RuntimeError):
            self.session()
        self.assertFalse(self.timelines.acquisition.stop_requested.is_set())

    def test_failed_recorder_construction_leaves_no_history_entry_or_writer(self):
        with patch(
            "vntts.reading_diagnostics.NativeDiagnosticRecording",
            side_effect=OSError("recorder unavailable"),
        ):
            with self.assertRaisesRegex(OSError, "recorder unavailable"):
                self.session(target={"pid": 50})
        self.assertIsNone(self.timelines.acquisition)
        self.assertEqual(list(self.root.iterdir()), [])
        self.session().stop(3)

    def test_failed_startup_report_closes_journals_before_retry(self):
        journals = []

        def acquire_runtime(*args, **kwargs):
            journal = TimelineAcquisition(*args, **kwargs)
            journals.append(journal)
            return journal

        with (
            patch(
                "vntts.reading_diagnostics.TimelineAcquisition",
                side_effect=acquire_runtime,
            ),
            patch.object(
                ReadingDiagnosticSession,
                "_persist",
                side_effect=OSError("write failed"),
            ),
        ):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.session()

        for journal in (*journals, self.timelines.acquisition):
            self.addCleanup(journal.stop)
            self.assertTrue(journal.status()["file_closed"])
            self.assertFalse(journal.status()["writer_running"])
        retry = self.session()
        retry.stop(3)
        self.assertTrue(retry.finished.is_set())
        self.assertTrue(retry.export_entries())

    def test_media_worker_start_failure_releases_audio_and_keeps_journals(self):
        def thread(*args, **kwargs):
            if kwargs["name"] == "reading-media":
                raise RuntimeError("media worker unavailable")
            return threading.Thread(*args, **kwargs)

        with (
            patch("vntts.reading_diagnostics.Thread", side_effect=thread),
            patch("vntts.reading_diagnostics_analysis.analyze_session"),
        ):
            session = self.session(target={"pid": 50})
            self.assertTrue(session.recording._finished.wait(2))
            self.assertEqual(session.status()["media_status"], "failed")
            self.assertEqual(
                session.status()["media_error"], "media worker unavailable"
            )
            self.assertEqual(session.status()["status"], "recording")
            record_diagnostic_event("audio", "after-worker-failure")
            session.stop(3)
            self.assertTrue(session.finished.is_set())
            self.assertIn(
                "after-worker-failure",
                (session.directory / "runtime.jsonl").read_text(),
            )

    def test_final_report_is_visible_before_history_observes_completion(self):
        entered, release = threading.Event(), threading.Event()
        original_persist = ReadingDiagnosticSession._persist

        def persist(session, *, finished=False):
            if finished:
                entered.set()
                release.wait(3)
            original_persist(session, finished=finished)

        with patch.object(ReadingDiagnosticSession, "_persist", persist):
            session = self.session()
            session.stop()
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(session.status()["status"], "finalizing")
                self.assertFalse(session.finished.is_set())
            finally:
                release.set()
            self.assertTrue(session.finished.wait(2))
            self.assertEqual(session.status()["status"], "finished")
            self.assertEqual(_session_report(session.directory)["status"], "finished")

    def test_failed_final_report_releases_session_for_retry(self):
        original_persist = ReadingDiagnosticSession._persist

        def persist(session, *, finished=False):
            if finished:
                raise OSError("report unavailable")
            original_persist(session)

        with patch.object(ReadingDiagnosticSession, "_persist", persist):
            session = self.session()
            session.stop(3)
            self.assertTrue(session.finished.is_set())
            self.assertEqual(session.status()["error_type"], "OSError")
        self.session().stop(3)

    def test_export_rejects_symlink_and_new_sessions_never_delete_old_data(self):
        session = self.session()
        session.stop(3)
        (session.directory / "linked").symlink_to(self.root / "external")
        with self.assertRaisesRegex(ValueError, "symlink"):
            session.export_entries()
        for _ in range(11):
            self.session().stop(3)
        self.assertEqual(len(list(self.root.iterdir())), 12)
        self.assertTrue(session.directory.exists())

    def test_history_deletion_refuses_active_and_finalizing_sessions(self):
        session = self.session()
        with self.assertRaisesRegex(ValueError, "active or finalizing"):
            delete_saved_diagnostic_session(self.root, session.session_id)
        session.stop(3)
        session.finished.clear()
        session.phase = "finalizing"
        with patch("vntts.reading_diagnostics._active", session):
            with self.assertRaisesRegex(ValueError, "active or finalizing"):
                delete_saved_diagnostic_session(self.root, session.session_id)
        session.finished.set()
        self.assertTrue(session.directory.exists())

    def test_late_writer_completion_does_not_permanently_block_export(self):
        session = self.session()
        session.stop(3)
        with patch.object(
            session.timeline, "status", return_value={"writer_running": True}
        ):
            self.assertEqual(session.status()["status"], "finalizing")
            with self.assertRaisesRegex(RuntimeError, "finalizing"):
                session.export_entries()
        self.assertTrue(session.export_entries())
        self.assertEqual(session.status()["status"], "finished")
        self.assertFalse(session.status()["timeline"]["writer_running"])

    def test_retained_source_is_exact_admitted_bytes_and_change_fails_closed(self):
        session = self.session()
        session.stop(3)
        source = self.root / "source.wav"
        source.write_bytes(b"admitted source bytes")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        session.sources[("line-54", digest)] = source
        session._retain_sources()
        entries = json.loads((session.directory / "sources.json").read_text())[
            "entries"
        ]
        self.assertEqual(entries[0]["audio_sha256"], digest)
        self.assertEqual(entries[0]["audio"], f"sources/{digest}.wav")
        self.assertEqual(
            (session.directory / entries[0]["audio"]).read_bytes(), source.read_bytes()
        )
        source.write_bytes(b"replacement after publication")
        session._retain_sources()
        self.assertEqual(
            (session.directory / entries[0]["audio"]).read_bytes(),
            b"admitted source bytes",
        )
        session.sources[("another-line", digest)] = source
        with self.assertRaisesRegex(ValueError, "changed since playback"):
            session._retain_sources()

    def test_hour_limit_is_mandatory_and_scales_journal_capacity(self):
        for duration in (0, 3601, None, True, 1.5):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                self.session(seconds=duration)
        session = self.session(seconds=3600)
        self.assertEqual(session.seconds, 3600)
        self.assertEqual(session.timeline.maximum_events, 120000)
        self.assertEqual(session.runtime.maximum_bytes, 48 * 1024**2)
        self.assertLessEqual(session.status()["remaining_seconds"], 3600)
        session.stop(3)
        self.assertEqual(session.status()["remaining_seconds"], 0)

    def test_source_and_native_identity_persist_before_stop(self):
        recorder = Mock(status="recording", error_message=None)
        recorder.cancelled = threading.Event()
        recorder.target = {"pid": 50}
        recorder.run.side_effect = lambda: recorder.cancelled.wait(5)
        recorder.report.return_value = {
            "status": "recording",
            "captures": [{"directory": "game-audio"}],
        }
        source_written = threading.Event()
        error_written = threading.Event()

        def observe_publication(path, document):
            _write_json(path, document)
            if path.name == "sources.json" and document["entries"]:
                source_written.set()
            if path.name == "session.json" and document.get("error_type"):
                error_written.set()

        self.enterContext(patch("vntts.reading_diagnostics_analysis.analyze_session"))
        with (
            patch(
                "vntts.reading_diagnostics.NativeDiagnosticRecording",
                return_value=recorder,
            ),
            patch("vntts.reading_diagnostics._write_json", observe_publication),
        ):
            session = self.session(seconds=3600, target={"pid": 50})
            source = self.root / "source.wav"
            source.write_bytes(b"admitted PCM")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            retain_diagnostic_source("line-one", source, digest)
            self.assertTrue(source_written.wait(3))
            manifest = session.directory / "sources.json"
            self.assertEqual(
                json.loads(manifest.read_text())["entries"][0]["audio_sha256"], digest
            )
            self.assertFalse(session.finished.is_set())
            report = _session_report(session.directory)
            self.assertEqual(
                report["recording"]["captures"][0]["directory"], "game-audio"
            )
            self.assertEqual(report["owner"]["pid"], os.getpid())
            recorder.report.return_value = {
                "status": "recording",
                "captures": [{"directory": "new-worker"}],
            }
            retain_diagnostic_source("missing", self.root / "gone.wav", "f" * 64)
            self.assertTrue(error_written.wait(3))
            self.assertFalse(session.finished.is_set())
            report = _session_report(session.directory)
            self.assertEqual(
                report["recording"]["captures"][0]["directory"], "new-worker"
            )
            self.assertEqual(report["error_type"], "ValueError")
            session.stop(3)
            self.assertEqual(session.analysis_status, "partial")

    def test_hour_deadline_automatically_finishes_with_simulated_time(self):
        clock = [100.0]
        with (
            patch("vntts.reading_diagnostics.monotonic", side_effect=lambda: clock[0]),
            patch("vntts.reading_diagnostics.Thread"),
        ):
            session = self.session(seconds=3600)

            def advance(_timeout):
                clock[0] = 3700.0
                return False

            with patch.object(session.stop_requested, "wait", side_effect=advance):
                session._run()
            self.assertTrue(session.finished.is_set())
            self.assertFalse(session.stop_requested.is_set())
            self.assertEqual(session.phase, "finished")
            self.assertTrue(session.timeline.stop_requested.is_set())
            self.assertTrue(session.runtime.stop_requested.is_set())

    def test_exact_recording_target_never_falls_back_to_first_window(self):
        backend = Mock()
        backend.list_windows.return_value = [
            WindowInfo(1, "Game one", 11),
            WindowInfo(2, "Game two", 12),
        ]
        target = WindowCaptureTarget("Game", backend)
        with self.assertRaisesRegex(RuntimeError, "exact game window"):
            selected_recording_target(target)
        target.window_title = "Game one"
        backend.get_client_geometry.return_value = WindowGeometry(0, 0, 900, 600)
        with patch(
            "vntts.diagnostic_recording.process_executable", return_value="/game"
        ):
            result = selected_recording_target(target)
        self.assertEqual((result["pid"], result["window_id"]), (11, 1))
        target.last_window = WindowInfo(1, "Game one", 11)
        backend.get_window.return_value = WindowInfo(1, "Game one", 999)
        with self.assertRaisesRegex(RuntimeError, "changed"):
            selected_recording_target(target)


class ReadingDiagnosticUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_controls_opt_in_and_status(self):
        dialog = SupportCenterDialog(SimpleNamespace(snapshot=lambda: []))
        self.addCleanup(flush_deferred_deletes)
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        self.assertFalse(dialog.reading_media.isChecked())
        self.assertEqual(dialog.reading_seconds.maximum(), 3600)
        self.assertEqual(dialog.reading_seconds.minimum(), 1)
        calls = []
        dialog.reading_start_requested.connect(lambda *args: calls.append(args))
        dialog.reading_start.click()
        self.assertEqual(calls, [(False, 600)])
        report = {
            "session_id": "a" * 32,
            "status": "recording",
            "media_status": "disabled",
            "analysis_status": "not-requested",
        }
        dialog.reading_status_provider = lambda: report
        dialog.refresh()
        self.assertFalse(dialog.reading_export.isEnabled())
        self.assertFalse(dialog.reading_start.isEnabled())
        self.assertTrue(dialog.reading_stop.isEnabled())
        report["status"] = "finished"
        dialog.refresh()
        self.assertFalse(dialog.reading_export.isEnabled())
        saved = SavedDiagnosticSession(Path("session"), "a" * 32, report)
        dialog.set_diagnostic_sessions(
            [
                DiagnosticSessionEntry(
                    saved.directory, saved.session_id, report, 100, saved
                )
            ]
        )
        self.assertTrue(dialog.reading_export.isEnabled())
        self.assertFalse(dialog.reading_stop.isEnabled())
