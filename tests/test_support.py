import errno
import hashlib
import json
import os
import sys
import unittest
import zipfile
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

import vntts.support as support_module
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.story_fixtures import write_synthetic_game_pack
from tests.symlink_support import symlink_or_skip
from vntts.diagnostics import DiagnosticSnapshot
from vntts.generation_database import write_state as write_generation_database
from vntts.profiles import GameProfileStore
from vntts.settings import AppSettings
from vntts.support import (
    AudioLifecycleLog,
    DesktopSessionTimingLog,
    GameImportLog,
    GenerationStallLog,
    GenerationTimelineLog,
    NativeSpeechLog,
    PerformanceLog,
    PregenerationSupportState,
    RuntimeSupportLog,
    SupportBundleBuilder,
    background_failure_details,
    collect_active_content_identity,
    collect_build_identity,
    collect_ocr_metrics,
    collect_voice_bindings,
    correlate_active_preparation,
    native_speech_context,
    preserve_previous_session,
    record_game_import,
    record_generation_stall,
    record_native_speech,
    redact_text,
    sanitize_diagnostic,
    sanitize_event,
    sanitize_settings,
    sequence_timeline_stages,
)
from vntts.voice_library import VoiceLibrary


class NativeSpeechLogTest(unittest.TestCase):
    def test_request_seconds_preserve_exact_float_range_admission(self):
        log = NativeSpeechLog()
        log.record({"operation": "probe", "request_s": int(sys.float_info.max) + 1})
        log.record({"operation": "probe", "request_s": 0.5})
        report = log.report()
        self.assertEqual(report["request_seconds"], {"probe/unknown": 0.5})
        self.assertEqual(report["total_events"], 2)
        self.assertEqual(len(report["events"]), 2)

    def test_invalid_request_identifiers_do_not_abort_restoration(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "native-speech.log"
            events = [
                {
                    "level": "moss-native",
                    "native": {
                        "operation": "request-start",
                        "attempt_id": value,
                        "request_s": seconds,
                    },
                }
                for value, seconds in (
                    (["bad"], True),
                    ({"bad": "id"}, True),
                    (True, True),
                    (12, 10**400),
                    ("", True),
                )
            ]
            events.extend(
                [
                    {
                        "level": "moss-native",
                        "native": {
                            "operation": "server-start",
                            "native_version": "0.3.0",
                        },
                    },
                    {
                        "level": "moss-native",
                        "native": {
                            "operation": "request-start",
                            "attempt_id": "valid",
                            "request_s": 1.5,
                        },
                    },
                ]
            )
            path.write_text(
                "".join(json.dumps(entry) + "\n" for entry in events), encoding="utf-8"
            )

            log = NativeSpeechLog(path=path)
            report = log.report()

        self.assertEqual(report["total_events"], len(events))
        self.assertEqual(report["latest_runtime"]["native_version"], "0.3.0")
        self.assertEqual(report["request_seconds"], {"request-start/unknown": 1.5})
        self.assertEqual(
            [request["attempt_id"] for request in report["active_requests"]], ["valid"]
        )
        log.record({"operation": "fresh-generation", "attempt_id": "valid"})
        self.assertEqual(log.report()["active_requests"], [])

    def test_bounded_sanitized_log_survives_restart(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "native-speech.log"
            log = NativeSpeechLog(maximum_entries=2, path=path)
            log.record(
                {
                    "operation": "server-start",
                    "outcome": "complete",
                    "native_version": "0.3.0",
                    "text": "PRIVATE",
                }
            )
            log.record(
                {
                    "operation": "request-start",
                    "attempt_id": "attempt-a",
                    "request_key": "request-a",
                    "reason": str(Path.home() / "private" / "server.log"),
                }
            )
            restarted = NativeSpeechLog(maximum_entries=2, path=path)
            persisted = path.read_text(encoding="utf-8")

        report = restarted.report()
        self.assertEqual(report["total_events"], 2)
        self.assertEqual(report["latest_runtime"]["native_version"], "0.3.0")
        self.assertEqual(report["active_requests"][0]["attempt_id"], "attempt-a")
        self.assertNotIn("PRIVATE", json.dumps(report))
        self.assertNotIn(str(Path.home()), persisted)

    def test_native_resource_gpu_boards_survive_persistence(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "native-speech.log"
            log = NativeSpeechLog(path=path)
            log.record(
                {
                    "operation": "fresh-generation",
                    "sampling": {"one": {"two": {"three": {"four": 4}}}},
                    "resources": {
                        "complete": True,
                        "gpu": {
                            "status": "available",
                            "sample_count": 1,
                            "boards": [
                                {
                                    "logical_index": 0,
                                    "driver_version": "555.42",
                                    "utilization_percent_peak": 42.0,
                                    "vram_used_bytes_peak": 1024,
                                    "path": "/private/gpu.log",
                                    "token": "PRIVATE-TOKEN",
                                }
                            ],
                        },
                        "nonfinite": float("nan"),
                        "excess": {"one": {"two": {"three": {"four": 4}}}},
                    },
                }
            )
            restarted = NativeSpeechLog(path=path)
            persisted = path.read_text(encoding="utf-8")

        native = restarted.report()["events"][0]["native"]
        resources = native["resources"]
        self.assertEqual(resources["gpu"]["boards"][0]["path"], "<path>")
        self.assertEqual(resources["gpu"]["boards"][0]["token"], "<redacted>")
        self.assertNotIn("/private/gpu.log", persisted)
        self.assertNotIn("PRIVATE-TOKEN", persisted)
        self.assertEqual(native["sampling"], {"one": {"two": {}}})
        self.assertEqual(resources["gpu"]["boards"][0]["logical_index"], 0)
        self.assertEqual(
            resources["gpu"]["boards"][0]["utilization_percent_peak"], 42.0
        )
        self.assertIsNone(resources["nonfinite"])
        self.assertNotIn("three", resources["excess"]["one"]["two"])
        json.loads(persisted)
        json.dumps(restarted.report(), allow_nan=False)

    def test_rollover_preserves_session_counts_and_runtime(self):
        log = NativeSpeechLog(maximum_entries=2)
        with patch("vntts.support.native_speech_log", log):
            record_native_speech(operation="server-start", native_version="0.3.0")
            with native_speech_context.set({"attempt_id": "a", "logical_key": "key"}):
                record_native_speech(
                    operation="fresh-generation",
                    outcome="complete",
                    request_s=12,
                    text="PRIVATE",
                    reference_path="/secret/location.wav",
                )
                record_native_speech(
                    operation="preview-outcome",
                    outcome="quality_failed",
                    stage="quality",
                    reason="silence",
                )
            record_native_speech(operation="cached-wav", outcome="complete")
        report = log.report()
        self.assertEqual(report["total_events"], 4)
        self.assertEqual(report["dropped_events"], 2)
        self.assertEqual(report["latest_runtime"]["native_version"], "0.3.0")
        self.assertEqual(report["outcomes"]["fresh-generation/complete"], 1)
        self.assertEqual(report["outcomes"]["preview-outcome/quality_failed"], 1)
        self.assertEqual(report["request_seconds"]["fresh-generation/complete"], 12)
        self.assertEqual(report["events"][0]["native"]["attempt_id"], "a")
        self.assertNotIn("attempt_id", report["events"][1]["native"])
        self.assertNotIn("PRIVATE", str(report))
        self.assertNotIn("/secret", str(report))

    def test_missing_git_does_not_prevent_build_report(self):
        with patch("vntts.support.run_process", side_effect=FileNotFoundError):
            report = collect_build_identity()
        self.assertIsNone(report["git_commit"])
        self.assertIn("psutil", report["versions"])


class PregenerationSupportSummaryTest(unittest.TestCase):
    def test_failed_item_summary_is_bounded_and_counts_all_failures(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "generation-state.sqlite3"
            items = {
                f"failed-{index:02d}": {"status": "failed", "line_id": str(index)}
                for index in reversed(range(70))
            }
            items.update(
                {
                    "approved": {"status": "approved", "review_status": "approved"},
                }
            )
            write_generation_database(path, {"queue_sha256": "f" * 64, "items": items})

            with patch(
                "vntts.support._pregeneration_failure_summary",
                wraps=support_module._pregeneration_failure_summary,
            ) as summarize:
                result = support_module._pregeneration_state_summary(path)

        self.assertEqual(result["status_counts"], {"approved": 1, "failed": 70})
        self.assertEqual(result["failed_items_truncated"], 6)
        self.assertEqual(
            [item["queue_id"] for item in result["failed_items"]],
            [f"failed-{index:02d}" for index in range(64)],
        )
        self.assertEqual(summarize.call_count, 64)

    def test_failure_summary_skips_malformed_sanitizer_records(self):
        self.assertEqual(
            support_module._pregeneration_item_summary(
                {
                    "approved": {"status": "approved"},
                    "bad-status": {"status": 1},
                    "not-an-object": ["failed"],
                }
            ),
            {
                "status_counts": {"approved": 1},
                "failed_items": [],
                "failed_items_truncated": 0,
            },
        )

    def test_sqlite_snapshot_preserves_bounded_failure_summary_and_redaction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            private_model = str(Path.home() / "private-model")
            items = {
                f"failed-{index:02d}": {
                    "status": "failed",
                    "line_id": str(index),
                    "attempts": 3,
                    "attempts_by_provider": {"moss-tts": 2, "pocket-tts": 1},
                    "model": private_model,
                    "text": "PRIVATE dialogue text",
                    "prompt": "PRIVATE synthesis prompt",
                    "last_error": "PRIVATE exception details",
                    "failure": {
                        "kind": "speech_silence",
                        "error_type": "SpeechQualityError",
                    },
                }
                for index in reversed(range(70))
            }
            items["approved"] = {"status": "approved", "review_status": "approved"}
            state = {"queue_sha256": "f" * 64, "items": items, "active": None}
            database = root / "generation-state.sqlite3"
            legacy = root / "generation-state.json"
            write_generation_database(database, state)
            legacy.write_text(json.dumps(state))
            original = database.read_bytes()
            result = support_module._pregeneration_state_summary(database)
            json_result = support_module._pregeneration_state_summary(legacy)
            self.assertTrue(result["available"])
            self.assertEqual(
                result["state_sha256"], hashlib.sha256(original).hexdigest()
            )
            self.assertEqual(database.read_bytes(), original)
            self.assertEqual(result["status_counts"], {"approved": 1, "failed": 70})
            self.assertEqual(result["failed_items_truncated"], 6)
            self.assertEqual(len(result["failed_items"]), 64)
            self.assertEqual(
                json_result, {"available": False, "reason": "state could not be read"}
            )
            self.assertEqual(json.loads(legacy.read_text()), state)
            self.assertEqual(
                result["failed_items"][0]["attempts_by_provider"],
                {"moss-tts": 2, "pocket-tts": 1},
            )
            self.assertNotIn("PRIVATE", json.dumps(result))
            self.assertNotIn(str(Path.home()), json.dumps(result))

    def test_sqlite_snapshot_admission_retains_read_limit_and_symlink_protection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "generation-state.sqlite3"
            write_generation_database(database, {"queue_sha256": "f" * 64, "items": {}})
            alias = root / "alias.sqlite3"
            symlink_or_skip(alias, database)
            self.assertEqual(
                support_module._pregeneration_state_summary(alias),
                {"available": False, "reason": "state path is unsafe"},
            )
            with database.open("r+b") as source:
                source.truncate(32 * 1024 * 1024 + 1)
            with patch(
                "vntts.generation_database.read_snapshot",
                side_effect=AssertionError("oversized state was decoded"),
            ):
                self.assertEqual(
                    support_module._pregeneration_state_summary(database),
                    {"available": False, "reason": "state exceeds support read limit"},
                )

    def test_corrupt_and_future_sqlite_snapshots_are_unavailable_without_mutation(self):
        for damage in ("corrupt", "future"):
            with self.subTest(damage=damage), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                write_generation_database(path, {"queue_sha256": "f" * 64, "items": {}})
                payload = bytearray(path.read_bytes())
                if damage == "future":
                    payload[60:64] = (999).to_bytes(4, "big")
                else:
                    payload[100:110] = b"corruption"
                path.write_bytes(payload)
                self.assertEqual(
                    support_module._pregeneration_state_summary(path),
                    {"available": False, "reason": "state could not be read"},
                )
                self.assertEqual(path.read_bytes(), payload)


class GenerationTimelineLogTest(unittest.TestCase):
    def test_input_evidence_survives_repeated_dispatches_and_restart(self):
        details = {
            "dispatch_id": str(uuid4()),
            "input_origin": "automatic",
            "mechanism": "quartz",
            "input_key": "space",
            "key_code": 49,
            "started_monotonic": 1.0,
            "completed_monotonic": 1.2,
            "success": False,
            "error_type": "RuntimeError",
            "press_started_monotonic": 1.01,
            "press_completed_monotonic": 1.02,
            "press_error_type": "RuntimeError",
            "release_started_monotonic": 1.1,
            "release_completed_monotonic": 1.11,
            "release_error_type": "OSError",
            "batch_started_monotonic": 1.03,
            "batch_completed_monotonic": 1.04,
            "batch_error_type": "OSError",
            "input_events_requested": 2,
            "input_events_sent": 1,
            "cleanup_events_sent": 1,
            "native_error_code": 5,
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
            path = Path(directory) / "generation-timelines.json"
            log = GenerationTimelineLog(path=path)
            self.addCleanup(log.close)
            log.record("key-input", 1, 1.2, **details, window_title="PRIVATE title")
            diagnostic_id = str(uuid4())
            log.record(
                "key-input",
                1,
                1.3,
                dispatch_id=diagnostic_id,
                input_origin="user-diagnostic",
            )
            for stage in (
                "key-dispatch",
                "sequence-key-dispatch-authorized",
                "confirmed-next-dialogue",
                "auto-advance-timeout",
            ):
                log.record(stage, 1, 1.4, dispatch_id=details["dispatch_id"])
            events = log.snapshot()[0]["events"]
            for key, value in details.items():
                self.assertEqual(events[0][key], value)
            self.assertEqual(events[1]["dispatch_id"], diagnostic_id)
            self.assertTrue(
                all(
                    event["dispatch_id"] == details["dispatch_id"]
                    for event in events[2:]
                )
            )
            self.assertFalse(log.close()["pending"])
            self.assertNotIn("PRIVATE", path.read_text())
            self.assertEqual(
                json.loads(path.read_text())["timelines"][0]["events"], events
            )
            restored = preserve_previous_session(directory)
            self.assertEqual(restored["generation_timelines"][0]["events"], events)

    def test_input_evidence_rejects_text_and_invalid_scalars(self):
        log = GenerationTimelineLog()
        log.record(
            "key-input",
            1,
            1.0,
            dispatch_id="PRIVATE dispatch",
            input_origin="PRIVATE origin",
            mechanism="PRIVATE mechanism",
            input_key="PRIVATE key",
            press_error_type="PRIVATE exception message",
            before_focus_error_type="PRIVATE title",
            key_code=True,
            input_events_sent="PRIVATE count",
            before_focused=1,
            release_started_monotonic=float("inf"),
            batch_started_monotonic=10**1000,
            after_selected_pid={"PRIVATE": 42},
            window_title="PRIVATE title",
            error=RuntimeError("PRIVATE error"),
            line_id="PRIVATE line",
            playback_id={"PRIVATE": "playback"},
        )
        event = log.snapshot()[0]["events"][0]
        self.assertEqual(
            set(event),
            {
                "stage",
                "monotonic_at",
                "clock_origin",
                "clock_elapsed_ms",
                "event_sequence",
                "elapsed_ms",
            },
        )

    def test_input_evidence_rejects_unbounded_uuid_strings(self):
        log = GenerationTimelineLog()
        for value in ("urn:uuid:" + str(uuid4()), "0" * 1000):
            log.record("key-input", 1, 1.0, dispatch_id=value)
        self.assertTrue(
            all("dispatch_id" not in event for event in log.snapshot()[0]["events"])
        )

    def test_retention_counts_trim_and_whole_timeline_evictions_once(self):
        log = GenerationTimelineLog(maximum_entries=1)
        for sequence in range(1, 515):
            log.record("capture", 1, float(sequence))
        summary = log.retention_summary()
        self.assertEqual(summary["recorded_events"], 514)
        self.assertEqual(summary["retained_events"], 512)
        self.assertEqual(summary["evicted_events"], 2)
        self.assertEqual(summary["first_retained_event_sequence"], 3)
        self.assertEqual(log.snapshot()[0]["dropped_events"], 2)

        log.record("capture", 2, 515.0)
        log.record("capture", 1, 516.0)
        summary = log.retention_summary()

        self.assertEqual(summary["recorded_events"], 516)
        self.assertEqual(summary["retained_events"], 1)
        self.assertEqual(summary["evicted_events"], 515)
        self.assertEqual(summary["created_timeline_instances"], 3)
        self.assertEqual(summary["retained_timelines"], 1)
        self.assertEqual(summary["evicted_timelines"], 2)
        self.assertEqual(summary["first_retained_event_sequence"], 516)
        self.assertEqual(summary["last_retained_event_sequence"], 516)
        self.assertEqual(log.snapshot()[0]["dropped_events"], 0)

    def test_event_budget_eviction_can_leave_gaps_inside_retained_bounds(self):
        log = GenerationTimelineLog()
        for generation in range(1, 6):
            for _ in range(400):
                log.record("capture", generation, 1.0)
        log.record("capture", 1, 2.0)

        summary = log.retention_summary()
        self.assertEqual(summary["recorded_events"], 2001)
        self.assertEqual(summary["retained_events"], 1601)
        self.assertEqual(summary["evicted_events"], 400)
        self.assertEqual(summary["evicted_timelines"], 1)
        self.assertEqual(summary["first_retained_event_sequence"], 1)
        self.assertEqual(summary["last_retained_event_sequence"], 2001)
        self.assertIn("may contain gaps", summary["bounds_note"])
        self.assertEqual({t["generation"] for t in log.snapshot()}, {1, 3, 4, 5})

    def test_retention_and_worker_health_survive_persistence_bundle_and_restart(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            log = GenerationTimelineLog(
                maximum_entries=1, path=directory / "generation-timelines.json"
            )
            self.addCleanup(log.close)
            log.record("capture", 1, 10.0, text="PRIVATE dialogue")
            log.record(
                "capture",
                2,
                11.0,
                worker_state="running",
                worker_stage="reading-purpose",
                worker_frame_version=7,
                latest_frame_version=12,
                worker_progress_age_ms=1000,
            )
            self.assertFalse(log.close()["pending"])
            persisted = json.loads(log.path.read_text(encoding="utf-8"))
            previous = preserve_previous_session(directory)
            output = SupportBundleBuilder(
                AppSettings(ocr_diagnostics_directory=str(directory)),
                RuntimeSupportLog(),
                dependency_probe=lambda: {},
                generation_timelines=log,
                previous_session=previous,
            ).build(directory / "support.zip")
            with zipfile.ZipFile(output) as archive:
                exported = json.loads(archive.read("generation-timelines.json"))
                prior_export = json.loads(archive.read("previous-session.json"))

        self.assertEqual(persisted, log.report())
        self.assertEqual(exported, persisted)
        self.assertEqual(
            previous["generation_timeline_retention"], log.retention_summary()
        )
        self.assertEqual(prior_export, previous)
        event = previous["generation_timelines"][0]["events"][0]
        self.assertEqual(event["worker_stage"], "reading-purpose")
        self.assertEqual(event["worker_frame_version"], 7)
        self.assertEqual(event["latest_frame_version"], 12)
        self.assertNotIn("PRIVATE", repr(exported) + repr(previous))

    def test_unrepresentable_latency_does_not_abort_publication(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "timelines.json"
            timelines = GenerationTimelineLog(path=path)
            self.addCleanup(timelines.close)
            for generation, value in enumerate((10**400, -(10**400), True, 125), 1):
                timelines.record(
                    "first-pcm",
                    generation,
                    float(generation),
                    from_text_visible_ms=value,
                )
            self.assertFalse(timelines.close()["pending"])
            persisted = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            timelines.latency_summary()["visible_to_first_pcm_ms"],
            {"samples": 1, "p50_ms": 125.0, "p95_ms": 125.0},
        )
        self.assertEqual(len(persisted["timelines"]), 4)
        json.dumps(persisted, allow_nan=False)

    def test_unrepresentable_elapsed_time_is_reported_as_unavailable(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "timelines.json"
            timelines = GenerationTimelineLog(path=path)
            self.addCleanup(timelines.close)
            timelines.record("capture", 1, 0.0)
            timelines.record("first-pcm", 1, sys.float_info.max)
            timelines.record("capture", 2, 1.0)
            timelines.record("ocr", 2, 1.25)
            self.assertFalse(timelines.close()["pending"])
            persisted = json.loads(path.read_text(encoding="utf-8"))
        events = timelines.snapshot()
        self.assertIsNone(events[0]["events"][1]["elapsed_ms"])
        self.assertEqual(events[1]["events"][1]["elapsed_ms"], 250.0)
        self.assertEqual(persisted["timelines"], events)
        json.dumps(persisted, allow_nan=False)

    def test_rejects_non_finite_timestamps_and_omits_invalid_metrics(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "timelines.json"
            timelines = GenerationTimelineLog(path=path)
            self.addCleanup(timelines.close)
            with self.assertRaisesRegex(ValueError, "timestamp must be finite"):
                timelines.record("capture", 1, float("nan"))
            with self.assertRaisesRegex(ValueError, "must be numeric"):
                timelines.record("capture", float("inf"), 1.0)
            timelines.record("first-pcm", 1, 1.0, from_text_visible_ms=float("inf"))

            self.assertFalse(timelines.close()["pending"])
            persisted = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(timelines.latency_summary(), {})
        self.assertIsNone(timelines.snapshot()[0]["events"][0]["from_text_visible_ms"])
        json.dumps(persisted, allow_nan=False)

    def test_summarizes_unstable_frame_gate_without_retaining_dialogue(self):
        timelines = GenerationTimelineLog()
        for timestamp, fingerprint, frames, ready in (
            (1.0, "first", 1, False),
            (1.1, "second", 1, False),
            (1.2, "second", 2, True),
        ):
            timelines.record(
                "stable-frame-gate",
                1,
                timestamp,
                fingerprint=fingerprint,
                candidate_frames=frames,
                ready=ready,
                private_text="not retained",
            )

        gate = timelines.snapshot()[0]["events"][-1]
        self.assertEqual(gate["observations"], 3)
        self.assertEqual(gate["candidate_restarts"], 1)
        self.assertEqual(gate["fingerprint_changes"], 1)
        self.assertEqual(gate["ready_observations"], 1)
        self.assertNotIn("private_text", gate)

    def test_latency_summary_separates_route_cache_provenance_and_source_lead(self):
        log = GenerationTimelineLog()
        for index, (source, cache, lead) in enumerate(
            (
                ("generated", "generated-audio", 0),
                ("live:moss", "fresh-generation", 1600),
                ("live:moss", "memory-cache", 0),
            ),
            1,
        ):
            log.record(
                "first-pcm",
                index,
                index,
                playback_id=str(index),
                timing_provenance="measured",
                from_playback_started_ms=20 * index,
            )
            log.record(
                "playback-outcome",
                index,
                index + 1,
                playback_id=str(index),
                effective_source=source,
                cache_source=cache,
                source_audio_lead_ms=lead,
            )
        cohorts = log.latency_summary()["cohorts"]
        self.assertEqual(len(cohorts), 3)
        self.assertEqual(
            {c["cache_source"] for c in cohorts},
            {"generated-audio", "fresh-generation", "memory-cache"},
        )
        self.assertEqual(sum(c["has_source_lead"] for c in cohorts), 1)
        self.assertTrue(all(c["timing_provenance"] == "measured" for c in cohorts))

    def test_runs_and_repeated_attempts_keep_one_clock_without_overwriting(self):
        log = GenerationTimelineLog()
        session, run1, run2 = uuid4().hex, uuid4().hex, uuid4().hex
        for run, timestamp in ((run1, 10.0), (run2, 20.0)):
            log.record(
                "route-decision",
                1,
                timestamp,
                session_id=session,
                run_id=run,
                playback_id="first",
                line_id="same-line",
            )
            log.record(
                "playback-outcome",
                1,
                timestamp + 1,
                session_id=session,
                run_id=run,
                playback_id="first",
                outcome="failed",
                onset_provenance="unobserved",
            )
            log.record(
                "playback-outcome",
                1,
                timestamp + 2,
                session_id=session,
                run_id=run,
                playback_id="second",
                outcome="completed",
                onset_provenance="measured",
            )
        timelines = log.snapshot()
        self.assertEqual(len(timelines), 2)
        self.assertEqual([len(t["events"]) for t in timelines], [3, 3])
        self.assertEqual(timelines[1]["events"][0]["clock_elapsed_ms"], 10000)
        self.assertEqual(timelines[1]["events"][0]["monotonic_at"], 20)
        self.assertEqual(
            [e["outcome"] for e in timelines[0]["events"][1:]], ["failed", "completed"]
        )

    def test_keeps_restarted_reader_generations_in_separate_timelines(self):
        timelines = GenerationTimelineLog()
        first_session, second_session = uuid4().hex, uuid4().hex

        timelines.record("capture", 1, 1.0, session_id=first_session)
        timelines.record("capture", 1, 2.0, session_id=second_session)

        snapshot = timelines.snapshot()
        self.assertEqual(len(snapshot), 2)
        self.assertEqual(
            {timeline["session_id"] for timeline in snapshot},
            {first_session, second_session},
        )
        self.assertEqual([timeline["generation"] for timeline in snapshot], [1, 1])

    def test_keeps_one_ordered_privacy_safe_timeline_per_generation(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "timelines.json"
            timelines = GenerationTimelineLog(path=path)
            self.addCleanup(timelines.close)

            timelines.record("stable-text", 3, 10.2)
            timelines.record("capture", 3, 10.0)
            timelines.record("ocr", 3, 10.1)
            timelines.record(
                "route-decision",
                3,
                10.3,
                effective_source="moss-tts:fresh-generation",
                line_id="reverse1999:3",
                private_text="must not be retained",
            )
            timelines.record("key-dispatch", 3, 11.0, attempt=1)
            timelines.record("auto-advance-timeout", 3, 20.0, attempt=1)

            snapshot = timelines.snapshot()
            self.assertFalse(timelines.close()["pending"])
            persisted = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(len(snapshot), 1)
        self.assertEqual(snapshot[0]["generation"], 3)
        self.assertEqual(
            [event["stage"] for event in snapshot[0]["events"]],
            [
                "capture",
                "ocr",
                "stable-text",
                "route-decision",
                "key-dispatch",
                "auto-advance-timeout",
            ],
        )
        self.assertEqual(snapshot[0]["events"][1]["elapsed_ms"], 100.0)
        self.assertNotIn("private_text", str(snapshot))
        self.assertEqual(persisted["timelines"], snapshot)

    def test_reports_latency_component_percentiles_without_dialogue_text(self):
        timelines = GenerationTimelineLog()
        for generation, value in enumerate((100, 200, 300), 1):
            timelines.record(
                "first-pcm",
                generation,
                float(generation),
                from_text_visible_ms=value,
                from_playback_started_ms=value / 10,
            )
        timelines.record(
            "sequence-successor-prefetch",
            3,
            3.5,
            prefetch_ms=12,
        )
        timelines.record(
            "canonical-full-text",
            3,
            3.25,
            first_pcm_before_canonical_full_ms=40,
        )
        timelines.record(
            "playback-outcome",
            3,
            3.75,
            source_audio_lead_ms=1600,
        )
        timelines.record(
            "speaker-announcement-outcome",
            3,
            3.9,
            playback_ms=425,
        )

        summary = timelines.latency_summary()

        self.assertEqual(
            summary["visible_to_first_pcm_ms"],
            {"samples": 3, "p50_ms": 200.0, "p95_ms": 290.0},
        )
        self.assertEqual(
            summary["playback_to_first_pcm_ms"],
            {"samples": 3, "p50_ms": 20.0, "p95_ms": 29.0},
        )
        self.assertEqual(
            summary["successor_preflight_ms"],
            {"samples": 1, "p50_ms": 12.0, "p95_ms": 12.0},
        )
        self.assertEqual(
            summary["first_pcm_before_canonical_full_ms"],
            {"samples": 1, "p50_ms": 40.0, "p95_ms": 40.0},
        )
        self.assertEqual(
            summary["source_audio_lead_ms"],
            {"samples": 1, "p50_ms": 1600.0, "p95_ms": 1600.0},
        )
        self.assertEqual(
            summary["speaker_announcement_playback_ms"],
            {"samples": 1, "p50_ms": 425.0, "p95_ms": 425.0},
        )

    def test_preserves_playback_completion_audio_metrics(self):
        timelines = GenerationTimelineLog()

        timelines.record(
            "playback-completion",
            1,
            3.0,
            source_sample_rate=24_000,
            playback_sample_rate=48_000,
            sample_count=960_000,
            expected_playback_ms=20_000.0,
            private_text="must not be retained",
        )

        event = timelines.snapshot()[0]["events"][0]
        self.assertEqual(event["source_sample_rate"], 24_000)
        self.assertEqual(event["playback_sample_rate"], 48_000)
        self.assertEqual(event["sample_count"], 960_000)
        self.assertEqual(event["expected_playback_ms"], 20_000.0)
        self.assertNotIn("private_text", event)

    def test_keeps_distinct_privacy_safe_route_events_for_multiple_chunks(self):
        timelines = GenerationTimelineLog()

        timelines.record(
            "route-decision",
            1,
            1.0,
            chunk_id="chunk-a",
            chunk_ordinal=1,
            chunk_characters=12,
        )
        timelines.record(
            "route-decision",
            1,
            2.0,
            chunk_id="chunk-b",
            chunk_ordinal=2,
            chunk_characters=4,
        )

        events = timelines.snapshot()[0]["events"]
        self.assertEqual(
            [event["chunk_id"] for event in events], ["chunk-a", "chunk-b"]
        )
        self.assertNotIn("dialogue", str(events))

    def test_keeps_every_chunk_scoped_stage_and_repeated_reports(self):
        timelines = GenerationTimelineLog()
        stages = (
            "generation-start",
            "route-decision",
            "voice-resolution",
            "first-pcm",
            "playback-completion",
            "playback-outcome",
            "duplicate-chunk-suppressed",
        )
        for ordinal, chunk_id in enumerate(("chunk-a", "chunk-b"), 1):
            for offset, stage in enumerate(stages):
                timelines.record(
                    stage,
                    1,
                    ordinal + offset / 100,
                    chunk_id=chunk_id,
                    chunk_ordinal=ordinal,
                )
        timelines.record(
            "playback-completion",
            1,
            9.0,
            chunk_id="chunk-a",
            underflowed=True,
        )

        events = timelines.snapshot()[0]["events"]

        self.assertEqual(len(events), len(stages) * 2 + 1)
        self.assertEqual(
            sum(event["stage"] == "playback-completion" for event in events), 3
        )
        completion_a = next(
            event
            for event in reversed(events)
            if event["stage"] == "playback-completion"
            and event["chunk_id"] == "chunk-a"
        )
        self.assertTrue(completion_a["underflowed"])

    def test_rejects_unknown_stage_and_ignores_generation_zero(self):
        timelines = GenerationTimelineLog()

        self.assertFalse(timelines.record("capture", 0, 1.0))
        with self.assertRaisesRegex(ValueError, "Unknown generation timeline stage"):
            timelines.record("dialogue-text", 1, 1.0)
        with self.assertRaisesRegex(ValueError, "session ID must be a UUID"):
            timelines.record("capture", 1, 1.0, session_id="not-a-session")

    def test_accepts_privacy_safe_sequence_control_evidence(self):
        timelines = GenerationTimelineLog()

        self.assertFalse(timelines.record("sequence-audio-auto", 0, 0.5))
        timelines.record(
            "canonical-prefix-visual-recheck",
            1,
            0.75,
            fingerprint="same-glyphs",
            visible=True,
            focused=True,
            owner="event-1",
            recheck_interval_ms=600,
            private_text="must not be retained",
        )
        timelines.record(
            "sequence-audio-auto",
            1,
            1.0,
            state="locked",
            event_id="event-1",
            line_id="reverse1999:1:1",
            private_text="must not be retained",
        )
        timelines.record(
            "sequence-key-dispatch-authorized",
            1,
            2.0,
            event_id="event-1",
            next_event_count=1,
        )
        timelines.record(
            "sequence-successor-prefetch",
            1,
            1.25,
            event_id="event-1",
            target_event_id="event-2",
            line_id="reverse1999:1:2",
            outcome="reserved",
            prefetch_ms=12,
        )

        events = timelines.snapshot()[0]["events"]
        recheck = next(
            event
            for event in events
            if event["stage"] == "canonical-prefix-visual-recheck"
        )
        self.assertEqual(recheck["owner"], "event-1")
        self.assertEqual(recheck["recheck_interval_ms"], 600)
        self.assertNotIn("private_text", str(recheck))

        self.assertEqual(
            [event["stage"] for event in events],
            [
                "canonical-prefix-visual-recheck",
                "sequence-audio-auto",
                "sequence-successor-prefetch",
                "sequence-key-dispatch-authorized",
            ],
        )
        self.assertEqual(events[1]["event_id"], "event-1")
        self.assertNotIn("private_text", str(events))

    def test_prefix_gate_preserves_flags_without_retaining_recognized_text(self):
        timelines = GenerationTimelineLog()
        timelines.record(
            "sequence-prefix-gate",
            1,
            1.0,
            reason="prefix-text-mismatch",
            event_id="event-14",
            target_event_id="event-15",
            occurrence_id=2,
            normalized_text_characters=20,
            prefix_matches=False,
            speaker_matches=True,
            reservation_ready=False,
            text="PRIVATE recognized dialogue",
        )
        event = timelines.snapshot()[0]["events"][0]
        self.assertEqual(event["reason"], "prefix-text-mismatch")
        self.assertEqual(event["normalized_text_characters"], 20)
        self.assertIs(event["prefix_matches"], False)
        self.assertIs(event["speaker_matches"], True)
        self.assertIs(event["reservation_ready"], False)
        self.assertNotIn("PRIVATE", str(event))

    def test_accepts_every_declared_sequence_control_stage(self):
        timelines = GenerationTimelineLog()

        for offset, stage in enumerate(sequence_timeline_stages, start=1):
            self.assertTrue(timelines.record(stage, 1, float(offset)))

        self.assertEqual(
            {event["stage"] for event in timelines.snapshot()[0]["events"]},
            set(sequence_timeline_stages),
        )


class AudioWriteSummaryTest(unittest.TestCase):
    def test_system_phase_metrics_survive_sanitization_without_audio_or_text(self):
        log = AudioLifecycleLog()
        log.record(
            "system-write-summary",
            system_write_attempts=2,
            system_write_failures=1,
            device_reopens=0,
            max_output_lock_ms=2.25,
            max_stream_lock_ms=5.5,
            max_refresh_ms=3.125,
            max_conversion_ms=4.75,
            max_native_write_ms=6.625,
            pcm="PRIVATE",
            text="PRIVATE",
        )
        event = log.report()["events"][0]
        self.assertEqual(event["system_write_attempts"], 2)
        self.assertEqual(event["system_write_failures"], 1)
        self.assertEqual(event["max_output_lock_ms"], 2.25)
        self.assertEqual(event["max_native_write_ms"], 6.625)
        self.assertNotIn("PRIVATE", str(event))

    def test_block_association_scalars_survive_without_private_payload(self):
        fields = {
            "first_underflow_write_index": 2,
            "first_underflow_input_frame_offset": 2400,
            "first_underflow_started_monotonic": 18.25,
            "first_underflow_guard_ms": 2.0,
            "first_underflow_write_gap_ms": 3.0,
            "max_native_write_write_index": 3,
            "max_native_write_input_frames": 1200,
            "max_native_write_native_frames": 1103,
            "max_native_write_native_sample_rate": 44_100,
            "max_native_write_ended_monotonic": 19.5,
            "max_native_write_refresh_ms": 4.0,
            "max_native_write_conversion_ms": 5.0,
        }
        log = AudioLifecycleLog()
        log.record(
            "system-write-summary", **fields, samples="PRIVATE", transcript="PRIVATE"
        )
        event = log.report()["events"][0]
        self.assertEqual({field: event[field] for field in fields}, fields)
        self.assertNotIn("PRIVATE", str(event))


class RuntimeSupportLogTest(unittest.TestCase):
    def test_previous_session_keeps_valid_logs_when_integer_exceeds_parser_limit(self):
        previous_limit = sys.get_int_max_str_digits()
        try:
            sys.set_int_max_str_digits(640)
            with TemporaryDirectory() as temporary_directory:
                directory = Path(temporary_directory)
                corrupt = '{"timelines":[{"generation":' + "1" * 641 + ',"events":[]}]}'
                timelines = directory / "generation-timelines.json"
                timelines.write_text(corrupt, encoding="utf-8")
                (directory / "runtime.log").write_text(
                    json.dumps({"level": "info", "message": "valid evidence"}) + "\n",
                    encoding="utf-8",
                )
                restored = preserve_previous_session(directory)
                persisted = json.loads(
                    (directory / "previous-session.json").read_text(encoding="utf-8")
                )
                self.assertEqual(timelines.read_text(encoding="utf-8"), corrupt)
        finally:
            sys.set_int_max_str_digits(previous_limit)
        self.assertTrue(restored["available"])
        self.assertEqual(restored["generation_timelines"], [])
        self.assertEqual(restored["runtime_events"][0]["message"], "valid evidence")
        self.assertEqual(persisted, restored)
        self.assertEqual(sys.get_int_max_str_digits(), previous_limit)

    def test_performance_evidence_preserves_exact_valid_integer(self):
        log = PerformanceLog()
        elapsed_ms = 2**53 + 1
        log.record("probe", elapsed_ms, "failed")
        report = log.report()
        self.assertEqual(report["events"][0]["elapsed_ms"], elapsed_ms)
        self.assertIsInstance(report["events"][0]["elapsed_ms"], int)
        self.assertEqual(report["summary"]["probe"]["max_ms"], elapsed_ms)
        self.assertIsInstance(report["summary"]["probe"]["max_ms"], int)

    def test_inherited_add_cannot_abort_performance_report(self):
        log = PerformanceLog()
        log.add("performance", "unrepresentable", operation="probe", elapsed_ms=10**400)
        log.add("performance", "complete", operation="probe", elapsed_ms=125)
        report = log.report()
        self.assertEqual(
            report["summary"]["probe"],
            {"count": 1, "total_ms": 125.0, "max_ms": 125.0},
        )
        self.assertEqual(len(report["events"]), 2)
        json.dumps(report, allow_nan=False)

    def test_unrepresentable_performance_samples_do_not_abort_recording(self):
        log = PerformanceLog()
        for value in (10**400, -(10**400), True, float("nan"), float("inf")):
            log.record("scan", value, "failed")
        log.record("scan", 125, "complete")
        log.record("scan", -5, "failed")
        self.assertEqual(
            log.report()["summary"]["scan"],
            {"count": 2, "total_ms": 120.0, "max_ms": 125.0},
        )

    def test_overflowing_totals_preserve_events_and_report_unavailable(self):
        performance = PerformanceLog()
        native = NativeSpeechLog()
        for value in (sys.float_info.max, sys.float_info.max, 5.0):
            performance.record("probe", value, "failed")
            native.record({"operation": "probe", "request_s": value})
        performance_report = performance.report()
        native_report = native.report()
        self.assertEqual(performance_report["summary"]["probe"]["count"], 3)
        self.assertEqual(
            performance_report["summary"]["probe"]["max_ms"], sys.float_info.max
        )
        self.assertIsNone(performance_report["summary"]["probe"]["total_ms"])
        self.assertIsNone(native_report["request_seconds"]["probe/unknown"])
        self.assertEqual(native_report["total_events"], 3)
        self.assertEqual(len(performance_report["events"]), 3)
        self.assertEqual(len(native_report["events"]), 3)
        json.dumps(performance_report, allow_nan=False)
        json.dumps(native_report, allow_nan=False)

    def test_non_finite_metrics_do_not_pollute_persisted_events_or_summary(self):
        with TemporaryDirectory() as temporary_directory:
            runtime_path = Path(temporary_directory) / "runtime.log"
            performance_path = Path(temporary_directory) / "performance.log"
            runtime = RuntimeSupportLog(path=runtime_path)
            performance = PerformanceLog(path=performance_path)

            runtime.add(
                "live-scope", "match", best_candidate_edit_distance=float("nan")
            )
            performance.record("scan", float("inf"), "complete")
            performance.record("scan", 125.0, "complete", bytes_examined=float("nan"))

            persisted = runtime_path.read_text(encoding="utf-8")
            report = performance.report()

        self.assertIsNone(json.loads(persisted)["best_candidate_edit_distance"])
        self.assertEqual(report["summary"]["scan"]["count"], 1)
        self.assertNotIn("max_bytes_examined", report["summary"]["scan"])
        json.dumps(report, allow_nan=False)

    def test_audio_lifecycle_log_replaces_previous_session_then_appends(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "audio-lifecycle.log"
            previous = AudioLifecycleLog(path=path)
            previous.record("open", stream_id="old")

            current = AudioLifecycleLog(path=path)
            current.record("open", stream_id="new")
            current.record("close", stream_id="new")
            restored = AudioLifecycleLog(path=path, load_existing=True)

        self.assertEqual(
            [(event["operation"], event["stream_id"]) for event in restored.snapshot()],
            [("open", "new"), ("close", "new")],
        )

    def test_preserves_sanitized_previous_session_before_logs_are_replaced(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            runtime = RuntimeSupportLog(path=directory / "runtime.log")
            runtime.add("status", f"Live reading at {Path.home() / 'private'}")
            performance = PerformanceLog(path=directory / "performance.log")
            performance.record("live-start", 120, "complete")
            timelines = GenerationTimelineLog(
                path=directory / "generation-timelines.json"
            )
            self.addCleanup(timelines.close)
            timelines.record("capture", 1, 1.0, session_id=uuid4().hex)
            native = NativeSpeechLog(path=directory / "native-speech.log")
            native.record(
                {
                    "operation": "server-start",
                    "outcome": "complete",
                    "stage": "ready",
                    "reference": str(Path.home() / "private.wav"),
                }
            )
            audio = AudioLifecycleLog(path=directory / "audio-lifecycle.log")
            audio.record(
                "abort",
                stream_id="stream-1",
                outcome="complete",
                owner="dialog-playback_0",
                reason="shutdown",
            )
            (directory / "server.log").write_text("PRIVATE DIALOGUE", encoding="utf-8")

            self.assertFalse(timelines.close()["pending"])
            snapshot = preserve_previous_session(directory)
            persisted = json.loads(
                (directory / "previous-session.json").read_text(encoding="utf-8")
            )

        self.assertEqual(snapshot, persisted)
        self.assertTrue(snapshot["available"])
        self.assertEqual(
            snapshot["generation_timelines"][0]["events"][0]["stage"],
            "capture",
        )
        self.assertEqual(snapshot["native_speech"]["latest_runtime"]["stage"], "ready")
        self.assertEqual(snapshot["audio_lifecycle"]["events"][0]["operation"], "abort")
        self.assertNotIn(str(Path.home()), repr(snapshot))
        self.assertNotIn("PRIVATE DIALOGUE", repr(snapshot))

    def test_previous_session_ignores_aliased_generation_timelines(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            directory = root / "diagnostics"
            directory.mkdir()
            outside = root / "outside.json"
            outside.write_text(
                json.dumps(
                    {"timelines": [{"generation": 1, "events": [{"stage": "capture"}]}]}
                ),
                encoding="utf-8",
            )
            symlink_or_skip(directory / "generation-timelines.json", outside)

            snapshot = preserve_previous_session(directory)

        self.assertEqual(snapshot, {"available": False})

    def test_previous_session_omits_non_finite_timeline_details(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "generation-timelines.json").write_text(
                '{"timelines":[{"generation":1,"events":['
                '{"stage":"first-pcm","elapsed_ms":NaN}]}]}',
                encoding="utf-8",
            )

            snapshot = preserve_previous_session(directory)

        self.assertIsNone(
            snapshot["generation_timelines"][0]["events"][0]["elapsed_ms"]
        )
        self.assertEqual(snapshot["generation_timeline_retention"], {})
        json.dumps(snapshot, allow_nan=False)

    def test_previous_timeline_retention_accepts_only_safe_numeric_fields(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "generation-timelines.json").write_text(
                json.dumps(
                    {
                        "timelines": [{"generation": 1, "events": []}],
                        "retention": {
                            "recorded_events": 100,
                            "evicted_events": -1,
                            "retained_events": True,
                            "clock_origin": float("nan"),
                            "bounds_note": "PRIVATE dialogue",
                            "path": "/PRIVATE/file",
                        },
                    }
                ),
                encoding="utf-8",
            )
            summary = preserve_previous_session(directory)[
                "generation_timeline_retention"
            ]

        self.assertEqual(summary["recorded_events"], 100)
        self.assertNotIn("evicted_events", summary)
        self.assertNotIn("retained_events", summary)
        self.assertIsNone(summary["clock_origin"])
        self.assertIn("may contain gaps", summary["bounds_note"])
        self.assertNotIn("PRIVATE", repr(summary))
        json.dumps(summary, allow_nan=False)

    def test_log_is_bounded_and_returns_a_copy(self):
        log = RuntimeSupportLog(
            maximum_entries=2,
            clock=lambda: datetime(2026, 8, 10, tzinfo=timezone.utc),
        )
        log.add("status", "one")
        log.add("status", "two")
        log.add("error", "three")

        entries = log.snapshot()
        entries.clear()

        self.assertEqual(
            [entry["message"] for entry in log.snapshot()], ["two", "three"]
        )

    def test_user_home_is_redacted_from_unix_and_windows_paths(self):
        self.assertNotIn(str(Path.home()), redact_text(Path.home() / "secret"))
        self.assertEqual(
            redact_text(r"C:\Users\Ada\private\settings.json"),
            r"<home>\private\settings.json",
        )
        missing = FileNotFoundError(2, "No such file", r"C:\Users\Ada\game\index.json")
        redacted = redact_text(str(missing))
        self.assertNotIn("Ada", redacted)
        self.assertIn(r"<home>\\game\\index.json", redacted)

    def test_log_can_persist_redacted_json_lines(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runtime.log"
            log = RuntimeSupportLog(
                clock=lambda: datetime(2026, 8, 10, tzinfo=timezone.utc),
                path=path,
            )

            log.add("error", f"Failed under {Path.home() / 'private'}")

            entry = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(entry["level"], "error")
        self.assertIn("<home>", entry["message"])
        self.assertNotIn(str(Path.home()), entry["message"])

    def test_persistent_log_remains_valid_jsonl_and_bounded_in_long_session(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runtime.log"
            log = RuntimeSupportLog(
                maximum_entries=100,
                maximum_bytes=700,
                clock=lambda: datetime(2026, 8, 10, tzinfo=timezone.utc),
                path=path,
            )

            for index in range(100):
                log.add("status", f"event-{index}-" + "x" * 80)

            payload = path.read_bytes()
            persisted = [json.loads(line) for line in payload.splitlines()]

        self.assertLessEqual(len(payload), 700)
        self.assertEqual(persisted, log.snapshot())
        self.assertGreater(len(persisted), 1)
        self.assertTrue(persisted[-1]["message"].startswith("event-99-"))

    def test_single_oversized_runtime_event_is_replaced_by_bounded_marker(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runtime.log"
            log = RuntimeSupportLog(maximum_bytes=256, path=path)

            log.add("error", "x" * 10_000, fallback_reason="y" * 10_000)

            payload = path.read_bytes()
            persisted = json.loads(payload)

        self.assertLessEqual(len(payload), 256)
        self.assertEqual(
            persisted["message"],
            "<runtime event exceeded persistent log limit>",
        )
        self.assertEqual(log.snapshot(), [persisted])

    def test_byte_limit_trimming_serializes_each_event_once(self):
        from vntts import support

        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runtime.log"
            log = RuntimeSupportLog(
                maximum_bytes=700,
                clock=lambda: datetime(2026, 8, 10, tzinfo=timezone.utc),
            )
            for index in range(100):
                log.add("status", f"event-{index}-" + "\u00e9" * 80)
            before = log.snapshot()
            log.path = path
            with patch(
                "vntts.support.sanitize_event", wraps=support.sanitize_event
            ) as sanitize:
                log.add("status", "last")
            payload = path.read_bytes()
            persisted = [json.loads(line) for line in payload.splitlines()]

        self.assertEqual(sanitize.call_count, len(before) + 1)
        self.assertLessEqual(len(payload), 700)
        self.assertEqual(persisted, log.snapshot())
        expected = before + [
            {
                "recorded_at": before[-1]["recorded_at"],
                "level": "status",
                "message": "last",
            }
        ]
        while (
            len(
                "".join(
                    json.dumps(entry, ensure_ascii=False) + "\n" for entry in expected
                ).encode("utf-8")
            )
            > 700
        ):
            expected.pop(0)
        self.assertEqual(persisted, expected)

    def test_audio_route_fields_are_kept_in_one_sanitized_record(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "runtime.log"
            log = RuntimeSupportLog(
                clock=lambda: datetime(2026, 8, 10, tzinfo=timezone.utc),
                path=path,
            )

            log.add(
                "audio-route",
                "Audio route selected",
                generation=7,
                effective_source="moss-tts:fresh-generation",
                match_result="exact",
                fallback_reason="generated-audio-entry-not-found",
                voice_reference_id="voice:rhiannon-v2:reference-1",
                line_id="reverse1999:24006:12",
                audio_line_id="reverse1999:other-chapter:3",
                artifact_preflight_state="generated-audio-entry-not-found",
            )

            entry = log.snapshot()[0]
            persisted = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(entry["generation"], 7)
        self.assertEqual(entry["match_result"], "exact")
        self.assertEqual(
            entry["voice_reference_id"],
            "voice:rhiannon-v2:reference-1",
        )
        self.assertEqual(
            entry["artifact_preflight_state"],
            "generated-audio-entry-not-found",
        )
        self.assertEqual(persisted["line_id"], "reverse1999:24006:12")
        self.assertEqual(persisted["audio_line_id"], "reverse1999:other-chapter:3")
        self.assertEqual(persisted["generation"], 7)

    def test_live_scope_match_diagnostics_keep_metrics_without_dialogue(self):
        log = RuntimeSupportLog()

        log.add(
            "live-scope",
            "Initial story matcher result: expected-no-match",
            match_result="expected-no-match",
            eligible_line_count=42,
            normalized_text_characters=25,
            normalized_text_sha256="a" * 64,
            normalized_speaker_sha256="b" * 64,
            speaker_candidate_count=3,
            candidate_rejection_reason="bounded-threshold-not-met",
            best_candidate_line_id="reverse1999:314605:87",
            best_candidate_edit_distance=2,
            raw_text="private dialogue",
            raw_speaker="private speaker",
        )

        entry = sanitize_event(log.snapshot()[0])

        self.assertEqual(entry["eligible_line_count"], 42)
        self.assertEqual(entry["best_candidate_edit_distance"], 2)
        self.assertEqual(entry["normalized_text_sha256"], "a" * 64)
        self.assertEqual(entry["speaker_candidate_count"], 3)
        self.assertEqual(
            entry["candidate_rejection_reason"],
            "bounded-threshold-not-met",
        )
        self.assertNotIn("raw_text", entry)
        self.assertNotIn("private dialogue", repr(entry))


class DesktopSessionTimingLogTest(unittest.TestCase):
    def test_startup_and_first_pcm_survive_performance_rotation_and_next_launch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "session-timings.log"
            timings = DesktopSessionTimingLog(path, started_at=10.0)
            timings.mark("desktop-window-shown", at=10.25)
            timings.begin_reading(12.0)
            timings.record_reading_onset("audio-onset-estimate", 12.2, {})
            timings.record_reading_onset(
                "first-pcm",
                12.4,
                {"from_ocr_stable_ms": 50, "capture_image": "PRIVATE"},
            )
            timings.record_reading_onset("first-pcm", 13.0, {})

            performance = PerformanceLog(
                maximum_entries=1, path=root / "performance.log"
            )
            performance.record("startup", 250, "complete")
            performance.record("preview", 500, "complete")
            self.assertNotIn("startup", (root / "performance.log").read_text())

            next_launch = DesktopSessionTimingLog(path, started_at=20.0)
            events = [json.loads(row) for row in path.read_text().splitlines()]
            self.assertEqual(next_launch.snapshot(), events)
            self.assertEqual(
                [event["stage"] for event in events],
                [
                    "desktop-start",
                    "desktop-window-shown",
                    "reading-first-onset-estimate",
                    "reading-first-pcm",
                    "desktop-start",
                ],
            )
            startup, shown, estimate, pcm, next_start = events
            self.assertEqual(startup["session_id"], pcm["session_id"])
            self.assertNotEqual(startup["session_id"], next_start["session_id"])
            self.assertEqual(shown["from_desktop_start_ms"], 250)
            self.assertEqual(estimate["timing_provenance"], "estimated")
            self.assertEqual(pcm["timing_provenance"], "measured")
            self.assertEqual(pcm["from_read_request_ms"], 400)
            self.assertEqual(pcm["from_ocr_stable_ms"], 50)
            self.assertNotIn("PRIVATE", path.read_text())
            archive = SupportBundleBuilder(
                AppSettings(ocr_diagnostics_directory=str(root)),
                RuntimeSupportLog(),
                dependency_probe=lambda: {},
                session_timings=next_launch,
            ).build(root / "support.zip")
            with zipfile.ZipFile(archive) as support:
                exported = json.loads(support.read("session-timings.json"))
            self.assertEqual(exported["events"], events)


class PerformanceLogTest(unittest.TestCase):
    def test_gguf_error_details_are_scoped_to_render_or_line_without_dialogue(self):
        log = PerformanceLog()
        details = dict(
            queue_id_sha256="b" * 64,
            http_status=500,
            failure_reason="missing_reference_text",
            reference_transcript_present=False,
            reference_text="private sample",
            input="private dialogue",
            response_body="private error",
            speaker="Ada",
            line_id="chapter:42",
        )
        for operation in ("fish-gguf-offline", "fish-gguf-line-failure", "other"):
            log.record(operation, 0, "failed", **details)
        render, line, other = log.report()["events"]
        self.assertEqual(render["http_status"], 500)
        self.assertEqual(render["failure_reason"], "missing_reference_text")
        self.assertIs(render["reference_transcript_present"], False)
        self.assertEqual(render["queue_id_sha256"], line["queue_id_sha256"])
        self.assertEqual(line["speaker"], "Ada")
        self.assertEqual(line["line_id"], "chapter:42")
        for event in (render, other):
            self.assertNotIn("speaker", event)
            self.assertNotIn("line_id", event)
        for event in (line, other):
            self.assertNotIn("failure_reason", event)
            self.assertNotIn("http_status", event)
        self.assertNotIn("private", repr(log.snapshot()))
        self.assertNotIn("private", repr(log.report()))

    def test_append_and_rotation_keep_cold_start_and_recent_events_in_order(self):
        for limits in ({"maximum_entries": 16}, {"maximum_bytes": 4096}):
            with self.subTest(limits=limits), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "performance.log"
                path.write_bytes(b"old session\n")
                log = PerformanceLog(path=path, **limits)
                with patch(
                    "vntts.support.atomic_output_path",
                    wraps=support_module.atomic_output_path,
                ) as rewrite:
                    log.record("scan", 150, "complete")
                    log.record("fish-gguf-startup", 1, "complete", operation_id="cold")
                    log.record(
                        "fish-first-chunk", 250, "complete", operation_id="first"
                    )
                    self.assertEqual(rewrite.call_count, 1)
                    for index in range(80):
                        log.record(
                            "scan", 150, "complete", count=index, private="Private text"
                        )
                    self.assertLess(rewrite.call_count, 40)
                self.assertLessEqual(path.stat().st_size, log.maximum_bytes)
                self.assertNotIn("Private", path.read_text())
                events = log.report()["events"]
                self.assertEqual(
                    [event.get("operation_id") for event in events[:2]],
                    ["cold", "first"],
                )
                self.assertEqual(events[-1]["count"], 79)
                self.assertEqual(
                    preserve_previous_session(root)["performance_events"], events
                )

    def test_next_launch_reads_performance_history_beyond_the_old_byte_limit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "performance.log"
            log = PerformanceLog(path=path)
            log.record("fish-startup-launch", 200, "complete")
            for index in range(1100):
                log.record("scan", 125, "complete", count=index, cache_state="x" * 400)
            self.assertGreater(path.stat().st_size, 512 * 1024)
            events = preserve_previous_session(root)["performance_events"]
            self.assertEqual(events[0]["operation"], "fish-startup-launch")
            self.assertEqual(events[-1]["count"], 1099)

    def test_failure_reason_uses_safe_metadata_in_persistence_and_export(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "performance.log"
            log = PerformanceLog(path=path)
            cause = OSError(
                errno.ENOSPC,
                f"Missing dependency at {Path.home()}/runtime token=private-token "
                + "x" * 1000,
                "/tmp/private-dialogue.wav",
            )
            failure = RuntimeError("Unable to start the preview model")
            failure.__cause__ = cause
            log.record("startup", 1, **background_failure_details(failure))
            event = log.report()["events"][0]
            self.assertEqual(event["outcome"], "failed")
            self.assertEqual(event["error_type"], "RuntimeError")
            self.assertEqual(event["reason"], f"OSError: {os.strerror(errno.ENOSPC)}")
            self.assertLessEqual(len(event["reason"]), 512)
            for value in (path.read_text(), repr(event)):
                self.assertNotIn("private-token", value)
                self.assertNotIn("Missing dependency", value)
                self.assertNotIn("/tmp/private-dialogue.wav", value)
                self.assertNotIn(str(Path.home()), value)

    def test_unknown_messages_and_invalid_module_names_never_become_performance_data(
        self,
    ):
        for error in (
            RuntimeError("Private dialogue /tmp/private.wav token=credential"),
            ImportError("Private dialogue", name="/tmp/private.module"),
        ):
            with self.subTest(error_type=type(error).__name__):
                details = background_failure_details(error)
                for content in ("Private dialogue", "/tmp/", "credential"):
                    self.assertNotIn(content, repr(details))

    def test_correlated_fast_spans_keep_counters_and_timing_scope(self):
        log = PerformanceLog()
        log.record(
            "routing",
            0.5,
            "complete",
            operation_id="operation-1",
            parent_operation="plan",
            timing_scope="inclusive",
            registry_builds=1,
            reference_preflights=2,
            cache_hits=3,
            cache_misses=4,
            private_text="must not be retained",
        )
        event = log.report()["events"][0]
        self.assertEqual(event["operation_id"], "operation-1")
        self.assertEqual(event["timing_scope"], "inclusive")
        self.assertEqual(event["registry_builds"], 1)
        self.assertEqual(event["reference_preflights"], 2)
        self.assertEqual(event["cache_hits"], 3)
        self.assertEqual(event["cache_misses"], 4)
        self.assertNotIn("private_text", event)

    def test_audio_attempt_correlation_survives_support_export(self):
        log = AudioLifecycleLog()
        log.record("stopped", player_id="player-1", attempt_id="attempt-1")
        event = log.report()["events"][0]
        self.assertEqual(event["player_id"], "player-1")
        self.assertEqual(event["attempt_id"], "attempt-1")

    def test_report_retains_oversized_event_marker_without_aggregating_it(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "performance.log"
            log = PerformanceLog(path=path, maximum_bytes=256)
            log.record("scan", 125.4, "complete", cache_state="x" * 500)

            report = log.report()
            persisted = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual(report["summary"], {})
        self.assertEqual(report["events"], [persisted])
        self.assertEqual(
            persisted["message"],
            "<runtime event exceeded persistent log limit>",
        )

    def test_reports_only_slow_successes_and_all_failures(self):
        log = PerformanceLog()

        log.record("fast", 99.9, "complete")
        log.record(
            "scan",
            125.4,
            "complete",
            files_examined=12,
            bytes_examined=5000,
            cache_state="miss",
        )
        log.record("scan", 25.0, "failed")

        report = log.report()
        self.assertEqual(set(report["summary"]), {"scan"})
        self.assertEqual(report["summary"]["scan"]["count"], 2)
        self.assertEqual(report["summary"]["scan"]["max_ms"], 125.4)
        self.assertEqual(report["summary"]["scan"]["max_files_examined"], 12)
        self.assertEqual(report["events"][0]["cache_state"], "miss")


class GameImportLogTest(unittest.TestCase):
    def test_overflowing_numeric_fields_preserve_events_and_later_records(self):
        for value in (10**400, -(10**400)):
            with self.subTest(value=value), TemporaryDirectory() as directory:
                path = Path(directory) / "game-import.log"
                path.write_text(
                    json.dumps(
                        {
                            "level": "game-import",
                            "stage": "folder-result",
                            "characters": value,
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {"level": "game-import", "stage": "complete", "characters": 12}
                    )
                    + "\n",
                    encoding="utf-8",
                )
                log = GameImportLog(path=path)
                restored = log.snapshot()
                self.assertEqual(
                    [event["stage"] for event in restored],
                    ["folder-result", "complete"],
                )
                self.assertNotIn("characters", restored[0])
                self.assertEqual(restored[1]["characters"], 12)

                log.record("folder-result", characters=value)
                recorded = log.snapshot()[-1]
                self.assertEqual(recorded["stage"], "folder-result")
                self.assertNotIn("characters", recorded)

    def test_bounded_redacted_log_survives_restart(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "game-import.log"
            log = GameImportLog(maximum_entries=2, path=path)
            log.record(
                "folder-result",
                index=Path.home() / "private" / "index.json",
                roots=[Path.home() / "Games", r"D:\\Games\\Reverse1999"],
                missing=["datacfg_1.dat"],
                cache_state={"narrator_index": True, "bank_count": 4},
                reason="token=do-not-export",
            )
            log.record(
                "complete",
                characters=12,
                references=34,
                reference_bytes=606500,
                duration_seconds=12.634,
                reference_sha256="a" * 64,
            )
            log.record("cleanup", cancelled=False)
            restarted = GameImportLog(maximum_entries=2, path=path)
            persisted_size = len(path.read_bytes())

        events = restarted.snapshot()
        self.assertEqual([event["stage"] for event in events], ["complete", "cleanup"])
        self.assertEqual(events[0]["reference_bytes"], 606500)
        self.assertEqual(events[0]["duration_seconds"], 12.634)
        self.assertEqual(events[0]["reference_sha256"], "a" * 64)
        self.assertLessEqual(persisted_size, 512 * 1024)

    def test_fields_keep_diagnostic_structure_but_redact_secrets_and_users(self):
        log = GameImportLog()
        log.record(
            "folder-result",
            index=Path.home() / "private" / "index.json",
            roots=[Path.home() / "Games", r"C:\Users\Ada\Games\Reverse1999"],
            missing=["datacfg_1.dat"],
            cache_state={
                "narrator_index": True,
                "bank_count": 4,
                "invalid_metric": float("inf"),
            },
            stderr_tail=(
                "failed at D:/Games/Reverse1999; token=do-not-export; "
                'Authorization: Bearer no-export; {"token":"no-export"}'
            ),
        )

        event = log.snapshot()[0]
        serialized = json.dumps(event, allow_nan=False)
        self.assertEqual(
            event["cache_state"], {"narrator_index": True, "bank_count": 4}
        )
        self.assertEqual(event["missing"], ["datacfg_1.dat"])
        self.assertIn("<home>", event["index"])
        self.assertIn("D:/Games/Reverse1999", event["stderr_tail"])
        self.assertNotIn("Ada", serialized)
        self.assertNotIn("do-not-export", serialized)
        self.assertNotIn("no-export", serialized)

    def test_logging_is_fail_soft_when_persistence_is_unwritable(self):
        with TemporaryDirectory() as temporary_directory:
            log = GameImportLog(path=Path(temporary_directory) / "game-import.log")
            with patch("vntts.support.atomic_output_path", side_effect=OSError):
                log.record("failed", reason="permission denied")

        self.assertEqual(log.snapshot()[0]["stage"], "failed")

    def test_global_helper_is_fail_soft_and_uses_global_log(self):
        log = GameImportLog()
        with patch("vntts.support.game_import_log", log):
            record_game_import("available", package_version="1.2.3")

        self.assertEqual(log.snapshot()[0]["package_version"], "1.2.3")


class GenerationStallLogTest(unittest.TestCase):
    @staticmethod
    def details():
        return {
            "phase": "generating",
            "attempt": 2,
            "provider_attempt": 1,
            "seed": 314,
            "provider": "moss-tts",
            "queue_id_sha256": "a" * 64,
            "elapsed_seconds": 120.5,
            "capture_index": 1,
            "cancellation_requested": False,
            "worker_thread_id": 123,
            "process_id": 456,
            "threads": [
                {
                    "thread_id": 123,
                    "worker": True,
                    "frames": [
                        {
                            "module": "tests.pregeneration.jobs.test_stall",
                            "file": "tests/pregeneration/jobs/test_stall.py",
                            "function": "blocked_worker",
                            "line": 42,
                        }
                    ],
                    "truncated": False,
                }
            ],
        }

    def test_restart_and_bundle_keep_blocked_worker_locations(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            path = directory / "generation-stalls.log"
            first = GenerationStallLog(path=path)
            first.record(
                **(
                    self.details()
                    | {
                        "provider": "fish-s2-pro",
                        "runtime_worker_pid": 789,
                        "gpu_boards": [
                            {
                                "logical_index": 0,
                                "vram_used_bytes": 7 * 1024**3,
                                "vram_total_bytes": 8 * 1024**3,
                                "utilization_percent": 99.5,
                                "uuid": "private",
                            }
                        ],
                    }
                )
            )
            restored = GenerationStallLog(path=path)
            self.assertEqual(restored.report(), first.report())
            with patch.object(support_module, "generation_stall_log", restored):
                output = SupportBundleBuilder(
                    AppSettings(), RuntimeSupportLog(), dependency_probe=lambda: {}
                ).build(directory / "support.zip")
            with zipfile.ZipFile(output) as archive:
                report = json.loads(archive.read("generation-stalls.json"))

        event = report["events"][0]
        self.assertEqual(event["seed"], 314)
        self.assertEqual(event["provider"], "fish-s2-pro")
        self.assertEqual(event["runtime_worker_pid"], 789)
        (board,) = event["gpu_boards"]
        self.assertEqual(board["utilization_percent"], 99.5)
        self.assertEqual(board["vram_used_bytes"], 7 * 1024**3)
        self.assertNotIn("uuid", board)
        self.assertEqual(event["queue_id_sha256"], "a" * 64)
        self.assertEqual(event["threads"][0]["frames"][0]["function"], "blocked_worker")
        self.assertEqual(event["threads"][0]["frames"][0]["line"], 42)

    def test_untrusted_persistent_fields_are_whitelisted(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "generation-stalls.log"
            hostile = self.details() | {
                "recorded_at": "2026-10-15T10:00:00+00:00",
                "level": "generation-stall",
                "message": "PRIVATE DIALOGUE /Users/private-user/file",
                "phase": "PRIVATE DIALOGUE",
                "provider": "/Users/private-user/model",
                "queue_id_sha256": "PRIVATE DIALOGUE",
                "attempt": True,
                "seed": "PRIVATE DIALOGUE",
                "elapsed_seconds": float("inf"),
                "capture_index": 4,
                "dialogue": "PRIVATE DIALOGUE",
            }
            hostile["threads"][0].update(
                {
                    "name": "PRIVATE DIALOGUE",
                    "locals": {"text": "PRIVATE DIALOGUE"},
                }
            )
            hostile["threads"][0]["frames"] += [
                {
                    "module": "threading",
                    "file": filename,
                    "function": "wait",
                    "line": 1,
                    "source": "PRIVATE DIALOGUE",
                    "locals": {"text": "PRIVATE DIALOGUE"},
                }
                for filename in (
                    "/Users/private-user/threading.py",
                    r"C:\Users\private-user\threading.py",
                    "../private-user.py",
                    "<frozen threading>",
                )
            ]
            hostile["threads"][0]["frames"] += [
                {
                    "module": "PRIVATE DIALOGUE",
                    "file": "private.py",
                    "function": "PRIVATE DIALOGUE",
                    "line": 1,
                }
            ]
            path.write_text(json.dumps(hostile) + "\n", encoding="utf-8")
            restored = GenerationStallLog(path=path)
            report = restored.report()
            serialized = json.dumps(report, allow_nan=False) + path.read_text()

        self.assertNotIn("PRIVATE DIALOGUE", serialized)
        self.assertNotIn("private-user", serialized)
        event = report["events"][0]
        self.assertEqual(event["phase"], "unknown")
        self.assertEqual(event["provider"], "unknown")
        for field in (
            "queue_id_sha256",
            "attempt",
            "seed",
            "elapsed_seconds",
            "capture_index",
        ):
            self.assertNotIn(field, event)
        self.assertEqual(len(event["threads"][0]["frames"]), 5)
        self.assertTrue(
            all("file" not in frame for frame in event["threads"][0]["frames"][1:])
        )

    def test_entries_and_persistent_size_stay_bounded(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "generation-stalls.log"
            log = GenerationStallLog(maximum_entries=100, path=path)
            for attempt in range(12):
                log.record(**(self.details() | {"attempt": attempt}))
            self.assertEqual(len(log.report()["events"]), 8)
            self.assertEqual(log.report()["events"][0]["attempt"], 4)
            self.assertEqual(len(GenerationStallLog(path=path).report()["events"]), 8)
            bounded = GenerationStallLog(maximum_bytes=1024, path=path)
            for attempt in range(12):
                bounded.record(**(self.details() | {"attempt": attempt}))
            self.assertLessEqual(path.stat().st_size, 1024)
            self.assertEqual(len(bounded.report()["events"]), 1)
            self.assertEqual(bounded.report()["events"][0]["attempt"], 11)
            memory_only = GenerationStallLog(maximum_bytes=1024)
            for _ in range(12):
                memory_only.record(**self.details())
            self.assertEqual(len(memory_only.report()["events"]), 1)

    def test_validation_and_publish_phases_remain_diagnostic(self):
        log = GenerationStallLog()
        for phase in ("validating", "publishing"):
            log.record(**(self.details() | {"phase": phase}))
        self.assertEqual(
            [event["phase"] for event in log.report()["events"]],
            ["validating", "publishing"],
        )

    def test_threads_and_frames_are_bounded_and_special_functions_survive(self):
        details = self.details()
        frame = details["threads"][0]["frames"][0] | {"function": "<lambda>"}
        thread = details["threads"][0] | {"frames": [frame] * 65}
        log = GenerationStallLog()
        log.record(**(details | {"threads": [thread] * 33}))
        threads = log.report()["events"][0]["threads"]
        self.assertEqual(len(threads), 32)
        self.assertEqual(len(threads[0]["frames"]), 64)
        self.assertEqual(threads[0]["frames"][0]["function"], "<lambda>")
        self.assertTrue(threads[0]["truncated"])

    def test_large_capture_keeps_worker_within_default_file_limit(self):
        details = self.details()
        frame = {
            "module": "m" * 160,
            "file": "vntts/" + "a" * 110 + "/" + "b" * 110 + ".py",
            "function": "f" * 160,
            "line": 42,
        }
        thread = details["threads"][0] | {"frames": [frame] * 64, "worker": False}
        details["threads"] = [thread] * 31 + [thread | {"worker": True}]
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "stalls.log"
            log = GenerationStallLog(path=path)
            log.record(**details)
            self.assertLessEqual(path.stat().st_size, 512 * 1024)
            threads = log.report()["events"][0]["threads"]
        self.assertLess(len(threads), 32)
        self.assertTrue(threads[0]["worker"])
        self.assertEqual(len(threads[0]["frames"]), 64)

    def test_global_helper_and_persistence_are_fail_soft(self):
        log = GenerationStallLog()
        with patch.object(support_module, "generation_stall_log", log):
            record_generation_stall(**self.details())
            with patch.object(log, "record", side_effect=RuntimeError):
                record_generation_stall(**self.details())
        self.assertEqual(len(log.report()["events"]), 1)
        with TemporaryDirectory() as temporary_directory:
            log = GenerationStallLog(path=Path(temporary_directory) / "stalls.log")
            with patch("vntts.support.atomic_output_path", side_effect=OSError):
                log.record(**self.details())
        self.assertEqual(len(log.report()["events"]), 1)


class SupportBundleBuilderTest(unittest.TestCase):
    def test_active_pack_identity_comes_from_the_applied_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack_dir = root / "pack"
            pack_dir.mkdir()
            pack, *_ = write_synthetic_game_pack(pack_dir)
            saved = AppSettings(ocr_diagnostics_directory=str(root / "ocr"))
            active = saved.updated(game_pack=str(pack))
            output = SupportBundleBuilder(
                saved,
                RuntimeSupportLog(),
                active_settings=active,
                dependency_probe=dict,
                profile_store_loader=lambda: GameProfileStore(root / "profiles.json"),
            ).build(root / "support.zip")

            with zipfile.ZipFile(output) as archive:
                actual = json.loads(archive.read("active-content.json"))
                preferences = json.loads(archive.read("sanitized-settings.json"))
            self.assertEqual(actual, collect_active_content_identity(active))
            self.assertTrue(actual["available"])
            self.assertTrue(actual["active_story_index_sha256"])
            self.assertIsNone(preferences["game_pack"])

    def test_diagnostic_snapshot_excludes_non_finite_metrics(self):
        snapshot = sanitize_diagnostic(
            SimpleNamespace(confidence=float("nan"), capture_ms=float("inf"))
        )

        self.assertIsNone(snapshot["confidence"])
        self.assertIsNone(snapshot["capture_ms"])
        json.dumps(snapshot, allow_nan=False)

    def test_voice_bindings_report_one_effective_source_and_provenance(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "voices")
            library.select(
                "Narrator",
                route="voice",
                source_id="preset:alba",
                method="manual",
                evidence={"selected_in": "voice-picker", "ignored": "/private/path"},
                algorithm="voice-picker-v1",
            )

            report = collect_voice_bindings(library)

        self.assertTrue(report["available"])
        self.assertEqual(len(report["bindings"]), 1)
        binding = report["bindings"][0]
        self.assertEqual(binding["role"], "Narrator")
        self.assertEqual(binding["source_id"], "preset:alba")
        self.assertEqual(binding["provenance"]["method"], "manual")
        self.assertEqual(
            binding["provenance"]["evidence"], {"selected_in": "voice-picker"}
        )

    def test_reference_text_availability_excludes_both_original_and_edited_words(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "voices")
            for role, value in (("Ada", None), ("Ben", ""), ("Cara", "private text")):
                evidence = {"source_excerpts": ["private subtitle"]}
                if value is not None:
                    evidence["reference_transcript"] = value
                library.select(
                    role,
                    route="voice",
                    source_id="preset:alba",
                    method="manual",
                    evidence=evidence,
                    algorithm="voice-picker-v1",
                )
            report = collect_voice_bindings(library)
        self.assertNotIn("private", repr(report))
        flags = {
            entry["role"]: (
                entry["reference_transcript_present"],
                entry["reference_transcript_cleared"],
                entry["source_excerpts_present"],
            )
            for entry in report["bindings"]
        }
        self.assertEqual(
            flags,
            {
                "Ada": (False, False, True),
                "Ben": (False, True, True),
                "Cara": (True, False, True),
            },
        )

    def test_every_sensitive_settings_path_is_redacted_by_metadata(self):
        sensitive = {
            definition.name: definition.metadata["support_sensitivity"]
            for definition in fields(AppSettings)
            if "support_sensitivity" in definition.metadata
        }
        sentinel = "/Volumes/private-user-data/sentinel"
        settings = AppSettings(**{name: f"{sentinel}/{name}" for name in sensitive})

        sanitized = sanitize_settings(settings)

        self.assertEqual(
            set(sensitive),
            {
                "screenshot_directory",
                "ocr_diagnostics_directory",
                "tts_model",
                "offline_tts_model",
                "tts_speaker_wav",
                "game_pack",
                "voice_manifest",
                "story_index",
                "live_sequence_plan",
                "live_speaker_corpus",
                "generated_audio_manifest",
            },
        )
        self.assertNotIn(sentinel, json.dumps(sanitized))
        self.assertTrue(all(sanitized[name] == "<path>" for name in sensitive))

    def test_remote_model_identifier_remains_available_for_diagnostics(self):
        settings = AppSettings(tts_model="OpenMOSS-Team/MOSS-TTS-v1.5")

        self.assertEqual(
            sanitize_settings(settings)["tts_model"],
            "OpenMOSS-Team/MOSS-TTS-v1.5",
        )

    def test_bundle_excludes_dialog_images_text_and_environment_values(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            diagnostics_directory = directory / "ocr"
            diagnostics_directory.mkdir()
            (diagnostics_directory / "uncertain-one.json").write_text(
                json.dumps(
                    {
                        "character": "PRIVATE CHARACTER",
                        "text": "PRIVATE DIALOGUE",
                        "confidence": 42,
                        "attempts": 3,
                        "preprocessing_profile": "balanced",
                    }
                ),
                encoding="utf-8",
            )
            log = RuntimeSupportLog()
            log.add(
                "status",
                f"Settings at {Path.home() / 'private'}; "
                "token=LEAK_ME authorization: Bearer LEAK_BEARER",
            )
            imports = GameImportLog()
            imports.record("failed", missing=["game configuration"])
            settings = AppSettings(
                ocr_diagnostics_directory=str(diagnostics_directory),
                screenshot_directory=str(Path.home() / "screenshots"),
            )
            diagnostic = DiagnosticSnapshot(
                Image.new("RGB", (10, 10), "red"),
                character="PRIVATE CHARACTER",
                text="PRIVATE DIALOGUE",
                confidence=42,
                preprocessing_profile="balanced",
                corrections=("PRIVATE -> SECRET",),
            )

            output = SupportBundleBuilder(
                settings,
                log,
                diagnostic=diagnostic,
                dependency_probe=lambda: {"test": "ok"},
                generation_timelines=GenerationTimelineLog(),
                game_import_log=imports,
                previous_session={
                    "available": True,
                    "runtime_events": [{"message": "prior crash"}],
                },
            ).build(directory / "support.zip")
            with zipfile.ZipFile(output) as archive:
                names = set(archive.namelist())
                combined = b"\n".join(archive.read(name) for name in names).decode()
                metrics = json.loads(archive.read("ocr-metrics.json"))
                imports = json.loads(archive.read("game-import.json"))
                previous = json.loads(archive.read("previous-session.json"))

            self.assertEqual(
                names,
                {
                    "manifest.json",
                    "sanitized-settings.json",
                    "capture-configuration.json",
                    "active-content.json",
                    "pregeneration.json",
                    "runtime-events.json",
                    "application-errors.json",
                    "fatal-crashes.json",
                    "game-import.json",
                    "performance.json",
                    "native-speech.json",
                    "build.json",
                    "generation-timelines.json",
                    "generation-stalls.json",
                    "previous-session.json",
                    "audio-lifecycle.json",
                    "ocr-metrics.json",
                    "diagnostics.json",
                    "voice-bindings.json",
                    "dependencies.json",
                },
            )
        self.assertNotIn("PRIVATE CHARACTER", combined)
        self.assertNotIn("PRIVATE DIALOGUE", combined)
        self.assertNotIn("PRIVATE -> SECRET", combined)
        self.assertTrue(previous["available"])
        self.assertNotIn(str(Path.home()), combined)
        self.assertNotIn("LEAK_ME", combined)
        self.assertNotIn("LEAK_BEARER", combined)
        self.assertEqual(metrics["sample_count"], 1)
        self.assertEqual(metrics["average_confidence"], 42)
        self.assertEqual(imports["events"][0]["missing"], ["game configuration"])

    def test_truncated_story_evidence_does_not_contradict_matching_job(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "story-index.jsonl").write_text(
                "".join(
                    json.dumps({"collection_id": f"story-{index:03}"}) + "\n"
                    for index in range(257)
                ),
                encoding="utf-8",
            )
            pack = root / "game-pack.json"
            pack.write_text(
                json.dumps(
                    {
                        "components": {"story_index": {"path": "story-index.jsonl"}},
                        "vntts.self-service": {"job_id": "same-job"},
                    }
                ),
                encoding="utf-8",
            )
            active = collect_active_content_identity(AppSettings(game_pack=str(pack)))
            for selected, expected in (("story-000", True), ("story-256", None)):
                with self.subTest(selected=selected):
                    preparation = PregenerationSupportState().record(
                        "prepare",
                        "failed",
                        job=SimpleNamespace(
                            job_id="same-job", selected_story_ids=(selected,)
                        ),
                    )
                    correlation = correlate_active_preparation(active, preparation)
                    self.assertIs(correlation["selected_stories_present"], expected)
                    self.assertEqual(correlation["classification"], "same-preparation")

    def test_selected_story_truncation_survives_restart_and_limits_correlation(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "pregeneration.json"
            for count, expected in ((63, True), (64, True), (65, None)):
                with self.subTest(count=count):
                    stories = [f"story-{index:03}" for index in range(count)]
                    support = PregenerationSupportState(path)
                    support.record(
                        "prepare",
                        "failed",
                        job=SimpleNamespace(selected_story_ids=stories),
                    )
                    restored = PregenerationSupportState(path).report()
                    active = {"available": True, "active_story_ids": stories[:64]}

                    correlation = correlate_active_preparation(active, restored)

                    self.assertEqual(
                        restored["job"]["selected_story_ids_truncated"],
                        max(0, count - 64),
                    )
                    self.assertIs(correlation["selected_stories_present"], expected)
                    active["active_story_ids"] = ["unrelated"]
                    self.assertIs(
                        correlate_active_preparation(active, restored)[
                            "selected_stories_present"
                        ],
                        False,
                    )

            legacy = json.loads(path.read_text(encoding="utf-8"))
            del legacy["job"]["selected_story_ids_truncated"]
            path.write_text(json.dumps(legacy), encoding="utf-8")
            restored = PregenerationSupportState(path).report()
            correlation = correlate_active_preparation(
                {"available": True, "active_story_ids": stories}, restored
            )
            self.assertIsNone(correlation["selected_stories_present"])
            self.assertEqual(correlation["classification"], "insufficient-evidence")

    def test_support_correlates_active_pack_with_bounded_preparation_failure(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            pack = directory / "game-pack.json"
            story = directory / "story-index.jsonl"
            story.write_text(
                json.dumps(
                    {
                        "record_type": "story_line",
                        "collection_id": "story-one",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            pack.write_text(
                json.dumps(
                    {
                        "components": {
                            "story_index": {
                                "path": "story-index.jsonl",
                                "sha256": "a" * 64,
                            },
                        },
                        "vntts.self-service": {
                            "identity": "b" * 64,
                            "job_id": "c" * 24,
                            "source_queue_sha256": "d" * 64,
                            "source_state_sha256": "e" * 64,
                            "story_line_count": 493,
                            "approved_count": 489,
                            "live_fallback_count": 0,
                        },
                    }
                ),
                encoding="utf-8",
            )
            state = directory / "generation-state.sqlite3"
            write_generation_database(
                state,
                {
                    "queue_sha256": "f" * 64,
                    "items": {
                        "reverse1999:314605:113:04d5e08b450a8d7a": {
                            "status": "failed",
                            "line_id": "reverse1999:314605:113",
                            "speaker": "Aderyn",
                            "provider": "moss-tts",
                            "model": str(Path.home() / "private-model"),
                            "attempts": 4,
                            "attempts_by_provider": {
                                "moss-tts": 3,
                                "pocket-tts": 1,
                            },
                            "failure": {
                                "kind": "speech_silence",
                                "error_type": "SpeechQualityError",
                            },
                            "failure_repair": {
                                "strategy": "offline_fallback_backend",
                                "source_failure": {
                                    "source_provider": "moss-tts",
                                    "source_failure_kind": "speech_silence",
                                },
                            },
                        }
                    },
                },
            )
            support = PregenerationSupportState(directory / "pregeneration.json")
            support.record(
                "Unable to recover offline audio",
                "Offline fallback attempt is exhausted",
                job=SimpleNamespace(
                    job_id="c" * 24,
                    status="planned",
                    provider_id="reverse1999",
                    story_index_sha256="1" * 64,
                    selected_story_ids=("story-one",),
                    selected_line_ids=tuple(str(value) for value in range(493)),
                ),
                generation_input=SimpleNamespace(
                    identity="2" * 64,
                    queue_sha256="f" * 64,
                    queue_items=490,
                    ready_items=490,
                ),
                voice_plan=SimpleNamespace(
                    synthesis_backend="moss-tts",
                    synthesis_model=str(Path.home() / "private-model"),
                    synthesis_profile="stable",
                    synthesis_controls_sha256="3" * 64,
                ),
                state_path=state,
            )

            active = collect_active_content_identity(AppSettings(game_pack=str(pack)))
            report = support.report()

        self.assertEqual(active["active_pregeneration_job_id"], "c" * 24)
        self.assertEqual(active["active_story_line_count"], 493)
        correlation = correlate_active_preparation(active, report)
        self.assertTrue(correlation["selected_stories_present"])
        self.assertEqual(correlation["classification"], "different-preparation")
        self.assertEqual(report["job"]["selected_story_ids"], ["story-one"])
        failure = report["generation_state"]["failed_items"][0]
        self.assertEqual(
            failure["attempts_by_provider"], {"moss-tts": 3, "pocket-tts": 1}
        )
        self.assertEqual(failure["repair_strategy"], "offline_fallback_backend")
        self.assertNotIn(str(Path.home()), json.dumps(report))

    def test_persisted_pregeneration_support_is_whitelisted_on_reload(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "pregeneration.json"
            path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "operation": "retry generation",
                        "error": str(Path.home() / "private-token"),
                        "job": {
                            "available": True,
                            "job_id": "job-one",
                            "unexpected": "secret",
                        },
                        "unexpected": "secret",
                    }
                ),
                encoding="utf-8",
            )
            report = PregenerationSupportState(path).report()

        self.assertNotIn("unexpected", report)
        self.assertNotIn("unexpected", report["job"])
        self.assertNotIn("secret", json.dumps(report))
        self.assertNotIn(str(Path.home()), json.dumps(report))

    def test_persisted_pregeneration_support_rejects_noninteger_schema_version(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "pregeneration.json"
            for version in (True, 1.0):
                with self.subTest(version=version):
                    path.write_text(
                        json.dumps({"schema_version": version}), encoding="utf-8"
                    )
                    report = PregenerationSupportState(path).report()

                    self.assertEqual(report, {"available": False})

    def test_persisted_pregeneration_support_read_is_bounded(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "pregeneration.json"
            path.write_text(
                json.dumps({"schema_version": 1, "operation": "x" * 256}),
                encoding="utf-8",
            )
            with patch("vntts.support._PERSISTED_SUPPORT_READ_LIMIT", 128, create=True):
                report = PregenerationSupportState(path).report()

        self.assertEqual(report, {"available": False})

    def test_persisted_pregeneration_support_ignores_aliases(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            outside = root / "outside.json"
            outside.write_text('{"schema_version":1}', encoding="utf-8")
            alias = root / "pregeneration.json"
            symlink_or_skip(alias, outside)

            report = PregenerationSupportState(alias).report()

        self.assertEqual(report, {"available": False})

    def test_pregeneration_support_does_not_follow_state_symlinks(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            outside = root / "outside-state.sqlite3"
            write_generation_database(outside, {"queue_sha256": "f" * 64, "items": {}})
            alias = root / "generation-state.sqlite3"
            symlink_or_skip(alias, outside)

            report = PregenerationSupportState().record(
                "prepare",
                "failed",
                state_path=alias,
            )

        self.assertFalse(report["generation_state"]["available"])
        self.assertIn("unsafe", report["generation_state"]["reason"])

    def test_active_story_index_identity_is_fresh_and_handles_unavailable_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "story-index.jsonl"
            settings = AppSettings(story_index=str(path))
            for payload in (b"A" * (1024 * 1024 + 17), b"B" * (1024 * 1024 + 17)):
                path.write_bytes(payload)
                self.assertEqual(
                    collect_active_content_identity(settings),
                    {
                        "available": True,
                        "active_story_index_sha256": hashlib.sha256(
                            payload
                        ).hexdigest(),
                    },
                )
            primary = PermissionError("denied")
            with patch("vntts.path_safety.os.open", side_effect=primary) as acquire:
                self.assertEqual(
                    collect_active_content_identity(settings), {"available": False}
                )
            acquire.assert_called_once()
            self.assertEqual(Path(acquire.call_args.args[0]), path)
            path.unlink()
            self.assertEqual(
                collect_active_content_identity(settings), {"available": False}
            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_active_story_identity_refuses_fifo_falls_back_and_recovers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "story-index.jsonl"
            payload = b"captured story identity"
            path.write_bytes(payload)
            path.chmod(0o444)
            mode = path.stat().st_mode
            settings = AppSettings(story_index=str(path))
            original_hash = support_module.sha256_file
            refused = []

            def checksum(candidate):
                self.assertEqual(Path(candidate), path)
                gate: RegularFileGate = {"path": path, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original_hash(candidate)
                refused.append(caught.exception)
                raise caught.exception

            with patch.object(support_module, "sha256_file", checksum):
                self.assertEqual(
                    collect_active_content_identity(settings), {"available": False}
                )
            self.assertEqual(len(refused), 1)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(path.stat().st_mode, mode)
            self.assertEqual(list(path.parent.iterdir()), [path])
            expected = {
                "available": True,
                "active_story_index_sha256": hashlib.sha256(payload).hexdigest(),
            }
            self.assertEqual(collect_active_content_identity(settings), expected)
            self.assertEqual(collect_active_content_identity(settings), expected)

    def test_active_pack_ignores_non_object_story_index_records(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "story-index.jsonl").write_text(
                '1\n[]\n{"record_type":"story_line","collection_id":"story-one"}\n',
                encoding="utf-8",
            )
            pack = directory / "game-pack.json"
            pack.write_text(
                json.dumps(
                    {"components": {"story_index": {"path": "story-index.jsonl"}}}
                ),
                encoding="utf-8",
            )
            active = collect_active_content_identity(AppSettings(game_pack=str(pack)))

        self.assertEqual(active["active_story_ids"], ["story-one"])

    def test_active_pack_read_is_bounded_after_metadata_snapshot(self):
        with TemporaryDirectory() as temporary_directory:
            pack = Path(temporary_directory) / "game-pack.json"
            pack.write_text(json.dumps({"padding": "x" * 256}), encoding="utf-8")
            real_stat = Path.stat

            def stale_stat(path, *args, **kwargs):
                result = real_stat(path, *args, **kwargs)
                if path == pack:
                    return SimpleNamespace(st_mtime_ns=result.st_mtime_ns, st_size=1)
                return result

            with (
                patch("vntts.support._ACTIVE_CONTENT_READ_LIMIT", 128, create=True),
                patch("vntts.support.Path.stat", autospec=True, side_effect=stale_stat),
            ):
                active = collect_active_content_identity(
                    AppSettings(game_pack=str(pack))
                )

        self.assertFalse(active["available"])
        self.assertIn("exceeds", active["reason"])

    def test_active_story_index_read_is_bounded_after_size_check(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            story_index = directory / "story-index.jsonl"
            story_index.write_text(
                json.dumps(
                    {
                        "record_type": "story_line",
                        "collection_id": "story-one",
                        "padding": "x" * 256,
                    }
                ),
                encoding="utf-8",
            )
            pack = directory / "game-pack.json"
            pack.write_text(
                '{"components":{"story_index":{"path":"story-index.jsonl"}}}',
                encoding="utf-8",
            )
            real_stat = Path.stat

            def stale_stat(path, *args, **kwargs):
                result = real_stat(path, *args, **kwargs)
                if path == story_index:
                    return SimpleNamespace(st_size=1)
                return result

            with (
                patch("vntts.support._ACTIVE_CONTENT_READ_LIMIT", 128, create=True),
                patch("vntts.support.Path.stat", autospec=True, side_effect=stale_stat),
            ):
                active = collect_active_content_identity(
                    AppSettings(game_pack=str(pack))
                )

        self.assertFalse(active["active_story_ids_available"])

    def test_non_object_active_pack_is_reported_as_unavailable(self):
        with TemporaryDirectory() as temporary_directory:
            pack = Path(temporary_directory) / "game-pack.json"
            pack.write_text("[]", encoding="utf-8")

            active = collect_active_content_identity(AppSettings(game_pack=str(pack)))

        self.assertFalse(active["available"])
        self.assertIn("invalid", active["reason"])

    def test_ocr_average_avoids_intermediate_sum_overflow(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for index in range(2):
                (directory / f"uncertain-{index}.json").write_text(
                    json.dumps({"confidence": sys.float_info.max, "attempts": 1}),
                    encoding="utf-8",
                )
            metrics = collect_ocr_metrics(directory)
        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["invalid_metadata_count"], 0)
        self.assertEqual(metrics["average_confidence"], sys.float_info.max)
        self.assertEqual(metrics["average_attempts"], 1)
        json.dumps(metrics, allow_nan=False)

    def test_ocr_average_preserves_counts_with_unrepresentable_mean(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for index, attempts in enumerate((10**400, 1)):
                (directory / f"uncertain-{index}.json").write_text(
                    json.dumps({"confidence": 50, "attempts": attempts}),
                    encoding="utf-8",
                )
            metrics = collect_ocr_metrics(directory)
            self.assertEqual(metrics["sample_count"], 2)
            self.assertEqual(metrics["invalid_metadata_count"], 0)
            self.assertEqual(metrics["average_confidence"], 50)
            self.assertIsNone(metrics["average_attempts"])
            json.dumps(metrics, allow_nan=False)
            (directory / "uncertain-1.json").write_text(
                json.dumps({"confidence": 50, "attempts": 10**400}), encoding="utf-8"
            )
            integral = collect_ocr_metrics(directory)
        self.assertEqual(integral["average_attempts"], 10**400)
        self.assertEqual(integral["sample_count"], 2)
        json.dumps(integral, allow_nan=False)

    def test_ocr_metrics_skip_malformed_fields_and_keep_metadata_only_samples(self):
        cases = (
            ("confidence", True),
            ("confidence", 10**400),
            ("attempts", True),
            ("attempts", 1.5),
            ("attempts", -1),
            ("preprocessing_profile", ["balanced"]),
            ("text", {"bad": "shape"}),
            ("character", 123),
        )
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            for index, (field, value) in enumerate(cases):
                (directory / f"uncertain-invalid-{index}.json").write_text(
                    json.dumps({"confidence": 40, "attempts": 2, field: value}),
                    encoding="utf-8",
                )
            for index, fields in enumerate(
                (
                    {"confidence": "42.5", "attempts": "2"},
                    {"confidence": 57.5, "attempts": 4, "resolved": True},
                )
            ):
                (directory / f"uncertain-valid-{index}.json").write_text(
                    json.dumps(fields), encoding="utf-8"
                )

            metrics = collect_ocr_metrics(directory)

        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["resolved_count"], 1)
        self.assertEqual(metrics["pending_count"], 1)
        self.assertEqual(metrics["invalid_metadata_count"], len(cases))
        self.assertEqual(metrics["average_confidence"], 50)
        self.assertEqual(metrics["average_attempts"], 3)
        self.assertEqual(metrics["preprocessing_profiles"], {"unknown": 2})

    def test_ocr_metrics_report_resolved_pending_and_invalid_counts(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            (directory / "uncertain-pending.json").write_text(
                json.dumps(
                    {
                        "confidence": 40,
                        "attempts": 2,
                        "preprocessing_profile": "balanced",
                    }
                ),
                encoding="utf-8",
            )
            (directory / "uncertain-resolved.json").write_text(
                json.dumps(
                    {
                        "confidence": 60,
                        "attempts": 4,
                        "preprocessing_profile": "balanced",
                        "resolved": True,
                    }
                ),
                encoding="utf-8",
            )
            (directory / "uncertain-invalid.json").write_text(
                "bad json",
                encoding="utf-8",
            )
            (directory / "uncertain-nan.json").write_text(
                '{"confidence":NaN,"attempts":2}',
                encoding="utf-8",
            )
            (directory / "uncertain-infinity.json").write_text(
                '{"confidence":50,"attempts":Infinity}',
                encoding="utf-8",
            )

            metrics = collect_ocr_metrics(directory)

        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["resolved_count"], 1)
        self.assertEqual(metrics["pending_count"], 1)
        self.assertEqual(metrics["invalid_metadata_count"], 3)
        self.assertEqual(metrics["average_confidence"], 50)
        self.assertEqual(metrics["average_attempts"], 3)


if __name__ == "__main__":
    unittest.main()
