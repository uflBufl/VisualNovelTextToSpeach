import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from vntts.audio.output import match_output_sample_rate
from vntts.reading_diagnostics_analysis import (
    RATE,
    _audio,
    _capture_clock,
    analyze_session,
    normalized_match,
)


class ReadingDiagnosticsAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write_json(self, path, value):
        path.write_text(json.dumps(value))

    def journal(self, path, values):
        path.write_text("".join(json.dumps(value) + "\n" for value in values))

    def playback_audio(self, source, source_rate=RATE, capture_rate=48000):
        device = Mock()
        device.query_devices.return_value = {"default_samplerate": capture_rate}
        return match_output_sample_rate(device, source, source_rate)[0]

    def fixture(
        self,
        *,
        gap=0,
        owner=True,
        admission=True,
        source_lead_ms=0,
        admission_at=10.21,
        onset_seconds=0.25,
        capture_start_seconds=0,
        capture_end_seconds=None,
        windows=False,
        source_rate=RATE,
        capture_rate=48000,
    ):
        source = (
            np.random.default_rng(42)
            .normal(0, 0.1, source_rate * 3 // 5)
            .astype(np.float32)
        )
        source_path = self.root / "source.wav"
        sf.write(source_path, source, source_rate, subtype="FLOAT")
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        self.write_json(
            self.root / "sources.json",
            {
                "entries": [
                    dict(line_id="line-54", audio="source.wav", audio_sha256=digest)
                ]
            },
        )
        self.journal(
            self.root / "timeline.jsonl",
            [
                dict(
                    stage="route-decision",
                    effective_source="generated",
                    line_id="line-54",
                    playback_id="play-1",
                    occurred_at=10.1,
                ),
                dict(
                    stage="playback-completion",
                    playback_id="play-1",
                    occurred_at=10 + onset_seconds + source_lead_ms / 1000 + 0.7,
                    outcome="complete",
                ),
                dict(stage="playback-start", playback_id="play-1", occurred_at=10.2),
            ],
        )
        runtime = []
        if owner:
            runtime.append(
                dict(
                    operation="rust-worker-finished",
                    playback_id="play-1",
                    worker_pid=123,
                    occurred_at=10 + onset_seconds + source_lead_ms / 1000 + 0.7,
                    outcome="complete",
                )
            )
        if admission:
            runtime.append(
                dict(
                    operation="prepared-source",
                    playback_id="play-1",
                    source_sha256=digest,
                    source_audio_lead_ms=source_lead_ms,
                    occurred_at=admission_at,
                )
            )
        self.journal(self.root / "runtime.jsonl", runtime)
        output = np.zeros(
            capture_rate * max(2, int(onset_seconds) + 2), dtype=np.float32
        )
        original = self.playback_audio(source, source_rate, capture_rate)
        if gap:
            original = np.r_[
                original[: len(original) // 2],
                np.zeros(gap, dtype=np.float32),
                original[len(original) // 2 :],
            ]
        begin = round(capture_rate * (onset_seconds + source_lead_ms / 1000))
        output[begin : begin + len(original)] = original
        output = output[
            round(capture_start_seconds * capture_rate) : round(
                capture_end_seconds * capture_rate
            )
            if capture_end_seconds is not None
            else None
        ]
        capture = self.root / "rust-123"
        capture.mkdir()
        sf.write(
            capture / "process.caf",
            np.column_stack((output, output)),
            capture_rate,
            subtype="FLOAT",
        )
        metadata = dict(
            status="captured_unqualified",
            mechanism="CoreAudio explicit process tap",
            target={"pid": 123},
            microphone=False,
            global_fallback=False,
            errors=[],
            sample_rate=capture_rate,
            channels=2,
            frames=len(output),
            peak=float(np.max(np.abs(output))),
        )
        if windows:
            metadata.update(
                mechanism="WASAPI ActivateAudioInterfaceAsync process loopback",
                scope="selected_process_tree",
                sample_format="float32_le",
                target={
                    "pid": 123,
                    "executable": r"C:\App\speech.exe",
                    "creation_time": 12345,
                },
            )
        self.write_json(capture / "session.json", metadata)
        self.journal(
            capture / "audio.jsonl",
            [
                dict(
                    kind="audio",
                    file_frame_start=frame,
                    frame_count=capture_rate // 100,
                    sample_time=1000 + frame,
                    monotonic_s=10 + capture_start_seconds + frame / capture_rate,
                    **(
                        dict(
                            flags=0,
                            qpc_100ns=round(
                                (10 + capture_start_seconds + frame / capture_rate)
                                * 10_000_000
                            ),
                        )
                        if windows
                        else {}
                    ),
                )
                for frame in range(0, len(output), capture_rate // 100)
            ],
        )
        return capture, digest

    def declare_capture_gap(self, capture, at_seconds, missing_frames=2132):
        path = capture / "process.caf"
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        cut = round(at_seconds * rate)
        samples = np.concatenate((samples[:cut], samples[cut + missing_frames :]))
        sf.write(path, samples, rate, subtype="FLOAT")
        rows = []
        step = rate // 100
        for frame in range(0, len(samples), step):
            source_frame = frame + (missing_frames if frame >= cut else 0)
            rows.append(
                dict(
                    kind="audio",
                    file_frame_start=frame,
                    frame_count=min(step, len(samples) - frame),
                    sample_time=1000 + source_frame,
                    monotonic_s=10 + source_frame / rate,
                )
            )
        index = next(i for i, row in enumerate(rows) if row["file_frame_start"] == cut)
        gap = dict(
            kind="gap",
            reason="source_sample_gap",
            file_frame_start=cut,
            sample_delta_frames=missing_frames,
            started_monotonic_s=10 + cut / rate,
            ended_monotonic_s=10 + (cut + missing_frames) / rate,
        )
        rows.insert(index, gap)
        self.journal(capture / "audio.jsonl", rows)
        metadata = json.loads((capture / "session.json").read_text())
        metadata.update(frames=len(samples), acquisition_gaps=[gap])
        self.write_json(capture / "session.json", metadata)
        return gap, rows

    def test_declared_gap_preserves_qualified_clips_on_either_side(self):
        root = self.root
        for cut in (0.1, 1.2):
            with self.subTest(cut=cut):
                self.root = root / str(cut)
                self.root.mkdir()
                capture, _ = self.fixture(capture_rate=44100)
                gap, _ = self.declare_capture_gap(capture, cut)
                clock = _capture_clock(capture)
                self.assertEqual(len(clock.spans), 2)
                self.assertAlmostEqual(clock.spans[0].offset, 10)
                self.assertAlmostEqual(clock.spans[1].offset, 10 + 2132 / 44100)
                report = analyze_session(self.root)
                self.assertEqual(report["qualification"], "unqualified")
                self.assertEqual(report["coverage"]["correlated_routes"], 1)
                self.assertAlmostEqual(
                    report["clips"][0]["candidate_onset_monotonic"], 10.25, places=3
                )
                self.assertEqual(
                    report["acquisition_gaps"][0]["file_frame_start"],
                    gap["file_frame_start"],
                )

    def test_clip_crossing_a_declared_gap_cannot_qualify(self):
        capture, _ = self.fixture(capture_rate=44100)
        self.declare_capture_gap(capture, 0.5)
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(report["coverage"]["correlated_routes"], 0)
        self.assertTrue(report["unmatched_routes"])
        self.assertNotEqual(report["captures"][0]["status"], "unavailable")

    def test_gap_requires_matching_metadata_and_adjacent_clocks(self):
        capture, _ = self.fixture(capture_rate=44100)
        gap, rows = self.declare_capture_gap(capture, 0.1)
        metadata = json.loads((capture / "session.json").read_text())
        for change in (
            {"sample_delta_frames": 1},
            {"ended_monotonic_s": 11},
            {"started_monotonic_s": 10},
        ):
            with self.subTest(change=change):
                changed = dict(gap, **change)
                self.write_json(
                    capture / "session.json", dict(metadata, acquisition_gaps=[changed])
                )
                self.journal(
                    capture / "audio.jsonl",
                    [changed if row is gap else row for row in rows],
                )
                with self.assertRaisesRegex(ValueError, "adjacent callback clocks"):
                    _capture_clock(capture)
        self.journal(capture / "audio.jsonl", rows)
        self.write_json(capture / "session.json", dict(metadata, acquisition_gaps=[]))
        with self.assertRaisesRegex(ValueError, "gap declaration"):
            _capture_clock(capture)

    def test_span_resampling_does_not_include_pcm_across_the_gap(self):
        samples = np.zeros(882, dtype=np.float32)
        samples[441] = 1
        path = self.root / "boundary.wav"
        sf.write(path, samples, 44100, subtype="FLOAT")
        isolated = _audio(path, first=0, last=160, frame_bounds=(0, 441))
        np.testing.assert_array_equal(isolated, np.zeros(160))
        self.assertGreater(np.max(np.abs(_audio(path, first=0, last=160))), 0)

    def test_windows_capture_clock_accepts_explicit_process_tree_evidence(self):
        capture, _ = self.fixture(windows=True)
        metadata_path = capture / "session.json"
        metadata = json.loads(metadata_path.read_text())
        journal = capture / "audio.jsonl"
        packets = [json.loads(line) for line in journal.read_text().splitlines()]
        packets[0]["flags"] = 1
        self.journal(journal, packets)
        clock = _capture_clock(capture)
        self.assertEqual(len(clock.spans), 1)
        self.assertAlmostEqual(clock.spans[0].offset, 10)
        self.assertAlmostEqual(clock.spans[0].residual_ms, 0)

        for changes in (
            {"scope": "system_loopback"},
            {"scope": "exclude_selected_process"},
            {"microphone": True},
            {"global_fallback": True},
            {"sample_format": "pcm16"},
            {"channels": 1},
            {"target": {"pid": 123}},
            {"target": {"pid": 123, "executable": "relative", "creation_time": 12345}},
            {"target": None},
        ):
            with self.subTest(changes=changes):
                self.write_json(metadata_path, metadata | changes)
                with self.assertRaises(ValueError):
                    _capture_clock(capture)
        self.write_json(metadata_path, metadata)
        for changes in ({"flags": 1}, {"flags": 4}, {"qpc_100ns": 1}, {"flags": True}):
            with self.subTest(packet_changes=changes):
                damaged = [dict(packet) for packet in packets]
                damaged[1].update(changes)
                self.journal(journal, damaged)
                with self.assertRaisesRegex(ValueError, "WASAPI packet clock"):
                    _capture_clock(capture)

    def test_windows_virtual_positions_preserve_qpc_correlation_and_clock_failures(
        self,
    ):
        capture, digest = self.fixture(windows=True)
        journal = capture / "audio.jsonl"
        packets = [
            dict(json.loads(line), sample_time=0)
            for line in journal.read_text().splitlines()
        ]
        packets[0]["flags"] = 1
        self.journal(journal, packets)
        clock = _capture_clock(capture)
        self.assertAlmostEqual(clock.spans[0].offset, 10)
        self.assertAlmostEqual(clock.spans[0].residual_ms, 0)
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "digital-source-correlated")
        self.assertEqual(report["clips"][0]["source_sha256"], digest)

        for shift, accepted in ((500_000, True), (500_001, False)):
            with self.subTest(boundary_qpc_shift=shift):
                shifted = [dict(packet) for packet in packets]
                for packet in shifted[1:]:
                    packet["qpc_100ns"] += shift
                    packet["monotonic_s"] = packet["qpc_100ns"] / 10_000_000
                self.journal(journal, shifted)
                if accepted:
                    boundary_clock = _capture_clock(capture)
                    self.assertEqual(len(boundary_clock.spans), 2)
                    gap = boundary_clock.gaps[0]
                    self.assertAlmostEqual(
                        gap["ended_monotonic_s"] - gap["started_monotonic_s"], 0.05
                    )
                else:
                    with self.assertRaisesRegex(ValueError, "WASAPI packet clock"):
                        _capture_clock(capture)
        for flags in (1, 4, True):
            with self.subTest(flags=flags):
                damaged = [dict(packet) for packet in packets]
                damaged[1]["flags"] = flags
                self.journal(journal, damaged)
                with self.assertRaisesRegex(ValueError, "WASAPI packet clock"):
                    _capture_clock(capture)
        for delta in (0, -100_000, 1_000_000):
            with self.subTest(qpc_delta=delta):
                damaged = [dict(packet) for packet in packets]
                qpc = packets[0]["qpc_100ns"] + delta
                damaged[1].update(qpc_100ns=qpc, monotonic_s=qpc / 10_000_000)
                self.journal(journal, damaged)
                with self.assertRaisesRegex(ValueError, "WASAPI packet clock"):
                    _capture_clock(capture)
        for position in (-1, True, 2**64, 3):
            with self.subTest(device_position=position):
                damaged = [dict(packet) for packet in packets]
                damaged[1]["sample_time"] = position
                self.journal(journal, damaged)
                with self.assertRaises(ValueError):
                    _capture_clock(capture)

    def test_windows_qpc_step_changes_coverage_without_changing_pcm_frame_phase(self):
        root = self.root
        for cut, qualified in ((0.1, 1), (0.5, 0), (1.2, 1)):
            with self.subTest(cut=cut):
                self.root = root / str(cut)
                self.root.mkdir()
                capture, _ = self.fixture(windows=True)
                journal = capture / "audio.jsonl"
                cut_frame = round(cut * 48000)
                shift = 143_001  # QPC duration does not land on a PCM frame.
                packets = []
                for line in journal.read_text().splitlines():
                    packet = json.loads(line)
                    packet["sample_time"] = 0
                    if packet["file_frame_start"] >= cut_frame:
                        packet["qpc_100ns"] += shift
                        packet["monotonic_s"] = packet["qpc_100ns"] / 10_000_000
                    packets.append(packet)
                self.journal(journal, packets)
                report = analyze_session(self.root)
                self.assertEqual(report["qualification"], "unqualified")
                self.assertEqual(report["coverage"]["correlated_routes"], qualified)
                self.assertEqual(len(report["acquisition_gaps"]), 1)
                gap = report["acquisition_gaps"][0]
                self.assertEqual(gap["reason"], "wasapi_qpc_gap")
                self.assertEqual(gap["file_frame_start"], cut_frame)
                self.assertAlmostEqual(gap["started_monotonic_s"], 10 + cut)
                self.assertAlmostEqual(
                    gap["ended_monotonic_s"], 10 + cut + shift / 10_000_000
                )
                self.assertNotIn("sample_delta_frames", gap)
                if qualified:
                    self.assertAlmostEqual(
                        report["clips"][0]["candidate_onset_monotonic"],
                        10.25 + (shift / 10_000_000 if cut < 0.25 else 0),
                        places=4,
                    )

    def test_windows_qpc_timestamp_rebound_cannot_qualify_disjoint_spans(self):
        capture, _ = self.fixture(windows=True)
        journal = capture / "audio.jsonl"
        packets = [
            dict(json.loads(line), sample_time=0)
            for line in journal.read_text().splitlines()
        ]
        packets[10]["qpc_100ns"] += 50_000
        packets[10]["monotonic_s"] = packets[10]["qpc_100ns"] / 10_000_000
        self.journal(journal, packets)
        report = analyze_session(self.root)
        self.assertEqual(report["coverage"]["correlated_routes"], 0)
        self.assertEqual(report["acquisition_gaps"], [])
        self.assertEqual(report["captures"][0]["status"], "unavailable")

    def test_legacy_windows_source_path_resolves_in_exported_session(self):
        _, digest = self.fixture(windows=True)
        sources = self.root / "sources"
        sources.mkdir()
        (self.root / "source.wav").rename(sources / f"{digest}.wav")
        manifest = self.root / "sources.json"
        data = json.loads(manifest.read_text())
        data["entries"][0]["audio"] = f"sources\\{digest}.wav"
        self.write_json(manifest, data)
        self.assertEqual(analyze_session(self.root)["coverage"]["correlated_routes"], 1)

    def test_generated_source_matches_exact_admitted_digest_and_true_owner(self):
        _capture, digest = self.fixture()
        # A later replacement for the same line must never replace the admitted WAV.
        entries = json.loads((self.root / "sources.json").read_text())["entries"]
        entries.append(
            dict(line_id="line-54", audio="missing-new.wav", audio_sha256="f" * 64)
        )
        self.write_json(self.root / "sources.json", {"entries": entries})
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "digital-source-correlated")
        clip = report["clips"][0]
        self.assertEqual(clip["source_sha256"], digest)
        self.assertEqual(clip["status"], "correlated")
        self.assertEqual(clip["source_audio_lead_ms"], 0)
        self.assertAlmostEqual(clip["candidate_dispatch_to_onset_ms"], 50, places=2)
        self.assertEqual(report["unmatched_routes"], [])
        self.assertTrue((self.root / "analysis.json").is_file())

    def test_equivalent_audio_is_correlated_without_inventing_canonical_ownership(self):
        self.fixture()
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        timeline[0].pop("line_id")
        timeline[0]["audio_line_id"] = "line-54"
        self.journal(path, timeline)

        report = analyze_session(self.root)

        self.assertEqual(report["qualification"], "digital-source-correlated")
        self.assertIsNone(report["clips"][0]["line_id"])
        self.assertEqual(report["clips"][0]["audio_line_id"], "line-54")
        self.assertEqual(report["unmatched_routes"], [])

    def test_full_source_after_capture_start_keeps_earlier_dispatch_and_admission(self):
        root = self.root
        for windows in (False, True):
            for lead in (0, 150):
                with self.subTest(windows=windows, source_lead_ms=lead):
                    self.root = root / f"{windows}-{lead}"
                    self.root.mkdir()
                    self.fixture(
                        onset_seconds=1,
                        capture_start_seconds=0.8,
                        source_lead_ms=lead,
                        windows=windows,
                    )
                    report = analyze_session(self.root)
                    self.assertEqual(
                        report["qualification"], "digital-source-correlated"
                    )
                    self.assertEqual(report["unmatched_routes"], [])
                    clip = report["clips"][0]
                    self.assertEqual(clip["status"], "correlated")
                    self.assertEqual(clip["matched_source_seconds"], 0.6)
                    self.assertAlmostEqual(
                        clip["candidate_onset_monotonic"], 11 + lead / 1000, places=4
                    )
                    self.assertAlmostEqual(
                        clip["candidate_dispatch_to_onset_ms"], 800 + lead, places=2
                    )
                    self.assertAlmostEqual(
                        clip["candidate_latency_after_source_wait_ms"], 800, places=2
                    )
                    self.assertAlmostEqual(
                        clip["candidate_dispatch_to_prepared_source_admission_ms"],
                        10,
                        places=2,
                    )
                    self.assertAlmostEqual(
                        clip[
                            "candidate_prepared_source_admission_to_captured_onset_ms"
                        ],
                        790 + lead,
                        places=2,
                    )

    def test_capture_clipped_source_head_or_tail_never_qualifies(self):
        root = self.root
        for edge, start, end in (("head", 1.1, None), ("tail", 0.8, 1.5)):
            with self.subTest(edge=edge):
                self.root = root / edge
                self.root.mkdir()
                self.fixture(
                    onset_seconds=1,
                    capture_start_seconds=start,
                    capture_end_seconds=end,
                )
                report = analyze_session(self.root)
                self.assertEqual(report["qualification"], "unqualified")
                self.assertEqual(len(report["unmatched_routes"]), 1)
                self.assertFalse(
                    any(clip["status"] == "correlated" for clip in report["clips"])
                )

    def test_dispatch_and_prepared_source_phases_separate_announcement_delay(self):
        for announced in (False, True):
            with (
                self.subTest(announced=announced),
                tempfile.TemporaryDirectory() as folder,
            ):
                original_root = self.root
                self.root = Path(folder)
                try:
                    self.fixture(
                        admission_at=12.84 if announced else 10.21,
                        onset_seconds=2.925 if announced else 0.25,
                    )
                    clip = analyze_session(self.root)["clips"][0]
                    self.assertEqual(clip["status"], "correlated")
                    self.assertAlmostEqual(
                        clip["candidate_dispatch_to_prepared_source_admission_ms"],
                        2640 if announced else 10,
                        places=2,
                    )
                    self.assertAlmostEqual(
                        clip[
                            "candidate_prepared_source_admission_to_captured_onset_ms"
                        ],
                        85 if announced else 40,
                        places=2,
                    )
                    self.assertAlmostEqual(
                        clip["candidate_dispatch_to_onset_ms"],
                        2725 if announced else 50,
                        places=2,
                    )
                finally:
                    self.root = original_root

    def test_invalid_missing_or_conflicting_phase_times_remain_unknown(self):
        self.fixture()
        runtime_path, timeline_path = (
            self.root / "runtime.jsonl",
            self.root / "timeline.jsonl",
        )
        runtime = [json.loads(line) for line in runtime_path.read_text().splitlines()]
        timeline = [json.loads(line) for line in timeline_path.read_text().splitlines()]
        for timestamp in (
            None,
            True,
            False,
            float("nan"),
            float("inf"),
            "10.21",
            10.19,
            10.26,
        ):
            with self.subTest(admission_at=timestamp):
                runtime[-1]["occurred_at"] = timestamp
                self.journal(runtime_path, runtime)
                clip = analyze_session(self.root)["clips"][0]
                self.assertIsNone(
                    clip["candidate_dispatch_to_prepared_source_admission_ms"]
                )
                self.assertIsNone(
                    clip["candidate_prepared_source_admission_to_captured_onset_ms"]
                )
                self.assertAlmostEqual(
                    clip["candidate_dispatch_to_onset_ms"], 50, places=2
                )
        runtime[-1]["occurred_at"] = 10.21
        for extra_stage, timestamp in (
            ("admission", 10.21),
            ("admission", 10.22),
            ("dispatch", 10.2),
            ("dispatch", 10.22),
            ("dispatch", True),
            ("dispatch", float("nan")),
            ("dispatch", None),
        ):
            with self.subTest(extra_stage=extra_stage, timestamp=timestamp):
                self.journal(
                    runtime_path,
                    runtime + [dict(runtime[-1], occurred_at=timestamp)]
                    if extra_stage == "admission"
                    else runtime,
                )
                self.journal(
                    timeline_path,
                    timeline + [dict(timeline[-1], occurred_at=timestamp)]
                    if extra_stage == "dispatch"
                    else timeline,
                )
                clip = analyze_session(self.root)["clips"][0]
                self.assertIsNone(
                    clip["candidate_dispatch_to_prepared_source_admission_ms"]
                )
                self.assertIsNone(
                    clip["candidate_prepared_source_admission_to_captured_onset_ms"]
                )

    def test_admission_timestamp_requires_matching_playback_and_source_identity(self):
        _capture, digest = self.fixture(admission_at=None)
        path = self.root / "runtime.jsonl"
        runtime = [json.loads(line) for line in path.read_text().splitlines()]
        for playback_id, source_sha256 in (
            ("other-playback", digest),
            ("play-1", "f" * 64),
        ):
            with self.subTest(playback_id=playback_id, source_sha256=source_sha256):
                # Another playback bounds this attempt; another digest makes its source ambiguous.
                self.journal(
                    path,
                    runtime
                    + [
                        dict(
                            runtime[-1],
                            playback_id=playback_id,
                            source_sha256=source_sha256,
                            occurred_at=10.21,
                        )
                    ],
                )
                report = analyze_session(self.root)
                self.assertEqual(report["clips"], [])
                self.assertEqual(report["qualification"], "unqualified")
                if playback_id == "other-playback":
                    self.assertEqual(
                        report["unmatched_routes"][0]["reason"],
                        "partial-or-ambiguous-playback-lifetime",
                    )

    def test_intentional_source_lead_is_separate_and_contradictory_lead_stays_unknown(
        self,
    ):
        _capture, digest = self.fixture(source_lead_ms=150)
        clip = analyze_session(self.root)["clips"][0]
        self.assertEqual(clip["source_audio_lead_ms"], 150)
        self.assertAlmostEqual(clip["candidate_dispatch_to_onset_ms"], 200, places=2)
        self.assertAlmostEqual(
            clip["candidate_latency_after_source_wait_ms"], 50, places=2
        )
        with (self.root / "runtime.jsonl").open("a") as journal:
            journal.write(
                json.dumps(
                    dict(
                        operation="prepared-source",
                        playback_id="play-1",
                        source_sha256=digest,
                        source_audio_lead_ms=200,
                    )
                )
                + "\n"
            )
        clip = analyze_session(self.root)["clips"][0]
        self.assertIsNone(clip["source_audio_lead_ms"])
        self.assertIsNone(clip["candidate_latency_after_source_wait_ms"])

    def test_short_inserted_silence_leaves_local_shift_evidence_without_qualifying_quality(
        self,
    ):
        self.fixture(gap=192)
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "unqualified")
        clip = report["clips"][0]
        self.assertEqual(clip["status"], "review-required")
        self.assertAlmostEqual(clip["window_shift_range_ms"], 4, places=2)
        self.assertEqual(len(report["unmatched_routes"]), 1)

    def test_native_48k_source_matches_44k1_playback_but_inserted_gap_does_not(self):
        root = self.root
        for gap in (0, 176):
            with self.subTest(gap=gap):
                self.root = root / str(gap)
                self.root.mkdir()
                self.fixture(source_rate=48000, capture_rate=44100, gap=gap)
                report = analyze_session(self.root)
                clip = report["clips"][0]
                if gap:
                    self.assertEqual(report["qualification"], "unqualified")
                    self.assertEqual(clip["status"], "review-required")
                    self.assertAlmostEqual(clip["window_shift_range_ms"], 4, delta=0.1)
                    self.assertEqual(len(report["unmatched_routes"]), 1)
                else:
                    self.assertEqual(
                        report["qualification"], "digital-source-correlated"
                    )
                    self.assertEqual(clip["status"], "correlated")
                    self.assertGreater(clip["correlation"], 0.98)
                    self.assertAlmostEqual(
                        clip["candidate_dispatch_to_onset_ms"], 50, places=2
                    )
                    self.assertEqual(clip["window_shift_range_ms"], 0)

    def test_failed_capture_missing_admission_and_missing_owner_remain_explicit(self):
        for case in ("failed", "missing-source", "missing-owner"):
            with self.subTest(case=case):
                with tempfile.TemporaryDirectory() as folder:
                    original_root = self.root
                    self.root = Path(folder)
                    try:
                        capture, _digest = self.fixture(
                            owner=case != "missing-owner",
                            admission=case != "missing-source",
                        )
                        if case == "failed":
                            document = json.loads(
                                (capture / "session.json").read_text()
                            )
                            document["status"] = "failed"
                            self.write_json(capture / "session.json", document)
                        report = analyze_session(self.root)
                        self.assertEqual(report["qualification"], "unqualified")
                        self.assertEqual(len(report["unmatched_routes"]), 1)
                        if case == "missing-owner":
                            self.assertFalse(
                                report["clips"][0]["worker_identity_verified"]
                            )
                    finally:
                        self.root = original_root

    def test_later_valid_capture_does_not_hide_failed_segment_or_acquisition_gap(self):
        self.fixture()
        failed = self.root / "rust-456"
        failed.mkdir()
        self.write_json(
            failed / "session.json",
            {
                "status": "failed",
                "errors": ["Target process unavailable"],
                "target": {"pid": 456, "executable": "/worker", "start_seconds": 12},
            },
        )
        report = analyze_session(self.root)
        self.assertEqual(report["clips"][0]["status"], "correlated")
        self.assertEqual(report["qualification"], "unqualified")
        unavailable = next(
            item for item in report["captures"] if item["capture"] == "rust-456"
        )
        self.assertEqual(unavailable["native_status"], "failed")
        self.assertEqual(unavailable["native_errors"], ["Target process unavailable"])
        self.assertEqual(unavailable["target"]["start_seconds"], 12)
        gap = {"capture": "worker-limit", "status": "failed-or-partial"}
        self.write_json(
            self.root / "session.json", {"recording": {"acquisition_gaps": [gap]}}
        )
        report = analyze_session(self.root)
        self.assertEqual(report["acquisition_gaps"], [gap])
        self.assertEqual(report["qualification"], "unqualified")

    def test_reused_pid_requires_matching_worker_token_for_correlation(self):
        capture, _digest = self.fixture()
        capture.rename(self.root / "rust-123-2")
        runtime_path = self.root / "runtime.jsonl"
        events = [json.loads(line) for line in runtime_path.read_text().splitlines()]
        events[0]["worker_id"] = "retired-worker"
        self.journal(runtime_path, events)
        self.write_json(
            self.root / "session.json",
            {
                "recording": {
                    "captures": [
                        {
                            "directory": "rust-123-2",
                            "worker_identity": {"worker_id": "current-worker"},
                        }
                    ]
                }
            },
        )
        report = analyze_session(self.root)
        self.assertEqual(report["clips"], [])
        self.assertEqual(report["qualification"], "unqualified")
        events[0]["worker_id"] = "current-worker"
        self.journal(runtime_path, events)
        report = analyze_session(self.root)
        self.assertEqual(report["clips"][0]["status"], "correlated")
        self.assertEqual(report["qualification"], "digital-source-correlated")

    def test_windows_worker_exit_keeps_verified_timing_across_pid_reuse(self):
        replacement, _ = self.fixture(windows=True, capture_start_seconds=0.15)
        replacement = replacement.rename(self.root / "rust-123-2")
        metadata_path = replacement / "session.json"
        replacement_metadata = json.loads(metadata_path.read_text())
        replacement_metadata["target"]["creation_time"] += 1
        self.write_json(metadata_path, replacement_metadata)

        exited, _ = self.fixture(windows=True, capture_end_seconds=1)
        metadata_path = exited / "session.json"
        reason = "selected_process_exited"
        exited_metadata = json.loads(metadata_path.read_text()) | {
            "status": "failed",
            "native_status": "failed",
            "stop_reason": reason,
            "errors": [reason],
        }
        self.write_json(metadata_path, exited_metadata)
        packet_path = exited / "audio.jsonl"
        packets = [json.loads(line) for line in packet_path.read_text().splitlines()]
        for packet in packets:
            packet["qpc_100ns"] -= 20_000_000
            packet["monotonic_s"] -= 2
        self.journal(packet_path, packets)

        for name in ("timeline.jsonl", "runtime.jsonl"):
            path = self.root / name
            after = [json.loads(line) for line in path.read_text().splitlines()]
            before = [
                event
                | {
                    "playback_id": "before-exit",
                    "occurred_at": event["occurred_at"] - 2,
                }
                for event in after
            ]
            if name == "runtime.jsonl":
                before[0]["worker_id"] = "exited"
                after[0]["worker_id"] = "replacement"
            self.journal(path, before + after)

        failure = {
            "capture": exited.name,
            "error_message": "Process capture is partial",
        }
        self.write_json(
            self.root / "session.json",
            {
                "recording": {
                    "acquisition_gaps": [failure],
                    "captures": [
                        {
                            "directory": exited.name,
                            "worker_identity": {"worker_id": "exited"},
                            "acquisition_failure": failure,
                        },
                        {
                            "directory": replacement.name,
                            "worker_identity": {"worker_id": "replacement"},
                        },
                    ],
                }
            },
        )

        report = analyze_session(self.root)
        prefix, later = report["captures"]
        self.assertEqual(prefix["status"], "partial")
        self.assertEqual(prefix["stop_reason"], reason)
        self.assertEqual(prefix["native_errors"], [reason])
        self.assertEqual(prefix["acquisition_failure"], failure)
        self.assertEqual(prefix["target"], exited_metadata["target"])
        (span,) = prefix["continuous_spans"]
        self.assertAlmostEqual(span["monotonic_start"], 8)
        self.assertAlmostEqual(span["monotonic_end"], 9)
        self.assertAlmostEqual(later["monotonic_start"], 10.15)
        (clip,) = report["clips"]
        self.assertEqual(clip["capture"], replacement.name)
        self.assertEqual(clip["status"], "correlated")
        self.assertAlmostEqual(clip["candidate_onset_monotonic"], 10.25, places=4)
        self.assertEqual(report["unmatched_routes"][0]["playback_id"], "before-exit")
        self.assertEqual(report["acquisition_gaps"], [failure])
        self.assertEqual(report["qualification"], "unqualified")

        for damaged_packets, errors in (
            (packets[:-1], [reason]),
            (packets, [reason, "Finalize CAF failed"]),
        ):
            with self.subTest(
                errors=errors, truncated=len(damaged_packets) < len(packets)
            ):
                self.journal(packet_path, damaged_packets)
                self.write_json(metadata_path, exited_metadata | {"errors": errors})
                report = analyze_session(self.root)
                self.assertEqual(report["captures"][0]["status"], "unavailable")
                self.assertNotIn("continuous_spans", report["captures"][0])
                self.assertEqual(report["clips"][0]["status"], "correlated")

    def replay_fixture(
        self, *, original_end=10.4, pause=False, run_id="run-1", capture_start_seconds=0
    ):
        capture, digest = self.fixture(
            onset_seconds=1.25, capture_start_seconds=capture_start_seconds
        )
        timeline = [
            json.loads(line)
            for line in (self.root / "timeline.jsonl").read_text().splitlines()
        ]
        runtime = [
            json.loads(line)
            for line in (self.root / "runtime.jsonl").read_text().splitlines()
        ]
        for event in timeline + runtime:
            event["run_id"] = "run-1"
        timeline = [
            event for event in timeline if event.get("stage") != "playback-completion"
        ]
        if original_end is not None:
            timeline.append(
                dict(
                    stage="playback-completion",
                    playback_id="play-1",
                    run_id="run-1",
                    occurred_at=original_end,
                    outcome="interrupted",
                )
            )
        if original_end is None:
            runtime = runtime[1:]
        else:
            runtime[0]["occurred_at"] = original_end
            runtime[0]["outcome"] = "interrupted"
        if pause:
            timeline += [
                dict(
                    stage="reading-control",
                    action="pause",
                    run_id="run-1",
                    occurred_at=10.4,
                ),
                dict(
                    stage="reading-control",
                    action="resume",
                    run_id="run-1",
                    occurred_at=11.1,
                ),
            ]
        replay_id = "play-1" if run_id != "run-1" else "play-2"
        timeline += [
            dict(
                stage="route-decision",
                effective_source="generated",
                line_id="line-54",
                playback_id=replay_id,
                run_id=run_id,
                occurred_at=11.1,
            ),
            dict(
                stage="playback-start",
                playback_id=replay_id,
                run_id=run_id,
                occurred_at=11.2,
            ),
            dict(
                stage="playback-completion",
                playback_id=replay_id,
                run_id=run_id,
                occurred_at=11.95,
                outcome="complete",
            ),
        ]
        runtime += [
            dict(
                operation="prepared-source",
                playback_id=replay_id,
                run_id=run_id,
                source_sha256=digest,
                source_audio_lead_ms=0,
                occurred_at=11.21,
            ),
            dict(
                operation="rust-worker-finished",
                playback_id=replay_id,
                run_id=run_id,
                worker_pid=123,
                occurred_at=11.95,
                outcome="complete",
            ),
        ]
        self.journal(self.root / "timeline.jsonl", timeline)
        self.journal(self.root / "runtime.jsonl", runtime)
        return capture

    def test_interrupted_attempt_cannot_steal_later_identical_source_replay(self):
        self.replay_fixture()
        report = analyze_session(self.root)
        self.assertEqual(len(report["clips"]), 1)
        self.assertEqual(report["clips"][0]["playback_id"], "play-2")
        self.assertAlmostEqual(
            report["clips"][0]["candidate_dispatch_to_onset_ms"], 50, places=2
        )
        self.assertEqual(report["clips"][0]["status"], "correlated")
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(report["unmatched_routes"][0]["playback_id"], "play-1")

    def test_attempt_ending_before_capture_cannot_match_later_identical_playback(self):
        self.replay_fixture(capture_start_seconds=1)
        report = analyze_session(self.root)
        self.assertEqual([clip["playback_id"] for clip in report["clips"]], ["play-2"])
        self.assertEqual(report["clips"][0]["status"], "correlated")
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(report["unmatched_routes"][0]["playback_id"], "play-1")

    def test_interrupted_prefix_has_own_onset_and_never_qualifies_continuity(self):
        capture = self.replay_fixture()
        output, rate = sf.read(capture / "process.caf", dtype="float32", always_2d=True)
        source, _ = sf.read(self.root / "source.wav", dtype="float32")
        output[12000:18720] = self.playback_audio(source[:2240])[:, None]
        sf.write(capture / "process.caf", output, rate, subtype="FLOAT")
        clips = analyze_session(self.root)["clips"]
        partial = next(clip for clip in clips if clip["playback_id"] == "play-1")
        self.assertEqual(partial["status"], "review-required")
        self.assertLess(partial["matched_source_seconds"], 0.6)
        self.assertAlmostEqual(partial["candidate_dispatch_to_onset_ms"], 50, places=2)
        self.assertAlmostEqual(
            partial["candidate_dispatch_to_prepared_source_admission_ms"], 10, places=2
        )
        self.assertAlmostEqual(
            partial["candidate_prepared_source_admission_to_captured_onset_ms"],
            40,
            places=2,
        )

    def test_missing_terminal_is_bounded_by_next_admission_and_stays_unqualified(self):
        self.replay_fixture(original_end=None)
        report = analyze_session(self.root)
        self.assertEqual([clip["playback_id"] for clip in report["clips"]], ["play-2"])
        self.assertEqual(
            report["unmatched_routes"][0]["reason"],
            "partial-or-ambiguous-playback-lifetime",
        )

    def test_next_admission_bounds_attempt_even_when_its_dispatch_is_missing(self):
        self.replay_fixture(original_end=None)
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        self.journal(
            path,
            [
                event
                for event in timeline
                if not (
                    event.get("stage") == "playback-start"
                    and event.get("playback_id") == "play-2"
                )
            ],
        )
        report = analyze_session(self.root)
        self.assertEqual(report["clips"], [])
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(
            report["unmatched_routes"][0]["reason"],
            "partial-or-ambiguous-playback-lifetime",
        )

    def test_pause_resume_cannot_extend_attempt_search_into_replay(self):
        self.replay_fixture(original_end=None, pause=True)
        report = analyze_session(self.root)
        self.assertEqual([clip["playback_id"] for clip in report["clips"]], ["play-2"])
        self.assertEqual(report["qualification"], "unqualified")

    def test_reused_playback_id_in_another_run_keeps_its_own_timing(self):
        self.replay_fixture(run_id="run-2")
        report = analyze_session(self.root)
        self.assertEqual(len(report["clips"]), 1)
        clip = report["clips"][0]
        self.assertEqual(clip["run_id"], "run-2")
        self.assertAlmostEqual(clip["candidate_dispatch_to_onset_ms"], 50, places=2)
        self.assertAlmostEqual(
            clip["candidate_dispatch_to_prepared_source_admission_ms"], 10, places=2
        )

    def test_missing_or_invalid_lifetime_does_not_report_captured_latency(self):
        self.fixture()
        timeline_path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in timeline_path.read_text().splitlines()]
        runtime_path = self.root / "runtime.jsonl"
        runtime = [json.loads(line) for line in runtime_path.read_text().splitlines()]
        timeline = [
            event for event in timeline if event.get("stage") != "playback-completion"
        ]
        for timestamp in (None, True, "11", float("nan"), 10.1):
            with self.subTest(timestamp=timestamp):
                runtime[0]["occurred_at"] = timestamp
                self.journal(timeline_path, timeline)
                self.journal(runtime_path, runtime)
                report = analyze_session(self.root)
                self.assertEqual(report["clips"], [])
                self.assertEqual(report["qualification"], "unqualified")
                self.assertEqual(
                    report["unmatched_routes"][0]["reason"],
                    "ambiguous-playback-lifetime",
                )

    def test_real_terminal_schema_accepts_completed_timeline_and_complete_worker(self):
        self.fixture()
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        terminal = next(
            event for event in timeline if event.get("stage") == "playback-completion"
        )
        terminal["outcome"] = "completed"
        timeline += [
            dict(terminal, stage="playback-outcome", occurred_at=10.96),
            dict(stage="playback-completion", playback_id="play-1", occurred_at=10.97),
        ]
        self.journal(path, timeline)
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "digital-source-correlated")
        self.assertEqual(report["clips"][0]["playback_lifetime"], "complete")

    def test_ambiguous_terminal_timestamp_never_claims_precise_candidate_latency(self):
        self.fixture()
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        self.journal(
            path,
            timeline
            + [
                dict(
                    stage="playback-completion", playback_id="play-1", occurred_at=None
                )
            ],
        )
        report = analyze_session(self.root)
        self.assertEqual(report["clips"], [])
        self.assertEqual(
            report["unmatched_routes"][0]["reason"], "ambiguous-playback-lifetime"
        )

    def test_pause_boundary_precedes_completion_even_when_full_source_fits(self):
        self.fixture()
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        self.journal(
            path,
            timeline
            + [dict(stage="reading-control", action="pause", occurred_at=10.9)],
        )
        report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(report["clips"][0]["status"], "review-required")
        self.assertEqual(
            report["clips"][0]["playback_lifetime"],
            "partial-or-ambiguous-playback-lifetime",
        )

    def test_malformed_run_identity_is_rejected_without_hashing_arbitrary_json(self):
        self.fixture()
        path = self.root / "timeline.jsonl"
        timeline = [json.loads(line) for line in path.read_text().splitlines()]
        for run_id in ([], {}, 42, True):
            with self.subTest(run_id=run_id):
                self.journal(path, [dict(event, run_id=run_id) for event in timeline])
                with self.assertRaisesRegex(ValueError, "diagnostic playback identity"):
                    analyze_session(self.root)

    def test_clock_continuity_rejects_missing_frames_and_audio_size_mismatch(self):
        capture, _digest = self.fixture()
        rows = [
            json.loads(line)
            for line in (capture / "audio.jsonl").read_text().splitlines()
        ]
        rows[1]["file_frame_start"] += 1
        self.journal(capture / "audio.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "callback timeline"):
            _capture_clock(capture)

    def test_negative_sample_origins_preserve_continuity_through_zero(self):
        capture, _ = self.fixture()
        path = capture / "audio.jsonl"
        original = [json.loads(line) for line in path.read_text().splitlines()]
        for origin in (-1000, -480):
            with self.subTest(origin=origin):
                rows = [
                    dict(row, sample_time=origin + row["file_frame_start"])
                    for row in original
                ]
                self.journal(path, rows)
                clock = _capture_clock(capture)
                self.assertAlmostEqual(clock.spans[0].offset, 10)
                self.assertAlmostEqual(clock.spans[0].residual_ms, 0)
                for delta in (-1, 1):
                    with self.subTest(delta=delta):
                        changed = [dict(row) for row in rows]
                        changed[1]["sample_time"] += delta
                        self.journal(path, changed)
                        with self.assertRaisesRegex(ValueError, "Discontinuous"):
                            _capture_clock(capture)

    def test_single_precision_fft_cannot_select_near_silence_over_the_source(self):
        rng = np.random.default_rng(73)
        source = rng.normal(0, 0.1, RATE // 10).astype(np.float32)
        audio = rng.normal(0, 1e-12, RATE // 2).astype(np.float32)
        offset = RATE // 4
        audio[offset : offset + len(source)] = source
        result = normalized_match(audio, source)
        self.assertIsNotNone(result)
        self.assertEqual(result[0], offset)
        self.assertAlmostEqual(result[1], 1, places=12)

    def test_silent_and_constant_candidates_have_no_centered_correlation(self):
        source = np.random.default_rng(7).normal(0, 0.1, 1600).astype(np.float32)
        for level in (0, 1e-12, 0.125, 100):
            with self.subTest(level=level):
                self.assertIsNone(
                    normalized_match(np.full(8000, level, np.float32), source)
                )

    def test_returned_score_is_direct_centered_correlation_for_the_winning_window(self):
        rng = np.random.default_rng(14)
        source = rng.normal(0, 0.1, 1600).astype(np.float32)
        audio = rng.normal(0, 0.01, 8000).astype(np.float32)
        audio[4000:5600] += source
        position, score = normalized_match(audio, source)
        self.assertEqual(position, 4000)
        self.assertAlmostEqual(
            score, np.corrcoef(audio[4000:5600], source)[0, 1], places=12
        )
        self.assertLess(score, 1)
        self.assertGreater(score, 0.9)

    def test_nonfinite_silence_size_budget_and_shutdown_cancellation(self):
        self.assertIsNone(normalized_match(np.zeros(128), np.zeros(32)))
        with self.assertRaisesRegex(ValueError, "finite mono"):
            normalized_match(np.full(128, np.nan), np.ones(32))
        with patch("vntts.reading_diagnostics_analysis.MAX_MATCH_SAMPLES", 64):
            with self.assertRaisesRegex(ValueError, "memory budget"):
                normalized_match(np.ones(128), np.ones(32))
        self.fixture()
        cancelled = Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            analyze_session(self.root, cancelled=cancelled)
        with self.assertRaises(InterruptedError):
            _audio(self.root / "source.wav", cancelled=cancelled)

    def test_resampled_windows_match_full_file_and_keep_native_reads_bounded(self):
        path = self.root / "resampling.wav"
        read = sf.SoundFile.read
        for rate in (8000, 16000, 44100, 47999, 48000, 192000):
            for tail in (1, max(2, rate // RATE - 1)):
                with self.subTest(rate=rate, tail=tail):
                    samples = (
                        np.random.default_rng(36)
                        .normal(0, 0.1, (3 * rate + tail, 2))
                        .astype(np.float32)
                    )
                    sf.write(path, samples, rate, subtype="FLOAT")
                    total = round(len(samples) * RATE / rate)
                    expected = resample_poly(samples.mean(axis=1), RATE, rate)[:total]
                    reads = []

                    def bounded_read(audio, count, **kwargs):
                        reads.append(count)
                        return read(audio, count, **kwargs)

                    for first, last in (
                        (0, None),
                        (17, RATE + 31),
                        (RATE - 7, RATE + 11),
                        (2 * RATE - 3, 2 * RATE + 13),
                        (total - 17, total + 19),
                        (total, None),
                        (17, 17),
                    ):
                        with self.subTest(first=first, last=last):
                            with patch.object(sf.SoundFile, "read", bounded_read):
                                decoded = _audio(path, first=first, last=last)
                            np.testing.assert_allclose(
                                decoded, expected[first:last], rtol=1e-6, atol=1e-7
                            )
                            self.assertEqual(decoded.dtype, np.float32)
                    self.assertLessEqual(max(reads), 2 * rate + 512)
                    if rate != 47999:
                        self.assertLessEqual(max(reads), rate + 2048)
            sf.write(path, np.empty((0, 2), np.float32), rate, subtype="FLOAT")
            self.assertEqual(len(_audio(path)), 0)

    def test_late_clip_in_continuous_long_capture_uses_bounded_windows(self):
        capture, _ = self.fixture()
        source, _rate = sf.read(self.root / "source.wav", dtype="float32")
        frames = 660 * 48000
        with sf.SoundFile(
            capture / "process.caf", "w", samplerate=48000, channels=2, subtype="FLOAT"
        ) as audio:
            audio.seek(round(650.25 * 48000))
            clip = self.playback_audio(source)
            audio.write(np.column_stack((clip, clip)))
            audio.seek(frames - 1)
            audio.write([[0.0, 0.0]])
        metadata = json.loads((capture / "session.json").read_text())
        metadata["frames"] = frames
        self.write_json(capture / "session.json", metadata)
        self.journal(
            capture / "audio.jsonl",
            (
                dict(
                    kind="audio",
                    file_frame_start=frame,
                    frame_count=48000,
                    sample_time=1000 + frame,
                    monotonic_s=10 + frame / 48000,
                )
                for frame in range(0, frames, 48000)
            ),
        )
        for name in ("timeline.jsonl", "runtime.jsonl"):
            rows = [
                json.loads(line) for line in (self.root / name).read_text().splitlines()
            ]
            self.journal(
                self.root / name,
                [dict(row, occurred_at=row["occurred_at"] + 650) for row in rows],
            )
        windows = []

        def read_window(*args, **kwargs):
            result = _audio(*args, **kwargs)
            windows.append(len(result))
            return result

        with patch(
            "vntts.reading_diagnostics_analysis._audio", side_effect=read_window
        ):
            report = analyze_session(self.root)
        self.assertEqual(report["qualification"], "digital-source-correlated")
        self.assertEqual(report["captures"][0]["duration_seconds"], 660)
        self.assertAlmostEqual(
            report["clips"][0]["candidate_onset_monotonic"], 660.25, places=4
        )
        self.assertLessEqual(max(windows), 90 * RATE)

    def test_window_boundary_preserves_full_clip_and_absolute_frame_alignment(self):
        from time import monotonic

        from vntts.reading_diagnostics_analysis import _match_audio

        source = np.random.default_rng(12).normal(0, 0.1, RATE).astype(np.float32)
        path = self.root / "boundary.wav"
        onset = round(29.75 * RATE)
        with sf.SoundFile(
            path, "w", samplerate=RATE, channels=1, subtype="FLOAT"
        ) as audio:
            audio.seek(onset)
            audio.write(source)
            audio.seek(61 * RATE - 1)
            audio.write([0.0])
        position, score = _match_audio(path, 0, 61 * RATE, source, monotonic(), None)
        self.assertEqual(position, onset)
        self.assertAlmostEqual(score, 1, places=10)
        cancelled = Event()

        def cancel_after_window(*args, **kwargs):
            result = _audio(*args, **kwargs)
            cancelled.set()
            return result

        with patch(
            "vntts.reading_diagnostics_analysis._audio", side_effect=cancel_after_window
        ):
            with self.assertRaises(InterruptedError):
                _match_audio(path, 0, 61 * RATE, source, monotonic(), cancelled)

    def test_streamed_callback_log_validates_tail_beyond_old_entry_cutoff(self):
        capture, _ = self.fixture()
        rows = (capture / "audio.jsonl").read_bytes()
        with (capture / "audio.jsonl").open("wb") as journal:
            journal.write(b'{"kind":"status"}\n' * 100001)
            journal.write(rows)
        clock = _capture_clock(capture)
        self.assertAlmostEqual(clock.spans[0].offset, 10)
        self.assertLess(clock.spans[0].residual_ms, 0.001)
        with (capture / "audio.jsonl").open("a") as journal:
            journal.write(
                json.dumps(
                    dict(
                        kind="audio",
                        file_frame_start=0,
                        frame_count=480,
                        sample_time=1000,
                        monotonic_s=11,
                    )
                )
                + "\n"
            )
        with self.assertRaisesRegex(ValueError, "callback timeline"):
            _capture_clock(capture)

    def test_cancelled_and_budget_limited_windows_report_partial_coverage(self):
        self.fixture()

        for error, status in (
            (InterruptedError("cancelled"), "cancelled"),
            (TimeoutError("budget"), "budget-exhausted"),
        ):
            with (
                self.subTest(status=status),
                patch(
                    "vntts.reading_diagnostics_analysis._match_audio", side_effect=error
                ),
            ):
                report = analyze_session(self.root)
            self.assertEqual(report["status"], status)
            self.assertEqual(report["qualification"], "unqualified")
            self.assertEqual(
                report["coverage"],
                dict(generated_routes=1, attempted_routes=1, correlated_routes=0),
            )

    def test_interrupted_analysis_preserves_existing_report_and_labels_partial_scope(
        self,
    ):
        self.fixture()
        original = b'{"status":"original evidence"}\n'
        (self.root / "analysis.json").write_bytes(original)
        report = analyze_session(self.root, interrupted=True)
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["scope"], "interrupted")
        self.assertEqual(report["analysis_status"], "complete")
        self.assertEqual(report["qualification"], "unqualified")
        self.assertEqual(report["clips"][0]["status"], "correlated")
        self.assertEqual((self.root / "analysis.json").read_bytes(), original)
        self.assertEqual(
            json.loads((self.root / "recovery-analysis.json").read_text()), report
        )
        with patch(
            "vntts.reading_diagnostics_analysis._match_audio",
            side_effect=TimeoutError("budget"),
        ):
            limited = analyze_session(self.root, interrupted=True)
        self.assertEqual(limited["status"], "partial")
        self.assertEqual(limited["analysis_status"], "budget-exhausted")
        self.assertEqual((self.root / "analysis.json").read_bytes(), original)

    def test_hour_capture_decoding_allows_only_bounded_final_callback_tail(self):
        path = self.root / "metadata-only.caf"
        path.write_bytes(b"metadata mocked without hour PCM")
        with patch("vntts.reading_diagnostics_analysis.sf.SoundFile") as decoder:
            audio = decoder.return_value.__enter__.return_value
            audio.samplerate, audio.channels = 48000, 2
            audio.frames = 3620 * 48000
            audio.read.side_effect = lambda count, **_kwargs: np.zeros(
                (count, 2), dtype=np.float32
            )
            first = 3600 * RATE
            decoded = _audio(path, first=first, last=first + 16)
            self.assertEqual(len(decoded), 16)
            self.assertLessEqual(audio.read.call_args.args[0], 256)
            audio.frames += 1
            with self.assertRaisesRegex(ValueError, "oversized"):
                _audio(path, first=first, last=first + 16)
