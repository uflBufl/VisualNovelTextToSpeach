import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from vntts_artifacts.audio import read_pcm16_mono_wav

from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.live_replay import main
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.release_backends import POCKET_18M_MODEL, POCKET_DEFAULT_MODEL
from vntts.settings import AppSettings
from vntts.window_replay.recording import (
    WindowRecorder,
    WindowSample,
    load_expectations,
    load_recording,
)


class PageReplayTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "session"
        self.region = DialogRegion(0.02, 0.02, 0.96, 0.95)
        self.timeline = self.root / "timeline.json"
        self.expected = self.root / "expected.json"
        self.report = self.root / "replay-report.json"
        self.audio = self.root / "speech"

    def record(
        self,
        values,
        budget=1024**2,
        *,
        buffer_ids=None,
        lost_after=None,
        start_ms=0,
        interval_ms=AppSettings.live_interval_ms,
        idle_flush_ms=AppSettings.live_idle_flush_ms,
    ):
        recorder = WindowRecorder(
            self.root,
            region=self.region,
            minimum=60,
            max_bytes=budget,
            interval_ms=interval_ms,
            idle_flush_ms=idle_flush_ms,
        )
        if buffer_ids is None:
            buffer_ids = [None] * len(values)
        for index, (value, buffer_id) in enumerate(
            zip(values, buffer_ids, strict=True)
        ):
            image = Image.new("RGB", (800, 480), (value, 0, 0))
            at = start_ms + index * 100
            if not recorder.append(image, at, buffer_id=buffer_id):
                break
            if index + 1 == lost_after:
                self.assertTrue(recorder.mark_unfocused(at + 50))
        return recorder.finish()

    def review(self, *checkpoints):
        doc = json.loads(self.expected.read_bytes())
        doc["checkpoints"] = [
            {"frame": frame, "say": say} for frame, say in checkpoints
        ]
        self.expected.write_text(json.dumps(doc))

    def test_duplicates_keep_timing_and_reuse_png_even_after_changes(self):
        self.assertEqual(self.record([1, 1, 2, 1]), self.timeline)
        recording = load_recording(self.root)
        self.assertEqual(recording.region, self.region)
        self.assertEqual(recording.minimum, 60)
        samples = recording.samples
        self.assertEqual([s.at_ms for s in samples], [0, 100, 200, 300])
        self.assertEqual([s.buffer_id for s in samples], [1, 2, 3, 4])
        self.assertEqual(len(list((self.root / "frames").iterdir())), 2)
        self.assertEqual(samples[0].path, samples[-1].path)
        self.assertEqual(samples[2].image().getpixel((0, 0)), (2, 0, 0))
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.record([2])
        with self.assertRaisesRegex(ValueError, "Review expected"):
            load_expectations(self.root, recording)
        self.assertEqual(
            json.loads(self.expected.read_bytes())["checkpoints"],
            [{"frame": i, "say": None} for i in [2, 3, 4]],
        )
        self.review((4, []))
        (checkpoint,) = load_expectations(self.root, recording).checkpoints
        self.assertEqual((checkpoint.frame, checkpoint.say), (4, []))

    def test_limit_covers_repeated_observations_and_metadata(self):
        with self.assertRaisesRegex(ValueError, "No window samples"):
            self.record([0], budget=1)
        self.assertFalse(self.root.exists())
        self.record([0] * 1000, budget=10000)
        self.assertLess(len(load_recording(self.root).samples), 1000)
        size = sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
        self.assertLessEqual(size, 10000)

    def test_rejects_replaced_frames_calibration_and_unreviewed_tails(self):
        self.record([0, 1])
        recording = load_recording(self.root)
        for checkpoints in ([(1, [])], [(1, []), (1, []), (2, [])], [(True, [])]):
            with self.subTest(checkpoints=checkpoints), self.assertRaises(ValueError):
                self.review(*checkpoints)
                load_expectations(self.root, recording)
        recording.samples[0].path.write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "checksum"):
            recording.samples[0].image()
        (self.root / "settings.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_recording(self.root)

    def test_refuses_nonmonotonic_and_outside_samples(self):
        self.record([1, 1, 1])
        doc = json.loads(self.timeline.read_bytes())
        for patch_row in ({"at_ms": 90}, {"path": "frames/../../other.png"}):
            with self.subTest(patch_row=patch_row), self.assertRaises(ValueError):
                last = doc["samples"][1] | patch_row
                doc["samples"][-1] = last
                self.timeline.write_text(json.dumps(doc))
                load_recording(self.root)

    def test_refuses_invalid_recorded_intervals(self):
        self.record([1, 1])
        path = self.root / "settings.json"
        settings = json.loads(path.read_bytes())
        timeline = json.loads(self.timeline.read_bytes())
        for key in ("live_idle_flush_ms", "live_interval_ms"):
            for invalid in (False, 0, -1, 0.1, "100", 10**400):
                settings_bytes = json.dumps(settings | {key: invalid}).encode()
                path.write_bytes(settings_bytes)
                timeline["settings_sha256"] = sha256(settings_bytes).hexdigest()
                self.timeline.write_text(json.dumps(timeline))
                with self.subTest(key=key, invalid=invalid):
                    with self.assertRaisesRegex(ValueError, key):
                        load_recording(self.root)

    def test_focus_loss_belongs_between_focused_samples(self):
        self.record([1, 1, 1])
        for invalid in (False, 99, 201, "100"):
            with self.subTest(time=invalid):
                doc = json.loads(self.timeline.read_bytes())
                doc["samples"][1]["focus_lost_ms"] = invalid
                self.timeline.write_text(json.dumps(doc))
                with self.assertRaisesRegex(ValueError, "focus loss|Focus loss"):
                    load_recording(self.root)

    def test_refuses_invalid_buffer_repeats(self):
        self.record([1, 1, 2])
        original = self.timeline.read_bytes()
        for index, same_buffer in ((1, "true"), (1, 1), (0, True), (2, True)):
            with self.subTest(index=index, same_buffer=same_buffer):
                doc = json.loads(original)
                doc["samples"][index]["same_buffer"] = same_buffer
                self.timeline.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    load_recording(self.root)

    def test_refuses_mismatched_expectations(self):
        self.record([1])
        self.review((1, []))
        self.timeline.write_bytes(self.timeline.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "another timeline"):
            load_expectations(self.root, load_recording(self.root))

    def detect(
        self,
        image,
        *,
        allowed_region,
        covered_region,
        dialogue_region,
        detect_anecdotes,
        detailed,
        cancel_event,
    ):
        self.assertEqual(allowed_region, self.region)
        self.assertIsNone(covered_region)
        self.assertIsNone(dialogue_region)
        self.assertFalse(detect_anecdotes)
        self.assertTrue(detailed)
        text = [
            "Beyond the hill,",
            "Beyond the hill, a bell rang.",
            "Beyond the hill, a bell rang. Birds rose.",
            "Beyond the hill, a bell rang. Birds rose. The town woke.",
        ][image.getpixel((0, 0))[0]]
        return ScreenTextDetection(
            (
                TextLine(DialogRegion(0.10, 0.15, 0.75, 0.06), text, 98),
                TextLine(DialogRegion(0.1, 0.23, 0.7, 0.06), "Noise", 59),
            )
        )

    def run_cli(self, *options):
        with (
            patch(
                "vntts.window_replay.recognition.cached_text_detection_models",
                return_value=("d", "r"),
            ),
            patch("vntts.window_replay.recognition.TextDetectionWorker") as worker,
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()) as stderr,
        ):
            self.worker = worker.return_value
            worker.return_value.detect.side_effect = self.detect
            status = main(["--pages", str(self.root), *options])
            self.detector_call = worker.call_args
            self.messages = stdout.getvalue() + stderr.getvalue()
        return status

    def pocket_backend(self, registry, **options):
        self.worker.close.assert_called_once()
        self.assertFalse(options["allow_download"])
        self.assertEqual(options["persistent_audio_cache_max_entries"], 0)
        self.cache = options["voice_state_cache_directory"].parent
        self.assertTrue(self.cache.is_dir())
        self.output = options["audio_output"]
        self.pocket_options = options
        self.backend = Mock(model_name=options["model_name"], narrator_reference="alba")
        self.backend.name = "pocket-tts"
        if options["model_name"] == POCKET_DEFAULT_MODEL:
            self.backend.model_name = self.backend.name
        self.backend.prepare_playback.side_effect = lambda character, text: (
            PreparedPlayback((character, text), None, None, None, "pocket-tts")
        )
        self.backend.play_prepared.side_effect = self.play
        return self.backend

    def test_pocket_replays_actual_admissions_with_measured_pcm_durations(self):
        self.record([1, 1, 2, 1, 2, 3])
        self.review(
            (2, ["Beyond the hill, a bell rang."]),
            (3, ["Birds rose."]),
            (5, []),
            (6, ["The town woke."]),
        )
        self.report.write_bytes(b"old report")
        calls = []
        guards = []
        lengths = [200, 50, 100]

        def play(prepared, *, playback_guard):
            self.assertTrue(playback_guard())
            guards.append(playback_guard)
            samples = lengths[len(calls)]
            calls.append(prepared.payload)
            with self.output.OutputStream(samplerate=1000) as stream:
                stream.write(np.full((samples // 2, 1), 0.25, dtype=np.float32))
                stream.write(np.full((samples // 2, 1), -0.5, dtype=np.float32))
            return PlaybackOutcome(PlaybackStatus.COMPLETED, 2.5, first_audio_ms=1.5)

        self.play = play
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend",
            self.pocket_backend,
        ):
            self.assertEqual(
                self.run_cli("--pocket-audio", str(self.audio)), 0, self.messages
            )
        self.assertEqual(self.report.read_bytes(), b"old report")
        self.assertEqual(self.worker.detect.call_count, 3)
        self.backend.shutdown.assert_called_once()
        self.assertFalse(self.cache.exists())
        self.assertFalse(any(guard() for guard in guards))
        report = json.loads((self.audio / self.report.name).read_bytes())
        self.assertEqual(calls, [("Narrator", text) for text in report["played"]])
        self.assertEqual(report["frames"][2]["queued"], ["Birds rose."])
        speech = report["speech"]
        self.assertEqual(speech["model"], POCKET_18M_MODEL)
        clips = speech["clips"]
        self.assertEqual([clip["start_ms"] for clip in clips], [100, 300, 500])
        self.assertEqual(report["simulated_completion_ms"], [300, 350, 600])
        for clip, frames in zip(clips, lengths, strict=True):
            samples, info = read_pcm16_mono_wav(self.audio / clip["path"])
            self.assertEqual((info.sample_rate, info.sample_count), (1000, frames))
            self.assertEqual((samples[0], samples[-1]), (8192, -16384))
            self.assertEqual(clip["first_audio_ms"], 1.5)
            self.assertEqual(clip["render_ms"], 2.5)

    def test_pocket_model_identity_and_timeouts_reach_both_workers(self):
        self.record([1, 1])
        self.review((2, ["Beyond the hill, a bell rang."]))

        def play(prepared, *, playback_guard):
            with self.output.OutputStream(samplerate=24000) as stream:
                stream.write([0.25] * 25)
            return PlaybackOutcome(PlaybackStatus.COMPLETED, 2)

        self.play = play
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend",
            self.pocket_backend,
        ):
            status = self.run_cli(
                "--pocket-audio",
                str(self.audio),
                "--pocket-model",
                POCKET_DEFAULT_MODEL,
                "--timeout",
                "8.5",
            )
        self.assertEqual(status, 0, self.messages)
        self.assertEqual(self.detector_call.kwargs["startup_timeout_seconds"], 8.5)
        self.assertEqual(self.detector_call.kwargs["timeout_seconds"], 8.5)
        self.assertEqual(self.pocket_options["startup_timeout"], 8.5)
        self.assertEqual(self.pocket_options["request_timeout"], 8.5)
        self.assertEqual(self.backend.model_name, "pocket-tts")
        report = json.loads((self.audio / self.report.name).read_bytes())
        self.assertEqual(report["speech"]["model"], POCKET_DEFAULT_MODEL)
        self.assertEqual(report["simulated_completion_ms"], [102])

    def test_failed_or_unrequested_audio_never_starts_a_worker(self):
        self.record([1, 1])
        self.review((2, ["This text is wrong."]))
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend"
        ) as factory:
            self.assertEqual(self.run_cli("--pocket-audio", str(self.audio)), 1)
            failed = json.loads((self.audio / self.report.name).read_bytes())
            self.assertFalse(failed["successful"])
            self.assertNotIn("speech", failed)
            self.review((2, ["Beyond the hill, a bell rang."]))
            self.assertEqual(self.run_cli(), 0)
            self.assertNotIn("speech", json.loads(self.report.read_bytes()))
            self.assertEqual(self.run_cli("--pocket-audio", str(self.audio)), 1)
            self.assertIn("already exists", self.messages)
            self.worker.detect.assert_not_called()
            self.assertEqual(self.run_cli("--pocket-model", POCKET_DEFAULT_MODEL), 1)
            for other in (("--playback-ms", "5"), ("--output", str(self.report))):
                self.assertEqual(
                    self.run_cli("--pocket-audio", str(self.audio), *other), 1
                )
            with redirect_stderr(StringIO()):
                self.assertEqual(
                    main([str(self.root), "--pocket-audio", str(self.audio)]), 1
                )
            factory.assert_not_called()

    def test_incomplete_streams_do_not_publish_partial_audio_or_keep_workers(self):
        self.record([1, 1, 2])
        self.review((3, ["Beyond the hill, a bell rang.", "Birds rose."]))

        def play(prepared, *, playback_guard):
            good = prepared.payload[1] != "Birds rose."
            with self.output.OutputStream(samplerate=24000) as stream:
                if good or mode != "missing":
                    stream.write([0.3 if good or mode != "silent" else 1e-8])
                if not good and mode == "abort":
                    stream.abort()
            if not good and mode == "interrupted":
                return PlaybackOutcome(PlaybackStatus.INTERRUPTED, 0)
            if not good and mode == "error":
                return PlaybackOutcome(PlaybackStatus.FAILED, 0, error="device error")
            return PlaybackOutcome(
                PlaybackStatus.COMPLETED,
                1,
                generation_limited=not good and mode == "limited",
                underflowed=not good and mode == "underflow",
            )

        self.play = play
        for mode, message in (
            ("missing", "one PCM stream"),
            ("abort", "one PCM stream"),
            ("silent", "silent PCM"),
            ("interrupted", "interrupted"),
            ("error", "device error"),
            ("limited", "incomplete audio"),
            ("underflow", "incomplete audio"),
        ):
            with (
                self.subTest(mode),
                patch(
                    "vntts.window_replay.speech.create_pocket_worker_backend",
                    self.pocket_backend,
                ),
            ):
                status = self.run_cli(
                    "--pocket-audio",
                    str(self.audio),
                    "--pocket-model",
                    POCKET_DEFAULT_MODEL,
                )
                self.assertEqual(status, 1)
                self.assertIn(message, self.messages)
                self.assertEqual(
                    self.pocket_options["model_name"], POCKET_DEFAULT_MODEL
                )
                self.backend.shutdown.assert_called_once()
                self.assertFalse(self.cache.exists())
                self.assertFalse(self.audio.exists())
                self.assertFalse(list(self.root.glob(".page-audio-*")))

    def test_new_words_are_queued_at_the_right_frame_even_with_slow_audio(self):
        self.record([0, 0, 1, 1, 2, 3])
        self.review(
            (2, []),
            (3, ["Beyond the hill, a bell rang."]),
            (4, []),
            (5, ["Birds rose."]),
            (6, ["The town woke."]),
        )
        self.assertEqual(self.run_cli("--playback-ms", "5000"), 0)
        self.worker.close.assert_called_once()
        self.assertEqual(self.worker.detect.call_count, 4)
        result = json.loads(self.report.read_bytes())
        self.assertTrue(result["successful"])
        self.assertEqual(result["expected_utterances"], 3)
        self.assertEqual(result["utterances_in_matching_queues"], 3)
        self.assertEqual(
            result["played"],
            ["Beyond the hill, a bell rang.", "Birds rose.", "The town woke."],
        )
        self.assertEqual(result["frames"][4]["queued"], ["Birds rose."])
        self.assertEqual(result["frames"][4]["at_ms"], 400)
        self.assertEqual(result["simulated_completion_ms"], [5200, 10200, 15200])
        self.assertNotIn("Noise", result["frames"][4]["page"])

    def test_pacing_charges_ocr_before_queueing_and_skips_superseded_samples(self):
        self.record([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2])
        first = "Beyond the hill, a bell rang."
        self.review((2, []), (6, [first]), (11, ["Birds rose."]))

        self.assertEqual(self.run_cli("--ocr-ms", "250", "--playback-ms", "1000"), 0)
        report = json.loads(self.report.read_bytes())
        frames = report["frames"]
        self.assertEqual([row["frame"] for row in frames], [1, 3, 6, 8, 11])
        self.assertEqual([row["at_ms"] for row in frames], [0, 200, 500, 700, 1000])
        self.assertEqual(frames[1]["captured_ms"], 250)
        self.assertEqual(frames[1]["ready_ms"], 500)
        self.assertEqual(frames[1]["queued"], [first])
        self.assertEqual(frames[3]["ready_ms"], 1000)
        self.assertEqual(frames[3]["queued"], ["Birds rose."])
        self.assertEqual(report["timing"]["skipped_frames"], 6)
        self.assertEqual(report["timing"]["late_utterances"], 0)
        self.assertEqual(report["timing"]["queue_margins_ms"], [0, 0])
        self.assertIn("Minimum time left at queue admission was 0 ms", self.messages)
        self.assertEqual(report["simulated_start_ms"], [500, 1500])
        self.assertEqual(report["simulated_completion_ms"], [1500, 2500])

    def test_each_sentence_gets_the_margin_at_admission_even_with_slow_audio(self):
        self.record([3] * 7)
        self.review(
            (7, ["Beyond the hill, a bell rang.", "Birds rose.", "The town woke."])
        )
        self.assertEqual(self.run_cli("--ocr-ms", "100", "--playback-ms", "1500"), 0)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["timing"]["queue_margins_ms"], [400, 400, 400])
        self.assertEqual(report["simulated_start_ms"], [200, 1700, 3200])
        self.assertEqual(
            report["simulated_playback"],
            {
                "wait_ms": [0, 1500, 3000],
                "start_margins_ms": [400, -1100, -2600],
                "late_starts": 2,
            },
        )
        self.assertIn("Minimum time left at queue admission was 400 ms", self.messages)

    def test_matching_transcript_can_arrive_after_its_checkpoint(self):
        self.record([1] * 4)
        self.review((4, ["Beyond the hill, a bell rang."]))
        self.assertEqual(self.run_cli(), 0)
        full = json.loads(self.report.read_bytes())
        self.assertNotIn("timing", full)
        self.assertEqual(len(full["frames"]), 4)

        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend"
        ) as factory:
            self.assertEqual(
                self.run_cli("--ocr-ms", "170", "--pocket-audio", str(self.audio)), 1
            )
            factory.assert_not_called()
        report = json.loads((self.audio / self.report.name).read_bytes())
        self.assertEqual(report["played"], full["played"])
        self.assertEqual(report["timing"]["late_utterances"], 1)
        self.assertEqual(report["timing"]["queue_margins_ms"], [-40])
        self.assertEqual(report["utterances_in_matching_queues"], 0)
        (failure,) = report["failures"]
        self.assertEqual(failure["queued"], failure["expected"])
        self.assertEqual(failure["late"], [{"frame": 2, "late_ms": 40}])
        self.assertIn("queued late", self.messages)
        self.assertIn("First mismatch at frame 4 (300 ms)", self.messages)
        self.assertIn("OCR for frame 2 was 40 ms late", self.messages)
        self.assertNotIn(full["played"][0], self.messages)

    def test_late_ocr_cannot_move_premature_speech_out_of_a_silent_window(self):
        self.record([1] * 6)
        spoken = "Beyond the hill, a bell rang."
        self.review((3, []), (6, [spoken]))
        self.assertEqual(self.run_cli("--ocr-ms", "170"), 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["played"], [spoken])
        early, missing = report["failures"]
        self.assertEqual(early["queued"], [spoken])
        self.assertEqual(early["late"], [{"frame": 2, "late_ms": 140}])
        self.assertEqual(missing["queued"], [])

    def test_paced_poll_uses_recorded_live_interval_and_checks_skipped_files(self):
        self.record([0, 0, 1, 1, 2, 2, 2], interval_ms=400)
        self.review((3, ["Beyond the hill, a bell rang."]), (7, ["Birds rose."]))
        self.assertEqual(self.run_cli("--ocr-ms", "0"), 0, self.messages)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["timing"]["live_interval_ms"], 400)
        self.assertEqual(report["timing"]["queue_margins_ms"], [0, 200])
        self.assertEqual([r["frame"] for r in report["frames"]], [1, 3, 5, 7])
        self.assertEqual(report["simulated_start_ms"], [200, 400])

        # This file is mentioned only by a frame the reader will never poll.
        session = json.loads(self.timeline.read_bytes())
        skipped = self.root / "frames" / "skipped.png"
        skipped.write_bytes(b"replaced")
        session["samples"][1]["path"] = "frames/skipped.png"
        self.timeline.write_text(json.dumps(session))
        doc = json.loads(self.expected.read_bytes())
        doc["timeline_sha256"] = sha256(self.timeline.read_bytes()).hexdigest()
        self.expected.write_text(json.dumps(doc))
        self.assertEqual(self.run_cli("--ocr-ms", "0"), 1)
        self.assertIn("checksum mismatch", self.messages)

    def test_a_page_rejected_after_focus_loss_cannot_confirm_a_marker(self):
        self.record([0, 0, 0], lost_after=1)
        self.review((2, []), (3, []))
        doc = json.loads(self.expected.read_bytes())
        doc["checkpoints"][0]["page_end"] = False
        self.expected.write_text(json.dumps(doc))
        self.assertEqual(self.run_cli("--ocr-ms", "75"), 1)
        report = json.loads(self.report.read_bytes())
        self.assertTrue(report["frames"][0]["focus_lost"])
        self.assertEqual(report["incorrect_page_markers"], 1)
        self.assertIsNone(report["failures"][0]["last_observed_frame"])

    def test_unobserved_marker_cannot_be_borrowed_from_the_previous_checkpoint(self):
        self.record([0, 0, 1, 1, 1, 1])
        self.review((1, []), (2, []), (6, ["Beyond the hill, a bell rang."]))
        doc = json.loads(self.expected.read_bytes())
        doc["checkpoints"][1]["page_end"] = False
        self.expected.write_text(json.dumps(doc))

        self.assertEqual(self.run_cli("--ocr-ms", "250"), 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["incorrect_page_markers"], 1)
        (failure,) = report["failures"]
        self.assertEqual(failure["frame"], 2)
        self.assertIsNone(failure["last_observed_frame"])
        self.assertIsNone(failure["page_end"])

    def test_marker_requires_a_completed_observation_even_on_a_silent_page(self):
        self.record([0] * 4)
        self.review((3, []), (4, []))
        doc = json.loads(self.expected.read_bytes())
        doc["checkpoints"][0]["page_end"] = False
        self.expected.write_text(json.dumps(doc))

        self.assertEqual(self.run_cli("--ocr-ms", "200"), 0)
        self.assertEqual(self.run_cli("--ocr-ms", "250"), 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["frames"][0]["ready_ms"], 250)
        self.assertEqual(report["timing"]["queue_margins_ms"], [])
        (failure,) = report["failures"]
        self.assertEqual(failure["at_ms"], 200)
        self.assertIsNone(failure["last_observed_frame"])
        self.assertIsNone(failure["page_end"])

    def test_paced_static_buffer_confirms_at_the_exact_idle_deadline(self):
        self.record([1] * 7, buffer_ids=[object()] * 7, start_ms=200, idle_flush_ms=400)
        self.review((4, []), (7, ["Beyond the hill, a bell rang."]))
        self.assertEqual(self.run_cli("--ocr-ms", "200"), 0)
        report = json.loads(self.report.read_bytes())
        (queued,) = [row for row in report["frames"] if row["queued"]]
        self.assertEqual(queued["captured_ms"], 600)
        self.assertEqual(report["simulated_start_ms"], [800])

    def test_measured_pacing_uses_the_worker_cache_and_the_capture_clock(self):
        self.record([1] * 8, buffer_ids=[object()] * 8, idle_flush_ms=300)
        self.review((5, []), (8, ["Beyond the hill, a bell rang."]))
        clock = 0.0
        detect = self.detect
        decode = WindowSample.image
        durations = iter((0.125, 0.375, 0.375))

        def slow_png(sample):
            nonlocal clock
            clock += 0.0625
            return decode(sample)

        def slow_detection(image, **options):
            nonlocal clock
            clock += next(durations)
            return detect(image, **options)

        with (
            patch("vntts.window_replay.runner.perf_counter", side_effect=lambda: clock),
            patch.object(WindowSample, "image", slow_png),
            patch.object(self, "detect", slow_detection),
        ):
            self.assertEqual(self.run_cli("--paced"), 1)
        self.worker.prepare.assert_called_once_with()
        self.assertEqual(self.worker.detect.call_count, 3)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["timing"]["ocr_ms"], "measured")
        frames = report["frames"]
        self.assertEqual([row["captured_ms"] for row in frames], [0, 125, 500])
        self.assertEqual([row["ready_ms"] for row in frames], [125, 500, 875])
        self.assertEqual([r["processing_ms"] for r in frames], [187.5, 437.5, 437.5])
        self.assertEqual(frames[1]["queued"], [])
        self.assertEqual(frames[2]["queued"], report["played"])
        self.assertEqual(report["simulated_start_ms"], [875])
        self.assertEqual(report["failures"][0]["late"][0]["late_ms"], 175)

    def test_paced_pocket_pass_reuses_both_clocks_and_waits_for_the_player(self):
        self.record(
            [1] * 6 + [2] * 8,
            buffer_ids=[object()] * 6 + [object()] * 8,
            idle_flush_ms=300,
        )
        self.review(
            (3, []), (6, ["Beyond the hill, a bell rang."]), (14, ["Birds rose."])
        )

        def play(prepared, *, playback_guard):
            with self.output.OutputStream(samplerate=1000) as stream:
                stream.write([0.25] * 1100)
            return PlaybackOutcome(PlaybackStatus.COMPLETED, 2)

        self.play = play
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend",
            self.pocket_backend,
        ):
            self.assertEqual(
                self.run_cli("--ocr-ms", "150", "--pocket-audio", str(self.audio)),
                0,
                self.messages,
            )
        report = json.loads((self.audio / self.report.name).read_bytes())
        self.assertEqual(report["simulated_start_ms"], [500, 1600])
        self.assertEqual(report["simulated_completion_ms"], [1600, 2700])
        clips = report["speech"]["clips"]
        self.assertEqual([clip["start_ms"] for clip in clips], [500, 1600])

    def test_page_recording_cannot_be_read_as_a_dialogue_crop(self):
        self.record([1])
        with redirect_stderr(StringIO()) as stderr:
            self.assertEqual(main(["--dialogue", str(self.root)]), 1)
        self.assertIn("Use --pages", stderr.getvalue())

    def test_pacing_requires_a_window_recording_and_nonnegative_ocr_time(self):
        self.record([0, 1])
        self.review((2, []))
        self.assertEqual(self.run_cli("--ocr-ms", "-1"), 1)
        self.worker.detect.assert_not_called()
        self.assertIn("negative", self.messages)
        with redirect_stderr(StringIO()):
            self.assertEqual(main([str(self.root), "--paced"]), 1)
            self.assertEqual(main([str(self.root), "--ocr-ms", "0"]), 1)

    def test_full_transcript_alone_cannot_hide_a_late_sentence(self):
        self.record([0, 0, 1])
        self.review((2, ["Beyond the hill, a bell rang."]), (3, []))
        self.assertEqual(self.run_cli(), 1)
        report = json.loads(self.report.read_bytes())
        self.assertFalse(report["successful"])
        missed, delayed = report["failures"]
        self.assertEqual(missed["expected"], delayed["queued"])
        self.assertEqual(missed["queued"], [])
        self.assertEqual(delayed["expected"], [])
        self.assertEqual(report["utterances_in_matching_queues"], 0)

    def test_silent_frame_still_checks_the_page_turn_marker(self):
        self.record([0, 0])
        self.review((2, []))
        doc = json.loads(self.expected.read_bytes())
        entry = doc["checkpoints"][0]
        entry["page_end"] = True
        self.expected.write_text(json.dumps(doc))
        self.assertEqual(self.run_cli(), 1)
        result = json.loads(self.report.read_bytes())
        self.assertEqual(result["checked_page_markers"], 1)
        self.assertEqual(result["incorrect_page_markers"], 1)
        (failure,) = result["failures"]
        self.assertEqual(failure["path"], "frames/000001.png")
        self.assertEqual(failure["queued"], [])
        self.assertFalse(failure["page_end"])
        entry["page_end"] = False
        self.expected.write_text(json.dumps(doc))
        self.assertEqual(self.run_cli(), 0)
        entry["page_end"] = "false"
        self.expected.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "page_end"):
            load_expectations(self.root, load_recording(self.root))

    def test_legacy_recording_confirms_ending_with_identical_pixels(self):
        self.record([1, 1])
        self.review((1, []), (2, ["Beyond the hill, a bell rang."]))
        settings_path = self.root / "settings.json"
        settings = json.loads(settings_path.read_bytes())
        del settings["live_idle_flush_ms"]
        del settings["live_interval_ms"]
        settings_bytes = json.dumps(settings).encode()
        settings_path.write_bytes(settings_bytes)
        timeline = json.loads(self.timeline.read_bytes())
        timeline["settings_sha256"] = sha256(settings_bytes).hexdigest()
        timeline_bytes = json.dumps(timeline).encode()
        self.timeline.write_bytes(timeline_bytes)
        expected = json.loads(self.expected.read_bytes())
        expected["timeline_sha256"] = sha256(timeline_bytes).hexdigest()
        self.expected.write_text(json.dumps(expected))

        self.assertEqual(load_recording(self.root).interval_seconds, 0.2)
        self.assertEqual(self.run_cli(), 0, self.messages)
        self.assertEqual(self.worker.detect.call_count, 1)

    def test_pocket_waits_for_a_new_buffer_even_when_pixels_match(self):
        first_buffer = object()
        self.record([1, 1, 1], buffer_ids=[first_buffer, first_buffer, object()])
        spoken = "Beyond the hill, a bell rang."
        self.review((2, []), (3, [spoken]))
        rendered = []

        def play(prepared, *, playback_guard):
            self.assertTrue(playback_guard())
            rendered.append(prepared.payload)
            with self.output.OutputStream(samplerate=1000) as stream:
                stream.write([0.25] * 25)
            return PlaybackOutcome(PlaybackStatus.COMPLETED, 2)

        self.play = play
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend",
            self.pocket_backend,
        ):
            self.assertEqual(
                self.run_cli("--pocket-audio", str(self.audio)), 0, self.messages
            )
        self.assertEqual(self.worker.detect.call_count, 1)
        self.assertEqual(rendered, [("Narrator", spoken)])
        report = json.loads((self.audio / self.report.name).read_bytes())
        self.assertEqual(
            [frame["queued"] for frame in report["frames"]], [[], [], [spoken]]
        )
        (clip,) = report["speech"]["clips"]
        self.assertEqual(clip["start_ms"], 200)

    def test_static_buffer_confirms_ending_after_recorded_idle_timeout(self):
        self.record([1] * 4, buffer_ids=[object()] * 4, idle_flush_ms=250)
        spoken = "Beyond the hill, a bell rang."
        self.review((3, []), (4, [spoken]))

        self.assertEqual(self.run_cli(), 0, self.messages)

        self.assertEqual(self.worker.detect.call_count, 1)
        report = json.loads(self.report.read_bytes())
        self.assertEqual(report["played"], [spoken])

    def test_recurring_frames_reuse_ocr_but_reach_the_reader_in_order(self):
        self.record([1, 1, 2, 1, 2, 3])
        self.review(
            (2, ["Beyond the hill, a bell rang."]),
            (3, ["Birds rose."]),
            (5, []),
            (6, ["The town woke."]),
        )
        with patch(
            "vntts.window_replay.recording.Image.open", wraps=Image.open
        ) as decode:
            self.assertEqual(self.run_cli("--playback-ms", "5000"), 0)
        self.assertEqual(decode.call_count, 3)
        self.assertEqual(self.worker.detect.call_count, 3)
        report = json.loads(self.report.read_bytes())
        frames = report["frames"]
        self.assertEqual([f["at_ms"] for f in frames], [0, 100, 200, 300, 400, 500])
        self.assertEqual(frames[3]["page"], frames[0]["page"])
        self.assertEqual(frames[4]["page"], frames[2]["page"])
        self.assertEqual(report["simulated_completion_ms"], [5100, 10100, 15100])

    def test_adjacent_and_returning_frames_still_check_the_png(self):
        self.record([1, 1, 2, 1])
        self.review((4, ["Beyond the hill, a bell rang.", "Birds rose."]))
        first = self.root / "frames" / "000001.png"
        payload = first.read_bytes()
        original = self.detect

        def replace_previous(image, **options):
            if image.getpixel((0, 0))[0] == replace_during:
                first.write_bytes(b"replaced")
            return original(image, **options)

        for replace_during in (1, 2):
            with (
                self.subTest(replace_during=replace_during),
                patch.object(self, "detect", replace_previous),
            ):
                first.write_bytes(payload)
                self.assertEqual(self.run_cli(), 1)
                self.assertEqual(self.worker.detect.call_count, replace_during)
                self.assertIn("checksum mismatch", self.messages)
                self.assertFalse(self.report.exists())

    def test_punctuation_differences_are_visible_even_in_explicit_words_mode(self):
        self.record([1, 1])
        self.review((2, ["Beyond the hill a bell rang?"]))
        self.assertEqual(self.run_cli(), 1)
        first = json.loads(self.report.read_bytes())
        self.assertEqual(first["matched_checkpoints"], 0)
        doc = json.loads(self.expected.read_bytes())
        self.expected.write_text(json.dumps(doc | {"comparison": "words"}))
        self.assertEqual(self.run_cli(), 0)
        second = json.loads(self.report.read_bytes())
        self.assertNotEqual(first["expected_sha256"], second["expected_sha256"])
        self.assertEqual(second["text_variations"], first["failures"])
        self.assertEqual(second["matched_checkpoints"], 1)
        self.assertIn("words comparison", self.messages)
        self.assertIn("1 text variation", self.messages)

    def test_replay_never_uses_unreviewed_or_embedded_recognition(self):
        self.record([0, 0])
        self.assertEqual(self.run_cli(), 1)
        self.worker.detect.assert_not_called()
        doc = json.loads(self.timeline.read_bytes())
        doc["samples"][0]["observed_text"] = "Read this instead."
        self.timeline.write_text(json.dumps(doc))
        self.expected.write_text(
            json.dumps(
                {
                    "timeline_sha256": sha256(self.timeline.read_bytes()).hexdigest(),
                    "checkpoints": [{"frame": 2, "say": ["Read this instead."]}],
                }
            )
        )
        self.assertEqual(self.run_cli(), 1)
        self.assertEqual(json.loads(self.report.read_bytes())["played"], [])

    def test_never_overwrite_an_input_with_a_report(self):
        self.record([2])
        self.review((1, []))
        for path in (self.timeline, self.expected, self.root / "frames/000001.png"):
            before = path.read_bytes()
            self.assertEqual(self.run_cli("--output", str(path)), 1)
            self.worker.detect.assert_not_called()
            self.assertEqual(path.read_bytes(), before)
