import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import numpy as np
from PIL import Image, ImageDraw

from tests.ocr.native_fixtures import requires_native_tesseract
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.live_replay import main
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult
from vntts.window_replay import recognition
from vntts.window_replay.recording import (
    DialogueSettings,
    WindowRecorder,
    load_expectations,
    load_recording,
)


def line(speaker, text):
    return {"speaker": speaker, "text": text}


class NativeDialogueReplayTest(unittest.TestCase):
    @requires_native_tesseract
    def test_bundled_screenshots_reach_the_queue_with_their_speakers(self):
        samples = Path(__file__).resolve().parents[1] / "samples"
        expected = json.loads((samples / "ocr-expected.json").read_bytes())
        root = Path(self.enterContext(TemporaryDirectory())) / "recording"
        crop = DialogRegion(0, 0.68, 1, 0.24)
        recorder = WindowRecorder(
            root,
            region=crop,
            minimum=60,
            max_bytes=8 * 1024**2,
            interval_ms=200,
            idle_flush_ms=400,
            dialogue=DialogueSettings(None, "eng", 2, 20, True),
        )
        for name, start in (("01.jpeg", 0), ("02.png", 1200)):
            with Image.open(samples / name) as full:
                image = crop.crop(full).convert("RGB")
            for elapsed in range(0, 1000, 200):
                self.assertTrue(recorder.append(image, start + elapsed))
        recorder.finish()
        review = root / "expected.json"
        plan = json.loads(review.read_bytes())
        plan["checkpoints"] = [
            {"frame": 2, "say": []},
            {"frame": 5, "say": [expected["01.jpeg"]]},
            {"frame": 7, "say": []},
            {"frame": 10, "say": [expected["02.png"]]},
        ]
        review.write_text(json.dumps(plan))
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
            status = main(
                ["--dialogue", str(root), "--ocr-ms", "80", "--playback-ms", "3000"]
            )
        report = json.loads((root / "replay-report.json").read_bytes())
        self.assertEqual(status, 0, (errors.getvalue(), report["failures"]))
        self.assertEqual(report["played"], [expected["01.jpeg"], expected["02.png"]])
        self.assertEqual(report["simulated_start_ms"], [480, 3480])


class DialogueReplayTest(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.root = directory / "recording"
        self.audio = directory / "speech"
        self.expected = self.root / "expected.json"
        self.report = self.root / "replay-report.json"
        self.settings = DialogueSettings(
            OCRRegions(DialogRegion(0, 0, 0.4, 0.25), DialogRegion(0, 0.3, 1, 0.7)),
            "eng",
            2,
            20,
            True,
        )
        self.results = {
            0: ("Narrator", "", 0),
            1: ("Ada", "Good", 90),
            2: ("Ada", "Good morning.", 90),
            3: ("Ben", "Welcome home!", 95),
            4: ("Someone", "Unclear.", 31),
            5: ("Ada", "Good morning. Come inside.", 94),
            6: ("Narrator", "...", 96),
        }
        self.sparse = self.enterContext(
            patch.object(recognition, "local_sparse_model", return_value=None)
        )
        self.open_ocr = self.enterContext(patch.object(recognition, "PersistentOCR"))
        self.worker = self.open_ocr.return_value
        self.worker.recognize.side_effect = self.recognize
        self.open_scene = self.enterContext(
            patch.object(recognition, "TextDetectionWorker", side_effect=AssertionError)
        )
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))

    def recognize(self, image, **options):
        speaker, text, confidence = self.results[image.getpixel((0, 0))[0]]
        return OCRResult(speaker, text, confidence, "test", 1, processed_image=image)

    def record(
        self,
        values,
        *windows,
        comparison="exact",
        step=200,
        lost_after=None,
        times=None,
    ):
        recorder = WindowRecorder(
            self.root,
            region=DialogRegion(0, 0.65, 1, 0.35),
            minimum=70,
            max_bytes=1024**2,
            interval_ms=200,
            idle_flush_ms=400,
            dialogue=self.settings,
        )
        for index, value in enumerate(values):
            image = Image.new("RGB", (192, 68), (value, 15, 15))
            ImageDraw.Draw(image).text((5, 28), self.results[value][1], fill="white")
            at = times[index] if times is not None else index * step
            self.assertTrue(recorder.append(image, at))
            if index + 1 == lost_after:
                self.assertTrue(recorder.mark_unfocused(at + 50))
        recorder.finish()
        document = json.loads(self.expected.read_bytes())
        document["comparison"] = comparison
        if windows:
            document["checkpoints"] = [
                {"frame": end, "say": phrases} for end, phrases in windows
            ]
        self.expected.write_text(json.dumps(document))

    def replay(self, *args, status=0):
        self.assertEqual(
            main(["--dialogue", str(self.root), *args]), status, self.stderr.getvalue()
        )
        report = (
            self.audio / self.report.name if "--pocket-audio" in args else self.report
        )
        return json.loads(report.read_bytes())

    def test_partial_text_and_uncertainty_never_enter_a_backed_up_queue(self):
        ada = line("Ada", "Good morning.")
        ben = line("Ben", "Welcome home!")
        self.record(
            [0, 1, 2, 2, 2, 4, 3, 3, 3, 3, 3],
            (4, []),
            (5, [ada]),
            (6, []),
            (11, [ben]),
        )
        report = self.replay("--playback-ms", "5000")
        self.assertEqual(report["played"], [ada, ben])
        self.assertEqual(report["simulated_completion_ms"], [5800, 10800])
        self.assertEqual(report["simulated_playback"]["start_margins_ms"], [0, -3800])
        self.assertEqual(report["simulated_playback"]["late_starts"], 1)
        self.assertNotIn("timing", report)
        self.assertEqual(report["frames"][4]["queued"], [ada])
        self.assertTrue(report["frames"][5]["uncertain"])
        self.assertEqual(report["frames"][5]["ocr"], ["Unclear."])
        self.assertFalse(report["frames"][0]["uncertain"])
        self.assertNotIn("page_end", report["frames"][0])
        self.assertIn("Dialogue replay passed", self.stdout.getvalue())
        self.worker.close.assert_called_once()
        self.open_scene.assert_not_called()

    def test_new_words_after_a_stable_line_do_not_repeat_the_opening(self):
        self.record(
            [2, 2, 2, 5, 5, 5, 5],
            (3, [line("Ada", "Good morning.")]),
            (7, [line("Ada", "Come inside.")]),
        )
        self.replay()

    def test_words_tolerates_text_case_and_punctuation_but_never_a_wrong_speaker(self):
        self.record([2] * 4, (4, [line("Ben", "good morning")]), comparison="words")
        with patch(
            "vntts.window_replay.speech.create_pocket_worker_backend"
        ) as factory:
            report = self.replay("--pocket-audio", str(self.audio), status=1)
        factory.assert_not_called()
        self.assertEqual(
            report["failures"][0]["queued"], [line("Ada", "Good morning.")]
        )
        self.assertEqual(report["text_variations"], [])
        self.assertNotIn("simulated_playback", report)
        self.assertNotIn("page_end", report["failures"][0])
        self.assertIn("First mismatch at frame 4", self.stderr.getvalue())
        self.assertEqual({p.name for p in self.audio.iterdir()}, {self.report.name})

        doc = json.loads(self.expected.read_bytes())
        doc["checkpoints"][0]["say"][0]["speaker"] = "Ada"
        self.expected.write_text(json.dumps(doc))
        report = self.replay()
        self.assertEqual(len(report["text_variations"]), 1)

    def test_latency_uses_the_recorded_idle_deadline_without_a_synthetic_tail(self):
        self.record([2, 2, 2], (3, [line("Ada", "Good morning.")]))
        report = self.replay("--ocr-ms", "50", status=1)
        (failure,) = report["failures"]
        self.assertEqual(failure["late"], [{"frame": 3, "late_ms": 50}])
        self.assertEqual(report["timing"]["queue_margins_ms"], [-50])
        self.assertEqual(report["simulated_start_ms"], [450])
        report = self.replay("--ocr-ms", "500", status=1)
        self.assertEqual(report["played"], [])
        self.assertEqual(report["timing"]["skipped_frames"], 2)

    def test_paced_uses_the_native_worker_with_calibration_and_recorded_stability(self):
        self.settings = replace(
            self.settings,
            language="fra",
            stability_frames=3,
            complete_dialogue_only=False,
        )
        self.record([2] * 5, (2, []), (5, [line("Ada", "Good morning.")]))
        with patch("vntts.window_replay.runner.perf_counter", return_value=42):
            report = self.replay("--paced", "--timeout", "11")
        self.sparse.assert_called_once_with("fra")
        self.worker.probe.assert_called_once_with("fra", None, timeout=11)
        options = self.worker.recognize.call_args.kwargs
        self.assertEqual(
            options,
            {
                "language": "fra",
                "ocr_regions": self.settings.regions,
                "minimum_confidence": 70,
                "layout_resolved": True,
                "timeout": 11,
            },
        )
        self.assertEqual(report["simulated_start_ms"], [400])
        self.assertEqual(report["timing"]["skipped_frames"], 1)
        self.worker.close.assert_called_once()
        self.assertEqual(self.worker.recognize.call_count, len(report["frames"]))

    def test_focus_loss_before_ocr_returns_defers_speech_past_the_deadline(self):
        self.record([2] * 4, (4, [line("Ada", "Good morning.")]), lost_after=3)
        report = self.replay("--ocr-ms", "100", status=1)
        rejected = report["frames"][2]
        self.assertTrue(rejected["focus_lost"])
        self.assertEqual(rejected["ready_ms"], 500)
        self.assertEqual(rejected["queued"], [])
        self.assertEqual(report["timing"]["queue_margins_ms"], [-100])
        self.assertEqual(report["simulated_start_ms"], [700])

    def test_focus_probes_do_not_submit_the_last_crop_through_a_capture_gap(self):
        self.record(
            [2] * 7,
            (3, []),
            (7, [line("Ada", "Good morning.")]),
            lost_after=3,
            times=[0, 200, 400, 1200, 1400, 1600, 1800],
        )
        report = self.replay("--ocr-ms", "100")
        self.assertEqual(
            [f["captured_ms"] for f in report["frames"]], [0, 200, 400, 1600, 1800]
        )
        self.assertEqual(report["simulated_start_ms"], [1700])

    def test_blank_pixels_cannot_admit_an_ocr_hallucination(self):
        self.record([0] * 4, (4, []))
        self.results[0] = ("Ada", "Good morning.", 99)
        report = self.replay()
        self.assertEqual(report["played"], [])
        self.assertFalse(any(f["visible"] for f in report["frames"]))
        self.assertEqual(report["frames"][0]["ocr"], ["Good morning."])

    def test_dialogue_validates_external_calibration_before_spawning_ocr(self):
        self.record([2])
        path = self.root / "settings.json"
        timeline = self.root / "timeline.json"
        settings = json.loads(path.read_bytes())
        doc = json.loads(timeline.read_bytes())
        for key, invalid in (
            ("scene_region", settings["dialogue_region"]),
            ("ocr_regions", False),
            ("ocr_language", ""),
            ("live_stability_frames", 1),
            ("live_stability_frames", 10**30),
            ("live_min_chunk_characters", False),
            ("complete_dialogue_only", "true"),
        ):
            with self.subTest(key=key):
                data = json.dumps(settings | {key: invalid}).encode()
                path.write_bytes(data)
                doc["settings_sha256"] = sha256(data).hexdigest()
                timeline.write_text(json.dumps(doc))
                with self.assertRaises(ValueError):
                    load_recording(self.root)

    def test_native_failure_closes_the_worker_without_publishing_a_report(self):
        self.record([2], (1, []))
        self.worker.recognize.side_effect = TimeoutError("OCR timeout")
        self.assertEqual(main(["--dialogue", str(self.root)]), 1)
        self.assertIn("OCR timeout", self.stderr.getvalue())
        self.worker.close.assert_called_once()
        self.assertFalse(self.report.exists())

    def test_empty_and_symbol_only_windows_must_remain_silent(self):
        self.settings = replace(self.settings, regions=None)
        self.record([0] * 3 + [6] * 5, (3, []), (8, []))
        report = self.replay()
        self.assertEqual(report["played"], [])
        self.assertIsNone(self.worker.recognize.call_args.kwargs["ocr_regions"])

    def test_rejects_mismatched_modes_and_unreviewed_or_unattributed_speech(self):
        self.record([2])
        for incompatible in (["--pages"], ["--audio-source-policy", "live-tts-only"]):
            with self.subTest(options=incompatible), self.assertRaises(SystemExit):
                main(["--dialogue", *incompatible, str(self.root)])
        self.assertEqual(main(["--pages", str(self.root)]), 1)
        self.assertIn("Use --dialogue", self.stderr.getvalue())
        self.assertEqual(main(["--dialogue", str(self.root)]), 1)
        self.open_ocr.assert_not_called()
        recording = load_recording(self.root)
        doc = json.loads(self.expected.read_bytes())
        for say in (["Good morning."], [line("", "Hello")], [line("Ada", "")]):
            doc["checkpoints"][0]["say"] = say
            self.expected.write_text(json.dumps(doc))
            with self.subTest(say=say), self.assertRaisesRegex(ValueError, "speaker"):
                load_expectations(self.root, recording)
        doc["checkpoints"] = [{"frame": 1, "say": [], "page_end": False}]
        self.expected.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "page_end"):
            load_expectations(self.root, recording)

    def test_pocket_pass_reuses_observations_and_preserves_character_order(self):
        self.record(
            [2] * 5 + [3] * 7,
            (5, [line("Ada", "Good morning.")]),
            (12, [line("Ben", "Welcome home!")]),
            lost_after=3,
        )

        def backend(registry, **options):
            self.worker.close.assert_called_once()
            self.assertFalse(options["allow_download"])
            self.backend = Mock(
                model_name=options["model_name"], narrator_reference="alba"
            )
            self.backend.name = "pocket-tts"
            self.backend.prepare_playback.side_effect = lambda speaker, text: (
                PreparedPlayback((speaker, text), None, None, None, "pocket-tts")
            )

            def play(prepared, *, playback_guard):
                self.assertTrue(playback_guard())
                options["audio_output"].play(np.full(2400, 0.25), 1000, latency="low")
                return PlaybackOutcome(PlaybackStatus.COMPLETED, 2.5)

            self.backend.play_prepared.side_effect = play
            return self.backend

        with patch("vntts.window_replay.speech.create_pocket_worker_backend", backend):
            report = self.replay("--ocr-ms", "100", "--pocket-audio", str(self.audio))

        self.assertEqual(
            self.backend.prepare_playback.call_args_list,
            [call("Ada", "Good morning."), call("Ben", "Welcome home!")],
        )
        self.assertEqual(self.worker.recognize.call_count, len(report["frames"]))
        self.assertEqual(report["simulated_completion_ms"], [3100, 5500])
        self.assertEqual(report["timing"]["late_utterances"], 0)
        self.assertEqual(
            report["simulated_playback"],
            {
                "wait_ms": [0, 1000],
                "start_margins_ms": [100, -900],
                "late_starts": 1,
            },
        )
        self.assertIn("waited up to 1000 ms", self.stdout.getvalue())
        self.backend.shutdown.assert_called_once()
