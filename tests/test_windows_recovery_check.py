import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from scripts import windows_recovery_check as check


class WindowsOCRCheckTest(unittest.TestCase):
    def test_only_qualifies_live_ocr_without_media_foundation(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, SystemRoot=temp),
            patch.object(check, "_fixture") as fixture,
            patch.object(check, "_ocr") as recognize,
            patch.object(check, "_record") as record,
        ):
            root = Path(temp)
            system = root / "System32"
            system.mkdir()
            for name in ("mfplat.dll", "mfreadwrite.dll"):
                dll = system / name
                dll.touch()
                report = {}
                check._check(root, ocr_only=True, report=report)
                self.assertEqual(report["status"], "skipped")
                fixture.assert_not_called()
                dll.unlink()

            fixture.return_value.__enter__.return_value = (Mock(pid=10), 123)
            report = {}
            check._check(root, ocr_only=True, report=report)
            fixture.assert_called_once_with(root, sound=False)
            recognize.assert_called_once_with(10, 123, report)
            record.assert_not_called()
            self.assertTrue(report["without_media_foundation"])
            self.assertEqual(report["status"], "passed")


class WindowsRecoveryCheckTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.report = {"interrupted_pid": 25, "replacement_pid": 26}
        self.write("rust-25/session.json", {"peak": 0.1})
        self.write(
            "window/session.json",
            {
                "stop_reason": "target_closed",
                "capture_stopped_monotonic_s": 11.0,
                "video_frames": 4,
            },
        )
        self.analysis = {
            "qualification": "unqualified",
            "clips": [
                {
                    "status": "correlated",
                    "capture": "rust-26",
                    "candidate_onset_monotonic": 10.2,
                    "candidate_dispatch_to_onset_ms": 121.5,
                    "correlation": 0.99,
                    "source_sha256": "a" * 64,
                }
            ],
        }
        self.write("analysis.json", self.analysis)
        self.track("game-audio", check.SIGNAL_HZ)
        self.track("rust-26", 640)
        (self.root / "window/game.jsonl").write_text(
            "".join(
                json.dumps({"written": True, "pts_s": 10 + i / 4}) + "\n"
                for i in range(4)
            ),
            encoding="utf-8",
        )
        self.decode = self.enterContext(
            patch.object(check, "_decode", return_value=(23, 22 / 30))
        )

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def track(self, name, frequency, *, silent_tail=False):
        rate = 48000
        frames = rate * 3
        self.write(
            f"{name}/session.json",
            {
                "status": "captured_unqualified",
                "errors": [],
                "sample_rate": rate,
                "channels": 2,
                "frames": frames,
                "peak": 0.1,
                "mechanism": "WASAPI ActivateAudioInterfaceAsync process loopback",
            },
        )
        track = self.root / name
        wave = 0.1 * np.sin(2 * np.pi * frequency * np.arange(frames) / rate)
        if silent_tail:
            wave[rate:] = 0
        sf.write(
            track / "process.caf", np.column_stack((wave, wave)), rate, subtype="FLOAT"
        )
        with (track / "audio.jsonl").open("w", encoding="utf-8") as file:
            for i in range(300):
                print(
                    json.dumps(
                        dict(
                            kind="audio",
                            monotonic_s=10 + i / 100,
                            flags=0,
                            file_frame_start=i * 480,
                            frame_count=480,
                            sample_time=0,
                            qpc_100ns=100_000_000 + i * 100_000,
                        )
                    ),
                    file=file,
                )

    def test_interrupted_session_can_still_verify_replacement_and_tails(self):
        check._verify(self.root, self.report)
        self.assertEqual(self.report["speech_recovery"], "passed")
        self.assertEqual(self.report["dispatch_to_onset_ms"], 121.5)
        self.assertEqual(self.report["window_recovery"], "passed")

    def test_lost_or_wrong_track_after_closure_is_not_success(self):
        for name, frequency, silent in (
            ("rust-26", 640, True),
            ("game-audio", 640, False),
        ):
            with self.subTest(name=name):
                self.track("rust-26", 640)
                self.track(name, frequency, silent_tail=silent)
                with self.assertRaisesRegex(RuntimeError, "signal"):
                    check._verify(self.root, self.report)
                self.assertNotIn("window_recovery", self.report)

    def test_truncated_video_preserves_independent_speech_result(self):
        self.decode.return_value = (4, 0.1)
        with self.assertRaisesRegex(RuntimeError, "MP4"):
            check._verify(self.root, self.report)
        self.assertEqual(self.report["speech_recovery"], "passed")
        self.assertNotIn("window_recovery", self.report)

    def test_silent_packets_late_in_the_window_process_track_are_detected(self):
        path = self.root / "game-audio/process.caf"
        pcm, rate = sf.read(path)
        pcm[2 * rate : 2 * rate + rate // 4] = 0
        sf.write(path, pcm, rate, subtype="FLOAT")
        with self.assertRaisesRegex(RuntimeError, "test signal"):
            check._verify(self.root, self.report)

    def test_unqualified_match_is_not_verified(self):
        self.analysis["clips"][0]["status"] = "review-required"
        self.write("analysis.json", self.analysis)
        with self.assertRaisesRegex(RuntimeError, "replacement phrase"):
            check._verify(self.root, self.report)
        self.assertNotIn("speech_recovery", self.report)
