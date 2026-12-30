import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from scripts import windows_recovery_check as check


class WindowsCheckLauncherTest(unittest.TestCase):
    def test_one_archive_contains_revision_and_evidence_on_success_and_failure(self):
        for result, code in (("passed", 0), ("failed", 1)):
            with (
                self.subTest(result=result),
                tempfile.TemporaryDirectory() as temp,
                patch.object(check, "ROOT", Path(temp)),
                patch.object(check.sys, "platform", "win32"),
                patch.object(check.platform, "version", return_value="10"),
                patch.object(
                    check, "collect_build_identity", return_value={"git_commit": "abc"}
                ),
                patch.object(check, "_fixture") as fixture,
                patch.object(check.subprocess, "Popen") as reveal,
                patch("builtins.print"),
            ):
                fixture.return_value.__enter__.return_value = (object(), 123)

                def record(output, process, hwnd, report):
                    (output / "evidence.log").write_text("captured")
                    if code:
                        raise RuntimeError("no sound")

                with patch.object(check, "_record", record):
                    self.assertEqual(check.main(), code)
                (archive,) = (Path(temp) / "logs").glob("*.zip")
                if code:
                    reveal.assert_called_once_with(
                        ["explorer.exe", "/select,", str(archive)]
                    )
                else:
                    reveal.assert_not_called()
                with ZipFile(archive) as bundle:
                    summary = json.loads(bundle.read("summary.json"))
                    self.assertEqual(summary["git_commit"], "abc")
                    self.assertEqual(summary["status"], result)
                    self.assertEqual(bundle.read("evidence.log"), b"captured")
                    if code:
                        self.assertIn("no sound", summary["error"])

    @unittest.skipUnless(sys.platform == "win32", "Requires cmd.exe")
    def test_double_click_uses_the_built_checkout_without_prompting(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source tree"
            for name in (
                "native/audio-worker/target/release/vntts-audio-worker.exe",
                "native/capture-worker/windows/target/release/vntts-capture-worker.exe",
            ):
                worker = root / name
                worker.parent.mkdir(parents=True)
                worker.touch()
            (root / "check.cmd").write_bytes((check.ROOT / "check.cmd").read_bytes())
            (root / "scripts").mkdir()
            (root / "scripts/__init__.py").touch()
            (root / "scripts/windows_recovery_check.py").write_text(
                "from pathlib import Path\nPath('ran').touch()\n"
            )
            subprocess.run(
                [sys.executable, "-m", "venv", "--without-pip", ".venv"],
                cwd=root,
                check=True,
            )
            result = subprocess.run(
                ["cmd.exe", "/d", "/c", "call", "source tree\\check.cmd"],
                cwd=temp,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, (result.stdout, result.stderr))
            self.assertTrue((root / "ran").is_file())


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
                    "matched_source_seconds": 2.6,
                    "energetic_windows": [
                        {"source_seconds": 0.2, "offset_ms": 0.0},
                        {"source_seconds": 2.4, "offset_ms": 0.0},
                    ],
                    "source_sha256": "a" * 64,
                }
            ],
        }
        self.write("analysis.json", self.analysis)
        self.tone()
        (self.root / "window/game.jsonl").write_text(
            "".join(
                json.dumps({"written": True, "pts_s": 10 + i / 4}) + "\n"
                for i in range(4)
            ),
            encoding="utf-8",
        )
        self.decode = self.enterContext(
            patch.object(check, "decode_video", return_value=(23, 22 / 30))
        )

    def write(self, name, data):
        path = self.root / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def tone(self, frequency=check.SIGNAL_HZ, *, gap_at=()):
        rate = 48000
        frames = rate * 3
        self.write(
            "game-audio/session.json",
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
        track = self.root / "game-audio"
        wave = 0.1 * np.sin(2 * np.pi * frequency * np.arange(frames) / rate)
        sf.write(
            track / "process.caf", np.column_stack((wave, wave)), rate, subtype="FLOAT"
        )
        with (track / "audio.jsonl").open("w", encoding="utf-8") as file:
            qpc = 100_000_000
            for i in range(300):
                if i in gap_at:
                    qpc += 120_001
                print(
                    json.dumps(
                        dict(
                            kind="audio",
                            monotonic_s=qpc / 10_000_000,
                            flags=0,
                            file_frame_start=i * 480,
                            frame_count=480,
                            sample_time=0,
                            qpc_100ns=qpc,
                        )
                    ),
                    file=file,
                )
                qpc += 100_000

    def test_interrupted_session_can_still_verify_replacement_and_tails(self):
        check._verify(self.root, self.report)
        self.assertEqual(self.report["speech_recovery"], "passed")
        self.assertEqual(self.report["dispatch_to_onset_ms"], 121.5)
        self.assertEqual(self.report["window_recovery"], "passed")

    def test_unrelated_clock_steps_outside_the_phrase_do_not_fail_recovery(self):
        self.tone(gap_at=(8, 290))
        check._verify(self.root, self.report)
        self.assertAlmostEqual(self.report["speech_after_close_seconds"], 1.8)
        self.assertEqual(self.report["window_recovery"], "passed")

    def test_gap_at_closure_or_later_in_the_phrase_fails_recovery(self):
        for frame in (100, 220):
            with self.subTest(frame=frame):
                self.tone(gap_at=(frame,))
                with self.assertRaisesRegex(RuntimeError, "did not cover"):
                    check._verify(self.root, self.report)
                self.assertNotIn("window_recovery", self.report)

    def test_speech_must_match_on_both_sides_of_closure(self):
        clip = self.analysis["clips"][0]
        for match in clip["energetic_windows"]:
            with self.subTest(match=match):
                clip["energetic_windows"] = [match]
                self.write("analysis.json", self.analysis)
                with self.assertRaisesRegex(RuntimeError, "speech signal"):
                    check._verify(self.root, self.report)
                self.assertNotIn("window_recovery", self.report)

    def test_wrong_window_signal_is_not_success(self):
        self.tone(640)
        with self.assertRaisesRegex(RuntimeError, "test signal"):
            check._verify(self.root, self.report)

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
