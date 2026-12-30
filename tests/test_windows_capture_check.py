import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import ImageOps, ImageQt
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from scripts import windows_capture_check
from scripts.wgc import live, probe
from scripts.wgc.live import Fixture, _PulseOutput
from scripts.wgc.pattern import STAGES, paint, read_stage
from scripts.wgc.replay import verify_recording
from scripts.wgc.video import verify_coverage
from tests.wgc_fixtures import (
    QPC_START,
    QPC_TICKS_PER_SECOND,
    RATE,
    write_process_audio,
)
from vntts.capture.native import NativeFrame


def chart(stage):
    image = QImage(*stage.size, QImage.Format.Format_RGB32)
    with QPainter(image) as painter:
        paint(painter, stage)
    return ImageQt.fromqimage(image).convert("RGB")


class FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        cls.app = QApplication.instance() or QApplication([])
        cls.images = [chart(stage) for stage in STAGES]


class PollingTest(FixtureTest):
    backend = "windows_graphics_capture"

    def setUp(self):
        self.time = 0.0
        self.sequence = 0
        self.epoch = 1
        self.freeze_layout = False
        self.frame = None
        self.stuck_at = None
        self.enterContext(patch.object(probe, "monotonic", lambda: self.time))
        self.enterContext(patch.object(probe, "sleep", self.advance))

    def advance(self, seconds):
        self.time += seconds

    def show(self, stage):
        # A previous publication can be returned until the new paint arrives.
        self.pending = stage
        self.ready_at = self.time if self.frame is None else self.time + 0.05
        return stage.size

    def capture(self, *, timeout_ms):
        self.advance(0.02)
        if (
            self.pending
            and self.time >= self.ready_at
            and self.pending.number != self.stuck_at
        ):
            stage = self.pending
            self.pending = None
            image = ImageOps.expand(self.images[stage.number], 5, "magenta")
            # The consumer need not see all producer publications.
            self.sequence += 3
            if (
                self.frame
                and self.frame.content_rect[2:] != stage.size
                and not self.freeze_layout
            ):
                self.epoch += 1
            self.frame = NativeFrame(
                self.backend,
                "selected_window",
                "test",
                11,
                42,
                image.width,
                image.height,
                image.width * 4,
                "BGRA8",
                (5, 5, *stage.size),
                (0, 0, *image.size),
                self.sequence,
                100 + self.time,
                101 + self.time,
                self.epoch,
                image.tobytes("raw", "BGRX"),
            )
        return self.frame

    def test_idle_caches_and_skipped_publications_do_not_hide_changes(self):
        fast, paced = probe.poll_window(self, self.show)
        self.assertEqual((fast["interval_ms"], paced["interval_ms"]), (0, 250))
        for result in (fast, paced):
            self.assertGreater(result["static"]["repeated_sequence"]["count"], 0)
            self.assertGreater(result["changing"]["publications_between_polls"], 0)
            self.assertEqual(len(result["changing"]["marker_delays_ms"]), 11)
        self.assertLess(max(fast["changing"]["marker_delays_ms"]), 250)
        self.assertGreaterEqual(min(paced["changing"]["marker_delays_ms"]), 250)

    def test_stalled_frame_after_resize_has_a_single_deadline(self):
        self.stuck_at = 3
        with self.assertRaisesRegex(TimeoutError, "marker 3"):
            probe.poll_window(self, self.show)
        self.assertLess(self.time, 3)

    def test_fresh_sequence_but_stale_ui_scale_fails(self):
        self.images = list(self.images)
        self.images[6] = chart(replace(STAGES[6], scale=1.0))
        with self.assertRaisesRegex(ValueError, "scale"):
            probe.poll_window(self, self.show)

    def test_resize_without_a_fresh_layout_fails_even_when_pixels_change(self):
        self.freeze_layout = True
        with self.assertRaisesRegex(ValueError, "layout"):
            probe.poll_window(self, self.show)


class FixtureWindowTest(FixtureTest):
    def test_worker_sees_only_painted_stages_and_cannot_reopen_after_close(self):
        window = Fixture()
        window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        window.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.addCleanup(window.close)
        window.show()
        with ThreadPoolExecutor(max_workers=1) as pool:
            for index in (0, 3, 6, 9):
                stage = STAGES[index]
                loop = QEventLoop()
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                timer.start(4000)
                future = pool.submit(window.present, stage)
                future.add_done_callback(lambda _, loop=loop: loop.quit())
                loop.exec()
                timer.stop()
                actual = window.grab().toImage()
                self.assertEqual(
                    future.result(timeout=0), (actual.width(), actual.height())
                )
                self.assertEqual(read_stage(ImageQt.fromqimage(actual)), stage)
            window.close()
            with self.assertRaises(InterruptedError):
                pool.submit(window.present, STAGES[0]).result(timeout=1)


class RecordingLifecycleTest(unittest.TestCase):
    def test_close_before_readiness_stops_the_recorder_without_showing_a_flash(self):
        closed, stopped = Event(), Event()
        shown = []

        def wait_for_stop():
            closed.set()
            if recorder.cancelled.wait(2):
                stopped.set()

        device = SimpleNamespace(
            query_devices=lambda **_: {
                "default_samplerate": RATE,
                "max_output_channels": 2,
            },
            OutputStream=lambda **_: nullcontext(),
        )
        recorder = SimpleNamespace(
            ready_monotonic=None, cancelled=Event(), run=wait_for_stop
        )
        with (
            patch.dict(sys.modules, sounddevice=device),
            patch.object(live, "NativeDiagnosticRecording", return_value=recorder),
            patch.object(live, "process_executable", return_value="fixture"),
            self.assertRaisesRegex(InterruptedError, "window was closed"),
        ):
            live._record(Path(), {"pid": 42}, shown.append, closed)
        self.assertEqual(shown, [STAGES[0]])
        self.assertTrue(stopped.is_set())

    @unittest.skipUnless(sys.platform == "win32", "Requires Windows Job Objects")
    def test_supervised_child_rejects_offscreen_before_opening_any_device(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"),
            redirect_stdout(StringIO()),
        ):
            root = Path(temp) / "capture results"
            code = windows_capture_check.main(["--live", "--output", str(root)])
            self.assertEqual(code, 1)
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            self.assertIn("interactive Windows desktop", report["error"])
            self.assertFalse((root / "window").exists())
            self.assertFalse((root / "game-audio").exists())


class SavedWindowTest(FixtureTest):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.window, self.audio = self.root / "window", self.root / "game-audio"
        self.window.mkdir()
        self.audio.mkdir()
        self.journal = self.window / "game.jsonl"
        self.pts = QPC_START / QPC_TICKS_PER_SECOND + 0.3
        self.stimulus = {
            "window_id": 11,
            "pid": 42,
            "painted_s": [800 + i * 0.4 for i in range(12)],
        }
        self.metadata = {
            "status": "succeeded",
            "native_status": "succeeded",
            "errors": [],
            "mechanism": "Windows Graphics Capture selected HWND",
            "scope": "selected_window",
            "target": {"pid": 42, "creation_time": 87},
            "game_window_id": 11,
            "stop_reason": "requested_stop",
            "global_fallback": False,
            "microphone": False,
            "video_size": [480, 270],
            "video_frames": 13,
            "video_drops": 0,
        }
        self.rows = [
            {
                "kind": "video",
                "written": True,
                "pts_s": self.pts + min(i * 0.4, 143 / 30),
                "frame_sequence": i + 1,
                "dropped_since_previous": 0,
                "width": 480,
                "height": 270,
                "source_width": 480,
                "source_height": 360 if 3 <= i < 9 else 270,
            }
            for i in range(13)
        ]
        self.rows.append({"kind": "finished", "video_frames": 13, "video_drops": 0})

    def save(self):
        (self.root / "stimulus.json").write_text(json.dumps(self.stimulus))
        (self.window / "session.json").write_text(json.dumps(self.metadata))
        self.journal.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        self.tones([0.03] * 4)

    def video(self, *, missing=None):
        writer = cv2.VideoWriter(
            str(self.window / "game.mp4"),
            cv2.CAP_FFMPEG,
            cv2.VideoWriter_fourcc(*"mp4v"),
            30,
            (480, 270),
        )
        try:
            self.assertTrue(writer.isOpened())
            for i in range(12):
                source = self.images[i - 1 if i == missing else i]
                fitted = ImageOps.pad(source, (480, 270), color="black")
                bgr = cv2.cvtColor(np.asarray(fitted), cv2.COLOR_RGB2BGR)
                for _ in range(12):
                    writer.write(bgr)
        finally:
            writer.release()

    def tones(self, shifts):
        pcm = np.zeros((6 * RATE, 2), dtype="float32")
        player = _PulseOutput(RATE)
        # Deliberately different origins for the video and the audio files.
        for offset, delay in zip((0.4, 1.6, 2.8, 4.0), shifts, strict=False):
            first = round((0.3 + offset + delay) * RATE)
            player.trigger.set()
            for start in range(first, first + RATE // 5, 512):
                player.fill(pcm[start : start + 512], 512, None, None)
        write_process_audio(self.audio, pcm)

    def test_replay_reads_the_actual_mp4_and_caf_without_a_capture_device(self):
        self.save()
        self.video()
        output = StringIO()
        with redirect_stdout(output):
            result = windows_capture_check.main(["--replay", str(self.root)])
        self.assertEqual(result, 0, output.getvalue())
        report = json.loads(output.getvalue())["recording"]
        self.assertEqual(report["recorded_frames"], 13)
        self.assertEqual(report["decoded_frames"], 144)
        for offset in report["audio_minus_video_ms"]:
            self.assertAlmostEqual(offset, 30, delta=1)

    def test_dropped_first_or_middle_publication_fails_even_with_zero_reported_drops(
        self,
    ):
        for i in (0, 6):
            with self.subTest(i=i):
                self.rows[i]["frame_sequence"] += 1
                self.save()
                with self.assertRaisesRegex(ValueError, "frame loss"):
                    verify_recording(self.root)
                self.rows[i]["frame_sequence"] -= 1

    def test_frozen_pixels_fail_even_with_continuous_sequences_and_correct_span(self):
        self.save()
        self.video(missing=6)
        with self.assertRaisesRegex(ValueError, "missing MP4 marker"):
            verify_recording(self.root)

    def test_only_a_gap_over_a_source_publication_is_an_encoded_frame_loss(self):
        # A long gap in a static window can be legitimate. A missing frame in
        # the moving part must fail even when both endpoints are intact.
        source = [10.0, 10.501, 10.534, 10.567, 10.600]
        verify_coverage(source, [0.0, 0.5, 16 / 30, 17 / 30, 0.6])
        with self.assertRaisesRegex(ValueError, "timing gap"):
            verify_coverage(source, [0.0, 0.5, 17 / 30, 0.6])

    def test_wrong_pacing_fails_even_with_correct_final_timestamp(self):
        self.stimulus["painted_s"][5] += 0.25
        self.save()
        self.video()
        with self.assertRaisesRegex(ValueError, "timing error"):
            verify_recording(self.root)

    def test_missing_pulse_constant_delay_and_drift_are_distinct_failures(self):
        self.save()
        self.video()
        for shifts, message in (
            ([0.03] * 3, "audio pulses"),
            ([0.2] * 4, "out of sync"),
            ([-0.06, 0.00, 0.03, 0.06], "out of sync"),
        ):
            with self.subTest(shifts=shifts):
                self.tones(shifts)
                with self.assertRaisesRegex(ValueError, message):
                    verify_recording(self.root)

    def test_failed_or_reused_target_cannot_qualify_the_recording(self):
        self.metadata.update(native_status="failed", stop_reason="target_closed")
        self.save()
        with self.assertRaisesRegex(ValueError, "target_closed"):
            verify_recording(self.root)
        self.metadata.update(native_status="succeeded", stop_reason="requested_stop")
        self.metadata["target"]["creation_time"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "same test window"):
            verify_recording(self.root)
