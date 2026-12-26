import argparse
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.native_capture_probe import capture_report, main
from vntts.capture.native import CaptureError, NativeFrame


class CaptureProbeTest(unittest.TestCase):
    def test_target_requires_explicit_authorization_before_worker_launch(self):
        with patch("scripts.native_capture_probe.NativeCaptureSession") as worker:
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                main(["--window-id", "1", "--pid", "2", "--output", "unused"])
            worker.assert_not_called()

    def test_invalid_arguments_never_launch_worker_or_fixture(self):
        for arguments in (
            ["--window-id", "1", "--allow-live", "--output", "unused"],
            ["--window-id", "-1", "--pid", "2", "--allow-live", "--output", "unused"],
            ["--display-id", "0", "--pid", "2", "--allow-live", "--output", "unused"],
            [
                "--display-id",
                "0",
                "--allow-live",
                "--output",
                "unused",
                "--frames",
                "101",
            ],
            ["--fixture", "--allow-live"],
            ["--fixture", "--interval-ms", "5"],
            [
                "--display-id",
                "0",
                "--allow-live",
                "--output",
                "unused",
                "--interval-ms",
                "-1",
            ],
            [
                "--display-id",
                "0",
                "--allow-live",
                "--output",
                "unused",
                "--interval-ms",
                "10001",
            ],
        ):
            with (
                self.subTest(arguments=arguments),
                patch("scripts.native_capture_probe.NativeCaptureSession") as worker,
                patch("scripts.native_capture_probe.fixture") as fixture,
            ):
                with (
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    main(arguments)
                worker.assert_not_called()
                fixture.assert_not_called()

    def options(self, output, *, save_frames=False):
        return argparse.Namespace(
            window_id=17,
            pid=29,
            display_id=None,
            output=output,
            frames=2,
            interval_ms=0,
            timeout_ms=100,
            save_frames=save_frames,
        )

    def owner(self):
        owner = Mock()
        owner.backend = "macos_screencapturekit"
        owner.worker_clock_at_open = 500.0
        owner.capture.return_value = NativeFrame(
            backend=owner.backend,
            scope="selected_window",
            session_id="fixture",
            window_id=17,
            pid=29,
            width=1,
            height=1,
            row_stride=4,
            pixel_format="BGRA8",
            content_rect=(0, 0, 1, 1),
            desktop_bounds=(0, 0, 1, 1),
            frame_sequence=1,
            source_time=1.0,
            acquired_at=4.0,
            layout_epoch=1,
            pixels=bytes([0, 0, 255, 255]),
        )
        return owner

    def test_report_omits_pixels_by_default_and_preserves_clock_domains(self):
        owner = self.owner()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scripts.native_capture_probe.NativeCaptureSession") as session,
        ):
            session.return_value.__enter__.return_value = owner
            output = Path(directory) / "report"
            capture_report(self.options(output))
            session.assert_called_once_with(
                {"kind": "window", "window_id": 17, "pid": 29}
            )
            result = json.loads((output / "report.json").read_text())
            self.assertEqual(list(output.iterdir()), [output / "report.json"])
            self.assertEqual(result["worker_clock_at_open"], 500.0)
            self.assertEqual(len(result["frames"]), 2)
            self.assertNotIn("pixels", result["frames"][0])
            self.assertEqual(result["frames"][0]["source_time"], 1.0)
            self.assertIn("python_response_received", result["frames"][0])
            session.return_value.__exit__.assert_called_once()

    def test_timings_separate_startup_advances_and_idle_polls(self):
        owner = self.owner()
        first = owner.capture.return_value
        # Identical pixels may be a new frame, and the next request can repeat it.
        second = replace(first, frame_sequence=3)
        owner.capture.side_effect = [
            first,
            second,
            second,
            replace(second, frame_sequence=4),
        ]
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scripts.native_capture_probe.NativeCaptureSession") as session,
            patch("scripts.native_capture_probe.sleep") as pause,
            patch(
                "scripts.native_capture_probe.monotonic",
                side_effect=[10, 10.1, 10.2, 11, 11.02, 12, 12.004, 13, 13.01],
            ),
        ):
            session.return_value.__enter__.return_value = owner
            options = self.options(Path(directory) / "report")
            options.frames, options.interval_ms = 4, 250
            result = capture_report(options)
            self.assertEqual(
                [call.args for call in pause.call_args_list], [(0.25,)] * 3
            )
            self.assertEqual(
                result["timing"],
                {
                    "first_frame_ms": 200,
                    "interval_ms": 250,
                    "advanced_sequence": {"count": 2, "p50_ms": 10, "p95_ms": 20},
                    "repeated_sequence": {"count": 1, "p50_ms": 4, "p95_ms": 4},
                },
            )

    def test_save_requires_separate_flag_and_never_overwrites_output(self):
        owner = self.owner()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scripts.native_capture_probe.NativeCaptureSession") as session,
        ):
            session.return_value.__enter__.return_value = owner
            output = Path(directory) / "report"
            capture_report(self.options(output, save_frames=True))
            self.assertEqual(len(list(output.glob("*.png"))), 2)
            with self.assertRaises(FileExistsError):
                capture_report(self.options(output, save_frames=True))
            self.assertEqual(session.call_count, 1)

    def test_failure_report_keeps_worker_code(self):
        owner = self.owner()
        owner.capture.side_effect = CaptureError("Target closed", code="target_closed")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("scripts.native_capture_probe.NativeCaptureSession") as session,
        ):
            session.return_value.__enter__.return_value = owner
            output = Path(directory) / "report"
            with self.assertRaises(CaptureError):
                capture_report(self.options(output))
            report = json.loads((output / "report.json").read_text())
            self.assertEqual(
                report["error"], {"code": "target_closed", "message": "Target closed"}
            )
            self.assertEqual(report["frames"], [])
            self.assertIsNone(report["timing"]["first_frame_ms"])
            self.assertEqual(report["timing"]["advanced_sequence"], {"count": 0})
            self.assertEqual(report["timing"]["repeated_sequence"], {"count": 0})
