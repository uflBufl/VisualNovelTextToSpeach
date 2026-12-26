import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_windows


class CheckWindowsTest(unittest.TestCase):
    def test_windows_suite_checks_capture_timing_without_requesting_a_live_session(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(sys, "platform", "win32"),
                patch.object(sys, "argv", ["check", "--suite", "windows"]),
                patch.object(check_windows.tempfile, "mkdtemp", return_value=directory),
                patch.object(check_windows, "_run") as run,
            ):
                self.assertEqual(check_windows.main(), 0)
            self.assertTrue(
                any(
                    "tests.test_reading_diagnostics_analysis" in call.args
                    for call in run.call_args_list
                )
            )
            self.assertFalse((Path(directory) / "manual-checks.txt").exists())

    def test_logs_child_failure_and_keeps_paths_as_single_arguments(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            argument = output / "voice sample.wav"
            with self.assertRaisesRegex(RuntimeError, "code 2; see render.log"):
                check_windows._run(
                    output,
                    "render",
                    sys.executable,
                    "-c",
                    "import sys; print(sys.argv[1]); sys.exit(2)",
                    argument,
                )
            self.assertEqual((output / "render.log").read_text().strip(), str(argument))

    def test_runs_xtts_after_moss_failure_and_reports_partial_results(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            reference = output / "voice.wav"
            reference.write_bytes(b"reference")
            for name in ("xtts-new.wav", "xtts-reuse.wav"):
                (output / name).write_bytes(b"speech")
            with (
                patch.object(sys, "platform", "win32"),
                patch.object(
                    sys,
                    "argv",
                    [
                        "check",
                        "--suite",
                        "cuda",
                        "--reference",
                        str(reference),
                        "--accept-xtts-terms",
                    ],
                ),
                patch.object(check_windows.tempfile, "mkdtemp", return_value=directory),
                patch.object(check_windows, "_run"),
                patch.object(
                    check_windows, "_moss_delay", side_effect=RuntimeError("no BF16")
                ),
                patch.object(check_windows, "_xtts") as xtts,
            ):
                self.assertEqual(check_windows.main(), 1)
            xtts.assert_called_once_with(output, reference.resolve())
            instructions = (output / "manual-checks.txt").read_text()
            self.assertIn("xtts-reuse.wav", instructions)
            self.assertNotIn("Start session", instructions)
            report = json.loads((output / "summary.json").read_text())
            self.assertEqual(report["checks"]["moss-delay"], "no BF16")
            self.assertEqual(report["checks"]["xtts"], "passed")
            self.assertEqual(
                report["reference_sha256"], check_windows._sha256(reference)
            )

    def test_xtts_uses_an_isolated_environment_and_two_processes(self):
        output = Path("reports")
        reference = Path("reference.wav")
        with (
            patch.dict(
                check_windows.os.environ,
                {"UV_PROJECT_ENVIRONMENT": "main-env", "VIRTUAL_ENV": "active-env"},
            ),
            patch.object(
                check_windows.tomllib,
                "load",
                return_value={
                    "package": [
                        {
                            "name": name,
                            "version": version,
                            "source": {"registry": registry},
                        }
                        for name, version, registry in (
                            ("torch", "2.13.0+cu130", check_windows._CUDA_INDEX),
                            ("torchaudio", "2.11.0+cu130", check_windows._CUDA_INDEX),
                            ("torchaudio", "2.11.1", "https://pypi.org/simple"),
                            ("torchcodec", "0.17.0+cu130", check_windows._CUDA_INDEX),
                        )
                    ]
                },
            ),
            patch.object(check_windows, "_run") as run,
            patch.object(check_windows, "_cuda_preflight"),
        ):
            check_windows._xtts(output, reference)
            self.assertEqual(
                check_windows.os.environ["UV_PROJECT_ENVIRONMENT"], "main-env"
            )
        install, cuda_install, new, reuse = run.call_args_list
        self.assertNotEqual(install.kwargs["env"]["UV_PROJECT_ENVIRONMENT"], "main-env")
        self.assertNotIn("VIRTUAL_ENV", install.kwargs["env"])
        self.assertIn("torchaudio==2.11.0+cu130", cuda_install.args)
        self.assertIn("torchcodec==0.17.0+cu130", cuda_install.args)
        self.assertEqual(new.args[1], "xtts-new")
        self.assertEqual(reuse.args[1], "xtts-reuse")
        self.assertEqual(new.kwargs["env"]["COQUI_TOS_AGREED"], "1")
