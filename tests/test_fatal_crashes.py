import json
import os
import subprocess
import sys
import unittest
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import Mock, patch

from vntts import fatal_crashes


class FatalCrashesTest(unittest.TestCase):
    def run_child(self, root, name, source, *arguments):
        script = root / "vntts" / f"{name}.py"
        script.parent.mkdir(exist_ok=True)
        script.write_text(dedent(source), encoding="utf-8")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        environment["VNTTS_SETTINGS_FILE"] = str(root / "settings.json")
        return subprocess.run(
            [sys.executable, str(script), *map(str, arguments)],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_fatal_exit_survives_restart_and_sanitized_support_export(self):
        with TemporaryDirectory(prefix="private-crash-probe-") as directory:
            root = Path(directory)
            log = root / "fatal-crashes.log"
            previous = b"Earlier log content must survive a native write.\n"
            log.write_bytes(previous)
            before = datetime.now(UTC)
            crash = self.run_child(
                root,
                "fatal_probe",
                """
                import atexit, os, sys
                from pathlib import Path
                from vntts.fatal_crashes import configure_fatal_crash_log, fatal_crash_report
                if sys.platform == "win32":
                    import ctypes
                    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)
                    ctypes.windll.kernel32.WerSetFlags(0x0020)  # WER_FAULT_REPORTING_NO_UI
                else:
                    import resource
                    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                configure_fatal_crash_log(Path(sys.argv[1]))
                fatal_crash_report()
                def crash_during_teardown():
                    private_text = "PRIVATE_DIALOGUE_SENTINEL"
                    os.abort()
                atexit.register(crash_during_teardown)
                """,
                log,
            )
            self.assertNotEqual(crash.returncode, 0)
            raw = log.read_bytes()
            self.assertTrue(raw.startswith(previous))
            after = datetime.now(UTC)
            reports = []
            for index in range(2):
                archive_path = root / f"support-{index}.zip"
                restart = self.run_child(
                    root,
                    "restart_probe",
                    """
                    import sys
                    from pathlib import Path
                    from vntts.fatal_crashes import configure_fatal_crash_log
                    from vntts.settings import AppSettings
                    from vntts.support import RuntimeSupportLog, SupportBundleBuilder
                    configure_fatal_crash_log(Path(sys.argv[1]))
                    SupportBundleBuilder(
                        AppSettings(), RuntimeSupportLog(), dependency_probe=lambda: {}
                    ).build(sys.argv[2])
                    """,
                    log,
                    archive_path,
                )
                self.assertEqual(restart.returncode, 0, restart.stderr)
                with zipfile.ZipFile(archive_path) as archive:
                    report = json.loads(archive.read("fatal-crashes.json"))
                    names = archive.namelist()
                self.assertNotIn("fatal-crashes.log", names)
                self.assertTrue(report["available"])
                self.assertTrue(report["recording_enabled"])
                self.assertEqual(len(report["faults"]), 1)
                fault = report["faults"][0]
                self.assertEqual(fault["reason"], "aborted")
                if sys.platform == "win32":
                    self.assertTrue(report["native_abort_recording_enabled"])
                    self.assertIsNone(report["native_abort_recording_error"])
                    recorded = datetime.fromisoformat(fault["recorded_at"])
                    self.assertLessEqual(before - timedelta(seconds=1), recorded)
                    self.assertLessEqual(recorded, after + timedelta(seconds=1))
                    modules = {f["module"].lower() for f in fault["native_stack"]}
                    self.assertIn("ucrtbase.dll", modules)
                    self.assertTrue(any(m.startswith("python3") for m in modules))
                    self.assertFalse(fault["truncated"])
                else:
                    self.assertFalse(report["native_abort_recording_enabled"])
                    self.assertNotIn("native_stack", fault)
                frames = [
                    frame
                    for fault in report["faults"]
                    for thread in fault["threads"]
                    for frame in thread["frames"]
                ]
                self.assertTrue(
                    any(
                        frame["file"] == "vntts/fatal_probe.py"
                        and frame["function"] == "crash_during_teardown"
                        for frame in frames
                    ),
                    report,
                )
                serialized = json.dumps(report)
                self.assertNotIn(str(root), serialized)
                self.assertNotIn("PRIVATE_DIALOGUE_SENTINEL", serialized)
                reports.append(report["faults"])
                self.assertEqual(log.read_bytes(), raw)
            self.assertEqual(reports[0], reports[1])

    def test_native_abort_pairs_only_with_adjacent_python_abort(self):
        prefix = "VNTTS-ABORT-1 01dc000000000000"
        head = "Fatal Python error: Aborted\n"
        thread = 'Current thread 0xab (most recent call first):\n  File "vntts/app.py", line 2820 in refresh\n'
        record = (
            prefix + " ucrtbase.dll+000123ab Qt6Core.dll+000000ff"
            " private-personal-name.pyd+00000001 ? ?+00000002!\r\n"
        )
        text = (
            head
            + thread
            + record
            + head.replace("\n", "\r\n")
            + thread
            + prefix
            + " python314.dll+00000023\n"
            + "Windows fatal exception: access violation\n"
            + thread
        )
        old, paired, incomplete, other = fatal_crashes._faults(
            text, input_truncated=False
        )
        self.assertNotIn("native_stack", old)
        self.assertEqual(paired["reason"], "aborted")
        self.assertEqual(paired["threads"], old["threads"])
        self.assertEqual(
            paired["recorded_at"],
            (
                datetime(1601, 1, 1, tzinfo=UTC)
                + timedelta(microseconds=0x01DC000000000000 // 10)
            ).isoformat(),
        )
        self.assertEqual(
            paired["native_stack"],
            [
                {"module": "ucrtbase.dll", "rva": "0x000123ab"},
                {"module": "Qt6Core.dll", "rva": "0x000000ff"},
                {"module": "<external>", "rva": "0x00000001"},
                {"module": "<external>", "rva": None},
                {"module": "<external>", "rva": "0x00000002"},
            ],
        )
        self.assertTrue(paired["native_stack_truncated"])
        self.assertFalse(paired["truncated"])
        self.assertTrue(incomplete["truncated"])
        self.assertEqual(incomplete["threads"], [])
        self.assertEqual(other["reason"], "access violation")
        self.assertNotIn("native_stack", other)

    def test_bad_native_records_do_not_expose_data_or_hide_python_fault(self):
        prefix = "VNTTS-ABORT-1 01dc000000000000"
        for line in (
            prefix + r" C:\private\python314.dll+00000123",
            prefix + " Qt6Core.dll+00007ffa12345678",
            prefix + " Qt6Core.dll+00000123" * 65,
            prefix + " Qt6Core.dll+000001",
            "VNTTS-ABORT-1 ffffffffffffffff private.dll+00000001",
        ):
            with self.subTest(line=line):
                result = fatal_crashes._faults(
                    line + "\nFatal Python error: Aborted\n", input_truncated=False
                )
                self.assertEqual(
                    result, [{"reason": "aborted", "threads": [], "truncated": False}]
                )

    def test_native_install_failure_keeps_python_recording_and_redacts_error(self):
        native = Mock()
        native.install.side_effect = OSError("private-path")
        with (
            TemporaryDirectory() as directory,
            patch.object(fatal_crashes, "_descriptor", None),
            patch.object(fatal_crashes, "_path", None),
            patch.object(fatal_crashes, "_native_abort_enabled", False),
            patch.object(fatal_crashes, "_native_abort_error", None),
            patch.object(fatal_crashes.faulthandler, "enable") as enable,
            patch.object(sys, "platform", "win32"),
            patch.dict(sys.modules, {"vntts._windows_crash": native}),
            self.assertLogs("vntts.fatal_crashes", level="WARNING") as logs,
        ):
            fatal_crashes.configure_fatal_crash_log(Path(directory) / "fatal.log")
            descriptor = fatal_crashes._descriptor
            self.assertIsNotNone(descriptor)
            try:
                enable.assert_called_once_with(
                    descriptor, all_threads=True, c_stack=False
                )
                native.install.assert_called_once_with(descriptor)
                report = fatal_crashes.fatal_crash_report()
                self.assertTrue(report["recording_enabled"])
                self.assertFalse(report["native_abort_recording_enabled"])
                self.assertEqual(report["native_abort_recording_error"], "OSError")
                self.assertNotIn("private-path", json.dumps(report))
                self.assertNotIn("private-path", "\n".join(logs.output))
            finally:
                os.close(descriptor)

    def test_export_accepts_locations_and_discards_private_dump_content(self):
        raw = "\r\n".join(
            (
                "Windows fatal exception: access violation",
                "Current thread 0xabc [private-thread-name] (most recent call first):",
                '  File "C:\\Users\\private-player\\project\\vntts\\audio\\playback.py", line 42 in play',
                '  File "/Volumes/private-player/source/scripts/probe.py", line 7 in <module>',
                '  File "/private/private-player/secret.py", line 9 in external_call',
                '  File "/private/secrets.py", line 10 in PRIVATE DIALOGUE',
                "  PRIVATE DIALOGUE = secret_local_value",
                "Current thread's C stack trace (most recent call first):",
                '  Binary file "/private/native_secret.dll", at secret_symbol+0x12',
                "Extension modules: private_extension",
            )
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fatal.log"
            path.write_bytes(raw.encode())
            with patch.object(fatal_crashes, "_path", path):
                report = fatal_crashes.fatal_crash_report()
        frames = report["faults"][0]["threads"][0]["frames"]
        self.assertEqual(
            frames,
            [
                {"file": "vntts/audio/playback.py", "line": 42, "function": "play"},
                {"file": "scripts/probe.py", "line": 7, "function": "<module>"},
                {"file": "<external>", "line": 9, "function": "external_call"},
            ],
        )
        self.assertEqual(report["faults"][0]["reason"], "access violation")
        self.assertFalse(report["native_memory_dump_included"])
        serialized = json.dumps(report)
        for private in (
            "private-player",
            "private-thread-name",
            "PRIVATE DIALOGUE",
            "secret_local_value",
            "native_secret",
            "private_extension",
        ):
            self.assertNotIn(private, serialized)

    def test_report_bounds_input_faults_threads_and_frames(self):
        frame = '  File "/private/project/vntts/audio/playback.py", line 42 in play\n'
        thread = "Thread 0xabc (most recent call first):\n" + frame * 80
        current = (
            "Current thread 0xdef (most recent call first):\n"
            + frame.replace("in play", "in crash_site") * 80
        )
        fault = "Fatal Python error: Aborted\n" + thread * 40 + current
        large_thread = thread.replace(
            "/private/project/", "/private/" + "x" * 200 + "/"
        )
        single_fault = "Fatal Python error: Aborted\n" + large_thread * 100 + current
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fatal.log"
            for contents in (fault * 8, single_fault):
                path.write_text(contents, encoding="utf-8")
                with patch.object(fatal_crashes, "_path", path):
                    report = fatal_crashes.fatal_crash_report()
                self.assertTrue(report["truncated"])
                self.assertTrue(report["available"])
                self.assertLessEqual(len(report["faults"]), 4)
                for record in report["faults"]:
                    self.assertLessEqual(len(record["threads"]), 32)
                    self.assertTrue(record["truncated"])
                    self.assertTrue(record["threads"][0]["current"])
                    self.assertEqual(
                        record["threads"][0]["frames"][0]["function"], "crash_site"
                    )
                    for thread in record["threads"]:
                        self.assertLessEqual(len(thread["frames"]), 64)
                        self.assertTrue(thread["truncated"])
                if contents == single_fault:
                    self.assertEqual(report["faults"][0]["reason"], "unknown")

    def test_unavailable_capture_does_not_abort_startup_or_expose_paths(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fatal.log"
            with (
                patch.object(fatal_crashes, "_descriptor", None),
                patch.object(fatal_crashes, "_path", None),
                patch.object(fatal_crashes, "_recording_error", None),
                patch(
                    "vntts.fatal_crashes.os.open",
                    side_effect=PermissionError("private-path"),
                ),
                patch("vntts.fatal_crashes.faulthandler.enable") as enable,
                self.assertLogs("vntts.fatal_crashes", level="WARNING") as logs,
            ):
                fatal_crashes.configure_fatal_crash_log(path)
                report = fatal_crashes.fatal_crash_report()
            enable.assert_not_called()
            self.assertFalse(report["recording_enabled"])
            self.assertEqual(report["recording_error"], "PermissionError")
            self.assertNotIn("private-path", json.dumps(report))
            self.assertNotIn("private-path", "\n".join(logs.output))
            self.assertIsNone(logs.records[0].exc_info)

    def test_missing_or_invalid_log_does_not_break_export(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for path in (root / "missing.log", root):
                with (
                    self.subTest(path=path),
                    patch.object(fatal_crashes, "_path", path),
                ):
                    report = fatal_crashes.fatal_crash_report()
                    self.assertFalse(report["available"])
                    self.assertEqual(report["faults"], [])
            if hasattr(os, "mkfifo"):
                pipe = root / "fatal.pipe"
                os.mkfifo(pipe)
                descriptor = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
                try:
                    result = self.run_child(
                        root,
                        "fifo_probe",
                        """
                        import json, sys
                        from pathlib import Path
                        from vntts.fatal_crashes import configure_fatal_crash_log, fatal_crash_report
                        configure_fatal_crash_log(Path(sys.argv[1]))
                        print(json.dumps(fatal_crash_report()))
                        """,
                        pipe,
                    )
                finally:
                    os.close(descriptor)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads(result.stdout)
                self.assertFalse(report["recording_enabled"])
                self.assertEqual(report["recording_error"], "OSError")
