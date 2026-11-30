import json
import os
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import macos_test_crash_report as collector


@unittest.skipUnless(
    os.name == "posix", "Apple report collection uses POSIX file flags"
)
class MacosTestCrashReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.reports = self.root / "Library/Logs/DiagnosticReports"
        self.reports.mkdir(parents=True)
        self.destination = self.root / "private-bundle"
        self.destination.mkdir(mode=0o700)
        self.pid = 12345
        self.started_at = 1795000000.0
        self.enterContext(patch.object(collector.sys, "platform", "darwin"))
        self.enterContext(patch.object(collector.Path, "home", return_value=self.root))
        self.enterContext(patch.object(collector, "_WAIT_SECONDS", 0.02))
        self.enterContext(patch.object(collector, "_POLL_SECONDS", 0.001))

    def report(self, name="Python.ips", *, pid=None, launch=None, captured=None):
        def timestamp(value):
            return collector.datetime.fromtimestamp(
                value, collector.datetime.now().astimezone().tzinfo
            ).strftime("%Y-%m-%d %H:%M:%S.%f %z")

        path = self.reports / name
        path.write_text(
            json.dumps({"app_name": "Python", "bug_type": "309"})
            + "\n"
            + json.dumps(
                {
                    "pid": self.pid if pid is None else pid,
                    "procLaunch": timestamp(
                        self.started_at + 0.01 if launch is None else launch
                    ),
                    "captureTime": timestamp(
                        self.started_at + 0.1 if captured is None else captured
                    ),
                }
            ),
            encoding="utf-8",
        )
        os.utime(path, (self.started_at + 1, self.started_at + 1))
        return path

    def collect(self):
        return collector.copy_macos_test_crash_report(
            self.pid, self.started_at, self.destination
        )

    def test_copies_only_matching_report_with_private_permissions(self):
        self.report("unrelated.ips", pid=self.pid + 1)
        source = self.report()
        result = self.collect()
        self.assertEqual(result, self.destination / "macos-test-crash.ips")
        self.assertEqual(result.read_bytes(), source.read_bytes())
        self.assertEqual(stat.S_IMODE(result.stat().st_mode), 0o600)

    def test_rejects_stale_report_even_when_file_was_recently_written(self):
        for fields in (
            {"launch": self.started_at - 10},
            {"captured": self.started_at - 1},
            {"pid": str(self.pid)},
            {"pid": self.pid + 1},
        ):
            with self.subTest(fields=fields):
                self.report(**fields)
                self.assertIsNone(self.collect())
        source = self.report()
        os.utime(source, (self.started_at - 1, self.started_at - 1))
        self.assertIsNone(self.collect())

    def test_report_launch_time_rounded_to_four_fractional_digits(self):
        self.started_at += 0.000048
        source = self.report(launch=self.started_at)
        # ReportCrash writes timestamps with 100-microsecond precision.
        source.write_bytes(source.read_bytes().replace(b".000048 ", b".0000 "))
        self.assertEqual(self.collect().read_bytes(), source.read_bytes())

    def test_waits_for_asynchronous_report(self):
        def publish(_):
            self.report()

        with patch.object(collector.time, "sleep", side_effect=publish) as sleep:
            self.assertIsNotNone(self.collect())
        sleep.assert_called_once()

    def test_incomplete_report_can_be_retried(self):
        path = self.reports / "Python.ips"
        path.write_text('{"metadata":true}\n{"pid":', encoding="utf-8")
        os.utime(path, (self.started_at + 1, self.started_at + 1))
        with patch.object(collector.time, "sleep", side_effect=lambda _: self.report()):
            self.assertIsNotNone(self.collect())

    def test_copies_legacy_report_and_checks_its_header(self):
        path = self.reports / "Python.crash"
        captured = collector.datetime.fromtimestamp(
            self.started_at + 1, collector.datetime.now().astimezone().tzinfo
        ).strftime("%Y-%m-%d %H:%M:%S.%f %z")
        content = (
            f"Process:               Python [{self.pid}]\n"
            f"Path:                  /neutral/python\n"
            "\n"
            f"Date/Time:             {captured}\n"
            "OS Version:            macOS\n\nThread 0 Crashed:\n"
        )
        path.write_text(content, encoding="utf-8")
        os.utime(path, (self.started_at + 1, self.started_at + 1))
        self.assertEqual(self.collect().read_text("utf-8"), content)
        (self.destination / "macos-test-crash.crash").unlink()
        path.write_text(content.replace(f"[{self.pid}]", f"[{self.pid + 1}]"))
        self.assertIsNone(self.collect())
        path.write_text(content.replace(captured, "2000-01-01 00:00:00.000 +0000"))
        self.assertIsNone(self.collect())

    def test_rejects_report_symlinks_hardlinks_and_oversized_files(self):
        source = self.report()
        outside = self.root / "outside.ips"
        source.rename(outside)
        source.symlink_to(outside)
        self.assertIsNone(self.collect())
        source.unlink()
        os.link(outside, source)
        self.assertIsNone(self.collect())
        source.unlink()
        source = self.report()
        with patch.object(collector, "_MAX_REPORT_BYTES", source.stat().st_size - 1):
            self.assertIsNone(self.collect())

    def test_rejects_fifo_without_blocking(self):
        os.mkfifo(self.reports / "Python.ips")
        self.assertIsNone(self.collect())

    def test_rejects_symlinked_report_directory(self):
        source = self.report()
        moved = self.root / "moved"
        self.reports.rename(moved)
        self.reports.symlink_to(moved, target_is_directory=True)
        self.assertIsNone(self.collect())
        self.assertTrue((moved / source.name).exists())

    def test_does_not_follow_or_replace_existing_destination(self):
        self.report()
        existing = self.root / "existing"
        existing.write_text("keep", encoding="utf-8")
        (self.destination / "macos-test-crash.ips").symlink_to(existing)
        self.assertIsNone(self.collect())
        self.assertEqual(existing.read_text("utf-8"), "keep")

    def test_removes_partial_copy_after_write_failure(self):
        self.report()
        fdopen = os.fdopen

        def open_stream(descriptor, mode):
            stream = fdopen(descriptor, mode)
            if mode == "wb":
                stream.write(b"partial")
                stream.close()
                raise OSError("disk full")
            return stream

        with patch.object(collector.os, "fdopen", side_effect=open_stream):
            self.assertIsNone(self.collect())
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_scans_past_unrelated_directory_entries(self):
        source = self.report()
        entries = [SimpleNamespace(path="unrelated.txt")] * 4097
        entries.append(SimpleNamespace(path=str(source)))
        with (
            patch.object(collector, "_WAIT_SECONDS", 1),
            patch.object(collector.os, "scandir") as scan,
        ):
            scan.return_value.__enter__.return_value = iter(entries)
            self.assertIsNotNone(self.collect())

    def test_other_platform_returns_without_waiting(self):
        with (
            patch.object(collector.sys, "platform", "linux"),
            patch.object(collector.time, "sleep") as sleep,
        ):
            self.assertIsNone(self.collect())
        sleep.assert_not_called()

    def test_waits_for_initial_report_directory_creation(self):
        self.reports.rmdir()

        def publish(_):
            self.reports.mkdir()
            self.report()

        with patch.object(collector.time, "sleep", side_effect=publish) as sleep:
            self.assertIsNotNone(self.collect())
        sleep.assert_called_once()


if __name__ == "__main__":
    unittest.main()
