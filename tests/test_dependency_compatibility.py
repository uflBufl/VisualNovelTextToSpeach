import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from scripts import dependency_report


class DependencyCompatibilityTest(unittest.TestCase):
    def test_locks_are_checked_everywhere_and_wheels_on_supported_hosts(self) -> None:
        root = dependency_report.ROOT
        zonos = root / "backends/zonos3-mini"
        fish = root / "backends/fish-s2-pro"
        for platform in ("win32", "linux", "darwin"):
            with (
                self.subTest(platform=platform),
                patch.object(
                    dependency_report, "sys", SimpleNamespace(platform=platform)
                ),
                patch.object(sys, "argv", ["dependency_report"]),
                patch.object(
                    dependency_report, "projects", return_value=(root, zonos, fish)
                ),
                patch.object(dependency_report, "run") as run,
                redirect_stdout(io.StringIO()),
            ):
                dependency_report.main()
                commands = [
                    (call.args[0][1], call.args[0][3]) for call in run.call_args_list
                ]
                expected = [
                    ("lock", str(root)),
                    ("sync", str(root)),
                    ("lock", str(zonos)),
                ]
                if platform == "darwin":
                    expected.append(("sync", str(zonos)))
                expected.append(("lock", str(fish)))
                if platform in {"darwin", "win32"}:
                    expected.append(("sync", str(fish)))
                self.assertEqual(commands, expected)

    def test_installed_runtime_modules_import_in_a_fresh_process(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import importlib\n"
                "from vntts.package_self_test import required_modules\n"
                "for name in required_modules:\n"
                "    importlib.import_module(name)\n",
            ],
            check=True,
            timeout=120,
        )


if __name__ == "__main__":
    unittest.main()
