"""Verify that background Stories tasks can run outside the desktop process."""

import subprocess
import sys
import unittest
from pathlib import Path


class PregenerationImportTest(unittest.TestCase):
    def test_jobs_and_playback_do_not_load_qt(self):
        probe = """
import importlib
import pkgutil
import sys

sys.path.insert(0, sys.argv[1])
from vntts.pregeneration import jobs, playback, state

for package in (jobs, playback):
    for module in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        importlib.import_module(module.name)
        for forbidden in ("PySide6", "vntts.pregeneration.ui"):
            if forbidden in sys.modules:
                raise AssertionError(f"{module.name} loaded {forbidden}")
"""
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                probe,
                str(Path(__file__).resolve().parents[2]),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
