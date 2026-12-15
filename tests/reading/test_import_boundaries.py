"""Check real imports in isolation from the desktop tests' module cache."""

import subprocess
import sys
import unittest
from pathlib import Path


class ReadingImportTest(unittest.TestCase):
    def test_reading_loads_without_qt_or_the_application_controller(self):
        probe = """
import importlib
import pkgutil
import sys

import vntts.reading

modules = pkgutil.walk_packages(vntts.reading.__path__, "vntts.reading.")
for module in modules:
    if not module.name.startswith("vntts.reading.ui."):
        importlib.import_module(module.name)

for name in ("PySide6", "vntts.app", "vntts.controller", "vntts.controller_components"):
    if name in sys.modules:
        raise AssertionError(f"Reading loaded {name} without a desktop caller")
"""
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
