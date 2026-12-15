"""Verify capture imports without modules cached by the desktop test suite."""

import subprocess
import sys
import unittest
from pathlib import Path


class CaptureImportTest(unittest.TestCase):
    def test_capture_loads_without_desktop_recognition_or_speech(self):
        probe = """
import importlib
import pkgutil
import sys

import vntts.capture

for module in pkgutil.walk_packages(vntts.capture.__path__, "vntts.capture."):
    if not module.name.startswith("vntts.capture.ui."):
        importlib.import_module(module.name)

for name in (
    "PySide6", "pynput", "vntts.app", "vntts.controller", "vntts.dialog_capture",
    "vntts.ocr.pipeline", "vntts.ocr.worker", "vntts.audio.playback", "vntts.speech.backends.coqui.engine",
):
    if name in sys.modules:
        raise AssertionError(f"Capture loaded {name} without a desktop caller")
"""
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
