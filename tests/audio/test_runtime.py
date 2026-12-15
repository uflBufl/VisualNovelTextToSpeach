import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from vntts.audio.runtime import worker_executable


class AudioRuntimeTest(unittest.TestCase):
    def test_worker_path_matches_the_source_build(self):
        project = Path(__file__).resolve().parents[2]
        release = project / "native" / "audio-worker" / "target" / "release"
        for platform, executable in (
            ("darwin", "vntts-audio-worker"),
            ("linux", "vntts-audio-worker"),
            ("win32", "vntts-audio-worker.exe"),
        ):
            with (
                self.subTest(platform=platform),
                patch.dict(os.environ, {"VNTTS_AUDIO_WORKER": ""}),
                patch("vntts.audio.runtime.sys.platform", platform),
                patch.object(Path, "is_file", return_value=True),
                patch("vntts.audio.runtime.os.access", return_value=True),
            ):
                self.assertEqual(worker_executable(), release / executable)

    def test_audio_imports_do_not_initialize_the_desktop_or_speech_engines(self):
        probe = """
import importlib
import pkgutil
import sys

def assert_unloaded(*names):
    for name in names:
        if name in sys.modules:
            raise AssertionError(f"Unexpected audio dependency: {name}")

import vntts.audio.runtime
assert_unloaded("vntts.audio.rust.worker", "vntts.audio.output")

import vntts.audio.rust.worker
assert_unloaded("vntts.audio.output", "vntts.audio.playback", "vntts.speech.synthesis")

for module in pkgutil.walk_packages(vntts.audio.__path__, "vntts.audio."):
    if not module.name.startswith("vntts.audio.ui."):
        importlib.import_module(module.name)
assert_unloaded(
    "PySide6", "pynput", "sounddevice", "torch", "vntts.app", "vntts.controller",
    "vntts.speech.backends.streaming", "vntts.speech.backends.coqui.engine",
)
"""
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
