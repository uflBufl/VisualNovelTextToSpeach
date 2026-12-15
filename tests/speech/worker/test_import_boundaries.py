"""Verify speech startup outside the desktop test interpreter."""

import subprocess
import sys
import unittest
from pathlib import Path

from vntts.speech.runtime.platform import RUNTIME_ENVIRONMENT_VARIABLES
from vntts.speech.worker.registry import _REQUIRED_MODULES, backend_class


class WorkerImportTest(unittest.TestCase):
    def test_isolated_backends_have_matching_paths_and_requirements(self):
        self.assertEqual(_REQUIRED_MODULES.keys(), RUNTIME_ENVIRONMENT_VARIABLES.keys())
        for backend in _REQUIRED_MODULES:
            with self.subTest(backend=backend):
                self.assertEqual(backend_class(backend).name, backend)

    def test_settings_and_runtime_lookup_need_only_the_standard_library(self):
        self.run_probe(
            """
from vntts.speech.profiles import validate_speed
from vntts.speech.worker.runtime import _worker_bootstrap
from vntts.speech.runtime.paths import resolve_speech_runtime_paths
from vntts.speech.errors import TTSConfigurationError

assert validate_speed(1) == 1
assert "vntts.speech.worker.bootstrap" in _worker_bootstrap("pocket-tts")
for name in ("vntts.speech.runtime.installation", "vntts.speech.runtime.ownership", "psutil"):
    assert name not in sys.modules, name
try:
    resolve_speech_runtime_paths("unknown")
except TTSConfigurationError:
    pass
else:
    raise AssertionError("Unexpected isolated backend")
""",
            "-S",
        )

    def test_host_and_model_process_do_not_import_each_other(self):
        for module, excluded in (("factories", "server"), ("server", "client")):
            with self.subTest(module=module):
                self.run_probe(
                    f"""
import vntts.speech.worker.{module}
for name in ("vntts.speech.worker.{excluded}", "PySide6", "torch", "mlx"):
    if name in sys.modules:
        raise AssertionError(f"Unexpected import of {{name}}")
for name in sys.modules:
    if name.startswith("vntts.speech.backends.") and name.endswith((".backend", "_backend")):
        raise AssertionError(f"Worker loaded {{name}} before selecting a backend")
"""
                )

    def test_selecting_a_streaming_engine_does_not_load_other_engines(self):
        self.run_probe(
            """
from vntts.speech.worker.registry import backend_class

engine = backend_class("fish-s2-pro")
assert engine.name == "fish-s2-pro"
loaded = {
    name for name in sys.modules
    if name.startswith("vntts.speech.backends.") and name.endswith((".backend", "_backend"))
}
assert loaded == {engine.__module__}, loaded
"""
        )

    def test_first_pcm_logging_does_not_load_desktop_setup(self):
        self.run_probe(
            """
from vntts.audio.lifecycle import record_audio_lifecycle

record_audio_lifecycle("first-pcm")
from vntts.support import audio_lifecycle_log
assert audio_lifecycle_log.snapshot()[-1]["operation"] == "first-pcm"
for name in ("vntts.onboarding", "vntts.settings", "vntts.ocr.review"):
    if name in sys.modules:
        raise AssertionError(f"Unexpected import of {name}")
"""
        )

    def run_probe(self, body, *flags):
        root = Path(__file__).resolve().parents[3]
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                *flags,
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1])\n" + body,
                str(root),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
