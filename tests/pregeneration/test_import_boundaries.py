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

for modules in (
    pkgutil.walk_packages(jobs.__path__, "vntts.pregeneration.jobs."),
    pkgutil.walk_packages(playback.__path__, "vntts.pregeneration.playback."),
):
    for module in modules:
        importlib.import_module(module.name)
        for forbidden in ("PySide6", "vntts.pregeneration.ui"):
            if forbidden in sys.modules:
                raise AssertionError(f"{module.name} loaded {forbidden}")
"""
        self.run_probe(probe)

    def test_pocket_readiness_fixture_does_not_import_desktop_consumers(self):
        self.run_probe("""
import sys

sys.path.insert(0, sys.argv[1])
from tests.pocket_model_fixtures import pocket_model_readiness, public_pocket_model_readiness

with pocket_model_readiness(True), public_pocket_model_readiness(False):
    from vntts.speech.backends.pocket import model
    assert model.pocket_model_ready()
    assert not model.pocket_public_assets_status().ready

for name in ("PySide6", "vntts.controller", "vntts.pregeneration.ui"):
    if name in sys.modules:
        raise AssertionError(f"Pocket test fixture loaded {name}")
""")

    def test_reference_recognition_does_not_load_diagnostic_reports(self):
        self.run_probe("""
import sys
import threading

sys.path.insert(0, sys.argv[1])
from vntts.reference_transcripts import ReferenceTranscriber

cancelled = threading.Event()
cancelled.set()
assert ReferenceTranscriber().recognize(b"", cancelled) is None
for name in (
    "vntts.authoring.robustness_asr",
    "vntts.authoring.robustness_corpus",
    "vntts.authoring.bulk_generation",
    "transformers",
):
    if name in sys.modules:
        raise AssertionError(f"Cancelled reference recognition loaded {name}")
""")

    def run_probe(self, probe):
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
