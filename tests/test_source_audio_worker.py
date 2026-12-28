import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event

from vntts.source_audio_worker import (
    SourceAudioSemanticWorker,
    SourceAudioWorkerCancelled,
)

_WORKER = """
import sys
import time
from types import SimpleNamespace

from vntts.games.reverse1999 import source_transcription as semantics
from vntts.speech import parakeet
from r1999extractor.source_audio_progress import report_source_audio_progress
from vntts.source_audio_worker import main

class Transcriber:
    def __init__(self, path):
        self.content = (path / "weights").read_text()

    def __call__(self, _payload):
        return self.content

def publish(story, _bank, _evidence, output, _model, *, transcriber, progress, **kwargs):
    report_source_audio_progress(progress, "semantics", 0, 1)
    if story.name == "wait":
        time.sleep(60)
    if story.name != "cached":
        output.write_text(transcriber(b"sample"))
    report_source_audio_progress(progress, "semantics", 1, 1)
    return SimpleNamespace(metadata={})

parakeet.ParakeetTranscriber = Transcriber
semantics.publish_source_audio_semantic_evidence = publish
raise SystemExit(main())
"""


class SourceAudioSemanticWorkerTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.model = self.root / "model"
        self.model.mkdir()
        (self.model / "weights").write_text("first model")
        self.processes = []

        def start(*args, **kwargs):
            process = subprocess.Popen(*args, **kwargs)
            self.processes.append((process, Path(kwargs["env"]["TMPDIR"])))
            return process

        self.worker = SourceAudioSemanticWorker(start)
        self.addCleanup(self.worker.close)

    def run_request(self, name, *, cancellation=None, report=lambda _: None):
        return self.worker.run(
            (sys.executable, "-c", _WORKER),
            [
                "--story-index",
                str(self.root / name),
                "--bank-index",
                str(self.root / "banks"),
                "--model",
                str(self.model),
                "--evidence-output",
                str(self.root / "evidence"),
                "--story-output",
                str(self.root / "output"),
            ],
            cancellation,
            report,
            environment=dict(os.environ),
        )

    def test_retains_model_for_uncached_requests_until_snapshot_changes(self):
        self.assertEqual(self.run_request("cached"), ("unused", None))
        state, load_ms = self.run_request("first")
        self.assertEqual(state, "loaded")
        self.assertIsNotNone(load_ms)
        self.assertEqual(self.run_request("second"), ("reused", None))
        self.assertEqual((self.root / "output").read_text(), "first model")
        (self.model / "weights").write_text("replacement model")
        self.assertEqual(self.run_request("changed")[0], "loaded")
        self.assertEqual((self.root / "output").read_text(), "replacement model")
        ((process, scratch),) = self.processes
        self.assertIsNone(process.poll())
        self.worker.close()
        self.assertFalse(scratch.exists())
        self.assertIsNotNone(process.poll())

    def test_cancelled_request_stops_worker_and_next_request_reloads(self):
        self.run_request("first")
        cancellation = Event()
        with self.assertRaises(SourceAudioWorkerCancelled):
            self.run_request(
                "wait", cancellation=cancellation, report=lambda _: cancellation.set()
            )
        ((process, scratch),) = self.processes
        self.assertFalse(scratch.exists())
        self.assertIsNotNone(process.poll())
        self.assertEqual(self.run_request("second")[0], "loaded")
        self.assertEqual(len(self.processes), 2)
