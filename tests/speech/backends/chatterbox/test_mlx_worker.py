"""Exercise the Python 3.12 worker without loading model weights."""

import os
import queue
import struct
import threading
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from vntts.speech.backends.chatterbox.mlx_worker import (
    NanoWorker,
    main,
    read_frame,
    serve,
)
from vntts.speech.worker.bootstrap import write_frame


class FakeModel:
    sr = 24000

    def __init__(self):
        self.references = []
        self.restored = []
        self.closed_threads = []
        self.seeds = []
        self.waiting = threading.Event()
        self.release = threading.Event()
        self.block_next = False
        self.bad_pcm = False

    def prepare_conditionals(self, reference):
        self.references.append(reference)

    def set_conditionals_from_dict(self, conditionals):
        self.restored.append(conditionals)

    def generate_stream(self, text, *, seed=None):
        self.seeds.append(seed)
        try:
            yield np.array([0.25, -0.25], dtype=np.float32)
            if self.block_next:
                self.block_next = False
                self.waiting.set()
                if not self.release.wait(5):
                    raise RuntimeError("test release timed out")
            yield np.array([np.nan] if self.bad_pcm else [0.5], dtype=np.float32)
        finally:
            self.closed_threads.append(threading.get_ident())


def command(kind="render", **values):
    return {
        "type": kind,
        "request_id": "request",
        "voice": "Narrator",
        "text": " Voice   ready. ",
        "seed": None,
        "generation_profile": "default",
        "cache_policy": "bypass",
        "chatterbox_reference": None,
        "chatterbox_reference_identity": None,
        **values,
    }


class NanoWorkerTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name).resolve()
        self.model = FakeModel()
        self.worker = NanoWorker(
            {"model_path": str(self.path)},
            model_factory=lambda *args, **kwargs: self.model,
            load_conditionals=lambda path: {"builtin": True},
        )

    def render(self, **values):
        frames = []
        self.worker.render(
            command(**values),
            threading.Event(),
            lambda header, payload=b"": frames.append((header, payload)),
        )
        return frames

    def test_reference_switching_restores_builtin_and_detects_changed_file(self):
        first = self.path / "first.wav"
        second = self.path / "second.wav"
        first.write_bytes(b"first")
        second.write_bytes(first.read_bytes())
        original = command(
            chatterbox_reference=str(first), chatterbox_reference_identity="first"
        )
        copied = command(
            chatterbox_reference=str(second), chatterbox_reference_identity="first"
        )
        self.assertFalse(self.worker.prime(command()))
        self.assertTrue(self.worker.prime(original))
        self.assertFalse(self.worker.prime(copied))
        stamp = first.stat()
        first.write_bytes(b"other")
        os.utime(first, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        self.render(
            chatterbox_reference=str(first), chatterbox_reference_identity="other"
        )
        self.assertTrue(self.worker.prime(command()))
        self.assertEqual(self.model.references, [str(first), str(first)])
        self.assertEqual(self.model.restored, [{"builtin": True}])

    def test_serve_shares_reference_identity_across_prime_warm_up_and_render(self):
        source = BytesIO()
        first = str(self.path / "first.wav")
        for kind, request_id, path, identity in (
            ("prime", "original", first, "first"),
            ("warm-up", "copy", str(self.path / "copy.wav"), "first"),
            ("render", "changed", first, "other"),
            ("prime", "builtin", None, None),
        ):
            write_frame(
                source,
                command(
                    kind,
                    request_id=request_id,
                    chatterbox_reference=path,
                    chatterbox_reference_identity=identity,
                ),
            )
        # EOF drains queued commands. A shutdown frame would cancel the render.
        source.seek(0)
        frames = []
        serve(self.worker, source, lambda header, payload=b"": frames.append(header))
        self.assertEqual(
            [
                (
                    frame["request_id"],
                    frame["type"],
                    frame["result"]["completion"]
                    if frame["type"] == "result"
                    else frame.get("value"),
                )
                for frame in frames
                if frame["type"] != "chunk"
            ],
            [
                ("original", "primed", True),
                ("copy", "warmed", True),
                ("changed", "result", "complete"),
                ("builtin", "primed", True),
            ],
        )
        self.assertEqual(self.model.references, [first, first])
        self.assertEqual(self.model.restored, [{"builtin": True}])

    def test_real_chunks_and_terminal_diagnostics_preserve_seed(self):
        frames = self.render(seed=23, observe_preparation=True)
        self.assertEqual(
            [frame[0]["type"] for frame in frames],
            ["preparation-phase", "preparation-phase", "chunk", "chunk", "result"],
        )
        self.assertEqual(frames[2][0]["shape"], [2, 1])
        np.testing.assert_array_equal(
            np.frombuffer(frames[2][1], dtype=np.float32), [0.25, -0.25]
        )
        result = frames[-1][0]["result"]
        self.assertEqual(result["completion"], "complete")
        self.assertEqual(result["diagnostics"]["sample_count"], 3)
        self.assertEqual(result["diagnostics"]["chunk_count"], 2)
        self.assertEqual(result["diagnostics"]["seed"], 23)
        self.assertEqual(self.model.seeds, [23])
        self.assertIsNotNone(result["timing"]["first_chunk_ms"])
        self.assertEqual(self.model.closed_threads, [threading.get_ident()])

    def test_cancelled_before_render_emits_only_terminal_result(self):
        event = threading.Event()
        event.set()
        frames = []
        self.worker.render(
            command(), event, lambda header, payload=b"": frames.append(header)
        )
        self.assertEqual([frame["type"] for frame in frames], ["result"])
        self.assertEqual(frames[0]["result"]["completion"], "cancelled")
        self.assertEqual(self.model.seeds, [])

    def test_invalid_pcm_closes_sdk_stream_before_reuse(self):
        self.model.bad_pcm = True
        with self.assertRaisesRegex(ValueError, "invalid mono PCM"):
            self.render()
        self.assertEqual(self.model.closed_threads, [threading.get_ident()])
        self.model.bad_pcm = False
        self.assertEqual(self.render()[-1][0]["result"]["completion"], "complete")

    def test_warm_up_runs_once_and_does_not_replace_priming(self):
        reference = self.path / "ref.wav"
        reference.write_bytes(b"ref")
        warmup = command(
            chatterbox_reference=str(reference), chatterbox_reference_identity="ref"
        )
        self.assertTrue(self.worker.warm_up(warmup))
        self.assertFalse(self.worker.warm_up(warmup))
        self.assertFalse(self.worker.prime(warmup))
        self.assertEqual(self.model.seeds, [None])

    def test_runtime_probe_does_not_construct_model(self):
        source, target = BytesIO(), BytesIO()
        write_frame(
            source,
            {
                "type": "runtime_probe",
                "backend": "chatterbox-nano",
                "runtime_site": str(self.path),
            },
        )
        source.seek(0)
        with (
            patch(
                "vntts.speech.backends.chatterbox.mlx_worker.runtime_health",
                return_value={"device": "metal"},
            ),
            patch("vntts.speech.backends.chatterbox.mlx_worker.NanoWorker") as factory,
        ):
            self.assertEqual(main(input_stream=source, output_stream=target), 0)
        factory.assert_not_called()
        target.seek(0)
        self.assertEqual(
            read_frame(target), {"type": "runtime_health", "device": "metal"}
        )

    def test_async_cancel_closes_inference_on_owning_thread_and_reuses_model(self):
        read_fd, write_fd = os.pipe()
        reader = os.fdopen(read_fd, "rb", buffering=0)
        writer = os.fdopen(write_fd, "wb", buffering=0)
        frames = queue.Queue()
        self.model.block_next = True
        cancellation_events = queue.Queue()
        original_render = self.worker.render

        def capture_render(command, cancelled, emit):
            cancellation_events.put(cancelled)
            return original_render(command, cancelled, emit)

        self.worker.render = capture_render
        serving = threading.Thread(
            target=serve,
            args=(self.worker, reader, lambda header, payload=b"": frames.put(header)),
        )
        serving.start()
        try:
            write_frame(writer, command())
            active_cancel = cancellation_events.get(timeout=5)
            self.assertEqual(frames.get(timeout=5)["type"], "chunk")
            self.assertTrue(self.model.waiting.wait(5))
            write_frame(writer, {"type": "cancel", "request_id": "request"})
            # Queue another request; its reference lookup runs after cancellation.
            write_frame(writer, command(request_id="second"))
            # The receive thread must process cancellation before next() returns.
            self.assertTrue(active_cancel.wait(5))
            self.model.release.set()
            terminal = frames.get(timeout=5)
            if terminal["type"] == "chunk":
                self.fail("cancelled in-flight chunk was emitted")
            self.assertEqual(terminal["result"]["completion"], "cancelled")
            subsequent = [frames.get(timeout=5) for _ in range(3)]
            self.assertEqual(subsequent[-1]["result"]["completion"], "complete")
            self.assertEqual(self.model.closed_threads, [serving.ident, serving.ident])
            write_frame(writer, {"type": "shutdown"})
            serving.join(5)
            self.assertFalse(serving.is_alive())
        finally:
            self.model.release.set()
            writer.close()
            serving.join(5)
            reader.close()


class WorkerFramingTests(unittest.TestCase):
    def test_rejects_malformed_and_truncated_frames(self):
        for data in (
            struct.pack(">I", 0),
            struct.pack(">I", 5) + b"{}",
            struct.pack(">I", 2) + b"[]",
        ):
            with self.subTest(data=data), self.assertRaises((ValueError, EOFError)):
                read_frame(BytesIO(data))


if __name__ == "__main__":
    unittest.main()
