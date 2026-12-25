import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import MagicMock, Mock, patch

from vntts.profiles import GameProfileStore
from vntts.settings import AppSettings
from vntts.speech.backends.fish.gguf_installation import FishGgufPaths
from vntts.speech.backends.fish.gguf_server import FishServer
from vntts.support import PerformanceLog, RuntimeSupportLog, SupportBundleBuilder


class FishSupportLifecycleTest(unittest.TestCase):
    def test_archive_correlates_requests_and_exit_with_one_server_launch(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        server = FishServer(model_bits=8, startup_timeout=5, request_timeout=5)
        cancelled = Event()
        paths = FishGgufPaths(root / "server.exe", root / "model.gguf")
        first = Mock(pid=321, returncode=None)
        first.poll.return_value = None
        second = Mock(pid=321, returncode=None)
        second.poll.return_value = None
        self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_server._launch_owned_process",
                side_effect=[(first, None), (second, None)],
            )
        )
        socket = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.socket.socket")
        )
        socket.return_value.__enter__.return_value.getsockname.return_value = (
            "",
            32000,
        )
        self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.NativeResourceSampler")
        )
        self.enterContext(patch("vntts.support.performance_log", PerformanceLog()))

        connection = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.http.client.HTTPConnection")
        ).return_value

        def response():
            payload = MagicMock(status=200)
            payload.__enter__.return_value = payload
            if connection.request.call_args.args[0] == "GET":
                payload.read.return_value = json.dumps(
                    {"data": [{"id": identity} for identity in server._ids.values()]}
                ).encode()
                return payload
            payload.readline.side_effect = [
                b'data: {"type":"speech.audio.delta","audio":"AAE="}\n',
                b'data: {"type":"speech.audio.done"}\n',
                b"",
            ]
            return payload

        connection.getresponse.side_effect = response

        def stop(process):
            if process is first:
                process.returncode = 1

        self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_server.terminate_running_process",
                side_effect=stop,
            )
        )

        def render():
            return list(
                server.render(
                    {
                        "input": "private narration",
                        "reference_text": "private reference",
                    },
                    streaming=True,
                    cancelled=cancelled.is_set,
                )
            )

        server.start(paths, cancelled.is_set)
        first_tokens = tuple(server._ids.values())
        self.assertEqual(render(), [b"\x00\x01"])
        self.assertEqual(render(), [b"\x00\x01"])

        def cancel_request():
            cancelled.set()
            raise InterruptedError("request cancelled")

        connection.getresponse.side_effect = cancel_request
        with self.assertRaises(InterruptedError):
            render()
        cancelled.clear()
        connection.getresponse.side_effect = response
        server.start(paths, cancelled.is_set)
        server.stop()

        output = SupportBundleBuilder(
            AppSettings(ocr_diagnostics_directory=str(root / "ocr")),
            RuntimeSupportLog(),
            dependency_probe=dict,
            profile_store_loader=lambda: GameProfileStore(root / "profiles.json"),
        ).build(root / "support.zip")
        with zipfile.ZipFile(output) as archive:
            payload = archive.read("performance.json")
        events = json.loads(payload)["events"]

        start, preview, next_preview, stopped, interrupted, retry, unconfirmed = events
        self.assertEqual(start["operation"], "fish-gguf-server-start")
        self.assertEqual(stopped["operation"], "fish-gguf-server-stop")
        self.assertEqual(interrupted["outcome"], "cancelled")
        self.assertEqual(stopped["outcome"], "complete")
        self.assertEqual(stopped["exit_code"], 1)
        self.assertEqual(unconfirmed["outcome"], "unconfirmed")
        self.assertIsNone(unconfirmed["exit_code"])
        self.assertEqual({event["worker_pid"] for event in events}, {321})
        self.assertEqual(
            {
                event["worker_id"]
                for event in (preview, next_preview, stopped, interrupted)
            },
            {start["worker_id"]},
        )
        self.assertEqual(retry["worker_id"], unconfirmed["worker_id"])
        self.assertNotEqual(start["worker_id"], retry["worker_id"])
        self.assertNotIn(b"private", payload)
        for token in (*first_tokens, *server._ids.values()):
            self.assertNotIn(token.encode(), payload)
