"""HTTP failure handling for the owned audio.cpp process."""

import io
import json
import unittest
from http.client import HTTPResponse, RemoteDisconnected
from threading import Event
from unittest.mock import Mock, patch

from vntts.speech.backends.fish.gguf_server import _MAX_ERROR_BYTES, FishServer
from vntts.speech.errors import TTSInputError


def _response(status, data, *, length=None):
    sock = Mock()
    sock.makefile.return_value = io.BytesIO(
        f"HTTP/1.1 {status} Result\r\n"
        f"Content-Length: {len(data) if length is None else length}\r\n\r\n".encode()
        + data
    )
    response = HTTPResponse(sock)
    response.begin()
    return response


def _error(status, message, kind="server_error"):
    return _response(
        status, json.dumps({"error": {"message": message, "type": kind}}).encode()
    )


class FishServerTest(unittest.TestCase):
    def setUp(self):
        self.server = FishServer(model_bits=8, startup_timeout=1, request_timeout=5)
        self.server._ids = {"streaming": "stream", "offline": "whole"}
        self.process = self.server.process = Mock(pid=321)
        self.cancel = Event()
        self.stop_process = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.terminate_running_process")
        )
        self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.NativeResourceSampler")
        )
        self.record = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.record_background_operation")
        )
        self.connection = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.http.client.HTTPConnection")
        ).return_value

    def test_failed_job_close_still_drains_process_and_preserves_job_for_retry(self):
        job = self.server._job = Mock()
        job.close.side_effect = [OSError("job close failed"), None]
        self.process.returncode = None
        with self.assertRaisesRegex(OSError, "job close failed"):
            self.server.stop()
        self.stop_process.assert_called_once_with(self.process)
        self.assertEqual(self.record.call_args.args[2], "unconfirmed")
        self.assertIsNone(self.server.process)
        self.server.stop()
        self.assertEqual(job.close.call_count, 2)
        self.assertIsNone(self.server._job)
        self.stop_process.assert_called_once()

    def render(self, body=None, *, streaming=False):
        return list(
            self.server.render(
                body or {"input": "private text"},
                streaming=streaming,
                cancelled=self.cancel.is_set,
                queue_id_sha256="b" * 64,
            )
        )

    def test_missing_transcript_keeps_loaded_model_for_next_line(self):
        self.connection.getresponse.side_effect = [
            _error(
                500,
                f"Fish Audio {role} with inline reference audio requires reference_text option",
            )
            for role in ("prepare", "request")
        ] + [
            _response(
                200,
                b'data: {"type":"speech.audio.delta","audio":"AAE="}\n\n'
                b'data: {"type":"speech.audio.done"}\n\n',
            )
        ]
        for transcript in ("", " <|speaker:0|> "):
            with self.assertRaisesRegex(TTSInputError, "reference_text"):
                self.render({"reference_text": transcript}, streaming=True)
            details = self.record.call_args.kwargs
            self.assertEqual(details["http_status"], 500)
            self.assertEqual(details["fish_model_bits"], 8)
            self.assertEqual(details["failure_reason"], "missing_reference_text")
            self.assertEqual(details["queue_id_sha256"], "b" * 64)
            self.assertIs(details["reference_transcript_present"], False)
        self.assertEqual(
            self.render({"reference_text": "private text"}, streaming=True),
            [b"\x00\x01"],
        )
        details = self.record.call_args.kwargs
        self.assertIs(details["reference_transcript_present"], True)
        self.assertNotIn("failure_reason", details)
        self.assertNotIn("private text", repr(self.record.call_args_list))
        self.assertIs(self.server.process, self.process)
        self.stop_process.assert_not_called()

    def test_batch_input_rejected_without_recording_server_text(self):
        for status in (400, 500):
            self.connection.getresponse.return_value = _error(
                status, "private text /private/path", "invalid_request_error"
            )
            with self.assertRaises(TTSInputError) as caught:
                self.render({"requests": [{}, {}]})
            self.assertNotIn("private", str(caught.exception))
            self.assertNotIn("private", repr(self.record.call_args))
            details = self.record.call_args.kwargs
            self.assertEqual(details["failure_reason"], "invalid_request")
            self.assertEqual(details["http_status"], status)
            self.assertNotIn("reference_transcript_present", details)
        self.stop_process.assert_not_called()

    def test_retryable_errors_keep_process_and_limit_error_reads(self):
        oversized = _response(500, b"x" * (_MAX_ERROR_BYTES + 32))
        for response in (
            _error(500, "private text /private/path"),
            _error(503, "CUDA out of memory"),
            _response(429, b"private text"),
            _response(500, b'{"error": "private text"}'),
            _response(500, b"[" * 2000),
            oversized,
        ):
            self.connection.getresponse.return_value = response
            with self.assertRaises(RuntimeError) as caught:
                self.render()
            self.assertNotIsInstance(caught.exception, TTSInputError)
            self.assertNotIn("private", str(caught.exception))
            self.assertNotIn("private", repr(self.record.call_args))
            details = self.record.call_args.kwargs
            self.assertEqual(details["failure_reason"], "server_error")
            self.assertEqual(details["http_status"], response.status)
            self.assertIs(self.server.process, self.process)
        self.assertGreater(oversized.length, 0)
        self.stop_process.assert_not_called()

    def test_poisoned_cuda_context_is_discarded(self):
        self.connection.getresponse.return_value = _error(
            500, "CUDA error: device-side assert triggered /private/path"
        )
        with self.assertRaisesRegex(RuntimeError, "CUDA") as caught:
            self.render()
        self.assertNotIn("private", str(caught.exception))
        self.assertEqual(self.record.call_args.kwargs["failure_reason"], "fatal_cuda")
        self.stop_process.assert_called_once_with(self.process)
        self.assertIsNone(self.server.process)

    def test_broken_error_response_stops_server(self):
        self.connection.getresponse.return_value = _response(400, b"{", length=80)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.render()
        self.assertEqual(
            self.record.call_args.kwargs["failure_reason"], "protocol_error"
        )
        self.stop_process.assert_called_once_with(self.process)

    def test_disconnect_stops_server(self):
        self.connection.getresponse.side_effect = RemoteDisconnected()
        with self.assertRaises(RemoteDisconnected):
            self.render()
        details = self.record.call_args.kwargs
        self.assertEqual(details["failure_reason"], "transport_error")
        self.assertNotIn("http_status", details)
        self.stop_process.assert_called_once_with(self.process)

    def test_cancellation_takes_precedence_over_rejection(self):
        def cancel_and_reject():
            self.cancel.set()
            return _error(400, "invalid", "invalid_request_error")

        self.connection.getresponse.side_effect = cancel_and_reject
        with self.assertRaises(InterruptedError):
            self.render()
        self.assertEqual(self.record.call_args.args[2], "cancelled")
        self.assertEqual(self.record.call_args.kwargs["failure_reason"], "cancelled")
        self.stop_process.assert_called_once_with(self.process)

    def test_deadline_takes_precedence_over_rejection(self):
        with patch(
            "vntts.speech.backends.fish.gguf_server.monotonic", return_value=0
        ) as clock:

            def reject_after_timeout():
                clock.return_value = 10
                return _error(400, "invalid", "invalid_request_error")

            self.connection.getresponse.side_effect = reject_after_timeout
            with self.assertRaises(TimeoutError):
                self.render()
        self.assertEqual(self.record.call_args.kwargs["failure_reason"], "timeout")
        self.stop_process.assert_called_once_with(self.process)
