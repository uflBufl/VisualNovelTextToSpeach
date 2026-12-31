"""Exercise the Fish client against an owned loopback server without a GPU."""

import base64
import io
import json
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from tests.speech.backends.fakes import native_stub_command
from vntts.speech.backends.fish.gguf_backend import FishGgufVoiceRouterBackend
from vntts.speech.backends.fish.gguf_installation import FishGgufPaths
from vntts.speech.backends.fish.gguf_server import RATE, _launch_owned_process
from vntts.speech.backends.fish.model import (
    MODEL_GGUF,
    MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8,
    MODEL_GGUF_Q8_IDENTITY,
    MODEL_IDENTITY,
)
from vntts.speech.errors import TTSConfigurationError, TTSInputError, TTSSynthesisError
from vntts.speech.presentation import speech_runtime_label
from vntts.speech.synthesis import SynthesisCompletion, SynthesisRequest
from vntts.speech.worker.factories import (
    FishWorkerHandoff,
    RetainedWorkerRuntime,
    create_fish_worker_backend,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_SERVER = r"""
import base64, io, json, os, sys, time, wave
from pathlib import Path
from http.server import BaseHTTPRequestHandler
from socketserver import TCPServer
config=json.loads(Path(sys.argv[1]).read_bytes())
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/v1/models'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({'data':config['models']}).encode())
    def do_POST(self):
        assert self.path in ('/v1/audio/speech', '/v1/tasks/batch')
        body=json.loads(self.rfile.read(int(self.headers['content-length'])))
        with open('requests.jsonl', 'a', encoding='utf-8') as out:
            print(json.dumps(body), file=out)
        if body.get('input','').endswith('Reject'):
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":{"type":"invalid_request_error","message":"private response"}}')
            return
        if body.get('input','').endswith('Wait'):
            marker = Path('pending.tmp')
            marker.write_text(str(os.getpid()), encoding='ascii')
            marker.rename('pending')
            time.sleep(20)
        self.send_response(200)
        self.end_headers()
        pcm=b'\x00\x40' * 2048
        if self.path == '/v1/tasks/batch':
            for index in (1, 0):
                buf=io.BytesIO()
                with wave.open(buf,'wb') as wav:
                    wav.setparams((1,2,44100,0,'NONE',''))
                    wav.writeframes(pcm * (index+1))
                if 'Duplicate' in body['requests'][0]['text']:
                    index=0
                payload=json.dumps({'type':'task.batch.result','index':index,'result':{'audio':base64.b64encode(buf.getvalue()).decode()}})
                self.wfile.write(b'data: ' + payload.encode() + b'\n\n')
            self.wfile.write(b'data: {"type":"task.batch.done","result_count":2}\n\ndata: [DONE]\n\n')
        elif body.get('stream_format') == 'sse':
            for index in range(2):
                payload=json.dumps({'type':'speech.audio.delta','audio':base64.b64encode(pcm).decode()})
                self.wfile.write(b'data: ' + payload.encode() + b'\n\n')
                if body['input'].endswith('Incomplete'):
                    return
            self.wfile.write(b'data: {"type":"speech.audio.done"}\n\ndata: [DONE]\n\n')
        else:
            buf=io.BytesIO()
            with wave.open(buf,'wb') as wav:
                wav.setparams((1,2,44100,0,'NONE',''))
                wav.writeframes(pcm * (body['max_tokens'] - 1 if body['input'].endswith('Limit') else 2))
            self.wfile.write(buf.getvalue())
# Serve HTTP on the numeric loopback address without HTTPServer's reverse DNS lookup.
TCPServer((config['host'], config['port']), Handler).serve_forever()
"""


class FishGgufBackendTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        source = self.root / "sample.flac"
        sf.write(source, np.full((2205, 2), 0.1), RATE // 2)
        self.registry = CharacterVoiceRegistry(
            [
                CharacterVoice(
                    character="Ada",
                    speaker="reference",
                    references=(source,),
                    reference_transcript="My reference.",
                )
            ]
        )
        self.platform = self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_backend.is_windows_x64",
                return_value=True,
            )
        )
        self.enterContext(
            patch("vntts.speech.backends.fish.model.is_windows_x64", return_value=True)
        )
        self.paths = self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_backend.fish_gguf_paths",
                return_value=FishGgufPaths(
                    self.root / "server.exe", self.root / "fish.gguf"
                ),
            )
        )
        self.metrics = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.record_background_operation")
        )
        self.sampler = self.enterContext(
            patch("vntts.speech.backends.fish.gguf_server.NativeResourceSampler")
        )
        self.sampler.return_value.start.return_value.finish.return_value = {
            "gpu": {
                "boards": [{"vram_total_bytes": 8192, "vram_used_bytes_peak": 6200}]
            }
        }
        self.launches = []

        def launch(args, **options):
            self.assertEqual(args[1::2], ["--config", "--no-ui"])
            self.launches.append(json.loads(Path(args[2]).read_bytes()))
            self.last_server, job = _launch_owned_process(
                native_stub_command(_SERVER, args[2]), **options
            )
            return self.last_server, job

        self.enterContext(
            patch(
                "vntts.speech.backends.fish.gguf_server._launch_owned_process", launch
            )
        )
        self.options = dict(
            model_name=MODEL_GGUF_IDENTITY,
            persistent_audio_cache_directory=self.root / "cache",
            startup_timeout=5,
            request_timeout=5,
        )

    def backend(self, **kw):
        backend = create_fish_worker_backend(self.registry, **self.options, **kw)
        self.assertIsInstance(backend, FishGgufVoiceRouterBackend)
        self.addCleanup(backend.shutdown)
        return backend

    def requests(self):
        return [
            json.loads(row)
            for row in (self.root / "requests.jsonl").read_text().splitlines()
        ]

    def test_preview_live_and_offline_share_one_process_and_handoff(self):
        output = MagicMock()
        playback = output.OutputStream.return_value.__enter__.return_value
        playback.write.return_value = False
        backend = self.backend(audio_output=output)
        self.assertEqual(backend.model_identity, MODEL_GGUF_IDENTITY)
        self.assertIsNone(backend.process)
        self.assertIn("still loading", speech_runtime_label(backend))
        request = SynthesisRequest("Ada", "Hello", seed=0, preview=True)
        stream = backend.render(request)
        self.assertEqual(len(next(stream).pcm), 2048)
        result = stream.collect()
        self.assertEqual(speech_runtime_label(backend), "Compute: CUDA")
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.sample_rate, RATE)
        self.assertEqual(result.pcm.shape, (4096, 1))
        np.testing.assert_array_equal(result.pcm, 0.5)
        process = backend.process
        self.assertTrue(backend.speak("Ada", "Reading now"))
        self.assertEqual(len(playback.write.call_args.args[0]), 4096)
        backend.render(request).collect()
        handoff = FishWorkerHandoff(backend)
        self.assertIs(
            handoff.claim(
                self.registry, self.root / "stories", {"model_name": MODEL_GGUF}
            ),
            backend,
        )
        handoff.close()
        self.assertIs(backend.process, process)
        self.assertEqual(speech_runtime_label(backend), "Compute: CUDA")
        self.assertEqual(len(self.requests()), 2)
        story = replace(
            request,
            text="Story",
            seed=11,
            preview=False,
            instruction="Previous lines: not spoken",
        )
        result = backend.render(story).collect()
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(len(result.pcm), 4096)
        self.assertEqual(self.sampler.call_count, 2)
        self.assertEqual(self.metrics.call_args.kwargs["device_free_bytes"], 1992)
        self.assertEqual(self.metrics.call_args.kwargs["fish_model_bits"], 4)
        self.assertGreater(self.metrics.call_args.kwargs["real_time_factor"], 0)
        self.assertEqual(self.metrics.call_args.kwargs["audio_ms"], 93)
        self.assertNotIn("My reference.", repr(self.metrics.call_args_list))
        self.assertEqual(len(self.launches), 1)
        config = self.launches[0]
        self.assertEqual(config["backend"], "cuda")
        self.assertEqual(config["host"], "127.0.0.1")
        self.assertEqual(config["max_loaded_models"], 1)
        self.assertTrue(config["lazy_load"])
        streaming, offline = config["models"]
        self.assertEqual([streaming["mode"], offline["mode"]], ["streaming", "offline"])
        self.assertEqual(
            offline["session_options"]["fish_audio.codec_window_frames"], 32
        )
        preview, live, whole = self.requests()
        self.assertEqual(preview["seed"], 0)
        self.assertEqual(live["stream_format"], "sse")
        self.assertEqual(preview["model"], streaming["id"])
        self.assertEqual(whole["model"], offline["id"])
        self.assertNotIn("stream_format", whole)
        self.assertEqual(whole["input"], "<|speaker:0|>Story")
        self.assertEqual(whole["reference_text"], "My reference.")
        self.assertEqual(whole["seed"], 11)
        self.assertNotIn("Previous lines", json.dumps(whole))
        with wave.open(
            io.BytesIO(base64.b64decode(whole["voice_ref"]["data"])), "rb"
        ) as wav:
            self.assertEqual(
                (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()),
                (1, 2, RATE),
            )
        backend.shutdown()
        self.assertIsNotNone(process.poll())
        self.assertIn("not running", speech_runtime_label(backend))

    def test_retained_worker_restarts_and_does_not_reuse_audio_across_precisions(self):
        runtime = RetainedWorkerRuntime("fish-s2-pro")
        self.addCleanup(runtime.shutdown)
        options = self.options.copy()
        del options["model_name"]
        q4 = runtime(self.registry, **options)
        self.assertEqual(q4.model_identity, MODEL_GGUF_IDENTITY)
        request = SynthesisRequest("Ada", "Same line", seed=3)
        q4_key = q4.synthesis_key(request)
        q4.render(request).collect()
        process = q4.process
        self.assertEqual(self.paths.call_args.args, (MODEL_GGUF,))
        for alias in (MODEL_IDENTITY, MODEL_GGUF, MODEL_GGUF_IDENTITY):
            self.assertIs(
                runtime(self.registry, **options, model_name=alias).process, process
            )
        q8 = runtime(self.registry, **options, model_name=MODEL_GGUF_Q8_IDENTITY)
        self.assertIsNotNone(process.poll())
        self.assertEqual(q8.model_identity, MODEL_GGUF_Q8_IDENTITY)
        self.assertNotEqual(q4_key, q8.synthesis_key(request))
        q8_path = self.root / "q8.gguf"
        self.paths.return_value = FishGgufPaths(self.root / "server.exe", q8_path)
        with patch(
            "vntts.speech.backends.fish.gguf_backend.record_background_operation"
        ) as startup:
            q8.render(request).collect()
        self.assertEqual(self.paths.call_args.args, (MODEL_GGUF_Q8,))
        self.assertEqual(len(self.requests()), 2)
        self.assertEqual(
            {model["path"] for model in self.launches[-1]["models"]}, {str(q8_path)}
        )
        self.assertEqual(startup.call_args.kwargs["fish_model_bits"], 8)
        self.assertEqual(self.metrics.call_args.kwargs["fish_model_bits"], 8)
        self.assertIs(
            runtime(self.registry, **options, model_name=MODEL_GGUF_Q8).process,
            q8.process,
        )

    def test_q8_preview_installs_and_hands_off_only_the_selected_model(self):
        self.options["model_name"] = MODEL_GGUF_Q8
        backend = self.backend(allow_download=True)
        with patch(
            "vntts.speech.backends.fish.gguf_backend.ensure_fish_gguf",
            return_value=self.paths.return_value,
        ) as install:
            backend.render(SynthesisRequest("Ada", "Preview", preview=True)).collect()
        self.assertEqual(install.call_args.args, (MODEL_GGUF_Q8,))
        self.paths.assert_not_called()
        process = backend.process
        handoff = FishWorkerHandoff(backend)
        self.assertIs(
            handoff.claim(
                self.registry,
                self.root / "stories",
                {"model_name": MODEL_GGUF_Q8_IDENTITY},
            ),
            backend,
        )
        self.assertIs(backend.process, process)
        self.assertIsNone(
            FishWorkerHandoff(backend).claim(self.registry, self.root, {})
        )
        self.assertIsNotNone(process.poll())

    def test_device_confirmation_belongs_to_the_worker_that_generated_audio(self):
        runtime = RetainedWorkerRuntime("fish-s2-pro")
        self.addCleanup(runtime.shutdown)
        lease = runtime(self.registry, **self.options)
        rejected = SynthesisRequest("Ada", "Reject")
        with self.assertRaises(TTSInputError):
            lease.render(rejected).collect()
        self.assertIsNone(lease.process.poll())
        self.assertIn("still loading", speech_runtime_label(lease))
        lease.render(SynthesisRequest("Ada", "First line")).collect()
        self.assertEqual(speech_runtime_label(lease), "Compute: CUDA")
        with self.assertRaises(TTSInputError):
            lease.render(rejected).collect()
        self.assertEqual(speech_runtime_label(lease), "Compute: CUDA")
        process = lease.process
        process.terminate()
        process.wait(timeout=5)
        self.assertIn("not running", speech_runtime_label(lease))
        with self.assertRaises(TTSInputError):
            lease.render(rejected).collect()
        self.assertIsNot(lease.process, process)
        self.assertIn("still loading", speech_runtime_label(lease))
        lease.render(SynthesisRequest("Ada", "Next line")).collect()
        self.assertEqual(speech_runtime_label(lease), "Compute: CUDA")

    def test_recording_without_words_keeps_audio_in_preview_story_and_batch(self):
        source = self.root / "sample.flac"
        self.registry = CharacterVoiceRegistry(
            [
                CharacterVoice("Ada", "reference", reference=source),
                CharacterVoice(
                    "Eve", "reference", reference=source, reference_transcript=""
                ),
                CharacterVoice(
                    "Sam",
                    "reference",
                    reference=source,
                    reference_transcript="Actual words.",
                ),
            ]
        )
        backend = self.backend()
        preview = SynthesisRequest("Ada", "Preview", preview=True)
        story = SynthesisRequest("Eve", "Story", queue_id_sha256="b" * 64)
        for request in (preview, story):
            result = backend.render(request).collect()
            self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
            details = self.metrics.call_args.kwargs
            self.assertFalse(details["reference_transcript_present"])
            self.assertEqual(details["queue_id_sha256"], request.queue_id_sha256)
        backend.render_batch([story, SynthesisRequest("Sam", "Another line")])
        first, second, batch = self.requests()
        blank, known = batch["requests"]
        self.assertEqual(known["reference_text"], "Actual words.")
        for body in (first, second, blank):
            self.assertEqual(body["reference_text"], "<|speaker:0|>")
            self.assertEqual(body["voice_ref"], known["voice_ref"])
        self.assertIsNone(self.registry.resolve("Ada").reference_transcript)
        self.assertEqual(self.registry.resolve("Eve").reference_transcript, "")

    def test_rejected_input_reaches_stories_without_restarting_or_leaking_text(self):
        backend = self.backend()
        backend.render(SynthesisRequest("Ada", "Warm up")).collect()
        process = backend.process
        bad = SynthesisRequest("Ada", "Reject", queue_id_sha256="a" * 64)
        with self.assertRaises(TTSInputError) as caught:
            backend.render(bad).collect()
        details = self.metrics.call_args.kwargs
        self.assertEqual(details["http_status"], 400)
        self.assertEqual(details["failure_reason"], "invalid_request")
        self.assertEqual(details["queue_id_sha256"], bad.queue_id_sha256)
        self.assertTrue(details["reference_transcript_present"])
        self.assertNotIn("private response", str(caught.exception))
        self.assertNotIn("private response", repr(details))
        self.assertNotIn("Reject", repr(details))
        self.assertNotIn("queue_id_sha256", self.requests()[1])
        result = backend.render(SynthesisRequest("Ada", "Next line")).collect()
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertIs(backend.process, process)
        self.assertEqual(len(self.launches), 1)

    def test_reference_over_the_inline_limit_is_rejected_before_startup(self):
        source = self.root / "long.wav"
        sf.write(source, np.zeros(60 * 8000, dtype=np.float32), 8000)
        self.registry = CharacterVoiceRegistry(
            [CharacterVoice("Ada", "reference", reference=source)]
        )
        backend = self.backend()
        with self.assertRaisesRegex(TTSInputError, "5 MiB"):
            backend.render(SynthesisRequest("Ada", "Hello")).collect()
        self.assertIsNone(backend.process)

    def test_cancel_during_blocking_offline_inference_stops_process_and_can_retry(self):
        backend = self.backend()
        pending = self.root / "pending"
        request = SynthesisRequest("Ada", "Wait", cancellation=pending.exists)
        result = backend.render(request).collect()
        self.assertEqual(result.completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(int(pending.read_text(encoding="ascii")), self.last_server.pid)
        self.assertIsNotNone(self.last_server.returncode)
        self.assertIsNone(backend.process)
        self.assertEqual(
            backend.render(SynthesisRequest("Ada", "Retry")).collect().completion,
            SynthesisCompletion.COMPLETE,
        )
        self.assertEqual(len(self.launches), 2)

    def test_long_response_passes_the_old_transport_ceiling_and_respects_text_budget(
        self,
    ):
        backend = self.backend()
        text = "The wind was still. " * 19 + "Limit"
        result = backend.render(SynthesisRequest("Ada", text)).collect()
        self.assertIs(result.completion, SynthesisCompletion.LIMITED)
        self.assertGreater(result.limits.max_tokens, 512)
        self.assertGreater(len(result.pcm), 30 * result.sample_rate)
        self.assertEqual(
            len(result.pcm), round(result.limits.max_audio_seconds * result.sample_rate)
        )

    def test_incomplete_stream_and_limited_generation_are_never_cached(self):
        backend = self.backend()
        with self.assertRaisesRegex(TTSSynthesisError, "Incomplete"):
            backend.render(
                SynthesisRequest("Ada", "Incomplete", preview=True)
            ).collect()
        self.assertIsNone(backend.process)
        for _ in range(2):
            result = backend.render(SynthesisRequest("Ada", "Limit")).collect()
            self.assertEqual(result.completion, SynthesisCompletion.LIMITED)
        self.assertEqual(len(self.requests()), 3)

    def test_cancelled_first_preview_does_not_poison_next_preview_or_load_early(self):
        cancelled = Event()
        cancelled.set()
        backend = self.backend(startup_cancellation=cancelled)
        request = SynthesisRequest("Ada", "Try", cancellation=cancelled, preview=True)
        self.assertEqual(
            backend.render(request).collect().completion, SynthesisCompletion.CANCELLED
        )
        self.paths.assert_not_called()
        self.assertEqual(
            backend.render(replace(request, cancellation=Event())).collect().completion,
            SynthesisCompletion.COMPLETE,
        )
        process = backend.process
        self.assertIsNone(
            FishWorkerHandoff(backend).claim(
                self.registry, self.root, {"model_name": MODEL_GGUF_Q8}
            )
        )
        self.assertIsNotNone(process.poll())

    def test_offline_native_batch_reorders_results_and_rejects_duplicate_indices(self):
        backend = self.backend()
        requests = [
            SynthesisRequest("Ada", "Short", seed=3),
            SynthesisRequest("Ada", "Longer", seed=5),
        ]
        results = backend.render_batch(requests)
        self.assertEqual(speech_runtime_label(backend), "Compute: CUDA")
        self.assertEqual([len(result.pcm) for result in results], [2048, 4096])
        self.assertTrue(
            all(result.completion is SynthesisCompletion.COMPLETE for result in results)
        )
        bodies = self.requests()[0]["requests"]
        self.assertEqual([body["seed"] for body in bodies], [3, 5])
        self.assertEqual(
            [body["text"] for body in bodies],
            ["<|speaker:0|>Short", "<|speaker:0|>Longer"],
        )
        with self.assertRaisesRegex(TTSSynthesisError, "batch response"):
            backend.render_batch([replace(requests[0], text="Duplicate"), requests[1]])
        self.assertIsNone(backend.process)
        self.assertIsNone(backend.runtime_status)

    def test_retained_runtime_and_platform_gate(self):
        runtime = RetainedWorkerRuntime("fish-s2-pro")
        self.addCleanup(runtime.shutdown)
        lease = runtime(self.registry, **self.options)
        self.assertIsNone(lease.process)
        self.assertIs(runtime(self.registry, **self.options)._backend, lease._backend)
        self.platform.return_value = False
        with self.assertRaisesRegex(TTSConfigurationError, "Windows"):
            self.backend()
