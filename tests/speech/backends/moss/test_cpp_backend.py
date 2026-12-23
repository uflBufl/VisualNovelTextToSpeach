"""Exercise the C++ adapter over HTTP and real child-process lifecycle, without weights."""

import base64
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from threading import TIMEOUT_MAX, Event, Lock, Thread
from unittest.mock import Mock, patch

import numpy as np
import psutil
import soundfile as sf

from scripts import moss_native_pause_probe as native_probe
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts.authoring.generation_failures import (
    IncompleteSynthesisError,
    failure_record,
)
from vntts.onboarding import OnboardingDiagnostics
from vntts.path_safety import open_regular_binary
from vntts.settings import AppSettings
from vntts.speech.backends.moss.cpp_backend import (
    MossCppVoiceRouterBackend,
    _aux_cpu_workers,
    _diagnostic_file_size,
    _http_failure_message,
    _native_stage_timings,
    _normalize_reference_audio,
    _read_native_log_tail,
    _runtime_status_from_log,
    _startup_failure_category,
    moss_cpp_paths,
)
from vntts.speech.backends.native_process import _launch_owned_process
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.runtime.preparation import run_runtime_command
from vntts.speech.synthesis import SynthesisCompletion, SynthesisRequest
from vntts.speech.worker.factories import create_moss_worker_backend
from vntts.support import NativeSpeechLog, RuntimeSupportLog, SupportBundleBuilder
from vntts.tts_benchmark import main as benchmark_main
from vntts.voices import CharacterVoiceRegistry

# Independent protocol peer: only the native executable is substituted. HTTP,
# WAV parsing, sampling, cache publication, cancellation and shutdown are real.
SERVER = r"""
import sys, time
from pathlib import Path
root = Path(__file__).parent
legacy = (root / 'legacy-runtime').exists()
adaptive = (root / 'adaptive-runtime').exists()
if '--help' in sys.argv:
    if (root / 'slow-help').exists():
        (root / 'help-started').touch()
        time.sleep(30)
    print('Usage: --model PATH --n-gpu-layers N' + ('' if legacy else ' --voice-dir DIR --voice-cache-key KEY') + (' --capabilities-json' if adaptive else ''), file=sys.stderr)
    sys.exit(0)
if '--capabilities-json' in sys.argv:
    import json
    if (root / 'capabilities-stderr').exists():
        print('ggml_vulkan: found 1 Vulkan devices:', file=sys.stderr)
    print(json.dumps({} if (root / 'adaptive-invalid').exists() else {
        'schema': 'vntts.openmoss.capabilities', 'version': 1,
        'vulkan_optional': True,
        'vulkan_available': not (root / 'no-vulkan').exists(),
        'local_gpu': True, 'aux_cpu_threads': True,
        'aux_cpu_threads_default': 4, 'aux_cpu_threads_min': 1,
        'aux_cpu_threads_max': 16, 'persistent_voice_codes': True,
    }))
    sys.exit(0)
if legacy and '--voice-dir' in sys.argv: sys.exit('unknown arg: --voice-dir')
if adaptive and '--local-gpu' in sys.argv and (root / 'fail-local-gpu').exists():
    print('VNTTS_STARTUP_FAILURE_JSON={"category":"local_gpu"}', flush=True)
    sys.exit(23)
if adaptive and sys.argv[sys.argv.index('--n-gpu-layers') + 1] == '-1' and (root / 'fail-vulkan').exists():
    print('VNTTS_STARTUP_FAILURE_JSON={"category":"vulkan_allocation"}', flush=True)
    sys.exit(24)
if adaptive and (root / 'fail-unknown').exists():
    print('VNTTS_STARTUP_FAILURE_JSON={"category":"model_corrupt"}', flush=True)
    sys.exit(25)
import base64, hashlib, io, json, wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer
port = int(sys.argv[sys.argv.index('--port') + 1])
voice_dir = None if '--voice-dir' not in sys.argv else Path(sys.argv[sys.argv.index('--voice-dir') + 1])
voice_cache_key = None if '--voice-cache-key' not in sys.argv else sys.argv[sys.argv.index('--voice-cache-key') + 1]
if voice_dir is not None: voice_dir.mkdir(parents=True, exist_ok=True)
codes_cache = {}
startup_log = root / 'startup.log'
if startup_log.exists(): print(startup_log.read_text(), flush=True)
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if (root / 'info-error').exists():
            self.send_response(500)
            self.end_headers()
            self.wfile.write((root / 'info-error').read_bytes())
            return
        self.send_response(200)
        self.end_headers()
        info = dict(
            architecture='moss_tts_local', sampling_rate=48000, n_channels=2,
            n_vq=12, codec_loaded=True, version='0.2.0' if legacy else '0.3.0',
            voice_registry=voice_dir is not None and not (root / 'disable-registry').exists(),
            persistent_voice_codes=voice_cache_key is not None,
        )
        if adaptive and '--aux-cpu-threads' in sys.argv:
            layers = int(sys.argv[sys.argv.index('--n-gpu-layers') + 1])
            workers = int(sys.argv[sys.argv.index('--aux-cpu-threads') + 1])
            info['placement'] = dict(
                backbone='CPU' if layers == 0 else 'Vulkan GPU',
                local='Vulkan GPU' if '--local-gpu' in sys.argv else 'CPU',
                auxiliary='CPU', device=None if layers == 0 else 'Test Vulkan GPU',
                gpu_layers=0 if layers == 0 else 37,
                aux_cpu_threads=workers,
            )
        self.wfile.write(json.dumps(info).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        (root / 'request.json').write_text(json.dumps(body))
        with (root / 'requests.jsonl').open('a') as requests:
            requests.write(json.dumps(body) + '\n')
        if 'voice' in body:
            assert 'reference_wav_b64' not in body and 'ref_text' not in body
            voice_id = body['voice']
            if voice_id not in codes_cache:
                wav = (voice_dir / (voice_id + '.wav')).read_bytes()
                assert hashlib.sha256(wav).hexdigest() == voice_id
                assert wav.startswith(b'RIFF')
                assert json.loads((voice_dir / (voice_id + '.json')).read_text()) == {}
                cache = voice_dir / (voice_id + '.codes')
                cache_value = f'{voice_cache_key}:{hashlib.sha256(wav).hexdigest()}'
                if voice_cache_key and cache.exists() and cache.read_text() == cache_value:
                    (root / 'restored.json').write_text(json.dumps([voice_id]))
                    print(f"[server] voice '{voice_id}' restored: 10 frames (persistent codes)", flush=True)
                else:
                    cache.write_text(cache_value)
                    (root / 'encoded.json').write_text(json.dumps([*codes_cache, voice_id]))
                    print(f"[server] voice '{voice_id}' encoded: 10 frames in 0.40s (now cached)", flush=True)
                codes_cache[voice_id] = True
            print('[generate] reference: 10 frames (cached codes)', flush=True)
        if body['text'] == 'Wait.': time.sleep(30)
        if body['text'] == 'Fail.':
            self.send_response(500)
            self.end_headers()
            failure = root / 'failure-response'
            self.wfile.write(failure.read_bytes() if failure.exists() else b'failed generation')
            return
        audio = io.BytesIO()
        with wave.open(audio, 'wb') as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(48000)
            sample = b'\x00\x10\x00\x10' if (root / 'audition').exists() else b'\x00\x10\x00\xf0'
            wav.writeframes(sample * 4800)
        self.send_response(200)
        self.send_header('Content-Type', 'audio/wav')
        self.send_header('X-MOSS-Audio-Frames', str(
            body['sampling']['max_audio_frames'] if body['text'] == 'Limit.' or (
                (root / 'audition').exists() and body['sampling']['seed'] == 1) else 2))
        if not (root / 'missing-timings').exists():
            self.send_header('X-MOSS-Generate-Seconds', '1.25')
            self.send_header('X-MOSS-Decode-Seconds', '0.125')
            print('[generate] prefill done in 0.05s', flush=True)
        if (root / 'phase-timings').exists():
            self.send_header('X-MOSS-Backbone-Seconds', '0.5')
            self.send_header('X-MOSS-Frame-Decoder-Seconds', '0.6')
            self.send_header('X-MOSS-Input-Embedding-Seconds', '0.02')
        self.end_headers()
        data = audio.getvalue()
        self.wfile.write(data[:50] if body['text'] == 'Truncated.' else data)
class LoopbackServer(HTTPServer):
    def server_bind(self):
        # This protocol peer has no need for HTTPServer's reverse-DNS lookup.
        TCPServer.server_bind(self)
        self.server_name = 'localhost'
        self.server_port = self.server_address[1]
LoopbackServer(('127.0.0.1', port), Handler).serve_forever()
"""


class WindowsOwnedServerTest(unittest.TestCase):
    def test_resource_cleanup_failure_preserves_stop_error_and_releases_directory(self):
        for process_error in (False, True):
            with self.subTest(process_error=process_error):
                server = Mock()
                server.poll.return_value = None
                if process_error:
                    server.wait.side_effect = RuntimeError("process stop failed")
                job = Mock()
                log = Mock()
                log.close.side_effect = OSError("log close failed")
                directory = Mock()
                directory.cleanup.side_effect = OSError("directory cleanup failed")
                backend = object.__new__(MossCppVoiceRouterBackend)
                backend.server_lock = Lock()
                backend.server = server
                backend.server_job = job
                backend.server_log = log
                backend.server_directory = directory
                backend.server_info = {}
                backend._runtime_status = None
                backend._registered_references = {}

                expected = RuntimeError if process_error else OSError
                expected_message = (
                    "process stop failed" if process_error else "log close failed"
                )
                with self.assertRaisesRegex(expected, expected_message) as raised:
                    backend._stop_server()

                server.terminate.assert_called_once_with()
                server.wait.assert_called_once_with(timeout=2)
                job.close.assert_called_once_with()
                log.close.assert_called_once_with()
                directory.cleanup.assert_called_once_with()
                notes = raised.exception.__notes__
                if process_error:
                    self.assertTrue(any("log cleanup failed" in note for note in notes))
                self.assertTrue(
                    any("directory cleanup failed" in note for note in notes)
                )

    def test_generation_cleanup_attempts_thread_join_after_server_stop_failure(self):
        backend = object.__new__(MossCppVoiceRouterBackend)
        primary = OSError("server stop failed")
        worker = Mock()
        worker.join.side_effect = RuntimeError("join failed")
        with patch.object(backend, "_stop_server", side_effect=primary) as stop:
            with self.assertRaises(OSError) as raised:
                backend._stop_generation("generation-failed", worker)
        self.assertIs(raised.exception, primary)
        self.assertEqual(
            primary.__notes__,
            ["Native speech request thread cleanup failed: join failed"],
        )
        stop.assert_called_once_with("generation-failed")
        worker.join.assert_called_once_with(timeout=2)

    def test_forced_server_shutdown_stays_bounded_when_wait_never_finishes(self):
        server = Mock()
        server.poll.return_value = None
        server.wait.side_effect = (
            subprocess.TimeoutExpired("server", 2),
            subprocess.TimeoutExpired("server", 2),
        )
        backend = object.__new__(MossCppVoiceRouterBackend)
        backend.server_lock = Lock()
        backend.server = server
        backend.server_job = None
        backend.server_log = None
        backend.server_directory = None
        backend.server_info = {}
        backend._runtime_status = None
        backend._registered_references = {}

        backend._stop_server()

        server.terminate.assert_called_once_with()
        server.kill.assert_called_once_with()
        self.assertEqual(server.wait.call_count, 2)
        self.assertIsNone(backend.server)

    def test_failed_job_attachment_keeps_process_cleanup_bounded(self):
        command = ["server", "--model", "local.gguf"]
        creationflags = 0x08000000
        for acquisition_type in (RuntimeError, KeyboardInterrupt):
            for kill_type, wait_type in (
                (None, subprocess.TimeoutExpired),
                (OSError, OSError),
                (RuntimeError, subprocess.TimeoutExpired),
                (KeyboardInterrupt, KeyboardInterrupt),
            ):
                with self.subTest(
                    acquisition=acquisition_type, kill=kill_type, wait=wait_type
                ):
                    primary = acquisition_type("job attachment failed")
                    primary.add_note("original acquisition note")
                    kill_error = kill_type("kill failed") if kill_type else None
                    wait_error = (
                        subprocess.TimeoutExpired("server", 2)
                        if wait_type is subprocess.TimeoutExpired
                        else wait_type("wait failed")
                    )
                    expected_notes = ["original acquisition note"]
                    for operation, error in (
                        ("kill", kill_error),
                        ("wait", wait_error),
                    ):
                        if error is not None:
                            error.add_note(f"nested {operation} note")
                            expected_notes.extend(
                                (
                                    f"Native speech process {operation} failed: {error}",
                                    f"nested {operation} note",
                                )
                            )
                    process = Mock()
                    process.kill.side_effect = kill_error
                    process.wait.side_effect = wait_error
                    with (
                        patch(
                            "vntts.speech.backends.native_process.sys.platform",
                            "win32",
                        ),
                        patch(
                            "vntts.speech.backends.native_process.launch_process",
                            return_value=process,
                        ) as popen,
                        patch(
                            "vntts.speech.backends.native_process._WindowsKillOnCloseJob",
                            side_effect=primary,
                        ) as acquire_job,
                        self.assertRaises(acquisition_type) as raised,
                    ):
                        _launch_owned_process(
                            command,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            cwd=None,
                            creationflags=creationflags,
                        )

                    self.assertIs(raised.exception, primary)
                    self.assertEqual(primary.__notes__, expected_notes)
                    popen.assert_called_once_with(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        cwd=None,
                        creationflags=creationflags | 0x00000004,
                    )
                    acquire_job.assert_called_once_with(process)
                    process.kill.assert_called_once_with()
                    process.wait.assert_called_once_with(timeout=2)

    @unittest.skipUnless(sys.platform == "win32", "Windows Job Object semantics")
    def test_host_crash_kills_owned_process(self):
        with TemporaryDirectory() as directory:
            pid_file = Path(directory) / "child.pid"
            controller = (
                "import os,pathlib,subprocess,sys;"
                "from vntts.speech.backends.native_process import _launch_owned_process;"
                "p,j=_launch_owned_process([sys.executable,'-c',"
                "'import time;time.sleep(60)'],stdin=subprocess.DEVNULL,"
                "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,"
                "cwd=None,creationflags=0);"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid));"
                "os._exit(17)"
            )
            result = subprocess.run([sys.executable, "-c", controller], timeout=15)
            self.assertEqual(result.returncode, 17)
            child_pid = int(pid_file.read_text())
            deadline = time.monotonic() + 5
            while psutil.pid_exists(child_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(psutil.pid_exists(child_pid))


class MossCppStartupAdmissionTest(unittest.TestCase):
    def test_overflowing_numeric_options_never_acquire_native_runtime(self):
        for name in (
            "startup_timeout",
            "request_timeout",
            "volume",
            "cached_stream_chunk_seconds",
            "streaming_interval",
            "playback_consumer_join_timeout",
        ):
            for value in (10**400, -(10**400)):
                with self.subTest(option=name, negative=value < 0):
                    with (
                        patch(
                            "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
                        ) as ensure,
                        patch(
                            "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths"
                        ) as paths,
                        patch(
                            "vntts.speech.runtime.preparation.run_runtime_command"
                        ) as probe,
                        patch.object(
                            MossCppVoiceRouterBackend, "_start_server"
                        ) as start,
                        self.assertRaisesRegex(
                            TTSConfigurationError, name + " must be finite"
                        ) as caught,
                    ):
                        MossCppVoiceRouterBackend(
                            CharacterVoiceRegistry(), **{name: value}
                        )
                    self.assertIsInstance(caught.exception.__cause__, OverflowError)
                    ensure.assert_not_called()
                    paths.assert_not_called()
                    probe.assert_not_called()
                    start.assert_not_called()

    def test_nonfinite_streaming_options_never_acquire_native_runtime(self):
        for name in (
            "cached_stream_chunk_seconds",
            "streaming_interval",
            "playback_consumer_join_timeout",
        ):
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(option=name, value=value):
                    with (
                        patch(
                            "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp",
                            side_effect=AssertionError("installer reached"),
                        ) as ensure,
                        patch(
                            "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths"
                        ) as paths,
                        patch(
                            "vntts.speech.runtime.preparation.run_runtime_command"
                        ) as probe,
                        patch.object(
                            MossCppVoiceRouterBackend, "_start_server"
                        ) as start,
                        self.assertRaisesRegex(
                            TTSConfigurationError, name + " must be finite"
                        ),
                    ):
                        MossCppVoiceRouterBackend(
                            CharacterVoiceRegistry(), **{name: value}
                        )
                    ensure.assert_not_called()
                    paths.assert_not_called()
                    probe.assert_not_called()
                    start.assert_not_called()

    def test_unrepresentable_streaming_options_never_acquire_native_runtime(self):
        cases = (
            ("cached_stream_chunk_seconds", sys.float_info.max, "sample count"),
            ("cached_stream_chunk_seconds", -sys.float_info.max, "sample count"),
            ("playback_consumer_join_timeout", sys.float_info.max, "thread timeout"),
            ("playback_consumer_join_timeout", TIMEOUT_MAX + 1, "thread timeout"),
        )
        for name, value, limit in cases:
            with self.subTest(option=name, value=value):
                with (
                    patch(
                        "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp",
                        side_effect=AssertionError("installer reached"),
                    ) as ensure,
                    patch(
                        "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths"
                    ) as paths,
                    patch(
                        "vntts.speech.runtime.preparation.run_runtime_command"
                    ) as probe,
                    patch.object(MossCppVoiceRouterBackend, "_start_server") as start,
                    self.assertRaisesRegex(
                        TTSConfigurationError, name + " exceeds the " + limit + " range"
                    ) as caught,
                ):
                    MossCppVoiceRouterBackend(CharacterVoiceRegistry(), **{name: value})
                if name == "cached_stream_chunk_seconds":
                    self.assertIsInstance(caught.exception.__cause__, OverflowError)
                ensure.assert_not_called()
                paths.assert_not_called()
                probe.assert_not_called()
                start.assert_not_called()

    def test_invalid_options_never_install_or_start_native_runtime(self):
        cases = (
            [
                (
                    {"volume": value},
                    TTSConfigurationError,
                    "MOSS C++ volume must be numeric",
                )
                for value in (True, "0.5", None)
            ]
            + [
                (
                    {"volume": value},
                    TTSConfigurationError,
                    "Volume must be between 0 and 1",
                )
                for value in (-0.1, 1.1, float("nan"), float("inf"))
            ]
            + [
                ({"clock": 42}, TTSConfigurationError, "clock must be callable"),
                (
                    {"audio_cache_size": True},
                    TTSConfigurationError,
                    "audio_cache_size must be an integer",
                ),
                (
                    {"prompt_code_loader": 42},
                    TTSConfigurationError,
                    "prompt_code_loader must be callable",
                ),
                (
                    {"generation_profile": "chaotic"},
                    TTSConfigurationError,
                    "Unknown MOSS-TTS voice profile",
                ),
                (
                    {"startup_timeout": 0},
                    TTSConfigurationError,
                    "timeouts must be positive and finite",
                ),
                (
                    {"request_timeout": float("nan")},
                    TTSConfigurationError,
                    "timeouts must be positive and finite",
                ),
                ({"unknown": 42}, TypeError, "Unexpected MOSS C++ option"),
            ]
        )
        for options, error_type, message in cases:
            with self.subTest(options=options):
                with (
                    patch(
                        "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
                    ) as ensure,
                    patch(
                        "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths"
                    ) as paths,
                    patch(
                        "vntts.speech.runtime.preparation.run_runtime_command"
                    ) as probe,
                    patch.object(MossCppVoiceRouterBackend, "_start_server") as start,
                    self.assertRaisesRegex(error_type, re.escape(message)),
                ):
                    MossCppVoiceRouterBackend(CharacterVoiceRegistry(), **options)
                ensure.assert_not_called()
                paths.assert_not_called()
                probe.assert_not_called()
                start.assert_not_called()

    def test_invalid_environment_never_installs_native_runtime(self):
        for setting in (
            "VNTTS_MOSS_GPU_LAYERS",
            "VNTTS_MOSS_AUX_CPU",
            "VNTTS_MOSS_CONTEXT",
        ):
            with self.subTest(setting=setting):
                with (
                    patch.dict(os.environ, {setting: "invalid"}),
                    patch(
                        "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
                    ) as ensure,
                    self.assertRaisesRegex(TTSConfigurationError, setting),
                ):
                    MossCppVoiceRouterBackend(CharacterVoiceRegistry())
                ensure.assert_not_called()


class MossCppBackendTest(unittest.TestCase):
    def test_disappearing_weight_file_is_unknown_for_diagnostics(self):
        with TemporaryDirectory() as directory:
            self.assertIsNone(_diagnostic_file_size(Path(directory) / "gone.gguf"))

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "local.gguf"
        self.model.write_bytes(b"GGUF test model")
        self.model.with_suffix(".extras.gguf").write_bytes(b"GGUF test codec")
        self.script = self.root / "server.py"
        self.script.write_text(SERVER)
        self.reference = self.root / "reference.wav"
        sf.write(self.reference, np.full(4800, 0.1), 48000)
        env = {
            "VNTTS_MOSS_CPP_EXECUTABLE": sys.executable,
            "VNTTS_MOSS_GGUF": str(self.model),
            "VNTTS_MOSS_GPU_LAYERS": "0",
            "VNTTS_MOSS_AUX_CPU": "1",
            "VNTTS_MOSS_CONTEXT": "4096",
        }
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, env).start()
        self.native_log = NativeSpeechLog(maximum_entries=20)
        patch("vntts.support.native_speech_log", self.native_log).start()
        self.resource_probe = patch(
            "vntts.speech.backends.moss.cpp_backend.NativeResourceSampler"
        ).start()
        self.resource_probe.return_value.finish.return_value = {
            "status": "sampled",
            "sample_count": 2,
            "native_rss_peak_bytes": 1024,
        }
        real_popen = subprocess.Popen
        self.children = []
        self.commands = []
        self.probes = []

        def launch(command, **options):
            if Path(command[0]).resolve() != Path(sys.executable).resolve() or not any(
                flag in command for flag in ("--help", "--capabilities-json", "--port")
            ):
                return real_popen(command, **options)
            child = real_popen(
                [sys.executable, str(self.script), *command[1:]], **options
            )
            if "--help" in command:
                self.probes.append(child)
                return child
            if "--port" in command:
                self.commands.append(command)
                self.children.append(child)
            return child

        patch(
            "vntts.speech.backends.native_process.launch_process", side_effect=launch
        ).start()
        patch(
            "vntts.speech.runtime.preparation.launch_process", side_effect=launch
        ).start()

    def test_fixture_launchers_leave_foreign_subprocesses_real(self):
        backend = self.backend()
        with ThreadPoolExecutor(max_workers=1) as threads:
            completed = threads.submit(
                subprocess.run,
                [sys.executable, "-c", "print('foreign subprocess')"],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).result(timeout=15)
            probe_output = threads.submit(
                run_runtime_command,
                [sys.executable, "-c", "print('foreign probe')"],
                cancellation=None,
                timeout=10,
            ).result(timeout=15)
        self.assertEqual(completed.stdout.strip(), "foreign subprocess")
        self.assertEqual(probe_output.strip(), b"foreign probe")
        self.assertEqual(len(self.children), 1)
        self.assertIsNone(backend.server.poll())

    def backend(self, **options):
        backend = create_moss_worker_backend(
            CharacterVoiceRegistry(),
            narrator_reference=self.reference,
            persistent_audio_cache_directory=self.root / "cache",
            prompt_cache_directory=self.root / "prompts",
            startup_timeout=10,
            **options,
        )
        self.addCleanup(backend.shutdown)
        return backend

    def test_http_preserves_transport_failure_when_connection_close_is_fatal(self):
        backend = self.backend()
        transport_error = OSError("transport failed")
        close_error = KeyboardInterrupt("connection close failed")

        with (
            patch.object(
                http.client.HTTPConnection, "request", side_effect=transport_error
            ),
            patch.object(
                http.client.HTTPConnection, "close", side_effect=close_error
            ) as close,
            self.assertRaises(OSError) as raised,
        ):
            backend._http("GET", "/health")

        self.assertIs(raised.exception, transport_error)
        self.assertIn("connection close failed", " ".join(transport_error.__notes__))
        close.assert_called_once_with()

    def test_http_bounds_control_and_audio_responses(self):
        backend = self.backend()
        for status, path, success_limit, read_size in (
            (200, "/info", None, 64 * 1024 + 1),
            (200, "/tts", 1024, 1025),
            (500, "/tts", 17 * 1024 * 1024, 64 * 1024 + 1),
        ):
            with self.subTest(status=status, path=path):
                response = Mock(status=status)
                response.read.return_value = b"x" * read_size
                with (
                    patch.object(http.client.HTTPConnection, "request"),
                    patch.object(
                        http.client.HTTPConnection, "getresponse", return_value=response
                    ),
                    self.assertRaisesRegex(TTSSynthesisError, "response is too large"),
                ):
                    if success_limit is None:
                        backend._http("GET", path)
                    else:
                        backend._http("POST", path, max_success_bytes=success_limit)
                response.read.assert_called_once_with(read_size)

    def test_reference_validation_keeps_primary_when_real_decoder_close_fails(self):
        invalid_reference = self.root / "three-channel.wav"
        sf.write(invalid_reference, np.zeros((4_800, 3)), 48_000, subtype="PCM_16")
        primary = TTSConfigurationError("MOSS C++ reference must be mono/stereo")
        reference = sf.SoundFile(invalid_reference)
        original_close = reference.close

        def close_then_fail():
            original_close()
            raise OSError("decoder close failed")

        with (
            patch(
                "vntts.speech.backends.moss.cpp_backend.sf.SoundFile",
                return_value=reference,
            ),
            patch.object(reference, "close", side_effect=close_then_fail) as close,
            patch(
                "vntts.speech.backends.moss.cpp_backend.TTSConfigurationError",
                return_value=primary,
            ),
            self.assertRaises(TTSConfigurationError) as caught,
        ):
            _normalize_reference_audio(invalid_reference)
        self.assertIs(caught.exception, primary)
        self.assertTrue(reference.closed)
        close.assert_called_once_with()
        self.assertEqual(
            primary.__notes__,
            ["Native speech reference decoder cleanup failed: decoder close failed"],
        )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_reference_normalizer_refuses_swapped_fifo_and_keeps_borrowed_stream(self):
        gate: RegularFileGate = {"path": self.reference, "armed": True}
        with (
            swap_at_acquisition(self, gate),
            patch("vntts.speech.backends.moss.cpp_backend.sf.SoundFile") as decode,
            self.assertRaisesRegex(OSError, "regular file"),
        ):
            _normalize_reference_audio(self.reference)
        decode.assert_not_called()
        with self.reference.open("rb") as source:
            expected = _normalize_reference_audio(self.reference)
            self.assertEqual(_normalize_reference_audio(source), expected)
            self.assertFalse(source.closed)

    def test_reference_normalizer_preserves_raw_acquisition_error(self):
        error = PermissionError(13, "reference access denied", str(self.reference))
        with (
            patch("vntts.path_safety.os.open", side_effect=error),
            patch("vntts.speech.backends.moss.cpp_backend.sf.SoundFile") as decode,
            self.assertRaises(PermissionError) as caught,
        ):
            _normalize_reference_audio(self.reference)
        self.assertIs(caught.exception, error)
        decode.assert_not_called()

    def test_reference_snapshot_failure_releases_snapshot_and_source(self):
        backend = self.backend()
        reference_path = self.reference
        primary = TTSConfigurationError("MOSS C++ reference must be mono/stereo")
        closed = []
        sources = []
        snapshots = []
        source_open_count = 0
        source_close_error = OSError("reference source close failed")
        snapshot_close_error = OSError("reference snapshot close failed")
        real_spooled = SpooledTemporaryFile

        @contextmanager
        def open_source(path):
            nonlocal source_open_count
            with open_regular_binary(path) as source:
                if path == reference_path:
                    source_open_count += 1
                    sources.append(source)
                    if source_open_count == 2:
                        original_close = source.close

                        def close_source():
                            original_close()
                            closed.append("source")
                            raise source_close_error

                        source.close = close_source
                yield source

        def open_snapshot(*args, **kwargs):
            snapshot = real_spooled(*args, **kwargs)
            snapshots.append(snapshot)
            original_close = snapshot.close

            def close_snapshot():
                if not snapshot.closed:
                    original_close()
                    closed.append("snapshot")
                    raise snapshot_close_error

            snapshot.close = close_snapshot
            return snapshot

        with (
            patch(
                "vntts.speech.backends.moss.cpp_backend.open_regular_binary",
                new=open_source,
            ),
            patch(
                "vntts.speech.backends.moss.cpp_backend.SpooledTemporaryFile",
                side_effect=open_snapshot,
            ),
            patch(
                "vntts.speech.backends.moss.cpp_backend._normalize_reference_audio",
                side_effect=primary,
            ),
            self.assertRaisesRegex(
                TTSConfigurationError, "reference must be mono/stereo"
            ) as raised,
        ):
            backend._prepare_reference(
                reference_path,
                Path(backend.server_directory.name),
                registered=True,
            )

        self.assertIs(raised.exception, primary)
        self.assertEqual(closed, ["snapshot", "source"])
        self.assertTrue(all(source.closed for source in sources))
        self.assertTrue(all(snapshot.closed for snapshot in snapshots))
        notes = raised.exception.__notes__
        self.assertEqual(source_open_count, 2)
        self.assertLess(
            notes.index(
                "Native speech reference snapshot cleanup failed: "
                "reference snapshot close failed"
            ),
            notes.index(
                "Native speech reference source cleanup failed: "
                "reference source close failed"
            ),
        )

    @staticmethod
    def _windows_sharing_violation():
        error = PermissionError(13, "server.log")
        error.winerror = 32
        return error

    def test_reference_seed_profile_cache_and_owned_shutdown(self):
        backend = self.backend()
        self.assertIsInstance(backend, MossCppVoiceRouterBackend)
        self.assertFalse(backend.capabilities.streaming)
        request = SynthesisRequest(
            "Narrator", "Hello there.", seed=0, generation_profile="natural"
        )
        result = backend.render(request).collect()
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.pcm.shape, (4800, 2))
        self.assertEqual(result.sample_rate, 48000)
        body = json.loads((self.root / "request.json").read_text())
        self.assertFalse(body["stream"])
        self.assertEqual(body["sampling"]["seed"], 1)
        self.assertEqual(body["sampling"]["audio_temperature"], 1.2)
        self.assertEqual(len(body["voice"]), 64)
        self.assertNotIn("reference_wav_b64", body)
        self.assertIn("--aux-cpu", self.commands[0])
        self.assertIn("127.0.0.1", self.commands[0])
        self.assertTrue(backend.model_name.startswith("openmoss-cpp:sha256:"))
        cached = backend.render(request).collect()
        self.assertEqual(cached.diagnostics.cache_source, "memory-cache")
        self.assertEqual(len(self.children), 1)
        backend.render(SynthesisRequest("Narrator", "Hello there.")).collect()
        body = json.loads((self.root / "request.json").read_text())
        self.assertEqual(body["sampling"]["audio_temperature"], 1.7)
        backend.shutdown()
        self.assertIsNotNone(self.children[0].poll())

    def test_long_request_allows_the_full_native_wav_budget(self):
        backend = self.backend()
        request = SynthesisRequest("Narrator", "Hold this note. " * 50)

        with patch.object(backend, "_http", wraps=backend._http) as http_request:
            result = backend.render(request).collect()

        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.limits.max_audio_seconds, 90.0)
        self.assertEqual(result.limits.max_tokens, 1126)
        self.assertEqual(http_request.call_args.kwargs["max_success_bytes"], 17_280_044)

    def test_materialized_line_is_ready_for_playback_and_reused(self):
        backend = self.backend()
        prepared = backend.prepare_playback("Narrator", "Prepared ahead.")

        materialized = backend.materialize_prepared(prepared)

        self.assertIsNotNone(materialized.payload.cached_audio)
        self.assertTrue(materialized.generation_completed)
        self.assertEqual(
            backend.prepare_playback("Narrator", "Prepared ahead.").cache_source,
            "memory-cache",
        )
        self.assertEqual(
            len((self.root / "requests.jsonl").read_text().splitlines()), 1
        )

    def test_shutdown_stops_owned_server_when_stop_is_interrupted(self):
        backend = self.backend()
        with patch.object(backend, "stop", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                backend.shutdown()
        self.assertIsNotNone(self.children[0].poll())

    def test_interrupted_startup_stops_owned_server(self):
        original_stop = MossCppVoiceRouterBackend._stop_server

        def stop_then_fail(instance, reason="shutdown"):
            original_stop(instance, reason)
            if reason == "initialization-failed":
                raise OSError("initialization cleanup failed")

        with (
            patch(
                "vntts.speech.backends.moss.cpp_backend.MossTTSVoiceRouterBackend.__init__",
                side_effect=KeyboardInterrupt,
            ),
            patch.object(
                MossCppVoiceRouterBackend,
                "_stop_server",
                autospec=True,
                side_effect=stop_then_fail,
            ),
        ):
            with self.assertRaises(KeyboardInterrupt) as raised:
                self.backend()
        self.assertEqual(len(self.children), 1)
        self.assertIsNotNone(self.children[0].poll())
        self.assertTrue(
            any(
                "Native speech server initialization cleanup failed" in note
                for note in raised.exception.__notes__
            )
        )

    def test_interrupted_restart_startup_cleanup_keeps_keyboard_interrupt(self):
        backend = self.backend()
        backend._stop_server()
        original_stop = MossCppVoiceRouterBackend._stop_server

        def stop_restart_then_fail(instance, reason="shutdown"):
            original_stop(instance, reason)
            if reason == "startup-failed":
                raise OSError("startup cleanup failed")

        with (
            patch.object(backend, "_http", side_effect=KeyboardInterrupt),
            patch.object(
                MossCppVoiceRouterBackend,
                "_stop_server",
                autospec=True,
                side_effect=stop_restart_then_fail,
            ),
        ):
            with self.assertRaises(KeyboardInterrupt) as raised:
                backend.load()

        self.assertEqual(len(self.children), 2)
        self.assertIsNotNone(self.children[-1].poll())
        self.assertTrue(
            any(
                "Native speech server startup cleanup failed" in note
                for note in raised.exception.__notes__
            )
        )

    def test_generation_cleanup_keeps_real_http_failure(self):
        backend = self.backend()
        message = "MOSS C++ generation failed (HTTP 500): failed generation"
        primary = TTSSynthesisError(message)
        log, directory = backend.server_log, backend.server_directory
        original_close, original_cleanup = log.close, directory.cleanup

        def close_then_fail():
            original_close()
            raise OSError("log close failed")

        def remove_then_fail():
            original_cleanup()
            raise OSError("directory cleanup failed")

        with (
            patch(
                "vntts.speech.backends.moss.cpp_backend.TTSSynthesisError",
                return_value=primary,
            ) as error,
            patch.object(log, "close", side_effect=close_then_fail),
            patch.object(directory, "cleanup", side_effect=remove_then_fail),
            self.assertRaises(TTSSynthesisError) as raised,
        ):
            backend.render(SynthesisRequest("Narrator", "Fail.")).collect()
        error.assert_called_once_with(message)
        self.assertIs(raised.exception, primary)
        self.assertEqual(
            primary.__notes__,
            [
                "Native speech generation cleanup failed: log close failed",
                "Native speech server directory cleanup failed: directory cleanup failed",
            ],
        )
        self.assertIsNotNone(self.children[0].poll())
        self.assertFalse(Path(directory.name).exists())
        self.assertEqual(
            backend.render(SynthesisRequest("Narrator", "Again.")).collect().completion,
            SynthesisCompletion.COMPLETE,
        )
        self.assertEqual(len(self.children), 2)

    def test_http_error_detail_handles_empty_unreadable_and_long_responses(self):
        prefix = "MOSS C++ generation failed (HTTP 500)"
        for response, expected in (
            (b"", prefix),
            (b" \n\t ", prefix),
            (b"\xff\xfe", prefix),
            (b"\x00\x01", prefix),
            (
                "  Не удалось\n загрузить модель.\t".encode("utf-8"),
                f"{prefix}: Не удалось загрузить модель.",
            ),
            (b"x" * 2048, f"{prefix}: " + "x" * 2048),
            (b"x" * 3000, f"{prefix}: " + "x" * 2048 + "..."),
        ):
            with self.subTest(response=response[:40]):
                self.assertEqual(
                    _http_failure_message("MOSS C++ generation failed", 500, response),
                    expected,
                )

    def test_long_http_error_is_bounded_and_stops_server(self):
        backend = self.backend()
        (self.root / "failure-response").write_bytes(b"x" * 3000)
        with self.assertRaises(TTSSynthesisError) as raised:
            backend.render(SynthesisRequest("Narrator", "Fail.")).collect()
        self.assertEqual(
            str(raised.exception),
            "MOSS C++ generation failed (HTTP 500): " + "x" * 2048 + "...",
        )
        self.assertIsNotNone(self.children[-1].poll())

    def test_startup_http_error_preserves_reason_and_stops_server(self):
        (self.root / "info-error").write_text("model initialization failed\n")
        with self.assertRaises(TTSConfigurationError) as raised:
            self.backend()
        self.assertEqual(
            str(raised.exception),
            "MOSS C++ server /info failed (HTTP 500): model initialization failed",
        )
        self.assertIsNotNone(self.children[-1].poll())

    def test_generation_cleanup_keeps_fatal_interruption(self):
        backend = self.backend()
        primary = KeyboardInterrupt("generation interrupted")
        original_stop = backend._stop_server

        def stop_then_fail(reason="shutdown"):
            original_stop(reason)
            raise OSError("server cleanup failed")

        with (
            patch.object(backend, "_start_server", side_effect=primary),
            patch.object(backend, "_stop_server", side_effect=stop_then_fail),
            self.assertRaises(KeyboardInterrupt) as raised,
        ):
            backend.render(SynthesisRequest("Narrator", "Interrupted.")).collect()
        self.assertIs(raised.exception, primary)
        self.assertTrue(
            any("server cleanup failed" in note for note in primary.__notes__)
        )
        self.assertIsNotNone(self.children[0].poll())

    def test_shutdown_cleanup_keeps_stop_failure(self):
        for primary in (
            KeyboardInterrupt("stop interrupted"),
            RuntimeError("stop failed"),
        ):
            with self.subTest(error=type(primary).__name__):
                backend = self.backend()
                original_stop = backend._stop_server

                def stop_then_fail(reason="shutdown"):
                    original_stop(reason)
                    raise OSError("server cleanup failed")

                with (
                    patch.object(backend, "stop", side_effect=primary),
                    patch.object(backend, "_stop_server", side_effect=stop_then_fail),
                    self.assertRaises(type(primary)) as raised,
                ):
                    backend.shutdown()
                self.assertIs(raised.exception, primary)
                self.assertEqual(
                    primary.__notes__,
                    ["Native speech server cleanup failed: server cleanup failed"],
                )
                self.assertIsNotNone(self.children[-1].poll())

    def test_cancelled_generation_retains_standalone_cleanup_failure(self):
        backend = self.backend()
        request = SynthesisRequest("Narrator", "Cancel.", cancellation=Event())
        prepared = backend._prepare_request(request)
        cleanup_error = OSError("server cleanup failed")
        original_stop = backend._stop_server

        def cancel_during_start(_cancelled):
            request.cancellation.set()
            raise TTSSynthesisError("cancelled startup")

        def stop_then_fail(reason="shutdown"):
            original_stop(reason)
            raise cleanup_error

        with (
            patch.object(backend, "_start_server", side_effect=cancel_during_start),
            patch.object(backend, "_stop_server", side_effect=stop_then_fail),
            self.assertRaises(OSError) as raised,
        ):
            next(backend._generate(prepared, request))
        self.assertIs(raised.exception, cleanup_error)
        self.assertIsNotNone(self.children[0].poll())
        events = [entry["native"] for entry in self.native_log.report()["events"]]
        self.assertEqual(events[-2]["outcome"], "cancelled")
        self.assertEqual(events[-1]["reason"], "generation-cancelled")

    def test_closing_cancelled_generator_preserves_generator_exit(self):
        backend = self.backend()
        request = SynthesisRequest("Narrator", "Close.", cancellation=Event())
        generation = backend._generate(backend._prepare_request(request), request)
        next(generation)
        request.cancellation.set()
        original_stop = backend._stop_server

        def stop_then_fail(reason="shutdown"):
            original_stop(reason)
            raise OSError("server cleanup failed")

        with patch.object(backend, "_stop_server", side_effect=stop_then_fail):
            generation.close()
        self.assertIsNotNone(self.children[0].poll())
        events = [entry["native"] for entry in self.native_log.report()["events"]]
        self.assertEqual(events[-2]["outcome"], "cancelled")
        self.assertIsNone(events[-2]["reason"])
        self.assertEqual(events[-1]["reason"], "generation-cancelled")

    def test_locked_log_does_not_mask_original_synthesis_error(self):
        backend = self.backend()
        directory = backend.server_directory

        def locked_cleanup(_name, *, ignore_errors=False, **_options):
            self.assertTrue(ignore_errors)
            if not ignore_errors:
                raise self._windows_sharing_violation()

        with (
            patch.object(directory, "_rmtree", side_effect=locked_cleanup),
            self.assertRaisesRegex(TTSSynthesisError, "HTTP 500"),
        ):
            backend.render(SynthesisRequest("Narrator", "Fail.")).collect()
        directory.cleanup()
        self.assertFalse(Path(directory.name).exists())

    @unittest.skipUnless(sys.platform == "win32", "Windows file sharing semantics")
    def test_shutdown_with_real_windows_log_reader_does_not_fail_audio(self):
        import ctypes
        from ctypes import wintypes

        backend = self.backend()
        temporary_directory = backend.server_directory
        directory = Path(temporary_directory.name)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        # Reader permits writing, but holds deletion until its handle closes.
        handle = kernel32.CreateFileW(
            str(directory / "server.log"), 0x80000000, 0x3, None, 3, 0x80, None
        )
        self.assertNotEqual(handle, wintypes.HANDLE(-1).value)
        try:
            result = backend.render(
                SynthesisRequest("Narrator", "Hello there.")
            ).collect()
            backend.shutdown()
            self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
            self.assertTrue(directory.exists())
            self.assertIsNotNone(self.children[0].poll())
        finally:
            kernel32.CloseHandle(handle)
            temporary_directory.cleanup()
        self.assertFalse(directory.exists())

    def test_pause_probe_uses_real_adapter_and_preserves_native_responses(self):
        from scripts import moss_native_pause_probe as probe
        from tests.pregeneration.job_fixtures import clean_wav_bytes

        self.reference.write_bytes(clean_wav_bytes())
        output = self.root / "pause-probe"
        options = probe._parser().parse_args(
            ["--reference", str(self.reference), "--output", str(output)]
        )
        with patch("vntts.speech.backends.moss.cpp_installation._download") as download:
            self.assertEqual(probe.run(options, settings_loader=AppSettings), 0)
            download.assert_not_called()
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(len(report["attempts"]), 6)
        self.assertTrue(
            all(row["completion"] == "complete" for row in report["attempts"])
        )
        self.assertEqual(sum("--port" in command for command in self.commands), 1)
        self.assertTrue(all(child.poll() is not None for child in self.children))
        self.assertEqual(
            report["server_shutdown"],
            {
                "servers": [
                    {
                        "pid": self.children[0].pid,
                        "returncode": self.children[0].returncode,
                        "confirmed_exited": True,
                    }
                ],
                "confirmed_exited": True,
            },
        )
        body = json.loads((self.root / "request.json").read_text())
        self.assertEqual(body["sampling"]["audio_temperature"], 1.7)
        self.assertEqual(body["sampling"]["seed"], 1)
        requests = [
            json.loads(line)
            for line in (self.root / "requests.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [body["sampling"]["audio_temperature"] for body in requests],
            [0.8] * 3 + [1.7] * 3,
        )
        for body, attempt in zip(requests, report["attempts"], strict=True):
            self.assertEqual(attempt["native"]["operation"], "fresh-generation")
            self.assertEqual(attempt["native"]["seed"], 1)
            self.assertIn("resources", attempt["native"])
            for key, value in attempt["sampling"].items():
                self.assertEqual(body["sampling"][key], value)
        self.assertEqual(
            MossCppVoiceRouterBackend._generation_profiles["stable"][
                "audio_temperature"
            ],
            1.7,
        )
        from vntts.speech.backends.moss.profiles import get_moss_tts_generation_profile

        self.assertEqual(
            get_moss_tts_generation_profile("stable")[1]["audio_temperature"], 0.8
        )
        with zipfile.ZipFile(output.with_suffix(".zip")) as archive:
            raw = [name for name in archive.namelist() if name.endswith("-raw.wav")]
            self.assertEqual(len(raw), 6)
            self.assertTrue(all(archive.read(name).startswith(b"RIFF") for name in raw))

    def test_reference_codes_survive_restart_and_changed_audio_invalidates_them(self):
        backend = self.backend()
        directory = Path(backend.server_directory.name)
        voice_directory = backend.native_voice_directory
        with patch(
            "vntts.speech.backends.moss.cpp_backend._normalize_reference_audio",
            wraps=_normalize_reference_audio,
        ) as normalize:
            for text in ("First line.", "Another line."):
                backend.render(SynthesisRequest("Narrator", text)).collect()
            self.assertEqual(normalize.call_count, 1)
            encoded = json.loads((self.root / "encoded.json").read_text())
            self.assertEqual(len(encoded), 1)
            voice = json.loads((self.root / "request.json").read_text())["voice"]
            self.assertEqual(voice, encoded[0])
            self.assertEqual(len(list(voice_directory.glob("*.wav"))), 1)
            self.assertIn("--voice-cache-key", self.commands[-1])
            # A content change at the same reference path must get new native codes.
            original_stat = self.reference.stat()
            sf.write(self.reference, np.full(4800, 0.2), 48000)
            os.utime(
                self.reference,
                ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
            )
            self.assertEqual(self.reference.stat().st_size, original_stat.st_size)
            self.assertEqual(
                self.reference.stat().st_mtime_ns, original_stat.st_mtime_ns
            )
            backend.render(SynthesisRequest("Narrator", "Changed voice.")).collect()
            self.assertEqual(normalize.call_count, 2)
            changed_voice = json.loads((self.root / "request.json").read_text())[
                "voice"
            ]
            self.assertNotEqual(changed_voice, voice)
            self.assertEqual(
                len(json.loads((self.root / "encoded.json").read_text())), 2
            )
            backend._stop_server()
            self.assertIsNone(backend.server_directory)
            if sys.platform != "win32":
                self.assertFalse(directory.exists())
            backend.render(SynthesisRequest("Narrator", "After restart.")).collect()
            self.assertEqual(normalize.call_count, 3)
            self.assertEqual(
                json.loads((self.root / "restored.json").read_text()), [changed_voice]
            )
            self.assertEqual(len(list(voice_directory.glob("*.codes"))), 2)

    def test_registered_reference_normalizes_the_hashed_snapshot(self):
        backend = self.backend()
        expected_wav, *_ = _normalize_reference_audio(self.reference)
        expected_voice = hashlib.sha256(expected_wav).hexdigest()

        def mutate_source_before_normalizing(reference):
            sf.write(self.reference, np.full(4800, 0.2), 48000)
            return _normalize_reference_audio(reference)

        with patch(
            "vntts.speech.backends.moss.cpp_backend._normalize_reference_audio",
            side_effect=mutate_source_before_normalizing,
        ):
            backend.render(SynthesisRequest("Narrator", "Snapshot voice.")).collect()

        body = json.loads((self.root / "request.json").read_text())
        self.assertEqual(body["voice"], expected_voice)

    def test_registered_reference_cache_hit_does_not_copy_the_source(self):
        backend = self.backend()
        backend.render(SynthesisRequest("Narrator", "First line.")).collect()
        first_voice = json.loads((self.root / "request.json").read_text())["voice"]

        with patch(
            "vntts.speech.backends.moss.cpp_backend.SpooledTemporaryFile",
            side_effect=AssertionError("cache hit copied the reference"),
        ):
            backend.render(SynthesisRequest("Narrator", "Second line.")).collect()

        self.assertEqual(
            json.loads((self.root / "request.json").read_text())["voice"],
            first_voice,
        )

    def test_inline_reference_compatibility_when_registry_not_reported(self):
        (self.root / "disable-registry").touch()
        backend = self.backend()
        backend.render(SynthesisRequest("Narrator", "Inline reference.")).collect()
        body = json.loads((self.root / "request.json").read_text())
        self.assertTrue(base64.b64decode(body["reference_wav_b64"]).startswith(b"RIFF"))
        self.assertNotIn("voice", body)

    def test_older_native_runtime_uses_inline_reference_without_unknown_flag(self):
        (self.root / "legacy-runtime").touch()
        backend = self.backend()
        for text in ("Legacy reference.", "After restarting."):
            backend.render(SynthesisRequest("Narrator", text)).collect()
            body = json.loads((self.root / "request.json").read_text())
            self.assertTrue(
                base64.b64decode(body["reference_wav_b64"]).startswith(b"RIFF")
            )
            self.assertNotIn("voice", body)
            self.assertNotIn("--voice-dir", self.commands[-1])
            backend._stop_server()
        self.assertEqual(len(self.probes), 1)
        self.assertEqual(self.probes[0].poll(), 0)

    def test_cancellation_during_capability_probe_leaves_no_child(self):
        (self.root / "slow-help").touch()
        cancellation = Event()
        errors = []

        def launch():
            try:
                self.backend(startup_cancellation=cancellation)
            except TTSSynthesisError as error:
                errors.append(error)

        task = Thread(target=launch)
        task.start()
        try:
            for _ in range(100):
                if (self.root / "help-started").exists():
                    break
                cancellation.wait(0.02)
            self.assertTrue((self.root / "help-started").exists())
        finally:
            cancellation.set()
            task.join(timeout=5)
        self.assertFalse(task.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertEqual(self.children, [])
        self.assertIsNotNone(self.probes[0].poll())

    def test_runtime_status_from_native_logs(self):
        cases = (
            (
                -1,
                "load_tensors: offloaded 37/37 layers to GPU\n"
                "llama_model_load: using device Vulkan0 (NVIDIA GeForce RTX 2070 SUPER) (0000:01:00.0) - 8000 MiB free\n"
                "Model::load: aux backend = CPU\n",
                "GPU: NVIDIA GeForce RTX 2070 SUPER (Vulkan0), 37/37 GPU layers; audio model/codec: CPU",
            ),
            (
                12,
                "load_tensors: offloaded 12/37 layers to GPU\n"
                "Model::load: pinning to GPU 0 (CUDA0, 8000/8192 MiB free)\n"
                "Model::load: aux backend = CUDA0\n",
                "GPU + CPU: CUDA0, 12/37 GPU layers; audio model/codec: CUDA0",
            ),
            (0, "Model::load: aux backend = CPU\n", "CPU (explicitly selected)"),
            (
                -1,
                "Model::load: no GPU device found; using CPU backend\n"
                "Model::load: aux backend = CPU\n",
                "CPU (no GPU detected)",
            ),
            (
                -1,
                "load_tensors: offloaded 0/37 layers to GPU\n",
                "CPU (0/37 GPU layers; GPU requested)",
            ),
            (
                -1,
                "Model::load: pinning to GPU 0 (Vulkan0, 8000/8192 MiB free)\n",
                "device unconfirmed (GPU offload requested); audio model/codec: device unconfirmed",
            ),
            (-1, "", "device unconfirmed (GPU offload requested)"),
        )
        for layers, log, expected in cases:
            with self.subTest(layers=layers, log=log):
                self.assertIn(expected, _runtime_status_from_log(log, layers))

    def test_runtime_status_uses_actual_offload_and_aux_logs_and_clears_on_stop(self):
        os.environ["VNTTS_MOSS_GPU_LAYERS"] = "-1"
        (self.root / "startup.log").write_text(
            "load_tensors: offloaded 37/37 layers to GPU\n"
            "llama_model_load: using device Vulkan0 (NVIDIA GeForce RTX 2070 SUPER)\n"
            "Model::load: aux backend = CPU\n"
            "Model::load: local decoder backend = Vulkan0\n"
        )
        progress = []
        backend = self.backend(startup_progress=progress.append)
        self.assertIn(
            "GPU: NVIDIA GeForce RTX 2070 SUPER (Vulkan0), 37/37 GPU layers; "
            "audio frame model: Vulkan0; input embeddings/codec: CPU",
            backend.runtime_status,
        )
        self.assertIn(backend.runtime_status, progress)
        directory = Path(backend.server_directory.name)
        backend._stop_server()
        self.assertIsNone(backend.runtime_status)
        self.assertIsNone(backend.server_directory)
        if sys.platform != "win32":
            self.assertFalse(directory.exists())
        (self.root / "startup.log").write_text("")
        backend._start_server(lambda: False)
        self.assertIn("device unconfirmed", backend.runtime_status)
        backend.server.terminate()
        backend.server.wait(timeout=2)
        self.assertIsNone(backend.runtime_status)
        backend.shutdown()

    def test_limit_is_not_cached_as_complete(self):
        backend = self.backend()
        request = SynthesisRequest("Narrator", "Limit.", seed=0)
        stream = backend.render(request)
        next(stream)
        # Python 3.14.2 can retain this frame through GeneratorExit's traceback.
        frame = stream._producer.gi_yieldfrom.gi_frame
        self.addCleanup(frame.clear)
        result = stream.collect()
        self.assertEqual(result.completion, SynthesisCompletion.LIMITED)
        body = json.loads((self.root / "request.json").read_text())
        self.assertEqual(body["max_new_tokens"], 39)
        self.assertEqual(result.limits.max_tokens, body["max_new_tokens"])
        self.assertEqual(result.limits.max_audio_seconds, 3.0)
        error = IncompleteSynthesisError(result)
        self.assertEqual(
            failure_record(error, text=request.text)["render"]["max_tokens"],
            body["max_new_tokens"],
        )
        self.assertIn("max_tokens=39", str(error))
        self.assertFalse(backend.model_lock.locked())
        first = self.native_log.snapshot()[-1]["message"]
        result = backend.render(request).collect()
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        second = self.native_log.snapshot()[-1]["message"]
        for field in ("request_key", "reference_key"):
            self.assertEqual(
                first.split(field + "=")[1].split(";")[0],
                second.split(field + "=")[1].split(";")[0],
            )
        for expected in (
            "outcome=limited",
            "seed=1",
            "frame_limit=38",
            "audio_frames=38",
            "max_audio_s=3.0",
            "reference_mode=registered",
        ):
            self.assertIn(expected, second)

    def test_native_request_keys_distinguish_inputs_and_are_instance_scoped(self):
        backend = self.backend()

        def fields():
            return dict(
                part.split("=", 1)
                for part in self.native_log.snapshot()[-1]["message"]
                .removeprefix("MOSS native: ")
                .split("; ")
            )

        with patch(
            "vntts.speech.backends.moss.cpp_backend.secrets.randbits", return_value=123
        ):
            backend.render(SynthesisRequest("Narrator", "First phrase.")).collect()
        first = fields()
        self.assertEqual(first["seed"], "123")
        backend.render(
            SynthesisRequest("Narrator", "Second phrase.", seed=123)
        ).collect()
        second = fields()
        self.assertNotEqual(first["request_key"], second["request_key"])
        self.assertEqual(first["reference_key"], second["reference_key"])
        self.assertRegex(first["request_key"], r"^[0-9a-f]{24}$")
        backend.render(
            SynthesisRequest("Narrator", "Second phrase.", seed=124)
        ).collect()
        changed_seed = fields()
        self.assertNotEqual(second["request_key"], changed_seed["request_key"])
        self.assertEqual(second["reference_key"], changed_seed["reference_key"])
        sf.write(self.reference, np.full(4800, 0.2), 48000)
        backend.render(
            SynthesisRequest("Narrator", "New reference.", seed=124)
        ).collect()
        self.assertNotEqual(changed_seed["reference_key"], fields()["reference_key"])
        self.assertNotEqual(
            backend._diagnostic_key("same"), self.backend()._diagnostic_key("same")
        )

    def test_random_seed_never_uses_native_random_sentinel(self):
        backend = self.backend()
        with patch(
            "vntts.speech.backends.moss.cpp_backend.secrets.randbits", return_value=0
        ):
            backend.render(SynthesisRequest("Narrator", "Random seed.")).collect()
        body = json.loads((self.root / "request.json").read_text())
        self.assertEqual(body["sampling"]["seed"], 1)

    def test_native_sampling_contract_invalidates_persistent_synthesis_cache(self):
        request = SynthesisRequest("Narrator", "Fixed preview.", seed=0)
        with patch(
            "vntts.speech.backends.moss.cpp_backend.NATIVE_GENERATION_CONTRACT",
            "nonzero-seed-v1",
        ):
            previous = self.backend()
            previous.render(request).collect()
            previous.shutdown()
        current = self.backend()
        result = current.render(request).collect()
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        current.audio_cache.clear()
        repeated = current.render(request).collect()
        self.assertEqual(repeated.diagnostics.cache_source, "persistent-cache")

    def test_resource_probe_failure_cannot_fail_synthesis(self):
        self.resource_probe.return_value.finish.side_effect = RuntimeError("private")
        result = self.backend().render(SynthesisRequest("Narrator", "Hello.")).collect()
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        event = self.native_log.report()["events"][-1]["native"]
        self.assertEqual(event["resources"], {"status": "probe-failed"})
        self.assertNotIn("private", str(self.native_log.report()))

    def test_preview_retry_export_correlates_native_attempts_and_quality(self):
        from tests.pregeneration.job_fixtures import ambiguous_fixture
        from vntts.pregeneration.playback.audition import (
            VoiceAuditionIncomplete,
            VoiceAuditionPreviewService,
        )

        (self.root / "audition").touch()
        plan, group, _manifest = ambiguous_fixture(self.root)

        def factory(_name, registry, _cache, **_options):
            backend = self.backend()
            backend.registry = registry
            return backend

        service = VoiceAuditionPreviewService(
            self.root / "previews", backend_factory=factory
        )
        self.addCleanup(service.close)
        source = group.candidates[0].source_id
        with self.assertRaises(VoiceAuditionIncomplete):
            service.generate(plan, group, source)
        accepted = service.generate(plan, group, source)
        replay = service.generate(plan, group, source)
        self.assertEqual(accepted.seed, 2)
        self.assertTrue(replay.reused)
        path = SupportBundleBuilder(
            AppSettings(), RuntimeSupportLog(), dependency_probe=lambda: {}
        ).build(self.root / "retry-support.zip")
        with zipfile.ZipFile(path) as archive:
            report = json.loads(archive.read("native-speech.json"))
        native = [entry["native"] for entry in report["events"]]
        fresh = [row for row in native if row["operation"] == "fresh-generation"]
        final = [row for row in native if row["operation"] == "preview-outcome"]
        self.assertEqual([row["seed"] for row in fresh], [1, 2])
        self.assertEqual(
            [row["outcome"] for row in final], ["limited", "success", "success"]
        )
        self.assertEqual(len({row["logical_key"] for row in final}), 1)
        self.assertEqual(
            [row["attempt_id"] for row in fresh],
            [row["attempt_id"] for row in final[:2]],
        )
        self.assertEqual(report["active_requests"], [])
        self.assertTrue(any(row["operation"] == "preview-quality" for row in native))
        self.assertNotIn(group.sample_text, json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_native_timings_survive_shutdown_and_export_without_private_inputs(self):
        (self.root / "phase-timings").touch()
        backend = self.backend()
        first = SynthesisRequest("Narrator", "Private phrase not for export.", seed=7)
        backend.render(first).collect()
        message = self.native_log.snapshot()[-1]["message"]
        request_key = message.split("request_key=")[1].split(";")[0]
        for expected in (
            "outcome=complete",
            "reference=encoded",
            "reference_encoding_s=0.4",
            "prefill_s=0.05",
            "gen_s=1.25",
            "decode_s=0.125",
            "gen_backbone_s=0.5",
            "gen_frame_decoder_s=0.6",
            "gen_input_embedding_s=0.02",
        ):
            self.assertIn(expected, message)
        event = self.native_log.report()["events"][-1]["native"]
        for field in (
            "reference_prepare_s",
            "http_round_trip_s",
            "response_pcm_decode_s",
        ):
            self.assertIsInstance(event[field], float)
            self.assertGreaterEqual(event[field], 0)
            self.assertLessEqual(event[field], event["request_s"] + 0.001)
        (self.root / "phase-timings").unlink()
        backend.render(
            SynthesisRequest("Narrator", "Another private phrase.")
        ).collect()
        event = self.native_log.report()["events"][-1]["native"]
        for field in ("gen_backbone_s", "gen_frame_decoder_s", "gen_input_embedding_s"):
            self.assertIsNone(event[field])
        self.assertIn(
            "reference=cached-codes", self.native_log.snapshot()[-1]["message"]
        )
        backend.render(first).collect()
        self.assertIn("operation=cached-wav", self.native_log.snapshot()[-1]["message"])
        self.assertIn("gen_s=unavailable", self.native_log.snapshot()[-1]["message"])
        self.assertNotIn(
            "http_round_trip_s", self.native_log.report()["events"][-1]["native"]
        )
        backend.audio_cache.clear()
        backend.render(first).collect()
        self.assertIn(
            "cache=persistent-cache", self.native_log.snapshot()[-1]["message"]
        )
        directory = Path(backend.server_directory.name)
        server_pid = backend.server.pid
        backend.shutdown()
        stops = [
            entry["native"]
            for entry in self.native_log.report()["events"]
            if entry["native"]["operation"] == "server-stop"
        ]
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]["server_pid"], server_pid)
        self.assertEqual(stops[0]["reason"], "shutdown")
        self.assertIsNone(backend.server_directory)
        if sys.platform != "win32":
            self.assertFalse(directory.exists())
        output = SupportBundleBuilder(
            AppSettings(),
            RuntimeSupportLog(),
            dependency_probe=lambda: {},
        ).build(self.root / "support.zip")
        with zipfile.ZipFile(output) as archive:
            report = archive.read("native-speech.json").decode()
        self.assertIn("reference=cached-codes", report)
        self.assertIn("operation=server-start", report)
        self.assertIn("request_key=" + request_key, report)
        self.assertIn("seed=7", report)
        self.assertIn('"native_rss_peak_bytes": 1024', report)
        self.assertIn('"reference_sample_rate": 48000', report)
        self.assertNotIn(backend._diagnostic_salt.hex(), report)
        for field, value in (
            ("gen_backbone_s", 0.5),
            ("gen_frame_decoder_s", 0.6),
            ("gen_input_embedding_s", 0.02),
        ):
            self.assertIn(f'"{field}": {value}', report)
        for field in (
            "reference_prepare_s",
            "http_round_trip_s",
            "response_pcm_decode_s",
        ):
            self.assertIn(f'"{field}":', report)
        for private_value in (first.text, str(self.reference), str(directory)):
            self.assertNotIn(private_value, report)
        for index in range(25):
            self.native_log.add("test", str(index))
        self.assertEqual(len(self.native_log.snapshot()), 20)

    def test_missing_failed_and_cancelled_timings_do_not_reuse_previous_request(self):
        backend = self.backend()
        backend.render(SynthesisRequest("Narrator", "First.")).collect()
        (self.root / "missing-timings").touch()
        backend.render(SynthesisRequest("Narrator", "Without timings.")).collect()
        message = self.native_log.snapshot()[-1]["message"]
        self.assertIn("gen_s=unavailable", message)
        self.assertIn("prefill_s=unavailable", message)
        with self.assertRaises(TTSSynthesisError):
            backend.render(SynthesisRequest("Narrator", "Fail.")).collect()
        message = self.native_log.snapshot()[-2]["message"]
        self.assertIn("outcome=failed", message)
        self.assertIn("gen_s=unavailable", message)
        self.assertIn("audio_frames=unavailable", message)
        event = self.native_log.report()["events"][-2]["native"]
        self.assertIsInstance(event["reference_prepare_s"], float)
        self.assertIsInstance(event["http_round_trip_s"], float)
        self.assertIsNone(event["response_pcm_decode_s"])
        self.assertEqual(
            self.native_log.report()["events"][-1]["native"]["reason"],
            "generation-failed",
        )
        self.assertIsNone(backend.server_directory)

    def test_native_log_tail_keeps_bounds_offsets_and_writer_position(self):
        path = self.root / "native.log"
        payload = b"x" * (65 * 1024) + b"\nlast line\xff"
        path.write_bytes(payload)
        with path.open("r+b") as writer:
            writer.seek(7)
            output, complete = _read_native_log_tail(path)
            self.assertEqual(output, payload[-64 * 1024 :].decode("utf-8", "replace"))
            self.assertFalse(complete)
            self.assertEqual(writer.tell(), 7)
            offset = len(payload) - len(b"last line\xff")
            self.assertEqual(
                _read_native_log_tail(path, offset), ("last line\ufffd", True)
            )
            self.assertEqual(_read_native_log_tail(path, len(payload)), ("", True))
            self.assertEqual(writer.tell(), 7)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_native_log_readers_refuse_swapped_fifo_and_recover(self):
        path = self.root / "native.log"
        payload = (
            b'VNTTS_STARTUP_FAILURE_JSON={"category":"local_gpu"}\n'
            b"[generate] generated 2 steps in 1.50s\n"
        )
        path.write_bytes(payload)
        readers = (
            lambda: _startup_failure_category(path),
            lambda: _native_stage_timings(path, 0, {}, 600)["gen_s"],
        )
        for read, expected in zip(readers, ("local_gpu", 1.5), strict=True):
            with self.subTest(reader=read):
                gate: RegularFileGate = {"path": path, "armed": True}
                with swap_at_acquisition(self, gate):
                    self.assertIsNone(read())
                self.assertEqual(read(), expected)
        gate: RegularFileGate = {"path": path, "armed": True}
        with (
            swap_at_acquisition(self, gate),
            self.assertRaisesRegex(OSError, "regular file"),
        ):
            _read_native_log_tail(path)
        self.assertIn("generated 2 steps", _read_native_log_tail(path)[0])

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_runtime_placement_keeps_raw_log_refusal_and_recovers(self):
        backend = self.backend()
        path = Path(backend.server_log.name)
        gate: RegularFileGate = {"path": path, "armed": True}
        with (
            swap_at_acquisition(self, gate),
            self.assertRaisesRegex(OSError, "regular file"),
        ):
            backend._confirmed_runtime_status()
        self.assertIn("MOSS C++", backend._confirmed_runtime_status())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_registered_reference_refuses_swapped_fifo_before_cache_or_decoder(self):
        backend = self.backend()
        directory = Path(backend.server_directory.name)
        for phase in ("identity", "snapshot"):
            with self.subTest(phase=phase):
                gate: RegularFileGate = {
                    "path": self.reference,
                    "armed": phase == "identity",
                }

                def cache_miss(*_args):
                    gate["armed"] = True
                    return None

                with (
                    swap_at_acquisition(self, gate),
                    patch.object(
                        backend, "_registered_reference", side_effect=cache_miss
                    ) as cache,
                    patch(
                        "vntts.speech.backends.moss.cpp_backend._normalize_reference_audio"
                    ) as normalize,
                    patch(
                        "vntts.speech.backends.moss.cpp_backend.SpooledTemporaryFile"
                    ) as snapshot,
                    self.assertRaisesRegex(OSError, "regular file"),
                ):
                    backend._prepare_reference(
                        self.reference, directory, registered=True
                    )
                self.assertEqual(cache.call_count, phase == "snapshot")
                normalize.assert_not_called()
                snapshot.assert_not_called()
        prepared = backend._prepare_reference(
            self.reference, directory, registered=True
        )
        self.assertTrue(prepared[2].startswith(b"RIFF"))

    def test_native_timing_parser_bounds_log_and_rejects_invalid_measurements(self):
        log = self.root / "native.log"
        log.write_text(
            "private text/path must never be exported\n"
            "[generate] encoded reference: 2 frames (0.16s) in 0.30s\n"
            "[generate] generated 2 steps in 1.50s\n"
            "[generate] codec decode produced 9600 samples (0.10s audio) in 0.20s\n"
        )
        report = _native_stage_timings(log, 0, {}, 600)
        self.assertEqual(report["reference_encoding_s"], 0.3)
        self.assertEqual(report["gen_s"], 1.5)
        self.assertEqual(report["decode_s"], 0.2)
        self.assertNotIn("private", str(report))
        self.assertIsNone(
            _native_stage_timings(log, log.stat().st_size, {}, 600)["gen_s"]
        )
        for invalid in ("nan", "inf", "-1", "bad", "1e308"):
            self.assertIsNone(
                _native_stage_timings(
                    log, 0, {"x-moss-generate-seconds": invalid}, 600
                )["gen_s"]
            )
        log.write_text(
            "x" * (65 * 1024) + "\nreference [S1]: 2 frames (cached codes)\n"
        )
        self.assertEqual(
            _native_stage_timings(log, 0, {}, 600)["reference"], "unavailable"
        )

    def test_optional_native_phases_reject_invalid_values_and_preserve_zero(self):
        for field, header in (
            ("gen_backbone_s", "x-moss-backbone-seconds"),
            ("gen_frame_decoder_s", "x-moss-frame-decoder-seconds"),
            ("gen_input_embedding_s", "x-moss-input-embedding-seconds"),
        ):
            with self.subTest(field=field):
                self.assertIsNone(_native_stage_timings(None, 0, {}, 600)[field])
                self.assertEqual(
                    _native_stage_timings(None, 0, {header: "0"}, 600)[field], 0.0
                )
                for invalid in ("nan", "inf", "-1", "bad", "601", "1e308"):
                    self.assertIsNone(
                        _native_stage_timings(None, 0, {header: invalid}, 600)[field]
                    )

    def test_native_request_time_excludes_consumer_playback_delay(self):
        backend = self.backend()
        with patch(
            "vntts.speech.backends.moss.cpp_backend.monotonic", return_value=10.0
        ) as clock:
            stream = backend.render(SynthesisRequest("Narrator", "Timing test."))
            next(stream)
            clock.return_value = 100.0
            stream.collect()
        self.assertIn("request_s=0.0", self.native_log.snapshot()[-1]["message"])
        event = self.native_log.report()["events"][-1]["native"]
        for field in (
            "reference_prepare_s",
            "http_round_trip_s",
            "response_pcm_decode_s",
        ):
            self.assertEqual(event[field], 0.0)

    def test_stopped_server_before_request_is_reported_without_dereferencing_it(self):
        backend = self.backend()
        with patch.object(
            backend,
            "_start_server",
            side_effect=lambda _cancelled: backend._stop_server(),
        ):
            with self.assertRaisesRegex(TTSSynthesisError, "stopped before generation"):
                backend.render(SynthesisRequest("Narrator", "Stopped.")).collect()
        self.assertIn("outcome=failed", self.native_log.snapshot()[-1]["message"])
        event = self.native_log.report()["events"][-1]["native"]
        for field in (
            "reference_prepare_s",
            "http_round_trip_s",
            "response_pcm_decode_s",
        ):
            self.assertIsNone(event[field])

    def test_default_requests_gpu_offload_but_explicit_cpu_is_respected(self):
        for layers in (None, "0"):
            with self.subTest(layers=layers):
                os.environ.pop("VNTTS_MOSS_GPU_LAYERS", None)
                if layers is not None:
                    os.environ["VNTTS_MOSS_GPU_LAYERS"] = layers
                progress = []
                backend = self.backend(startup_progress=progress.append)
                command = self.commands[-1]
                self.assertEqual(
                    command[command.index("--n-gpu-layers") + 1], layers or "-1"
                )
                self.assertIn("--aux-cpu", command)
                self.assertTrue(
                    any(
                        ("CPU only" if layers == "0" else "automatic GPU offload")
                        in message
                        for message in progress
                    )
                )
                backend.shutdown()

    def test_aux_cpu_worker_ladder_is_conservative(self):
        self.assertEqual(
            [_aux_cpu_workers(value) for value in (0, 1, 3, 4, 7, 8, 15, 16)],
            [1, 1, 1, 2, 2, 4, 4, 8],
        )

    def _managed_backend(self):
        return MossCppVoiceRouterBackend(
            CharacterVoiceRegistry(),
            narrator_reference=self.reference,
            persistent_audio_cache_directory=self.root / "cache",
            prompt_cache_directory=self.root / "prompts",
            startup_timeout=10,
        )

    @staticmethod
    def _managed_environment():
        return {
            name: value
            for name, value in os.environ.items()
            if not name.startswith("VNTTS_")
        }

    def test_managed_runtime_adapts_workers_and_confirms_structured_placement(self):
        (self.root / "adaptive-runtime").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_backend.os.cpu_count", return_value=8
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        command = self.commands[-1]
        self.assertIn("--local-gpu", command)
        self.assertEqual(command[command.index("--aux-cpu-threads") + 1], "4")
        self.assertIn("Vulkan GPU", backend.runtime_status)
        self.assertIn("Test Vulkan GPU", backend.runtime_status)
        self.assertIn("auxiliary CPU workers: 4", backend.runtime_status)
        self.assertIn("local_gpu=1:aux_cpu_threads=4", backend.model_name)
        backend._stop_server()
        with patch(
            "vntts.speech.backends.moss.cpp_backend.os.cpu_count", return_value=16
        ):
            backend._start_server(lambda: False)
        self.assertEqual(
            self.commands[-1][self.commands[-1].index("--aux-cpu-threads") + 1], "8"
        )
        self.assertIn("aux_cpu_threads=8", backend.model_name)

    def test_managed_runtime_skips_local_gpu_when_vulkan_is_unavailable(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "no-vulkan").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        self.assertNotIn("--local-gpu", self.commands[-1])
        self.assertFalse(self.native_log.report()["latest_runtime"]["vulkan_available"])

    def test_adaptive_qualification_can_force_cpu_and_worker_count(self):
        (self.root / "adaptive-runtime").touch()
        with patch.dict(
            os.environ,
            {
                "VNTTS_MOSS_QUALIFY_ADAPTIVE": "1",
                "VNTTS_MOSS_GPU_LAYERS": "0",
                "VNTTS_MOSS_AUX_CPU_THREADS": "4",
            },
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        command = self.commands[-1]
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
        self.assertNotIn("--local-gpu", command)
        self.assertEqual(command[command.index("--aux-cpu-threads") + 1], "4")
        self.assertIn("auxiliary CPU workers: 4", backend.runtime_status)

    def test_managed_local_gpu_failure_restarts_once_without_local_gpu(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "fail-local-gpu").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
            patch(
                "vntts.speech.backends.moss.cpp_backend.os.cpu_count", return_value=4
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        self.assertEqual(len(self.children), 2)
        self.assertIn("--local-gpu", self.commands[0])
        self.assertNotIn("--local-gpu", self.commands[1])
        self.assertEqual(
            self.commands[1][self.commands[1].index("--n-gpu-layers") + 1], "-1"
        )
        self.assertIn("fallback: local gpu", backend.runtime_status)
        self.assertIn("local_gpu=0:aux_cpu_threads=2", backend.model_name)
        runtime = self.native_log.report()["latest_runtime"]
        self.assertEqual(runtime["fallback_reason"], "local_gpu")
        self.assertEqual(runtime["aux_cpu_threads"], 2)
        self.assertEqual(runtime["device"], "Test Vulkan GPU")
        (self.root / "fail-local-gpu").unlink()
        backend._stop_server()
        backend._start_server(lambda: False)
        self.assertIn("--local-gpu", self.commands[-1])
        self.assertNotIn("fallback:", backend.runtime_status)

    def test_managed_vulkan_failure_restarts_once_on_cpu(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "fail-vulkan").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        self.assertEqual(len(self.children), 2)
        self.assertEqual(
            self.commands[1][self.commands[1].index("--n-gpu-layers") + 1], "0"
        )
        self.assertNotIn("--local-gpu", self.commands[1])
        self.assertIn("fallback: vulkan allocation", backend.runtime_status)
        self.assertIn("MOSS may be slow on CPU", backend.runtime_status)
        self.assertIn("choose Pocket TTS in Voices", backend.runtime_status)
        self.assertIsNone(self.native_log.report()["latest_runtime"]["device"])

    def test_advertised_invalid_managed_capabilities_are_rejected(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "adaptive-invalid").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
            self.assertRaisesRegex(TTSConfigurationError, "capabilities"),
        ):
            self._managed_backend()
        self.assertEqual(self.children, [])

    def test_managed_capabilities_ignore_vulkan_stderr(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "capabilities-stderr").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        self.assertTrue(backend._adaptive_managed_runtime)
        self.assertEqual(len(self.children), 1)

    def test_managed_runtime_does_not_retry_unrelated_startup_failure(self):
        (self.root / "adaptive-runtime").touch()
        (self.root / "fail-unknown").touch()
        with (
            patch.dict(os.environ, self._managed_environment(), clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
            self.assertRaisesRegex(
                TTSConfigurationError, "fallback was not applicable"
            ),
        ):
            self._managed_backend()
        self.assertEqual(len(self.children), 1)

    def test_explicit_runtime_does_not_negotiate_managed_controls(self):
        (self.root / "adaptive-runtime").touch()
        with (
            patch("vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"),
            patch(
                "vntts.speech.backends.moss.cpp_backend.moss_cpp_paths",
                return_value=(
                    Path(sys.executable),
                    self.model,
                    self.model.with_suffix(".extras.gguf"),
                ),
            ),
        ):
            backend = self._managed_backend()
        self.addCleanup(backend.shutdown)
        self.assertNotIn("--local-gpu", self.commands[-1])
        self.assertNotIn("--aux-cpu-threads", self.commands[-1])

    def test_server_failure_and_truncated_wav_cannot_populate_cache(self):
        backend = self.backend()
        for text in ("Fail.", "Truncated."):
            with self.subTest(text=text):
                request = SynthesisRequest("Narrator", text)
                with self.assertRaises(TTSSynthesisError):
                    backend.render(request).collect()
                self.assertIsNone(backend.server)
                self.assertEqual(list((self.root / "cache").glob("*.npy")), [])

    def test_cancellation_kills_owned_server_and_next_render_restarts(self):
        backend = self.backend()
        cancellation = Event()
        result = []
        task = Thread(
            target=lambda: result.append(
                backend.render(
                    SynthesisRequest("Narrator", "Wait.", cancellation=cancellation),
                ).collect()
            )
        )
        task.start()
        try:
            for _ in range(100):
                if (self.root / "request.json").exists():
                    break
                cancellation.wait(0.02)
            self.assertTrue((self.root / "request.json").exists())
            cancellation.set()
            task.join(5)
            self.assertFalse(task.is_alive())
            self.assertEqual(result[0].completion, SynthesisCompletion.CANCELLED)
            events = [entry["native"] for entry in self.native_log.report()["events"]]
            event = events[-2]
            self.assertEqual(event["outcome"], "cancelled")
            self.assertIsNone(event["gen_s"])
            self.assertIsInstance(event["reference_prepare_s"], float)
            self.assertIsNone(event["http_round_trip_s"])
            self.assertIsNone(event["response_pcm_decode_s"])
            self.assertEqual(events[-1]["operation"], "server-stop")
            self.assertEqual(events[-1]["reason"], "generation-cancelled")
            self.assertIsNotNone(self.children[0].poll())
            self.assertEqual(
                backend.render(SynthesisRequest("Narrator", "Again."))
                .collect()
                .completion,
                SynthesisCompletion.COMPLETE,
            )
            self.assertEqual(len(self.children), 2)
        finally:
            cancellation.set()
            backend.shutdown()
            task.join(5)

    def test_qualification_cancellation_receipt_confirms_fresh_server(self):
        backend = self.backend()
        output = self.root / "qualification"
        output.mkdir()
        responses, restore = native_probe._capture_native_response(backend)
        try:
            receipt = native_probe._cancel_and_restart(
                backend,
                output,
                7,
                responses,
                timeout=5,
                cancellation_text="Wait.",
            )
        finally:
            restore()
        self.assertEqual(receipt["cancelled_completion"], "cancelled")
        self.assertEqual(receipt["cancelled_outcome"], "cancelled")
        self.assertTrue(receipt["cancelled_server"]["confirmed_exited"])
        self.assertEqual(receipt["restart_attempt"]["completion"], "complete")
        self.assertIn("raw_response", receipt["restart_attempt"])
        self.assertEqual(
            json.loads((self.root / "request.json").read_text())["text"],
            "The storm has passed.",
        )
        self.assertNotEqual(
            receipt["cancelled_server"]["pid"], receipt["restart_server_pid"]
        )

    def test_weights_and_runtime_settings_have_distinct_cache_identity(self):
        backend = self.backend()
        identity = backend.model_name
        backend.shutdown()
        self.model.with_suffix(".extras.gguf").write_bytes(b"GGUF different codec")
        changed = self.backend()
        self.assertNotEqual(changed.model_name, identity)

    def test_windows_without_cpp_configuration_never_loads_mlx(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("vntts.speech.backends.moss.cpp_installation.sys.platform", "win32"),
            patch("vntts.speech.worker.factories._isolated_backend_constructor") as mlx,
            patch(
                "vntts.speech.backends.moss.cpp_installation.ensure_moss_cpp"
            ) as setup,
            self.assertRaisesRegex(TTSConfigurationError, r"C\+\+/GGUF"),
        ):
            create_moss_worker_backend(CharacterVoiceRegistry())
        mlx.assert_not_called()
        setup.assert_called_once()

    def test_cpp_environment_replaces_saved_mlx_model_path(self):
        _exe, model, _sidecar = moss_cpp_paths("/old/models/moss-mlx-int8")
        self.assertEqual(model, self.model.resolve())

    def test_missing_native_files_identify_paths_instead_of_claiming_mlx(self):
        missing = self.root / "missing-server.exe"
        with patch.dict(os.environ, {"VNTTS_MOSS_CPP_EXECUTABLE": str(missing)}):
            with self.assertRaises(TTSConfigurationError) as caught:
                moss_cpp_paths("/old/models/moss-mlx-int8")
        message = str(caught.exception)
        self.assertIn(f"Native server executable is missing: {missing}", message)
        self.assertNotIn("Model GGUF is missing", message)
        self.assertNotIn("MLX", message)

        self.model.unlink()
        self.model.with_suffix(".extras.gguf").unlink()
        with self.assertRaises(TTSConfigurationError) as caught:
            moss_cpp_paths()
        message = str(caught.exception)
        self.assertIn(f"Model GGUF is missing: {self.model}", message)
        self.assertIn(
            f"Audio sidecar is missing: {self.model.with_suffix('.extras.gguf')}",
            message,
        )
        self.assertIn("--model PATH", message)

    def test_invalid_setup_and_windows_routing(self):
        settings = AppSettings(speech_backend="moss-tts", tts_model=str(self.model))
        self.assertEqual(
            resolve_pregeneration_settings(settings).speech_backend,
            "moss-tts",
        )
        with patch.dict(os.environ, {"VNTTS_MOSS_GPU_LAYERS": "oops"}):
            with self.assertRaises(TTSConfigurationError):
                self.backend()
        self.model.with_suffix(".extras.gguf").unlink()
        with self.assertRaisesRegex(TTSConfigurationError, "sidecar"):
            moss_cpp_paths()
        self.assertEqual(self.children, [])

    def test_wrong_server_model_and_cancelled_startup_leave_no_child(self):
        with patch.object(
            MossCppVoiceRouterBackend,
            "_http",
            return_value=(200, {}, b'{"architecture":"moss_tts_delay"}'),
        ):
            with self.assertRaisesRegex(TTSConfigurationError, "Local v1.5"):
                self.backend()
        self.assertIsNotNone(self.children[0].poll())
        cancellation = Event()
        cancellation.set()
        with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
            self.backend(startup_cancellation=cancellation)
        self.assertEqual(len(self.children), 1)

    def test_failed_load_after_server_restart_releases_owned_resources(self):
        backend = self.backend()
        backend._stop_server()
        directories = []

        def wrong_info(*_args, **_kwargs):
            directories.append(Path(backend.server_directory.name))
            return 200, {}, b'{"architecture":"moss_tts_delay"}'

        with (
            patch.object(backend, "_http", side_effect=wrong_info),
            self.assertRaisesRegex(TTSConfigurationError, "Local v1.5"),
        ):
            backend.load()

        self.assertIsNotNone(self.children[-1].poll())
        self.assertIsNone(backend.server_log)
        self.assertIsNone(backend.server_directory)
        self.assertFalse(directories[0].exists())

    def test_cancelled_load_after_server_restart_stops_child(self):
        backend = self.backend()
        backend._stop_server()
        cancellation = Event()
        backend.startup_cancellation = cancellation
        directories = []

        def cancel_during_http(*_args, **_kwargs):
            directories.append(Path(backend.server_directory.name))
            cancellation.set()
            raise OSError("not ready")

        with (
            patch.object(backend, "_http", side_effect=cancel_during_http),
            self.assertRaisesRegex(TTSSynthesisError, "cancelled"),
        ):
            backend.load()

        self.assertIsNotNone(self.children[-1].poll())
        self.assertIsNone(backend.server_log)
        self.assertIsNone(backend.server_directory)
        self.assertFalse(directories[0].exists())

    def test_onboarding_checks_cpp_files_without_installing_mlx(self):
        settings = AppSettings(speech_backend="moss-tts", tts_model=str(self.model))
        diagnostics = OnboardingDiagnostics()
        with patch(
            "vntts.speech.runtime.installation.ensure_speech_runtime"
        ) as install:
            with patch.object(diagnostics, "run", return_value=()):
                diagnostics.prepare_and_run(
                    settings, cancellation=Event(), progress=lambda _: None
                )
            install.assert_not_called()
        result = diagnostics._check_model(settings)
        self.assertEqual(result.name, "MOSS C++ runtime")
        self.assertEqual(result.status, "warning")

    def test_windows_benchmark_arguments_render_and_shutdown(self):
        with patch(
            "vntts.tts_benchmark.find_default_voice_manifest", return_value=None
        ):
            result = benchmark_main(
                [
                    "--backend",
                    "moss-tts",
                    "--model",
                    str(self.model),
                    "--character",
                    "Narrator",
                    "--narrator-reference",
                    str(self.reference),
                    "--output",
                    str(self.root / "benchmark"),
                ]
            )
        self.assertEqual(result, 0)
        self.assertTrue(list((self.root / "benchmark").glob("*.wav")))
        self.assertTrue(all(child.poll() is not None for child in self.children))


if __name__ == "__main__":
    unittest.main()
