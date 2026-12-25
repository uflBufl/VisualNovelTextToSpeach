"""One private audio.cpp server for Fish streaming and offline inference."""

from __future__ import annotations

import base64
import http.client
import io
import json
import secrets
import socket
import subprocess
import wave
from collections.abc import Callable, Generator, Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
from uuid import uuid4

from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.native_resources import NativeResourceSampler
from vntts.speech.backends.fish.gguf_installation import FishGgufPaths
from vntts.speech.backends.native_process import (
    _launch_owned_process,
    _WindowsKillOnCloseJob,
)
from vntts.speech.errors import TTSInputError, is_fatal_cuda_message
from vntts.speech.synthesis import MAX_SPEECH_SECONDS
from vntts.subprocess_utils import terminate_running_process
from vntts.support import performance_operation_id, record_background_operation

RATE = 44100
DEVICE = "cuda"
SPEAKER_TAG = "<|speaker:0|>"
_HOST = "127.0.0.1"
# The native guard allows a final codec frame beyond the PCM duration.
_MAX_AUDIO_BYTES = RATE * 2 * (MAX_SPEECH_SECONDS + 1)
_MAX_ERROR_BYTES = 8192
_MODES = ("streaming", "offline")


def _rejection_reason(response: http.client.HTTPResponse) -> str:
    # audio.cpp may include the request text or a local path in error.message.
    # Only use known signatures and never propagate the payload to diagnostics.
    fallback = (
        "invalid_request" if response.status in (400, 413, 415, 422) else "server_error"
    )
    data = response.read(_MAX_ERROR_BYTES + 1)
    if len(data) > _MAX_ERROR_BYTES:
        return fallback
    if response.length:
        raise ValueError("Incomplete Fish GGUF error response")
    try:
        payload = json.loads(data)
    except ValueError, RecursionError:
        return fallback
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return fallback
    message = error.get("message")
    # v0.9.8 reports these input errors as server_error (HTTP 500).
    if message in (
        "Fish Audio prepare with inline reference audio requires reference_text option",
        "Fish Audio request with inline reference audio requires reference_text option",
    ):
        return "missing_reference_text"
    if (
        error.get("type") == "invalid_request_error"
        or message == "Fish Audio request text must not be empty"
    ):
        return "invalid_request"
    if (
        isinstance(message, str)
        and response.status >= 500
        and is_fatal_cuda_message(message)
    ):
        return "fatal_cuda"
    return fallback


def _wav_pcm(data: bytes) -> bytes:
    with wave.open(io.BytesIO(data), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("Fish GGUF expected 44.1 kHz mono PCM16")
        count = wav.getnframes()
        pcm = wav.readframes(count)
        if not pcm or len(pcm) != count * 2 or len(pcm) > _MAX_AUDIO_BYTES:
            raise ValueError("Invalid Fish GGUF WAV length")
        return pcm


def _events(response: http.client.HTTPResponse) -> Iterator[dict[str, object]]:
    while line := response.readline(2 * _MAX_AUDIO_BYTES):
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        yield json.loads(data)


def _batch_pcm(response: http.client.HTTPResponse, count: int) -> list[bytes]:
    results: dict[int, bytes] = {}
    finished = False
    for event in _events(response):
        if event.get("type") == "task.batch.done" and not finished:
            finished = event.get("result_count") == count
            if finished:
                continue
        index = event.get("index")
        result = event.get("result")
        if (
            finished
            or event.get("type") != "task.batch.result"
            or type(index) is not int
            or not 0 <= index < count
            or index in results
            or not isinstance(result, dict)
        ):
            raise ValueError("Invalid Fish GGUF batch response")
        results[index] = _wav_pcm(base64.b64decode(result["audio"], validate=True))
    if not finished or len(results) != count:
        raise ValueError("Incomplete Fish GGUF batch")
    return [results[index] for index in range(count)]


def _stream_pcm(response: http.client.HTTPResponse) -> Iterator[bytes]:
    finished = False
    total = 0
    for event in _events(response):
        if event.get("type") == "speech.audio.delta" and not finished:
            audio = event.get("audio")
            if not isinstance(audio, str):
                raise ValueError("Invalid Fish GGUF audio data")
            pcm = base64.b64decode(audio, validate=True)
            total += len(pcm)
            if len(pcm) % 2 or total > _MAX_AUDIO_BYTES:
                raise ValueError("Invalid Fish GGUF PCM16 chunk")
            if pcm:
                yield pcm
        elif event.get("type") == "speech.audio.done":
            finished = True
        else:
            raise ValueError("Unexpected Fish GGUF streaming event")
    if not finished or not total:
        raise ValueError("Incomplete Fish GGUF audio stream")


class FishServer:
    """The backend serializes render calls. Shutdown may run on another thread."""

    def __init__(
        self, *, model_bits: int, startup_timeout: float, request_timeout: float
    ) -> None:
        self.model_bits = model_bits
        self.process: subprocess.Popen[bytes] | None = None
        self._worker_id: str | None = None
        self._job: _WindowsKillOnCloseJob | None = None
        self._lock = Lock()
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._port = 0
        self._ids: dict[str, str] = {}
        self._mode: str | None = None
        self._sampled_batch = False

    @property
    def has_rendered(self) -> bool:
        # With lazy loading, /v1/models is available before CUDA initialization.
        # Only a successful render sets _mode, and stop() clears it on restart.
        process = self.process
        return (
            self._mode is not None
            and process is not None
            and process.poll() is None
            and self.process is process
        )

    def stop(self) -> None:
        with self._lock:
            started = monotonic()
            process, self.process = self.process, None
            worker_id, self._worker_id = self._worker_id, None
            self._mode = None
            self._sampled_batch = False

            def drain_process() -> None:
                if process is None:
                    return
                try:
                    terminate_running_process(process)
                finally:
                    record_background_operation(
                        "fish-gguf-server-stop",
                        (monotonic() - started) * 1000,
                        "complete" if process.returncode is not None else "unconfirmed",
                        worker_pid=process.pid,
                        worker_id=worker_id,
                        exit_code=process.returncode,
                    )

            with cleanup_on_exit(drain_process, description="Fish GGUF server cleanup"):
                if self._job is not None:
                    self._job.close()
                    self._job = None

    def start(self, paths: FishGgufPaths, cancelled: Callable[[], bool]) -> None:
        self.stop()
        with socket.socket() as sock:
            sock.bind((_HOST, 0))
            self._port = sock.getsockname()[1]
        # Check the instance before sending any text or reference to this port.
        self._ids = {mode: secrets.token_hex(16) for mode in _MODES}
        config = {
            "host": _HOST,
            "port": self._port,
            "backend": DEVICE,
            "model_spec_override": str(paths.server.parent / "model_specs"),
            "max_loaded_models": 1,
            "lazy_load": True,
            "models": [
                {
                    "id": self._ids[mode],
                    "family": "fish_audio",
                    "path": str(paths.model),
                    "task": "clon",
                    "mode": mode,
                    "session_options": {
                        "fish_audio.reference_cache_slots": 2,
                        **(
                            {
                                "fish_audio.codec_window_frames": 32,
                                "fish_audio.codec_overlap": True,
                            }
                            if mode == "offline"
                            else {}
                        ),
                    },
                }
                for mode in _MODES
            ],
        }
        try:
            with TemporaryDirectory(prefix="vntts-fish-") as directory:
                filename = Path(directory) / "server.json"
                filename.write_text(
                    json.dumps(config, ensure_ascii=False), encoding="utf-8"
                )
                with self._lock:
                    if cancelled():
                        raise InterruptedError("Fish GGUF startup cancelled")
                    started = monotonic()
                    worker_id = uuid4().hex
                    self.process, self._job = _launch_owned_process(
                        [str(paths.server), "--config", str(filename), "--no-ui"],
                        cwd=paths.server.parent,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    process = self.process
                    self._worker_id = worker_id
                    record_background_operation(
                        "fish-gguf-server-start",
                        (monotonic() - started) * 1000,
                        "complete",
                        worker_pid=process.pid,
                        worker_id=worker_id,
                        fish_model_bits=self.model_bits,
                    )
                deadline = monotonic() + self._startup_timeout
                pause = Event()
                while monotonic() < deadline:
                    if cancelled():
                        raise InterruptedError("Fish GGUF startup cancelled")
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"Fish GGUF CUDA server exited at startup ({process.returncode})"
                        )
                    try:
                        with closing(
                            http.client.HTTPConnection(_HOST, self._port, timeout=1)
                        ) as conn:
                            conn.request("GET", "/v1/models")
                            with conn.getresponse() as response:
                                models = json.loads(response.read(65536))
                                if {model["id"] for model in models["data"]} != set(
                                    self._ids.values()
                                ):
                                    raise RuntimeError("Unexpected Fish GGUF server")
                                return
                    except OSError:
                        pause.wait(0.1)
                raise TimeoutError("Fish GGUF CUDA server startup timed out")
        except BaseException as error:
            attempt_cleanup(
                self.stop, description="Fish GGUF startup rollback", primary_error=error
            )
            raise

    @contextmanager
    def _active_request(self, cancelled: Callable[[], bool]) -> Iterator[None]:
        # Offline inference sends nothing until it finishes. Closing the HTTP
        # socket alone would leave the CUDA job running after explicit cancel.
        done = Event()
        deadline = monotonic() + self._request_timeout

        def watch() -> None:
            while not done.wait(0.05):
                if cancelled() or monotonic() >= deadline:
                    self.stop()
                    return

        watcher = Thread(target=watch, name="fish-gguf-cancel", daemon=True)
        watcher.start()
        try:
            yield
            # A response can arrive between two watcher polls.
            if cancelled():
                raise InterruptedError("Fish GGUF request cancelled")
            if monotonic() >= deadline:
                raise TimeoutError("Fish GGUF generation timed out")
        except BaseException:
            self.stop()
            if monotonic() >= deadline and not cancelled():
                raise TimeoutError("Fish GGUF generation timed out") from None
            raise
        finally:
            done.set()
            watcher.join()

    def render(
        self,
        body: dict[str, object],
        *,
        streaming: bool,
        cancelled: Callable[[], bool],
        queue_id_sha256: str | None = None,
    ) -> Generator[bytes]:
        mode = "streaming" if streaming else "offline"
        with self._lock:
            process = self.process
            worker_id = self._worker_id
        if process is None or cancelled():
            raise InterruptedError("Fish GGUF request cancelled")
        body = {**body, "model": self._ids[mode]}
        if streaming:
            body.update(response_format="pcm", stream_format="sse")
        requests = body.get("requests")
        batch_size = len(requests) if isinstance(requests, list) else 0
        started = monotonic()
        first_ms = None
        outcome = "failed"
        http_status = None
        failure_reason = None
        previous = self._mode
        samples = 0
        sampler = None
        # The sampler calls nvidia-smi. Only sample cold loads and the first
        # pair, never start a new monitor for every short warm line.
        if previous != mode or (batch_size and not self._sampled_batch):
            with suppress(Exception):
                sampler = NativeResourceSampler(process.pid).start()
        try:
            with (
                self._active_request(cancelled),
                closing(
                    http.client.HTTPConnection(
                        _HOST, self._port, timeout=self._request_timeout
                    )
                ) as conn,
            ):
                conn.request(
                    "POST",
                    "/v1/tasks/batch" if batch_size else "/v1/audio/speech",
                    json.dumps(body).encode(),
                    {"Content-Type": "application/json"},
                )
                with conn.getresponse() as response:
                    http_status = response.status
                    if 400 <= http_status < 600:
                        failure_reason = _rejection_reason(response)
                        if failure_reason == "fatal_cuda":
                            raise RuntimeError(
                                f"Fish GGUF {mode} fatal CUDA error (HTTP {http_status})"
                            )
                    elif http_status != 200:
                        raise RuntimeError(
                            f"Unexpected Fish GGUF response (HTTP {http_status})"
                        )
                    elif streaming:
                        for chunk in _stream_pcm(response):
                            if first_ms is None:
                                first_ms = (monotonic() - started) * 1000
                            samples += len(chunk) // 2
                            yield chunk
                    else:
                        clips = (
                            _batch_pcm(response, batch_size)
                            if batch_size
                            else [_wav_pcm(response.read(_MAX_AUDIO_BYTES + 4096))]
                        )
                        samples = sum(len(clip) // 2 for clip in clips)
                        first_ms = (monotonic() - started) * 1000
            # A complete rejection ends the request cleanly. Raise only after
            # leaving the guard so the next line can reuse the loaded model.
            if failure_reason:
                message = f"Fish GGUF {mode} generation failed (HTTP {http_status})"
                if failure_reason == "missing_reference_text":
                    raise TTSInputError(f"{message}: voice requires reference_text")
                if failure_reason == "invalid_request":
                    raise TTSInputError(f"{message}: invalid request")
                raise RuntimeError(message)
            self._mode = mode
            if batch_size:
                self._sampled_batch = True
            outcome = "complete"
            if not streaming:
                yield from clips
        except TimeoutError:
            failure_reason = "timeout"
            raise
        except OSError, http.client.HTTPException:
            failure_reason = "transport_error"
            raise
        finally:
            elapsed_ms = (monotonic() - started) * 1000
            audio_ms = samples * 1000 / RATE
            memory: dict[str, int] = {}
            if sampler is not None:
                with suppress(Exception):
                    boards = sampler.finish()["gpu"]["boards"]
                    if len(boards) == 1:
                        total = boards[0]["vram_total_bytes"]
                        used = boards[0]["vram_used_bytes_peak"]
                        if total is not None and used is not None:
                            memory.update(
                                device_total_bytes=total, device_free_bytes=total - used
                            )
            details: dict[str, object] = {}
            if not batch_size:
                transcript = body.get("reference_text")
                details["reference_transcript_present"] = bool(
                    isinstance(transcript, str)
                    and transcript.strip().removeprefix(SPEAKER_TAG).strip()
                )
            if cancelled():
                outcome = failure_reason = "cancelled"
            if outcome != "complete":
                details["failure_reason"] = failure_reason or "protocol_error"
                if http_status is not None:
                    details["http_status"] = http_status
            record_background_operation(
                "fish-gguf-batch" if batch_size else "fish-gguf-" + mode,
                elapsed_ms,
                outcome,
                operation_id=performance_operation_id.get() or secrets.token_hex(16),
                queue_id_sha256=queue_id_sha256,
                **details,
                worker_pid=process.pid,
                worker_id=worker_id,
                batch_size=batch_size or 1,
                audio_ms=round(audio_ms),
                real_time_factor=round(elapsed_ms / audio_ms, 5) if audio_ms else None,
                **memory,
                first_audio_ms=first_ms,
                fish_model_bits=self.model_bits,
                cache_state="hit" if previous == mode else "miss",
            )
