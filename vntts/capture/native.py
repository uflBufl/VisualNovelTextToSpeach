"""Bounded, killable transport for one native capture target.

The native monotonic clock is deliberately kept separate from Python's clock.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from subprocess import Popen
from threading import Event, Lock, RLock, Thread, current_thread
from time import monotonic
from typing import Any, TypeGuard
from uuid import uuid4

from PIL import Image

from vntts.cleanup import cleanup_on_exit
from vntts.subprocess_utils import terminate_process

MAX_HEADER_BYTES = 64 * 1024
MAX_PIXELS = 32 * 1024 * 1024
MAX_PAYLOAD_BYTES = MAX_PIXELS * 4
PROTOCOL_VERSION = 2
BACKENDS = {"macos_screencapturekit", "windows_graphics_capture", "linux_x11_composite"}
SOURCE_BUILD_COMMAND = "uv run --no-project python scripts/build.py"


class CaptureError(RuntimeError):
    """Capture failed without substituting another target or backend."""

    def __init__(self, message: str, *, code: str = "transport_error") -> None:
        super().__init__(message)
        self.code = code


def worker_executable() -> Path:
    """Resolve an installed worker; never compile or silently fall back."""
    explicit = os.environ.get("VNTTS_CAPTURE_WORKER")
    name = "vntts-capture-worker" + (".exe" if sys.platform == "win32" else "")
    root = Path(__file__).resolve().parents[2]
    if explicit:
        path = Path(explicit).expanduser()
    elif getattr(sys, "frozen", False):
        path = (
            Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
            / "native-capture"
            / name
        )
    elif sys.platform == "darwin":
        path = root / "native/capture-worker/macos/build" / name
    elif sys.platform == "win32":
        path = root / "native/capture-worker/windows/target/release" / name
    else:
        raise CaptureError(
            "Native capture requires macOS or Windows.", code="unsupported_platform"
        )
    if not path.is_file() or (sys.platform != "win32" and not os.access(path, os.X_OK)):
        raise CaptureError(
            "Native capture worker is missing or not executable. "
            + (
                "Check VNTTS_CAPTURE_WORKER."
                if explicit
                else f"Build it from the project directory: {SOURCE_BUILD_COMMAND}"
            ),
            code="worker_unavailable",
        )
    return path


def worker_command(*, require_capture: bool = True) -> list[str]:
    if sys.platform.startswith("linux") and not os.environ.get("VNTTS_CAPTURE_WORKER"):
        if require_capture:
            from vntts.capture.backends.linux import ensure_screen_capture_supported

            ensure_screen_capture_supported()
        return (
            [sys.executable, "--x11-capture-worker"]
            if getattr(sys, "frozen", False)
            else [sys.executable, "-m", "vntts.capture.x11_worker"]
        )
    return [str(worker_executable())]


def probe_capture_worker(
    *, check_cancelled: Callable[[], None] = lambda: None, timeout: float = 15
) -> str:
    """Check launch and protocol without opening a capture source or shared memory."""
    check_cancelled()
    if not _time(timeout) or timeout == 0:
        raise ValueError("timeout must be positive")
    command = worker_command(require_capture=False)
    # An incompatible version is rejected before capture APIs or permissions are used.
    request = (
        json.dumps(
            {
                "version": 0,
                "id": 1,
                "op": "close",
                "session_id": "00000000-0000-0000-0000-000000000001",
            }
        ).encode()
        + b"\n"
    )
    input_bytes: bytes | None = request
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
        process = Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=output,
            stderr=errors,
            creationflags=(
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if sys.platform == "win32"
                else 0
            ),
        )
        assert process.stdin is not None
        with (
            process.stdin,
            cleanup_on_exit(
                lambda: (
                    terminate_process(process, timeout=1)
                    if process.poll() is None
                    else None
                ),
                description="Capture component probe cleanup",
            ),
        ):
            deadline = monotonic() + timeout
            while True:
                check_cancelled()
                if any(
                    os.fstat(stream.fileno()).st_size > MAX_HEADER_BYTES
                    for stream in (output, errors)
                ):
                    raise CaptureError(
                        "Capture component exceeded the protocol output limit",
                        code="protocol_error",
                    )
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise CaptureError(
                        "Capture component startup/protocol check timed out",
                        code="worker_timeout",
                    )
                try:
                    process.communicate(input_bytes, timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    input_bytes = None
            check_cancelled()
            if os.fstat(errors.fileno()).st_size > MAX_HEADER_BYTES:
                raise CaptureError(
                    "Capture component exceeded the protocol output limit",
                    code="protocol_error",
                )
            if process.returncode:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 4000))
                details = errors.read().decode("utf-8", errors="replace").strip()
                raise CaptureError(
                    f"Capture component exited with code {process.returncode}: {details}",
                    code="worker_unavailable",
                )
            output.seek(0)
            response_bytes = output.read(MAX_HEADER_BYTES + 1)
    _validate_probe_response(response_bytes)
    return " ".join(command)


def _validate_probe_response(response_bytes: bytes) -> None:
    try:
        if len(response_bytes) > MAX_HEADER_BYTES:
            raise ValueError("Capture response exceeds limit")
        response = json.loads(response_bytes)
        if not isinstance(response, dict):
            raise ValueError("Expected a capture response object")
        error = response.get("error")
        if (
            type(response.get("version")) is not int
            or response["version"] != PROTOCOL_VERSION
            or type(response.get("id")) is not int
            or response["id"] not in {0, 1}
            or response.get("ok") is not False
            or type(response.get("frame_bytes")) is not int
            or response["frame_bytes"] != 0
            or not isinstance(error, dict)
            or error.get("code") not in ("protocol_version", "unsupported_version")
        ):
            raise ValueError("Worker did not reject the incompatible protocol")
    except (ValueError, UnicodeDecodeError) as error:
        raise CaptureError(
            "Capture component returned an incompatible protocol response",
            code="protocol_error",
        ) from error


def capture_cancelled(cancel: Event | Callable[[], bool] | None) -> bool:
    return cancel.is_set() if isinstance(cancel, Event) else bool(cancel and cancel())


def _integer(value: Any, minimum: int = 0) -> TypeGuard[int]:
    return type(value) is int and value >= minimum


def _time(value: Any) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _rect(value: Any) -> TypeGuard[list[int]]:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(type(item) is int for item in value)
        and value[2] > 0
        and value[3] > 0
    )


@dataclass(frozen=True)
class NativeFrame:
    backend: str
    scope: str
    session_id: str
    window_id: int | None
    pid: int | None
    width: int
    height: int
    row_stride: int
    pixel_format: str
    content_rect: tuple[int, int, int, int]
    desktop_bounds: tuple[int, int, int, int]
    frame_sequence: int
    source_time: float | None
    acquired_at: float
    layout_epoch: int
    pixels: bytes

    def to_image(self, *, rect: tuple[int, int, int, int] | None = None) -> Image.Image:
        """Decode an owned RGB image, optionally from (x, y, width, height)."""
        size = (self.width, self.height)
        pixels: bytes | memoryview = self.pixels
        if rect is not None:
            x, y, width, height = rect
            if not (
                0 <= x < x + width <= self.width and 0 <= y < y + height <= self.height
            ):
                raise ValueError("Native capture image rectangle is outside the frame")
            size = (width, height)
            # Skip to the crop without copying rows or changing their source stride.
            pixels = memoryview(self.pixels)[y * self.row_stride + x * 4 :]
        return Image.frombytes("RGB", size, pixels, "raw", "BGRX", self.row_stride)


class NativeCaptureSession:
    """One worker and target. Cancellation discards the process, never a response."""

    def __init__(
        self,
        target: dict[str, Any],
        *,
        command: list[str] | None = None,
        max_fps: int = 10,
        startup_timeout: float = 10,
        cancel: Event | Callable[[], bool] | None = None,
    ) -> None:
        target = dict(target)
        if target.get("kind") == "window":
            valid = set(target) == {"kind", "window_id", "pid"} and all(
                _integer(target.get(key), 1) for key in ("window_id", "pid")
            )
        else:
            valid = (
                target.get("kind") == "display"
                and set(target) == {"kind", "display_id"}
                and _integer(target.get("display_id"))
            )
        if not valid or not _integer(max_fps, 1) or max_fps > 60:
            raise ValueError("Invalid capture target or max_fps (expected 1..60)")
        if not _time(startup_timeout) or startup_timeout == 0:
            raise ValueError("startup_timeout must be positive")
        self._target = target
        self.session_id = str(uuid4())
        self._lock = RLock()
        self._close_lock = Lock()
        self._closed = Event()
        self._responses: queue.Queue[tuple[dict[str, Any], bytes] | BaseException] = (
            queue.Queue(1)
        )
        self._next_id = 0
        self._previous_sequence = 0
        self._previous_epoch = 0
        self._previous_layout: tuple[int, int, tuple[int, int, int, int]] | None = None
        with ExitStack() as resources:
            self._frame_buffer: SharedMemory | None = SharedMemory(
                create=True, size=MAX_PAYLOAD_BYTES
            )
            resources.callback(self._frame_buffer.unlink)
            resources.callback(self._frame_buffer.close)
            self._stderr = resources.enter_context(tempfile.TemporaryFile())
            self.process = Popen(
                command or worker_command(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                bufsize=-1,
            )
            resources.pop_all()
        self.reader = Thread(
            target=self._read, name="vntts-capture-reader", daemon=True
        )
        try:
            self.reader.start()
            opened_at = monotonic()
            result, payload = self._request(
                "open",
                startup_timeout,
                cancel,
                target=target,
                max_fps=max_fps,
                frame_buffer={
                    "name": self._frame_buffer.name,
                    "capacity": MAX_PAYLOAD_BYTES,
                },
            )
            if (
                payload
                or result.get("backend") not in BACKENDS
                or result.get("session_id") != self.session_id
                or not _time(result.get("clock_now"))
            ):
                raise CaptureError("Invalid native capture open response")
            received_at = monotonic()
            self.backend = result["backend"]
            self.worker_clock_at_open = float(result["clock_now"])
            self.clock_offset = (
                opened_at + received_at
            ) / 2 - self.worker_clock_at_open
            self.clock_uncertainty = (received_at - opened_at) / 2
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while not self._closed.is_set():
                self._responses.put_nowait(self._read_response())
        except Exception as error:
            if not self._closed.is_set():
                try:
                    self._responses.put_nowait(error)
                except queue.Full:
                    pass
                if self.process.poll() is None:
                    self.process.kill()

    def _read_response(self) -> tuple[dict[str, Any], bytes]:
        assert self.process.stdout is not None
        frame_buffer = self._frame_buffer
        assert frame_buffer is not None
        buffer = frame_buffer.buf
        assert buffer is not None
        line = self.process.stdout.readline(MAX_HEADER_BYTES + 1)
        if not line:
            raise CaptureError("Native capture worker exited before responding")
        if len(line) > MAX_HEADER_BYTES or not line.endswith(b"\n"):
            raise CaptureError("Native capture response header exceeds limit")
        header = json.loads(line)
        if isinstance(header, dict) and header.get("version") != PROTOCOL_VERSION:
            raise CaptureError(
                "Incompatible native capture protocol; rebuild the capture worker",
                code="protocol_version",
            )
        if (
            not isinstance(header, dict)
            or header.get("version") != PROTOCOL_VERSION
            or type(header.get("version")) is not int
            or not _integer(header.get("id"), 1)
            or type(header.get("ok")) is not bool
            or not _integer(header.get("frame_bytes"))
            or header["frame_bytes"] > MAX_PAYLOAD_BYTES
        ):
            raise CaptureError("Invalid native capture response envelope")
        size = header["frame_bytes"]
        if not header["ok"] and size:
            raise CaptureError("Native capture error included pixel payload")
        # The worker acknowledges a complete buffer; the next request waits for this copy.
        pixels = bytes(buffer[:size])
        return header, pixels

    def _request(
        self,
        op: str,
        timeout: float,
        cancel: Event | Callable[[], bool] | None = None,
        **fields: Any,
    ) -> tuple[dict[str, Any], bytes]:
        with self._lock:
            if self._closed.is_set():
                raise CaptureError("Native capture session is closed", code="closed")
            if capture_cancelled(cancel):
                raise CaptureError("Native capture cancelled", code="cancelled")
            self._next_id += 1
            request = {
                "version": PROTOCOL_VERSION,
                "id": self._next_id,
                "op": op,
                "session_id": self.session_id,
                **fields,
            }
            encoded = json.dumps(request, allow_nan=False).encode() + b"\n"
            if len(encoded) > MAX_HEADER_BYTES:
                raise ValueError("Native capture request exceeds header limit")
            deadline = monotonic() + timeout
            try:
                assert self.process.stdin is not None
                self.process.stdin.write(encoded)
                self.process.stdin.flush()
                response = self._wait_response(deadline, cancel)
                if self._closed.is_set():
                    raise CaptureError(
                        "Native capture session is closed", code="closed"
                    )
                if capture_cancelled(cancel):
                    raise CaptureError("Native capture cancelled", code="cancelled")
                return self._response_result(response)
            except (OSError, ValueError) as error:
                self.close()
                raise CaptureError(f"Native capture pipe failed: {error}") from error
            except BaseException:
                self.close()
                raise

    def _response_result(
        self, response: tuple[dict[str, Any], bytes] | BaseException
    ) -> tuple[dict[str, Any], bytes]:
        if isinstance(response, BaseException):
            if isinstance(response, CaptureError):
                raise response
            raise CaptureError(str(response)) from response
        header, payload = response
        if header["id"] != self._next_id:
            raise CaptureError("Native capture response request identity mismatch")
        if not header["ok"]:
            error = header.get("error")
            if (
                not isinstance(error, dict)
                or not isinstance(error.get("code"), str)
                or not error["code"]
                or not isinstance(error.get("message"), str)
            ):
                raise CaptureError("Invalid native capture error response")
            raise CaptureError(error["message"], code=error["code"])
        result = header.get("result")
        if not isinstance(result, dict):
            raise CaptureError("Invalid native capture result")
        return result, payload

    def _wait_response(
        self, deadline: float, cancel: Event | Callable[[], bool] | None
    ) -> tuple[dict[str, Any], bytes] | BaseException:
        while True:
            if self._closed.is_set():
                raise CaptureError("Native capture session is closed", code="closed")
            if capture_cancelled(cancel):
                raise CaptureError("Native capture cancelled", code="cancelled")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise CaptureError("Native capture response timed out", code="timeout")
            try:
                response = self._responses.get(timeout=min(remaining, 0.025))
                return response
            except queue.Empty:
                continue

    def capture(
        self,
        *,
        timeout_ms: int = 2000,
        cancel: Event | Callable[[], bool] | None = None,
    ) -> NativeFrame:
        with self._lock:
            return self._capture(timeout_ms=timeout_ms, cancel=cancel)

    def _capture(
        self, *, timeout_ms: int, cancel: Event | Callable[[], bool] | None
    ) -> NativeFrame:
        if not _integer(timeout_ms, 1) or timeout_ms > 10000:
            raise ValueError("timeout_ms must be 1..10000")
        result, payload = self._request(
            "capture", timeout_ms / 1000 + 0.5, cancel, timeout_ms=timeout_ms
        )
        try:
            rect = self._validate_frame_metadata(result, payload)
            frame = NativeFrame(
                **{
                    key: result[key]
                    for key in NativeFrame.__dataclass_fields__
                    if key not in {"pixels", "content_rect", "desktop_bounds"}
                },
                content_rect=(rect[0], rect[1], rect[2], rect[3]),
                desktop_bounds=tuple(result["desktop_bounds"]),
                pixels=payload,
            )
            layout = (frame.width, frame.height, frame.content_rect)
            if (
                frame.frame_sequence < self._previous_sequence
                or frame.layout_epoch < self._previous_epoch
                or (
                    layout != self._previous_layout
                    and frame.layout_epoch == self._previous_epoch
                )
            ):
                raise CaptureError("Native capture frame sequence or layout regressed")
            if self._closed.is_set():
                raise CaptureError("Native capture session is closed", code="closed")
            self._previous_sequence = frame.frame_sequence
            self._previous_epoch = frame.layout_epoch
            self._previous_layout = layout
            return frame
        except BaseException:
            self.close()
            raise

    def _validate_frame_metadata(
        self, result: dict[str, Any], payload: bytes
    ) -> list[int]:
        required = set(NativeFrame.__dataclass_fields__) - {"pixels"}
        if not required.issubset(result):
            raise CaptureError("Native capture frame metadata is incomplete")
        width, height = result.get("width"), result.get("height")
        if (
            not _integer(width, 1)
            or not _integer(height, 1)
            or width * height > MAX_PIXELS
            or result.get("row_stride") != width * 4
            or type(result.get("row_stride")) is not int
            or result.get("pixel_format") != "BGRA8"
            or len(payload) != width * height * 4
        ):
            raise CaptureError("Invalid native capture frame dimensions or payload")
        rect = result.get("content_rect")
        if (
            not _rect(rect)
            or rect[0] < 0
            or rect[1] < 0
            or rect[0] + rect[2] > width
            or rect[1] + rect[3] > height
            or not _rect(result.get("desktop_bounds"))
        ):
            raise CaptureError("Invalid native capture frame rectangles")
        self._validate_frame_identity(result)
        source = result.get("source_time")
        if (
            not _integer(result.get("frame_sequence"), 1)
            or not _integer(result.get("layout_epoch"), 1)
            or not _time(result.get("acquired_at"))
            or (source is not None and not _time(source))
        ):
            raise CaptureError("Invalid native capture frame clock or sequence")
        return rect

    def _validate_frame_identity(self, result: dict[str, Any]) -> None:
        window = self._target["kind"] == "window"
        if window and (
            not _integer(result.get("window_id"), 1)
            or not _integer(result.get("pid"), 1)
        ):
            raise CaptureError("Invalid native capture window identity")
        if (
            result.get("backend") != self.backend
            or result.get("session_id") != self.session_id
            or result.get("scope") != ("selected_window" if window else "display")
            or result.get("window_id") != self._target.get("window_id")
            or result.get("pid") != self._target.get("pid")
        ):
            raise CaptureError("Native capture frame target identity mismatch")

    def close(self) -> None:
        with self._close_lock:
            self._closed.set()
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=2)
            if self.reader is not current_thread() and self.reader.ident is not None:
                self.reader.join(timeout=2)
                if self.reader.is_alive():
                    raise CaptureError("Native capture reader did not stop")
            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None:
                    stream.close()
            self._stderr.close()
            frame_buffer, self._frame_buffer = self._frame_buffer, None
            if frame_buffer is not None:
                frame_buffer.close()
                frame_buffer.unlink()

    def __enter__(self) -> NativeCaptureSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
