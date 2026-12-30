"""Persistent, killable screen-text inference with bounded file-based payloads."""

from __future__ import annotations

import json
import math
import multiprocessing
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from hashlib import sha256
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import monotonic
from typing import TYPE_CHECKING

from PIL import Image

from vntts.bounded_cache import BoundedCache
from vntts.ocr.regions import DialogRegion
from vntts.ocr.screen_text import ScreenTextDetection, TextLine
from vntts.ocr.timeout import CancellationSignal, OCRPreviewCancelled

if TYPE_CHECKING:
    from vntts.ocr.detection import ScreenTextDetector

type _DetectionKey = tuple[
    tuple[int, int],
    DialogRegion | None,
    DialogRegion | None,
    DialogRegion | None,
    bool,
    bool,
    bytes,
]

_MAX_PIXELS = 32 * 1024 * 1024
_MAX_RESULT_BYTES = 16 * 1024 * 1024
_RECENT_DETECTIONS = 8


def _validate_image_size(width: int, height: int) -> None:
    if (
        type(width) is not int
        or type(height) is not int
        or width <= 0
        or height <= 0
        or width * height > _MAX_PIXELS
    ):
        raise ValueError("Screen text image exceeds worker limit")


def _read_request_image(path: Path, width: int, height: int) -> Image.Image:
    _validate_image_size(width, height)
    with path.open("rb") as source:
        pixels = source.read(width * height * 3 + 1)
    if len(pixels) != width * height * 3:
        raise ValueError("Invalid screen text image payload")
    return Image.frombytes("RGB", (width, height), pixels)


def _process_request(root: Path, detector: ScreenTextDetector) -> None:
    try:
        request = json.loads((root / "request.json").read_text())
        region = request["allowed_region"]
        if region is not None:
            region = DialogRegion.from_mapping(region)
        covered_region = request.get("covered_region")
        if covered_region is not None:
            covered_region = DialogRegion.from_mapping(covered_region)
        dialogue_region = request.get("dialogue_region")
        if dialogue_region is not None:
            dialogue_region = DialogRegion.from_mapping(dialogue_region)
        detection = detector.detect(
            _read_request_image(root / "image.raw", *request["size"]),
            allowed_region=region,
            covered_region=covered_region,
            dialogue_region=dialogue_region,
            detect_anecdotes=request["detect_anecdotes"],
            detailed=request["detailed"],
        )
        result: dict[str, object] = {
            "ok": True,
            "dialogue_text_present": detection.dialogue_text_present,
            "anecdote": detection.anecdote,
            "anecdote_covered": detection.anecdote_covered,
            "lines": [
                {
                    "box": line.box.to_json(),
                    "text": line.text,
                    "confidence": line.confidence,
                }
                for line in detection.lines
            ],
        }
    except Exception as error:
        result = {"ok": False, "error": str(error)}
    payload = json.dumps(result, allow_nan=False).encode("utf-8")
    if len(payload) > _MAX_RESULT_BYTES:
        payload = b'{"ok":false,"error":"Screen text result exceeds worker limit"}'
    (root / "result.json").write_bytes(payload)


def _worker_main(
    connection: Connection, directory: str, detector_path: str, recognizer_path: str
) -> None:
    from vntts.ocr.detection import ScreenTextDetector

    root = Path(directory)
    try:
        detector = ScreenTextDetector(
            detector_path=detector_path, recognizer_path=recognizer_path
        )
        detector._load_models()
        connection.send_bytes(b"ready")
        while connection.recv_bytes(16) == b"run":
            _process_request(root, detector)
            connection.send_bytes(b"done")
    except EOFError, BrokenPipeError, OSError:
        pass
    finally:
        connection.close()


def _read_detection_result(
    path: Path, check: Callable[[], float]
) -> ScreenTextDetection:
    with path.open("rb") as source:
        payload = source.read(_MAX_RESULT_BYTES + 1)
    if len(payload) > _MAX_RESULT_BYTES:
        raise RuntimeError("Screen text worker result exceeds limit")
    result = json.loads(payload)
    check()
    if not isinstance(result, dict) or result.get("ok") is not True:
        detail = (
            result.get("error", "invalid response")
            if isinstance(result, dict)
            else "invalid response"
        )
        raise RuntimeError(f"Screen text detection failed: {detail}")
    if not isinstance(result.get("lines"), list):
        raise RuntimeError("Invalid screen text worker result")
    if type(result.get("dialogue_text_present")) is not bool:
        raise RuntimeError("Invalid dialogue text presence in worker result")
    lines = tuple(
        TextLine(
            DialogRegion.from_mapping(line["box"]),
            line["text"],
            line["confidence"],
        )
        for line in result["lines"]
    )
    return ScreenTextDetection(
        lines,
        result["dialogue_text_present"],
        result.get("anecdote"),
        result.get("anecdote_covered", False),
    )


class TextDetectionWorker:
    """One child owns the native models; cancellation interrupts queued requests too."""

    def __init__(
        self,
        detector_path: str | Path,
        recognizer_path: str | Path,
        *,
        cancel_event: Event | None = None,
        timeout_seconds: float = 5.0,
        startup_timeout_seconds: float = 30.0,
    ) -> None:
        for timeout in (timeout_seconds, startup_timeout_seconds):
            if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
                raise ValueError(
                    "Screen text worker timeouts must be finite and positive"
                )
        self.detector_path = str(detector_path)
        self.recognizer_path = str(recognizer_path)
        self.cancel_event = cancel_event
        self.timeout_seconds = timeout_seconds
        self.startup_timeout_seconds = startup_timeout_seconds
        self._lock = Lock()
        self._state_lock = Lock()
        self._startup_deadline = 0.0
        self._cancel = Event()
        self._closed = False
        self._process: BaseProcess | None = None
        self._connection: Connection | None = None
        self._directory: TemporaryDirectory[str] | None = None
        self._detections: BoundedCache[_DetectionKey, ScreenTextDetection] | None = None

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    def cancel_pending(self) -> None:
        with self._state_lock:
            self._cancel.set()
            self._cancel = Event()

    def _discard(self) -> None:
        self._detections = None
        process, connection, directory = (
            self._process,
            self._connection,
            self._directory,
        )
        # Detach before reaping so no late result can be reused after failure.
        self._process = self._connection = self._directory = None
        try:
            if process is not None:
                if process.pid is not None:
                    if process.is_alive():
                        process.terminate()
                    process.join(0.5)
                    if process.is_alive():
                        process.kill()
                        process.join(0.5)
                    if process.is_alive():
                        self._process = process
                        raise RuntimeError("Screen text worker could not be reaped")
                process.close()
        finally:
            if connection is not None:
                connection.close()
            if directory is not None:
                directory.cleanup()

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._cancel.set()
        if not self._lock.acquire(timeout=2):
            raise RuntimeError("Screen text worker shutdown did not drain")
        try:
            self._discard()
        finally:
            self._lock.release()

    def _require_running(self) -> None:
        assert self._process is not None
        if not self._process.is_alive():
            raise RuntimeError(f"Screen text worker exited ({self._process.exitcode})")

    def _wait(self, token: bytes, check: Callable[[], float]) -> None:
        assert self._connection is not None
        while True:
            remaining = check()
            if self._connection.poll(min(0.025, remaining)):
                response = self._connection.recv_bytes(16)
                check()
                if response != token:
                    raise RuntimeError("Invalid screen text worker response")
                return
            self._require_running()

    def _ensure_worker(self, cancelled: Callable[[], None]) -> None:
        if (
            self._process is not None
            and self._process.is_alive()
            and self._connection is not None
        ):
            return
        self._discard()
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        self._connection = parent
        self._directory = TemporaryDirectory(prefix="vntts-text-")
        self._process = context.Process(
            target=_worker_main,
            args=(
                child,
                self._directory.name,
                self.detector_path,
                self.recognizer_path,
            ),
            name="vntts-text-detection",
            daemon=True,
        )
        deadline = monotonic() + self.startup_timeout_seconds

        def check_startup() -> float:
            cancelled()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Screen text worker startup timed out")
            return remaining

        self._startup_deadline = deadline
        try:
            try:
                self._process.start()
            finally:
                child.close()
            self._wait(b"ready", check_startup)
            # A blinking cursor cycles through several window images. Retain
            # only digests and read-only results for this worker's lifetime.
            self._detections = BoundedCache(_RECENT_DETECTIONS)
        finally:
            self._startup_deadline = 0.0

    def prepare(self, *, cancel_event: Event | None = None) -> None:
        """Load the child models without capturing or sending a frame."""
        with self._ready_worker(cancel_event):
            pass

    def detect(
        self,
        image: Image.Image,
        *,
        cancel_event: CancellationSignal | None = None,
        allowed_region: DialogRegion | None = None,
        covered_region: DialogRegion | None = None,
        dialogue_region: DialogRegion | None = None,
        detect_anecdotes: bool = True,
        detailed: bool = False,
    ) -> ScreenTextDetection:
        _validate_image_size(*image.size)
        with self._ready_worker(cancel_event) as check:
            pixels = (image if image.mode == "RGB" else image.convert("RGB")).tobytes()
            key = (
                image.size,
                allowed_region,
                covered_region,
                dialogue_region,
                detect_anecdotes,
                detailed,
                sha256(pixels).digest(),
            )
            check()
            assert self._detections is not None
            detection = self._detections.get(key)
            if detection is None:
                result_path = self._send_request(pixels, key, check)
                del pixels
                self._wait(b"done", check)
                detection = _read_detection_result(result_path, check)
                self._detections.put(key, detection)
            else:
                # The child may have exited while we were packing the pixels.
                self._require_running()
            check()
            return detection

    @contextmanager
    def _ready_worker(
        self, cancel_event: CancellationSignal | None
    ) -> Iterator[Callable[[], float]]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Screen text worker is closed")
            cancellation = self._cancel

        def cancelled() -> None:
            if (
                cancellation.is_set()
                or (self.cancel_event is not None and self.cancel_event.is_set())
                or (cancel_event is not None and cancel_event.is_set())
            ):
                raise OCRPreviewCancelled("Screen text detection cancelled")

        deadline = monotonic() + self.timeout_seconds

        def check() -> float:
            cancelled()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("Screen text detection timed out")
            return remaining

        acquired = False
        try:
            check()
            while not self._lock.acquire(timeout=min(0.025, check())):
                # A concurrent warm-up owns the same lock. Wait for its
                # bounded model startup before charging inference time.
                deadline = max(deadline, self._startup_deadline)
            acquired = True
            check()
            self._ensure_worker(cancelled)
            deadline = monotonic() + self.timeout_seconds
            check()
            yield check
        except BaseException:
            if acquired:
                self._discard()
            raise
        finally:
            if acquired:
                self._lock.release()

    def _send_request(
        self, pixels: bytes, key: _DetectionKey, check: Callable[[], float]
    ) -> Path:
        (
            size,
            allowed_region,
            covered_region,
            dialogue_region,
            detect_anecdotes,
            detailed,
            _digest,
        ) = key
        assert self._directory is not None and self._connection is not None
        root = Path(self._directory.name)
        (root / "image.raw").write_bytes(pixels)
        (root / "request.json").write_text(
            json.dumps(
                {
                    "size": size,
                    "detect_anecdotes": detect_anecdotes,
                    "detailed": detailed,
                    "allowed_region": (
                        allowed_region.to_json() if allowed_region is not None else None
                    ),
                    "covered_region": (
                        covered_region.to_json() if covered_region is not None else None
                    ),
                    "dialogue_region": (
                        dialogue_region.to_json()
                        if dialogue_region is not None
                        else None
                    ),
                }
            )
        )
        check()
        self._connection.send_bytes(b"run")
        return root / "result.json"
