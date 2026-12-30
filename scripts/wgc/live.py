"""Own one non-activating fixture through capture, recording and finalization."""

import json
import os
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent, QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import QApplication, QWidget

from scripts.wgc.audio import PULSE_HZ, PULSE_SECONDS
from scripts.wgc.pattern import STAGES, Stage, paint
from scripts.wgc.probe import ShowStage, poll_window
from vntts.capture.native import NativeCaptureSession
from vntts.diagnostic_recording import NativeDiagnosticRecording, process_executable


class Fixture(QWidget):
    requested = Signal(object, object)

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("VNTTS window capture check")
        self.cancelled = Event()
        self.stage = STAGES[0]
        self.resize(*self.stage.size)
        self.pending: Future[tuple[int, int]] | None = None
        self.requested.connect(self._display)
        self.tick = 0
        self.motion = QTimer(self)
        self.motion.timeout.connect(self._advance)

    def _advance(self) -> None:
        self.tick = (self.tick + 1) % 16
        self.update()

    @Slot(object, object)
    def _display(self, stage: Stage, pending: Future[tuple[int, int]]) -> None:
        self.stage, self.pending = stage, pending
        self.resize(*stage.size)
        # WGC releases the first new-size buffer while rebuilding its pool.
        # Animate the lower strip throughout the changing phase, never on idle.
        if stage.number:
            if not self.motion.isActive():
                self.motion.start(100)
        else:
            self.motion.stop()
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        with QPainter(self) as painter:
            paint(painter, self.stage)
            if self.stage.number:
                painter.fillRect(
                    self.tick * self.width() // 16,
                    self.height() - 6,
                    self.width() // 16,
                    6,
                    QColor("#5ae6c5"),
                )
        if self.pending is not None:
            dpr = self.devicePixelRatioF()
            self.pending.set_result(
                (round(self.width() * dpr), round(self.height() * dpr))
            )
            self.pending = None

    def closeEvent(self, event: QCloseEvent) -> None:
        self.cancelled.set()
        super().closeEvent(event)

    def present(self, stage: Stage) -> tuple[int, int]:
        """Called only by the measuring thread. Qt paints on the GUI thread."""
        if self.cancelled.is_set():
            raise InterruptedError("The test window was closed")
        pending: Future[tuple[int, int]] = Future()
        self.requested.emit(stage, pending)
        return pending.result(timeout=3)


class _PulseOutput:
    """Keep the same output stream warm throughout the four flash cues."""

    def __init__(self, rate: int) -> None:
        elapsed = np.arange(round(rate * PULSE_SECONDS)) / rate
        ramp = np.minimum(1, np.minimum(elapsed, elapsed[::-1]) / 0.003)
        self.samples = (0.02 * ramp * np.sin(2 * np.pi * PULSE_HZ * elapsed)).astype(
            np.float32
        )
        self.position = len(self.samples)
        self.trigger = Event()
        # Keep process loopback producing packets before the first flash even
        # on endpoints which suppress digital silence. Well below cue detection.
        self.pilot = (0.0001 * np.sin(2 * np.pi * 240 * np.arange(rate) / rate)).astype(
            np.float32
        )
        self.phase = 0

    def fill(
        self, output: np.ndarray, frames: int, timing: object, status: object
    ) -> None:
        if self.trigger.is_set():
            self.trigger.clear()
            self.position = 0
        available = self.samples[self.position : self.position + frames]
        start = 0
        while start < frames:
            part = self.pilot[self.phase : self.phase + frames - start]
            output[start : start + len(part)] = part[:, None]
            self.phase = (self.phase + len(part)) % len(self.pilot)
            start += len(part)
        output[: len(available)] = available[:, None]
        self.position += len(available)


def _record(
    directory: Path, target: dict[str, Any], show: ShowStage, cancelled: Event
) -> list[float]:
    import sounddevice as sd

    device = sd.query_devices(kind="output")
    rate = int(device["default_samplerate"])
    pulse = _PulseOutput(rate)
    show(STAGES[0])
    recording = NativeDiagnosticRecording(
        directory,
        {**target, "executable": process_executable(target["pid"])},
        seconds=30,
        workers=lambda: (),
        tools_directory=directory,
    )
    painted: list[float] = []
    with (
        sd.OutputStream(
            samplerate=rate,
            channels=min(2, device["max_output_channels"]),
            dtype="float32",
            latency="low",
            callback=pulse.fill,
        ),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        task = pool.submit(recording.run)

        def wait(seconds: float) -> None:
            if cancelled.wait(seconds):
                raise InterruptedError("The test window was closed")
            if task.done() or recording.error_type:
                raise RuntimeError(
                    recording.error_message or "Recorder exited before the final cue"
                )

        try:
            deadline = monotonic() + 35
            while recording.ready_monotonic is None:
                if monotonic() >= deadline:
                    raise TimeoutError("No matching WGC and process audio samples")
                wait(0.05)
            for stage in STAGES:
                show(stage)
                painted.append(monotonic())
                if stage.flash:
                    pulse.trigger.set()
                # Leave extra time for the frame pool to be recreated before
                # each flash. Do not wait for capture to acknowledge the marker.
                wait(0.8 if stage.number % 3 == 0 else 0.4)
        finally:
            recording.cancelled.set()
            task.result(timeout=30)
    if recording.status != "stopped" or recording.stop_reason != "requested_stop":
        raise RuntimeError(recording.error_message or "Incomplete synthetic recording")
    return painted


def run_live(directory: Path) -> dict[str, Any]:
    app = QApplication(sys.argv[:1])
    if app.platformName() != "windows":
        raise RuntimeError("The WGC fixture requires an interactive Windows desktop")
    app.setQuitOnLastWindowClosed(False)
    window = Fixture()
    window.show()
    target = {"kind": "window", "pid": os.getpid(), "window_id": int(window.winId())}

    def measure() -> dict[str, Any]:
        with NativeCaptureSession(target, cancel=window.cancelled) as session:
            polling = poll_window(session, window.present)
        # Release the polling worker before the continuous recorder starts.
        painted = _record(directory, target, window.present, window.cancelled)
        return {**target, "painted_s": painted, "polling": polling}

    with ThreadPoolExecutor(max_workers=1) as pool:
        task = pool.submit(measure)
        timer = QTimer(window)
        timer.timeout.connect(lambda: app.quit() if task.done() else None)
        timer.start(50)
        try:
            app.exec()
        finally:
            window.close()
        return task.result()


if __name__ == "__main__":
    # The supervisor passes the output directory only after owning this process.
    if sys.platform != "win32":
        raise SystemExit("Windows required")
    root = Path(json.loads(sys.stdin.buffer.readline()))
    try:
        result = run_live(root)
    except Exception as error:
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}))
        raise SystemExit(1) from error
    print(json.dumps(result, allow_nan=False))
