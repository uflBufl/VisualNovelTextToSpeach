"""Exercise live Windows capture against an owned window and speech workers."""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from vntts.audio.lifecycle import audio_lifecycle_context, record_audio_lifecycle
from vntts.audio.output import match_output_sample_rate
from vntts.audio.rust.output import RustAudioModule
from vntts.capture.native import NativeCaptureSession
from vntts.diagnostic_recording import process_executable
from vntts.document_identity import sha256_file
from vntts.reading_diagnostics import ReadingDiagnosticSession, retain_diagnostic_source
from vntts.reading_diagnostics_analysis import _capture_clock
from vntts.support import GenerationTimelineLog

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "samples/speakers/01.wav"
TITLE = "VNTTS Windows check"
SIGNAL_HZ = 320


@contextmanager
def _fixture(
    output: Path, *, sound: bool
) -> Iterator[tuple[subprocess.Popen[bytes], int]]:
    ready, stop = output / "ready", output / "stop"
    command = [
        "powershell.exe",
        "-NoProfile",
        "-File",
        str(ROOT / "scripts/windows-capture-fixture.ps1"),
        "-WindowTitle",
        TITLE,
        "-ReadyFile",
        str(ready),
        "-StopFile",
        str(stop),
    ]
    if sound:
        wave = output / "signal.wav"
        sf.write(
            wave,
            0.008 * np.sin(2 * np.pi * SIGNAL_HZ * np.arange(48000) / 48000),
            48000,
        )
        command.extend(["-RecoveryWave", str(wave)])
    with subprocess.Popen(command) as process:
        try:
            deadline = time.monotonic() + 30
            while not ready.exists():
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("The test window did not start")
                time.sleep(0.1)
            yield process, int(ready.read_text(encoding="ascii"))
        finally:
            stop.touch()
            try:
                process.wait(timeout=4)
            except subprocess.TimeoutExpired:
                process.kill()


def _ocr(pid: int, hwnd: int, report: dict[str, Any]) -> None:
    from vntts.ocr.regions import DialogRegion, OCRRegions, default_dialog_region
    from vntts.ocr.worker import PersistentOCR

    with NativeCaptureSession(
        {"kind": "window", "pid": pid, "window_id": hwnd}
    ) as capture:
        frame = capture.capture()
        left, top, width, height = frame.content_rect
        image = frame.to_image().crop((left, top, left + width, top + height))
    worker = PersistentOCR()
    try:
        result = worker.recognize(
            default_dialog_region.crop(image),
            ocr_regions=OCRRegions(
                DialogRegion(0, 0, 1, 0.4), DialogRegion(0, 0.4, 1, 0.6)
            ),
            timeout=30,
        )
    finally:
        worker.close()
    report.update(speaker=result.character, text=result.text)
    if (
        result.character != "Marcus"
        or "compatibility capture" not in result.text.lower()
    ):
        raise RuntimeError("OCR did not recognize the live fixture dialogue")


def _play(
    log: GenerationTimelineLog,
    pool: RustAudioModule,
    output: Path,
    report: dict[str, Any],
) -> None:
    source, rate = sf.read(REFERENCE, dtype="float32", always_2d=True)
    samples, target_rate = match_output_sample_rate(pool, source, rate)
    pcm = np.asarray(samples) * 0.4
    options = dict(samplerate=target_rate, channels=1, dtype="float32", latency="low")
    with pool.OutputStream(**options) as original:

        def interrupt() -> None:
            # PortAudio is already playing the preloaded clip in another process.
            # Only terminate this stream's own Popen handle, never look up a PID.
            time.sleep(1.5)
            worker = original.worker
            if worker is None or worker.process.poll() is not None:
                raise RuntimeError("Speech worker ended before the interruption")
            worker.process.kill()
            report["interrupted_pid"] = worker.process.pid

        try:
            original.play_buffer(pcm, lambda: False, interrupt, None)
        except RuntimeError:
            if "interrupted_pid" not in report:
                raise
        else:
            raise RuntimeError("Expected the first clip to be interrupted")

    digest = sha256_file(REFERENCE)
    key = "replacement"
    log.record(
        "route-decision",
        1,
        time.monotonic(),
        playback_id=key,
        line_id=key,
        effective_source="generated",
    )
    retain_diagnostic_source(key, REFERENCE, digest)
    with (
        pool.OutputStream(**options) as replacement,
        audio_lifecycle_context.set({"playback_id": key}),
    ):

        def close_window() -> None:
            report["first_callback_monotonic"] = time.monotonic()
            time.sleep(1)
            (output / "ready.close").touch()

        report["dispatch_monotonic"] = time.monotonic()
        log.record("playback-start", 1, report["dispatch_monotonic"], playback_id=key)
        record_audio_lifecycle(
            "prepared-source",
            line_id=key,
            source_sha256=digest,
            source_sample_rate=rate,
        )
        complete, underflow = replacement.play_buffer(
            pcm, lambda: False, close_window, None
        )
        if not complete or underflow or replacement.worker is None:
            raise RuntimeError("Replacement playback interrupted or starved")
        report["replacement_pid"] = replacement.worker.process.pid
        log.record("playback-completion", 1, time.monotonic(), playback_id=key)


def _decode(path: Path) -> tuple[int, float]:
    import cv2

    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        expected = video.get(cv2.CAP_PROP_FRAME_COUNT)
        count = 0
        last_pts = 0.0
        while video.read()[0]:
            count += 1
            last_pts = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not count or count != expected:
            raise RuntimeError(f"MP4 decoded {count} of {expected:g} encoded frames")
        return count, last_pts
    finally:
        video.release()


def _verify_video(directory: Path, report: dict[str, Any]) -> None:
    # Media Foundation converts variable-rate WGC samples to 30 fps. Compare
    # the last decoded presentation time, not the two streams' frame counts.
    with (directory / "game.jsonl").open(encoding="utf-8") as journal:
        pts = [
            event["pts_s"] for event in map(json.loads, journal) if event.get("written")
        ]
    count, end = _decode(directory / "game.mp4")
    report.update(decoded_frames=count, last_video_pts_s=end, captured_frames=len(pts))
    if len(pts) < 2 or abs(pts[-1] - pts[0] - end) > 1 / 30:
        raise RuntimeError("The saved MP4 did not cover the recorded window timeline")


def _metadata(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _verify(directory: Path, report: dict[str, Any]) -> None:
    analysis = _metadata(directory / "analysis.json")
    window = _metadata(directory / "window/session.json")
    report["window_stop"] = window.get("stop_reason")
    old = directory / f"rust-{report['interrupted_pid']}"
    if not _metadata(old / "session.json").get("peak"):
        raise RuntimeError("The interrupted worker had no captured signal")
    clips = analysis["clips"]
    if len(clips) != 1 or clips[0]["status"] != "correlated":
        raise RuntimeError(
            "The first replacement phrase was not verified. See analysis.json"
        )
    clip = clips[0]
    report["onset_monotonic"] = clip["candidate_onset_monotonic"]
    report["dispatch_to_onset_ms"] = clip["candidate_dispatch_to_onset_ms"]
    report["correlation"] = clip["correlation"]
    report["reference_sha256"] = clip["source_sha256"]
    report["speech_recovery"] = "passed"
    if report["window_stop"] != "target_closed":
        raise RuntimeError("The recorder did not report target_closed")
    _verify_video(directory / "window", report)
    closed = window["capture_stopped_monotonic_s"]
    for name in ("game-audio", clip["capture"]):
        capture = directory / name
        metadata = _metadata(capture / "session.json")
        if metadata["status"] != "captured_unqualified" or metadata["errors"]:
            raise RuntimeError(f"Incomplete independent audio track: {name}")
        clock = _capture_clock(
            capture, capture_metadata=(metadata, metadata["sample_rate"])
        )
        pcm, rate = sf.read(capture / "process.caf", dtype="float32")
        # A silent tail or a packet clock gap is not proof of continued sound.
        if clock.gaps or not np.isfinite(pcm).all():
            raise RuntimeError(f"Discontinuous audio: {name}")
        start = int((closed - clock.spans[0].offset) * rate)
        if start <= 0 or not np.any(pcm[:start]):
            raise RuntimeError(f"No signal before the window closed: {name}")
        tail = pcm[start:]
        if not np.any(tail[rate // 2 :]):
            raise RuntimeError(f"No signal after the window closed: {name}")
        if name == "game-audio":
            # Check every full quarter-second across the closure. WASAPI can
            # deliver silent packets without a gap in its packet clock.
            size = rate // 4
            signal = pcm[max(0, start - size) :, 0]
            blocks = signal[: len(signal) // size * size].reshape(-1, size)
            strongest = np.argmax(np.abs(np.fft.rfft(blocks)), axis=1)
            if np.any(strongest != SIGNAL_HZ // 4):
                raise RuntimeError("Missing window process test signal around closure")
        report[name + "_tail_seconds"] = len(tail) / rate
    report["window_recovery"] = "passed"


def _record(
    output: Path, process: subprocess.Popen[bytes], hwnd: int, report: dict[str, Any]
) -> None:
    log = GenerationTimelineLog()
    pool = RustAudioModule()
    target = {
        "title": TITLE,
        "pid": process.pid,
        "window_id": hwnd,
        "executable": process_executable(process.pid),
    }
    session = ReadingDiagnosticSession(output, log, seconds=60, target=target)
    try:
        recorder = session.recording
        assert recorder is not None
        while recorder.ready_monotonic is None:
            if recorder.error_type or time.monotonic() >= session.deadline:
                raise RuntimeError(recorder.error_message or "Capture did not start")
            time.sleep(0.1)
        _play(log, pool, output, report)
        time.sleep(0.5)
    finally:
        session.stop()
        try:
            if not session.finished.wait(30):
                raise TimeoutError("Recording did not finalize")
        finally:
            pool._terminate()
    if process.poll() is not None:
        raise RuntimeError("The fixture process exited with the window")
    _verify(session.directory, report)


def _check(output: Path, *, ocr_only: bool, report: dict[str, Any]) -> None:
    if ocr_only:
        system = Path(os.environ["SystemRoot"]) / "System32"
        files = {
            dll: (system / dll).is_file() for dll in ("mfplat.dll", "mfreadwrite.dll")
        }
        report.update(
            media_foundation_files=files,
            without_media_foundation=not any(files.values()),
        )
        if any(files.values()):
            report.update(
                status="skipped", reason="Media Foundation components present"
            )
            return
    with _fixture(output, sound=not ocr_only) as (process, hwnd):
        if ocr_only:
            _ocr(process.pid, hwnd, report)
        else:
            _record(output, process, hwnd, report)
    report["status"] = "passed"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ocr-only",
        action="store_true",
        help="Test live window OCR on Windows without Media Foundation.",
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("Use an interactive Windows desktop")
    output = Path(tempfile.mkdtemp(prefix="vntts-live-"))
    print(f"Results folder: {output}", flush=True)
    report: dict[str, Any] = {
        "check": "ocr" if args.ocr_only else "recovery",
        "windows": platform.version(),
    }
    try:
        _check(output, ocr_only=args.ocr_only, report=report)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
    summary = json.dumps(report, indent=2, ensure_ascii=True)
    (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
