"""Exercise live Windows capture against an owned window and speech workers."""

import argparse
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from vntts.audio.lifecycle import audio_lifecycle_context, record_audio_lifecycle
from vntts.audio.output import match_output_sample_rate
from vntts.audio.rust.output import RustAudioModule
from vntts.diagnostic_recording import process_executable
from vntts.document_identity import sha256_file
from vntts.reading_diagnostics import ReadingDiagnosticSession, retain_diagnostic_source
from vntts.reading_diagnostics_analysis import _capture_clock
from vntts.support import GenerationTimelineLog, collect_build_identity

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "samples/speakers/01.wav"
TITLE = "VNTTS Windows check"
SIGNAL_HZ = 320


@contextmanager
def _fixture(output: Path) -> Iterator[tuple[subprocess.Popen[bytes], int]]:
    ready, stop = output / "ready", output / "stop"
    wave = output / "signal.wav"
    sf.write(
        wave,
        0.008 * np.sin(2 * np.pi * SIGNAL_HZ * np.arange(48000) / 48000),
        48000,
    )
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
        "-RecoveryWave",
        str(wave),
    ]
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


def _verify_tone(capture: Path, closed: float, speech_end: float) -> None:
    metadata = _metadata(capture / "session.json")
    if metadata["status"] != "captured_unqualified" or metadata["errors"]:
        raise RuntimeError("Incomplete window process audio")
    rate = metadata["sample_rate"]
    clock = _capture_clock(capture, capture_metadata=(metadata, rate))
    # The window process keeps playing a tone until the speech has finished.
    # Require one continuous interval from just before closure through the phrase.
    size = rate // 4
    for span in clock.spans:
        first = round((closed - span.offset) * rate) - size
        last = round((speech_end - span.offset) * rate)
        if span.first_frame <= first and last <= span.last_frame:
            break
    else:
        raise RuntimeError(
            "Window process audio did not cover the closing window and speech"
        )

    pcm, _ = sf.read(capture / "process.caf", start=first, stop=last, dtype="float32")
    # WASAPI can deliver silent packets without a gap in its packet clock.
    blocks = pcm[: len(pcm) // size * size, 0].reshape(-1, size)
    strongest = np.argmax(np.abs(np.fft.rfft(blocks)), axis=1)
    if not np.isfinite(pcm).all() or np.any(strongest != SIGNAL_HZ // 4):
        raise RuntimeError("Missing window process test signal around closure")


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
    onset = clip["candidate_onset_monotonic"]
    report["onset_monotonic"] = onset
    report["dispatch_to_onset_ms"] = clip["candidate_dispatch_to_onset_ms"]
    report["correlation"] = clip["correlation"]
    report["reference_sha256"] = clip["source_sha256"]
    report["speech_recovery"] = "passed"
    if report["window_stop"] != "target_closed":
        raise RuntimeError("The recorder did not report target_closed")
    _verify_video(directory / "window", report)
    closed = window["capture_stopped_monotonic_s"]
    # The analyzer correlates a complete phrase within one continuous span.
    # WASAPI clock steps in silence outside that span do not interrupt speech.
    matches = [
        onset + match["source_seconds"] + match["offset_ms"] / 1000
        for match in clip["energetic_windows"]
    ]
    if min(matches) >= closed or max(matches) <= closed + 0.5:
        raise RuntimeError("No matching speech signal across window closure")
    end = onset + clip["matched_source_seconds"]
    _verify_tone(directory / "game-audio", closed, end)
    report["speech_after_close_seconds"] = end - closed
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


def main() -> int:
    if sys.platform != "win32":
        raise SystemExit("Use an interactive Windows desktop")
    print(
        "Checking audio restart and window recording. The sound will restart once.",
        flush=True,
    )
    report: dict[str, Any] = {
        "check": "recovery",
        "windows": platform.version(),
        "git_commit": collect_build_identity()["git_commit"],
    }
    with tempfile.TemporaryDirectory(prefix="vntts-live-") as temp:
        output = Path(temp)
        try:
            with _fixture(output) as (process, hwnd):
                _record(output, process, hwnd, report)
            report["status"] = "passed"
        except Exception as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
        summary = json.dumps(report, indent=2)
        (output / "summary.json").write_text(summary + "\n", encoding="utf-8")
        base = ROOT / "logs" / f"{output.name}-{report['status']}"
        base.parent.mkdir(exist_ok=True)
        archive = shutil.make_archive(str(base), "zip", output)

    if report["status"] == "passed":
        print("PASS - Speech restarted and recording survived window closure.")
    else:
        print(f"FAIL - {report['error']}")
        with suppress(OSError):
            subprocess.Popen(["explorer.exe", "/select,", archive])
    print(f"Report: {archive}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(main())
