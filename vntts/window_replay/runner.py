"""Compare the live queue with a reviewed window timeline without device access."""

from __future__ import annotations

from dataclasses import replace
from math import ceil
from pathlib import Path
from time import perf_counter

from durable_file import atomic_write_json

from vntts.bounded_cache import BoundedCache
from vntts.directory_publication import rename_directory_no_replace, staged_directory
from vntts.path_safety import ensure_separate_output, no_replace_destination
from vntts.window_replay.queue import PlaybackTimes, ReplayQueue
from vntts.window_replay.recognition import (
    DialogueObservation,
    PageObservation,
    RecordedObservation,
    recognizer,
)
from vntts.window_replay.recording import (
    Utterance,
    WindowRecording,
    load_expectations,
    load_recording,
)
from vntts.window_replay.report import (
    FrameReport,
    OCRDuration,
    ReplayComparison,
    compare,
    simulated_playback,
)


def replay_samples(
    recording: WindowRecording,
    *,
    timeout_seconds: float,
    playback_ms: int = 0,
    ocr_ms: OCRDuration | None = None,
    observations: list[RecordedObservation] | None = None,
) -> tuple[list[FrameReport], list[Utterance], PlaybackTimes]:
    """Only captured pixels and calibration enter recognition. No reference text."""
    queue = ReplayQueue(recording, playback_ms)
    frames: list[FrameReport] = []
    # Repeated dialogue pixels can follow a layout change. Replay them in
    # order. Measured page runs also need the live worker's own cache costs.
    pages = BoundedCache[str, PageObservation](0 if ocr_ms == "measured" else 16)
    due_ms = 0
    samples = recording.samples
    with recognizer(
        recording, measured=ocr_ms == "measured", timeout_seconds=timeout_seconds
    ) as read:
        for number, sample in enumerate(samples, 1):
            if ocr_ms is not None and number > 1:
                lost_ms = samples[number - 2].focus_lost_ms
                if lost_ms is not None:
                    due_ms = queue.resume_poll(due_ms, lost_ms, sample.at_ms)
            captured_ms = max(sample.at_ms, due_ms)
            if ocr_ms is not None:
                # Use the newest sample available at the poll. If no new image
                # was recorded yet, wait for it. Never fabricate observations
                # across a gap in capture or beyond the last timestamp.
                next_ms = (
                    samples[number].at_ms if number < len(samples) else sample.at_ms + 1
                )
                if captured_ms >= next_ms or not sample.focused_at(captured_ms):
                    sample.verified_png()
                    continue
            started = perf_counter()
            delay = ocr_ms if isinstance(ocr_ms, int) else 0
            cached = pages.get(sample.sha256)
            if cached is None:
                image = sample.image()
                recognition_started = perf_counter()
                content = read(image)
                if ocr_ms == "measured":
                    elapsed = perf_counter() - recognition_started
                    delay = ceil(round(elapsed * 1000, 3))
                del image
                if isinstance(content, PageObservation):
                    pages.put(sample.sha256, content)
            else:
                # The timeline can point at a different or replaced file.
                sample.verified_png()
                content = cached
            if isinstance(content, PageObservation):
                # One PNG can belong to distinct buffers with different timing.
                content = replace(content, page_buffer_id=sample.buffer_id)
            if observations is not None:
                observations.append(content)
            ready_ms = captured_ms + delay
            queued = queue.observe(content, captured_ms, ready_ms)
            report: FrameReport = {
                "frame": number,
                "at_ms": sample.at_ms,
                "path": f"frames/{sample.path.name}",
                "processing_ms": round((perf_counter() - started) * 1000, 3),
                "ocr": [content.raw.text]
                if isinstance(content, DialogueObservation)
                else content.ocr,
                "queued": queued,
            }
            if isinstance(content, DialogueObservation):
                report["speaker"] = content.raw.character
                report["confidence"] = content.raw.confidence
                report["uncertain"] = content.uncertain
                report["visible"] = content.visible
            else:
                report["page"] = [line.text for line in content.page_lines]
                report["page_end"] = any(
                    line.page_turn_marker for line in content.page_lines
                )
            if ocr_ms is not None:
                report["captured_ms"] = captured_ms
                report["ready_ms"] = ready_ms
                if not queue.focused:
                    report["focus_lost"] = True
                interval = round(queue.reader.capture.next_interval * 1000)
                due_ms = max(ready_ms, captured_ms + interval)
            frames.append(report)
    return frames, queue.finish(), queue.times


def _render_speech(
    directory: Path,
    model: str,
    timeout_seconds: float,
    observations: list[RecordedObservation],
    frames: list[FrameReport],
    recording: WindowRecording,
) -> tuple[dict[str, object], PlaybackTimes]:
    from vntts.window_replay.speech import replay_speech

    with replay_speech(directory, model, timeout_seconds=timeout_seconds) as speech:
        queue = ReplayQueue(recording, 0, speech)
        for observation, frame in zip(observations, frames, strict=True):
            captured = frame.get("captured_ms", frame["at_ms"])
            ready = frame.get("ready_ms", frame["at_ms"])
            if queue.observe(observation, captured, ready) != frame["queued"]:
                raise RuntimeError(f"Audio queue changed at frame {frame['frame']}")
        queue.finish()
        return speech.report(), queue.times


def run_window_replay(
    path: Path,
    output: Path,
    *,
    timeout_seconds: float,
    playback_ms: int,
    dialogue: bool,
    ocr_ms: OCRDuration | None = None,
    pocket_model: str | None = None,
) -> ReplayComparison:
    if playback_ms < 0:
        raise ValueError("Simulated playback duration cannot be negative")
    if isinstance(ocr_ms, int) and ocr_ms < 0:
        raise ValueError("Simulated OCR duration cannot be negative")
    root = path if path.is_dir() else path.parent
    if path != root and path.name != "timeline.json":
        raise ValueError("Pass a recording directory or its timeline.json")
    if pocket_model is not None:
        destination = no_replace_destination(output.parent)
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"Audio output already exists: {destination}")
    recording = load_recording(root)
    if dialogue != (recording.dialogue is not None):
        mode = "--dialogue" if recording.dialogue else "--pages"
        raise ValueError(f"Use {mode} to replay this recording")
    expected = load_expectations(root, recording)
    ensure_separate_output(
        output,
        [
            root / "timeline.json",
            root / "settings.json",
            root / "expected.json",
            *(sample.path for sample in recording.samples),
        ],
    )
    observations: list[RecordedObservation] = []
    frames, played, times = replay_samples(
        recording,
        timeout_seconds=timeout_seconds,
        playback_ms=playback_ms,
        ocr_ms=ocr_ms,
        observations=observations if pocket_model is not None else None,
    )

    comparison, margins = compare(frames, expected, recording, ocr_ms)
    report: dict[str, object] = {
        "mode": "dialogue" if recording.dialogue else "pages",
        "timeline_sha256": recording.timeline_sha256,
        "capture_interrupted": recording.interrupted,
        "expected_sha256": expected.sha256,
        "playback_ms_per_utterance": playback_ms,
        "frames": frames,
        "played": played,
    }

    def save(path: Path, playback: PlaybackTimes) -> None:
        report["simulated_completion_ms"] = playback.ends
        if ocr_ms is not None or playback_ms or "speech" in report:
            report["simulated_start_ms"] = playback.starts
        if playback_ms or "speech" in report:
            comparison["simulated_playback"] = simulated_playback(
                frames, playback, margins
            )
        atomic_write_json(path, {**comparison, **report})

    if pocket_model is None:
        save(output, times)
        return comparison

    destination.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(destination.parent, prefix=".replay-audio-") as staging:
        if comparison["successful"]:
            if not played:
                raise ValueError("No utterances to render in this recording")
            speech, times = _render_speech(
                staging,
                pocket_model,
                timeout_seconds,
                observations,
                frames,
                recording,
            )
            report["speech"] = speech
            report["playback_ms_per_utterance"] = None
        save(staging / output.name, times)
        rename_directory_no_replace(staging, destination)
    return comparison
