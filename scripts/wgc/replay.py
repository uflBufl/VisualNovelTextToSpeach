"""Verify the synthetic stimulus against recorded pixels, PCM and native clocks."""

import math
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

from PIL import Image

from scripts.wgc.audio import PULSE_SECONDS, pulse_times
from scripts.wgc.pattern import NORMAL, STAGES, TALL, read_stage
from scripts.wgc.video import FRAME_SECONDS, decode_video, verify_coverage
from vntts.reading_diagnostics_analysis import _journal, _json


def _source_times(directory: Path, session: dict[str, Any]) -> list[float]:
    pts: list[float] = []
    sizes: list[tuple[int, int]] = []
    finished = None
    for event in _journal(directory / "game.jsonl", limit=4 * 1024**2):
        if finished is not None:
            raise ValueError("Unexpected data after the video journal ended")
        if event["kind"] == "finished":
            finished = event
            continue
        if event["kind"] != "video" or not event["written"]:
            raise ValueError("An acquired WGC frame was not written")
        # The recorder consumes the continuous stream. Unlike a polling reader,
        # it must account for every publication, including the first one.
        if event["frame_sequence"] != len(pts) + 1 or event["dropped_since_previous"]:
            raise ValueError(f"WGC frame loss at publication {len(pts) + 1}")
        stamp = event["pts_s"]
        if not math.isfinite(stamp) or (pts and stamp <= pts[-1]):
            raise ValueError("WGC presentation times did not advance")
        pts.append(stamp)
        if [event["width"], event["height"]] != session["video_size"]:
            raise ValueError("The encoder changed size during recording")
        size = event["source_width"], event["source_height"]
        if not sizes or size != sizes[-1]:
            sizes.append(size)
    if not finished or any(
        row["video_frames"] != len(pts) or row["video_drops"]
        for row in (finished, session)
    ):
        raise ValueError("Incomplete WGC journal or reported video drops")
    if (
        len(sizes) != 3
        or sizes[0] != sizes[-1]
        or [x & ~1 for x in sizes[0]] != session["video_size"]
    ):
        raise ValueError("WGC did not recover its initial window geometry")
    for (width, height), (w, h) in zip(sizes, (NORMAL, TALL, NORMAL), strict=True):
        if abs(height - width * h / w) > 2:
            raise ValueError("The recorded window did not follow the expected resize")
    return pts


def _markers(
    directory: Path, session: dict[str, Any], report: dict[str, Any]
) -> list[float]:
    source = _source_times(directory, session)
    visible: list[float] = []
    decoded: list[float] = []

    def observe(pts: float, gray: Image.Image) -> None:
        decoded.append(pts)
        if list(gray.size) != session["video_size"]:
            raise ValueError("MP4 size differs from the recording")
        stage = read_stage(gray)
        # A taller source must be fitted between black bars, then fill the
        # original surface again. Check both edges away from H.264 block seams.
        for x in (gray.width // 25, gray.width * 24 // 25):
            edge = cast(int, gray.getpixel((x, gray.height // 2)))
            if (edge < 16) != (stage.size == TALL):
                raise ValueError(f"Incorrect MP4 fit at marker {stage.number}")
        if stage.number == len(visible):
            visible.append(pts)
        elif stage.number != len(visible) - 1:
            raise ValueError(f"Out-of-order or missing MP4 marker at {pts:.3f}s")

    count, _ = decode_video(directory / "game.mp4", observe, max_frames=31 * 30)
    verify_coverage(source, decoded)
    report.update(
        decoded_frames=count,
        recorded_frames=len(source),
        max_source_interval_ms=round(
            max((b - a) for a, b in pairwise(source)) * 1000, 3
        ),
    )
    if len(visible) != len(STAGES):
        raise ValueError(f"Only {len(visible)} window markers reached the MP4")
    return [source[0] + pts for pts in visible]


def _verify_pacing(visible: list[float], painted: list[float]) -> list[float]:
    # Marker zero is already visible while the recorder starts. Align on the
    # first change. Python paint times and WGC timestamps have separate origins.
    if len(painted) != len(STAGES) or not all(
        math.isfinite(a) and math.isfinite(b) and a < b for a, b in pairwise(painted)
    ):
        raise ValueError("Invalid fixture paint timeline")
    errors = []
    for stage in STAGES[1:]:
        i = stage.number
        delta = (visible[i] - visible[1]) - (painted[i] - painted[1])
        errors.append(round(delta * 1000, 3))
        # A resize can rebuild the WGC pool. Still require the new layout to
        # arrive during its own hold, well before the next flash.
        allowance = 0.4 if STAGES[i - 1].size != stage.size else 0.15
        if abs(delta) > allowance:
            raise ValueError(f"Marker {i} timing error {delta * 1000:+.0f} ms")
    return errors


def verify_recording(root: Path) -> dict[str, Any]:
    """Recheck a saved run without Windows, a capture worker or a sound device."""
    window, audio = root / "window", root / "game-audio"
    video = _json(window / "session.json")
    sound = _json(audio / "session.json")
    for row in (video, sound):
        if (
            row.get("native_status") != "succeeded"
            or row.get("errors") != []
            or row.get("stop_reason") != "requested_stop"
            or row.get("microphone") is not False
            or row.get("global_fallback") is not False
        ):
            raise ValueError(
                f"Incomplete or unscoped recording ({row.get('stop_reason')})"
            )
    stimulus = _json(root / "stimulus.json")
    if (
        video["status"] != "succeeded"
        or video["mechanism"] != "Windows Graphics Capture selected HWND"
        or video["scope"] != "selected_window"
        or video["game_window_id"] != stimulus["window_id"]
        or any(
            row["target"]["pid"] != stimulus["pid"]
            or row["target"]["creation_time"] != video["target"]["creation_time"]
            for row in (video, sound)
        )
    ):
        raise ValueError("Video and audio must belong to the same test window process")
    report: dict[str, Any] = {}
    visible = _markers(window, video, report)
    report["pacing_error_ms"] = _verify_pacing(visible, stimulus["painted_s"])
    flashes = [visible[s.number] for s in STAGES if s.flash]
    pulses = pulse_times(audio)
    if len(pulses) != len(flashes):
        raise ValueError(f"Found {len(pulses)} audio pulses for {len(flashes)} flashes")
    # WASAPI and WGC both use QPC. Subtracting the first cue would hide a
    # constant A/V offset. Allow one pulse of latency and three frames of drift.
    offsets = [tone - flash for tone, flash in zip(pulses, flashes, strict=True)]
    drift = max(offsets) - min(offsets)
    if max(map(abs, offsets)) > PULSE_SECONDS or drift > 3 * FRAME_SECONDS:
        raise ValueError(
            f"Audio out of sync. Offsets in ms: {[round(x * 1000) for x in offsets]}"
        )
    report["audio_minus_video_ms"] = [round(x * 1000, 3) for x in offsets]
    report["audio_offset_range_ms"] = round(drift * 1000, 3)
    return report
