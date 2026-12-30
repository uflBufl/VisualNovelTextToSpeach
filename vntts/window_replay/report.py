"""Compare speech when queued and show when it could actually start."""

from __future__ import annotations

import re
from bisect import bisect_right
from operator import itemgetter
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict
from unicodedata import normalize

from vntts.window_replay.recording import Utterance

if TYPE_CHECKING:
    from vntts.window_replay.queue import PlaybackTimes
    from vntts.window_replay.recording import Expectations, WindowRecording


type OCRDuration = int | Literal["measured"]


def _words(utterance: Utterance) -> tuple[str | None, list[str]]:
    # Punctuation tolerance never relaxes speaker identity.
    if isinstance(utterance, str):
        speaker, text = None, utterance
    else:
        speaker, text = utterance["speaker"], utterance["text"]
    normalized = normalize("NFKC", text).casefold()
    return speaker, re.findall(r"\w+", normalized) or [normalized.strip()]


class FrameReport(TypedDict):
    frame: int
    at_ms: int
    captured_ms: NotRequired[int]
    ready_ms: NotRequired[int]
    focus_lost: NotRequired[bool]
    path: str
    processing_ms: float
    ocr: list[str]
    page: NotRequired[list[str]]
    page_end: NotRequired[bool]
    speaker: NotRequired[str]
    confidence: NotRequired[float]
    uncertain: NotRequired[bool]
    visible: NotRequired[bool]
    queued: list[Utterance]


class _ReplayTiming(TypedDict):
    ocr_ms: OCRDuration
    live_interval_ms: int
    skipped_frames: int
    late_utterances: int
    queue_margins_ms: list[int]


class _LateFrame(TypedDict):
    frame: int
    late_ms: int


class _Difference(TypedDict):
    first_frame: int
    frame: int
    path: str
    at_ms: int
    expected: list[Utterance]
    queued: list[Utterance]
    expected_page_end: NotRequired[bool | None]
    page_end: NotRequired[bool | None]
    last_observed_frame: NotRequired[int | None]
    late: NotRequired[list[_LateFrame]]


class SimulatedPlayback(TypedDict):
    wait_ms: list[int]
    start_margins_ms: list[int]
    late_starts: int


class ReplayComparison(TypedDict):
    successful: bool
    comparison: str
    checkpoints: int
    matched_checkpoints: int
    expected_utterances: int
    utterances_in_matching_queues: int
    checked_page_markers: NotRequired[int]
    incorrect_page_markers: NotRequired[int]
    text_variations: list[_Difference]
    failures: list[_Difference]
    timing: NotRequired[_ReplayTiming]
    simulated_playback: NotRequired[SimulatedPlayback]


def compare(
    frames: list[FrameReport],
    expected: Expectations,
    recording: WindowRecording,
    ocr_ms: OCRDuration | None,
) -> tuple[ReplayComparison, list[int]]:
    failures: list[_Difference] = []
    differences: list[_Difference] = []
    previous = 0
    observed = 0
    margins: list[int] = []
    expected_count = matched_count = checked_markers = wrong_markers = 0
    for checkpoint in expected.checkpoints:
        frame, phrases = checkpoint.frame, checkpoint.say
        end = bisect_right(frames, frame, lo=observed, key=itemgetter("frame"))
        window = frames[observed:end]
        observed = end
        last = recording.samples[frame - 1]
        ready = bisect_right(
            window, last.at_ms, key=lambda row: row.get("ready_ms", row["at_ms"])
        )
        latest = next(
            (row for row in reversed(window[:ready]) if not row.get("focus_lost")),
            None,
        )
        marker = latest.get("page_end") if latest else None
        actual = [text for row in window for text in row["queued"]]
        # Keep speech with the source that produced it. A delay must not
        # turn a premature reading from a silent window into a passing one.
        late = [row for row in window[ready:] if row["queued"]]
        # One entry per utterance in playback order, even when several
        # sentences are admitted together or the player is still busy.
        margins.extend(
            last.at_ms - row.get("ready_ms", row["at_ms"])
            for row in window
            for _ in row["queued"]
        )
        speech_matches = not late and (
            phrases == actual
            or (
                expected.comparison == "words"
                and list(map(_words, phrases)) == list(map(_words, actual))
            )
        )
        expected_count += len(phrases)
        if speech_matches:
            matched_count += len(phrases)
        marker_matches = checkpoint.page_end is None or checkpoint.page_end == marker
        if checkpoint.page_end is not None:
            checked_markers += 1
            wrong_markers += not marker_matches
        if phrases != actual or not marker_matches or late:
            target = differences if speech_matches and marker_matches else failures
            detail: _Difference = {
                "first_frame": previous + 1,
                "frame": frame,
                "path": f"frames/{last.path.name}",
                "at_ms": last.at_ms,
                "expected": phrases,
                "queued": actual,
            }
            if not recording.dialogue:
                detail["expected_page_end"] = checkpoint.page_end
                detail["page_end"] = marker
            if ocr_ms is not None:
                detail["last_observed_frame"] = latest["frame"] if latest else None
            if late:
                detail["late"] = [
                    {"frame": row["frame"], "late_ms": row["ready_ms"] - last.at_ms}
                    for row in late
                ]
            target.append(detail)
        previous = frame
    comparison: ReplayComparison = {
        "successful": not failures,
        "comparison": expected.comparison,
        "checkpoints": len(expected.checkpoints),
        "matched_checkpoints": len(expected.checkpoints) - len(failures),
        "expected_utterances": expected_count,
        "utterances_in_matching_queues": matched_count,
        "text_variations": differences,
        "failures": failures,
    }
    if not recording.dialogue:
        comparison["checked_page_markers"] = checked_markers
        comparison["incorrect_page_markers"] = wrong_markers
    if ocr_ms is not None:
        comparison["timing"] = {
            "ocr_ms": ocr_ms,
            "live_interval_ms": round(recording.interval_seconds * 1000),
            "skipped_frames": len(recording.samples) - len(frames),
            "late_utterances": sum(value < 0 for value in margins),
            "queue_margins_ms": margins,
        }
    return comparison, margins


def simulated_playback(
    frames: list[FrameReport], times: PlaybackTimes, queue_margins: list[int]
) -> SimulatedPlayback:
    """The FIFO waits for previous clips. Rendering and device latency are excluded."""
    admissions = (f.get("ready_ms", f["at_ms"]) for f in frames for _ in f["queued"])
    waits = [
        start - ready for start, ready in zip(times.starts, admissions, strict=True)
    ]
    margins = [margin - wait for margin, wait in zip(queue_margins, waits, strict=True)]
    return {
        "wait_ms": waits,
        "start_margins_ms": margins,
        "late_starts": sum(value < 0 for value in margins),
    }


def summary(result: ReplayComparison, *, dialogue: bool) -> list[str]:
    """Report the first mismatch without printing private dialogue."""
    variations = len(result["text_variations"])
    status = "passed" if result["successful"] else "failed"
    lines = [
        f"{'Dialogue' if dialogue else 'Page'} replay {status} ({result['comparison']} comparison)",
        f"Matched {result['matched_checkpoints']}/{result['checkpoints']} checkpoints "
        f"with {variations} text variation{'' if variations == 1 else 's'}",
    ]
    timing = result.get("timing")
    if timing:
        skipped, late_count = timing["skipped_frames"], timing["late_utterances"]
        lines.append(
            f"Skipped {skipped} frame{'' if skipped == 1 else 's'}, "
            f"{late_count} utterance{'' if late_count == 1 else 's'} queued late"
        )
    if result["failures"]:
        first = result["failures"][0]
        message = f"First mismatch at frame {first['frame']} ({first['at_ms']} ms)"
        if late := first.get("late"):
            message += (
                f", OCR for frame {late[0]['frame']} was {late[0]['late_ms']} ms late"
            )
        lines.append(message)
    elif timing and (margins := timing["queue_margins_ms"]):
        lines.append(f"Minimum time left at queue admission was {min(margins)} ms")
    if playback := result.get("simulated_playback"):
        lines.append(
            f"Simulated playback waited up to {max(playback['wait_ms'], default=0)} ms "
            f"in the queue. Late starts occurred for {playback['late_starts']} of {len(playback['wait_ms'])} utterances"
        )
    return lines
