"""Translate one story snapshot into the actions and notices shared by reading controls."""

from dataclasses import dataclass

from vntts.reading.sequence.status import LiveSequenceStatus
from vntts.settings import is_live_sequence_audio_mode


@dataclass(frozen=True, slots=True)
class SequenceControls:
    audio: bool
    available: bool
    expected_count: int
    notice: str
    compact_hint: str


def sequence_controls(status: LiveSequenceStatus) -> SequenceControls:
    audio = is_live_sequence_audio_mode(status.mode)
    available = audio and status.state != "unavailable"
    count = status.expected_candidate_count if available else 0
    hint = status.guidance if status.reason else ""
    notice = "" if available else hint
    if available and status.recovery_required:
        notice = (
            status.guidance
            or "Story position needs attention. Set the visible story line."
        )
        # An indexed read or playback failure can coexist with expected events.
        # Only suggest selecting a candidate when there is no specific guidance.
        hint = status.guidance or (
            "Choose the line on screen."
            if count
            else "Open Reading to find the current line."
        )
    return SequenceControls(audio, available, count, notice, hint)
