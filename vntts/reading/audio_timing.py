"""Time original speech and native cues from the first observation of a line."""

from collections.abc import Callable
from dataclasses import dataclass

from vntts.audio.events import fish_audio_event_text, plan_inline_audio_events
from vntts.dialog import is_symbol_only_text
from vntts.reading.audio_routes import PreparedSourceAudioPassThrough
from vntts.reading.content.original_speech import SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
from vntts.reading.dialogue import ChapterDialogue


@dataclass(frozen=True, slots=True)
class NativeCue:
    """Timing and event ownership for a line that still needs synthesized speech."""

    partial: bool = False
    has_events: bool = False
    lead_seconds: float | None = None
    lead_deadline: float | None = None

    def pending_deadline(self, clock: Callable[[], float]) -> float | None:
        # Time spent waiting for a recording counts toward the cue's lead time.
        if self.lead_deadline is None and self.lead_seconds is not None:
            return clock() + self.lead_seconds
        return self.lead_deadline


def _partial_source_audio(line: ChapterDialogue) -> bool:
    return (
        line.source_audio_status == "available"
        and line.source_audio_authoritative
        and line.source_audio_completeness == "partial"
    )


def has_native_events(line: ChapterDialogue) -> bool:
    return _partial_source_audio(line) and fish_audio_event_text(line.text) != line.text


def _allows_lead(text: str) -> bool:
    """Trailing or interleaved cues cannot be played before the dialogue."""
    previous_end = 0
    for event in plan_inline_audio_events(text).events:
        span = text[previous_end : event["start"]].strip()
        if span and not is_symbol_only_text(span):
            return False
        previous_end = event["end"]
    return True


def game_audio_timing(
    line: ChapterDialogue | None,
    first_observed_at: float | None,
    *,
    complete_at_start: bool = False,
) -> PreparedSourceAudioPassThrough | NativeCue:
    if line is None:
        return NativeCue()
    if complete_at_start and line.has_original_speech:
        # Joining a scene with a complete subtitle gives no new audio onset.
        return PreparedSourceAudioPassThrough(
            line.line_id,
            line.text_sha256,
            line.source_audio_id,
            0.0,
            "complete-caption-at-start",
        )
    duration = line.source_audio_duration_seconds
    # Original speech still suppresses synthesis when its duration is unverified.
    if line.has_original_speech and not line.has_full_source_audio:
        duration = None
    wait = (
        float(duration) + SOURCE_AUDIO_COMPLETION_MARGIN_SECONDS
        if duration is not None
        else None
    )
    deadline = (
        first_observed_at + wait
        if first_observed_at is not None and wait is not None
        else None
    )
    if line.has_original_speech:
        return PreparedSourceAudioPassThrough(
            line.line_id,
            line.text_sha256,
            line.source_audio_id,
            wait,
            "first-text-observation+indexed-duration+postroll"
            if deadline is not None
            else "story-index+conservative-postroll"
            if wait is not None
            else None,
            deadline,
        )
    if not _partial_source_audio(line):
        return NativeCue()
    leading = _allows_lead(line.text)
    return NativeCue(
        partial=True,
        has_events=has_native_events(line),
        lead_seconds=(wait or 0.0) if leading else None,
        lead_deadline=deadline if leading else None,
    )
