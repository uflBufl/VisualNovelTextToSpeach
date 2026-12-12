"""One priority order for the full and compact reading controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vntts.dashboard_ui import RuntimeControlState

FOCUS_LOST = "Game focus lost; live capture paused"
FOCUS_LOST_WITH_ADVANCE = "Game focus lost; live capture and auto advance paused"
FOCUS_RESTORED = "Game focus restored; live reading resumed"
FOCUS_RESTORED_PAUSED = "Game focus restored; speech remains paused"
WAITING_FOR_WINDOW = (
    "Waiting for the selected game window: switch to the game to start reading."
)
FINDING_CHAPTER = "Identifying the current story chapter..."
OUTPUT_CHANGED = "Audio output changed. Reading paused; resume to restart this line."

# Match only complete events. A suffix can carry a separate recovery instruction.
READING_STATE_MESSAGES = frozenset(
    {
        FOCUS_LOST,
        FOCUS_LOST_WITH_ADVANCE,
        FOCUS_RESTORED,
        FOCUS_RESTORED_PAUSED,
        WAITING_FOR_WINDOW,
        FINDING_CHAPTER,
        OUTPUT_CHANGED,
        "Live reading started",
        "Live reading stopping",
        "Speech paused",
        "Speech resumed",
        "Reading is ready. Select Start reading.",
    }
)


@dataclass(frozen=True)
class ReadingStatus:
    title: str
    compact_title: str
    hint: str = ""
    compact_hint: str = ""
    speaking: bool = False
    show_game: bool = False


def reading_status(
    state: RuntimeControlState,
    *,
    loading: bool = False,
    can_show_game: bool = False,
    speaker: str | None = None,
) -> ReadingStatus:
    if state.transition == "stopping":
        return ReadingStatus("Stopping reading", "Stopping")
    if loading or state.loading_voice:
        return ReadingStatus(
            "Loading speech engine",
            "Loading voice",
            "The first load can take a moment.",
        )
    if not state.output_available:
        return ReadingStatus(
            "Audio output disconnected. Reading paused."
            if state.output_interrupted or state.paused
            else "Waiting for audio output.",
            "No audio output",
            "Connect an audio output device.",
            "Connect an audio output device to continue.",
        )
    if state.output_interrupted:
        return ReadingStatus(
            "Output available. Resume to hear this line from the start.",
            "Paused",
            compact_hint="Audio output is ready. Resume restarts this line.",
        )
    if state.window_hint:
        return ReadingStatus(
            state.window_hint, "Game window unavailable", compact_hint=state.window_hint
        )
    if state.paused:
        return ReadingStatus("Speech paused", "Paused", "Choose Resume to continue.")
    if state.waiting_for_game:
        # Losing focus stops capture, but the current line can finish playing.
        if state.speaking:
            return ReadingStatus(
                "Speaking", "Speaking", speaking=True, show_game=can_show_game
            )
        return ReadingStatus(
            "Waiting for game"
            if can_show_game
            else "Return to the game to continue reading",
            "Return to the game",
            "The next line will play when the game is in front."
            if can_show_game
            else "",
            show_game=can_show_game,
        )
    if state.finding_current_line:
        return ReadingStatus(
            "Finding current line",
            "Finding current line",
            compact_hint="Keep the line visible in the game.",
        )
    if state.starting or state.transition == "starting":
        return ReadingStatus(
            "Starting reading" if state.transition else "Finding current line",
            "Starting",
        )
    if state.speaking:
        if state.audio_source == "Speaker announcement":
            title = "Announcing speaker"
        elif not state.speaking_character:
            title = "Reading current line"
        elif state.speaking_character == speaker:
            title = "Speaking"
        else:
            title = f"Speaking: {state.speaking_character}"
        return ReadingStatus(title, "Speaking", speaking=True)
    if state.queued:
        return ReadingStatus("Preparing speech", "Preparing line")
    if state.live:
        return ReadingStatus(
            "Waiting for text",
            "Waiting for next line",
            "Keep the dialogue visible in the game.",
        )
    if state.ready or state.can_initialize:
        return ReadingStatus(
            "Ready to start" if state.can_initialize else "Reading stopped",
            "Ready",
            "Open a dialogue scene, then start reading.",
        )
    return ReadingStatus(
        "Not ready",
        "Not ready",
        ""
        if state.unavailable_reason
        else "Open a dialogue scene to set the reading areas.",
        state.unavailable_reason or "Open Reading to finish setup.",
    )
