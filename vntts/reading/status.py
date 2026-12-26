"""One priority order for the full and compact reading controls."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

INITIALIZE_READING_REASON = "The app prepares the speech engine, then starts reading."
READING_SETUP_REQUIRED = "Finish setup before reading."

FOCUS_LOST = "Game focus lost; live capture paused"
FOCUS_LOST_WITH_ADVANCE = "Game focus lost; live capture and auto advance paused"
FOCUS_RESTORED = "Game focus restored; live reading resumed"
FOCUS_RESTORED_PAUSED = "Game focus restored. Reading remains paused."
READING_PAUSED = "Reading paused"
READING_RESUMED = "Reading resumed"
READING_STOPPED_STATUS = "Reading and speech stopped"
WAITING_FOR_WINDOW = (
    "Waiting for the selected game window: switch to the game to start reading."
)
FINDING_CHAPTER = "Identifying the current story chapter..."
OUTPUT_CHANGED = "Audio output changed. Reading paused; resume to restart this line."
GAME_AUDIO_MANUAL = "Game audio duration unknown. Advance manually when the line ends."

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
        GAME_AUDIO_MANUAL,
        "Live reading started",
        "Live reading stopping",
        "Waiting for the next anecdote entry.",
        READING_PAUSED,
        READING_RESUMED,
        "Reading is ready. Select Start reading.",
    }
)


@dataclass(frozen=True)
class RuntimeControlState:
    ready: bool = False
    can_initialize: bool = False
    live: bool = False
    starting: bool = False
    paused: bool = False
    speaking: bool = False
    game_audio: bool = False
    queued: bool = False
    output_interrupted: bool = False
    output_available: bool = True
    transition: str | None = None
    unavailable_reason: str | None = None
    needs_readiness_check: bool = False
    indexed_current: bool = False
    window_hint: str | None = None
    waiting_for_game: bool = False
    speaking_character: str = ""
    speaking_text: str = ""
    audio_source: str = ""
    playback_voice: str = ""
    loading_voice: bool = False
    finding_current_line: bool = False
    anecdote_active: bool = False
    document_title: str = ""
    reading_notice: str = ""
    read_shortcut: str = ""
    live_shortcut: str = ""

    @property
    def can_read(self) -> bool:
        return self.can_navigate_sequence and (not self.active or self.indexed_current)

    @property
    def read_label(self) -> str:
        return (
            "Read indexed current line" if self.indexed_current else "Read current line"
        )

    @property
    def read_tooltip(self) -> str:
        return (
            "Read the indexed line once, then continue manually in the game. "
            "Lines voiced by the game are skipped."
            if self.indexed_current
            else "Read the current line on screen once."
        )

    @property
    def playing_line(self) -> bool:
        return self.speaking or self.game_audio

    @property
    def active(self) -> bool:
        return (
            self.starting
            or self.live
            or self.paused
            or self.playing_line
            or self.queued
        )

    @property
    def can_toggle_live(self) -> bool:
        return (
            self.active
            or self.transition == "starting"
            or (self.output_available and (self.ready or self.can_initialize))
        ) and self.transition != "stopping"

    @property
    def can_navigate_sequence(self) -> bool:
        return self.ready and self.transition is None and not self.starting

    @property
    def live_label(self) -> str:
        if self.transition == "starting":
            return "Cancel start"
        if self.transition == "stopping":
            return "Stopping reading..."
        return "Stop reading" if self.active else "Start reading"

    @property
    def live_icon(self) -> str:
        if self.transition == "starting":
            return "x"
        return "square" if self.active or self.transition == "stopping" else "play"

    @property
    def pause_icon(self) -> str:
        return "play" if self.paused or self.output_interrupted else "pause"

    @property
    def can_pause(self) -> bool:
        if self.starting or self.transition is not None:
            return False
        if self.output_interrupted:
            return self.ready and self.output_available
        if self.paused:
            return self.output_available
        return self.live or self.playing_line or self.queued

    @property
    def pause_label(self) -> str:
        if self.game_audio:
            return "Resume reading" if self.paused else "Pause reading"
        return (
            "Resume speech"
            if self.paused or self.output_interrupted
            else "Pause speech"
        )

    @property
    def pause_description(self) -> str:
        if self.output_interrupted:
            return "Resume the line interrupted by an audio output change."
        if self.game_audio:
            return (
                "Resume reading and auto advance."
                if self.paused
                else "Pause reading and auto advance. Game audio can continue."
            )
        return (
            "Resume speech and auto advance."
            if self.paused
            else "Pause speech and auto advance."
        )

    def reason_for(self, control: str) -> str:
        if self.transition == "stopping":
            return (
                "Reading and speech are stopping; controls will unlock automatically."
            )
        if self.transition == "starting":
            return "Reading is starting; choose Cancel start to stop."
        if (
            control == "pause"
            and not self.output_available
            and (self.paused or self.output_interrupted)
        ):
            return "Connect an audio output device before resuming speech."
        if control == "live" and not self.output_available:
            return "Connect an audio output device before starting reading."
        if not self.ready:
            return (
                self.window_hint
                or self.unavailable_reason
                or (
                    INITIALIZE_READING_REASON
                    if self.can_initialize
                    else READING_SETUP_REQUIRED
                )
            )
        reasons = {
            "read": "Stop reading and speech before reading the current line once.",
            "pause": "Start reading or speech before pausing.",
        }
        return reasons.get(control, "Control is unavailable in the current state.")


class CompactTitle(StrEnum):
    WAITING_FOR_PLAYER = "Waiting for you"
    STOPPING = "Stopping"
    LOADING = "Loading voice"
    NO_OUTPUT = "No audio output"
    PAUSED = "Paused"
    NO_WINDOW = "No game window"
    SPEAKING = "Speaking"
    GAME_AUDIO = "Game audio"
    WAITING_FOR_GAME = "Return to the game"
    FINDING_LINE = "Finding current line"
    STARTING = "Starting"
    PREPARING = "Preparing line"
    WAITING_FOR_TEXT = "Waiting for next line"
    READY = "Ready"
    NOT_READY = "Not ready"


@dataclass(frozen=True)
class ReadingStatus:
    title: str
    compact_title: CompactTitle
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
        return ReadingStatus("Stopping reading", CompactTitle.STOPPING)
    if loading or state.loading_voice:
        return ReadingStatus(
            "Loading speech engine",
            CompactTitle.LOADING,
            "The first load can take a moment.",
        )
    if not state.output_available:
        return ReadingStatus(
            "Audio output disconnected. Reading paused."
            if state.output_interrupted or state.paused
            else "Waiting for audio output.",
            CompactTitle.NO_OUTPUT,
            "Connect an audio output device.",
            "Connect an audio output device to continue.",
        )
    if state.output_interrupted:
        return ReadingStatus(
            "Output available. Resume to hear this line from the start.",
            CompactTitle.PAUSED,
            compact_hint="Audio output is ready. Resume restarts this line.",
        )
    if state.window_hint:
        return ReadingStatus(
            state.window_hint, CompactTitle.NO_WINDOW, compact_hint=state.window_hint
        )
    if state.paused:
        return ReadingStatus(
            READING_PAUSED,
            CompactTitle.PAUSED,
            "Choose Resume to continue.",
        )
    if state.waiting_for_game:
        # Losing focus stops capture, but the current line can finish playing.
        if state.speaking:
            return ReadingStatus(
                "Speaking",
                CompactTitle.SPEAKING,
                speaking=True,
                show_game=can_show_game,
            )
        return ReadingStatus(
            "Waiting for game"
            if can_show_game
            else "Return to the game to continue reading",
            CompactTitle.WAITING_FOR_GAME,
            "The next line will play when the game is in front."
            if can_show_game
            else "",
            show_game=can_show_game,
        )
    if state.finding_current_line:
        return ReadingStatus(
            "Finding current line",
            CompactTitle.FINDING_LINE,
            compact_hint="Keep the line visible in the game.",
        )
    if state.starting or state.transition == "starting":
        return ReadingStatus(
            "Starting reading" if state.transition else "Finding current line",
            CompactTitle.STARTING,
        )
    if state.speaking:
        if state.document_title:
            title = "Reading document"
        elif state.audio_source == "Speaker announcement":
            title = "Announcing speaker"
        elif not state.speaking_character:
            title = "Reading current line"
        elif state.speaking_character == speaker:
            title = "Speaking"
        else:
            title = f"Speaking: {state.speaking_character}"
        return ReadingStatus(title, CompactTitle.SPEAKING, speaking=True)
    if state.live and state.reading_notice and not state.document_title:
        return ReadingStatus("Waiting for you", CompactTitle.WAITING_FOR_PLAYER)
    if state.game_audio:
        return ReadingStatus("Voiced by the game", CompactTitle.GAME_AUDIO)
    if state.queued:
        return ReadingStatus("Preparing line", CompactTitle.PREPARING)
    if state.live:
        return ReadingStatus(
            "Waiting for text",
            CompactTitle.WAITING_FOR_TEXT,
            "Keep the dialogue visible in the game.",
        )
    if state.ready or state.can_initialize:
        return ReadingStatus(
            "Ready to start" if state.can_initialize else "Reading stopped",
            CompactTitle.READY,
            "Open a dialogue scene, then start reading.",
        )
    return ReadingStatus(
        "Not ready",
        CompactTitle.NOT_READY,
        ""
        if state.unavailable_reason
        else "Open a dialogue scene to set the reading areas.",
        state.unavailable_reason or "Open Reading to finish setup.",
    )
