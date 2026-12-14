from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape
from itertools import pairwise
from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QFont,
    QFontMetricsF,
    QPalette,
    QStandardItem,
    QStandardItemModel,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QFocusFrame,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import action_icon, set_action_icon
from vntts.auto_advance_policy import (
    auto_advance_control_state,
    auto_advance_label,
    auto_advance_next_step,
)
from vntts.game_window_picker import GameWindowPicker
from vntts.inline_notice import InlineNotice
from vntts.pocket_model import pocket_model_ready
from vntts.reading_status import READING_STATE_MESSAGES, reading_status
from vntts.release_backends import SPEECH_MODEL_LABELS
from vntts.role_portrait import SpeakerPortrait, role_portrait
from vntts.section_button import FlatButton, SectionButton
from vntts.settings import AppSettings, is_live_sequence_audio_mode
from vntts.speech_presentation import (
    engine_model_label,
    playback_details,
    playback_status_label,
    reading_policy_label,
    speech_configuration_rows,
    speech_runtime_label,
)
from vntts.theme import set_style_flag
from vntts.ui_text import (
    copy_text_button,
    make_text_copyable,
)
from vntts.voice_roles import CharacterBrowser
from vntts.window_capture import WindowCaptureError, WindowInfo, list_windows

if TYPE_CHECKING:
    from vntts.controller import LiveSequenceStatus
    from vntts.diagnostics import DiagnosticSnapshot
    from vntts.history import DialogueHistoryEntry
    from vntts.voices import CharacterVoice
    from vntts.window_capture import WindowGeometry


_INITIALIZE_READING_REASON = "The app prepares the speech engine, then starts reading."
_READING_SETUP_REQUIRED = "Finish setup before reading."


@dataclass(frozen=True)
class RuntimeControlState:
    ready: bool = False
    can_initialize: bool = False
    live: bool = False
    starting: bool = False
    paused: bool = False
    speaking: bool = False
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
    reading_notice: str = ""
    read_shortcut: str = ""
    live_shortcut: str = ""

    @property
    def can_read(self) -> bool:
        return (
            self.ready
            and (not self.active or self.indexed_current)
            and self.transition is None
            and not self.starting
        )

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
    def active(self) -> bool:
        return self.starting or self.live or self.paused or self.speaking or self.queued

    @property
    def can_toggle_live(self) -> bool:
        return (
            self.active
            or self.transition == "starting"
            or (self.output_available and (self.ready or self.can_initialize))
        ) and self.transition != "stopping"

    @property
    def can_pause(self) -> bool:
        if self.starting or self.transition is not None:
            return False
        if self.output_interrupted:
            return self.ready and self.output_available
        if self.paused:
            return self.output_available
        return self.live or self.speaking or self.queued

    @property
    def pause_label(self) -> str:
        return (
            "Resume speech"
            if self.paused or self.output_interrupted
            else "Pause speech"
        )

    @property
    def pause_description(self) -> str:
        if self.output_interrupted:
            return "Resume the line interrupted by an audio output change."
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
                    _INITIALIZE_READING_REASON
                    if self.can_initialize
                    else _READING_SETUP_REQUIRED
                )
            )
        reasons = {
            "read": "Stop reading and speech before reading the current line once.",
            "pause": "Start reading or speech before pausing.",
        }
        return reasons.get(control, "Control is unavailable in the current state.")


def _apply_reading_capabilities(
    state: RuntimeControlState,
    *,
    read_button: QPushButton,
    live_button: QPushButton,
    pause_button: QPushButton,
    icon_only: bool = False,
) -> None:
    read_button.setText("Indexed line" if state.indexed_current else "Read once")
    read_button.setAccessibleName(state.read_label)
    read_button.setAccessibleDescription(state.read_tooltip)
    read_button.setEnabled(state.can_read)
    set_action_icon(
        pause_button, "play" if state.paused or state.output_interrupted else "pause"
    )
    pause_button.setText(
        ""
        if icon_only
        else "Resume"
        if state.paused or state.output_interrupted
        else "Pause"
    )
    pause_button.setAccessibleName(state.pause_label)
    pause_button.setEnabled(state.can_pause)
    pause_reason = (
        state.pause_description if state.can_pause else state.reason_for("pause")
    )
    pause_button.setToolTip(pause_reason)
    pause_button.setAccessibleDescription(pause_reason)
    live_button.setEnabled(state.can_toggle_live)
    _set_live_button_presentation(live_button, state.active, icon_only=icon_only)
    live_button.setToolTip(
        state.reason_for("live")
        if not state.can_toggle_live or (state.can_initialize and not state.ready)
        else live_button.accessibleName()
    )
    if state.can_initialize and not state.ready:
        live_button.setAccessibleDescription(state.reason_for("live"))
    if state.transition is not None:
        set_action_icon(
            live_button, "x" if state.transition == "starting" else "square"
        )
        live_button.setText(
            ""
            if icon_only
            else "Cancel"
            if state.transition == "starting"
            else "Stopping..."
        )
        live_button.setAccessibleName(
            "Cancel start" if state.transition == "starting" else "Stopping reading..."
        )
        live_button.setAccessibleDescription(
            "Cancel the pending start"
            if state.transition == "starting"
            else "Reading and speech are stopping; controls will unlock automatically"
        )
        live_button.setToolTip(
            "Cancel the pending start"
            if state.transition == "starting"
            else "Wait for reading and speech to stop"
        )
    read_button.setToolTip(
        (state.read_tooltip or state.read_label)
        if state.can_read
        else state.reason_for("read")
    )
    for button, shortcut in (
        (read_button, state.read_shortcut),
        (live_button, state.live_shortcut),
    ):
        if shortcut and button.isEnabled():
            button.setToolTip(f"{button.toolTip()} ({shortcut})")


def _set_live_button_presentation(
    button: QPushButton, running: bool, *, icon_only: bool = False
) -> None:
    set_action_icon(button, "square" if running else "play")
    button.setAccessibleName("Stop reading" if running else "Start reading")
    button.setText("" if icon_only else button.accessibleName())
    button.setToolTip(button.accessibleName())
    button.setDefault(True)
    button.setAccessibleDescription(
        "Primary action: immediately stop reading, current speech, queued speech and auto advance"
        if running
        else "Primary action: start following text in the game"
    )


class ControlDashboard(QMainWindow):
    reading_setup_requested = Signal()
    game_window_requested = Signal(object)
    screen_capture_requested = Signal()
    read_requested = Signal()
    live_requested = Signal()
    pause_requested = Signal()
    auto_advance_requested = Signal(bool)
    sequence_resync_requested = Signal()
    sequence_expected_requested = Signal()
    pregeneration_requested = Signal()
    readiness_requested = Signal()
    audio_setup_requested = Signal()
    voices_requested = Signal()
    settings_requested = Signal()
    speech_settings_requested = Signal()
    show_game_requested = Signal()
    compact_requested = Signal()
    check_dialogue_area_requested = Signal()
    quit_requested = Signal()
    hidden_to_background = Signal()

    def __init__(
        self,
        settings: AppSettings,
        parent: QWidget | None = None,
        *,
        window_provider: Callable[[], Sequence[WindowInfo]] = list_windows,
        selected_window_provider: Callable[[], WindowInfo | None] = lambda: None,
    ) -> None:
        super().__init__(parent)
        self._window_provider = window_provider
        self._selected_window_provider = selected_window_provider
        self._game_window_title = settings.game_window_title
        self._capture_mode = settings.capture_mode
        self._initialize_state(settings)
        self._build_status_widgets()
        self._build_action_buttons()
        self._build_sequence_widgets()
        card = self._build_dialogue_card()
        reading_page = self._build_reading_page(card)
        stories_page = self._build_stories_page()
        voices_page = self._build_voices_page()
        self._build_shell(reading_page, stories_page, voices_page)
        self._finish_setup(settings)

    def _initialize_state(self, settings: AppSettings) -> None:
        self._onboarding_completed = settings.onboarding_completed
        self._first_reading_visible = False
        self.keep_running_on_close = settings.keep_running_on_close
        self._quitting = False
        self._live = False
        self._runtime = RuntimeControlState()
        self._manual_focus = False
        self._model_description = ""
        self._ready = False
        self._can_initialize = False
        self._dialogue_current = False
        self._dialogue_speaker: str | None = None
        self._dialogue_text = ""
        self._recent_entries: tuple[DialogueHistoryEntry, ...] = ()
        self._separate_history = False
        self._wide_history_visible = True
        self._unavailable_reason: str | None = None
        self._sequence_expected_candidate_count = 0
        self._sequence_controls_available = False
        self._window_hint: str | None = None
        self._needs_readiness_check = False
        self._voice_dirty = False
        self._voice_busy = False
        self._report: dict[str, str] = {"Compute": speech_runtime_label(None)}
        self._recognition_text: str | None = None
        self._recognition_uncertain = False
        self._recognition_attempts = 0
        self._recognition_persistent = False
        self._recognition_allowed = False
        self._status_reading_detail = False
        self._recognition_timer = QTimer(self)
        self._recognition_timer.setSingleShot(True)
        self._recognition_timer.setInterval(1500)
        self._recognition_timer.timeout.connect(self._recognition_timeout)
        self._sequence_issue = False
        self.setWindowTitle("Visual Novel Text to Speech")
        self.resize(860, 560)

    def _build_status_widgets(self) -> None:
        self.status = QLabel("Starting...")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(False)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.status.setStyleSheet("font-weight: 600;")
        self.loading_panel = QFrame()
        self._loading_max_width = self.loading_panel.maximumWidth()
        loading_layout = QVBoxLayout(self.loading_panel)
        loading_layout.setContentsMargins(0, 0, 0, 0)
        self.loading_message = QLabel(
            "Loading the speech model and voices. Please wait; controls will "
            "unlock automatically."
        )
        self.loading_message.setWordWrap(True)
        self.loading_message.setStyleSheet("font-weight: 700;")
        self.loading_message.setAccessibleName("Speech engine loading")
        self.loading_progress = QProgressBar()
        self.loading_progress.setRange(0, 0)
        self.loading_progress.setTextVisible(False)
        self.loading_progress.setAccessibleName("Speech engine loading progress")
        loading_layout.addWidget(self.loading_message)
        loading_layout.addWidget(self.loading_progress)
        self.action_notice = InlineNotice()
        self.action_reason = self.action_notice.label
        self.action_reason.setAccessibleName("Reading control availability")
        self.action_reason.setAccessibleDescription(
            "Explains why reading controls are available or unavailable"
        )
        self.speaking_icon = QLabel()
        self.speaking_icon.setFixedSize(18, 18)
        self.speaking_icon.hide()
        self.reading_state = QLabel("Reading stopped")
        self.reading_state.setAccessibleName("Reading state")
        self.reading_state.setTextFormat(Qt.TextFormat.PlainText)
        self.reading_state.setWordWrap(True)
        self.reading_state.setStyleSheet("font-weight: 600;")
        self.reading_state.installEventFilter(self)
        self.speaker = QLabel()
        self.speaker.setProperty("speaker", True)
        speaker_font = self.speaker.font()
        speaker_font.setPointSizeF(speaker_font.pointSizeF() * 1.15)
        self.speaker.setFont(speaker_font)
        self.speaker.setTextFormat(Qt.TextFormat.PlainText)
        self.speaker.setAccessibleName("Current speaker")
        self.speaker.setWordWrap(True)
        self.voice = QLabel()
        self.audio_source = QLabel()
        self.audio_source.setProperty("heading", True)
        self.audio_engine = QLabel()
        self.audio_model = QLabel()
        for label in (
            self.voice,
            self.audio_source,
            self.audio_engine,
            self.audio_model,
        ):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.dialogue = QPlainTextEdit(
            "The detected text will appear here.",
            readOnly=True,
            tabChangesFocus=True,
        )
        self.dialogue.setAccessibleName("Full text of the line")
        self.dialogue.setProperty("reading", True)
        self.dialogue.setFrameShape(QFrame.Shape.NoFrame)
        self.dialogue.viewport().setAutoFillBackground(False)
        dialogue_font = self.dialogue.font()
        dialogue_font.setPointSizeF(dialogue_font.pointSizeF() * 1.45)
        self.dialogue.setFont(dialogue_font)
        self._fit_text_height(self.dialogue, 4)
        self.dialogue.installEventFilter(self)

    def _fit_text_height(self, field: QPlainTextEdit, lines: int) -> None:
        line_height = ceil(QFontMetricsF(field.font(), field).lineSpacing())
        margins = 2 * (ceil(field.document().documentMargin()) + field.frameWidth())
        # Qt treats a line exactly on the viewport boundary as partially visible.
        minimum = 1 if field is self.dialogue and self._separate_history else lines
        field.setMinimumHeight(line_height * minimum + margins + 1)
        field.setMaximumHeight(line_height * lines + margins + 1)

    def _set_speaking(self, active: bool) -> None:
        if active == (not self.speaking_icon.isHidden()):
            return
        self.speaking_icon.setVisible(active)
        set_style_flag(self.reading_state, "speaking", active)
        if active:
            self._update_speaking_icon()

    def _update_speaking_icon(self) -> None:
        palette = self.reading_state.palette()
        palette.setColor(QPalette.ColorRole.ButtonText, palette.windowText().color())
        icon = action_icon("audio-lines", palette)
        self.speaking_icon.setPixmap(icon.pixmap(self.speaking_icon.size()))

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.PaletteChange
            and watched is self.reading_state
            and not self.speaking_icon.isHidden()
        ):
            self._update_speaking_icon()
        if event.type() == QEvent.Type.FontChange:
            if watched is self.dialogue:
                self._fit_text_height(self.dialogue, 4)
            elif watched is self.recognition:
                self._fit_text_height(self.recognition, 2)
            elif watched is self.recent_toggle:
                self._fit_history_actions()
        if event.type() == QEvent.Type.Resize:
            if watched is self.content_scroll.viewport():
                self._arrange_reading()
            elif watched is self.sections:
                self._arrange_navigation()
            elif watched is self.history_slot:
                self._fit_history_actions()
        return super().eventFilter(watched, event)

    def _build_action_buttons(self) -> None:
        self.read_button = QPushButton("Read once")
        set_action_icon(self.read_button, "volume-2")
        self.live_button = QPushButton("")
        self.live_button.setProperty("mainAction", True)
        set_action_icon(self.live_button, "play")
        self.pause_button = QPushButton("")
        set_action_icon(self.pause_button, "pause")
        self.sequence_resync_button = QPushButton("Choose story line...")
        set_action_icon(self.sequence_resync_button, "locate-fixed")
        self.sequence_expected_button = QPushButton("Use expected next line")
        set_action_icon(self.sequence_expected_button, "skip-forward")
        self.focus_game_on_start = QAction("Switch to game on Start reading", self)
        self.focus_game_on_start.setCheckable(True)
        self.focus_game_on_start.setToolTip(
            "Switch to the selected game only for Start reading from VNTTS. "
            "Does not affect shortcuts or resume."
        )
        self.auto_advance_check = QCheckBox()
        self.auto_advance_check.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.auto_advance_reason = QLabel()
        self.auto_advance_save_error = ""
        self.auto_advance_reason.setWordWrap(True)
        self.auto_advance_reason.setTextFormat(Qt.TextFormat.PlainText)
        self.auto_advance_reason.setAccessibleName("Auto advance availability")
        self.auto_advance_check.toggled.connect(self.auto_advance_requested.emit)
        self.live_button.setDefault(True)
        self.live_button.setAccessibleDescription(
            "Primary action: start or stop continuous live reading"
        )
        self.read_button.setAccessibleDescription(
            "Read the current line on screen once"
        )
        self.read_button.clicked.connect(self.read_requested.emit)
        self.live_button.clicked.connect(self.live_requested.emit)
        self.pause_button.clicked.connect(self.pause_requested.emit)
        self.sequence_resync_button.clicked.connect(self.sequence_resync_requested.emit)
        self.sequence_expected_button.clicked.connect(
            self.sequence_expected_requested.emit
        )

        self.history_button = QPushButton("Full history…")
        self.history_button.setAccessibleName(self.history_button.text())
        set_action_icon(self.history_button, "external-link")
        self.history_button.setToolTip(
            "Open a separate window to search and replay spoken lines"
        )
        self.history_button.setAccessibleDescription(self.history_button.toolTip())
        self.history_button.setEnabled(False)
        self.prepare_reading_button = QPushButton("Set up and start")
        self.prepare_reading_button.setProperty("mainAction", True)
        set_action_icon(self.prepare_reading_button, "settings")
        self.prepare_reading_button.clicked.connect(self._request_reading_setup)
        self.prepare_audio_button = QPushButton("Prepare offline audio...")
        self.prepare_audio_button.setProperty("mainAction", True)
        set_action_icon(self.prepare_audio_button, "audio-lines")
        self.prepare_audio_button.setAccessibleDescription(
            "Choose stories and prepare their voices locally with guided defaults"
        )
        self.prepare_audio_button.clicked.connect(self.pregeneration_requested.emit)
        self.loading_blocked_buttons = [self.prepare_audio_button]

    def _build_sequence_widgets(self) -> None:
        self.story_title = QLabel("No story position yet")
        self.story_title.setWordWrap(True)
        self.story_title.setTextFormat(Qt.TextFormat.PlainText)
        self.story_title.setAccessibleName("Current story")
        self.sequence_position = QLabel("Not located")
        self.sequence_position.setWordWrap(True)
        self.sequence_position.setTextFormat(Qt.TextFormat.PlainText)
        self.sequence_position.setAccessibleName("Current story position")

    @staticmethod
    def _command_menu(title: str) -> tuple[QPushButton, QMenu]:
        button = QPushButton(title)
        menu = QMenu(button)
        button.setMenu(menu)
        return button, menu

    @staticmethod
    def bind_command(button: QPushButton, action: QAction) -> None:
        button.clicked.connect(action.trigger)
        action.enabledChanged.connect(button.setEnabled)
        button.setEnabled(action.isEnabled())

    def _navigation_actions(self) -> QWidget:
        tools = QWidget()
        layout = QHBoxLayout(tools)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        self.settings_button = QPushButton("Settings")
        self.settings_button.setFlat(True)
        set_action_icon(self.settings_button, "settings")
        self.settings_button.clicked.connect(self.settings_requested.emit)
        self.loading_blocked_buttons.append(self.settings_button)
        self.help_button, self.help_menu = self._command_menu("Help")
        self.help_button.setFlat(True)
        set_action_icon(self.help_button, "circle-help")
        layout.addWidget(self.settings_button)
        layout.addWidget(self.help_button)
        for button in (self.settings_button, self.help_button):
            button.setAccessibleName(button.text())
            button.setToolTip(button.text())
        return tools

    def _arrange_navigation(self) -> None:
        bar = self.sections.tabBar()
        labels = sum(
            bar.fontMetrics().horizontalAdvance(bar.tabText(i))
            for i in range(bar.count())
        )
        compact = self.sections.width() < labels + 44 * bar.count() + 180
        if compact != bool(bar.property("compactNav")):
            set_style_flag(bar, "compactNav", compact)
            # Re-polishing alone leaves QTabBar's cached tab widths unchanged.
            QApplication.sendEvent(bar, QEvent(QEvent.Type.StyleChange))
        for button in (self.settings_button, self.help_button):
            button.setText("" if compact else button.accessibleName())

    def _build_dialogue_card(self) -> QGroupBox:
        card = QGroupBox("Current line")
        card.setProperty("currentLine", True)
        self.dialogue_card = card
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(18, 20, 18, 14)
        self.speaker.setStyleSheet("font-weight: 600;")
        card_layout.addStretch()
        speaker_row = QHBoxLayout()
        self.speaker_portrait = SpeakerPortrait(32)
        speaker_row.addWidget(self.speaker_portrait)
        speaker_row.addWidget(self.speaker, 1)
        card_layout.addLayout(speaker_row)
        card_layout.addWidget(self.dialogue, 1)
        card_layout.addStretch()
        self.line_audio_summary = QWidget()
        line_audio = QHBoxLayout(self.line_audio_summary)
        line_audio.setContentsMargins(0, 0, 0, 0)
        line_audio.addWidget(QLabel("Audio source"))
        self.audio_source.setStyleSheet("font-weight: 600;")
        self.audio_source.setAccessibleName("Audio source")
        line_audio.addWidget(self.audio_source, 1)
        self.dialogue_info_button = SectionButton("Voice and audio")
        self.dialogue_info_button.setAccessibleName(
            "Show voice and audio for this line"
        )
        self.dialogue_info_button.setToolTip("Voice and audio for this line")
        self.dialogue_info_button.toggled.connect(self._set_current_audio_expanded)
        # A new observation can clear the audio details before playback starts.
        # Keep the card and the history below it at the same positions.
        for widget in (self.line_audio_summary, self.dialogue_info_button):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
        self.dialogue_info_button.hide()
        line_audio.addWidget(self.dialogue_info_button)
        self.line_audio_summary.hide()
        card_layout.addWidget(self.line_audio_summary)
        self.story_context = QWidget()
        story_context = QFormLayout(self.story_context)
        story_context.setContentsMargins(0, 0, 0, 0)
        story_context.addRow("Story", self.story_title)
        story_context.addRow("Position", self.sequence_position)
        self.story_context.hide()
        self.sequence_notice = QLabel()
        self.sequence_notice.setWordWrap(True)
        self.sequence_notice.setAccessibleName("Reading notice")
        self.sequence_notice.hide()
        self.story_actions = QWidget()
        story_actions_layout = QHBoxLayout(self.story_actions)
        story_actions_layout.setContentsMargins(0, 0, 0, 0)
        story_actions_layout.addWidget(self.sequence_resync_button)
        story_actions_layout.addWidget(self.sequence_expected_button)
        story_actions_layout.addStretch()
        self.sequence_expected_button.hide()
        self.story_actions.hide()
        self.current_audio = QWidget()
        current_audio = QFormLayout(self.current_audio)
        self.current_audio_form = current_audio
        current_audio.setContentsMargins(0, 0, 0, 0)
        current_audio.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        current_audio.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        current_audio.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        current_audio.addRow("Voice", self.voice)
        current_audio.addRow("Engine", self.audio_engine)
        current_audio.addRow("Model", self.audio_model)
        self.current_audio.hide()
        card.hide()
        card_layout.addWidget(self.current_audio)
        return card

    def _build_recognition_area(self) -> QWidget:
        self.recognition = QPlainTextEdit(readOnly=True, tabChangesFocus=True)
        self.recognition.setAccessibleName("Last recognized on screen")
        self.recognition.setPlaceholderText("No text was recognized.")
        self._fit_text_height(self.recognition, 2)
        self.recognition.installEventFilter(self)
        self.recognition_area = QWidget()
        recognition_layout = QVBoxLayout(self.recognition_area)
        recognition_layout.setContentsMargins(0, 0, 0, 0)
        recognition_label = QLabel("Last recognized on screen")
        recognition_label.setBuddy(self.recognition)
        self.recognition_note = QLabel(
            "Can’t read the text reliably. Check that the dialogue area covers the text."
        )
        self.recognition_note.setWordWrap(True)
        recognition_layout.addWidget(self.recognition_note)
        recognition_layout.addWidget(recognition_label)
        recognition_layout.addWidget(self.recognition)
        self.check_dialogue_area_button = QPushButton("Check dialogue area")
        set_action_icon(self.check_dialogue_area_button, "scan")
        self.check_dialogue_area_button.clicked.connect(
            self.check_dialogue_area_requested.emit
        )
        recognition_layout.addWidget(
            self.check_dialogue_area_button, 0, Qt.AlignmentFlag.AlignLeft
        )
        self.recognition_area.hide()
        return self.recognition_area

    def _build_reading_page(self, card: QGroupBox) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.reading_layout = layout
        layout.setContentsMargins(4, 17, 4, 6)
        layout.setSpacing(12)
        self.capture_toolbar = self._build_capture_row()
        layout.addWidget(self.capture_toolbar)

        reading_content = QWidget()
        content = QVBoxLayout(reading_content)
        content.setContentsMargins(0, 0, 0, 0)
        self._reading_status = QHBoxLayout()
        content.addLayout(self._reading_status)
        self.reading_notice = QLabel()
        self.reading_notice.setTextFormat(Qt.TextFormat.PlainText)
        self.reading_notice.setWordWrap(True)
        self.reading_notice.setAccessibleName("Reading continuation notice")
        self.reading_notice.hide()
        content.addWidget(self.reading_notice)
        content.addWidget(self.action_notice)
        content.addWidget(self.story_context)
        content.addWidget(self.sequence_notice)
        content.addWidget(self.story_actions)
        content.addWidget(self._build_recognition_area())
        content.addWidget(self._build_first_reading_card())

        self.empty_line = QFrame()
        self.empty_line.setProperty("readingPlaceholder", True)
        empty = QVBoxLayout(self.empty_line)
        empty.setContentsMargins(18, 12, 18, 12)
        empty.addStretch()
        self.reading_hint = QLabel()
        self.reading_hint.setFont(self.dialogue.font())
        self.reading_hint.setWordWrap(True)
        self.reading_hint.setTextFormat(Qt.TextFormat.PlainText)
        self.reading_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reading_voice = QLabel()
        self.reading_voice.setTextFormat(Qt.TextFormat.PlainText)
        self.reading_voice.setWordWrap(True)
        self.reading_voice.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty.addWidget(self.reading_hint)
        empty.addWidget(self.reading_voice)
        empty.addStretch()

        self.recent_toggle = QPushButton("Recent lines")
        self.recent_toggle.setCheckable(True)
        self.recent_toggle.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.recent_toggle.setIconSize(QSize(18, 18))
        self.recent_toggle.setProperty("transport", True)
        self.recent_toggle.setChecked(True)
        self.recent_toggle.hide()
        self.recent_dialogue = QTextEdit(readOnly=True, tabChangesFocus=True)
        self.recent_dialogue.setProperty("recent", True)
        self.recent_dialogue.setAccessibleName("Recent dialogue")
        self.recent_dialogue.setPlaceholderText("Previous lines will appear here.")
        self.recent_dialogue.setFrameShape(QFrame.Shape.NoFrame)
        self.recent_dialogue.viewport().setAutoFillBackground(False)
        # Allow three speaker/text pairs without the editor's large default
        # size hint pushing the history below the viewport in narrow windows.
        self.recent_dialogue.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored
        )
        self.recent_dialogue.setStyleSheet("min-height: 8em;")
        self.recent_dialogue.hide()
        self.recent_toggle.toggled.connect(self._update_recent_visibility)
        self.recent_latest = FlatButton("Latest")
        self.recent_latest.setAccessibleName("Jump to latest previous line")
        self.recent_latest.setToolTip("Jump to the end of recent dialogue")
        self.recent_latest.hide()
        self.recent_latest.clicked.connect(self._follow_recent)
        scroll = self.recent_dialogue.verticalScrollBar()
        scroll.valueChanged.connect(self._update_latest_button)
        scroll.rangeChanged.connect(self._update_latest_button)
        line_layout = QHBoxLayout()
        line_layout.setSpacing(16)
        line_layout.addWidget(self.empty_line, 2)
        line_layout.addWidget(card, 2)
        line_layout.addWidget(self.recent_dialogue, 1)
        content.addLayout(line_layout, 1)

        self.reading_status_bar = QWidget()
        status = QHBoxLayout(self.reading_status_bar)
        status.setContentsMargins(0, 0, 0, 0)
        status.setSpacing(7)
        self.show_game_button = QPushButton("Show game")
        set_action_icon(self.show_game_button, "locate-fixed")
        self.show_game_button.setAccessibleName("Bring the selected game to the front")
        self.show_game_button.setToolTip("Bring the selected game window to the front")
        self.show_game_button.clicked.connect(self.show_game_requested.emit)
        self.show_game_button.hide()
        # Keep the action beside the status, even on a full-width display.
        status.addStrut(self.show_game_button.sizeHint().height())
        status.addWidget(self.speaking_icon)
        status.addWidget(self.reading_state, 1)
        status.addWidget(self.show_game_button)
        self._reading_progress = QHBoxLayout()
        status.addLayout(self._reading_progress)
        status.addStretch()
        policy = QSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        policy.setRetainSizeWhenHidden(True)
        self.recent_toggle.setSizePolicy(policy)
        status.addWidget(self.recent_latest)
        status.addWidget(self.recent_toggle)
        layout.addWidget(self.reading_status_bar)
        self.content_scroll = QScrollArea()
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.content_scroll.setWidget(reading_content)
        self.content_scroll.viewport().setAutoFillBackground(False)
        reading_content.setAutoFillBackground(False)
        layout.addWidget(self.content_scroll, 1)
        self.reading_controls = QWidget()
        controls = QVBoxLayout(self.reading_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(12)
        transport = QHBoxLayout()
        transport.setSpacing(6)
        for button in (
            self.live_button,
            self.pause_button,
            self.read_button,
            self.history_button,
        ):
            button.setProperty("transport", True)
        transport.addWidget(self.prepare_reading_button)
        transport.addWidget(self.live_button)
        transport.addWidget(self.pause_button)
        transport.addWidget(self.read_button)
        # Reserve only an icon in the minimum toolbar width. Indexed reading may
        # need Stop, Pause and Read once simultaneously.
        self.history_slot = QWidget()
        self.history_slot.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.history_slot.setMinimumWidth(self.history_button.iconSize().width() + 20)
        history_layout = QHBoxLayout(self.history_slot)
        history_layout.setContentsMargins(0, 0, 0, 0)
        history_layout.addWidget(self.history_button, 0, Qt.AlignmentFlag.AlignRight)
        transport.addWidget(self.history_slot, 1)
        self.history_slot.installEventFilter(self)
        self.recent_toggle.installEventFilter(self)
        self._fit_history_actions()
        controls.addLayout(transport)
        controls.addWidget(self.auto_advance_check)
        controls.addWidget(self.auto_advance_reason)
        layout.addWidget(self.reading_controls)
        self.content_scroll.viewport().installEventFilter(self)
        return page

    def _fit_history_actions(self) -> None:
        # Reserve the wider label even when the narrow view shows its back action.
        metrics = self.recent_toggle.fontMetrics()
        title = self.history_button.accessibleName()
        caption = max(
            metrics.horizontalAdvance(text)
            for text in ("Recent lines", "Current line", title)
        )
        width = max(120, caption + self.recent_toggle.iconSize().width() + 24)
        self.recent_toggle.setFixedWidth(width)
        compact = self.history_slot.width() < width
        self.history_button.setText("" if compact else title)
        self.history_button.setMinimumWidth(0 if compact else width)

    def _build_first_reading_card(self) -> QFrame:
        self.first_reading_card = QFrame()
        self.first_reading_card.setProperty("readingPlaceholder", True)
        self.first_reading_card.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum
        )
        self.first_reading_card.setAccessibleName("Set up reading")
        layout = QVBoxLayout(self.first_reading_card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        title = QLabel("Hear your first line")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setFont(self.speaker.font())
        title.setStyleSheet("font-weight: 600;")
        self.first_reading_guidance = QLabel(
            "Open a dialogue scene in your game.\n\n"
            "We'll help you choose a speech model and voice, select the dialogue "
            "area and listen to a preview."
        )
        self.first_reading_guidance.setTextFormat(Qt.TextFormat.PlainText)
        self.first_reading_guidance.setWordWrap(True)
        self.first_reading_guidance.setAccessibleName("Reading setup guidance")
        self.first_reading_button = QPushButton("Set up reading")
        self.first_reading_button.setProperty("mainAction", True)
        set_action_icon(self.first_reading_button, "settings")
        self.first_reading_button.setAccessibleDescription(
            "Open guided Reading setup to choose a voice, select the dialogue "
            "area and hear a preview."
        )
        self.first_reading_button.clicked.connect(self._request_reading_setup)
        layout.addWidget(title)
        layout.addWidget(self.first_reading_guidance)
        layout.addWidget(self.first_reading_button, 0, Qt.AlignmentFlag.AlignLeft)
        return self.first_reading_card

    def _build_capture_row(self) -> QWidget:
        self.game_window = GameWindowPicker()
        self.game_window_model = QStandardItemModel(self.game_window)
        self.game_window.setModel(self.game_window_model)
        self.game_window.setAccessibleName("Capture source")
        self.game_window.setAccessibleDescription(
            "Select a running game window or screen region for reading. The list refreshes when opened"
        )
        self.game_window.setMinimumContentsLength(12)
        self.game_window.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.game_window.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.game_window.popup_requested.connect(self.refresh_windows)
        self.game_window.activated.connect(self._request_game_window)
        self.capture_source_label = QLabel("Capture source")
        self.capture_source_label.setBuddy(self.game_window)
        self.options_button, self.options_menu = self._command_menu("Options")
        self.options_button.setAccessibleName("Reading options")
        self.options_button.setToolTip("Game setup, text recognition and window focus")
        self.game_setup_menu = self.options_menu.addMenu("Game setup")
        self.ocr_menu = self.options_menu.addMenu("OCR corrections")
        self.options_menu.addSeparator()
        self.options_menu.addAction(self.focus_game_on_start)
        self.compact_button = QPushButton("Compact")
        self.speech_settings_button = QPushButton("Speech model")
        self.speech_settings_button.setAccessibleName("Change live speech model")
        set_action_icon(self.speech_settings_button, "volume-2")
        self.speech_settings_button.clicked.connect(self.speech_settings_requested.emit)
        set_action_icon(self.compact_button, "shrink")
        self.compact_button.clicked.connect(self.compact_requested.emit)
        source = QHBoxLayout()
        source.addWidget(self.capture_source_label)
        source.addWidget(self.game_window, 1)
        commands = QHBoxLayout()
        commands.addWidget(self.speech_settings_button)
        commands.addWidget(self.options_button)
        commands.addStretch()
        commands.addWidget(self.compact_button)
        # A horizontal layout's minimum would prevent the window from shrinking
        # far enough to switch to two rows.
        bar = QWidget()
        bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.capture_row = QVBoxLayout(bar)
        self.capture_row.setSpacing(6)
        self.capture_row.setContentsMargins(0, 0, 0, 0)
        self.capture_row.addLayout(source, 1)
        self.capture_row.addLayout(commands)
        bar.setMinimumWidth(
            max(source.minimumSize().width(), commands.minimumSize().width())
        )
        return bar

    def _arrange_reading(self) -> None:
        width = self.content_scroll.width()
        wide = width >= self.fontMetrics().averageCharWidth() * 92
        direction = (
            QBoxLayout.Direction.LeftToRight
            if wide
            else QBoxLayout.Direction.TopToBottom
        )
        self.capture_row.setDirection(direction)
        separate = not wide
        if self._separate_history != separate:
            self._separate_history = separate
            self.reading_layout.setSpacing(6 if separate else 12)
            self.reading_layout.setContentsMargins(4, 8 if separate else 17, 4, 6)
            self._fit_text_height(self.dialogue, 4)
            self.dialogue.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding if wide else QSizePolicy.Policy.Ignored,
            )
            layout = self.dialogue_card.layout()
            assert layout is not None
            layout.setContentsMargins(18, 20 if wide else 9, 18, 14 if wide else 5)
            layout.setSpacing(-1 if wide else 3)
            set_style_flag(self.dialogue_card, "narrow", separate)
            if separate:
                self._wide_history_visible = self.recent_toggle.isChecked()
            self.recent_toggle.setChecked(wide and self._wide_history_visible)
            self._update_recent_visibility()

    def _build_stories_page(self) -> QWidget:
        stories_page = QWidget()
        stories_layout = QVBoxLayout(stories_page)
        stories_title = QLabel("Prepare stories before opening the game")
        stories_title.setStyleSheet("font-weight: 600;")
        stories_layout.addWidget(stories_title)
        self.stories_guidance = QLabel(
            "Choose installed game content and the stories you want to hear. "
            "No game window, OCR, or speech setup is needed yet."
        )
        self.stories_guidance.setWordWrap(True)
        stories_layout.addWidget(self.stories_guidance)
        self.prepare_audio_button.setText("Choose stories and prepare audio...")
        self.prepare_audio_button.setDefault(True)
        stories_layout.addWidget(
            self.prepare_audio_button, 0, Qt.AlignmentFlag.AlignLeft
        )
        self.stories_next = QLabel(
            "To read without preparation, open the Reading tab and start reading. "
            "Prepared audio remains available for matching lines."
        )
        self.stories_next.setWordWrap(True)
        stories_layout.addWidget(self.stories_next)
        stories_layout.addStretch()
        return stories_page

    def _build_voices_page(self) -> QWidget:
        voices_page = QWidget()
        voices_layout = QVBoxLayout(voices_page)
        voices_layout.setSpacing(12)
        narrator_card = QFrame()
        narrator_card.setProperty("narratorCard", True)
        narrator = QHBoxLayout(narrator_card)
        narrator.setContentsMargins(14, 12, 14, 12)
        narrator.setSpacing(12)
        portrait = QLabel()
        portrait.setPixmap(role_portrait("Narrator", size=48, narrator=True))
        narrator.addWidget(portrait)
        self.speech_configuration = QWidget()
        identity = QVBoxLayout(self.speech_configuration)
        identity.setContentsMargins(0, 0, 0, 0)
        identity.setSpacing(2)
        identity.addWidget(QLabel("Narrator"))
        self.speech_narrator = QLabel()
        font = self.speech_narrator.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.25)
        self.speech_narrator.setFont(font)
        identity.addWidget(self.speech_narrator)
        self.speech_engine = QLabel()
        self.speech_model = QLabel()
        model = QHBoxLayout()
        model.setSpacing(5)
        model.addWidget(self.speech_engine)
        model.addWidget(QLabel("·"))
        model.addWidget(self.speech_model, 1)
        identity.addLayout(model)
        for title, value in (
            ("Narrator", self.speech_narrator),
            ("Engine", self.speech_engine),
            ("Model", self.speech_model),
        ):
            value.setWordWrap(value is not self.speech_engine)
            value.setTextFormat(Qt.TextFormat.PlainText)
            value.setAccessibleName(title)
        narrator.addWidget(self.speech_configuration, 1)
        self.narrator_voice_button = QPushButton("Change narrator…")
        set_action_icon(self.narrator_voice_button, "audio-lines")
        self.narrator_voice_button.clicked.connect(self.voices_requested.emit)
        self.narrator_voice_button.setAutoDefault(False)
        self.loading_blocked_buttons.append(self.narrator_voice_button)
        self.copy_speech_configuration_button = copy_text_button(
            "",
            lambda: (
                f"Narrator: {self.speech_narrator.text()}\n"
                f"Engine: {self.speech_engine.text()}\n"
                f"Model: {self.speech_model.text()}"
            ),
        )
        self.copy_speech_configuration_button.setToolTip("Copy speech settings")
        self.copy_speech_configuration_button.setAccessibleName("Copy speech settings")
        self.copy_speech_configuration_button.setAutoDefault(False)
        self.copy_speech_configuration_button.setFlat(True)
        narrator.addWidget(self.copy_speech_configuration_button)
        narrator.addWidget(self.narrator_voice_button)
        voices_layout.addWidget(narrator_card)
        self.voice_libraries_button = QPushButton("Voice libraries...")
        set_action_icon(self.voice_libraries_button, "download")
        self.voice_libraries_button.setEnabled(False)
        self.voice_save_error = QLabel()
        self.voice_save_error.setTextFormat(Qt.TextFormat.PlainText)
        self.voice_save_error.setWordWrap(True)
        self.voice_save_error.setAccessibleName("Voice save error")
        self.voice_save_error.hide()
        voices_layout.addWidget(self.voice_save_error)
        self.character_browser = CharacterBrowser(self.voice_libraries_button)
        voices_layout.addWidget(self.character_browser, 1)
        return voices_page

    def _build_shell(
        self,
        reading_page: QWidget,
        stories_page: QWidget,
        voices_page: QWidget,
    ) -> None:
        self.sections = QTabWidget()
        self.sections.tabBar().setProperty("navigation", True)
        self.sections.setCornerWidget(self._navigation_actions())
        self.sections.installEventFilter(self)
        self.sections.setAccessibleName("Main application sections")
        self.stories_stack = QStackedWidget()
        self.stories_stack.addWidget(stories_page)
        self.sections.addTab(self.stories_stack, "Stories")
        self.voices_stack = QStackedWidget()
        self.voices_stack.addWidget(voices_page)
        self.sections.addTab(self.voices_stack, "Voices")
        self.sections.addTab(reading_page, "Reading")
        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(16, 12, 16, 12)
        shell_layout.setSpacing(6)
        self._shell_status = QHBoxLayout()
        shell_layout.addLayout(self._shell_status)
        self._shell_progress = QHBoxLayout()
        shell_layout.addLayout(self._shell_progress)
        self.audio_setup_button = QPushButton("Audio setup")
        self.audio_setup_button.setAccessibleName("Open audio setup instructions")
        self.audio_setup_button.setToolTip(
            "Check audio output and fix its installation"
        )
        self.audio_setup_button.clicked.connect(self.audio_setup_requested.emit)
        self.audio_setup_button.hide()
        self.copy_status_button = copy_text_button(
            "Copy status", lambda: self.status.toolTip() or self.status.text()
        )
        self.copy_status_button.setAccessibleName("Copy status")
        self.copy_status_button.setToolTip("Copy status")
        self.copy_status_button.setText("")
        self._place_status(self.sections.currentIndex())
        self.sections.currentChanged.connect(self._place_status)
        self.voice_edit_status = QPushButton("Voices: unsaved selection - Show")
        set_action_icon(self.voice_edit_status, "audio-lines")
        self.voice_edit_status.setAccessibleName("Pending voice selection")
        self.voice_edit_status.clicked.connect(self.show_voices)
        self.voice_edit_status.hide()
        self.sections.currentChanged.connect(
            lambda _index: self.set_voice_editor_busy(self._voice_busy)
        )
        self.sections.currentChanged.connect(self._update_status_visibility)
        shell_layout.addWidget(self.voice_edit_status)
        shell_layout.addWidget(self.sections, 1)
        self.setCentralWidget(shell)

    def _finish_setup(self, settings: AppSettings) -> None:
        self.set_loading(False)
        self.set_ready(False)
        self.set_configuration(settings)
        self.set_status("")
        make_text_copyable(self)
        reading_order = (
            self.first_reading_button,
            self.game_window,
            self.speech_settings_button,
            self.options_button,
            self.compact_button,
            self.show_game_button,
            self.recent_latest,
            self.recent_toggle,
            self.dialogue,
            self.dialogue_info_button,
            self.recent_dialogue,
            self.prepare_reading_button,
            self.live_button,
            self.pause_button,
            self.read_button,
            self.history_button,
            self.auto_advance_check,
        )
        for before, after in pairwise(reading_order):
            self.setTabOrder(before, after)
        self.setTabOrder(self.settings_button, self.help_button)
        for form in self.findChildren(QFormLayout):
            form.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
            )

    def reading_report(self) -> str:
        """Return current reading diagnostics for the support dialog on demand."""
        parts = [f"Reading: {self.reading_state.text()}"]
        if self.reading_notice.text():
            parts.append(self.reading_notice.text())
        if not self.story_context.isHidden():
            parts.append(
                f"Story: {self.story_title.text()}\nPosition: {self.sequence_position.text()}"
            )
        if self._dialogue_text:
            parts.append(f"Dialogue: {self.speaker.text()}\n{self._dialogue_text}")
        if self.audio_source.text():
            parts.append(
                f"Voice: {self.voice.text()}\nAudio: {self.audio_source.text()}"
            )
            if self.audio_engine.text():
                parts.append(f"Playback engine: {self.audio_engine.text()}")
            if self.audio_model.text():
                parts.append(f"Playback model: {self.audio_model.text()}")
        if self.sequence_notice.text():
            parts.append(self.sequence_notice.text())
        parts.extend(
            f"{label}: {value}" for label, value in self._report.items() if value
        )
        if self._recognition_text is not None:
            parts.append(
                "Last recognized on screen:\n"
                + (self._recognition_text or self.recognition.placeholderText())
                + ("\nRecognition is uncertain." if self._recognition_uncertain else "")
            )
        status = self.status.toolTip() or self.status.text()
        if status:
            parts.append(status)
        return "\n\n".join(parts)

    def set_speech_runtime(self, message: str) -> None:
        self._report["Compute"] = message

    def show_reading(self) -> None:
        self.sections.setCurrentIndex(2)

    def show_stories(self) -> None:
        self.sections.setCurrentIndex(0)

    def show_voices(self) -> None:
        self.sections.setCurrentIndex(1)

    def set_voice_save_error(self, message: str) -> None:
        self.voice_save_error.setText(message)
        self.voice_save_error.setVisible(bool(message))

    def embed_narrator(self, panel: QWidget) -> None:
        panel.setWindowFlags(Qt.WindowType.Widget)
        panel.setMinimumSize(0, 0)
        self.voices_stack.addWidget(panel)
        self.voices_stack.setCurrentWidget(panel)
        self._voice_dirty = False
        self._voice_busy = False
        self.set_voice_editor_busy(False)
        self.show_voices()
        panel.show()

    def remove_narrator(self, panel: QWidget) -> None:
        self.voices_stack.removeWidget(panel)
        self.voices_stack.setCurrentIndex(0)
        self._voice_dirty = False
        self.set_voice_editor_busy(False)

    def set_voice_editor_busy(self, busy: bool) -> None:
        self._voice_busy = bool(busy)
        self.voice_edit_status.setText(
            "Voice editor is working - Show / cancel"
            if busy
            else "Voices: unsaved selection - Show"
        )
        self.voice_edit_status.setVisible(
            self.sections.currentWidget() is not self.voices_stack
            and (self._voice_busy or self._voice_dirty)
        )

    def set_voice_editor_dirty(self, dirty: bool) -> None:
        self._voice_dirty = bool(dirty)
        self.set_voice_editor_busy(self._voice_busy)

    def embed_preparation(self, panel: QWidget, *, show: bool = True) -> None:
        panel.setWindowFlags(Qt.WindowType.Widget)
        panel.setMinimumSize(0, 0)
        self.stories_stack.addWidget(panel)
        self.stories_stack.setCurrentWidget(panel)
        if show:
            self.show_stories()
        panel.show()

    def remove_preparation(self, panel: QWidget) -> None:
        self.stories_stack.removeWidget(panel)
        self.stories_stack.setCurrentIndex(0)

    def set_configuration(self, settings: AppSettings) -> None:
        self._onboarding_completed = settings.onboarding_completed
        self.character_browser.set_manifest(settings.voice_manifest)
        self.prepare_reading_button.setText(self._reading_setup_action())
        if not self._ready:
            self._set_action_reason(self._reading_setup_reason())
        self.focus_game_on_start.setVisible(
            sys.platform == "darwin" and settings.capture_mode == "window"
        )
        self.keep_running_on_close = settings.keep_running_on_close
        self.set_speech_identity(settings)
        self._report["Audio policy"] = reading_policy_label(settings)
        self._game_window_title = (
            settings.game_window_title if settings.capture_mode == "window" else None
        )
        self._set_game_window_selection(settings)
        self._set_capture_configuration(settings)
        self.set_auto_advance_configuration(settings)
        self._update_first_reading()

    def _set_game_window_selection(self, settings: AppSettings) -> None:
        self._capture_mode = settings.capture_mode
        title = self._game_window_title or ""
        was_blocked = self.game_window.blockSignals(True)
        screen_index = self.game_window.findData("screen")
        if screen_index < 0:
            self.game_window.addItem("Screen region", "screen")
            screen_index = self.game_window.count() - 1
        bound = self._bound_window()
        index = self.game_window.find_window(bound or title)
        if title and index < 0:
            index = self.game_window.findData(title, Qt.ItemDataRole.UserRole + 1)
            if index < 0:
                self.game_window.addItem(title, bound)
                index = self.game_window.count() - 1
                self.game_window.setItemData(index, title, Qt.ItemDataRole.UserRole + 1)
        if settings.capture_mode != "window":
            index = screen_index
        self.game_window.setCurrentIndex(index)
        self.game_window.setPlaceholderText("Select capture source")
        self.game_window.setToolTip(
            self.game_window.currentText() or self.game_window.placeholderText()
        )
        self.game_window.blockSignals(was_blocked)

    def _bound_window(self) -> WindowInfo | None:
        window = self._selected_window_provider()
        if (
            isinstance(window, WindowInfo)
            and window.title.strip().casefold()
            == (self._game_window_title or "").strip().casefold()
        ):
            return window
        return None

    def refresh_windows(self) -> None:
        message = ""
        try:
            windows = [
                window for window in self._window_provider() if window.title.strip()
            ]
        except (WindowCaptureError, OSError) as error:
            windows = []
            message = (
                f"Windows could not be listed: {error}. "
                "Grant capture permission, then open this list again."
            )
        if not windows and not message:
            message = (
                "No game windows found. Start the game, then open this list again."
            )
        was_blocked = self.game_window.blockSignals(True)
        self.game_window_model.clear()
        selected = -1
        if message:
            item = QStandardItem(message)
            item.setEnabled(False)
            self.game_window_model.appendRow(item)
        self.game_window.add_windows(windows)
        if self._game_window_title:
            bound = self._bound_window()
            selected = self.game_window.find_window(bound or self._game_window_title)
            if selected < 0:
                ambiguous = (
                    any(
                        window.title.strip().casefold()
                        == self._game_window_title.strip().casefold()
                        for window in windows
                    )
                    and bound is None
                )
                label = "choose a window" if ambiguous else "unavailable"
                item = QStandardItem(f"{self._game_window_title} ({label})")
                item.setEnabled(False)
                item.setData(self._game_window_title, Qt.ItemDataRole.UserRole + 1)
                message = message or (
                    "Several windows have this title. Select the one you want."
                    if ambiguous
                    else "Reopen the game and open this list again, or select another window."
                )
                selected = self.game_window_model.rowCount()
                self.game_window_model.appendRow(item)
        screen = QStandardItem("Screen region")
        screen.setData("screen", Qt.ItemDataRole.UserRole)
        if self._capture_mode != "window":
            selected = self.game_window_model.rowCount()
        self.game_window_model.appendRow(screen)
        self.game_window.setCurrentIndex(selected)
        self.game_window.blockSignals(was_blocked)
        self.game_window.setAccessibleDescription(
            message or "Type to filter running windows, or select Screen region."
        )
        self.game_window.setToolTip(self.game_window.accessibleDescription())

    def _request_game_window(self, index: int) -> None:
        window = self.game_window.itemData(index)
        item = self.game_window_model.item(index)
        if item is None or not item.isEnabled():
            return
        if window == "screen":
            self.screen_capture_requested.emit()
        elif isinstance(window, WindowInfo):
            self.game_window_requested.emit(window)

    def set_auto_advance_configuration(
        self, settings: AppSettings, *, busy: bool = False
    ) -> None:
        allowed, enabled, reason = auto_advance_control_state(
            settings.capture_mode,
            settings.live_sequence_mode,
            settings.auto_advance_enabled,
        )
        self.auto_advance_check.setText(auto_advance_label(settings.auto_advance_key))
        was_blocked = self.auto_advance_check.blockSignals(True)
        self.auto_advance_check.setChecked(settings.auto_advance_enabled)
        self.auto_advance_check.blockSignals(was_blocked)
        self.auto_advance_check.setEnabled(allowed and not busy)
        if not allowed:
            visible_reason = reason
        elif busy:
            visible_reason = "Reading controls are updating. Try again when ready."
        elif enabled:
            visible_reason = auto_advance_next_step(
                window_selected=bool(settings.game_window_title)
            )
        else:
            visible_reason = ""
        visible_reason = self.auto_advance_save_error or visible_reason
        self.auto_advance_reason.setText(visible_reason)
        self.auto_advance_reason.setVisible(bool(visible_reason))
        explanation = (
            visible_reason
            or reason
            or ("Change the key and delay in Settings > Playback and automation.")
        )
        self.auto_advance_check.setToolTip(explanation)
        self.auto_advance_check.setAccessibleDescription(explanation)

    def set_speech_identity(
        self, settings: AppSettings, narrator: str | CharacterVoice | None = None
    ) -> None:
        rows = speech_configuration_rows(settings, narrator=narrator)
        for value, (_, text) in zip(
            (self.speech_narrator, self.speech_engine, self.speech_model),
            rows,
            strict=True,
        ):
            value.setText(text)
        self._report["New speech narrator"] = rows[0][1]
        self._report["Speech engine"] = (
            engine_model_label(
                settings.speech_backend,
                settings.effective_tts_model,
                pocket_cloning=settings.speech_backend == "pocket-tts"
                and pocket_model_ready(settings.effective_tts_model),
            )
            + (
                f"\nConfigured model: {settings.effective_tts_model}"
                if settings.effective_tts_model
                else ""
            )
            + (
                f"\nNarrator: {narrator}"
                if narrator and str(narrator) != rows[0][1]
                else ""
            )
        )
        self.speech_configuration.setToolTip(reading_policy_label(settings))
        model = (
            SPEECH_MODEL_LABELS.get(settings.live_model_choice, rows[1][1])
            if settings.live_model_selected
            else "Choose model"
        )
        self.speech_settings_button.setText(
            self.speech_settings_button.fontMetrics().elidedText(
                model, Qt.TextElideMode.ElideRight, 130
            )
        )
        self._model_description = (
            f"{model} · {rows[2][1]}" if settings.live_model_selected else model
        )
        self._update_model_action()
        self.reading_voice.setText(
            f"Narrator · {rows[0][1]}" if settings.live_model_selected else ""
        )
        self._update_line_visibility()

    def _update_model_action(self) -> None:
        busy = self._runtime.active or self._runtime.transition
        loading = not self.loading_panel.isHidden() or self._runtime.loading_voice
        self.speech_settings_button.setEnabled(not busy and not loading)
        action = (
            "Wait for the speech engine to finish loading."
            if loading
            else "Stop reading to change the speech model."
            if busy
            else "Change the live reading model in Speech settings."
        )
        description = f"{self._model_description}\n{action}"
        self.speech_settings_button.setToolTip(description)
        self.speech_settings_button.setAccessibleDescription(description)

    def _set_capture_configuration(self, settings: AppSettings) -> None:
        capture = (
            settings.game_window_title or "No game window selected"
            if settings.capture_mode == "window"
            else "Screen region"
        )
        if self._report.get("Capture") != capture:
            self._clear_line_audio()
            self.set_recognition(None)
        self._report["Capture"] = capture
        sequence = {
            "off": "Matched from the screen",
            "shadow": "Shadow diagnostics",
            "audio-manual": "Canonical audio; manual advance",
            "audio-auto": "Canonical audio; guarded automatic advance",
        }.get(settings.live_sequence_mode, settings.live_sequence_mode)
        manifest = settings.generated_audio_manifest
        generated_audio = (
            "not configured"
            if not manifest
            else "available"
            if Path(manifest).expanduser().is_file()
            else "missing; open Settings"
        )
        sequence_audio = bool(
            is_live_sequence_audio_mode(settings.live_sequence_mode)
            and settings.live_sequence_plan
            and settings.story_index
        )
        self._sequence_controls_available = sequence_audio
        self.story_actions.setVisible(self._ready and sequence_audio)
        self.sequence_resync_button.setAccessibleDescription(
            "Choose the visible story event to anchor or recover sequence-first reading"
        )
        self._report["Configuration"] = (
            f"Prepared recordings: {generated_audio}\n"
            f"Story order: {sequence}\n"
            f"OCR: {settings.ocr_language}"
        )

    def set_sequence_status(self, status: LiveSequenceStatus) -> None:
        sequence_audio = is_live_sequence_audio_mode(status.mode)
        self._sequence_controls_available = (
            sequence_audio and status.state != "unavailable"
        )
        self.story_actions.setVisible(self._ready and self._sequence_controls_available)
        self.sequence_resync_button.setEnabled(
            self._ready and self._sequence_controls_available
        )
        self._sequence_issue = status.recovery_required or bool(
            status.reason
            and status.guidance
            and (not sequence_audio or status.state == "unavailable")
        )
        self._update_reading_issue()
        if not sequence_audio:
            for label in (
                "Cursor state",
                "Event / line",
                "Canonical dialogue",
                "Expected audio",
                "Actual audio",
                "OCR activity",
            ):
                self._report.pop(label, None)
            self.sequence_notice.setText(status.guidance if status.reason else "")
            self.sequence_notice.setVisible(bool(status.reason and status.guidance))
            self._sequence_expected_candidate_count = 0
            self.sequence_expected_button.setEnabled(False)
            self.sequence_expected_button.hide()
            self.story_title.setText("No story position yet")
            self.sequence_position.setText("Not located")
            self.story_context.hide()
            return
        state = status.state
        reason = status.reason
        self._report["Cursor state"] = state if not reason else f"{state} ({reason})"
        chapter = status.chapter
        sequence = status.sequence
        self.story_title.setText(
            status.story_title
            or (
                "Story title not recorded"
                if chapter is not None
                else "No story position yet"
            )
        )
        self.sequence_position.setText(
            "Not located"
            if chapter is None
            else f"Line {sequence if sequence is not None else '-'}"
        )
        self.story_context.setVisible(bool(status.story_title) or chapter is not None)
        event_id = status.event_id
        line_id = status.line_id
        self._report["Event / line"] = (
            f"Chapter {chapter}; {event_id or '-'} / {line_id or '-'}; "
            f"{status.next_event_count} next candidate(s)"
        )
        speaker = status.speaker
        text = status.text
        self._report["Canonical dialogue"] = (
            "-" if not text else f"{speaker or 'Narrator'}: {text}"
        )
        self._report["Expected audio"] = status.expected_audio_route
        self._report["Actual audio"] = status.actual_audio_route
        self._report["OCR activity"] = status.ocr_activity
        guidance = status.guidance
        recovery = status.recovery_required
        self.sequence_notice.setText(
            guidance
            or (
                "Story position needs attention. Set the visible story line."
                if recovery
                else ""
            )
        )
        self.sequence_notice.setVisible(
            recovery or bool(state == "unavailable" and reason and guidance)
        )
        candidate_count = status.expected_candidate_count
        self._sequence_expected_candidate_count = candidate_count
        self.sequence_expected_button.setVisible(
            candidate_count > 0 and self._sequence_controls_available
        )
        self.sequence_expected_button.setEnabled(candidate_count > 0 and self._ready)
        self.sequence_expected_button.setText(
            "Use expected next line"
            if candidate_count == 1
            else (
                "Choose next line..."
                if candidate_count > 1
                else "No expected next line"
            )
        )
        self.sequence_expected_button.setToolTip(
            "Advance only to a currently allowed sequence candidate; useful when "
            "two consecutive dialogue boxes look identical"
        )
        self.sequence_resync_button.setStyleSheet(
            "font-weight: 700;" if recovery else ""
        )
        self.sequence_resync_button.setToolTip(guidance)

    def _place_status(self, index: int) -> None:
        reading = index == 2
        layout = self._reading_status if reading else self._shell_status
        if layout.indexOf(self.status) < 0:
            layout.addWidget(self.status, 1)
            layout.addWidget(self.audio_setup_button)
            layout.addWidget(self.copy_status_button)
        progress = self._reading_progress if reading else self._shell_progress
        self.loading_message.setVisible(not reading)
        self.loading_panel.setMaximumWidth(96 if reading else self._loading_max_width)
        progress.addWidget(self.loading_panel)

    def _update_status_visibility(self, _index: int = -1) -> None:
        visible = bool(self.status.text()) and not (
            self.sections.currentIndex() == 2 and self._status_reading_detail
        )
        self.status.setVisible(visible)
        self.copy_status_button.setVisible(visible)

    def set_status(self, message: str, *, details: str | None = None) -> None:
        self.status.setToolTip(message if details is None else details)
        presentation = playback_status_label(message)
        self._status_reading_detail = (
            message in READING_STATE_MESSAGES
            or message.startswith("OCR uncertain:")
            or (message.startswith("Audio source for ") and presentation != message)
        )
        summary = " ".join(presentation.split())
        self.status.setText(
            summary
            if len(summary) <= 240
            else summary[:240] + "… Copy status for the full message."
        )
        self._update_status_visibility()

    def set_dialogue(self, speaker: str | None, text: str | None) -> None:
        text = text or ""
        changed = (speaker, text) != (self._dialogue_speaker, self._dialogue_text)
        if changed:
            self._clear_line_audio()
        self._dialogue_speaker = speaker
        self._dialogue_text = text
        self.speaker.setText(speaker or "Narrator")
        self.speaker_portrait.set_speaker(self.speaker.text())
        self._update_dialogue_title()
        self._update_first_reading()

    def set_recent_dialogue(self, entries: Sequence[DialogueHistoryEntry]) -> None:
        recent = tuple(entries[-3:])
        if recent == self._recent_entries:
            return
        panel = self.recent_dialogue
        scroll = panel.verticalScrollBar()
        anchor = None
        if panel.isVisible() and scroll.value() < scroll.maximum():
            # Each paragraph represents one spoken utterance. Keep the first
            # surviving one at its old viewport offset, even for repeated text.
            first = panel.cursorForPosition(QPoint(0, 0)).blockNumber()
            positions = {entry.id: i for i, entry in enumerate(recent)}
            for index in range(first, len(self._recent_entries)):
                entry_id = self._recent_entries[index].id
                if entry_id in positions:
                    anchor = positions[entry_id], self._recent_top(index)
                    break
        self._recent_entries = recent
        self._update_first_reading()
        self._update_recent_visibility()
        self.recent_dialogue.setHtml(
            "".join(
                f'<p style="margin: 8px 0"><b>{escape(entry.character)}</b>'
                f"<br>{escape(entry.text)}</p>"
                for entry in recent
            )
        )
        if anchor is None:
            self._follow_recent()
        else:
            index, top = anchor
            scroll.setValue(scroll.value() + self._recent_top(index) - top)

    def _recent_top(self, index: int) -> int:
        block = self.recent_dialogue.document().findBlockByNumber(index)
        return self.recent_dialogue.cursorRect(QTextCursor(block)).top()

    def _follow_recent(self) -> None:
        scroll = self.recent_dialogue.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def _update_latest_button(self) -> None:
        scroll = self.recent_dialogue.verticalScrollBar()
        self.recent_latest.setVisible(
            not self.recent_dialogue.isHidden() and scroll.value() < scroll.maximum()
        )

    def _update_recent_visibility(self) -> None:
        # Reserve the column before the first spoken line arrives.
        available = self._live or bool(self._recent_entries)
        self.recent_toggle.setVisible(available)
        if self._separate_history and not available:
            self.recent_toggle.setChecked(False)
        visible = available and self.recent_toggle.isChecked()
        opening = visible and self.recent_dialogue.isHidden()
        self.recent_dialogue.setVisible(visible)
        if opening:
            QTimer.singleShot(0, self, self._follow_recent)
        if self._separate_history:
            icon = "chevron-left" if visible else "list"
            hint = (
                "Return to the line being read"
                if visible
                else "View the previous three lines here"
            )
        else:
            icon = "panel-right-active" if visible else "panel-right"
            hint = (
                "Hide the right panel"
                if visible
                else "Show the previous three lines on the right"
            )
        toggle = self.recent_toggle
        set_action_icon(toggle, icon)
        toggle.setText(
            "Current line" if self._separate_history and visible else "Recent lines"
        )
        toggle.setAccessibleName(toggle.text())
        toggle.setAccessibleDescription(hint)
        toggle.setToolTip(hint)
        self._update_latest_button()
        self._update_line_visibility()

    def _update_line_visibility(self) -> None:
        show_line = not self._separate_history or self.recent_dialogue.isHidden()
        placeholder = self.reading_hint.text() or (
            not self.reading_voice.isHidden() and self.reading_voice.text()
        )
        self.empty_line.setVisible(
            not self._first_reading_visible
            and show_line
            and not self._dialogue_text
            and bool(placeholder)
        )
        self.dialogue_card.setVisible(show_line and bool(self._dialogue_text))

    def _clear_line_audio(self) -> None:
        self.dialogue_info_button.setChecked(False)
        self.dialogue_info_button.hide()
        self.line_audio_summary.hide()
        self.current_audio.hide()
        self.voice.clear()
        self.audio_source.clear()
        self.audio_engine.clear()
        self.audio_model.clear()
        self._report.pop("Playback", None)

    def _set_line_audio(self, state: RuntimeControlState) -> None:
        if not (state.speaking_text or state.speaking_character or state.audio_source):
            return

        def normalize(text: str) -> str:
            return " ".join(text.replace("’", "'").replace("‘", "'").split()).casefold()

        line = normalize(self._dialogue_text)
        spoken = normalize(state.speaking_text)
        speaker = normalize(self._dialogue_speaker or "Narrator")
        if (
            not line
            or not spoken
            or f" {spoken} " not in f" {line} "
            or speaker != normalize(state.speaking_character or "Narrator")
            or not state.audio_source
            or state.audio_source == "Not selected"
        ):
            self._clear_line_audio()
            return
        details = playback_details(
            state.audio_source, state.playback_voice or "Not resolved yet"
        )
        self.voice.setText(details.voice)
        self.audio_source.setText(details.source)
        self.audio_engine.setText(details.engine or "")
        self.audio_model.setText(details.model or "")
        self.current_audio_form.setRowVisible(self.audio_engine, bool(details.engine))
        self.current_audio_form.setRowVisible(self.audio_model, bool(details.model))
        self._report["Playback"] = (
            f"Reported voice: {state.playback_voice}\n"
            if state.playback_voice and state.playback_voice != details.voice
            else ""
        ) + state.audio_source
        self.line_audio_summary.show()
        self.dialogue_info_button.show()
        self._set_current_audio_expanded(self.dialogue_info_button.isChecked())

    def _set_current_audio_expanded(self, expanded: bool) -> None:
        self.current_audio.setVisible(expanded and bool(self._report.get("Playback")))
        name = "Hide" if expanded else "Show"
        self.dialogue_info_button.setAccessibleName(
            f"{name} voice and audio for this line"
        )

    def set_recognition(self, text: str | None, *, uncertain: bool = False) -> None:
        self._recognition_text = text
        self._recognition_uncertain = uncertain and text is not None
        if self.recognition.toPlainText() != (text or ""):
            self.recognition.setPlainText(text or "")
        problem = (
            text is not None
            and (uncertain or not text.strip())
            and self._recognition_allowed
            and self.loading_panel.isHidden()
        )
        if not problem:
            self._reset_recognition_warning()
        else:
            self._recognition_attempts += 1
            if self._recognition_attempts == 1:
                self._recognition_timer.start()
        description = "Recognition is uncertain." if self._recognition_uncertain else ""
        if text == "":
            description = (
                description + " " + self.recognition.placeholderText()
            ).strip()
        self.recognition.setAccessibleDescription(description)
        self.recognition_note.setText(
            "No text found. Check the reading areas if text is visible in the game."
            if text is not None and not text.strip()
            else "The text is unclear. Check that the reading areas cover it."
        )
        self._update_reading_issue()

    def _reset_recognition_warning(self) -> None:
        self._recognition_timer.stop()
        self._recognition_attempts = 0
        self._recognition_persistent = False

    def _recognition_timeout(self) -> None:
        if self._recognition_attempts:
            self._recognition_persistent = True
        self._update_reading_issue()

    def _update_reading_issue(self) -> None:
        self.recognition_area.setVisible(
            self._recognition_allowed
            and self.loading_panel.isHidden()
            and self._recognition_persistent
            and self._recognition_attempts > 1
            and not self._sequence_issue
        )

    def _update_dialogue_title(self) -> None:
        if self.dialogue.toPlainText() != self._dialogue_text:
            self.dialogue.setPlainText(self._dialogue_text)
        self._update_line_visibility()
        self.dialogue_card.setTitle(
            "Current line"
            if self._dialogue_current or not self._dialogue_text
            else "Last detected line"
        )

    def set_loading(self, loading: bool) -> None:
        changed = loading == self.loading_panel.isHidden()
        self.loading_panel.setVisible(loading)
        if loading:
            self._reset_recognition_warning()
        self._update_reading_issue()
        self.prepare_reading_button.setEnabled(not loading)
        for button in self.loading_blocked_buttons:
            button.setEnabled(not loading)
        self.character_browser.setEnabled(not loading)
        if changed:
            self.set_runtime_controls(self._runtime)

    def set_ready(self, ready: bool, *, reason: str | None = None) -> None:
        self.set_runtime_controls(
            RuntimeControlState(
                ready=bool(ready),
                unavailable_reason=reason,
            )
        )

    def show_manual_focus_hint(self) -> None:
        if self._runtime.waiting_for_game:
            self._manual_focus = True
            self.set_runtime_controls(self._runtime)

    def set_runtime_controls(self, state: RuntimeControlState) -> None:
        self._runtime = state
        self._update_model_action()
        self._set_line_audio(state)
        self.reading_notice.setText(state.reading_notice)
        self.reading_notice.setVisible(bool(state.reading_notice))
        self._recognition_allowed = (
            state.ready
            and state.live
            and not (
                state.paused
                or state.speaking
                or state.queued
                or state.starting
                or state.transition
                or state.waiting_for_game
                or state.window_hint
                or not state.output_available
            )
        )
        if not self._recognition_allowed:
            self._reset_recognition_warning()
        self._update_reading_issue()
        self._ready = state.ready
        self._can_initialize = state.can_initialize
        self._unavailable_reason = state.unavailable_reason
        self._window_hint = state.window_hint
        self._needs_readiness_check = state.needs_readiness_check
        announcing = state.speaking and state.audio_source == "Speaker announcement"
        self._dialogue_current = (state.speaking or state.paused) and not announcing
        self._update_dialogue_title()
        loading = not self.loading_panel.isHidden() or state.loading_voice
        if not state.waiting_for_game:
            self._manual_focus = False
        status = reading_status(
            state,
            loading=loading,
            can_show_game=self.focus_game_on_start.isVisible()
            and not self._manual_focus,
            speaker=self._dialogue_speaker,
        )
        self.show_game_button.setVisible(status.show_game)
        self._set_speaking(status.speaking)
        inline = status.show_game or loading
        self.reading_state.setWordWrap(not inline)
        self.reading_state.setSizePolicy(
            QSizePolicy.Policy.Maximum if inline else QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.reading_state.setText(status.title)
        needs_setup = not loading and not (
            state.ready or state.can_initialize or state.active or state.transition
        )
        self.focus_game_on_start.setEnabled(
            not state.active and not state.transition and not loading
        )
        self.prepare_reading_button.setVisible(needs_setup)
        self.prepare_reading_button.setText(self._reading_setup_action())
        self.live_button.setVisible(not needs_setup)
        self.pause_button.setVisible(
            (state.active or state.output_interrupted) and not state.transition
        )
        self.read_button.setVisible(state.can_read)
        hint = "" if state.reading_notice else status.hint
        self.reading_hint.setText(hint)
        self.reading_hint.setVisible(bool(hint))
        self.reading_voice.setVisible(not needs_setup and not loading)
        self._update_line_visibility()
        self.story_actions.setVisible(state.ready and self._sequence_controls_available)
        self.sequence_resync_button.setEnabled(
            state.ready and self._sequence_controls_available
        )
        self.sequence_expected_button.setEnabled(
            state.ready and self._sequence_expected_candidate_count > 0
        )
        if loading:
            self._set_action_reason(
                "Reading controls unlock automatically when the speech engine "
                "finishes loading."
            )
        elif state.ready:
            self._set_action_reason(
                "Ready. Start reading, or read the current line once."
            )
        else:
            self._set_action_reason(self._reading_setup_reason())
        _apply_reading_capabilities(
            state,
            read_button=self.read_button,
            live_button=self.live_button,
            pause_button=self.pause_button,
        )
        if loading and not state.active and not state.transition:
            self.live_button.setAccessibleName("Loading voice")
            self.live_button.setText("Loading voice")
            self.live_button.setEnabled(False)
        self.live_button.setDefault(state.ready or state.active or state.can_initialize)
        self._update_first_reading()

    def _update_first_reading(self) -> None:
        state = self._runtime
        self._first_reading_visible = not (
            self._onboarding_completed
            or self._live
            or state.ready
            or state.can_initialize
            or state.active
            or state.transition
            or state.loading_voice
            or not self.loading_panel.isHidden()
            or not state.output_available
            or state.output_interrupted
            or state.window_hint
            or state.unavailable_reason
            or state.needs_readiness_check
            or state.reading_notice
            or state.waiting_for_game
            or state.finding_current_line
            or self._dialogue_text
            or self._recent_entries
        )
        self.first_reading_card.setVisible(self._first_reading_visible)
        for widget in (
            self.capture_toolbar,
            self.reading_status_bar,
            self.reading_controls,
        ):
            widget.setVisible(not self._first_reading_visible)
        self.first_reading_button.setDefault(self._first_reading_visible)
        self.prepare_reading_button.setDefault(
            not self._first_reading_visible
            and not state.ready
            and not state.active
            and not state.can_initialize
        )
        self._update_line_visibility()

    def _reading_setup_action(self) -> str:
        if self._needs_readiness_check:
            return "Check readiness"
        return "Set up and start"

    def _request_reading_setup(self) -> None:
        if self._needs_readiness_check:
            self.readiness_requested.emit()
        else:
            self.reading_setup_requested.emit()

    def _reading_setup_reason(self) -> str:
        return self._unavailable_reason or (
            _INITIALIZE_READING_REASON if self._can_initialize else ""
        )

    def _set_action_reason(self, message: str) -> None:
        self.action_notice.show_message(
            message,
            QStyle.StandardPixmap.SP_MessageBoxCritical
            if self._needs_readiness_check
            else QStyle.StandardPixmap.SP_MessageBoxWarning,
            visible=(
                not self._ready
                and not self._window_hint
                and not self._can_initialize
                and self.loading_panel.isHidden()
            ),
        )
        if self._ready:
            return
        description = message or _READING_SETUP_REQUIRED
        for button in (
            self.read_button,
            self.live_button,
            self.sequence_resync_button,
            self.sequence_expected_button,
        ):
            button.setToolTip(description)

    def set_live(self, running: bool) -> None:
        if running and not self._live:
            self._clear_line_audio()
        if self._live and not running:
            self.set_recognition(None)
            self._recognition_allowed = False
        self._live = bool(running)
        self._update_recent_visibility()
        if running:
            self.show_reading()
        self._update_dialogue_title()
        _set_live_button_presentation(self.live_button, running)
        self._update_first_reading()
        if self._ready:
            self._set_action_reason(
                "Reading is active; Stop reading ends speech immediately."
                if running
                else "Ready: start reading in the game, or read the current line once."
            )

    def set_diagnostic(self, snapshot: DiagnosticSnapshot) -> None:
        self._report["Latest diagnostic audio"] = snapshot.audio_source
        self._report["Latest diagnostic voice"] = snapshot.voice
        self._report["OCR confidence"] = f"{snapshot.confidence:.1f}%"
        parts: list[str] = []
        if snapshot.capture_ms is not None:
            parts.append(f"capture {snapshot.capture_ms:.0f} ms")
        if snapshot.ocr_ms is not None:
            parts.append(f"OCR {snapshot.ocr_ms:.0f} ms")
        if snapshot.synthesis_ms is not None:
            parts.append(f"speech {snapshot.synthesis_ms:.0f} ms")
        if snapshot.last_first_audio_ms is not None:
            parts.append(f"first audio {snapshot.last_first_audio_ms:.0f} ms")
        if snapshot.speech_queue_depth:
            parts.append(f"queue {snapshot.speech_queue_depth}")
        self._report["Latest latency"] = ", ".join(parts) or "-"

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.keep_running_on_close and not self._quitting:
            event.ignore()
            self.hide()
            self.hidden_to_background.emit()
            return
        if not self._quitting:
            self._quitting = True
            self.quit_requested.emit()
        super().closeEvent(event)


class CompactController(QWidget):
    """Small floating controller that can accompany a fullscreen game."""

    read_requested = Signal()
    live_requested = Signal()
    pause_requested = Signal()
    full_requested = Signal()
    sequence_expected_requested = Signal()

    def __init__(
        self, parent: QWidget | None = None, *, platform: str | None = None
    ) -> None:
        super().__init__(parent)
        self._configure_window(platform)
        self._build_status_labels()
        self._build_buttons()
        self._build_layout()
        self._size_for_font()
        self.resize(self.minimumWidth(), self.height())
        self.set_ready(False)

    def _configure_window(self, platform: str | None) -> None:
        platform = sys.platform if platform is None else platform
        self._state = RuntimeControlState()
        self._warning = ""
        self._sequence_notice = ""
        self._sequence_expected_candidate_count = 0
        self._last_speaker = ""
        self._last_text = ""
        self.setWindowTitle("VNTTS Reading")
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        if platform == "darwin":
            # Keep the panel visible when the game takes focus.
            self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def _build_status_labels(self) -> None:
        self.message_focus_frame = QFocusFrame(self)
        self.mode = QLabel()
        mode_font = QFont()
        mode_font.setBold(True)
        self.mode.setFont(mode_font)
        self.mode.setAccessibleName("Reading state")
        self.indicator = QFrame()
        self.indicator.setProperty("readingDot", True)
        self.indicator.setFixedSize(8, 8)
        self.placeholder = QLabel()
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.last_line = QLabel("Last line")
        self.last_line.hide()
        self.speaker = self._message_field("Speaker", lines=2)
        self.speaker.setProperty("speaker", True)
        self.speaker.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.speaker.document().documentLayout().documentSizeChanged.connect(
            self._align_speaker
        )
        self.dialogue = self._message_field("Spoken line", lines=3)
        self.speaker.hide()
        self.dialogue.hide()
        self.action_reason = self._message_field("Reading notice", lines=2)
        self.action_reason.hide()

    def _message_field(self, name: str, *, lines: int) -> QPlainTextEdit:
        field = QPlainTextEdit(readOnly=True, tabChangesFocus=True)
        field.setAccessibleName(name)
        field.setProperty("visible_lines", lines)
        field.setFrameShape(QFrame.Shape.NoFrame)
        field.viewport().setAutoFillBackground(False)
        field.setProperty("reading", True)
        field.document().setDocumentMargin(1)
        field.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        field.installEventFilter(self)
        return field

    def _align_speaker(self) -> None:
        # Centre a short name beside the portrait. Wrapped names use both lines.
        lines = self.speaker.document().lineCount()
        top = 0 if lines > 1 else self.speaker.fontMetrics().lineSpacing() // 2
        if self.speaker.viewportMargins().top() != top:
            self.speaker.setViewportMargins(0, top, 0, 0)
        self.speaker.setToolTip(
            self.speaker.toPlainText()
            if lines > self.speaker.property("visible_lines")
            else ""
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if isinstance(watched, QPlainTextEdit):
            if event.type() == QEvent.Type.FocusIn:
                self.message_focus_frame.setWidget(watched)
                self.message_focus_frame.show()
            elif event.type() == QEvent.Type.FocusOut:
                self.message_focus_frame.hide()
        return super().eventFilter(watched, event)

    def _build_buttons(self) -> None:
        self.live_button = QPushButton("Start")
        self.live_button.setProperty("mainAction", True)
        set_action_icon(self.live_button, "play")
        self.pause_button = QPushButton()
        set_action_icon(self.pause_button, "pause")
        self.read_button = FlatButton("Read once")
        set_action_icon(self.read_button, "volume-2")
        self.sequence_expected_button = FlatButton("Use next line")
        set_action_icon(self.sequence_expected_button, "skip-forward")
        self.sequence_expected_button.hide()
        self.full_button = QPushButton()
        set_action_icon(self.full_button, "expand")
        self.full_button.setAccessibleName("Open Reading")
        self.full_button.setToolTip("Open Reading")
        self.full_button.setAccessibleDescription(
            "Open Reading to choose the game window, change settings or recover reading."
        )
        for button in (
            self.read_button,
            self.live_button,
            self.pause_button,
            self.sequence_expected_button,
            self.full_button,
        ):
            if button in (self.live_button, self.pause_button, self.full_button):
                button.setProperty("iconOnly", True)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.read_button.clicked.connect(self.read_requested.emit)
        self.live_button.clicked.connect(self.live_requested.emit)
        self.pause_button.clicked.connect(self.pause_requested.emit)
        self.sequence_expected_button.clicked.connect(
            self.sequence_expected_requested.emit
        )
        self.full_button.clicked.connect(self.full_requested.emit)

    def _build_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 0, 0)
        header.setSpacing(6)
        header.addWidget(self.indicator)
        header.addWidget(self.mode, 1)
        header.addWidget(self.read_button)
        header.addWidget(self.live_button)
        header.addWidget(self.pause_button)
        header.addWidget(self.full_button)
        layout.addLayout(header)

        self.card = QFrame()
        self.card.setProperty("readingPlaceholder", True)
        body = QVBoxLayout(self.card)
        body.setContentsMargins(10, 6, 10, 6)
        body.setSpacing(4)
        speaker_row = QHBoxLayout()
        speaker_row.setSpacing(8)
        self.speaker_portrait = SpeakerPortrait(28)
        speaker_row.addWidget(self.speaker_portrait)
        speaker_row.addWidget(self.speaker, 1)
        speaker_row.addWidget(self.last_line)
        speaker_row.addWidget(self.sequence_expected_button)
        body.addLayout(speaker_row)
        body.addWidget(self.dialogue, 1)
        body.addWidget(self.placeholder, 1)
        body.addWidget(self.action_reason)
        layout.addWidget(self.card)
        self.setTabOrder(self.live_button, self.pause_button)
        self.setTabOrder(self.pause_button, self.full_button)
        self.setTabOrder(self.full_button, self.read_button)
        self.setTabOrder(self.read_button, self.speaker)
        self.setTabOrder(self.speaker, self.dialogue)
        self.setTabOrder(self.dialogue, self.action_reason)
        self.setTabOrder(self.action_reason, self.sequence_expected_button)

    def set_sequence_status(self, status: LiveSequenceStatus) -> None:
        manual = (
            is_live_sequence_audio_mode(status.mode) and status.state != "unavailable"
        )
        count = status.expected_candidate_count if manual else 0
        self._sequence_expected_candidate_count = count
        self.sequence_expected_button.setVisible(count > 0)
        self.sequence_expected_button.setText(
            "Use next line" if count == 1 else "Choose line..."
        )
        self.sequence_expected_button.setAccessibleDescription(
            "Use the expected next indexed line."
            if count == 1
            else "Choose the indexed line currently on screen."
        )
        self._sequence_notice = (
            "Choose the line on screen."
            if manual and status.recovery_required and count
            else "Open Reading to find the current line."
            if manual and status.recovery_required
            else status.guidance
            if status.reason and status.guidance
            else ""
        )
        self._update_notice()
        self._update_sequence_action()

    def _update_sequence_action(self) -> None:
        self.sequence_expected_button.setEnabled(
            self._state.ready
            and self._state.transition is None
            and not self._state.starting
            and self._sequence_expected_candidate_count > 0
        )
        self.sequence_expected_button.setToolTip(
            self.sequence_expected_button.accessibleDescription()
            if self.sequence_expected_button.isEnabled()
            else self._state.reason_for("read")
        )

    def show_for_game(self, geometry: WindowGeometry | None = None) -> None:
        screen = None
        if geometry is not None:
            center = QPoint(
                geometry.left + geometry.width // 2,
                geometry.top + geometry.height // 2,
            )
            screen = QApplication.screenAt(center)
        screen = screen or self.screen() or QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()
            right = (
                min(geometry.left + geometry.width, available.right() + 1)
                if geometry is not None
                else available.right() + 1
            )
            top = (
                max(geometry.top, available.top())
                if geometry is not None
                else available.top()
            )
            x = max(available.left(), right - self.width() - 12)
            y = min(max(available.top(), top + 12), available.bottom() - self.height())
            self.move(x, y)
        self.show()
        QTimer.singleShot(0, self, self._finish_show)

    def _finish_show(self) -> None:
        configure_floating_window(self)
        # Cocoa already floats the panel above the game. Raising it takes keyboard focus.
        if QApplication.platformName() != "cocoa":
            self.raise_()

    def set_warning(self, message: str) -> None:
        self._warning = message
        self._update_notice()

    def clear_warning(self, expected: str) -> None:
        if self._warning == expected:
            self.set_warning("")

    def reset_session(self, *, preserve_sequence: bool = False) -> None:
        self._last_speaker = ""
        self._last_text = ""
        self._warning = ""
        if not preserve_sequence:
            self._sequence_notice = ""
            self._sequence_expected_candidate_count = 0
            self.sequence_expected_button.hide()
        self.speaker.clear()
        self.speaker.setAccessibleDescription("")
        self.speaker_portrait.set_speaker("")
        self.dialogue.clear()
        self.speaker.hide()
        self.dialogue.hide()
        self.last_line.hide()
        self._update_notice()

    def set_ready(self, ready: bool, *, reason: str | None = None) -> None:
        self.set_runtime_controls(
            RuntimeControlState(ready=bool(ready), unavailable_reason=reason)
        )

    def _update_notice(self) -> None:
        status = reading_status(self._state)
        self.mode.setText(status.compact_title)
        set_style_flag(self.mode, "speaking", status.speaking)
        set_style_flag(self.indicator, "speaking", status.speaking)
        text = (
            status.compact_hint
            or self._warning
            or self._state.reading_notice
            or self._sequence_notice
        )
        if self.action_reason.toPlainText() != text:
            self.action_reason.setPlainText(text)
        warning = bool(text and text == self._warning)
        if self.action_reason.font().bold() != warning:
            font = QFont()
            font.setBold(warning)
            self.action_reason.setFont(font)
        self.action_reason.setVisible(bool(text))
        self.placeholder.setVisible(not self._last_text and not text)
        if not self.placeholder.isHidden():
            self.placeholder.setText(
                status.hint or "The next spoken line will appear here."
            )

    def set_runtime_controls(self, state: RuntimeControlState) -> None:
        self._state = state
        _apply_reading_capabilities(
            state,
            read_button=self.read_button,
            live_button=self.live_button,
            pause_button=self.pause_button,
            icon_only=True,
        )
        self.live_button.setDefault(False)
        self.live_button.setAutoDefault(False)
        self.read_button.setVisible(state.can_read)
        self._update_sequence_action()
        if state.speaking_text:
            self._last_speaker = state.speaking_character or "Narrator"
            self._last_text = state.speaking_text
        has_line = bool(self._last_text)
        current = state.speaking or state.output_interrupted
        self.speaker.setVisible(has_line)
        self.speaker_portrait.set_speaker(self._last_speaker)
        self.dialogue.setVisible(has_line)
        self.last_line.setVisible(has_line and not current)
        if self.speaker.toPlainText() != self._last_speaker:
            self.speaker.setPlainText(self._last_speaker)
            self.speaker.setAccessibleDescription(self._last_speaker)
        if self.dialogue.toPlainText() != self._last_text:
            self.dialogue.setPlainText(self._last_text)
        for field in (self.speaker, self.dialogue):
            set_style_flag(field, "previousLine", has_line and not current)
        self._update_notice()

    def changeEvent(self, event: QEvent) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, "card"):
            self._size_for_font()

    def _size_for_font(self) -> None:
        # Keep the game visible around a stable panel, including between lines.
        side = max(self.fontMetrics().lineSpacing() + 16, 32)
        for button in (self.live_button, self.pause_button, self.full_button):
            button.setFixedSize(side, side)
        speaker_font = QFont(self.font())
        speaker_font.setBold(True)
        self.speaker.setFont(speaker_font)
        dialogue_font = QFont(self.font())
        if dialogue_font.pointSizeF() > 0:
            dialogue_font.setPointSizeF(dialogue_font.pointSizeF() * 1.12)
        self.dialogue.setFont(dialogue_font)

        def field_height(field: QPlainTextEdit, lines: int | None = None) -> int:
            font = self.font() if field is self.action_reason else field.font()
            line_height = ceil(QFontMetricsF(font, field).lineSpacing())
            visible = lines or int(field.property("visible_lines"))
            return line_height * visible + 6

        self.speaker.setFixedHeight(field_height(self.speaker))
        self._align_speaker()
        self.action_reason.setFixedHeight(field_height(self.action_reason))
        self.dialogue.setMinimumHeight(field_height(self.dialogue, 1))
        self.setMinimumWidth(max(420, self.fontMetrics().averageCharWidth() * 52))
        # A notice uses the lower lines of the card. Only the text viewport
        # shrinks, so its first line and the controls keep their positions.
        body = self.card.layout()
        layout = self.layout()
        assert body is not None and layout is not None
        text_height = max(
            field_height(self.dialogue),
            self.dialogue.minimumHeight()
            + self.action_reason.height()
            + body.spacing(),
        )
        margins = body.contentsMargins()
        self.card.setFixedHeight(
            margins.top()
            + margins.bottom()
            + 2
            + body.spacing()
            + max(self.speaker.height(), self.speaker_portrait.height())
            + text_height
        )
        margins = layout.contentsMargins()
        self.setFixedHeight(
            margins.top()
            + margins.bottom()
            + side
            + layout.spacing()
            + self.card.height()
        )


def configure_floating_window(window: QWidget, *, platform: str | None = None) -> bool:
    """Keep compact controls usable in fullscreen and out of system capture."""
    platform = sys.platform if platform is None else platform
    try:
        native_id = int(window.winId())
        if platform == "darwin":
            if QApplication.platformName() != "cocoa":
                return False
            import AppKit
            import objc

            native_view = objc.objc_object(c_void_p=native_id)
            native_window = native_view.window()
            behavior = native_window.collectionBehavior()
            behavior &= ~AppKit.NSWindowCollectionBehaviorMoveToActiveSpace
            behavior &= ~AppKit.NSWindowCollectionBehaviorFullScreenPrimary
            behavior |= AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            behavior |= AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            native_window.setCollectionBehavior_(behavior)
            native_window.setLevel_(AppKit.NSFloatingWindowLevel)
            native_window.setSharingType_(
                AppKit.NSWindowSharingReadOnly
                if os.environ.get("VNTTS_ALLOW_SCREEN_CAPTURE") == "1"
                else AppKit.NSWindowSharingNone
            )
            return True
        if platform == "win32":
            if sys.platform != "win32":
                return False
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            affinity = getattr(user32, "SetWindowDisplayAffinity", None)
            if affinity is None:
                return False
            affinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            affinity.restype = ctypes.c_bool
            # Windows 10 2004+: omit the controller from screenshots/capture.
            return bool(affinity(ctypes.c_void_p(native_id), 0x11))
    except Exception:
        return False
    return False
