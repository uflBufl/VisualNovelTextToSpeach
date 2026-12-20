"""Role/source host for the shared character voice editor."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from vntts.games.reverse1999.voice_inventory import GameVoiceReferenceSession

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QSize,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QHideEvent,
    QIcon,
    QKeyEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QBoxLayout,
    QDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)
from vntts_artifacts.voice_manifest import write_voice_manifest

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.audio.ui.player import QtPcmPlayer
from vntts.document_identity import sha256_file
from vntts.game_audio_decoder import (
    DecoderSetupRequired,
    confirm_decoder_setup,
    find_game_decoder,
)
from vntts.game_narrator import (
    bind_voice_library_selection,
    game_character_inventory_plan,
    game_character_preview_plan,
    imported_character_preview_plan,
    merge_voice_plans,
    narrator_preview_plan,
)
from vntts.games import GameContentImportError
from vntts.games.reverse1999.importer import Reverse1999GameImporter
from vntts.games.reverse1999.voices import LiveGameVoiceReferences
from vntts.inline_notice import InlineNotice
from vntts.model_download_ui import ModelSetup
from vntts.pregeneration.jobs.voices import (
    Cancellation,
    VoiceCatalog,
    VoiceGroup,
    VoicePlan,
    pregeneration_narrator_source_id,
    voice_catalog_for_manifest,
)
from vntts.pregeneration.playback.audition import (
    COMPARISON_PREVIEW_TEXT,
    VoiceAuditionPreviewService,
)
from vntts.pregeneration.playback.coordinator import (
    VoiceAuditionCoordinator,
    VoiceAuditionSession,
)
from vntts.pregeneration.ui.audition import (
    RecordingIdentity,
    VoiceAuditionPanel,
    VoiceAuditionUIError,
)
from vntts.reference_transcripts import (
    TRANSCRIPT_BACKENDS,
    resolve_candidate_transcript,
)
from vntts.role_portrait import role_portrait, role_portraits
from vntts.section_button import FlatButton
from vntts.settings import AppSettings
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.presentation import engine_model_label, speech_model_label
from vntts.speech.ui.pocket_setup import PocketSetupControl
from vntts.speech.voice_candidate import PregenerationVoiceError, VoiceCandidate
from vntts.theme import section_divider
from vntts.tts_benchmark import create_backend
from vntts.ui_text import make_text_copyable
from vntts.voice_library import (
    VoiceBinding,
    VoiceBindingDraft,
    VoiceLibrary,
    voice_binding_matches_references,
    voice_binding_original_references,
    voice_binding_original_source_id,
)
from vntts.voice_roles import (
    CharacterEntry,
    VoiceMode,
    available_roles,
    character_names,
)
from vntts.voices import (
    CharacterVoice,
    CharacterVoiceRegistry,
    application_voice_library,
    built_in_speaker_label,
    built_in_speakers,
    compatible_voice_binding,
    default_voice_choice_id,
    find_default_voice_manifest,
    is_narrator,
    normalize_character_name,
    read_voice_reference_bytes,
    recorded_library_voice,
    registry_with_voice_library,
    remember_voice_binding,
    voice_binding_label,
    voice_binding_source_id,
    voice_source_label,
)

Binder = Callable[..., AppSettings]
CurrentVoice = tuple[VoicePlan, str, tuple[tuple[str, VoiceBinding | None], ...]]
VoiceSourceChoice = tuple[str, str | None]
VoiceDraftContext = tuple[str, VoiceSourceChoice]
logger = logging.getLogger(__name__)
_SAVE_HINT = "Reading skips old voice clips until you regenerate them."


class _VoiceResults(QStackedWidget):
    """Keep the popup still during searches and leave space for its actions."""

    def __init__(self, choices: QListWidget, empty: QLabel) -> None:
        super().__init__()
        self.addWidget(choices)
        self.addWidget(empty)
        self.choices = choices

    def sizeHint(self) -> QSize:
        hint = super().sizeHint()
        row = max(self.choices.sizeHintForRow(0), self.fontMetrics().height() + 16)
        hint.setHeight(5 * row + 2 * self.choices.frameWidth())
        return hint


class GameNarratorDialog(QDialog):
    decoderProgress = Signal(str)
    playbackProgress = Signal(str)
    decoderSetupRequested = Signal(object)
    settingsChanged = Signal(bool)
    busyChanged = Signal(bool)
    listening_comparison: QWidget

    def _build_editor_layout(self) -> None:
        self.editor_body = QWidget()
        editor_layout = QVBoxLayout(self.editor_body)
        editor_layout.setContentsMargins(0, 0, 0, 0)
        editor_layout.setSpacing(8)
        heading = QHBoxLayout()
        heading.setSpacing(12)
        heading.addWidget(QLabel("Character"))
        heading.addWidget(self.role_heading)
        heading.addStretch()
        heading.addWidget(QLabel("Voice"))
        heading.addWidget(self.voice_heading)
        editor_layout.addLayout(heading)
        editor_layout.addWidget(self.listening_comparison)
        editor_layout.addWidget(self.pocket_setup)
        editor_layout.addWidget(self.voice_panel.reference_browser)
        recordings = QHBoxLayout()
        recordings.setSpacing(12)
        recordings.addWidget(self.voice_panel.recording_results, 3)
        recordings.addWidget(self.content_scroll, 2)
        editor_layout.addLayout(recordings, 1)
        editor_layout.addWidget(self.voice_panel.phrase_box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        self.story_context_warning = InlineNotice()
        layout.addWidget(self.story_context_warning)
        layout.addWidget(self.context_note)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.editor_body, 1)
        self._build_editor_actions(layout)

    def _build_comparison_panel(self, content: QVBoxLayout) -> None:
        panel_layout = self.voice_panel.layout()
        assert panel_layout is not None
        panel_layout.removeWidget(self.voice_panel.current_voice_box)
        panel_layout.removeWidget(self.voice_panel.phrase_box)
        self.voice_panel.phrase_box.setProperty("previewDock", True)
        self.voice_panel.phrase_box.setTitle("")
        self.voice_panel.phrase_box.setAccessibleName("Preview phrase")
        self.voice_panel.phrase_box.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        # Keep listening and the shared phrase available while browsing or editing.
        self.listening_comparison = QWidget()
        comparison = QHBoxLayout(self.listening_comparison)
        comparison.setContentsMargins(0, 0, 0, 0)
        comparison.setSpacing(12)
        comparison.setAlignment(Qt.AlignmentFlag.AlignTop)
        comparison.addWidget(self.voice_panel.current_voice_box, 1)
        comparison.addWidget(self.voice_panel, 1)
        panel_layout.removeWidget(self.voice_panel.a_box)
        current_layout = self.voice_panel.current_voice_box.layout()
        assert current_layout is not None
        for layout in (current_layout, panel_layout):
            layout.setContentsMargins(12, 8, 12, 11)
            layout.setSpacing(8)
        current_layout.removeWidget(self.voice_panel.current_text)
        self.current_reference_details = QGroupBox("Current voice")
        self.candidate_reference_details = QGroupBox()
        self.reference_details = QBoxLayout(QBoxLayout.Direction.RightToLeft)
        self.reference_details.setSpacing(comparison.spacing())
        self.reference_details.setAlignment(Qt.AlignmentFlag.AlignTop)
        for card, body in (
            (self.candidate_reference_details, self.voice_panel.a_box),
            (self.current_reference_details, self.voice_panel.current_text),
        ):
            body_font = body.font()
            body_font.setBold(False)
            body.setFont(body_font)
            title = card.font()
            title.setBold(True)
            card.setFont(title)
            details = QVBoxLayout(card)
            details.setContentsMargins(12, 8, 12, 12)
            details.setAlignment(Qt.AlignmentFlag.AlignTop)
            details.addWidget(body)
            self.reference_details.addWidget(card, 1, Qt.AlignmentFlag.AlignTop)
        content.addLayout(self.reference_details)
        self.voice_panel.current_voice_box.installEventFilter(self)
        phrase_header = QHBoxLayout()
        self.phrase_title = QLabel("Preview phrase")
        self.phrase_title.setBuddy(self.voice_panel.preview_text)
        self.tts_model_label = QLabel()
        model_font = self.font()
        model_font.setBold(False)
        self.tts_model_label.setFont(model_font)
        model_font.setBold(True)
        self.phrase_title.setFont(model_font)
        self.tts_model_label.setWordWrap(True)
        self.tts_model_label.setTextFormat(Qt.TextFormat.PlainText)
        self.tts_model_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        phrase_header.addWidget(self.phrase_title)
        phrase_header.addWidget(self.tts_model_label, 1)
        phrase_layout = cast(QVBoxLayout, self.voice_panel.phrase_box.layout())
        phrase_layout.setContentsMargins(0, 0, 0, 0)
        phrase_layout.setSpacing(4)
        phrase_layout.insertLayout(0, phrase_header)
        phrase_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

    def __init__(
        self,
        settings: AppSettings,
        parent: QWidget | None = None,
        *,
        importer: Reverse1999GameImporter | None = None,
        preview_service: VoiceAuditionPreviewService
        | VoiceAuditionSession
        | None = None,
        thread_pool: QThreadPool | None = None,
        player: QtPcmPlayer | None = None,
        binder: Binder = bind_voice_library_selection,
        voice_library: VoiceLibrary | None = None,
        use_offline_engine: bool = True,
        model_setup: ModelSetup | None = None,
        defer_voice_context: bool = False,
    ) -> None:
        super().__init__(parent)
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self.setWindowTitle("Narrator and character voices")
        self.resize(1100, 800)
        self.setMinimumSize(900, 650)
        self._initialize_state(
            settings,
            importer,
            thread_pool,
            binder,
            voice_library,
            use_offline_engine,
        )
        self.status = QLabel()
        self.status.hide()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.controls = QWidget()
        content = QVBoxLayout(self.controls)
        content.setAlignment(Qt.AlignmentFlag.AlignTop)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(8)
        content.setSizeConstraint(QLayout.SizeConstraint.SetMinAndMaxSize)
        self._build_voice_sources()
        self.pocket_setup = PocketSetupControl(
            self,
            model_setup=self.model_setup,
            catalog_only=True,
            model_name=self.settings_value.effective_tts_model
            if self.settings_value.speech_backend == "pocket-tts"
            else None,
        )
        self.pocket_setup.readyChanged.connect(self._pocket_setup_changed)
        if preview_service is None:
            preview_service = VoiceAuditionPreviewService(
                backend_factory=partial(
                    create_backend, terms_accepted=settings.xtts_terms_accepted
                )
            )
            if (
                model_setup is not None
                and self.settings_value.speech_backend == "pocket-tts"
            ):
                # Modal editors outside the dashboard have their own renderer.
                owner = VoiceAuditionCoordinator(preview_service)
                preview_service = owner.session()
                close_renderer: Callable[[], None] | None = owner.close

                def release_renderer() -> None:
                    nonlocal close_renderer
                    if close_renderer is not None:
                        QThreadPool.globalInstance().start(close_renderer)
                        close_renderer = None

                self.finished.connect(release_renderer)
                self.destroyed.connect(release_renderer)
        self._audition_session = (
            preview_service
            if isinstance(preview_service, VoiceAuditionSession)
            else None
        )
        self.voice_panel = VoiceAuditionPanel(
            self,
            preview_service=preview_service,
            thread_pool=thread_pool,
            player=player,
            model_setup=self.model_setup,
            parent=self,
        )
        self.voice_panel.completed.connect(self._saved)
        self.voice_panel.saveFailed.connect(self._save_failed)
        self.voice_panel.cancelled.connect(self._panel_finished)
        self.voice_panel.activeChanged.connect(self._activity_changed)
        self.voice_panel.selectionChanged.connect(self._selection_changed)
        self.voice_panel.beforeSave.connect(self._capture_save)
        self.voice_panel.can_save_selection = self._selection_changed_from_saved
        self._build_comparison_panel(content)
        self.content_scroll = QScrollArea()
        self.content_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setWidget(self.controls)
        self.content_scroll.setMinimumHeight(48)
        panel_layout = self.voice_panel.layout()
        assert panel_layout is not None
        panel_layout.removeWidget(self.voice_panel.reference_browser)
        browser_layout = self.voice_panel.reference_browser.layout()
        assert browser_layout is not None
        browser_layout.removeWidget(self.voice_panel.recording_results)
        self.recordings_label = QLabel()
        self.recordings_label.setBuddy(self.voice_panel.reference_search)
        self.recording_details_button = QPushButton("Transcription")
        self.recording_details_button.setAutoDefault(False)
        self.recording_details_button.setCheckable(True)
        self.recording_details_button.toggled.connect(self._show_recording_view)
        self.voice_panel.reference_table.selectionModel().currentRowChanged.connect(
            lambda: self.content_scroll.verticalScrollBar().setValue(0)
        )
        toolbar = self.voice_panel.recording_toolbar
        toolbar.insertWidget(0, self.recordings_label)
        toolbar.addWidget(self.recording_details_button)
        self.voice_panel.installEventFilter(self)
        self._build_editor_layout()
        self._connect_voice_controls(defer_voice_context=defer_voice_context)

    def _show_recording_view(self) -> None:
        panel = self.voice_panel
        browsing = not panel.reference_browser.isHidden()
        toggle = self.recording_details_button
        expanded = toggle.isChecked()
        set_action_icon(toggle, "panel-right-active" if expanded else "panel-right")
        toggle.setToolTip(
            "Hide transcription"
            if expanded
            else "Show transcription for the selected recording on the right"
        )
        panel.recording_results.setVisible(browsing)
        self.content_scroll.setVisible(not browsing or expanded)
        direction = (
            QBoxLayout.Direction.TopToBottom
            if browsing
            else QBoxLayout.Direction.RightToLeft
        )
        if self.reference_details.direction() != direction:
            self.reference_details.setDirection(direction)
            for index in range(self.reference_details.count()):
                self.reference_details.setStretch(index, 0 if browsing else 1)
        self.current_reference_details.setVisible(
            not panel.current_voice_box.isHidden()
            and not panel.current_text.isHidden()
            and (not browsing or panel.has_current_voice)
        )
        self.candidate_reference_details.setVisible(
            not panel.isHidden()
            and not panel.a_box.isHidden()
            and not (
                panel.candidate_text.isHidden()
                and panel.reference_transcript.isHidden()
            )
        )
        self.candidate_reference_details.setTitle(
            f"Recording {panel.selected_recording_number}"
            if browsing
            else "Selected recording"
        )
        if browsing:
            self.recordings_label.setText(
                f"Recordings ({panel.reference_model.rowCount()})"
            )
            panel.reference_table.setMinimumHeight(
                panel.reference_table.verticalHeader().defaultSectionSize()
                + 2 * panel.reference_table.frameWidth()
            )

    def showEvent(self, event: QShowEvent) -> None:
        if not self.isWindow():
            # The dashboard already provides the side and bottom margins.
            self.setContentsMargins(0, 8, 0, 0)
        super().showEvent(event)
        if (
            self._audition_session is not None
            and not self._closing
            and self.settings_value.speech_backend == "pocket-tts"
        ):
            self._audition_session.warmup(self.settings_value)

    def hideEvent(self, event: QHideEvent) -> None:
        if self._audition_session is not None:
            self._audition_session.cancel_warmup()
        super().hideEvent(event)

    def _connect_voice_controls(self, *, defer_voice_context: bool) -> None:
        self.role_menu.aboutToShow.connect(self._open_role_menu)
        self.role.itemClicked.connect(self._pick_role)
        self.role.itemActivated.connect(self._pick_role)
        self.role_search.installEventFilter(self)
        self.role_search.textChanged.connect(self._filter_roles)
        self.role_search.returnPressed.connect(self._open_matching_role)
        self.voice_menu.aboutToShow.connect(self._open_voice_menu)
        self.voice_menu.aboutToHide.connect(self._close_voice_menu)
        self.voice_search.installEventFilter(self)
        self.voice_search.textChanged.connect(self._filter_voices)
        self.voice_search.returnPressed.connect(self._open_matching_voice)
        self.voice_choices.installEventFilter(self)
        self.voice_choices.itemClicked.connect(self._pick_voice)
        self.voice_choices.itemActivated.connect(self._pick_voice)
        self.use_narrator.clicked.connect(lambda: self._pick_voice_policy("narrator"))
        self.reset_automatic.clicked.connect(
            lambda: self._pick_voice_policy("automatic")
        )
        self.decoderProgress.connect(self._set_status)
        self.playbackProgress.connect(self.voice_panel.set_playback_progress)
        self.decoderSetupRequested.connect(self._deferred_decoder_setup)
        self._initial_role_timer = QTimer(self)
        self._initial_role_timer.setSingleShot(True)
        self._initial_role_timer.timeout.connect(self._role_changed)
        if not defer_voice_context:
            self._initializing = True
            self.set_voice_context()
            self._initializing = False
            self._initial_role_timer.start(0)
        make_text_copyable(self)
        role_portraits().changed.connect(self._refresh_portraits)

    def _initialize_state(
        self,
        settings: AppSettings,
        importer: Reverse1999GameImporter | None,
        thread_pool: QThreadPool | None,
        binder: Binder,
        voice_library: VoiceLibrary | None,
        use_offline_engine: bool,
    ) -> None:
        self.settings_value = (
            resolve_pregeneration_settings(settings) if use_offline_engine else settings
        )
        self.result_settings: AppSettings | None = None
        self.voice_library = voice_library or application_voice_library()
        self.voice_draft: VoiceBindingDraft | None = None
        self.binder = binder
        self.importer = importer or Reverse1999GameImporter()
        self._live_voices = LiveGameVoiceReferences(self.importer)
        self._game_roles: frozenset[str] = frozenset()
        self.runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.runner.finished.connect(self._finished)
        self.runner.activeChanged.connect(self._activity_changed)
        self.current_voice_runner = LatestTaskRunner(self, thread_pool=thread_pool)
        self.current_voice_runner.finished.connect(self._current_voice_finished)
        self.current_voice_runner.activeChanged.connect(self._activity_changed)
        self._current_voice_label = ""
        self._pending_current_voice: Callable[[], CurrentVoice] | None = None
        self.cancellation = Event()
        self._operation: str | None = None
        self._closing = self._closed = self._initializing = False
        self._panel_cancelled = False
        self._busy = self._settings_dirty = False
        self._mode = "donor"
        self._has_binding = False
        self._game_donors: dict[str, str] = {}
        self._saved_donors: dict[str, list[VoiceBinding]] = {}
        self._recording_bindings: dict[str, VoiceBinding] = {}
        self._selection_binding: VoiceBinding | None = None
        self._game_donor_names: tuple[str, ...] | None = None
        self._installation_root: Path | None = None
        self._catalog: VoiceCatalog | None = None
        self._voice_context: VoicePlan | None = None
        self._role_groups: dict[str, VoiceGroup] = {}
        self.selected_role = "Narrator"
        self._displayed_role: str | None = None
        self._role_source_drafts: dict[str, VoiceSourceChoice] = {}
        self._recording_drafts: dict[VoiceDraftContext, RecordingIdentity] = {}
        self._panel_draft_context: VoiceDraftContext | None = None
        self._story_titles: tuple[str, ...] = ()
        self._saving_role = "Narrator"
        self._narrator_binding: VoiceBinding | None = None
        self._suppress_auto_discovery = False
        self._narrator_directory = TemporaryDirectory(prefix="vntts-narrator-editor-")

    def _build_role_navigation(self) -> None:
        self.role_menu = QMenu(self)
        self.role_menu.setProperty("rolePicker", True)
        self.role_menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.role_menu.setAccessibleName("Choose a character or narrator")
        choices = QWidget()
        choices.setMinimumWidth(320)
        action = QWidgetAction(self.role_menu)
        action.setDefaultWidget(choices)
        self.role_menu.addAction(action)
        role_layout = QVBoxLayout(choices)
        role_layout.setContentsMargins(12, 12, 12, 12)
        role_layout.setSpacing(8)
        self.role_caption = QLabel("Switch character", wordWrap=True)
        self.role_caption.setProperty("roleCaption", True)
        self.role_count = QLabel()
        self.role_count.setProperty("roleCount", True)
        caption = QHBoxLayout()
        caption.addWidget(self.role_caption, 1)
        caption.addWidget(self.role_count)
        role_layout.addLayout(caption)
        self.role_search = QLineEdit()
        self.role_search.setPlaceholderText("Find a character or narrator")
        self.role_search.setAccessibleName("Find narrator or character")
        self.role_search.setClearButtonEnabled(True)
        role_layout.addWidget(self.role_search)
        self.role = QListWidget()
        self.role.setProperty("rolePicker", True)
        self.role.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.role.setIconSize(QSize(28, 28))
        self.role.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerItem)
        self.role.setWordWrap(True)
        self.role.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.role.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.role.setAccessibleName("Narrator or character role")
        role_layout.addWidget(self.role, 1)
        self.no_roles = QLabel("No matching characters", wordWrap=True)
        self.no_roles.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.no_roles.hide()
        role_layout.addWidget(self.no_roles, 1)

    def _build_voice_sources(self) -> None:
        self.context_note = QLabel()
        self.context_note.setWordWrap(True)
        self.context_note.hide()
        self._build_role_navigation()
        self.role_heading = QPushButton()
        self.role_heading.setAutoDefault(False)
        self.role_heading.setProperty("rolePicker", True)
        self.role_heading.setIconSize(QSize(26, 26))
        self.role_heading.setMenu(self.role_menu)
        heading_font = self.role_heading.font()
        heading_font.setPointSizeF(heading_font.pointSizeF() * 1.2)
        heading_font.setBold(True)
        self.role_heading.setFont(heading_font)
        self._voice_heading_name = ""
        self.voice_heading = QPushButton()
        self.voice_heading.setAutoDefault(False)
        self.voice_heading.setProperty("rolePicker", True)
        self.voice_heading.setIconSize(QSize(26, 26))
        self.voice_heading.setFont(heading_font)
        self.voice_heading.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.voice_heading.setMinimumWidth(0)
        self.role_heading.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.role_heading.setMinimumWidth(0)
        self.voice_menu = QMenu(self.voice_heading)
        self.voice_menu.setProperty("rolePicker", True)
        self.voice_menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.voice_menu.setAccessibleName("Choose a voice")
        self.voice_heading.setMenu(self.voice_menu)
        choices = QWidget()
        choices.setMinimumWidth(304)
        action = QWidgetAction(self.voice_menu)
        action.setDefaultWidget(choices)
        self.voice_menu.addAction(action)
        layout = QVBoxLayout(choices)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        self.voice_search = QLineEdit()
        self.voice_search.setPlaceholderText("Find a voice")
        self.voice_search.setAccessibleName("Find a voice")
        self.voice_search.setClearButtonEnabled(True)
        layout.addWidget(self.voice_search)
        self.voice_choices = QListWidget()
        self.voice_choices.setProperty("rolePicker", True)
        self.voice_choices.setAttribute(Qt.WidgetAttribute.WA_MacShowFocusRect, False)
        self.voice_choices.setIconSize(QSize(28, 28))
        self.voice_choices.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.voice_choices.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerItem)
        self.voice_choices.setAccessibleName("Character and built-in voices")
        self.no_voices = QLabel("No matching voices", wordWrap=True)
        self.no_voices.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.voice_results = _VoiceResults(self.voice_choices, self.no_voices)
        layout.addWidget(self.voice_results, 1)
        layout.addWidget(section_divider())
        self.use_narrator = FlatButton("Use narrator")
        self.reset_automatic = FlatButton("Reset to automatic")
        self.use_narrator.setToolTip(
            "Follow the narrator even when the narrator changes"
        )
        self.reset_automatic.setToolTip(
            "Remove the fixed voice and let the app match this character"
        )
        for control in (self.use_narrator, self.reset_automatic):
            control.setStyleSheet("text-align: left;")
            layout.addWidget(control)
        self.find_game_voices = FlatButton("Find game voices")
        self.find_game_voices.setStyleSheet("text-align: left;")
        self.find_game_voices.setToolTip(
            "Import the voice catalog from the installed game"
        )
        self.find_game_voices.clicked.connect(self._discover_from_voice_menu)
        self.find_game_voices.hide()
        layout.addWidget(self.find_game_voices)
        self._voice_focus_pending = False
        self._donor_choices: dict[str, str] = {}
        self._selected_donor: str | None = None
        self._selected_preset: str | None = None
        self._remember_known_installation()
        presets = built_in_speakers(
            self.settings_value.speech_backend, self.settings_value.effective_tts_model
        )
        if (
            self.settings_value.speech_backend == "coqui-xtts"
            and not self._engine_available()
        ):
            presets = ()
        self._preset_choices = {
            f"preset:{name}": built_in_speaker_label(name) for name in presets
        }

    def _voice_icon(self, name: str) -> QIcon:
        group = self._role_groups.get(normalize_character_name(name))
        if group is not None and normalize_character_name(
            group.character
        ) != normalize_character_name(name):
            group = None
        pixmap = role_portrait(
            name,
            group.portrait_image if group else None,
            group.portrait_image_sha256 if group else None,
            size=44,
            narrator=is_narrator(name),
        )
        icon = QIcon(pixmap)
        icon.addPixmap(pixmap, QIcon.Mode.Selected)
        return icon

    def _populate_voice_menu(self) -> None:
        self.voice_choices.clear()
        own = self._own_donor if self._has_own_recordings() else None
        choices = sorted(
            self._donor_choices.items(),
            key=lambda entry: (entry[0] != own, entry[1].casefold()),
        )
        selected = (
            self._selected_preset if self._mode == "preset" else self._selected_donor
        )
        for key, name in (*choices, *self._preset_choices.items()):
            label = f"{name} (Own recordings)" if key == own else name
            item = QListWidgetItem(self._voice_icon(name), label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            item.setData(Qt.ItemDataRole.UserRole + 1, name)
            self.voice_choices.addItem(item)
            if key == selected and self._mode not in {"automatic", "narrator"}:
                self.voice_choices.setCurrentItem(item)
        if self.voice_choices.currentItem() is None:
            self.voice_choices.setCurrentRow(-1)
        self._filter_voices(self.voice_search.text())

    def _open_voice_menu(self) -> None:
        self._voice_focus_pending = True
        self.voice_search.clear()
        self._populate_voice_menu()
        self._load_game_donors(explicit=True)
        QTimer.singleShot(0, self.voice_menu, self._focus_voice_menu)

    def _focus_voice_menu(self) -> None:
        if not self.voice_menu.isVisible():
            return
        position = self.voice_heading.mapToGlobal(
            QPoint(
                self.voice_heading.width() - self.voice_menu.width(),
                self.voice_heading.height(),
            )
        )
        screen = self.voice_heading.screen().availableGeometry()
        position.setX(
            max(
                screen.left(),
                min(position.x(), screen.right() - self.voice_menu.width() + 1),
            )
        )
        if position.y() + self.voice_menu.height() > screen.bottom() + 1:
            position.setY(
                self.voice_heading.mapToGlobal(QPoint()).y() - self.voice_menu.height()
            )
        position.setY(max(screen.top(), position.y()))
        self.voice_menu.move(position)
        item = self.voice_choices.currentItem()
        if item is not None:
            self.voice_choices.scrollToItem(
                item, QListWidget.ScrollHint.PositionAtCenter
            )
        if self.voice_search.isEnabled():
            self.voice_search.setFocus()
            self._voice_focus_pending = False

    def _close_voice_menu(self) -> None:
        self._voice_focus_pending = False
        self.voice_search.clear()

    def _filter_voices(self, text: str) -> None:
        query = text.casefold().strip()
        visible = []
        for row in range(self.voice_choices.count()):
            item = self.voice_choices.item(row)
            key = item.data(Qt.ItemDataRole.UserRole)
            voice = self._catalog_registry.voices.get(
                str(key).removeprefix("character:")
            )
            match = query in item.text().casefold() or bool(
                voice and any(query in alias.casefold() for alias in voice.aliases)
            )
            item.setHidden(not match)
            if match:
                visible.append(item)
        self.voice_results.setCurrentWidget(
            self.voice_choices if visible else self.no_voices
        )
        if query:
            if visible:
                self.voice_choices.setCurrentItem(visible[0])
            else:
                self.voice_choices.setCurrentRow(-1)

    def _open_matching_voice(self, *, focus_list: bool = False) -> None:
        if not self.voice_choices.isEnabled():
            return
        item: QListWidgetItem | None = self.voice_choices.currentItem()
        if item is None or item.isHidden():
            item = next(
                (
                    self.voice_choices.item(row)
                    for row in range(self.voice_choices.count())
                    if not self.voice_choices.item(row).isHidden()
                ),
                None,
            )
        if item is not None:
            if focus_list:
                self.voice_choices.setCurrentItem(item)
                self.voice_choices.setFocus()
            else:
                self._pick_voice(item)

    def _pick_voice(self, item: QListWidgetItem) -> None:
        source = str(item.data(Qt.ItemDataRole.UserRole))
        self.voice_menu.close()
        self._choose("preset" if source in self._preset_choices else "donor", source)

    def _pick_voice_policy(self, mode: str) -> None:
        self.voice_menu.close()
        self._choose(mode)

    def _discover_from_voice_menu(self) -> None:
        self.voice_menu.close()
        self.discover()

    def _open_role_menu(self) -> None:
        self.role.ensurePolished()
        # Size before centering the current row, including on the first opening.
        height = self.role.sizeHintForRow(0) * min(6, self.role.count())
        self.role.setFixedHeight(height + 2 * self.role.frameWidth())
        self.no_roles.setFixedHeight(self.role.height())
        self.select_role(self.selected_role)
        QTimer.singleShot(0, self.role_search, self.role_search.setFocus)

    def _pick_role(self, item: QListWidgetItem) -> None:
        self.role_menu.close()
        self.select_role(item.text())

    def _open_matching_role(self, *, focus_list: bool = False) -> None:
        if not self.role.isEnabled():
            return
        for index in range(self.role.count()):
            item = self.role.item(index)
            if item.isHidden():
                continue
            if focus_list:
                self.role.setCurrentItem(item)
                self.role.setFocus()
            else:
                self._pick_role(item)
            return

    def _filter_roles(self, text: str) -> None:
        query = text.casefold().strip()
        found = 0
        for index in range(self.role.count()):
            item = self.role.item(index)
            voice = self._catalog_registry.voices.get(
                normalize_character_name(item.text())
            )
            match = query in item.text().casefold() or bool(
                voice and any(query in name.casefold() for name in voice.aliases)
            )
            item.setHidden(not match)
            found += match
        self.role_count.setText(str(found))
        self.role.setVisible(bool(found))
        self.no_roles.setVisible(not found)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched in (self.voice_search, self.voice_choices) and isinstance(
            event, QKeyEvent
        ):
            if event.type() == QEvent.Type.ShortcutOverride and event.key() in (
                Qt.Key.Key_Escape,
                Qt.Key.Key_Return,
                Qt.Key.Key_Enter,
                Qt.Key.Key_Down,
            ):
                event.accept()
                return True
            if event.type() == QEvent.Type.KeyPress:
                if event.key() == Qt.Key.Key_Escape:
                    self.voice_menu.close()
                    self.voice_heading.setFocus()
                    return True
                if watched is self.voice_search and event.key() == Qt.Key.Key_Down:
                    self._open_matching_voice(focus_list=True)
                    return True
                if watched is self.voice_choices and event.key() in (
                    Qt.Key.Key_Return,
                    Qt.Key.Key_Enter,
                ):
                    self._open_matching_voice()
                    return True
        if (
            watched is self.role_search
            and event.type() == QEvent.Type.KeyPress
            and isinstance(event, QKeyEvent)
            and event.key() == Qt.Key.Key_Down
            and self.role.isVisible()
        ):
            self._open_matching_role(focus_list=True)
            return True
        if event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            if watched is self.voice_panel:
                self.voice_panel.update_reference_browser_visibility()
                if self.voice_panel.isHidden():
                    self.voice_panel.status.clear()
                    self.voice_panel.current_voice_box.show()
            if (
                watched is self.voice_panel
                or watched is self.voice_panel.current_voice_box
            ):
                self._show_recording_view()
        return super().eventFilter(watched, event)

    def _build_editor_actions(self, content: QVBoxLayout) -> None:
        self.cancel_button = QPushButton("Cancel")
        set_action_icon(self.cancel_button, "x")
        self.cancel_button.clicked.connect(self.reject)
        actions = QHBoxLayout()
        scope = QVBoxLayout()
        scope.setSpacing(2)
        self.save_scope = QLabel(wordWrap=True)
        self.save_scope.setTextFormat(Qt.TextFormat.PlainText)
        self.save_scope.setProperty("step", True)
        self.voice_panel.outcome_actions.removeWidget(self.voice_panel.preview_progress)
        self.voice_panel.set_progress_hint(_SAVE_HINT)
        scope.addWidget(self.save_scope)
        scope.addWidget(self.voice_panel.preview_progress)
        actions.addLayout(scope, 1)
        self.voice_panel.outcome_actions.removeWidget(
            self.voice_panel.retry_save_button
        )
        actions.addWidget(self.voice_panel.retry_save_button)
        actions.addWidget(self.cancel_button)
        self.voice_panel.outcome_actions.removeWidget(self.voice_panel.a_use)
        actions.addWidget(self.voice_panel.a_use)
        panel_layout = self.voice_panel.layout()
        assert panel_layout is not None
        panel_layout.removeWidget(self.voice_panel.messages)
        content.addWidget(self.voice_panel.messages)
        panel_layout.removeItem(self.voice_panel.outcome_actions)
        content.addLayout(actions)

    @property
    def active(self) -> bool:
        return (
            self.runner.active
            or self.current_voice_runner.active
            or self.voice_panel.active
        )

    @property
    def can_change_context(self) -> bool:
        return not (self._settings_dirty or self.active or self._closing)

    def show_story_context_blocked(self) -> None:
        self.story_context_warning.show_message(
            "Finish, save or cancel this voice edit, then reopen the voice from Stories."
        )

    def show_story_editor_scope(self) -> None:
        self.role_caption.setText("Voices for selected stories")

    def _set_status(self, text: str) -> None:
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def _activity_changed(self, *_args: object) -> None:
        busy = self.active
        if busy != self._busy:
            self._busy = busy
            self.busyChanged.emit(busy)
        self._update()
        if self._closing:
            QTimer.singleShot(0, self, self._finish_close)

    def _pocket_setup_changed(self, ready: bool) -> None:
        if self._closing or self.settings_value.speech_backend != "pocket-tts":
            return
        if (
            self._voice_context is not None
            and self._voice_context.synthesis_backend == "pocket-tts"
        ):
            self._voice_context = replace(
                self._voice_context, pocket_voice_cloning=ready
            )
        selection = self.voice_panel.current_selection
        if (
            not self.voice_panel.isHidden()
            and selection is not None
            and self._mode not in {"automatic", "narrator"}
        ):
            plan, group, source = selection
            if not source.startswith("preset:"):
                selected = (
                    group.narrator_candidate.source_id
                    if source == "default" and group.narrator_candidate is not None
                    else source
                )
                group = replace(group, source_id=selected)
                self._start_voice_panel(
                    replace(
                        plan,
                        pocket_voice_cloning=ready,
                        groups=tuple(
                            group if value.group_id == group.group_id else value
                            for value in plan.groups
                        ),
                    ),
                    group_id=group.group_id,
                )
        else:
            self._source_changed()
        self._load_current_voice()
        self._update()

    @property
    def _selected_character(self) -> str:
        return self._donor_choices.get(self._selected_donor or "", "")

    def _add_role(self, name: str) -> None:
        self.role.addItem(QListWidgetItem(self._voice_icon(name), name))

    def _refresh_portraits(self) -> None:
        for row in range(self.role.count()):
            item = self.role.item(row)
            item.setIcon(self._voice_icon(item.text()))
        self.role_heading.setIcon(self._voice_icon(self.selected_role))
        self.voice_heading.setIcon(self._voice_icon(self._voice_heading_name))
        for row in range(self.voice_choices.count()):
            item = self.voice_choices.item(row)
            item.setIcon(self._voice_icon(str(item.data(Qt.ItemDataRole.UserRole + 1))))

    def select_role(self, role: str) -> bool:
        """Select a trusted application-provided role without enabling free-form UI."""
        display_role = role.strip()
        identity = normalize_character_name(display_role)
        if not identity:
            return False
        index = next(
            (
                index
                for index in range(self.role.count())
                if normalize_character_name(self.role.item(index).text()) == identity
            ),
            -1,
        )
        if index < 0:
            self._add_role(display_role)
            index = self.role.count() - 1
            self._filter_roles(self.role_search.text())
        self.role_search.clear()
        self.role.setCurrentRow(index)
        self.role.scrollToItem(
            self.role.item(index), QListWidget.ScrollHint.PositionAtCenter
        )
        self.selected_role = self.role.item(index).text()
        if self._displayed_role != identity:
            self._role_changed()
        return True

    @property
    def _catalog_registry(self) -> CharacterVoiceRegistry:
        return self._catalog.registry if self._catalog else CharacterVoiceRegistry()

    def set_voice_context(
        self,
        plan: VoicePlan | None = None,
        character: str | None = None,
        *,
        roles: Sequence[str] | None = None,
        characters: Sequence[CharacterEntry] = (),
        story_titles: Sequence[str] = (),
    ) -> None:
        """Hydrate role metadata atomically before selecting its source."""
        if self.runner.active:
            return
        self._displayed_role = None
        self._role_source_drafts.clear()
        self._recording_drafts.clear()
        self._panel_draft_context = None
        self._voice_context = plan
        self._game_roles = frozenset(
            entry.name for entry in characters if entry.game_voice
        )
        self._role_groups.clear()
        if plan is not None:
            for group in plan.groups:
                identity = normalize_character_name(
                    group.routing_role or group.character
                )
                self._role_groups.setdefault(identity, group)
        self._story_titles = tuple(story_titles)
        manifest = (
            plan.voice_manifest
            if plan is not None and plan.voice_manifest
            else self.settings_value.voice_manifest or find_default_voice_manifest()
        )
        self._catalog = None
        try:
            if manifest:
                self._catalog = voice_catalog_for_manifest(manifest, plan)
                if plan is not None and plan.voice_manifest and plan.catalog is None:
                    self._voice_context = replace(plan, catalog=self._catalog)
        except (OSError, ValueError, PregenerationVoiceError) as error:
            logger.exception("Unable to load imported voice catalog")
            self._set_status(f"Unable to load imported voices: {error}")
        self._saved_donors = {}
        bindings = self.voice_library.bindings()
        for binding in bindings:
            if not binding.source_sha256s:
                continue
            label = voice_binding_label(binding)
            if label and not is_narrator(label):
                key = f"character:{normalize_character_name(label)}"
                self._saved_donors.setdefault(key, []).append(binding)
        self._populate_donors()
        selected = character or self.selected_role or "Narrator"
        if roles is None:
            available = available_roles(self._catalog_registry, bindings)
            available.update(entry.name for entry in characters)
            if plan:
                available.update(
                    group.routing_role or group.character for group in plan.groups
                )
        else:
            available = set(roles)
        available.add(selected)
        self.role.clear()
        for name in ("Narrator", *character_names(available)):
            self._add_role(name)
        self._filter_roles(self.role_search.text())
        self.select_role(selected)

    def _saved_role_voice(
        self, role: str, narrator: bool
    ) -> tuple[VoiceBinding | None, str | None]:
        saved_binding = self.voice_library.binding(
            role, variant_key=self.voice_library.linked_variant_key(role)
        )
        if (
            saved_binding is not None
            and compatible_voice_binding(
                saved_binding, self.settings_value.speech_backend
            )
            is None
        ):
            return saved_binding, default_voice_choice_id
        selected = (
            saved_binding.source_id
            or voice_binding_original_source_id(saved_binding)
            or voice_binding_source_id(saved_binding)
            if saved_binding is not None
            else None
        )
        if selected is None and narrator:
            selected = pregeneration_narrator_source_id(
                self.settings_value, voice_library=self.voice_library
            )
        return saved_binding, selected

    def _show_role_context(self, role: str) -> None:
        item = self.role.currentItem()
        self.role_heading.setIcon(item.icon())
        narrator = is_narrator(role)
        scope = f"{role} will use this voice for future reading and preparation"
        if self._voice_context is not None:
            identity = normalize_character_name(role)
            lines = {
                line_id
                for group in self._voice_context.groups
                if normalize_character_name(group.routing_role or group.character)
                == identity
                or (narrator and group.route == "narrator")
                for line_id in group.line_ids
            }
            if lines:
                unit = "line" if len(lines) == 1 else "lines"
                scope += f" ({len(lines)} {unit} in selected stories)"
        scope += "."
        if narrator:
            scope += " Includes roles using the narrator."
        self.save_scope.setText(scope)
        self.voice_panel.a_use.setAccessibleName(f"Save voice for {role}")
        description = f"{scope}\n{_SAVE_HINT}"
        self.role_heading.setToolTip("\n".join((description, *self._story_titles)))
        self.role_heading.setAccessibleDescription(description)

    def _initial_choice(self) -> VoiceSourceChoice:
        role = self.selected_role
        narrator = is_narrator(role)
        binding, source = self._saved_role_voice(role, narrator)
        if self._story_group() is not None and not narrator:
            return "story", f"character:{normalize_character_name(role)}"
        if source and source.startswith("preset:") and source in self._preset_choices:
            return "preset", source
        if not narrator and source == "default":
            return "narrator", None
        if source and source.startswith("character:"):
            voice = self._catalog_registry.voices.get(
                normalize_character_name(source.removeprefix("character:"))
            )
            if voice and self._catalog and voice.donor_id in self._catalog.donors:
                return "donor", voice.donor_id
        if binding and binding.source_sha256s:
            label = voice_binding_label(binding) or role
            return "saved", f"character:{normalize_character_name(label)}"
        if narrator:
            return "donor", None
        if self._has_own_recordings():
            return "own", self._own_donor
        return "automatic", None

    def _choose(
        self, mode: str, source: str | None = None, *, initial: bool = False
    ) -> None:
        self._mode = mode
        self._selected_donor = (
            source if mode != "preset" and source in self._donor_choices else None
        )
        self._selected_preset = (
            source if mode == "preset" and source in self._preset_choices else None
        )
        self._source_changed(initial=initial)

    def _remember_known_installation(self) -> None:
        selected = getattr(self.importer, "selected_installation_root", None)
        root = selected() if callable(selected) else None
        if not isinstance(root, (str, Path)):
            return
        self._installation_root = Path(root)

    def set_recovery_context(self, role: str, *, resume_live: bool) -> None:
        self._suppress_auto_discovery = True
        self.context_note.setText(
            f"Live reading is paused for voice editing: {role}. Save a voice to continue after any other voice choices."
            if resume_live
            else f"Choose a voice for {role} to change future speech. Reading stays stopped."
        )
        self.context_note.show()
        set_action_icon(self.cancel_button, "chevron-left" if resume_live else "x")
        self.cancel_button.setText("Back" if resume_live else "Cancel")
        self.cancel_button.setAccessibleName(
            "Back to recovery choices" if resume_live else "Cancel"
        )
        self.cancel_button.setToolTip(self.cancel_button.accessibleName())
        if self.voice_library.binding(role) is None:
            self._choose("donor")

    def _role_changed(self) -> None:
        if self._initializing or self._closing or self._closed:
            return
        if self._displayed_role is not None:
            self._role_source_drafts[self._displayed_role] = self._voice_source_choice()
        self._remember_recording_draft()
        self._initial_role_timer.stop()
        role = self.selected_role.strip()
        if role == "???":
            self.select_role("Narrator")
            return
        self._displayed_role = normalize_character_name(role)
        self.role_heading.setText(role.replace("&", "&&"))
        self.role_heading.setAccessibleName(f"Switch character, currently {role}")
        narrator = is_narrator(role)
        self._has_binding = self._saved_role_voice(role, narrator)[0] is not None
        self._show_role_context(role)
        self._load_current_voice()
        choice = (
            self._role_source_drafts.get(self._displayed_role) or self._initial_choice()
        )
        self._choose(*choice, initial=True)

    def _voice_source_choice(self) -> VoiceSourceChoice:
        return self._mode, (
            self._selected_preset if self._mode == "preset" else self._selected_donor
        )

    def _remember_recording_draft(self) -> None:
        recording = self.voice_panel.selected_recording
        if (
            self._panel_draft_context is not None
            and not self.voice_panel.isHidden()
            and recording is not None
        ):
            self._recording_drafts[self._panel_draft_context] = recording

    def _start_voice_panel(
        self,
        plan: VoicePlan,
        *,
        group_id: str,
        selected_reference_cache_only: bool = False,
    ) -> None:
        self._remember_recording_draft()
        context = (
            normalize_character_name(self.selected_role),
            self._voice_source_choice(),
        )
        self._panel_draft_context = context
        self._candidate_plan = plan
        self.content_scroll.verticalScrollBar().setValue(0)
        self.voice_panel.start(
            plan,
            group_id=group_id,
            selected_reference_cache_only=selected_reference_cache_only,
            selected_recording=self._recording_drafts.get(context),
        )

    def _load_current_voice(self) -> None:
        role = self.selected_role
        binding, selected = self._saved_role_voice(role, is_narrator(role))
        self._current_voice_label = voice_binding_label(binding) or self._source_label(
            selected
        )
        self.voice_panel.set_current_voice(
            None, self._current_voice_label, error="Loading current voice..."
        )
        request = partial(
            self._resolve_current_voice,
            self.settings_value,
            role,
            binding,
            selected,
            self._voice_context,
            self._story_group(),
            self._catalog,
        )
        if self.current_voice_runner.active:
            self._pending_current_voice = request
        else:
            self.current_voice_runner.start(request)

    def _resolve_current_voice(
        self,
        settings: AppSettings,
        role: str,
        binding: VoiceBinding | None,
        selected: str | None,
        story_plan: VoicePlan | None,
        story_group: VoiceGroup | None,
        catalog: VoiceCatalog | None,
    ) -> CurrentVoice:
        authorities: tuple[tuple[str, VoiceBinding | None], ...] = ((role, binding),)
        label = voice_binding_label(binding) or selected or "Automatic"
        plan: VoicePlan | None = None
        if binding is not None and binding.source_sha256s:
            plan = self._narrator_plan(settings, role, binding=binding)
        elif selected and selected != "default":
            plan = narrator_preview_plan(
                settings, catalog, selected, COMPARISON_PREVIEW_TEXT
            )
        elif selected is None and story_plan is not None and story_group is not None:
            plan, label = self._current_story_voice(story_plan, story_group)
            if plan is None:
                selected = "default"
        elif selected is None:
            voice = catalog.registry.resolve(role) if catalog else None
            if voice is not None and voice.references:
                plan = narrator_preview_plan(
                    settings,
                    catalog,
                    f"character:{normalize_character_name(voice.character)}",
                    COMPARISON_PREVIEW_TEXT,
                )
                label = f"Automatic: {voice_source_label(voice.source_character or voice.character)}"
            elif (
                role in self._game_roles
                and settings.speech_backend == "pocket-tts"
                and pocket_model.pocket_model_ready(settings.effective_tts_model)
            ):
                # Resolve just the open role. Browsing must not install a decoder.
                if find_game_decoder() is None:
                    raise ValueError(
                        "A game audio decoder is required to preview this voice."
                    )
                voice = self._live_voices.resolve(role, cancellation=self.cancellation)
                if voice is not None:
                    plan = self._recording_plan(settings, voice)
                    label = f"Automatic: {role}"
                else:
                    selected = "default"
            else:
                selected = "default"
        if selected == "default":
            narrator_binding = self.voice_library.binding("Narrator")
            authorities = (*authorities, ("Narrator", narrator_binding))
            source = pregeneration_narrator_source_id(
                settings, voice_library=self.voice_library
            )
            plan = (
                narrator_preview_plan(settings, None, source, COMPARISON_PREVIEW_TEXT)
                if source.startswith("preset:")
                else self._narrator_plan(settings)
            )
            candidate = plan.groups[0].candidates[0]
            label = "Narrator: " + (
                "Automatic voice"
                if candidate.source_id == default_voice_choice_id
                else voice_binding_label(
                    compatible_voice_binding(narrator_binding, settings.speech_backend)
                )
                or voice_source_label(candidate.source_character)
            )
        if (
            plan is not None
            and plan.synthesis_backend in TRANSCRIPT_BACKENDS
            and plan.voice_manifest
        ):
            group = plan.groups[0]
            current = group.candidates[0]
            if current.source_excerpts and current.reference_transcript is None:
                registry = voice_catalog_for_manifest(
                    plan.voice_manifest, plan
                ).registry

                def original() -> bytes:
                    voice = registry.resolve_source(current.source_id)
                    if voice is None:
                        raise ValueError("Current recording is unavailable")
                    return read_voice_reference_bytes(voice, voice.references[0])

                resolved = resolve_candidate_transcript(
                    current, original, cancellation=self.cancellation
                )
                group = replace(group, candidates=(resolved,), candidate_inventory=())
                plan = replace(plan, groups=(group,))
        self._check_current_voice_authority(authorities)
        if plan is None:
            raise ValueError("The current voice is unavailable. Choose a voice above.")
        if selected and selected.startswith("preset:"):
            label = self._source_label(selected)
        return plan, label, authorities

    @staticmethod
    def _current_story_voice(
        story_plan: VoicePlan, story_group: VoiceGroup
    ) -> tuple[VoicePlan | None, str]:
        if story_group.route == "voice":
            candidate = next(
                (
                    value
                    for value in (
                        *story_group.candidates,
                        *story_group.candidate_inventory,
                    )
                    if value.source_id == story_group.source_id
                ),
                None,
            )
            if candidate is None:
                raise ValueError("The current story voice reference is unavailable.")
            group = replace(
                story_group,
                candidates=(candidate,),
                candidate_inventory=(candidate,),
                narrator_candidate=None,
            )
            return (
                replace(story_plan, groups=(group,)),
                f"Automatic: {voice_source_label(candidate.source_character)}",
            )
        elif story_group.route == "narrator":
            return None, ""
        else:
            raise ValueError(
                "No single current voice is assigned to this story character. "
                "Choose a voice above."
            )

    def _check_current_voice_authority(
        self, authorities: tuple[tuple[str, VoiceBinding | None], ...]
    ) -> None:
        for role, expected in authorities:
            current = self.voice_library.binding(
                role, variant_key=self.voice_library.linked_variant_key(role)
            )
            if current != expected:
                raise ValueError("Current voice changed. Reopen the voice editor.")
            if current is not None and current.source_sha256s:
                self.voice_library.reference_paths(current)

    def _current_voice_finished(self, result: object, error: Exception | None) -> None:
        if self._closing:
            self._finish_close()
            return
        if self._pending_current_voice is not None:
            request, self._pending_current_voice = self._pending_current_voice, None
            self.current_voice_runner.start(request)
            return
        if error is not None:
            self.voice_panel.set_current_voice(
                None, self._current_voice_label, error=str(error)
            )
        else:
            plan, label, authorities = cast(CurrentVoice, result)
            binding = authorities[-1][1]
            self.voice_panel.set_current_voice(
                plan,
                label,
                recording_label=(
                    "Narrator"
                    if len(authorities) > 1
                    else VoiceMode.MANUAL
                    if binding and binding.provenance.get("method") == "manual"
                    else VoiceMode.AUTOMATIC
                ),
                original_reference_sha256s=(
                    voice_binding_original_references(binding)
                    if binding is not None
                    else None
                ),
                original_reference_source_id=(
                    voice_binding_original_source_id(binding)
                    if binding is not None
                    else None
                ),
                playback_guard=partial(
                    self._check_current_voice_authority, authorities
                ),
            )
        self._settings_choice_changed()
        self._update()

    def _source_label(self, source_id: str | None) -> str:
        if source_id is None:
            return "automatic assignment"
        if source_id == "default":
            return "narrator fallback"
        if source_id.startswith("preset:"):
            return built_in_speaker_label(source_id.removeprefix("preset:"))
        voice = self._catalog_registry.resolve_source(source_id)
        return (
            voice_source_label(voice.source_character or voice.character)
            if voice
            else "Game voice"
        )

    def _capture_save(self, selections: tuple[tuple[VoiceGroup, str], ...]) -> None:
        self._selection_settings = self.settings_value
        self._selection_plan = self._candidate_plan
        self._selection_binding = self._recording_bindings.get(selections[0][1])
        self._saving_role = self.selected_role.strip()
        self._selection_engine_available = self._engine_available()

    def _check_narrator_authority(self) -> None:
        current = self.voice_library.binding("Narrator")
        if current != self._narrator_binding:
            raise ValueError(
                "Narrator voice changed. Select the voice again before playback."
            )
        if current is not None and current.source_sha256s:
            self.voice_library.reference_paths(current)
            selection = self.voice_panel.current_selection
            candidate = selection[1].narrator_candidate if selection else None
            if candidate is not None and not voice_binding_matches_references(
                current, candidate.reference_sha256s
            ):
                raise ValueError(
                    "Narrator reference changed. Select the voice again before playback."
                )

    def _selection_changed(self) -> None:
        self.voice_panel.update_reference_browser_visibility()
        binding = self._recording_bindings.get(self._selected_source() or "")
        if binding is not None:
            self.voice_panel.playback_guard = partial(
                self._check_saved_voice_authority, binding
            )
        elif self._selected_source() == "default":
            if self._mode != "narrator":
                self._narrator_binding = self.voice_library.binding("Narrator")
            self.voice_panel.playback_guard = self._check_narrator_authority
        else:
            self.voice_panel.playback_guard = None
        if not self._initializing:
            self._settings_choice_changed()
        self._update()

    def _selected_source(self) -> str | None:
        selection = (
            None if self.voice_panel.isHidden() else self.voice_panel.current_selection
        )
        return selection[2] if selection is not None else None

    def _check_saved_voice_authority(self, binding: VoiceBinding) -> None:
        current = self.voice_library.binding(
            binding.role, variant_key=binding.variant_key
        )
        if current != binding:
            raise ValueError(
                "Saved voice changed. Select the voice again before playback."
            )
        self.voice_library.reference_paths(binding)

    def _comparison_voice(self) -> tuple[VoiceBinding | None, str | None]:
        binding, source = self._saved_role_voice(
            self.selected_role, is_narrator(self.selected_role)
        )
        # An automatic voice can be anywhere in the donor's recording list.
        if source is None and self._mode == "own":
            voice = self._catalog_registry.voices.get(
                normalize_character_name(self.selected_role)
            )
            if voice:
                source = f"character:{normalize_character_name(voice.character)}"
        return binding, source

    def _selection_changed_from_saved(self) -> bool:
        selection = self.voice_panel.current_selection
        if self.voice_panel.isHidden() or selection is None:
            return False
        _plan, group, source = selection
        binding, saved = self._comparison_voice()
        if source == "automatic":
            return binding is not None
        if source == "default":
            return saved != "default"
        if saved in {None, "default"}:
            return True
        if source.startswith("preset:") or saved.startswith("preset:"):
            return source != saved
        candidate = next(
            (
                value
                for value in (*group.candidates, *group.candidate_inventory)
                if value.source_id == source
            ),
            None,
        )
        if candidate is None:
            return False
        if self.current_voice_runner.active or self._pending_current_voice is not None:
            return False
        if self.voice_panel.has_current_voice:
            return not self.voice_panel.matches_saved_voice(candidate)
        # Missing saved audio is not itself an edit; different references can replace it.
        if binding is not None and binding.source_sha256s:
            return not voice_binding_matches_references(
                binding, candidate.reference_sha256s
            )
        return source != saved

    def _settings_choice_changed(self) -> None:
        changed = self._selection_changed_from_saved()
        if changed != self._settings_dirty:
            self._settings_dirty = changed
            self.settingsChanged.emit(changed)
        self.voice_panel.refresh_save_action()

    def _source_changed(self, *, initial: bool = False) -> None:
        if self._initializing or self._closing or self._closed:
            return
        self._remember_recording_draft()
        self._recording_bindings = {}
        self._set_status("")
        mode = self._mode
        self.voice_panel.hide()
        self.voice_panel.playback_guard = None
        if mode == "story" and (group := self._story_group()) is not None:
            assert self._voice_context is not None
            self._show_plan_candidates(self._voice_context, group)
        elif mode in {"own", "saved", "donor"}:
            if (
                initial
                and self._game_donor_names is None
                and not self._suppress_auto_discovery
                and (
                    self._installation_root is not None or not self._selected_character
                )
            ):
                self.discover(cached_only=True)
            elif self._selected_character or mode == "saved":
                self._prepare()
            else:
                self._set_status("Choose a character to browse their recordings.")
        elif mode == "automatic":
            self._show_policy(
                "automatic",
                "Restore automatic voice matching"
                if self._has_binding
                else "Automatic voice matching",
            )
            if (
                initial
                and self._game_donor_names is None
                and not self._suppress_auto_discovery
                and not self._has_binding
            ):
                self.discover(cached_only=True)
        elif mode == "narrator":
            self._show_narrator()
        elif mode == "preset" and self._selected_preset:
            try:
                self._show_source(
                    narrator_preview_plan(
                        self.settings_value,
                        None,
                        self._selected_preset,
                        COMPARISON_PREVIEW_TEXT,
                    )
                )
            except (OSError, ValueError) as error:
                logger.exception("Unable to prepare built-in voice preview")
                self._set_status(str(error))
        self._update()
        self._settings_choice_changed()

    def _policy_group(self) -> VoiceGroup:
        role = self.selected_role.strip()
        return VoiceGroup(
            group_id=normalize_character_name(role),
            character=role,
            speakers=(role,),
            portrait=None,
            source_bank=None,
            source_voice_id=None,
            line_ids=(),
            sample_text=COMPARISON_PREVIEW_TEXT,
            alternate_sample_text=None,
            route="narrator",
            source_id="default",
            source_character=None,
            source_speaker=None,
            reference_sha256s=(),
            decision_context_sha256="",
            control_sha256="",
            resolution="player-voice-policy",
        )

    def _show_policy(self, source_id: str, label: str) -> None:
        group = self._policy_group()
        settings = self.settings_value
        plan = VoicePlan(
            job_id="voice-policy",
            created_at="",
            story_index_sha256="",
            voice_manifest=None,
            voice_manifest_sha256=None,
            synthesis_backend=settings.speech_backend,
            synthesis_model=settings.effective_tts_model,
            synthesis_language=settings.tts_language,
            synthesis_profile=settings.effective_tts_profile,
            pocket_voice_cloning=settings.speech_backend == "pocket-tts"
            and pocket_model.pocket_model_ready(settings.effective_tts_model),
            xtts_terms_accepted=settings.xtts_terms_accepted,
            synthesis_controls_sha256="",
            groups=(group,),
        )
        self._panel_draft_context = None
        self._candidate_plan = plan
        self.voice_panel.start_policy(
            plan, group_id=group.group_id, label=label, choice_id=source_id
        )

    def _show_source(self, plan: VoicePlan) -> None:
        self._show_character_plan(plan)
        if not self._engine_available():
            self.voice_panel.a_play.setEnabled(False)
            self._set_status(
                "Accept the XTTS model terms in Settings before previewing."
                if self.settings_value.speech_backend == "coqui-xtts"
                and not self.settings_value.xtts_terms_accepted
                else "This engine is not included in this package. Choose an available engine in Settings."
            )

    def _show_narrator(self) -> None:
        self._narrator_binding = self.voice_library.binding("Narrator")
        try:
            source = pregeneration_narrator_source_id(
                self.settings_value, voice_library=self.voice_library
            )
        except (ValueError, PregenerationVoiceError) as error:
            self._show_policy("default", "Use narrator's voice")
            self._set_status(str(error))
            return
        if source.startswith("preset:"):
            try:
                plan = narrator_preview_plan(
                    self.settings_value, None, source, COMPARISON_PREVIEW_TEXT
                )
                self._start_narrator_panel(plan)
            except ValueError as error:
                self._show_policy("default", "Use narrator's voice")
                self._set_status(str(error))
            return
        self._start(
            "narrator",
            "Loading the saved narrator reference...",
            self._narrator_plan,
            self.settings_value,
        )

    def _narrator_plan(
        self,
        settings: AppSettings,
        role: str = "Narrator",
        *,
        binding: VoiceBinding | None = None,
    ) -> VoicePlan:
        binding = binding or self.voice_library.binding(
            role, variant_key=self.voice_library.linked_variant_key(role)
        )
        source_id = voice_binding_source_id(
            compatible_voice_binding(binding, settings.speech_backend)
        )
        voice: CharacterVoice | None
        if binding is not None and binding.source_sha256s and source_id:
            voice = recorded_library_voice(
                self.voice_library.read_snapshot(), binding, source_id
            )
        else:
            registry = registry_with_voice_library(
                self._catalog_registry, self.voice_library, role=role
            )
            voice = (
                registry.resolve_source(source_id)
                if source_id
                else registry.resolve(role)
            )
        if (
            settings.speech_backend == "zonos3-mini"
            and is_narrator(role)
            and (voice is None or not voice.references)
            and source_id in {None, default_voice_choice_id}
        ):
            if not settings.tts_speaker_wav:
                return narrator_preview_plan(
                    settings, None, default_voice_choice_id, COMPARISON_PREVIEW_TEXT
                )
            path = Path(settings.tts_speaker_wav).expanduser()
            voice = CharacterVoice("Narrator", path.stem, reference=path)
        if voice is None or not voice.references:
            raise ValueError(f"Choose an available {role} voice before previewing it")
        return self._recording_plan(settings, voice, binding)

    def _recording_plan(
        self,
        settings: AppSettings,
        voice: CharacterVoice,
        binding: VoiceBinding | None = None,
    ) -> VoicePlan:
        # Concurrent current/candidate loads must never rewrite audio being read.
        folder = Path(mkdtemp(prefix="reference-", dir=self._narrator_directory.name))
        names = []
        for index, reference in enumerate(voice.references):
            if self.cancellation.is_set():
                raise RuntimeError("Narrator selection cancelled")
            name = f"reference-{index}.wav"
            (folder / name).write_bytes(read_voice_reference_bytes(voice, reference))
            names.append(name)
        manifest = folder / "manifest.json"
        write_voice_manifest(
            manifest,
            {
                "version": 2,
                "voices": [
                    {
                        "character": voice.character,
                        "speaker": voice.speaker,
                        "references": names,
                        "vntts.source_character": voice.source_character
                        or voice.character,
                    }
                ],
            },
        )
        plan = narrator_preview_plan(
            settings,
            manifest,
            f"character:{normalize_character_name(voice.character)}",
            COMPARISON_PREVIEW_TEXT,
            voice.reference_transcript,
        )
        if binding is not None:
            group = plan.groups[0]
            candidate = group.candidates[0].with_binding(binding)
            plan = replace(plan, groups=(replace(group, candidates=(candidate,)),))
        return plan

    def _start_narrator_panel(self, plan: VoicePlan) -> None:
        candidate = plan.groups[0].candidates[0]
        group = replace(
            plan.groups[0],
            character=self.selected_role,
            speakers=(self.selected_role,),
            candidates=(),
            candidate_inventory=(),
            narrator_candidate=candidate,
        )
        self._start_voice_panel(replace(plan, groups=(group,)), group_id=group.group_id)

    def _story_group(self) -> VoiceGroup | None:
        return self._role_groups.get(normalize_character_name(self.selected_role))

    def _show_plan_candidates(self, plan: VoicePlan, group: VoiceGroup) -> None:
        try:
            self._start_voice_panel(
                plan,
                group_id=group.group_id,
                selected_reference_cache_only=True,
            )
        except (ValueError, VoiceAuditionUIError) as error:
            self.voice_panel.hide()
            self._set_status(f"{error}. Choose another voice or use the narrator.")

    def _load_game_donors(self, *_args: object, explicit: bool = False) -> None:
        if (
            self._game_donor_names is not None
            or (self._suppress_auto_discovery and not explicit)
            or self._closing
            or self.runner.active
        ):
            return
        self._start(
            "discover-donors",
            "Finding character voices...",
            partial(self.importer.narrator_characters, cached_only=True),
            self.cancellation,
            None,
        )

    def _populate_donors(self) -> None:
        selected = self._selected_donor
        donors = (
            {key: voices[0].donor_name for key, voices in self._catalog.donors.items()}
            if self._catalog
            else {}
        )
        for key, bindings in self._saved_donors.items():
            donors.setdefault(key, voice_binding_label(bindings[0]) or bindings[0].role)
        if self._voice_context is not None:
            for group in self._voice_context.groups:
                name = group.routing_role or group.character
                donors.setdefault(f"character:{normalize_character_name(name)}", name)
        self._game_donors = {}
        for name in self._game_donor_names or ():
            key = f"character:{normalize_character_name(name)}"
            self._game_donors[key] = name
            donors.setdefault(key, name)
        self._donor_choices = {
            key: name
            for key, name in sorted(donors.items(), key=lambda item: item[1].casefold())
            if normalize_character_name(name) and not is_narrator(name)
        }
        self._selected_donor = selected if selected in self._donor_choices else None
        if self.voice_menu.isVisible():
            self._populate_voice_menu()

    def discover(
        self, installation_root: Path | None = None, *, cached_only: bool = False
    ) -> None:
        if self.runner.active or self._closing:
            return
        if installation_root is not None:
            self._installation_root = installation_root
        self._start(
            "discover-cached" if cached_only else "discover",
            "Finding character voices...",
            partial(self.importer.narrator_characters, cached_only=True)
            if cached_only
            else self.importer.narrator_characters,
            self.cancellation,
            installation_root,
        )

    def _prepare(self) -> None:
        if self.runner.active:
            return
        donor = self._selected_donor
        local_bindings = self._saved_donors.get(donor or "", [])
        binding, _ = self._saved_role_voice(
            self.selected_role, is_narrator(self.selected_role)
        )
        if self._mode == "saved" and binding:
            local_bindings = [binding, *(b for b in local_bindings if b != binding)]
        self._start(
            "recordings",
            "Loading recordings...",
            self._donor_recordings,
            self.settings_value,
            self._game_donors.get(donor or ""),
            self._catalog if self._catalog and donor in self._catalog.donors else None,
            donor,
            local_bindings,
            self._mode == "saved",
        )

    def _donor_recordings(
        self,
        settings: AppSettings,
        game_character: str | None,
        catalog: VoiceCatalog | None,
        donor: str,
        bindings: list[VoiceBinding],
        saved_first: bool,
    ) -> tuple[VoicePlan, dict[str, VoiceBinding]]:
        plans: list[VoicePlan] = []
        owners: dict[tuple[tuple[str, ...], str | None], VoiceBinding] = {}
        errors: list[Exception] = []
        if catalog:
            try:
                plans.append(
                    imported_character_preview_plan(
                        settings,
                        catalog,
                        donor,
                        COMPARISON_PREVIEW_TEXT,
                    )
                )
            except (OSError, ValueError, PregenerationVoiceError) as error:
                errors.append(error)
        game = None
        source = None
        if game_character:
            try:
                source = self.importer.open_game_voice_references(
                    game_character,
                    self.cancellation,
                    progress=self.decoderProgress.emit,
                    speech_backend=settings.speech_backend,
                )
                game = self._prepare_character_plan(source, game_character, settings)
                if game is not None:
                    plans.append(game)
            except (
                GameContentImportError,
                OSError,
                ValueError,
                PregenerationVoiceError,
                DecoderSetupRequired,
            ) as error:
                errors.append(error)
        for index, binding in enumerate(bindings):
            if self.cancellation.is_set():
                raise RuntimeError("Voice selection cancelled")
            try:
                saved = self._narrator_plan(settings, binding.role, binding=binding)
                candidate = replace(
                    saved.groups[0].candidates[0], candidate_origin="saved"
                )
                # The installed inventory has no WAV digest until decoding. A
                # stored reference remembers its exact original game route.
                original = voice_binding_original_source_id(binding)
                if game and game.deferred_reference and original:
                    routes = game.groups[0].candidates_by_source
                    route = routes.get(original)
                    if (
                        route is None
                        and original.startswith("character:gamereference")
                        and len(candidate.reference_sha256s) == 1
                        and source is not None
                        and not isinstance(source, Path)
                    ):
                        key = original, candidate.reference_sha256s[0]
                        route = routes.get(source.previous_recording_ids.get(key, ""))
                    if route:
                        candidate = replace(
                            candidate,
                            source_bank=route.source_bank,
                            source_line_ids=route.source_line_ids,
                        )
                saved = replace(
                    saved, groups=(replace(saved.groups[0], candidates=(candidate,)),)
                )
                if not voice_binding_matches_references(
                    binding, candidate.reference_sha256s
                ):
                    raise ValueError("Saved voice changed. Reopen the voice editor.")
            except (ValueError, OSError, PregenerationVoiceError) as error:
                if index == 0 and saved_first:
                    raise
                errors.append(error)
                continue
            owners.setdefault(
                (candidate.reference_sha256s, candidate.reference_transcript), binding
            )
            if index == 0 and saved_first:
                plans.insert(0, saved)
            else:
                plans.append(saved)
        if not plans:
            if errors:
                raise errors[0]
            raise ValueError("No recordings found. Choose another character.")
        for failure in errors:
            logger.warning("Some character recordings are unavailable: %s", failure)
        merged = merge_voice_plans(*plans)
        return merged, {
            row.source_id: owners[row.reference_sha256s, row.reference_transcript]
            for row in merged.groups[0].candidates
            if row.candidate_origin == "saved"
        }

    def _prepare_character_plan(
        self,
        source: GameVoiceReferenceSession | Path,
        character: str,
        settings: AppSettings,
    ) -> VoicePlan | None:
        if isinstance(source, Path):
            return game_character_preview_plan(
                settings, source, character, COMPARISON_PREVIEW_TEXT
            )

        def prepare(
            source_id: str, for_cloning: bool, cancel_event: Cancellation | None
        ) -> Path:
            try:
                return self.importer.prepare_game_voice_reference(
                    source,
                    source_id,
                    cancel_event or self.cancellation,
                    for_cloning=for_cloning,
                    progress=self.playbackProgress.emit,
                )
            except DecoderSetupRequired as error:
                self.decoderSetupRequested.emit(error)
                raise
            finally:
                self.playbackProgress.emit("")

        return game_character_inventory_plan(
            settings, source, COMPARISON_PREVIEW_TEXT, prepare
        )

    def _show_character_plan(self, plan: VoicePlan) -> None:
        binding, saved = self._comparison_voice()
        if binding and binding.source_sha256s:
            stored = voice_binding_source_id(binding)
            if stored in plan.groups[0].candidates_by_source:
                saved = stored
        group = replace(
            plan.groups[0],
            character=self.selected_role,
            speakers=(self.selected_role,),
            source_id=(
                saved
                if saved
                and any(
                    candidate.source_id == saved
                    for candidate in plan.groups[0].candidates
                )
                else plan.groups[0].source_id
            ),
        )
        plan = replace(plan, groups=(group,))
        self._start_voice_panel(
            plan,
            group_id=group.group_id,
            selected_reference_cache_only=True,
        )

    def _source_context(self) -> VoiceDraftContext:
        return self.selected_role, self._voice_source_choice()

    def _start(
        self,
        operation: str,
        message: str,
        function: Callable[..., object],
        *arguments: object,
    ) -> None:
        if self.runner.active:
            return
        self._operation = operation
        self._operation_context = self._source_context()
        self.cancellation.clear()
        if operation != "discover-donors":
            self._set_status(message)
        self.runner.start(function, *arguments)
        self._update()

    def _finished(self, result: object, error: Exception | None) -> None:
        if self._closing:
            self._finish_close()
            return
        operation = self._operation
        self._operation = None
        if self._operation_context != self._source_context():
            self._source_changed()
            return
        if error is not None:
            self._operation_failed(operation, error)
            return
        if operation != "discover-donors":
            self._set_status("")
        if operation in {"discover", "discover-cached", "discover-donors"}:
            self._discovery_finished(result, operation)
        elif operation == "recordings":
            plan, self._recording_bindings = cast(
                tuple[VoicePlan, dict[str, VoiceBinding]], result
            )
            self._show_source(plan)
        elif operation == "narrator" and isinstance(result, VoicePlan):
            self._start_narrator_panel(result)
        self._update()

    def _operation_failed(self, operation: str | None, error: Exception) -> None:
        if operation in {"discover", "discover-cached", "discover-donors"}:
            self._game_donor_names = ()
            if (
                operation != "discover-donors"
                and self._mode in {"donor", "own", "saved"}
                and (self._selected_character or self._mode == "saved")
            ):
                self._prepare()
                return
            if self._donor_choices or self._preset_choices:
                self._set_status(
                    "Game voices unavailable. Local voices are still available."
                )
                self._update()
                return
        if isinstance(error, DecoderSetupRequired) and confirm_decoder_setup(
            self, error
        ):
            self.importer.allow_decoder_homebrew = True
            self._prepare()
            return
        if operation == "narrator":
            self._show_policy("default", "Use narrator's voice")
        self._set_status(f"{error}\nRetry or cancel. Nothing was assigned.")
        self._update()

    def _deferred_decoder_setup(self, error: DecoderSetupRequired) -> None:
        if not self._closing and confirm_decoder_setup(self, error):
            self.importer.allow_decoder_homebrew = True

    def _discovery_finished(self, result: object, operation: str) -> None:
        if not isinstance(result, tuple) or not all(
            isinstance(value, str) for value in result
        ):
            self._set_status("Game importer returned invalid character names")
            return
        self._game_donor_names = result
        self._populate_donors()
        self._remember_known_installation()
        if operation == "discover-donors":
            return
        if (
            self._mode == "automatic"
            and not self._has_binding
            and self._has_own_recordings()
        ):
            self._choose("own", self._own_donor)
        elif self._mode in {"donor", "own", "saved"} and (
            self._selected_character or self._mode == "saved"
        ):
            self._prepare()
        elif not result and operation == "discover":
            self._set_status(
                "No voiced characters found in the game. Local voices are still available."
                if self._donor_choices or self._preset_choices
                else "No voiced characters found. Check Voice libraries."
            )

    def remember_many(self, selections: tuple[tuple[VoiceGroup, str], ...]) -> None:
        if len(selections) != 1:
            raise ValueError("Choose one role at a time")
        group, source_id = selections[0]
        settings = self._selection_settings
        role = self._saving_role
        if self._selection_binding is not None:
            self._check_saved_voice_authority(self._selection_binding)
        if self.voice_draft is not None:
            self.voice_draft = VoiceBindingDraft()
        if source_id == "automatic":
            self.voice_library.clear(
                role,
                variant_key=self.voice_library.linked_variant_key(role),
                rollback=self.voice_draft,
            )
            self.result_settings = settings.updated(
                tts_speaker_wav=None if is_narrator(role) else settings.tts_speaker_wav
            )
            return
        if source_id == "default" or source_id.startswith("preset:"):
            if source_id.startswith("preset:") and source_id.removeprefix(
                "preset:"
            ) not in built_in_speakers(
                settings.speech_backend, settings.effective_tts_model
            ):
                raise ValueError(
                    "This built-in voice is unavailable with the selected model. Choose another voice."
                )
            remember_voice_binding(
                self.voice_library,
                self._catalog_registry,
                role,
                source_id,
                variant_key=self.voice_library.linked_variant_key(role),
                method="manual",
                evidence={"selected_in": "voice-picker"},
                algorithm="voice-picker-v1",
                rollback=self.voice_draft,
            )
            self.result_settings = settings.updated(
                tts_speaker_wav=None if is_narrator(role) else settings.tts_speaker_wav
            )
            return
        if (
            settings.speech_backend == "pocket-tts"
            and not pocket_model.pocket_model_ready(settings.effective_tts_model)
        ):
            raise ValueError(
                "Add voice cloning to Pocket TTS in Settings > Models before saving a game voice."
            )
        if not self._selection_engine_available:
            raise ValueError(
                "Choose an available engine and accept its model terms in Settings"
            )
        plan = self._selection_plan
        if plan.deferred_reference is not None:
            plan, group = plan.deferred_reference(
                plan, group, source_id, for_cloning=True, cancel_event=self.cancellation
            )
            source_id = group.source_id
        candidate = next(
            (
                value
                for value in (*group.candidates, *group.candidate_inventory)
                if value.source_id == source_id
            ),
            None,
        )
        if candidate is None:
            raise ValueError("Choose a checked voice candidate")
        if self._selection_binding is not None and not voice_binding_matches_references(
            self._selection_binding, candidate.reference_sha256s
        ):
            raise ValueError("Saved voice changed. Reopen the voice editor.")
        self._bind_voice_candidate(settings, role, source_id, candidate, plan)
        if self._selection_binding is not None:
            # The audition manifest for a library recording expires with this dialog.
            assert self.result_settings is not None
            self.result_settings = self.result_settings.updated(
                voice_manifest=settings.voice_manifest
            )

    def _bind_voice_candidate(
        self,
        settings: AppSettings,
        role: str,
        source_id: str,
        candidate: VoiceCandidate,
        plan: VoicePlan,
    ) -> None:
        manifest = plan.voice_manifest
        if manifest is None:
            raise ValueError("Choose a checked voice manifest")
        context: dict[str, object] = {}
        if (
            self.binder is bind_voice_library_selection
            or getattr(self.binder, "func", None) is bind_voice_library_selection
        ):
            context.update(
                root=self.voice_library.root,
                rollback=self.voice_draft,
                reference_transcript=candidate.reference_transcript,
                source_excerpts=candidate.source_excerpts,
                source_line_ids=candidate.source_line_ids,
                source_bank=candidate.source_bank,
                expected_reference_sha256s=candidate.reference_sha256s,
                plan=plan,
            )
        else:
            registry = voice_catalog_for_manifest(manifest, plan).registry
            selected = registry.resolve_source(source_id)
            if (
                selected is None
                or tuple(sha256_file(path) for path in selected.references)
                != candidate.reference_sha256s
            ):
                raise ValueError(
                    "Selected voice reference changed. Reopen the voice editor."
                )
        if not is_narrator(role):
            context["target_character"] = role
        self.result_settings = self.binder(
            settings,
            manifest,
            source_id,
            candidate.source_character,
            **context,
        )

    def _saved(self) -> None:
        self._closing = True
        self._panel_cancelled = True
        self.voice_panel.shutdown()
        self._finish_close()

    def _save_failed(self) -> None:
        # The panel defers cancellation while a save is in flight.
        if self._closing:
            self.voice_panel.cancel()

    def _panel_finished(self) -> None:
        self._panel_cancelled = True
        if self._closing:
            self.voice_panel.shutdown()
            self._finish_close()

    def _finish_close(self) -> None:
        if (
            self._closed
            or not self._closing
            or self.active
            or not self._panel_cancelled
        ):
            return
        self._closed = True
        if self._narrator_directory is not None:
            self._narrator_directory.cleanup()
        if self.result_settings is not None:
            super().accept()
        else:
            super().reject()

    def reject(self) -> None:
        if self._closed:
            super().reject()
            return
        self._closing = True
        self.cancellation.set()
        self._set_status("Cancelling. Waiting for voice operations to stop...")
        self.voice_panel.cancel()
        self._finish_close()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._closed:
            super().closeEvent(event)
        else:
            event.ignore()
            self.reject()

    def _engine_available(self) -> bool:
        backend = self.settings_value.speech_backend
        return (
            backend != "coqui-xtts" or self.settings_value.xtts_terms_accepted
        ) and self.settings_value.live_model_choice in self.model_setup.ready_models(
            self.settings_value
        )

    def _update_voice_heading(self) -> None:
        mode = self._mode
        names = (
            self.voice_panel.reference_source_names
            if not self.voice_panel.isHidden()
            else ()
        )
        if mode == "automatic":
            label = "Automatic"
        elif mode == "narrator":
            label = "Narrator"
        elif mode == "preset":
            label = self._preset_choices.get(
                self._selected_preset or "", "Choose voice…"
            )
        elif self._selected_character:
            label = self._selected_character
        elif names:
            label = names[0]
        elif mode == "saved":
            binding, _source = self._saved_role_voice(
                self.selected_role, is_narrator(self.selected_role)
            )
            label = (
                voice_binding_label(binding) if binding else None
            ) or "Choose voice…"
        else:
            label = "Choose voice…"
        if label != self._voice_heading_name:
            self._voice_heading_name = label
            self.voice_heading.setText(label.replace("&", "&&"))
            self.voice_heading.setIcon(self._voice_icon(label))
        description = f"Switch voice, currently {label}"
        if names:
            description += f"\nRecordings: {', '.join(names)}"
        if self.runner.active and self._operation_context == self._source_context():
            description += "\nLoading references..."
        elif not names and mode not in {"automatic", "narrator", "preset"}:
            description += "\nNo reference recordings available"
        self.voice_heading.setAccessibleName(f"Switch voice, currently {label}")
        self.voice_heading.setToolTip(description)

    @property
    def _own_donor(self) -> str:
        identity = normalize_character_name(self.selected_role)
        voice = self._catalog_registry.voices.get(identity)
        return voice.donor_id if voice else f"character:{identity}"

    def _has_own_recordings(self) -> bool:
        return (
            not is_narrator(self.selected_role)
            and self._own_donor in self._donor_choices
        )

    def _update(self, *_args: object) -> None:
        self._update_voice_heading()
        self._show_recording_view()
        selection = (
            None if self.voice_panel.isHidden() else self.voice_panel.current_selection
        )
        if selection is not None:
            plan = selection[0]
            backend, model, cloning = (
                plan.synthesis_backend,
                plan.synthesis_model,
                plan.pocket_voice_cloning,
            )
        else:
            backend, model, cloning = (
                self.settings_value.speech_backend,
                self.settings_value.effective_tts_model,
                self.settings_value.speech_backend == "pocket-tts"
                and pocket_model.pocket_model_ready(
                    self.settings_value.effective_tts_model
                ),
            )
        self.tts_model_label.setText(
            speech_model_label(backend, model, pocket_cloning=cloning)
        )
        self.tts_model_label.setToolTip(
            engine_model_label(backend, model, pocket_cloning=cloning)
        )
        idle = not self.active and not self._closing
        self.pocket_setup.setVisible(
            self.settings_value.speech_backend == "pocket-tts"
            and not self.pocket_setup.is_ready
            and self._mode not in {"preset", "automatic"}
            and bool(self.voice_panel.reference_source_names)
        )
        self.pocket_setup.setEnabled(idle)
        narrator = is_narrator(self.selected_role)
        self.use_narrator.setVisible(not narrator)
        self.reset_automatic.setVisible(not narrator)
        self.find_game_voices.setVisible(self._game_donor_names == ())
        # A local catalog lookup belongs in the popup. Expanding the editor's
        # status area would move the button out from under the pointer.
        finding = self.runner.active and self._operation == "discover-donors"
        self.voice_search.setPlaceholderText(
            "Finding character voices…" if finding else "Find a voice"
        )
        self.progress.setVisible(self.runner.active and not finding)
        for control in (
            self.role_heading,
            self.role,
            self.find_game_voices,
            self.voice_heading,
            self.voice_search,
            self.voice_choices,
            self.use_narrator,
            self.reset_automatic,
        ):
            control.setEnabled(idle)
        if idle and self._voice_focus_pending and self.voice_menu.isVisible():
            QTimer.singleShot(0, self.voice_menu, self._focus_voice_menu)
