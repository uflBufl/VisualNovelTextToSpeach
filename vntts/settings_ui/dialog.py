"""Desktop settings controls and interaction with the editor."""

import sys
from collections.abc import Callable
from functools import partial

from PySide6.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from vntts.action_icons import set_action_icon
from vntts.application_directories import application_name
from vntts.capture.targets import list_windows
from vntts.capture.ui.picker import GameWindowPicker
from vntts.configuration_apply import EDIT_READING_AREAS
from vntts.data_folder_ui import DataFolderPanel
from vntts.durable_settings import CaptureAreaEdits
from vntts.game_pack import game_pack_component_paths
from vntts.hotkey_ui import HotkeyRecorder, hotkey_recording_errors
from vntts.inline_notice import NoticeFrame
from vntts.model_download_ui import ModelCatalogPanel, ModelSetup
from vntts.model_picker_ui import InstalledModelPicker
from vntts.ocr.regions import DialogRegion
from vntts.ocr.ui.language import OcrLanguagePicker
from vntts.pregeneration.jobs.voices import resolve_pregeneration_settings
from vntts.reading.auto_advance_policy import (
    AUTO_ADVANCE_LABEL,
    auto_advance_control_state,
    auto_advance_key_labels,
    auto_advance_next_step,
)
from vntts.reading.ui.areas import ReadingAreas, ReadingAreasSummary
from vntts.release_backends import speech_model_selection
from vntts.section_button import SectionButton
from vntts.settings import (
    AppSettings,
    audio_source_policy_labels,
    capture_target_identity,
    content_path_setting_names,
    is_reverse1999_window,
    resolve_content_path,
    theme_modes,
)
from vntts.settings_ui.draft import ContentDrafts, read_draft, read_settings
from vntts.settings_ui.game_pack import GamePackCheck
from vntts.settings_ui.navigation import SettingsNavigation
from vntts.settings_ui.validation import settings_errors
from vntts.speech.backends.coqui.models import DEFAULT_XTTS
from vntts.speech.backends.moss.profiles import default_moss_tts_model
from vntts.speech.presentation import reading_policy_label
from vntts.theme import add_section_heading, heading_label
from vntts.ui_text import add_composite_form_row as _add_composite_form_row
from vntts.ui_text import make_text_copyable
from vntts.voices import find_default_voice_manifest

ValidationError = tuple[QWidget, str]


class SettingsDialog(QDialog):
    def __init__(
        self,
        settings: AppSettings,
        parent: QWidget | None = None,
        *,
        dialogue_region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        remembered_capture_areas: Callable[
            [str, str], tuple[DialogRegion | None, DialogRegion | None]
        ]
        | None = None,
        remembered_game_content: Callable[[str, str | None], dict[str, str | None]]
        | None = None,
        moss_runtime_action: QAction | None = None,
        model_setup: ModelSetup | None = None,
    ) -> None:
        super().__init__(parent)
        self.remembered_capture_areas = remembered_capture_areas
        self.moss_runtime_action = moss_runtime_action
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self.dialogue_region = dialogue_region
        self.story_region = story_region
        self._area_drafts: dict[tuple[str, str | None], ReadingAreas] = {}
        self._initialize_settings(settings)
        window_layout = self._build_capture_controls(settings)
        self._build_engine_controls(settings)
        self._build_speech_routing_controls(settings)
        self._build_playback_controls(settings)
        self._build_application_controls(settings)
        self._build_settings_content(
            self._build_capture_form(window_layout),
            self._build_speech_form(),
            self._build_playback_form(),
            self._build_shortcuts_form(),
            self._build_application_form(),
        )
        self._build_dialog_layout()
        self.content_drafts = ContentDrafts(
            settings, self._content_values(), remembered_game_content
        )
        self._connect_controls()

    def _initialize_settings(self, settings: AppSettings) -> None:
        self.original_settings = settings
        self._live_model_selected = settings.live_model_selected
        self.pack_check = GamePackCheck(self)
        self.pack_check.finished.connect(self._finish_save)
        self.setWindowTitle(f"{application_name} settings")

    def _build_capture_controls(self, settings: AppSettings) -> QHBoxLayout:
        self.read_hotkey = HotkeyRecorder(settings.read_hotkey)
        self.live_hotkey = HotkeyRecorder(settings.live_hotkey)
        self.hotkey_recorders = (
            self.read_hotkey,
            self.live_hotkey,
        )
        self.retain_uncertain_frames = QCheckBox(
            "Save uncertain frames for OCR diagnostics"
        )
        self.retain_uncertain_frames.setChecked(settings.retain_uncertain_frames)
        self.capture_mode = QComboBox()
        self.capture_mode.addItem("Screen region", "screen")
        self.capture_mode.addItem("Selected game window", "window")
        self.capture_mode.setCurrentIndex(
            max(0, self.capture_mode.findData(settings.capture_mode))
        )
        self.game_window = GameWindowPicker()
        self.game_window.popup_requested.connect(self.refresh_windows)
        self.game_window.setAccessibleName("Game window")
        self.game_window.setAccessibleDescription(
            "Game window used for text recognition"
        )
        if settings.game_window_title:
            self.game_window.addItem(settings.game_window_title)
            self.game_window.setCurrentText(settings.game_window_title)
        self.game_window_help = QLabel()
        self.game_window_help.setWordWrap(True)
        refresh_windows_button = QPushButton("Refresh")
        set_action_icon(refresh_windows_button, "refresh-cw")
        refresh_windows_button.setToolTip("Refresh game windows")
        refresh_windows_button.setAccessibleName("Refresh game windows")
        refresh_windows_button.setAccessibleDescription(
            "Reload the list of capturable game windows"
        )
        refresh_windows_button.clicked.connect(self.refresh_windows)
        window_layout = QHBoxLayout()
        window_layout.addWidget(self.game_window, 1)
        refresh_windows_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        window_layout.addWidget(refresh_windows_button)
        self.refresh_windows_button = refresh_windows_button
        return window_layout

    def _build_engine_controls(self, settings: AppSettings) -> None:
        self.tts_model = QLineEdit(settings.tts_model or "")
        self.offline_tts_model = QLineEdit(settings.offline_tts_model or "")
        self.offline_tts_model.setAccessibleName("Offline preparation model")
        self.speech_backend = InstalledModelPicker()
        self.speech_backend.setAccessibleName("Live reading engine")
        self.offline_speech_backend = InstalledModelPicker()
        self.offline_speech_backend.setAccessibleName("Offline preparation engine")
        self._live_choice = settings.live_model_choice
        self._offline_choice = settings.offline_model_choice
        self._refresh_ready_models()
        self.audio_source_policy = QComboBox()
        for policy, label in audio_source_policy_labels.items():
            self.audio_source_policy.addItem(label, policy)
        self.audio_source_policy.setCurrentIndex(
            max(
                0,
                self.audio_source_policy.findData(settings.audio_source_policy),
            )
        )
        self.ocr_minimum_confidence = QSpinBox()
        self.ocr_minimum_confidence.setRange(0, 100)
        self.ocr_minimum_confidence.setSuffix("%")
        self.ocr_minimum_confidence.setValue(settings.ocr_minimum_confidence)

    def _refresh_ready_models(self) -> None:
        settings = self.original_settings
        for combo, current, scope, model in (
            (self.speech_backend, self._live_choice, settings, self.tts_model.text()),
            (
                self.offline_speech_backend,
                self._offline_choice,
                resolve_pregeneration_settings(settings),
                self.offline_tts_model.text(),
            ),
        ):
            engine, selected_model = speech_model_selection(current, model or None)
            ready = self.model_setup.ready_models(
                scope.updated(speech_backend=engine, tts_model=selected_model)
            )
            selected = (
                current
                if combo is self.offline_speech_backend or self._live_model_selected
                else None
            )
            fresh_live_choice = (
                combo is self.speech_backend and not self._live_model_selected
            )
            combo.set_models(ready, selected, select_only=fresh_live_choice)
            if fresh_live_choice and (choice := combo.currentData()):
                self._remember_live_choice(choice)
        if hasattr(self, "speech_form"):
            self.update_speech_backend_controls()
            self.update_validation_summary()
            if self._model_catalog is not None:
                self._sync_catalog_selection()

    def _sync_catalog_selection(self) -> None:
        self.model_catalog.set_selection(
            ModelCatalogPanel.LIVE,
            self.speech_backend.currentData(),
            self.tts_model.text().strip(),
        )
        self.model_catalog.set_selection(
            ModelCatalogPanel.STORY,
            self.offline_speech_backend.currentData(),
            self.offline_tts_model.text().strip(),
        )

    def _select_catalog_model(self, role: str, choice: str, model: str | None) -> None:
        if role == ModelCatalogPanel.LIVE:
            self._remember_live_choice(choice)
            self.tts_model.setText(model or "")
        else:
            self._offline_choice = choice
            self.offline_tts_model.setText(model or "")
        self._refresh_ready_models()

    def _remember_live_choice(self, choice: str) -> None:
        if self._live_choice != choice:
            self.tts_model.setText(speech_model_selection(choice)[1] or "")
        self._live_choice = choice
        self._live_model_selected = True

    def _live_choice_changed(self) -> None:
        if choice := self.speech_backend.currentData():
            self._remember_live_choice(choice)
        self.update_speech_backend_controls()

    def select_section(self, title: str) -> None:
        self.navigation.select(title)
        if title == "Speech":
            target = (
                self.speech_backend
                if self.speech_backend.count()
                else self.add_model_button
            )
            target.setFocus()

    def _build_speech_routing_controls(self, settings: AppSettings) -> None:
        self.ocr_language = OcrLanguagePicker(settings.ocr_language)
        self.area_summary = ReadingAreasSummary()
        self.area_summary.edit_button.clicked.connect(self._request_area)
        self.detect_anecdotes = QCheckBox("Detect Reverse: 1999 anecdotes")
        self.detect_anecdotes.setChecked(settings.detect_anecdotes)
        self.detect_anecdotes.setToolTip(
            "Enable scene text in Edit reading areas to read scrolling anecdote pages. "
            "Turning this off keeps regular dialogue and scene text available."
        )
        self.detect_anecdotes.setAccessibleDescription(self.detect_anecdotes.toolTip())
        self.tts_language = QLineEdit(settings.tts_language or "")
        default_voice_manifest = (
            None if settings.voice_manifest else find_default_voice_manifest()
        )
        self.game_pack = QLineEdit(settings.game_pack or "")
        self.voice_manifest = QLineEdit(
            settings.voice_manifest
            or (str(default_voice_manifest) if default_voice_manifest else "")
        )
        self.story_index = QLineEdit(settings.story_index or "")
        self.live_sequence_plan = QLineEdit(settings.live_sequence_plan or "")
        self.live_sequence_mode = QComboBox()
        self.live_sequence_mode.addItem("Disabled", "off")
        self.live_sequence_mode.addItem(
            "Shadow diagnostics (does not control speech)", "shadow"
        )
        self.live_sequence_mode.addItem(
            "Canonical audio + guarded auto advance (recommended)", "audio-auto"
        )
        self.live_sequence_mode.addItem(
            "Canonical audio routing (manual recovery)", "audio-manual"
        )
        self.live_sequence_mode.setCurrentIndex(
            max(0, self.live_sequence_mode.findData(settings.live_sequence_mode))
        )
        self.live_speaker_corpus = QLineEdit(settings.live_speaker_corpus or "")
        self.generated_audio_manifest = QLineEdit(
            settings.generated_audio_manifest or ""
        )

    def _build_playback_controls(self, settings: AppSettings) -> None:
        self.tts_profile = QComboBox()
        self.tts_profile.addItems(["stable", "natural", "expressive"])
        self.tts_profile.setCurrentText(settings.tts_profile)
        self.output_volume = QSpinBox()
        self.output_volume.setRange(0, 100)
        self.output_volume.setSuffix("%")
        self.output_volume.setAccessibleName("Output volume")
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setAccessibleName("Output volume")
        self.volume_slider.setRange(
            self.output_volume.minimum(), self.output_volume.maximum()
        )
        self.volume_slider.valueChanged.connect(self.output_volume.setValue)
        self.output_volume.valueChanged.connect(self.volume_slider.setValue)
        self.output_volume.setValue(settings.output_volume_percent)
        self.speech_rate = QSpinBox()
        self.speech_rate.setRange(50, 150)
        self.speech_rate.setSuffix("%")
        self.speech_rate.setValue(settings.speech_rate_percent)
        self.speech_rate.setToolTip(
            "Speed changes are supported by Coqui XTTS. Prepared audio requires 100%."
        )
        self.speech_rate.setAccessibleDescription(self.speech_rate.toolTip())
        self.reset_speech_rate = QPushButton("Reset to 100%")
        set_action_icon(self.reset_speech_rate, "refresh-cw")
        self.reset_speech_rate.setAutoDefault(False)
        self.reset_speech_rate.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.reset_speech_rate.setToolTip(
            "Use the normal speed required for prepared audio"
        )
        self.reset_speech_rate.setEnabled(self.speech_rate.value() != 100)
        self.reset_speech_rate.clicked.connect(lambda: self.speech_rate.setValue(100))
        self.speech_rate_notice = QLabel()
        self.speech_rate_notice.setWordWrap(True)
        self.speech_rate.valueChanged.connect(self.update_speech_rate_controls)
        self.auto_advance = QCheckBox(AUTO_ADVANCE_LABEL)
        self.auto_advance.setChecked(settings.auto_advance_enabled)
        self.speak_anecdote_hints = QCheckBox("Speak anecdote choices and action hints")
        self.speak_anecdote_hints.setChecked(settings.speak_anecdote_hints)
        self.speak_anecdote_hints.setToolTip(
            "In Reverse: 1999, the narrator reads choices and action hints aloud. "
            "You still make choices and interact with objects in the game."
        )
        self.speak_anecdote_hints.setAccessibleDescription(
            self.speak_anecdote_hints.toolTip()
        )
        self.auto_advance_reason = QLabel()
        self.auto_advance_reason.setWordWrap(True)
        self.auto_advance_reason.setAccessibleName("Auto advance availability")
        self.speaker_announcement_mode = QComboBox()
        self.speaker_announcement_mode.addItem("Disabled", "off")
        self.speaker_announcement_mode.addItem(
            "Narrator fallback roles only", "narrator-fallback-roles"
        )
        self.speaker_announcement_mode.addItem("All speaker changes", "all-speakers")
        self.speaker_announcement_mode.setCurrentIndex(
            max(
                0,
                self.speaker_announcement_mode.findData(
                    settings.effective_speaker_announcement_mode
                ),
            )
        )
        self.auto_advance_key = QComboBox()
        for key, label in auto_advance_key_labels.items():
            self.auto_advance_key.addItem(label, key)
        self.auto_advance_key.setCurrentIndex(
            max(0, self.auto_advance_key.findData(settings.auto_advance_key))
        )
        self.auto_advance_delay = QSpinBox()
        self.auto_advance_delay.setRange(0, 5000)
        self.auto_advance_delay.setSuffix(" ms")
        self.auto_advance_delay.setValue(settings.auto_advance_delay_ms)

    def _build_application_controls(self, settings: AppSettings) -> None:
        self.theme_mode = QComboBox()
        self.theme_mode.setAccessibleName("Theme")
        for mode in theme_modes:
            self.theme_mode.addItem(mode.title(), mode)
        self.theme_mode.setCurrentIndex(self.theme_mode.findData(settings.theme_mode))
        self.warm_up_voices = QCheckBox("Warm up voices before reading")
        self.warm_up_voices.setChecked(settings.warm_up_voices)
        self.launch_at_login = QCheckBox("Launch at sign-in (macOS)")
        self.launch_at_login.setChecked(settings.launch_at_login)
        self.launch_at_login.setEnabled(sys.platform == "darwin")
        self.keep_running_on_close = QCheckBox("Read with Full controls closed")
        self.keep_running_on_close.setChecked(settings.keep_running_on_close)

    def _build_path_selectors(self) -> None:
        self.game_pack_button = self._path_selector(
            self.game_pack,
            "Game pack",
            "Choose a verified game-pack manifest",
            file_filter="JSON files (*.json);;All files (*)",
        )
        self.voice_manifest_button = self._path_selector(
            self.voice_manifest,
            "Voice manifest",
            "Choose the character voice manifest",
            file_filter="JSON files (*.json);;All files (*)",
        )
        self.story_index_button = self._path_selector(
            self.story_index,
            "Story index",
            "Choose the story index used for source and generated audio routing",
            file_filter="Story indexes (*.jsonl *.json);;All files (*)",
        )
        self.live_sequence_plan_button = self._path_selector(
            self.live_sequence_plan,
            "Live sequence plan",
            "Choose the checksum-bound live story sequence plan",
            file_filter="JSON files (*.json);;All files (*)",
        )
        self.live_speaker_corpus_button = self._path_selector(
            self.live_speaker_corpus,
            "Live speaker corpus",
            "Choose the explicit speaker corpus for sessions without a story index",
            file_filter="JSON files (*.json);;All files (*)",
        )
        self.generated_audio_manifest_button = self._path_selector(
            self.generated_audio_manifest,
            "Generated audio manifest",
            "Choose the generated-audio manifest used during live routing",
            file_filter="JSON files (*.json);;All files (*)",
        )

    def _build_shortcuts_form(self) -> QFormLayout:
        shortcuts_form = QFormLayout()
        shortcuts_form.addRow("Read current line", self.read_hotkey)
        shortcuts_form.addRow("Start / stop", self.live_hotkey)
        return shortcuts_form

    def _request_area(self) -> None:
        if (
            self.capture_mode.currentData() == "window"
            and not self.game_window.selected_text().strip()
        ):
            self._show_validation_message(
                "Choose a game window before selecting reading areas."
            )
            self.game_window.setFocus()
            return
        self.area_summary.edit_button.setFocus(Qt.FocusReason.OtherFocusReason)
        self.done(EDIT_READING_AREAS)

    def area_target(self) -> tuple[str, str | None]:
        return capture_target_identity(
            self.capture_mode.currentData(), self.game_window.selected_text()
        )

    @property
    def area_edits(self) -> CaptureAreaEdits:
        return {
            key: (areas.dialogue, areas.scene)
            for key, areas in self._area_drafts.items()
        }

    def scene_enabled(self) -> bool:
        edited = self._area_drafts.get(self.area_target())
        return (
            edited.enabled if edited else self.original_settings.discover_text_layouts
        )

    def capture_areas(self) -> tuple[DialogRegion | None, DialogRegion | None]:
        target = self.area_target()
        if edited := self._area_drafts.get(target):
            return edited.dialogue, edited.scene
        if target == capture_target_identity(
            self.original_settings.capture_mode,
            self.original_settings.game_window_title,
        ):
            return self.dialogue_region, self.story_region
        return (
            self.remembered_capture_areas(
                self.capture_mode.currentData(), self.game_window.selected_text()
            )
            if self.remembered_capture_areas
            else (None, None)
        )

    def select_draft_areas(self, areas: ReadingAreas) -> None:
        self._area_drafts[self.area_target()] = areas
        self.update_capture_controls()

    def _build_capture_form(
        self,
        window_layout: QHBoxLayout,
    ) -> QFormLayout:
        capture_form = QFormLayout()
        self.capture_form = capture_form
        add_section_heading(capture_form, "Game")
        capture_form.addRow("Capture source", self.capture_mode)
        _add_composite_form_row(
            capture_form, "Game window", self.game_window, window_layout
        )
        self.game_window_layout = window_layout
        capture_form.addRow(self.game_window_help)
        add_section_heading(capture_form, "Reading areas", divider=True)
        capture_form.addRow(self.area_summary)
        capture_form.addRow(self.detect_anecdotes)
        add_section_heading(capture_form, "Text recognition", divider=True)
        capture_form.addRow("OCR language", self.ocr_language)
        self.ocr_options = SectionButton("OCR options")
        capture_form.addRow(self.ocr_options)
        capture_form.addRow("Minimum OCR confidence", self.ocr_minimum_confidence)
        capture_form.addRow("OCR diagnostics", self.retain_uncertain_frames)

        def show_options(visible: bool) -> None:
            capture_form.setRowVisible(self.ocr_minimum_confidence, visible)
            capture_form.setRowVisible(self.retain_uncertain_frames, visible)

        self.ocr_options.toggled.connect(show_options)
        show_options(False)
        return capture_form

    def _build_model_selectors(self) -> QFormLayout:
        # Keep the pickers independent of the height and label widths of model options.
        form = QFormLayout()
        self.model_options = SectionButton("Model options")
        policy = self.model_options.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.model_options.setSizePolicy(policy)
        heading = QHBoxLayout()
        heading.addWidget(heading_label("Speech models"))
        heading.addWidget(self.model_options)
        heading.addStretch()
        form.addRow(heading)
        self.add_model_button = QPushButton("Add model…")
        self.add_model_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        set_action_icon(self.add_model_button, "download")
        self.add_model_button.clicked.connect(lambda: self.navigation.select("Models"))
        self.missing_models = QLabel()
        self.missing_models.setBuddy(self.add_model_button)
        form.addRow(self.missing_models, self.add_model_button)
        form.addRow("Live reading", self.speech_backend)
        form.addRow("Story preparation", self.offline_speech_backend)
        self.speech_backend.models_refreshed.connect(self._update_model_visibility)
        self.offline_speech_backend.models_refreshed.connect(
            self._update_model_visibility
        )
        if self.moss_runtime_action is not None:
            self.moss_runtime_button = QPushButton()
            self.moss_runtime_button.setSizePolicy(
                QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
            )
            self.moss_runtime_button.clicked.connect(self.moss_runtime_action.trigger)
            self.moss_runtime_button.setAccessibleName("Load or unload OpenMOSS model")
            form.addRow("OpenMOSS runtime", self.moss_runtime_button)
            self.moss_runtime_action.changed.connect(self._update_moss_runtime_controls)
        return form

    def _build_speech_form(self) -> QVBoxLayout:
        self.model_form = self._build_model_selectors()
        speech_form = self.speech_form = QFormLayout()
        speech_form.addRow("Live reading model", self.tts_model)
        speech_form.addRow("Offline preparation model", self.offline_tts_model)
        speech_form.addRow("TTS language", self.tts_language)
        speech_form.addRow("Generation profile", self.tts_profile)
        self.model_options.toggled.connect(self.update_speech_backend_controls)

        add_section_heading(speech_form, "Audio routing", divider=True)
        speech_form.addRow("Audio source", self.audio_source_policy)
        self.audio_source_hint = QLabel(wordWrap=True)
        self.audio_source_hint.setTextFormat(Qt.TextFormat.PlainText)
        speech_form.addRow(self.audio_source_hint)
        self.audio_source_policy.currentIndexChanged.connect(
            self._update_audio_source_hint
        )
        self._update_audio_source_hint()
        self.content_files = SectionButton("Game and voice files")
        speech_form.addRow(self.content_files)
        self._build_path_selectors()

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addLayout(self.model_form)
        layout.addLayout(speech_form)
        return layout

    def _update_audio_source_hint(self) -> None:
        self.audio_source_hint.setText(
            reading_policy_label(
                self.original_settings.updated(
                    audio_source_policy=self.audio_source_policy.currentData()
                )
            )
        )

    def _update_model_visibility(self) -> None:
        live = bool(self.speech_backend.count())
        offline = bool(self.offline_speech_backend.count())
        self.model_form.setRowVisible(self.speech_backend, live)
        self.model_form.setRowVisible(self.offline_speech_backend, offline)
        self.model_form.setRowVisible(self.add_model_button, not (live and offline))
        if not (live and offline):
            self.missing_models.setText(
                "No speech models installed"
                if not (live or offline)
                else "No live reading model"
                if not live
                else "No preparation model"
            )

    def _update_moss_runtime_controls(self) -> None:
        action = self.moss_runtime_action
        if action is not None:
            button = self.moss_runtime_button
            button.setText(action.iconText())
            button.setIcon(action.icon())
            button.setToolTip(action.toolTip())
            button.setEnabled(action.isEnabled())
            self.model_form.setRowVisible(button, action.isVisible())

    def _build_playback_form(self) -> QFormLayout:
        playback_form = self.playback_form = QFormLayout()
        add_section_heading(playback_form, "Audio output")
        volume = QHBoxLayout()
        volume.addWidget(self.volume_slider, 1)
        volume.addWidget(self.output_volume)
        _add_composite_form_row(
            playback_form, "Output volume", self.output_volume, volume
        )
        speed_layout = self.speed_layout = QHBoxLayout()
        speed_layout.addWidget(self.speech_rate, 1)
        speed_layout.addWidget(self.reset_speech_rate)
        _add_composite_form_row(
            playback_form, "Speaking speed", self.speech_rate, speed_layout
        )
        playback_form.addRow(self.speech_rate_notice)
        playback_form.addRow("Speaker announcements", self.speaker_announcement_mode)
        playback_form.addRow(self.speak_anecdote_hints)
        add_section_heading(playback_form, "Auto advance", divider=True)
        playback_form.addRow(self.auto_advance)
        playback_form.addRow(self.auto_advance_reason)
        playback_form.addRow("Advance key", self.auto_advance_key)
        playback_form.addRow("Advance delay", self.auto_advance_delay)
        self.automation_options = SectionButton("Advanced automation")
        playback_form.addRow(self.automation_options)
        playback_form.addRow("Story sequence mode", self.live_sequence_mode)
        self.automation_options.toggled.connect(
            lambda visible: playback_form.setRowVisible(
                self.live_sequence_mode, visible
            )
        )
        playback_form.setRowVisible(self.live_sequence_mode, False)
        return playback_form

    def _build_application_form(self) -> QFormLayout:
        application_form = QFormLayout()
        application_form.addRow("Theme", self.theme_mode)
        add_section_heading(application_form, "Startup and reading")
        application_form.addRow(self.warm_up_voices)
        application_form.addRow(self.launch_at_login)
        application_form.addRow(self.keep_running_on_close)
        add_section_heading(application_form, "Storage", divider=True)
        self.data_folder = DataFolderPanel(self)
        application_form.addRow("Data folder", self.data_folder)
        return application_form

    def _build_settings_content(
        self,
        capture_form: QFormLayout,
        speech_form: QVBoxLayout,
        playback_form: QFormLayout,
        shortcuts_form: QFormLayout,
        application_form: QFormLayout,
    ) -> None:
        self._model_catalog: ModelCatalogPanel | None = None
        self._models_form = QFormLayout()
        pages = (
            ("Capture and OCR", "Capture", "scan", capture_form),
            ("Speech", "Speech", "audio-lines", speech_form),
            ("Playback and automation", "Playback", "volume-2", playback_form),
            ("Models", "Models", "download", self._models_form),
            ("Keyboard shortcuts", "Shortcuts", "key-round", shortcuts_form),
            ("Application behavior", "General", "settings", application_form),
        )
        self.navigation = SettingsNavigation(
            (title, caption, icon) for title, caption, icon, _form in pages
        )
        self.settings_regions = {
            title: self._settings_region(title, form)
            for title, _caption, _icon, form in pages
        }
        self.settings_content = QWidget()
        layout = QVBoxLayout(self.settings_content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        # Propagate section size changes to the scroll area when cards are
        # added or reordered, before scrolling to a newly visible control.
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        for region in self.settings_regions.values():
            layout.addWidget(region)
        layout.addStretch()
        self.settings_forms = self.settings_content.findChildren(QFormLayout)
        for form in self.settings_forms:
            self._configure_settings_form(form)

        self.settings_scroll = QScrollArea()
        self.settings_scroll.setWidgetResizable(True)
        self.settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.settings_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.settings_scroll.setWidget(self.settings_content)

    @property
    def model_catalog(self) -> ModelCatalogPanel:
        if self._model_catalog is None:
            panel = ModelCatalogPanel(
                self.model_setup,
                self.settings_regions["Models"],
                settings=self.original_settings,
            )
            self._models_form.addRow(panel)
            self._configure_settings_choices(panel)
            make_text_copyable(panel)
            panel.model_selected.connect(self._select_catalog_model)
            panel.model_installed.connect(self._reveal_setting)
            panel.xtts_terms.toggled.connect(self.update_validation_summary)
            self._model_catalog = panel
        return self._model_catalog

    def _xtts_terms_accepted(self) -> bool:
        if self._model_catalog is None:
            return self.original_settings.xtts_terms_accepted
        return self._model_catalog.xtts_terms.isChecked()

    def _build_dialog_layout(self) -> None:
        self.validation_summary = QPlainTextEdit(readOnly=True, tabChangesFocus=True)
        self.validation_summary.setFrameShape(QFrame.Shape.NoFrame)
        self.validation_summary.viewport().setAutoFillBackground(False)
        self.validation_summary.setFixedHeight(
            self.validation_summary.fontMetrics().lineSpacing() * 3 + 12
        )
        self.validation_summary.installEventFilter(self)
        self.validation_summary.setAccessibleName("Settings validation summary")
        self.validation_notice = NoticeFrame(self.validation_summary)
        self.section_note = QLabel()
        self.section_note.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        self.save_button = buttons.button(QDialogButtonBox.StandardButton.Save)
        self.save_button.setProperty("mainAction", True)
        set_action_icon(self.save_button, "save")
        set_action_icon(buttons.button(QDialogButtonBox.StandardButton.Cancel), "x")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(self.navigation)
        layout.addWidget(self.section_note)
        layout.addWidget(self.validation_notice)
        layout.addWidget(self.settings_scroll, 1)
        layout.addWidget(buttons)
        self._resize_for_available_screen()

    def _connect_controls(self) -> None:
        self.pack_check.runner.activeChanged.connect(self.save_button.setDisabled)
        self.pack_check.runner.activeChanged.connect(
            self.area_summary.edit_button.setDisabled
        )
        self._content_pack = self.game_pack.text().strip()
        self.capture_mode.currentIndexChanged.connect(self._switch_game_content)
        self.game_window.selection_changed.connect(self._switch_game_content)
        self.game_pack.textChanged.connect(self._game_pack_path_changed)
        self.capture_mode.currentIndexChanged.connect(self.update_capture_controls)
        self.game_window.selection_changed.connect(self.update_capture_controls)
        self.detect_anecdotes.toggled.connect(self.update_capture_controls)
        self.speech_backend.opening.connect(self._refresh_ready_models)
        self.offline_speech_backend.opening.connect(self._refresh_ready_models)
        self.model_setup.models_changed.connect(self._refresh_ready_models)
        self.speech_backend.currentIndexChanged.connect(self._live_choice_changed)
        self.speech_backend.activated.connect(self._live_choice_changed)
        self.offline_speech_backend.currentIndexChanged.connect(
            self._offline_backend_changed
        )
        self.auto_advance.toggled.connect(self.update_auto_advance_controls)
        self.auto_advance_key.currentIndexChanged.connect(
            self.update_auto_advance_controls
        )
        self.live_sequence_mode.currentIndexChanged.connect(
            self.update_auto_advance_controls
        )
        # A visible unparented form row opens its own native window. Wait
        # until every form has been attached to the dialog.
        self._update_model_visibility()
        self._update_moss_runtime_controls()
        self.launch_at_login.setVisible(sys.platform == "darwin")
        self.navigation.section_changed.connect(self.show_settings_section)
        self._connect_validation_updates()
        self.update_capture_controls()
        self.update_speech_backend_controls()
        self.update_validation_summary()
        self.show_settings_section(self.navigation.current_section)
        self.settings_scroll.viewport().installEventFilter(self)
        make_text_copyable(self)

    def _content_values(self) -> dict[str, str | None]:
        return {
            **{
                name: getattr(self, name).text().strip() or None
                for name in content_path_setting_names
            },
            "live_sequence_mode": self.live_sequence_mode.currentData(),
        }

    def _switch_game_content(self) -> None:
        mode = self.capture_mode.currentData()
        title = self.game_window.committed_text()
        values = self.content_drafts.switch(mode, title, self._content_values())
        if values is None:
            return
        self.pack_check.reset()
        for name in content_path_setting_names:
            field = getattr(self, name)
            with QSignalBlocker(field):
                field.setText(values.get(name) or "")
        with QSignalBlocker(self.live_sequence_mode):
            self.live_sequence_mode.setCurrentIndex(
                max(
                    0,
                    self.live_sequence_mode.findData(
                        values.get("live_sequence_mode", "off")
                    ),
                )
            )
        self._content_pack = self.game_pack.text().strip()

    def _game_pack_path_changed(self, value: str) -> None:
        if self._content_pack and not value.strip():
            baseline = self.content_drafts.baseline
            owned = game_pack_component_paths(baseline.get("game_pack"))
            for name, component in owned.items():
                field = getattr(self, name)
                current = field.text().strip()
                if (
                    current
                    and current == baseline.get(name)
                    and resolve_content_path(current) == component
                ):
                    with QSignalBlocker(field):
                        field.clear()
                    if name == "live_sequence_plan":
                        self.live_sequence_mode.setCurrentIndex(
                            self.live_sequence_mode.findData("off")
                        )
        self._content_pack = value.strip()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is self.validation_summary
            and event.type() == QEvent.Type.FontChange
        ):
            self.validation_summary.setFixedHeight(
                self.validation_summary.fontMetrics().lineSpacing() * 3 + 12
            )
        viewport = self.settings_scroll.viewport()
        if watched is viewport and event.type() in {
            QEvent.Type.Resize,
            QEvent.Type.FontChange,
        }:
            metrics = viewport.fontMetrics()
            # Leave room for the audio policy, including the combo arrow and padding.
            # Showing more options can add a scrollbar without resizing the window.
            available = (
                self.settings_scroll.maximumViewportSize().width()
                - self.settings_scroll.verticalScrollBar().sizeHint().width()
            )
            stacked = available < (
                metrics.horizontalAdvance(self.offline_speech_backend.accessibleName())
                + self.speech_form.horizontalSpacing()
                + max(
                    metrics.horizontalAdvance(text)
                    for text in audio_source_policy_labels.values()
                )
                + 3 * metrics.height()
            )
            for form in self.settings_forms:
                form.setRowWrapPolicy(
                    QFormLayout.RowWrapPolicy.WrapAllRows
                    if stacked
                    else QFormLayout.RowWrapPolicy.WrapLongRows
                )
        return super().eventFilter(watched, event)

    @staticmethod
    def _configure_settings_form(form: QFormLayout) -> None:
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(12)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for row in range(form.rowCount()):
            label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if label is not None:
                widget = label.widget()
                if isinstance(widget, QLabel):
                    widget.setWordWrap(False)

    def _settings_region(self, title: str, layout: QLayout) -> QWidget:
        region = QWidget()
        region.setAccessibleName(title)
        region.setLayout(layout)
        self._configure_settings_choices(region)
        return region

    def _configure_settings_choices(self, region: QWidget) -> None:
        for choice in region.findChildren(QComboBox):
            if isinstance(choice, InstalledModelPicker):
                # Its size hint already fits the longest installed model name.
                choice.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            else:
                choice.setSizeAdjustPolicy(
                    QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                )
                # The window picker shares its row with Refresh.
                if choice is self.game_window:
                    choice.setMinimumContentsLength(12)
                elif choice not in (self.audio_source_policy, self.tts_profile):
                    choice.setMinimumContentsLength(16)
            choice.setToolTip(choice.currentText())
            choice.currentTextChanged.connect(choice.setToolTip)

    def _path_selector(
        self,
        field: QLineEdit,
        name: str,
        description: str,
        *,
        directory: bool = False,
        file_filter: str = "All files (*)",
    ) -> QPushButton:
        field.setAccessibleName(name)
        field.setAccessibleDescription(description)
        button = QPushButton("Browse...")
        set_action_icon(button, "folder-open")
        button.setAccessibleName(f"Browse for {name.casefold()}")
        button.setAccessibleDescription(description)
        button.clicked.connect(
            lambda _checked=False: self._browse_path(
                field,
                name,
                directory=directory,
                file_filter=file_filter,
            )
        )
        field_layout = QHBoxLayout()
        field_layout.addWidget(field)
        field_layout.addWidget(button)
        _add_composite_form_row(self.speech_form, name, field, field_layout)
        set_visible = partial(self.speech_form.setRowVisible, field_layout)
        self.content_files.toggled.connect(set_visible)
        set_visible(False)
        return button

    def _browse_path(
        self,
        field: QLineEdit,
        name: str,
        *,
        directory: bool = False,
        file_filter: str = "All files (*)",
    ) -> str:
        if directory:
            selected = QFileDialog.getExistingDirectory(
                self,
                f"Choose {name.casefold()}",
                field.text(),
            )
        else:
            selected, _selected_filter = QFileDialog.getOpenFileName(
                self,
                f"Choose {name.casefold()}",
                field.text(),
                file_filter,
            )
        if selected:
            field.setText(selected)
        return selected

    def show_settings_section(self, title: str) -> None:
        note = ""
        if title == "Models":
            self._sync_catalog_selection()
            note = "Save to apply your choices. Downloads and removals take effect immediately."
        elif title == "Keyboard shortcuts" and sys.platform != "darwin":
            note = "Hotkey changes take effect when saved."
        for name, region in self.settings_regions.items():
            region.setVisible(name == title)
        self.section_note.setText(note)
        self.section_note.setVisible(bool(note))
        self.settings_scroll.verticalScrollBar().setValue(0)

    def _connect_validation_updates(self) -> None:
        self.model_setup.pocket_cloning_installed.connect(
            self.update_validation_summary
        )
        self.game_pack.textChanged.connect(self.pack_check.reset)
        self.live_sequence_plan.textChanged.connect(self.pack_check.reset)
        self.live_sequence_mode.currentIndexChanged.connect(self.pack_check.reset)
        for recorder in self.hotkey_recorders:
            recorder.keySequenceChanged.connect(self.update_validation_summary)
        self.ocr_language.currentTextChanged.connect(self.update_validation_summary)
        for text_field in (
            self.tts_model,
            self.offline_tts_model,
            self.tts_language,
            self.game_pack,
            self.voice_manifest,
            self.story_index,
            self.live_sequence_plan,
            self.live_speaker_corpus,
            self.generated_audio_manifest,
        ):
            text_field.textChanged.connect(self.update_validation_summary)
        for combo_box in (
            self.capture_mode,
            self.game_window,
            self.speech_backend,
            self.offline_speech_backend,
            self.live_sequence_mode,
        ):
            combo_box.currentIndexChanged.connect(self.update_validation_summary)
        self.game_window.selection_changed.connect(self.update_validation_summary)
        self.retain_uncertain_frames.toggled.connect(self.update_validation_summary)

    def validation_errors(self) -> tuple[ValidationError, ...]:
        errors: list[ValidationError] = list(
            hotkey_recording_errors(
                {"Read once": self.read_hotkey, "Live reading": self.live_hotkey}
            )
        )
        draft = read_draft(self)
        for name, message in settings_errors(
            self.original_settings,
            draft,
            self.pack_check.resolve(draft),
            pack_error=self.pack_check.error,
            xtts_selected="coqui-xtts"
            in (
                self.speech_backend.currentData(),
                self.offline_speech_backend.currentData(),
            ),
        ):
            widget = (
                self.model_catalog.xtts_terms
                if name == "xtts_terms"
                else getattr(self, name)
            )
            errors.append((widget, message))
        return tuple(errors)

    def update_validation_summary(self, *_args: object) -> tuple[ValidationError, ...]:
        errors = self.validation_errors()
        if self.pack_check.runner.active and not errors:
            self._show_validation_message(
                "Checking game pack before saving...", busy=True
            )
            return errors
        message = (
            "Check these settings before saving:\n"
            + "\n".join(f"- {message}" for _widget, message in errors)
            if errors
            else ""
        )
        self._show_validation_message(message)
        return errors

    def _show_validation_message(self, message: str, *, busy: bool = False) -> None:
        if message:
            self.validation_notice.set_symbol(
                QStyle.StandardPixmap.SP_MessageBoxInformation
                if busy
                else QStyle.StandardPixmap.SP_MessageBoxWarning
            )
        if self.validation_summary.toPlainText() != message:
            self.validation_summary.setPlainText(message)
        self.validation_summary.setVisible(bool(message))
        self.validation_notice.setVisible(bool(message))

    def _resize_for_available_screen(self) -> None:
        available = self.screen().availableGeometry()
        horizontal_margin = 64
        vertical_margin = 64
        available_width = max(320, available.width() - horizontal_margin)
        available_height = max(320, available.height() - vertical_margin)
        self.resize(
            min(760, available_width),
            min(600, available_height),
        )

    def update_auto_advance_controls(self) -> None:
        allowed, enabled, tooltip = auto_advance_control_state(
            self.capture_mode.currentData(),
            self.live_sequence_mode.currentData(),
            self.auto_advance.isChecked(),
            key=self.auto_advance_key.currentData(),
            detect_anecdotes=self.detect_anecdotes.isChecked(),
        )
        self.auto_advance.setEnabled(allowed)
        guidance = tooltip if not allowed else ""
        if enabled:
            guidance = auto_advance_next_step(
                window_selected=bool(self.game_window.selected_text().strip())
            )
        self.auto_advance.setToolTip(guidance or tooltip)
        self.auto_advance.setAccessibleDescription(guidance or tooltip)
        self.auto_advance_reason.setText(guidance)
        self.auto_advance_reason.setVisible(bool(guidance))
        self.auto_advance_key.setEnabled(enabled)
        self.auto_advance_delay.setEnabled(enabled)
        self.playback_form.setRowVisible(self.auto_advance_key, enabled)
        self.playback_form.setRowVisible(self.auto_advance_delay, enabled)

    def refresh_windows(self) -> None:
        message = self.game_window.refresh_windows(list_windows)
        self.game_window_help.setText(message)
        self._switch_game_content()
        self.update_capture_controls()
        self.update_validation_summary()

    def update_capture_controls(self) -> None:
        window_capture = self.capture_mode.currentData() == "window"
        self.capture_form.setRowVisible(self.game_window_layout, window_capture)
        self.game_window.setEnabled(window_capture)
        if self.game_window.selected_window() is not None:
            self.game_window_help.clear()
        self.game_window_help.setVisible(
            window_capture and bool(self.game_window_help.text())
        )
        self.refresh_windows_button.setEnabled(window_capture)
        self.area_summary.update_areas(
            *self.capture_areas(),
            self.scene_enabled(),
            anecdotes=self.detect_anecdotes.isChecked()
            and is_reverse1999_window(*self.area_target()),
        )
        self.speak_anecdote_hints.setEnabled(self.detect_anecdotes.isChecked())
        self.update_auto_advance_controls()

    def _offline_backend_changed(self) -> None:
        if backend := self.offline_speech_backend.currentData():
            self._offline_choice = backend
            self.offline_tts_model.setText(speech_model_selection(backend)[1] or "")
        self.update_speech_backend_controls()

    def update_speech_backend_controls(self) -> None:
        backend = self.speech_backend.currentData()
        uses_xtts = backend == "coqui-xtts"
        uses_moss = backend == "moss-tts"
        if uses_moss and self.tts_model.text().strip() in {
            "",
            DEFAULT_XTTS,
        }:
            self.tts_model.setText(default_moss_tts_model)
        elif uses_xtts and self.tts_model.text().strip() in {
            "",
            default_moss_tts_model,
        }:
            self.tts_model.setText(DEFAULT_XTTS)
        self.tts_model.setEnabled(uses_xtts or uses_moss)
        offline_model = self.offline_speech_backend.currentData() in {
            "coqui-xtts",
            "moss-tts",
        }
        self.offline_tts_model.setEnabled(offline_model)
        configurable = uses_moss or uses_xtts or offline_model
        self.model_options.setVisible(configurable)
        advanced = self.model_options.isChecked() and configurable
        self.speech_form.setRowVisible(self.tts_language, advanced)
        self.speech_form.setRowVisible(
            self.tts_profile, advanced and (uses_xtts or uses_moss)
        )
        self.speech_form.setRowVisible(
            self.offline_tts_model, advanced and offline_model
        )
        self.speech_form.setRowVisible(
            self.tts_model, advanced and (uses_xtts or uses_moss)
        )
        self.tts_language.setEnabled(uses_xtts or uses_moss or offline_model)
        self.tts_profile.setEnabled(uses_xtts or uses_moss)
        self.update_speech_rate_controls()

    def update_speech_rate_controls(self) -> None:
        uses_xtts = self.speech_backend.currentData() == "coqui-xtts"
        changed_speed = self.speech_rate.value() != 100
        self.playback_form.setRowVisible(self.speed_layout, uses_xtts or changed_speed)
        self.speech_rate.setEnabled(uses_xtts)
        self.reset_speech_rate.setVisible(changed_speed)
        self.reset_speech_rate.setEnabled(changed_speed)
        self.speech_rate_notice.setText(
            "Prepared audio requires 100% speed."
            if uses_xtts
            else "This engine uses normal speed. Reset to 100% to use prepared audio."
        )
        self.speech_rate_notice.setVisible(changed_speed)

    def done(self, result: int) -> None:
        if result != QDialog.DialogCode.Accepted:
            self.pack_check.reset()
        super().done(result)

    def validate_and_accept(self) -> None:
        if self.pack_check.runner.active:
            return
        # The pack or its assets may have been repaired in place since Save.
        self.pack_check.reset()
        errors = self.update_validation_summary()
        if errors:
            self._focus_validation_errors(errors)
            return
        draft = read_draft(self)
        if not draft.game_pack:
            self.accept()
            return
        self._show_validation_message("Checking game pack before saving...", busy=True)
        self.pack_check.start(draft, self.content_drafts.baseline.get("game_pack"))

    def _finish_save(self) -> None:
        errors = self.update_validation_summary()
        if errors:
            self._focus_validation_errors(errors)
        else:
            self.accept()

    def _focus_validation_errors(self, errors: tuple[ValidationError, ...]) -> None:
        if not errors:
            return
        widget, _message = errors[0]
        section = next(
            title
            for title, region in self.settings_regions.items()
            if region.isAncestorOf(widget)
        )
        self.navigation.select(section)
        if section == "Speech" and not widget.isVisibleTo(self):
            self.content_files.setChecked(True)
        if section == "Models" and not widget.isVisibleTo(self):
            self.model_catalog.without_recording.setChecked(False)
        widget.setFocus(Qt.FocusReason.OtherFocusReason)
        self._reveal_setting(widget)

    def _reveal_setting(self, widget: QWidget) -> None:
        def reveal_field() -> None:
            if not widget.isVisibleTo(self):
                return
            # ensureWidgetVisible can scroll just the text cursor into view.
            area = self.settings_scroll
            center = widget.mapTo(self.settings_content, widget.rect().center())
            area.ensureVisible(center.x(), center.y(), 0, widget.height() // 2 + 12)

        # Switching sections updates the scroll range on the next layout pass.
        QTimer.singleShot(0, widget, reveal_field)

    def settings(self) -> AppSettings:
        return self.pack_check.settings(
            read_settings(self), self.content_drafts.baseline.get("game_pack")
        )
