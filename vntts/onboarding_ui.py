from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from threading import Event
from typing import Protocol

from PIL import Image
from PySide6.QtCore import (
    QEvent,
    QObject,
    QSignalBlocker,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
)
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.auto_advance_policy import (
    auto_advance_control_state,
    auto_advance_label,
    auto_advance_next_step,
)
from vntts.calibration import (
    CaptureWindowVisibility,
    DialogRegionOverlay,
    StoryAreaRecognizer,
    capture_calibration_preview,
    show_calibration_overlay,
)
from vntts.calibration_help import STORY_READING_HINT, STORY_READING_LABEL
from vntts.game_narrator_ui import GameNarratorDialog
from vntts.game_pack import (
    GamePackError,
    apply_game_pack,
    game_pack_component_paths,
)
from vntts.game_window_picker import GameWindowPicker
from vntts.hotkey_ui import HotkeyRecorder, hotkey_recording_errors
from vntts.inline_notice import InlineNotice
from vntts.macos_ui import MacOSPermissionsDialog
from vntts.model_download_ui import POCKET_BACKEND, ModelSetup, ReadingModelDialog
from vntts.model_picker_ui import InstalledModelPicker, ModelPickerRow
from vntts.native_capture import CaptureError
from vntts.ocr import DialogRegion
from vntts.ocr_language_ui import OcrLanguagePicker
from vntts.onboarding import (
    DiagnosticResult,
    OnboardingDiagnostics,
    capture_timed_out,
    is_diagnostic_results,
)
from vntts.playback_button import set_playback_button_state
from vntts.reading_install_ui import ReadingModelInstall
from vntts.release_backends import POCKET_18M_MODEL, speech_model_selection
from vntts.section_button import SectionButton
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    content_path_import_errors,
)
from vntts.speech_backend import default_moss_tts_model
from vntts.speech_presentation import speech_configuration_rows
from vntts.theme import (
    add_section_heading,
    heading_label,
    section_divider,
    set_style_flag,
)
from vntts.ui_text import add_composite_form_row as _add_composite_form_row
from vntts.ui_text import make_text_copyable, set_labeled_text
from vntts.voices import application_voice_library, find_default_voice_manifest
from vntts.window_capture import (
    WindowCaptureError,
    WindowCaptureTarget,
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
    list_windows,
)

default_onboarding_model = "tts_models/multilingual/multi-dataset/xtts_v2"


class _DiagnosticsService(Protocol):
    def run(self, settings: AppSettings) -> tuple[DiagnosticResult, ...]: ...


WindowLoader = Callable[[], Sequence[WindowInfo]]
CaptureTargetFactory = Callable[[str | None], WindowCaptureTarget]
CaptureBinding = tuple[str, str | tuple[int, int, str] | None]
ValidationError = tuple[QWidget, str]


class ConfigurationPage(QWizardPage):
    def __init__(
        self,
        settings: AppSettings,
        *,
        window_loader: WindowLoader = list_windows,
        reading_setup: bool = False,
        model_setup: ModelSetup | None = None,
        remembered_game_content: Callable[[str, str | None], dict[str, str | None]]
        | None = None,
    ) -> None:
        super().__init__()
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self._initialize_state(settings, window_loader, reading_setup)
        self._build_capture_widgets(settings)
        self._build_speech_widgets(settings)
        self._build_voice_manifest_widgets(settings)
        self.remembered_game_content = remembered_game_content
        self._game_content_target = capture_target_identity(
            settings.capture_mode, settings.game_window_title
        )
        self._game_content = settings.game_content()
        self._game_content_drafts = {self._game_content_target: self._game_content}
        self._game_pack_components: dict[str, dict[str, Path]] = {}
        self._build_licensing_widgets(settings)
        recommended_form = self._build_recommended_form()
        advanced_form = self._build_advanced_form(reading_setup, recommended_form)
        self._build_layout(recommended_form, advanced_form)
        self._connect_controls()
        if reading_setup:
            self._configure_reading_setup(settings, recommended_form, advanced_form)
        self.model_setup.models_changed.connect(self._refresh_speech_models)

    def _initialize_state(
        self,
        settings: AppSettings,
        window_loader: WindowLoader,
        reading_setup: bool,
    ) -> None:
        self.reading_setup = reading_setup
        self.original_settings = settings
        self.live_model_choice: str | None = None
        self._speech_backend_value = settings.live_model_choice
        self.voice_library = application_voice_library()
        self.speaker_announcement_mode = settings.speaker_announcement_mode
        self.announce_speaker_changes = settings.announce_speaker_changes
        self.tts_profile = settings.tts_profile
        self.flow: OnboardingWizard
        self.window_loader = window_loader
        self.windows_refreshed = False
        self.setTitle("Game and voice")
        self.setSubTitle(
            "Select your game and speech engine. You can prepare story voices after setup."
        )

    def _build_capture_widgets(self, settings: AppSettings) -> None:
        self.capture_mode = QComboBox()
        self.capture_mode.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.capture_mode.addItem("Selected game window", "window")
        self.capture_mode.addItem("Screen region", "screen")
        self.capture_mode.setCurrentIndex(
            self.capture_mode.findData(settings.capture_mode)
        )
        self.game_window = GameWindowPicker()
        self.game_window.popup_requested.connect(self.refresh_windows)
        self.game_window.setAccessibleName("Game window")
        self.game_window.setAccessibleDescription(
            "Window title captured for dialogue recognition"
        )
        if settings.game_window_title:
            self.game_window.addItem(settings.game_window_title)
            self.game_window.setCurrentText(settings.game_window_title)
        self.refresh_button = QPushButton("Refresh")
        set_action_icon(self.refresh_button, "refresh-cw")
        self.refresh_button.setAccessibleName("Refresh game windows")
        self.refresh_button.setAccessibleDescription(
            "Reload the list of capturable game windows"
        )
        self.refresh_button.setMinimumWidth(120)
        self.refresh_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.refresh_button.clicked.connect(self.refresh_windows)
        self.window_layout = QHBoxLayout()
        self.window_layout.setContentsMargins(0, 0, 0, 0)
        self.window_layout.setSpacing(8)
        self.window_layout.addWidget(self.game_window, 1)
        self.window_layout.addWidget(self.refresh_button)
        self._window_discovery_issue = ""
        self.game_pack = QLineEdit(settings.game_pack or "")
        self.game_pack.setAccessibleName("Game pack")
        self.game_pack.setAccessibleDescription(
            "Optional verified pack that configures story, voices and generated audio"
        )
        self.game_pack_button = QPushButton("Browse...")
        set_action_icon(self.game_pack_button, "folder-open")
        self.game_pack_button.setAccessibleName("Browse for game pack")
        self.game_pack_button.setAccessibleDescription(
            "Choose an optional verified VNTTS game-pack JSON file"
        )
        self.game_pack_button.setMinimumWidth(120)
        self.game_pack_button.clicked.connect(self.browse_game_pack)
        self.game_pack_layout = QHBoxLayout()
        self.game_pack_layout.setContentsMargins(0, 0, 0, 0)
        self.game_pack_layout.addWidget(self.game_pack, 1)
        self.game_pack_layout.addWidget(self.game_pack_button)
        self.game_pack_help = QLabel(
            "Optional: one verified game pack configures character voices, "
            "pregenerated audio and story-aware reading."
        )
        self.game_pack_help.setWordWrap(True)
        self.auto_advance = QCheckBox(auto_advance_label(settings.auto_advance_key))
        self.auto_advance.setChecked(settings.auto_advance_enabled)
        self.auto_advance_reason = QLabel()
        self.auto_advance_reason.setWordWrap(True)
        self.auto_advance_reason.setAccessibleName("Auto advance availability")

    def _build_speech_widgets(self, settings: AppSettings) -> None:
        self.read_hotkey = HotkeyRecorder(settings.read_hotkey)
        self.live_hotkey = HotkeyRecorder(settings.live_hotkey)
        self.tts_model = QLineEdit(settings.tts_model or default_onboarding_model)
        self.tts_model.setReadOnly(True)
        self.speech_backend = InstalledModelPicker(self)
        self.speech_backend.opening.connect(self._refresh_speech_models)
        self.speech_backend.setAccessibleName("Speech model")
        self._refresh_speech_models()
        self.tts_language = QLineEdit(settings.tts_language or "en")
        self.narrator_reference = QLineEdit(settings.tts_speaker_wav or "")
        self.narrator_reference.setAccessibleName("Narrator reference")
        self.narrator_reference.setAccessibleDescription(
            "Audio reference used for the narrator voice"
        )
        self.narrator_reference_button = QPushButton("Browse...")
        set_action_icon(self.narrator_reference_button, "folder-open")
        self.narrator_reference_button.setAccessibleName(
            "Browse for narrator reference"
        )
        self.narrator_reference_button.setAccessibleDescription(
            "Choose a narrator audio reference file"
        )
        self.narrator_reference_button.setMinimumWidth(120)
        self.narrator_reference_button.clicked.connect(self.browse_narrator_reference)
        self.narrator_reference_layout = QHBoxLayout()
        self.narrator_reference_layout.setContentsMargins(0, 0, 0, 0)
        self.narrator_reference_layout.addWidget(self.narrator_reference, 1)
        self.narrator_reference_layout.addWidget(self.narrator_reference_button)

    def _build_voice_manifest_widgets(self, settings: AppSettings) -> None:
        self.ocr_language = OcrLanguagePicker(settings.ocr_language)
        default_voice_manifest = find_default_voice_manifest()
        self.voice_manifest = QLineEdit(
            settings.voice_manifest
            or (str(default_voice_manifest) if default_voice_manifest else "")
        )
        self.voice_manifest.setAccessibleName("Voice manifest")
        self.voice_manifest.setAccessibleDescription(
            "Character voice manifest JSON file"
        )
        self.browse_manifest_button = QPushButton("Browse...")
        set_action_icon(self.browse_manifest_button, "folder-open")
        self.browse_manifest_button.setAccessibleName("Browse for voice manifest")
        self.browse_manifest_button.setAccessibleDescription(
            "Choose a character voice manifest JSON file"
        )
        self.browse_manifest_button.setMinimumWidth(120)
        self.browse_manifest_button.clicked.connect(self.browse_voice_manifest)
        self.manifest_layout = QHBoxLayout()
        self.manifest_layout.setContentsMargins(0, 0, 0, 0)
        self.manifest_layout.addWidget(self.voice_manifest, 1)
        self.manifest_layout.addWidget(self.browse_manifest_button)
        self.narrator_speaker = QLineEdit(
            settings.narrator_speaker or "Claribel Dervla"
        )

    def _build_licensing_widgets(self, settings: AppSettings) -> None:
        self.terms = QCheckBox("I agree to the non-commercial CPML terms used by XTTS")
        self.terms.setChecked(settings.xtts_terms_accepted)
        self.license_label = QLabel(
            '<a href="https://coqui.ai/cpml">Read the Coqui Public Model License</a>'
        )
        self.license_label.setOpenExternalLinks(True)
        self.manage_assets_button = QPushButton("Settings > Models")
        set_action_icon(self.manage_assets_button, "settings")
        self.manage_assets_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )
        self.manage_assets_button.clicked.connect(self.manage_assets)
        self.macos_permissions_button = QPushButton("Check macOS permissions...", self)
        set_action_icon(self.macos_permissions_button, "key-round")
        self.macos_permissions_button.setVisible(sys.platform == "darwin")
        self.macos_permissions_button.clicked.connect(self.open_macos_permissions)
        self.validation_notice = InlineNotice()
        self.validation_summary = self.validation_notice.label
        self.validation_summary.setAccessibleName(
            "Onboarding configuration validation summary"
        )
        self.validation_summary.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

    def _build_recommended_form(self) -> QFormLayout:
        recommended_form = QFormLayout()
        recommended_form.setContentsMargins(0, 0, 0, 0)
        self.recommended_form = recommended_form
        recommended_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        if self.reading_setup:
            add_section_heading(recommended_form, "Game")
        recommended_form.addRow("Capture source", self.capture_mode)
        self.game_window_row = _add_composite_form_row(
            recommended_form, "Game window", self.game_window, self.window_layout
        )
        if self.reading_setup:
            recommended_form.addRow("Text language", self.ocr_language)
        self.speech_slot = QVBoxLayout()
        self.speech_slot.setContentsMargins(0, 0, 0, 0)
        self.options_form = recommended_form
        if self.reading_setup:
            self.speech_panel = QWidget()
            self.speech_panel.setLayout(self.speech_slot)
            self.speech_divider = section_divider()
            recommended_form.addRow(self.speech_divider)
            recommended_form.addRow(self.speech_panel)
            self.options_toggle = SectionButton("Reading options")
            self.reading_options = QWidget(self)
            self.options_form = QFormLayout(self.reading_options)
            self.options_form.setContentsMargins(0, 0, 0, 0)
            self.options_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            self.options_form.addRow("Auto-advance", self.auto_advance)
            self.options_toggle.toggled.connect(self.reading_options.setVisible)
            self.reading_options.hide()
            recommended_form.addRow(section_divider())
            recommended_form.addRow(self.options_toggle)
            recommended_form.addRow(self.reading_options)
        else:
            recommended_form.addRow(self.auto_advance)
        self.options_form.addRow(self.auto_advance_reason)
        self.speech_controls = None
        self.speech_form = recommended_form
        if self.reading_setup:
            # Give rows a widget parent before validation changes their visibility.
            self.speech_controls = QWidget(self.speech_panel)
            self.speech_form = QFormLayout(self.speech_controls)
            self.speech_form.setFieldGrowthPolicy(recommended_form.fieldGrowthPolicy())
            self.speech_form.setContentsMargins(0, 0, 0, 0)
        self.choose_model_button = QPushButton()
        self.choose_model_button.clicked.connect(self.manage_assets)
        self.model_picker_row = ModelPickerRow(
            self.speech_backend,
            self.choose_model_button,
            parent=self,
            compact=self.reading_setup,
        )
        self.install_panel: ReadingModelInstall | None = None
        if self.reading_setup:
            add_section_heading(self.speech_form, "Speech")
            if POCKET_BACKEND in self.model_setup.models:
                choice = (
                    POCKET_18M_MODEL
                    if self.original_settings.live_model_choice == POCKET_18M_MODEL
                    else POCKET_BACKEND
                )
                self.install_panel = ReadingModelInstall(
                    self.model_setup, choice, self.speech_panel
                )
                self.install_panel.install.clicked.connect(
                    self.update_validation_summary
                )
                self.install_panel.other.clicked.connect(self.manage_assets)
                self.install_panel.installed.connect(self._use_installed_model)
                self.speech_form.addRow(self.install_panel)
            self.speech_form.addRow("Model", self.model_picker_row)
        else:
            self.speech_form.addRow("Speech model", self.model_picker_row)
        self.speech_summary = QLabel()
        self.speech_summary.setWordWrap(True)
        self.speech_summary.setAccessibleName("Selected narrator")
        self.choose_narrator_button = QPushButton("Choose game voice...")
        set_action_icon(self.choose_narrator_button, "audio-lines")
        self.choose_narrator_button.setAccessibleName("Choose narrator voice")
        self.choose_narrator_button.setAccessibleDescription(
            "Open the game voice picker to listen and choose a narrator"
        )
        self.choose_narrator_button.clicked.connect(self.choose_narrator)
        self.choose_narrator_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        if self.reading_setup:
            narrator_layout = QFormLayout()
            narrator_layout.setContentsMargins(0, 0, 0, 0)
            narrator_layout.setHorizontalSpacing(8)
            narrator_layout.setLabelAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            narrator_layout.setFieldGrowthPolicy(
                QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint
            )
            narrator_layout.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            narrator_layout.addRow(self.speech_summary, self.choose_narrator_button)
            self.narrator_row = QWidget()
            self.narrator_row.setLayout(narrator_layout)
            self.speech_form.addRow("Narrator", self.narrator_row)
        else:
            self.speech_form.addRow(self.speech_summary)
            self.speech_form.addRow(self.choose_narrator_button)
        return recommended_form

    def _build_advanced_form(
        self, reading_setup: bool, recommended_form: QFormLayout
    ) -> QFormLayout:
        advanced_form = QFormLayout()
        advanced_form.setContentsMargins(0, 0, 0, 0)
        self.advanced_form = advanced_form
        advanced_form.addRow("Speech model override", self.tts_model)
        advanced_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        advanced_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        _add_composite_form_row(
            advanced_form,
            "Game pack (optional)",
            self.game_pack,
            self.game_pack_layout,
        )
        advanced_form.addRow("", self.game_pack_help)
        advanced_form.addRow("Read current line", self.read_hotkey)
        advanced_form.addRow("Start / stop", self.live_hotkey)
        if not reading_setup:
            advanced_form.addRow("OCR language", self.ocr_language)
        advanced_form.addRow("TTS language", self.tts_language)
        _add_composite_form_row(
            advanced_form,
            "Narrator reference",
            self.narrator_reference,
            self.narrator_reference_layout,
        )
        _add_composite_form_row(
            advanced_form,
            "Voice manifest",
            self.voice_manifest,
            self.manifest_layout,
        )
        advanced_form.addRow("Narrator speaker", self.narrator_speaker)
        advanced_form.addRow("", self.terms)
        advanced_form.addRow("", self.license_label)
        advanced_form.addRow("Assets", self.manage_assets_button)
        if sys.platform == "darwin":
            advanced_form.addRow("Permissions", self.macos_permissions_button)
        if reading_setup:
            for widget in (self.terms, self.license_label):
                advanced_form.removeWidget(widget)
                self.speech_form.addRow(widget)
            if sys.platform == "darwin":
                advanced_form.removeWidget(self.macos_permissions_button)
                self.options_form.addRow("Permissions", self.macos_permissions_button)
        return advanced_form

    def _build_layout(
        self, recommended_form: QFormLayout, advanced_form: QFormLayout
    ) -> None:
        self.advanced_content = QWidget()
        self.advanced_content.setLayout(advanced_form)
        self.advanced_toggle = SectionButton("Advanced options")
        self.advanced_toggle.setAccessibleDescription(
            "Show or hide speech engine, language, voice and keyboard settings"
        )
        self.advanced_toggle.toggled.connect(self._set_advanced_expanded)
        form_content = QWidget()
        form_layout = QVBoxLayout(form_content)
        form_layout.setContentsMargins(0, 0, 0, 0)
        form_layout.setSpacing(14)
        form_layout.addWidget(self.validation_notice)
        form_layout.addLayout(recommended_form)
        if not self.reading_setup:
            form_layout.addLayout(self.speech_slot)
        form_layout.addWidget(self.advanced_toggle)
        form_layout.addWidget(self.advanced_content)
        form_layout.addStretch()
        self.configuration_scroll = QScrollArea()
        self.configuration_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.configuration_scroll.viewport().setAutoFillBackground(False)
        form_content.setAutoFillBackground(False)
        self.configuration_scroll.setWidgetResizable(True)
        self.configuration_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.configuration_scroll.setWidget(form_content)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.configuration_scroll, 1)

    def _connect_controls(self) -> None:
        self.capture_mode.currentIndexChanged.connect(self._capture_content_changed)
        self.game_window.selection_changed.connect(self._capture_content_changed)
        self.capture_mode.currentIndexChanged.connect(self.update_capture_controls)
        self.auto_advance.toggled.connect(self.update_auto_advance_controls)
        self.tts_model.textChanged.connect(self.update_terms_control)
        self.speech_backend.currentIndexChanged.connect(self.update_backend_controls)
        self.speech_backend.activated.connect(self._speech_backend_selected)
        self._connect_validation_updates()
        self.update_capture_controls()
        self.update_backend_controls()
        self.update_terms_control()
        self._set_advanced_expanded(False)
        self.update_validation_summary()
        make_text_copyable(self)

    def _draft_game_content(self) -> dict[str, str | None]:
        content = dict(self._game_content)
        if not self.reading_setup:
            pack = self.game_pack.text().strip() or None
            original_pack = content["game_pack"]
            if original_pack and not pack:
                if original_pack not in self._game_pack_components:
                    self._game_pack_components[original_pack] = (
                        game_pack_component_paths(original_pack)
                    )
                for name, component in self._game_pack_components[
                    original_pack
                ].items():
                    current = content[name]
                    if current and Path(current).expanduser().resolve() == component:
                        content[name] = None
                        if name == "live_sequence_plan":
                            content["live_sequence_mode"] = "off"
            content["game_pack"] = pack
            voice_manifest = self.voice_manifest.text().strip() or None
            if pack == self._game_content["game_pack"] or (
                voice_manifest != self._game_content["voice_manifest"]
            ):
                content["voice_manifest"] = voice_manifest
        return content

    def _set_game_content(self, content: dict[str, str | None]) -> None:
        self._game_content = content
        with QSignalBlocker(self.game_pack), QSignalBlocker(self.voice_manifest):
            self.game_pack.setText(content.get("game_pack") or "")
            self.voice_manifest.setText(content.get("voice_manifest") or "")

    def _capture_content_changed(self) -> None:
        mode = self.capture_mode.currentData()
        title = self.game_window.committed_text().strip() or None
        target = capture_target_identity(mode, title)
        if target == self._game_content_target:
            return
        self._game_content_drafts[self._game_content_target] = (
            self._draft_game_content()
        )
        content = self._game_content_drafts.get(target)
        if content is None:
            content = (
                self.remembered_game_content(mode, title)
                if self.remembered_game_content
                else AppSettings().game_content()
            )
        self._game_content_target = target
        self._set_game_content(content)
        self.update_validation_summary()

    def _configure_reading_setup(
        self,
        settings: AppSettings,
        recommended_form: QFormLayout,
        advanced_form: QFormLayout,
    ) -> None:
        self.setTitle("Set up reading")
        self.setSubTitle("")
        for form in (recommended_form, self.speech_form):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setLabelAlignment(
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
            form.setHorizontalSpacing(16)
            form.setVerticalSpacing(10)
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                if item is not None and (caption := item.widget()) is not None:
                    caption.setMinimumWidth(118)
        advanced_form.setRowVisible(self.tts_model, False)
        self.choose_narrator_button.setText("Change voice…")
        self.choose_narrator_button.setAccessibleName("Change voices in Voices")
        self.choose_narrator_button.setAccessibleDescription(
            "Return to the shared Voices editor before setting up Reading"
        )
        self._set_advanced_expanded(False)
        self.advanced_toggle.hide()
        self.macos_permissions_button.setText("Check macOS permissions...")
        self.macos_permissions_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.update_terms_control()
        self.update_capture_controls()

    def initializePage(self) -> None:
        if self.windows_refreshed or self.capture_mode.currentData() != "window":
            return
        self.windows_refreshed = True
        self.refresh_windows()

    def refresh_windows(self) -> None:
        self._window_discovery_issue = self.game_window.refresh_windows(
            self.window_loader
        )
        self._capture_content_changed()
        self.update_validation_summary()

    def _game_window_changed(self) -> None:
        if self.game_window.selected_text().strip():
            self._window_discovery_issue = ""
        self.update_auto_advance_controls()
        self.update_validation_summary()

    def browse_game_pack(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose optional game pack",
            self.game_pack.text(),
            "VNTTS game packs (*.json);;All files (*)",
        )
        if path:
            self.game_pack.setText(path)

    def _set_advanced_expanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        self.advanced_toggle.blockSignals(True)
        self.advanced_toggle.setChecked(expanded)
        self.advanced_toggle.blockSignals(False)
        self.advanced_content.setVisible(expanded)

    def browse_voice_manifest(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose character voice manifest",
            self.voice_manifest.text(),
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.voice_manifest.setText(path)

    def choose_narrator(self) -> None:
        if self.reading_setup:
            self.flow.request_voices()
            return
        if self._base_settings().live_model_choice not in self.model_setup.ready_models(
            self._base_settings()
        ):
            self.model_setup.open_catalog()
            return
        self._choose_prepared_narrator()

    def _choose_prepared_narrator(self) -> None:
        dialog = GameNarratorDialog(
            self._base_settings(),
            self,
            voice_library=self.voice_library,
            use_offline_engine=False,
            model_setup=self.flow.model_setup,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        candidate = dialog.result_settings
        if candidate is None:
            raise RuntimeError("Narrator dialog accepted without settings")
        self._speech_backend_value = candidate.live_model_choice
        self.speech_backend.setCurrentIndex(
            self.speech_backend.findData(candidate.live_model_choice)
        )
        self.tts_model.setText(candidate.tts_model or "")
        self.tts_profile = candidate.tts_profile
        self.speaker_announcement_mode = candidate.speaker_announcement_mode
        self.announce_speaker_changes = candidate.announce_speaker_changes
        self.voice_manifest.setText(candidate.voice_manifest or "")
        with QSignalBlocker(self.narrator_reference):
            self.narrator_reference.setText(candidate.tts_speaker_wav or "")
        self.update_validation_summary()

    def _use_narrator_file(self, path: str) -> None:
        if path.strip():
            self.update_validation_summary()

    def browse_narrator_reference(self) -> None:
        path, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "Choose narrator voice reference",
            self.narrator_reference.text(),
            "Audio files (*.flac *.m4a *.mp3 *.ogg *.wav);;All files (*)",
        )
        if path:
            self.narrator_reference.setText(path)
            self._use_narrator_file(path)

    def manage_assets(self) -> None:
        if not self.reading_setup:
            self.model_setup.open_catalog()
            self._refresh_speech_models()
            return
        dialog = ReadingModelDialog(self.model_setup, self.settings(), self.flow)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        def select_model(choice: str) -> None:
            if choice == "coqui-xtts" and dialog.catalog.xtts_terms.isChecked():
                self.terms.setChecked(True)
            self._use_installed_model(choice)

        dialog.model_selected.connect(select_model)
        dialog.finished.connect(self._refresh_speech_models)
        dialog.open()

    def _use_installed_model(self, choice: str) -> None:
        self.flow.select_live_model(choice)

    def open_macos_permissions(self) -> None:
        MacOSPermissionsDialog(self).exec()
        self.update_auto_advance_controls()

    def update_capture_controls(self) -> None:
        window_capture = self.capture_mode.currentData() == "window"
        if self.reading_setup:
            subtitle = (
                ""
                if window_capture
                else "Open the game on the screen you want to capture."
            )
            self.setSubTitle(subtitle)
            if (
                hasattr(self, "flow")
                and self.flow.pages[self.flow.current_page_index] is self
            ):
                self.flow.page_title.setText(self.title())
                self.flow.page_subtitle.setText(self.subTitle())
                self.flow.page_subtitle.setVisible(bool(subtitle))
        self.game_window.setEnabled(window_capture)
        self.recommended_form.setRowVisible(self.game_window_row, window_capture)
        self.refresh_button.setEnabled(window_capture)
        self.update_auto_advance_controls()
        if self.reading_setup and sys.platform == "darwin":
            permission_hint = (
                "Check Screen Recording and Accessibility..."
                if window_capture
                else "Check Screen Recording permission..."
            )
            self.macos_permissions_button.setToolTip(permission_hint)
            self.macos_permissions_button.setAccessibleDescription(permission_hint)

    def update_auto_advance_controls(self) -> None:
        allowed, enabled, reason = auto_advance_control_state(
            self.capture_mode.currentData(),
            self.original_settings.live_sequence_mode,
            self.auto_advance.isChecked(),
        )
        self.auto_advance.setEnabled(allowed)
        guidance = reason if not allowed else ""
        if enabled:
            guidance = auto_advance_next_step(
                window_selected=bool(self.game_window.selected_text().strip())
            )
        self.auto_advance.setToolTip(guidance or reason)
        self.auto_advance.setAccessibleDescription(guidance or reason)
        self.auto_advance_reason.setText(guidance)
        self.options_form.setRowVisible(self.auto_advance_reason, bool(guidance))
        if self.reading_setup:
            summary = self.auto_advance.text() if enabled else "Auto-advance off"
            self.options_toggle.setText(f"Reading options · {summary}")

    def update_terms_control(self) -> None:
        backend = self.speech_backend.currentData()
        uses_xtts = backend == "coqui-xtts"
        self.terms.setEnabled(uses_xtts)
        self.terms.setVisible(uses_xtts)
        self.license_label.setVisible(uses_xtts)

    def update_backend_controls(self) -> None:
        backend = self.speech_backend.currentData()
        if backend is None:
            self.update_terms_control()
            return
        self._speech_backend_value = backend
        uses_xtts = backend == "coqui-xtts"
        uses_moss = backend == "moss-tts"
        if backend in {"pocket-tts", POCKET_18M_MODEL}:
            self.tts_profile = "default"
        elif self.tts_profile == "default":
            self.tts_profile = "stable"
        if uses_moss and self.tts_model.text().strip() in {
            "",
            default_onboarding_model,
            POCKET_18M_MODEL,
        }:
            self.tts_model.setText(default_moss_tts_model)
        elif uses_xtts and self.tts_model.text().strip() in {
            "",
            default_moss_tts_model,
            POCKET_18M_MODEL,
        }:
            self.tts_model.setText(default_onboarding_model)
        self.tts_model.setEnabled(uses_xtts or uses_moss)
        self.advanced_form.setRowVisible(self.tts_model, uses_xtts or uses_moss)
        self.tts_language.setEnabled(uses_xtts or uses_moss)
        self.narrator_speaker.setEnabled(uses_xtts)
        self.update_terms_control()

    def ready_speech_models(self, settings: AppSettings) -> dict[str, str]:
        if self.reading_setup:
            # A custom Stories checkpoint must not replace the live catalogue entry.
            settings = settings.updated(offline_tts_model=None)
        return self.model_setup.ready_models(settings)

    def _refresh_speech_models(self) -> None:
        settings = (
            self._base_settings()
            if hasattr(self, "speech_summary")
            else self.reading_speech_settings()
        )
        self.speech_backend.set_models(
            self.ready_speech_models(settings),
            settings.live_model_choice if settings.live_model_selected else None,
            select_only=not settings.live_model_selected,
        )
        if not settings.live_model_selected:
            self.live_model_choice = self.speech_backend.currentData()
        if hasattr(self, "speech_summary"):
            self.update_backend_controls()
            if (
                not settings.live_model_selected
                and self.live_model_choice is not None
                and hasattr(self, "flow")
            ):
                self.flow.draft_settings = self.flow.draft_settings.with_live_model(
                    self.live_model_choice
                )
                self.flow.test_page.invalidate_result()
            self.update_validation_summary()

    def _speech_backend_selected(self) -> None:
        backend = self.speech_backend.currentData()
        if backend is not None:
            self.live_model_choice = backend
            if self.reading_setup:
                self.flow.draft_settings = self.flow.draft_settings.with_live_model(
                    backend
                )
                self.flow.test_page.invalidate_result()
            self.update_validation_summary()

    def _connect_validation_updates(self) -> None:
        self.narrator_reference.textEdited.connect(self._use_narrator_file)
        for recorder in (self.read_hotkey, self.live_hotkey):
            recorder.keySequenceChanged.connect(self.update_validation_summary)
        self.ocr_language.currentTextChanged.connect(self.update_validation_summary)
        for field in (
            self.tts_model,
            self.tts_language,
            self.narrator_reference,
            self.voice_manifest,
            self.narrator_speaker,
        ):
            field.textChanged.connect(self.update_validation_summary)
        self.capture_mode.currentIndexChanged.connect(self.update_validation_summary)
        self.game_window.selection_changed.connect(self._game_window_changed)
        self.game_pack.textChanged.connect(self.update_validation_summary)
        self.speech_backend.currentIndexChanged.connect(self.update_validation_summary)
        self.terms.toggled.connect(self.update_validation_summary)
        self.model_setup.pocket_cloning_installed.connect(
            self.update_validation_summary
        )

    def validation_errors(self) -> tuple[ValidationError, ...]:
        errors: list[ValidationError] = []

        def add(widget: QWidget, message: str) -> None:
            if message:
                errors.append((widget, message))

        if not self.reading_setup:
            for recorder, message in hotkey_recording_errors(
                {"Read once": self.read_hotkey, "Live reading": self.live_hotkey}
            ):
                add(recorder, message)
        if (
            self.capture_mode.currentData() == "window"
            and not self.game_window.selected_text().strip()
        ):
            add(
                self.game_window,
                self._window_discovery_issue or "Select the game window to continue.",
            )
        if not self.ocr_language.code():
            add(self.ocr_language, "Choose the OCR language shown in the game.")
        if self.reading_setup:
            return tuple(errors)

        backend = self.speech_backend.currentData()
        if backend not in self.model_setup.ready_models(self._base_settings()):
            add(
                self.speech_backend,
                "Choose a speech model to continue.",
            )
        if backend in {"coqui-xtts", "moss-tts"} and not self.tts_model.text().strip():
            add(self.tts_model, "Speech model: choose a model.")
        if (
            backend in {"coqui-xtts", "moss-tts"}
            and not self.tts_language.text().strip()
        ):
            add(self.tts_language, "TTS language: enter a language code.")
        if backend == "coqui-xtts" and not self.terms.isChecked():
            add(self.terms, "XTTS license: accept the CPML terms.")
        narrator_reference = self.narrator_reference.text().strip()
        narrator_binding = self.voice_library.binding("Narrator")
        if (
            backend == "qwen-tts"
            and not narrator_reference
            and not (narrator_binding and narrator_binding.source_sha256s)
        ):
            add(
                self.choose_narrator_button,
                "Narrator voice: choose a game voice or reference recording for Qwen3-TTS.",
            )
        if (
            backend is not None
            and narrator_reference
            and narrator_binding is None
            and not Path(narrator_reference).expanduser().is_file()
        ):
            add(
                self.narrator_reference,
                "Narrator reference: the selected file does not exist.",
            )
        if (
            backend == "moss-tts"
            and not narrator_reference
            and narrator_binding is None
        ):
            add(
                self.choose_narrator_button,
                "Narrator voice: choose a game voice for MOSS-TTS. "
                "You can listen before choosing.",
            )
        game_pack = self.game_pack.text().strip()
        errors.extend(
            (getattr(self, name), message)
            for name, message in content_path_import_errors(
                {
                    name: getattr(self, name).text()
                    for name in ("game_pack", "voice_manifest")
                },
                self.original_settings,
            )
        )
        manifest = self.voice_manifest.text().strip()
        if not game_pack and manifest and not Path(manifest).expanduser().is_file():
            add(
                self.voice_manifest,
                "Voice manifest: the selected file does not exist.",
            )
        if game_pack and not any(widget is self.game_pack for widget, _ in errors):
            try:
                apply_game_pack(self._base_settings(), game_pack)
            except (GamePackError, OSError) as error:
                add(self.game_pack, f"Game pack: {error}.")
        return tuple(errors)

    def update_validation_summary(self, *_args: object) -> tuple[ValidationError, ...]:
        selected = self.speech_backend.currentData() is not None
        if self.install_panel is not None:
            recommend = not self.speech_backend.count() and (
                self.ocr_language.code() in {"eng", "en"}
                or self.install_panel.installing
            )
            self.speech_form.setRowVisible(self.install_panel, recommend)
            self.speech_form.setRowVisible(self.model_picker_row, not recommend)
        if selected:
            rows = speech_configuration_rows(
                self.reading_speech_settings()
                if self.reading_setup
                else self._base_settings().updated(
                    narrator_speaker=self.narrator_speaker.text().strip() or None,
                    tts_speaker_wav=self.narrator_reference.text().strip() or None,
                ),
            )
            if self.reading_setup:
                self.speech_summary.setTextFormat(Qt.TextFormat.PlainText)
                self.speech_summary.setText(rows[0][1])
                self.speech_summary.setMinimumWidth(
                    self.speech_backend.minimumSizeHint().width()
                )
            else:
                set_labeled_text(self.speech_summary, rows[:1])
        else:
            self.speech_summary.clear()
        self.speech_summary.setVisible(selected)
        self.choose_narrator_button.setVisible(selected)
        if self.reading_setup:
            self.speech_form.setRowVisible(self.narrator_row, selected)
        self.speech_summary.setToolTip(
            ""
            if self.reading_setup
            else "Choose game voice opens the narrator picker. "
            "Manual reference files are optional in Advanced options."
        )
        errors = self.validation_errors()
        visible_errors = [
            (widget, message)
            for widget, message in errors
            if widget is not self.speech_backend
        ]
        self.validation_notice.show_message(
            "\n".join(message for _widget, message in visible_errors)
        )
        self.completeChanged.emit()
        return errors

    def isComplete(self) -> bool:
        return not self.validation_errors()

    def validatePage(self) -> bool:
        errors = self.update_validation_summary()
        if errors:
            widget, _message = errors[0]
            if self.advanced_content.isAncestorOf(widget):
                self._set_advanced_expanded(True)
            self.configuration_scroll.ensureWidgetVisible(widget, 0, 16)
            widget.setFocus(Qt.FocusReason.OtherFocusReason)
            return False

        self.flow.draft_settings = self.settings()
        self.flow.draft_window = (
            self.game_window.selected_window()
            if self.flow.draft_settings.capture_mode == "window"
            else None
        )
        return True

    def reading_speech_settings(self) -> AppSettings:
        if self.live_model_choice is not None:
            return self.original_settings.with_live_model(self.live_model_choice)
        return self.original_settings

    def _base_settings(self) -> AppSettings:
        """Project draft controls; recorded shortcuts are applied on save."""
        if self.reading_setup:
            return (
                self.reading_speech_settings()
                .with_game_content(self._draft_game_content())
                .updated(
                    capture_mode=self.capture_mode.currentData(),
                    ocr_language=self.ocr_language.code(),
                    auto_advance_enabled=self.auto_advance.isChecked(),
                    game_window_title=self.game_window.selected_text().strip() or None,
                    xtts_terms_accepted=self.terms.isChecked(),
                )
            )

        def optional_text(widget: QLineEdit) -> str | None:
            return widget.text().strip() or None

        backend, model = speech_model_selection(
            self.speech_backend.currentData() or self._speech_backend_value,
            optional_text(self.tts_model),
        )
        return AppSettings.from_mapping(
            {
                **asdict(
                    self.original_settings.with_game_content(self._draft_game_content())
                ),
                "speaker_announcement_mode": self.speaker_announcement_mode,
                "announce_speaker_changes": self.announce_speaker_changes,
                "capture_mode": self.capture_mode.currentData(),
                "auto_advance_enabled": self.auto_advance.isChecked(),
                "game_window_title": self.game_window.selected_text().strip() or None,
                "game_pack": optional_text(self.game_pack),
                "speech_backend": backend,
                "live_model_selected": (
                    self.original_settings.live_model_selected
                    or self.live_model_choice is not None
                    or (
                        self.speech_backend.currentData() is not None
                        and self.speech_backend.currentData()
                        != self.original_settings.live_model_choice
                    )
                ),
                "tts_model": model,
                "tts_profile": self.tts_profile,
                "ocr_language": self.ocr_language.code(),
                "tts_language": optional_text(self.tts_language),
                "tts_speaker_wav": optional_text(self.narrator_reference),
                "narrator_speaker": optional_text(self.narrator_speaker),
                "xtts_terms_accepted": self.terms.isChecked(),
            }
        )

    def _preview_settings(self) -> AppSettings:
        settings = self._base_settings()
        if hasattr(self, "flow"):
            settings = settings.updated(
                discover_text_layouts=self.flow.calibration_page.discover_text_layouts.isChecked()
            )
        if capture_target_identity(
            settings.capture_mode, settings.game_window_title
        ) != capture_target_identity(
            self.original_settings.capture_mode,
            self.original_settings.game_window_title,
        ):
            settings = settings.updated(active_profile_id=None)
        if settings.game_pack and not self.reading_setup:
            settings = apply_game_pack(settings)
        return settings

    def settings(self) -> AppSettings:
        if self.reading_setup:
            return self._preview_settings()
        hotkeys = self.hotkey_assignments()
        return self._preview_settings().updated(
            read_hotkey=hotkeys["Read once"], live_hotkey=hotkeys["Live reading"]
        )

    def hotkey_assignments(self) -> dict[str, str]:
        return {
            "Read once": self.read_hotkey.hotkey(),
            "Live reading": self.live_hotkey.hotkey(),
        }


class DiagnosticsPage(QWizardPage):
    runtime_progress = Signal(object, str)

    def __init__(self, diagnostics: _DiagnosticsService) -> None:
        super().__init__()
        self.diagnostics = diagnostics
        self.flow: OnboardingWizard
        self.complete = False
        self.moss_download_allowed = False
        self.diagnostic_results: tuple[DiagnosticResult, ...] = ()
        self._checked_settings: AppSettings | None = None
        self._capture_retry_results: tuple[DiagnosticResult, ...] = ()
        self.cancellation = Event()
        self.runtime_progress.connect(self._runtime_progress)
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._checks_finished)
        self.setTitle("Check required components")
        self.setSubTitle("Errors must be fixed before setup can continue.")
        self.status = QLabel("Checks have not run.")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        self.results = QListWidget()
        self.results.setAccessibleName("Setup diagnostic results")
        self.results.setMaximumHeight(96)
        self.results.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results.hide()
        self.results.itemSelectionChanged.connect(self._update_remediation)
        remediation = self._build_remediation_controls()
        actions = QHBoxLayout()
        self.retry_button = QPushButton("Run checks again")
        set_action_icon(self.retry_button, "refresh-cw")
        self.retry_button.clicked.connect(self.start_checks)
        self.retry_button.hide()
        self.cancel_button = QPushButton("Cancel checks")
        set_action_icon(self.cancel_button, "x")
        self.cancel_button.clicked.connect(self.cancel_checks)
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        self.install_moss_button = QPushButton("Install OpenMOSS")
        set_action_icon(self.install_moss_button, "download")
        self.install_moss_button.setAccessibleDescription(
            "Download and install the displayed OpenMOSS runtime and model files"
        )
        self.install_moss_button.clicked.connect(self.install_moss)
        self.install_moss_button.hide()
        actions.addWidget(self.install_moss_button)
        actions.addWidget(self.retry_button)
        actions.addWidget(self.cancel_button)
        actions.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(actions)
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addWidget(self.results)
        layout.addLayout(remediation)
        layout.addStretch()

    def _build_remediation_controls(self) -> QVBoxLayout:
        self.remediation_reason = QLabel()
        self.remediation_reason.setWordWrap(True)
        self.remediation_reason.setAccessibleName("Selected setup issue guidance")
        self.remediation_button = QPushButton("Fix selected issue")
        set_action_icon(self.remediation_button, "wand-sparkles")
        self.remediation_button.setEnabled(False)
        self.remediation_button.hide()
        self.remediation_button.setAccessibleDescription(
            "Open the most direct available action for the selected setup issue"
        )
        self.remediation_button.clicked.connect(self._run_remediation)
        remediation = QVBoxLayout()
        remediation.addWidget(self.remediation_reason)
        remediation_action = QHBoxLayout()
        remediation_action.addWidget(self.remediation_button)
        remediation_action.addStretch()
        remediation.addLayout(remediation_action)
        return remediation

    def initializePage(self) -> None:
        if self.complete:
            return
        self.moss_download_allowed = False
        self.start_checks()

    def _request_moss_installation(
        self, remaining: int, required: int, free: int
    ) -> None:
        self.runner.cancel()
        self.results.clear()
        self.results.hide()
        self.diagnostic_results = ()
        self.complete = False
        enough = free >= required
        self.status.setText(
            f"OpenMOSS needs a {remaining / 1e9:.1f} GB download and "
            f"{required / 1e9:.1f} GB free including working space. "
            f"This computer has {free / 1e9:.1f} GB free."
            + (
                " Choose Install OpenMOSS to continue."
                if enough
                else " Free disk space, then refresh this check."
            )
        )
        self.progress.hide()
        self.install_moss_button.show()
        self.install_moss_button.setEnabled(enough)
        self.retry_button.setText("Refresh disk space")
        self.retry_button.setEnabled(True)
        self.retry_button.show()
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        self._update_remediation()
        self.completeChanged.emit()

    def install_moss(self) -> None:
        self.moss_download_allowed = True
        self.start_checks()

    def start_checks(self, *, capture_only: bool = False) -> None:
        capture_only = (
            capture_only
            and isinstance(self.diagnostics, OnboardingDiagnostics)
            and self._checked_settings == self.flow.draft_settings
            and bool(self.diagnostic_results)
        )
        if (
            not capture_only
            and not self.moss_download_allowed
            and isinstance(self.diagnostics, OnboardingDiagnostics)
        ):
            space = self.diagnostics.moss_installation_space(self.flow.draft_settings)
            if space is not None:
                self._request_moss_installation(*space)
                return
        self.cancellation.set()
        self.cancellation = Event()
        self.runner.cancel()
        self._capture_retry_results = self.diagnostic_results if capture_only else ()
        self._checked_settings = self.flow.draft_settings
        selected_window = self.flow.draft_window
        self.results.clear()
        self.results.hide()
        self.diagnostic_results = ()
        self.complete = False
        self.status.setText(
            "Capturing the selected game window. Please wait..."
            if capture_only
            else "Preparing speech runtime and checking required components. Please wait..."
        )
        self.progress.show()
        self.install_moss_button.hide()
        self.retry_button.setText("Run checks again")
        self.retry_button.setEnabled(False)
        self.retry_button.hide()
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self._update_remediation()
        self.completeChanged.emit()
        if capture_only and isinstance(self.diagnostics, OnboardingDiagnostics):
            self.runner.start(
                self.diagnostics.run,
                self.flow.draft_settings,
                cancellation=self.cancellation,
                capture_only=True,
                selected_window=selected_window,
            )
            return
        if isinstance(self.diagnostics, OnboardingDiagnostics):
            cancellation = self.cancellation
            self.runner.start(
                self.diagnostics.prepare_and_run,
                self.flow.draft_settings,
                cancellation=cancellation,
                progress=lambda message: self.runtime_progress.emit(
                    cancellation, message
                ),
                allow_moss_download=self.moss_download_allowed,
                selected_window=selected_window,
            )
        else:
            self.runner.start(self.diagnostics.run, self.flow.draft_settings)

    def _runtime_progress(self, cancellation: object, message: str) -> None:
        if (
            cancellation is self.cancellation
            and self.runner.active
            and not cancellation.is_set()
        ):
            self.status.setText(message)

    def cancel_checks(self) -> None:
        self.cancellation.set()
        if not self.runner.cancel():
            return
        self.complete = False
        self.diagnostic_results = ()
        self.progress.hide()
        self.retry_button.setEnabled(True)
        self.retry_button.show()
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        self.status.setText("Checks cancelled. Run them again to continue.")
        self._update_remediation()
        self.completeChanged.emit()

    def cleanupPage(self) -> None:
        self.cancel_checks()

    def _checks_finished(self, diagnostics: object, error: Exception | None) -> None:
        self.progress.hide()
        self.retry_button.setEnabled(True)
        self.retry_button.show()
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        if error is not None:
            from vntts.moss_cpp_installation import MossCppInstallRequired

            if isinstance(error, MossCppInstallRequired):
                self.moss_download_allowed = False
                self._request_moss_installation(*error.download_space)
                return
            self.complete = False
            self.diagnostic_results = ()
            self.results.clear()
            self.results.addItem("[ERROR] Diagnostics failed")
            self.results.show()
            self.status.setText(
                f"Setup could not finish: {error}\nUse Run checks again to retry."
            )
            self._update_remediation()
            self.completeChanged.emit()
            return
        if not is_diagnostic_results(diagnostics) or (
            self._capture_retry_results
            and (len(diagnostics) != 1 or diagnostics[0].name != "Capture source")
        ):
            self.complete = False
            self.diagnostic_results = ()
            self.results.clear()
            self.results.addItem("[ERROR] Diagnostics returned an invalid result.")
            self.results.show()
            self.status.setText(
                "Setup could not finish: diagnostics returned an invalid result."
            )
            self._update_remediation()
            self.completeChanged.emit()
            return
        if self._capture_retry_results:
            diagnostics = tuple(
                diagnostics[0] if result.name == "Capture source" else result
                for result in self._capture_retry_results
            )
            self._capture_retry_results = ()
        self.diagnostic_results = diagnostics
        self.complete = all(result.passed for result in self.diagnostic_results)
        for result in self.diagnostic_results:
            prefix = {
                "ok": "[OK]",
                "warning": "[WARNING]",
                "error": "[ERROR]",
            }[result.status]
            self.results.addItem(f"{prefix} {result.name}")
        self.results.setVisible(bool(self.diagnostic_results))
        self.status.setText(
            "Checks complete."
            if self.complete
            else "Checks complete with errors that must be fixed."
        )
        preferred_row = next(
            (
                row
                for row, result in enumerate(self.diagnostic_results)
                if result.status == "error"
            ),
            next(
                (
                    row
                    for row, result in enumerate(self.diagnostic_results)
                    if result.status == "warning" and result.remediation
                ),
                0 if self.diagnostic_results else None,
            ),
        )
        if preferred_row is not None:
            self.results.setCurrentRow(preferred_row)
        self._update_remediation()
        self.completeChanged.emit()

    def _selected_result(self) -> DiagnosticResult | None:
        row = self.results.currentRow()
        if row < 0 or row >= len(self.diagnostic_results):
            return None
        return self.diagnostic_results[row]

    def _update_remediation(self) -> None:
        result = self._selected_result()
        if result is None or result.status == "ok":
            self.remediation_reason.setText("")
            self.remediation_button.setEnabled(False)
            self.remediation_button.hide()
            self.remediation_button.setText("Fix selected issue")
            set_action_icon(self.remediation_button, "wand-sparkles")
            return
        if result.status == "warning" and result.remediation is None:
            self.remediation_reason.setText(result.message)
            self.remediation_button.hide()
            return
        if result.remediation == "external-ocr":
            self.remediation_reason.setText(
                f"{result.message} Install Tesseract with {self.flow.draft_settings.ocr_language} "
                "language data, restart VNTTS, then run checks again."
            )
            self.remediation_button.setText("Tesseract install guide")
            set_action_icon(self.remediation_button, "circle-help")
            self.remediation_button.show()
            self.remediation_button.setEnabled(True)
            return
        if result.remediation == "external-audio":
            self.remediation_reason.setText(
                f"{result.message} Connect and select an output device in system "
                "sound settings, then run checks again."
            )
            self.remediation_button.hide()
            return
        if result.remediation == "external-capture-runtime":
            self.remediation_reason.setText(result.message)
            self.remediation_button.hide()
            return
        self.remediation_reason.setText(result.message)
        labels = {
            "retry-capture": "Retry capture",
            "story-area": "Set Reading areas",
            "settings": "Open setup options",
            "voices": "Open Voices",
            "permissions": "Open macOS permissions",
        }
        remediation = result.remediation
        self.remediation_button.setText(
            labels.get(remediation, "Show installation help")
            if remediation is not None
            else "Show installation help"
        )
        icon = {
            "retry-capture": "refresh-cw",
            "story-area": "scan",
            "settings": "settings",
            "voices": "audio-lines",
            "permissions": "key-round",
        }.get(remediation or "", "circle-help")
        set_action_icon(self.remediation_button, icon)
        self.remediation_button.setEnabled(True)
        self.remediation_button.show()

    def _run_remediation(self) -> None:
        result = self._selected_result()
        if result is None or result.status == "ok":
            return
        if result.remediation == "external-ocr":
            if not QDesktopServices.openUrl(
                QUrl("https://tesseract-ocr.github.io/tessdoc/Installation.html")
            ):
                self.remediation_reason.setText(
                    "Could not open the guide. Visit "
                    "https://tesseract-ocr.github.io/tessdoc/Installation.html "
                    "in a browser, then run checks again."
                )
            return
        actions = {
            "retry-capture": lambda: self.start_checks(capture_only=True),
            "permissions": self.flow.configuration_page.open_macos_permissions,
            "story-area": lambda: self.flow.show_page(
                self.flow.pages.index(self.flow.calibration_page)
            ),
        }
        if result.remediation in actions:
            actions[result.remediation]()
            return
        if result.remediation in {"settings", "voices"}:
            self.flow.show_page(self.flow.pages.index(self.flow.configuration_page))
            if result.remediation == "voices":
                QTimer.singleShot(
                    0,
                    self.flow.configuration_page,
                    self.flow.configuration_page.choose_narrator,
                )
            else:
                self.flow.configuration_page._set_advanced_expanded(True)
            return
        self.remediation_reason.setText(
            f"{result.message} Install the missing component using the "
            "Requirements section in the VNTTS README, then run checks again."
        )
        self.remediation_button.setEnabled(False)

    def isComplete(self) -> bool:
        return self.complete


class CalibrationPage(QWizardPage):
    def __init__(
        self,
        capture_target_factory: CaptureTargetFactory,
        capture_region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        story_recognizer: StoryAreaRecognizer | None = None,
        *,
        discover_text_layouts: bool = True,
        reading_setup: bool = False,
    ) -> None:
        super().__init__()
        self.capture_target_factory = capture_target_factory
        self.capture_region = capture_region
        self.story_region = story_region
        self.story_recognizer = story_recognizer
        self._capture_story_area = False
        self._capture_binding: CaptureBinding | None = None
        self.flow: OnboardingWizard
        self.calibrated = False
        self.story_calibrated = False
        self.overlay: DialogRegionOverlay | None = None
        self.pending_capture_target: WindowCaptureTarget | None = None
        self._calibration_cancelled = False
        self._capture_cancelled = Event()
        self._capture_visibility: CaptureWindowVisibility | None = None
        self.capture_runner = LatestTaskRunner(self)
        self.capture_runner.finished.connect(self._capture_finished)
        self.capture_timer = QTimer(self)
        self.capture_timer.setSingleShot(True)
        self.capture_timer.timeout.connect(self.open_overlay)
        self.setTitle("Reading areas")
        self.status_notice = InlineNotice()
        self.status = self.status_notice.label
        self.status.setAccessibleName("Reading area status")
        self.instructions = QLabel("Where the speaker name and dialogue appear.")
        self.instructions.setWordWrap(True)
        self.button = QPushButton("Set dialogue area...")
        set_action_icon(self.button, "scan")
        self.button.clicked.connect(self.calibrate)
        self.story_instructions = QLabel(
            "Optional. Include captions outside the dialogue box. "
            "You can set this before a caption appears."
        )
        self.story_instructions.setWordWrap(True)
        self.discover_text_layouts = QCheckBox(STORY_READING_LABEL)
        self.discover_text_layouts.setToolTip(STORY_READING_HINT)
        self.discover_text_layouts.setChecked(discover_text_layouts)
        self.discover_text_layouts.toggled.connect(self._discovery_toggled)
        self.story_button = QPushButton("Set story area...")
        set_action_icon(self.story_button, "scan")
        self.story_button.clicked.connect(lambda: self.calibrate(story_area=True))
        areas = QGridLayout()
        areas.setHorizontalSpacing(12)
        areas.setVerticalSpacing(10)
        areas.setColumnStretch(1, 1)
        for row, button, description in (
            (0, self.button, self.instructions),
            (3, self.story_button, self.story_instructions),
        ):
            button.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            areas.addWidget(button, row, 0)
            areas.addWidget(description, row, 1)
        self.story_options = None
        if reading_setup:
            self.story_options = SectionButton("Story captions (optional)")
            areas.addWidget(self.story_options, 1, 0, 1, 2)
            for widget in (
                self.discover_text_layouts,
                self.story_button,
                self.story_instructions,
            ):
                widget.hide()
                self.story_options.toggled.connect(widget.setVisible)
        areas.addWidget(self.discover_text_layouts, 2, 0, 1, 2)
        layout = QVBoxLayout(self)
        layout.addWidget(self.status_notice)
        layout.addLayout(areas)
        layout.addStretch()
        self._refresh_areas()

    def initializePage(self) -> None:
        self._refresh_areas()

    def _discovery_toggled(self, enabled: bool) -> None:
        if not enabled and self._capture_story_area:
            self.cancel_calibration()
        self.flow.draft_settings = self.flow.draft_settings.updated(
            discover_text_layouts=enabled
        )
        self.flow.test_page.invalidate_result()
        if self.flow.diagnostics_page is not None:
            self.flow.diagnostics_page.complete = False
        self._refresh_areas()
        self.completeChanged.emit()

    def _refresh_areas(self) -> None:
        self.button.setText(
            "Adjust dialogue area..." if self.calibrated else "Set dialogue area..."
        )
        self.story_button.setText(
            "Adjust story area..." if self.story_calibrated else "Set story area..."
        )
        discovery_enabled = self.discover_text_layouts.isChecked()
        if self.story_options is not None:
            self.story_options.setText(
                "Story captions · Area selected"
                if discovery_enabled and self.story_calibrated
                else "Story captions (optional)"
            )
        self.story_button.setEnabled(discovery_enabled and self.calibrated)
        self.story_instructions.setEnabled(discovery_enabled)
        self.status_notice.show_message(
            "Set the dialogue area first."
            if not self.calibrated
            else "Dialogue area ready. Keep a line on screen to hear it. "
            "You can add a story area later in Settings."
            if discovery_enabled and not self.story_calibrated
            else "",
            QStyle.StandardPixmap.SP_MessageBoxInformation,
        )

    def calibrate(self, *, story_area: bool = False) -> None:
        if (
            self.capture_timer.isActive()
            or self.capture_runner.active
            or self.overlay is not None
        ):
            return
        settings = self.flow.draft_settings
        if story_area and (
            not self.calibrated or not self.discover_text_layouts.isChecked()
        ):
            self._refresh_areas()
            return
        self._capture_story_area = story_area
        self._capture_binding = self.flow.capture_binding()
        self._refresh_areas()
        self.status_notice.show_message(
            "Capturing the game..."
            if settings.capture_mode == "window"
            else "Capturing the screen...",
            QStyle.StandardPixmap.SP_MessageBoxInformation,
        )
        capture_target = None
        if settings.capture_mode == "window":
            try:
                capture_target = self.capture_target_factory(settings.game_window_title)
                if (
                    self.flow.draft_window is not None
                    and capture_target.selected_window != self.flow.draft_window
                ):
                    capture_target = WindowCaptureTarget(
                        self.flow.draft_window.title, capture_target.backend
                    )
                    capture_target.bind_window(self.flow.draft_window)
            except WindowCaptureError as error:
                self._capture_failed(error)
                return
        self.pending_capture_target = capture_target
        self._calibration_cancelled = False
        self._capture_cancelled = Event()
        self.flow.installEventFilter(self)
        self._capture_visibility = (
            CaptureWindowVisibility(
                self,
                may_restore=lambda window: (
                    window is not self.flow
                    or (isValid(self.flow) and not self._calibration_cancelled)
                ),
            )
            if settings.capture_mode == "screen"
            else None
        )
        self.capture_timer.start(200 if settings.capture_mode == "screen" else 0)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            watched is getattr(self, "flow", None)
            and event.type() == QEvent.Type.DeferredDelete
        ):
            self.cancel_calibration()
        return super().eventFilter(watched, event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.DeferredDelete:
            self.cancel_calibration()
        return super().event(event)

    def open_overlay(self) -> None:
        if (
            self._calibration_cancelled
            or self.capture_runner.active
            or self.overlay is not None
        ):
            return
        self.capture_timer.stop()
        self.capture_runner.start(
            self._capture_background,
            self.pending_capture_target,
            self._capture_cancelled,
        )

    @staticmethod
    def _capture_background(
        capture_target: WindowCaptureTarget | None, cancelled: Event
    ) -> tuple[WindowGeometry | None, Image.Image]:
        if cancelled.is_set():
            raise RuntimeError("Calibration capture cancelled")
        return capture_calibration_preview(capture_target, cancel=cancelled)

    def _capture_finished(self, preview: object, error: Exception | None) -> None:
        if self._calibration_cancelled:
            return
        if (
            error is not None
            or not isinstance(preview, tuple)
            or len(preview) != 2
            or not isinstance(preview[1], Image.Image)
        ):
            self._capture_failed(error)
            return
        geometry, background = preview
        binding = self._capture_binding
        if binding != self.flow.capture_binding():
            self.restore_wizard()
            self.status_notice.show_message(
                "The selected game changed. Capture the reading areas again.",
            )
            return

        def validate_selection(_region: DialogRegion) -> None:
            if binding != self.flow.capture_binding():
                raise ValueError(
                    "The selected game changed. Capture the reading areas again."
                )

        try:
            if self._capture_story_area:
                overlay = show_calibration_overlay(
                    geometry,
                    background=background,
                    save_region=validate_selection,
                    capture_region=self.story_region,
                    story_dialogue_region=self.capture_region,
                    story_recognizer=self.story_recognizer,
                    model_setup=self.flow.model_setup,
                )
            else:
                overlay = show_calibration_overlay(
                    geometry,
                    background=background,
                    save_region=validate_selection,
                    capture_region=self.capture_region,
                )
        except Exception as error:
            self._capture_failed(error)
            return
        self.overlay = overlay
        overlay.selected.connect(
            self.finish_story_area
            if self._capture_story_area
            else self.finish_calibration
        )
        overlay.closed.connect(
            lambda closed_overlay=overlay: self._overlay_closed(closed_overlay)
        )
        overlay.save_failed.connect(self._show_area_error)

    def _show_area_error(self, message: str) -> None:
        self.status_notice.show_message(
            message, QStyle.StandardPixmap.SP_MessageBoxCritical
        )

    def _capture_failed(self, error: Exception | None) -> None:
        self.restore_wizard()
        code = error.code if isinstance(error, CaptureError) else None
        if capture_timed_out(error):
            message = "No frame arrived. Unlock the screen and retry capture."
        elif sys.platform == "darwin" and code == "permission_denied":
            message = "Allow Screen Recording for VNTTS in System Settings, then retry capture."
        elif self.flow.draft_settings.capture_mode == "window" and (
            isinstance(error, WindowNotFoundError)
            or code in {"target_lost", "target_unavailable"}
        ):
            message = "The game window is unavailable. Restore it and retry, or go back to choose another window."
        else:
            message = f"Capture failed: {error or 'no image returned'}"
        button = self.story_button if self._capture_story_area else self.button
        self._show_area_error(message)
        button.setText("Retry capture")
        button.setFocus()

    def _overlay_closed(self, overlay: DialogRegionOverlay) -> None:
        is_current = self.overlay is overlay
        if is_current:
            self.overlay = None
        overlay.deleteLater()
        if is_current and not self._calibration_cancelled:
            self.restore_wizard()
            self._refresh_areas()

    def cleanupPage(self) -> None:
        self.cancel_calibration()

    def cancel_calibration(self) -> None:
        self.capture_timer.stop()
        self._calibration_cancelled = True
        self._capture_cancelled.set()
        self.capture_runner.cancel()
        if self.overlay is not None:
            self.overlay.close()
        self.restore_wizard()

    def finish_calibration(self, region: DialogRegion) -> None:
        if region != self.capture_region or not self.calibrated:
            self.flow.test_page.invalidate_result()
        self.capture_region = region
        self.calibrated = True
        if self.story_region is not None and not self.story_region.contains(region):
            self.story_region = None
            self.story_calibrated = False
        self._refresh_areas()
        self.completeChanged.emit()

    def finish_story_area(self, region: DialogRegion) -> None:
        if (
            self._capture_binding is not None
            and self._capture_binding != self.flow.capture_binding()
        ):
            self._show_area_error(
                "The selected game changed. Select the story area again."
            )
            return
        if not self.calibrated or self.capture_region is None:
            self._refresh_areas()
            return
        if not region.contains(self.capture_region):
            self._show_area_error(
                "The story area must include the entire dialogue area."
            )
            return
        if region != self.story_region or not self.story_calibrated:
            self.flow.test_page.invalidate_result()
        self.story_region = region
        self.story_calibrated = True
        self._refresh_areas()
        self.completeChanged.emit()

    def restore_wizard(self) -> None:
        visibility = self._capture_visibility
        self._capture_visibility = None
        if visibility is not None:
            visibility.restore()

    def isComplete(self) -> bool:
        return (
            self.calibrated
            and self.capture_region is not None
            and (
                not self.discover_text_layouts.isChecked()
                or (
                    self.story_calibrated
                    and self.story_region is not None
                    and self.story_region.contains(self.capture_region)
                )
            )
        )

    def validatePage(self) -> bool:
        return self.isComplete()


class ReadingTestPhase(Enum):
    PREPARING = "Preparing to read this line..."
    VOICE = "Preparing the voice. The first load can take a moment."
    RECOGNIZING = "Recognizing the dialogue..."
    PLAYING = "Playing the captured line..."


class EndToEndTestPage(QWizardPage):
    test_requested = Signal(object)
    cancel_requested = Signal()

    def __init__(
        self, speech_controls: QWidget | None = None, *, needs_live_speech: bool = True
    ) -> None:
        super().__init__()
        self.flow: OnboardingWizard
        self.successful = False
        self.preview_line: tuple[str, str] | None = None
        self.running = False
        self.cancelling = False
        self.setTitle("Test OCR and speech")
        self.instructions = QLabel(
            "Keep the line visible in the game and listen to the result."
            if speech_controls is not None
            else "Keep the line visible in the selected area. The test uses your audio "
            "source setting. Lines voiced by the game are skipped."
        )
        self.instructions.setWordWrap(True)
        self.button = QPushButton("Run OCR-to-speech test")
        set_playback_button_state(self.button, "idle", label="OCR-to-speech test")
        self.button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.button.clicked.connect(self.run_test)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.hide()
        self.status = QLabel("The test has not run.")
        self.status.setWordWrap(True)
        self.sample = QGroupBox("Recognized line")
        self.sample_text = QLabel()
        self.sample_text.setTextFormat(Qt.TextFormat.PlainText)
        self.sample_text.setWordWrap(True)
        self.sample_text.setAccessibleName("Recognized line from the speech test")
        sample_layout = QVBoxLayout(self.sample)
        sample_layout.setContentsMargins(12, 12, 12, 12)
        sample_layout.addWidget(self.sample_text)
        self.sample.hide()
        self.error_notice = InlineNotice()
        self.error_notice.label.setAccessibleName("Reading test error")
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        self.speech_controls = speech_controls
        if self.speech_controls is not None:
            self.speech_slot = QVBoxLayout()
            layout.addLayout(self.speech_slot)
            self.speech_slot.addWidget(self.speech_controls)
            self.speech_controls.setVisible(needs_live_speech)
        layout.addWidget(self.instructions)
        actions = QHBoxLayout()
        actions.addWidget(self.button)
        self.change_voice = QPushButton("Change voice…", self)
        set_action_icon(self.change_voice, "audio-lines")
        self.change_voice.setAutoDefault(False)
        self.change_voice.clicked.connect(lambda: self.flow.request_voices())
        self.change_voice.hide()
        actions.addWidget(self.change_voice)
        actions.addStretch()
        layout.addLayout(actions)
        layout.addWidget(self.progress)
        layout.addWidget(self.sample)
        layout.addWidget(self.status)
        layout.addWidget(self.error_notice)
        layout.addStretch()

    def invalidate_result(self) -> None:
        self.preview_line = None
        self.change_voice.hide()
        if self.successful:
            if self.flow.reading_setup:
                self._set_reading_action("Read this line")
            self.sample.hide()
            self.sample_text.clear()
            self.status.clear()
        self.successful = False

    def _set_reading_action(self, caption: str) -> None:
        self.button.setText(caption)
        self.button.setAccessibleName(caption)
        self.button.setToolTip(caption)

    def initializePage(self) -> None:
        if self.successful:
            return
        self.running = False
        self.cancelling = False
        self.button.setEnabled(True)
        set_playback_button_state(self.button, "idle", label="OCR-to-speech test")
        if self.flow.reading_setup:
            self._set_reading_action("Read this line")
        else:
            self.button.setText("Run OCR-to-speech test")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.hide()
        self.status.setText("" if self.flow.reading_setup else "The test has not run.")
        self.status.show()
        self.error_notice.hide()
        self.completeChanged.emit()

    def run_test(self) -> None:
        if self.running:
            self.request_cancel()
            return
        if self.flow.reading_setup:
            config = self.flow.configuration_page
            if not self.flow.speech_model_ready():
                config._refresh_speech_models()
                config.model_picker_row.setFocus()
                return
            if not self.flow.speech_terms_accepted():
                config.terms.setFocus()
                return
            self.flow.draft_settings = self.flow.draft_settings.updated(
                xtts_terms_accepted=config.terms.isChecked()
            )
        replay = self.preview_line if self.successful else None
        self.invalidate_result()
        self.preview_line = replay
        self.running = True
        self.cancelling = False
        self.button.setEnabled(True)
        self.error_notice.hide()
        self.status.show()
        self.set_phase(ReadingTestPhase.PREPARING)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.completeChanged.emit()
        self.test_requested.emit(self.flow.draft_settings)

    def request_cancel(self) -> None:
        if not self.running or self.cancelling:
            return
        self.cancelling = True
        self.button.setEnabled(False)
        set_playback_button_state(self.button, "preparing", label="OCR-to-speech test")
        self.button.setText("Cancelling...")
        self.button.setAccessibleName("Cancelling test")
        self.button.setToolTip("Cancelling test")
        self.status.setText("Cancelling the OCR-to-speech test...")
        self.completeChanged.emit()
        self.cancel_requested.emit()

    def set_phase(self, phase: ReadingTestPhase) -> None:
        if not self.running or self.cancelling:
            return
        self.status.setText(phase.value)
        playing = phase is ReadingTestPhase.PLAYING
        caption = "Stop" if playing else "Cancel test"
        self.button.setProperty("playbackState", "playing" if playing else "preparing")
        set_action_icon(self.button, "square" if playing else "x")
        self.button.setText(caption)
        self.button.setAccessibleName(caption)
        self.button.setToolTip(caption)

    def set_result(self, successful: bool, message: str) -> None:
        cancelled = self.cancelling or message == "OCR-to-speech test cancelled."
        if cancelled:
            successful = False
            message = "OCR-to-speech test cancelled."
        self.successful = successful
        if not successful:
            self.preview_line = None
        self.running = False
        self.cancelling = False
        self.button.setEnabled(True)
        set_playback_button_state(self.button, "idle", label="OCR-to-speech test")
        if self.flow.reading_setup:
            self._set_reading_action("Read this line")
        else:
            self.button.setText("Run OCR-to-speech test")
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if successful else 0)
        self.progress.hide()
        failed = not successful and not cancelled
        self.error_notice.show_message(
            message if failed else "", QStyle.StandardPixmap.SP_MessageBoxCritical
        )
        self.status.setVisible(not failed)
        self.sample.setVisible(successful)
        self.sample_text.setText(message if successful else "")
        if successful:
            if self.flow.reading_setup:
                self._set_reading_action("Play again")
                self.change_voice.setVisible(self.flow.needs_live_speech)
                message = (
                    "Save and start reading to follow the dialogue in your game."
                    if self.flow.start_live_after_save
                    else "Save setup to return to Reading."
                )
            else:
                message = "Finish setup, then choose Prepare offline audio to select stories and voices, or use Start reading immediately."
        self.status.setText("" if failed else message)
        self.completeChanged.emit()
        if successful:
            self.flow.finish_button.setFocus()

    def isComplete(self) -> bool:
        return self.successful


class OnboardingWizard(QDialog):
    test_requested = Signal(object)
    cancel_requested = Signal()
    voices_requested = Signal()

    def __init__(
        self,
        settings: AppSettings,
        *,
        diagnostics: _DiagnosticsService | None = None,
        model_setup: ModelSetup | None = None,
        needs_live_speech: bool = True,
        capture_target_factory: CaptureTargetFactory = WindowCaptureTarget,
        window_loader: WindowLoader = list_windows,
        auto_discover_windows: bool | None = None,
        initial_window: WindowInfo | None = None,
        reading_setup: bool = False,
        start_live: bool = False,
        capture_region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        story_recognizer: StoryAreaRecognizer | None = None,
        remembered_capture_areas: Callable[
            [str, str], tuple[DialogRegion | None, DialogRegion | None]
        ]
        | None = None,
        remembered_game_content: Callable[[str, str | None], dict[str, str | None]]
        | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self.needs_live_speech = needs_live_speech
        self.remembered_capture_areas = remembered_capture_areas
        self.remembered_game_content = remembered_game_content
        self.start_live_after_save = bool(reading_setup and start_live)
        self._initialize_state(settings, auto_discover_windows, reading_setup)
        self.initial_window = self.draft_window = initial_window
        self._build_pages(
            settings,
            diagnostics,
            capture_target_factory,
            window_loader,
            reading_setup,
            capture_region,
            story_region,
        )
        self.calibration_page.story_recognizer = story_recognizer
        self.finished.connect(self.calibration_page.cancel_calibration)
        if self.configuration_page.install_panel is not None:
            self.finished.connect(self.configuration_page.install_panel.cancel)
        navigation = self._build_navigation(reading_setup)
        self._build_layout(navigation)
        for page in (self.calibration_page, self.test_page):
            make_text_copyable(page)
        for label in (
            self.configuration_page.validation_summary,
            self.calibration_page.status,
            self.test_page.status,
        ):
            label.setTextFormat(Qt.TextFormat.PlainText)
        if self.diagnostics_page is not None:
            make_text_copyable(self.diagnostics_page)
            self.diagnostics_page.status.setTextFormat(Qt.TextFormat.PlainText)
            self.diagnostics_page.remediation_reason.setTextFormat(
                Qt.TextFormat.PlainText
            )
        if initial_window is not None:
            self.configuration_page.game_window.select_window(initial_window)
        self.show_page(0)

    def _initialize_state(
        self,
        settings: AppSettings,
        auto_discover_windows: bool | None,
        reading_setup: bool,
    ) -> None:
        self.reading_setup = reading_setup
        self.setWindowTitle(
            "Set up Reading" if reading_setup else "Visual Novel Text to Speech setup"
        )
        self.setMinimumSize(520, 420)
        self.resize(760, 560 if reading_setup else 520)
        self.draft_settings = settings
        self.completed_settings: AppSettings | None = None
        self.pages: list[QWizardPage] = []
        self.current_page_index = 0
        self.auto_discover_windows = (
            QApplication.platformName() != "offscreen"
            if auto_discover_windows is None
            else bool(auto_discover_windows)
        )

    def _build_pages(
        self,
        settings: AppSettings,
        diagnostics: _DiagnosticsService | None,
        capture_target_factory: CaptureTargetFactory,
        window_loader: WindowLoader,
        reading_setup: bool,
        capture_region: DialogRegion | None,
        story_region: DialogRegion | None,
    ) -> None:
        welcome = QWizardPage()
        welcome.setTitle("Set up Visual Novel Text to Speech")
        welcome_text = QLabel(
            "This wizard selects the game, verifies OCR and audio, calibrates "
            "the dialogue area and optional story area, and runs a complete speech test.\n\n"
            "After setup: Prepare offline audio -> choose stories and narrator -> "
            "generate and activate audio -> Start reading in the game. "
            "You can also read immediately with live TTS."
        )
        welcome_text.setWordWrap(True)
        welcome_layout = QVBoxLayout(welcome)
        welcome_layout.addWidget(welcome_text)
        welcome_layout.addStretch()

        self.configuration_page = ConfigurationPage(
            settings,
            window_loader=window_loader,
            reading_setup=reading_setup,
            model_setup=self.model_setup,
            remembered_game_content=self.remembered_game_content,
        )
        self.diagnostics_page = (
            None
            if reading_setup
            else DiagnosticsPage(diagnostics or OnboardingDiagnostics())
        )
        self.calibration_page = CalibrationPage(
            capture_target_factory,
            capture_region,
            story_region,
            discover_text_layouts=settings.discover_text_layouts,
            reading_setup=reading_setup,
        )
        self.test_page = EndToEndTestPage(
            self.configuration_page.speech_controls,
            needs_live_speech=self.needs_live_speech,
        )
        self.test_page.test_requested.connect(self.test_requested.emit)
        self.test_page.cancel_requested.connect(self.cancel_requested.emit)
        if reading_setup:
            self.test_page.setTitle("Try one dialogue line")
            self.test_page.button.setText("Read this line")

        self.stack = QStackedWidget()
        self.configuration_page.flow = self
        if self.configuration_page.live_model_choice is not None:
            self.draft_settings = self.draft_settings.with_live_model(
                self.configuration_page.live_model_choice
            )
        if self.diagnostics_page is not None:
            self.diagnostics_page.flow = self
        self.calibration_page.flow = self
        self.test_page.flow = self
        for page in (
            *((welcome,) if not reading_setup else ()),
            self.configuration_page,
            *((self.diagnostics_page,) if self.diagnostics_page is not None else ()),
            self.calibration_page,
            self.test_page,
        ):
            self.pages.append(page)
            if page is not self.configuration_page:
                scroll = QScrollArea()
                scroll.setFrameShape(QFrame.Shape.NoFrame)
                scroll.setWidgetResizable(True)
                scroll.setHorizontalScrollBarPolicy(
                    Qt.ScrollBarPolicy.ScrollBarAlwaysOff
                )
                scroll.setWidget(page)
                self.stack.addWidget(scroll)
            else:
                self.stack.addWidget(page)
            page.completeChanged.connect(self.update_navigation)

    def _build_navigation(self, reading_setup: bool) -> QHBoxLayout:
        self.step_label = QLabel()
        self.step_label.setProperty("step", True)
        self.step_label.setAccessibleName("Onboarding progress")
        self.step_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.page_title = heading_label(page=True)
        self.page_title.setWordWrap(True)
        self.page_title.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.page_subtitle = QLabel()
        self.page_subtitle.setWordWrap(True)
        self.back_button = QPushButton("Back")
        set_action_icon(self.back_button, "chevron-left")
        self.next_button = QPushButton("Next")
        set_action_icon(self.next_button, "chevron-right")
        self.finish_button = QPushButton(
            "Save and start reading"
            if self.start_live_after_save
            else "Save setup"
            if reading_setup
            else "Finish setup"
        )
        set_action_icon(self.finish_button, "save" if reading_setup else "check")
        self.finish_button.setAccessibleDescription(
            "Save setup and start reading from the selected capture source"
            if self.start_live_after_save
            else "Save setup and return to the dashboard without starting playback"
        )
        self.cancel_button = QPushButton("Cancel")
        set_action_icon(self.cancel_button, "x")
        self.back_button.clicked.connect(self.previous_page)
        self.next_button.clicked.connect(lambda: self.next_page(read_line=True))
        self.dialogue_only_button = QPushButton("Read this line")
        set_action_icon(self.dialogue_only_button, "play")
        self.dialogue_only_button.setAccessibleDescription(
            "Try the selected dialogue now. Add a story area later in Settings."
        )
        self.dialogue_only_button.setAutoDefault(False)
        self.dialogue_only_button.clicked.connect(self._read_dialogue_only)
        self.finish_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        navigation = QHBoxLayout()
        navigation.addWidget(self.cancel_button)
        navigation.addStretch()
        navigation.addWidget(self.back_button)
        navigation.addWidget(self.next_button)
        navigation.addWidget(self.dialogue_only_button)
        navigation.addWidget(self.finish_button)
        return navigation

    def _build_layout(self, navigation: QHBoxLayout) -> None:
        self._heading = QWidget()
        self._heading_layout = QHBoxLayout(self._heading)
        self._heading_layout.setContentsMargins(0, 0, 0, 0)
        self._heading_layout.setSpacing(8)
        self._heading_layout.addWidget(self.page_title, 1)
        self._heading_layout.addWidget(self.step_label)
        self._heading.installEventFilter(self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 20)
        layout.setSpacing(16)
        layout.addWidget(self._heading)
        layout.addWidget(self.page_subtitle)
        layout.addWidget(self.stack, 1)
        layout.addLayout(navigation)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self._heading and event.type() in (
            QEvent.Type.Resize,
            QEvent.Type.LayoutRequest,
        ):
            self._reflow_heading()
        return super().eventFilter(watched, event)

    def _reflow_heading(self) -> None:
        inline_width = (
            self.page_title.fontMetrics().horizontalAdvance(self.page_title.text())
            + self.step_label.fontMetrics().horizontalAdvance(self.step_label.text())
            + self._heading_layout.spacing()
        )
        stacked = inline_width > self._heading.width()
        direction = (
            QBoxLayout.Direction.TopToBottom
            if stacked
            else QBoxLayout.Direction.LeftToRight
        )
        if self._heading_layout.direction() == direction:
            return
        self._heading_layout.setDirection(direction)
        self.step_label.setWordWrap(stacked)
        self.step_label.setAlignment(
            (Qt.AlignmentFlag.AlignLeft if stacked else Qt.AlignmentFlag.AlignRight)
            | Qt.AlignmentFlag.AlignVCenter
        )

    def show_page(self, index: int) -> None:
        previous = self.pages[self.current_page_index]
        if previous is not self.pages[max(0, min(index, len(self.pages) - 1))]:
            cleanup = getattr(previous, "cleanupPage", None)
            if callable(cleanup):
                cleanup()
        self.current_page_index = max(0, min(index, len(self.pages) - 1))
        page = self.pages[self.current_page_index]
        self.stack.setCurrentIndex(self.current_page_index)
        self.step_label.setText(
            f"Step {self.current_page_index + 1} of {len(self.pages)}"
        )
        self.page_title.setText(page.title())
        self.page_subtitle.setText(page.subTitle())
        self.page_subtitle.setVisible(bool(page.subTitle()))
        initializer = getattr(page, "initializePage", None)
        if callable(initializer) and (
            page is not self.configuration_page or self.auto_discover_windows
        ):
            initializer()
        self.update_navigation()

    def previous_page(self) -> None:
        if self.current_page_index:
            self.show_page(self.current_page_index - 1)

    def _read_dialogue_only(self) -> None:
        self.calibration_page.discover_text_layouts.setChecked(False)
        self.next_page(read_line=True)

    def next_page(self, *, read_line: bool = False) -> None:
        page = self.pages[self.current_page_index]
        if (
            self.reading_setup
            and page is self.configuration_page
            and not self.speech_model_ready()
        ):
            self.update_navigation()
            self.configuration_page.model_picker_row.setFocus()
            return
        prior_settings = self.draft_settings
        prior_binding = self.capture_binding()
        had_explicit_window = self.draft_window is not None
        validator = getattr(page, "validatePage", None)
        if callable(validator) and validator() is False:
            return
        if page is self.configuration_page and (
            self.draft_settings != prior_settings
            or self.capture_binding() != prior_binding
        ):
            if self.diagnostics_page is not None:
                self.diagnostics_page.complete = False
            if (
                self.draft_settings.capture_mode,
                self.draft_settings.game_window_title,
            ) != (prior_settings.capture_mode, prior_settings.game_window_title):
                self._restore_capture_areas()
            elif had_explicit_window and self.capture_binding() != prior_binding:
                self._restore_capture_areas(use_remembered=False)
            self.test_page.invalidate_result()
        if self.current_page_index < len(self.pages) - 1:
            self.show_page(self.current_page_index + 1)
            if (
                self.reading_setup
                and page is self.configuration_page
                and not self.calibration_page.calibrated
            ):
                self.calibration_page.calibrate()
            if (
                read_line
                and self.reading_setup
                and page is self.calibration_page
                and page.isComplete()
                and not self.test_page.successful
            ):
                self.test_page.run_test()

    def capture_binding(self) -> CaptureBinding:
        settings = self.draft_settings
        if settings.capture_mode == "window" and self.draft_window is not None:
            return "window", self.draft_window.identity
        return settings.capture_mode, settings.game_window_title

    def _restore_capture_areas(self, *, use_remembered: bool = True) -> None:
        page = self.calibration_page
        page.capture_region, page.story_region = (
            self.remembered_capture_areas(
                self.draft_settings.capture_mode,
                self.draft_settings.game_window_title or "",
            )
            if use_remembered and self.remembered_capture_areas
            else (None, None)
        )
        page.calibrated = page.capture_region is not None
        page.story_calibrated = (
            page.capture_region is not None
            and page.story_region is not None
            and page.story_region.contains(page.capture_region)
        )
        page._refresh_areas()
        page.completeChanged.emit()

    def update_navigation(self) -> None:
        final = self.current_page_index == len(self.pages) - 1
        page = self.pages[self.current_page_index]
        complete = getattr(page, "isComplete", lambda: True)()
        if final:
            complete = complete and self.calibration_page.isComplete()
        test_running = self.test_page.running
        speech_ready = True
        if self.test_page.speech_controls is not None:
            controls = self.test_page.speech_controls
            model_ready = self.speech_model_ready()
            speech_ready = model_ready and self.speech_terms_accepted()
            if page is self.configuration_page:
                # Resolve speech configuration before opening the capture overlay.
                complete = complete and model_ready
                if self.configuration_page.speech_slot.indexOf(controls) < 0:
                    self.configuration_page.speech_slot.addWidget(controls)
                controls.setVisible(self.needs_live_speech)
            elif final and self.test_page.speech_slot.indexOf(controls) < 0:
                self.test_page.speech_slot.addWidget(controls)
                controls.setVisible(self.needs_live_speech)
            self.configuration_page.speech_panel.setVisible(
                self.needs_live_speech and page is self.configuration_page
            )
            self.configuration_page.speech_divider.setVisible(self.needs_live_speech)
            reviewing = final and self.test_page.successful and speech_ready
            if final:
                controls.setVisible(self.needs_live_speech and not reviewing)
            controls.setEnabled(not test_running)
            self.test_page.instructions.setVisible(
                speech_ready and not reviewing and not test_running
            )
            if not test_running:
                self.test_page.button.setEnabled(speech_ready)
            if final:
                complete = complete and speech_ready
        self.back_button.setEnabled(self.current_page_index > 0 and not test_running)
        self.back_button.setVisible(self.current_page_index > 0)
        self.cancel_button.setEnabled(not test_running)
        offer_dialogue_only = (
            self.reading_setup
            and page is self.calibration_page
            and self.calibration_page.calibrated
            and not complete
        )
        self.dialogue_only_button.setVisible(offer_dialogue_only)
        self.dialogue_only_button.setText("Read this line" if speech_ready else "Next")
        self.next_button.setVisible(not final and not offer_dialogue_only)
        self.next_button.setText(
            "Read this line"
            if self.reading_setup
            and page is self.calibration_page
            and speech_ready
            and not self.test_page.successful
            else "Next"
        )
        self.next_button.setEnabled(bool(complete))
        self.finish_button.setVisible(final)
        self.finish_button.setEnabled(bool(complete))
        actions = {
            self.configuration_page: self.configuration_page.refresh_button,
            self.calibration_page: (
                self.calibration_page.story_button
                if self.calibration_page.calibrated
                and not self.calibration_page.story_calibrated
                else self.calibration_page.button
            ),
            self.test_page: self.test_page.button,
        }
        if self.diagnostics_page is not None:
            actions[self.diagnostics_page] = self.diagnostics_page.install_moss_button
        primary = (
            (self.finish_button if final else self.next_button)
            if complete
            else actions.get(page)
        )
        if offer_dialogue_only:
            primary = self.dialogue_only_button
        if primary is not None and (not primary.isEnabled() or primary.isHidden()):
            primary = None
        if test_running:
            primary = None
        if page is self.configuration_page and not complete:
            if self.configuration_page.game_window.selected_text().strip():
                primary = None
        config = self.configuration_page
        if (
            self.reading_setup
            and self.needs_live_speech
            and page in (config, self.test_page)
            and not config.speech_backend.count()
            and not test_running
        ):
            panel = config.install_panel
            if panel is not None and not panel.isHidden():
                primary = None if panel.installing else panel.install
            else:
                primary = config.choose_model_button
        for button in (
            config.choose_model_button,
            *(
                (config.install_panel.install,)
                if config.install_panel is not None
                else ()
            ),
            self.next_button,
            self.dialogue_only_button,
            self.finish_button,
            self.calibration_page.button,
            self.calibration_page.story_button,
            *actions.values(),
        ):
            button.setAutoDefault(False)
            button.setDefault(button is primary)
            set_style_flag(button, "mainAction", button is primary)

    def accept(self) -> None:
        if not self.test_page.successful or not self.calibration_page.isComplete():
            return
        self.completed_settings = self.draft_settings.updated(onboarding_completed=True)
        super().accept()

    def reject(self) -> None:
        if self.test_page.running:
            self.test_page.request_cancel()
            return
        if self.diagnostics_page is not None:
            self.diagnostics_page.cancel_checks()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        self.calibration_page.cancel_calibration()
        super().closeEvent(event)

    def settings(self) -> AppSettings:
        return self.completed_settings or self.draft_settings

    def capture_regions(self) -> tuple[DialogRegion | None, DialogRegion | None]:
        page = self.calibration_page
        return (
            page.capture_region if page.calibrated else None,
            page.story_region if page.story_calibrated else None,
        )

    def resume_after_editor(self, settings: AppSettings) -> None:
        page = self.configuration_page
        before = page.original_settings
        draft_before = page.settings()
        if settings.discover_text_layouts != before.discover_text_layouts:
            self.calibration_page.discover_text_layouts.setChecked(
                settings.discover_text_layouts
            )
        if settings.live_model_choice != before.live_model_choice:
            page.live_model_choice = None
        target = capture_target_identity(
            settings.capture_mode, settings.game_window_title
        )
        content = settings.game_content()
        previous_content = before.game_content()
        if (
            target
            != capture_target_identity(before.capture_mode, before.game_window_title)
            or settings.active_profile_id != before.active_profile_id
        ):
            page._game_content_drafts[target] = content
            if target == page._game_content_target:
                page._set_game_content(content)
        elif content != previous_content:
            draft = (
                page._draft_game_content()
                if target == page._game_content_target
                else page._game_content_drafts.get(target, previous_content)
            )
            content = {
                **draft,
                **{
                    name: value
                    for name, value in content.items()
                    if value != previous_content[name]
                },
            }
            page._game_content_drafts[target] = content
            if target == page._game_content_target:
                page._set_game_content(content)
        if settings.capture_mode != before.capture_mode:
            page.capture_mode.setCurrentIndex(
                page.capture_mode.findData(settings.capture_mode)
            )
        if settings.game_window_title != before.game_window_title:
            page.game_window.setCurrentText(settings.game_window_title or "")
        if settings.auto_advance_enabled != before.auto_advance_enabled:
            page.auto_advance.setChecked(settings.auto_advance_enabled)
        if settings.ocr_language != before.ocr_language:
            page.ocr_language.set_code(settings.ocr_language)
        if settings.xtts_terms_accepted != before.xtts_terms_accepted:
            page.terms.setChecked(settings.xtts_terms_accepted)
        page.original_settings = settings
        page._speech_backend_value = settings.live_model_choice
        page._refresh_speech_models()
        self.draft_settings = page.settings()
        if self.diagnostics_page is not None:
            self.diagnostics_page.complete = False
        capture_changed = (
            self.draft_settings.capture_mode != draft_before.capture_mode
            or self.draft_settings.game_window_title != draft_before.game_window_title
        )
        if capture_changed:
            self.draft_window = (
                page.game_window.selected_window()
                if self.draft_settings.capture_mode == "window"
                else None
            )
            self._restore_capture_areas()
        self.test_page.invalidate_result()
        self.show_page(
            self.pages.index(page) if capture_changed else self.current_page_index
        )
        page.update_validation_summary()
        self.show()
        self.raise_()
        self.activateWindow()

    def choose_live_model(self) -> None:
        self.configuration_page.manage_assets()

    def select_live_model(self, backend: str) -> None:
        page = self.configuration_page
        if backend not in page.ready_speech_models(page.reading_speech_settings()):
            page.manage_assets()
            return
        previous = page.reading_speech_settings()
        page.live_model_choice = backend
        if self.reading_setup:
            page._refresh_speech_models()
            self.draft_settings = self.draft_settings.with_live_model(backend)
        else:
            page.speech_backend.setCurrentIndex(page.speech_backend.findData(backend))
            self.draft_settings = page.settings()
        if previous.live_model_choice != backend:
            if self.diagnostics_page is not None:
                self.diagnostics_page.complete = False
            self.test_page.invalidate_result()
        page.update_validation_summary()

    def speech_terms_accepted(self) -> bool:
        config = self.configuration_page
        return (
            not self.needs_live_speech
            or config.reading_speech_settings().speech_backend != "coqui-xtts"
            or config.terms.isChecked()
        )

    def speech_model_ready(self) -> bool:
        settings = self.configuration_page.reading_speech_settings()
        return not self.needs_live_speech or (
            self.configuration_page.speech_backend.currentData()
            == settings.live_model_choice
            and settings.live_model_choice
            in self.configuration_page.ready_speech_models(settings)
        )

    def request_voices(self) -> None:
        self.hide()
        self.voices_requested.emit()
