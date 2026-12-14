import argparse
import logging
import sys
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from dataclasses import field as dataclass_field
from enum import Enum, auto
from functools import partial
from json import JSONDecodeError
from multiprocessing import freeze_support
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, perf_counter

# Frozen multiprocessing children must dispatch before importing the desktop UI.
if getattr(sys, "frozen", False):
    freeze_support()

if __name__ == "__main__" and sys.argv[1:] == ["--huggingface-sign-in"]:
    from vntts.worker_stdio import restore_worker_stdio

    restore_worker_stdio(include_stdin=True)
    from vntts.pocket_model_worker import main as hub_setup_main

    hub_setup_main()
    raise SystemExit(0)

if __name__ == "__main__" and sys.argv[1:] == ["--x11-capture-worker"]:
    from vntts.x11_capture_worker import main as x11_capture_worker_main

    raise SystemExit(x11_capture_worker_main())

from PIL import Image
from pynput import keyboard
from PySide6.QtCore import (
    QEvent,
    QEventLoop,
    QObject,
    QPointF,
    QRectF,
    QSignalBlocker,
    Qt,
    QThread,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.asset_ui import AssetManagerDialog
from vntts.async_ui import LatestTaskRunner
from vntts.audio_output import PcmAdmission, pcm_admission_context
from vntts.authoring.advisory_lock import AdvisoryLockBusyError
from vntts.auto_advance_policy import (
    auto_advance_control_state,
    auto_advance_key_labels,
    auto_advance_label,
    auto_advance_next_step,
)
from vntts.calibration import (
    CaptureWindowVisibility,
    DialogRegionOverlay,
    capture_calibration_preview,
    show_calibration_overlay,
)
from vntts.calibration_help import STORY_READING_HINT, STORY_READING_LABEL
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.configuration_apply import AreaSelection, ConfigurationApplyMixin
from vntts.controller import (
    AUTO_ADVANCE_CONFIRMED_STATUS,
    AUTO_ADVANCE_DISPATCHED_STATUS,
    AUTO_ADVANCE_HIDDEN_STATUS,
    AppController,
    LiveSequenceStatus,
)
from vntts.controller_components import READING_STOPPED_STATUS
from vntts.dashboard_ui import (
    CompactController,
    ControlDashboard,
    RuntimeControlState,
    configure_floating_window,
)
from vntts.data_folder import (
    apply_pending_data_folder_move,
    cancel_data_folder_move,
    data_folder_available,
    data_folder_move_needed,
    desktop_storage_lock,
    relocation_crash_log,
)
from vntts.data_folder_ui import DataFolderPanel
from vntts.diagnostics import (
    DiagnosticSnapshot,
    diagnostic_error_guidance,
    diagnostic_remediation,
    macos_permission_warnings,
)
from vntts.diagnostics_ui import DiagnosticsDialog
from vntts.dialog_capture import ScreenCaptureError, format_runtime_error
from vntts.durable_settings import (
    CaptureAreaEdits,
    DurableSettingsMixin,
    remembered_capture_areas,
    remembered_game_content,
)
from vntts.fatal_crashes import configure_fatal_crash_log
from vntts.game_content_importer import Reverse1999GameImporter
from vntts.game_narrator_ui import GameNarratorDialog
from vntts.game_pack import apply_game_pack, game_pack_component_paths
from vntts.game_window_picker import GameWindowPicker
from vntts.generated_audio import AudioRouteTrace
from vntts.history import DialogueHistory
from vntts.history_ui import DialogueHistoryDialog
from vntts.hotkey_ui import HotkeyRecorder, hotkey_display_text, hotkey_recording_errors
from vntts.hotkeys import validate_hotkey_assignments
from vntts.inline_notice import NoticeFrame
from vntts.live import LiveDialogReader, ScreenObservation
from vntts.macos import (
    configure_macos_launch_at_login,
    get_macos_permission_status,
)
from vntts.macos_hotkeys import MacOSHotkeys
from vntts.macos_ui import MacOSPermissionsDialog
from vntts.model_download_ui import (
    POCKET_BACKEND,
    ModelCatalogPanel,
    ModelSetup,
)
from vntts.model_picker_ui import InstalledModelPicker
from vntts.moss_cpp_installation import MossCppInstallRequired
from vntts.moss_runtime import RetainedMossRuntime
from vntts.ocr import (
    CaptureRegionNeedsCalibration,
    DialogRegion,
    default_dialog_region,
    get_dialog_region_file,
    load_dialog_region,
    save_dialog_region,
    save_story_region,
)
from vntts.ocr_assets import RecognitionFilesUnavailable
from vntts.ocr_corrections import OCRCorrectionStore
from vntts.ocr_corrections_ui import OCRCorrectionsDialog
from vntts.ocr_language_ui import OcrLanguagePicker
from vntts.ocr_review_ui import OCRReviewDialog
from vntts.onboarding import OnboardingDiagnostics, capture_timed_out
from vntts.onboarding_ui import OnboardingWizard, ReadingTestPhase
from vntts.package_self_test import run_package_ocr_self_test, run_package_self_test
from vntts.playback_observer import observe_playback_start
from vntts.player_session import PlayerSessionOwner
from vntts.pregeneration_audition import VoiceAuditionPreviewService
from vntts.pregeneration_audition_queue import (
    VoiceAuditionCoordinator,
    VoiceAuditionSession,
)
from vntts.pregeneration_generation import OfflineGenerationWorker
from vntts.pregeneration_setup import GameContent
from vntts.pregeneration_ui import OfflineAudioPreparationDialog
from vntts.pregeneration_voices import VoicePlan, resolve_pregeneration_settings
from vntts.prepared_sequence_status import SequenceUnavailableReason
from vntts.profiles import GameProfileStore
from vntts.profiles_ui import GameProfilesDialog
from vntts.qt_dialogs import confirm_export_destination
from vntts.readiness_ui import ReadinessDialog
from vntts.reading_diagnostics import (
    DiagnosticSessionEntry,
    ReadingDiagnosticSession,
    SavedDiagnosticSession,
    delete_saved_diagnostic_session,
    latest_finished_diagnostic_session,
    list_diagnostic_sessions,
    load_saved_diagnostic_session,
    record_diagnostic_event,
    selected_recording_target,
)
from vntts.reading_status import FINDING_CHAPTER, WAITING_FOR_WINDOW
from vntts.release_backends import speech_model_profile, speech_model_selection
from vntts.release_smoke_test import (
    configure_release_smoke_arguments,
    default_smoke_test_model,
    run_release_smoke_test,
)
from vntts.runtime_config import get_hotkey, get_live_hotkey
from vntts.runtime_paths import configure_bundled_dependencies
from vntts.rust_audio import AudioRuntimeUnavailable, check_audio_runtime
from vntts.section_button import SectionButton
from vntts.services.tts_engine import SpeechRuntimeError
from vntts.settings import (
    AppSettings,
    audio_source_policy_labels,
    capture_target_identity,
    content_path_import_errors,
    content_path_setting_names,
    get_local_data_directory,
    get_settings_path,
    is_live_sequence_audio_mode,
    load_app_settings,
    restart_required_setting_changes,
    theme_modes,
    user_preferences,
)
from vntts.settings_navigation import SettingsNavigation
from vntts.speech_backend import default_moss_tts_model
from vntts.speech_presentation import (
    playback_labels,
    playback_status_label,
    reading_policy_label,
    speech_runtime_label,
)
from vntts.speech_worker import RetainedWorkerRuntime, create_pocket_worker_backend
from vntts.support import (
    DesktopSessionTimingLog,
    GenerationTimelineLog,
    RuntimeSupportLog,
    SupportBundleBuilder,
    SupportDocument,
    capture_unhandled_errors,
    collect_active_content_identity,
    configure_application_error_log,
    configure_audio_lifecycle_log,
    configure_game_import_log,
    configure_generation_stall_log,
    configure_native_speech_log,
    configure_performance_log,
    configure_pregeneration_support,
    preserve_previous_session,
    record_background_operation,
    support_bundle_path,
)
from vntts.support_ui import SupportCenterDialog
from vntts.system_audio import system_output_available
from vntts.theme import (
    add_section_heading,
    heading_label,
    install_north_theme,
    set_north_theme_mode,
)
from vntts.ui_text import add_composite_form_row as _add_composite_form_row
from vntts.ui_text import make_text_copyable
from vntts.versioned_json import file_revision
from vntts.voice_library import (
    VoiceLibrary,
)
from vntts.voices import (
    find_default_voice_manifest,
    normalize_character_name,
)
from vntts.window_capture import (
    WindowAmbiguousError,
    WindowCaptureError,
    WindowCaptureTarget,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
    enable_windows_dpi_awareness,
    list_windows,
)

application_name = "Visual Novel Text to Speech"
default_xtts_model = "tts_models/multilingual/multi-dataset/xtts_v2"
ValidationError = tuple[QWidget, str]


@dataclass
class _OnboardingCaptureRequest:
    generation: int
    cancelled: Event
    ready: Event = dataclass_field(default_factory=Event)
    finished: Event = dataclass_field(default_factory=Event)
    restored: Event = dataclass_field(default_factory=Event)
    visibility: CaptureWindowVisibility | None = None
    wizard: QWidget | None = None


def create_application_icon(style: QStyle, *, platform: str | None = None) -> QIcon:
    platform = sys.platform if platform is None else platform
    if platform != "darwin":
        return style.standardIcon(QStyle.StandardPixmap.SP_MediaVolume)

    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(Qt.GlobalColor.black)
    painter.drawRoundedRect(QRectF(4, 5, 56, 45), 12, 12)
    tail = QPainterPath()
    tail.moveTo(QPointF(17, 46))
    tail.lineTo(QPointF(11, 60))
    tail.lineTo(QPointF(31, 48))
    tail.closeSubpath()
    painter.drawPath(tail)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    font = painter.font()
    font.setBold(True)
    font.setPixelSize(29)
    painter.setFont(font)
    painter.drawText(
        QRectF(4, 5, 56, 45),
        Qt.AlignmentFlag.AlignCenter,
        "V",
    )
    painter.end()
    icon = QIcon(pixmap)
    icon.setIsMask(True)
    return icon


def _window_recovery_hint(error: BaseException) -> str | None:
    for cause in (error, error.__cause__):
        if isinstance(cause, WindowMinimizedError):
            return "Restore the game window or choose another window."
        if isinstance(cause, WindowAmbiguousError):
            return "Close duplicate game windows or choose another window."
        if isinstance(cause, WindowNotFoundError):
            return "Open the game or choose another window."
    return None


class AppSignals(QObject):
    status_changed = Signal(str)
    playback_state_changed = Signal()
    dialog_changed = Signal(str, str)
    history_changed = Signal()
    screen_observation_changed = Signal(object)
    ready_changed = Signal(bool)
    live_changed = Signal(bool)
    speech_paused_changed = Signal(bool)
    error_reported = Signal(object)
    onboarding_test_finished = Signal(bool, str)
    support_export_progress = Signal(str)
    onboarding_test_progress = Signal(int, object)
    onboarding_capture_requested = Signal(object)
    onboarding_capture_released = Signal(object)
    diagnostics_changed = Signal(object)
    sequence_status_changed = Signal(object)
    diagnostics_failed = Signal(str)
    hotkeys_requested = Signal()
    read_requested = Signal()
    live_requested = Signal()
    unknown_speaker = Signal(str)
    preparation_line = Signal(object, object, bool, str, str)


def build_unknown_speaker_prompt(
    speaker: str,
) -> tuple[QMessageBox, QPushButton, QPushButton, QPushButton]:
    """Build the shared unknown-speaker recovery prompt."""
    prompt = QMessageBox()
    prompt.setWindowModality(Qt.WindowModality.NonModal)
    prompt.setWindowFlag(Qt.WindowType.Tool, True)
    prompt.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    if sys.platform == "darwin":
        prompt.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
    prompt.setIcon(QMessageBox.Icon.Warning)
    prompt.setWindowTitle("Voice needed")
    prompt.setText(f"{speaker} has no assigned voice.")
    prompt.setInformativeText(
        "Live reading is paused for voice editing. Choose and save a voice, "
        f"or resume reading with the narrator for {speaker} this session."
    )
    choose = prompt.addButton(
        "Choose and save voice...", QMessageBox.ButtonRole.AcceptRole
    )
    continue_button = prompt.addButton(
        "Resume with narrator",
        QMessageBox.ButtonRole.ActionRole,
    )
    cancel_button = prompt.addButton(
        "Keep reading paused",
        QMessageBox.ButtonRole.RejectRole,
    )
    assert choose is not None
    assert continue_button is not None
    assert cancel_button is not None
    set_action_icon(choose, "settings")
    set_action_icon(continue_button, "play")
    set_action_icon(cancel_button, "pause")
    prompt.setDefaultButton(choose)
    prompt.setEscapeButton(cancel_button)
    prompt.setProperty("vntts_unknown_speaker", speaker)
    return prompt, choose, continue_button, cancel_button


def build_story_match_recovery_prompt(
    message: str,
    parent: QWidget | None = None,
    *,
    can_read_visible_dialogue: bool = True,
) -> tuple[QMessageBox, QPushButton, QPushButton, QPushButton]:
    """Offer the existing recovery routes when a live story line cannot match."""
    prompt = QMessageBox(parent)
    prompt.setIcon(QMessageBox.Icon.Warning)
    prompt.setWindowTitle("Story line not matched")
    prompt.setText(message)
    prompt.setInformativeText(
        "You can start reading the dialogue visible on screen now. Prepared "
        "recordings remain available if a later line matches."
        if can_read_visible_dialogue
        else "This reading mode needs a matching story line. Keep a complete "
        "dialogue line visible and try again, or open Stories to check the selected story."
    )
    continue_button = prompt.addButton(
        "Start live reading" if can_read_visible_dialogue else "Try matching again",
        QMessageBox.ButtonRole.AcceptRole,
    )
    stories_button = prompt.addButton(
        "Open Stories...", QMessageBox.ButtonRole.ActionRole
    )
    cancel_button = prompt.addButton("Stay stopped", QMessageBox.ButtonRole.RejectRole)
    assert continue_button is not None
    assert stories_button is not None
    assert cancel_button is not None
    set_action_icon(
        continue_button, "play" if can_read_visible_dialogue else "refresh-cw"
    )
    set_action_icon(stories_button, "list")
    set_action_icon(cancel_button, "square")
    prompt.setDefaultButton(continue_button)
    prompt.setEscapeButton(cancel_button)
    return prompt, continue_button, stories_button, cancel_button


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
        self.remembered_game_content = remembered_game_content
        self.moss_runtime_action = moss_runtime_action
        self.model_setup = model_setup or ModelSetup.for_standalone_editor()
        self.dialogue_region = dialogue_region
        self.story_region = story_region
        self.area_edits: CaptureAreaEdits = {}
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
        self._connect_controls()

    def _initialize_settings(self, settings: AppSettings) -> None:
        self.original_settings = settings
        self._live_model_selected = settings.live_model_selected
        self._game_pack_validation: (
            tuple[tuple[str | None, bool, str | None, str, str | None], AppSettings]
            | None
        ) = None
        self._game_pack_error: str | None = None
        self._pending_pack_settings: AppSettings | None = None
        self.game_pack_runner = LatestTaskRunner(self)
        self.game_pack_runner.finished.connect(self._game_pack_checked)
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
        self.discover_text_layouts = QCheckBox(STORY_READING_LABEL)
        self.discover_text_layouts.setChecked(settings.discover_text_layouts)
        self.discover_text_layouts.setToolTip(STORY_READING_HINT)
        self.story_area_button = QPushButton()
        self.story_area_button.clicked.connect(
            lambda: self._request_area(AreaSelection.STORY)
        )
        self.dialogue_area_button = QPushButton()
        self.dialogue_area_button.clicked.connect(
            lambda: self._request_area(AreaSelection.DIALOGUE)
        )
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
        self.auto_advance = QCheckBox(auto_advance_label(settings.auto_advance_key))
        self.auto_advance.setChecked(settings.auto_advance_enabled)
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

    def _request_area(self, selection: AreaSelection) -> None:
        if (
            selection == AreaSelection.STORY
            and not self.discover_text_layouts.isChecked()
        ):
            return
        if (
            self.capture_mode.currentData() == "window"
            and not self.game_window.selected_text().strip()
        ):
            self._show_validation_message(
                "Choose a game window before selecting an area."
            )
            self.game_window.setFocus()
            return
        if selection == AreaSelection.STORY and self.capture_areas()[0] is None:
            self._show_validation_message(
                "Set the dialogue area first so the Story area can include it."
            )
            self.dialogue_area_button.setFocus()
            return
        button = (
            self.story_area_button
            if selection == AreaSelection.STORY
            else self.dialogue_area_button
        )
        button.setFocus(Qt.FocusReason.OtherFocusReason)
        self.done(selection)

    def edited_capture_areas(self) -> tuple[DialogRegion, DialogRegion | None] | None:
        return self.area_edits.get(
            capture_target_identity(
                self.capture_mode.currentData(), self.game_window.selected_text()
            )
        )

    def capture_areas(self) -> tuple[DialogRegion | None, DialogRegion | None]:
        if edited := self.edited_capture_areas():
            return edited
        mode, title = self.capture_mode.currentData(), self.game_window.selected_text()
        if capture_target_identity(mode, title) == capture_target_identity(
            self.original_settings.capture_mode,
            self.original_settings.game_window_title,
        ):
            return self.dialogue_region, self.story_region
        return (
            self.remembered_capture_areas(mode, title)
            if self.remembered_capture_areas
            else (None, None)
        )

    def select_draft_region(
        self, selection: AreaSelection, region: DialogRegion
    ) -> None:
        dialogue, story = self.capture_areas()
        if selection == AreaSelection.STORY:
            if dialogue is None or not region.contains(dialogue):
                raise ValueError(
                    "The story area must include the entire dialogue area."
                )
            story = region
        else:
            dialogue = region
            if story is not None and not story.contains(dialogue):
                story = None
        self.area_edits[
            capture_target_identity(
                self.capture_mode.currentData(), self.game_window.selected_text()
            )
        ] = dialogue, story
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
        add_section_heading(capture_form, "Text areas", divider=True)
        for button in (self.dialogue_area_button, self.story_area_button):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            set_action_icon(button, "scan")
        capture_form.addRow(self.dialogue_area_button)
        capture_form.addRow(self.discover_text_layouts)
        capture_form.addRow(self.story_area_button)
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
        self.model_catalog = ModelCatalogPanel(
            self.model_setup, self, settings=self.original_settings
        )
        self.model_catalog.model_selected.connect(self._select_catalog_model)
        self.model_catalog.model_installed.connect(self._reveal_setting)
        models_form = QFormLayout()
        models_form.addRow(self.model_catalog)
        pages = (
            ("Capture and OCR", "Capture", "scan", capture_form),
            ("Speech", "Speech", "audio-lines", speech_form),
            ("Playback and automation", "Playback", "volume-2", playback_form),
            ("Models", "Models", "download", models_form),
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
        self._content_target = capture_target_identity(
            self.original_settings.capture_mode,
            self.original_settings.game_window_title,
        )
        self._content_drafts = {self._content_target: self._content_values()}
        self._content_baselines = {self._content_target: self._content_values()}
        self._content_pack = self.game_pack.text().strip()
        self.capture_mode.currentIndexChanged.connect(self._switch_game_content)
        self.game_window.selection_changed.connect(self._switch_game_content)
        self.game_pack.textChanged.connect(self._game_pack_path_changed)
        self.capture_mode.currentIndexChanged.connect(self.update_capture_controls)
        self.game_window.selection_changed.connect(self.update_capture_controls)
        self.speech_backend.opening.connect(self._refresh_ready_models)
        self.offline_speech_backend.opening.connect(self._refresh_ready_models)
        self.model_setup.models_changed.connect(self._refresh_ready_models)
        self.speech_backend.currentIndexChanged.connect(self._live_choice_changed)
        self.speech_backend.activated.connect(self._live_choice_changed)
        self.offline_speech_backend.currentIndexChanged.connect(
            self._offline_backend_changed
        )
        self.discover_text_layouts.toggled.connect(self._update_area_availability)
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
        self.update_auto_advance_controls()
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
        target = capture_target_identity(mode, title)
        if target == self._content_target:
            return
        self._content_drafts[self._content_target] = self._content_values()
        if target not in self._content_drafts:
            values = (
                self.remembered_game_content(mode, title)
                if self.remembered_game_content
                else AppSettings().game_content()
            )
            self._content_drafts[target] = values
            self._content_baselines[target] = dict(values)
        self._content_target = target
        values = self._content_drafts[target]
        self._cancel_pack_check()
        self._game_pack_validation = None
        self._game_pack_error = None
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
            baseline = self._content_baselines[self._content_target]
            owned = game_pack_component_paths(baseline.get("game_pack"))
            for name, component in owned.items():
                field = getattr(self, name)
                current = field.text().strip()
                if (
                    current
                    and current == baseline.get(name)
                    and Path(current).expanduser().resolve() == component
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
        for choice in region.findChildren(QComboBox):
            if isinstance(choice, InstalledModelPicker):
                # Its size hint already fits the longest installed model name.
                choice.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            else:
                choice.setSizeAdjustPolicy(
                    QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
                )
                # The speech rows must fit the viewport even with large fonts.
                if choice not in (self.audio_source_policy, self.tts_profile):
                    choice.setMinimumContentsLength(16)
            choice.setToolTip(choice.currentText())
            choice.currentTextChanged.connect(choice.setToolTip)
        return region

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
        for name, region in self.settings_regions.items():
            region.setVisible(name == title)
        note = ""
        if title == "Models":
            self._sync_catalog_selection()
            note = "Save to apply your choices. Downloads and removals take effect immediately."
        elif title == "Keyboard shortcuts" and sys.platform != "darwin":
            note = "Hotkey changes take effect when saved."
        self.section_note.setText(note)
        self.section_note.setVisible(bool(note))
        self.settings_scroll.verticalScrollBar().setValue(0)

    def _connect_validation_updates(self) -> None:
        self.model_setup.pocket_cloning_installed.connect(
            self.update_validation_summary
        )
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
        self.model_catalog.xtts_terms.toggled.connect(self.update_validation_summary)

    @staticmethod
    def _file_validation_error(label: str, value: str) -> str | None:
        text = value.strip()
        if not text:
            return None
        if not Path(text).expanduser().is_file():
            return f"{label}: the selected file does not exist."
        return None

    def _validate_game_pack(self) -> tuple[AppSettings | None, str | None]:
        path_error = self._file_validation_error("Game pack", self.game_pack.text())
        if path_error:
            return None, path_error
        if self._game_pack_error is not None:
            return None, self._game_pack_error
        settings = self._raw_settings()
        if self._game_pack_validation is not None and self._game_pack_validation[
            0
        ] == self._game_pack_key(settings):
            return self._settings_with_game_pack(settings), None
        return None, None

    def _game_pack_checked(
        self, settings: AppSettings | None, error: Exception | None
    ) -> None:
        pending = self._pending_pack_settings
        self._pending_pack_settings = None
        self.save_button.setEnabled(True)
        self._update_area_availability()
        if pending is None:
            return
        if error is not None:
            cause = error.__cause__
            self._game_pack_error = (
                f"Game pack: invalid JSON at line {cause.lineno}, "
                f"column {cause.colno}. Choose a valid game pack."
                if isinstance(cause, JSONDecodeError)
                else f"Game pack: {error}."
            )
            self._focus_validation_errors(self.update_validation_summary())
            return
        assert settings is not None
        self._game_pack_validation = self._game_pack_key(pending), settings
        self.validate_and_accept()

    def _cancel_pack_check(self) -> None:
        self.game_pack_runner.cancel()
        self._pending_pack_settings = None
        self.save_button.setEnabled(True)
        self._update_area_availability()

    def validation_errors(self) -> tuple[ValidationError, ...]:
        errors: list[ValidationError] = []

        def add(widget: QWidget, message: str | None) -> None:
            if message:
                errors.append((widget, message))

        for recorder, message in hotkey_recording_errors(
            {"Read once": self.read_hotkey, "Live reading": self.live_hotkey}
        ):
            add(recorder, message)
        if (
            self.capture_mode.currentData() == "window"
            and not self.game_window.selected_text().strip()
        ):
            add(self.game_window, "Capture source: select the game window.")
        if not self.ocr_language.code():
            add(self.ocr_language, "Choose the OCR language shown in the game.")
        if (
            self.speech_backend.currentData() == "coqui-xtts"
            or self.offline_speech_backend.currentData() == "coqui-xtts"
        ) and not self.model_catalog.xtts_terms.isChecked():
            add(self.model_catalog.xtts_terms, "XTTS license: accept the CPML terms.")
        errors.extend(
            (getattr(self, name), message)
            for name, message in content_path_import_errors(
                {
                    name: getattr(self, name).text()
                    for name in content_path_setting_names
                },
                self.original_settings,
            )
        )
        game_pack = self.game_pack.text().strip()
        effective_settings: AppSettings | None = None
        if game_pack:
            effective_settings, pack_error = self._validate_game_pack()
            add(self.game_pack, pack_error)

        add(
            self.live_speaker_corpus,
            self._file_validation_error(
                "Live speaker corpus", self.live_speaker_corpus.text()
            ),
        )
        if game_pack and effective_settings is None:
            return tuple(errors)
        derived_paths = (
            (
                "Voice manifest",
                self.voice_manifest,
                effective_settings.voice_manifest
                if effective_settings is not None
                else self.voice_manifest.text(),
            ),
            (
                "Story index",
                self.story_index,
                effective_settings.story_index
                if effective_settings is not None
                else self.story_index.text(),
            ),
            (
                "Live sequence plan",
                self.live_sequence_plan,
                effective_settings.live_sequence_plan
                if effective_settings is not None
                else self.live_sequence_plan.text(),
            ),
            (
                "Generated audio manifest",
                self.generated_audio_manifest,
                effective_settings.generated_audio_manifest
                if effective_settings is not None
                else self.generated_audio_manifest.text(),
            ),
        )
        for label, field, value in derived_paths:
            add(field, self._file_validation_error(label, value or ""))
        sequence_mode = (
            effective_settings.live_sequence_mode
            if effective_settings is not None
            else self.live_sequence_mode.currentData()
        )
        sequence_plan = (
            effective_settings.live_sequence_plan
            if effective_settings is not None
            else self.live_sequence_plan.text().strip()
        )
        story_index = (
            effective_settings.story_index
            if effective_settings is not None
            else self.story_index.text().strip()
        )
        sequence_configured = bool(sequence_plan or story_index)
        if sequence_mode != "off" and (
            sequence_mode != "audio-auto" or sequence_configured
        ):
            if not sequence_plan:
                add(
                    self.live_sequence_plan,
                    "Sequence-first rollout: choose a live sequence plan for "
                    "the selected mode.",
                )
            if not story_index:
                add(
                    self.story_index,
                    "Story index: choose the exact index bound by the live "
                    "sequence plan.",
                )
        return tuple(errors)

    def update_validation_summary(self, *_args: object) -> tuple[ValidationError, ...]:
        if _args:
            self._cancel_pack_check()
            self._game_pack_error = None
        errors = self.validation_errors()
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
        )
        self.auto_advance.setText(
            auto_advance_label(self.auto_advance_key.currentData())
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

    def _update_area_availability(self) -> None:
        can_select = self._pending_pack_settings is None
        story_enabled = self.discover_text_layouts.isChecked()
        self.discover_text_layouts.setEnabled(can_select)
        self.dialogue_area_button.setEnabled(can_select)
        self.story_area_button.setEnabled(can_select and story_enabled)
        self.story_area_button.setVisible(story_enabled)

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
        self._update_area_availability()
        dialogue_region, story_region = self.capture_areas()
        for button, region, name in (
            (self.dialogue_area_button, dialogue_region, "dialogue"),
            (self.story_area_button, story_region, "story"),
        ):
            button.setText(
                f"{'Adjust' if region is not None else 'Set'} {name} area..."
            )
            summary = (
                f"Selection: left {region.left:.0%}, top {region.top:.0%}, "
                f"width {region.width:.0%}, height {region.height:.0%}."
                if region is not None
                else "Not set for this capture source."
            )
            guidance = (
                "Select where story text may appear. Keep game controls and menus "
                "outside the area."
                if button is self.story_area_button
                else "Select the dialogue text area."
            )
            description = f"{summary}\n{guidance} Save Settings to keep the selection."
            button.setToolTip(description)
            button.setAccessibleDescription(description)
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
            default_xtts_model,
        }:
            self.tts_model.setText(default_moss_tts_model)
        elif uses_xtts and self.tts_model.text().strip() in {
            "",
            default_moss_tts_model,
        }:
            self.tts_model.setText(default_xtts_model)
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

    def reject(self) -> None:
        self._cancel_pack_check()
        super().reject()

    def validate_and_accept(self) -> None:
        if self.game_pack_runner.active:
            return
        self._game_pack_error = None
        errors = self.update_validation_summary()
        if errors:
            self._focus_validation_errors(errors)
            return
        settings = self._raw_settings()
        if settings.game_pack and (
            self._game_pack_validation is None
            or self._game_pack_validation[0] != self._game_pack_key(settings)
        ):
            self._pending_pack_settings = settings
            self.save_button.setEnabled(False)
            self._update_area_availability()
            self._show_validation_message(
                "Checking game pack before saving...", busy=True
            )
            self.game_pack_runner.start(
                self._apply_game_pack,
                settings,
                self._game_pack_key(settings)[1],
            )
            return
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

    def _raw_settings(self) -> AppSettings:
        """Project draft controls; recorded shortcuts are applied on save."""

        def optional_text(widget: QLineEdit) -> str | None:
            return widget.text().strip() or None

        live, model = speech_model_selection(
            self._live_choice, optional_text(self.tts_model)
        )
        offline, offline_model = speech_model_selection(
            self._offline_choice, optional_text(self.offline_tts_model)
        )
        return AppSettings.from_mapping(
            {
                **asdict(self.original_settings),
                "retain_uncertain_frames": self.retain_uncertain_frames.isChecked(),
                "capture_mode": self.capture_mode.currentData(),
                "game_window_title": self.game_window.selected_text().strip() or None,
                "ocr_minimum_confidence": self.ocr_minimum_confidence.value(),
                "ocr_language": self.ocr_language.code(),
                "discover_text_layouts": self.discover_text_layouts.isChecked(),
                "speech_backend": live,
                "live_model_selected": self._live_model_selected,
                "offline_speech_backend": offline,
                "audio_source_policy": self.audio_source_policy.currentData(),
                "tts_model": model,
                "offline_tts_model": offline_model,
                "offline_tts_profile": speech_model_profile(
                    offline,
                    self.original_settings.offline_tts_profile
                    if self._offline_choice
                    == self.original_settings.offline_speech_backend
                    else "stable",
                ),
                "tts_language": optional_text(self.tts_language),
                "game_pack": optional_text(self.game_pack),
                "voice_manifest": optional_text(self.voice_manifest),
                "story_index": optional_text(self.story_index),
                "live_sequence_plan": optional_text(self.live_sequence_plan),
                "live_sequence_mode": self.live_sequence_mode.currentData(),
                "live_speaker_corpus": optional_text(self.live_speaker_corpus),
                "generated_audio_manifest": optional_text(
                    self.generated_audio_manifest
                ),
                "tts_profile": speech_model_profile(
                    live, self.tts_profile.currentText()
                ),
                "output_volume_percent": self.output_volume.value(),
                "speech_rate_percent": self.speech_rate.value(),
                "auto_advance_enabled": self.auto_advance.isChecked(),
                "speaker_announcement_mode": self.speaker_announcement_mode.currentData(),
                "announce_speaker_changes": (
                    self.speaker_announcement_mode.currentData() == "all-speakers"
                ),
                "auto_advance_key": self.auto_advance_key.currentData(),
                "auto_advance_delay_ms": self.auto_advance_delay.value(),
                "theme_mode": self.theme_mode.currentData(),
                "warm_up_voices": self.warm_up_voices.isChecked(),
                "launch_at_login": self.launch_at_login.isChecked(),
                "keep_running_on_close": self.keep_running_on_close.isChecked(),
                "xtts_terms_accepted": self.model_catalog.xtts_terms.isChecked(),
            }
        )

    def _game_pack_key(
        self, settings: AppSettings
    ) -> tuple[str | None, bool, str | None, str, str | None]:
        return (
            settings.game_pack,
            settings.game_pack
            != self._content_baselines[self._content_target].get("game_pack"),
            settings.live_sequence_plan,
            settings.live_sequence_mode,
            settings.voice_manifest,
        )

    @staticmethod
    def _apply_game_pack(settings: AppSettings, selected_new_pack: bool) -> AppSettings:
        started = perf_counter()
        try:
            validated = apply_game_pack(
                settings, settings.game_pack if selected_new_pack else None
            )
        except Exception:
            record_background_operation(
                "settings-game-pack-validation",
                (perf_counter() - started) * 1000,
                "failed",
            )
            raise
        record_background_operation(
            "settings-game-pack-validation",
            (perf_counter() - started) * 1000,
            "complete",
        )
        return validated

    def _settings_with_game_pack(self, settings: AppSettings) -> AppSettings:
        if not settings.game_pack:
            return settings
        key = self._game_pack_key(settings)
        if self._game_pack_validation is None or self._game_pack_validation[0] != key:
            self._game_pack_validation = key, self._apply_game_pack(settings, key[1])
        validated = self._game_pack_validation[1]
        return settings.updated(
            game_pack=validated.game_pack,
            story_index=validated.story_index,
            voice_manifest=validated.voice_manifest,
            generated_audio_manifest=validated.generated_audio_manifest,
            live_sequence_plan=validated.live_sequence_plan,
            live_sequence_mode=validated.live_sequence_mode,
        )

    def settings(self) -> AppSettings:
        hotkeys = self.hotkey_assignments()
        settings = self._raw_settings().updated(
            read_hotkey=hotkeys["Read once"], live_hotkey=hotkeys["Live reading"]
        )
        return self._settings_with_game_pack(settings)

    def hotkey_assignments(self) -> dict[str, str]:
        return {
            "Read once": self.read_hotkey.hotkey(),
            "Live reading": self.live_hotkey.hotkey(),
        }


@dataclass(frozen=True)
class _OnboardingPreview:
    line: tuple[str, str]
    message: str


class _OnboardingModelSetupRequired(RuntimeError):
    def __init__(
        self,
        settings: AppSettings,
        *,
        repair_reason: str = "",
    ) -> None:
        super().__init__("Prepare the model before reading this line.")
        self.settings = settings
        self.repair_reason = repair_reason


class _QuitPhase(Enum):
    IDLE = auto()
    CLOSING_VOICES = auto()
    CLOSING_STORIES = auto()
    QUEUED = auto()


class TrayApplication(ConfigurationApplyMixin, DurableSettingsMixin, QObject):
    controller: AppController
    _progress_preparation_active: bool
    dashboard: ControlDashboard
    diagnostics_dialog: DiagnosticsDialog | None
    signals: AppSignals

    def __init__(
        self,
        application: QApplication,
        settings: AppSettings | None = None,
        controller_factory: Callable[..., AppController] = AppController,
        profile_store: GameProfileStore | None = None,
        correction_store: OCRCorrectionStore | None = None,
        moss_runtime: RetainedMossRuntime | None = None,
        pocket_runtime: RetainedWorkerRuntime | None = None,
        *,
        desktop_started_at: float | None = None,
    ) -> None:
        super().__init__()
        self.session_timings = DesktopSessionTimingLog(
            get_local_data_directory() / "session-timings.log"
            if settings is None
            else None,
            started_at=monotonic()
            if desktop_started_at is None
            else desktop_started_at,
        )
        self._initialize_runtime(
            application,
            settings,
            controller_factory,
            moss_runtime,
            pocket_runtime,
            profile_store,
        )
        self._initialize_runners()
        self._initialize_session_state(profile_store, correction_store)
        self._onboarding_reading_settings: AppSettings | None = None
        self._onboarding_start_live = False
        self._reading_window_retry_settings: AppSettings | None = None
        self._reading_window_hint: str | None = None
        self._build_actions()
        self._build_main_menu()
        self._build_setup_and_support_menus()
        self._connect_actions()
        self._connect_application_signals()
        self._connect_dashboard()
        self._audio_runtime_error: str | None = None
        self._audio_runtime_warning = ""
        self._start_runtime_timer()

    def _initialize_runtime(
        self,
        application: QApplication,
        settings: AppSettings | None,
        controller_factory: Callable[..., AppController],
        moss_runtime: RetainedMossRuntime | None,
        pocket_runtime: RetainedWorkerRuntime | None,
        profile_store: GameProfileStore | None,
    ) -> None:
        self.application = application
        self._settings_path = get_settings_path().expanduser().absolute()
        self._settings_commit_lock = Lock()
        self._settings_revision: bytes | None = None
        self._last_saved_settings: AppSettings | None = None
        uses_saved_settings = settings is None
        configure_application_error_log(
            get_local_data_directory() / "errors.log" if uses_saved_settings else None
        )
        self.previous_session: SupportDocument = (
            preserve_previous_session(get_local_data_directory())
            if uses_saved_settings
            else {"available": False}
        )
        if uses_saved_settings:
            configure_performance_log(get_local_data_directory() / "performance.log")
        self._startup_game_pack_errors: list[Exception] = []
        settings_started = perf_counter()

        def remember_settings_snapshot(
            saved_settings: AppSettings, revision: bytes | None
        ) -> None:
            self._settings_revision = revision
            self._last_saved_settings = saved_settings

        if settings is None:
            self.settings = load_app_settings(
                self._settings_path,
                default_capture_mode="window",
                managed_output=True,
                on_game_pack_error=self._startup_game_pack_errors.append,
                on_snapshot=remember_settings_snapshot,
            )
        else:
            self.settings = user_preferences(settings)
            try:
                self._settings_revision = file_revision(self._settings_path)
            except OSError:
                pass
        set_north_theme_mode(application, self.settings.theme_mode)
        self._prepared_settings: AppSettings | None = None
        self._prepared_sequence_reason: SequenceUnavailableReason | None = None
        self._prepared_base_settings: AppSettings | None = None
        self._preparation_reading_session: object | None = object()
        runtime_settings = self._runtime_settings()
        self.profile_store = profile_store or GameProfileStore.load()
        if uses_saved_settings:
            settings_elapsed_ms = (perf_counter() - settings_started) * 1000
            self.session_timings.mark(
                "desktop-settings-loaded", elapsed_ms=round(settings_elapsed_ms, 3)
            )
            record_background_operation(
                "application-settings-and-pack-load",
                settings_elapsed_ms,
                "complete",
            )
        self.signals = AppSignals()
        self.last_controller_error: str | None = None
        self._moss_setup_required = False
        self._speech_runtime_failure = ""
        self.support_log = RuntimeSupportLog(
            path=(
                get_local_data_directory() / "runtime.log"
                if uses_saved_settings
                else None
            )
        )
        configure_game_import_log(
            get_local_data_directory() / "game-import.log"
            if uses_saved_settings
            else None
        )
        configure_native_speech_log(
            get_local_data_directory() / "native-speech.log"
            if uses_saved_settings
            else None
        )
        configure_generation_stall_log(
            get_local_data_directory() / "generation-stalls.log"
            if uses_saved_settings
            else None
        )
        self.audio_lifecycle = configure_audio_lifecycle_log(
            get_local_data_directory() / "audio-lifecycle.log"
            if uses_saved_settings
            else None
        )
        configure_pregeneration_support(
            get_local_data_directory() / "pregeneration-support.json"
            if uses_saved_settings
            else None
        )
        if not uses_saved_settings:
            configure_performance_log()
        self.generation_timelines = GenerationTimelineLog(
            path=(
                get_local_data_directory() / "generation-timelines.json"
                if uses_saved_settings
                else None
            )
        )
        self.reading_diagnostic_session: (
            ReadingDiagnosticSession | SavedDiagnosticSession | None
        ) = (
            latest_finished_diagnostic_session(
                get_local_data_directory() / "reading-diagnostics"
            )
            if uses_saved_settings
            else None
        )
        self.moss_runtime = moss_runtime or RetainedMossRuntime()
        self.pocket_runtime = pocket_runtime or RetainedWorkerRuntime(
            "pocket-tts",
            backend_factory=partial(create_pocket_worker_backend, allow_download=False),
        )
        self.voice_auditions = VoiceAuditionCoordinator(
            VoiceAuditionPreviewService(
                backend_factory=self.moss_runtime.benchmark_backend
            ),
            background_available=self._voice_audition_background_available,
        )
        self.controller = controller_factory(
            runtime_settings,
            allow_model_downloads=False,
            profile_store=self.profile_store,
            status_handler=self.signals.status_changed.emit,
            playback_state_handler=self.signals.playback_state_changed.emit,
            dialog_handler=self.signals.dialog_changed.emit,
            screen_observation_handler=self.signals.screen_observation_changed.emit,
            diagnostic_handler=self.signals.diagnostics_changed.emit,
            sequence_status_handler=self.signals.sequence_status_changed.emit,
            unknown_speaker_handler=self.signals.unknown_speaker.emit,
            error_handler=self.report_controller_error,
            route_trace_handler=self.record_audio_route,
            pipeline_event_handler=self._record_pipeline_event,
        )
        if isinstance(self.controller, AppController):
            self.controller.moss_backend_factory = self.moss_runtime
            self.controller.pocket_backend_factory = self.pocket_runtime
        self._recent_dialogue_after: str | None = None
        self._recent_dialogue_source = self._dialogue_source()
        self.session_owner = PlayerSessionOwner(self.controller)

    def _record_pipeline_event(
        self, stage: str, generation: int, occurred_at: float, **details: object
    ) -> None:
        self.generation_timelines.record(stage, generation, occurred_at, **details)
        if details.get("explicit_replay") is not True:
            self.session_timings.record_reading_onset(stage, occurred_at, details)

    def _initialize_runners(self) -> None:
        self.live_stop_runner = LatestTaskRunner(self)
        self.live_stop_runner.finished.connect(self._live_stop_finished)
        self.live_stop_runner.activeChanged.connect(self._update_reading_setup_enabled)
        self._live_stop_continuation: Callable[[], object] | None = None
        self._live_stop_on_failure: Callable[[], None] | None = None
        self._live_stop_generation: int | None = None
        self._live_stop_error_status: str | None = None
        self._modal_stop_pending = False
        self._live_stop_wait_for_speech = True
        self.calibration_capture_runner = LatestTaskRunner(self)
        self.calibration_capture_runner.finished.connect(
            self._calibration_capture_finished
        )
        self.profile_restart_runner = LatestTaskRunner(self)
        self.profile_restart_runner.finished.connect(self._profile_restart_finished)
        self.initial_start_runner = LatestTaskRunner(self)
        self.initial_start_runner.finished.connect(self._initial_start_finished)
        self._initial_start_generation: int | None = None
        self.onboarding_test_runner = LatestTaskRunner(self)
        self.onboarding_test_runner.finished.connect(self._onboarding_test_finished)
        self._onboarding_test_generation: int | None = None
        self._onboarding_capture_request: _OnboardingCaptureRequest | None = None
        self._onboarding_preview_settings: AppSettings | None = None
        self.live_scope_runner = LatestTaskRunner(self)
        self.live_scope_runner.finished.connect(self._live_scope_finished)
        self._focus_handoff_cancel = Event()
        self.focus_handoff_runner = LatestTaskRunner(self)
        self.focus_handoff_runner.finished.connect(self._finish_focus_handoff)
        self._live_scope_generation: int | None = None
        self._live_scope_cancellation: Event | None = None
        self._live_scope_target: object | None = None
        self._live_scope_settings: object | None = None
        self._live_scope_observation_serial: object | None = None
        self._live_scope_window: object | None = None
        self.live_scope_focus_timer = QTimer(self)
        self.live_scope_focus_timer.setSingleShot(True)
        self.live_scope_focus_timer.setInterval(200)
        self.live_scope_focus_timer.timeout.connect(self._retry_live_scope_when_focused)
        self.diagnostics_refresh_runner = LatestTaskRunner(self)
        self.diagnostics_refresh_runner.finished.connect(
            self._diagnostics_refresh_finished
        )
        self.moss_runtime_runner = LatestTaskRunner(self)
        self.moss_runtime_runner.finished.connect(self._moss_runtime_finished)
        self.support_export_runner = LatestTaskRunner(self)
        self.support_export_runner.finished.connect(self._support_export_finished)
        self.signals.support_export_progress.connect(self._support_export_progress)
        self.support_history_runner = LatestTaskRunner(self)
        self.support_history_runner.finished.connect(self._diagnostic_history_finished)
        self._diagnostic_deletion_id: str | None = None
        self._diagnostic_history_pending = False
        self._profile_restart_generation: int | None = None

    def _initialize_session_state(
        self,
        profile_store: GameProfileStore | None,
        correction_store: OCRCorrectionStore | None,
    ) -> None:
        self._lifecycle_generation = 0
        self._controller_ready = False
        self._capture_setup_pending = (
            self._settings_revision is not None
            and self.settings.capture_mode == "screen"
            and not self.settings.onboarding_completed
        )
        self._pocket_model_reload_pending = False
        self._controller_busy = False
        self._start_live_after_initial_start = False
        self._initial_start_settings: AppSettings | None = None
        self._initial_start_sequence_reason: SequenceUnavailableReason | None = None
        self._shutting_down = False
        self._quit_phase = _QuitPhase.IDLE
        self._reported_live = False
        self._reported_speech_paused = False
        self._reported_diagnostic_failure: str | None = None
        self.correction_store = correction_store or OCRCorrectionStore.load()
        self.hotkey_listener: MacOSHotkeys | keyboard.GlobalHotKeys | None = None
        self._shortcut_labels = ("", "")
        self._hotkeys_waiting_for_editor = False
        self.calibration_overlay: DialogRegionOverlay | None = None
        self.onboarding_wizard: OnboardingWizard | None = None
        self.diagnostics_dialog: DiagnosticsDialog | None = None
        self._onboarding_voice_wizard: OnboardingWizard | None = None
        self.diagnostics_refresh_generation = 0
        self.readiness_dialog: ReadinessDialog | None = None
        self.pregeneration_dialog: OfflineAudioPreparationDialog | None = None
        self._story_importer: Reverse1999GameImporter | None = None
        self.support_dialog: SupportCenterDialog | None = None
        self.narrator_dialog: GameNarratorDialog | None = None
        self._voices_landing_session: VoiceAuditionSession | None = None
        self._narrator_preparation: OfflineAudioPreparationDialog | None = None
        self._narrator_offline = False
        self._narrator_return_to_stories = False
        self._resume_live_after_narrator = False
        self._narrator_playback_pending: (
            tuple[GameNarratorDialog, Callable[[], None]] | None
        ) = None
        self._narrator_result_after_stop: int | None = None
        self.unknown_speaker_prompt: QMessageBox | None = None
        self.unknown_speaker_choose_button: QPushButton | None = None
        self.unknown_speaker_continue_button: QPushButton | None = None
        self.unknown_speaker_cancel_button: QPushButton | None = None
        self.pending_unknown_speaker: str | None = None
        self._queued_unknown_speakers: deque[str] = deque()
        self.unknown_speaker_mapping_in_progress: str | None = None
        self.resume_live_after_unknown_mapping = False
        self.onboarding_cancel_event = Event()
        self._calibration_visibility: CaptureWindowVisibility | None = None
        self._calibration_cancelled = Event()
        self._calibration_capture_pending = False
        self._settings_area_dialog: SettingsDialog | None = None
        self._calibrating_story_area = False
        self._calibration_story_binding: tuple[str | None, str, str | None] | None = (
            None
        )
        self._notification_recovery: str | None = None
        self._background_notification_shown = False
        self.model_setup = ModelSetup(self)
        self.model_setup.catalog_requested.connect(
            lambda: self.open_settings(section="Models")
        )
        self.model_setup.pocket_cloning_installed.connect(
            self._pocket_cloning_installed
        )
        self.dashboard = ControlDashboard(
            self._runtime_settings(),
            window_provider=list_windows,
            selected_window_provider=lambda: self.controller.selected_game_window,
        )
        self.compact_controller = CompactController()

    def _build_actions(self) -> None:
        self.tray = QSystemTrayIcon(self._application_icon(), self)
        self.menu: QMenu = QMenu(self.dashboard)
        self.status_action = QAction("Starting...", self)
        self.status_action.setEnabled(False)
        self.dialog_action = QAction("No text detected", self)
        self.dialog_action.setEnabled(False)
        self.read_action = QAction("Read current line", self)
        self.show_dashboard_action = QAction("Full controls", self)
        self.show_compact_action = QAction("Compact controls", self)
        self.live_action = QAction("Start reading", self)
        self.pause_action = QAction("Pause speech", self)
        self.sequence_resync_action = QAction("Set story position / resync...", self)
        self.sequence_expected_action = QAction("Use expected next line", self)
        self.auto_advance_action = QAction("Auto advance", self)
        self.auto_advance_action.setCheckable(True)
        self.auto_advance_action.setChecked(self.settings.auto_advance_enabled)
        self.auto_advance_reason_action = QAction(self)
        self.auto_advance_reason_action.setEnabled(False)
        self.calibrate_action = QAction("Calibrate dialogue region...", self)
        self.story_reading_action = QAction(STORY_READING_LABEL, self)
        self.story_reading_action.setCheckable(True)
        self.story_reading_action.setChecked(self.settings.discover_text_layouts)
        self.story_reading_action.setToolTip(STORY_READING_HINT)
        self.story_area_action = QAction("Set story area...", self)
        self.story_area_action.setEnabled(self.settings.discover_text_layouts)
        self.diagnostics_action = QAction("Live diagnostics", self)
        self.readiness_action = QAction("Check readiness", self)
        self.settings_action = QAction("Settings...", self)
        self.profiles_action = QAction("Game profiles...", self)
        self.corrections_action = QAction("OCR corrections...", self)
        self.ocr_review_action = QAction("Review uncertain OCR...", self)
        self.pregeneration_action = QAction("Prepare offline audio...", self)
        self.setup_action = QAction("Run setup", self)
        self.assets_action = QAction("Voice libraries...", self)
        self.moss_runtime_action = QAction("Load OpenMOSS", self)
        self.voice_preview_action = QAction("Choose narrator voice...", self)
        self.speaker_mapping_action = QAction("Manage character voices...", self)
        self.history_action = QAction("History...", self)
        self.support_action = QAction("Support and logs", self)
        self.macos_permissions_action = QAction("macOS permissions...", self)
        self.macos_permissions_action.setVisible(sys.platform == "darwin")
        self.settings_folder_action = QAction("Open settings folder", self)
        self.quit_action = QAction("Quit", self)
        for action, icon in (
            (self.read_action, "volume-2"),
            (self.show_dashboard_action, "expand"),
            (self.show_compact_action, "shrink"),
            (self.live_action, "play"),
            (self.pause_action, "pause"),
            (self.sequence_resync_action, "locate-fixed"),
            (self.sequence_expected_action, "skip-forward"),
            (self.auto_advance_action, "skip-forward"),
            (self.calibrate_action, "scan"),
            (self.story_reading_action, "scan"),
            (self.story_area_action, "scan"),
            (self.diagnostics_action, "scan"),
            (self.readiness_action, "circle-check"),
            (self.settings_action, "settings"),
            (self.profiles_action, "list"),
            (self.corrections_action, "pencil"),
            (self.ocr_review_action, "scan"),
            (self.pregeneration_action, "wand-sparkles"),
            (self.setup_action, "wand-sparkles"),
            (self.assets_action, "download"),
            (self.moss_runtime_action, "audio-lines"),
            (self.voice_preview_action, "audio-lines"),
            (self.speaker_mapping_action, "settings"),
            (self.history_action, "list"),
            (self.support_action, "circle-help"),
            (self.macos_permissions_action, "key-round"),
            (self.settings_folder_action, "folder-open"),
            (self.quit_action, "log-out"),
        ):
            set_action_icon(action, icon)

    def _build_main_menu(self) -> None:
        self.read_action.setEnabled(False)
        self.live_action.setEnabled(False)
        self.pause_action.setEnabled(False)
        self.sequence_resync_action.setEnabled(False)
        self.sequence_expected_action.setEnabled(False)
        runtime_settings = self._runtime_settings()
        sequence_controls_visible = bool(
            is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
            and runtime_settings.live_sequence_plan
            and runtime_settings.story_index
        )
        self.sequence_resync_action.setVisible(sequence_controls_visible)
        self.sequence_expected_action.setVisible(sequence_controls_visible)
        self.voice_preview_action.setEnabled(False)
        self.menu.addAction(self.show_dashboard_action)
        self.menu.addAction(self.show_compact_action)
        self.menu.addAction(self.status_action)
        self.menu.addAction(self.dialog_action)
        self.menu.addSeparator()
        self.menu.addAction(self.read_action)
        self.menu.addAction(self.live_action)
        self.menu.addAction(self.pause_action)
        self.playback_menu = self.menu.addMenu("Reading")
        set_action_icon(self.playback_menu.menuAction(), "volume-2")
        self.playback_menu.addAction(self.sequence_resync_action)
        self.playback_menu.addAction(self.sequence_expected_action)
        self.playback_menu.addAction(self.auto_advance_action)
        self.playback_menu.addAction(self.auto_advance_reason_action)
        self.playback_menu.addAction(self.history_action)

    def _build_setup_and_support_menus(self) -> None:
        self.setup_menu = self.menu.addMenu("Setup")
        set_action_icon(self.setup_menu.menuAction(), "settings")
        self.setup_menu.addAction(self.readiness_action)
        self.setup_menu.addAction(self.setup_action)
        self.setup_menu.addAction(self.pregeneration_action)
        self.setup_menu.addSeparator()
        self.setup_menu.addAction(self.calibrate_action)
        self.setup_menu.addAction(self.story_reading_action)
        self.setup_menu.addAction(self.story_area_action)
        self.setup_menu.addAction(self.settings_action)
        self.setup_menu.addAction(self.profiles_action)
        self.setup_menu.addSeparator()
        self.setup_menu.addAction(self.assets_action)
        self.setup_menu.addAction(self.moss_runtime_action)
        self.setup_menu.addAction(self.voice_preview_action)
        self.setup_menu.addAction(self.speaker_mapping_action)
        self.setup_menu.addSeparator()
        self.setup_menu.addAction(self.corrections_action)
        self.setup_menu.addAction(self.ocr_review_action)
        self.support_menu = self.menu.addMenu("Support")
        set_action_icon(self.support_menu.menuAction(), "circle-help")
        self.support_menu.addAction(self.diagnostics_action)
        self.support_menu.addAction(self.support_action)
        self.support_menu.addAction(self.macos_permissions_action)
        self.support_menu.addAction(self.settings_folder_action)
        self._setup_configuration_apply()
        self.menu.addSeparator()
        self.menu.addAction(self.quit_action)
        self.tray.setContextMenu(self.menu)
        self.tray.setToolTip(application_name)
        self._application_menu_bar: QMenuBar | None = None
        if sys.platform == "darwin":
            self.settings_action.setMenuRole(QAction.MenuRole.PreferencesRole)
            self.settings_action.setShortcuts(QKeySequence.StandardKey.Preferences)
            self.quit_action.setMenuRole(QAction.MenuRole.QuitRole)
            self.quit_action.setShortcuts(QKeySequence.StandardKey.Quit)
            self._application_menu_bar = QMenuBar()
            application_menu = self._application_menu_bar.addMenu(application_name)
            application_menu.addActions((self.settings_action, self.quit_action))

    def _connect_actions(self) -> None:
        self.read_action.triggered.connect(self.read_once)
        self.show_dashboard_action.triggered.connect(self.show_dashboard)
        self.show_compact_action.triggered.connect(self.show_compact_controls)
        self.live_action.triggered.connect(self._toggle_presented_reading)
        self.pause_action.triggered.connect(self.toggle_speech_pause)
        self.sequence_resync_action.triggered.connect(self.choose_sequence_position)
        self.sequence_expected_action.triggered.connect(
            self.choose_expected_sequence_event
        )
        self.auto_advance_action.toggled.connect(self.toggle_auto_advance)
        self.calibrate_action.triggered.connect(self.calibrate)
        self.story_area_action.triggered.connect(self.calibrate_story_area)
        self.story_reading_action.triggered.connect(self._set_story_reading)
        self.diagnostics_action.triggered.connect(self.open_diagnostics)
        self.readiness_action.triggered.connect(self.open_readiness)
        self.settings_action.triggered.connect(self.open_settings)
        self.profiles_action.triggered.connect(self.open_profiles)
        self.corrections_action.triggered.connect(self.open_corrections)
        self.ocr_review_action.triggered.connect(self.open_ocr_review)
        self.pregeneration_action.triggered.connect(self.open_pregeneration)
        self.setup_action.triggered.connect(self.run_onboarding)
        self.assets_action.triggered.connect(self.open_assets)
        self.moss_runtime_action.triggered.connect(self.toggle_moss_runtime)
        self.voice_preview_action.triggered.connect(self.open_voice_previews)
        self.speaker_mapping_action.triggered.connect(self.open_speaker_mapping)
        self.history_action.triggered.connect(self.open_history)
        self.support_action.triggered.connect(self.open_support_center)
        self.macos_permissions_action.triggered.connect(self.open_macos_permissions)
        self.settings_folder_action.triggered.connect(self.open_settings_folder)
        self.quit_action.triggered.connect(self.request_quit)
        self.tray.messageClicked.connect(self._activate_notification_recovery)
        self._update_auto_advance_action()

    def _connect_application_signals(self) -> None:
        self.signals.onboarding_test_progress.connect(self._onboarding_test_progress)
        self.signals.onboarding_capture_requested.connect(
            self._hide_onboarding_capture_windows
        )
        self.signals.onboarding_capture_released.connect(
            self._restore_onboarding_capture_windows
        )
        self.signals.status_changed.connect(self._set_controller_status)
        self.signals.playback_state_changed.connect(self._refresh_speech_runtime)
        self.signals.dialog_changed.connect(self.set_dialog)
        self.signals.history_changed.connect(self._refresh_recent_dialogue)
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory):
            history.changed_handler = self.signals.history_changed.emit
        self._refresh_recent_dialogue()
        self.signals.screen_observation_changed.connect(self.set_screen_observation)
        self.signals.ready_changed.connect(self.set_ready)
        self.signals.live_changed.connect(self.set_live)
        self.signals.speech_paused_changed.connect(self.set_speech_paused)
        self.signals.error_reported.connect(self._show_controller_error)
        self.signals.diagnostics_changed.connect(self.update_diagnostics_snapshot)
        self.signals.sequence_status_changed.connect(self.set_sequence_status)
        self.signals.diagnostics_failed.connect(self.set_diagnostics_error)
        self.signals.hotkeys_requested.connect(self.schedule_hotkeys)
        if sys.platform == "darwin":
            self.application.focusChanged.connect(self._hotkey_editor_focus_changed)
        self.signals.read_requested.connect(
            self.read_once, Qt.ConnectionType.QueuedConnection
        )
        self.signals.live_requested.connect(
            self.toggle_live, Qt.ConnectionType.QueuedConnection
        )
        self.signals.unknown_speaker.connect(self.offer_speaker_mapping)
        self.signals.preparation_line.connect(
            self._forward_preparation_line, Qt.ConnectionType.QueuedConnection
        )
        self.application.aboutToQuit.connect(self.shutdown)
        current_sequence_status = getattr(
            self.controller, "get_live_sequence_status", None
        )
        if callable(current_sequence_status):
            sequence_status = current_sequence_status()
            if getattr(sequence_status, "mode", None) in {
                "off",
                "shadow",
                "audio-manual",
                "audio-auto",
            }:
                self.set_sequence_status(sequence_status)

    def _connect_dashboard(self) -> None:
        self.dashboard.bind_command(self.dashboard.history_button, self.history_action)
        self.dashboard.bind_command(
            self.dashboard.voice_libraries_button, self.assets_action
        )
        self.capture_settings_action = QAction("Game, areas and OCR...", self)
        set_action_icon(self.capture_settings_action, "scan")
        self.capture_settings_action.triggered.connect(
            lambda: self.open_settings(section="Capture and OCR")
        )
        self.dashboard.game_setup_menu.addActions(
            (
                self.capture_settings_action,
                self.setup_action,
                self.profiles_action,
                self.cancel_configuration_action,
            )
        )
        self.dashboard.ocr_menu.addActions(
            (self.corrections_action, self.ocr_review_action)
        )
        self.dashboard.help_menu.addActions(
            (self.readiness_action, self.support_action)
        )
        self.dashboard.game_window_requested.connect(self.choose_capture_source)
        self.dashboard.screen_capture_requested.connect(
            partial(self.choose_capture_source, None)
        )
        self.dashboard.read_requested.connect(self.read_once)
        self.dashboard.live_requested.connect(self._toggle_presented_reading)
        self.dashboard.pause_requested.connect(self.toggle_speech_pause)
        self.dashboard.auto_advance_requested.connect(self.toggle_auto_advance)
        self.dashboard.reading_setup_requested.connect(
            lambda: self.prepare_reading(
                start_live=True,
                reveal_game=self.dashboard.focus_game_on_start.isChecked(),
            )
        )
        self.dashboard.sequence_resync_requested.connect(self.choose_sequence_position)
        self.dashboard.sequence_expected_requested.connect(
            self.choose_expected_sequence_event
        )
        self.dashboard.pregeneration_requested.connect(self.open_pregeneration)
        self.dashboard.readiness_requested.connect(self.open_readiness)
        self.dashboard.audio_setup_requested.connect(self._open_audio_setup)
        self.dashboard.voices_requested.connect(self.open_voice_previews)
        self.dashboard.character_browser.requested.connect(
            lambda name: self.open_voice_previews(character=name)
        )
        self._previous_dashboard_section = self.dashboard.sections.currentIndex()
        self.dashboard.sections.currentChanged.connect(self._dashboard_section_changed)
        self.dashboard.installEventFilter(self)
        self.dashboard.settings_requested.connect(self.open_settings)
        self.dashboard.speech_settings_requested.connect(
            lambda: self.open_settings(section="Speech")
        )
        self.dashboard.show_game_requested.connect(
            lambda: self._reveal_reading_window(self.controller.settings)
        )
        self.focus_handoff_runner.activeChanged.connect(
            self.dashboard.show_game_button.setDisabled
        )
        self.dashboard.compact_requested.connect(self.show_compact_controls)
        self.dashboard.check_dialogue_area_requested.connect(self.calibrate)
        self.dashboard.quit_requested.connect(self.request_quit)
        self.dashboard.hidden_to_background.connect(self.notify_background_mode)
        self.compact_controller.read_requested.connect(self.read_once)
        self.compact_controller.live_requested.connect(self._toggle_presented_reading)
        self.compact_controller.pause_requested.connect(self.toggle_speech_pause)
        self.compact_controller.sequence_expected_requested.connect(
            self.choose_expected_sequence_event
        )
        self.compact_controller.full_requested.connect(self._open_compact_reading)

    def _dashboard_section_changed(self, index: int) -> None:
        if self.dashboard.sections.currentWidget() is not self.dashboard.voices_stack:
            self._previous_dashboard_section = index
            if self._voices_landing_session is not None:
                self._voices_landing_session.close()
                self._voices_landing_session = None
        elif self.narrator_dialog is None and (
            not self.settings.live_model_selected
            or not self.model_setup.is_ready_for_use(
                self.settings.speech_backend, model_name=self.settings.tts_model
            )
        ):
            self.dashboard.sections.setCurrentIndex(self._previous_dashboard_section)
            self.open_voice_previews()
        elif (
            self.narrator_dialog is None
            and self._voices_landing_session is None
            and self.settings.speech_backend == "pocket-tts"
        ):
            self._voices_landing_session = self.voice_auditions.session()
            if self.dashboard.isVisible():
                self._voices_landing_session.warmup(self.settings)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        session = self._voices_landing_session
        if session is not None and watched is self.dashboard:
            if event.type() == QEvent.Type.Hide:
                session.cancel_warmup()
            elif event.type() == QEvent.Type.Show:
                session.warmup(self.settings)
        return super().eventFilter(watched, event)

    def choose_capture_source(self, window: object) -> None:
        if window is not None and (
            not isinstance(window, WindowInfo) or not window.title.strip()
        ):
            return
        self.dashboard.set_configuration(self._runtime_settings())
        if self.onboarding_wizard is not None or self.narrator_dialog is not None:
            self.set_status(
                "Finish or cancel the open setup or voice editor before changing the capture source."
            )
            return
        if (
            self._shutting_down
            or self.live_stop_runner.active
            or (self._controller_busy and self._initial_start_generation is None)
            or self._calibration_capture_pending
            or self.calibration_overlay is not None
        ):
            self.set_status("Reading controls are updating. Try again when ready.")
            return
        if window is None and self.settings.capture_mode == "screen":
            return
        target = getattr(self.controller, "capture_target", None)
        selected = (
            target.selected_window if isinstance(target, WindowCaptureTarget) else None
        )
        if (
            isinstance(window, WindowInfo)
            and isinstance(selected, WindowInfo)
            and self.settings.capture_mode == "window"
            and self.settings.game_window_title == window.title.strip()
            and selected.identity == window.identity
        ):
            return
        self._start_live_after_initial_start = False
        self._initial_start_settings = None
        self._initial_start_sequence_reason = None
        self.resume_live_after_unknown_mapping = False
        self._configuration_after_apply = None
        self._resume_live_after_narrator = False
        self._cancel_live_scope()
        if self._initial_start_generation is not None:
            self._initial_start_generation = None
            self._controller_ready = False
            self._controller_busy = False
        self.voice_auditions.suspend()
        self._stop_live_then(
            partial(self._apply_capture_source, window),
            "Stopping reading before changing the capture source..."
            if self._needs_modal_stop()
            else "",
        )

    def _apply_capture_source(self, window: WindowInfo | None) -> None:
        if window is not None:
            title = window.title.strip()
            try:
                candidates = [
                    item for item in list_windows() if item.identity == window.identity
                ]
            except (WindowCaptureError, OSError) as error:
                self.show_error(f"Unable to select the game window: {error}")
                return
            if len(candidates) != 1:
                self.show_error(
                    "The game window is unavailable or its title is ambiguous. "
                    "Open the window list and select it again."
                )
                return
            candidate = self.settings.updated(
                capture_mode="window", game_window_title=title
            )
        else:
            candidate = self.settings.updated(capture_mode="screen")
        try:
            target = capture_target_identity(
                candidate.capture_mode, candidate.game_window_title
            )
            if target != capture_target_identity(
                self.settings.capture_mode, self.settings.game_window_title
            ):
                lookup = remembered_game_content(self._settings_path, self.settings)
                candidate = candidate.with_game_content(lookup(*target))
            candidate, _ = self._save_capture_selection(candidate)
        except (OSError, ValueError) as error:
            self.show_error(f"Unable to save the selected capture source: {error}")
            return
        retry_settings = self._reading_window_retry_settings
        if retry_settings is not None and capture_target_identity(
            retry_settings.capture_mode, retry_settings.game_window_title
        ) != capture_target_identity(
            candidate.capture_mode, candidate.game_window_title
        ):
            retry_settings = None
        self.settings = candidate
        self._capture_setup_pending = not candidate.onboarding_completed
        if window is not None:
            self.controller.select_game_window(window)
        self.compact_controller.reset_session()
        self._sync_recent_dialogue_source()
        self.dashboard.set_recognition(None)
        self.dashboard.set_configuration(self._runtime_settings())
        self._update_auto_advance_action()
        profile_synced = self._sync_active_profile()
        self._start_configuration_apply(
            self.settings,
            progress_status="Applying the selected capture source...",
            success_status=(
                (
                    "Game window selected."
                    if window is not None
                    else "Screen region selected."
                )
                + (
                    " The active profile could not be updated."
                    if not profile_synced
                    else ""
                )
            ),
        )
        if retry_settings is not None:
            self._reading_window_retry_settings = retry_settings.updated(
                capture_mode=candidate.capture_mode,
                game_window_title=candidate.game_window_title,
                active_profile_id=candidate.active_profile_id,
                onboarding_completed=candidate.onboarding_completed,
            )

    def _start_runtime_timer(self) -> None:
        self.speech_runtime_timer = QTimer(self)
        self.speech_runtime_timer.setInterval(500)
        self.speech_runtime_timer.timeout.connect(self._refresh_speech_runtime)
        self.speech_runtime_timer.start()
        self._refresh_speech_runtime()

    def _speech_runtime_label(self) -> str:
        retained = self.moss_runtime.backend
        return speech_runtime_label(
            None
            if self._shutting_down
            else retained or getattr(self.controller, "speech_backend", None)
        )

    def _refresh_speech_runtime(self) -> None:
        self._refresh_reading_diagnostic_status()
        reading = self._runtime_control_state()
        self._apply_runtime_control_state(reading)
        self.dashboard.set_speech_runtime(self._speech_runtime_label())
        loaded = self.moss_runtime.loaded
        label = (
            "Loading OpenMOSS..."
            if self.moss_runtime_runner.active
            else "Unload OpenMOSS"
            if loaded
            else "Load OpenMOSS"
        )
        self.moss_runtime_action.setText(label)
        visible = self.settings.speech_backend == "moss-tts"
        self.moss_runtime_action.setVisible(visible)
        preparing = bool(
            self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        )
        enabled = not (
            self.moss_runtime_runner.active
            or self._controller_busy
            or reading.active
            or reading.transition is not None
            or preparing
            or self._shutting_down
        )
        self.moss_runtime_action.setEnabled(enabled)
        self.moss_runtime_action.setToolTip(
            "Load or release the model for the saved live reading engine."
            if enabled
            else "Wait for model loading to finish."
            if self.moss_runtime_runner.active
            else "Stop reading and finish the current operation to manage OpenMOSS."
        )

    def _voice_audition_background_available(self) -> bool:
        dialog = self.pregeneration_dialog
        reading = self._runtime_control_state()
        return not (
            self._shutting_down
            or self._controller_busy
            or reading.active
            or reading.transition is not None
            or dialog is not None
            and (dialog.generating or dialog.recovering)
        )

    def toggle_moss_runtime(self) -> None:
        self._refresh_speech_runtime()
        if (
            self.settings.speech_backend != "moss-tts"
            or not self.moss_runtime_action.isEnabled()
        ):
            return
        if self.moss_runtime.loaded:
            self.voice_auditions.suspend()
            self.moss_runtime.unload()
            self.set_status("OpenMOSS unloaded. It will load again on the next speech.")
            self._refresh_speech_runtime()
            return
        if not self.model_setup.is_ready_for_use(
            "moss-tts", model_name=self.settings.tts_model
        ):
            self.set_status("Install OpenMOSS in Settings > Models before loading it.")
            return
        registry = self.controller.voice_registry_initializer(
            self.settings, self.report_controller_error
        )
        if registry is None:
            return
        self.set_status("Loading OpenMOSS in the background...")
        self.moss_runtime_runner.start(
            self.moss_runtime.backend_for,
            registry,
            model_name=self.settings.tts_model,
            language=self.settings.tts_language or "English",
            generation_profile=self.settings.tts_profile,
            volume=self.settings.output_volume_percent / 100,
            startup_progress=self.signals.status_changed.emit,
            allow_download=False,
        )
        self._refresh_speech_runtime()

    def _moss_runtime_finished(
        self, _backend: object | None, error: Exception | None
    ) -> None:
        if error is not None:
            self.show_error(f"Unable to load OpenMOSS: {error}")
        elif not self._shutting_down:
            self.set_status("OpenMOSS is loaded and ready.")
        self._refresh_speech_runtime()

    def _update_auto_advance_action(self) -> None:
        settings = self._runtime_settings()
        allowed, _enabled, reason = auto_advance_control_state(
            settings.capture_mode,
            settings.live_sequence_mode,
            settings.auto_advance_enabled,
        )
        self.auto_advance_action.blockSignals(True)
        self.auto_advance_action.setChecked(settings.auto_advance_enabled)
        self.auto_advance_action.blockSignals(False)
        availability_reason = (
            reason
            if not allowed
            else (
                "Reading controls are updating. Try again when ready."
                if self._controller_busy
                else ""
            )
        )
        availability_reason = (
            self.dashboard.auto_advance_save_error or availability_reason
        )
        self.auto_advance_action.setEnabled(allowed and not self._controller_busy)
        self.auto_advance_action.setToolTip(availability_reason or reason)
        self.auto_advance_reason_action.setText(availability_reason)
        self.auto_advance_reason_action.setVisible(bool(availability_reason))
        self.dashboard.set_auto_advance_configuration(
            settings, busy=self._controller_busy
        )

    def _set_auto_advance_save_error(self, message: str) -> None:
        if message:
            self.support_log.add("error", message)
        self.dashboard.auto_advance_save_error = message
        self._update_auto_advance_action()

    def _application_icon(self) -> QIcon:
        return create_application_icon(self.application.style())

    def start(self) -> None:
        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray.show()
        else:
            self.settings = self.settings.updated(keep_running_on_close=False)
            self.dashboard.set_configuration(self.settings)
        self.dashboard.show_reading()
        if self._startup_game_pack_errors:
            self.show_dashboard()
            self.last_controller_error = (
                "Unable to open the saved game pack. Open Settings to select a "
                "valid game pack, then restart VNTTS. Your saved paths were kept. "
                f"{self._startup_game_pack_errors[0]}"
            )
            self.set_ready(False)
            self.show_error(self.last_controller_error)
            return
        self.show_dashboard()
        if self.settings.launch_at_login:
            try:
                configure_macos_launch_at_login(True)
            except OSError as error:
                self.show_error(f"Unable to configure launch at login: {error}")
        self.set_status("")
        if self.settings.onboarding_completed:
            self.schedule_hotkeys()
        QTimer.singleShot(0, self, self._load_initial_library)

    def _load_initial_library(self) -> None:
        self.session_timings.mark("desktop-event-loop-ready")
        section = self.dashboard.sections.currentIndex()
        with QSignalBlocker(self.dashboard.sections):
            try:
                self.open_pregeneration()
            finally:
                self.dashboard.sections.setCurrentIndex(section)
        self._audio_runtime_available()

    def _audio_runtime_available(self) -> bool:
        try:
            check_audio_runtime()
        except (OSError, RuntimeError) as error:
            self._audio_runtime_error = f"Audio playback unavailable: {error}"
            summary = (
                error.summary
                if isinstance(error, AudioRuntimeUnavailable)
                else "Audio playback is unavailable."
            )
            self.dashboard.audio_setup_button.show()
            self._audio_runtime_warning = f"{summary} Select Audio setup."
            self.show_error(
                self._audio_runtime_error,
                summary=self._audio_runtime_warning,
                recovery="audio-setup",
            )
            return False
        if self._audio_runtime_error is not None:
            self._audio_runtime_error = None
            self.dashboard.audio_setup_button.hide()
            self.compact_controller.clear_warning(self._audio_runtime_warning)
            self._audio_runtime_warning = ""
            self.set_status("Audio playback is available. Retry playback to continue.")
        return True

    @staticmethod
    def _playback_source(settings: AppSettings) -> tuple[str | None, ...]:
        return (
            settings.active_profile_id,
            *capture_target_identity(settings.capture_mode, settings.game_window_title),
            *TrayApplication._reading_pack_identity(settings),
            settings.live_speaker_corpus,
        )

    def _runtime_settings(self, settings: AppSettings | None = None) -> AppSettings:
        settings = self.settings if settings is None else settings
        base = self._prepared_base_settings
        if base is None or self._playback_source(settings) != self._playback_source(
            base
        ):
            had_prepared_settings = self._prepared_settings is not None
            self._prepared_base_settings = base = settings
            self._progress_preparation_active = False
            self._prepared_sequence_reason = None
            self._prepared_settings = None
            if had_prepared_settings:
                self._clear_preparation_reading_position()
        prepared = self._prepared_settings
        if prepared is None:
            return (
                settings
                if settings.live_sequence_plan
                or settings.live_sequence_mode != "audio-auto"
                else settings.updated(live_sequence_mode="off")
            )
        if (
            settings.force_live_narrator != base.force_live_narrator
            or settings.live_sequence_mode != base.live_sequence_mode
        ):
            # Preference edits change routing, not the selected preparation.
            prepared = prepared.updated(
                force_live_narrator=(
                    settings.force_live_narrator
                    if settings.force_live_narrator != base.force_live_narrator
                    else prepared.force_live_narrator
                ),
                live_sequence_mode=(
                    settings.live_sequence_mode
                    if settings.live_sequence_mode != base.live_sequence_mode
                    else prepared.live_sequence_mode
                ),
            )
            self._prepared_settings = prepared
            self._prepared_base_settings = settings
        files = tuple(
            Path(path) for path in self._reading_pack_identity(prepared) if path
        )
        if any(not path.is_file() for path in files):
            logging.getLogger(__name__).warning(
                "Prepared playback files are missing; retaining user preferences: %s",
                prepared.game_pack,
            )
            self._prepared_settings = None
            self._clear_preparation_reading_position()
            return settings
        return settings.updated(
            game_pack=prepared.game_pack,
            story_index=prepared.story_index,
            voice_manifest=prepared.voice_manifest,
            live_sequence_plan=prepared.live_sequence_plan,
            generated_audio_manifest=prepared.generated_audio_manifest,
            live_speaker_corpus=prepared.live_speaker_corpus,
            live_sequence_mode=prepared.live_sequence_mode,
            force_live_narrator=prepared.force_live_narrator,
        )

    def _preparation_runtime_settings(self) -> AppSettings | None:
        dialog = self.pregeneration_dialog
        factory = getattr(dialog, "runtime_playback_settings", None)
        if not callable(factory):
            return None
        candidate = factory()
        return candidate if isinstance(candidate, AppSettings) else None

    def _progressive_runtime_settings(self) -> AppSettings | None:
        settings = self._runtime_settings()
        return (
            settings
            if self._prepared_settings is not None
            and settings.game_pack is None
            and settings.generated_audio_manifest
            else None
        )

    def _retain_preparation_reading(
        self,
        settings: AppSettings,
        *,
        sequence_reason: SequenceUnavailableReason | None = None,
    ) -> None:
        previous = self._prepared_settings
        source_changed = previous is not None and self._reading_pack_identity(
            previous
        ) != self._reading_pack_identity(settings)
        if self._reading_pack_identity(settings) == self._reading_pack_identity(
            self.settings
        ):
            self._prepared_settings = None
            self._prepared_base_settings = None
            self._prepared_sequence_reason = None
            self._progress_preparation_active = False
            if source_changed:
                self._clear_preparation_reading_position()
            return
        self._prepared_base_settings = self.settings
        self._prepared_settings = settings
        self._prepared_sequence_reason = (
            sequence_reason if settings.live_sequence_plan is None else None
        )
        candidate = self._preparation_runtime_settings()
        self._progress_preparation_active = bool(
            candidate is not None
            and self._reading_pack_identity(candidate)
            == self._reading_pack_identity(settings)
            and self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        )
        if source_changed:
            self._clear_preparation_reading_position()

    def _preparation_sequence_reason(self) -> SequenceUnavailableReason | None:
        getter = getattr(
            self.pregeneration_dialog, "runtime_sequence_unavailable_reason", None
        )
        reason = getter() if callable(getter) else None
        return reason if isinstance(reason, SequenceUnavailableReason) else None

    def _bind_preparation_callbacks(self) -> None:
        settings = self._progressive_runtime_settings()
        loaded = getattr(self.controller, "settings", None)
        backend = getattr(self.controller, "speech_backend", None)
        if (
            settings is None
            or not isinstance(loaded, AppSettings)
            or self._reading_pack_identity(loaded)
            != self._reading_pack_identity(settings)
            or backend is None
        ):
            return
        setter = getattr(self.controller, "set_sequence_unavailable_reason", None)
        if callable(setter):
            setter(self._prepared_sequence_reason)
        source = self._reading_pack_identity(settings)
        notify = partial(
            self.signals.preparation_line.emit,
            source,
            self._preparation_reading_session,
        )
        backend.progress_wait_request = partial(notify, True)
        backend.progress_line_observed = partial(notify, False)
        backend.progress_wait_description = partial(
            self._preparation_wait_description, source
        )

    def _clear_preparation_reading_position(self) -> None:
        clear = getattr(self.pregeneration_dialog, "clear_reading_position", None)
        if callable(clear):
            clear()

    def _resume_preparation_reading(self) -> None:
        if self._preparation_reading_session is None:
            self._preparation_reading_session = object()
            self._bind_preparation_callbacks()

    def _forward_preparation_line(
        self,
        source: object,
        session: object,
        prioritize: bool,
        line_id: str,
        text_sha256: str,
    ) -> None:
        # A queued observation can arrive after Stop and even after a restart.
        if (
            self._shutting_down
            or session is None
            or session is not self._preparation_reading_session
        ):
            return
        settings = self._progressive_runtime_settings()
        candidate = self._preparation_runtime_settings()
        if (
            settings is None
            or candidate is None
            or source != self._reading_pack_identity(settings)
            or source != self._reading_pack_identity(candidate)
        ):
            return
        dialog = self.pregeneration_dialog
        assert dialog is not None
        if prioritize:
            if dialog.has_pending_work():
                dialog.prioritize_line(line_id, text_sha256)
        else:
            dialog.readingLineObserved.emit(line_id, text_sha256)

    def _preparation_wait_description(self, source: object) -> str | None:
        # Playback workers read only session data; Qt panels belong to the UI thread.
        settings = self._prepared_settings
        if (
            settings is not None
            and source == self._reading_pack_identity(settings)
            and not self._progress_preparation_active
        ):
            return (
                "Preparation is stopped; this dialogue has no prepared audio yet. "
                "Open Stories and continue preparation."
            )
        return None

    @staticmethod
    def _reading_pack_identity(settings: AppSettings) -> tuple[str | None, ...]:
        return (
            settings.game_pack,
            settings.story_index,
            settings.voice_manifest,
            settings.generated_audio_manifest,
            settings.live_sequence_plan,
        )

    def _reading_source_choice(
        self, *, require_preparation: bool = False
    ) -> tuple[AppSettings | None, bool]:
        if require_preparation:
            candidate = self._preparation_runtime_settings()
            return candidate, candidate is not None
        return self._automatic_reading_settings(), True

    def _automatic_reading_settings(self) -> AppSettings:
        return user_preferences(self.settings)

    def _preparation_playback_active(self) -> bool:
        candidate = self._progressive_runtime_settings()
        controller_settings = getattr(self.controller, "settings", None)
        return bool(
            candidate is not None
            and isinstance(controller_settings, AppSettings)
            and self._reading_pack_identity(controller_settings)
            == self._reading_pack_identity(candidate)
        )

    def _show_preparation_reading(self, runtime_settings: AppSettings | None) -> None:
        if runtime_settings is None:
            self.dashboard.show_reading()
            return
        with QSignalBlocker(self.dashboard.sections):
            self.dashboard.show_reading()

    def prepare_reading(
        self,
        *,
        start_live: bool = False,
        require_preparation: bool = False,
        reading_settings: AppSettings | None = None,
        reveal_game: bool = False,
    ) -> None:
        if self._controller_busy or self._shutting_down:
            self._set_reading_status(
                "VNTTS is shutting down."
                if self._shutting_down
                else "Reading controls are updating. Try Read again when ready."
            )
            return
        if self.narrator_dialog is not None:
            self._set_reading_status(
                "Save or cancel your voice selection before reading."
            )
            self.dashboard.show_voices()
            return
        if start_live:
            self.session_timings.begin_reading(monotonic())
        if not self._audio_runtime_available():
            self._set_reading_status(
                self._audio_runtime_error or "Select Audio setup before reading."
            )
            return
        if reading_settings is None and not require_preparation:
            reading_settings = self._reading_window_retry_settings
        runtime_settings, source_available = (
            (reading_settings, True)
            if reading_settings is not None
            else self._reading_source_choice(require_preparation=require_preparation)
        )
        if not source_available and require_preparation:
            self._set_reading_status(
                "Resume generation to make Read available for this story."
            )
            self.dashboard.show_stories()
            return
        self.voice_auditions.suspend()
        sequence_reason = None
        if runtime_settings is not None:
            retained = self._prepared_settings
            sequence_reason = (
                self._prepared_sequence_reason
                if not require_preparation
                and retained is not None
                and self._reading_pack_identity(retained)
                == self._reading_pack_identity(runtime_settings)
                else self._preparation_sequence_reason()
            )
        self._show_preparation_reading(runtime_settings)
        if not self.settings.onboarding_completed:
            self._set_reading_status(
                "Finish Reading setup to read this story. Background preparation will continue."
                if require_preparation
                else "Finish Reading setup before starting to read."
            )
            self.run_onboarding(
                reading_settings=(
                    runtime_settings
                    if require_preparation or reading_settings is not None
                    else None
                ),
                start_live=start_live,
            )
            return
        reading = runtime_settings or self._runtime_settings()
        if start_live and not self._reading_window_available(reading):
            return
        if (
            not reading.story_index or reading.audio_source_policy == "live-tts-only"
        ) and (
            not reading.live_model_selected
            or not self.model_setup.is_ready_for_use(
                reading.speech_backend, model_name=reading.tts_model
            )
        ):
            self._set_reading_status(
                "Choose an installed live reading model in Settings. Manage downloads under Models."
            )
            return
        if start_live and reveal_game:
            self._reveal_reading_window(reading)
        if (
            runtime_settings is not None
            and isinstance(self.controller.settings, AppSettings)
            and not restart_required_setting_changes(
                self.controller.settings, runtime_settings
            )
            and self.controller.settings.live_sequence_mode
            == runtime_settings.live_sequence_mode
            and self._attach_preparation_reading(
                runtime_settings, start_live=start_live, sequence_reason=sequence_reason
            )
        ):
            return
        generation = self._begin_controller_lifecycle()
        self._start_live_after_initial_start = bool(start_live)
        self._initial_start_settings = runtime_settings
        self._initial_start_sequence_reason = sequence_reason
        self._set_reading_status(
            "Preparing reading; it will start automatically when ready."
            if start_live
            else "Loading the speech model and voices; controls will unlock "
            "automatically when ready"
        )
        self._initial_start_generation = generation
        self._apply_runtime_control_state(self._runtime_control_state())
        self.initial_start_runner.start(
            self._initialize_controller,
            generation,
            reading,
        )

    def _reading_window_available(self, settings: AppSettings) -> bool:
        if settings.capture_mode != "window":
            self._reading_window_retry_settings = None
            self._reading_window_hint = None
            return True
        try:
            self.controller.check_reading_window(
                settings.game_window_title,
                retry=self._reading_window_retry_settings is not None,
            )
        except (WindowNotFoundError, WindowMinimizedError) as error:
            self._reading_window_retry_settings = settings
            self.report_controller_error(error)
            return False
        except (WindowCaptureError, OSError) as error:
            self.report_controller_error(error)
            return False
        if self._reading_window_retry_settings is not None:
            self.last_controller_error = None
            self._reading_window_retry_settings = None
            self._reading_window_hint = None
            self._apply_controller_action_state()
        return True

    def _set_reading_status(self, message: str) -> None:
        if self.settings.onboarding_completed and self.settings.discover_text_layouts:
            try:
                story_area = self.controller._story_region()
            except CaptureRegionNeedsCalibration:
                story_area = None
            if story_area is None:
                message += (
                    " Reading uses the dialogue area. To read text outside it, "
                    "choose Set story area in Settings when ready."
                )
        self.set_status(message)
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.set_reading_status(message)

    def _attach_preparation_reading(
        self,
        runtime_settings: AppSettings,
        *,
        start_live: bool,
        sequence_reason: SequenceUnavailableReason | None = None,
    ) -> bool:
        if not self.controller.is_ready:
            # Cold startup applies these settings in the reading worker, where
            # recognition can warm up alongside the content preparation.
            return False
        generation = self._begin_controller_lifecycle()
        applied = self.session_owner.attach(generation, runtime_settings)
        self._finish_controller_lifecycle()
        if applied is False:
            self.show_error("Unable to connect in-progress prepared audio")
            self._set_reading_status(
                "Unable to connect prepared audio. Start reading to try again."
            )
            return True
        self._retain_preparation_reading(
            runtime_settings, sequence_reason=sequence_reason
        )
        if self.controller.is_ready:
            self._controller_ready = True
            self._bind_preparation_callbacks()
            self._apply_controller_action_state()
            if self._progress_preparation_active:
                self._set_reading_status(
                    "Reading uses finished recordings while preparation continues. "
                    "If you catch up, it waits for that dialogue instead of starting "
                    "a second TTS generation."
                )
            elif not start_live:
                self._set_reading_status("Reading is ready. Select Start reading.")
            if start_live and not self.controller.is_live_running:
                self.toggle_live(window_checked=True)
            return True
        return False

    def _initialize_controller(
        self, generation: int, runtime_settings: AppSettings | None = None
    ) -> bool:
        runtime_settings = runtime_settings or self._runtime_settings()
        loaded = getattr(self.controller, "settings", None)
        if isinstance(loaded, AppSettings) and (
            self._reading_pack_identity(loaded)
            != self._reading_pack_identity(runtime_settings)
            or loaded.live_sequence_mode != runtime_settings.live_sequence_mode
            or restart_required_setting_changes(loaded, runtime_settings)
        ):
            return self.session_owner.start(generation, settings=runtime_settings)
        return self.session_owner.start(generation)

    def _initial_start_finished(
        self, ready: bool | None, error: Exception | None
    ) -> None:
        generation = self._initial_start_generation
        self._initial_start_generation = None
        if not self._lifecycle_is_current(generation):
            return
        start_live = self._start_live_after_initial_start
        self._start_live_after_initial_start = False
        settings = self._initial_start_settings
        self._initial_start_settings = None
        sequence_reason = self._initial_start_sequence_reason
        self._initial_start_sequence_reason = None
        if ready and error is None and settings is not None:
            self._retain_preparation_reading(settings, sequence_reason=sequence_reason)
        self._finish_controller_lifecycle()
        if error is not None:
            if _window_recovery_hint(error) is not None:
                self._reading_window_retry_settings = settings
                self.report_controller_error(error)
            else:
                self.last_controller_error = f"Unable to initialize controller: {error}"
                self.show_error(self.last_controller_error)
            ready = False
        if not ready and not self.last_controller_error:
            self.last_controller_error = "Unable to initialize reading."
        if not ready and settings is not None and self._reading_window_hint is None:
            self._set_reading_status(
                self.last_controller_error or "Unable to initialize reading."
            )
        self.signals.ready_changed.emit(ready)
        if ready:
            if settings is not None and not start_live:
                self._set_reading_status("Reading is ready. Select Start reading.")
            if self.hotkey_listener is None:
                self.schedule_hotkeys()
            if start_live and not self.controller.is_live_running:
                self.toggle_live(window_checked=True)

    def schedule_hotkeys(self) -> None:
        QTimer.singleShot(250, self, self._start_hotkeys_safely)

    def _start_hotkeys_safely(self) -> None:
        if self._shutting_down:
            return
        try:
            self.start_hotkeys()
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            self.show_error(f"Unable to register hotkeys: {error}")
        else:
            self._apply_runtime_control_state(self._runtime_control_state())

    def start_hotkeys(self) -> None:
        read_hotkey = get_hotkey(self.settings)
        live_hotkey = get_live_hotkey(self.settings)
        validate_hotkey_assignments(
            {
                "Read once": read_hotkey,
                "Live reading": live_hotkey,
            }
        )
        assignments = {
            read_hotkey: self.signals.read_requested.emit,
            live_hotkey: self.signals.live_requested.emit,
        }
        labels = (hotkey_display_text(read_hotkey), hotkey_display_text(live_hotkey))
        previous = self.hotkey_listener
        if sys.platform == "darwin":
            if self._in_hotkey_editor(self.application.focusWidget()):
                self._hotkeys_waiting_for_editor = True
                return
            if previous is not None:
                previous.replace(assignments)
                self._shortcut_labels = labels
                return
            listener = MacOSHotkeys(assignments, on_error=self.show_error)
        else:
            listener = keyboard.GlobalHotKeys(assignments)
        try:
            listener.start()
        except BaseException as error:
            attempt_cleanup(
                listener.stop,
                description="Hotkey listener cleanup",
                primary_error=error,
            )
            raise
        self.hotkey_listener = listener
        self._shortcut_labels = labels
        if previous is not None:
            previous.stop()

    @staticmethod
    def _in_hotkey_editor(widget: QWidget | None) -> bool:
        while widget is not None:
            if isinstance(widget, HotkeyRecorder):
                return True
            widget = widget.parentWidget()
        return False

    def _hotkey_editor_focus_changed(
        self, old: QWidget | None, focused: QWidget | None
    ) -> None:
        if self._shutting_down:
            return
        editing = self._in_hotkey_editor(focused)
        if editing == self._in_hotkey_editor(old):
            return
        if editing and self.hotkey_listener is not None:
            # Exclusive global registrations otherwise swallow the keys being recorded.
            self.hotkey_listener.replace({})
            self._shortcut_labels = ("", "")
            self._hotkeys_waiting_for_editor = True
        elif not editing and self._hotkeys_waiting_for_editor:
            self._hotkeys_waiting_for_editor = False
            self._start_hotkeys_safely()

    def read_once(self) -> None:
        requested_at = monotonic()
        if (
            QApplication.activeModalWidget() is not None
            or not self._runtime_control_state().can_read
        ):
            return
        if not self._audio_runtime_available():
            return
        self.session_timings.begin_reading(requested_at)
        self.voice_auditions.suspend()
        self._resume_preparation_reading()
        if self._runtime_control_state().indexed_current:
            self.controller.read_indexed_current_dialogue()
        else:
            self.controller.read_once()
        self._apply_controller_action_state()

    def _toggle_presented_reading(self) -> bool:
        if self._presented_runtime_state.transition == "stopping":
            return False
        if self._presented_runtime_state.active:
            self._request_stop_reading()
            return False
        return self.toggle_live(
            reveal_game=self.dashboard.focus_game_on_start.isChecked()
        )

    def toggle_speech_pause(self) -> None:
        presented = self._presented_runtime_state
        state = self._runtime_control_state()
        if (
            QApplication.activeModalWidget() is not None
            or not presented.can_pause
            or not state.can_pause
            or presented.output_interrupted != state.output_interrupted
        ):
            return
        if state.output_interrupted:
            self.voice_auditions.suspend()
        self.set_speech_paused(self.controller.toggle_speech_pause())

    def toggle_live(
        self,
        *,
        window_checked: bool = False,
        from_ocr: bool = False,
        reveal_game: bool = False,
    ) -> bool:
        if self._shutting_down:
            return False
        state = self._runtime_control_state()
        if state.transition == "stopping":
            return False
        if state.active or state.transition == "starting":
            self._request_stop_reading()
            return False
        if self._controller_busy or self.narrator_dialog is not None:
            return False
        if QApplication.activeModalWidget() is not None:
            self.set_status("Close the dialog before reading")
            return False
        if self._capture_setup_pending and not self.settings.onboarding_completed:
            self.prepare_reading(start_live=True)
            return False
        if not state.can_toggle_live:
            return False
        if not window_checked:
            self.session_timings.begin_reading(monotonic())
        pending = self._reading_window_retry_settings
        if state.can_initialize and not (
            self._controller_ready and pending == self.controller.settings
        ):
            self.prepare_reading(
                start_live=True, reading_settings=pending, reveal_game=reveal_game
            )
            return False
        if not self._audio_runtime_available():
            return False
        if not window_checked and not self._reading_window_available(
            self.controller.settings
        ):
            return False
        if reveal_game:
            self._reveal_reading_window(self.controller.settings)
        if from_ocr:
            return self._start_live_from_ocr()
        return self._start_live_with_available_scope()

    def _reveal_reading_window(self, settings: AppSettings) -> None:
        if sys.platform != "darwin" or settings.capture_mode != "window":
            return
        target = self.controller.capture_target
        if not isinstance(target, WindowCaptureTarget) or (
            target.window_title.casefold()
            != (settings.game_window_title or "").strip().casefold()
        ):
            target = self.controller.window_capture_target(settings.game_window_title)
        if not isinstance(target, WindowCaptureTarget):
            self.dashboard.show_manual_focus_hint()
            return
        self._cancel_focus_handoff()
        self._focus_handoff_cancel = Event()
        self.focus_handoff_runner.start(
            target.reveal_for_reading, cancel=self._focus_handoff_cancel.is_set
        )

    def _cancel_focus_handoff(self) -> None:
        self._focus_handoff_cancel.set()
        self.focus_handoff_runner.cancel()

    def _finish_focus_handoff(self, revealed: object, error: Exception | None) -> None:
        if error or not revealed:
            self.dashboard.show_manual_focus_hint()
        record_diagnostic_event(
            "runtime",
            "reading-focus-handoff",
            outcome="requested" if revealed else "skipped",
        )

    def choose_sequence_position(self) -> bool:
        options = self.controller.live_sequence_anchor_options()
        if not options:
            self.set_status(
                "Story position is unavailable: configure a sequence-first manual pack"
            )
            return False
        labels = [label for label, _event_id in options]
        sequence_status = self.controller.get_live_sequence_status()
        current_event_id = getattr(sequence_status, "event_id", None)
        current_index = next(
            (
                index
                for index, (_label, event_id) in enumerate(options)
                if event_id == current_event_id
            ),
            0,
        )
        selected, accepted = QInputDialog.getItem(
            self.dashboard,
            "Choose story line",
            "Choose the line on screen. Reading will continue from that position.",
            labels,
            current_index,
            False,
        )
        if not accepted:
            return False
        event_id = dict(options)[selected]
        return self.controller.resync_live_sequence(event_id)

    def choose_expected_sequence_event(self) -> bool:
        options = self.controller.live_sequence_expected_options()
        if not options:
            self.set_status(
                "No expected story candidate is currently available; use resync if "
                "the game moved outside the bounded path"
            )
            return False
        if len(options) == 1:
            return self.controller.select_expected_live_sequence_event(options[0][1])
        labels = [label for label, _event_id in options]
        selected, accepted = QInputDialog.getItem(
            self.compact_controller
            if self.compact_controller.isVisible()
            else self.dashboard,
            "Which line is on screen?",
            "Choose the line currently visible in the game. Only nearby story "
            "lines are offered.",
            labels,
            0,
            False,
        )
        if not accepted:
            return False
        return self.controller.select_expected_live_sequence_event(
            dict(options)[selected]
        )

    def set_sequence_status(self, status: LiveSequenceStatus) -> None:
        self.dashboard.set_sequence_status(status)
        self.compact_controller.set_sequence_status(status)
        manual = bool(
            is_live_sequence_audio_mode(getattr(status, "mode", "off"))
            and getattr(status, "state", "unavailable") != "unavailable"
        )
        candidate_count = int(getattr(status, "expected_candidate_count", 0))
        self.sequence_resync_action.setVisible(manual)
        self.sequence_expected_action.setVisible(manual)
        controls_available = (
            self._controller_ready
            and not self._controller_busy
            and not self._shutting_down
            and self.narrator_dialog is None
        )
        self.sequence_expected_action.setEnabled(
            candidate_count > 0 and controls_available
        )
        self.sequence_expected_action.setText(
            "Use expected next line"
            if candidate_count == 1
            else (
                f"Choose among {candidate_count} expected lines..."
                if candidate_count > 1
                else "No expected next line"
            )
        )

    def _toggle_controller_live(self) -> bool:
        self.voice_auditions.suspend()
        self._resume_preparation_reading()
        running = self.controller.toggle_live()
        if running:
            self.compact_controller.reset_session(preserve_sequence=True)
        self.signals.live_changed.emit(running)
        return running

    def _start_live_from_ocr(self, *, new_session: bool = False) -> bool:
        self.voice_auditions.suspend()
        self._resume_preparation_reading()
        running = bool(self.controller.start_live_from_ocr())
        if running and new_session:
            self.compact_controller.reset_session(preserve_sequence=True)
        self.signals.live_changed.emit(running)
        self.set_status(
            "Reading visible dialogue. Prepared recordings remain available "
            "for later matching lines."
            if running
            else "Live reading could not start from the visible dialogue."
        )
        return running

    def _start_live_with_available_scope(
        self, *, allow_scope_bootstrap: bool = True
    ) -> bool:
        unresolved = getattr(self.controller, "unresolved_live_speakers", None)
        result = unresolved() if callable(unresolved) else ()
        if result is None:
            self.signals.live_changed.emit(False)
            if allow_scope_bootstrap:
                self._identify_live_scope_then_start()
            else:
                message = (
                    "Current line not found. Keep the line visible and try Start again."
                )
                self.compact_controller.set_warning(message)
                self.set_status(message)
            return False
        return self._toggle_controller_live()

    def _identify_live_scope_then_start(self) -> bool:
        if self.live_scope_runner.active or self._live_scope_generation is not None:
            self.set_status(FINDING_CHAPTER)
            return False
        identify = getattr(self.controller, "identify_live_scope", None)
        if not callable(identify):
            message = (
                "Story identification is unavailable. Open Reading to check readiness."
            )
            self.compact_controller.set_warning(message)
            self.set_status(message)
            return False
        self.voice_auditions.suspend()
        self._live_scope_generation = self._lifecycle_generation
        self._live_scope_cancellation = Event()
        self._live_scope_target = self.controller.capture_target
        self._live_scope_settings = self.controller.settings
        self._live_scope_observation_serial = self.controller.observation_serial
        self._live_scope_window = (
            getattr(self._live_scope_target, "last_window", None)
            if self.controller.settings.capture_mode != "screen"
            else None
        )
        self.set_status(FINDING_CHAPTER)
        self.live_scope_runner.start(
            identify, cancellation=self._live_scope_cancellation
        )
        self._apply_controller_action_state()
        return False

    def _cancel_live_scope(self) -> None:
        pending = self._live_scope_generation is not None
        if self._live_scope_cancellation is not None:
            self._live_scope_cancellation.set()
        self._live_scope_cancellation = None
        self._live_scope_generation = None
        self._live_scope_target = None
        self._live_scope_settings = None
        self._live_scope_observation_serial = None
        self._live_scope_window = None
        self.live_scope_focus_timer.stop()
        if pending or self.live_scope_runner.active:
            self.live_scope_runner.cancel()

    def _wait_for_live_scope_focus(self) -> None:
        self.set_status(WAITING_FOR_WINDOW)
        self.live_scope_focus_timer.start()
        self._apply_controller_action_state()

    def _live_scope_request_refusal(self) -> str | None:
        if (
            self._live_scope_cancellation is None
            or self._live_scope_cancellation.is_set()
            or self.controller.observation_serial != self._live_scope_observation_serial
        ):
            return "cancelled"
        if (
            self.controller.capture_target is not self._live_scope_target
            or self.controller.settings is not self._live_scope_settings
            or (
                self._live_scope_window is not None
                and getattr(self._live_scope_target, "last_window", None)
                != self._live_scope_window
            )
        ):
            return "target-changed"
        return None

    def _retry_live_scope_when_focused(self) -> None:
        if not self._lifecycle_is_current(self._live_scope_generation):
            self._cancel_live_scope()
            self._apply_controller_action_state()
            return
        refusal = self._live_scope_request_refusal()
        if refusal is not None:
            self.controller.live_scope_identification_failure = refusal
            self._live_scope_finished(False, None)
            return
        try:
            focused = (
                self.controller.settings.capture_mode == "screen"
                or self.controller._is_game_focused()
            )
            refusal = self._live_scope_request_refusal()
            if refusal is not None:
                self.controller.live_scope_identification_failure = refusal
                self._live_scope_finished(False, None)
                return
            if self.controller.settings.capture_mode != "screen":
                self._live_scope_window = getattr(
                    self._live_scope_target, "last_window", None
                )
        except Exception as error:
            self._live_scope_finished(None, error)
            return
        if not focused:
            self.live_scope_focus_timer.start()
            return
        self.set_status(FINDING_CHAPTER)
        self.live_scope_runner.start(
            self.controller.identify_live_scope,
            cancellation=self._live_scope_cancellation,
        )

    def _live_scope_finished(
        self, identified: bool | None, error: Exception | None
    ) -> None:
        generation = self._live_scope_generation
        if not self._lifecycle_is_current(generation):
            self._cancel_live_scope()
            self._apply_controller_action_state()
            return
        failure = getattr(self.controller, "live_scope_identification_failure", None)
        if error is None and identified is True:
            refusal = self._live_scope_request_refusal()
            if refusal is not None:
                identified, failure = False, refusal
            elif self.controller.settings.capture_mode != "screen":
                try:
                    focused = self.controller._is_game_focused()
                    refusal = self._live_scope_request_refusal()
                    if refusal is not None:
                        identified, failure = False, refusal
                    elif not focused:
                        identified, failure = False, "focus-lost"
                        record_diagnostic_event(
                            "runtime",
                            "live-scope-bootstrap",
                            outcome="focus-lost",
                            phase="before-start",
                        )
                except Exception as focus_error:
                    error = focus_error
        if error is None and failure in {"focus-wait", "focus-lost"}:
            self._wait_for_live_scope_focus()
            return
        self._cancel_live_scope()
        self._apply_controller_action_state()
        if error is not None:
            self.show_error(f"Unable to identify the current story chapter: {error}")
            self.signals.live_changed.emit(False)
            return
        if identified is not True:
            self._report_live_scope_failure(failure)
            return
        self._start_live_with_available_scope(allow_scope_bootstrap=False)

    def _report_live_scope_failure(self, failure: object) -> None:
        match_result = getattr(
            self.controller,
            "live_scope_identification_match_result",
            None,
        )
        if match_result:
            details = getattr(
                self.controller,
                "live_scope_identification_diagnostics",
                {},
            )
            details = dict(details) if isinstance(details, dict) else {}
            details["match_result"] = match_result
            self.support_log.add(
                "live-scope",
                f"Initial story matcher result: {match_result}",
                **details,
                **collect_active_content_identity(self.settings),
            )
        if failure == "no-dialog-text":
            message = (
                "Live reading could not start: no dialog text was recognized "
                "in the dialogue area"
            )
        elif failure == "ocr-uncertain":
            message = (
                "Live reading could not start: dialogue text or speaker name "
                "was not recognized confidently. Wait for the full dialogue "
                "or check the capture area."
            )
        elif failure == "capture-target-unavailable":
            message = (
                "Live reading could not start: check the screen capture source in Settings"
                if self.settings.capture_mode == "screen"
                else "Open or restore the selected game window, then press Start reading again."
            )
        elif failure == "target-changed":
            message = "Live reading cancelled: the selected capture source changed"
        elif failure == "cancelled":
            message = "Live reading start cancelled"
        elif failure == "story-line-no-match":
            message = (
                "The visible dialogue does not match the prepared story at this point."
            )
            self._offer_story_match_recovery(message)
            return
        else:
            message = (
                "Live reading could not start: keep a complete dialog line "
                "visible and try again"
            )
        if failure not in ("cancelled", "target-changed"):
            self.compact_controller.set_warning(
                {
                    "no-dialog-text": "No dialogue found. Keep a full line visible and try Start again.",
                    "ocr-uncertain": "The line is hard to read. Wait for the full dialogue or check its area in Reading.",
                    "capture-target-unavailable": (
                        "Capture is unavailable. Open Reading to check the capture source."
                    ),
                }.get(
                    failure if isinstance(failure, str) else "",
                    "Current line not found. Keep the line visible and try Start again.",
                )
            )
        self.set_status(message)
        self.signals.live_changed.emit(False)

    def _offer_story_match_recovery(self, message: str) -> bool:
        generation = self._lifecycle_generation
        self.show_dashboard()
        self.dashboard.show_reading()
        can_read_visible_dialogue = self.controller.can_start_live_from_ocr()
        prompt, continue_button, stories_button, _cancel_button = (
            build_story_match_recovery_prompt(
                message,
                self.dashboard,
                can_read_visible_dialogue=can_read_visible_dialogue,
            )
        )
        cancelled = False

        def reading_changed(_running: bool) -> None:
            nonlocal cancelled
            cancelled = True
            prompt.reject()

        self.signals.live_changed.connect(reading_changed)
        try:
            prompt.exec()
            clicked = prompt.clickedButton()
        finally:
            self.signals.live_changed.disconnect(reading_changed)
            prompt.deleteLater()
        if cancelled or not self._lifecycle_is_current(generation):
            return False
        if clicked is continue_button:
            if not can_read_visible_dialogue:
                return self._identify_live_scope_then_start()
            return self._start_live_from_ocr(new_session=True)
        if clicked is stories_button:
            self.dashboard.show_stories()
            self.set_status(
                "Stories is open: select and prepare the story currently shown in "
                "the game, then return to Reading and start again."
            )
        else:
            self.set_status(
                "Live reading remains stopped: current story line was not matched."
            )
        self.signals.live_changed.emit(False)
        return False

    def emergency_stop(self) -> None:
        self._cancel_focus_handoff()
        self._cancel_live_stop_continuation()
        self._start_live_after_initial_start = False
        self._onboarding_start_live = False
        self.resume_live_after_unknown_mapping = False
        self._configuration_after_apply = None
        if self.unknown_speaker_prompt is not None:
            self.unknown_speaker_prompt.close()
        if self.narrator_dialog is not None:
            self._resume_live_after_narrator = False
            self.narrator_dialog.reject()
        self._cancel_live_scope()
        self.controller.emergency_stop()
        self.signals.live_changed.emit(False)
        self.signals.speech_paused_changed.emit(False)

    def _request_stop_reading(self) -> None:
        self._cancel_focus_handoff()
        self._cancel_live_stop_continuation()
        self._start_live_after_initial_start = False
        self._onboarding_start_live = False
        self.resume_live_after_unknown_mapping = False
        self._configuration_after_apply = None
        if self.unknown_speaker_prompt is not None:
            self.unknown_speaker_prompt.close()
        if self.narrator_dialog is not None:
            self._resume_live_after_narrator = False
            self.narrator_dialog.reject()
        self._cancel_live_scope()
        reader = self.controller.live_reader
        if reader is not None:
            reader.request_emergency_stop()
        self._live_stop_generation = self._lifecycle_generation
        self._live_stop_continuation = None
        self._live_stop_wait_for_speech = True
        self._modal_stop_pending = True
        self.signals.live_changed.emit(False)
        self.signals.speech_paused_changed.emit(False)
        self.live_stop_runner.start(
            self.session_owner.run,
            self._lifecycle_generation,
            lambda _cancellation: self._stop_reader_and_wait(reader),
            False,
        )
        self._apply_controller_action_state()

    def _stop_reader_and_wait(self, reader: LiveDialogReader | None) -> bool:
        started = perf_counter()
        outcome = "failed"
        try:
            self.controller.emergency_stop()
            outcome = "complete"
        finally:
            record_background_operation(
                "live-stop-interrupt", (perf_counter() - started) * 1000, outcome
            )
        if reader is not None:
            started = perf_counter()
            outcome = "failed"
            try:
                if callable(getattr(type(self.controller), "wait_for_reading", None)):
                    self.controller.wait_for_reading(timeout_seconds=5.0)
                else:
                    reader.wait(timeout_seconds=5.0)
                outcome = "complete"
            finally:
                record_background_operation(
                    "live-stop-quiescence", (perf_counter() - started) * 1000, outcome
                )
        return True

    def _pick_settings_area(
        self, dialog: SettingsDialog, selection: AreaSelection
    ) -> None:
        if (
            self._calibration_capture_pending
            or self.calibration_overlay is not None
            or self._controller_busy
        ):
            dialog._show_validation_message(
                "Finish the current operation before selecting an area."
            )
            QTimer.singleShot(
                0, self, lambda: self._edit_settings(dialog, areas=dialog.area_edits)
            )
            return
        self._settings_area_dialog = dialog
        self._begin_calibration(
            selection == AreaSelection.STORY, dialog.capture_mode.currentData()
        )

    def calibrate_story_area(self) -> None:
        self.calibrate(story_area=True)

    def _set_story_reading(self, enabled: bool) -> None:
        if (
            enabled == self.settings.discover_text_layouts
            or not self.story_reading_action.isEnabled()
            or self._calibration_capture_pending
            or self.calibration_overlay is not None
        ):
            self._sync_story_reading_controls(self.calibrate_action.isEnabled())
            return
        candidate = self.settings.updated(discover_text_layouts=enabled)
        try:
            self._save_settings_candidate(candidate)
        except (OSError, ValueError) as error:
            self._sync_story_reading_controls(self.calibrate_action.isEnabled())
            self.show_error(f"Unable to save the story reading setting: {error}")
            return
        self.settings = candidate
        self._sync_active_profile()
        self._start_configuration_apply(
            candidate, progress_status=None, success_status=None
        )

    def _sync_story_reading_controls(self, available: bool) -> None:
        enabled = self.settings.discover_text_layouts
        self.story_reading_action.setChecked(enabled)
        self.story_reading_action.setEnabled(available)
        self.story_area_action.setEnabled(available and enabled)
        if self.diagnostics_dialog is not None:
            self.diagnostics_dialog.set_story_reading_enabled(enabled)
            self.diagnostics_dialog.set_capture_controls_available(available)
        if self.readiness_dialog is not None:
            self.readiness_dialog.set_story_reading_enabled(enabled)

    def calibrate(self, *, story_area: bool = False) -> None:
        if story_area and not self.settings.discover_text_layouts:
            return
        if self._calibration_capture_pending:
            return
        if self.calibration_overlay is not None:
            self.set_status("Calibration is already open; finish or cancel it first")
            return
        if self._controller_busy or self._shutting_down:
            self.set_status("Controller reconfiguration is already in progress")
            return
        if self.live_stop_runner.active:
            self.set_status("Live capture is already stopping; please wait")
            return
        if self.controller.is_live_running is True:
            if self.diagnostics_dialog is not None:
                self.diagnostics_dialog.set_calibration_pending(True)
            started = self._stop_live_then(
                (self.calibrate_story_area if story_area else self.calibrate),
                "Stopping reading before capture calibration...",
                wait_for_speech=False,
            )
            if not started and self.diagnostics_dialog is not None:
                self.diagnostics_dialog.set_calibration_pending(False)
            return
        self._begin_calibration(story_area, self.settings.capture_mode)

    def _begin_calibration(self, story_area: bool, capture_mode: str) -> None:
        self._calibrating_story_area = story_area
        self._calibration_story_binding = (
            self._story_area_binding() if story_area else None
        )
        self._calibration_capture_pending = True
        self._cancel_diagnostics_refresh()
        self._calibration_visibility = (
            CaptureWindowVisibility(
                self, may_restore=lambda _window: not self._shutting_down
            )
            if capture_mode == "screen"
            else None
        )
        self.set_status(
            "Capturing screen for calibration..."
            if capture_mode == "screen"
            else "Capturing game window for calibration..."
        )
        visibility = self._calibration_visibility
        cancelled = self._calibration_cancelled = Event()
        QTimer.singleShot(
            200 if visibility is not None else 0,
            self,
            lambda: self._start_calibration_capture(visibility, cancelled),
        )

    def _start_calibration_capture(
        self, visibility: CaptureWindowVisibility | None, cancelled: Event
    ) -> None:
        if (
            cancelled.is_set()
            or self._shutting_down
            or not self._calibration_capture_pending
            or self._calibration_visibility is not visibility
        ):
            return
        capture = self._capture_calibration_background
        dialog = self._settings_area_dialog
        if dialog is not None:
            target = None
            if dialog.capture_mode.currentData() == "window":
                title = dialog.game_window.selected_text()
                try:
                    selected = dialog.game_window.selected_window()
                    if selected is not None:
                        target = WindowCaptureTarget(title)
                        target.bind_window(selected)
                    else:
                        target = self.controller.window_capture_target(title)
                except WindowCaptureError as error:
                    self._calibration_capture_finished(None, error)
                    return
            capture = partial(capture_calibration_preview, target)
        self.calibration_capture_runner.start(
            lambda: (
                capture(cancel=cancelled)
                if (
                    not self._shutting_down
                    and self._calibration_capture_pending
                    and not cancelled.is_set()
                    and (visibility is None or not visibility.finished.is_set())
                )
                else None
            )
        )

    def _capture_calibration_background(
        self, *, cancel: Event
    ) -> tuple[WindowGeometry | None, Image.Image]:
        return capture_calibration_preview(
            self.controller.capture_target, cancel=cancel
        )

    def _calibration_capture_finished(
        self,
        result: tuple[WindowGeometry | None, Image.Image] | None,
        error: Exception | None,
    ) -> None:
        self._calibration_capture_pending = False
        if self._shutting_down:
            return
        if error is not None or result is None:
            self._calibration_error(error)
            return
        self._open_calibration_overlay(*result)

    def _calibration_error(self, error: Exception | None) -> None:
        message = (
            f"Unable to capture a calibration preview: {error or 'no image returned'}"
        )
        if self._settings_area_dialog is not None:
            self._settings_area_dialog._show_validation_message(message)
        self.restore_control_window()
        self.show_error(message)

    def _open_calibration_overlay(
        self, geometry: WindowGeometry | None, background: Image.Image
    ) -> None:
        try:
            dialog = self._settings_area_dialog
            story_area = self._calibrating_story_area
            save: Callable[[DialogRegion], None]
            if dialog is not None:
                dialogue, story = dialog.capture_areas()
                selection = (
                    AreaSelection.STORY if story_area else AreaSelection.DIALOGUE
                )
                save = partial(dialog.select_draft_region, selection)
            else:
                try:
                    dialogue = self.controller._capture_region()
                except CaptureRegionNeedsCalibration:
                    if story_area:
                        raise
                    dialogue = default_dialog_region
                story = None
                save = self._save_calibration_region
                if story_area:
                    binding = self._calibration_story_binding
                    if binding is None or binding != self._story_area_binding():
                        raise ValueError(
                            "The selected game changed. Open story area setup again"
                        )
                    story = self.controller._story_region()
                    save = partial(self._save_story_area, binding=binding)
            if story_area:
                overlay = show_calibration_overlay(
                    geometry,
                    background=background,
                    save_region=save,
                    capture_region=story or dialogue,
                    story_dialogue_region=dialogue,
                    story_recognizer=self.controller.preview_story_area,
                    model_setup=self.model_setup,
                )
            else:
                overlay = show_calibration_overlay(
                    geometry,
                    background=background,
                    save_region=save,
                    capture_region=dialogue or default_dialog_region,
                )
        except Exception as error:
            self._calibration_error(error)
            return
        self.calibration_overlay = overlay
        overlay.closed.connect(
            lambda closed_overlay=overlay: self._calibration_overlay_closed(
                closed_overlay
            )
        )
        overlay.save_failed.connect(self.set_status)
        area = "story" if overlay.story_dialogue_region is not None else "dialogue"
        self.set_status(f"Select the {area} area, then save or cancel calibration.")

    def _calibration_overlay_closed(self, overlay: DialogRegionOverlay) -> None:
        is_current = self.calibration_overlay is overlay
        if is_current:
            self.calibration_overlay = None
        overlay.deleteLater()
        if is_current and not self._shutting_down:
            if overlay.saved_region is None:
                message = overlay.save_error or "Calibration cancelled"
            elif self._settings_area_dialog is not None:
                message = "Area selected. Save Settings to keep it."
            elif overlay.story_dialogue_region is None:
                message = "Dialogue area saved"
            else:
                message = "Story area saved"
            self.set_status(message)
            saved_to_runtime = (
                overlay.saved_region is not None and self._settings_area_dialog is None
            )
            self.restore_control_window()
            if (
                saved_to_runtime
                and self.readiness_dialog is not None
                and self.readiness_dialog.isVisible()
            ):
                self.readiness_dialog.update_settings(self._readiness_settings())

    def _cancel_calibration(self) -> None:
        self._calibration_cancelled.set()
        self._calibration_capture_pending = False
        self.calibration_capture_runner.cancel()
        self.controller._close_capture_source()
        if self.calibration_overlay is not None:
            self.calibration_overlay.close()
        if self._calibration_visibility is not None:
            self._calibration_visibility.restore()
            self._calibration_visibility = None

    def _save_calibration_region(self, region: DialogRegion) -> None:
        if (
            self._capture_setup_pending
            and self.settings.capture_mode == "screen"
            and not self.settings.onboarding_completed
        ):
            candidate = self.settings.updated(onboarding_completed=True)
            self._save_settings_candidate(candidate, dialog_region=region)
            self.settings = candidate
            self._capture_setup_pending = False
            self.dashboard.set_configuration(self._runtime_settings())
            self._apply_controller_action_state()
            return
        profile_id = self.settings.active_profile_id
        profile = self.profile_store.get(profile_id) if profile_id else None
        if profile is not None:
            self.profile_store.update_region(profile.id, region)
        else:
            save_dialog_region(region, get_dialog_region_file())

    def _story_area_binding(self) -> tuple[str | None, str, str | None]:
        return (
            self.settings.active_profile_id,
            self.settings.capture_mode,
            self.settings.game_window_title,
        )

    def _save_story_area(
        self, region: DialogRegion, binding: tuple[str | None, str, str | None]
    ) -> None:
        if binding != self._story_area_binding():
            raise ValueError("The selected game changed. Open story area setup again")
        if not region.contains(self.controller._capture_region()):
            raise ValueError("The story area must include the entire dialogue region")
        profile_id = self.settings.active_profile_id
        if profile_id is not None:
            if self.profile_store.get(profile_id) is None:
                raise ValueError(
                    "The game profile is no longer available. Select a game again"
                )
            self.profile_store.update_story_region(profile_id, region)
        else:
            save_story_region(
                region,
                get_dialog_region_file(),
                capture_mode=self.settings.capture_mode,
                game_window_title=self.settings.game_window_title,
            )

    def restore_control_window(self) -> None:
        visibility = self._calibration_visibility
        self._calibration_visibility = None
        if visibility is not None:
            visibility.restore()
        settings_dialog = self._settings_area_dialog
        if settings_dialog is not None:
            self._settings_area_dialog = None
            if not self._shutting_down:
                button = (
                    settings_dialog.story_area_button
                    if self._calibrating_story_area
                    else settings_dialog.dialogue_area_button
                )
                button.setFocus(Qt.FocusReason.OtherFocusReason)
                QTimer.singleShot(
                    0,
                    self,
                    lambda: self._edit_settings(
                        settings_dialog, areas=settings_dialog.area_edits
                    ),
                )
        dialog = self.diagnostics_dialog
        if dialog is not None and isValid(dialog) and dialog.isVisible():
            dialog.request_refresh()

    def open_diagnostics(self) -> None:
        if self.diagnostics_dialog is None:
            self.diagnostics_dialog = DiagnosticsDialog()
            self.diagnostics_dialog.refresh_requested.connect(self.refresh_diagnostics)
            self.diagnostics_dialog.calibration_requested.connect(self.calibrate)
            self.diagnostics_dialog.story_area_requested.connect(
                self.calibrate_story_area
            )
            self.diagnostics_dialog.story_reading_changed.connect(
                self._set_story_reading
            )
            self.diagnostics_dialog.remediation_requested.connect(
                self._run_diagnostics_remediation
            )
            self.diagnostics_dialog.closed.connect(
                lambda dialog=self.diagnostics_dialog: self._diagnostics_closed(dialog)
            )
        self._sync_story_reading_controls(self.calibrate_action.isEnabled())
        if self.diagnostics_dialog.refresh_in_flight:
            return
        snapshot = self.controller.get_latest_diagnostic()
        if snapshot is not None:
            self.diagnostics_dialog.set_snapshot(snapshot)
        warnings = macos_permission_warnings()
        self.diagnostics_dialog.set_permission_warnings(
            warnings,
            remediation=("macos-permissions", "Open macOS permissions")
            if warnings
            else None,
        )
        self.diagnostics_dialog.show()
        self.diagnostics_dialog.raise_()
        self.diagnostics_dialog.activateWindow()

    def refresh_diagnostics(self) -> None:
        self._cancel_diagnostics_refresh()
        permission_status = get_macos_permission_status()
        if permission_status["screen_capture"] is False:
            self.signals.diagnostics_failed.emit(
                "Screen Recording permission is missing. Open System Settings -> "
                "Privacy & Security -> Screen & System Audio Recording, allow the "
                "terminal or VNTTS, then quit and reopen it."
            )
            return

        screen_mode = self.settings.capture_mode == "screen"
        if screen_mode and self.diagnostics_dialog is not None:
            self.diagnostics_dialog.conceal_for_capture()

        generation = self.diagnostics_refresh_generation
        QTimer.singleShot(
            200 if screen_mode else 0,
            self,
            lambda: self._capture_diagnostic_snapshot(generation),
        )

    def _capture_diagnostic_snapshot(self, generation: int) -> None:
        if self._shutting_down or not self._diagnostics_refresh_is_current(generation):
            return
        self.diagnostics_refresh_runner.start(
            self.controller.inspect_current_dialog,
            notify=False,
            publish=False,
        )

    def _diagnostics_closed(self, dialog: DiagnosticsDialog) -> None:
        if self.diagnostics_dialog is dialog:
            self._cancel_diagnostics_refresh()

    def _cancel_diagnostics_refresh(self) -> None:
        self.diagnostics_refresh_generation += 1
        if (
            self.diagnostics_refresh_runner.active
            and self.controller.is_live_running is not True
        ):
            self.controller._close_capture_source()
        self.diagnostics_refresh_runner.cancel()

    def _diagnostics_refresh_is_current(self, generation: int) -> bool:
        return bool(
            generation == self.diagnostics_refresh_generation
            and self.diagnostics_dialog is not None
            and self.diagnostics_dialog.refresh_in_flight
        )

    def _diagnostics_refresh_finished(
        self, snapshot: DiagnosticSnapshot | None, error: Exception | None
    ) -> None:
        if not self._diagnostics_refresh_is_current(
            self.diagnostics_refresh_generation
        ):
            return
        if error is not None:
            self.set_diagnostics_error(diagnostic_error_guidance(error))
        elif snapshot is None:
            self.set_diagnostics_error("Diagnostic capture returned no result")
        else:
            self.update_diagnostics_snapshot(
                self.controller.commit_diagnostic_snapshot(snapshot), manual=True
            )

    def update_diagnostics_snapshot(
        self, snapshot: DiagnosticSnapshot, *, manual: bool = False
    ) -> None:
        self.dashboard.set_diagnostic(snapshot)
        if self.diagnostics_dialog is not None and (
            manual or not self.diagnostics_dialog.refresh_in_flight
        ):
            self.diagnostics_dialog.set_snapshot(snapshot)

    def set_diagnostics_error(self, message: str) -> None:
        logging.getLogger(__name__).warning("Live diagnostics: %s", message)
        if self.diagnostics_dialog is not None:
            self.diagnostics_dialog.set_warning(
                message,
                remediation=diagnostic_remediation(message),
            )

    def _run_diagnostics_remediation(self, remediation: str) -> None:
        if remediation == "story-area":
            self.calibrate_story_area()
        elif remediation == "macos-permissions":
            self.open_macos_permissions()
        elif remediation == "settings":
            self.open_settings()

    def run_onboarding(
        self,
        *,
        reading_settings: AppSettings | None = None,
        start_live: bool = False,
    ) -> None:
        if self._controller_busy or self._shutting_down or self.live_stop_runner.active:
            self.set_status(
                "Reading controls are updating. Try setup again when ready."
            )
            return
        if self.narrator_dialog is not None:
            self.dashboard.show_voices()
            return
        if self.onboarding_wizard is not None:
            if start_live or (
                reading_settings is not None
                and self._onboarding_reading_settings != reading_settings
            ):
                self._set_reading_status(
                    "Finish or cancel the open Reading setup, then select Read for this story."
                )
            self.onboarding_wizard.show()
            self.onboarding_wizard.raise_()
            self.onboarding_wizard.activateWindow()
            return

        try:
            dialogue_region = self.controller._capture_region()
            story_region = self.controller._story_region()
        except CaptureRegionNeedsCalibration:
            dialogue_region = None
            story_region = None
        reading = reading_settings or self._runtime_settings()
        wizard = OnboardingWizard(
            self.settings,
            model_setup=self.model_setup,
            needs_live_speech=not reading.story_index
            or reading.audio_source_policy == "live-tts-only",
            remembered_game_content=remembered_game_content(
                self._settings_path, self.settings
            ),
            remembered_capture_areas=remembered_capture_areas(
                self.settings,
                dialogue_region if self.settings.onboarding_completed else None,
                story_region,
            ),
            capture_target_factory=(
                self.controller.window_capture_target
                if isinstance(self.controller, AppController)
                else WindowCaptureTarget
            ),
            initial_window=self._configured_game_window(),
            reading_setup=True,
            start_live=start_live,
            capture_region=dialogue_region,
            story_region=story_region,
            story_recognizer=lambda image, story, dialogue, cancelled: (
                self.controller.preview_story_area(
                    image,
                    story,
                    dialogue,
                    cancelled,
                    minimum_confidence=wizard.draft_settings.ocr_minimum_confidence,
                )
            ),
        )
        self.onboarding_wizard = wizard
        self._onboarding_preview_settings = None
        self._onboarding_reading_settings = reading_settings
        self._onboarding_start_live = start_live
        wizard.voices_requested.connect(lambda: self._open_onboarding_voices(wizard))
        wizard.test_requested.connect(self.run_onboarding_test)
        wizard.cancel_requested.connect(self.cancel_onboarding_test)
        self.signals.onboarding_test_finished.connect(wizard.test_page.set_result)
        wizard.finished.connect(
            lambda result, active_wizard=wizard: self.finish_onboarding(
                active_wizard, result
            )
        )
        if (
            start_live
            and isinstance(self.controller, AppController)
            and self.controller.selected_game_window is not None
            and self.controller.selected_game_window.title.strip()
            == wizard.configuration_page.game_window.selected_text().strip()
        ):
            wizard.next_page()
        wizard.show()
        wizard.raise_()
        wizard.activateWindow()

    def _open_onboarding_voices(self, wizard: OnboardingWizard) -> None:
        self._onboarding_voice_wizard = wizard
        self.open_voice_previews()

    def _resume_onboarding_after_voices(self) -> None:
        wizard = self._onboarding_voice_wizard
        self._onboarding_voice_wizard = None
        if wizard is not None and wizard is self.onboarding_wizard:
            wizard.resume_after_editor(self.settings)

    def _configured_game_window(
        self, settings: AppSettings | None = None
    ) -> WindowInfo | None:
        settings = settings or self.settings
        selected = self.controller.selected_game_window
        if (
            isinstance(selected, WindowInfo)
            and settings.capture_mode == "window"
            and selected.title.strip().casefold()
            == (settings.game_window_title or "").strip().casefold()
        ):
            return selected
        return None

    def run_onboarding_test(self, settings: AppSettings) -> None:
        if self._controller_busy or self._shutting_down or self.live_stop_runner.active:
            self.signals.onboarding_test_finished.emit(
                False, "Reading controls are updating. Try the test again when ready."
            )
            return
        if self._calibration_capture_pending or self.calibration_overlay is not None:
            self.signals.onboarding_test_finished.emit(
                False, "Finish or cancel calibration before testing speech."
            )
            return
        settings = self._onboarding_runtime_settings(settings)
        needs_live_speech = (
            not settings.story_index or settings.audio_source_policy == "live-tts-only"
        )
        if needs_live_speech and self._onboarding_needs_model_setup(settings):
            self._request_onboarding_live_model(settings)
            return
        model_name = settings.tts_model
        if (
            settings.speech_backend == "coqui-xtts"
            and not model_name
            and needs_live_speech
        ):
            self.signals.onboarding_test_finished.emit(
                False, "Select a Coqui model before testing speech."
            )
            return
        if (
            needs_live_speech
            and settings.speech_backend == "coqui-xtts"
            and not settings.xtts_terms_accepted
        ):
            self.signals.onboarding_test_finished.emit(
                False, "Accept the XTTS CPML terms before testing live speech."
            )
            return
        cancel_event = Event()
        generation = self._begin_controller_lifecycle(cancel_event)
        self._onboarding_test_generation = generation
        self.onboarding_cancel_event = cancel_event
        capture_regions = (
            self.onboarding_wizard.capture_regions()
            if self.onboarding_wizard is not None
            else None
        )
        window = self.onboarding_wizard.draft_window if self.onboarding_wizard else None
        self.onboarding_test_runner.start(
            self._run_owned_onboarding_test,
            generation,
            settings,
            model_name,
            cancel_event,
            capture_regions,
            window if isinstance(window, WindowInfo) else None,
            self.onboarding_wizard.test_page.preview_line
            if self.onboarding_wizard
            else None,
        )

    def _onboarding_needs_model_setup(self, settings: AppSettings) -> bool:
        if self.onboarding_wizard is not None and not settings.live_model_selected:
            return True
        return not self.model_setup.is_ready_for_use(
            settings.speech_backend, model_name=settings.tts_model
        )

    def _request_onboarding_live_model(
        self, settings: AppSettings, *, repair_reason: str = ""
    ) -> None:
        if repair_reason and settings.speech_backend == POCKET_BACKEND:
            self.model_setup.require_pocket_repair(repair_reason)
        self.signals.onboarding_test_finished.emit(
            False,
            "Choose an installed speech model or install one here to read this line.",
        )

    def _onboarding_runtime_settings(self, settings: AppSettings) -> AppSettings:
        selected = self._onboarding_reading_settings
        if selected is None or capture_target_identity(
            selected.capture_mode, selected.game_window_title
        ) != capture_target_identity(settings.capture_mode, settings.game_window_title):
            return self._runtime_settings(settings)
        current = self._preparation_runtime_settings()
        if current is not None and (
            current.generated_audio_manifest == selected.generated_audio_manifest
        ):
            # Story order can finish preparing while the setup window is open.
            self._onboarding_reading_settings = selected = current
        return settings.updated(
            **{name: getattr(selected, name) for name in content_path_setting_names},
            live_sequence_mode=selected.live_sequence_mode,
            force_live_narrator=selected.force_live_narrator,
            speech_rate_percent=selected.speech_rate_percent,
        )

    def _run_onboarding_check(
        self,
        settings: AppSettings,
        model_name: str | None,
        cancel_event: Event,
        generation: int,
        capture_regions: tuple[DialogRegion | None, DialogRegion | None] | None = None,
        window: WindowInfo | None = None,
        preview_line: tuple[str, str] | None = None,
    ) -> tuple[bool, str] | _OnboardingPreview | _OnboardingModelSetupRequired:
        started = preview_succeeded = False

        try:
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."
            preparation_error = self._prepare_onboarding_controller(
                settings, cancel_event
            )
            if preparation_error is not None:
                return False, preparation_error

            def prepare_live() -> None:
                nonlocal started
                self.signals.onboarding_test_progress.emit(
                    generation, ReadingTestPhase.VOICE
                )
                started = self._start_onboarding_live(
                    settings, model_name, cancel_event
                )

            prepared_route_test = bool(
                settings.story_index and settings.audio_source_policy != "live-tts-only"
            )
            if not prepared_route_test:
                prepare_live()
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."

            def capture_context() -> AbstractContextManager[None]:
                return self._onboarding_capture(generation, cancel_event)

            live_fallback = prepare_live if prepared_route_test else None
            if preview_line is None:
                region, story_region = capture_regions or (None, None)
                self.signals.onboarding_test_progress.emit(
                    generation, ReadingTestPhase.RECOGNIZING
                )
                character, text = self.controller.test_current_dialog(
                    **({"window": window} if window is not None else {}),
                    capture_context=capture_context,
                    prepare_live=live_fallback,
                    region=region,
                    story_region=story_region,
                )
            else:
                character, text = preview_line
                self.controller.replay_test_dialog(
                    character, text, prepare_live=live_fallback
                )
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."
            preview_succeeded = True
            return _OnboardingPreview(
                (character, text),
                (f"{character}: {text}" if character else text)
                + (
                    "\nAudio: "
                    + playback_labels(
                        self.controller.last_audio_source_description, character
                    )[1]
                    if prepared_route_test
                    else ""
                ),
            )
        except _OnboardingModelSetupRequired as error:
            return error
        except RecognitionFilesUnavailable as error:
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."
            logging.getLogger(__name__).exception(
                "Reading test recognition files unavailable"
            )
            return False, error.recovery
        except SpeechRuntimeError as error:
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."
            if settings.speech_backend == POCKET_BACKEND:
                return _OnboardingModelSetupRequired(settings, repair_reason=str(error))
            return False, format_runtime_error(error)
        except Exception as error:
            if cancel_event.is_set():
                return False, "OCR-to-speech test cancelled."
            if isinstance(error, ScreenCaptureError) and capture_timed_out(
                error.__cause__
            ):
                logging.getLogger(__name__).exception("Reading test capture timed out")
                source = (
                    "the game window"
                    if settings.capture_mode == "window"
                    else "the selected screen area"
                )
                return False, (
                    "No image arrived in time. Make sure the screen is unlocked "
                    f"and the dialogue is visible in {source}, then choose "
                    "“Read this line” again."
                )
            return False, format_runtime_error(error)
        finally:
            self._finish_onboarding_preview(cancel_event, started, preview_succeeded)

    def _finish_onboarding_preview(
        self, cancel_event: Event, started: bool, preview_succeeded: bool
    ) -> None:
        try:
            if cancel_event.is_set() or (started and not preview_succeeded):
                self.controller.shutdown()
        except Exception as error:
            self.report_controller_error(error)

    def _start_onboarding_live(
        self, settings: AppSettings, model_name: str | None, cancel_event: Event
    ) -> bool:
        if cancel_event.is_set():
            raise RuntimeError("OCR-to-speech test cancelled.")
        if self._onboarding_needs_model_setup(settings):
            raise _OnboardingModelSetupRequired(settings)
        if settings.speech_backend == "coqui-xtts":
            if not model_name:
                raise RuntimeError("Select a Coqui model before testing live speech.")
            if (
                not settings.xtts_terms_accepted
                or not self.controller.model_assets.is_ready(model_name)
            ):
                raise _OnboardingModelSetupRequired(settings)
        if cancel_event.is_set():
            raise RuntimeError("OCR-to-speech test cancelled.")
        self._moss_setup_required = False
        started = bool(self.controller.start())
        if not started:
            if (
                settings.speech_backend == POCKET_BACKEND
                and self._speech_runtime_failure
            ):
                raise _OnboardingModelSetupRequired(
                    settings, repair_reason=self._speech_runtime_failure
                )
            if settings.speech_backend == "moss-tts" and self._moss_setup_required:
                raise _OnboardingModelSetupRequired(settings)
            raise RuntimeError(
                self.last_controller_error
                or "The live speech engine could not be initialized."
            )

        return started

    def _prepare_onboarding_controller(
        self,
        settings: AppSettings,
        cancel_event: Event,
    ) -> str | None:
        previous_settings = self.controller.settings
        try:
            self.controller.apply_settings(settings)
        finally:
            if self.controller.settings is not previous_settings:
                self._onboarding_preview_settings = self.controller.settings
        if cancel_event.is_set():
            return "OCR-to-speech test cancelled."
        self.last_controller_error = None
        self.controller.prepare_startup()
        if cancel_event.is_set():
            self.controller.request_shutdown()
            return "OCR-to-speech test cancelled."
        return None

    def _run_owned_onboarding_test(
        self,
        generation: int,
        settings: AppSettings,
        model_name: str | None,
        cancel_event: Event,
        capture_regions: tuple[DialogRegion | None, DialogRegion | None] | None = None,
        window: WindowInfo | None = None,
        preview_line: tuple[str, str] | None = None,
    ) -> tuple[bool, str] | _OnboardingPreview | _OnboardingModelSetupRequired:
        started_at = monotonic()

        def playback_started() -> None:
            at = monotonic()
            self.session_timings.mark(
                "setup-test-first-audio",
                at=at,
                elapsed_ms=round((at - started_at) * 1000, 3),
                timing_provenance="observed",
                measurement="playback-start-notification",
            )
            self.signals.onboarding_test_progress.emit(
                generation, ReadingTestPhase.PLAYING
            )

        token = pcm_admission_context.set(
            PcmAdmission(lambda: not cancel_event.is_set())
        )
        try:
            with observe_playback_start(playback_started):
                stale_result: (
                    tuple[bool, str]
                    | _OnboardingPreview
                    | _OnboardingModelSetupRequired
                ) = (
                    False,
                    "OCR-to-speech test cancelled.",
                )
                return self.session_owner.run(
                    generation,
                    lambda _cancellation: self._run_onboarding_check(
                        settings,
                        model_name,
                        cancel_event,
                        generation,
                        capture_regions,
                        window,
                        preview_line,
                    ),
                    stale_result,
                )
        finally:
            pcm_admission_context.reset(token)

    def _onboarding_test_progress(
        self, generation: int, phase: ReadingTestPhase
    ) -> None:
        if (
            generation == self._onboarding_test_generation
            and self._lifecycle_is_current(generation)
            and not self.onboarding_cancel_event.is_set()
            and self.onboarding_wizard is not None
        ):
            self.onboarding_wizard.test_page.set_phase(phase)

    @contextmanager
    def _onboarding_capture(self, generation: int, cancelled: Event) -> Iterator[None]:
        if QThread.currentThread() == self.thread():
            raise RuntimeError("Setup capture must run in a background worker")
        request = _OnboardingCaptureRequest(generation, cancelled)
        self.signals.onboarding_capture_requested.emit(request)
        deadline = perf_counter() + 5.0
        with cleanup_on_exit(
            lambda: self._release_onboarding_capture(request),
            description="Setup capture control restoration",
        ):
            while not request.ready.wait(0.05):
                if cancelled.is_set() or not self.session_owner.is_current(generation):
                    raise RuntimeError("OCR-to-speech test cancelled.")
                if perf_counter() >= deadline:
                    raise RuntimeError(
                        "Timed out preparing unobstructed dialogue capture"
                    )
            if cancelled.is_set() or not self.session_owner.is_current(generation):
                raise RuntimeError("OCR-to-speech test cancelled.")
            yield
        if cancelled.is_set() or not self.session_owner.is_current(generation):
            raise RuntimeError("OCR-to-speech test cancelled.")

    def _release_onboarding_capture(self, request: _OnboardingCaptureRequest) -> None:
        request.finished.set()
        self.signals.onboarding_capture_released.emit(request)
        if not request.restored.wait(5.0):
            raise RuntimeError("Timed out restoring setup controls after capture")

    def _hide_onboarding_capture_windows(
        self, request: _OnboardingCaptureRequest
    ) -> None:
        if (
            request.finished.is_set()
            or request.cancelled.is_set()
            or not self._lifecycle_is_current(request.generation)
        ):
            request.ready.set()
            return
        if self.controller.settings.capture_mode == "window":
            request.ready.set()
            return
        request.wizard = self.onboarding_wizard
        request.visibility = CaptureWindowVisibility(
            self,
            may_restore=lambda window: (
                not self._shutting_down
                and (window is not request.wizard or window is self.onboarding_wizard)
            ),
        )
        self._onboarding_capture_request = request
        if request.visibility.windows:
            QTimer.singleShot(200, self, request.ready.set)
        else:
            request.ready.set()

    def _restore_onboarding_capture_windows(
        self, request: _OnboardingCaptureRequest
    ) -> None:
        try:
            if self._onboarding_capture_request is not request:
                return
            self._onboarding_capture_request = None
            if request.visibility is not None:
                request.visibility.restore()
        finally:
            request.restored.set()

    def _onboarding_test_finished(
        self,
        result: tuple[bool, str]
        | _OnboardingPreview
        | _OnboardingModelSetupRequired
        | None,
        error: Exception | None,
    ) -> None:
        generation = self._onboarding_test_generation
        self._onboarding_test_generation = None
        if not self._lifecycle_is_current(generation):
            return
        self._controller_ready = bool(self.controller.is_ready)
        if self._controller_ready:
            self.last_controller_error = None
        self._finish_controller_lifecycle()
        if self.onboarding_cancel_event.is_set():
            self.set_status(None, details="Reading test cancelled.")
            self.signals.onboarding_test_finished.emit(
                False, "OCR-to-speech test cancelled."
            )
            return
        if isinstance(result, _OnboardingModelSetupRequired):
            wizard = self.onboarding_wizard
            settings = result.settings
            if wizard is not None and wizard.test_page.speech_controls is not None:
                wizard.needs_live_speech = True
                wizard.configuration_page._refresh_speech_models()
            if (
                settings.live_model_selected
                and settings.speech_backend == "coqui-xtts"
                and not settings.xtts_terms_accepted
            ):
                self.signals.onboarding_test_finished.emit(
                    False, "Accept the XTTS CPML terms before testing live speech."
                )
                if wizard is not None:
                    wizard.configuration_page.terms.setFocus()
                return
            self._request_onboarding_live_model(
                settings, repair_reason=result.repair_reason
            )
            return
        if error is not None:
            result = False, format_runtime_error(error)
        if isinstance(result, _OnboardingPreview):
            if (
                self.onboarding_wizard is not None
                and self.onboarding_wizard.reading_setup
            ):
                self.onboarding_wizard.test_page.preview_line = result.line
            self.signals.onboarding_test_finished.emit(True, result.message)
            return
        assert result is not None
        self.signals.onboarding_test_finished.emit(*result)

    def cancel_onboarding_test(self) -> None:
        if self._lifecycle_is_current(self._onboarding_test_generation):
            self.session_owner.cancel()

    def _create_settings_dialog(self) -> SettingsDialog:
        try:
            story_region = self.controller._story_region()
        except CaptureRegionNeedsCalibration:
            story_region = None
        dialogue_region = None
        profile = self.profile_store.get(self.settings.active_profile_id)
        if (
            profile is not None
            and not profile.needs_recalibration
            and capture_target_identity(profile.capture_mode, profile.game_window_title)
            == capture_target_identity(
                self.settings.capture_mode, self.settings.game_window_title
            )
        ):
            dialogue_region = profile.dialog_region
        elif (
            self.settings.active_profile_id is None
            and self.settings.onboarding_completed
        ):
            try:
                dialogue_region = load_dialog_region(get_dialog_region_file())
            except OSError, ValueError:
                pass
        story_region = story_region if isinstance(story_region, DialogRegion) else None
        dialog = SettingsDialog(
            self.settings,
            moss_runtime_action=self.moss_runtime_action,
            model_setup=self.model_setup,
            dialogue_region=dialogue_region,
            remembered_capture_areas=remembered_capture_areas(
                self.settings, dialogue_region, story_region
            ),
            remembered_game_content=remembered_game_content(
                self._settings_path, self.settings
            ),
            story_region=story_region,
        )
        dialog.theme_mode.currentIndexChanged.connect(
            lambda: set_north_theme_mode(
                self.application, dialog.theme_mode.currentData()
            )
        )
        if selected := self._configured_game_window():
            dialog.game_window.select_window(selected)
        # Apply or discard the open settings draft before reloading the saved runtime.
        for signal in (dialog.accepted, dialog.rejected):
            signal.connect(
                lambda: QTimer.singleShot(0, self, self._reload_prepared_pocket_model)
            )
        return dialog

    def _pocket_cloning_installed(self, choice: str) -> None:
        loaded = getattr(self.controller, "settings", None)
        if (
            self._shutting_down
            or not isinstance(loaded, AppSettings)
            or loaded.live_model_choice != choice
        ):
            return
        self._pocket_model_reload_pending = True
        if self._active_settings_dialog is None:
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)

    def _reload_prepared_pocket_model(
        self, *, after_apply: Callable[[], object] | None = None
    ) -> bool:
        if (
            not self._pocket_model_reload_pending
            or self._shutting_down
            or self._controller_busy
            or self.live_stop_runner.active
            or self.narrator_dialog is not None
        ):
            return False
        loaded = getattr(self.controller, "settings", None)
        if (
            not isinstance(loaded, AppSettings)
            or loaded.speech_backend != "pocket-tts"
            or self.controller.is_ready is not True
        ):
            self._pocket_model_reload_pending = False
            return False
        if self._needs_modal_stop():
            return self._stop_live_then(
                partial(self._reload_prepared_pocket_model, after_apply=after_apply)
                if after_apply is not None
                else self._reload_prepared_pocket_model,
                "Stopping reading before loading Pocket voice cloning...",
            )
        self._pocket_model_reload_pending = False
        self._start_configuration_apply(
            self.settings,
            progress_status="Loading the prepared Pocket voice cloning model...",
            success_status="Pocket voice cloning is ready for reading.",
            restart=True,
            after_apply=after_apply,
        )
        return True

    def _create_asset_manager_dialog(self) -> AssetManagerDialog:
        return AssetManagerDialog(self.settings)

    def _configure_macos_launch_at_login(self, enabled: bool) -> None:
        configure_macos_launch_at_login(enabled)

    def _open_compact_reading(self) -> None:
        self.dashboard.show_reading()
        self.show_dashboard()

    def show_dashboard(self) -> None:
        self.compact_controller.hide()
        self.dashboard.show()
        self.session_timings.mark("desktop-window-shown")
        self.dashboard.raise_()
        self.dashboard.activateWindow()
        self._save_compact_preference(False)

    def show_compact_controls(self, *, persist: bool = True) -> None:
        geometry = None
        try:
            geometry = self.controller.get_capture_geometry()
        except WindowCaptureError:
            pass
        if not isinstance(geometry, WindowGeometry):
            geometry = None
        self.dashboard.hide()
        self.compact_controller.show_for_game(geometry)
        if persist:
            self._save_compact_preference(True)

    def notify_background_mode(self) -> None:
        if self._background_notification_shown:
            return
        self._background_notification_shown = True
        self._show_tray_notification(
            application_name,
            "VNTTS is still running in the background. Use the tray/menu-bar icon "
            "to reopen it or quit.",
            QSystemTrayIcon.MessageIcon.Information,
            recovery="full-controls",
        )

    def open_pregeneration(
        self, *, show: bool = True
    ) -> OfflineAudioPreparationDialog | None:
        if self._shutting_down or self._quit_requested:
            return None
        if (
            show
            and self.narrator_dialog is not None
            and self.pregeneration_dialog is None
        ):
            self.dashboard.show_voices()
            return None
        if self._needs_modal_stop():
            self._stop_live_then(
                self.open_pregeneration, "Stopping reading before story preparation..."
            )
            return None
        if self.pregeneration_dialog is not None:
            self._refresh_preparation_settings()
            self.show_dashboard()
            self.dashboard.show_stories()
            return self.pregeneration_dialog
        if self._controller_busy or self._shutting_down:
            self.set_status("Controller reconfiguration is already in progress")
            return None
        audition_session = self.voice_auditions.session()
        playback_settings = self._runtime_settings()
        if self._story_importer is None:
            self._story_importer = Reverse1999GameImporter()
        dialog = OfflineAudioPreparationDialog(
            self.settings,
            importer=self._story_importer,
            audition_service=audition_session,
            model_setup=self.model_setup,
            generator=OfflineGenerationWorker(
                backend_factory=self.moss_runtime.benchmark_backend,
                retain_isolated_backend=True,
            ),
            game_narrator_chooser=self._open_preparation_narrator,
            base_pack=playback_settings.game_pack,
            playback_settings=playback_settings,
            parent=self.dashboard,
        )
        self.pregeneration_dialog = dialog
        if self.narrator_dialog is not None:
            dialog.set_voice_editor_open(True)
        dialog.failures_panel.before_playback = partial(
            self._prepare_failure_playback, dialog
        )
        dialog.offlinePreferencesChanged.connect(self._save_offline_preferences)
        dialog.preparedNarratorRequested.connect(
            partial(self._restore_prepared_narration, dialog)
        )
        dialog.finished.connect(self._pregeneration_finished)
        dialog.closeCancelled.connect(self._preparation_close_cancelled)
        dialog.readingRequested.connect(self._read_prepared_story)

        def warm_story_model() -> None:
            if dialog.settings.offline_speech_backend == "moss-tts":
                audition_session.warmup(resolve_pregeneration_settings(dialog.settings))

        dialog.preparationRequested.connect(warm_story_model)
        dialog.activityChanged.connect(
            self._preparation_activity_changed, Qt.ConnectionType.QueuedConnection
        )
        self.dashboard.embed_preparation(dialog, show=show)
        return dialog

    def _prepare_failure_playback(
        self, dialog: OfflineAudioPreparationDialog, play: Callable[[], None]
    ) -> None:
        if (
            dialog is not self.pregeneration_dialog
            or self._shutting_down
            or self._quit_requested
            or self._controller_busy
        ):
            dialog.failures_panel.stop()
            return
        if self._live_scope_generation is not None:
            self._cancel_live_scope()
        if self._needs_modal_stop():
            self._stop_live_then(
                play,
                "Stopping reading before diagnostic audio...",
                on_failure=lambda: (
                    dialog.failures_panel.stop()
                    if isValid(dialog.failures_panel)
                    else None
                ),
            )
        else:
            play()

    def _save_offline_preferences(self, selected: AppSettings) -> None:
        self.voice_auditions.cancel_warmup()
        candidate = self.settings.with_offline_preferences(selected)
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            self.show_error(f"Unable to save offline engine choice: {error}")
            if self.pregeneration_dialog is not None:
                self.pregeneration_dialog.apply_narrator_settings(self.settings)
            return
        self.settings = candidate
        self.controller.update_recording_preference(candidate)
        if self._reading_window_retry_settings is not None:
            self._reading_window_retry_settings = (
                self._reading_window_retry_settings.with_offline_preferences(candidate)
            )
        self.dashboard.set_configuration(candidate)

    def _read_prepared_story(self, require_preparation: bool) -> None:
        self.prepare_reading(
            start_live=True,
            require_preparation=require_preparation,
            reveal_game=self.dashboard.focus_game_on_start.isChecked(),
        )

    def _restore_prepared_narration(
        self, preparation: OfflineAudioPreparationDialog
    ) -> None:
        if (
            preparation is not self.pregeneration_dialog
            or self._shutting_down
            or self._quit_requested
            or self._controller_busy
            or self.narrator_dialog is not None
            or preparation.has_pending_work()
            or not self._runtime_settings().force_live_narrator
        ):
            return
        if self._needs_modal_stop():
            self._stop_live_then(
                partial(self._restore_prepared_narration, preparation),
                "Stopping reading before switching to prepared narration...",
            )
            return
        candidate = self.settings.updated(force_live_narrator=False)
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            self.show_error(f"Unable to switch to prepared narration: {error}")
            return
        self.settings = candidate
        self.dashboard.set_configuration(self._runtime_settings())
        self._sync_active_profile()
        self._start_configuration_apply(
            candidate, progress_status=None, success_status=None
        )

    def _preparation_activity_changed(self, active: bool) -> None:
        if self._shutting_down:
            return
        sender = self.sender()
        if sender is not None and sender is not self.pregeneration_dialog:
            return
        candidate = self._preparation_runtime_settings()
        selected = self._progressive_runtime_settings()
        same_source = (
            candidate is not None
            and selected is not None
            and self._reading_pack_identity(candidate)
            == self._reading_pack_identity(selected)
        )
        self._progress_preparation_active = bool(active and same_source)
        if not same_source:
            self._clear_preparation_reading_position()
        if not self._voice_audition_background_available():
            self.voice_auditions.cancel_warmup()
        self._apply_controller_action_state()

    def _preparation_close_cancelled(self) -> None:
        if (
            self._quit_phase is _QuitPhase.CLOSING_STORIES
            and self.sender() is self.pregeneration_dialog
        ):
            self._quit_phase = _QuitPhase.IDLE
            self.set_status("Quit cancelled. Stories is still open.")

    def _pregeneration_finished(self, _result: int) -> None:
        dialog = self.pregeneration_dialog
        if dialog is None:
            return None
        self._clear_preparation_reading_position()
        candidate = self._preparation_runtime_settings()
        if (
            candidate is not None
            and self._prepared_settings is not None
            and self._reading_pack_identity(candidate)
            == self._reading_pack_identity(self._prepared_settings)
        ):
            self._progress_preparation_active = False
        self.pregeneration_dialog = None
        self.dashboard.remove_preparation(dialog)
        dialog.deleteLater()
        self._apply_controller_action_state()
        if self._quit_phase is _QuitPhase.CLOSING_STORIES:
            self._continue_quit()

    def _reload_game_narrator(
        self,
        *,
        after_apply: Callable[[], object] | None = None,
    ) -> None:
        self._start_configuration_apply(
            self.settings,
            progress_status=None,
            success_status=None,
            restart=self._controller_ready,
            after_apply=after_apply,
        )

    def _readiness_settings(self) -> AppSettings:
        loaded = getattr(self.controller, "settings", None)
        return loaded if isinstance(loaded, AppSettings) else self._runtime_settings()

    def open_readiness(self) -> None:
        if self.readiness_dialog is None:
            self.readiness_dialog = ReadinessDialog(
                self._readiness_settings(),
                OnboardingDiagnostics(),
                self.dashboard,
                suspended=self._controller_busy,
                selected_window=self._configured_game_window,
            )
            self.readiness_dialog.settings_requested.connect(self.open_settings)
            self.readiness_dialog.permissions_requested.connect(
                self.open_macos_permissions
            )
            self.readiness_dialog.calibration_requested.connect(self.calibrate)
            self.readiness_dialog.story_area_requested.connect(
                self.calibrate_story_area
            )
            self.readiness_dialog.story_reading_changed.connect(self._set_story_reading)
            self.readiness_dialog.voices_requested.connect(self.open_speaker_mapping)
            self.readiness_dialog.reading_requested.connect(
                self._open_reading_from_readiness
            )
            self.readiness_dialog.refresh_requested.connect(self._refresh_audio_setup)
        else:
            self.readiness_dialog.update_settings(self._readiness_settings())
        self.readiness_dialog.show()
        self.readiness_dialog.raise_()
        self.readiness_dialog.activateWindow()

    def _open_audio_setup(self) -> None:
        self.open_readiness()
        if self.readiness_dialog is not None:
            self.readiness_dialog.select_check("Audio output")

    def _refresh_audio_setup(self) -> None:
        if self._audio_runtime_error is not None and not self._shutting_down:
            self._audio_runtime_available()

    def _open_reading_from_readiness(self) -> None:
        if self.last_controller_error:
            self.last_controller_error = None
            self._apply_controller_action_state()
            self.set_status("Select Start reading to try again.")
        self.dashboard.show_reading()
        self.show_dashboard()

    def open_profiles(self) -> None:
        if self._controller_busy or self._shutting_down:
            self.set_status("Controller reconfiguration is already in progress")
            return
        if not self._recover_active_profile():
            return
        dialog = GameProfilesDialog(
            self.settings,
            self.profile_store,
            self.correction_store,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        candidate = user_preferences(dialog.settings())
        if self.profile_store.get(candidate.active_profile_id) is None:
            self.show_error("The selected game profile is no longer available.")
            return
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            self.show_error(f"Unable to apply the selected profile: {error}")
            return
        self.settings = candidate
        self._capture_setup_pending = not candidate.onboarding_completed
        runtime_settings = self._runtime_settings()
        self.dashboard.set_configuration(runtime_settings)
        self._refresh_preparation_settings()
        self._update_auto_advance_action()
        sequence_controls_visible = bool(
            is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
            and runtime_settings.live_sequence_plan
            and runtime_settings.story_index
        )
        self.sequence_resync_action.setVisible(sequence_controls_visible)
        self.sequence_expected_action.setVisible(sequence_controls_visible)
        generation = self._begin_controller_lifecycle()
        self._profile_restart_generation = generation
        self.profile_restart_runner.start(
            self.session_owner.restart,
            generation,
            runtime_settings,
        )

    def _profile_restart_finished(
        self, ready: bool | None, error: Exception | None
    ) -> None:
        generation = self._profile_restart_generation
        self._profile_restart_generation = None
        if not self._lifecycle_is_current(generation):
            return
        self._finish_controller_lifecycle()
        if error is not None:
            self.last_controller_error = f"Unable to load the selected profile. {error}"
        elif not ready and self.last_controller_error is None:
            self.last_controller_error = "Unable to load the selected profile"
        self.set_ready(bool(ready) and error is None)
        if not self._controller_ready:
            return
        self.signals.hotkeys_requested.emit()

    def _needs_modal_stop(self, state: RuntimeControlState | None = None) -> bool:
        state = state or self._runtime_control_state()
        return bool(
            self._modal_stop_pending
            or self.controller.is_live_running is True
            or self.controller.is_one_shot_read_running is True
            or state.speaking
            or state.queued
        )

    def _stop_live_then(
        self,
        continuation: Callable[[], object],
        status: str,
        *,
        wait_for_speech: bool = True,
        on_failure: Callable[[], None] | None = None,
    ) -> bool:
        if self._shutting_down:
            if on_failure is not None:
                on_failure()
            return False
        if self.live_stop_runner.active:
            self.set_status("Live capture is already stopping; please wait")
            if on_failure is not None:
                on_failure()
            return False
        self._cancel_focus_handoff()
        self._cancel_live_stop_continuation()
        reader = self.controller.live_reader
        self._lifecycle_generation = self.session_owner.begin()
        self._live_stop_generation = self._lifecycle_generation
        self._live_stop_continuation = continuation
        self._live_stop_on_failure = on_failure
        self._live_stop_wait_for_speech = wait_for_speech
        self._modal_stop_pending = self._modal_stop_pending or wait_for_speech
        self._set_modal_launchers_enabled(False)
        if status:
            self.set_status(status)
        self.live_stop_runner.start(
            self.session_owner.run,
            self._live_stop_generation,
            lambda _cancellation: self._wait_for_live_reader(reader, wait_for_speech),
            False,
        )
        return True

    def _wait_for_live_reader(
        self, reader: LiveDialogReader | None, wait_for_speech: bool = True
    ) -> bool:
        if wait_for_speech:
            self.controller.emergency_stop()
        else:
            self.controller.stop_live()
        if callable(getattr(type(self.controller), "wait_for_reading", None)):
            self.controller.wait_for_reading(
                timeout_seconds=5.0, include_speech=wait_for_speech
            )
            return True
        if reader is None:
            return True
        if wait_for_speech:
            reader.wait(timeout_seconds=5.0)
        else:
            reader.wait(timeout_seconds=5.0, include_speech=False)
        return True

    def _live_stop_finished(self, result: object, error: Exception | None) -> None:
        generation = self._live_stop_generation
        self._live_stop_generation = None
        continuation = self._live_stop_continuation
        self._live_stop_continuation = None
        on_failure = self._live_stop_on_failure
        self._live_stop_on_failure = None
        if not self._shutting_down:
            self._apply_controller_action_state()
        if not self._lifecycle_is_current(generation):
            self._live_stop_failed(continuation, None, on_failure)
            return
        if self.diagnostics_dialog is not None:
            self.diagnostics_dialog.set_calibration_pending(False)
        self._set_modal_launchers_enabled(True)
        if error is not None:
            self._live_stop_failed(continuation, error, on_failure)
            return
        if result is not True:
            self._live_stop_failed(continuation, None, on_failure)
            return
        if self._live_stop_wait_for_speech:
            self._modal_stop_pending = False
            stop_error = self._live_stop_error_status
            self._live_stop_error_status = None
            if stop_error is not None and self.status_action.toolTip() == stop_error:
                self.set_status("")
        self.signals.live_changed.emit(False)
        if self._narrator_playback_pending is not None:
            self._finish_narrator_playback_stop(True)
            return
        if continuation is not None:
            self._live_stop_continuation = continuation
            self._live_stop_on_failure = on_failure
            QTimer.singleShot(
                0,
                self,
                lambda: self._run_live_stop_continuation(generation, continuation),
            )
        elif self._pocket_model_reload_pending:
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)

    def _run_live_stop_continuation(
        self, generation: int | None, continuation: Callable[[], object]
    ) -> None:
        if self._live_stop_continuation is not continuation:
            return
        on_failure = self._live_stop_on_failure
        self._live_stop_on_failure = None
        self._live_stop_continuation = None
        if self._lifecycle_is_current(generation):
            continuation()
            if self._pocket_model_reload_pending:
                QTimer.singleShot(0, self, self._reload_prepared_pocket_model)
        elif on_failure is not None:
            on_failure()

    def _live_stop_failed(
        self,
        continuation: Callable[[], object] | None,
        error: Exception | None,
        on_failure: Callable[[], None] | None,
    ) -> None:
        if error is not None:
            detail = str(error).strip() or (
                "Timed out while waiting for reading to stop. Please try again."
                if isinstance(error, TimeoutError)
                else type(error).__name__
            )
            message = f"Unable to stop reading: {detail}"
            self._live_stop_error_status = message
            self.set_status(message)
            if continuation == self.calibrate and self.diagnostics_dialog is not None:
                self.diagnostics_dialog.set_warning(message)
        if on_failure is not None:
            on_failure()
        self._finish_narrator_playback_stop(False)

    def _cancel_live_stop_continuation(self) -> None:
        on_failure = self._live_stop_on_failure
        self._live_stop_on_failure = None
        self._live_stop_continuation = None
        if on_failure is not None:
            on_failure()

    def open_corrections(self) -> None:
        profile_id = self.settings.active_profile_id
        profile = self.profile_store.get(profile_id) if profile_id else None
        self.correction_store = OCRCorrectionStore.load(self.correction_store.path)
        dialog = OCRCorrectionsDialog(
            self.settings.active_profile_id,
            profile.name if profile is not None else None,
            self.correction_store,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self.controller.refresh_corrections()

    def open_ocr_review(self) -> None:
        profile_id = self.settings.active_profile_id
        profile = self.profile_store.get(profile_id) if profile_id else None
        self.correction_store = OCRCorrectionStore.load(self.correction_store.path)
        dialog = OCRReviewDialog(
            self.settings.ocr_diagnostics_directory,
            self.correction_store,
            self.settings.active_profile_id,
            profile.name if profile is not None else None,
            self.controller.refresh_corrections,
        )
        dialog.exec()

    def open_voice_previews(
        self,
        *,
        character: str | None = None,
        resume_live: bool | None = None,
        recovery: bool = False,
        for_preparation: bool = False,
    ) -> None:
        if self._controller_busy or self._shutting_down:
            self._resume_onboarding_after_voices()
            return
        if for_preparation and self.pregeneration_dialog is None:
            return
        if (editor := self.narrator_dialog) is not None:
            if for_preparation and not self._narrator_offline:
                if (
                    not editor.can_change_context
                    or self.unknown_speaker_mapping_in_progress is not None
                    or self._resume_live_after_narrator
                    or self._narrator_playback_pending is not None
                    or self._onboarding_voice_wizard is not None
                ):
                    editor.show_story_context_blocked()
                    self.show_dashboard()
                    self.dashboard.show_voices()
                    return

                def reopen_for_stories(result: int) -> None:
                    if result == QDialog.DialogCode.Rejected:
                        QTimer.singleShot(
                            0,
                            self,
                            partial(
                                self.open_voice_previews,
                                character=character,
                                for_preparation=True,
                            ),
                        )

                editor.finished.connect(reopen_for_stories)
                editor.reject()
                return
            if character is not None:
                if (
                    for_preparation
                    and character != editor.selected_role
                    and not editor.can_change_context
                ):
                    editor.show_story_context_blocked()
                    self.show_dashboard()
                    self.dashboard.show_voices()
                    return
                editor.select_role(character)
                if recovery:
                    editor.set_recovery_context(
                        character, resume_live=bool(resume_live)
                    )
            if resume_live is not None:
                self._resume_live_after_narrator = bool(
                    self._resume_live_after_narrator or resume_live
                )
            self.show_dashboard()
            self.dashboard.show_voices()
            return
        if self.pregeneration_dialog is not None:
            if self._preparation_blocks_voice_changes() or (
                for_preparation and self.pregeneration_dialog.has_pending_work()
            ):
                self.set_status(
                    "Finish or cancel story preparation before changing voices."
                )
                self.dashboard.show_stories()
                self._resume_onboarding_after_voices()
                return
            self._refresh_preparation_settings()
        should_resume_live = (
            bool(self.controller.is_live_running)
            or self._live_scope_generation is not None
            if resume_live is None
            else bool(resume_live)
        )
        preparation = self.pregeneration_dialog if for_preparation else None
        wizard = self._onboarding_voice_wizard
        settings = self.settings
        if preparation is not None:
            settings = resolve_pregeneration_settings(preparation.settings)
        elif wizard is not None:
            settings = wizard.configuration_page.reading_speech_settings()
        backend = settings.speech_backend

        if (
            preparation is None and not settings.live_model_selected
        ) or not self.model_setup.is_ready_for_use(
            backend, model_name=settings.tts_model
        ):
            if wizard is not None:
                self._resume_onboarding_after_voices()
            if recovery:
                self._finish_narrator_mapping(
                    character, resolved=False, resume_live=False
                )
            self.set_status(
                "Choose an installed speech model before opening Voices. Manage models in Settings."
            )
            return
        self._open_narrator_picker(
            should_resume_live,
            character=character,
            recovery=recovery,
            for_preparation=for_preparation,
        )

    def _open_narrator_picker(
        self,
        resume_live: bool,
        *,
        character: str | None = None,
        recovery: bool = False,
        for_preparation: bool = False,
    ) -> None:
        if self._shutting_down or self._quit_requested:
            return
        if recovery:
            self.resume_live_after_unknown_mapping = resume_live
        self._narrator_return_to_stories = for_preparation or (
            self.dashboard.sections.currentWidget() is self.dashboard.stories_stack
        )
        self._narrator_preparation = self.pregeneration_dialog
        self._narrator_offline = for_preparation
        settings = self.settings
        if for_preparation and self.pregeneration_dialog is not None:
            settings = resolve_pregeneration_settings(
                self.pregeneration_dialog.settings
            )
        elif self._onboarding_voice_wizard is not None:
            speech = self._onboarding_voice_wizard.configuration_page.reading_speech_settings()
            settings = settings.with_live_model(speech.live_model_choice)
        session = self._voices_landing_session or self.voice_auditions.session()
        self._voices_landing_session = None
        if settings.speech_backend != "pocket-tts":
            session.cancel_warmup()
        dialog = GameNarratorDialog(
            settings,
            self.dashboard,
            preview_service=session,
            use_offline_engine=for_preparation,
            model_setup=self.model_setup,
            defer_voice_context=character is not None
            or (for_preparation and self.pregeneration_dialog is not None),
        )
        if for_preparation and self.pregeneration_dialog is not None:
            dialog.show_story_editor_scope()
            plan = self.pregeneration_dialog.voice_plan()
            content = self.pregeneration_dialog.current_content()
            if isinstance(content, GameContent):
                selected_ids = set(self.pregeneration_dialog.selected_story_ids())
                selected = [
                    item
                    for item in content.selections
                    if item.selection_id in selected_ids
                ]
                dialog.set_voice_context(
                    plan if isinstance(plan, VoicePlan) else None,
                    character=character,
                    roles=tuple(
                        {speaker for item in selected for speaker in item.speakers}
                    ),
                    story_titles=tuple(item.title for item in selected),
                )
            elif isinstance(plan, VoicePlan):
                dialog.set_voice_context(plan, character=character)
            else:
                dialog.set_voice_context(character=character)
        elif character is not None:
            dialog.set_voice_context(character=character)
        if recovery and character is not None:
            dialog.set_recovery_context(character, resume_live=bool(resume_live))
        self.narrator_dialog = dialog
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.set_voice_editor_open(True)
        dialog.voice_panel.before_playback = partial(
            self._prepare_narrator_playback, dialog
        )
        self._resume_live_after_narrator = resume_live
        dialog.finished.connect(self._narrator_finished)
        dialog.busyChanged.connect(self.dashboard.set_voice_editor_busy)
        dialog.settingsChanged.connect(self.dashboard.set_voice_editor_dirty)
        self.show_dashboard()
        self.dashboard.embed_narrator(dialog)
        self._apply_controller_action_state()
        if (
            self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        ):
            self.set_status("Current story preparation keeps its confirmed voices.")

    def _prepare_narrator_playback(
        self, dialog: GameNarratorDialog, play: Callable[[], None]
    ) -> None:
        if (
            dialog is not self.narrator_dialog
            or dialog._closing is True
            or self._shutting_down
            or self._quit_requested
            or self._controller_busy
        ):
            dialog.voice_panel.stop_playback()
            return
        if self._narrator_playback_pending is not None:
            self._narrator_playback_pending = dialog, play
            return
        if self._live_scope_generation is not None:
            self._resume_live_after_narrator = True
            self._cancel_live_scope()
            self._apply_controller_action_state()
        if not self._needs_modal_stop():
            play()
            return
        if self.live_stop_runner.active:
            self.set_status(
                "Reading is already stopping; retry the preview when ready."
            )
            dialog.voice_panel.stop_playback()
            return
        self._resume_live_after_narrator |= self.controller.is_live_running is True
        self._narrator_playback_pending = dialog, play
        dialog.voice_panel.set_playback_progress(
            "Pausing reading before voice playback..."
        )
        if not self._stop_live_then(lambda: None, ""):
            dialog.voice_panel.set_playback_progress("")
            self._narrator_playback_pending = None
            dialog.voice_panel.stop_playback()

    def _finish_narrator_playback_stop(self, stopped: bool) -> None:
        pending = self._narrator_playback_pending
        if pending is None:
            return
        self._narrator_playback_pending = None
        result = self._narrator_result_after_stop
        self._narrator_result_after_stop = None
        dialog, play = pending
        dialog.voice_panel.set_playback_progress("")
        if dialog is not self.narrator_dialog:
            dialog.voice_panel.stop_playback()
            return
        if not stopped:
            self._resume_live_after_narrator = False
        if result is not None:
            dialog.voice_panel.stop_playback()
            self._narrator_finished(result)
        elif stopped and dialog._closing is not True:
            play()
        else:
            dialog.voice_panel.stop_playback()

    def _open_preparation_narrator(
        self,
        _settings: AppSettings,
        _parent: QWidget,
        *,
        character: str | None = None,
    ) -> AppSettings | None:
        self.open_voice_previews(
            character=character or "Narrator", for_preparation=True
        )
        return None

    def _save_narrator_candidate(
        self, dialog: GameNarratorDialog, *, offline: bool = False
    ) -> AppSettings | None:
        if dialog.result_settings is None:
            self._show_voice_save_error(
                "Voice selection finished without saved settings"
            )
            return None
        candidate = dialog.result_settings.updated(
            speech_backend=self.settings.speech_backend,
            live_model_selected=self.settings.live_model_selected,
            tts_model=self.settings.tts_model,
            tts_profile=self.settings.tts_profile,
            tts_speaker_wav=(
                self.settings.tts_speaker_wav
                if offline
                else dialog.result_settings.tts_speaker_wav
            ),
        )
        candidate = user_preferences(candidate)
        try:
            self._save_settings_candidate(candidate)
        except OSError as error:
            try:
                dialog.restore_initial_voice_bindings()
            except (OSError, ValueError) as rollback_error:
                self._show_voice_save_error(
                    f"Unable to save voices. {error}\n"
                    f"Could not restore the previous voice. {rollback_error}"
                )
            else:
                self._show_voice_save_error(
                    f"Unable to save voices. {error}\nThe previous voice was restored."
                )
            return None
        self.settings = candidate
        self.dashboard.set_configuration(candidate)
        return candidate

    def _show_voice_save_error(self, message: str) -> None:
        self.support_log.add("error", message)
        self.dashboard.set_voice_save_error(message)
        self.dashboard.show_voices()

    def _apply_narrator_to_preparation(
        self,
        candidate: AppSettings,
        preparation: OfflineAudioPreparationDialog | None,
    ) -> None:
        if preparation is not self.pregeneration_dialog or preparation is None:
            return
        if preparation.has_pending_work():
            return
        preparation.apply_narrator_settings(candidate, voice_changed=True)

    def _narrator_finished(self, result: int) -> None:
        dialog = self.narrator_dialog
        if dialog is None:
            return
        if self._defer_narrator_result(dialog, result):
            return
        mapping_speaker = self.unknown_speaker_mapping_in_progress
        mapping_resolved = False
        self.narrator_dialog = None
        preparation = self._narrator_preparation
        self._narrator_preparation = None
        offline = self._narrator_offline
        self._narrator_offline = False
        return_to_stories = self._narrator_return_to_stories
        self._narrator_return_to_stories = False
        resume_live = self._resume_live_after_narrator
        completion_deferred = False
        self._resume_live_after_narrator = False
        self._apply_controller_action_state()
        if self._quit_requested or self._shutting_down:
            if self.pregeneration_dialog is not None:
                self.pregeneration_dialog.set_voice_editor_open(False)
            self.dashboard.remove_narrator(dialog)
            dialog.deleteLater()
            if self._quit_phase is _QuitPhase.CLOSING_VOICES:
                self._continue_quit()
            return

        def finish_mapping() -> None:
            self._finish_narrator_mapping(
                mapping_speaker, resolved=mapping_resolved, resume_live=resume_live
            )

        try:
            if result == QDialog.DialogCode.Accepted:
                candidate = self._save_narrator_candidate(dialog, offline=offline)
                if candidate is None:
                    resume_live = False
                    return_to_stories = False
                    return
                mapping_resolved = bool(
                    mapping_speaker
                    and dialog.voice_library.binding(mapping_speaker) is not None
                )
                self.dashboard.set_voice_save_error("")
                if not self._sync_active_profile(
                    report_error=self._show_voice_save_error
                ):
                    return_to_stories = False
                self._apply_narrator_to_preparation(candidate, preparation)
                completion_deferred = bool(mapping_speaker or resume_live)
                self.unknown_speaker_mapping_in_progress = None
                if self._controller_ready:
                    self._pocket_model_reload_pending = False
                self._reload_game_narrator(
                    after_apply=finish_mapping if completion_deferred else None,
                )
        finally:
            if self.pregeneration_dialog is not None:
                self.pregeneration_dialog.set_voice_editor_open(False)
            self._finish_narrator_navigation(dialog, return_to_stories, preparation)
            if not completion_deferred:
                if not self._reload_prepared_pocket_model(after_apply=finish_mapping):
                    finish_mapping()
            if self._onboarding_voice_wizard is not None:
                self._resume_onboarding_after_voices()

    def _finish_narrator_navigation(
        self,
        dialog: GameNarratorDialog,
        return_to_stories: bool,
        preparation: OfflineAudioPreparationDialog | None,
    ) -> None:
        if (
            return_to_stories
            and preparation is self.pregeneration_dialog
            and preparation is not None
        ):
            self.dashboard.show_stories()
        self.dashboard.remove_narrator(dialog)
        dialog.deleteLater()

    def _defer_narrator_result(self, dialog: GameNarratorDialog, result: int) -> bool:
        if (
            self._narrator_playback_pending is not None
            and self._narrator_playback_pending[0] is dialog
        ):
            if self._narrator_result_after_stop is None:
                self._narrator_result_after_stop = result
            return True
        return False

    def _finish_narrator_mapping(
        self, speaker: str | None, *, resolved: bool, resume_live: bool
    ) -> None:
        resume_live = self._finish_unknown_speaker_mapping(
            speaker, resolved=resolved, resume_live=resume_live
        )
        if (
            resume_live
            and not self._shutting_down
            and not self._controller_busy
            and not self.controller.is_live_running
        ):
            self.toggle_live()

    def _finish_unknown_speaker_mapping(
        self,
        speaker: str | None,
        *,
        resolved: bool,
        resume_live: bool,
    ) -> bool:
        if not speaker:
            return resume_live
        self.unknown_speaker_mapping_in_progress = None
        self.resume_live_after_unknown_mapping = resume_live
        if not resolved:
            self.pending_unknown_speaker = speaker
            if resume_live:
                QTimer.singleShot(
                    0,
                    self,
                    lambda current=speaker: self._show_unknown_speaker_prompt(current),
                )
            return False
        if self._queued_unknown_speakers:
            next_speaker = self._queued_unknown_speakers.popleft()
            self.pending_unknown_speaker = next_speaker
            self.speaker_mapping_action.setText(f"Manage voice for {next_speaker}...")
            if resume_live:
                QTimer.singleShot(
                    0,
                    self,
                    lambda current=next_speaker: self._show_unknown_speaker_prompt(
                        current
                    ),
                )
            return False
        self.pending_unknown_speaker = None
        self.resume_live_after_unknown_mapping = False
        self.speaker_mapping_action.setText("Manage character voices...")
        return resume_live

    def offer_speaker_mapping(self, speaker: str) -> None:
        active_speaker = (
            self.unknown_speaker_mapping_in_progress or self.pending_unknown_speaker
        )
        if active_speaker and normalize_character_name(
            active_speaker
        ) == normalize_character_name(speaker):
            return
        if active_speaker:
            queued = {
                normalize_character_name(candidate)
                for candidate in self._queued_unknown_speakers
            }
            if normalize_character_name(speaker) in queued:
                return
            self._queued_unknown_speakers.append(speaker)
            self.set_status(
                f"Using the narrator for {speaker}. Manage its voice after "
                f"{active_speaker} if needed."
            )
            return
        self.pending_unknown_speaker = speaker
        self.speaker_mapping_action.setText(f"Manage voice for {speaker}...")
        self.set_status(
            f"Using the narrator for {speaker}. Manage the voice later if needed."
        )

    def _show_unknown_speaker_prompt(self, speaker: str) -> None:
        if self._shutting_down or not self.resume_live_after_unknown_mapping:
            return
        if self.unknown_speaker_prompt is not None:
            self.unknown_speaker_prompt.close()
        # A QMessageBox parented to a hidden dashboard becomes a macOS sheet.
        # Qt then exposes and dims the whole dashboard behind it, which looks
        # like a large empty window. Keep this prompt as a small independent
        # tool window instead.
        prompt, choose, continue_button, cancel_button = build_unknown_speaker_prompt(
            speaker
        )
        self.unknown_speaker_prompt = prompt
        self.unknown_speaker_choose_button = choose
        self.unknown_speaker_continue_button = continue_button
        self.unknown_speaker_cancel_button = cancel_button
        prompt.buttonClicked.connect(self._unknown_speaker_prompt_clicked)
        prompt.finished.connect(self._unknown_speaker_prompt_finished)
        prompt.open()
        # Keep the prompt visible above a fullscreen game and exclude it from
        # screen-region OCR so the warning cannot become dialogue itself.
        QTimer.singleShot(0, prompt, lambda: configure_floating_window(prompt))

    def _unknown_speaker_prompt_clicked(self, button: QAbstractButton) -> None:
        prompt = self.sender()
        if not isinstance(prompt, QMessageBox):
            return
        value = prompt.property("vntts_unknown_speaker")
        speaker = value if isinstance(value, str) else self.pending_unknown_speaker
        if not speaker:
            return
        if button is self.unknown_speaker_choose_button:
            prompt.setProperty("vntts_unknown_resolved", True)
            self.unknown_speaker_mapping_in_progress = speaker
            QTimer.singleShot(
                0, self, lambda: self._open_pending_speaker_mapping(speaker)
            )
        elif button is self.unknown_speaker_continue_button:
            prompt.setProperty("vntts_unknown_resolved", True)
            QTimer.singleShot(
                0, self, lambda: self._continue_unknown_with_narrator(speaker)
            )
        elif button is self.unknown_speaker_cancel_button:
            prompt.setProperty("vntts_unknown_resolved", True)
            self._cancel_unknown_speaker(speaker)

    def _unknown_speaker_prompt_finished(self, _result: int) -> None:
        prompt = self.sender()
        if not isinstance(prompt, QMessageBox):
            return
        value = prompt.property("vntts_unknown_speaker")
        speaker = value if isinstance(value, str) else self.pending_unknown_speaker
        if (
            speaker
            and not prompt.property("vntts_unknown_resolved")
            and speaker != self.unknown_speaker_mapping_in_progress
        ):
            self._cancel_unknown_speaker(speaker)
        if prompt is self.unknown_speaker_prompt:
            self.unknown_speaker_prompt = None
            self.unknown_speaker_choose_button = None
            self.unknown_speaker_continue_button = None
            self.unknown_speaker_cancel_button = None

    def _cancel_unknown_speaker(self, speaker: str | None) -> None:
        if self._shutting_down or not speaker:
            return
        self.pending_unknown_speaker = speaker
        self.resume_live_after_unknown_mapping = False
        message = (
            "Live reading remains paused after voice editing. "
            f"Manage the voice for {speaker} or start reading when ready."
        )
        if self.controller.is_live_running:
            self._stop_live_then(
                lambda: self.set_status(message),
                f"Pausing live reading until a voice is chosen for {speaker}...",
            )
            return
        self.set_status(message)

    def _continue_unknown_with_narrator(self, speaker: str) -> None:
        self.controller.allow_narrator_fallback(speaker)
        if self._queued_unknown_speakers:
            next_speaker = self._queued_unknown_speakers.popleft()
            self.pending_unknown_speaker = next_speaker
            self.speaker_mapping_action.setText(f"Manage voice for {next_speaker}...")
            self._show_unknown_speaker_prompt(next_speaker)
            return
        self.pending_unknown_speaker = None
        self.speaker_mapping_action.setText("Manage character voices...")
        if (
            self.resume_live_after_unknown_mapping
            and not self.controller.is_live_running
        ):
            self.toggle_live()
        self.resume_live_after_unknown_mapping = False

    def _open_pending_speaker_mapping(self, speaker: str | None = None) -> None:
        if self._shutting_down:
            return
        speaker = speaker or self.pending_unknown_speaker
        self.resume_live_after_unknown_mapping = bool(
            self.resume_live_after_unknown_mapping or self.controller.is_live_running
        )
        if self._needs_modal_stop():
            self._stop_live_then(
                lambda: self._open_pending_speaker_mapping(speaker),
                "Stopping reading before speaker mapping...",
            )
            return
        self.pending_unknown_speaker = speaker
        self.unknown_speaker_mapping_in_progress = speaker
        self.open_voice_previews(
            character=speaker,
            resume_live=self.resume_live_after_unknown_mapping,
            recovery=True,
        )

    def open_speaker_mapping(self) -> None:
        if self.pending_unknown_speaker:
            self._open_pending_speaker_mapping(self.pending_unknown_speaker)
        else:
            self.open_voice_previews()

    def open_support_center(self) -> None:
        if self.support_dialog is None:
            self.support_dialog = SupportCenterDialog(self.support_log, self.dashboard)
            self.support_dialog.reading_report_provider = self.dashboard.reading_report
            self.support_dialog.reading_status_provider = lambda: (
                self.reading_diagnostic_session.status()
                if self.reading_diagnostic_session
                else None
            )
            self.support_dialog.reading_start_requested.connect(
                self.start_reading_diagnostics
            )
            self.support_dialog.reading_stop_requested.connect(
                self.stop_reading_diagnostics
            )
            self.support_dialog.reading_export_requested.connect(
                self.export_reading_diagnostics
            )
            self.support_dialog.reading_delete_requested.connect(
                self.delete_reading_diagnostics
            )
            self.support_dialog.reading_history_requested.connect(
                self.refresh_diagnostic_history
            )
            self.support_dialog.reading_folder_requested.connect(
                self.open_reading_diagnostics_folder
            )
            self.support_dialog.diagnostics_requested.connect(
                self.open_support_diagnostics
            )
            self.support_dialog.export_requested.connect(self.export_support_bundle)
            self.support_dialog.settings_folder_requested.connect(
                self.open_support_settings_folder
            )
        self.support_dialog.show()
        self.support_dialog.raise_()
        self.support_dialog.activateWindow()

    def start_reading_diagnostics(self, media: bool, seconds: int) -> None:
        try:
            target = (
                selected_recording_target(self.controller.capture_target)
                if media
                else None
            )
            self.reading_diagnostic_session = ReadingDiagnosticSession(
                get_local_data_directory() / "reading-diagnostics",
                self.generation_timelines,
                seconds=seconds,
                target=target,
            )
            if self.support_dialog is not None:
                self.support_dialog.set_reading_start_error("")
                self.support_dialog.refresh_reading_session()
            identity = (
                f" Window {target['window_id']}, PID {target['pid']}: {target['title']}."
                if target
                else ""
            )
            self.set_status("Diagnostic session started." + identity)
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to start diagnostic session")
            if self.support_dialog is not None:
                self.support_dialog.set_reading_start_error(
                    f"Unable to start diagnostics: {error}"
                )

    def _refresh_reading_diagnostic_status(self) -> None:
        session = self.reading_diagnostic_session
        if session is None or isinstance(session, SavedDiagnosticSession):
            return
        status = session.status()
        session_id = status.get("session_id")
        if (
            not isinstance(session_id, str)
            or status.get("media_status") not in {"degraded", "failed"}
            or session_id == self._reported_diagnostic_failure
        ):
            return
        self._reported_diagnostic_failure = session_id
        message = (
            "Diagnostic media recording is incomplete. Available media streams and "
            "Reading logs continue until Stop or the session deadline; open Support "
            "to inspect missing intervals or capture errors."
            if status.get("status") == "recording"
            else "Diagnostic media recording is incomplete; open Support to inspect missing intervals or capture errors."
        )
        self.support_log.add(
            "diagnostic-recording",
            message,
            session_id=status.get("session_id"),
            media_status=status.get("media_status"),
        )
        self.set_status(message)

    def stop_reading_diagnostics(self) -> None:
        if self.reading_diagnostic_session is not None and not isinstance(
            self.reading_diagnostic_session, SavedDiagnosticSession
        ):
            self.reading_diagnostic_session.stop()
            if self.support_dialog is not None:
                self.support_dialog.refresh_reading_session()

    def open_reading_diagnostics_folder(self) -> None:
        path = get_local_data_directory() / "reading-diagnostics"
        path.mkdir(parents=True, exist_ok=True)
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            self.show_error("Unable to open the diagnostic sessions folder")

    def refresh_diagnostic_history(self) -> None:
        if self.support_history_runner.active:
            self._diagnostic_history_pending = True
            return
        self._diagnostic_history_pending = False
        if self.support_dialog is not None:
            self.support_dialog.set_history_busy(True)
        self.support_history_runner.start(
            list_diagnostic_sessions,
            get_local_data_directory() / "reading-diagnostics",
        )

    def _diagnostic_history_finished(
        self, entries: list[DiagnosticSessionEntry] | None, error: Exception | None
    ) -> None:
        deleted_id = self._diagnostic_deletion_id
        self._diagnostic_deletion_id = None
        if self._shutting_down:
            return
        if deleted_id is not None and error is None:
            current = self.reading_diagnostic_session
            if current is not None and current.session_id == deleted_id:
                self.reading_diagnostic_session = None
        if self.support_dialog is not None:
            self.support_dialog.set_history_busy(False)
            if error is not None or deleted_id is not None:
                self.support_dialog.set_history_status(
                    f"Unable to {'delete session' if deleted_id else 'load session history'}: {error}"
                    if error
                    else ""
                )
            if entries is not None:
                self.support_dialog.set_diagnostic_sessions(entries)
            self.support_dialog.refresh_reading_session()
        if deleted_id is not None or self._diagnostic_history_pending:
            self.refresh_diagnostic_history()

    def delete_reading_diagnostics(self, session_id: str) -> None:
        if self.support_export_runner.active or self.support_history_runner.active:
            return
        current = self.reading_diagnostic_session
        if (
            current is not None
            and current.session_id == session_id
            and not isinstance(current, SavedDiagnosticSession)
            and not current.finished.is_set()
        ):
            return
        self._diagnostic_deletion_id = session_id
        if self.support_dialog is not None:
            self.support_dialog.set_history_busy(True)
            self.support_dialog.set_history_status("Deleting selected session...")
        self.support_history_runner.start(
            delete_saved_diagnostic_session,
            get_local_data_directory() / "reading-diagnostics",
            session_id,
        )

    def export_reading_diagnostics(self, session_id: str) -> None:
        if self.support_export_runner.active or self.support_history_runner.active:
            return
        session = load_saved_diagnostic_session(
            get_local_data_directory() / "reading-diagnostics", session_id
        )
        if session is None:
            self.support_export_finished(
                False, "Selected session is no longer available for export"
            )
            self.refresh_diagnostic_history()
            return
        self._start_support_export(session.directory / "support.zip", session)

    def open_support_diagnostics(self) -> None:
        try:
            self.open_diagnostics()
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to open live diagnostics")
            if self.support_dialog is not None:
                self.support_dialog.set_launcher_result(
                    "diagnostics", False, f"Unable to open live diagnostics: {error}"
                )
            return
        if self.support_dialog is not None:
            self.support_dialog.set_launcher_result(
                "diagnostics", True, "Live diagnostics opened in a separate window."
            )

    def open_support_settings_folder(self) -> None:
        try:
            path = self.open_settings_folder()
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to open settings folder")
            if self.support_dialog is not None:
                self.support_dialog.set_launcher_result(
                    "settings-folder",
                    False,
                    f"Unable to open the settings folder: {error}",
                )
            return
        if self.support_dialog is not None:
            self.support_dialog.set_launcher_result(
                "settings-folder", True, f"Settings folder opened: {path}"
            )

    def open_history(self) -> None:
        # Stop reading while history owns playback, then restore the prior live state.
        if getattr(self.controller, "is_one_shot_read_running", False) is True:
            self.set_status("Finish the current dialog read before opening history")
            return
        state = self._runtime_control_state()
        if self._needs_modal_stop(state):
            from_ocr = self.controller.allow_unscoped_live_reading is True
            self._stop_live_then(
                lambda: self._open_history_dialog(
                    state.live, paused=state.paused, from_ocr=from_ocr
                ),
                "Stopping reading before opening History...",
            )
            return
        self._open_history_dialog(False)

    def _open_history_dialog(
        self, resume_live: bool, *, paused: bool = False, from_ocr: bool = False
    ) -> None:
        if self._shutting_down:
            return
        generation = self._lifecycle_generation
        try:
            dialog = DialogueHistoryDialog(
                self.controller.history,
                self.controller.preview_voice,
                stop_handler=self.controller.stop_voice_preview,
                play_recording=self.controller.play_history_audio,
            )
            dialog.exec()
        finally:
            if (
                resume_live
                and self._lifecycle_is_current(generation)
                and not self.controller.is_live_running
            ):
                if paused:
                    if self._reading_window_available(self.controller.settings):
                        running = (
                            self.controller.start_live_from_ocr(paused=True)
                            if from_ocr
                            else self.controller.resume_paused_live()
                        )
                        self.signals.live_changed.emit(running)
                else:
                    self.toggle_live(from_ocr=from_ocr)

    def export_support_bundle(self) -> None:
        if (
            self.support_export_runner.active
            or self._diagnostic_deletion_id is not None
        ):
            if (
                not self.support_export_runner.active
                and self.support_dialog is not None
            ):
                self.support_dialog.set_export_result(
                    None, "Wait until session deletion finishes, then export again."
                )
            return
        path, _selected_filter = QFileDialog.getSaveFileName(
            None,
            "Export support bundle",
            "vntts-support.zip",
            "ZIP archives (*.zip)",
        )
        destination = support_bundle_path(path) if path else None
        if destination is None or not confirm_export_destination(
            None, Path(path).expanduser(), destination
        ):
            if self.support_dialog is not None:
                self.support_dialog.set_export_result(
                    None,
                    "Support report export cancelled.",
                )
            return
        if (
            self.support_export_runner.active
            or self._diagnostic_deletion_id is not None
        ):
            if (
                not self.support_export_runner.active
                and self.support_dialog is not None
            ):
                self.support_dialog.set_export_result(
                    None, "Wait until session deletion finishes, then export again."
                )
            return
        self._start_support_export(destination)

    def _start_support_export(
        self, destination: Path, session: SavedDiagnosticSession | None = None
    ) -> None:
        self.support_log.add("status", "Creating support bundle...")
        diagnostic = self.controller.get_latest_diagnostic()
        if self.support_dialog is not None:
            self.support_dialog.set_export_started()
        self.support_export_runner.start(
            self._build_support_bundle, str(destination), diagnostic, session
        )

    def _build_support_bundle(
        self,
        path: str,
        diagnostic: DiagnosticSnapshot | None,
        diagnostic_session: ReadingDiagnosticSession
        | SavedDiagnosticSession
        | None = None,
    ) -> str:
        active_settings = getattr(self.controller, "settings", None)
        return str(
            SupportBundleBuilder(
                self.settings,
                self.support_log,
                active_settings=active_settings
                if isinstance(active_settings, AppSettings)
                else None,
                diagnostic=diagnostic,
                diagnostic_session=diagnostic_session,
                generation_timelines=self.generation_timelines,
                session_timings=self.session_timings,
                previous_session=self.previous_session,
                audio_lifecycle=self.audio_lifecycle,
                voice_library=self.controller.voice_library,
                progress=self.signals.support_export_progress.emit,
            ).build(path)
        )

    def _support_export_progress(self, message: str) -> None:
        if not self._shutting_down and self.support_dialog is not None:
            self.support_dialog.set_export_progress(message)

    def _support_export_finished(
        self, output: str | None, error: Exception | None
    ) -> None:
        if self._shutting_down:
            return
        if error is None and output is not None:
            self.support_export_finished(True, output)
        else:
            self.support_export_finished(
                False, str(error or "No support bundle returned")
            )

    def support_export_finished(self, successful: bool, message: str) -> None:
        dialog = self.support_dialog
        if dialog is not None:
            dialog.set_export_result(successful, message)
        if successful:
            self.support_log.add("status", f"Support bundle saved to {message}")
            self.refresh_diagnostic_history()
            return

        failure = f"Support bundle export failed: {message}"
        self.support_log.add("error", failure)
        if dialog is not None and dialog.isVisible() and not dialog.isMinimized():
            return
        if self.tray.isVisible() and QSystemTrayIcon.supportsMessages():
            self._show_tray_notification(
                "Support report export failed",
                "Open Support and logs for details.",
                QSystemTrayIcon.MessageIcon.Critical,
                recovery="support",
            )
        else:
            self.set_status(failure)

    def open_macos_permissions(self) -> None:
        MacOSPermissionsDialog().exec()
        self._update_auto_advance_action()

    def open_settings_folder(self) -> Path:
        path = self._settings_path.parent
        path.mkdir(parents=True, exist_ok=True)
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            raise OSError("the operating system refused the folder-open request")
        return path

    def _set_controller_status(self, message: str) -> None:
        if (
            message
            in (
                READING_STOPPED_STATUS,
                AUTO_ADVANCE_DISPATCHED_STATUS,
                AUTO_ADVANCE_CONFIRMED_STATUS,
                AUTO_ADVANCE_HIDDEN_STATUS,
            )
            or self._lifecycle_is_current(self._profile_restart_generation)
            or (
                self._configuration_generation is not None
                and self._configuration_success_status is None
            )
        ):
            self.support_log.add("status", message)
            return
        self.set_status(message)

    def set_status(self, message: str | None, *, details: str | None = None) -> None:
        message = message or ""
        self.support_log.add("status", message if details is None else details)
        bounded = self._bounded_menu_text(playback_status_label(message))
        self.status_action.setText(bounded)
        self.status_action.setToolTip(message if details is None else details)
        self.tray.setToolTip(f"{application_name}\n{bounded}")
        self.dashboard.set_status(message, details=details)
        self._refresh_speech_runtime()
        self._apply_runtime_control_state(self._runtime_control_state())

    def record_audio_route(self, trace: AudioRouteTrace) -> None:
        self.support_log.add(
            "audio-route",
            trace.message(),
            **trace.support_fields(),
        )

    def set_screen_observation(self, observation: object) -> None:
        if (
            isinstance(observation, ScreenObservation)
            and observation.reader is self.controller.live_reader
            and observation.is_active()
            and not self._shutting_down
        ):
            self.dashboard.set_recognition(
                observation.text, uncertain=observation.uncertain
            )

    def set_dialog(self, character: str, text: str) -> None:
        if not text:
            self.dialog_action.setText("No text detected")
            self.dialog_action.setToolTip("")
            return
        dialogue = f"{character}: {text}"
        self.dialog_action.setText(self._bounded_menu_text(dialogue))
        self.dialog_action.setToolTip(dialogue)
        self._sync_recent_dialogue_source()
        self.dashboard.set_dialogue(character, text)
        self._apply_runtime_control_state(self._runtime_control_state())

    def _refresh_recent_dialogue(self) -> None:
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory) and not self._shutting_down:
            self._sync_recent_dialogue_source()
            self.dashboard.set_recent_dialogue(
                history.previous_lines(3, after=self._recent_dialogue_after)
            )

    def _dialogue_source(
        self,
    ) -> tuple[tuple[str | None, ...], tuple[int, int, str] | None]:
        # Two game windows can have the same title and saved settings.
        selected = getattr(self.controller, "selected_game_window", None)
        window = (
            selected.identity
            if self.settings.capture_mode == "window"
            and isinstance(selected, WindowInfo)
            else None
        )
        return self._playback_source(self.settings), window

    def _sync_recent_dialogue_source(self) -> None:
        source = self._dialogue_source()
        if source == self._recent_dialogue_source:
            return
        self._recent_dialogue_source = source
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory):
            entries = history.recent(1)
            self._recent_dialogue_after = entries[-1].id if entries else None
        self.dashboard.set_dialogue(None, None)
        self.dashboard.set_recent_dialogue([])

    @staticmethod
    def _bounded_menu_text(message: str, *, limit: int = 96) -> str:
        text = " ".join(message.split())
        if len(text) <= limit:
            return text
        return f"{text[: limit - 3].rstrip()}..."

    def _show_tray_notification(
        self,
        title: str,
        message: str,
        icon: QSystemTrayIcon.MessageIcon,
        *,
        recovery: str,
    ) -> None:
        self._notification_recovery = recovery
        self.tray.showMessage(
            self._bounded_menu_text(title, limit=64),
            self._bounded_menu_text(message, limit=180),
            icon,
        )

    def _activate_notification_recovery(self) -> None:
        recovery = self._notification_recovery
        self._notification_recovery = None
        if recovery == "full-controls":
            self.show_dashboard()
        elif recovery == "support":
            self.open_support_center()
        elif recovery == "audio-setup":
            self._open_audio_setup()
        elif recovery == "reading":
            self.show_dashboard()
            self.dashboard.show_reading()

    def _controller_configuration_actions(self) -> tuple[QAction, ...]:
        return (
            self.pregeneration_action,
            self.calibrate_action,
            self.story_area_action,
            self.diagnostics_action,
            self.readiness_action,
            self.settings_action,
            self.capture_settings_action,
            self.profiles_action,
            self.corrections_action,
            self.ocr_review_action,
            self.setup_action,
            self.assets_action,
            self.speaker_mapping_action,
            self.history_action,
        )

    def _runtime_control_state(
        self,
        *,
        enabled: bool | None = None,
        unavailable_reason: str | None = None,
    ) -> RuntimeControlState:
        initialization_needed = (
            not self._controller_ready
            or self._reading_window_retry_settings is not None
        )
        if enabled is None:
            enabled = (
                self._controller_ready
                and not self._controller_busy
                and not self._shutting_down
            )
        if self._capture_setup_pending and not self.settings.onboarding_completed:
            enabled = False
        loaded = getattr(self.controller, "settings", None)
        if enabled and isinstance(loaded, AppSettings):
            runtime_settings = (
                self._runtime_settings()
                if self._preparation_playback_active()
                else self._automatic_reading_settings()
            )
            if (
                self._reading_pack_identity(loaded)
                != self._reading_pack_identity(runtime_settings)
                and not self._preparation_playback_active()
            ) or loaded.live_sequence_mode != runtime_settings.live_sequence_mode:
                enabled = False
                initialization_needed = True
        if self._reading_window_retry_settings is not None:
            enabled = False
        snapshot = None
        reader = getattr(self.controller, "live_reader", None)
        snapshot_loader = getattr(self.controller, "runtime_control_snapshot", None)
        if callable(snapshot_loader):
            loaded = snapshot_loader()
            if isinstance(loaded, dict):
                snapshot = loaded
        snapshot_loader = getattr(reader, "runtime_control_snapshot", None)
        if snapshot is None and callable(snapshot_loader):
            loaded = snapshot_loader()
            if isinstance(loaded, dict):
                snapshot = loaded
        snapshot = snapshot or {}
        live = getattr(self.controller, "is_live_running", False)
        one_shot = getattr(self.controller, "is_one_shot_read_running", False)
        if self.narrator_dialog is not None:
            enabled = False
            unavailable_reason = (
                "Save or cancel your narrator selection in Voices before reading."
            )
        sequence_status = self.controller.get_live_sequence_status()
        indexed_current = isinstance(
            getattr(sequence_status, "indexed_current_event_id", None), str
        )
        read_shortcut, live_shortcut = self._shortcut_labels
        if (
            sys.platform == "darwin"
            and self.hotkey_listener is not None
            and not self.hotkey_listener.active
        ):
            read_shortcut = live_shortcut = ""
        return RuntimeControlState(
            read_shortcut=read_shortcut,
            live_shortcut=live_shortcut,
            ready=bool(enabled),
            can_initialize=bool(
                initialization_needed
                and not enabled
                and self.settings.onboarding_completed
                and not self._controller_busy
                and not self._shutting_down
                and (
                    not self.last_controller_error
                    or self._reading_window_retry_settings is not None
                )
                and not unavailable_reason
            ),
            indexed_current=indexed_current,
            live=live if isinstance(live, bool) else self._reported_live,
            starting=self._live_scope_generation is not None
            or bool(snapshot.get("starting", one_shot is True)),
            paused=bool(snapshot.get("paused", self._reported_speech_paused)),
            speaking=bool(snapshot.get("speaking", False)),
            speaking_character=str(snapshot.get("speaking_character") or ""),
            speaking_text=str(snapshot.get("speaking_text") or ""),
            audio_source=str(snapshot.get("audio_source") or ""),
            playback_voice=str(snapshot.get("playback_voice") or ""),
            reading_notice=str(snapshot.get("reading_notice") or ""),
            loading_voice=bool(
                self._controller_busy
                and (
                    self._initial_start_generation is not None
                    or self._configuration_restart
                )
            ),
            finding_current_line=self._live_scope_generation is not None,
            window_hint=(
                self._reading_window_hint
                if not unavailable_reason
                and not self._controller_busy
                and not self._shutting_down
                else None
            ),
            waiting_for_game=(
                self.live_scope_focus_timer.isActive()
                or (
                    live is True
                    and getattr(self.controller, "game_focused", True) is False
                )
            ),
            queued=bool(snapshot.get("queued", False)),
            output_interrupted=bool(snapshot.get("output_interrupted", False)),
            output_available=system_output_available(),
            transition=(
                "stopping"
                if self.live_stop_runner.active
                else "starting"
                if self._live_scope_generation is not None
                else None
            ),
            needs_readiness_check=bool(
                self.last_controller_error
                and self._reading_window_retry_settings is None
            ),
            unavailable_reason=(
                unavailable_reason
                or "Speech model and voices are loading. Controls will unlock "
                "automatically."
                if self._controller_busy
                else unavailable_reason or "VNTTS is shutting down."
                if self._shutting_down
                else unavailable_reason
                or self._reading_window_hint
                or (
                    f"{self.last_controller_error} Select Check readiness to recover."
                    if self.last_controller_error
                    else None
                )
            ),
        )

    def _apply_runtime_control_state(self, state: RuntimeControlState) -> None:
        self._presented_runtime_state = state
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.setEnabled(
                self.pregeneration_dialog.has_pending_work()
                or not self._controller_busy
            )
        controls = (
            (self.read_action, state.can_read),
            (self.live_action, state.can_toggle_live),
            (self.pause_action, state.can_pause),
        )
        for action, enabled in controls:
            action.setEnabled(enabled)
        self.read_action.setText(state.read_label)
        self.pause_action.setText(state.pause_label)
        set_action_icon(
            self.pause_action,
            "play" if state.paused or state.output_interrupted else "pause",
        )
        self.live_action.setText(
            "Cancel start"
            if state.transition == "starting"
            else "Stopping reading..."
            if state.transition == "stopping"
            else "Stop reading"
            if state.active
            else "Start reading"
        )
        set_action_icon(
            self.live_action,
            "x"
            if state.transition == "starting"
            else "square"
            if state.active
            else "play",
        )
        self.sequence_resync_action.setEnabled(state.ready)
        self.dashboard.set_runtime_controls(state)
        self.compact_controller.set_runtime_controls(state)
        self.read_action.setToolTip(self.dashboard.read_button.toolTip())
        live_hint = (
            self.live_action.text()
            if state.can_toggle_live
            else state.reason_for("live")
        )
        if state.can_toggle_live and state.live_shortcut:
            live_hint = f"{live_hint} ({state.live_shortcut})"
        self.live_action.setToolTip(live_hint)
        self.pause_action.setToolTip(self.dashboard.pause_button.toolTip())

    def _preparation_blocks_voice_changes(self) -> bool:
        preparation = self.pregeneration_dialog
        return bool(
            preparation is not None
            and preparation.has_pending_work()
            and not (
                preparation.generating is True
                or preparation.recovering is True
                or preparation.publishing_pack is True
            )
        )

    def _apply_preparation_reading_state(
        self, preparing: bool, choosing_voice: bool
    ) -> None:
        self._update_reading_setup_enabled()
        if preparing or choosing_voice:
            for button in self.dashboard.loading_blocked_buttons:
                if (
                    preparing
                    and not choosing_voice
                    and (
                        button is self.dashboard.settings_button
                        or (
                            button is self.dashboard.narrator_voice_button
                            and not self._preparation_blocks_voice_changes()
                        )
                    )
                ):
                    continue
                button.setEnabled(False)
        self.dashboard.character_browser.setEnabled(
            self.dashboard.narrator_voice_button.isEnabled()
        )

    def _update_reading_setup_enabled(self) -> None:
        self.dashboard.prepare_reading_button.setEnabled(
            not (
                self.live_stop_runner.active
                or self._controller_busy
                or self._shutting_down
                or self.narrator_dialog is not None
            )
        )

    def _apply_controller_action_state(self) -> None:
        self._sync_recent_dialogue_source()
        enabled = (
            self._controller_ready
            and not self._controller_busy
            and not self._shutting_down
        )
        self._apply_runtime_control_state(self._runtime_control_state(enabled=enabled))
        self.dashboard.set_loading(self._controller_busy)
        self._refresh_speech_runtime()
        preparing = (
            self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        )
        choosing_voice = self.narrator_dialog is not None
        self._apply_preparation_reading_state(preparing, choosing_voice)
        if enabled:
            resolve_voice = getattr(self.controller, "_resolve_voice_label", None)
            if callable(resolve_voice):
                try:
                    narrator = resolve_voice("Narrator")
                except Exception:
                    narrator = None
                if isinstance(narrator, str):
                    self.dashboard.set_speech_identity(
                        self._runtime_settings(), narrator
                    )
        else:
            from vntts.speech_presentation import narrator_voice_label

            library = getattr(self.controller, "voice_library", None)
            if isinstance(library, VoiceLibrary):
                self.dashboard.set_speech_identity(
                    self.settings, narrator_voice_label(self.settings, library)
                )
        configuration_enabled = not (
            self._controller_busy or self._shutting_down or preparing or choosing_voice
        )
        for action in self._controller_configuration_actions():
            action.setEnabled(configuration_enabled)
        voice_configuration_enabled = not (
            self._controller_busy
            or self._shutting_down
            or choosing_voice
            or self._preparation_blocks_voice_changes()
        )
        self.voice_preview_action.setEnabled(voice_configuration_enabled)
        self.speaker_mapping_action.setEnabled(voice_configuration_enabled)
        capture_configuration_enabled = not (
            self._controller_busy
            or self._shutting_down
            or choosing_voice
            or self.live_stop_runner.active
        )
        self.calibrate_action.setEnabled(capture_configuration_enabled)
        self._sync_story_reading_controls(capture_configuration_enabled)
        self.settings_action.setEnabled(capture_configuration_enabled)
        current_sequence_status = getattr(
            self.controller,
            "get_live_sequence_status",
            None,
        )
        if callable(current_sequence_status):
            sequence_status = current_sequence_status()
            if getattr(sequence_status, "mode", None) in {
                "off",
                "shadow",
                "audio-manual",
                "audio-auto",
            }:
                self.set_sequence_status(sequence_status)

    def _set_modal_launchers_enabled(self, enabled: bool) -> None:
        available = (
            bool(enabled)
            and not self._controller_busy
            and not self._shutting_down
            and self.narrator_dialog is None
        )
        self.voice_preview_action.setEnabled(available)
        self.speaker_mapping_action.setEnabled(available)
        self.history_action.setEnabled(available)
        self.calibrate_action.setEnabled(available)
        self._sync_story_reading_controls(available)
        self.settings_action.setEnabled(available)
        self.capture_settings_action.setEnabled(available)
        self.dashboard.settings_button.setEnabled(available)

    def _begin_controller_lifecycle(self, cancellation: Event | None = None) -> int:
        self._cancel_live_stop_continuation()
        self.resume_live_after_unknown_mapping = False
        self._configuration_after_apply = None
        self._resume_live_after_narrator = False
        if self.unknown_speaker_prompt is not None:
            self.unknown_speaker_prompt.close()
        self.voice_auditions.cancel_warmup()
        self._cancel_live_scope()
        self._cancel_diagnostics_refresh()
        if self.readiness_dialog is not None:
            self.readiness_dialog.suspend_checks()
        self.compact_controller.reset_session()
        self._lifecycle_generation = self.session_owner.begin(cancellation)
        self.last_controller_error = None
        self._speech_runtime_failure = ""
        self._reading_window_retry_settings = None
        self._reading_window_hint = None
        self._controller_busy = True
        self._apply_controller_action_state()
        self._update_auto_advance_action()
        return self._lifecycle_generation

    def _finish_controller_lifecycle(self) -> None:
        self._controller_busy = False
        if self._pocket_model_reload_pending:
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)
        self._bind_preparation_callbacks()
        self._apply_controller_action_state()
        self._update_auto_advance_action()
        if self.readiness_dialog is not None:
            generation = self._lifecycle_generation
            # Completion callbacks publish effective settings before checks resume.
            QTimer.singleShot(
                0, self, lambda: self._resume_readiness_checks(generation)
            )

    def _resume_readiness_checks(self, generation: int) -> None:
        if (
            self.readiness_dialog is not None
            and not self._controller_busy
            and self._lifecycle_is_current(generation)
        ):
            self.readiness_dialog.resume_checks(self._readiness_settings())

    def _lifecycle_is_current(self, generation: int | None) -> bool:
        return (
            isinstance(generation, int)
            and generation == self._lifecycle_generation
            and self.session_owner.is_current(generation)
            and not self._shutting_down
        )

    def set_ready(self, ready: bool) -> None:
        self._controller_ready = bool(ready)
        if ready:
            self.last_controller_error = None
        self._apply_controller_action_state()
        if not ready and self._reading_window_hint is None:
            self.set_status(self.last_controller_error or "Unable to start")

    def set_live(self, running: bool) -> None:
        self._reported_live = bool(running)
        self.live_action.setText("Stop reading" if running else "Start reading")
        set_action_icon(self.live_action, "square" if running else "play")
        self.dashboard.set_live(running)
        if running:
            self._resume_preparation_reading()
            self._apply_runtime_control_state(self._runtime_control_state())
        else:
            self._preparation_reading_session = None
            self._clear_preparation_reading_position()
            self.set_speech_paused(False)

    def set_speech_paused(self, paused: bool) -> None:
        if paused:
            self._cancel_focus_handoff()
        self._reported_speech_paused = bool(paused)
        self._apply_runtime_control_state(self._runtime_control_state())

    def show_error(
        self, message: str, *, summary: str | None = None, recovery: str = "support"
    ) -> None:
        logging.getLogger(__name__).error(
            "Application action failed: %s", message, exc_info=sys.exception()
        )
        self.support_log.add("error", message)
        self.compact_controller.set_warning(summary or message)
        if summary is None:
            self.set_status(message)
        else:
            self.set_status(summary, details=message)
        self._show_tray_notification(
            f"{application_name} needs attention",
            summary or "An error needs attention. Open Support and logs for details.",
            QSystemTrayIcon.MessageIcon.Critical,
            recovery=recovery,
        )

    def report_controller_error(self, error: BaseException) -> None:
        logging.getLogger(__name__).error("Controller operation failed", exc_info=error)
        if isinstance(error, RecognitionFilesUnavailable):
            self.signals.error_reported.emit(error)
            return
        message = format_runtime_error(error)
        self.last_controller_error = message
        self._moss_setup_required = isinstance(error, MossCppInstallRequired)
        self._speech_runtime_failure = (
            str(error) if isinstance(error, SpeechRuntimeError) else ""
        )
        self.signals.error_reported.emit(error)

    def _show_controller_error(self, error: BaseException) -> None:
        message = format_runtime_error(error)
        if isinstance(error, RecognitionFilesUnavailable):
            self.support_log.add("error", message)
            self._set_reading_status(error.recovery)
            return
        if (
            isinstance(error, SpeechRuntimeError)
            and self.controller.settings.speech_backend == POCKET_BACKEND
        ):
            self.model_setup.require_pocket_repair(str(error))
            self.support_log.add("error", message)
            self._set_reading_status("Pocket TTS needs repair. Open Settings > Models.")
            return
        hint = _window_recovery_hint(error)
        if hint is not None:
            if self._reading_window_retry_settings is None:
                loaded = self.controller.settings
                self._reading_window_retry_settings = (
                    loaded
                    if isinstance(loaded, AppSettings)
                    else self._runtime_settings()
                )
            if hint != self._reading_window_hint:
                self.support_log.add("error", message)
                reading_visible = (
                    self.dashboard.game_window.isVisible()
                    and not self.dashboard.isMinimized()
                )
                if not reading_visible:
                    self._show_tray_notification(
                        f"{application_name} needs attention",
                        hint,
                        QSystemTrayIcon.MessageIcon.Warning,
                        recovery="reading",
                    )
            self._reading_window_hint = hint
            if self.status_action.text():
                self.set_status("")
            if self.pregeneration_dialog is not None:
                self.pregeneration_dialog.set_reading_status(hint)
        else:
            self._reading_window_retry_settings = None
            self._reading_window_hint = None
            self.show_error(message)
        self._apply_controller_action_state()

    def _dispose_tray(self) -> None:
        self.tray.hide()
        self.menu.close()
        self.tray.deleteLater()
        self.menu.deleteLater()
        if self._application_menu_bar is not None:
            self._application_menu_bar.deleteLater()
            self._application_menu_bar = None

    def _close_retained_runtimes(self) -> None:
        self.controller.shutdown_complete.wait()
        try:
            self.voice_auditions.close()
            self.moss_runtime.shutdown()
            self.pocket_runtime.shutdown()
        finally:
            self._finish_timeline_persistence()

    def _finish_timeline_persistence(self) -> None:
        if self.controller.shutdown_complete.is_set():
            status = self.generation_timelines.close(timeout=1.0)
        else:
            # The retained-runtime owner will close after the last producer exits.
            status = self.generation_timelines.flush(timeout=1.0)
        if (
            status["pending"]
            or status["error_type"]
            or status["closed"]
            and status["writer_running"]
        ):
            logging.warning("Timeline report save did not finish: %s", status)

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self.speech_runtime_timer.stop()
        self._clear_preparation_reading_position()
        self._shutting_down = True
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory):
            history.changed_handler = None
        if self._settings_area_dialog is not None:
            self._settings_area_dialog.reject()
            self._settings_area_dialog = None
        if self.readiness_dialog is not None:
            self.readiness_dialog.close()
        self.voice_auditions.suspend()
        if self.narrator_dialog is not None:
            self.narrator_dialog.close()
        self._finish_narrator_playback_stop(False)
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.close()
        self._lifecycle_generation = self.session_owner.close()
        if self.reading_diagnostic_session is not None and not isinstance(
            self.reading_diagnostic_session, SavedDiagnosticSession
        ):
            self.reading_diagnostic_session.stop(timeout=15)
        self._cancel_shutdown_tasks()
        if self._story_importer is not None:
            self._story_importer.close()
        self._apply_controller_action_state()
        self.resume_live_after_unknown_mapping = False
        self._queued_unknown_speakers.clear()
        if self.unknown_speaker_prompt is not None:
            self.unknown_speaker_prompt.close()
            self.unknown_speaker_prompt = None
            self.unknown_speaker_choose_button = None
            self.unknown_speaker_continue_button = None
            self.unknown_speaker_cancel_button = None
        self.dashboard.keep_running_on_close = False
        self._dispose_tray()
        with QSignalBlocker(self.dashboard):
            self.dashboard.close()
        self.compact_controller.close()
        if self.diagnostics_dialog is not None:
            self.diagnostics_dialog.close()
        if self.hotkey_listener is not None:
            self.hotkey_listener.stop()
            self.hotkey_listener = None
        shutdown_complete = self.controller.shutdown_complete
        if shutdown_complete.is_set():
            self._close_retained_runtimes()
        else:
            Thread(
                target=self._close_retained_runtimes,
                name="retained-runtime-shutdown",
                daemon=True,
            ).start()

    def _cancel_shutdown_tasks(self) -> None:
        self._controller_busy = True
        self._cancel_focus_handoff()
        self.model_setup.shutdown()
        self._cancel_live_stop_continuation()
        self._live_stop_generation = None
        self.live_stop_runner.cancel()
        self._cancel_calibration()
        self._cancel_live_scope()
        self._cancel_diagnostics_refresh()
        self.initial_start_runner.cancel()
        self.profile_restart_runner.cancel()
        self.configuration_runner.cancel()
        self.onboarding_test_runner.cancel()
        self._onboarding_test_generation = None
        self.moss_runtime_runner.cancel()
        self.onboarding_cancel_event.set()

    @property
    def _quit_requested(self) -> bool:
        return self._quit_phase is not _QuitPhase.IDLE

    def request_quit(self) -> None:
        if self._shutting_down:
            return
        if not self._quit_requested:
            self._continue_quit()
        if self._quit_phase is not _QuitPhase.QUEUED:
            # A native close can hide the dashboard after a modal prompt returns.
            QTimer.singleShot(0, self.dashboard, self.dashboard.show)

    def _continue_quit(self) -> None:
        if self._shutting_down:
            return
        # A hidden embedded dialog may never finish via close(). Set its phase
        # before reject(), which may finish synchronously or wait for a worker.
        if self.narrator_dialog is not None:
            self._quit_phase = _QuitPhase.CLOSING_VOICES
            self.dashboard.show_voices()
            self.set_status("Cancelling voice preview before quitting...")
            self.narrator_dialog.reject()
            return
        if self.pregeneration_dialog is not None:
            self._quit_phase = _QuitPhase.CLOSING_STORIES
            self.dashboard.show_stories()
            self.set_status(
                "Closing story preparation safely; completed audio stays saved."
            )
            self.pregeneration_dialog.reject()
            return
        # Let both dialog completion and native close events unwind first.
        self._quit_phase = _QuitPhase.QUEUED
        QTimer.singleShot(0, self.application, self.application.quit)


def _worker_exit_code(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Worker returned a non-integer exit code")
    return value


def _dispatch_application_worker(
    arguments: argparse.Namespace, qt_arguments: list[str], release_smoke: bool
) -> int | None:
    if (
        arguments.game_content_import_worker == "reverse1999"
        or arguments.source_audio_publisher_worker == "duration"
    ):
        from vntts.worker_stdio import restore_worker_stdio

        restore_worker_stdio()
    if arguments.game_content_import_worker == "reverse1999":
        from r1999extractor.bootstrap import main as reverse1999_bootstrap_main

        return _worker_exit_code(reverse1999_bootstrap_main(qt_arguments))
    if arguments.source_audio_publisher_worker == "duration":
        from r1999extractor.source_audio_duration import main as duration_main

        return _worker_exit_code(duration_main(qt_arguments))
    if arguments.source_audio_publisher_worker == "semantics":
        from vntts.source_audio_worker import main as semantics_main

        return _worker_exit_code(semantics_main())
    if arguments.offline_generation_worker:
        from vntts.authoring.cli_generation import main as generation_main

        return generation_main(qt_arguments)
    if arguments.prepared_sequence_worker:
        from r1999extractor.live_sequence import main as live_sequence_main

        return _worker_exit_code(live_sequence_main(qt_arguments))
    if arguments.package_self_test:
        if arguments.package_self_test == "ocr":
            return run_package_ocr_self_test(
                arguments.package_self_test_report
            ).exit_code
        return run_package_self_test(arguments.package_self_test_report).exit_code
    if release_smoke:
        return run_release_smoke_test(
            image_path=arguments.release_smoke_test_image,
            window_title=arguments.release_smoke_test_window_title,
            report_path=arguments.release_smoke_test_report,
            model_name=(
                arguments.release_smoke_test_model
                if arguments.release_smoke_test_model is not None
                else default_smoke_test_model
            ),
            expected_speaker=arguments.release_smoke_test_expected_speaker,
            auto_advance_expected_text=(
                arguments.release_smoke_test_auto_advance_expected_text
            ),
        ).exit_code

    return None


def main(argv: Sequence[str] | None = None) -> int:
    started_at = monotonic()
    freeze_support()
    parser = argparse.ArgumentParser(
        prog="vntts-app",
        description="Run the VNTTS desktop application.",
    )
    parser.add_argument(
        "--timeline-journal",
        metavar="NEW_JSONL",
        help="Opt in to a bounded identity/timing journal in a new file (no dialogue or pixels).",
    )
    parser.add_argument(
        "--package-self-test", nargs="?", const="full", choices=("full", "ocr")
    )
    parser.add_argument("--package-self-test-report")
    configure_release_smoke_arguments(parser)
    parser.add_argument(
        "--game-content-import-worker",
        choices=("reverse1999",),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--source-audio-publisher-worker",
        choices=("duration", "semantics"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--offline-generation-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--prepared-sequence-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    arguments, qt_arguments = parser.parse_known_args(
        sys.argv[1:] if argv is None else argv
    )
    release_smoke = any(
        value is not None
        for name, value in vars(arguments).items()
        if name.startswith("release_smoke_test_")
    )
    try:
        configure_bundled_dependencies()
    except Exception:
        try:
            configure_application_error_log(get_local_data_directory() / "errors.log")
        except Exception:
            logging.getLogger(__name__).exception(
                "Unable to configure application error log"
            )
        logging.getLogger(__name__).exception(
            "Unable to configure bundled dependencies"
        )
        raise
    worker_result = _dispatch_application_worker(arguments, qt_arguments, release_smoke)
    if worker_result is not None:
        return worker_result

    with capture_unhandled_errors():
        if data_folder_move_needed() or not data_folder_available():
            configure_fatal_crash_log(relocation_crash_log())
        else:
            root = get_local_data_directory()
            configure_application_error_log(root / "errors.log")
            configure_fatal_crash_log(root / "fatal-crashes.log")
        enable_windows_dpi_awareness()
        application = QApplication.instance()
        if not isinstance(application, QApplication):
            application = QApplication([sys.argv[0], *qt_arguments])
        application.setApplicationName(application_name)
        application.setQuitOnLastWindowClosed(False)
        install_north_theme(application)
        try:
            with desktop_storage_lock():
                return _run_desktop(application, arguments, started_at=started_at)
        except AdvisoryLockBusyError:
            QMessageBox.warning(None, application_name, "VNTTS is already running.")
            return 1


def _startup_storage_task(label: str, action: Callable[[], None]) -> Exception | None:
    progress = QProgressDialog(label, "", 0, 0)
    progress.setCancelButton(None)
    progress.setWindowTitle("Data folder")
    progress.setWindowModality(Qt.WindowModality.ApplicationModal)
    progress.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
    loop = QEventLoop()
    runner = LatestTaskRunner(progress)
    failure: Exception | None = None

    def finished(_result: object, error: Exception | None) -> None:
        nonlocal failure
        failure = error
        loop.quit()

    runner.finished.connect(finished)
    progress.show()
    runner.start(action)
    loop.exec()
    progress.close()
    return failure


def _move_data_at_startup() -> None:
    if not data_folder_move_needed():
        return
    failure = _startup_storage_task(
        "Moving application data...", apply_pending_data_folder_move
    )
    if failure is not None:
        try:
            cancel_data_folder_move()
        except OSError:
            logging.getLogger(__name__).exception(
                "Unable to clear the data folder request"
            )
        QMessageBox.warning(None, "Could not move the data folder", str(failure))


def _run_desktop(
    application: QApplication, arguments: argparse.Namespace, *, started_at: float
) -> int:
    _move_data_at_startup()
    if not data_folder_available():
        QMessageBox.warning(
            None,
            "Data folder unavailable",
            "Reconnect the drive containing the VNTTS data folder and reopen the app.",
        )
        return 1
    from vntts.model_assets import ModelAssetManager
    from vntts.storage import apply_pending_cleanup, cleanup_pending

    # The Hub SDK captures HF_HOME at first import, including its OAuth refresh files.
    ModelAssetManager().configure_huggingface_environment()
    if cleanup_pending():
        failure = _startup_storage_task(
            "Removing saved audio...", apply_pending_cleanup
        )
        if failure is not None:
            QMessageBox.warning(None, "Audio cleanup could not finish", str(failure))
    configure_application_error_log(get_local_data_directory() / "errors.log")
    from vntts.system_audio import initialize_audio_device_monitor

    initialize_audio_device_monitor()
    tray_application = TrayApplication(application, desktop_started_at=started_at)
    with (
        cleanup_on_exit(
            tray_application._finish_timeline_persistence,
            description="Timeline snapshot persistence flush",
        ),
        cleanup_on_exit(
            lambda: tray_application.generation_timelines.stop_acquisition(
                timeout=0.25
            ),
            description="Timeline acquisition stop",
        ),
        cleanup_on_exit(tray_application.shutdown, description="Application shutdown"),
    ):
        if arguments.timeline_journal is not None:
            tray_application.generation_timelines.start_acquisition(
                arguments.timeline_journal
            )
        tray_application.start()
        return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
