import argparse
import logging
import sys
from collections.abc import Callable, Sequence
from functools import partial
from multiprocessing import freeze_support
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

# Frozen multiprocessing children must dispatch before importing the desktop UI.
if getattr(sys, "frozen", False):
    freeze_support()

if __name__ == "__main__" and sys.argv[1:] == ["--huggingface-sign-in"]:
    from vntts.worker_stdio import restore_worker_stdio

    restore_worker_stdio(include_stdin=True)
    from vntts.speech.backends.pocket.model_worker import main as hub_setup_main

    hub_setup_main()
    raise SystemExit(0)

if __name__ == "__main__" and sys.argv[1:] == ["--x11-capture-worker"]:
    from vntts.capture.x11_worker import main as x11_capture_worker_main

    raise SystemExit(x11_capture_worker_main())

from pynput import keyboard
from PySide6.QtCore import (
    QEvent,
    QEventLoop,
    QObject,
    QPointF,
    QRectF,
    QSignalBlocker,
    Qt,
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
    QApplication,
    QDialog,
    QInputDialog,
    QMenu,
    QMenuBar,
    QMessageBox,
    QProgressDialog,
    QStyle,
    QSystemTrayIcon,
    QWidget,
)
from shiboken6 import isValid

from vntts.action_icons import set_action_icon
from vntts.advisory_lock import AdvisoryLockBusyError
from vntts.application_bundle import configure_bundled_dependencies
from vntts.application_directories import application_name
from vntts.application_lifecycle import ApplicationLifecycle, QuitPhase
from vntts.asset_ui import AssetManagerDialog
from vntts.async_ui import LatestTaskRunner
from vntts.audio.runtime import AudioRuntimeUnavailable, check_audio_runtime
from vntts.capture.backends.windows import enable_windows_dpi_awareness
from vntts.capture.targets import WindowCaptureTarget, list_windows
from vntts.capture.window import (
    WindowCaptureError,
    WindowGeometry,
    WindowInfo,
)
from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.configuration_apply import ConfigurationApplyMixin
from vntts.controller import (
    AUTO_ADVANCE_CONFIRMED_STATUS,
    AUTO_ADVANCE_DISPATCHED_STATUS,
    AUTO_ADVANCE_HIDDEN_STATUS,
    AppController,
)
from vntts.controller_components import READING_STOPPED_STATUS
from vntts.dashboard_ui import (
    CompactController,
    ControlDashboard,
)
from vntts.data_folder import (
    apply_pending_data_folder_move,
    cancel_data_folder_move,
    data_folder_available,
    data_folder_move_needed,
    desktop_storage_lock,
    relocation_crash_log,
)
from vntts.dialog_capture import format_runtime_error
from vntts.durable_settings import (
    DurableSettingsMixin,
    remembered_capture_areas,
    remembered_game_content,
)
from vntts.fatal_crashes import configure_fatal_crash_log
from vntts.history import DialogueHistory
from vntts.history_ui import DialogueHistoryDialog
from vntts.hotkey_ui import HotkeyRecorder, hotkey_display_text
from vntts.hotkeys import validate_hotkey_assignments
from vntts.macos import configure_macos_launch_at_login
from vntts.macos_hotkeys import MacOSHotkeys
from vntts.macos_ui import MacOSPermissionsDialog
from vntts.model_download_ui import ModelSetup
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.ocr.regions import (
    CaptureRegionNeedsCalibration,
)
from vntts.ocr.ui.corrections import OCRCorrectionsDialog
from vntts.ocr.ui.review import OCRReviewDialog
from vntts.onboarding import OnboardingDiagnostics
from vntts.package_self_test import run_package_ocr_self_test, run_package_self_test
from vntts.player_session import PlayerSessionOwner
from vntts.profiles import GameProfileStore, resolve_capture_calibration
from vntts.profiles_ui import GameProfilesDialog
from vntts.readiness_ui import ReadinessDialog
from vntts.reading.audio_routes import AudioRouteTrace
from vntts.reading.auto_advance_policy import (
    auto_advance_control_state,
)
from vntts.reading.content.story_content import GameContent
from vntts.reading.live_ocr.contracts import ScreenObservation
from vntts.reading.status import RuntimeControlState
from vntts.reading.stop import ReadingStop, ReadingStopCoordinator, stop_reading
from vntts.reading.ui.calibration import ReadingCalibration
from vntts.reading.ui.controls import ReadingControls
from vntts.reading.ui.diagnostics import LiveDiagnostics
from vntts.reading.ui.preparation import (
    PreparationReadingSession,
    ordinary_runtime_settings,
    playback_source,
)
from vntts.reading.ui.scope import LiveScopeController
from vntts.reading.ui.sessions import DiagnosticSessions
from vntts.reading.ui.setup import ReadingSetupController
from vntts.reading.ui.startup import ReadingStartupController, window_recovery_hint
from vntts.reading_diagnostics import record_diagnostic_event
from vntts.release_smoke_test import (
    configure_release_smoke_arguments,
    default_smoke_test_model,
    run_release_smoke_test,
)
from vntts.runtime_config import get_hotkey, get_live_hotkey
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    get_local_data_directory,
    get_settings_path,
    is_live_sequence_audio_mode,
    load_app_settings,
    pending_setup_path,
    user_preferences,
)
from vntts.settings_ui.dialog import SettingsDialog
from vntts.speaker_mapping_ui import SpeakerMappingController
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.speech.backends.moss.runtime import RetainedMossRuntime
from vntts.speech.errors import SpeechRuntimeError
from vntts.speech.model_choices import POCKET_BACKEND
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.presentation import (
    playback_status_label,
    speech_runtime_label,
)
from vntts.speech.worker.factories import (
    RetainedWorkerRuntime,
    create_pocket_worker_backend,
)
from vntts.support import (
    DesktopSessionTimingLog,
    GenerationTimelineLog,
    RuntimeSupportLog,
    SupportDocument,
    capture_unhandled_errors,
    configure_application_error_log,
    configure_audio_lifecycle_log,
    configure_game_import_log,
    configure_generation_stall_log,
    configure_native_speech_log,
    configure_performance_log,
    configure_pregeneration_support,
    preserve_previous_session,
    record_background_operation,
)
from vntts.support_ui import SupportCenterDialog
from vntts.theme import (
    install_north_theme,
    set_north_theme_mode,
)
from vntts.versioned_json import file_revision
from vntts.voice_editor import VoiceEditorController

if TYPE_CHECKING:
    from vntts.game_narrator_ui import GameNarratorDialog
    from vntts.games.reverse1999.importer import Reverse1999GameImporter
    from vntts.pregeneration.playback.coordinator import (
        VoiceAuditionCoordinator,
        VoiceAuditionSession,
    )
    from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog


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


class AppSignals(QObject):
    status_changed = Signal(str)
    playback_state_changed = Signal()
    dialog_changed = Signal(str, str)
    history_changed = Signal()
    screen_observation_changed = Signal(object)
    ready_changed = Signal(bool)
    live_changed = Signal(bool)
    speech_paused_changed = Signal(bool)
    error_reported = Signal(int, object)
    diagnostics_changed = Signal(object)
    sequence_status_changed = Signal(object)
    hotkeys_requested = Signal()
    read_requested = Signal()
    live_requested = Signal()
    unknown_speaker = Signal(str)


class TrayApplication(ConfigurationApplyMixin, DurableSettingsMixin, QObject):
    controller: AppController
    dashboard: ControlDashboard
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

        if (
            profile_store is not None
            and pending_setup_path(self._settings_path).exists()
        ):
            from vntts.setup_commit import recover_setup

            recover_setup(self._settings_path, profile_store)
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
        runtime_settings = ordinary_runtime_settings(self.settings)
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
        self.diagnostic_sessions = DiagnosticSessions(
            self,
            get_local_data_directory() / "reading-diagnostics",
            restore=uses_saved_settings,
        )
        self.moss_runtime = moss_runtime or RetainedMossRuntime()
        self.pocket_runtime = pocket_runtime or RetainedWorkerRuntime(
            "pocket-tts",
            backend_factory=partial(create_pocket_worker_backend, allow_download=False),
        )
        self._voice_auditions: VoiceAuditionCoordinator | None = None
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
        self.reading_controls = ReadingControls(self)
        self.live_stop_runner.activeChanged.connect(
            self.reading_controls.stop_activity_changed
        )
        self._live_stop_error_status: str | None = None
        self.reading_calibration = ReadingCalibration(self)
        self.profile_restart_runner = LatestTaskRunner(self)
        self.profile_restart_runner.finished.connect(self._profile_restart_finished)
        self.reading_startup = ReadingStartupController(self)
        self.reading_setup = ReadingSetupController(self)
        self.live_scope = LiveScopeController(self)
        self._focus_handoff_cancel = Event()
        self.focus_handoff_runner = LatestTaskRunner(self)
        self.focus_handoff_runner.finished.connect(self._finish_focus_handoff)
        self.live_diagnostics = LiveDiagnostics(self)
        self.moss_runtime_runner = LatestTaskRunner(self)
        self.moss_runtime_runner.finished.connect(self._moss_runtime_finished)
        self._profile_restart_generation: int | None = None

    def _initialize_session_state(
        self,
        profile_store: GameProfileStore | None,
        correction_store: OCRCorrectionStore | None,
    ) -> None:
        self.lifecycle = ApplicationLifecycle(self.session_owner)
        self.reading_stop = ReadingStopCoordinator(self.lifecycle)
        self._capture_setup_pending = (
            self._settings_revision is not None
            and self.settings.capture_mode == "screen"
            and not self.settings.onboarding_completed
        )
        self._pocket_model_reload_pending = False
        self.correction_store = correction_store or OCRCorrectionStore.load()
        self.hotkey_listener: MacOSHotkeys | keyboard.GlobalHotKeys | None = None
        self._shortcut_labels = ("", "")
        self._hotkeys_waiting_for_editor = False
        self._hotkeys_deferred = False
        self.readiness_dialog: ReadinessDialog | None = None
        self.pregeneration_dialog: OfflineAudioPreparationDialog | None = None
        self.preparation_reading = PreparationReadingSession(
            self,
            self.controller,
            preferences=lambda: self.settings,
            panel=lambda: self.pregeneration_dialog,
        )
        self._story_importer: Reverse1999GameImporter | None = None
        self.support_dialog: SupportCenterDialog | None = None
        self.voice_editor = VoiceEditorController(self)
        self._voices_landing_session: VoiceAuditionSession | None = None
        self.speaker_mapping = SpeakerMappingController(self)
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
        self.calibrate_action = QAction("Edit reading areas…", self)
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
            (self.speaker_mapping.action, "settings"),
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
            not runtime_settings.read_screen_pages
            and is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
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
        self.setup_menu.addAction(self.settings_action)
        self.setup_menu.addAction(self.profiles_action)
        self.setup_menu.addSeparator()
        self.setup_menu.addAction(self.assets_action)
        self.setup_menu.addAction(self.moss_runtime_action)
        self.setup_menu.addAction(self.voice_preview_action)
        self.setup_menu.addAction(self.speaker_mapping.action)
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
        self.read_action.triggered.connect(self.reading_controls.read_presented)
        self.show_dashboard_action.triggered.connect(self.show_dashboard)
        self.show_compact_action.triggered.connect(self.show_compact_controls)
        self.live_action.triggered.connect(self.reading_controls.toggle_presented)
        self.pause_action.triggered.connect(self.reading_controls.toggle_pause)
        self.sequence_resync_action.triggered.connect(self.choose_sequence_position)
        self.sequence_expected_action.triggered.connect(
            self.choose_expected_sequence_event
        )
        self.auto_advance_action.toggled.connect(self.toggle_auto_advance)
        self.calibrate_action.triggered.connect(self.reading_calibration.start)
        self.diagnostics_action.triggered.connect(self.live_diagnostics.open)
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
        self.history_action.triggered.connect(self.open_history)
        self.support_action.triggered.connect(self.open_support_center)
        self.macos_permissions_action.triggered.connect(self.open_macos_permissions)
        self.settings_folder_action.triggered.connect(self.open_settings_folder)
        self.quit_action.triggered.connect(self.request_quit)
        self.tray.messageClicked.connect(self._activate_notification_recovery)
        self._update_auto_advance_action()

    def _connect_application_signals(self) -> None:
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
        self.signals.diagnostics_changed.connect(self.live_diagnostics.update)
        self.signals.sequence_status_changed.connect(
            self.reading_controls.set_sequence_status
        )
        self.signals.hotkeys_requested.connect(self.schedule_hotkeys)
        if sys.platform == "darwin":
            self.application.focusChanged.connect(self._hotkey_editor_focus_changed)
        self.signals.read_requested.connect(
            self.read_once, Qt.ConnectionType.QueuedConnection
        )
        self.signals.live_requested.connect(
            self.toggle_live, Qt.ConnectionType.QueuedConnection
        )
        self.signals.unknown_speaker.connect(self.speaker_mapping.offer)
        self.application.aboutToQuit.connect(self.shutdown)
        self.reading_controls.set_sequence_status(
            self.controller.get_live_sequence_status()
        )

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
        self.dashboard.read_requested.connect(self.reading_controls.read_presented)
        self.dashboard.live_requested.connect(self.reading_controls.toggle_presented)
        self.dashboard.pause_requested.connect(self.reading_controls.toggle_pause)
        self.dashboard.auto_advance_requested.connect(self.toggle_auto_advance)
        self.dashboard.reading_setup_requested.connect(
            lambda: self.prepare_reading(
                start_live=True,
                reading_settings=self.reading_startup.retry_settings,
                reveal_game=self.dashboard.focus_game_on_start.isChecked(),
            )
        )
        self.dashboard.sequence_resync_requested.connect(self.choose_sequence_position)
        self.dashboard.sequence_expected_requested.connect(
            self.choose_expected_sequence_event
        )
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
        self.dashboard.check_dialogue_area_requested.connect(
            self.reading_calibration.start
        )
        self.dashboard.quit_requested.connect(self.request_quit)
        self.dashboard.hidden_to_background.connect(self.notify_background_mode)
        self.compact_controller.read_requested.connect(
            self.reading_controls.read_presented
        )
        self.compact_controller.live_requested.connect(
            self.reading_controls.toggle_presented
        )
        self.compact_controller.pause_requested.connect(
            self.reading_controls.toggle_pause
        )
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
            self._ensure_story_library()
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
        if self.reading_setup.wizard is not None or self.narrator_dialog is not None:
            self.set_status(
                "Finish or cancel the open setup or voice editor before changing the capture source."
            )
            return
        if (
            not self.lifecycle.can_begin_stop
            or self.live_stop_runner.active
            or self.reading_calibration.active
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
        self.speaker_mapping.cancel_recovery()
        self.voice_editor.cancel_resume()
        self.live_scope.cancel()
        self.suspend_voice_auditions()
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
        retry_settings = self.reading_startup.retry_for_capture(candidate)
        self.settings = candidate
        self._capture_setup_pending = not candidate.onboarding_completed
        if window is not None:
            self.controller.select_game_window(window)
        self.compact_controller.reset_session()
        self._sync_recent_dialogue_source()
        self.dashboard.set_recognition(None)
        self.dashboard.set_configuration(self._runtime_settings())
        self._update_auto_advance_action()
        self._start_configuration_apply(
            self.settings,
            progress_status="Applying the selected capture source...",
            success_status="Game window selected."
            if window is not None
            else "Screen region selected.",
        )
        if retry_settings is not None:
            self.reading_startup.retry_settings = retry_settings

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
            if self.lifecycle.shutting_down
            else retained or getattr(self.controller, "speech_backend", None)
        )

    def _refresh_speech_runtime(self) -> None:
        reading = self.reading_controls.refresh_playback()
        preparing = bool(
            self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        )
        self._update_speech_runtime(reading, preparing)

    def _update_speech_runtime(
        self, reading: RuntimeControlState, preparing: bool
    ) -> None:
        self.diagnostic_sessions.report_media_failure()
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
        enabled = not (
            self.moss_runtime_runner.active
            or self.lifecycle.busy
            or reading.active
            or reading.transition is not None
            or preparing
            or self.lifecycle.shutting_down
        )
        self.moss_runtime_action.setEnabled(enabled)
        self.moss_runtime_action.setToolTip(
            "Load or release the model for the saved live reading engine."
            if enabled
            else "Wait for model loading to finish."
            if self.moss_runtime_runner.active
            else "Stop reading and finish the current operation to manage OpenMOSS."
        )

    @property
    def voice_auditions(self) -> VoiceAuditionCoordinator:
        if self._voice_auditions is None:
            from vntts.pregeneration.playback.audition import (
                VoiceAuditionPreviewService,
            )
            from vntts.pregeneration.playback.coordinator import (
                VoiceAuditionCoordinator,
            )

            self._voice_auditions = VoiceAuditionCoordinator(
                VoiceAuditionPreviewService(
                    backend_factory=self.moss_runtime.benchmark_backend
                ),
                background_available=self._voice_audition_background_available,
            )
        return self._voice_auditions

    def suspend_voice_auditions(self) -> None:
        if self._voice_auditions is not None:
            self._voice_auditions.suspend()

    def _cancel_audition_warmup(self) -> None:
        if self._voice_auditions is not None:
            self._voice_auditions.cancel_warmup()

    def _voice_audition_background_available(self) -> bool:
        dialog = self.pregeneration_dialog
        reading = self.reading_controls.state()
        return (
            self.lifecycle.accepting_actions
            and not reading.active
            and reading.transition is None
            and (dialog is None or not dialog.workflow.audio_active)
        )

    def toggle_moss_runtime(self) -> None:
        self._refresh_speech_runtime()
        if (
            self.settings.speech_backend != "moss-tts"
            or not self.moss_runtime_action.isEnabled()
        ):
            return
        if self.moss_runtime.loaded:
            self.suspend_voice_auditions()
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
        elif not self.lifecycle.shutting_down:
            self.set_status("OpenMOSS is loaded and ready.")
        self._refresh_speech_runtime()

    def _update_auto_advance_action(self) -> None:
        settings = self._runtime_settings()
        allowed, _enabled, reason = auto_advance_control_state(
            settings.capture_mode,
            settings.live_sequence_mode,
            settings.auto_advance_enabled,
            detect_anecdotes=settings.detect_anecdotes,
            read_screen_pages=settings.read_screen_pages,
        )
        self.auto_advance_action.blockSignals(True)
        self.auto_advance_action.setChecked(settings.auto_advance_enabled)
        self.auto_advance_action.blockSignals(False)
        availability_reason = (
            reason
            if not allowed
            else (
                "Reading controls are updating. Try again when ready."
                if self.lifecycle.busy
                else ""
            )
        )
        availability_reason = (
            self.dashboard.auto_advance_save_error or availability_reason
        )
        self.auto_advance_action.setEnabled(allowed and not self.lifecycle.busy)
        self.auto_advance_action.setToolTip(availability_reason or reason)
        self.auto_advance_reason_action.setText(availability_reason)
        self.auto_advance_reason_action.setVisible(bool(availability_reason))
        self.dashboard.set_auto_advance_configuration(
            settings, busy=self.lifecycle.busy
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
        QTimer.singleShot(0, self, self._check_startup_audio)

    def _check_startup_audio(self) -> None:
        self.session_timings.mark("desktop-event-loop-ready")
        self._audio_runtime_available()

    def _ensure_story_library(self) -> None:
        if (
            self.dashboard.sections.currentWidget() is self.dashboard.stories_stack
            and self.pregeneration_dialog is None
        ):
            self.open_pregeneration(show=False)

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

    def _runtime_settings(self, settings: AppSettings | None = None) -> AppSettings:
        return self.preparation_reading.runtime_settings(settings)

    def prepare_reading(
        self,
        *,
        start_live: bool = False,
        require_preparation: bool = False,
        reading_settings: AppSettings | None = None,
        reveal_game: bool = False,
    ) -> None:
        self.reading_startup.prepare(
            start_live=start_live,
            require_preparation=require_preparation,
            reading_settings=reading_settings,
            reveal_game=reveal_game,
        )

    def _set_reading_status(self, message: str) -> None:
        settings = self.settings
        if settings.onboarding_completed and (
            settings.discover_text_layouts or settings.read_screen_pages
        ):
            story_area = None
            if settings.discover_text_layouts:
                try:
                    story_area = self.controller._story_region()
                except CaptureRegionNeedsCalibration:
                    pass
            if story_area is None:
                if settings.read_screen_pages:
                    message += " Set a scene area and enable scene text in Settings to read scrolling pages."
                else:
                    message += (
                        " Reading uses the dialogue box. To include scene text, "
                        "edit the reading areas in Settings."
                    )
        self.set_status(message)
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.set_reading_status(message)

    def schedule_hotkeys(self) -> None:
        if self.lifecycle.closing:
            self._hotkeys_deferred = True
            return
        QTimer.singleShot(250, self, self._start_hotkeys_safely)

    def _start_hotkeys_safely(self) -> None:
        if self.lifecycle.closing:
            self._hotkeys_deferred = True
            return
        try:
            self.start_hotkeys()
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            self.show_error(f"Unable to register hotkeys: {error}")
        else:
            self.reading_controls.refresh_playback()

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
        if self.lifecycle.shutting_down:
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

    def read_once(self, *, indexed_current: bool | None = None) -> None:
        requested_at = monotonic()
        if self.lifecycle.closing or QApplication.activeModalWidget() is not None:
            return
        state = self.reading_controls.state()
        if indexed_current is not None and indexed_current != state.indexed_current:
            self.reading_controls.present(state)
            return
        if not state.can_read:
            return
        if not self._audio_runtime_available():
            return
        self.session_timings.begin_reading(requested_at)
        self.suspend_voice_auditions()
        self.preparation_reading.resume()
        if state.indexed_current:
            self.controller.read_indexed_current_dialogue()
        else:
            self.controller.read_once()
        self.reading_controls.refresh()

    def toggle_live(
        self,
        *,
        start_only: bool = False,
        window_checked: bool = False,
        from_ocr: bool = False,
        reveal_game: bool = False,
    ) -> bool:
        # Coalesce repeated shortcuts during startup. The visible Cancel
        # action goes directly to _request_stop_reading via toggle_presented.
        if self.lifecycle.closing or self.lifecycle.reading_start is not None:
            return False
        state = self.reading_controls.state()
        if state.transition == "stopping":
            return False
        if state.active or state.transition == "starting":
            if start_only:
                self.reading_controls.present(state)
            else:
                self._request_stop_reading()
            return False
        if self.lifecycle.busy or self.narrator_dialog is not None:
            return False
        if QApplication.activeModalWidget() is not None:
            self.set_status("Close the dialog before reading")
            return False
        if self._capture_setup_pending and not self.settings.onboarding_completed:
            self.prepare_reading(start_live=True)
            return False
        if not state.can_toggle_live:
            return False
        return self.reading_startup.start_live(
            can_initialize=state.can_initialize,
            window_checked=window_checked,
            from_ocr=from_ocr,
            reveal_game=reveal_game,
        )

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

    def _toggle_controller_live(self) -> bool:
        self.suspend_voice_auditions()
        self.preparation_reading.resume()
        running = self.controller.toggle_live()
        if running:
            self.compact_controller.reset_session(preserve_sequence=True)
        self.signals.live_changed.emit(running)
        return running

    def _start_live_from_ocr(self, *, new_session: bool = False) -> bool:
        self.suspend_voice_auditions()
        self.preparation_reading.resume()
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

    def _cancel_reading_requests(self) -> None:
        self.live_scope.cancel()
        self._cancel_focus_handoff()
        if not self.voice_editor.stop_playback():
            self.reading_stop.cancel_action()
        self.lifecycle.cancel_continuations()
        self.reading_setup.cancel_start()
        self.speaker_mapping.cancel_recovery()
        if self.narrator_dialog is not None:
            self.narrator_dialog.reject()

    def emergency_stop(self) -> None:
        self._cancel_reading_requests()
        self.controller.emergency_stop()
        self.signals.live_changed.emit(False)
        self.signals.speech_paused_changed.emit(False)

    def _request_stop_reading(self) -> None:
        self._cancel_reading_requests()
        request = self.reading_stop.interrupt()
        self.signals.live_changed.emit(False)
        self.signals.speech_paused_changed.emit(False)
        if request is not None:
            self._launch_reading_stop(request)
        self.reading_controls.refresh()

    def run_onboarding(
        self,
        *,
        reading_settings: AppSettings | None = None,
        start_live: bool = False,
    ) -> None:
        self.reading_setup.open(
            reading_settings=reading_settings, start_live=start_live
        )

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

    def _create_settings_dialog(self) -> SettingsDialog:
        try:
            # A cancelled runtime update may leave the controller on a different profile.
            calibration = resolve_capture_calibration(
                self.settings, self.profile_store, include_scene=True
            )
        except CaptureRegionNeedsCalibration:
            story_region = dialogue_region = None
        else:
            story_region = calibration.scene
            dialogue_region = (
                calibration.saved_dialogue
                if self.settings.active_profile_id is not None
                or self.settings.onboarding_completed
                else None
            )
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
            self.lifecycle.shutting_down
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
            or not self.lifecycle.accepting_actions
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
        if self.lifecycle.closing:
            return None
        if (
            show
            and self.narrator_dialog is not None
            and self.pregeneration_dialog is None
        ):
            self.dashboard.show_voices()
            return None
        if show and self._needs_modal_stop():
            self._stop_live_then(
                self.open_pregeneration, "Stopping reading before story preparation..."
            )
            return None
        if self.pregeneration_dialog is not None:
            self._refresh_preparation_settings()
            if show:
                self.show_dashboard()
                self.dashboard.show_stories()
            return self.pregeneration_dialog
        if show and self.lifecycle.busy:
            self.set_status("Controller reconfiguration is already in progress")
            return None
        from vntts.games.reverse1999.importer import Reverse1999GameImporter
        from vntts.pregeneration.jobs.generation import OfflineGenerationWorker
        from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog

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
        dialog.progress_panel.failures.before_playback = partial(
            self._prepare_failure_playback, dialog
        )
        dialog.offlinePreferencesChanged.connect(self._save_offline_preferences)
        dialog.sources.sourceSelected.connect(
            self.dashboard.character_browser.set_game_content
        )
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
        dialog.setEnabled(not self.lifecycle.busy)
        self.dashboard.embed_preparation(dialog, show=show)
        return dialog

    def _prepare_failure_playback(
        self, dialog: OfflineAudioPreparationDialog, play: Callable[[], None]
    ) -> None:
        if (
            dialog is not self.pregeneration_dialog
            or not self.lifecycle.accepting_actions
        ):
            dialog.progress_panel.failures.stop()
            return
        if self.live_scope.pending:
            self.live_scope.cancel()
        if self._needs_modal_stop():
            self._stop_live_then(
                play,
                "Stopping reading before diagnostic audio...",
                on_failure=lambda _error: (
                    dialog.progress_panel.failures.stop()
                    if isValid(dialog.progress_panel.failures)
                    else None
                ),
            )
        else:
            play()

    def _save_offline_preferences(self, selected: AppSettings) -> None:
        self._cancel_audition_warmup()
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
        self.reading_startup.update_offline_preferences(candidate)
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
            or not self.lifecycle.accepting_actions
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
        self._start_configuration_apply(
            candidate, progress_status=None, success_status=None
        )

    def _preparation_activity_changed(self) -> None:
        if self.lifecycle.shutting_down:
            return
        sender = self.sender()
        if sender is not None and sender is not self.pregeneration_dialog:
            return
        self.preparation_reading.activity_changed()
        if not self._voice_audition_background_available():
            self._cancel_audition_warmup()
        self.reading_controls.refresh()

    def _preparation_close_cancelled(self) -> None:
        if (
            self.sender() is self.pregeneration_dialog
            and self.lifecycle.stories_close_cancelled()
        ):
            self.reading_controls.refresh()
            self.set_status("Quit cancelled. Stories is still open.")
            self.reading_calibration.resume_settings()
            if self._hotkeys_deferred or (
                self.lifecycle.ready and self.hotkey_listener is None
            ):
                self._hotkeys_deferred = False
                self.schedule_hotkeys()

    def _pregeneration_finished(self, _result: int) -> None:
        dialog = self.pregeneration_dialog
        if dialog is None:
            return None
        self.preparation_reading.panel_closed()
        self.pregeneration_dialog = None
        self.dashboard.remove_preparation(dialog)
        dialog.deleteLater()
        self.reading_controls.refresh()
        if self.lifecycle.closing:
            self._advance_quit(QuitPhase.CLOSING_STORIES)
        elif self.dashboard.isVisible():
            QTimer.singleShot(0, self, self._ensure_story_library)

    def _reload_game_narrator(
        self,
        *,
        after_apply: Callable[[], object] | None = None,
    ) -> None:
        if self.lifecycle.ready:
            self._pocket_model_reload_pending = False
        self._start_configuration_apply(
            self.settings,
            progress_status=None,
            success_status=None,
            restart=self.lifecycle.ready,
            after_apply=after_apply,
        )

    def _loaded_settings(self) -> AppSettings:
        loaded = getattr(self.controller, "settings", None)
        return loaded if isinstance(loaded, AppSettings) else self._runtime_settings()

    def open_readiness(self) -> None:
        if self.readiness_dialog is None:
            self.readiness_dialog = ReadinessDialog(
                self._loaded_settings(),
                OnboardingDiagnostics(),
                self.dashboard,
                suspended=self.lifecycle.busy,
                selected_window=self._configured_game_window,
            )
            self.readiness_dialog.settings_requested.connect(self.open_settings)
            self.readiness_dialog.permissions_requested.connect(
                self.open_macos_permissions
            )
            self.readiness_dialog.calibration_requested.connect(
                self.reading_calibration.start
            )
            self.readiness_dialog.voices_requested.connect(self.speaker_mapping.open)
            self.readiness_dialog.reading_requested.connect(
                self._open_reading_from_readiness
            )
            self.readiness_dialog.refresh_requested.connect(self._refresh_audio_setup)
        else:
            self.readiness_dialog.update_settings(self._loaded_settings())
        self.readiness_dialog.show()
        self.readiness_dialog.raise_()
        self.readiness_dialog.activateWindow()

    def _open_audio_setup(self) -> None:
        self.open_readiness()
        if self.readiness_dialog is not None:
            self.readiness_dialog.select_check("Audio output")

    def _refresh_audio_setup(self) -> None:
        if self._audio_runtime_error is not None and not self.lifecycle.shutting_down:
            self._audio_runtime_available()

    def _open_reading_from_readiness(self) -> None:
        if self.last_controller_error:
            self.last_controller_error = None
            self.reading_controls.refresh()
            self.set_status("Select Start reading to try again.")
        self.dashboard.show_reading()
        self.show_dashboard()

    def open_profiles(self) -> None:
        if not self.lifecycle.accepting_actions:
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
            not runtime_settings.read_screen_pages
            and is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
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
        if not self._finish_controller_lifecycle(generation):
            return
        if error is not None:
            self.last_controller_error = f"Unable to load the selected profile. {error}"
        elif not ready and self.last_controller_error is None:
            self.last_controller_error = "Unable to load the selected profile"
        self.set_ready(bool(ready) and error is None)
        if self.lifecycle.ready and self.lifecycle.is_current(generation):
            self.signals.hotkeys_requested.emit()

    def _needs_modal_stop(self, state: RuntimeControlState | None = None) -> bool:
        state = state or self.reading_controls.state()
        return self.reading_stop.needs_stop(
            speaking=state.playing_line, queued=state.queued
        )

    def _stop_live_then(
        self,
        continuation: Callable[[], object],
        status: str,
        *,
        wait_for_speech: bool = True,
        on_failure: Callable[[Exception | None], None] | None = None,
    ) -> bool:
        if self.live_stop_runner.active:
            self.set_status("Live capture is already stopping; please wait")
            if on_failure is not None:
                on_failure(None)
            return False
        request = self.reading_stop.before_action(
            continuation, include_speech=wait_for_speech, on_failure=on_failure
        )
        if request is None:
            return False
        self._cancel_focus_handoff()
        self.reading_controls.suspend_modal_launchers()
        if status:
            self.set_status(status)
        self._launch_reading_stop(request)
        return True

    def _launch_reading_stop(self, request: ReadingStop) -> None:
        self.live_stop_runner.start(
            stop_reading, self.session_owner, request.generation, request.include_speech
        )

    def _live_stop_finished(self, result: object, error: Exception | None) -> None:
        request = self.reading_stop.finish(result, error)
        if not self.lifecycle.shutting_down:
            self.reading_controls.refresh()
        if request is None or not self.lifecycle.is_current(request.generation):
            return
        if error is not None:
            self._live_stop_error_status = self._stop_failure_message(error)
            self.set_status(self._live_stop_error_status)
            return
        if result is not True:
            return
        if request.include_speech:
            stop_error = self._live_stop_error_status
            self._live_stop_error_status = None
            if stop_error is not None and self.status_action.toolTip() == stop_error:
                self.set_status("")
        self.signals.live_changed.emit(False)
        if self.reading_stop.pending is request:
            QTimer.singleShot(0, self, partial(self._run_after_reading_stop, request))
        elif self._pocket_model_reload_pending and self.lifecycle.may_continue(
            request.generation
        ):
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)

    def _run_after_reading_stop(self, request: ReadingStop) -> None:
        if self.reading_stop.dispatch(request) and self._pocket_model_reload_pending:
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)

    @staticmethod
    def _stop_failure_message(error: Exception) -> str:
        detail = str(error).strip() or (
            "Timed out while waiting for reading to stop. Please try again."
            if isinstance(error, TimeoutError)
            else type(error).__name__
        )
        return f"Unable to stop reading: {detail}"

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

    @property
    def narrator_dialog(self) -> GameNarratorDialog | None:
        return self.voice_editor.dialog

    def open_voice_previews(
        self,
        *,
        character: str | None = None,
        resume_live: bool | None = None,
        recovery: bool = False,
        for_preparation: bool = False,
    ) -> None:
        if not self.lifecycle.accepting_actions:
            self.reading_setup.resume_after_voices()
            return
        if for_preparation and self.pregeneration_dialog is None:
            return
        if self.narrator_dialog is not None:
            self.voice_editor.revisit(
                character=character,
                resume_live=resume_live,
                recovery=recovery,
                for_preparation=for_preparation,
            )
            return
        if self.pregeneration_dialog is not None:
            if self.reading_controls.blocks_voice_changes() or (
                for_preparation and self.pregeneration_dialog.has_pending_work()
            ):
                self.set_status(
                    "Finish or cancel story preparation before changing voices."
                )
                self.dashboard.show_stories()
                self.reading_setup.resume_after_voices()
                return
            self._refresh_preparation_settings()
        should_resume_live = (
            bool(self.controller.is_live_running) or self.live_scope.pending
            if resume_live is None
            else bool(resume_live)
        )
        preparation = self.pregeneration_dialog if for_preparation else None
        settings = (
            resolve_pregeneration_settings(preparation.settings)
            if preparation is not None
            else self.reading_setup.voice_settings()
        )
        backend = settings.speech_backend

        if (
            preparation is None and not settings.live_model_selected
        ) or not self.model_setup.is_ready_for_use(
            backend, model_name=settings.tts_model
        ):
            self.reading_setup.resume_after_voices()
            if recovery:
                self.speaker_mapping.finish(
                    character, resolved=False, resume_live=False
                )
            self.set_status(
                "Choose an installed speech model before opening Voices. Manage models in Settings."
            )
            return
        self._open_narrator_picker(
            settings,
            should_resume_live,
            character=character,
            recovery=recovery,
            for_preparation=for_preparation,
        )

    def _open_narrator_picker(
        self,
        settings: AppSettings,
        resume_live: bool,
        *,
        character: str | None = None,
        recovery: bool = False,
        for_preparation: bool = False,
    ) -> None:
        if self.lifecycle.closing:
            return
        from vntts.game_narrator_ui import GameNarratorDialog

        session = self._voices_landing_session or self.voice_auditions.session()
        self._voices_landing_session = None
        if settings.speech_backend != "pocket-tts":
            session.cancel_warmup()
        characters = (
            ()
            if for_preparation or recovery
            else self.dashboard.character_browser.entries
        )
        dialog = GameNarratorDialog(
            settings,
            self.dashboard,
            preview_service=session,
            use_offline_engine=for_preparation,
            model_setup=self.model_setup,
            defer_voice_context=character is not None
            or bool(characters)
            or (for_preparation and self.pregeneration_dialog is not None),
        )
        if for_preparation and self.pregeneration_dialog is not None:
            from vntts.pregeneration.jobs.voices import VoicePlan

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
        elif characters:
            dialog.set_voice_context(character=character, characters=characters)
        elif character is not None:
            dialog.set_voice_context(character=character)
        if recovery and character is not None:
            dialog.set_recovery_context(character, resume_live=bool(resume_live))
        editor = self.voice_editor.attach(
            dialog,
            initial=settings,
            offline=for_preparation,
            resume_live=resume_live,
            speaker=character if recovery else None,
        )
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.set_voice_editor_open(True)
        dialog.voice_panel.before_playback = partial(
            self.voice_editor.prepare_playback, editor
        )

        def update_busy(busy: bool) -> None:
            if self.voice_editor.current is editor:
                self.dashboard.set_voice_editor_busy(busy)

        def update_dirty(dirty: bool) -> None:
            if self.voice_editor.current is editor:
                self.dashboard.set_voice_editor_dirty(dirty)

        dialog.busyChanged.connect(update_busy)
        dialog.settingsChanged.connect(update_dirty)
        self.show_dashboard()
        self.dashboard.embed_narrator(dialog)
        self.reading_controls.refresh()
        if (
            self.pregeneration_dialog is not None
            and self.pregeneration_dialog.has_pending_work()
        ):
            self.set_status("Current story preparation keeps its confirmed voices.")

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

    def open_support_center(self) -> None:
        if self.support_dialog is None:
            self.support_dialog = SupportCenterDialog(self.support_log, self.dashboard)
            self.support_dialog.reading_report_provider = self.dashboard.reading_report
            self.diagnostic_sessions.bind(self.support_dialog)
            self.support_dialog.diagnostics_requested.connect(
                self.open_support_diagnostics
            )
            self.support_dialog.settings_folder_requested.connect(
                self.open_support_settings_folder
            )
        self.support_dialog.show()
        self.support_dialog.raise_()
        self.support_dialog.activateWindow()

    def open_support_diagnostics(self) -> None:
        try:
            opened = self.live_diagnostics.open()
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to open live diagnostics")
            if self.support_dialog is not None:
                self.support_dialog.set_launcher_result(
                    "diagnostics", False, f"Unable to open live diagnostics: {error}"
                )
            return
        if self.support_dialog is not None:
            self.support_dialog.set_launcher_result(
                "diagnostics",
                opened,
                "Live diagnostics opened in a separate window."
                if opened
                else "Wait for screen capture or area editing to finish, then try again.",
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
        state = self.reading_controls.state()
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
        if self.lifecycle.closing:
            return
        generation = self.session_owner.generation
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
                and self.lifecycle.may_continue(generation)
                and not self.controller.is_live_running
            ):
                if paused:
                    if self.reading_startup.window_available(self.controller.settings):
                        running = (
                            self.controller.start_live_from_ocr(paused=True)
                            if from_ocr
                            else self.controller.resume_paused_live()
                        )
                        self.signals.live_changed.emit(running)
                else:
                    self.toggle_live(from_ocr=from_ocr)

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
            or self.lifecycle.is_current(self._profile_restart_generation)
            or (
                self.lifecycle.configuration is not None
                and self.lifecycle.configuration.success_status is None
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
            and not self.lifecycle.shutting_down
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
        self.reading_controls.refresh_playback()

    def _refresh_recent_dialogue(self) -> None:
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory) and not self.lifecycle.shutting_down:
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
        return playback_source(self.settings), window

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

    def _begin_controller_lifecycle(
        self, cancellation: Event | None = None, *, preserve_runtime: bool = False
    ) -> int:
        self.reading_stop.cancel_action()
        self.speaker_mapping.cancel_recovery()
        self.voice_editor.cancel_resume()
        self._cancel_audition_warmup()
        self.live_scope.cancel()
        self.live_diagnostics.cancel()
        if self.readiness_dialog is not None:
            self.readiness_dialog.suspend_checks()
        self.compact_controller.reset_session()
        generation = self.lifecycle.begin(
            cancellation, preserve_runtime=preserve_runtime
        )
        self.last_controller_error = None
        self._speech_runtime_failure = ""
        self.reading_startup.clear_retry()
        self.reading_controls.refresh()
        self._update_auto_advance_action()
        return generation

    def _finish_controller_lifecycle(self, generation: int | None) -> bool:
        if generation is None or not self.lifecycle.finish(generation):
            return False
        self.live_diagnostics.runtime_changed()
        if self._pocket_model_reload_pending:
            QTimer.singleShot(0, self, self._reload_prepared_pocket_model)
        self.preparation_reading.bind()
        self.reading_controls.refresh()
        self._update_auto_advance_action()
        if self.readiness_dialog is not None:
            # Completion callbacks publish effective settings before checks resume.
            QTimer.singleShot(
                0, self, lambda: self._resume_readiness_checks(generation)
            )

        return self.lifecycle.is_current(generation)

    def _resume_readiness_checks(self, generation: int) -> None:
        if (
            self.readiness_dialog is not None
            and not self.lifecycle.busy
            and self.lifecycle.is_current(generation)
        ):
            self.readiness_dialog.resume_checks(self._loaded_settings())

    def set_ready(self, ready: bool) -> None:
        self.lifecycle.ready = bool(ready)
        if ready:
            self.last_controller_error = None
        self.reading_controls.refresh()
        if not ready and self.reading_startup.window_hint is None:
            self.set_status(self.last_controller_error or "Unable to start")

    def set_live(self, running: bool) -> None:
        self.reading_controls.reported_live = bool(running)
        self.dashboard.set_live(running)
        if running:
            self.preparation_reading.resume()
            self.reading_controls.refresh_playback()
        else:
            self.preparation_reading.stop()
            self.set_speech_paused(False)

    def set_speech_paused(self, paused: bool) -> None:
        if paused:
            self._cancel_focus_handoff()
        self.reading_controls.reported_paused = bool(paused)
        self.reading_controls.refresh_playback()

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
        self.signals.error_reported.emit(self.session_owner.reporting_generation, error)

    def _show_controller_error(self, generation: int, error: BaseException) -> None:
        # A queued report can outlive the session that produced it. Only the
        # desktop thread may change recovery state for the current generation.
        if not self.lifecycle.is_current(generation):
            return
        message = format_runtime_error(error)
        if isinstance(error, RecognitionFilesUnavailable):
            self.support_log.add("error", message)
            self._set_reading_status(error.recovery)
            return
        hint = window_recovery_hint(error)
        if hint is not None:
            self.reading_startup.window_failed(hint, message)
            return
        self.last_controller_error = message
        self._moss_setup_required = isinstance(error, MossCppInstallRequired)
        self._speech_runtime_failure = (
            str(error) if isinstance(error, SpeechRuntimeError) else ""
        )
        if (
            isinstance(error, SpeechRuntimeError)
            and self.controller.settings.speech_backend == POCKET_BACKEND
        ):
            self.model_setup.require_pocket_repair(str(error))
            self.support_log.add("error", message)
            self._set_reading_status("Pocket TTS needs repair. Open Settings > Models.")
            return
        self.reading_startup.clear_retry()
        self.show_error(message)
        self.reading_controls.refresh()

    def _show_window_recovery(self, hint: str, message: str, *, notify: bool) -> None:
        self.last_controller_error = message
        self._moss_setup_required = False
        self._speech_runtime_failure = ""
        if notify:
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
        if self.status_action.text():
            self.set_status("")
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.set_reading_status(hint)
        self.reading_controls.refresh()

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
            if self._voice_auditions is not None:
                self._voice_auditions.close()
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
        if not self.lifecycle.begin_shutdown():
            return
        self.live_scope.cancel()
        self.live_diagnostics.shutdown()
        self.reading_setup.shutdown()
        self.speaker_mapping.shutdown()
        self.speech_runtime_timer.stop()
        self.preparation_reading.stop()
        history = getattr(self.controller, "history", None)
        if isinstance(history, DialogueHistory):
            history.changed_handler = None
        self.reading_calibration.shutdown()
        if self.readiness_dialog is not None:
            self.readiness_dialog.close()
        self.suspend_voice_auditions()
        if self.narrator_dialog is not None:
            self.narrator_dialog.close()
        self.reading_stop.shutdown()
        if self.pregeneration_dialog is not None:
            self.pregeneration_dialog.close()
        self.session_owner.close()
        self.diagnostic_sessions.shutdown()
        self._cancel_shutdown_tasks()
        if self._story_importer is not None:
            self._story_importer.close()
        self.reading_controls.refresh()
        self.dashboard.keep_running_on_close = False
        self._dispose_tray()
        with QSignalBlocker(self.dashboard):
            self.dashboard.close()
        self.compact_controller.close()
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
        self._cancel_focus_handoff()
        self.model_setup.shutdown()
        self.live_stop_runner.cancel()
        self.reading_startup.runner.cancel()
        self.profile_restart_runner.cancel()
        self.configuration_runner.cancel()
        self.moss_runtime_runner.cancel()

    def request_quit(self) -> None:
        if self.lifecycle.shutting_down:
            return
        # A Stories veto may re-enter the event loop before reject() returns.
        self.live_scope.cancel()
        self.speaker_mapping.cancel_recovery()
        self.voice_editor.cancel_resume()
        self.reading_stop.cancel_action()
        self._advance_quit(QuitPhase.IDLE)
        if self.lifecycle.quit_phase is not QuitPhase.QUEUED:
            # A native close can hide the dashboard after a modal prompt returns.
            QTimer.singleShot(0, self.dashboard, self.dashboard.show)

    def _advance_quit(self, after: QuitPhase) -> None:
        voices = self.narrator_dialog
        stories = self.pregeneration_dialog
        action = self.lifecycle.advance_quit(
            after=after,
            voices_open=voices is not None,
            stories_open=stories is not None,
        )
        if action is QuitPhase.CLOSING_VOICES and voices is not None:
            self.dashboard.show_voices()
            self.set_status("Cancelling voice preview before quitting...")
            voices.reject()
        elif action is QuitPhase.CLOSING_STORIES and stories is not None:
            self.dashboard.show_stories()
            self.set_status(
                "Closing story preparation safely; completed audio stays saved."
            )
            stories.reject()
        elif action is QuitPhase.QUEUED:
            # Let both dialog completion and native close events unwind first.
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
    settings_path = get_settings_path()
    if pending_setup_path(settings_path).exists():
        from vntts.setup_commit import recover_setup

        try:
            recover_setup(settings_path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(None, "Could not recover the last setup", str(error))
            return 1
    _move_data_at_startup()
    if not data_folder_available():
        QMessageBox.warning(
            None,
            "Data folder unavailable",
            "Reconnect the drive containing the VNTTS data folder and reopen the app.",
        )
        return 1
    from vntts.model_assets import ModelAssetManager
    from vntts.storage import (
        apply_pending_cleanup,
        cleanup_pending,
        cleanup_recovery_pending,
    )

    # The Hub SDK captures HF_HOME at first import, including its OAuth refresh files.
    ModelAssetManager().configure_huggingface_environment()
    if cleanup_pending():
        failure = _startup_storage_task(
            "Removing saved audio...", apply_pending_cleanup
        )
        if failure is not None:
            QMessageBox.warning(None, "Audio cleanup could not finish", str(failure))
            if cleanup_recovery_pending():
                return 1
    configure_application_error_log(get_local_data_directory() / "errors.log")
    from vntts.audio.ui.devices import initialize_audio_device_monitor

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
