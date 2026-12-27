import json
import os
import unittest
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread, get_ident
from types import ModuleType, SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from durable_file import atomic_write_bytes  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import (  # noqa: E402
    QCoreApplication,
    QDir,
    QEvent,
    QObject,
    QRect,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
)
from PySide6.QtGui import QAction, QFont, QKeySequence  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)
from shiboken6 import isValid  # noqa: E402

from tests.controller_shutdown_fixtures import start_blocked_worker
from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.pocket_model_fixtures import (
    installed_speech_models,  # noqa: E402
    pocket_model_readiness,
    public_pocket_model_readiness,
)
from tests.pregeneration.job_fixtures import (  # noqa: E402
    ambiguous_fixture,
    fixture,
)
from tests.qt_task_fixtures import (  # noqa: E402
    ManualThreadPool,
    destruction_threads,
    flush_deferred_deletes,
)
from tests.qt_window_fixtures import observe_window_shows  # noqa: E402
from tests.story_fixtures import write_synthetic_game_pack  # noqa: E402
from vntts.app import (  # noqa: E402
    TrayApplication,
    create_application_icon,
    main,
)
from vntts.application_lifecycle import ReadingStart  # noqa: E402
from vntts.async_ui import LatestTaskRunner  # noqa: E402
from vntts.audio.control import (  # noqa: E402
    PcmAdmissionRejected,
    pcm_admission_context,
)
from vntts.audio.observer import playback_started_context  # noqa: E402
from vntts.audio.runtime import AudioRuntimeUnavailable  # noqa: E402
from vntts.calibration import DialogRegionOverlay  # noqa: E402
from vntts.capture.native import CaptureError  # noqa: E402
from vntts.capture.screenshot import ScreenCaptureError  # noqa: E402
from vntts.capture.targets import (  # noqa: E402
    DisplayCaptureTarget,
    WindowCaptureTarget,
)
from vntts.capture.window import (  # noqa: E402
    WindowAmbiguousError,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
)
from vntts.cli import CLIReportResult  # noqa: E402
from vntts.controller import AppController  # noqa: E402
from vntts.diagnostics import DiagnosticSnapshot  # noqa: E402
from vntts.dialog_capture import CapturedDialogFrame  # noqa: E402
from vntts.game_narrator_ui import GameNarratorDialog  # noqa: E402
from vntts.game_pack import apply_game_pack, import_game_pack  # noqa: E402
from vntts.games import DEFAULT_READING_LAYOUT, reading_layout  # noqa: E402
from vntts.history import DialogueHistory  # noqa: E402
from vntts.hotkey_ui import HotkeyRecorder  # noqa: E402
from vntts.ocr.corrections import OCRCorrectionStore  # noqa: E402
from vntts.ocr.detection import StoryTextModelRequired  # noqa: E402
from vntts.ocr.regions import (  # noqa: E402
    CaptureRegionNeedsCalibration,
    DialogRegion,
    OCRRegions,
    load_dialog_region,
    load_ocr_regions,
    save_dialog_region,
)
from vntts.ocr.result import OCRResult  # noqa: E402
from vntts.ocr.ui.corrections import OCRCorrectionsDialog  # noqa: E402
from vntts.onboarding import DiagnosticResult  # noqa: E402
from vntts.onboarding_ui import OnboardingWizard, ReadingTestPhase  # noqa: E402
from vntts.pregeneration.jobs.failures import PreparationFailure  # noqa: E402
from vntts.pregeneration.jobs.pack import (  # noqa: E402
    OfflinePackPublisher,
    OfflinePackResult,
)
from vntts.pregeneration.jobs.setup import ContentDiscovery  # noqa: E402
from vntts.pregeneration.playback.audition import VoiceAuditionCancelled  # noqa: E402
from vntts.pregeneration.state import PreparationStage  # noqa: E402
from vntts.pregeneration.ui.audition import VoiceAuditionPanel  # noqa: E402
from vntts.pregeneration.ui.dialog import OfflineAudioPreparationDialog  # noqa: E402
from vntts.pregeneration.ui.failures import PreparationFailuresPanel  # noqa: E402
from vntts.profiles import GameProfileStore  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.reading.audio_routes import (  # noqa: E402
    AudioRouteTrace,
    PreparedSourceAudioPassThrough,
)
from vntts.reading.commands import LiveSessionCommands  # noqa: E402
from vntts.reading.content.story_content import GameContent  # noqa: E402
from vntts.reading.frames import FrameContext, FrameSnapshot  # noqa: E402
from vntts.reading.live import LiveDialogReader  # noqa: E402
from vntts.reading.live_ocr.contracts import ScreenObservation  # noqa: E402
from vntts.reading.live_ocr.recognition import recognize_current_frame  # noqa: E402
from vntts.reading.sequence.status import (
    LiveSequenceStatus,  # noqa: E402
    SequenceUnavailableReason,  # noqa: E402
)
from vntts.reading.status import (  # noqa: E402
    READING_STOPPED_STATUS,
    RuntimeControlState,
)
from vntts.reading.tracking import SpeechChunk  # noqa: E402
from vntts.reading.ui.preparation import reading_pack_identity  # noqa: E402
from vntts.reading.ui.scope import StoryMatchPrompt  # noqa: E402
from vntts.reading.ui.setup import _CaptureRequest  # noqa: E402
from vntts.settings import (  # noqa: E402
    AppSettings,
    content_path_setting_names,
    load_app_settings,
    preserve_loaded_runtime_settings,
    settings_schema_version,
    user_preferences,
)
from vntts.settings_ui.dialog import SettingsDialog  # noqa: E402
from vntts.settings_ui.draft import read_draft  # noqa: E402
from vntts.speaker_mapping_ui import SpeakerPrompt  # noqa: E402
from vntts.speech.backends.moss.cpp_installation import (
    MossCppInstallRequired,  # noqa: E402
)
from vntts.speech.errors import SpeechRuntimeError  # noqa: E402
from vntts.speech.offline_settings import resolve_pregeneration_settings  # noqa: E402
from vntts.storage_ui import StorageDialog  # noqa: E402
from vntts.versioned_json import (  # noqa: E402
    StaleDocumentError,
    read_versioned_json_snapshot,
)
from vntts.voice_library import VoiceLibrary  # noqa: E402


def delete_dialog(dialog):
    dialog.close()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)


class ImmediateTaskPool(QThreadPool):
    def start(self, runnable: QRunnable, priority: int = 0) -> None:
        runnable.run()


class TrayApplicationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.mac_hotkeys = self.enterContext(patch("vntts.app.MacOSHotkeys"))
        self.fatal_capture = self.enterContext(
            patch("vntts.app.configure_fatal_crash_log")
        )
        self.enterContext(installed_speech_models())
        self.enterContext(pocket_model_readiness(False))
        self.enterContext(public_pocket_model_readiness())
        self.preview_warmup = self.enterContext(
            patch(
                "vntts.pregeneration.playback.audition.VoiceAuditionPreviewService.warmup"
            )
        )
        self.audio_runtime_check = self.enterContext(
            patch("vntts.app.check_audio_runtime")
        )
        self.enterContext(
            patch(
                "vntts.reading.ui.controls.system_output_available", return_value=True
            )
        )
        settings_directory = TemporaryDirectory()
        self.addCleanup(settings_directory.cleanup)
        self.enterContext(isolated_application_error_log())
        self.enterContext(
            patch(
                "vntts.application_directories.default_data_directory",
                return_value=Path(settings_directory.name) / "data",
            )
        )
        environment = patch.dict(
            os.environ,
            {
                "R1999_EXTRACTOR_DATA": str(
                    Path(settings_directory.name) / "extractor"
                ),
                "VNTTS_SETTINGS_FILE": str(
                    Path(settings_directory.name) / "settings.json"
                ),
                "VNTTS_DIALOG_REGION_FILE": str(
                    Path(settings_directory.name) / "dialog-region.json"
                ),
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.trays = []
        self.settings_dialogs = []
        self.task_signals = set()
        original_tray_init = TrayApplication.__init__
        original_settings_init = SettingsDialog.__init__

        def initialize_tray(tray, *args, **kwargs):
            original_tray_init(tray, *args, **kwargs)
            self.trays.append(tray)
            self._track_task_signals(tray)

        def initialize_settings(dialog, *args, **kwargs):
            original_settings_init(dialog, *args, **kwargs)
            self.settings_dialogs.append(dialog)
            self._track_task_signals(dialog)

        self.enterContext(patch.object(TrayApplication, "__init__", initialize_tray))
        self.enterContext(patch.object(SettingsDialog, "__init__", initialize_settings))
        # Shutdown drops the macOS menu bar after posting its deletion.
        self.addCleanup(flush_deferred_deletes)
        self.addCleanup(self._delete_qt_objects)
        self.addCleanup(self._drain_qt_workers)
        self.addCleanup(self._shutdown_trays)

    def test_desktop_timing_uses_first_new_reading_pcm_and_keeps_timeline(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
            desktop_started_at=10.0,
        )
        with patch("vntts.support.monotonic", return_value=10.25):
            tray.show_dashboard()
        tray.session_timings.begin_reading(11.0)
        tray._record_pipeline_event("first-pcm", 1, 11.1, explicit_replay=True)
        tray._record_pipeline_event("first-pcm", 2, 11.2, from_ocr_stable_ms=70)
        tray._record_pipeline_event("first-pcm", 3, 11.3)

        self.assertEqual(len(tray.generation_timelines.snapshot()), 3)
        startup, shown, first = tray.session_timings.snapshot()
        self.assertEqual(startup["stage"], "desktop-start")
        self.assertEqual(shown["stage"], "desktop-window-shown")
        self.assertEqual(shown["from_desktop_start_ms"], 250)
        self.assertEqual(first["stage"], "reading-first-pcm")
        self.assertEqual(first["from_read_request_ms"], 200)
        self.assertEqual(first["from_ocr_stable_ms"], 70)

    def test_failure_audio_waits_for_reading_stop_and_ignores_closed_preparation(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        dialog = Mock()
        play = Mock()
        tray.pregeneration_dialog = dialog
        with (
            patch.object(tray, "_needs_modal_stop", return_value=True),
            patch.object(tray, "_stop_live_then", return_value=True) as stop,
        ):
            tray._prepare_failure_playback(dialog, play)
            play.assert_not_called()
            self.assertIs(stop.call_args.args[0], play)
            stop.call_args.args[0]()
            play.assert_called_once_with()
        tray.pregeneration_dialog = None
        play.reset_mock()
        tray._prepare_failure_playback(dialog, play)
        play.assert_not_called()

    def test_missing_audio_blocks_reading_before_preparation_and_allows_retry(self):
        tray = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=True),
            controller_factory=Mock(return_value=Mock()),
        )
        self.audio_runtime_check.side_effect = RuntimeError("Run cargo build")
        with (
            patch.object(
                tray.reading_controls,
                "state",
                return_value=RuntimeControlState(ready=True),
            ),
            patch.object(tray.reading_startup, "source_settings") as prepare,
            patch.object(tray.live_scope, "start", return_value=True) as start,
            patch.object(tray, "show_error") as show_error,
            patch.object(tray, "set_status") as status,
            patch.object(tray.voice_auditions, "suspend") as suspend,
        ):
            tray.prepare_reading()
            tray.read_once()
            self.assertFalse(tray.toggle_live())
            prepare.assert_not_called()
            start.assert_not_called()
            suspend.assert_not_called()
            tray.controller.read_once.assert_not_called()
            self.assertEqual(show_error.call_count, 3)
            self.assertIn("cargo build", show_error.call_args.args[0])
            self.audio_runtime_check.side_effect = None
            self.assertTrue(tray.toggle_live())
            start.assert_called_once()
            self.assertIsNone(tray._audio_runtime_error)
            self.assertIn("available", status.call_args.args[0])

    def test_stop_remains_available_when_audio_installation_is_broken(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        self.audio_runtime_check.side_effect = RuntimeError("missing worker")
        with (
            patch.object(
                tray.reading_controls,
                "state",
                return_value=RuntimeControlState(live=True),
            ),
            patch.object(tray, "_request_stop_reading") as stop,
        ):
            self.assertFalse(tray.toggle_live())
        stop.assert_called_once()
        self.audio_runtime_check.assert_not_called()

    def test_startup_reports_missing_worker_without_loading_reading(self):
        tray = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=True),
            controller_factory=Mock(return_value=Mock()),
        )
        self.audio_runtime_check.side_effect = RuntimeError("Run cargo build")
        with (
            patch.object(tray, "open_pregeneration") as library,
            patch.object(tray, "show_error") as show_error,
            patch.object(tray.reading_startup.runner, "start") as start,
        ):
            tray._check_startup_audio()
        self.assertIn("cargo build", show_error.call_args.args[0])
        library.assert_not_called()
        start.assert_not_called()

    def test_full_dialogue_reaches_reading_while_tray_label_stays_bounded(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        text = "A complete accepted dialogue with its original final words. " * 10
        tray.signals.dialog_changed.emit("Cornerstone", text)
        self.application.processEvents()
        self.assertEqual(tray.dashboard.dialogue.toPlainText(), text)
        self.assertEqual(tray.dialog_action.toolTip(), f"Cornerstone: {text}")
        self.assertLessEqual(len(tray.dialog_action.text()), 96)
        self.assertIn(text, tray.dashboard.reading_report())

        tray.signals.dialog_changed.emit("Narrator", "")
        self.application.processEvents()
        self.assertEqual(tray.dialog_action.text(), "No text detected")
        self.assertEqual(tray.dashboard.speaker.text(), "Cornerstone")
        self.assertEqual(tray.dashboard.dialogue.toPlainText(), text)

    def test_screen_observation_signal_is_separate_and_rejects_old_readers(self):
        controller = Mock()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        owner = controller.live_reader
        tray.set_dialog("Ada", "The complete prepared sentence.")

        def emit(observation):
            worker = Thread(
                target=tray.signals.screen_observation_changed.emit,
                args=(observation,),
            )
            worker.start()
            worker.join()

        emit(ScreenObservation("The complete", False, lambda: True, owner))
        self.application.processEvents()
        self.assertEqual(tray.dashboard.recognition.toPlainText(), "The complete")
        self.assertEqual(
            tray.dashboard.dialogue.toPlainText(), "The complete prepared sentence."
        )
        for stale in (
            ScreenObservation("late", False, lambda: False, owner),
            ScreenObservation("old reader", False, lambda: True, object()),
        ):
            emit(stale)
            self.application.processEvents()
            self.assertEqual(tray.dashboard.recognition.toPlainText(), "The complete")

        emit(ScreenObservation("pending old reader", False, lambda: True, owner))
        controller.live_reader = Mock()
        self.application.processEvents()
        self.assertEqual(tray.dashboard.recognition.toPlainText(), "The complete")

    def test_delayed_screen_observation_expires_across_pause_and_resume(self):
        controller = Mock()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        displayed = "Recognition from the routed frame."
        delayed = "Recognition queued before pausing."
        screen_observed = Mock(side_effect=tray.signals.screen_observation_changed.emit)
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(side_effect=[("Ada", displayed), ("Ada", delayed)]),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            screen_observed=screen_observed,
        )
        controller.live_reader = reader

        with ThreadPoolExecutor(max_workers=1) as executor:
            reader.frames.latest = FrameSnapshot(
                object(), fingerprint="first", visible=True, version=1
            )
            executor.submit(
                recognize_current_frame,
                reader,
                FrameContext.capture_locked(reader),
                "legacy",
            ).result(timeout=3)
            self.assertTrue(reader.bind_current_frame_route())
            self.application.processEvents()
            self.assertEqual(tray.dashboard.recognition.toPlainText(), displayed)

            reader.frames.latest = FrameSnapshot(
                object(), fingerprint="second", visible=True, version=2
            )
            executor.submit(
                recognize_current_frame,
                reader,
                FrameContext.capture_locked(reader),
                "legacy",
            ).result(timeout=3)
            self.assertEqual(screen_observed.call_args.args[0].text, delayed)
            self.assertEqual(tray.dashboard.recognition.toPlainText(), displayed)
            self.assertTrue(reader.toggle_pause())
            self.assertFalse(reader.toggle_pause())
            self.application.processEvents()
            self.assertEqual(tray.dashboard.recognition.toPlainText(), displayed)

    def test_audio_setup_reports_short_cause_and_preserves_instructions(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray.set_ready(True)
        instruction = "Run cargo build --release --locked from the project directory."
        self.audio_runtime_check.side_effect = AudioRuntimeUnavailable(
            instruction, summary="The audio component is not installed."
        )
        with patch.object(tray.support_log, "add") as log:
            self.assertFalse(tray._audio_runtime_available())
        expected = "The audio component is not installed. Select Audio setup."
        details = f"Audio playback unavailable: {instruction}"
        self.assertEqual(tray.dashboard.status.text(), expected)
        self.assertEqual(tray.compact_controller.action_reason.toPlainText(), expected)
        self.assertFalse(tray.dashboard.audio_setup_button.isHidden())
        tray.dashboard.copy_status_button.click()
        self.assertEqual(self.application.clipboard().text(), details)
        log.assert_any_call("error", details)
        self.assertTrue(tray.pregeneration_action.isEnabled())
        self.assertTrue(tray.voice_preview_action.isEnabled())
        with patch.object(tray, "open_readiness") as open_readiness:
            tray.readiness_dialog = Mock()
            tray.dashboard.audio_setup_button.click()
            open_readiness.assert_called_once_with()
            tray.readiness_dialog.select_check.assert_called_once_with("Audio output")
            tray.readiness_dialog = None
        with patch.object(tray, "_open_audio_setup") as open_audio:
            tray._activate_notification_recovery()
            open_audio.assert_called_once_with()
        self.audio_runtime_check.side_effect = None
        tray._refresh_audio_setup()
        ready = "Audio playback is available. Retry playback to continue."
        self.assertTrue(tray.dashboard.audio_setup_button.isHidden())
        self.assertEqual(tray.dashboard.status.text(), ready)
        tray.dashboard.copy_status_button.click()
        self.assertEqual(self.application.clipboard().text(), ready)

    def test_audio_recovery_preserves_unrelated_compact_error(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        self.audio_runtime_check.side_effect = AudioRuntimeUnavailable(
            "Rebuild audio", summary="The audio component is not installed."
        )
        tray._audio_runtime_available()
        tray.show_error("Playback failed. Restart reading to retry.")
        self.audio_runtime_check.side_effect = None
        tray._audio_runtime_available()
        self.assertEqual(
            tray.compact_controller._warning,
            "Playback failed. Restart reading to retry.",
        )

    def test_audio_setup_recheck_clears_error_in_existing_readiness_window(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        self.audio_runtime_check.side_effect = AudioRuntimeUnavailable("Build worker")
        self.assertFalse(tray._audio_runtime_available())
        with patch("vntts.app.OnboardingDiagnostics") as diagnostics:
            diagnostics.return_value.run.return_value = (
                DiagnosticResult("Audio output", "ok", "Speakers"),
            )
            self.audio_runtime_check.side_effect = None
            tray._open_audio_setup()
            self.wait_until(lambda: tray._audio_runtime_error is None)
        self.assertTrue(tray.dashboard.audio_setup_button.isHidden())
        self.assertEqual(tray.readiness_dialog.table.currentRow(), 0)
        self.assertTrue(tray.readiness_dialog.details_toggle.isChecked())

    def _track_task_signals(self, owner):
        # Workers can finish after their UI is gone. Keep their unparented
        # signals alive until teardown, including dialogs deleted by the test.
        for runner in owner.findChildren(LatestTaskRunner):
            self.task_signals.add(runner._signals)

    def _shutdown_trays(self):
        with ExitStack() as cleanup:
            for tray in self.trays:
                if isValid(tray):
                    cleanup.callback(tray.shutdown)

    def _drain_qt_workers(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(3000))
        self.application.processEvents()

    def _delete_qt_objects(self):
        objects = [*self.settings_dialogs]
        for tray in self.trays:
            objects.extend(
                value for value in vars(tray).values() if isinstance(value, QWidget)
            )
        objects.extend(self.trays)
        for value in objects:
            if isValid(value):
                self._track_task_signals(value)
                if isinstance(value, QWidget):
                    value.close()
                value.deleteLater()
                QCoreApplication.sendPostedEvents(value, QEvent.Type.DeferredDelete)

        # Queued completions and close handlers can start a final task.
        self.assertTrue(QThreadPool.globalInstance().waitForDone(3000))
        for signals in self.task_signals:
            if isValid(signals):
                signals.deleteLater()

    def test_completed_and_failed_cases_delete_owned_qt_objects_on_gui_thread(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                case = TrayApplicationTest(
                    "test_saved_backend_retry_reloads_restored_runtime"
                )
                destroyed = []
                original_shutdown = case._shutdown_trays

                def observe_shutdown():
                    for tray in case.trays:
                        for value in (
                            tray.dashboard,
                            tray.compact_controller,
                            tray,
                            tray.configuration_runner._signals,
                            tray.live_stop_runner._signals,
                        ):
                            destroyed.append(destruction_threads(value))
                        bar = tray._application_menu_bar
                        if bar is not None:
                            destroyed.append(destruction_threads(bar))
                            destroyed.append(
                                destruction_threads(bar.actions()[0].menu())
                            )
                    original_shutdown()

                case._shutdown_trays = observe_shutdown
                if fail:
                    original_wait = case.wait_until

                    def fail_after_worker(*args, **kwargs):
                        original_wait(*args, **kwargs)
                        raise AssertionError("injected failure after tray worker")

                    case.wait_until = fail_after_worker
                result = unittest.TestResult()
                case.run(result)
                self.assertEqual(result.errors, [])
                self.assertEqual(bool(result.failures), fail)
                self.assertTrue(
                    all(
                        "injected failure" in failure
                        for _test, failure in result.failures
                    )
                )
                self.assertTrue(case.trays)
                self.assertTrue(destroyed)
                for threads in destroyed:
                    self.assertEqual(threads, [get_ident()])
                self.assertTrue(
                    all(
                        not isValid(value)
                        for tray in case.trays
                        for value in (tray.dashboard, tray.compact_controller, tray)
                    )
                )

    def wait_until(self, predicate, *, timeout_ms=2000):
        for _ in range(max(1, timeout_ms // 5)):
            self.application.processEvents()
            if predicate():
                return
            QTest.qWait(5)
        self.fail("Timed out waiting for an asynchronous UI operation")

    def test_successful_readiness_returns_to_reading_tab(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        with patch(
            "vntts.app.OnboardingDiagnostics.run",
            return_value=(DiagnosticResult("Audio output", "ok", "Speakers"),),
        ):
            tray.open_readiness()
            self.wait_until(lambda: tray.readiness_dialog.reading_button.isVisible())
        tray.dashboard.show_stories()
        tray.readiness_dialog.reading_button.click()
        self.assertEqual(tray.dashboard.sections.currentIndex(), 2)
        self.assertTrue(tray.dashboard.isVisible())
        self.assertFalse(tray.readiness_dialog.isVisible())
        tray.shutdown()
        delete_dialog(tray.readiness_dialog)
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_voice_remediation_closes_readiness_before_opening_voices(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        with (
            patch(
                "vntts.app.OnboardingDiagnostics.run",
                return_value=(
                    DiagnosticResult(
                        "Character voices", "warning", "Narrator fallback", "voices"
                    ),
                ),
            ),
            patch.object(
                tray,
                "open_voice_previews",
                side_effect=lambda: (
                    tray.show_dashboard(),
                    tray.dashboard.show_voices(),
                ),
            ) as voices,
        ):
            tray.open_readiness()
            self.wait_until(
                lambda: tray.readiness_dialog.remediation_button.isVisible()
            )
            tray.readiness_dialog.remediation_button.click()
        voices.assert_called_once_with()
        self.assertFalse(tray.readiness_dialog.isVisible())
        self.assertEqual(tray.dashboard.sections.currentIndex(), 1)
        tray.shutdown()
        delete_dialog(tray.readiness_dialog)
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_readiness_cancels_before_runtime_shutdown_and_ignores_old_resume(self):
        from vntts.readiness_ui import ReadinessDialog

        settings = AppSettings()
        controller = Mock(settings=settings, is_ready=True, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        pool = ManualThreadPool()
        diagnostics = Mock()
        diagnostics.run.return_value = (DiagnosticResult("OCR", "ok", "Ready"),)
        dialog = ReadinessDialog(settings, diagnostics, thread_pool=pool)
        tray.readiness_dialog = dialog
        dialog.show()
        old_cancellation = dialog._cancellation
        begin = tray.session_owner.begin

        def observe_begin(cancellation, *, preserve_runtime):
            self.assertTrue(old_cancellation.is_set())
            return begin(cancellation, preserve_runtime=preserve_runtime)

        with patch.object(tray.session_owner, "begin", side_effect=observe_begin):
            first = tray._begin_controller_lifecycle()
        tray._finish_controller_lifecycle(tray.session_owner.generation)
        current = tray._begin_controller_lifecycle()
        self.assertNotEqual(first, current)
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.rowCount(), 0)
        self.assertEqual(pool.tasks, [])
        self.assertIn("finish updating", dialog.summary.text())
        tray._finish_controller_lifecycle(tray.session_owner.generation)
        self.application.processEvents()
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(dialog.table.item(0, 2).text(), "Ready")
        active_cancellation = dialog._cancellation
        tray.shutdown()
        self.assertTrue(active_cancellation.is_set())

    def test_readiness_opened_during_apply_checks_loaded_settings_once_after_result(
        self,
    ):
        from vntts.readiness_ui import ReadinessDialog

        for outcome in ("success", "cancel", "failure"):
            with self.subTest(outcome=outcome):
                loaded = AppSettings(speech_backend="pocket-tts")
                saved = loaded.updated(speech_backend="moss-tts")
                controller = Mock(settings=loaded, is_ready=True, is_live_running=False)
                tray = TrayApplication(
                    self.application,
                    saved,
                    controller_factory=Mock(return_value=controller),
                )
                pool = ManualThreadPool()

                def create_dialog(*args, **kwargs):
                    return ReadinessDialog(*args, thread_pool=pool, **kwargs)

                with (
                    patch.object(tray.configuration_runner, "start"),
                    patch.object(tray, "show_error"),
                    patch("vntts.app.ReadinessDialog", side_effect=create_dialog),
                    patch(
                        "vntts.app.OnboardingDiagnostics.run", return_value=()
                    ) as run,
                ):
                    tray._start_configuration_apply(
                        saved,
                        progress_status="Applying",
                        success_status="Applied",
                        restart=True,
                    )
                    tray.open_readiness()
                    tray.open_readiness()
                    self.assertEqual(pool.tasks, [])
                    effective = saved if outcome == "success" else loaded
                    controller.settings = effective
                    tray._configuration_apply_finished(
                        (True, outcome == "success"),
                        RuntimeError("reload failed") if outcome == "failure" else None,
                    )
                    self.assertEqual(pool.tasks, [])
                    self.application.processEvents()
                    self.assertEqual(len(pool.tasks), 1)
                    pool.run_next()
                    self.application.processEvents()
                    self.assertEqual(run.call_args.args, (effective,))
                    self.assertEqual(run.call_count, 1)
                    self.assertEqual(tray.readiness_dialog.settings, effective)
                tray.shutdown()

    def test_shutdown_does_not_resume_pending_readiness_refresh(self):
        from vntts.readiness_ui import ReadinessDialog

        settings = AppSettings()
        controller = Mock(settings=settings, is_ready=True, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        pool = ManualThreadPool()
        dialog = ReadinessDialog(settings, Mock(), thread_pool=pool, suspended=True)
        tray.readiness_dialog = dialog
        dialog.show()
        tray._begin_controller_lifecycle()
        tray._finish_controller_lifecycle(tray.session_owner.generation)
        tray.shutdown()
        self.application.processEvents()
        self.assertEqual(pool.tasks, [])
        self.assertFalse(dialog.isVisible())

    def test_application_owns_retained_pocket_runtime(self):
        runtime = Mock()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            pocket_runtime=runtime,
        )

        self.assertIs(tray.controller.pocket_backend_factory, runtime)
        tray.shutdown()
        runtime.shutdown.assert_called_once_with()
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_reading_session_ui_records_exports_and_restores_after_restart(self):
        from vntts.reading_diagnostics import (
            ReadingDiagnosticSession,
            SavedDiagnosticSession,
        )

        with (
            TemporaryDirectory() as directory,
            isolated_application_error_log(),
            patch("vntts.app.get_local_data_directory", return_value=Path(directory)),
            patch("vntts.support.collect_dependency_status", return_value={}),
            patch("vntts.support.collect_build_identity", return_value={}),
        ):
            tray = TrayApplication(self.application, pocket_runtime=Mock())
            tray.open_support_center()
            dialog = tray.support_dialog
            self.assertFalse(dialog.reading_media.isChecked())
            dialog.reading_start.click()
            session = tray.diagnostic_sessions.current
            self.assertIsInstance(session, ReadingDiagnosticSession)
            tray.generation_timelines.record("capture", 1, 1.0)
            dialog.reading_stop.click()
            self.wait_until(session.finished.is_set, timeout_ms=3000)
            dialog.refresh_reading_session()
            self.wait_until(dialog.reading_export.isEnabled)
            self.assertTrue(dialog.reading_export.isEnabled())
            tray.set_status("Existing reading warning")
            dialog.reading_export.click()
            archive_path = session.directory / "support.zip"
            self.wait_until(
                lambda: (
                    archive_path.is_file()
                    and not tray.diagnostic_sessions.export_runner.active
                ),
                timeout_ms=3000,
            )
            self.assertIn(str(archive_path), dialog.operation_status.toPlainText())
            self.assertEqual(tray.dashboard.status.text(), "Existing reading warning")
            with zipfile.ZipFile(archive_path) as archive:
                timeline = archive.read("reading-session/timeline.jsonl")
                events = json.loads(archive.read("runtime-events.json"))["events"]
            self.assertIn(
                "Creating support bundle...", [event["message"] for event in events]
            )
            tray.shutdown()
            restored = TrayApplication(self.application, pocket_runtime=Mock())
            self.assertIsInstance(
                restored.diagnostic_sessions.current, SavedDiagnosticSession
            )
            self.assertEqual(
                restored.diagnostic_sessions.current.session_id, session.session_id
            )
            restored.open_support_center()
            dialog = restored.support_dialog
            self.wait_until(dialog.reading_export.isEnabled)
            archive_path.unlink()
            dialog.reading_start.click()
            current = restored.diagnostic_sessions.current
            self.assertIsInstance(current, ReadingDiagnosticSession)
            history = dialog.reading_history
            self.wait_until(lambda: history.topLevelItemCount() == 2)
            for row in range(history.topLevelItemCount()):
                item = history.topLevelItem(row)
                if item.data(0, Qt.ItemDataRole.UserRole) == session.session_id:
                    history.setCurrentItem(item)
                    break
            self.assertEqual(
                dialog.selected_diagnostic_session().session_id, session.session_id
            )
            self.wait_until(dialog.reading_export.isEnabled)
            dialog.reading_export.click()
            self.wait_until(
                lambda: (
                    archive_path.is_file()
                    and not restored.diagnostic_sessions.export_runner.active
                ),
                timeout_ms=3000,
            )
            with zipfile.ZipFile(archive_path) as archive:
                report = json.loads(archive.read("reading-session/session.json"))
                self.assertEqual(report["session_id"], session.session_id)
                self.assertEqual(
                    archive.read("reading-session/timeline.jsonl"), timeline
                )
                self.assertIn("reading-session/runtime.jsonl", archive.namelist())
            self.assertIs(restored.diagnostic_sessions.current, current)
            self.assertEqual(current.status()["status"], "recording")
            restored.shutdown()

    def test_diagnostic_capture_failure_is_visible_once_outside_support(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        self.addCleanup(tray.shutdown)
        status = {
            "session_id": "session-1",
            "status": "recording",
            "media_status": "degraded",
            "media_error": "capture exited",
        }
        tray.diagnostic_sessions.current = Mock(session_id=status["session_id"])
        tray.diagnostic_sessions.current.status.return_value = status
        tray._refresh_speech_runtime()
        self.assertIsNone(tray.support_dialog)
        self.assertIn(
            "Diagnostic media recording is incomplete", tray.dashboard.status.text()
        )
        self.assertNotIn(
            "Reading logs continue", tray.compact_controller.action_reason.toPlainText()
        )
        tray.set_status("Reading current dialogue")
        tray._refresh_speech_runtime()
        self.assertEqual(tray.dashboard.status.text(), "Reading current dialogue")
        events = [
            event
            for event in tray.support_log.snapshot()
            if event["level"] == "diagnostic-recording"
        ]
        self.assertEqual(len(events), 1)

    def test_quit_closes_reading_authority_before_waiting_for_recorders(self):
        tray = TrayApplication(self.application, AppSettings(), pocket_runtime=Mock())
        session = Mock()
        session.stop.side_effect = lambda **kwargs: self.assertTrue(
            tray.controller.shutdown_requested.is_set()
        )
        tray.diagnostic_sessions.current = session
        tray.shutdown()
        session.stop.assert_called_once_with(timeout=15)

    def test_quit_waits_for_live_worker_before_closing_retained_runtime(self):
        release = Event()
        retained_closed = Event()
        used_closed_runtime = Event()
        moss_runtime = Mock(loaded=False)
        moss_runtime.shutdown.side_effect = retained_closed.set
        pocket_runtime = Mock()
        controller = AppController(AppSettings())
        backend = Mock()
        controller.tts = backend
        controller.live_reader = Mock()
        controller.live_reader.wait.side_effect = TimeoutError("reader did not stop")

        def prepare_playback():
            if retained_closed.is_set():
                used_closed_runtime.set()
            backend.prepare_playback("Ada", "Still preparing")

        controller.speech_executor = start_blocked_worker(
            self, release, prepare_playback
        )
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
            moss_runtime=moss_runtime,
            pocket_runtime=pocket_runtime,
        )
        timelines_closed = Event()
        original_close = tray.generation_timelines.close

        def close_timelines(**kwargs):
            self.assertTrue(controller.shutdown_complete.is_set())
            try:
                return original_close(**kwargs)
            finally:
                timelines_closed.set()

        tray.generation_timelines.close = Mock(side_effect=close_timelines)
        try:
            tray.shutdown()
            self.assertFalse(retained_closed.is_set())
            self.assertFalse(timelines_closed.is_set())
            self.assertFalse(controller.shutdown_complete.is_set())
            tray._finish_timeline_persistence()
            tray.generation_timelines.close.assert_not_called()
            self.assertFalse(tray.generation_timelines.persistence_status()["closed"])
        finally:
            release.set()

        self.assertTrue(controller.shutdown_complete.wait(1))
        self.assertTrue(retained_closed.wait(1))
        self.assertTrue(timelines_closed.wait(1))
        tray.generation_timelines.close.assert_called_once_with(timeout=1.0)
        self.assertFalse(used_closed_runtime.is_set())
        moss_runtime.shutdown.assert_called_once_with()
        pocket_runtime.shutdown.assert_called_once_with()
        backend.shutdown.assert_called_once_with()
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_shutdown_reports_incomplete_timeline_persistence(self):
        tray = TrayApplication(self.application, AppSettings(), pocket_runtime=Mock())
        self.addCleanup(tray.shutdown)
        status = {
            "enabled": True,
            "writer_running": True,
            "pending": True,
            "error_type": None,
            "closed": True,
        }
        with (
            patch.object(
                tray.generation_timelines, "close", return_value=status
            ) as close,
            self.assertLogs(level="WARNING") as logs,
        ):
            tray.shutdown()
        close.assert_called_once_with(timeout=1.0)
        self.assertTrue(
            any("Timeline report save did not finish" in line for line in logs.output)
        )

    def test_preparation_cancel_does_not_quit_and_quit_waits_for_dialog_completion(
        self,
    ):
        for quitting in (False, True):
            with self.subTest(quitting=quitting):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock()),
                )
                dialog = QDialog(tray.dashboard)
                dialog.has_pending_work = Mock(return_value=False)
                tray.pregeneration_dialog = dialog
                tray.dashboard.embed_preparation(dialog, show=False)
                dialog.finished.connect(tray._pregeneration_finished)
                with patch.object(self.application, "quit") as quit_application:
                    if quitting:
                        tray.request_quit()
                    else:
                        dialog.reject()
                    self.assertIsNone(tray.pregeneration_dialog)
                    quit_application.assert_not_called()
                    self.application.processEvents()
                    if quitting:
                        quit_application.assert_called_once_with()
                    else:
                        quit_application.assert_not_called()
                tray.shutdown()

    def test_direct_quit_is_deferred_and_bound_to_application_lifetime(self):
        for destroy_context in (False, True):
            with self.subTest(destroy_context=destroy_context):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock()),
                )
                context = QObject()
                context.quit = Mock()
                tray.application = context
                tray.request_quit()
                context.quit.assert_not_called()
                if destroy_context:
                    context.deleteLater()
                    QCoreApplication.sendPostedEvents(
                        context, QEvent.Type.DeferredDelete
                    )
                self.application.processEvents()
                if destroy_context:
                    context.quit.assert_not_called()
                else:
                    context.quit.assert_called_once_with()
                tray.application = self.application
                tray.shutdown()

    def test_live_compute_tracks_backend_replacement_without_technical_details(self):
        controller = Mock()
        controller.speech_backend.runtime_status = "GPU: RTX 2070 SUPER"
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.assertIn("GPU: RTX 2070 SUPER", tray.dashboard.reading_report())
        controller.speech_backend = None
        tray._refresh_speech_runtime()
        self.assertIn("not loaded", tray.dashboard.reading_report())
        tray.shutdown()
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_load_openmoss_only_loads_an_installed_model(self):
        controller = Mock(is_live_running=False)
        controller.voice_registry_initializer.return_value = object()
        runtime = Mock(loaded=False)
        tray = TrayApplication(
            self.application,
            AppSettings(speech_backend="moss-tts"),
            controller_factory=Mock(return_value=controller),
            moss_runtime=runtime,
        )
        tray.moss_runtime_runner = Mock(active=False)

        with patch.object(tray.model_setup, "is_ready_for_use", return_value=False):
            tray.toggle_moss_runtime()
        tray.moss_runtime_runner.start.assert_not_called()
        with patch.object(tray.model_setup, "is_ready_for_use", return_value=True):
            tray.toggle_moss_runtime()
        self.assertFalse(
            tray.moss_runtime_runner.start.call_args.kwargs["allow_download"]
        )
        tray.shutdown()
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_settings_openmoss_action_tracks_loading_and_unload_in_modal_dialog(self):
        with TemporaryDirectory() as directory:
            settings = AppSettings(speech_backend="moss-tts")
            controller = Mock(
                settings=settings,
                is_live_running=False,
                voice_library=VoiceLibrary(directory),
            )
            runtime = Mock(loaded=False)
            tray = TrayApplication(
                self.application,
                settings,
                controller_factory=Mock(return_value=controller),
                moss_runtime=runtime,
            )
            runner = Mock(active=False)
            tray.moss_runtime_runner = runner
            runner.start.side_effect = lambda *args, **kwargs: setattr(
                runner, "active", True
            )
            runtime.unload.side_effect = lambda: setattr(runtime, "loaded", False)
            dialog = tray._create_settings_dialog()
            self.addCleanup(delete_dialog, dialog)
            dialog.navigation.select("Speech")
            states = []

            def exercise():
                button = dialog.moss_runtime_button
                states.append((button.isVisible(), button.text(), button.isEnabled()))
                button.click()
                states.append((button.isVisible(), button.text(), button.isEnabled()))
                runner.active = False
                runtime.loaded = True
                tray._moss_runtime_finished(None, None)
                states.append((button.isVisible(), button.text(), button.isEnabled()))
                button.click()
                states.append((button.isVisible(), button.text(), button.isEnabled()))
                dialog.reject()

            with patch(
                "vntts.app.OnboardingDiagnostics.moss_installation_space",
                return_value=None,
            ):
                QTimer.singleShot(0, exercise)
                dialog.exec()
            self.assertEqual(
                states,
                [
                    (True, "Load OpenMOSS", True),
                    (True, "Loading OpenMOSS", False),
                    (True, "Unload OpenMOSS", True),
                    (True, "Load OpenMOSS", True),
                ],
            )
            runner.start.assert_called_once()
            runtime.unload.assert_called_once()
            controller.is_live_running = True
            tray._refresh_speech_runtime()
            self.assertFalse(dialog.moss_runtime_button.isEnabled())
            tray.toggle_moss_runtime()
            runner.start.assert_called_once()
            controller.is_live_running = False
            controller.runtime_control_snapshot.return_value = {"speaking": True}
            tray._refresh_speech_runtime()
            self.assertFalse(dialog.moss_runtime_button.isEnabled())
            tray.toggle_moss_runtime()
            runner.start.assert_called_once()
            tray.settings = settings.updated(speech_backend="pocket-tts")
            tray._refresh_speech_runtime()
            self.assertFalse(dialog.model_form.isRowVisible(dialog.moss_runtime_button))

    def test_support_copies_live_reading_context_without_reopening(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray.open_support_center()
        tray.set_dialog("Mira", "First line.")
        tray.support_dialog.copy_reading_report_button.click()
        self.assertIn("First line.", self.application.clipboard().text())
        tray.set_dialog("Ada", "Current line.")
        tray.support_dialog.copy_reading_report_button.click()
        self.assertIn("Current line.", self.application.clipboard().text())
        self.assertNotIn("First line.", self.application.clipboard().text())

    def test_persistent_recognition_issue_can_stop_live_and_open_calibration(self):
        controller = Mock(is_ready=True, is_live_running=True)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        tray.set_live(True)
        tray.dashboard.show_reading()
        tray.set_screen_observation(
            ScreenObservation("", True, lambda: True, controller.live_reader)
        )
        tray.set_screen_observation(
            ScreenObservation("", True, lambda: True, controller.live_reader)
        )
        tray.dashboard._recognition_timeout()
        self.assertFalse(tray.dashboard.recognition_area.isHidden())
        self.assertTrue(tray.dashboard.check_dialogue_area_button.isEnabled())
        with patch.object(tray, "_stop_live_then", return_value=True) as stop:
            tray.dashboard.check_dialogue_area_button.click()
        self.assertEqual(stop.call_args.args[0], tray.reading_calibration._after_stop)

    def test_missing_saved_pack_opens_settings_without_starting_playback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "settings.json"
            saved = AppSettings(
                game_pack=str(root / "missing-game-pack.json"),
                onboarding_completed=True,
                compact_controls=True,
            )
            saved.save(path)
            controller = Mock(is_ready=False)
            with (
                patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(path)}),
                isolated_application_error_log(),
                patch("vntts.app.get_local_data_directory", return_value=root),
                patch(
                    "vntts.app.QSystemTrayIcon.isSystemTrayAvailable",
                    return_value=False,
                ),
            ):
                tray_application = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=controller),
                    profile_store=GameProfileStore(root / "profiles.json"),
                )
                tray_application.start()
                self.assertTrue(tray_application.dashboard.isVisible())
                self.assertTrue(tray_application.settings_action.isEnabled())
                self.assertFalse(tray_application.read_action.isEnabled())
                self.assertFalse(tray_application.live_action.isEnabled())
                self.assertEqual(tray_application.settings.game_pack, saved.game_pack)
                self.assertIn("Open Settings", tray_application.status_action.text())
                controller.prepare_startup.assert_not_called()
                controller.start.assert_not_called()
                self.assertIsNone(tray_application.hotkey_listener)
                tray_application.shutdown()
                delete_dialog(tray_application.dashboard)
                delete_dialog(tray_application.compact_controller)

    def test_tray_menu_and_commands_follow_their_native_owner_lifetimes(self):
        gui_thread = get_ident()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        menu = tray.menu
        actions = [value for value in vars(tray).values() if isinstance(value, QAction)]
        self.assertTrue(actions)
        native_tray = destruction_threads(tray.tray)
        native_menu = destruction_threads(menu)
        native_actions = [destruction_threads(action) for action in actions]

        tray.shutdown()
        tray.shutdown()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(tray.tray))
        self.assertFalse(isValid(menu))
        self.assertEqual(native_tray, [gui_thread])
        self.assertEqual(native_menu, [gui_thread])
        self.assertTrue(all(not threads for threads in native_actions))
        self.assertTrue(all(isValid(action) for action in actions))

        tray.deleteLater()
        QCoreApplication.sendPostedEvents(tray, QEvent.Type.DeferredDelete)
        self.assertTrue(all(not isValid(action) for action in actions))
        self.assertEqual(native_actions, [[gui_thread]] * len(actions))
        delete_dialog(tray.dashboard)
        delete_dialog(tray.compact_controller)

    def test_tray_shell_exposes_runtime_controls(self):
        controller = Mock()
        controller_factory = Mock(return_value=controller)

        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=controller_factory,
        )

        self.assertEqual(tray_application.read_action.text(), "Read current line")
        self.assertEqual(tray_application.dialog_action.text(), "No text detected")
        self.assertEqual(tray_application.show_dashboard_action.text(), "Full controls")
        self.assertEqual(
            tray_application.show_compact_action.text(), "Compact controls"
        )
        self.assertEqual(tray_application.live_action.text(), "Start reading")
        self.assertEqual(
            tray_application.calibrate_action.text(),
            "Edit reading areas…",
        )
        self.assertEqual(
            tray_application.diagnostics_action.text(),
            "Live diagnostics",
        )
        self.assertEqual(tray_application.readiness_action.text(), "Check readiness")
        self.assertEqual(tray_application.setup_action.text(), "Run setup")
        self.assertEqual(tray_application.profiles_action.text(), "Game profiles...")
        self.assertEqual(
            tray_application.corrections_action.text(),
            "OCR corrections...",
        )
        self.assertEqual(
            tray_application.ocr_review_action.text(),
            "Review uncertain OCR...",
        )
        self.assertEqual(
            tray_application.pregeneration_action.text(),
            "Prepare offline audio...",
        )
        self.assertEqual(
            tray_application.assets_action.text(),
            "Voice libraries...",
        )
        self.assertTrue(tray_application.speaker_mapping.action.isVisible())
        self.assertEqual(
            tray_application.voice_preview_action.text(),
            "Choose narrator voice...",
        )
        self.assertEqual(tray_application.history_action.text(), "History...")
        self.assertEqual(
            tray_application.support_action.text(),
            "Support and logs",
        )
        self.assertIs(tray_application.tray.parent(), tray_application)
        self.assertEqual(
            tray_application.macos_permissions_action.text(),
            "macOS permissions...",
        )
        for menu in (
            tray_application.menu,
            tray_application.playback_menu,
            tray_application.setup_menu,
            tray_application.support_menu,
        ):
            for action in menu.actions():
                if (
                    action
                    not in (
                        tray_application.status_action,
                        tray_application.dialog_action,
                        tray_application.auto_advance_reason_action,
                    )
                    and not action.isSeparator()
                ):
                    self.assertFalse(action.icon().isNull(), action.text())
                    self.assertTrue(action.isIconVisibleInMenu(), action.text())
        tray_destroyed = []
        tray_application.tray.destroyed.connect(lambda: tray_destroyed.append(True))
        self.assertFalse(tray_application.read_action.isEnabled())
        self.assertFalse(tray_application.live_action.isEnabled())
        self.assertFalse(tray_application.sequence_resync_action.isVisible())
        top_level = {
            action.text()
            for action in tray_application.menu.actions()
            if not action.isSeparator()
        }
        self.assertIn("Reading", top_level)
        self.assertIn("Setup", top_level)
        self.assertIn("Support", top_level)
        self.assertNotIn("Settings...", top_level)
        self.assertNotIn(
            "Emergency stop",
            {action.text() for action in tray_application.playback_menu.actions()},
        )
        self.assertIn(
            tray_application.readiness_action,
            tray_application.setup_menu.actions(),
        )
        self.assertIn(
            tray_application.diagnostics_action,
            tray_application.support_menu.actions(),
        )
        tray_application.shutdown()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertEqual(tray_destroyed, [True])
        controller.shutdown.assert_called_once_with()

    def test_dashboard_groups_commands_by_purpose_without_a_menu_bar(self):
        with patch.object(TrayApplication, "open_assets") as open_libraries:
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=Mock()),
            )
        dashboard = tray.dashboard
        self.assertIsNone(dashboard.menuWidget())
        self.assertEqual(
            dashboard.game_setup_menu.actions(),
            [
                tray.capture_settings_action,
                tray.setup_action,
                tray.profiles_action,
                tray.cancel_configuration_action,
            ],
        )
        self.assertEqual(
            dashboard.ocr_menu.actions(),
            [tray.corrections_action, tray.ocr_review_action],
        )
        with patch.object(tray, "open_settings") as open_settings:
            tray.capture_settings_action.trigger()
        open_settings.assert_called_once_with(section="Capture and OCR")
        self.assertEqual(
            dashboard.help_menu.actions(), [tray.readiness_action, tray.support_action]
        )
        self.assertIsInstance(dashboard.history_button, QPushButton)
        self.assertEqual(
            dashboard.history_button.iconSize(), dashboard.read_button.iconSize()
        )
        self.assertEqual(
            dashboard.history_button.iconSize(), dashboard.compact_button.iconSize()
        )
        tray.assets_action.setEnabled(True)
        dashboard.voice_libraries_button.click()
        open_libraries.assert_called_once_with()
        tray.assets_action.setEnabled(False)
        self.assertFalse(dashboard.voice_libraries_button.isEnabled())

    def test_macos_application_menu_uses_native_settings_and_quit_actions(self):
        with patch("vntts.app.sys.platform", "darwin"):
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=Mock()),
            )
        self.assertIsNone(tray.dashboard.menuWidget())
        self.assertIsNone(tray._application_menu_bar.parent())
        self.assertEqual(
            tray.settings_action.menuRole(), QAction.MenuRole.PreferencesRole
        )
        self.assertEqual(tray.quit_action.menuRole(), QAction.MenuRole.QuitRole)
        self.assertEqual(
            tray.settings_action.shortcut(),
            QKeySequence(QKeySequence.StandardKey.Preferences),
        )
        self.assertEqual(
            tray.quit_action.shortcut(), QKeySequence(QKeySequence.StandardKey.Quit)
        )
        menu_actions = [
            action
            for menu in tray._application_menu_bar.findChildren(type(tray.menu))
            for action in menu.actions()
        ]
        self.assertIn(tray.settings_action, menu_actions)
        self.assertIn(tray.quit_action, menu_actions)

    def test_reading_shows_played_dialogue_from_the_worker_on_the_ui_thread(self):
        history = DialogueHistory()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(history=history)),
        )
        panel = tray.dashboard.recent_dialogue
        threads = []
        panel.textChanged.connect(lambda: threads.append(get_ident()))
        worker = Thread(target=history.add, args=("Ada", "Now playing."))
        worker.start()
        worker.join()
        self.assertEqual(threads, [])
        self.application.processEvents()
        self.assertIn("Now playing.", panel.toPlainText())
        self.assertEqual(set(threads), {get_ident()})
        tray.shutdown()
        self.assertIsNone(history.changed_handler)

    def test_reading_shifts_the_previous_three_only_when_a_new_line_starts(self):
        history = DialogueHistory()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(history=history)),
        )
        self.addCleanup(tray.shutdown)
        tray.set_live(True)
        panel = tray.dashboard.recent_dialogue
        for generation, line in enumerate(("First.", "Second.", "Third.", "Wait."), 1):
            tray.set_dialog("Ada", line)
            history.add("Ada", line, utterance=("game", generation))
        previous = "Ada\nFirst.\nAda\nSecond.\nAda\nThird."
        self.assertEqual(panel.toPlainText(), previous)
        for speaker, text in (("Narrator", "Wait"), ("Ada", "Wait."), ("Ada", "W")):
            tray.set_dialog(speaker, text)
            self.assertEqual(panel.toPlainText(), previous)
        # A new utterance can repeat the exact same words and speaker.
        history.add("Ada", "Wait.", utterance=("game", 5))
        tray.set_dialog("Ada", "Wait.")
        self.assertEqual(panel.toPlainText(), "Ada\nSecond.\nAda\nThird.\nAda\nWait.")
        self.assertEqual(
            [entry.text for entry in history.snapshot()][-2:], ["Wait."] * 2
        )

    def test_reading_clears_queued_lines_when_switching_same_title_windows(self):
        history = DialogueHistory()
        original = WindowInfo(1, "Game", 10)
        chosen = WindowInfo(2, "Game", 20)
        controller = Mock(history=history, selected_game_window=original)
        controller.select_game_window.side_effect = lambda window: setattr(
            controller, "selected_game_window", window
        )
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Game"),
            controller_factory=Mock(return_value=controller),
        )
        tray.dashboard.set_dialogue("Ada", "Old line.")
        worker = Thread(target=history.add, args=("Ada", "Old line."))
        worker.start()
        worker.join()
        with (
            patch("vntts.app.list_windows", return_value=[original, chosen]),
            patch.object(tray, "_start_configuration_apply"),
        ):
            tray._apply_capture_source(chosen)
        self.application.processEvents()
        self.assertTrue(tray.dashboard.dialogue_card.isHidden())
        panel = tray.dashboard.recent_dialogue
        self.assertEqual(panel.toPlainText(), "")
        history.add("Lucy", "New line.")
        self.assertIn("New line.", panel.toPlainText())
        self.assertNotIn("Old line.", panel.toPlainText())
        self.assertEqual(
            [entry.text for entry in history.snapshot()], ["Old line.", "New line."]
        )

    def test_dashboard_history_button_uses_the_existing_history_handler(self):
        with patch.object(TrayApplication, "open_history") as open_history:
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=Mock()),
            )
            history = tray.dashboard.history_button
            tray.reading_controls.suspend_modal_launchers()
            self.assertFalse(history.isEnabled())
            history.click()
            open_history.assert_not_called()
            tray.reading_controls.refresh()
            self.assertTrue(history.isEnabled())
            history.click()
        open_history.assert_called_once_with()

    def test_runtime_capabilities_match_all_three_control_surfaces(self):
        controller = Mock()
        controller.is_live_running = False
        controller.live_reader.runtime_control_snapshot.return_value = {}
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.lifecycle.ready = True
        cases = (
            ("idle", False, {}, (True, True, False)),
            ("live", True, {}, (False, True, True)),
            (
                "speaking",
                False,
                {"speaking": True},
                (False, True, True),
            ),
            (
                "paused",
                False,
                {"paused": True},
                (False, True, True),
            ),
            (
                "unavailable-paused",
                False,
                {"paused": True},
                (False, True, True),
            ),
            (
                "starting",
                False,
                {"starting": True, "queued": True},
                (False, True, False),
            ),
            (
                "queued",
                False,
                {"queued": True},
                (False, True, True),
            ),
        )
        for name, live, snapshot, expected in cases:
            with self.subTest(state=name):
                tray_application.lifecycle.ready = name != "unavailable-paused"
                controller.is_live_running = live
                controller.live_reader.runtime_control_snapshot.return_value = snapshot
                tray_application.reading_controls.refresh()
                tray_state = tuple(
                    action.isEnabled()
                    for action in (
                        tray_application.read_action,
                        tray_application.live_action,
                        tray_application.pause_action,
                    )
                )
                dashboard_state = tuple(
                    button.isEnabled()
                    for button in (
                        tray_application.dashboard.read_button,
                        tray_application.dashboard.live_button,
                        tray_application.dashboard.pause_button,
                    )
                )
                compact_state = tuple(
                    button.isEnabled()
                    for button in (
                        tray_application.compact_controller.read_button,
                        tray_application.compact_controller.live_button,
                        tray_application.compact_controller.pause_button,
                    )
                )
                self.assertEqual(tray_state, expected)
                self.assertEqual(dashboard_state, expected)
                self.assertEqual(compact_state, expected)
                for action, button in (
                    (
                        tray_application.live_action,
                        tray_application.dashboard.live_button,
                    ),
                    (
                        tray_application.pause_action,
                        tray_application.dashboard.pause_button,
                    ),
                ):
                    self.assertEqual(
                        action.icon().pixmap(24).toImage(),
                        button.icon().pixmap(24).toImage(),
                    )
                self.assertEqual(
                    tray_application.compact_controller.mode.text(),
                    {
                        "idle": "Ready",
                        "live": "Waiting for next line",
                        "speaking": "Speaking",
                        "paused": "Paused",
                        "unavailable-paused": "Paused",
                        "starting": "Starting",
                        "queued": "Preparing line",
                    }[name],
                )
                self.assertEqual(
                    tray_application.live_action.text(),
                    "Stop reading"
                    if name
                    in {
                        "live",
                        "speaking",
                        "paused",
                        "unavailable-paused",
                        "queued",
                        "starting",
                    }
                    else "Start reading",
                )
        tray_application.shutdown()

    def test_pause_resume_transports_dispatch_once_and_leave_stop_distinct(self):
        snapshot = {"paused": False}
        controller = Mock(is_live_running=True)
        controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)

        def toggle_pause():
            snapshot["paused"] = not snapshot["paused"]
            return snapshot["paused"]

        controller.toggle_speech_pause.side_effect = toggle_pause
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.lifecycle.ready = True
        tray.reading_controls.refresh()
        triggers = (
            tray.dashboard.pause_button.click,
            tray.compact_controller.pause_button.click,
            tray.pause_action.trigger,
        )
        for trigger in triggers:
            for paused in (True, False):
                with self.subTest(transport=trigger, paused=paused):
                    calls = controller.toggle_speech_pause.call_count
                    trigger()
                    self.assertEqual(
                        controller.toggle_speech_pause.call_count, calls + 1
                    )
                    self.assertEqual(snapshot["paused"], paused)
                    label = "Resume speech" if paused else "Pause speech"
                    self.assertEqual(
                        tray.dashboard.pause_button.accessibleName(), label
                    )
                    self.assertEqual(
                        tray.compact_controller.pause_button.accessibleName(), label
                    )
                    self.assertEqual(tray.pause_action.text(), label)
        snapshot["paused"] = True
        tray.lifecycle.ready = False
        tray.reading_controls.refresh()
        tray.pause_action.trigger()
        self.assertFalse(snapshot["paused"])
        with patch.object(tray, "_request_stop_reading") as stop:
            calls = controller.toggle_speech_pause.call_count
            tray.dashboard.live_button.click()
            stop.assert_called_once_with()
            self.assertEqual(controller.toggle_speech_pause.call_count, calls)
        tray.shutdown()

    def test_pause_rechecks_owner_and_rejects_stopping_modal_and_late_stopped_state(
        self,
    ):
        snapshot = {"paused": False, "speaking": True}
        controller = Mock(is_live_running=False)
        controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.lifecycle.ready = True
        tray.reading_controls.refresh()
        with patch("vntts.app.QApplication.activeModalWidget", return_value=object()):
            tray.pause_action.trigger()
        controller.toggle_speech_pause.assert_not_called()
        tray.reading_controls.present(
            RuntimeControlState(ready=True, speaking=True, transition="stopping")
        )
        tray.reading_controls.toggle_pause()
        controller.toggle_speech_pause.assert_not_called()
        tray.reading_controls.refresh()
        snapshot.update(starting=True, queued=True)
        tray.reading_controls.toggle_pause()
        controller.toggle_speech_pause.assert_not_called()
        snapshot.clear()
        snapshot.update(paused=False, speaking=False, queued=False)
        tray.dashboard.pause_button.click()
        controller.toggle_speech_pause.assert_not_called()
        tray.set_speech_paused(True)
        for control in (
            tray.pause_action,
            tray.dashboard.pause_button,
            tray.compact_controller.pause_button,
        ):
            self.assertFalse(control.isEnabled())
        self.assertEqual(tray.pause_action.text(), "Pause speech")
        for button in (
            tray.dashboard.pause_button,
            tray.compact_controller.pause_button,
        ):
            self.assertEqual(button.accessibleName(), "Pause speech")
            self.assertEqual(
                button.text(), "Pause" if button is tray.dashboard.pause_button else ""
            )
        controller.toggle_live.assert_not_called()
        tray.shutdown()

    def test_status_refresh_preserves_voice_picker_action_lock(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        tray_application.lifecycle.ready = True
        tray_application.voice_editor.attach(Mock(), initial=tray_application.settings)
        tray_application.reading_controls.refresh()
        self.assertFalse(tray_application.voice_preview_action.isEnabled())

        tray_application.set_status("Choose a voice in Voices.")

        self.assertFalse(tray_application.voice_preview_action.isEnabled())
        tray_application.voice_editor.current = None
        tray_application.shutdown()

    def test_notifications_do_not_become_reading_blockers(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        message = "Prepared audio is active."

        tray.set_status(message)

        for controls in (tray.dashboard, tray.compact_controller):
            if controls is tray.compact_controller:
                status_text = ""
                reason_text = controls.action_reason.toPlainText()
            else:
                status_text = controls.status.text()
                reason_text = controls.action_reason.text()
            if controls is tray.dashboard:
                self.assertEqual(status_text, message)
            self.assertNotIn(message, reason_text)
            self.assertFalse(controls.live_button.isEnabled())
        self.assertEqual(
            tray.dashboard.prepare_reading_button.text(), "Set up and start"
        )
        self.assertTrue(tray.dashboard.action_reason.isHidden())
        self.assertEqual(
            tray.compact_controller.action_reason.toPlainText(),
            "Open Reading to finish setup.",
        )
        self.assertNotIn(message, tray.live_action.toolTip())
        tray.shutdown()

    def test_controller_failure_remains_specific_after_unrelated_notification(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        tray.report_controller_error(RuntimeError("Speech model failed to load"))
        tray.set_ready(False)
        self.assertIn("Speech model failed to load", tray.dashboard.status.text())

        tray.set_status("OCR corrections saved")
        self.assertEqual(
            tray.dashboard.prepare_reading_button.text(), "Check readiness"
        )

        for controls in (tray.dashboard, tray.compact_controller):
            reason_text = (
                controls.action_reason.toPlainText()
                if controls is tray.compact_controller
                else controls.action_reason.text()
            )
            self.assertIn("Speech model failed to load", reason_text)
            self.assertIn("Check readiness", reason_text)
            self.assertEqual(
                controls.live_button.toolTip(),
                reason_text,
            )
        self.assertIn("Speech model failed to load", tray.live_action.toolTip())
        tray.set_ready(True)
        tray.set_ready(False)
        self.assertNotIn(
            "Speech model failed to load", tray.dashboard.action_reason.text()
        )
        tray.shutdown()

    def test_failed_initialization_keeps_error_in_both_reading_controls(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        tray.lifecycle.reading_start = ReadingStart(tray._begin_controller_lifecycle())

        tray.reading_startup.finished(None, RuntimeError("model file is missing"))

        self.assertIn("model file is missing", tray.dashboard.status.text())
        for controls in (tray.dashboard, tray.compact_controller):
            reason_text = (
                controls.action_reason.toPlainText()
                if controls is tray.compact_controller
                else controls.action_reason.text()
            )
            self.assertIn("model file is missing", reason_text)
            self.assertIn("Check readiness", reason_text)
        tray.shutdown()

    def test_detected_dialogue_does_not_replace_compact_playback(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        tray.set_dialog("Narrator", "")
        self.assertTrue(tray.compact_controller.speaker.isHidden())
        self.assertEqual(tray.compact_controller.speaker.toPlainText(), "")

        tray.set_dialog("Selone", "A detected line")
        tray.set_dialog("Narrator", "")

        self.assertEqual(tray.dialog_action.text(), "No text detected")
        self.assertEqual(tray.compact_controller.speaker.toPlainText(), "")
        self.assertTrue(tray.compact_controller.speaker.isHidden())
        tray.shutdown()

    def test_tray_non_action_text_is_bounded_without_losing_full_tooltip(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        long_status = "Private diagnostic detail " * 20
        long_dialogue = "A private dialogue sentence " * 20

        tray_application.set_status(long_status)
        tray_application.set_dialog("An especially long speaker", long_dialogue)

        self.assertLessEqual(len(tray_application.status_action.text()), 96)
        self.assertLessEqual(len(tray_application.dialog_action.text()), 96)
        self.assertEqual(tray_application.status_action.toolTip(), long_status)
        self.assertIn(long_dialogue, tray_application.dialog_action.toolTip())
        tray_application.set_status(None)
        self.assertEqual(tray_application.status_action.text(), "")
        tray_application.shutdown()

    def test_notifications_are_bounded_private_and_open_recovery_surface(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        private_error = "/Users/player/private/story.txt: " + "failure " * 80
        with (
            patch.object(tray_application.tray, "showMessage") as notification,
            patch.object(tray_application, "open_support_center") as support,
        ):
            tray_application.show_error(private_error)
            title, body, _icon = notification.call_args.args
            self.assertLessEqual(len(title), 64)
            self.assertLessEqual(len(body), 180)
            self.assertNotIn("/Users/player", body)
            self.assertIn("Support and logs", body)
            tray_application.tray.messageClicked.emit()

        support.assert_called_once_with()
        self.assertIn(private_error, tray_application.status_action.toolTip())
        tray_application.shutdown()

    def test_background_notification_activation_opens_full_controls(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        with (
            patch.object(tray_application.tray, "showMessage") as notification,
            patch.object(tray_application, "show_dashboard") as full_controls,
        ):
            tray_application.notify_background_mode()
            tray_application.notify_background_mode()
            tray_application.tray.messageClicked.emit()

        notification.assert_called_once()
        full_controls.assert_called_once_with()
        tray_application.shutdown()

    def test_desktop_fatal_capture_is_installed_before_native_qt_startup(self):
        def fail_native_startup():
            self.fatal_capture.assert_called_once()
            raise RuntimeError("native startup probe")

        with (
            patch("vntts.app.configure_bundled_dependencies"),
            patch("vntts.app.QApplication.instance", side_effect=fail_native_startup),
            self.assertLogs("vntts.unhandled", level="CRITICAL"),
            self.assertRaisesRegex(RuntimeError, "native startup probe"),
        ):
            main([])

    def test_external_worker_exit_codes_are_validated_before_qt_startup(self):
        workers = (
            ("bootstrap", ["--game-content-import-worker", "reverse1999"]),
            ("source_audio_duration", ["--source-audio-publisher-worker", "duration"]),
            ("live_sequence", ["--prepared-sequence-worker"]),
        )
        for module_name, arguments in workers:
            package = ModuleType("r1999extractor")
            package.__path__ = []
            module = ModuleType(f"r1999extractor.{module_name}")
            worker = Mock()
            module.main = worker
            with (
                patch.dict(
                    "sys.modules",
                    {"r1999extractor": package, module.__name__: module},
                ),
                patch("vntts.app.QApplication") as qt_application,
            ):
                for value in (None, True, "0", object()):
                    with self.subTest(module=module_name, value=value):
                        worker.return_value = value
                        with self.assertRaisesRegex(TypeError, "exit code"):
                            main(arguments)
                for code in (0, 1, 7, 127):
                    with self.subTest(module=module_name, code=code):
                        worker.return_value = code
                        self.assertEqual(main(arguments), code)
                worker.assert_called_with([])
                qt_application.assert_not_called()
                self.fatal_capture.assert_not_called()

    def test_packaged_content_import_worker_runs_without_creating_qt(self):
        package = ModuleType("r1999extractor")
        package.__path__ = []
        bootstrap_module = ModuleType("r1999extractor.bootstrap")
        bootstrap = Mock(return_value=0)
        bootstrap_module.main = bootstrap
        with (
            patch.dict(
                "sys.modules",
                {
                    "r1999extractor": package,
                    "r1999extractor.bootstrap": bootstrap_module,
                },
            ),
            patch("vntts.app.QApplication") as qt_application,
        ):
            result = main(
                [
                    "--game-content-import-worker",
                    "reverse1999",
                    "--data-directory",
                    "/tmp/import-output",
                ]
            )

        self.assertEqual(result, 0)
        bootstrap.assert_called_once_with(["--data-directory", "/tmp/import-output"])
        qt_application.assert_not_called()

    def test_packaged_source_audio_semantic_worker_runs_without_creating_qt(self):
        with (
            patch("vntts.source_audio_worker.main", return_value=0) as semantics,
            patch("vntts.app.QApplication") as qt_application,
        ):
            result = main(["--source-audio-publisher-worker", "semantics"])

        self.assertEqual(result, 0)
        semantics.assert_called_once_with()
        qt_application.assert_not_called()

    def test_packaged_prepared_sequence_worker_runs_without_creating_qt(self):
        package = ModuleType("r1999extractor")
        package.__path__ = []
        sequence_module = ModuleType("r1999extractor.live_sequence")
        sequence = Mock(return_value=0)
        sequence_module.main = sequence
        with (
            patch.dict(
                "sys.modules",
                {
                    "r1999extractor": package,
                    "r1999extractor.live_sequence": sequence_module,
                },
            ),
            patch("vntts.app.QApplication") as qt_application,
        ):
            result = main(
                [
                    "--prepared-sequence-worker",
                    "--story-index",
                    "/tmp/story-index.jsonl",
                ]
            )

        self.assertEqual(result, 0)
        sequence.assert_called_once_with(["--story-index", "/tmp/story-index.jsonl"])
        qt_application.assert_not_called()

    def test_packaged_generation_worker_runs_without_creating_qt(self):
        with (
            patch(
                "vntts.authoring.cli_generation.main", return_value=0
            ) as generation_main,
            patch("vntts.app.QApplication") as qt_application,
        ):
            result = main(
                [
                    "--offline-generation-worker",
                    "generate",
                    "--queue",
                    "/tmp/queue.jsonl",
                ]
            )

        self.assertEqual(result, 0)
        generation_main.assert_called_once_with(
            ["generate", "--queue", "/tmp/queue.jsonl"]
        )
        qt_application.assert_not_called()

    def test_offline_audio_action_opens_guided_selection_and_reports_saved_scope(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        job = Mock()
        job.estimate.selected_lines = 42
        voice_plan = Mock()
        voice_plan.groups = (Mock(), Mock(), Mock())
        voice_plan.narrator_fallback_count = 1
        generation_input = Mock()
        generation_input.ready_items = 39
        generation_result = Mock()
        generation_result.generated = 38
        generation_result.failed = 1
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.has_pending_work.return_value = False
        dialog.job.return_value = job
        dialog.voice_plan.return_value = voice_plan
        dialog.generation_input.return_value = generation_input
        dialog.generation_result.return_value = generation_result
        pack_result = OfflinePackResult(
            identity="a" * 64,
            directory=Path("/tmp/offline-pack"),
            manifest=Path("/tmp/offline-pack/game-pack.json"),
            imported=Mock(),
            approved=38,
            live_fallbacks=1,
            story_lines=42,
        )
        dialog.pack_result.return_value = pack_result

        with (
            patch(
                "vntts.games.reverse1999.importer.Reverse1999GameImporter"
            ) as create_importer,
            patch(
                "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                return_value=dialog,
            ) as create_dialog,
            patch.object(tray_application.dashboard, "embed_preparation"),
            patch.object(tray_application.dashboard, "remove_preparation"),
        ):
            result = tray_application.open_pregeneration()
            tray_application._pregeneration_finished(QDialog.DialogCode.Accepted)

        self.assertIs(result, dialog)
        create_dialog.assert_called_once_with(
            tray_application.settings,
            importer=create_importer.return_value,
            audition_service=ANY,
            model_setup=tray_application.model_setup,
            generator=ANY,
            game_narrator_chooser=tray_application._open_preparation_narrator,
            base_pack=None,
            playback_settings=tray_application.settings,
            parent=tray_application.dashboard,
        )
        self.assertIsNone(tray_application.pregeneration_dialog)
        controller.apply_settings.assert_not_called()
        dialog.pack_result.assert_not_called()
        dialog.deleteLater.assert_called_once()
        tray_application.shutdown()
        create_importer.return_value.close.assert_called_once_with()

    def test_continue_warms_selected_offline_model_before_voice_matching(self):
        controller = Mock(is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(
                speech_backend="pocket-tts",
                offline_speech_backend="moss-tts",
                offline_tts_model="selected-moss.gguf",
            ),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock(settings=tray.settings)
        session = Mock()
        with (
            patch.object(tray.voice_auditions, "session", return_value=session),
            patch(
                "vntts.pregeneration.ui.dialog.OfflineAudioPreparationDialog",
                return_value=dialog,
            ),
            patch.object(tray.dashboard, "embed_preparation"),
        ):
            tray.open_pregeneration()
            session.warmup.assert_not_called()
            for connected in dialog.preparationRequested.connect.call_args_list:
                connected.args[0]()
        warmed = session.warmup.call_args.args[0]
        self.assertEqual(warmed.speech_backend, "moss-tts")
        self.assertEqual(warmed.tts_model, "selected-moss.gguf")
        self.assertEqual(tray.settings.speech_backend, "pocket-tts")
        tray.shutdown()

    def test_dashboard_voices_without_a_selected_model_preserves_settings(self):
        settings = AppSettings(live_model_selected=False)
        settings.save(Path(os.environ["VNTTS_SETTINGS_FILE"]))
        controller = Mock(is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        saved = tray._settings_path.read_bytes()
        pool = ManualThreadPool()
        tray.model_setup.runner.thread_pool = pool
        tray.dashboard.show_reading()
        previous_section = tray.dashboard.sections.currentWidget()

        tray.dashboard.show_voices()
        self.assertIs(tray.dashboard.sections.currentWidget(), previous_section)
        self.assertFalse(pool.tasks)
        self.assertIsNone(tray.model_setup._dialog)
        self.assertIsNone(tray.narrator_dialog)
        self.assertIs(tray.dashboard.sections.currentWidget(), previous_section)
        self.assertEqual(tray.settings, settings)
        self.assertEqual(tray._settings_path.read_bytes(), saved)
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_visible_voices_page_hands_warmup_to_the_editor_and_cancels_on_exit(self):
        settings = AppSettings().with_live_model("pocket-tts")
        tray = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(
                return_value=Mock(is_live_running=False, is_ready=False)
            ),
        )
        started = Event()

        # Keep the warmup in flight until we check its cancellation on page exit.
        release = Event()
        self.addCleanup(release.set)

        def load(_settings, *, cancel_event):
            started.set()
            release.wait()

        self.preview_warmup.side_effect = load
        tray.dashboard.show_reading()
        tray.dashboard.show()
        tray.dashboard.show_voices()
        self.assertTrue(started.wait(5))
        session = tray._voices_landing_session
        cancellation = self.preview_warmup.call_args.kwargs["cancel_event"]
        tray.dashboard.narrator_voice_button.click()
        self.assertIs(tray.narrator_dialog.voice_panel.preview_service, session)
        self.assertFalse(cancellation.is_set())
        tray.dashboard.show_reading()
        self.assertTrue(cancellation.is_set())
        self.preview_warmup.assert_called_once()

    def test_dashboard_voices_preserves_installed_model_selection_across_back(
        self,
    ):
        settings = AppSettings(
            live_model_selected=True, offline_speech_backend="coqui-xtts"
        )
        settings.save(Path(os.environ["VNTTS_SETTINGS_FILE"]))
        controller = Mock(is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        pool = ManualThreadPool()
        tray.model_setup.runner.thread_pool = pool
        tray.dashboard.show_reading()

        tray.dashboard.show_voices()
        self.assertIsNone(tray.model_setup._dialog)
        tray.dashboard.narrator_voice_button.click()
        editor = tray.narrator_dialog
        self.assertIsNotNone(editor)
        selected = settings.with_live_model("pocket-tts")
        self.assertEqual(tray.settings, selected)
        self.assertEqual(
            load_app_settings(tray._settings_path, environment={}), selected
        )
        self.assertEqual(editor.settings_value.speech_backend, "pocket-tts")
        self.assertEqual(tray.settings.offline_speech_backend, "coqui-xtts")
        self.assertIs(tray.dashboard.voices_stack.currentWidget(), editor)
        editor.cancel_button.click()
        self.application.processEvents()

        self.assertIsNone(tray.narrator_dialog)
        self.assertEqual(tray.settings, selected)
        self.assertEqual(
            load_app_settings(tray._settings_path, environment={}), selected
        )
        tray.dashboard.narrator_voice_button.click()
        self.assertIsNone(tray.model_setup._dialog)
        self.assertIsNotNone(tray.narrator_dialog)
        self.assertFalse(pool.tasks)
        tray.narrator_dialog.cancel_button.click()
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_stories_voice_preparation_uses_offline_engine_without_replacing_live_choice(
        self,
    ):
        self.enterContext(
            patch(
                "vntts.games.reverse1999.importer.Reverse1999GameImporter.narrator_characters",
                return_value=(),
            )
        )
        settings = AppSettings(
            speech_backend="pocket-tts",
            offline_speech_backend="coqui-xtts",
            live_model_selected=True,
            xtts_terms_accepted=True,
        )
        settings.save(Path(os.environ["VNTTS_SETTINGS_FILE"]))
        controller = Mock(is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        preparation = OfflineAudioPreparationDialog(
            settings,
            discovery=lambda: ContentDiscovery(()),
            game_narrator_chooser=tray._open_preparation_narrator,
            model_setup=tray.model_setup,
        )
        tray.pregeneration_dialog = preparation
        tray.dashboard.embed_preparation(preparation)
        plan, _group, _manifest = ambiguous_fixture(
            tray._settings_path.parent / "story-voice-context"
        )
        preparation.voices.show(replace(plan, synthesis_backend="coqui-xtts"))
        try:
            tray.open_voice_previews(character="Sonetto")
            live_editor = tray.narrator_dialog
            self.assertIsNotNone(live_editor)
            self.assertEqual(live_editor.settings_value.speech_backend, "pocket-tts")
            tray.dashboard.show_stories()
            live_editor._settings_dirty = True
            self.assertTrue(
                preparation.voice_confirmation.edit_confirmed_narrator.isVisibleTo(
                    preparation
                )
            )
            preparation.voice_confirmation.edit_confirmed_narrator.click()
            self.assertIs(tray.narrator_dialog, live_editor)
            self.assertEqual(live_editor.selected_role, "Sonetto")
            self.assertIn(
                "from Stories", live_editor.story_context_warning.label.text()
            )

            with patch.object(tray.model_setup, "request_ready") as prepare:
                live_editor._settings_dirty = False
                tray.dashboard.show_stories()
                self.wait_until(lambda: live_editor.can_change_context)
                preparation.voice_confirmation.edit_confirmed_narrator.click()
                self.wait_until(lambda: tray.narrator_dialog not in (None, live_editor))
                prepare.assert_not_called()

            editor = tray.narrator_dialog
            self.assertIsNotNone(editor)
            self.assertIsNot(editor, live_editor)
            self.assertEqual(editor.selected_role, "Narrator")
            self.assertEqual(editor.settings_value.speech_backend, "coqui-xtts")
            self.assertIn("future reading and preparation", editor.save_scope.text())
            self.assertEqual(tray.settings.speech_backend, "pocket-tts")
            self.assertTrue(tray.settings.live_model_selected)
            editor.result_settings = editor.settings_value
            editor.done(QDialog.DialogCode.Accepted)
            self.application.processEvents()

            self.assertIsNone(tray.narrator_dialog)
            self.assertIs(
                tray.dashboard.sections.currentWidget(), tray.dashboard.stories_stack
            )
            self.assertEqual(tray.settings.speech_backend, "pocket-tts")
            self.assertEqual(tray.settings.offline_speech_backend, "coqui-xtts")
            self.assertTrue(tray.settings.live_model_selected)
            saved = load_app_settings(tray._settings_path, environment={})
            self.assertEqual(saved.speech_backend, "pocket-tts")
            self.assertEqual(saved.offline_speech_backend, "coqui-xtts")
            self.assertTrue(saved.live_model_selected)
            self.assertEqual(preparation.settings.speech_backend, "pocket-tts")
            self.assertEqual(preparation.settings.offline_speech_backend, "coqui-xtts")
            controller.start.assert_not_called()
            controller.toggle_live.assert_not_called()
        finally:
            tray.pregeneration_dialog = None
            tray.dashboard.remove_preparation(preparation)
            delete_dialog(preparation)

    def test_main_narrator_entry_uses_live_settings_with_preparation_open(self):
        controller = Mock(is_ready=False, is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()
        dialog.has_pending_work.return_value = False
        dialog.settings = AppSettings(offline_speech_backend="moss-tts")
        tray_application.pregeneration_dialog = dialog
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog") as factory,
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            tray_application.open_voice_previews()
            factory.assert_called_once_with(
                tray_application.settings,
                tray_application.dashboard,
                preview_service=ANY,
                use_offline_engine=False,
                model_setup=tray_application.model_setup,
                defer_voice_context=False,
            )
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Rejected)
        controller.start.assert_not_called()
        tray_application.pregeneration_dialog = None
        tray_application.shutdown()

    def test_preparation_narrator_entry_uses_offline_settings(self):
        controller = Mock(is_ready=False, is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        preparation = Mock()
        preparation.has_pending_work.return_value = False
        preparation.settings = AppSettings(offline_speech_backend="moss-tts")
        preparation.current_content.return_value = Mock(
            spec=GameContent,
            selections=(
                Mock(selection_id="selected", title="Selected", speakers=("Selone",)),
                Mock(selection_id="other", title="Other", speakers=("Hotelier",)),
            ),
        )
        preparation.selected_story_ids.return_value = ("selected",)
        tray_application.pregeneration_dialog = preparation
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog") as factory,
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            tray_application._open_preparation_narrator(
                preparation.settings, tray_application.dashboard
            )
            factory.assert_called_once_with(
                resolve_pregeneration_settings(preparation.settings),
                tray_application.dashboard,
                preview_service=ANY,
                use_offline_engine=True,
                model_setup=tray_application.model_setup,
                defer_voice_context=True,
            )
            factory.return_value.set_voice_context.assert_called_once_with(
                None,
                character="Narrator",
                roles=("Selone",),
                story_titles=("Selected",),
            )
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Rejected)
        tray_application.pregeneration_dialog = None
        tray_application.shutdown()

    def test_saving_voice_keeps_preferences_changed_while_editor_was_open(self):
        settings = AppSettings(
            capture_mode="window",
            game_window_title="Title",
            auto_advance_enabled=True,
            compact_controls=True,
            tts_speaker_wav="previous.wav",
        )
        tray = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        self.addCleanup(tray.shutdown)
        dialog = Mock(
            result_settings=settings.updated(tts_speaker_wav=None, tts_speaker="marius")
        )
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(tray.dashboard, "embed_narrator"),
            patch.object(tray.dashboard, "remove_narrator"),
            patch.object(tray, "_reload_game_narrator"),
        ):
            tray.open_voice_previews()
            tray.toggle_auto_advance(False)
            self.assertFalse(tray.settings.compact_controls)
            self.assertFalse(tray.settings.auto_advance_enabled)
            self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
        persisted = load_app_settings(tray._settings_path, environment={})
        self.assertEqual(persisted, tray.settings)
        self.assertFalse(persisted.auto_advance_enabled)
        self.assertFalse(persisted.compact_controls)
        self.assertIsNone(persisted.tts_speaker_wav)
        self.assertEqual(persisted.tts_speaker, "marius")

    def test_late_voice_editor_signals_cannot_change_a_new_editor(self):
        tray, _controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        first = GameNarratorDialog(
            tray.settings,
            tray.dashboard,
            preview_service=Mock(),
            defer_voice_context=True,
        )
        with patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=first):
            tray.open_voice_previews()
        first.reject()
        self.assertIsNone(tray.narrator_dialog)
        second = QDialog()
        tray.voice_editor.attach(second, initial=tray.settings)
        tray.dashboard.embed_narrator(second)
        with (
            patch.object(tray.dashboard, "set_voice_editor_busy") as busy,
            patch.object(tray.dashboard, "set_voice_editor_dirty") as dirty,
        ):
            first.busyChanged.emit(True)
            first.settingsChanged.emit(True)
            first.reject()
            busy.assert_not_called()
            dirty.assert_not_called()
        self.assertIs(tray.narrator_dialog, second)
        self.assertIs(tray.dashboard.voices_stack.currentWidget(), second)
        second.reject()
        self.assertIsNone(tray.narrator_dialog)

    def test_quit_waits_for_failed_voice_write_and_finishes_once(self):
        tray, _controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        dialog = GameNarratorDialog(
            tray.settings,
            tray.dashboard,
            preview_service=Mock(),
            defer_voice_context=True,
        )
        pool = ManualThreadPool()
        dialog.voice_panel.decision_runner.thread_pool = pool
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(self.application, "quit") as quit_application,
            patch.object(tray, "_reload_game_narrator") as reload_narrator,
        ):
            tray.open_voice_previews()
            dialog.voice_panel.decision_runner.start(
                Mock(side_effect=OSError("disk full"))
            )
            tray.request_quit()
            self.assertIs(tray.narrator_dialog, dialog)
            quit_application.assert_not_called()
            pool.run_next()
            self.application.processEvents()
            self.assertIsNone(tray.narrator_dialog)
            quit_application.assert_called_once_with()
            reload_narrator.assert_not_called()

    def test_queued_story_editor_switch_cannot_replace_a_new_context(self):
        for interruption in ("stories", "editor", "stop"):
            with self.subTest(interruption=interruption):
                tray, _controller, _pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                tray.pregeneration_dialog = Mock()
                editor = QDialog()
                editor.can_change_context = True
                tray.voice_editor.attach(editor, initial=tray.settings)
                tray.dashboard.embed_narrator(editor)
                tray.open_voice_previews(character="Selone", for_preparation=True)
                self.assertIsNone(tray.narrator_dialog)
                if interruption == "stories":
                    tray.pregeneration_dialog = Mock()
                elif interruption == "editor":
                    tray.voice_editor.attach(Mock(), initial=tray.settings)
                else:
                    tray.emergency_stop()
                with patch.object(tray, "open_voice_previews") as reopen:
                    self.application.processEvents()
                    reopen.assert_not_called()
                tray.pregeneration_dialog = None

    @pocket_model_readiness(True)
    def test_preparation_voice_save_preserves_live_reference(self):
        settings = AppSettings(
            speech_backend="pocket-tts",
            offline_speech_backend="zonos3-mini",
            tts_speaker_wav="live.wav",
            tts_language="fr",
        )
        tray_application = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(return_value=Mock()),
        )
        initial = resolve_pregeneration_settings(settings)
        self.assertNotEqual(initial.tts_language, settings.tts_language)
        dialog = Mock(
            result_settings=initial.updated(
                tts_speaker_wav=None, voice_manifest="voices.json"
            )
        )
        tray_application.voice_editor.attach(dialog, initial=initial, offline=True)
        with (
            patch.object(tray_application.dashboard, "remove_narrator"),
            patch.object(tray_application, "_reload_game_narrator"),
        ):
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Accepted)
        saved = load_app_settings(tray_application._settings_path, environment={})
        self.assertEqual(saved, settings.updated(voice_manifest="voices.json"))
        tray_application.shutdown()

    def test_saved_narrator_label_is_visible_before_reading_engine_starts(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(directory)
            library.select(
                "Narrator",
                route="voice",
                source_id="character:centurion",
                evidence={
                    "source_character": "Player candidate Centurion bd3540bbf881"
                },
            )
            controller = Mock(
                is_ready=False, is_live_running=False, voice_library=library
            )
            tray = TrayApplication(
                self.application,
                AppSettings(speech_backend="moss-tts"),
                controller_factory=Mock(return_value=controller),
            )
            tray.lifecycle.ready = False
            tray.reading_controls.refresh()
            self.assertIn("Centurion", tray.dashboard.speech_narrator.text())
            self.assertNotIn("Player candidate", tray.dashboard.speech_narrator.text())
            self.assertNotIn("Not chosen", tray.dashboard.speech_narrator.text())
            tray.lifecycle.ready = True
            identity = "b" * 64
            diagnostic = f"Player candidate Centurion {identity[:12]}; voice ID: player-candidate:{identity}"
            controller._resolve_voice_label.return_value = diagnostic
            tray.reading_controls.refresh()
            self.assertIn("Centurion", tray.dashboard.speech_narrator.text())
            self.assertNotIn(identity, tray.dashboard.speech_narrator.text())
            self.assertIn(diagnostic, tray.dashboard.reading_report())
            controller.start.assert_not_called()
            tray.shutdown()

    def _prepared_pack_reading_tray(self, root, *, loaded=False, damage=None):
        pack, *_unused, wav = write_synthetic_game_pack(
            root, include_generated=damage != "empty"
        )
        settings = apply_game_pack(
            AppSettings(
                onboarding_completed=True, audio_source_policy="prefer-generated"
            ),
            pack,
        )
        if damage == "missing":
            wav.unlink()
        elif damage == "corrupt":
            wav.write_bytes(b"corrupt audio")
        elif damage == "mismatch":
            settings = settings.updated(story_index="different-story.jsonl")
        controller = Mock(
            is_ready=loaded,
            is_live_running=False,
            is_one_shot_read_running=False,
            settings=settings,
        )
        controller.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        tray.lifecycle.ready = loaded
        preparation = Mock()
        preparation.has_pending_work.return_value = True
        preparation.runtime_playback_settings.return_value = None
        tray.pregeneration_dialog = preparation
        return tray, controller, preparation, wav

    def test_active_pack_remains_readable_during_new_empty_preparation_before_and_after_load(
        self,
    ):
        for loaded in (False, True):
            with self.subTest(loaded=loaded), TemporaryDirectory() as directory:
                tray, controller, preparation, _wav = self._prepared_pack_reading_tray(
                    Path(directory), loaded=loaded
                )
                saved = tray.settings
                tray.reading_controls.refresh()
                state = tray.reading_controls.state()
                self.assertTrue(tray.dashboard.live_button.isEnabled())
                self.assertEqual(state.ready, loaded)
                self.assertEqual(state.can_initialize, not loaded)
                pool = ManualThreadPool()
                tray.reading_startup.runner.thread_pool = pool
                with patch.object(tray, "schedule_hotkeys"):
                    tray.prepare_reading()
                    controller.apply_settings.assert_not_called()
                    controller.start.assert_not_called()
                    self.assertEqual(tray.lifecycle.reading_start.settings, saved)
                    pool.run_next()
                    self.application.processEvents()
                if loaded:
                    controller.apply_settings.assert_called_once_with(
                        saved, cancellation=ANY, for_reading_start=True
                    )
                    controller.start.assert_not_called()
                else:
                    controller.start.assert_called_once_with()
                    controller.apply_settings.assert_not_called()
                self.assertEqual(controller.settings, saved)
                self.assertEqual(tray.settings, saved)
                preparation._cancel_or_reject.assert_not_called()
                tray.pregeneration_dialog = None
                tray.shutdown()

    def _progressive_pack_reading_tray(self, root, *, pending=True, selected=True):
        tray, controller, preparation, _wav = self._prepared_pack_reading_tray(
            root, loaded=True
        )
        tray.settings = tray.settings.updated(
            capture_mode="window", force_live_narrator=True
        )
        paths = []
        for name in ("story.jsonl", "voices.json", "audio.json", "sequence.json"):
            path = root / ("progress-" + name)
            path.touch()
            paths.append(str(path))
        progress = tray.settings.updated(
            game_pack=None,
            story_index=paths[0],
            voice_manifest=paths[1],
            generated_audio_manifest=paths[2],
            live_sequence_plan=paths[3],
            live_sequence_mode="audio-auto",
            audio_source_policy="prefer-game-audio",
            force_live_narrator=False,
        )
        preparation.runtime_playback_settings.return_value = progress
        preparation.has_pending_work.return_value = pending
        controller.speech_backend = Mock()
        controller.unresolved_live_speakers.return_value = ()
        controller.toggle_live.return_value = True
        if selected:
            controller.settings = progress
            tray.preparation_reading.retain(progress)
        return tray, controller, preparation, progress

    def test_required_preparation_without_runtime_never_reads_old_pack(self):
        for loaded in (False, True):
            for pending in (False, True):
                with (
                    self.subTest(loaded=loaded, pending=pending),
                    TemporaryDirectory() as directory,
                ):
                    tray, controller, preparation, _wav = (
                        self._prepared_pack_reading_tray(Path(directory), loaded=loaded)
                    )
                    preparation.has_pending_work.return_value = pending
                    selected = controller.settings
                    with (
                        patch.object(tray, "toggle_live") as start,
                        patch.object(
                            tray.reading_startup.runner, "start"
                        ) as initialize,
                        patch.object(tray.session_owner, "start") as load_reader,
                    ):
                        self.assertIsNone(
                            tray.reading_startup.source_settings(
                                require_preparation=True
                            )
                        )
                        tray._read_prepared_story(True)
                    start.assert_not_called()
                    initialize.assert_not_called()
                    load_reader.assert_not_called()
                    self.assertEqual(controller.settings, selected)
                    preparation._cancel_or_reject.assert_not_called()
                    tray.pregeneration_dialog = None
                    tray.shutdown()

    def test_required_preparation_without_runtime_never_reuses_previous_progress(self):
        with TemporaryDirectory() as directory:
            tray, controller, preparation, previous = (
                self._progressive_pack_reading_tray(Path(directory))
            )
            preparation.runtime_playback_settings.return_value = None
            self.assertEqual(
                tray.reading_startup.source_settings(),
                user_preferences(tray.settings),
            )
            self.assertIsNone(
                tray.reading_startup.source_settings(require_preparation=True)
            )
            with (
                patch.object(tray, "toggle_live") as start,
                patch.object(tray.reading_startup.runner, "start") as initialize,
                patch.object(tray.session_owner, "start") as load_reader,
            ):
                tray._read_prepared_story(True)
            start.assert_not_called()
            initialize.assert_not_called()
            load_reader.assert_not_called()
            self.assertEqual(controller.settings, previous)
            self.assertEqual(tray._runtime_settings(), previous)
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_progressive_options_keep_selected_source_after_preparation(self):
        edits = (
            ("audio_source_policy", "live-tts-only"),
            ("force_live_narrator", False),
            ("live_sequence_mode", "audio-manual"),
            ("auto_advance_enabled", False),
        )
        for pending in (True, False):
            for name, value in edits:
                with (
                    self.subTest(pending=pending, option=name),
                    TemporaryDirectory() as directory,
                ):
                    tray, _controller, _preparation, progress = (
                        self._progressive_pack_reading_tray(
                            Path(directory), pending=pending
                        )
                    )
                    self.assertEqual(
                        tray._runtime_settings().audio_source_policy,
                        progress.audio_source_policy,
                    )
                    tray.settings = tray.settings.updated(**{name: value})
                    effective = tray._runtime_settings()
                    self.assertEqual(getattr(effective, name), value)
                    self.assertEqual(
                        reading_pack_identity(effective),
                        reading_pack_identity(progress),
                    )
                    self.assertEqual(
                        tray.reading_startup.source_settings(),
                        user_preferences(tray.settings),
                    )
                    self.assertEqual(
                        tray.reading_controls.state().ready,
                        name != "live_sequence_mode",
                    )
                    tray.pregeneration_dialog = None
                    tray.shutdown()

    def test_progressive_restart_keeps_source_after_auto_advance_toggle(self):
        for pending in (True, False):
            for entry in ("main", "menu"):
                with (
                    self.subTest(pending=pending, entry=entry),
                    TemporaryDirectory() as directory,
                ):
                    tray, controller, _preparation, progress = (
                        self._progressive_pack_reading_tray(
                            Path(directory), pending=pending
                        )
                    )
                    with patch.object(tray, "_save_settings_candidate"):
                        tray.toggle_auto_advance(False)
                        self.assertEqual(
                            tray._runtime_settings().live_sequence_mode, "audio-auto"
                        )
                        tray.toggle_auto_advance(True)
                        self.assertEqual(
                            tray._runtime_settings().live_sequence_mode, "audio-auto"
                        )
                    tray.reading_controls.refresh()
                    if entry == "main":
                        tray.dashboard.live_button.click()
                    else:
                        tray.live_action.trigger()
                    controller.toggle_live.assert_called_once_with()
                    controller.start.assert_not_called()
                    self.assertEqual(
                        reading_pack_identity(tray._runtime_settings()),
                        reading_pack_identity(progress),
                    )
                    self.assertFalse(tray.lifecycle.busy)
                    self.assertIsNone(tray.last_controller_error)
                    tray.pregeneration_dialog = None
                    tray.shutdown()

    def test_progressive_auto_advance_preserves_manual_sequence_mode(self):
        for mode in ("off", "audio-auto", "audio-manual"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                tray, controller, preparation, progress = (
                    self._progressive_pack_reading_tray(Path(directory), pending=False)
                )
                tray.settings = tray.settings.updated(auto_advance_enabled=False)
                progress = progress.updated(
                    auto_advance_enabled=False, live_sequence_mode=mode
                )
                controller.settings = progress
                preparation.runtime_playback_settings.return_value = progress
                tray.preparation_reading.retain(progress)
                tray.settings = tray.settings.updated(auto_advance_enabled=True)
                effective = tray._runtime_settings()
                self.assertEqual(effective.live_sequence_mode, mode)
                self.assertEqual(
                    reading_pack_identity(effective),
                    reading_pack_identity(progress),
                )
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_progressive_auto_advance_toggle_keeps_reader_state(self):
        for live in (False, True):
            for mode in ("off", "audio-auto", "audio-manual"):
                with (
                    self.subTest(live=live, mode=mode),
                    TemporaryDirectory() as directory,
                ):
                    tray, controller, preparation, progress = (
                        self._progressive_pack_reading_tray(Path(directory))
                    )
                    tray.settings = tray.settings.updated(
                        auto_advance_enabled=False, live_sequence_mode=mode
                    )
                    progress = progress.updated(
                        auto_advance_enabled=False, live_sequence_mode=mode
                    )
                    controller.settings = progress
                    controller.is_live_running = live
                    preparation.runtime_playback_settings.return_value = progress
                    tray.preparation_reading.retain(progress)
                    tray.preparation_reading.bind()
                    backend = controller.speech_backend
                    wait_callback = backend.progress_wait_request
                    controller.navigation.lock = Lock()
                    controller.set_auto_advance_enabled.side_effect = (
                        LiveSessionCommands(controller).set_auto_advance_enabled
                    )
                    with (
                        patch.object(tray, "_save_settings_candidate"),
                        patch.object(
                            tray.reading_startup.runner, "start"
                        ) as initialize,
                    ):
                        tray.toggle_auto_advance(True)
                        self.assertEqual(
                            controller.settings.auto_advance_enabled,
                            mode != "audio-manual",
                        )
                        tray.toggle_auto_advance(False)
                        self.assertFalse(controller.settings.auto_advance_enabled)
                        initialize.assert_not_called()
                    self.assertEqual(controller.settings.live_sequence_mode, mode)
                    self.assertEqual(tray._runtime_settings().live_sequence_mode, mode)
                    self.assertEqual(controller.is_live_running, live)
                    controller.apply_settings.assert_not_called()
                    controller.start.assert_not_called()
                    controller.toggle_live.assert_not_called()
                    controller.live_reader.start.assert_not_called()
                    controller.live_reader.stop.assert_not_called()
                    controller.navigation.load_plan.assert_not_called()
                    self.assertTrue(tray.reading_controls.state().ready)
                    self.assertFalse(tray.lifecycle.busy)
                    self.assertIs(controller.speech_backend, backend)
                    self.assertIs(backend.progress_wait_request, wait_callback)
                    backend.progress_wait_request("line", "digest")
                    self.application.processEvents()
                    preparation.prioritize_line.assert_called_once_with(
                        "line", "digest"
                    )
                    self.assertEqual(
                        reading_pack_identity(controller.settings),
                        reading_pack_identity(progress),
                    )
                    tray.pregeneration_dialog = None
                    tray.shutdown()

    def test_progressive_handoff_keeps_reason_captured_before_slow_initialization(self):
        with TemporaryDirectory() as directory:
            tray, controller, preparation, complete = (
                self._progressive_pack_reading_tray(Path(directory), selected=False)
            )
            pending = complete.updated(
                live_sequence_plan=None, live_sequence_mode="off"
            )
            preparation.runtime_playback_settings.return_value = pending
            preparation.runtime_sequence_unavailable_reason.return_value = (
                SequenceUnavailableReason.NOT_READY
            )

            def apply_settings(requested, **_kwargs):
                controller.settings = requested
                return True

            controller.apply_settings.side_effect = apply_settings
            controller.shutdown.side_effect = lambda: setattr(
                controller, "is_ready", False
            )
            controller.start.side_effect = lambda: (
                setattr(controller, "is_ready", True) or True
            )
            pool = ManualThreadPool()
            tray.reading_startup.runner.thread_pool = pool
            with patch.object(tray, "schedule_hotkeys"):
                tray.prepare_reading(require_preparation=True)
                self.assertTrue(pool.tasks)
                self.assertEqual(
                    tray.lifecycle.reading_start.sequence_reason,
                    SequenceUnavailableReason.NOT_READY,
                )
                preparation.runtime_playback_settings.return_value = complete
                preparation.runtime_sequence_unavailable_reason.return_value = None
                preparation.has_pending_work.return_value = False
                pool.run_next()
                self.application.processEvents()
            self.assertEqual(controller.settings.live_sequence_mode, "off")
            self.assertIsNone(controller.settings.live_sequence_plan)
            self.assertEqual(
                tray.preparation_reading.sequence_reason,
                SequenceUnavailableReason.NOT_READY,
            )
            tray.preparation_reading.bind()
            tray.reading_controls.refresh()
            controller.set_sequence_unavailable_reason.assert_called_with(
                SequenceUnavailableReason.NOT_READY
            )
            self.assertIsNone(tray.lifecycle.reading_start)
            self.assertEqual(pool.tasks, [])

            other_audio = Path(directory) / "other-audio.json"
            other_audio.touch()
            other = pending.updated(generated_audio_manifest=str(other_audio))
            preparation.runtime_playback_settings.return_value = other
            controller.settings = other
            tray.preparation_reading.retain(other)
            tray.preparation_reading.bind()
            controller.set_sequence_unavailable_reason.assert_called_with(None)
            self.assertIsNone(tray.preparation_reading.sequence_reason)
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_progressive_handoff_restarts_loaded_voice_manifest(self):
        with TemporaryDirectory() as directory:
            tray, controller, _preparation, progress = (
                self._progressive_pack_reading_tray(Path(directory), selected=False)
            )

            def apply_settings(requested, **_kwargs):
                controller.settings = (
                    preserve_loaded_runtime_settings(controller.settings, requested)
                    if controller.is_ready
                    else requested
                )
                return True

            controller.apply_settings.side_effect = apply_settings
            controller.shutdown.side_effect = lambda: setattr(
                controller, "is_ready", False
            )
            controller.start.side_effect = lambda: (
                setattr(controller, "is_ready", True) or True
            )
            pool = ManualThreadPool()
            tray.reading_startup.runner.thread_pool = pool
            with patch.object(tray, "schedule_hotkeys"):
                tray._read_prepared_story(True)
                self.assertLessEqual(len(pool.tasks), 1)
                if pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
            self.assertEqual(pool.tasks, [])
            self.assertEqual(
                reading_pack_identity(controller.settings),
                reading_pack_identity(progress),
            )
            controller.toggle_live.assert_called_once_with()
            self.assertTrue(tray.reading_controls.state().ready)
            self.assertFalse(tray.lifecycle.busy)
            self.assertIsNone(tray.last_controller_error)
            backend = controller.speech_backend
            backend.progress_wait_request("line", "digest")
            backend.progress_line_observed("line", "digest")
            self.application.processEvents()
            _preparation.prioritize_line.assert_called_once_with("line", "digest")
            _preparation.readingLineObserved.emit.assert_called_once_with(
                "line", "digest"
            )
            self.assertIsNone(backend.progress_wait_description())
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_ordinary_read_uses_user_settings_until_explicit_progressive_handoff(self):
        with TemporaryDirectory() as directory:
            tray, controller, preparation, _wav = self._prepared_pack_reading_tray(
                Path(directory), loaded=True
            )
            saved = tray.settings
            progress = saved.updated(
                game_pack=None,
                story_index="new-story.jsonl",
                generated_audio_manifest="new-progress.json",
                live_sequence_plan=None,
            )
            preparation.runtime_playback_settings.return_value = progress
            self.assertEqual(tray.reading_startup.source_settings(), saved)
            pool = ManualThreadPool()
            tray.reading_startup.runner.thread_pool = pool
            with (
                patch.object(tray, "schedule_hotkeys"),
                patch.object(tray, "toggle_live") as start,
            ):
                tray.prepare_reading()
                controller.apply_settings.assert_not_called()
                pool.run_next()
                self.application.processEvents()
                controller.apply_settings.assert_called_once_with(
                    saved, cancellation=ANY, for_reading_start=True
                )
                controller.apply_settings.reset_mock()
                tray._read_prepared_story(True)
                start.assert_not_called()
                pool.run_next()
                self.application.processEvents()
            controller.apply_settings.assert_called_once_with(
                progress, cancellation=ANY, for_reading_start=True
            )
            start.assert_called_once()
            self.assertEqual(tray.settings, saved)
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_ordinary_read_releases_explicit_preparation_attachment(self):
        with TemporaryDirectory() as directory:
            tray, controller, preparation, progress = (
                self._progressive_pack_reading_tray(Path(directory))
            )
            ordinary = user_preferences(tray.settings)
            self.assertEqual(tray._runtime_settings(), progress)
            with (
                patch.object(tray.reading_startup.runner, "start") as start,
                patch.object(tray, "schedule_hotkeys"),
            ):
                tray.prepare_reading()
                self.assertEqual(start.call_args.kwargs["settings"], ordinary)
                controller.settings = ordinary
                tray.reading_startup.finished(True, None)
            self.assertIsNone(tray.preparation_reading.selected)
            self.assertIsNone(tray.preparation_reading.progressive_settings())
            self.assertFalse(tray.preparation_reading.preparing)
            self.assertEqual(tray._runtime_settings(), ordinary)
            self.assertEqual(preparation.runtime_playback_settings(), progress)
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_old_saved_story_selection_cannot_pin_another_story_after_restart(self):
        from tests.pregeneration.jobs.test_pack import game_fixture
        from vntts.reading.content.discovery import discover_prepared_audio
        from vntts.reading.content.snapshot import PreparedAudioSnapshot

        with TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "data"
            job, inputs, generated, _items = game_fixture(
                local / "pregeneration" / "old"
            )
            old = OfflinePackPublisher().publish(job, inputs, generated)
            current, line_id, _text, text_hash, wav = write_synthetic_game_pack(
                root / "current"
            )
            snapshot = PreparedAudioSnapshot(
                (
                    *discover_prepared_audio(game_pack=old.manifest).sources,
                    *discover_prepared_audio(game_pack=current).sources,
                )
            )
            preferences = AppSettings(
                capture_mode="window",
                game_window_title="Synthetic Game",
                active_profile_id="saved-profile",
                onboarding_completed=True,
            )
            preferences.save()
            selection = {
                "manifest": str(old.manifest),
                "identity": old.identity,
                "sources": {
                    name: getattr(preferences, name)
                    for name in content_path_setting_names
                },
                "routing": {"force_live_narrator": False, "live_sequence_mode": "off"},
            }
            state = local / "pregeneration" / "playback.json"
            state.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "profiles": {"saved-profile": selection},
                        "windows": {"synthetic game": selection},
                    }
                )
            )
            original = state.read_bytes()
            with patch("vntts.app.get_local_data_directory", return_value=local):
                for _restart in range(2):
                    factory = Mock(
                        return_value=Mock(is_ready=False, is_live_running=False)
                    )
                    tray = TrayApplication(self.application, controller_factory=factory)
                    runtime = factory.call_args.args[0]
                    self.assertIsNone(runtime.game_pack)
                    self.assertEqual(tray.reading_startup.source_settings(), runtime)
                    reader = AppController(
                        runtime,
                        prepared_audio_discovery_factory=lambda *_args, **_kwargs: (
                            snapshot
                        ),
                    )
                    reader.prepared_audio.refresh(force=True)
                    selected = reader.prepared_audio.snapshot
                    self.assertEqual(
                        tuple(source.pack_manifest for source in selected.sources),
                        (current,),
                    )
                    self.assertEqual(
                        selected.library_for(lambda _: True)
                        .find(line_id, text_hash)
                        .audio_path,
                        wav.resolve(),
                    )
                    self.assertEqual(state.read_bytes(), original)
                    tray.shutdown()

    def test_missing_prepared_audio_does_not_block_ordinary_read(self):
        for damage in ("missing", "corrupt", "empty", "mismatch"):
            with self.subTest(damage=damage), TemporaryDirectory() as directory:
                tray, _controller, _preparation, _wav = (
                    self._prepared_pack_reading_tray(Path(directory), damage=damage)
                )
                tray.reading_controls.refresh()
                self.assertTrue(tray.dashboard.prepare_reading_button.isEnabled())
                self.assertFalse(tray.reading_controls.state().ready)
                with patch.object(tray.reading_startup.runner, "start") as start:
                    tray.prepare_reading()
                start.assert_called_once()
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_ordinary_read_does_not_audit_all_active_pack_wavs(
        self,
    ):
        with TemporaryDirectory() as directory:
            tray, _controller, _preparation, wav = self._prepared_pack_reading_tray(
                Path(directory), loaded=True
            )
            original = wav.read_bytes()
            with patch(
                "vntts.game_pack.import_game_pack", wraps=import_game_pack
            ) as admit:
                for _ in range(3):
                    self.assertTrue(tray.reading_controls.state().ready)
                    tray.reading_controls.refresh()
                admit.assert_not_called()
                wav.write_bytes(b"corrupt audio")
                self.assertTrue(tray.reading_controls.state().ready)
                wav.write_bytes(original)
                self.assertTrue(tray.reading_controls.state().ready)
                admit.assert_not_called()
            tray.pregeneration_dialog = None
            tray.shutdown()

    def test_ready_dialogue_starts_with_runtime_progress_settings(self):
        saved = AppSettings(onboarding_completed=True)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        story = Path(directory.name) / "selected-story.jsonl"
        manifest = Path(directory.name) / "generation-state.sqlite3"
        story.touch()
        manifest.touch()
        progress = saved.updated(
            story_index=str(story),
            generated_audio_manifest=str(manifest),
            audio_source_policy="prefer-game-audio",
        )
        backend = Mock()
        controller = Mock(
            is_ready=True,
            is_live_running=False,
            settings=saved,
            speech_backend=backend,
        )
        controller.apply_settings.side_effect = lambda selected, **_kwargs: (
            setattr(controller, "settings", selected) or True
        )
        tray = TrayApplication(
            self.application,
            saved,
            controller_factory=Mock(return_value=controller),
        )
        preparation = Mock()
        preparation.runtime_playback_settings.return_value = progress
        preparation.has_pending_work.return_value = True
        tray.pregeneration_dialog = preparation

        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        with (
            patch.object(tray, "toggle_live") as start_reading,
            patch.object(tray, "schedule_hotkeys"),
        ):
            tray._read_prepared_story(True)
            start_reading.assert_not_called()
            pool.run_next()
            self.application.processEvents()

        controller.apply_settings.assert_called_once_with(
            progress, cancellation=ANY, for_reading_start=True
        )
        backend.progress_wait_request("line", "digest")
        backend.progress_line_observed("line", "digest")
        self.application.processEvents()
        preparation.prioritize_line.assert_called_once_with("line", "digest")
        preparation.readingLineObserved.emit.assert_called_once_with("line", "digest")
        start_reading.assert_called_once_with(window_checked=True)
        self.assertEqual(tray.settings, saved)
        tray.pregeneration_dialog = None
        tray.shutdown()

    def test_navigation_preserves_pending_preparation_without_global_progress(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(
                return_value=Mock(is_ready=False, is_live_running=False)
            ),
        )
        preparation = Mock()
        preparation.has_pending_work.return_value = True
        tray.pregeneration_dialog = preparation
        tray.dashboard.show()
        tray._preparation_activity_changed()
        with patch.object(tray, "_save_settings_candidate"):
            tray.dashboard.show_voices()
            tray.dashboard.show_reading()
        preparation._cancel_or_reject.assert_not_called()
        preparation.reject.assert_not_called()
        preparation.has_pending_work.return_value = False
        tray._preparation_activity_changed()
        preparation._cancel_or_reject.assert_not_called()
        tray.pregeneration_dialog = None
        tray.shutdown()

    def test_live_reading_keeps_background_preparation_controls_available(self):
        controller = Mock(is_ready=True, is_live_running=True)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        preparation = Mock()
        preparation.has_pending_work.return_value = True
        tray.pregeneration_dialog = preparation

        tray.reading_controls.refresh()

        preparation.setEnabled.assert_called_with(True)
        tray.pregeneration_dialog = None
        tray.shutdown()

    def test_cancel_generation_remains_clickable_during_reading_startup(self):
        controller = Mock(is_ready=True, is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        preparation = OfflineAudioPreparationDialog(
            AppSettings(), discovery=lambda: ContentDiscovery(())
        )
        tray.pregeneration_dialog = preparation
        tray.dashboard.embed_preparation(preparation)
        preparation.workflow.stage = PreparationStage.GENERATING
        preparation._set_import_controls(False)
        try:
            tray._begin_controller_lifecycle()
            self.assertTrue(preparation.cancel_button.isEnabled())
            tray._finish_controller_lifecycle(tray.session_owner.generation)
            controller.is_live_running = True
            tray.set_live(True)
            self.assertTrue(preparation.cancel_button.isEnabled())
            tray._begin_controller_lifecycle()
            preparation.cancel_button.click()
            self.assertTrue(preparation.voice_cancel_event.is_set())
            self.assertIn(
                "Cancelling generation", preparation.progress_panel.phase.text()
            )
            tray.set_status("Reading is loading")
            self.assertFalse(preparation.cancel_button.isEnabled())
        finally:
            preparation.workflow.stage = PreparationStage.IDLE
            tray.pregeneration_dialog = None
            tray.dashboard.remove_preparation(preparation)
            delete_dialog(preparation)
            tray.shutdown()

    def test_voice_defaults_remain_editable_after_generation_inputs_are_fixed(self):
        controller = Mock(is_ready=True, is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        preparation = OfflineAudioPreparationDialog(
            AppSettings(), discovery=lambda: ContentDiscovery(())
        )
        tray.pregeneration_dialog = preparation
        try:
            for stage, allowed in (
                (PreparationStage.IMPORTING, False),
                (PreparationStage.LOADING_RESULTS, False),
                (PreparationStage.PLANNING_VOICES, False),
                (PreparationStage.REFRESHING_STORY, False),
                (PreparationStage.PREPARING_INPUTS, False),
                (PreparationStage.GENERATING, True),
                (PreparationStage.RECOVERING, True),
                (PreparationStage.PUBLISHING_PACK, True),
                (PreparationStage.RETAKING, False),
            ):
                with self.subTest(stage=stage):
                    preparation.workflow.stage = stage
                    tray.reading_controls.refresh()
                    for control in (
                        tray.voice_preview_action,
                        tray.speaker_mapping.action,
                        tray.dashboard.narrator_voice_button,
                    ):
                        self.assertEqual(control.isEnabled(), allowed)
                    with patch.object(tray, "_open_narrator_picker") as open_picker:
                        tray.open_voice_previews()
                        self.assertEqual(open_picker.called, allowed)
            preparation.workflow.stage = PreparationStage.GENERATING
            with patch.object(preparation, "apply_narrator_settings") as apply:
                editor = tray.voice_editor.attach(Mock(), initial=tray.settings)
                editor.apply_to_stories(
                    tray.settings.updated(tts_speaker="marius"), preparation
                )
                tray.voice_editor.current = None
                apply.assert_not_called()
            controller.is_live_running = True

            def toggle_live():
                controller.is_live_running = not controller.is_live_running
                return controller.is_live_running

            controller.toggle_live.side_effect = toggle_live
            controller.stop_live.side_effect = lambda: setattr(
                controller, "is_live_running", False
            )
            picker = Mock(result_settings=tray.settings.updated(tts_speaker="marius"))
            with (
                patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=picker),
                patch.object(tray.dashboard, "embed_narrator"),
                patch.object(tray.dashboard, "remove_narrator"),
                patch.object(
                    tray,
                    "_reload_game_narrator",
                    side_effect=lambda *_args, after_apply=None: (
                        after_apply() if after_apply is not None else None
                    ),
                ),
            ):
                tray.open_voice_previews()
                self.wait_until(lambda: tray.narrator_dialog is picker)
                self.assertTrue(controller.is_live_running)
                controller.stop_live.assert_not_called()
                self.assertTrue(preparation.cancel_button.isEnabled())
                self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
                self.assertEqual(tray.settings.tts_speaker, "marius")
                self.assertEqual(preparation.settings, AppSettings())
                self.assertIs(preparation.workflow.stage, PreparationStage.GENERATING)
                self.assertFalse(preparation.voice_cancel_event.is_set())
                self.wait_until(lambda: controller.is_live_running)
        finally:
            preparation.workflow.stage = PreparationStage.IDLE
            tray.pregeneration_dialog = None
            delete_dialog(preparation)
            tray.shutdown()

    def test_capture_controls_remain_available_during_preparation(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(
                return_value=Mock(is_ready=True, is_live_running=False)
            ),
        )
        preparation = Mock()
        preparation.has_pending_work.return_value = True
        tray.pregeneration_dialog = preparation
        tray.set_ready(True)
        tray._preparation_activity_changed()

        for control in (
            tray.calibrate_action,
            tray.settings_action,
            tray.dashboard.settings_button,
        ):
            self.assertTrue(control.isEnabled())
        self.assertFalse(tray.assets_action.isEnabled())
        self.assertFalse(tray.dashboard.voice_libraries_button.isEnabled())
        self.assertFalse(tray.readiness_action.isEnabled())

        tray.voice_editor.attach(Mock(), initial=tray.settings)
        tray.reading_controls.refresh()
        self.assertFalse(tray.calibrate_action.isEnabled())
        self.assertFalse(tray.dashboard.settings_button.isEnabled())
        tray.voice_editor.current = None
        tray.lifecycle.busy = True
        tray.reading_controls.refresh()
        self.assertFalse(tray.settings_action.isEnabled())
        self.assertFalse(tray.dashboard.settings_button.isEnabled())
        tray.lifecycle.busy = False
        tray.pregeneration_dialog = None
        tray.shutdown()

    def test_capture_controls_wait_for_live_stop_without_cancelling_preparation(self):
        for action in ("calibrate", "open_settings"):
            with self.subTest(action=action):
                release = Event()
                controller = Mock(is_ready=True, is_live_running=True)

                def stop_live():
                    controller.is_live_running = False
                    return False

                stop = (
                    controller.stop_live
                    if action == "calibrate"
                    else controller.emergency_stop
                )
                stop.side_effect = stop_live
                controller.wait_for_reading.side_effect = lambda **_kwargs: (
                    release.wait(2)
                )
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                preparation = Mock()
                preparation.has_pending_work.return_value = True
                tray.pregeneration_dialog = preparation
                tray.set_ready(True)
                with (
                    patch.object(tray, "_create_settings_dialog") as settings_dialog,
                    patch.object(tray.reading_calibration, "_open_overlay") as overlay,
                    patch(
                        "vntts.reading.ui.calibration.capture_calibration_preview",
                        return_value=(None, object()),
                    ),
                ):
                    settings_dialog.return_value.exec.return_value = (
                        QDialog.DialogCode.Rejected
                    )
                    if action == "calibrate":
                        tray.reading_calibration.start()
                    else:
                        tray.open_settings()
                    self.assertTrue(tray.live_stop_runner.active)
                    self.assertFalse(tray.calibrate_action.isEnabled())
                    self.assertFalse(tray.dashboard.settings_button.isEnabled())
                    settings_dialog.assert_not_called()
                    overlay.assert_not_called()
                    release.set()
                    if action == "calibrate":
                        self.wait_until(lambda: overlay.called)
                    else:
                        self.wait_until(lambda: settings_dialog.called)
                stop.assert_called_once_with()
                if action == "calibrate":
                    controller.emergency_stop.assert_not_called()
                    controller.wait_for_reading.assert_called_once_with(
                        timeout_seconds=5.0, include_speech=False
                    )
                else:
                    controller.wait_for_reading.assert_called_once_with(
                        timeout_seconds=5.0, include_speech=True
                    )
                preparation._cancel_or_reject.assert_not_called()
                preparation.reject.assert_not_called()
                self.assertIs(tray.pregeneration_dialog, preparation)
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_narrator_completion_returns_only_to_its_original_preparation(self):
        for result in (QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected):
            for origin in (0, 1, 2):
                for same_preparation in (True, False):
                    with self.subTest(
                        result=result, origin=origin, same_preparation=same_preparation
                    ):
                        original = AppSettings()
                        candidate = original.updated(tts_speaker="marius")
                        tray = TrayApplication(
                            self.application,
                            original,
                            controller_factory=Mock(
                                return_value=Mock(is_ready=False, is_live_running=False)
                            ),
                        )
                        preparation = Mock(settings=original)
                        preparation.has_pending_work.return_value = False
                        tray.pregeneration_dialog = preparation
                        narrator = Mock(result_settings=candidate)
                        saved_settings = []
                        with (
                            patch(
                                "vntts.game_narrator_ui.GameNarratorDialog",
                                return_value=narrator,
                            ),
                            patch.object(tray.dashboard, "embed_narrator"),
                            patch.object(tray.dashboard, "remove_narrator"),
                            patch.object(
                                tray,
                                "_save_settings_candidate",
                                side_effect=lambda settings: (
                                    saved_settings.append(settings)
                                    or Path("settings.json")
                                ),
                            ),
                            patch.object(tray, "_reload_game_narrator") as reload,
                        ):
                            tray.dashboard.sections.setCurrentIndex(origin)
                            tray.open_voice_previews()
                            tray.dashboard.show_reading()
                            if not same_preparation:
                                tray.pregeneration_dialog = None
                            # Opening Voices refreshes already-saved settings first.
                            preparation.apply_narrator_settings.reset_mock()
                            self.finish_voice_editor(tray, result)
                        self.assertEqual(
                            tray.dashboard.sections.currentIndex(),
                            0 if origin == 0 and same_preparation else 2,
                        )
                        if result == QDialog.DialogCode.Accepted:
                            self.assertTrue(
                                any(
                                    settings.tts_speaker == "marius"
                                    for settings in saved_settings
                                )
                            )
                            reload.assert_called_once_with(after_apply=None)
                            if same_preparation:
                                preparation.apply_narrator_settings.assert_called_once_with(
                                    candidate,
                                    voice_changed=True,
                                )
                        else:
                            self.assertTrue(
                                all(
                                    settings.tts_speaker is None
                                    for settings in saved_settings
                                )
                            )
                            reload.assert_not_called()
                            preparation.apply_narrator_settings.assert_not_called()
                        self.assertEqual(
                            tray.settings,
                            (
                                candidate
                                if result == QDialog.DialogCode.Accepted
                                else original
                            ),
                        )
                        tray.pregeneration_dialog = None
                        tray.shutdown()

    def test_narrator_completion_loads_only_the_final_visible_voice_landing(self):
        stories, voices, reading = range(3)
        for outcome, return_to_stories, current_section, expected_section in (
            ("saved", True, voices, stories),
            ("cancelled", True, voices, stories),
            ("saved", False, voices, voices),
            ("cancelled", False, reading, reading),
            ("save-error", True, voices, voices),
            ("profile-error", True, reading, voices),
        ):
            with self.subTest(outcome=outcome, current_section=current_section):
                settings = AppSettings()
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=Mock(
                        return_value=Mock(is_ready=False, is_live_running=False)
                    ),
                )
                preparation = Mock(settings=settings)
                preparation.has_pending_work.return_value = False
                tray.pregeneration_dialog = preparation
                dialog = QDialog()
                dialog.result_settings = settings.updated(tts_speaker="marius")
                session = tray.voice_editor.attach(dialog, initial=settings)
                session.return_to_stories = return_to_stories
                tray.dashboard.embed_narrator(dialog)
                tray.dashboard.sections.setCurrentIndex(current_section)
                tray.dashboard.show()

                with (
                    patch.object(
                        tray.dashboard.character_browser.runner, "start"
                    ) as load_characters,
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        side_effect=(
                            OSError("disk full")
                            if outcome in {"save-error", "profile-error"}
                            else None
                        ),
                    ),
                    patch.object(tray, "_reload_game_narrator"),
                    patch.object(
                        tray, "_reload_prepared_pocket_model", return_value=False
                    ),
                ):
                    self.finish_voice_editor(
                        tray,
                        QDialog.DialogCode.Rejected
                        if outcome == "cancelled"
                        else QDialog.DialogCode.Accepted,
                    )
                    self.assertEqual(
                        tray.dashboard.sections.currentIndex(), expected_section
                    )
                    if expected_section == voices:
                        load_characters.assert_called_once()
                    else:
                        load_characters.assert_not_called()
                preparation.set_voice_editor_open.assert_called_once_with(False)
                if outcome == "saved":
                    self.assertLess(
                        preparation.method_calls.index(
                            call.apply_narrator_settings(
                                dialog.result_settings, voice_changed=True
                            )
                        ),
                        preparation.method_calls.index(
                            call.set_voice_editor_open(False)
                        ),
                    )
                else:
                    preparation.apply_narrator_settings.assert_not_called()
                self.assertIsNone(tray.narrator_dialog)
                self.assertIsNot(tray.dashboard.voices_stack.currentWidget(), dialog)
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_narrator_completion_restores_story_selection_controls(self):
        for result in (QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected):
            with self.subTest(result=result):
                settings = AppSettings()
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=Mock(
                        return_value=Mock(is_ready=False, is_live_running=False)
                    ),
                )
                preparation = OfflineAudioPreparationDialog(
                    settings, discovery=lambda: ContentDiscovery(())
                )
                self.addCleanup(delete_dialog, preparation)
                tray.pregeneration_dialog = preparation
                preparation.set_voice_editor_open(True)
                self.assertFalse(
                    preparation.selection_panel.engine_controls.isEnabled()
                )
                self.assertFalse(
                    preparation.selection_panel.game_source_button.isEnabled()
                )
                dialog = QDialog()
                dialog.result_settings = settings.updated(tts_speaker="marius")
                tray.voice_editor.attach(dialog, initial=tray.settings)
                tray.dashboard.embed_narrator(dialog)
                with (
                    patch.object(tray, "_save_settings_candidate"),
                    patch.object(tray, "_reload_game_narrator"),
                ):
                    self.finish_voice_editor(tray, result)
                self.assertTrue(preparation.selection_panel.engine_controls.isEnabled())
                self.assertTrue(
                    preparation.selection_panel.game_source_button.isEnabled()
                )
                self.assertTrue(preparation.selection_panel.refresh_sources.isEnabled())
                self.assertTrue(
                    preparation.selection_panel.import_index_action.isEnabled()
                )
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_profile_save_failure_keeps_voice_and_runtime_unchanged(self):
        root = Path(os.environ["VNTTS_SETTINGS_FILE"]).parent
        store = GameProfileStore(root / "profiles.json")
        profile = store.create("Game", AppSettings())
        original = profile.apply(AppSettings())
        candidate = original.updated(voice_manifest="new-voices.json")
        controller = Mock(is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application,
            original,
            profile_store=store,
            controller_factory=Mock(return_value=controller),
        )
        library = VoiceLibrary(root / "library")
        dialog = Mock(result_settings=candidate, voice_library=library)
        tray.voice_editor.attach(dialog, initial=tray.settings)
        library.select("Selone", route="narrator", rollback=dialog.voice_draft)
        tray.set_status("Existing reading status")
        with (
            patch.object(tray.dashboard, "remove_narrator"),
            patch.object(
                store, "update_from_settings", side_effect=OSError("disk full")
            ),
        ):
            self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
        self.assertEqual(tray.settings, original)
        self.assertIsNone(library.binding("Selone"))
        controller.apply_settings.assert_not_called()
        self.assertIn("disk full", tray.dashboard.voice_save_error.text())
        self.assertEqual(tray.status_action.toolTip(), "Existing reading status")
        self.assertFalse(tray.dashboard.voice_save_error.isHidden())

        tray.voice_editor.attach(Mock(result_settings=candidate), initial=tray.settings)
        with (
            patch.object(tray.dashboard, "remove_narrator"),
            patch.object(tray, "_save_settings_candidate"),
        ):
            self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
            self.wait_until(lambda: not tray.lifecycle.busy)
        self.assertTrue(tray.dashboard.voice_save_error.isHidden())
        self.assertEqual(tray.status_action.toolTip(), "Existing reading status")
        tray.shutdown()

    def test_sequence_resync_action_selects_the_visible_canonical_event(self):
        controller = Mock()
        controller.live_sequence_anchor_options.return_value = (
            ("Chapter 1, sequence 1 - Ada: First [event-1]", "event-1"),
            ("Chapter 1, sequence 2 - Bea: Second [event-2]", "event-2"),
        )
        controller.navigation.cursor.current_event_id = "event-2"
        controller.get_live_sequence_status.return_value = LiveSequenceStatus(
            "audio-manual", "locked", event_id="event-2"
        )
        controller.resync_live_sequence.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(live_sequence_mode="audio-manual"),
            controller_factory=Mock(return_value=controller),
        )

        with patch(
            "vntts.app.QInputDialog.getItem",
            return_value=(
                "Chapter 1, sequence 1 - Ada: First [event-1]",
                True,
            ),
        ) as choose:
            self.assertTrue(tray_application.choose_sequence_position())

        self.assertTrue(tray_application.sequence_resync_action.isVisible())
        self.assertEqual(choose.call_args.args[4], 1)
        controller.resync_live_sequence.assert_called_once_with("event-1")
        tray_application.shutdown()

    def test_single_expected_sequence_action_uses_current_candidate_without_dialog(
        self,
    ):
        controller = Mock()
        controller.live_sequence_expected_options.return_value = (
            ("Sequence 2 - Ada: Repeated [event-2]", "event-2"),
        )
        controller.select_expected_live_sequence_event.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(live_sequence_mode="audio-manual"),
            controller_factory=Mock(return_value=controller),
        )

        with patch("vntts.app.QInputDialog.getItem") as choose:
            self.assertTrue(tray_application.choose_expected_sequence_event())

        choose.assert_not_called()
        controller.select_expected_live_sequence_event.assert_called_once_with(
            "event-2"
        )
        tray_application.shutdown()

    def test_multiple_expected_sequence_candidates_use_bounded_chooser(self):
        controller = Mock()
        options = (
            ("Sequence 2 - Ada: Left [left]", "left"),
            ("Sequence 3 - Bea: Right [right]", "right"),
        )
        controller.live_sequence_expected_options.return_value = options
        controller.select_expected_live_sequence_event.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(live_sequence_mode="audio-manual"),
            controller_factory=Mock(return_value=controller),
        )

        tray_application.compact_controller.show()
        with patch(
            "vntts.app.QInputDialog.getItem",
            return_value=(options[1][0], True),
        ) as choose:
            self.assertTrue(tray_application.choose_expected_sequence_event())

        self.assertIs(choose.call_args.args[0], tray_application.compact_controller)
        self.assertEqual(choose.call_args.args[1], "Which line is on screen?")
        controller.select_expected_live_sequence_event.assert_called_once_with("right")
        tray_application.shutdown()

    def test_compact_expected_sequence_button_uses_fresh_controller_candidate(self):
        controller = Mock()
        controller.live_sequence_expected_options.return_value = (
            ("Sequence 2 - Ada: Repeated [event-2]", "event-2"),
        )
        controller.select_expected_live_sequence_event.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(live_sequence_mode="audio-manual"),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.lifecycle.ready = True
        tray_application.reading_controls.set_sequence_status(
            LiveSequenceStatus(
                "audio-manual",
                "locked",
                expected_candidate_count=1,
            )
        )
        tray_application.compact_controller.set_ready(True)

        tray_application.compact_controller.sequence_expected_button.click()

        controller.live_sequence_expected_options.assert_called_once_with()
        controller.select_expected_live_sequence_event.assert_called_once_with(
            "event-2"
        )
        tray_application.shutdown()

    def test_compact_controls_replace_dashboard_and_persist_preference(self):
        controller = Mock()
        controller.get_capture_geometry.return_value = WindowGeometry(
            100, 200, 1600, 900
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )

        with patch("vntts.app.TrayApplication._save_settings_candidate") as save:
            tray_application.show_compact_controls()
            self.application.processEvents()

        self.assertFalse(tray_application.dashboard.isVisible())
        self.assertTrue(tray_application.compact_controller.isVisible())
        self.assertTrue(tray_application.settings.compact_controls)
        save.assert_called_once_with(tray_application.settings)

        with patch("vntts.app.TrayApplication._save_settings_candidate") as save:
            tray_application.show_dashboard()

        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertFalse(tray_application.compact_controller.isVisible())
        self.assertFalse(tray_application.settings.compact_controls)
        save.assert_called_once_with(tray_application.settings)
        tray_application.shutdown()

    def test_routine_live_status_stays_out_of_compact_window(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_live(True)

        tray_application.set_status(
            "Auto advance paused: source-audio completion is unavailable"
        )

        self.assertEqual(
            tray_application.compact_controller.mode.text(), "Waiting for next line"
        )
        self.assertNotIn(
            "source-audio completion",
            tray_application.compact_controller.action_reason.toPlainText(),
        )
        self.assertIn("source-audio completion", tray_application.status_action.text())
        tray_application.shutdown()

    def test_reading_status_explains_missing_story_permission_and_clears_after_selection(
        self,
    ):
        from vntts.ocr.regions import save_story_region

        tray = TrayApplication(
            self.application,
            AppSettings(
                onboarding_completed=True,
                capture_mode="window",
                game_window_title="Fixture",
            ),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        tray._set_reading_status("Reading is ready.")
        self.assertIn("Reading uses the dialogue box", tray.dashboard.status.text())
        self.assertIn(
            "edit the reading areas in Settings", tray.dashboard.status.text()
        )
        region = DialogRegion(0, 0, 1, 1)
        save_dialog_region(region, Path(os.environ["VNTTS_DIALOG_REGION_FILE"]))
        save_story_region(
            region,
            Path(os.environ["VNTTS_DIALOG_REGION_FILE"]),
            capture_mode="window",
            game_window_title="Fixture",
        )
        tray._set_reading_status("Reading is ready.")
        self.assertEqual(tray.dashboard.status.text(), "Reading is ready.")
        tray.shutdown()

    def test_completed_dialogue_setup_starts_without_optional_story_area(self):
        settings = AppSettings(onboarding_completed=True, live_sequence_mode="off")
        controller = Mock(is_ready=True, is_live_running=False, settings=settings)
        controller.capture.story_region.return_value = None
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        tray.set_ready(True)
        with (
            patch.object(tray, "run_onboarding") as setup,
            patch.object(tray.live_scope, "start", return_value=True) as start,
        ):
            self.assertTrue(tray.toggle_live())
            start.assert_called_once_with()
            setup.assert_not_called()
        tray.shutdown()

    def test_prepare_reading_preserves_explicit_manual_source_through_setup(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        manual = tray.settings.updated(
            live_sequence_mode="audio-manual",
            live_sequence_plan="selected-sequence.json",
            story_index="selected-story.json",
        )
        with patch.object(tray, "run_onboarding") as setup:
            tray.prepare_reading(start_live=True, reading_settings=manual)
        setup.assert_called_once_with(reading_settings=manual, start_live=True)

    def test_uncertain_ocr_keeps_last_dialogue_and_reports_only_status(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        controller = tray.controller
        self.assertFalse(controller.allow_model_downloads)
        uncertain = OCRResult("Untrusted name", "Private OCR fragment", 42.4, "test", 3)
        warning = "OCR uncertain: 42% (requires 60%). Waiting for readable text. Check the reading areas if the text moved."
        for previous in (None, ("Marcus", "Previously recognized dialogue.")):
            with self.subTest(previous=previous):
                if previous is not None:
                    controller.dialog_handler(*previous)
                speaker = tray.dashboard.speaker.text()
                dialogue = tray.dashboard.dialogue.toPlainText()
                compact_speaker = tray.compact_controller.speaker.toPlainText()
                compact_hidden = tray.compact_controller.speaker.isHidden()
                menu_dialogue = tray.dialog_action.text()

                controller.recognition.evidence.uncertain(uncertain, 60)
                self.application.processEvents()

                self.assertEqual(tray.dashboard.speaker.text(), speaker)
                self.assertEqual(tray.dashboard.dialogue.toPlainText(), dialogue)
                self.assertEqual(
                    tray.compact_controller.speaker.toPlainText(), compact_speaker
                )
                self.assertEqual(
                    tray.compact_controller.speaker.isHidden(), compact_hidden
                )
                self.assertEqual(tray.dialog_action.text(), menu_dialogue)
                self.assertEqual(tray.dashboard.status.text(), warning)
                self.assertNotIn(
                    warning, tray.compact_controller.action_reason.toPlainText()
                )
                self.assertEqual(tray.status_action.toolTip(), warning)
                logged = repr(tray.support_log.snapshot())
                self.assertNotIn(uncertain.text, logged)
                self.assertNotIn(uncertain.character, logged)

        controller.status_handler("Reading resumed")
        controller.recognition.evidence.uncertain(
            uncertain, 60, check=Mock(reader=object())
        )
        self.assertEqual(tray.dashboard.status.text(), "Reading resumed")
        controller.dialog_handler("Sonetto", "Next recognized dialogue.")
        self.assertEqual(tray.dashboard.speaker.text(), "Sonetto")
        self.assertEqual(
            tray.dashboard.dialogue.toPlainText(), "Next recognized dialogue."
        )
        self.assertEqual(tray.compact_controller.speaker.toPlainText(), "")
        tray.shutdown()

    def test_uncertain_ocr_preserves_the_last_spoken_line_at_start_and_during_reading(
        self,
    ):
        uncertain = OCRResult("Untrusted name", "Private OCR fragment", 42, "test", 3)
        image = Image.new("RGB", (300, 100))
        speaker, dialogue = "Marcus", "Previously spoken dialogue."
        for starting in (True, False):
            with self.subTest(starting=starting):
                tray = TrayApplication(
                    self.application,
                    AppSettings(capture_mode="window", onboarding_completed=True),
                    controller_factory=lambda settings, **options: AppController(
                        settings, tts_factory=Mock(), **options
                    ),
                )
                controller = tray.controller
                controller.capture_target = Mock(is_focused=Mock(return_value=True))
                controller.voice_router = Mock()
                controller.thread_pool_executor_factory = lambda **_options: Mock()
                with patch.object(controller.ocr, "configure_native"):
                    controller.runtime_lifecycle._construct_live_runtime()
                reader = controller.live_reader
                tray.set_ready(True)
                reader.active_generation = 1
                reader.playback.last_completed = SpeechChunk(1, speaker, dialogue)
                controller.dialog_handler(speaker, dialogue)
                self.assertEqual(
                    tray.compact_controller.dialogue.toPlainText(), dialogue
                )

                if starting:
                    reader.clear_queue()
                    pool = ManualThreadPool()
                    tray.live_scope.runner.thread_pool = pool
                    with (
                        patch.object(
                            controller, "unresolved_live_speakers", return_value=None
                        ),
                        patch(
                            "vntts.dialog_capture.analyze_dialog_snapshot",
                            return_value=(image, None, uncertain),
                        ),
                    ):
                        self.assertFalse(tray.toggle_live(window_checked=True))
                        self.assertEqual(
                            tray.compact_controller.dialogue.toPlainText(), dialogue
                        )
                        pool.run_next()
                        self.wait_until(lambda: not tray.live_scope.runner.active)
                    self.assertFalse(controller.is_live_running)
                    self.assertIn(
                        "not recognized confidently", tray.dashboard.status.text()
                    )
                    self.assertIn(
                        "hard to read",
                        tray.compact_controller.action_reason.toPlainText(),
                    )
                else:
                    reader.workers.capture_future = Future()
                    self.addCleanup(reader.workers.capture_future.cancel)
                    frame = CapturedDialogFrame(image, 0, recognized_result=uncertain)
                    snapshot = FrameSnapshot(
                        frame, fingerprint="pixels", visible=True, version=1
                    )
                    reader.frames.latest = snapshot
                    self.assertIsNone(
                        recognize_current_frame(
                            reader,
                            FrameContext.capture_locked(reader),
                            "legacy",
                        )
                    )
                    self.assertIn("OCR uncertain: 42%", tray.dashboard.status.text())

                self.assertEqual(tray.dashboard.speaker.text(), speaker)
                self.assertEqual(tray.dashboard.dialogue.toPlainText(), dialogue)
                self.assertEqual(tray.compact_controller.speaker.toPlainText(), speaker)
                self.assertEqual(
                    tray.compact_controller.dialogue.toPlainText(), dialogue
                )
                log = repr(tray.support_log.snapshot())
                self.assertIn("OCR uncertain: 42%", log)
                diagnostics = repr(tray.generation_timelines.report())
                for private in (uncertain.character, uncertain.text):
                    self.assertNotIn(private, log)
                    self.assertNotIn(private, diagnostics)

    def test_routine_playback_status_is_summarized_only_for_display(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        message = "Audio source for Cornerstone: Generated audio (line private-id)\nRecorded with: moss-tts; model: private-model; voice ID: private-voice"
        summary = "Cornerstone: Prepared recording"
        tray.set_status(message)
        self.assertEqual(tray.status_action.text(), summary)
        self.assertIn(summary, tray.tray.toolTip())
        self.assertEqual(tray.status_action.toolTip(), message)
        self.assertEqual(tray.dashboard.status.text(), summary)
        self.assertNotIn(summary, tray.compact_controller.action_reason.toPlainText())
        statuses = [
            event for event in tray.support_log.snapshot() if event["level"] == "status"
        ]
        self.assertEqual(statuses[-1]["message"], message)
        tray.shutdown()

    def test_audio_route_trace_goes_to_support_log_without_replacing_status(self):
        controller_factory = Mock(return_value=Mock())
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=controller_factory,
        )
        tray_application.set_status("Live reading active")
        trace_handler = controller_factory.call_args.kwargs["route_trace_handler"]

        trace_handler(
            AudioRouteTrace(
                3,
                "moss-tts:fresh-generation",
                "exact",
                "generated-audio-entry-not-found",
                "voice:rhiannon-v2:reference-1",
                "reverse1999:3",
                "generated-audio-entry-not-found",
            )
        )

        event = tray_application.support_log.snapshot()[-1]
        self.assertEqual(event["level"], "audio-route")
        self.assertEqual(event["generation"], 3)
        self.assertEqual(event["line_id"], "reverse1999:3")
        self.assertNotIn(
            "Live reading active",
            tray_application.compact_controller.action_reason.toPlainText(),
        )
        tray_application.shutdown()

    def test_paused_voice_editor_recovery_suppresses_duplicate_notification(self):
        controller = Mock(is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )

        with (
            patch.object(tray_application.tray, "showMessage") as notification,
            patch(
                "vntts.speaker_mapping_ui.configure_floating_window"
            ) as configure_window,
            patch("vntts.app.sys.platform", "darwin"),
        ):
            tray_application.speaker_mapping.offer("Selone")
            tray_application.speaker_mapping.finish(
                "Selone", resolved=False, resume_live=True
            )
            self.application.processEvents()
            self.application.processEvents()

        self.assertTrue(tray_application.speaker_mapping.action.isVisible())
        self.assertEqual(
            tray_application.speaker_mapping.action.text(), "Manage voice for Selone..."
        )
        notification.assert_not_called()
        self.assertIsInstance(
            tray_application.speaker_mapping.prompt,
            QMessageBox,
        )
        self.assertIsNone(tray_application.speaker_mapping.prompt.parent())
        self.assertIn(
            "Selone",
            tray_application.speaker_mapping.prompt.text(),
        )
        self.assertIn(
            "Live reading is paused for voice editing",
            tray_application.speaker_mapping.prompt.informativeText(),
        )
        self.assertTrue(
            tray_application.speaker_mapping.prompt.testAttribute(
                Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow
            )
        )
        configure_window.assert_called_once_with(
            tray_application.speaker_mapping.prompt
        )
        self.assertEqual(
            tray_application.speaker_mapping.prompt.continue_button.text(),
            "Resume with narrator",
        )
        self.assertEqual(
            tray_application.speaker_mapping.prompt.choose_button.text(),
            "Choose and save voice...",
        )
        self.assertEqual(
            tray_application.speaker_mapping.prompt.cancel_button.text(),
            "Keep reading paused",
        )
        self.assertEqual(
            tray_application.speaker_mapping.prompt.buttonRole(
                tray_application.speaker_mapping.prompt.choose_button
            ),
            QMessageBox.ButtonRole.AcceptRole,
        )
        self.assertIs(
            tray_application.speaker_mapping.prompt.defaultButton(),
            tray_application.speaker_mapping.prompt.choose_button,
        )
        self.assertIs(
            tray_application.speaker_mapping.prompt.escapeButton(),
            tray_application.speaker_mapping.prompt.cancel_button,
        )
        tray_application.speaker_mapping.prompt.continue_button.click()
        self.application.processEvents()
        controller.allow_narrator_fallback.assert_called_once_with("Selone")
        tray_application.shutdown()

    def test_paused_voice_recovery_escape_keeps_live_stopped(self):
        controller = Mock(is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.speaker_mapping.offer("Selone")
        tray.speaker_mapping.finish("Selone", resolved=False, resume_live=True)
        self.application.processEvents()
        tray.speaker_mapping.prompt.reject()
        self.application.processEvents()
        controller.toggle_live.assert_not_called()
        self.assertEqual(tray.speaker_mapping.queue.current, "Selone")
        self.assertIsNone(tray.speaker_mapping.prompt)
        self.assertIn("remains paused after voice editing", tray.status_action.text())
        tray.shutdown()

    def test_speaker_choice_is_revoked_before_its_queued_callback(self):
        for button in ("choose_button", "continue_button"):
            for interrupt in (
                "emergency_stop",
                "_request_stop_reading",
                "_begin_controller_lifecycle",
                "shutdown",
            ):
                with self.subTest(button=button, interrupt=interrupt):
                    tray, controller, _pool = self._cold_reading_tray()
                    self.addCleanup(tray.shutdown)
                    tray.live_stop_runner.thread_pool = ImmediateTaskPool()
                    mapping = tray.speaker_mapping
                    mapping.offer("Selone")
                    mapping.offer("Hotelier")
                    mapping.finish("Selone", resolved=False, resume_live=True)
                    self.application.processEvents()
                    with patch.object(tray, "open_voice_previews") as voices:
                        getattr(mapping.prompt, button).click()
                        getattr(tray, interrupt)()
                        self.application.processEvents()
                        voices.assert_not_called()
                    controller.allow_narrator_fallback.assert_not_called()
                    controller.toggle_live.assert_not_called()
                    self.assertIsNone(mapping.prompt)
                    self.assertEqual(
                        mapping.queue.pending,
                        () if interrupt == "shutdown" else ("Selone", "Hotelier"),
                    )

    def test_stop_during_speaker_menu_update_revokes_the_next_action(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                tray, controller, _pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                mapping = tray.speaker_mapping
                mapping.offer("Selone")
                if queued:
                    mapping.offer("Hotelier")
                mapping.finish("Selone", resolved=False, resume_live=True)
                self.application.processEvents()

                def stop():
                    mapping.action.changed.disconnect(stop)
                    tray.emergency_stop()

                mapping.action.changed.connect(stop)
                with patch.object(tray, "toggle_live") as resume:
                    mapping.prompt.continue_button.click()
                    self.application.processEvents()
                    self.application.processEvents()
                    resume.assert_not_called()
                controller.emergency_stop.assert_called_once_with()
                controller.allow_narrator_fallback.assert_called_once_with("Selone")
                self.assertIsNone(mapping.prompt)
                self.assertEqual(mapping.queue.pending, ("Hotelier",) if queued else ())

    def test_new_prompt_for_same_speaker_does_not_inherit_the_previous_choice(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        mapping = tray.speaker_mapping
        mapping.offer("Selone")
        mapping.finish("Selone", resolved=False, resume_live=True)
        self.application.processEvents()
        first = mapping.prompt
        first.continue_button.click()
        tray.emergency_stop()
        mapping.finish("Selone", resolved=False, resume_live=True)
        self.application.processEvents()
        controller.allow_narrator_fallback.assert_not_called()
        self.assertIsNot(mapping.prompt, first)
        with patch.object(tray, "open_voice_previews") as voices:
            mapping.prompt.choose_button.click()
            voices.assert_not_called()
            self.application.processEvents()
            voices.assert_called_once_with(
                character="Selone", resume_live=True, recovery=True
            )

    def test_speaker_menu_takes_over_queued_or_visible_prompt(self):
        for visible in (False, True):
            with self.subTest(visible=visible):
                tray, controller, _pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                mapping = tray.speaker_mapping
                mapping.offer("Selone")
                mapping.offer("Hotelier")
                mapping.finish("Selone", resolved=False, resume_live=True)
                if visible:
                    self.application.processEvents()
                    self.assertIsNotNone(mapping.prompt)
                with patch.object(tray, "open_voice_previews") as voices:
                    mapping.action.trigger()
                    self.application.processEvents()
                    voices.assert_called_once_with(
                        character="Selone", resume_live=True, recovery=True
                    )
                self.assertIsNone(mapping.prompt)
                self.assertEqual(mapping.queue.pending, ("Selone", "Hotelier"))
                controller.allow_narrator_fallback.assert_not_called()
                controller.toggle_live.assert_not_called()

    def test_unknown_speaker_notice_is_nonmodal_for_live_and_read_once(self):
        for running in (False, True):
            with self.subTest(running=running):
                controller = Mock(is_live_running=running)
                tray_application = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )

                tray_application.signals.unknown_speaker.emit("Selone")
                self.application.processEvents()
                tray_application.signals.unknown_speaker.emit("Hotelier")
                self.application.processEvents()

                self.assertIsNone(tray_application.speaker_mapping.prompt)
                self.assertEqual(
                    tray_application.speaker_mapping.queue.current, "Selone"
                )
                self.assertEqual(
                    tray_application.speaker_mapping.queue.pending,
                    ("Selone", "Hotelier"),
                )
                self.assertIn(
                    "Using the narrator for Hotelier",
                    tray_application.status_action.text(),
                )
                self.assertIn("after Selone", tray_application.status_action.text())
                with patch.object(tray_application, "set_status") as publish:
                    tray_application.signals.unknown_speaker.emit("Hotelier")
                    self.application.processEvents()
                    publish.assert_not_called()
                self.assertNotIn(
                    "narrator for Hotelier",
                    tray_application.compact_controller.action_reason.toPlainText(),
                )
                controller.toggle_live.assert_not_called()
                tray_application.shutdown()

    def test_speaker_mapping_rechecks_reading_when_its_timer_fires(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        controller.is_live_running = True
        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray.speaker_mapping.offer("Selone")
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        with patch.object(tray, "open_voice_previews") as voices:
            tray.speaker_mapping.open()
            pool.run_next()
            self.assertFalse(controller.is_live_running)
            controller.toggle_live()
            self.application.processEvents()
            voices.assert_not_called()
            pool.run_next()
            self.application.processEvents()
            self.assertFalse(controller.is_live_running)
            voices.assert_called_once_with(
                character="Selone", resume_live=True, recovery=True
            )

    def test_pending_speaker_mapping_opens_canonical_editor_on_character(self):
        controller = Mock(is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.speaker_mapping.offer("Selone")
        dialog = Mock()

        with (
            patch(
                "vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog
            ) as factory,
            patch.object(tray_application.dashboard, "embed_narrator"),
        ):
            tray_application.speaker_mapping.open()

        factory.assert_called_once_with(
            tray_application.settings,
            tray_application.dashboard,
            preview_service=ANY,
            use_offline_engine=False,
            model_setup=tray_application.model_setup,
            defer_voice_context=True,
        )
        dialog.set_voice_context.assert_called_once_with(character="Selone")
        dialog.set_recovery_context.assert_called_once_with("Selone", resume_live=False)
        self.assertEqual(tray_application.speaker_mapping.queue.current, "Selone")
        self.assertEqual(tray_application.voice_editor.current.speaker, "Selone")
        tray_application.voice_editor.current = None
        tray_application.shutdown()

    def test_live_start_does_not_block_on_unassigned_named_speakers(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = ("Selone", "Hotelier")
        controller.toggle_live.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)

        self.assertTrue(tray_application.toggle_live())

        controller.approve_live_narrator_fallbacks.assert_not_called()
        controller.unresolved_live_speakers.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        tray_application.shutdown()

    def test_live_preflight_identifies_current_scope_silently_then_starts(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.side_effect = [None, ()]
        controller.prepare_live_scope.return_value = Mock()
        controller.toggle_live.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        runner = Mock(active=False)
        tray_application.live_scope.runner = runner

        self.assertFalse(tray_application.toggle_live())

        runner.start.assert_called_once_with(
            controller.prepare_live_scope, cancellation=ANY
        )
        controller.toggle_live.assert_not_called()

        tray_application.live_scope.finished(Mock(accept=Mock(return_value=True)), None)

        controller.toggle_live.assert_called_once_with()
        controller.read_once.assert_not_called()
        tray_application.shutdown()

    def test_explicit_start_handoff_requires_opt_in_and_hotkey_ignores_it(self):
        for checked, explicit in ((False, True), (True, True), (True, False)):
            with self.subTest(checked=checked, explicit=explicit):
                settings = AppSettings(
                    onboarding_completed=True,
                    capture_mode="window",
                    game_window_title="Game",
                )
                target = WindowCaptureTarget("Game", Mock())
                controller = Mock(
                    is_live_running=False, settings=settings, capture_target=target
                )
                controller.unresolved_live_speakers.return_value = ()
                controller.toggle_live.return_value = True
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=Mock(return_value=controller),
                )
                self.addCleanup(tray.shutdown)
                tray.set_ready(True)
                tray.dashboard.focus_game_on_start.setChecked(checked)
                with (
                    patch("vntts.app.sys.platform", "darwin"),
                    patch.object(
                        target, "reveal_for_reading", return_value=True
                    ) as reveal,
                ):
                    if explicit:
                        tray.reading_controls.toggle_presented()
                    else:
                        tray.toggle_live()
                    self.wait_until(lambda: not tray.focus_handoff_runner.active)
                if checked and explicit:
                    reveal.assert_called_once_with(cancel=ANY)
                else:
                    reveal.assert_not_called()
                controller.toggle_live.assert_called_once_with()

    def test_show_game_runs_in_background_and_stop_cancels_the_pending_switch(self):
        settings = AppSettings(
            onboarding_completed=True, capture_mode="window", game_window_title="Game"
        )
        target = WindowCaptureTarget("Game", Mock())
        controller = Mock(
            is_live_running=True,
            game_focused=False,
            settings=settings,
            capture_target=target,
        )
        controller.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        self.addCleanup(tray.shutdown)
        tray.set_ready(True)
        started, release, finished = Event(), Event(), Event()
        observed = []
        main_thread = get_ident()

        def reveal(*, cancel):
            started.set()
            release.wait(2)
            observed.append((get_ident() != main_thread, cancel()))
            finished.set()
            return False

        with (
            patch("vntts.app.sys.platform", "darwin"),
            patch.object(target, "reveal_for_reading", side_effect=reveal),
            patch.object(tray.live_stop_runner, "start"),
        ):
            tray.dashboard.focus_game_on_start.setVisible(True)
            tray._refresh_speech_runtime()
            button = tray.dashboard.show_game_button
            self.assertFalse(button.isHidden())
            try:
                button.click()
                self.assertTrue(started.wait(1))
                self.assertFalse(button.isEnabled())
                tray.reading_controls.toggle_presented()
            finally:
                release.set()
            self.assertTrue(finished.wait(1))
        self.assertEqual(observed, [(True, True)])
        self.assertFalse(tray.focus_handoff_runner.active)
        controller.toggle_live.assert_not_called()

    def test_explicit_start_handoff_failure_keeps_normal_focus_wait(self):
        settings = AppSettings(
            onboarding_completed=True, capture_mode="window", game_window_title="Game"
        )
        target = WindowCaptureTarget("Game", Mock())
        controller = Mock(
            is_live_running=False, settings=settings, capture_target=target
        )
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = "focus-wait"
        controller.capture.is_game_focused.return_value = False
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        self.addCleanup(tray.shutdown)
        tray.set_ready(True)
        tray.live_scope.runner = Mock(active=False)
        tray.dashboard.focus_game_on_start.setChecked(True)
        with (
            patch("vntts.app.sys.platform", "darwin"),
            patch.object(
                target, "reveal_for_reading", side_effect=OSError("unavailable")
            ) as reveal,
        ):
            tray.reading_controls.toggle_presented()
            tray.live_scope.finished(None, None)
            tray.live_scope.retry_when_focused()
            self.wait_until(lambda: not tray.focus_handoff_runner.active)
        reveal.assert_called_once_with(cancel=ANY)
        self.assertTrue(tray.live_scope.waiting_for_focus)
        controller.toggle_live.assert_not_called()

    def test_cold_explicit_start_hands_off_before_loading_and_never_again(self):
        with TemporaryDirectory() as directory:
            tray, _controller, _preparation, _wav = self._prepared_pack_reading_tray(
                Path(directory), loaded=False
            )
            self.addCleanup(tray.shutdown)
            calls = []
            with (
                patch.object(
                    tray,
                    "_reveal_reading_window",
                    side_effect=lambda _settings: calls.append("focus"),
                ) as reveal,
                patch.object(
                    tray.reading_startup.runner,
                    "start",
                    side_effect=lambda *_args, **_kwargs: calls.append("load"),
                ),
                patch.object(tray, "schedule_hotkeys"),
                patch.object(tray, "toggle_live") as start,
            ):
                tray.prepare_reading(start_live=True, reveal_game=True)
                self.assertEqual(calls, ["focus", "load"])
                tray.reading_startup.finished(True, None)
            reveal.assert_called_once()
            start.assert_called_once_with(window_checked=True)
            tray.pregeneration_dialog = None

    def test_reading_handoff_skips_other_platforms_and_screen_capture(self):
        controller = Mock(is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        target = WindowCaptureTarget("Game", Mock())
        controller.capture_target = target
        with patch.object(target, "reveal_for_reading") as reveal:
            for platform, mode in (("linux", "window"), ("darwin", "screen")):
                with patch("vntts.app.sys.platform", platform):
                    tray._reveal_reading_window(
                        AppSettings(capture_mode=mode, game_window_title="Game")
                    )
        reveal.assert_not_called()

    def test_dashboard_start_waits_for_game_then_retries_without_a_second_start(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.side_effect = [None, ()]
        controller.live_scope_identification_failure = "focus-wait"
        controller.capture.is_game_focused.return_value = False
        controller.toggle_live.return_value = True
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        self.addCleanup(tray.shutdown)
        runner = Mock(active=False)
        tray.live_scope.runner = runner
        tray.show_dashboard()
        self.assertFalse(tray.toggle_live())
        cancellation = tray.live_scope.request.cancellation
        tray.live_scope.finished(None, None)
        with patch.object(tray.live_scope, "_offer_recovery") as recovery:
            self.assertIn("switch to the game", tray.dashboard.status.text())
            self.assertEqual(tray.live_action.text(), "Cancel start")
            tray.live_scope.retry_when_focused()
            self.assertEqual(runner.start.call_count, 1)
            recovery.assert_not_called()
        controller.capture.is_game_focused.return_value = True
        tray.live_scope.retry_when_focused()
        self.assertEqual(runner.start.call_count, 2)
        runner.start.assert_called_with(
            controller.prepare_live_scope, cancellation=cancellation
        )
        controller.live_scope_identification_failure = None
        tray.live_scope.finished(Mock(accept=Mock(return_value=True)), None)
        controller.toggle_live.assert_called_once_with()
        self.assertFalse(tray.live_scope.waiting_for_focus)

    def test_stop_while_waiting_for_focus_cancels_request_and_timer(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = "focus-wait"
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        self.addCleanup(tray.shutdown)
        runner = Mock(active=False)
        tray.live_scope.runner = runner
        tray.toggle_live()
        cancellation = tray.live_scope.request.cancellation
        tray.live_scope.finished(None, None)
        tray.emergency_stop()
        self.assertTrue(cancellation.is_set())
        self.assertFalse(tray.live_scope.waiting_for_focus)
        tray.live_scope.retry_when_focused()
        self.assertEqual(runner.start.call_count, 1)
        controller.toggle_live.assert_not_called()

    def test_focus_lost_before_start_defers_success_and_recaptures(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = None
        controller.capture.is_game_focused.return_value = False
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        self.addCleanup(tray.shutdown)
        tray.live_scope.runner = Mock(active=False)
        tray.toggle_live()

        def lost_focus():
            controller.live_scope_identification_failure = "focus-lost"
            return False

        match = Mock()
        match.accept.side_effect = lost_focus
        tray.live_scope.finished(match, None)
        match.accept.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        self.assertTrue(tray.live_scope.waiting_for_focus)
        controller.capture.is_game_focused.return_value = True
        tray.live_scope.retry_when_focused()
        self.assertEqual(tray.live_scope.runner.start.call_count, 2)

    def test_late_scope_success_cannot_restart_after_stop_or_target_turnover(self):
        for changed in ("observation_serial", "capture_target", "settings", "window"):
            with self.subTest(changed=changed):
                controller = Mock(is_live_running=False)
                controller.unresolved_live_speakers.return_value = None
                controller.live_scope_identification_failure = None
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                self.addCleanup(tray.shutdown)
                tray.live_scope.runner = Mock(active=False)
                tray.toggle_live()
                if changed == "window":
                    controller.capture_target.last_window = object()
                else:
                    setattr(controller, changed, object())
                tray.live_scope.finished(Mock(accept=Mock(return_value=True)), None)
                controller.toggle_live.assert_not_called()
                self.assertFalse(tray.live_scope.waiting_for_focus)
                self.assertIsNone(tray.live_scope.request)

    def test_focus_wait_rejects_controller_stop_or_target_change(self):
        for changed in ("observation_serial", "capture_target", "settings"):
            with self.subTest(changed=changed):
                controller = Mock(is_live_running=False)
                controller.unresolved_live_speakers.return_value = None
                controller.live_scope_identification_failure = "focus-wait"
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                self.addCleanup(tray.shutdown)
                tray.live_scope.runner = Mock(active=False)
                tray.toggle_live()
                cancellation = tray.live_scope.request.cancellation
                tray.live_scope.finished(None, None)
                setattr(controller, changed, object())
                tray.live_scope.retry_when_focused()
                self.assertTrue(cancellation.is_set())
                self.assertFalse(tray.live_scope.waiting_for_focus)
                self.assertEqual(tray.live_scope.runner.start.call_count, 1)
                controller.toggle_live.assert_not_called()

    def test_live_scope_identification_failure_does_not_start(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.live_scope.finished(None, None)

        controller.toggle_live.assert_not_called()
        self.assertIn("complete dialog line", tray_application.dashboard.status.text())
        tray_application.shutdown()

    def test_live_scope_failure_explains_story_match_instead_of_missing_text(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = "story-line-no-match"
        controller.live_scope_identification_match_result = "expected-no-match"
        controller.live_scope_identification_diagnostics = {
            "match_result": "expected-no-match",
            "eligible_line_count": 42,
            "best_candidate_edit_distance": 3,
        }
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.dashboard.show_reading()
        tray_application.live_scope.finished(None, None)
        tray_application.live_scope.prompt.stories_button.click()
        self.application.processEvents()

        self.assertIn("Stories is open", tray_application.dashboard.status.text())
        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertEqual(tray_application.dashboard.sections.currentIndex(), 0)
        self.assertNotIn("not visible", tray_application.dashboard.status.text())
        self.assertIn(
            "expected-no-match",
            "\n".join(
                entry["message"] for entry in tray_application.support_log.snapshot()
            ),
        )
        event = next(
            entry
            for entry in reversed(tray_application.support_log.snapshot())
            if entry["level"] == "live-scope"
        )
        self.assertEqual(event["eligible_line_count"], 42)
        self.assertEqual(event["best_candidate_edit_distance"], 3)
        tray_application.shutdown()

    def test_live_scope_failure_can_continue_from_ocr_without_changing_pack(self):
        controller = Mock(is_live_running=False)
        controller.start_live_from_ocr.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(
                story_index="story.jsonl",
                generated_audio_manifest="generated.json",
            ),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.compact_controller.set_warning("Previous start failed")
        prompt = self._unmatched_story(tray_application)
        prompt.continue_button.click()
        controller.start_live_from_ocr.assert_not_called()
        self.application.processEvents()

        controller.start_live_from_ocr.assert_called_once_with()
        self.assertNotIn(
            "Previous start failed",
            tray_application.compact_controller.action_reason.toPlainText(),
        )
        self.assertEqual(tray_application.dashboard.sections.currentIndex(), 2)
        self.assertEqual(tray_application.settings.story_index, "story.jsonl")
        self.assertEqual(
            tray_application.settings.generated_audio_manifest,
            "generated.json",
        )
        self.assertIn(
            "Prepared recordings remain available",
            tray_application.dashboard.status.text(),
        )
        tray_application.shutdown()

    def _unmatched_story(self, tray):
        controller = tray.controller
        controller.live_scope_identification_failure = "story-line-no-match"
        controller.live_scope_identification_match_result = None
        controller.prepare_live_scope.return_value = None
        pool = ManualThreadPool()
        tray.live_scope.runner.thread_pool = pool
        tray.live_scope.identify()
        pool.run_next()
        self.application.processEvents()
        prompt = tray.live_scope.prompt
        self.assertIsNotNone(prompt)
        self.assertTrue(prompt.isVisible())
        return prompt

    def test_story_match_recovery_names_each_outcome_and_escape(self):
        prompt = StoryMatchPrompt(
            "The visible dialogue does not match the prepared story at this point."
        )
        self.addCleanup(prompt.deleteLater)
        self.assertIn("does not match", prompt.text())
        self.assertIn("Prepared recordings remain available", prompt.informativeText())
        self.assertEqual(prompt.continue_button.text(), "Start live reading")
        self.assertEqual(prompt.stories_button.text(), "Open Stories...")
        self.assertEqual(prompt.cancel_button.text(), "Stay stopped")
        self.assertIs(prompt.defaultButton(), prompt.continue_button)
        self.assertIs(prompt.escapeButton(), prompt.cancel_button)

    def test_sequence_recovery_offers_matching_retry_without_promising_ocr(self):
        prompt = StoryMatchPrompt(
            "The visible dialogue does not match the prepared story.",
            can_read_visible_dialogue=False,
        )
        self.addCleanup(prompt.deleteLater)
        self.assertEqual(prompt.continue_button.text(), "Try matching again")
        self.assertIn("needs a matching story line", prompt.informativeText())
        self.assertNotIn("start reading the dialogue", prompt.informativeText())
        self.assertIs(prompt.defaultButton(), prompt.continue_button)
        self.assertIs(prompt.escapeButton(), prompt.cancel_button)
        self.assertEqual(prompt.stories_button.text(), "Open Stories...")

    def test_sequence_recovery_retries_identification_instead_of_ocr_start(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        controller.can_start_live_from_ocr.return_value = False
        prompt = self._unmatched_story(tray)
        first = tray.live_scope.request
        prompt.continue_button.click()
        self.application.processEvents()
        controller.start_live_from_ocr.assert_not_called()
        self.assertTrue(first.cancellation.is_set())
        self.assertTrue(tray.live_scope.runner.active)
        self.assertIn("Identifying", tray.dashboard.status.text())
        self.assertEqual(
            tray.live_scope.request.generation, tray.session_owner.generation
        )
        self.assertIsNot(tray.live_scope.request, first)

    def test_story_recovery_ignores_a_choice_after_lifecycle_change_or_stop(self):
        for interrupt in ("_begin_controller_lifecycle", "emergency_stop", "shutdown"):
            with self.subTest(interrupt=interrupt):
                tray, controller, _pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                prompt = self._unmatched_story(tray)
                prompt.continue_button.click()
                getattr(tray, interrupt)()
                self.application.processEvents()
                controller.start_live_from_ocr.assert_not_called()
                self.assertIsNone(tray.live_scope.prompt)
                self.assertFalse(tray.live_scope.pending)

    def test_story_recovery_closes_on_emergency_stop_while_prompt_is_open(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        prompt = self._unmatched_story(tray)
        self.assertIs(self.application.activeModalWidget(), prompt)
        tray.emergency_stop()
        self.application.processEvents()
        controller.start_live_from_ocr.assert_not_called()
        self.assertIsNone(self.application.activeModalWidget())

    def test_story_match_recovery_can_leave_reading_stopped(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        self._unmatched_story(tray).cancel_button.click()
        self.application.processEvents()
        controller.start_live_from_ocr.assert_not_called()
        self.assertIn("remains stopped", tray.dashboard.status.text())
        self.assertFalse(tray.live_scope.pending)

    def test_stale_story_mismatch_cannot_offer_or_start_ocr_for_another_source(self):
        for stage in ("matching", "choosing"):
            for changed in ("settings", "capture_target", "observation_serial"):
                with self.subTest(stage=stage, changed=changed):
                    tray, controller, _pool = self._cold_reading_tray()
                    self.addCleanup(tray.shutdown)
                    if stage == "matching":
                        tray.live_scope.runner.thread_pool = ManualThreadPool()
                        tray.live_scope.identify()
                        controller.live_scope_identification_failure = (
                            "story-line-no-match"
                        )
                    else:
                        self._unmatched_story(tray).continue_button.click()
                    setattr(controller, changed, object())
                    if stage == "matching":
                        tray.live_scope.finished(None, None)
                    self.application.processEvents()
                    self.assertIsNone(tray.live_scope.prompt)
                    self.assertFalse(tray.live_scope.pending)
                    controller.start_live_from_ocr.assert_not_called()

    def test_old_scope_error_does_not_cancel_a_reentrant_restart(self):
        for stage in ("focus", "accept"):
            with self.subTest(stage=stage):
                tray, controller, _pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                controller.settings = controller.settings.updated(capture_mode="window")
                scope = tray.live_scope
                scope.runner.thread_pool = ManualThreadPool()
                scope.identify()
                first = scope.request

                def replace():
                    scope.cancel()
                    scope.identify()
                    raise OSError("old window")

                with patch.object(tray, "show_error") as errors:
                    if stage == "focus":
                        controller.capture.is_game_focused.side_effect = replace
                        scope.retry_when_focused()
                    else:
                        match = Mock()
                        match.accept.side_effect = replace
                        scope.finished(match, None)
                    errors.assert_not_called()
                self.assertTrue(first.cancellation.is_set())
                self.assertIsNot(scope.request, first)
                self.assertTrue(scope.runner.active)
                self.assertFalse(scope.request.cancellation.is_set())

    def test_live_scope_failure_explains_empty_capture(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = "no-dialog-text"
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.live_scope.finished(None, None)

        self.assertIn("no dialog text", tray_application.dashboard.status.text())
        tray_application.shutdown()

    def test_live_scope_failure_explains_uncertain_ocr_without_starting(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        controller.live_scope_identification_failure = "ocr-uncertain"
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.live_scope.finished(None, None)

        message = tray_application.dashboard.status.text()
        self.assertIn("not recognized confidently", message)
        self.assertIn("check the reading areas", message)
        self.assertNotIn("cancelled", message)
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_live_scope_identification_starts_with_unresolved_speakers(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.side_effect = [None, ("Hotelier",)]
        controller.toggle_live.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.live_scope.finished(Mock(accept=Mock(return_value=True)), None)

        controller.toggle_live.assert_called_once_with()
        tray_application.shutdown()

    def test_second_reading_toggle_cancels_scope_identification(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        runner = Mock(active=False)
        tray_application.live_scope.runner = runner

        self.assertFalse(tray_application.toggle_live())
        self.assertEqual(tray_application.live_action.text(), "Cancel start")
        self.assertFalse(tray_application.toggle_live())

        runner.start.assert_called_once_with(
            controller.prepare_live_scope, cancellation=ANY
        )
        runner.cancel.assert_called_once_with()
        self.wait_until(lambda: controller.emergency_stop.called)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_stale_live_scope_identification_cannot_start_live_mode(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.live_scope.runner = Mock(active=False)

        self.assertFalse(tray_application.toggle_live())
        tray_application.session_owner.begin()
        tray_application.live_scope.finished(Mock(accept=Mock(return_value=True)), None)

        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_emergency_stop_cancels_pending_live_scope_identification(self):
        controller = Mock(is_live_running=False)
        controller.unresolved_live_speakers.return_value = None
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        runner = Mock(active=False)
        tray_application.live_scope.runner = runner

        self.assertFalse(tray_application.toggle_live())
        tray_application.emergency_stop()
        tray_application.live_scope.finished(Mock(accept=Mock(return_value=True)), None)

        runner.cancel.assert_called_once_with()
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_reading_start_cancels_active_and_queued_background_auditions(self):
        for start in ("read_once", "toggle_live", "identify_scope"):
            for active in (False, True):
                with (
                    self.subTest(start=start, active=active),
                    TemporaryDirectory() as directory,
                ):
                    self._assert_background_audition_cancelled(
                        start, active, Path(directory)
                    )

    def _background_audition_blocker(self, owner, service, active):
        entered, release = Event(), Event()
        cancellation = []

        def generate(*_args, cancel_event, **_kwargs):
            cancellation.append(cancel_event)
            entered.set()
            if not release.wait(5) or not cancel_event.is_set():
                raise AssertionError("Reading did not cancel the preview")
            raise VoiceAuditionCancelled("Reading has priority")

        def block_queue():
            entered.set()
            if not release.wait(5):
                raise AssertionError("Preview queue was not released")

        service.generate.side_effect = generate
        if not active:
            owner._pool.submit(block_queue)
        return entered, release, cancellation

    def _assert_background_audition_cancelled(self, start, active, root):
        controller = Mock(
            is_ready=True,
            is_live_running=False,
            is_one_shot_read_running=False,
        )
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.unresolved_live_speakers.return_value = (
            None if start == "identify_scope" else ()
        )
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.lifecycle.ready = True
        tray.live_scope.runner = Mock(active=False)
        owner = tray.voice_auditions
        service = Mock(root=root / "previews")
        service.authorization_stamp.return_value = ()
        service.lookup.return_value = None
        owner.service = service
        session = owner.session()
        plan, group, _manifest = ambiguous_fixture(root)
        source = group.candidates[0].source_id
        entered, release, cancellation = self._background_audition_blocker(
            owner, service, active
        )
        try:
            session.prefetch(plan, ((group, source, None),), automatic=True)
            self.assertTrue(entered.wait(5))
            self.assertEqual(
                session.preparation_state(plan, group, source),
                "preparing" if active else "queued",
            )

            def start_reading():
                self.assertFalse(session.preparing)
                if active:
                    self.assertTrue(cancellation[0].is_set())
                else:
                    self.assertEqual(owner._pending, [])
                return True

            controller.read_once.side_effect = start_reading
            controller.toggle_live.side_effect = start_reading
            tray.live_scope.runner.start.side_effect = lambda _identify, **_kwargs: (
                start_reading()
            )
            if start == "read_once":
                tray.read_once()
                controller.read_once.assert_called_once_with()
            else:
                tray.toggle_live()
                if start == "identify_scope":
                    tray.live_scope.runner.start.assert_called_once_with(
                        controller.prepare_live_scope, cancellation=ANY
                    )
                else:
                    controller.toggle_live.assert_called_once_with()
            self.assertTrue(owner._suspended)
        finally:
            owner.suspend()
            release.set()
            owner._pool.submit(lambda: None).result(timeout=5)
        if not active:
            service.generate.assert_not_called()
        tray.shutdown()

    def test_background_auditions_wait_for_all_reading_states(self):
        controller = Mock(
            is_ready=True, is_live_running=False, is_one_shot_read_running=False
        )
        controller.live_reader.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.live_stop_runner = Mock(active=False)
        for state in (
            "idle",
            "live",
            "one-shot",
            "starting",
            "stopping",
            "speaking",
            "queued",
            "paused",
            "busy",
            "shutting-down",
        ):
            with self.subTest(state=state):
                controller.is_live_running = state == "live"
                controller.is_one_shot_read_running = state == "one-shot"
                controller.live_reader.runtime_control_snapshot.return_value = {
                    flag: state == flag for flag in ("speaking", "queued", "paused")
                }
                if state == "starting":
                    tray.live_scope.runner.thread_pool = ManualThreadPool()
                    tray.live_scope.identify()
                else:
                    tray.live_scope.cancel()
                tray.live_stop_runner.active = state == "stopping"
                tray.lifecycle.busy = state == "busy"
                tray.lifecycle.shutting_down = state == "shutting-down"
                self.assertEqual(
                    tray._voice_audition_background_available(), state == "idle"
                )
        tray.lifecycle.shutting_down = False
        tray.lifecycle.busy = False
        tray.shutdown()

    def test_blocked_reading_does_not_suspend_background_auditions(self):
        controller = Mock(
            is_ready=True, is_live_running=False, is_one_shot_read_running=False
        )
        controller.live_reader.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.lifecycle.ready = True
        for blocked in ("busy", "modal", "narrator", "shutting-down"):
            with (
                self.subTest(blocked=blocked),
                patch.object(tray.voice_auditions, "suspend") as suspend,
                patch(
                    "vntts.app.QApplication.activeModalWidget",
                    return_value=object() if blocked == "modal" else None,
                ),
            ):
                tray.lifecycle.busy = blocked == "busy"
                tray.lifecycle.shutting_down = blocked == "shutting-down"
                if blocked == "narrator":
                    tray.voice_editor.attach(Mock(), initial=tray.settings)
                else:
                    tray.voice_editor.current = None
                tray.read_once()
                self.assertFalse(tray.toggle_live())
                suspend.assert_not_called()
        tray.lifecycle.shutting_down = False
        tray.voice_editor.current = None
        controller.read_once.assert_not_called()
        controller.toggle_live.assert_not_called()
        tray.pregeneration_dialog = Mock()
        tray.pregeneration_dialog.has_pending_work.return_value = True
        tray.pregeneration_dialog.runtime_playback_settings.return_value = None
        with patch.object(tray.voice_auditions, "suspend") as suspend:
            tray.prepare_reading(require_preparation=True)
            suspend.assert_not_called()
        tray.pregeneration_dialog = None
        controller.unresolved_live_speakers.return_value = None
        controller.prepare_live_scope = None
        with patch.object(tray.voice_auditions, "suspend") as suspend:
            self.assertFalse(tray.toggle_live())
            suspend.assert_not_called()
        tray.shutdown()

    def test_stop_reading_cancels_live_and_one_time_speech(self):
        controller = Mock(is_live_running=True)
        controller.live_reader.runtime_control_snapshot.return_value = {}
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )

        self.assertFalse(tray_application.toggle_live())
        self.wait_until(lambda: not tray_application.live_stop_runner.active)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_not_called()

        controller.reset_mock()
        controller.is_live_running = False
        controller.live_reader.runtime_control_snapshot.return_value = {
            "speaking": True,
            "queued": True,
        }
        self.assertFalse(tray_application.toggle_live())
        self.wait_until(lambda: not tray_application.live_stop_runner.active)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_not_called()

        controller.reset_mock()
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.is_one_shot_read_running = True
        self.assertEqual(tray_application.reading_controls.state().active, True)
        self.assertFalse(tray_application.toggle_live())
        self.wait_until(lambda: not tray_application.live_stop_runner.active)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_stop_submission_failure_stays_visible_until_successful_retry(self):
        controller = Mock(is_ready=True, is_live_running=True)
        controller.live_reader.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        controller.reset_mock()
        with patch.object(pool, "start", side_effect=RuntimeError("pool unavailable")):
            tray._request_stop_reading()
        self.application.processEvents()

        controller.live_reader.request_emergency_stop.assert_called_once_with()
        controller.emergency_stop.assert_not_called()
        self.assertFalse(tray.live_stop_runner.active)
        self.assertIsNone(tray.reading_stop.running)
        self.assertIsNone(tray.reading_stop.pending)
        failure = "Unable to stop reading: pool unavailable"
        self.assertEqual(tray.dashboard.status.text(), failure)
        self.assertTrue(tray.dashboard.live_button.isEnabled())

        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray._request_stop_reading()
        self.assertTrue(tray.live_stop_runner.active)
        self.assertEqual(tray.dashboard.reading_state.text(), "Stopping reading")
        self.assertEqual(tray.dashboard.status.text(), failure)
        pool.run_next()
        self.application.processEvents()
        controller.emergency_stop.assert_called_once_with()
        self.assertFalse(tray.live_stop_runner.active)
        self.assertEqual(tray.dashboard.reading_state.text(), "Reading stopped")
        self.assertEqual(tray.dashboard.status.text(), "")

    def test_stop_button_and_hotkey_leave_unrelated_status_intact(self):
        for action in ("button", "hotkey"):
            with self.subTest(action=action):
                controller = Mock(is_ready=True, is_live_running=True)
                controller.live_reader.runtime_control_snapshot.return_value = {}
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                self.addCleanup(tray.shutdown)
                tray.set_ready(True)
                pool = ManualThreadPool()
                tray.live_stop_runner.thread_pool = pool

                def stop_reader():
                    controller.is_live_running = False
                    tray.signals.status_changed.emit(READING_STOPPED_STATUS)

                controller.emergency_stop.side_effect = stop_reader
                warning = "Diagnostic recording failed"
                tray.set_status(warning)

                if action == "button":
                    tray.dashboard.live_button.click()
                else:
                    tray.signals.live_requested.emit()
                self.application.processEvents()

                self.assertTrue(tray.live_stop_runner.active)
                self.assertEqual(
                    tray.dashboard.reading_state.text(), "Stopping reading"
                )
                self.assertEqual(tray.dashboard.status.text(), warning)
                controller.live_reader.request_emergency_stop.assert_called_once_with()
                pool.run_next()
                self.application.processEvents()

                controller.emergency_stop.assert_called_once_with()
                self.assertFalse(tray.live_stop_runner.active)
                self.assertEqual(tray.dashboard.reading_state.text(), "Reading stopped")
                self.assertEqual(tray.dashboard.status.text(), warning)
                self.assertTrue(tray.dashboard.live_button.isEnabled())
                tray.shutdown()

    def test_stop_disables_all_start_stop_controls_until_reader_quiesces(self):
        release = Event()
        controller = Mock(is_ready=True, is_live_running=True)

        def stop_reader():
            controller.is_live_running = False
            return True

        controller.emergency_stop.side_effect = stop_reader
        controller.wait_for_reading.side_effect = lambda **_kwargs: release.wait(2)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)

        self.assertFalse(tray.toggle_live())
        self.assertTrue(tray.live_stop_runner.active)
        self.assertEqual(
            tray.dashboard.live_button.accessibleName(), "Stopping reading..."
        )
        for control in (
            tray.live_action,
            tray.dashboard.live_button,
            tray.compact_controller.live_button,
        ):
            self.assertFalse(control.isEnabled())
        heartbeat = []
        QTimer.singleShot(0, lambda: heartbeat.append(True))
        self.application.processEvents()
        self.assertEqual(heartbeat, [True])
        self.assertFalse(tray.toggle_live())
        self.wait_until(lambda: controller.emergency_stop.called)
        controller.emergency_stop.assert_called_once_with()

        release.set()
        self.wait_until(lambda: not tray.live_stop_runner.active)
        self.assertTrue(tray.dashboard.live_button.isEnabled())
        self.assertEqual(tray.dashboard.live_button.accessibleName(), "Start reading")
        tray.shutdown()

    def finish_voice_editor(self, tray, result):
        session = tray.voice_editor.current
        self.assertIsNotNone(session)
        tray.voice_editor.finish(session, result)

    def open_voice_editor_for_playback(self, *, live=True, character=None):
        controller = Mock(is_ready=True, is_live_running=live)
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.stop_live.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        controller.emergency_stop.side_effect = controller.stop_live.side_effect
        controller.toggle_live.side_effect = lambda: (
            setattr(controller, "is_live_running", True) or True
        )
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        dialog = Mock(result_settings=tray.settings, _closing=False)

        def reject():
            dialog._closing = True
            dialog.finished.connect.call_args.args[0](QDialog.DialogCode.Rejected)

        dialog.reject.side_effect = reject
        dialog.close.side_effect = reject
        self.enterContext(
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog)
        )
        self.enterContext(patch.object(tray.dashboard, "embed_narrator"))
        self.enterContext(patch.object(tray.dashboard, "remove_narrator"))
        # Close the mock editor while the dashboard still accepts it.
        self.addCleanup(tray.shutdown)
        if character is None:
            tray.open_voice_previews()
        else:
            tray.dashboard.character_browser.requested.emit(character)
        return tray, controller, dialog, pool

    def test_voice_browsing_does_not_interrupt_reading(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback(
            character="Regulus"
        )
        self.assertIs(tray.narrator_dialog, dialog)
        dialog.set_voice_context.assert_called_once_with(character="Regulus")
        tray.open_voice_previews(character="Selone")
        dialog.select_role.assert_called_once_with("Selone")
        controller.stop_live.assert_not_called()
        controller.emergency_stop.assert_not_called()
        self.assertEqual(pool.tasks, [])
        dialog.reject()
        self.assertTrue(controller.is_live_running)
        controller.toggle_live.assert_not_called()

    def test_voice_playback_waits_for_reading_and_speech_then_resumes_on_close(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback()
        play = Mock()
        dialog.voice_panel.before_playback(play)
        play.assert_not_called()
        self.assertTrue(tray.live_stop_runner.active)
        pool.run_next()
        self.wait_until(lambda: play.called)
        play.assert_called_once_with()
        controller.emergency_stop.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        self.assertFalse(controller.is_live_running)
        controller.toggle_live.assert_not_called()
        dialog.reject()
        controller.toggle_live.assert_called_once_with()

    def test_voice_playback_without_reading_needs_no_stop_or_resume(self):
        _tray, controller, dialog, pool = self.open_voice_editor_for_playback(
            live=False
        )
        play = Mock()
        dialog.voice_panel.before_playback(play)
        play.assert_called_once_with()
        self.assertEqual(pool.tasks, [])
        controller.stop_live.assert_not_called()
        dialog.reject()
        controller.toggle_live.assert_not_called()

    def test_voice_playback_cancels_pending_story_identification(self):
        tray, controller, dialog, _pool = self.open_voice_editor_for_playback(
            live=False
        )
        scope_pool = ManualThreadPool()
        tray.live_scope.runner.thread_pool = scope_pool
        controller.prepare_live_scope.return_value = Mock()
        tray.live_scope.identify()
        cancellation = tray.live_scope.request.cancellation
        tray.open_voice_previews()
        self.assertFalse(cancellation.is_set())
        play = Mock()
        dialog.voice_panel.before_playback(play)
        play.assert_called_once_with()
        self.assertTrue(cancellation.is_set())
        scope_pool.run_next()
        self.application.processEvents()
        controller.toggle_live.assert_not_called()
        dialog.reject()
        controller.toggle_live.assert_called_once_with()

    def test_voice_editor_close_during_stop_discards_audio_and_waits_to_resume(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback()
        play = Mock()
        dialog.voice_panel.before_playback(play)
        dialog.reject()
        self.assertIs(tray.narrator_dialog, dialog)
        controller.toggle_live.assert_not_called()
        pool.run_next()
        self.wait_until(lambda: tray.narrator_dialog is None)
        play.assert_not_called()
        controller.toggle_live.assert_called_once_with()

    def test_voice_save_during_stop_waits_for_runtime_apply_before_resuming(self):
        for stop_after_save in (False, True):
            with self.subTest(stop_after_save=stop_after_save):
                tray, controller, dialog, pool = self.open_voice_editor_for_playback()
                apply_pool = ManualThreadPool()
                tray.configuration_runner.thread_pool = apply_pool
                play = Mock()
                with (
                    patch.object(tray, "_save_settings_candidate") as save,
                ):
                    dialog.voice_panel.before_playback(play)
                    dialog._closing = True
                    self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
                    if stop_after_save:
                        tray._request_stop_reading()
                    save.assert_not_called()
                    while pool.tasks:
                        pool.run_next()
                        self.application.processEvents()
                    self.wait_until(lambda: tray.configuration_runner.active)
                    save.assert_called_once()
                    play.assert_not_called()
                    controller.toggle_live.assert_not_called()
                    apply_pool.run_next()
                    self.wait_until(lambda: not tray.lifecycle.busy)
                    self.application.processEvents()
                self.assertEqual(controller.toggle_live.call_count, not stop_after_save)
                tray.shutdown()

    def test_stop_after_drain_keeps_queued_editor_save_without_resuming(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback()
        self.addCleanup(tray.shutdown)
        play = Mock()
        with (
            patch.object(tray, "_save_settings_candidate") as save,
            patch.object(tray, "_reload_game_narrator") as reload_narrator,
        ):
            dialog.voice_panel.before_playback(play)
            dialog._closing = True
            self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
            pool.run_next()
            save.assert_not_called()
            tray._request_stop_reading()
            self.application.processEvents()
            self.assertEqual(pool.tasks, [])
            save.assert_called_once()
            reload_narrator.assert_called_once_with(after_apply=None)
        self.assertIsNone(tray.narrator_dialog)
        play.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_new_session_discards_voice_save_deferred_by_stop(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback()
        self.addCleanup(tray.shutdown)
        library = VoiceLibrary(tray._settings_path.parent / "library")
        dialog.voice_library = library
        library.select("Selone", route="narrator", rollback=dialog.voice_draft)
        self.assertIsNone(library.binding("Selone"))
        play = Mock()
        with (
            patch.object(tray, "_save_settings_candidate") as save,
            patch.object(tray, "_reload_game_narrator") as reload_narrator,
        ):
            dialog.voice_panel.before_playback(play)
            dialog._closing = True
            self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
            generation = tray._begin_controller_lifecycle()
            pool.run_next()
            self.application.processEvents()
            self.assertTrue(tray.lifecycle.is_current(generation))
            self.assertIsNone(tray.narrator_dialog)
            self.assertIsNone(library.binding("Selone"))
            save.assert_not_called()
            reload_narrator.assert_not_called()
        play.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_preview_cannot_start_if_live_changed_replaces_the_session(self):
        tray, _controller, dialog, pool = self.open_voice_editor_for_playback()
        self.addCleanup(tray.shutdown)
        play = Mock()
        dialog.voice_panel.before_playback(play)
        tray.signals.live_changed.connect(lambda _: tray._begin_controller_lifecycle())
        pool.run_next()
        self.application.processEvents()
        play.assert_not_called()
        dialog.voice_panel.stop_playback.assert_called_once_with()
        self.assertIsNone(tray.reading_stop.pending)

    def test_voice_playback_stop_failure_never_plays_or_resumes(self):
        tray, controller, dialog, pool = self.open_voice_editor_for_playback()
        controller.wait_for_reading.side_effect = TimeoutError("speech busy")
        play = Mock()
        dialog.voice_panel.before_playback(play)
        pool.run_next()
        self.wait_until(lambda: not tray.live_stop_runner.active)
        play.assert_not_called()
        self.assertIn("speech busy", tray.status_action.text())
        dialog.reject()
        controller.toggle_live.assert_not_called()

    def test_rejected_voice_owner_resets_real_panel_preparing_state(self):
        for refusal in ("controller-busy", "stop-busy", "stop-rejected", "stop-failed"):
            with self.subTest(refusal=refusal):
                tray, controller, dialog, pool = self.open_voice_editor_for_playback()
                gate = dialog.voice_panel.before_playback
                panel = VoiceAuditionPanel(
                    Mock(), preview_service=Mock(), player=Mock()
                )
                self.addCleanup(panel.deleteLater)
                self.addCleanup(panel.shutdown)
                panel.before_playback = gate
                dialog.voice_panel = panel
                if refusal == "controller-busy":
                    tray.lifecycle.busy = True
                elif refusal == "stop-busy":
                    tray.live_stop_runner.start(lambda: True)
                elif refusal == "stop-rejected":
                    tray.reading_stop.before_action(Mock())
                elif refusal == "stop-failed":
                    controller.wait_for_reading.side_effect = TimeoutError(
                        "speech busy"
                    )
                action = Mock()
                panel._request_playback(action, source="preview")
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                self.assertEqual(panel.a_play.property("playbackState"), "idle")
                action.assert_not_called()
                panel.player.play_bytes.assert_not_called()
                if refusal == "stop-failed":
                    self.assertIn("speech busy", tray.status_action.text())
                tray.shutdown()

    def create_failure_playback_panel(self, tray):
        player = Mock()
        panel = PreparationFailuresPanel(thread_pool=ManualThreadPool(), player=player)
        self.addCleanup(lambda: panel.deleteLater() if isValid(panel) else None)
        self.addCleanup(lambda: panel.stop() if isValid(panel) else None)
        panel.set_input(object())
        panel.failures = (
            PreparationFailure(
                "queue", "line", "Marcus", "Hello.", "reason", "", "available", {}
            ),
        )
        panel.table.setRowCount(1)
        panel.table.setCurrentCell(0, 0)
        dialog = Mock(progress_panel=Mock(failures=panel))
        dialog.has_pending_work.return_value = False
        tray.pregeneration_dialog = dialog
        panel.before_playback = partial(tray._prepare_failure_playback, dialog)
        return panel, player

    def test_failure_audio_owner_rejection_clears_real_panel_preparing(self):
        for refusal in ("controller-busy", "stop-busy", "stop-failed"):
            with self.subTest(refusal=refusal):
                tray, controller, _dialog, pool = self.open_voice_editor_for_playback()
                panel, player = self.create_failure_playback_panel(tray)
                if refusal == "controller-busy":
                    tray.lifecycle.busy = True
                elif refusal == "stop-busy":
                    tray.live_stop_runner.start(lambda: True)
                else:
                    controller.wait_for_reading.side_effect = TimeoutError(
                        "speech busy"
                    )
                panel.play.click()
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                self.assertEqual(panel.play.property("playbackState"), "idle")
                self.assertFalse(panel.loader.active)
                player.play_bytes.assert_not_called()
                if refusal == "stop-failed":
                    self.assertIn("speech busy", tray.status_action.text())
                tray.shutdown()

    def test_failure_audio_pending_owner_is_cleared_on_lifecycle_invalidation(self):
        for interruption in (
            "emergency_stop",
            "_request_stop_reading",
            "_begin_controller_lifecycle",
            "shutdown",
        ):
            with self.subTest(interruption=interruption):
                tray, _controller, _dialog, pool = self.open_voice_editor_for_playback()
                panel, player = self.create_failure_playback_panel(tray)
                panel.play.click()
                self.assertEqual(panel.play.property("playbackState"), "preparing")
                getattr(tray, interruption)()
                self.assertEqual(panel.play.property("playbackState"), "idle")
                self.assertIsNone(tray.reading_stop.pending)
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                self.assertFalse(panel.loader.active)
                player.play_bytes.assert_not_called()
                tray.shutdown()

    def test_failure_audio_deferred_owner_rejection_clears_preparing(self):
        for interruption in (
            "_begin_controller_lifecycle",
            "emergency_stop",
            "_request_stop_reading",
            "shutdown",
        ):
            with self.subTest(interruption=interruption):
                tray, _controller, _dialog, pool = self.open_voice_editor_for_playback()
                panel, player = self.create_failure_playback_panel(tray)
                panel.play.click()
                tray.live_stop_runner.cancel()
                tray._live_stop_finished(True, None)
                getattr(tray, interruption)()
                self.application.processEvents()
                self.assertEqual(panel.play.property("playbackState"), "idle")
                self.assertFalse(panel.loader.active)
                player.play_bytes.assert_not_called()
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                tray.shutdown()

    def test_failure_audio_owner_cleanup_ignores_deleted_panel(self):
        for completion in ("stop-failed", "shutdown"):
            with self.subTest(completion=completion):
                tray, _controller, _dialog, pool = self.open_voice_editor_for_playback()
                panel, player = self.create_failure_playback_panel(tray)
                panel.play.click()
                panel.stop()
                panel.deleteLater()
                QCoreApplication.sendPostedEvents(panel, QEvent.Type.DeferredDelete)
                self.assertFalse(isValid(panel))
                if completion == "stop-failed":
                    tray.live_stop_runner.cancel()
                    tray._live_stop_finished(False, TimeoutError("speech busy"))
                else:
                    tray.shutdown()
                self.assertIsNone(tray.reading_stop.pending)
                player.play_bytes.assert_not_called()
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                tray.shutdown()

    def test_voice_playback_interruption_never_plays_or_resumes(self):
        for interruption in (
            "_request_stop_reading",
            "emergency_stop",
            "_begin_controller_lifecycle",
            "shutdown",
        ):
            with self.subTest(interruption=interruption):
                tray, controller, dialog, pool = self.open_voice_editor_for_playback()
                play = Mock()
                dialog.voice_panel.before_playback(play)
                getattr(tray, interruption)()
                while pool.tasks:
                    pool.run_next()
                    self.application.processEvents()
                self.application.processEvents()
                play.assert_not_called()
                dialog.reject()
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_voice_mapping_resumes_live_mode_after_assignment(self):
        controller = Mock()
        controller.is_live_running = True
        controller.unresolved_live_speakers.return_value = ()

        def toggle_live():
            controller.is_live_running = not controller.is_live_running
            return controller.is_live_running

        controller.toggle_live.side_effect = toggle_live
        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)

        dialog = Mock(result_settings=tray_application.settings)
        dialog.voice_library.binding.return_value = Mock()
        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
            patch.object(tray_application, "_save_settings_candidate"),
            patch.object(
                tray_application,
                "_reload_game_narrator",
                side_effect=lambda *_args, after_apply=None: (
                    after_apply() if after_apply is not None else None
                ),
            ),
        ):
            tray_application.speaker_mapping.offer("Selone")
            tray_application.speaker_mapping.open()
            self.wait_until(lambda: tray_application.narrator_dialog is dialog)
            self.assertFalse(controller.is_live_running)
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Accepted)
            self.wait_until(lambda: controller.is_live_running)

        self.assertTrue(controller.is_live_running)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        controller.unresolved_live_speakers.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        self.assertIsNone(tray_application.speaker_mapping.prompt)
        self.assertIsNone(tray_application.speaker_mapping.queue.current)
        tray_application.shutdown()

    def test_saved_voice_resumes_only_after_runtime_apply(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                settings = AppSettings()
                controller = Mock(
                    settings=settings, is_ready=True, is_live_running=False
                )
                controller.apply_settings.side_effect = lambda selected, **_kwargs: (
                    setattr(controller, "settings", selected) or True
                )
                controller.live_reader.runtime_control_snapshot.return_value = {}
                controller.unresolved_live_speakers.return_value = ()
                controller.toggle_live.side_effect = lambda: (
                    setattr(controller, "is_live_running", True) or True
                )
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                pool = ManualThreadPool()
                tray.configuration_runner.thread_pool = pool
                dialog = Mock(result_settings=tray.settings)
                dialog.voice_library.binding.return_value = Mock()
                tray.voice_editor.attach(
                    dialog, initial=tray.settings, speaker="Selone", resume_live=True
                )
                tray.speaker_mapping.offer("Selone")
                if queued:
                    tray.speaker_mapping.offer("Hotelier")
                with (
                    patch.object(tray.dashboard, "remove_narrator"),
                    patch.object(tray, "_save_settings_candidate"),
                ):
                    self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
                self.assertTrue(tray.configuration_runner.active)
                self.application.processEvents()
                self.assertIsNone(tray.speaker_mapping.prompt)
                controller.toggle_live.assert_not_called()
                pool.run_next()
                self.application.processEvents()
                self.application.processEvents()
                self.assertFalse(tray.lifecycle.busy)
                if queued:
                    self.assertIsNotNone(tray.speaker_mapping.prompt)
                    self.assertEqual(tray.speaker_mapping.queue.current, "Hotelier")
                    controller.toggle_live.assert_not_called()
                    tray.speaker_mapping.prompt.continue_button.click()
                    self.application.processEvents()
                self.assertTrue(controller.is_live_running)
                controller.toggle_live.assert_called_once_with()
                tray.shutdown()

    def test_stop_while_closing_voice_editor_prevents_recovery_after_close(self):
        for result in (QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected):
            with self.subTest(result=result):
                tray, controller, pool = self._cold_reading_tray()
                self.addCleanup(tray.shutdown)
                tray.configuration_runner.thread_pool = pool
                mapping = tray.speaker_mapping
                mapping.offer("Selone")
                mapping.offer("Hotelier")
                dialog = Mock(result_settings=tray.settings)
                tray.voice_editor.attach(
                    dialog, initial=tray.settings, speaker="Selone", resume_live=True
                )
                tray.reading_controls.refresh()

                def stop_on_enable(enabled):
                    if enabled:
                        mapping.action.enabledChanged.disconnect(stop_on_enable)
                        tray.emergency_stop()

                mapping.action.enabledChanged.connect(stop_on_enable)
                with (
                    patch.object(tray.dashboard, "remove_narrator"),
                    patch.object(tray, "_save_settings_candidate"),
                ):
                    self.finish_voice_editor(tray, result)
                    controller.emergency_stop.assert_called_once_with()
                    if result == QDialog.DialogCode.Accepted:
                        pool.run_next()
                    self.application.processEvents()
                    self.application.processEvents()
                self.assertIsNone(mapping.prompt)
                controller.toggle_live.assert_not_called()
                expected = (
                    ("Hotelier",)
                    if result == QDialog.DialogCode.Accepted
                    else ("Selone", "Hotelier")
                )
                self.assertEqual(mapping.queue.pending, expected)

    def test_saved_voice_never_resumes_after_interrupted_runtime_apply(self):
        for interruption in (
            "error",
            "stop-while-enabling-controls",
            "cancel_configuration_apply",
            "_begin_controller_lifecycle",
            "_request_stop_reading",
            "emergency_stop",
        ):
            with self.subTest(interruption=interruption):
                controller = Mock(
                    settings=AppSettings(), is_ready=True, is_live_running=False
                )
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                pool = ManualThreadPool()
                tray.configuration_runner.thread_pool = pool
                dialog = Mock(result_settings=tray.settings)
                dialog.voice_library.binding.return_value = Mock()
                tray.voice_editor.attach(
                    dialog, initial=tray.settings, speaker="Selone", resume_live=True
                )
                tray.speaker_mapping.offer("Selone")
                tray.speaker_mapping.offer("Hotelier")
                with (
                    patch.object(tray.dashboard, "remove_narrator"),
                    patch.object(tray, "_save_settings_candidate"),
                    patch.object(tray, "show_error"),
                    patch.object(tray.live_stop_runner, "start"),
                ):
                    self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
                    if interruption == "error":
                        controller.start.side_effect = RuntimeError("reload failed")
                    elif interruption == "stop-while-enabling-controls":

                        def stop_on_enable(enabled):
                            if enabled:
                                tray.speaker_mapping.action.enabledChanged.disconnect(
                                    stop_on_enable
                                )
                                tray.emergency_stop()

                        tray.speaker_mapping.action.enabledChanged.connect(
                            stop_on_enable
                        )
                    else:
                        getattr(tray, interruption)()
                    pool.run_next()
                    self.application.processEvents()
                    self.application.processEvents()
                    if interruption == "stop-while-enabling-controls":
                        controller.emergency_stop.assert_called_once_with()
                controller.toggle_live.assert_not_called()
                self.assertIsNone(tray.speaker_mapping.prompt)
                self.assertEqual(tray.speaker_mapping.queue.current, "Selone")
                self.assertEqual(
                    tray.speaker_mapping.queue.pending, ("Selone", "Hotelier")
                )
                tray.shutdown()

    def test_failed_voice_save_does_not_resume_live_reading(self):
        for failure in ("missing-result", "settings-write"):
            with self.subTest(failure=failure):
                controller = Mock(is_live_running=False)
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock(
                    result_settings=None
                    if failure == "missing-result"
                    else tray.settings
                )
                tray.voice_editor.attach(
                    dialog, initial=tray.settings, resume_live=True
                )
                with (
                    patch.object(tray.dashboard, "remove_narrator"),
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        side_effect=OSError("disk full"),
                    ),
                    patch.object(tray, "_reload_game_narrator") as reload,
                ):
                    self.finish_voice_editor(tray, QDialog.DialogCode.Accepted)
                self.assertIn(
                    "disk full" if failure == "settings-write" else "saved settings",
                    tray.dashboard.voice_save_error.text(),
                )
                self.assertIs(
                    tray.dashboard.sections.currentWidget(), tray.dashboard.voices_stack
                )
                reload.assert_not_called()
                controller.toggle_live.assert_not_called()
                self.assertIsNone(tray.speaker_mapping.prompt)
                tray.shutdown()

    def test_missing_narrator_result_does_not_save_settings(self):
        tray_application = TrayApplication(self.application, AppSettings())
        tray_application.voice_editor.attach(
            Mock(result_settings=None), initial=tray_application.settings
        )
        with (
            patch.object(tray_application, "_save_settings_candidate") as save,
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Accepted)
        save.assert_not_called()
        self.assertEqual(
            tray_application.dashboard.voice_save_error.text(),
            "Voice selection finished without saved settings",
        )
        tray_application.shutdown()

    def test_cancelled_voice_mapping_stays_paused_and_reoffers_choice(self):
        controller = Mock(is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.speaker_mapping.offer("Selone")
        tray_application.speaker_mapping.finish(
            "Selone", resolved=False, resume_live=True
        )
        dialog = Mock()

        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            tray_application.speaker_mapping.open()
            self.assertTrue(tray_application.voice_editor.current.resume_live)
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Rejected)
            self.application.processEvents()

        controller.toggle_live.assert_not_called()
        self.assertIn("Selone", tray_application.speaker_mapping.prompt.text())
        self.assertEqual(tray_application.speaker_mapping.queue.current, "Selone")
        tray_application.shutdown()

    def test_optional_voice_mapping_never_opens_paused_recovery(self):
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                controller = Mock(is_live_running=False)
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock(result_settings=tray.settings)
                dialog.voice_library.binding.return_value = Mock()
                tray.speaker_mapping.offer("Selone")
                tray.speaker_mapping.offer("Hotelier")
                with (
                    patch(
                        "vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog
                    ),
                    patch.object(tray.dashboard, "embed_narrator"),
                    patch.object(tray.dashboard, "remove_narrator"),
                    patch.object(tray, "_save_settings_candidate"),
                    patch.object(
                        tray,
                        "_reload_game_narrator",
                        side_effect=lambda *_args, after_apply=None: (
                            after_apply() if after_apply is not None else None
                        ),
                    ),
                    patch("vntts.speaker_mapping_ui.SpeakerPrompt") as prompt,
                ):
                    tray.speaker_mapping.open()
                    dialog.set_recovery_context.assert_called_once_with(
                        "Selone", resume_live=False
                    )
                    self.finish_voice_editor(
                        tray,
                        QDialog.DialogCode.Accepted
                        if accepted
                        else QDialog.DialogCode.Rejected,
                    )
                    self.application.processEvents()
                prompt.assert_not_called()
                controller.toggle_live.assert_not_called()
                self.assertEqual(
                    tray.speaker_mapping.queue.current,
                    "Hotelier" if accepted else "Selone",
                )
                self.assertEqual(
                    tray.speaker_mapping.queue.pending,
                    ("Hotelier",) if accepted else ("Selone", "Hotelier"),
                )
                self.assertIsNone(tray.speaker_mapping.prompt)
                tray.shutdown()

    def test_stop_or_lifecycle_cancels_queued_voice_recovery(self):
        for interrupt in (
            "emergency_stop",
            "_request_stop_reading",
            "_begin_controller_lifecycle",
        ):
            with self.subTest(interrupt=interrupt):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock(is_live_running=False)),
                )
                tray.speaker_mapping.offer("Selone")
                tray.speaker_mapping.finish("Selone", resolved=False, resume_live=True)
                with patch.object(tray.live_stop_runner, "start"):
                    getattr(tray, interrupt)()
                with patch("vntts.speaker_mapping_ui.SpeakerPrompt") as build_prompt:
                    self.application.processEvents()
                build_prompt.assert_not_called()
                self.assertIsNone(tray.speaker_mapping.prompt)
                tray.shutdown()

    def test_second_unknown_speaker_waits_for_active_mapping(self):
        controller = Mock(is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.speaker_mapping.offer("Selone")
        tray_application.speaker_mapping.finish(
            "Selone", resolved=False, resume_live=True
        )
        dialog = Mock(result_settings=tray_application.settings)
        dialog.voice_library.binding.return_value = Mock()

        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
            patch.object(tray_application, "_save_settings_candidate"),
            patch.object(
                tray_application,
                "_reload_game_narrator",
                side_effect=lambda *_args, after_apply=None: (
                    after_apply() if after_apply is not None else None
                ),
            ),
        ):
            tray_application.speaker_mapping.open()
            tray_application.speaker_mapping.offer("Hotelier")
            self.assertEqual(tray_application.speaker_mapping.queue.current, "Selone")
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Accepted)
            self.application.processEvents()

        controller.toggle_live.assert_not_called()
        self.assertIn("Hotelier", tray_application.speaker_mapping.prompt.text())
        self.assertEqual(tray_application.speaker_mapping.queue.current, "Hotelier")
        self.assertEqual(tray_application.speaker_mapping.queue.pending, ("Hotelier",))
        tray_application.shutdown()

    def test_queued_unknown_speaker_prompt_cannot_reopen_during_shutdown(self):
        for resolved in (False, True):
            with self.subTest(resolved=resolved):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock(is_live_running=False)),
                )
                tray.speaker_mapping.offer("Selone")
                if resolved:
                    tray.speaker_mapping.offer("Hotelier")
                tray.speaker_mapping.finish(
                    "Selone", resolved=resolved, resume_live=True
                )
                tray.shutdown()
                with patch(
                    "vntts.speaker_mapping_ui.SpeakerPrompt",
                    wraps=SpeakerPrompt,
                ) as build_prompt:
                    self.application.processEvents()
                build_prompt.assert_not_called()
                self.assertIsNone(tray.speaker_mapping.prompt)

    def test_duplicate_unknown_speaker_is_ignored_while_mapping_is_open(self):
        controller = Mock(is_live_running=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.voice_editor.attach(
            Mock(), initial=tray_application.settings, speaker="Selone"
        )
        tray_application.speaker_mapping.offer("Selone")
        with patch("vntts.speaker_mapping_ui.SpeakerPrompt") as prompt:
            tray_application.speaker_mapping.offer("SELONE")

        prompt.assert_not_called()
        self.assertEqual(tray_application.speaker_mapping.queue.current, "Selone")
        tray_application.shutdown()

    def test_narrator_choice_resumes_live_after_cancelled_voice_mapping(self):
        controller = Mock()
        controller.is_live_running = False
        controller.unresolved_live_speakers.return_value = ()

        def toggle_live():
            controller.is_live_running = True
            return True

        controller.toggle_live.side_effect = toggle_live
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        tray_application.speaker_mapping.offer("Selone")
        tray_application.speaker_mapping.finish(
            "Selone", resolved=False, resume_live=True
        )
        self.application.processEvents()
        tray_application.speaker_mapping.prompt.continue_button.click()
        controller.allow_narrator_fallback.assert_not_called()
        self.application.processEvents()

        controller.allow_narrator_fallback.assert_called_once_with("Selone")
        controller.unresolved_live_speakers.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        self.assertTrue(controller.is_live_running)
        self.assertIsNone(tray_application.speaker_mapping.prompt)
        tray_application.shutdown()

    def test_macos_tray_icon_is_a_distinct_adaptive_mask(self):
        icon = create_application_icon(
            self.application.style(),
            platform="darwin",
        )

        self.assertFalse(icon.isNull())
        self.assertTrue(icon.isMask())
        self.assertFalse(icon.pixmap(64, 64).isNull())

    def test_other_platforms_keep_the_native_speaker_icon(self):
        icon = create_application_icon(
            self.application.style(),
            platform="win32",
        )

        self.assertFalse(icon.isNull())
        self.assertFalse(icon.isMask())

    def test_saved_ocr_corrections_are_reloaded_by_controller(self):
        for message in ("", "Speech model failed to load."):
            with self.subTest(message=message):
                controller = Mock()
                tray_application = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                details = (
                    f"{message} Model weights could not be opened." if message else ""
                )
                tray_application.set_status(message, details=details)

                with patch("vntts.app.OCRCorrectionsDialog", return_value=dialog):
                    tray_application.open_corrections()

                controller.refresh_corrections.assert_called_once_with()
                self.assertEqual(tray_application.dashboard.status.text(), message)
                self.assertEqual(tray_application.dashboard.status.toolTip(), details)
                self.assertEqual(tray_application.status_action.text(), message)
                self.assertEqual(tray_application.status_action.toolTip(), details)
                tray_application.shutdown()

    def test_reopened_ocr_corrections_reload_after_a_stale_save(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            store = OCRCorrectionStore(path)
            store.replace_entries({"Mareus": "Marcus"}, "other", {"Wrong": "Right"})
            controller = Mock()
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
                correction_store=store,
            )
            dialogs = []

            def edit(dialog):
                dialogs.append(dialog)
                self.addCleanup(dialog.deleteLater)
                pool = ManualThreadPool()
                dialog.save_runner.thread_pool = pool
                if len(dialogs) == 1:
                    external = OCRCorrectionStore.load(path)
                    external.upsert_entries({"Vertln": "Vertin"})
                else:
                    self.assertEqual(
                        dialog.store.global_entries,
                        {"Mareus": "Marcus", "Vertln": "Vertin"},
                    )
                dialog._append_row(dialog.global_table, "Poaeher", "Poacher")
                dialog.save()
                pool.run_next()
                self.application.processEvents()
                self.assertFalse(dialog._save_active)
                if len(dialogs) == 1:
                    self.assertIn("reopen OCR corrections", dialog.status.toPlainText())
                    self.assertEqual(dialog.global_table.item(1, 1).text(), "Poacher")
                    with patch.object(dialog, "_confirm_discard", return_value=True):
                        dialog.reject()
                return dialog.result()

            with patch.object(OCRCorrectionsDialog, "exec", new=edit):
                tray_application.open_corrections()
                controller.refresh_corrections.assert_not_called()
                tray_application.open_corrections()

            self.assertEqual(len(dialogs), 2)
            self.assertIsNot(dialogs[0].store, dialogs[1].store)
            self.assertEqual(dialogs[1].result(), QDialog.DialogCode.Accepted)
            saved = OCRCorrectionStore.load(path)
            self.assertEqual(
                saved.global_entries,
                {"Mareus": "Marcus", "Vertln": "Vertin", "Poaeher": "Poacher"},
            )
            self.assertEqual(saved.profile_entries, {"other": {"Wrong": "Right"}})
            controller.refresh_corrections.assert_called_once_with()
            tray_application.shutdown()

    def test_ocr_review_uses_active_profile_and_runtime_reload(self):
        with TemporaryDirectory() as temporary_directory:
            profile_store = GameProfileStore(
                Path(temporary_directory) / "profiles.json"
            )
            profile = profile_store.create("Game", AppSettings())
            controller = Mock()
            tray_application = TrayApplication(
                self.application,
                AppSettings(
                    active_profile_id=profile.id,
                    ocr_diagnostics_directory="review",
                ),
                controller_factory=Mock(return_value=controller),
                profile_store=profile_store,
            )
            dialog = Mock()
            error = "Speech model failed to load."
            details = "Speech model failed to load. Model weights could not be opened."
            tray_application.set_status(error, details=details)

            with patch("vntts.app.OCRReviewDialog", return_value=dialog) as factory:
                tray_application.open_ocr_review()

            self.assertEqual(tray_application.dashboard.status.text(), error)
            self.assertEqual(tray_application.dashboard.status.toolTip(), details)
            self.assertEqual(tray_application.status_action.text(), error)

        factory.assert_called_once_with(
            "review",
            tray_application.correction_store,
            profile.id,
            "Game",
            controller.refresh_corrections,
        )
        dialog.exec.assert_called_once_with()
        tray_application.shutdown()

    def test_reopened_ocr_review_reloads_corrections_after_a_stale_save(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            store = OCRCorrectionStore(path)
            store.replace_entries({"Mareus": "Marcus"}, "other", {"Wrong": "Right"})
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=Mock()),
                correction_store=store,
            )
            self.addCleanup(tray_application.shutdown)

            with patch("vntts.app.OCRReviewDialog") as factory:
                tray_application.open_ocr_review()
                first_store = factory.call_args.args[1]
                external = OCRCorrectionStore.load(path)
                external.upsert_entries({"Vertln": "Vertin"})
                with self.assertRaises(StaleDocumentError):
                    first_store.upsert_entries({"Poaeher": "Poacher"})

                tray_application.open_ocr_review()
                reopened_store = factory.call_args.args[1]
                self.assertIsNot(reopened_store, first_store)
                reopened_store.upsert_entries({"Poaeher": "Poacher"})

            saved = OCRCorrectionStore.load(path)
            self.assertEqual(
                saved.global_entries,
                {"Mareus": "Marcus", "Vertln": "Vertin", "Poaeher": "Poacher"},
            )
            self.assertEqual(saved.profile_entries, {"other": {"Wrong": "Right"}})

    def test_settings_expose_minimum_ocr_confidence(self):
        dialog = SettingsDialog(
            AppSettings(
                ocr_minimum_confidence=73,
                retain_uncertain_frames=True,
                ocr_diagnostics_directory="custom/ocr-diagnostics",
            )
        )

        self.assertEqual(dialog.ocr_minimum_confidence.value(), 73)
        dialog.ocr_minimum_confidence.setValue(81)

        self.assertEqual(dialog.settings().ocr_minimum_confidence, 81)
        self.assertTrue(dialog.settings().retain_uncertain_frames)
        self.assertEqual(
            dialog.settings().ocr_diagnostics_directory,
            "custom/ocr-diagnostics",
        )
        delete_dialog(dialog)

    def test_settings_window_refresh_preserves_explicit_and_empty_titles(self):
        for saved_title in (None, "Saved game"):
            with self.subTest(saved_title=saved_title):
                dialog = SettingsDialog(
                    AppSettings(capture_mode="window", game_window_title=saved_title)
                )
                with patch(
                    "vntts.settings_ui.dialog.list_windows",
                    return_value=(
                        WindowInfo(1, "Unrelated window", 10),
                        WindowInfo(2, "Game", 20),
                    ),
                ):
                    dialog.refresh_windows()
                    self.assertEqual(dialog.game_window.count(), 2)
                    self.assertEqual(
                        dialog.game_window.currentText(), saved_title or ""
                    )

                    for chosen_title in ("Game", "Manual game", ""):
                        dialog.game_window.setCurrentText(chosen_title)
                        dialog.refresh_windows()
                        self.assertEqual(dialog.game_window.currentText(), chosen_title)
                        self.assertEqual(
                            dialog.settings().game_window_title, chosen_title or None
                        )
                delete_dialog(dialog)

    def test_settings_window_search_requires_selection_and_preserves_duplicate_identity(
        self,
    ):
        first = WindowInfo(1, "Game", 10)
        second = WindowInfo(2, "Game", 10)
        dialog = SettingsDialog(AppSettings(capture_mode="window"))
        with patch(
            "vntts.settings_ui.dialog.list_windows", return_value=[first, second]
        ):
            dialog.refresh_windows()
            dialog.game_window.setCurrentIndex(1)
            dialog.refresh_windows()
            self.assertEqual(dialog.game_window.selected_window(), second)
            self.assertEqual(dialog.settings().game_window_title, "Game")
            self.assertIn("window 2", dialog.game_window.currentText())
            dialog.show()
            dialog.navigation.select("Capture and OCR")
            dialog.game_window.setFocus()
            self.application.processEvents()
            QTest.keyClicks(dialog.game_window.lineEdit(), "missing")
            self.assertIsNone(dialog.game_window.selected_window())
            self.assertIsNone(dialog.settings().game_window_title)
            self.assertIn(
                "select the game window", dialog.validation_summary.toPlainText()
            )
            QTest.keyClick(dialog.game_window.view(), Qt.Key.Key_Escape)
            self.assertEqual(dialog.game_window.selected_window(), second)
        delete_dialog(dialog)

    def test_settings_ambiguous_manual_title_never_selects_an_arbitrary_window(self):
        dialog = SettingsDialog(
            AppSettings(capture_mode="window", game_window_title="Game")
        )
        with patch(
            "vntts.settings_ui.dialog.list_windows",
            return_value=[WindowInfo(1, "Game", 10), WindowInfo(2, "Game", 20)],
        ):
            dialog.refresh_windows()
        self.assertIsNone(dialog.game_window.selected_window())
        self.assertIsNone(dialog.settings().game_window_title)
        self.assertIn("Several windows", dialog.game_window_help.text())
        delete_dialog(dialog)

    def test_settings_typing_filters_without_a_prior_refresh(self):
        dialog = SettingsDialog(AppSettings(capture_mode="window"))
        dialog.show()
        dialog.navigation.select("Capture and OCR")
        picker = dialog.game_window
        picker.setFocus()
        self.application.processEvents()
        game = WindowInfo(1, "Reverse: 1999", 10)
        with patch(
            "vntts.settings_ui.dialog.list_windows",
            return_value=[WindowInfo(2, "Mail", 20), game],
        ):
            QTest.keyClicks(picker.lineEdit(), "1999")
            self.assertTrue(picker.view().isRowHidden(0))
            self.assertFalse(picker.view().isRowHidden(1))
            self.assertIsNone(dialog.settings().game_window_title)
            QTest.keyClick(picker.view(), Qt.Key.Key_Return)
            self.assertEqual(picker.selected_window(), game)
        delete_dialog(dialog)

    def test_settings_failed_discovery_preserves_manual_input_and_allows_recovery(self):
        dialog = SettingsDialog(
            AppSettings(capture_mode="window", game_window_title="Saved game")
        )
        dialog.game_window.setCurrentText("Manual game")
        with patch(
            "vntts.settings_ui.dialog.list_windows", side_effect=OSError("permission")
        ):
            dialog.refresh_windows()
        self.assertEqual(dialog.settings().game_window_title, "Manual game")
        self.assertIsNone(dialog.game_window.selected_window())
        self.assertIn("could not be listed", dialog.game_window_help.text())
        chosen = WindowInfo(2, "Manual game", 20)
        with patch("vntts.settings_ui.dialog.list_windows", return_value=[chosen]):
            dialog.refresh_windows()
        self.assertEqual(dialog.game_window.selected_window(), chosen)
        self.assertEqual(dialog.game_window_help.text(), "")
        delete_dialog(dialog)

    def test_settings_bind_explicit_window_only_after_durable_save(self):
        original = AppSettings(capture_mode="window", game_window_title="Game")
        chosen = WindowInfo(2, "Game", 20)
        controller = Mock(settings=original)
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        dialog = SettingsDialog(original)
        with patch(
            "vntts.settings_ui.dialog.list_windows",
            return_value=[WindowInfo(1, "Game", 10), chosen],
        ):
            dialog.refresh_windows()
        dialog.game_window.setCurrentIndex(1)
        persisted = []
        controller.select_game_window.side_effect = lambda window: persisted.append(
            load_app_settings(Path(os.environ["VNTTS_SETTINGS_FILE"])).game_window_title
        )
        with (
            patch.object(dialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(tray, "_start_configuration_apply"),
        ):
            tray._edit_settings(dialog)
        controller.select_game_window.assert_called_once_with(chosen)
        self.assertEqual(persisted, ["Game"])
        controller.select_game_window.reset_mock()
        with (
            patch.object(dialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(
                tray, "_save_settings_candidate", side_effect=OSError("disk full")
            ),
            patch.object(tray, "_start_configuration_apply") as apply,
        ):
            tray._edit_settings(dialog)
        controller.select_game_window.assert_not_called()
        apply.assert_not_called()
        delete_dialog(dialog)
        tray.shutdown()

    def test_settings_calibration_binds_explicit_duplicate_without_mutating_runtime(
        self,
    ):
        original = AppSettings(capture_mode="window", game_window_title="Game")
        chosen = WindowInfo(2, "Game", 20)
        controller = Mock(settings=original)
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        dialog = SettingsDialog(original)
        with patch(
            "vntts.settings_ui.dialog.list_windows",
            return_value=[WindowInfo(1, "Game", 10), chosen],
        ):
            dialog.refresh_windows()
        dialog.game_window.setCurrentIndex(1)
        calibration = tray.reading_calibration
        pool = ManualThreadPool()
        calibration.runner.thread_pool = pool
        with (
            patch("vntts.reading.ui.calibration.QTimer") as timer,
            patch("vntts.reading.ui.calibration.WindowCaptureTarget") as target_factory,
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(None, Mock()),
            ) as capture,
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor,
        ):
            calibration.edit_settings(dialog)
            timer.singleShot.call_args.args[-1]()
            pool.run_next()
            target_factory.assert_called_once_with("Game")
            target_factory.return_value.bind_window.assert_called_once_with(chosen)
            capture.assert_called_once_with(target_factory.return_value, cancel=ANY)
            recognize = editor.call_args.kwargs["story_recognizer"]
            self.assertIs(recognize.keywords["target"], target_factory.return_value)
        controller.select_game_window.assert_not_called()
        controller.window_capture_target.assert_not_called()
        tray.shutdown()
        delete_dialog(dialog)

    def test_settings_are_scrollable_and_grouped_into_visual_regions(self):
        dialog = SettingsDialog(AppSettings())

        self.assertTrue(dialog.settings_scroll.widgetResizable())
        section_names = [
            region.accessibleName() for region in dialog.settings_regions.values()
        ]
        self.assertEqual(
            section_names,
            [
                "Capture and OCR",
                "Speech",
                "Playback and automation",
                "Models",
                "Keyboard shortcuts",
                "Application behavior",
            ],
        )
        self.assertFalse(
            any(
                group.title() in section_names
                for group in dialog.findChildren(QGroupBox)
            )
        )
        available = dialog.screen().availableGeometry()
        self.assertLessEqual(dialog.width(), max(320, available.width() - 64))
        self.assertLessEqual(dialog.height(), max(320, available.height() - 64))
        self.assertTrue(
            all(
                form.fieldGrowthPolicy()
                == QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
                for form in dialog.settings_forms
            )
        )
        self.assertEqual(
            [
                dialog.navigation.selector.itemText(index)
                for index in range(dialog.navigation.selector.count())
            ],
            section_names,
        )
        dialog.show()
        dialog.resize(dialog.navigation.tabs.sizeHint().width() + 100, 600)
        self.application.processEvents()
        tabs = dialog.navigation.tabs
        self.assertTrue(tabs.isVisible())
        tabs.setFocus()
        for _ in range(3):
            QTest.keyClick(tabs, Qt.Key.Key_Right)
        self.application.processEvents()
        self.assertEqual(dialog.navigation.current_section, "Models")
        self.assertTrue(dialog.section_note.isVisibleTo(dialog))
        self.assertEqual(dialog.settings_scroll.verticalScrollBar().value(), 0)
        self.assertEqual(
            [region.isVisibleTo(dialog) for region in dialog.settings_regions.values()],
            [False, False, False, True, False, False],
        )
        dialog.navigation.select("Speech")
        self.assertTrue(dialog.speech_backend.isVisibleTo(dialog))
        self.assertEqual(
            dialog.speech_backend.toolTip(), dialog.speech_backend.currentText()
        )
        dialog.audio_source_policy.setCurrentIndex(1)
        self.assertEqual(
            dialog.audio_source_policy.toolTip(),
            dialog.audio_source_policy.currentText(),
        )
        self.assertFalse(
            dialog.settings_regions["Application behavior"].isVisibleTo(dialog)
        )
        self.assertTrue(dialog.section_note.isHidden())
        dialog.navigation.select("Capture and OCR")
        self.assertFalse(dialog.refresh_windows_button.isEnabled())
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        self.application.processEvents()
        self.assertLess(
            dialog.refresh_windows_button.width(), dialog.game_window.width()
        )
        self.assertTrue(dialog.refresh_windows_button.isEnabled())
        dialog.navigation.select("Speech")
        dialog.resize(620, 500)
        self.application.processEvents()
        viewport = dialog.settings_scroll.viewport()
        self.assertTrue(
            viewport.rect().contains(
                dialog.speech_backend.mapTo(
                    viewport, dialog.speech_backend.rect().topRight()
                )
            )
        )
        delete_dialog(dialog)

    def test_settings_compact_navigation_preserves_selection_and_draft(self):
        dialog = SettingsDialog(AppSettings())
        self.addCleanup(delete_dialog, dialog)
        nav = dialog.navigation
        wide = nav.tabs.sizeHint().width() + 100
        dialog.resize(wide, 600)
        dialog.show()
        self.application.processEvents()
        self.assertTrue(nav.tabs.isVisible())
        nav.tabs.setCurrentIndex(1)
        dialog.audio_source_policy.setCurrentIndex(1)
        dialog.audio_source_policy.setFocus()
        dialog.resize(440, 420)
        self.application.processEvents()
        self.assertTrue(nav.selector.isVisible())
        self.assertEqual(nav.selector.currentText(), "Speech")
        self.assertIs(dialog.focusWidget(), dialog.audio_source_policy)
        nav.selector.setFocus()
        QTest.keyClick(nav.selector, Qt.Key.Key_Down)
        self.assertTrue(dialog.volume_slider.isVisible())
        dialog.resize(wide, 600)
        self.application.processEvents()
        self.assertTrue(nav.tabs.isVisible())
        self.assertEqual(nav.tabs.tabText(nav.tabs.currentIndex()), "Playback")
        nav.select("Speech")
        self.assertEqual(dialog.audio_source_policy.currentIndex(), 1)
        self.assertEqual(dialog.settings_scroll.horizontalScrollBar().maximum(), 0)

    def test_capture_can_disable_anecdotes_without_resetting_scene_or_hint_preferences(
        self,
    ):
        settings = AppSettings(
            capture_mode="window",
            game_window_title="Reverse: 1999",
            speak_anecdote_hints=True,
        )
        dialog = SettingsDialog(
            settings,
            dialogue_region=DialogRegion(0, 0.7, 1, 0.3),
            story_region=DialogRegion(0, 0, 1, 1),
        )
        self.addCleanup(delete_dialog, dialog)
        dialog.navigation.select("Capture and OCR")
        self.assertTrue(dialog.read_map_content.isVisibleTo(dialog))
        self.assertEqual(dialog.read_map_content.text(), "Read map notes")
        self.assertIn("unvoiced conversations", dialog.read_map_content.toolTip())
        self.assertTrue(dialog.read_map_content.isChecked())
        dialog.read_map_content.click()
        self.assertFalse(dialog.settings().read_map_content)
        self.assertTrue(dialog.detect_anecdotes.isVisibleTo(dialog))
        self.assertTrue(dialog.detect_anecdotes.isChecked())
        self.assertIn("anecdote", dialog.area_summary.hint.text())
        dialog.detect_anecdotes.click()
        saved = dialog.settings()
        self.assertFalse(saved.detect_anecdotes)
        self.assertTrue(saved.discover_text_layouts)
        self.assertTrue(saved.speak_anecdote_hints)
        self.assertFalse(dialog.speak_anecdote_hints.isEnabled())
        self.assertNotIn("anecdote", dialog.area_summary.hint.text())
        self.assertIn("dialogue box is empty", dialog.area_summary.hint.text())
        dialog.read_map_content.click()
        self.assertIn("checks scene text before", dialog.area_summary.hint.text())
        self.assertNotIn("anecdote", dialog.auto_advance.toolTip())
        reopened = SettingsDialog(saved)
        self.addCleanup(delete_dialog, reopened)
        self.assertFalse(reopened.read_map_content.isChecked())
        self.assertFalse(reopened.detect_anecdotes.isChecked())
        reopened.detect_anecdotes.click()
        self.assertTrue(reopened.speak_anecdote_hints.isEnabled())
        self.assertTrue(reopened.speak_anecdote_hints.isChecked())
        self.assertTrue(reopened.settings().detect_anecdotes)

    def test_settings_playback_saves_anecdote_hints_independently(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                dialog = SettingsDialog(AppSettings(speak_anecdote_hints=enabled))
                self.addCleanup(delete_dialog, dialog)
                dialog.navigation.select("Playback and automation")
                self.assertTrue(dialog.speak_anecdote_hints.isVisibleTo(dialog))
                self.assertEqual(dialog.speak_anecdote_hints.isChecked(), enabled)
                dialog.speak_anecdote_hints.click()
                saved = dialog.settings()
                self.assertEqual(saved.speak_anecdote_hints, not enabled)
                self.assertEqual(
                    saved.auto_advance_enabled,
                    dialog.original_settings.auto_advance_enabled,
                )

    def test_settings_playback_keeps_volume_and_hidden_advance_delay(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="window",
                game_window_title="Story",
                output_volume_percent=64,
                auto_advance_enabled=False,
            )
        )
        self.addCleanup(delete_dialog, dialog)
        dialog.navigation.select("Playback and automation")
        self.assertEqual(dialog.volume_slider.value(), 64)
        dialog.volume_slider.setValue(73)
        self.assertEqual(dialog.output_volume.value(), 73)
        self.assertEqual(dialog.settings().output_volume_percent, 73)
        dialog.output_volume.setValue(39)
        self.assertEqual(dialog.volume_slider.value(), 39)
        self.assertFalse(dialog.speech_rate.isVisibleTo(dialog))
        self.assertFalse(dialog.auto_advance_key.isVisibleTo(dialog))
        dialog.auto_advance.setChecked(True)
        self.assertTrue(dialog.auto_advance_key.isVisibleTo(dialog))
        self.assertTrue(dialog.auto_advance_delay.isVisibleTo(dialog))
        dialog.auto_advance_delay.setValue(450)
        dialog.auto_advance.setChecked(False)
        self.assertFalse(dialog.auto_advance_delay.isVisibleTo(dialog))
        self.assertEqual(dialog.settings().auto_advance_delay_ms, 450)
        dialog.auto_advance.setChecked(True)
        self.assertEqual(dialog.auto_advance_delay.value(), 450)

    def test_settings_preview_tracks_saved_theme_on_cancel_failure_and_save(self):
        from vntts.theme import set_north_theme_mode

        app = self.application
        propagation = Qt.ApplicationAttribute.AA_UseStyleSheetPropagationInWidgetStyles
        self.addCleanup(app.setAttribute, propagation, app.testAttribute(propagation))
        self.addCleanup(QDir.setSearchPaths, "north", QDir.searchPaths("north"))
        self.addCleanup(app.setStyleSheet, app.styleSheet())
        self.addCleanup(app.setPalette, app.palette())
        self.addCleanup(
            set_north_theme_mode, app, app.property("northThemeMode") or "system"
        )
        original = AppSettings(theme_mode="dark")
        original.save(Path(os.environ["VNTTS_SETTINGS_FILE"]))
        tray = TrayApplication(
            app, original, controller_factory=Mock(return_value=Mock(settings=original))
        )
        self.assertLess(app.palette().window().color().lightness(), 128)
        for action in ("cancel", "failure", "save"):
            with self.subTest(action=action), ExitStack() as stack:
                dialog = tray._create_settings_dialog()
                dialog.navigation.select("Application behavior")
                self.assertEqual(dialog.theme_mode.currentData(), "dark")

                def preview():
                    dialog.theme_mode.setCurrentIndex(
                        dialog.theme_mode.findData("light")
                    )
                    self.assertGreater(app.palette().window().color().lightness(), 128)
                    self.assertEqual(tray.settings.theme_mode, "dark")
                    return (
                        QDialog.DialogCode.Rejected
                        if action == "cancel"
                        else QDialog.DialogCode.Accepted
                    )

                if action == "failure":
                    stack.enter_context(
                        patch.object(
                            tray,
                            "_save_settings_candidate",
                            side_effect=OSError("disk full"),
                        )
                    )
                with (
                    patch.object(dialog, "exec", side_effect=preview),
                    patch.object(tray, "_start_configuration_apply") as apply,
                ):
                    tray._edit_settings(dialog)
                expected = "light" if action == "save" else "dark"
                self.assertEqual(tray.settings.theme_mode, expected)
                self.assertEqual(
                    load_app_settings(
                        Path(os.environ["VNTTS_SETTINGS_FILE"])
                    ).theme_mode,
                    expected,
                )
                self.assertEqual(
                    app.palette().window().color().lightness() > 128, action == "save"
                )
                self.assertEqual(apply.called, action == "save")
                delete_dialog(dialog)

    def test_dialogs_never_show_controls_as_separate_windows(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("vntts.storage_ui.cleanup_pending", return_value=False))
        settings = AppSettings(speech_backend="pocket-tts", live_model_selected=True)
        stories = partial(
            OfflineAudioPreparationDialog,
            settings,
            discovery=lambda: ContentDiscovery(()),
            thread_pool=ManualThreadPool(),
        )
        for name, create in (
            ("storage", lambda: StorageDialog(root, thread_pool=ManualThreadPool())),
            (
                "empty rules",
                lambda: OCRCorrectionsDialog(
                    store=OCRCorrectionStore(root / "ocr.json")
                ),
            ),
            (
                "voice presets",
                lambda: GameNarratorDialog(
                    settings, use_offline_engine=False, thread_pool=ManualThreadPool()
                ),
            ),
            ("stories", stories),
            ("stories with chooser", lambda: stories(game_narrator_chooser=Mock())),
            (
                "reading setup",
                lambda: OnboardingWizard(
                    settings.with_live_model("coqui-xtts"),
                    reading_setup=True,
                    auto_discover_windows=False,
                ),
            ),
        ):
            with (
                self.subTest(dialog=name),
                observe_window_shows(self.application) as shown,
            ):
                dialog = create()
                try:
                    self.assertEqual(shown, [])
                    dialog.show()
                    self.assertEqual(shown, [dialog])
                finally:
                    delete_dialog(dialog)

    def test_settings_never_shows_controls_as_separate_windows(self):
        models = {"pocket-tts": ("Pocket TTS", None)}
        action = QAction("Load OpenMOSS")
        for live, offline, runtime in (
            ({}, {}, False),
            (models, {}, True),
            (models, models, True),
        ):
            with self.subTest(live=bool(live), offline=bool(offline), runtime=runtime):
                action.setVisible(runtime)
                with observe_window_shows(self.application) as shown:
                    with patch(
                        "vntts.model_download_ui.ModelSetup.ready_model_entries",
                        side_effect=[live, offline],
                    ):
                        dialog = SettingsDialog(
                            AppSettings(), moss_runtime_action=action
                        )
                    self.assertEqual(shown, [])
                    dialog.show()
                    self.assertEqual(shown, [dialog])
                    dialog.navigation.select("Speech")
                    self.assertEqual(
                        dialog.moss_runtime_button.isVisibleTo(dialog), runtime
                    )
                    self.assertEqual(
                        dialog.speech_backend.isVisibleTo(dialog), bool(live)
                    )
                    self.assertEqual(
                        dialog.offline_speech_backend.isVisibleTo(dialog), bool(offline)
                    )
                    self.assertEqual(shown, [dialog])
                delete_dialog(dialog)

    def test_settings_model_rows_follow_available_choices(self):
        dialog = SettingsDialog(AppSettings())
        self.addCleanup(delete_dialog, dialog)
        dialog.navigation.select("Speech")
        live = dialog.speech_backend
        offline = dialog.offline_speech_backend
        live.set_models({}, None)
        offline.set_models({}, None)
        self.assertTrue(dialog.add_model_button.isVisibleTo(dialog))
        self.assertEqual(dialog.missing_models.text(), "No speech models installed")
        self.assertFalse(live.isVisibleTo(dialog))
        self.assertFalse(offline.isVisibleTo(dialog))
        live.set_models({"pocket-tts": "Pocket TTS"}, "pocket-tts")
        self.assertTrue(live.isVisibleTo(dialog))
        self.assertEqual(dialog.missing_models.text(), "No preparation model")
        offline.set_models({"pocket-tts": "Pocket TTS"}, "pocket-tts")
        self.assertTrue(offline.isVisibleTo(dialog))
        self.assertFalse(dialog.add_model_button.isVisibleTo(dialog))
        self.assertFalse(dialog.model_options.isVisibleTo(dialog))

    def test_settings_model_pickers_stay_in_place_when_choices_change(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="screen",
                speech_backend="pocket-tts",
                live_model_selected=True,
                offline_speech_backend="pocket-tts",
            )
        )
        self.addCleanup(delete_dialog, dialog)
        dialog.navigation.select("Speech")
        dialog.show()
        live = dialog.speech_backend
        story = dialog.offline_speech_backend

        def picker_rects():
            self.application.processEvents()
            return tuple(
                QRect(picker.mapTo(dialog, picker.rect().topLeft()), picker.size())
                for picker in (live, story)
            )

        def select(picker, choice):
            picker.setCurrentIndex(picker.findData(choice))
            self.assertEqual(picker.currentData(), choice)
            self.assertEqual(picker_rects(), initial)

        for width, height in ((760, 600), (520, 460)):
            dialog.resize(width, height)
            initial = picker_rects()
            for picker in (story, live):
                with self.subTest(width=width, role=picker.accessibleName()):
                    select(picker, "moss-tts")
                    self.assertTrue(dialog.model_options.isVisible())
                    dialog.model_options.click()
                    self.assertEqual(picker_rects(), initial)
                    select(picker, "pocket-tts")
                    self.assertFalse(dialog.model_options.isVisible())

            select(story, "moss-tts")
            dialog.model_options.setChecked(True)
            select(live, "moss-tts")
            self.assertTrue(dialog.tts_model.isVisible())
            self.assertLess(story.geometry().bottom(), dialog.tts_model.y())
            select(story, "pocket-tts")
            select(live, "pocket-tts")

    def test_settings_section_headings_keep_visible_controls(self):
        dialog = SettingsDialog(AppSettings())
        self.addCleanup(delete_dialog, dialog)
        dialog.show()
        groups = {
            "Game": dialog.capture_mode,
            "Reading areas": dialog.area_summary,
            "Text recognition": dialog.ocr_language,
            "Speech models": dialog.speech_backend,
            "Audio routing": dialog.audio_source_policy,
            "Audio output": dialog.output_volume,
            "Auto advance": dialog.auto_advance,
            "Startup and reading": dialog.warm_up_voices,
            "Storage": dialog.data_folder,
        }
        headings = {
            label.text(): label
            for label in dialog.findChildren(QLabel)
            if label.property("heading")
        }
        self.assertEqual(headings.keys(), groups.keys())
        for expanded in (False, True):
            for button in (
                dialog.ocr_options,
                dialog.automation_options,
                dialog.model_options,
                dialog.content_files,
            ):
                button.setChecked(expanded)
            for section in dialog.settings_regions:
                dialog.navigation.select(section)
                for title, control in groups.items():
                    with self.subTest(expanded=expanded, section=section, group=title):
                        self.assertEqual(
                            headings[title].isVisibleTo(dialog),
                            control.isVisibleTo(dialog),
                        )

    def test_settings_section_switch_keeps_advanced_draft_and_scrolls_to_last_field(
        self,
    ):
        dialog = SettingsDialog(AppSettings())
        self.addCleanup(delete_dialog, dialog)
        dialog.resize(620, 500)
        dialog.show()
        dialog.navigation.select("Capture and OCR")
        dialog.ocr_options.setChecked(True)
        dialog.ocr_language.set_code("jpn")
        dialog.navigation.select("Speech")
        dialog.navigation.select("Capture and OCR")
        self.assertEqual(dialog.ocr_language.code(), "jpn")
        self.assertTrue(dialog.ocr_language.isVisibleTo(dialog))
        self.assertTrue(dialog.ocr_options.isChecked())
        dialog.ocr_options.setChecked(False)
        self.assertTrue(dialog.ocr_language.isVisibleTo(dialog))
        self.assertEqual(dialog.ocr_language.code(), "jpn")
        dialog.ocr_options.setChecked(True)
        dialog.navigation.select("Speech")
        self.assertFalse(dialog.content_files.isChecked())
        self.assertFalse(dialog.model_options.isChecked())
        dialog.content_files.setChecked(True)
        # A 500 px dialog may fit the form with the host's default font.
        dialog.resize(dialog.width(), dialog.minimumSizeHint().height())
        self.application.processEvents()
        self.assertTrue(dialog.generated_audio_manifest.isVisibleTo(dialog))
        scrollbar = dialog.settings_scroll.verticalScrollBar()
        self.assertGreater(scrollbar.maximum(), 0)
        scrollbar.setValue(scrollbar.maximum())
        self.application.processEvents()
        viewport = dialog.settings_scroll.viewport()
        self.assertTrue(
            viewport.rect().contains(
                dialog.generated_audio_manifest.mapTo(
                    viewport, dialog.generated_audio_manifest.rect().center()
                )
            )
        )
        self.assertTrue(dialog.save_button.isVisibleTo(dialog))

    def test_settings_paths_share_browse_and_accessibility_contract(self):
        dialog = SettingsDialog(AppSettings())
        fields_and_buttons = (
            (dialog.game_pack, dialog.game_pack_button),
            (dialog.voice_manifest, dialog.voice_manifest_button),
            (dialog.story_index, dialog.story_index_button),
            (dialog.live_sequence_plan, dialog.live_sequence_plan_button),
            (dialog.live_speaker_corpus, dialog.live_speaker_corpus_button),
            (
                dialog.generated_audio_manifest,
                dialog.generated_audio_manifest_button,
            ),
        )

        for field, button in fields_and_buttons:
            self.assertTrue(field.accessibleName())
            self.assertTrue(field.accessibleDescription())
            self.assertTrue(button.accessibleName())
            self.assertTrue(button.accessibleDescription())

        with TemporaryDirectory() as temporary_directory:
            selected = Path(temporary_directory) / "story.jsonl"
            selected.touch()
            with patch(
                "vntts.settings_ui.dialog.QFileDialog.getOpenFileName",
                return_value=(str(selected), ""),
            ):
                dialog.story_index_button.click()
            self.assertEqual(dialog.story_index.text(), str(selected))
        delete_dialog(dialog)

    def test_settings_inline_validation_lists_all_errors_and_focuses_first(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dialog = SettingsDialog(
                AppSettings(screenshot_directory=str(root)),
            )
            dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
            dialog.game_window.setCurrentText("")
            dialog.voice_manifest.setText(str(root / "missing-voices.json"))
            dialog.speech_backend.setCurrentIndex(
                dialog.speech_backend.findData("moss-tts")
            )
            dialog.show()
            self.application.processEvents()

            dialog.validate_and_accept()
            self.application.processEvents()

            self.assertNotEqual(dialog.result(), SettingsDialog.DialogCode.Accepted)
            self.assertIn("Voice manifest", dialog.validation_summary.toPlainText())
            self.assertIn("Capture source", dialog.validation_summary.toPlainText())
            self.assertEqual(dialog.navigation.current_section, "Capture and OCR")
            self.assertTrue(dialog.game_window.hasFocus())
            self.assertFalse(dialog.ocr_options.isChecked())
            self.assertFalse(dialog.content_files.isChecked())

            dialog.voice_manifest.clear()
            dialog.game_window.setCurrentText("Reverse: 1999")
            self.assertEqual(dialog.validation_summary.toPlainText(), "")
            self.assertTrue(dialog.validation_summary.isHidden())
            dialog.validate_and_accept()
            self.assertEqual(dialog.result(), SettingsDialog.DialogCode.Accepted)
            delete_dialog(dialog)

    def test_settings_defer_model_cards_until_needed_and_preserve_consent(self):
        from vntts.speech.ui.catalog import ModelCatalogPanel

        dialog = SettingsDialog(AppSettings(xtts_terms_accepted=True))
        self.addCleanup(delete_dialog, dialog)
        dialog.select_section("Speech")
        dialog.model_setup.models_changed.emit()
        self.assertTrue(dialog.settings().xtts_terms_accepted)
        self.assertIsNone(dialog.findChild(ModelCatalogPanel))
        dialog.select_section("Models")
        panel = dialog.findChild(ModelCatalogPanel)
        self.assertIsNotNone(panel)
        self.assertTrue(panel.xtts_terms.isChecked())
        panel.xtts_terms.setChecked(False)
        dialog.select_section("Speech")
        self.assertFalse(dialog.settings().xtts_terms_accepted)
        dialog.select_section("Models")
        self.assertIs(dialog.model_catalog, panel)
        self.assertEqual(panel.sort_choice.toolTip(), panel.sort_choice.currentText())

    def test_settings_xtts_consent_is_saved_and_validated_in_models(self):
        dialog = SettingsDialog(AppSettings(offline_speech_backend="coqui-xtts"))
        consent = dialog.model_catalog.xtts_terms
        self.assertEqual(
            [box for box in dialog.findChildren(QCheckBox) if "CPML" in box.text()],
            [consent],
        )
        dialog.show()
        dialog.save_button.click()
        self.application.processEvents()
        self.assertEqual(dialog.navigation.current_section, "Models")
        self.assertIs(dialog.focusWidget(), consent)
        viewport = dialog.settings_scroll.viewport()
        self.assertTrue(
            viewport.rect().contains(consent.mapTo(viewport, consent.rect().center()))
        )
        self.assertFalse(dialog.content_files.isChecked())
        consent.click()
        self.assertFalse(dialog.validation_errors())
        dialog.save_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        dialog.settings().save()
        reopened = SettingsDialog(load_app_settings())
        self.assertTrue(reopened.model_catalog.xtts_terms.isChecked())
        self.assertFalse(reopened.validation_errors())

    def test_settings_invalid_game_pack_stays_open_with_focused_inline_error(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            game_pack = root / "game-pack.json"
            game_pack.write_text("{}", encoding="utf-8")
            dialog = SettingsDialog(AppSettings(screenshot_directory=str(root)))
            pool = ManualThreadPool()
            dialog.pack_check.runner.thread_pool = pool
            dialog.game_pack.setText(str(game_pack))
            dialog.show()
            self.application.processEvents()

            dialog.validate_and_accept()
            pool.run_next()
            self.application.processEvents()

            self.assertNotEqual(dialog.result(), SettingsDialog.DialogCode.Accepted)
            self.assertIn("Game pack:", dialog.validation_summary.toPlainText())
            self.assertEqual(dialog.navigation.current_section, "Speech")
            self.assertTrue(dialog.content_files.isChecked())
            self.assertFalse(dialog.model_options.isChecked())
            self.assertTrue(dialog.game_pack.hasFocus())
            delete_dialog(dialog)

    def test_settings_rejects_manual_managed_paths_and_accepts_external_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            managed, *_ = write_synthetic_game_pack(
                root / "pregeneration" / "jobs" / "job"
            )
            external, *_ = write_synthetic_game_pack(root / "exported")
            with patch("vntts.settings.get_local_data_directory", return_value=root):
                dialog = SettingsDialog(
                    AppSettings(
                        screenshot_directory=str(root), live_sequence_mode="off"
                    )
                )
                pool = ManualThreadPool()
                dialog.pack_check.runner.thread_pool = pool
                for name in content_path_setting_names:
                    getattr(dialog, name).setText(str(managed))

                dialog.validate_and_accept()

                self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertFalse(dialog.pack_check.runner.active)
                errors = dialog.validation_errors()
                for name in content_path_setting_names:
                    self.assertTrue(
                        any(
                            widget is getattr(dialog, name)
                            and "managed in Stories" in message
                            for widget, message in errors
                        ),
                        name,
                    )
                    getattr(dialog, name).setText(str(external))
                self.assertNotIn(
                    "managed in Stories", dialog.validation_summary.toPlainText()
                )
                dialog.validate_and_accept()
                pool.run_next()
                self.application.processEvents()

                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.settings().game_pack, str(external))
                delete_dialog(dialog)

    def test_settings_unrelated_save_allows_untouched_managed_runtime_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            managed, *_ = write_synthetic_game_pack(
                root / "pregeneration" / "jobs" / "job"
            )
            settings = apply_game_pack(
                AppSettings(
                    screenshot_directory=str(root), live_speaker_corpus=str(managed)
                ),
                str(managed),
            )
            with patch("vntts.settings.get_local_data_directory", return_value=root):
                dialog = SettingsDialog(settings)
                pool = ManualThreadPool()
                dialog.pack_check.runner.thread_pool = pool
                dialog.output_volume.setValue(45)

                dialog.validate_and_accept()
                pool.run_next()
                self.application.processEvents()

                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.settings().game_pack, str(managed))
                self.assertEqual(dialog.settings().output_volume_percent, 45)
                delete_dialog(dialog)

    def test_settings_new_game_pack_owns_all_derived_paths(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            game_pack = root / "game-pack.json"
            voice_manifest = root / "pack-voices.json"
            story_index = root / "pack-story.jsonl"
            generated_audio = root / "pack-generated.json"
            for path in (game_pack, voice_manifest, story_index, generated_audio):
                path.touch()

            def apply(settings, path=None):
                self.assertEqual(path, str(game_pack))
                return settings.updated(
                    game_pack=str(game_pack),
                    voice_manifest=str(voice_manifest),
                    story_index=str(story_index),
                    live_sequence_plan=None,
                    live_sequence_mode="off",
                    generated_audio_manifest=str(generated_audio),
                )

            dialog = SettingsDialog(AppSettings(screenshot_directory=str(root)))
            pool = ManualThreadPool()
            dialog.pack_check.runner.thread_pool = pool
            dialog.voice_manifest.setText("hidden-stale-voices.json")
            dialog.story_index.setText("hidden-stale-story.jsonl")
            dialog.live_sequence_plan.setText("hidden-stale-sequence.json")
            dialog.generated_audio_manifest.setText("hidden-stale-generated.json")
            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack", side_effect=apply
            ) as apply_mock:
                dialog.game_pack.setText(str(game_pack))
                dialog.validate_and_accept()
                dialog.output_volume.setValue(45)
                pool.run_next()
                self.application.processEvents()
                saved = dialog.settings()

            self.assertEqual(apply_mock.call_count, 1)
            self.assertEqual(saved.output_volume_percent, 45)
            self.assertEqual(dialog.result(), SettingsDialog.DialogCode.Accepted)
            self.assertEqual(saved.voice_manifest, str(voice_manifest))
            self.assertEqual(saved.story_index, str(story_index))
            self.assertIsNone(saved.live_sequence_plan)
            self.assertEqual(saved.live_sequence_mode, "off")
            self.assertEqual(saved.generated_audio_manifest, str(generated_audio))
            delete_dialog(dialog)

    def test_settings_open_and_edits_do_not_preflight_configured_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack, manifest = root / "pack.json", root / "voices.json"
            pack.touch()
            manifest.touch()
            with (
                patch("vntts.settings_ui.game_pack.apply_game_pack") as apply,
                patch(
                    "vntts.settings_ui.dialog.find_default_voice_manifest"
                ) as discover,
            ):
                dialog = SettingsDialog(
                    AppSettings(
                        screenshot_directory=directory,
                        game_pack=str(pack),
                        voice_manifest=str(manifest),
                    ),
                )
                dialog.game_window.setCurrentText("Another window")
                dialog.ocr_language.set_code("jpn")
                self.assertFalse(dialog.pack_check.runner.active)
                apply.assert_not_called()
                discover.assert_not_called()
                delete_dialog(dialog)

    def test_settings_pack_check_keeps_ui_responsive_and_cancel_ignores_result(self):
        with TemporaryDirectory() as directory:
            pack = Path(directory) / "pack.json"
            pack.touch()
            dialog = SettingsDialog(AppSettings(screenshot_directory=directory))
            dialog.game_pack.setText(str(pack))
            pool = QThreadPool()
            self.addCleanup(pool.deleteLater)
            dialog.pack_check.runner.thread_pool = pool
            started, release = Event(), Event()
            threads, heartbeat = [], []

            def apply(settings, path=None):
                threads.append(get_ident())
                started.set()
                release.wait(3)
                return settings

            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack", side_effect=apply
            ):
                try:
                    dialog.validate_and_accept()
                    self.wait_until(started.is_set)
                    self.assertFalse(dialog.save_button.isEnabled())
                    self.assertIn(
                        "Checking game pack", dialog.validation_summary.toPlainText()
                    )
                    QTimer.singleShot(0, lambda: heartbeat.append(True))
                    self.wait_until(lambda: bool(heartbeat))
                    self.assertNotEqual(threads, [get_ident()])
                    self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                    dialog.reject()
                    self.assertFalse(dialog.pack_check.runner.active)
                finally:
                    release.set()
                    self.assertTrue(pool.waitForDone(3000))
                self.application.processEvents()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
            delete_dialog(dialog)

    def test_settings_pack_edit_discards_pending_result_and_validates_new_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "first.json", root / "second.json"
            first.touch()
            second.touch()
            dialog = SettingsDialog(AppSettings(screenshot_directory=directory))
            pool = ManualThreadPool()
            dialog.pack_check.runner.thread_pool = pool
            dialog.game_pack.setText(str(first))
            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack",
                side_effect=lambda settings, path=None: settings.updated(
                    story_index=str(root / "missing-story.jsonl")
                ),
            ) as apply:
                dialog.validate_and_accept()
                dialog.game_pack.setText(str(second))
                self.assertTrue(dialog.save_button.isEnabled())
                pool.run_next()
                self.application.processEvents()
                self.assertIsNone(dialog.pack_check.checked)
                self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                dialog.validate_and_accept()
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(apply.call_count, 2)
                self.assertEqual(apply.call_args.args[1], str(second))
                self.assertNotEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertIn("Story index", dialog.validation_summary.toPlainText())
            delete_dialog(dialog)

    def test_settings_pack_validation_can_retry_after_repair_without_path_change(self):
        with TemporaryDirectory() as directory:
            pack = Path(directory) / "pack.json"
            pack.touch()
            dialog = SettingsDialog(AppSettings(screenshot_directory=directory))
            pool = ManualThreadPool()
            dialog.pack_check.runner.thread_pool = pool
            dialog.game_pack.setText(str(pack))
            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack",
                side_effect=OSError("Unreadable pack"),
            ):
                dialog.validate_and_accept()
                pool.run_next()
                self.application.processEvents()
            self.assertIn("Unreadable pack", dialog.validation_summary.toPlainText())
            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack",
                side_effect=lambda settings, path=None: settings,
            ) as apply:
                dialog.validate_and_accept()
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                self.assertEqual(dialog.settings().game_pack, str(pack))
                apply.assert_called_once()
            delete_dialog(dialog)

    def test_settings_pack_resolves_sequence_fields_before_validating_them(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pack, plan, story = (
                root / name for name in ("pack.json", "plan.json", "story.jsonl")
            )
            for path in (pack, plan, story):
                path.touch()
            for has_plan in (True, False):
                with self.subTest(has_plan=has_plan):
                    dialog = SettingsDialog(AppSettings(screenshot_directory=directory))
                    pool = ManualThreadPool()
                    dialog.pack_check.runner.thread_pool = pool
                    dialog.game_pack.setText(str(pack))
                    dialog.live_sequence_mode.setCurrentIndex(
                        dialog.live_sequence_mode.findData("shadow")
                    )
                    self.assertEqual(dialog.live_sequence_plan.text(), "")
                    self.assertEqual(dialog.story_index.text(), "")
                    with patch(
                        "vntts.settings_ui.game_pack.apply_game_pack",
                        side_effect=lambda settings, path=None: settings.updated(
                            live_sequence_plan=str(plan) if has_plan else None,
                            story_index=str(story),
                            live_sequence_mode="shadow" if has_plan else "off",
                        ),
                    ):
                        dialog.validate_and_accept()
                        self.assertTrue(dialog.pack_check.runner.active)
                        pool.run_next()
                        self.application.processEvents()
                        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                        self.assertEqual(
                            dialog.settings().live_sequence_mode,
                            "shadow" if has_plan else "off",
                        )
                    delete_dialog(dialog)

    def test_settings_existing_pack_preserves_external_sequence_override(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            game_pack = root / "game-pack.json"
            external_sequence = root / "external-sequence.json"
            external_sequence.touch()

            def apply(settings, path=None):
                self.assertIsNone(path)
                return settings.updated(
                    voice_manifest=None,
                    story_index=None,
                    generated_audio_manifest=None,
                )

            original = AppSettings(
                screenshot_directory=str(root),
                game_pack=str(game_pack),
                live_sequence_plan=str(external_sequence),
                live_sequence_mode="shadow",
            )
            with patch(
                "vntts.settings_ui.game_pack.apply_game_pack", side_effect=apply
            ):
                dialog = SettingsDialog(original)
                saved = dialog.settings()

            self.assertEqual(saved.live_sequence_plan, str(external_sequence))
            self.assertEqual(saved.live_sequence_mode, "shadow")
            delete_dialog(dialog)

    def test_desktop_cleans_selected_audio_before_opening_reading_services(self):
        from vntts.app import _run_desktop
        from vntts.data_folder import desktop_storage_lock
        from vntts.storage import inspect_storage, schedule_cleanup

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve() / "data"
            cache = root / "audio-cache"
            cache.mkdir(parents=True)
            (cache / "saved.wav").write_bytes(b"speech")
            with (
                patch(
                    "vntts.application_directories.default_data_directory",
                    return_value=root,
                ),
                patch("vntts.data_folder.default_data_directory", return_value=root),
                patch("vntts.app.configure_application_error_log"),
                patch("vntts.audio.ui.devices.initialize_audio_device_monitor"),
                patch("vntts.app.QMessageBox.warning") as warning,
                patch("vntts.app.TrayApplication") as tray,
                desktop_storage_lock(),
            ):
                schedule_cleanup(inspect_storage(root), {"live"})
                tray.return_value.start.side_effect = lambda: self.assertFalse(
                    cache.exists()
                )
                _run_desktop(
                    Mock(), SimpleNamespace(timeline_journal=None), started_at=0
                )
                tray.return_value.start.assert_called_once()
                warning.assert_not_called()
                with patch("vntts.storage.inspect_storage") as scan:
                    _run_desktop(
                        Mock(), SimpleNamespace(timeline_journal=None), started_at=0
                    )
                    scan.assert_not_called()

    def test_settings_show_read_only_data_folder_with_move_action(self):
        with TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            with patch(
                "vntts.data_folder_ui.get_local_data_directory", return_value=directory
            ):
                dialog = SettingsDialog(AppSettings())
            self.assertEqual(dialog.data_folder.path.text(), str(directory))
            self.assertTrue(dialog.data_folder.path.isReadOnly())
            self.assertTrue(dialog.data_folder.path.accessibleDescription())
            self.assertTrue(dialog.data_folder.move_button.accessibleName())
            self.assertTrue(dialog.data_folder.move_button.accessibleDescription())
            self.assertFalse(hasattr(dialog, "screenshot_directory"))
            self.assertFalse(hasattr(dialog, "ocr_diagnostics_directory"))
            delete_dialog(dialog)

    def test_settings_data_folder_move_survives_cancel_and_can_be_undone(self):
        with TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "moved-data"
            pending = None

            def schedule(path):
                nonlocal pending
                pending = path

            def undo():
                nonlocal pending
                pending = None

            with (
                patch(
                    "vntts.data_folder_ui.get_pending_data_folder_move",
                    side_effect=lambda: pending,
                ),
                patch(
                    "vntts.data_folder_ui.request_data_folder_move",
                    side_effect=schedule,
                ) as request,
                patch(
                    "vntts.data_folder_ui.cancel_data_folder_move", side_effect=undo
                ) as cancel,
                patch(
                    "vntts.data_folder_ui.QFileDialog.getExistingDirectory",
                    return_value=str(destination),
                ),
            ):
                dialog = SettingsDialog(AppSettings())
                panel = dialog.data_folder
                original_path = panel.path.text()
                panel.move_button.click()
                request.assert_called_once_with(destination)
                self.assertIn(str(destination), panel.pending.text())
                self.assertFalse(panel.undo_button.isHidden())
                self.assertEqual(panel.path.text(), original_path)
                dialog.reject()
                delete_dialog(dialog)

                reopened = SettingsDialog(AppSettings())
                self.assertIn(str(destination), reopened.data_folder.pending.text())
                reopened.data_folder.undo_button.click()
                cancel.assert_called_once_with()
                self.assertTrue(reopened.data_folder.pending.isHidden())
                self.assertTrue(reopened.data_folder.undo_button.isHidden())
                delete_dialog(reopened)

    def test_settings_data_folder_invalid_destination_keeps_current_folder(self):
        with TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "not-empty"
            with (
                patch(
                    "vntts.data_folder_ui.get_pending_data_folder_move",
                    return_value=None,
                ),
                patch(
                    "vntts.data_folder_ui.request_data_folder_move",
                    side_effect=ValueError("Destination must be empty"),
                ),
                patch(
                    "vntts.data_folder_ui.QFileDialog.getExistingDirectory",
                    return_value=str(destination),
                ),
            ):
                dialog = SettingsDialog(AppSettings())
                panel = dialog.data_folder
                original_path = panel.path.text()
                panel.move_button.click()
                self.assertIn("Destination must be empty", panel.message.text())
                self.assertFalse(panel.message.isHidden())
                self.assertTrue(panel.pending.isHidden())
                self.assertTrue(panel.undo_button.isHidden())
                self.assertEqual(panel.path.text(), original_path)
                delete_dialog(dialog)

    def test_dashboard_speech_settings_focuses_live_engine_or_add_model(self):
        controller = Mock()
        original = AppSettings()
        tray = TrayApplication(
            self.application, original, controller_factory=Mock(return_value=controller)
        )
        create_dialog = tray._create_settings_dialog
        for installed in (True, False):
            with self.subTest(installed=installed):
                dialog = create_dialog()
                if not installed:
                    dialog.speech_backend.set_models({}, None)
                observed = {}

                def inspect_dialog():
                    observed["section"] = dialog.navigation.current_section
                    observed["focus"] = dialog.focusWidget()
                    observed["choice"] = dialog.speech_backend.currentData()
                    if not installed:
                        dialog.add_model_button.click()
                        observed["models_section"] = dialog.navigation.current_section
                    dialog.reject()

                expected_focus = (
                    dialog.speech_backend if installed else dialog.add_model_button
                )
                choice = dialog.speech_backend.currentData()
                with patch.object(tray, "_create_settings_dialog", return_value=dialog):
                    QTimer.singleShot(0, inspect_dialog)
                    tray.dashboard.speech_settings_requested.emit()
                self.assertEqual(observed["section"], "Speech")
                self.assertIs(observed["focus"], expected_focus)
                self.assertEqual(observed["choice"], choice)
                if not installed:
                    self.assertEqual(observed["models_section"], "Models")
                self.assertEqual(tray.settings, original)
                delete_dialog(dialog)
        controller.apply_settings.assert_not_called()
        tray.shutdown()

    def test_settings_distinguish_live_and_offline_engines(self):
        dialog = SettingsDialog(
            AppSettings(
                offline_speech_backend="moss-tts",
                offline_tts_model="moss-model.gguf",
            )
        )
        restart_labels = {
            label.text()
            for label in dialog.findChildren(QLabel)
            if label.text().endswith("(restart required)")
        }

        self.assertEqual(
            restart_labels,
            set(),
        )
        self.assertEqual(
            [
                dialog.speech_backend.itemData(i)
                for i in range(dialog.speech_backend.count())
            ],
            [
                dialog.offline_speech_backend.itemData(i)
                for i in range(dialog.offline_speech_backend.count())
            ],
        )
        self.assertEqual(dialog.speech_backend.currentData(), "pocket-tts")
        self.assertEqual(dialog.offline_speech_backend.currentData(), "moss-tts")
        self.assertEqual(dialog.settings().offline_speech_backend, "moss-tts")
        dialog.offline_speech_backend.setCurrentIndex(
            dialog.offline_speech_backend.findData("coqui-xtts")
        )
        self.assertEqual(dialog.offline_tts_model.text(), "")
        self.assertTrue(dialog.tts_language.isEnabled())
        dialog.tts_language.setText("ru")
        self.assertEqual(dialog.settings().tts_language, "ru")
        delete_dialog(dialog)

    def test_settings_fit_scaled_fonts_with_navigation_and_validation_visible(self):
        base_font = QApplication.font()
        base_size = base_font.pointSizeF() if base_font.pointSizeF() > 0 else 12.0
        fonts = []
        for scale in (1.0, 1.5, 2.0):
            font = QFont(base_font)
            font.setPointSizeF(base_size * scale)
            fonts.append(font)
        # Exercise wide labels even on hosts with compact default font metrics.
        large_font = QFont("Arial")
        large_font.setPixelSize(36)
        fonts.append(large_font)
        for font in fonts:
            with self.subTest(font=font.toString()):
                dialog = SettingsDialog(AppSettings())
                dialog.setFont(font)
                dialog.resize(520, 420)
                dialog.show()
                self.application.processEvents()

                self.assertTrue(dialog.navigation.isVisibleTo(dialog))
                self.assertTrue(dialog.validation_summary.isHidden())
                self.assertTrue(dialog.settings_scroll.isVisibleTo(dialog))
                self.assertTrue(dialog.save_button.isVisibleTo(dialog))

                dialog.navigation.select("Speech")
                dialog.resize(620, 500)
                self.application.processEvents()
                viewport = dialog.settings_scroll.viewport()
                caption = dialog.model_form.labelForField(dialog.speech_backend)
                self.assertGreater(caption.width(), 0)
                self.assertGreater(caption.height(), 0)
                self.assertTrue(
                    caption.textInteractionFlags()
                    & Qt.TextInteractionFlag.TextSelectableByKeyboard
                )
                self.assertEqual(
                    dialog.settings_scroll.horizontalScrollBar().maximum(), 0
                )
                policy = dialog.audio_source_policy
                metrics = policy.fontMetrics()
                self.assertGreaterEqual(
                    policy.width(),
                    min(
                        viewport.width(),
                        metrics.horizontalAdvance(policy.currentText())
                        + 2 * metrics.height(),
                    ),
                )
                self.assertTrue(
                    viewport.rect().contains(
                        dialog.speech_backend.mapTo(
                            viewport, dialog.speech_backend.rect().topRight()
                        )
                    )
                )

                delete_dialog(dialog)

    def test_settings_expose_output_volume_and_speech_rate(self):
        dialog = SettingsDialog(
            AppSettings(output_volume_percent=75, speech_rate_percent=110)
        )

        self.assertEqual(dialog.output_volume.value(), 75)
        self.assertEqual(dialog.speech_rate.value(), 110)
        dialog.output_volume.setValue(45)
        dialog.speech_rate.setValue(125)

        self.assertEqual(dialog.settings().output_volume_percent, 45)
        self.assertEqual(dialog.settings().speech_rate_percent, 125)
        delete_dialog(dialog)

    def test_settings_expose_guarded_auto_advance_controls(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=True,
                auto_advance_key="enter",
                auto_advance_delay_ms=600,
            )
        )

        self.assertTrue(dialog.auto_advance.isChecked())
        self.assertEqual(dialog.auto_advance.text(), "Auto advance after speech")
        self.assertEqual(dialog.auto_advance_key.currentData(), "enter")
        self.assertEqual(dialog.auto_advance_delay.value(), 600)
        dialog.auto_advance_key.setCurrentIndex(
            dialog.auto_advance_key.findData("right")
        )
        dialog.auto_advance_delay.setValue(250)

        self.assertEqual(dialog.auto_advance.text(), "Auto advance after speech")
        settings = dialog.settings()
        self.assertEqual(settings.auto_advance_key, "right")
        self.assertEqual(settings.auto_advance_delay_ms, 250)
        dialog.auto_advance.setChecked(False)
        self.assertIn("presses Right arrow", dialog.auto_advance.toolTip())
        self.assertIn("clicks the current text once", dialog.auto_advance.toolTip())
        delete_dialog(dialog)

    def test_settings_expose_default_fallback_role_announcements(self):
        dialog = SettingsDialog(AppSettings())

        self.assertEqual(
            dialog.speaker_announcement_mode.currentData(),
            "narrator-fallback-roles",
        )
        dialog.speaker_announcement_mode.setCurrentIndex(
            dialog.speaker_announcement_mode.findData("all-speakers")
        )

        self.assertTrue(dialog.settings().announce_speaker_changes)
        self.assertEqual(
            dialog.settings().speaker_announcement_mode,
            "all-speakers",
        )
        delete_dialog(dialog)

    def test_settings_control_startup_voice_warmup(self):
        dialog = SettingsDialog(AppSettings(warm_up_voices=True))

        dialog.warm_up_voices.setChecked(False)

        self.assertFalse(dialog.settings().warm_up_voices)
        delete_dialog(dialog)

    def test_settings_select_low_latency_speech_backend(self):
        dialog = SettingsDialog(AppSettings(speech_backend="chatterbox-nano"))

        self.assertEqual(dialog.speech_backend.currentData(), "chatterbox-nano")
        self.assertFalse(dialog.tts_model.isEnabled())
        self.assertFalse(dialog.tts_language.isEnabled())
        self.assertFalse(dialog.tts_profile.isEnabled())
        self.assertFalse(dialog.speech_rate.isEnabled())
        self.assertEqual(dialog.settings().speech_backend, "chatterbox-nano")
        delete_dialog(dialog)

    def loaded_pocket_controller(self):
        readiness = self.enterContext(pocket_model_readiness(False))
        voice_directory = self.enterContext(TemporaryDirectory())
        settings = AppSettings(
            speech_backend="pocket-tts",
            auto_advance_enabled=False,
            tts_profile="default",
            offline_tts_profile="default",
        )
        public_backend, cloning_backend = object(), object()
        controller = Mock(
            settings=settings,
            voice_library=VoiceLibrary(voice_directory),
            is_ready=True,
            is_live_running=False,
            is_one_shot_read_running=False,
            tts=public_backend,
        )
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.unresolved_live_speakers.return_value = ()
        operations = []

        def shutdown():
            operations.append("shutdown")
            controller.tts = None
            controller.is_ready = False

        def start():
            operations.append("start")
            controller.tts = cloning_backend if readiness() else public_backend
            controller.is_ready = True
            return True

        controller.shutdown.side_effect = shutdown
        controller.start.side_effect = start
        controller.apply_settings.side_effect = lambda selected, **_kwargs: (
            setattr(controller, "settings", selected) or True
        )
        return SimpleNamespace(
            readiness=readiness,
            settings=settings,
            controller=controller,
            public_backend=public_backend,
            cloning_backend=cloning_backend,
            operations=operations,
        )

    def test_prepared_pocket_model_reloads_loaded_reading_after_settings_close(self):
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                state = self.loaded_pocket_controller()
                readiness, settings, controller = (
                    state.readiness,
                    state.settings,
                    state.controller,
                )
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                pool = ManualThreadPool()
                tray.configuration_runner.thread_pool = pool
                dialog = tray._create_settings_dialog()
                self.addCleanup(delete_dialog, dialog)

                def prepare_and_close():
                    readiness.return_value = True
                    tray.model_setup.pocket_cloning_installed.emit("pocket-tts")
                    self.application.processEvents()
                    self.assertIs(controller.tts, state.public_backend)
                    self.assertFalse(pool.tasks)
                    if accepted:
                        dialog.accept()
                        return QDialog.DialogCode.Accepted
                    dialog.reject()
                    return QDialog.DialogCode.Rejected

                with (
                    patch.object(tray, "_create_settings_dialog", return_value=dialog),
                    patch.object(dialog, "exec", side_effect=prepare_and_close),
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        return_value=Path("settings.json"),
                    ),
                ):
                    tray.open_settings()
                    self.application.processEvents()
                    if accepted:
                        self.assertTrue(tray.lifecycle.busy)
                        pool.run_next()
                    self.wait_until(lambda: bool(pool.tasks))
                    self.assertTrue(tray.lifecycle.busy)
                    pool.run_next()
                    self.wait_until(lambda: not tray.lifecycle.busy)
                    self.application.processEvents()
                self.assertIs(controller.tts, state.cloning_backend)
                self.assertEqual(controller.settings, settings)
                self.assertEqual(state.operations, ["shutdown", "start"])
                self.assertFalse(pool.tasks)
                self.assertFalse(tray._pocket_model_reload_pending)
                tray.shutdown()

    def test_prepared_pocket_model_stops_reading_before_reloading(self):
        state = self.loaded_pocket_controller()
        readiness, settings, controller = (
            state.readiness,
            state.settings,
            state.controller,
        )
        controller.is_live_running = True
        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        tray.set_ready(True)
        stop_pool, reload_pool = ManualThreadPool(), ManualThreadPool()
        tray.live_stop_runner.thread_pool = stop_pool
        tray.configuration_runner.thread_pool = reload_pool
        readiness.return_value = True
        tray.model_setup.pocket_cloning_installed.emit("english_18m_2026-10")
        self.application.processEvents()
        self.assertFalse(stop_pool.tasks)
        self.assertFalse(tray._pocket_model_reload_pending)
        tray.model_setup.pocket_cloning_installed.emit("pocket-tts")
        self.wait_until(lambda: bool(stop_pool.tasks))
        self.assertFalse(reload_pool.tasks)
        controller.shutdown.assert_not_called()
        stop_pool.run_next()
        self.wait_until(lambda: bool(reload_pool.tasks))
        controller.emergency_stop.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        reload_pool.run_next()
        self.wait_until(lambda: not tray.lifecycle.busy)
        controller.shutdown.assert_called_once_with()
        controller.start.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        tray.shutdown()

    def test_pocket_setup_in_voice_editor_defers_reload_and_preserves_resume(self):
        state = self.loaded_pocket_controller()
        tray = TrayApplication(
            self.application,
            state.settings,
            controller_factory=Mock(return_value=state.controller),
        )
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.configuration_runner.thread_pool = pool
        dialog = Mock()
        session = tray.voice_editor.attach(
            dialog, initial=tray.settings, resume_live=True
        )
        state.readiness.return_value = True
        tray.model_setup.pocket_cloning_installed.emit("pocket-tts")
        self.application.processEvents()
        self.assertEqual(pool.tasks, [])
        self.assertTrue(session.resume_live)

        with (
            patch.object(tray.dashboard, "remove_narrator"),
            patch.object(tray, "toggle_live") as resume,
        ):
            self.finish_voice_editor(tray, QDialog.DialogCode.Rejected)
            resume.assert_not_called()
            pool.run_next()
            self.application.processEvents()
            resume.assert_called_once_with()
        self.assertIs(state.controller.tts, state.cloning_backend)
        tray.shutdown()

    def test_settings_model_catalog_and_speech_share_one_draft(self):
        from vntts.release_backends import POCKET_18M_MODEL

        original = AppSettings(
            offline_tts_model=POCKET_18M_MODEL, offline_speech_backend="pocket-tts"
        )
        with (
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            ),
            patch("vntts.model_download_ui.ModelSetup.download_backend") as download,
        ):
            dialog = SettingsDialog(original)
            self.addCleanup(delete_dialog, dialog)
            dialog.navigation.select("Models")
            panel = dialog.model_catalog
            live = panel._choices["Live reading", "pocket-tts", None]
            small = panel._choices["Live reading", POCKET_18M_MODEL, None]
            story = panel._choices["Story preparation", POCKET_18M_MODEL, None]
            self.assertTrue(live.isChecked())
            self.assertTrue(story.isChecked())
            small.click()
            self.assertFalse(live.isChecked())
            self.assertTrue(story.isChecked())
            self.assertEqual(dialog.settings().live_model_choice, POCKET_18M_MODEL)
            self.assertEqual(dialog.settings().offline_model_choice, POCKET_18M_MODEL)
            panel._choices["Story preparation", "pocket-tts", None].click()
            dialog.navigation.select("Speech")
            self.assertEqual(dialog.speech_backend.currentData(), POCKET_18M_MODEL)
            self.assertEqual(dialog.offline_speech_backend.currentData(), "pocket-tts")
            dialog.speech_backend.setCurrentIndex(
                dialog.speech_backend.findData("pocket-tts")
            )
            dialog.navigation.select("Models")
            self.assertTrue(live.isChecked())
            self.assertFalse(small.isChecked())
            self.assertFalse(story.isChecked())
            dialog.reject()
            self.assertEqual(dialog.original_settings, original)
            download.assert_not_called()

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    @patch("vntts.release_backends.sys", SimpleNamespace(platform="darwin"))
    @patch("platform.machine", lambda: "arm64")
    def test_settings_mlx_variants_switch_from_catalog_and_model_menus(self):
        from vntts.release_backends import FISH_4BIT_CHOICE, FISH_DRAMA_CHOICE
        from vntts.speech.backends.fish.model import DRAMA_REPO, MODEL_4BIT_REPO

        variants = {FISH_4BIT_CHOICE: MODEL_4BIT_REPO, FISH_DRAMA_CHOICE: DRAMA_REPO}
        for choice, model in variants.items():
            with self.subTest(choice=choice):
                self._check_fish_model_menus(
                    "fish-s2-pro", None, choice, model, *variants
                )

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin"))
    @patch("vntts.release_backends.sys", SimpleNamespace(platform="darwin"))
    @patch("platform.machine", lambda: "arm64")
    def test_settings_catalog_assigns_local_fish_copy_to_other_role(self):
        from vntts.release_backends import FISH_4BIT_CHOICE

        with patch(
            "vntts.speech.backends.fish.model.local_fish_bits",
            side_effect=lambda source: 4 if source == "local-fish" else None,
        ):
            dialog = SettingsDialog(
                AppSettings(
                    speech_backend="fish-s2-pro",
                    tts_model="local-fish",
                    offline_speech_backend="pocket-tts",
                )
            )
            self.addCleanup(delete_dialog, dialog)
            dialog.select_section("Models")
            panel = dialog.model_catalog
            panel._choices[panel.STORY, FISH_4BIT_CHOICE, None].click()
            self.assertEqual(dialog.settings().offline_tts_model, "local-fish")
            self.assertEqual(dialog.settings().tts_model, "local-fish")

    @patch("vntts.speech.runtime.platform.sys", SimpleNamespace(platform="win32"))
    @patch("vntts.release_backends.sys", SimpleNamespace(platform="win32"))
    @patch("platform.machine", lambda: "AMD64")
    def test_settings_gguf_variants_switch_from_catalog_and_model_menus(self):
        from vntts.speech.backends.fish.model import MODEL_GGUF, MODEL_GGUF_Q8

        self._check_fish_model_menus(
            MODEL_GGUF, MODEL_GGUF, MODEL_GGUF_Q8, MODEL_GGUF_Q8
        )

    def _check_fish_model_menus(
        self, first, first_model, second, second_model, *others
    ):
        ready = {first, second, *others}
        original = AppSettings(
            speech_backend="fish-s2-pro",
            offline_speech_backend="fish-s2-pro",
            live_model_selected=True,
        )
        with patch(
            "vntts.model_download_ui.ModelSetup.is_ready_for_use",
            side_effect=lambda backend, **kwargs: backend in ready,
        ):
            dialog = SettingsDialog(original)
            self.addCleanup(delete_dialog, dialog)
            choices = dialog.model_catalog._choices
            self.assertEqual(
                {
                    choice
                    for role, choice, _ in choices
                    if role == "Live reading" and choice.startswith("fish-")
                },
                ready,
            )
            choices["Live reading", second, None].click()
            self.assertEqual(dialog.speech_backend.currentData(), second)
            self.assertEqual(dialog.settings().effective_tts_model, second_model)
            self.assertEqual(dialog.settings().offline_model_choice, first)
            dialog.navigation.select("Speech")
            dialog.offline_speech_backend.setCurrentIndex(
                dialog.offline_speech_backend.findData(second)
            )
            dialog.speech_backend.setCurrentIndex(dialog.speech_backend.findData(first))
            selected = dialog.settings()
            self.assertEqual(selected.speech_backend, "fish-s2-pro")
            self.assertEqual(selected.effective_tts_model, first_model)
            self.assertEqual(selected.offline_speech_backend, "fish-s2-pro")
            self.assertEqual(selected.offline_tts_model, second_model)
            dialog.navigation.select("Models")
            self.assertTrue(choices["Live reading", first, None].isChecked())
            self.assertTrue(choices["Story preparation", second, None].isChecked())
            choices["Story preparation", first, None].click()
            self.assertEqual(dialog.settings().offline_tts_model, first_model)
            self.assertEqual(dialog.settings().effective_tts_model, first_model)

    def test_settings_catalog_reveals_new_model_without_switching_saved_choice(self):
        from vntts.release_backends import POCKET_18M_MODEL

        with (
            patch(
                "vntts.speech.catalog.packaged_speech_backend_available",
                return_value=True,
            ),
            patch(
                "vntts.model_download_ui.ModelSetup.is_ready_for_use",
                side_effect=lambda backend, **kw: (
                    backend == "pocket-tts" and kw.get("model_name") is None
                ),
            ) as ready,
        ):
            dialog = SettingsDialog(AppSettings())
            self.addCleanup(delete_dialog, dialog)
            dialog.navigation.select("Models")
            dialog.resize(510, 430)
            dialog.show()
            self.application.processEvents()
            scroll = dialog.settings_scroll
            bar = scroll.verticalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            bar.setValue(bar.maximum())
            ready.side_effect = lambda backend, **kw: backend == "pocket-tts"
            dialog.model_setup.models_changed.emit()
            for _ in range(3):
                self.application.processEvents()
            button = dialog.model_catalog._choices[
                "Live reading", POCKET_18M_MODEL, None
            ]
            self.assertTrue(button.isVisible())
            viewport = scroll.viewport()
            self.assertTrue(
                viewport.rect().contains(button.mapTo(viewport, button.rect().center()))
            )
            self.assertFalse(button.isChecked())
            self.assertEqual(dialog.settings().live_model_choice, "pocket-tts")
            self.assertEqual(dialog.settings().offline_model_choice, "pocket-tts")

    def test_settings_catalog_distinguishes_two_installed_models_of_one_engine(self):
        from vntts.speech.catalog import DEFAULT_XTTS

        for live_model, story_model in (
            ("live-xtts", "story-xtts"),
            (None, "story-xtts"),
            ("live-xtts", None),
        ):
            original = AppSettings(
                speech_backend="coqui-xtts",
                tts_model=live_model,
                offline_speech_backend="coqui-xtts",
                offline_tts_model=story_model,
                xtts_terms_accepted=True,
            )
            with (
                self.subTest(live=live_model, story=story_model),
                patch(
                    "vntts.speech.catalog.packaged_speech_backend_available",
                    return_value=True,
                ),
            ):
                dialog = SettingsDialog(original)
                self.addCleanup(delete_dialog, dialog)
                dialog.navigation.select("Models")
                choices = dialog.model_catalog._choices
                live, story = live_model or DEFAULT_XTTS, story_model or DEFAULT_XTTS
                self.assertTrue(choices["Live reading", "coqui-xtts", live].isChecked())
                self.assertTrue(
                    choices["Story preparation", "coqui-xtts", story].isChecked()
                )
                choices["Story preparation", "coqui-xtts", live].click()
                choices["Live reading", "coqui-xtts", story].click()
                self.assertEqual(dialog.settings().tts_model, story)
                self.assertEqual(dialog.settings().offline_tts_model, live)

    def test_settings_select_both_pocket_variants_independently_and_retain_missing_choice(
        self,
    ):
        small = "english_18m_2026-10"
        ready = {"pocket-tts", small, "moss-tts"}
        with patch(
            "vntts.model_download_ui.ModelSetup.is_ready_for_use",
            side_effect=lambda backend, **kwargs: backend in ready,
        ):
            original = AppSettings(
                speech_backend="pocket-tts",
                live_model_selected=True,
                offline_speech_backend="moss-tts",
                offline_tts_model="custom-moss.gguf",
                offline_tts_profile="natural",
            )
            dialog = SettingsDialog(original)
            dialog.output_volume.setValue(37)
            dialog.speech_backend.setCurrentIndex(dialog.speech_backend.findData(small))
            selected = read_draft(dialog)
            self.assertEqual(selected.tts_model, small)
            self.assertEqual(selected.speech_backend, "pocket-tts")
            self.assertEqual(selected.offline_tts_model, "custom-moss.gguf")
            self.assertEqual(selected.offline_tts_profile, "natural")
            dialog.offline_speech_backend.setCurrentIndex(
                dialog.offline_speech_backend.findData(small)
            )
            self.assertEqual(read_draft(dialog).offline_tts_model, small)
            dialog.speech_backend.setCurrentIndex(
                dialog.speech_backend.findData("pocket-tts")
            )
            switched = read_draft(dialog)
            self.assertIsNone(switched.tts_model)
            self.assertEqual(switched.offline_tts_model, small)
            self.assertEqual(switched.output_volume_percent, 37)
            ready.remove(small)
            dialog.model_setup.models_changed.emit()
            self.assertEqual(dialog.offline_speech_backend.currentIndex(), -1)
            self.assertEqual(read_draft(dialog).offline_tts_model, small)
            self.assertEqual(dialog.speech_backend.currentData(), "pocket-tts")
            ready.add(small)
            dialog.model_setup.models_changed.emit()
            self.assertEqual(dialog.offline_speech_backend.currentData(), small)
            dialog.offline_speech_backend.setCurrentIndex(
                dialog.offline_speech_backend.findData("pocket-tts")
            )
            self.assertIsNone(read_draft(dialog).offline_tts_model)
            delete_dialog(dialog)

    def test_settings_offer_default_streaming_backend(self):
        dialog = SettingsDialog(AppSettings(speech_backend="pocket-tts"))
        dialog.navigation.select("Speech")

        self.assertEqual(dialog.speech_backend.currentData(), "pocket-tts")
        self.assertEqual(dialog.speech_backend.currentText(), "Pocket TTS")
        self.assertFalse(dialog.speech_rate.isEnabled())
        self.assertFalse(hasattr(dialog, "pocket_setup"))
        self.assertFalse(hasattr(dialog, "pocket_terms_label"))
        delete_dialog(dialog)

    def test_settings_offer_prepared_audio_first_and_persist_live_only(self):
        dialog = SettingsDialog(AppSettings())
        combo = dialog.audio_source_policy
        self.assertEqual(
            [combo.itemText(i) for i in range(combo.count())],
            ["Prepared audio, then live TTS", "Live TTS only"],
        )
        self.assertEqual(combo.currentIndex(), 0)
        self.assertEqual(dialog.settings().audio_source_policy, "prefer-generated")
        combo.setCurrentIndex(1)
        saved = dialog.settings()
        self.assertEqual(saved.audio_source_policy, "live-tts-only")
        delete_dialog(dialog)
        restored = SettingsDialog(saved)
        self.assertEqual(restored.audio_source_policy.currentIndex(), 1)
        delete_dialog(restored)

    def test_settings_preserve_explicit_live_speaker_corpus(self):
        dialog = SettingsDialog(
            AppSettings(live_speaker_corpus="session-speakers.json")
        )

        self.assertEqual(dialog.live_speaker_corpus.text(), "session-speakers.json")
        self.assertEqual(
            dialog.settings().live_speaker_corpus,
            "session-speakers.json",
        )
        delete_dialog(dialog)

    def test_settings_sequence_shadow_requires_plan_and_story_index(self):
        dialog = SettingsDialog(AppSettings(live_sequence_mode="shadow"))

        errors = tuple(message for _widget, message in dialog.validation_errors())

        self.assertTrue(any("live sequence plan" in message for message in errors))
        self.assertTrue(any("Story index" in message for message in errors))
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story = root / "story.jsonl"
            plan = root / "live-sequence.json"
            story.touch()
            plan.touch()
            dialog.story_index.setText(str(story))
            dialog.live_sequence_plan.setText(str(plan))

            self.assertFalse(dialog.validation_errors())
            settings = dialog.settings()

        self.assertEqual(settings.live_sequence_mode, "shadow")
        self.assertEqual(settings.live_sequence_plan, str(plan))
        delete_dialog(dialog)

    def test_sequence_audio_manual_disables_auto_advance_controls(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                live_sequence_mode="audio-manual",
                auto_advance_enabled=True,
            )
        )

        self.assertEqual(dialog.live_sequence_mode.currentData(), "audio-manual")
        self.assertFalse(dialog.auto_advance.isEnabled())
        self.assertTrue(dialog.auto_advance.isChecked())
        self.assertFalse(dialog.auto_advance_key.isEnabled())
        self.assertFalse(dialog.auto_advance_delay.isEnabled())
        self.assertIn("never sends advance keys", dialog.auto_advance.toolTip())
        self.assertFalse(dialog.auto_advance_reason.isHidden())
        self.assertIn("never sends advance keys", dialog.auto_advance_reason.text())
        self.assertTrue(dialog.settings().auto_advance_enabled)
        self.assertIn("Saved preference: on", dialog.auto_advance_reason.text())
        delete_dialog(dialog)

    def test_sequence_audio_auto_keeps_guarded_auto_advance_opt_in(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                live_sequence_mode="audio-auto",
                auto_advance_enabled=False,
            )
        )

        self.assertEqual(dialog.live_sequence_mode.currentData(), "audio-auto")
        self.assertTrue(dialog.auto_advance.isEnabled())
        self.assertFalse(dialog.auto_advance.isChecked())
        self.assertFalse(dialog.auto_advance_key.isEnabled())
        self.assertIn("retry once", dialog.auto_advance.toolTip())
        dialog.auto_advance.setChecked(True)
        self.assertTrue(dialog.auto_advance_key.isEnabled())
        self.assertTrue(dialog.auto_advance_delay.isEnabled())
        delete_dialog(dialog)

    def test_new_install_settings_use_ocr_with_automatic_prepared_audio(self):
        dialog = SettingsDialog(
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
            )
        )

        self.assertEqual(dialog.live_sequence_mode.currentData(), "off")
        self.assertEqual(dialog.audio_source_policy.currentData(), "prefer-generated")
        self.assertTrue(dialog.auto_advance.isChecked())
        self.assertFalse(dialog.validation_errors())
        delete_dialog(dialog)

    def test_screen_capture_disables_auto_advance(self):
        dialog = SettingsDialog(
            AppSettings(capture_mode="screen", auto_advance_enabled=True)
        )

        self.assertFalse(dialog.auto_advance.isEnabled())
        self.assertTrue(dialog.auto_advance.isChecked())
        self.assertIn("selected game window", dialog.auto_advance.toolTip())
        self.assertFalse(dialog.auto_advance_reason.isHidden())
        self.assertIn("selected game window", dialog.auto_advance_reason.text())
        self.assertTrue(dialog.settings().auto_advance_enabled)
        dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
        self.assertTrue(dialog.auto_advance.isChecked())
        self.assertTrue(dialog.auto_advance.isEnabled())
        self.assertTrue(dialog.auto_advance_key.isEnabled())
        delete_dialog(dialog)

    def test_settings_can_change_and_save_engines_without_assigned_voices(self):
        from vntts.release_backends import SPEECH_BACKEND_LABELS

        for live_backend, offline_backend in (
            ("moss-tts", "pocket-tts"),
            ("qwen-tts", "pocket-tts"),
            ("pocket-tts", "moss-tts"),
            ("pocket-tts", "qwen-tts"),
            ("coqui-xtts", "pocket-tts"),
        ):
            # The host catalogue can omit Qwen. Exercise both roles with the
            # selected engines installed and no voice references configured.
            installed = {
                backend: (SPEECH_BACKEND_LABELS[backend], None)
                for backend in (live_backend, offline_backend)
            }
            with (
                self.subTest(live=live_backend, offline=offline_backend),
                patch(
                    "vntts.model_download_ui.ModelSetup.ready_model_entries",
                    return_value=installed,
                ),
            ):
                dialog = SettingsDialog(AppSettings(xtts_terms_accepted=True))
                dialog.speech_backend.setCurrentIndex(
                    dialog.speech_backend.findData(live_backend)
                )
                dialog.offline_speech_backend.setCurrentIndex(
                    dialog.offline_speech_backend.findData(offline_backend)
                )
                self.assertEqual(dialog.speech_backend.currentData(), live_backend)
                self.assertEqual(
                    dialog.offline_speech_backend.currentData(), offline_backend
                )
                self.assertEqual(dialog.validation_errors(), ())
                dialog.save_button.click()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                saved = dialog.settings()
                self.assertEqual(saved.speech_backend, live_backend)
                self.assertEqual(saved.offline_speech_backend, offline_backend)
                self.assertIsNone(saved.tts_speaker)
                self.assertIsNone(saved.tts_speaker_wav)
                self.assertIsNone(saved.narrator_speaker)
                for name in (
                    "narrator_voice",
                    "choose_narrator_button",
                    "advanced_narrator",
                    "narrator_reference",
                    "narrator_speaker",
                ):
                    self.assertFalse(hasattr(dialog, name))
                delete_dialog(dialog)

    def test_settings_save_preserves_persisted_voice_fields(self):
        original = AppSettings(
            speech_backend="moss-tts",
            tts_speaker="saved-speaker",
            tts_speaker_wav="missing-reference.wav",
            narrator_speaker="Saved narrator",
            force_live_narrator=True,
        )
        dialog = SettingsDialog(original)
        dialog.speech_backend.setCurrentIndex(
            dialog.speech_backend.findData("pocket-tts")
        )
        dialog.output_volume.setValue(37)
        self.assertEqual(dialog.validation_errors(), ())
        dialog.save_button.click()
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        saved = dialog.settings()
        path = Path(os.environ["VNTTS_SETTINGS_FILE"])
        saved.save(path)
        persisted = load_app_settings(path, environment={})
        self.assertEqual(persisted.speech_backend, "pocket-tts")
        self.assertEqual(persisted.output_volume_percent, 37)
        for name in (
            "tts_speaker",
            "tts_speaker_wav",
            "narrator_speaker",
            "force_live_narrator",
        ):
            self.assertEqual(getattr(persisted, name), getattr(original, name))
        delete_dialog(dialog)

    def test_settings_save_and_cancel_preserve_external_voice_selections(self):
        with TemporaryDirectory() as directory:
            library = VoiceLibrary(Path(directory) / "voices")
            library.select("Narrator", route="voice", source_id="preset:alba")
            library.select("Aderyn", route="narrator")
            for save in (False, True):
                with (
                    self.subTest(save=save),
                    patch(
                        "vntts.voices.application_voice_library", return_value=library
                    ) as load_library,
                ):
                    dialog = SettingsDialog(AppSettings())
                    peer = VoiceLibrary(library.path)
                    peer.select("Narrator", route="voice", source_id="preset:marius")
                    dialog.output_volume.setValue(37)
                    self.assertEqual(dialog.validation_errors(), ())
                    if save:
                        dialog.save_button.click()
                        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                    else:
                        dialog.reject()
                    delete_dialog(dialog)
                    load_library.assert_not_called()
                    self.assertEqual(
                        library.binding("Narrator").source_id, "preset:marius"
                    )
                    self.assertEqual(library.binding("Aderyn").route, "narrator")

    def test_settings_allow_offline_moss_language_and_explicit_speed_reset(self):
        dialog = SettingsDialog(
            AppSettings(
                speech_backend="pocket-tts",
                offline_speech_backend="moss-tts",
                speech_rate_percent=125,
            )
        )
        dialog.navigation.select("Speech")
        self.assertTrue(dialog.offline_tts_model.isHidden())
        dialog.model_options.setChecked(True)
        self.assertFalse(dialog.offline_tts_model.isHidden())
        self.assertTrue(dialog.tts_language.isEnabled())
        dialog.tts_language.setText("ru")
        self.assertEqual(dialog.settings().tts_language, "ru")
        dialog.navigation.select("Playback and automation")
        self.assertFalse(dialog.speech_rate.isEnabled())
        self.assertEqual(dialog.settings().speech_rate_percent, 125)
        self.assertTrue(dialog.reset_speech_rate.isEnabled())
        self.assertFalse(dialog.speech_rate_notice.isHidden())
        self.assertIn("normal speed", dialog.speech_rate_notice.text())
        dialog.reset_speech_rate.click()
        self.assertEqual(dialog.settings().speech_rate_percent, 100)
        self.assertFalse(dialog.reset_speech_rate.isEnabled())
        self.assertTrue(dialog.speech_rate_notice.isHidden())
        dialog.navigation.select("Application behavior")
        self.assertFalse(dialog.model_options.isVisibleTo(dialog))
        dialog.navigation.select("Speech")
        self.assertTrue(dialog.model_options.isChecked())
        self.assertFalse(dialog.offline_tts_model.isHidden())
        delete_dialog(dialog)

    def test_settings_application_options_fit_real_enlarged_text(self):
        original_font = self.application.font()
        font = QFont(original_font)
        font.setPointSize(22)
        self.application.setFont(font)
        self.addCleanup(self.application.setFont, original_font)
        for platform in ("darwin", "win32", "linux"):
            with (
                self.subTest(platform=platform),
                patch("vntts.settings_ui.dialog.sys", platform=platform),
            ):
                dialog = SettingsDialog(AppSettings())
                dialog.resize(620, 500)
                dialog.navigation.select("Application behavior")
                dialog.show()
                self.application.processEvents()
                viewport = dialog.settings_scroll.viewport()
                controls = [
                    dialog.theme_mode,
                    dialog.warm_up_voices,
                    dialog.keep_running_on_close,
                ]
                self.assertEqual(
                    dialog.launch_at_login.isVisible(), platform == "darwin"
                )
                if platform == "darwin":
                    controls.append(dialog.launch_at_login)
                for control in controls:
                    self.assertTrue(control.isVisible())
                    self.assertEqual(control.font().pointSize(), 22)
                    bounds = QRect(
                        control.mapTo(viewport, control.rect().topLeft()),
                        control.size(),
                    )
                    self.assertTrue(viewport.rect().contains(bounds), bounds)
                self.assertEqual(dialog.width(), 620)
                self.assertTrue(dialog.save_button.isVisibleTo(dialog))
                delete_dialog(dialog)

    def test_settings_advanced_paths_use_full_row_with_enlarged_text(self):
        original_font = self.application.font()
        font = QFont(original_font)
        font.setPointSize(22)
        self.application.setFont(font)
        self.addCleanup(self.application.setFont, original_font)
        dialog = SettingsDialog(AppSettings())
        dialog.resize(620, 500)
        dialog.navigation.select("Speech")
        dialog.content_files.setChecked(True)
        dialog.show()
        for _ in range(3):
            self.application.processEvents()
        for field in (dialog.live_speaker_corpus, dialog.generated_audio_manifest):
            field.setFocus()
            dialog.settings_scroll.ensureWidgetVisible(field)
            self.application.processEvents()
            self.assertGreater(field.width(), 350)
            label = next(
                label for label in dialog.findChildren(QLabel) if label.buddy() is field
            )
            self.assertLess(
                label.mapTo(dialog, label.rect().bottomLeft()).y(),
                field.mapTo(dialog, field.rect().topLeft()).y(),
            )
            self.assertTrue(dialog.save_button.isVisibleTo(dialog))
        delete_dialog(dialog)

    def test_settings_missing_game_pack_has_concise_recovery(self):
        dialog = SettingsDialog(AppSettings())
        missing = "/missing/" + "a long directory/" * 20 + "<b>pack</b>.json"
        dialog.game_pack.setText(missing)
        dialog.save_button.click()
        self.assertEqual(
            dialog.validation_summary.toPlainText(),
            "Check these settings before saving:\n- Game pack: the selected file does not exist.",
        )
        self.assertEqual(dialog.game_pack.text(), missing)
        self.assertTrue(dialog.content_files.isChecked())
        self.assertEqual(dialog.navigation.current_section, "Speech")
        delete_dialog(dialog)

    def test_settings_malformed_pack_shows_parse_location_without_repeating_path(self):
        with TemporaryDirectory() as directory:
            pack = Path(directory) / "Northern-Library-long-game-pack-name.json"
            pack.write_text("{", encoding="utf-8")
            dialog = SettingsDialog(AppSettings())
            pool = ManualThreadPool()
            dialog.pack_check.runner.thread_pool = pool
            dialog.game_pack.setText(str(pack))
            dialog.save_button.click()
            pool.run_next()
            self.application.processEvents()
            self.assertEqual(
                dialog.validation_summary.toPlainText(),
                "Check these settings before saving:\n- Game pack: invalid JSON "
                "at line 1, column 2. Choose a valid game pack.",
            )
            self.assertEqual(dialog.game_pack.text(), str(pack))
            delete_dialog(dialog)

    def test_settings_long_errors_leave_fields_and_footer_reachable(self):
        dialog = SettingsDialog(AppSettings())
        font = QFont(dialog.font())
        font.setPointSize(22)
        dialog.setFont(font)
        dialog.resize(620, 500)
        dialog.show()
        message = (
            "<b>Literal source</b> "
            + "A long recovery explanation. " * 60
            + "END OF ERROR"
        )
        with patch.object(
            dialog, "validation_errors", return_value=((dialog.game_pack, message),)
        ):
            dialog.validate_and_accept()
            for _ in range(4):
                self.application.processEvents()
            self.assertEqual(dialog.size().height(), 500)
            self.assertTrue(dialog.game_pack.hasFocus())
            self.assertTrue(dialog.save_button.isVisibleTo(dialog))
            self.assertGreater(dialog.settings_scroll.viewport().height(), 150)
            viewport = dialog.settings_scroll.viewport()
            field = dialog.game_pack
            self.assertTrue(
                viewport.rect().contains(field.mapTo(viewport, field.rect().topLeft()))
            )
            self.assertTrue(
                viewport.rect().contains(
                    field.mapTo(viewport, field.rect().bottomRight())
                )
            )
            summary = dialog.validation_summary
            self.assertGreater(summary.verticalScrollBar().maximum(), 0)
            summary.setFocus()
            summary.selectAll()
            summary.copy()
            self.assertIn(message, self.application.clipboard().text())
            summary.verticalScrollBar().setValue(summary.verticalScrollBar().maximum())
            dialog.update_validation_summary()
            self.assertEqual(
                summary.verticalScrollBar().value(),
                summary.verticalScrollBar().maximum(),
            )
            QTest.keyClick(summary, Qt.Key.Key_Tab)
            self.assertFalse(summary.hasFocus())
        delete_dialog(dialog)

    def test_settings_offer_moss_with_model_language_and_profile(self):
        dialog = SettingsDialog(
            AppSettings(
                speech_backend="moss-tts",
                tts_speaker_wav="matilda.wav",
            )
        )

        self.assertEqual(dialog.speech_backend.currentData(), "moss-tts")
        self.assertTrue(dialog.tts_model.isEnabled())
        self.assertTrue(dialog.tts_language.isEnabled())
        self.assertTrue(dialog.tts_profile.isEnabled())
        self.assertIn("MOSS-TTS-Local-Transformer", dialog.tts_model.text())
        self.assertFalse(dialog.speech_rate.isEnabled())
        self.assertEqual(dialog.settings().tts_speaker_wav, "matilda.wav")
        delete_dialog(dialog)

    def test_settings_switch_default_model_between_xtts_and_moss(self):
        dialog = SettingsDialog(
            AppSettings(
                speech_backend="coqui-xtts",
                tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
            )
        )

        dialog.speech_backend.setCurrentIndex(
            dialog.speech_backend.findData("moss-tts")
        )
        self.assertIn("MOSS-TTS-Local-Transformer", dialog.tts_model.text())
        dialog.speech_backend.setCurrentIndex(
            dialog.speech_backend.findData("coqui-xtts")
        )
        self.assertEqual(
            dialog.tts_model.text(),
            "tts_models/multilingual/multi-dataset/xtts_v2",
        )
        delete_dialog(dialog)

    def test_settings_control_macos_launch_at_login(self):
        dialog = SettingsDialog(AppSettings(launch_at_login=True))

        self.assertTrue(dialog.launch_at_login.isChecked())
        dialog.launch_at_login.setChecked(False)

        self.assertFalse(dialog.settings().launch_at_login)
        delete_dialog(dialog)

    def test_macos_settings_edit_shortcuts_without_permanent_notice(self):
        with patch("vntts.app.sys.platform", "darwin"):
            dialog = SettingsDialog(AppSettings())

        form = dialog.settings_regions["Keyboard shortcuts"].layout()
        self.assertEqual(
            form.labelForField(dialog.read_hotkey).text(), "Read current line"
        )
        self.assertEqual(form.labelForField(dialog.live_hotkey).text(), "Start / stop")
        self.assertEqual(form.rowCount(), 2)
        self.assertTrue(
            all(recorder.isEnabled() for recorder in dialog.hotkey_recorders)
        )
        dialog.read_hotkey.set_hotkey("<cmd>+<shift>+r")
        dialog.live_hotkey.set_hotkey("<cmd>+<shift>+l")
        self.assertEqual(dialog.settings().read_hotkey, "<cmd>+<shift>+r")
        self.assertEqual(dialog.settings().live_hotkey, "<cmd>+<shift>+l")
        delete_dialog(dialog)

    def test_settings_field_labels_stay_on_one_line_and_align_left(self):
        dialog = SettingsDialog(AppSettings())
        for button in (
            dialog.ocr_options,
            dialog.automation_options,
            dialog.model_options,
            dialog.content_files,
        ):
            button.setChecked(True)
        dialog.show()
        for width, height in ((760, 600), (520, 420)):
            dialog.resize(width, height)
            for section, region in dialog.settings_regions.items():
                dialog.navigation.select(section)
                self.application.processEvents()
                for form in region.findChildren(QFormLayout):
                    labels = []
                    for row in range(form.rowCount()):
                        item = form.itemAt(row, form.ItemRole.LabelRole)
                        if item is None or not isinstance(item.widget(), QLabel):
                            continue
                        label = item.widget()
                        if not label.isVisibleTo(dialog) or not label.text():
                            continue
                        with self.subTest(
                            width=width, section=section, label=label.text()
                        ):
                            self.assertFalse(label.wordWrap())
                            self.assertGreaterEqual(
                                label.width(), label.sizeHint().width()
                            )
                            labels.append(label)
                    if labels:
                        self.assertEqual(len({label.x() for label in labels}), 1)
                self.assertEqual(
                    dialog.settings_scroll.horizontalScrollBar().maximum(), 0
                )
        delete_dialog(dialog)

    def test_composite_settings_fields_have_accessible_labels(self):
        dialog = SettingsDialog(AppSettings())
        expected = {
            "Game window": dialog.game_window,
            "Game pack": dialog.game_pack,
            "Voice manifest": dialog.voice_manifest,
            "Story index": dialog.story_index,
            "Live speaker corpus": dialog.live_speaker_corpus,
            "Generated audio manifest": dialog.generated_audio_manifest,
        }
        labels = {
            label.text(): label
            for label in dialog.findChildren(QLabel)
            if label.text() in expected
        }

        for name, field in expected.items():
            self.assertIs(labels[name].buddy(), field)
            self.assertTrue(field.accessibleName())
            self.assertTrue(field.accessibleDescription())
        for button in (
            dialog.refresh_windows_button,
            dialog.game_pack_button,
            dialog.voice_manifest_button,
            dialog.story_index_button,
            dialog.live_speaker_corpus_button,
            dialog.generated_audio_manifest_button,
        ):
            self.assertTrue(button.accessibleName())
            self.assertTrue(button.accessibleDescription())
        delete_dialog(dialog)

    def test_settings_change_updates_macos_launch_at_login(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(launch_at_login=False),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        updated = AppSettings(launch_at_login=True)
        dialog.settings.return_value = updated

        with (
            patch("vntts.app.SettingsDialog", return_value=dialog),
            patch("vntts.app.configure_macos_launch_at_login") as configure,
            patch.object(tray_application, "start_hotkeys"),
            patch(
                "vntts.app.TrayApplication._save_settings_candidate",
                return_value=Path("settings.json"),
            ),
        ):
            tray_application.open_settings()
            self.wait_until(lambda: not tray_application.configuration_runner.active)

        configure.assert_called_once_with(True)
        controller.apply_settings.assert_called_once_with(updated, cancellation=ANY)
        self.assertEqual(tray_application.settings, updated)
        tray_application.shutdown()

    def test_failed_settings_write_rolls_back_launch_at_login_before_publish(self):
        original = AppSettings(launch_at_login=False)
        controller = Mock(settings=original)
        tray_application = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = original.updated(launch_at_login=True)

        with (
            patch("vntts.app.SettingsDialog", return_value=dialog),
            patch("vntts.app.configure_macos_launch_at_login") as configure,
            patch(
                "vntts.app.TrayApplication._save_settings_candidate",
                side_effect=OSError("disk full"),
            ),
        ):
            tray_application.open_settings()
            self.wait_until(lambda: not tray_application.configuration_runner.active)

        self.assertEqual(configure.call_args_list, [call(True), call(False)])
        self.assertIs(tray_application.settings, original)
        controller.apply_settings.assert_not_called()
        self.assertIn("disk full", tray_application.status_action.text())
        tray_application.shutdown()

    def test_settings_reset_and_multiple_sections_save_or_cancel_together(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = AppSettings(
                screenshot_directory=str(root),
                speech_backend="pocket-tts",
                speech_rate_percent=125,
                output_volume_percent=80,
                capture_mode="window",
                game_window_title="First game",
                warm_up_voices=True,
            )
            path = Path(os.environ["VNTTS_SETTINGS_FILE"])
            original.save(path)
            controller = Mock(settings=original)
            tray = TrayApplication(
                self.application,
                original,
                controller_factory=Mock(return_value=controller),
            )
            for save in (False, True):
                with self.subTest(save=save):
                    dialog = SettingsDialog(original)

                    def edit():
                        dialog.navigation.select("Capture and OCR")
                        dialog.game_window.setCurrentText("Second game")
                        dialog.navigation.select("Application behavior")
                        dialog.warm_up_voices.setChecked(False)
                        dialog.navigation.select("Playback and automation")
                        dialog.output_volume.setValue(45)
                        dialog.reset_speech_rate.click()
                        if save:
                            dialog.save_button.click()
                        else:
                            dialog.reject()
                        return dialog.result()

                    with (
                        patch.object(
                            tray, "_create_settings_dialog", return_value=dialog
                        ),
                        patch.object(dialog, "exec", side_effect=edit),
                    ):
                        tray.open_settings()
                        self.wait_until(lambda: not tray.configuration_runner.active)
                    persisted = load_app_settings(path)
                    reopened = SettingsDialog(persisted)
                    self.assertEqual(reopened.speech_rate.value(), 100 if save else 125)
                    self.assertEqual(reopened.output_volume.value(), 45 if save else 80)
                    self.assertEqual(
                        reopened.game_window.currentText(),
                        "Second game" if save else "First game",
                    )
                    self.assertEqual(reopened.warm_up_voices.isChecked(), not save)
                    delete_dialog(reopened)
                    delete_dialog(dialog)
            tray.shutdown()

    def test_settings_error_recovery_follows_fields_across_sections(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            dialog = SettingsDialog(
                AppSettings(screenshot_directory=str(root)),
            )
            dialog.capture_mode.setCurrentIndex(dialog.capture_mode.findData("window"))
            dialog.game_window.setCurrentText("")
            dialog.voice_manifest.setText(str(root / "missing-voices.json"))
            dialog.show()
            for field, replacement, section in (
                (dialog.game_window, "Actual game", "Capture and OCR"),
                (dialog.voice_manifest, "", "Speech"),
                (dialog.game_pack, "", "Speech"),
            ):
                if field is dialog.voice_manifest:
                    field.setText(str(root / "missing-voices.json"))
                if field is dialog.game_pack:
                    field.setText(str(root / "missing.json"))
                dialog.save_button.click()
                self.application.processEvents()
                self.assertEqual(dialog.navigation.current_section, section)
                self.assertTrue(field.hasFocus())
                self.assertTrue(dialog.save_button.isVisibleTo(dialog))
                if field is dialog.game_window:
                    field.setCurrentText(replacement)
                else:
                    field.setText(replacement)
            self.assertTrue(dialog.validation_summary.isHidden())
            dialog.save_button.click()
            self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
            delete_dialog(dialog)

    def test_settings_failures_keep_original_error_without_voice_rollback(self):
        for stage in ("draft", "login", "write"):
            with self.subTest(stage=stage):
                original = AppSettings(launch_at_login=False)
                controller = Mock(settings=original)
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = original.updated(launch_at_login=True)
                if stage == "draft":
                    dialog.settings.side_effect = ValueError("invalid candidate")
                with (
                    patch.object(tray, "_create_settings_dialog", return_value=dialog),
                    patch.object(
                        tray,
                        "_configure_macos_launch_at_login",
                        side_effect=OSError("login unavailable")
                        if stage == "login"
                        else None,
                    ),
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        side_effect=OSError("disk full") if stage == "write" else None,
                    ),
                    patch.object(tray, "show_error") as error,
                ):
                    tray.open_settings()
                message = error.call_args.args[0]
                self.assertIn(
                    {
                        "draft": "invalid candidate",
                        "login": "login unavailable",
                        "write": "disk full",
                    }[stage],
                    message,
                )
                self.assertIs(tray.settings, original)
                controller.apply_settings.assert_not_called()
                tray.shutdown()

    def test_backend_setting_reloads_speech_without_app_restart(self):
        controller = Mock()
        controller.settings = AppSettings(speech_backend="pocket-tts")
        controller.is_ready = True
        controller.start.return_value = True
        tray_application = TrayApplication(
            self.application,
            controller.settings,
            controller_factory=Mock(return_value=controller),
        )
        gui_thread = get_ident()
        applying = Event()
        release = Event()
        worker_threads = []

        def apply_settings(_settings, **_kwargs):
            worker_threads.append(get_ident())
            applying.set()
            if not release.wait(3):
                raise TimeoutError("Test did not release the speech backend worker")
            return True

        self.addCleanup(release.set)
        controller.apply_settings.side_effect = apply_settings
        dialog = SettingsDialog(controller.settings)
        dialog_threads = destruction_threads(dialog)
        updated = controller.settings.updated(speech_backend="moss-tts")
        tray_application.lifecycle.ready = True

        with (
            patch.object(
                tray_application, "_create_settings_dialog", return_value=dialog
            ),
            patch.object(dialog, "exec", return_value=QDialog.DialogCode.Accepted),
            patch.object(dialog, "settings", return_value=updated),
            patch.object(tray_application, "start_hotkeys"),
            patch(
                "vntts.app.TrayApplication._save_settings_candidate",
                return_value=Path("settings.json"),
            ),
        ):
            tray_application.open_settings()
            self.wait_until(applying.is_set)
            delete_dialog(dialog)
            self.assertEqual(dialog_threads, [gui_thread])
            self.assertTrue(tray_application.configuration_runner.active)
            self.assertTrue(isValid(tray_application.menu))
            self.assertTrue(isValid(tray_application.settings_action))
            release.set()
            self.wait_until(lambda: not tray_application.configuration_runner.active)

        self.assertNotEqual(worker_threads, [gui_thread])
        controller.apply_settings.assert_called_once_with(updated, cancellation=ANY)
        controller.shutdown.assert_called_once_with()
        controller.start.assert_called_once_with()
        self.assertEqual(tray_application.settings.speech_backend, "moss-tts")
        self.assertNotIn("Settings saved", tray_application.status_action.toolTip())
        self.assertNotIn("speech reloaded", tray_application.status_action.toolTip())
        tray_application.shutdown()

    def test_saved_backend_retry_reloads_restored_runtime(self):
        previous = AppSettings(speech_backend="pocket-tts")
        requested = previous.updated(speech_backend="moss-tts")
        for first_outcome in (False, RuntimeError("startup failed"), "cancel"):
            with self.subTest(first_outcome=first_outcome):
                controller = Mock(settings=previous, is_ready=True)
                controller.is_live_running = False

                def apply(settings, **_options):
                    controller.settings = settings
                    return True

                controller.apply_settings.side_effect = apply
                controller.start.side_effect = (
                    [RuntimeError("startup failed"), True, True]
                    if isinstance(first_outcome, Exception)
                    else [False, True, True]
                )
                tray = TrayApplication(
                    self.application,
                    previous,
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = requested
                with (
                    patch("vntts.app.SettingsDialog", return_value=dialog),
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        return_value=Path("settings.json"),
                    ),
                ):
                    if first_outcome == "cancel":

                        def cancel_apply(settings, *, cancellation=None):
                            if cancellation is not None:
                                cancellation.set()
                                return False
                            return apply(settings)

                        controller.apply_settings.side_effect = cancel_apply
                        controller.start.side_effect = [True, True]
                    tray.open_settings()
                    self.wait_until(lambda: not tray.configuration_runner.active)
                    self.assertEqual(tray.settings, requested)
                    self.assertEqual(controller.settings, previous)

                    controller.apply_settings.side_effect = apply
                    controller.reset_mock()
                    dialog.settings.return_value = requested.updated(
                        output_volume_percent=42
                    )
                    tray.open_settings()
                    self.wait_until(lambda: not tray.configuration_runner.active)

                self.assertEqual(controller.settings, dialog.settings.return_value)
                controller.shutdown.assert_called_once_with()
                controller.start.assert_called_once_with()
                self.assertNotIn("Settings saved", tray.status_action.toolTip())
                self.assertNotIn("speech reloaded", tray.status_action.toolTip())
                tray.shutdown()

    def test_macos_permission_action_opens_recovery_dialog(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        dialog = Mock()

        with patch("vntts.app.MacOSPermissionsDialog", return_value=dialog):
            tray_application.open_macos_permissions()

        dialog.exec.assert_called_once_with()
        tray_application.shutdown()

    def test_narrator_picker_does_not_require_reading_engine(self):
        controller = Mock()
        controller.is_live_running = False
        controller.available_voice_characters.return_value = ["Narrator", "Marcus"]
        choices = [Mock(id="preset:alba", label="Alba")]
        controller.available_voice_choices.return_value = choices
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()

        with (
            patch(
                "vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog
            ) as factory,
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            tray_application.open_voice_previews()
            self.assertIs(tray_application.narrator_dialog, dialog)
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Rejected)

        factory.assert_called_once_with(
            tray_application.settings,
            tray_application.dashboard,
            preview_service=ANY,
            use_offline_engine=False,
            model_setup=tray_application.model_setup,
            defer_voice_context=False,
        )
        controller.start.assert_not_called()
        controller.available_voice_choices.assert_not_called()
        dialog.exec.assert_not_called()
        tray_application.shutdown()

    def test_narrator_voice_dialog_pauses_only_for_playback_and_restores_it(self):
        controller = Mock()
        controller.is_live_running = True
        controller.unresolved_live_speakers.return_value = ()
        controller.available_voice_characters.return_value = ["Narrator"]
        controller.available_voice_choices.return_value = []

        def toggle_live():
            controller.is_live_running = not controller.is_live_running
            return controller.is_live_running

        controller.toggle_live.side_effect = toggle_live
        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        dialog = Mock()

        with (
            patch("vntts.game_narrator_ui.GameNarratorDialog", return_value=dialog),
            patch.object(tray_application.dashboard, "embed_narrator"),
            patch.object(tray_application.dashboard, "remove_narrator"),
        ):
            tray_application.open_voice_previews()
            self.wait_until(lambda: tray_application.narrator_dialog is dialog)
            self.assertTrue(controller.is_live_running)
            controller.stop_live.assert_not_called()
            play = Mock()
            dialog.voice_panel.before_playback(play)
            dialog.voice_panel.set_playback_progress.assert_called_with(
                "Pausing reading before voice playback..."
            )
            self.wait_until(lambda: play.called)
            dialog.voice_panel.set_playback_progress.assert_called_with("")
            self.assertFalse(controller.is_live_running)
            self.finish_voice_editor(tray_application, QDialog.DialogCode.Rejected)
            self.wait_until(lambda: controller.is_live_running)

        self.assertTrue(controller.is_live_running)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        controller.unresolved_live_speakers.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        tray_application.shutdown()

    def test_history_waits_for_one_shot_read_before_opening(self):
        controller = Mock()
        controller.is_live_running = False
        controller.is_one_shot_read_running = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()

        with patch("vntts.app.DialogueHistoryDialog", return_value=dialog) as factory:
            tray_application.open_history()
            self.assertIn("current dialog read", tray_application.status_action.text())
            controller.is_one_shot_read_running = False
            tray_application.open_history()

        factory.assert_called_once_with(
            controller.history,
            controller.preview_voice,
            stop_handler=controller.stop_voice_preview,
            play_recording=controller.play_history_audio,
        )
        dialog.exec.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_history_dialog_pauses_live_capture_and_restores_it_after_close(self):
        controller = Mock()
        controller.is_live_running = True
        controller.unresolved_live_speakers.return_value = ()

        def toggle_live():
            controller.is_live_running = not controller.is_live_running
            return controller.is_live_running

        controller.toggle_live.side_effect = toggle_live
        controller.emergency_stop.side_effect = lambda: setattr(
            controller, "is_live_running", False
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        dialog = Mock()
        dialog.exec.side_effect = lambda: self.assertFalse(controller.is_live_running)

        with patch("vntts.app.DialogueHistoryDialog", return_value=dialog):
            tray_application.open_history()
            self.wait_until(lambda: dialog.exec.called and controller.is_live_running)

        self.assertTrue(controller.is_live_running)
        controller.emergency_stop.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        controller.resume_paused_live.assert_not_called()
        controller.unresolved_live_speakers.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        tray_application.shutdown()

    def test_modal_dialog_blocks_background_read_starts_until_dismissed(self):
        controller = Mock(is_ready=True, is_live_running=False)
        controller.is_one_shot_read_running = False
        controller.unresolved_live_speakers.return_value = ()
        controller.toggle_live.return_value = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)
        modal = QDialog()
        modal.setModal(True)
        live_started = True

        def try_background_actions():
            nonlocal live_started
            try:
                tray_application.read_once()
                live_started = tray_application.toggle_live()
                controller.is_live_running = True
                tray_application.toggle_live()
            finally:
                controller.is_live_running = False
                modal.accept()

        QTimer.singleShot(0, try_background_actions)
        with patch.object(tray_application, "_request_stop_reading") as stop_reading:
            modal.exec()

        stop_reading.assert_called_once_with()
        self.assertFalse(live_started)
        controller.read_once.assert_not_called()
        controller.toggle_live.assert_not_called()
        self.assertTrue(tray_application.reading_controls.state().ready)
        self.assertTrue(tray_application.read_action.isEnabled())
        self.assertTrue(tray_application.live_action.isEnabled())
        tray_application.read_once()
        self.assertTrue(tray_application.toggle_live())
        controller.read_once.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        tray_application.shutdown()

    def test_history_dialog_preserves_paused_reading_after_close(self):
        snapshot = {"paused": True}
        controller = Mock(is_live_running=True, is_one_shot_read_running=False)
        controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)
        controller.unresolved_live_speakers.return_value = ()

        def stop_reading():
            controller.is_live_running = False
            snapshot["paused"] = False

        def resume_paused_live():
            controller.is_live_running = True
            snapshot["paused"] = True
            return True

        controller.emergency_stop.side_effect = stop_reading
        controller.resume_paused_live.side_effect = resume_paused_live
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        dialog = Mock()
        dialog.exec.side_effect = lambda: self.assertFalse(controller.is_live_running)

        with patch("vntts.app.DialogueHistoryDialog", return_value=dialog):
            tray.open_history()
            dialog.exec.assert_not_called()
            pool.run_next()
            self.wait_until(lambda: dialog.exec.called)

        dialog.exec.assert_called_once_with()
        controller.resume_paused_live.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        self.assertTrue(controller.is_live_running)
        self.assertTrue(tray.reading_controls.state().paused)
        self.assertEqual(tray.dashboard.pause_button.accessibleName(), "Resume speech")
        self.assertEqual(
            tray.compact_controller.pause_button.accessibleName(), "Resume speech"
        )
        tray.shutdown()

    def test_history_dialog_keeps_stopped_reading_stopped(self):
        controller = Mock(is_live_running=False, is_one_shot_read_running=False)
        controller.runtime_control_snapshot.return_value = {"paused": False}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        dialog = Mock()

        with patch("vntts.app.DialogueHistoryDialog", return_value=dialog):
            tray.open_history()

        dialog.exec.assert_called_once_with()
        controller.emergency_stop.assert_not_called()
        controller.toggle_live.assert_not_called()
        controller.resume_paused_live.assert_not_called()
        self.assertFalse(tray.reading_controls.state().active)
        self.assertEqual(tray.dashboard.live_button.accessibleName(), "Start reading")
        tray.shutdown()

    def test_history_dialog_restores_visible_dialogue_reading(self):
        for paused in (False, True):
            with self.subTest(paused=paused):
                controller = Mock(
                    is_live_running=True, allow_unscoped_live_reading=True
                )
                controller.runtime_control_snapshot.side_effect = lambda: {
                    "paused": paused and controller.is_live_running
                }
                controller.unresolved_live_speakers.return_value = None

                def stop_reading():
                    controller.is_live_running = False
                    controller.allow_unscoped_live_reading = False

                controller.emergency_stop.side_effect = stop_reading
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                self.addCleanup(tray.shutdown)
                tray.set_ready(True)
                pool = ManualThreadPool()
                tray.live_stop_runner.thread_pool = pool
                with patch("vntts.app.DialogueHistoryDialog") as dialog:
                    tray.open_history()
                    pool.run_next()
                    self.wait_until(lambda: dialog.return_value.exec.called)

                if paused:
                    controller.start_live_from_ocr.assert_called_once_with(paused=True)
                else:
                    controller.start_live_from_ocr.assert_called_once_with()
                controller.unresolved_live_speakers.assert_not_called()
                controller.resume_paused_live.assert_not_called()
                tray.shutdown()

    def test_history_dialog_restores_live_capture_after_construction_failure(self):
        controller = Mock()
        controller.is_live_running = False
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray_application.shutdown)

        with (
            patch(
                "vntts.app.DialogueHistoryDialog", side_effect=RuntimeError("failed")
            ),
            patch.object(tray_application, "toggle_live") as resume,
        ):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                tray_application._open_history_dialog(True)

        resume.assert_called_once_with(from_ocr=False)

    def test_support_bundle_export_runs_with_sanitized_runtime_inputs(self):
        pool = ManualThreadPool()
        controller = Mock()
        diagnostic = DiagnosticSnapshot(None, confidence=88)
        controller.get_latest_diagnostic.return_value = diagnostic
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        applied = tray_application.settings.updated(story_index="active-story.jsonl")
        controller.settings = applied
        builder = Mock()
        builder.build.return_value = Path("support.zip")
        tray_application.support_dialog = Mock()
        tray_application.diagnostic_sessions.export_runner.thread_pool = pool
        tray_application.set_status("Existing reading warning")

        with (
            patch(
                "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                return_value=("support.zip", "ZIP archives (*.zip)"),
            ),
            patch(
                "vntts.reading.ui.sessions.SupportBundleBuilder", return_value=builder
            ) as factory,
        ):
            tray_application.diagnostic_sessions.export_report()
            tray_application.support_dialog.set_export_started.assert_called_once_with()
            tray_application.support_dialog.set_export_result.assert_not_called()
            self.assertTrue(tray_application.diagnostic_sessions.export_runner.active)
            builder.build.assert_not_called()
            self.assertEqual(
                tray_application.status_action.text(), "Existing reading warning"
            )
            # A queued export owns the settings and diagnostic from the click.
            controller.settings = applied.updated(story_index="changed-story.jsonl")
            controller.get_latest_diagnostic.return_value = None

            def write(path):
                factory.call_args.kwargs["progress"]("Archiving game.mp4: 50%")
                return Path(path)

            builder.build.side_effect = write
            pool.tasks.pop(0).run()
            self.application.processEvents()

        factory.assert_called_once_with(
            tray_application.settings,
            tray_application.support_log,
            active_settings=applied,
            diagnostic=diagnostic,
            diagnostic_session=None,
            generation_timelines=tray_application.generation_timelines,
            session_timings=tray_application.session_timings,
            previous_session=tray_application.previous_session,
            audio_lifecycle=tray_application.audio_lifecycle,
            voice_library=tray_application.controller.voice_library,
            progress=ANY,
        )
        tray_application.support_dialog.set_export_progress.assert_called_once_with(
            "Archiving game.mp4: 50%"
        )
        builder.build.assert_called_once_with("support.zip")
        tray_application.support_dialog.set_export_result.assert_called_once_with(
            True,
            "support.zip",
        )
        self.assertEqual(
            tray_application.status_action.text(), "Existing reading warning"
        )
        self.assertEqual(
            [entry["message"] for entry in tray_application.support_log.snapshot()][
                -2:
            ],
            ["Creating support bundle...", "Support bundle saved to support.zip"],
        )
        tray_application.shutdown()

    def test_support_export_confirms_the_normalized_destination(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        self.addCleanup(tray_application.shutdown)
        tray_application.support_dialog = Mock()
        with TemporaryDirectory() as directory:
            selected = Path(directory) / "archive.backup"
            destination = selected.with_suffix(".zip")
            destination.write_bytes(b"existing archive")
            answer = QMessageBox.StandardButton.No

            def confirm(prompt):
                self.assertIn(str(destination.absolute()), prompt.text())
                self.assertEqual(
                    prompt.standardButton(prompt.defaultButton()),
                    QMessageBox.StandardButton.No,
                )
                return answer

            with (
                patch(
                    "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                    return_value=(str(selected), ""),
                ),
                patch("vntts.qt_dialogs.QMessageBox.exec", confirm),
                patch.object(
                    tray_application.diagnostic_sessions.export_runner, "start"
                ) as start,
            ):
                tray_application.diagnostic_sessions.export_report()
                start.assert_not_called()
                tray_application.support_dialog.set_export_result.assert_called_once_with(
                    None, "Support report export cancelled."
                )

                answer = QMessageBox.StandardButton.Yes
                tray_application.diagnostic_sessions.export_report()
                self.assertEqual(start.call_args.args[1], destination)

    def test_cancelled_support_export_restores_dialog_action(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.support_dialog = Mock()

        with patch(
            "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
            return_value=("", ""),
        ):
            tray_application.diagnostic_sessions.export_report()

        tray_application.support_dialog.set_export_started.assert_not_called()
        tray_application.support_dialog.set_export_result.assert_called_once_with(
            None,
            "Support report export cancelled.",
        )
        tray_application.shutdown()

    def test_support_export_reports_worker_start_failure_after_starting(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.support_dialog = Mock()

        with (
            patch(
                "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                return_value=("support.zip", "ZIP archives (*.zip)"),
            ),
            patch.object(
                tray_application.diagnostic_sessions.export_runner.thread_pool,
                "start",
                side_effect=RuntimeError("cannot start worker"),
            ),
        ):
            tray_application.diagnostic_sessions.export_report()

        self.assertFalse(tray_application.diagnostic_sessions.export_runner.active)
        self.assertEqual(
            tray_application.support_dialog.method_calls[:2],
            [
                call.set_export_started(),
                call.set_export_result(False, "cannot start worker"),
            ],
        )
        tray_application.shutdown()

    def test_support_export_reports_worker_failure(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.support_dialog = Mock(
            isVisible=Mock(return_value=True), isMinimized=Mock(return_value=False)
        )
        builder = Mock()
        builder.build.side_effect = OSError("disk full")
        tray_application.set_status("Existing reading warning")

        with (
            patch(
                "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                return_value=("support.zip", "ZIP archives (*.zip)"),
            ),
            patch(
                "vntts.reading.ui.sessions.SupportBundleBuilder", return_value=builder
            ),
            patch.object(tray_application.tray, "showMessage") as notification,
        ):
            tray_application.diagnostic_sessions.export_report()
            self.wait_until(
                lambda: not tray_application.diagnostic_sessions.export_runner.active
            )

        tray_application.support_dialog.set_export_result.assert_called_once_with(
            False, "disk full"
        )
        notification.assert_not_called()
        self.assertEqual(
            tray_application.dashboard.status.text(), "Existing reading warning"
        )
        logged = tray_application.support_log.snapshot()[-1]
        self.assertEqual(logged["level"], "error")
        self.assertEqual(logged["message"], "Support bundle export failed: disk full")
        tray_application.shutdown()

    def test_support_export_failure_after_close_notifies_and_reopens_support(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray.open_support_center()
        dialog = tray.support_dialog
        tray.set_status("Existing reading warning")
        pool = ManualThreadPool()
        tray.diagnostic_sessions.export_runner.thread_pool = pool
        error = "Unable to write /private/path: disk full"
        with (
            patch(
                "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                return_value=("support.zip", ""),
            ),
            patch(
                "vntts.reading.ui.sessions.SupportBundleBuilder",
                side_effect=OSError(error),
            ),
            patch.object(tray.tray, "isVisible", return_value=True),
            patch("vntts.app.QSystemTrayIcon.supportsMessages", return_value=True),
            patch.object(tray.tray, "showMessage") as notification,
        ):
            tray.diagnostic_sessions.export_report()
            self.assertTrue(tray.diagnostic_sessions.export_runner.active)
            self.assertTrue(dialog.close())
            pool.run_next()
            self.wait_until(lambda: not tray.diagnostic_sessions.export_runner.active)
            notification.assert_called_once()
            self.assertNotIn("/private/path", notification.call_args.args[1])
            self.assertEqual(tray.dashboard.status.text(), "Existing reading warning")
            tray.tray.messageClicked.emit()

        self.assertTrue(dialog.isVisible())
        self.assertIn(error, dialog.operation_status.toPlainText())

    def test_support_export_failure_without_tray_uses_dashboard_status(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        with (
            patch.object(tray.tray, "isVisible", return_value=False),
            patch.object(tray.tray, "showMessage") as notification,
        ):
            tray.diagnostic_sessions._export_finished(None, OSError("disk full"))

        notification.assert_not_called()
        self.assertIn("disk full", tray.dashboard.status.text())

    def test_support_export_finishes_in_background_after_shutdown(self):

        pool = ManualThreadPool()
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.support_dialog = Mock()
        tray_application.diagnostic_sessions.export_runner.thread_pool = pool
        builder = Mock()
        builder.build.return_value = Path("support.zip")

        with (
            patch(
                "vntts.reading.ui.sessions.QFileDialog.getSaveFileName",
                return_value=("support.zip", "ZIP archives (*.zip)"),
            ),
            patch(
                "vntts.reading.ui.sessions.SupportBundleBuilder", return_value=builder
            ),
        ):
            tray_application.diagnostic_sessions.export_report()
            tray_application.shutdown()
            pool.tasks.pop(0).run()
            self.application.processEvents()

        builder.build.assert_called_once_with("support.zip")
        tray_application.support_dialog.set_export_result.assert_not_called()

    def test_support_launch_results_return_to_the_support_dialog(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.support_dialog = Mock()

        with patch.object(
            tray_application.live_diagnostics,
            "open",
            side_effect=OSError("capture unavailable"),
        ):
            tray_application.open_support_diagnostics()
        tray_application.support_dialog.set_launcher_result.assert_called_with(
            "diagnostics",
            False,
            "Unable to open live diagnostics: capture unavailable",
        )

        tray_application.support_dialog.reset_mock()
        settings_path = Path("/tmp/vntts-settings")
        with patch.object(
            tray_application,
            "open_settings_folder",
            return_value=settings_path,
        ):
            tray_application.open_support_settings_folder()
        tray_application.support_dialog.set_launcher_result.assert_called_once_with(
            "settings-folder",
            True,
            f"Settings folder opened: {settings_path}",
        )
        tray_application.shutdown()

    def test_settings_folder_uses_path_selected_at_startup(self):
        with TemporaryDirectory() as directory:
            settings_path = Path(directory) / "initial" / "settings.json"
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(settings_path)}):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock()),
                )
            with (
                patch.dict(
                    os.environ,
                    {"VNTTS_SETTINGS_FILE": str(Path(directory) / "other.json")},
                ),
                patch(
                    "vntts.app.QDesktopServices.openUrl", return_value=True
                ) as open_url,
            ):
                self.assertEqual(tray.open_settings_folder(), settings_path.parent)
            self.assertEqual(
                Path(open_url.call_args.args[0].toLocalFile()), settings_path.parent
            )
            tray.shutdown()

    def test_settings_shortcut_errors_identify_each_empty_recorder(self):
        dialog = SettingsDialog(AppSettings())
        dialog.live_hotkey.clear()

        errors = dialog.validation_errors()
        self.assertEqual(
            list(errors),
            [
                (
                    dialog.live_hotkey,
                    "Keyboard shortcuts: Live reading: press a shortcut.",
                )
            ],
        )
        dialog.read_hotkey.clear()
        self.assertEqual(
            [widget for widget, _ in dialog.validation_errors()],
            [dialog.read_hotkey, dialog.live_hotkey],
        )
        delete_dialog(dialog)

    def test_incomplete_shortcuts_preserve_settings_draft(self):
        original = AppSettings()
        dialog = SettingsDialog(original)
        dialog.live_hotkey.clear()
        dialog.output_volume.setValue(37)
        errors = dialog.update_validation_summary()
        self.assertEqual([widget for widget, _ in errors], [dialog.live_hotkey])
        self.assertIn("Live reading", dialog.validation_summary.toPlainText())
        draft = read_draft(dialog)
        self.assertEqual(draft.output_volume_percent, 37)
        self.assertEqual(draft.live_hotkey, original.live_hotkey)
        with self.assertRaisesRegex(ValueError, "press a shortcut"):
            dialog.settings()
        with TemporaryDirectory() as directory:
            dialog.game_pack.setText(str(Path(directory) / "missing-pack.json"))
            errors = dialog.update_validation_summary()
            self.assertIn(dialog.game_pack, [widget for widget, _ in errors])
        dialog.game_pack.clear()
        dialog.read_hotkey.set_hotkey("<ctrl>+j")
        dialog.live_hotkey.set_hotkey("<ctrl>+k")
        self.assertEqual(dialog.settings().read_hotkey, "<ctrl>+j")
        self.assertEqual(dialog.settings().live_hotkey, "<ctrl>+k")
        delete_dialog(dialog)

    def test_settings_reject_duplicate_recorded_hotkeys(self):
        dialog = SettingsDialog(AppSettings())
        dialog.live_hotkey.set_hotkey(dialog.read_hotkey.hotkey())

        dialog.validate_and_accept()

        self.assertEqual(
            [widget for widget, _ in dialog.validation_errors()],
            [dialog.live_hotkey],
        )
        self.assertIn("duplicates", dialog.validation_summary.toPlainText())
        self.assertEqual(dialog.navigation.current_section, "Keyboard shortcuts")
        self.assertNotEqual(dialog.result(), SettingsDialog.DialogCode.Accepted)
        delete_dialog(dialog)

    def test_recognized_dialog_has_a_dedicated_tray_status(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )

        tray_application.signals.dialog_changed.emit("Marcus", "Ready to continue.")
        tray_application.signals.status_changed.emit("Speech queue cleared")

        self.assertEqual(
            tray_application.dialog_action.text(),
            "Marcus: Ready to continue.",
        )
        self.assertEqual(tray_application.status_action.text(), "Speech queue cleared")
        tray_application.shutdown()

    def test_tray_can_toggle_auto_advance_without_restarting_live_mode(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=False,
            ),
            controller_factory=Mock(return_value=controller),
        )

        with patch("vntts.app.TrayApplication._save_settings_candidate") as save:
            tray_application.auto_advance_action.setChecked(True)

        controller.set_auto_advance_enabled.assert_called_once_with(True)
        self.assertTrue(tray_application.settings.auto_advance_enabled)
        self.assertTrue(tray_application.dashboard.auto_advance_check.isChecked())
        save.assert_called_once_with(tray_application.settings)
        tray_application.shutdown()

    def test_dashboard_window_choice_stops_speech_before_saving_and_applying(self):
        tray, controller, _reader, speech, queued, pool = (
            self.reading_stop_with_running_speech()
        )
        chosen = WindowInfo(42, "Chosen game", 123)
        with (
            patch("vntts.app.list_windows", return_value=[chosen]),
            patch.object(tray, "_start_configuration_apply") as apply,
        ):
            tray.dashboard.game_window_requested.emit(chosen)
            self.assertFalse(tray._settings_path.exists())
            apply.assert_not_called()
            pool.run_next()
            self.wait_until(lambda: apply.called)
        self.assertTrue(speech.done())
        self.assertTrue(queued.cancelled())
        saved = load_app_settings(tray._settings_path, environment={})
        self.assertEqual(saved.capture_mode, "window")
        self.assertEqual(saved.game_window_title, chosen.title)
        self.assertEqual(tray.settings.game_window_title, chosen.title)
        self.assertEqual(apply.call_args.args, (tray.settings,))
        self.assertNotIn("after_apply", apply.call_args.kwargs)
        controller.toggle_live.assert_not_called()

    def test_first_setup_becomes_clickable_after_the_window_selection_is_applied(self):
        tray = TrayApplication(
            self.application, AppSettings(), controller_factory=AppController
        )
        self.addCleanup(tray.shutdown)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = tray.configuration_runner.thread_pool = pool
        game = WindowInfo(42, "Game", 100)
        start = tray.dashboard.prepare_reading_button
        with patch("vntts.app.list_windows", return_value=[game]):
            tray.choose_capture_source(game)
            self.assertNotIn("Stopping reading", tray.status_action.text())
            self.assertFalse(start.isEnabled())
            pool.run_next()
            self.wait_until(lambda: tray.configuration_runner.active)
            self.assertFalse(start.isEnabled())
            pool.run_next()
            self.wait_until(start.isEnabled)
        start.click()
        self.assertIsNotNone(tray.reading_setup.wizard)
        self.assertEqual(tray.reading_setup.wizard.draft_window, game)
        tray.reading_setup.wizard.reject()

    def test_dashboard_can_select_screen_capture_and_switch_back_to_game(self):
        chosen = WindowInfo(42, "Chosen game", 123)
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title=chosen.title),
            controller_factory=AppController,
        )
        self.addCleanup(tray.shutdown)
        tray.live_stop_runner.thread_pool = ImmediateTaskPool()
        tray.configuration_runner.thread_pool = ImmediateTaskPool()
        with patch("vntts.app.list_windows", return_value=[chosen]) as windows:
            tray.dashboard.screen_capture_requested.emit()
            self.wait_until(lambda: tray.controller.settings.capture_mode == "screen")
            self.assertEqual(tray.dashboard.game_window.currentText(), "Screen region")
            windows.assert_not_called()
            tray.dashboard.game_window_requested.emit(chosen)
            self.wait_until(lambda: tray.controller.settings.capture_mode == "window")
            self.assertEqual(tray.controller.capture_target.selected_window, chosen)
            self.assertEqual(tray.dashboard.game_window.currentText(), chosen.title)

    def test_capture_source_areas_survive_switching_and_reopening(self):
        first = WindowInfo(42, "First game", 123)
        second = WindowInfo(43, "Second game", 124)
        areas = (
            (first, DialogRegion(0.1, 0.7, 0.8, 0.2), DialogRegion(0, 0.1, 1, 0.9)),
            (None, DialogRegion(0.2, 0.6, 0.6, 0.3), DialogRegion(0.1, 0.2, 0.8, 0.8)),
            (
                second,
                DialogRegion(0.3, 0.5, 0.4, 0.4),
                DialogRegion(0.2, 0.3, 0.6, 0.7),
            ),
        )
        path = Path(os.environ["VNTTS_SETTINGS_FILE"])

        def open_tray(settings):
            tray = TrayApplication(
                self.application,
                settings,
                controller_factory=AppController,
                profile_store=GameProfileStore.load(path.with_name("profiles.json")),
            )
            tray.live_stop_runner.thread_pool = ImmediateTaskPool()
            tray.configuration_runner.thread_pool = ImmediateTaskPool()
            return tray

        tray = open_tray(
            AppSettings(capture_mode="window", game_window_title=first.title)
        )
        self.enterContext(patch("vntts.app.list_windows", return_value=[first, second]))

        def select(window, *, in_settings=False):
            if in_settings:
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = tray.settings.updated(
                    capture_mode="screen" if window is None else "window",
                    game_window_title=window.title if window else None,
                )
                with patch.object(tray, "_create_settings_dialog", return_value=dialog):
                    tray.open_settings()
            else:
                tray.choose_capture_source(window)
            self.wait_until(
                lambda: (
                    not tray.configuration_runner.active
                    and not tray.live_stop_runner.active
                    and tray.controller.settings == tray.settings
                )
            )

        for window, dialogue, story in areas:
            if window is not first:
                select(window, in_settings=window is None)
            self.assertFalse(tray.settings.onboarding_completed)
            self.assertIsNone(tray.controller.capture.story_region())
            if window is None:
                tray.reading_calibration._save_runtime(
                    ReadingAreas(dialogue, story, True),
                    binding=tray.reading_calibration._binding(),
                )
            else:
                candidate = tray.settings.updated(onboarding_completed=True)
                tray._save_settings_candidate(
                    candidate, dialog_region=dialogue, story_region=story
                )
                tray.settings = candidate
                tray.controller.apply_settings(candidate)

        def check_areas(dialogue, story):
            self.assertTrue(tray.reading_controls.state().can_initialize)
            self.assertTrue(
                load_app_settings(path, environment={}).onboarding_completed
            )
            calibration = tray.controller.capture.calibration(include_scene=True)
            self.assertEqual(calibration.dialogue, dialogue)
            self.assertEqual(calibration.scene, story)

        select(first)
        check_areas(*areas[0][1:])
        tray.shutdown()
        tray = open_tray(load_app_settings(path, environment={}))
        check_areas(*areas[0][1:])
        for window, dialogue, story in areas[1:]:
            select(window, in_settings=True)
            check_areas(dialogue, story)

    def test_settings_game_content_drafts_preserve_edits_when_switching_targets(self):
        root = Path(os.environ["VNTTS_SETTINGS_FILE"]).parent
        pack, *_ = write_synthetic_game_pack(root / "draft-pack", include_sequence=True)
        first = apply_game_pack(
            AppSettings(
                capture_mode="window",
                game_window_title="First game",
                live_speaker_corpus="independent-corpus.json",
                live_sequence_mode="audio-manual",
            ),
            str(pack),
        )
        second = {
            **dict.fromkeys(content_path_setting_names),
            "game_pack": "second-pack.json",
            "story_index": "second-story.jsonl",
            "live_sequence_mode": "off",
        }
        dialog = SettingsDialog(
            first, remembered_game_content=lambda _mode, _title: second
        )
        windows = [WindowInfo(1, "First game", 10), WindowInfo(2, "Second game", 20)]
        with patch("vntts.settings_ui.dialog.list_windows", return_value=windows):
            dialog.refresh_windows()
            pack_before_filter = dialog.game_pack.text()
            self.assertEqual(Path(pack_before_filter).resolve(), pack.resolve())
            editor = dialog.game_window.lineEdit()
            editor.selectAll()
            QTest.keyClicks(editor, "Second")
            self.assertEqual(dialog.game_window.selected_text(), "")
            self.assertEqual(dialog.game_pack.text(), pack_before_filter)
            dialog.game_window.hidePopup()
        dialog.voice_manifest.setText("custom-voices.json")
        dialog.game_pack.clear()
        self.assertEqual(dialog.voice_manifest.text(), "custom-voices.json")
        self.assertEqual(dialog.live_speaker_corpus.text(), "independent-corpus.json")
        for name in (
            "story_index",
            "live_sequence_plan",
            "generated_audio_manifest",
        ):
            self.assertEqual(getattr(dialog, name).text(), "")
        self.assertEqual(dialog.live_sequence_mode.currentData(), "off")
        with patch("vntts.settings_ui.game_pack.apply_game_pack") as apply:
            dialog.game_window.setCurrentText("Second game")
            self.assertEqual(dialog.game_pack.text(), "second-pack.json")
            self.assertEqual(dialog.story_index.text(), "second-story.jsonl")
            dialog.game_pack.setText("replacement-pack.json")
            dialog.game_window.setCurrentText("First game")
            self.assertEqual(dialog.game_pack.text(), "")
            self.assertEqual(dialog.story_index.text(), "")
            self.assertEqual(dialog.voice_manifest.text(), "custom-voices.json")
            dialog.game_window.setCurrentText("Second game")
            self.assertEqual(dialog.game_pack.text(), "replacement-pack.json")
            apply.assert_not_called()
        delete_dialog(dialog)

    def test_clearing_pack_preserves_standalone_paths_and_external_sequence_override(
        self,
    ):
        root = Path(os.environ["VNTTS_SETTINGS_FILE"]).parent
        pack, *_ = write_synthetic_game_pack(root / "pack", include_sequence=True)
        standalone = AppSettings(
            story_index=str(root / "external-story.jsonl"),
            voice_manifest=str(root / "external-voices.json"),
            live_sequence_plan=str(root / "external-sequence.json"),
            generated_audio_manifest=str(root / "external-generated.json"),
            live_sequence_mode="shadow",
        )
        for saved_pack in (None, str(pack)):
            with self.subTest(saved_pack=saved_pack):
                original = standalone.updated(game_pack=saved_pack)
                dialog = SettingsDialog(original)
                dialog.game_pack.setText("interim-selection.json")
                dialog.game_pack.clear()
                for name in content_path_setting_names:
                    if name != "game_pack":
                        self.assertEqual(
                            getattr(dialog, name).text(), getattr(original, name) or ""
                        )
                self.assertEqual(dialog.live_sequence_mode.currentData(), "shadow")
                delete_dialog(dialog)

    def test_external_game_packs_stay_with_their_window_after_settings_and_restart(
        self,
    ):
        first = WindowInfo(42, "First game", 123)
        second = WindowInfo(43, "Second game", 124)
        path = Path(os.environ["VNTTS_SETTINGS_FILE"])
        root = path.parent
        first_pack, *_ = write_synthetic_game_pack(
            root / "first-export", include_sequence=True
        )
        second_pack, *_ = write_synthetic_game_pack(
            root / "second-export", include_sequence=True
        )
        initial = apply_game_pack(
            AppSettings(
                capture_mode="window",
                game_window_title=first.title,
                screenshot_directory=str(root),
                live_speaker_corpus=str(first_pack.parent / "story-index.jsonl"),
                output_volume_percent=64,
                speech_rate_percent=110,
                compact_controls=True,
            ),
            str(first_pack),
        )
        initial.save(path)
        first_paths = {
            name: getattr(initial, name) for name in content_path_setting_names
        }
        self.assertTrue(all(first_paths.values()))
        self.enterContext(patch("vntts.app.list_windows", return_value=[first, second]))

        def open_tray():
            tray = TrayApplication(
                self.application,
                load_app_settings(path, environment={}),
                controller_factory=AppController,
                profile_store=GameProfileStore.load(root / "profiles.json"),
            )
            tray.live_stop_runner.thread_pool = ImmediateTaskPool()
            tray.configuration_runner.thread_pool = ImmediateTaskPool()
            return tray

        tray = open_tray()

        def wait_for_settings():
            self.wait_until(
                lambda: (
                    not tray.configuration_runner.active
                    and not tray.live_stop_runner.active
                    and tray.controller.settings == tray.settings
                )
            )

        def select(window, *, in_settings=False):
            if in_settings:
                edit_settings(
                    lambda dialog: dialog.game_window.setCurrentText(window.title)
                )
            else:
                tray.dashboard.game_window_requested.emit(window)
            wait_for_settings()
            self.assertEqual(tray.settings.game_window_title, window.title)

        def check_content(expected):
            for settings in (
                tray.settings,
                tray.controller.settings,
                load_app_settings(path, environment={}),
            ):
                self.assertEqual(
                    {
                        name: getattr(settings, name)
                        for name in content_path_setting_names
                    },
                    expected,
                )
                self.assertEqual(settings.output_volume_percent, 64)
                self.assertEqual(settings.speech_rate_percent, 110)
                self.assertTrue(settings.compact_controls)

        def edit_settings(edit):
            dialog = tray._create_settings_dialog()
            dialog.pack_check.runner.thread_pool = ImmediateTaskPool()

            def edit_and_accept():
                edit(dialog)
                dialog.validate_and_accept()
                self.wait_until(lambda: not dialog.pack_check.runner.active)
                self.assertEqual(
                    dialog.result(),
                    QDialog.DialogCode.Accepted,
                    dialog.validation_summary.toPlainText(),
                )
                return dialog.result()

            with (
                patch.object(tray, "_create_settings_dialog", return_value=dialog),
                patch.object(dialog, "exec", side_effect=edit_and_accept),
            ):
                tray.open_settings()
                wait_for_settings()
            delete_dialog(dialog)

        empty_paths = dict.fromkeys(content_path_setting_names)
        select(second)
        check_content(empty_paths)
        select(first)
        check_content(first_paths)
        tray.shutdown()
        tray = open_tray()
        check_content(first_paths)
        select(second)
        check_content(empty_paths)
        edit_settings(lambda dialog: dialog.game_pack.setText(str(second_pack)))
        imported_second = apply_game_pack(AppSettings(), str(second_pack))
        second_paths = {
            name: getattr(imported_second, name) for name in content_path_setting_names
        }
        check_content(second_paths)
        select(first, in_settings=True)
        check_content(first_paths)
        tray.shutdown()
        tray = open_tray()
        select(second, in_settings=True)
        check_content(second_paths)
        edit_settings(lambda dialog: dialog.game_pack.clear())
        check_content(empty_paths)
        select(first)
        check_content(first_paths)
        tray.shutdown()
        tray = open_tray()
        select(second)
        check_content(empty_paths)
        select(first)
        check_content(first_paths)

    def test_window_choice_invalidates_pending_start_and_scope(self):
        controller = Mock(is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        generation = tray._begin_controller_lifecycle()
        tray.lifecycle.reading_start = ReadingStart(generation, start_live=True)
        tray.live_scope.runner.thread_pool = ManualThreadPool()
        tray.live_scope.identify()
        cancellation = tray.live_scope.request.cancellation
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        chosen = WindowInfo(42, "Chosen game", 123)
        with (
            patch("vntts.app.list_windows", return_value=[chosen]),
            patch.object(tray, "_start_configuration_apply") as apply,
        ):
            tray.choose_capture_source(chosen)
            self.assertTrue(cancellation.is_set())
            self.assertFalse(tray.session_owner.is_current(generation))
            self.assertIsNone(tray.lifecycle.reading_start)
            tray.reading_startup.finished(True, None)
            pool.run_next()
            self.wait_until(lambda: apply.called)
        controller.toggle_live.assert_not_called()
        self.assertFalse(tray.lifecycle.ready)

    def test_window_choice_on_cold_controller_only_rebinds_capture_without_loading_speech(
        self,
    ):
        speech_factory = Mock()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=speech_factory, **options
            ),
        )
        tray.live_stop_runner.thread_pool = ImmediateTaskPool()
        tray.configuration_runner.thread_pool = ImmediateTaskPool()
        chosen = WindowInfo(42, "Chosen game", 123)
        tray.set_dialog("Vertin", "A line from the previous game.")
        with (
            patch(
                "vntts.app.list_windows",
                return_value=[WindowInfo(5, chosen.title, 123), chosen],
            ),
            patch.object(tray.controller, "prepare_startup") as prepare,
            patch.object(tray.controller, "start") as start,
        ):
            tray.choose_capture_source(chosen)
            self.wait_until(
                lambda: tray.controller.settings.game_window_title == chosen.title
            )
        speech_factory.assert_not_called()
        prepare.assert_not_called()
        start.assert_not_called()
        self.assertIsNone(tray.controller.speech_backend)
        self.assertIsNone(tray.controller.live_reader)
        self.assertFalse(tray.lifecycle.ready)
        self.assertFalse(tray.lifecycle.busy)
        self.assertIsInstance(tray.controller.capture_target, WindowCaptureTarget)
        self.assertEqual(tray.controller.capture_target.window_title, chosen.title)
        self.assertEqual(tray.controller.capture_target.selected_window, chosen)
        self.assertTrue(tray.dashboard.dialogue_card.isHidden())
        tray.run_onboarding()
        wizard = tray.reading_setup.wizard
        self.assertIs(
            wizard.calibration_page.capture_target_factory(chosen.title),
            tray.controller.capture_target,
        )
        self.assertIsNone(
            wizard.calibration_page.capture_target_factory(
                "Manually typed game"
            ).selected_window
        )
        self.assertEqual(wizard.current_page_index, 0)
        wizard.reject()
        with patch("vntts.onboarding_ui.CalibrationPage.calibrate") as capture:
            tray.run_onboarding(start_live=True)
            wizard = tray.reading_setup.wizard
            self.assertIs(
                wizard.pages[wizard.current_page_index], wizard.calibration_page
            )
            capture.assert_called_once_with()
        wizard.previous_page()
        self.assertIs(
            wizard.pages[wizard.current_page_index], wizard.configuration_page
        )
        self.assertEqual(
            wizard.configuration_page.game_window.currentText(), chosen.title
        )
        wizard.reject()

    def test_failed_window_write_after_cancelling_initialization_keeps_controls_truthful(
        self,
    ):
        original = AppSettings(capture_mode="window", game_window_title="Original")
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        tray.live_stop_runner.thread_pool = pool
        generation = tray._begin_controller_lifecycle()
        tray.lifecycle.reading_start = ReadingStart(generation, start_live=True)
        tray.reading_startup.runner.start(
            tray.session_owner.start, generation, settings=original
        )
        chosen = WindowInfo(42, "Chosen game", 123)
        with (
            patch("vntts.app.list_windows", return_value=[chosen]),
            patch.object(tray, "_save_settings_candidate", side_effect=OSError("disk")),
            patch.object(tray.controller, "start") as start,
        ):
            tray.choose_capture_source(chosen)
            pool.run_next()
            self.application.processEvents()
            pool.run_next()
            self.wait_until(lambda: "Unable to save" in tray.status_action.text())
        start.assert_not_called()
        self.assertFalse(tray.lifecycle.ready)
        self.assertFalse(tray.lifecycle.busy)
        self.assertFalse(tray.controller.is_ready)
        self.assertIsNone(tray.lifecycle.reading_start)
        self.assertEqual(tray.settings, original)
        self.assertEqual(
            tray.dashboard.game_window.currentText(), original.game_window_title
        )
        self.assertTrue(tray.dashboard.game_window.isEnabled())

    def test_window_choice_waits_for_open_setup_and_voice_editors(self):
        chosen = WindowInfo(42, "Chosen game", 123)
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Original"),
            controller_factory=Mock(return_value=Mock()),
        )
        for editor in ("onboarding_wizard", "narrator_dialog"):
            with self.subTest(editor=editor):
                if editor == "narrator_dialog":
                    tray.voice_editor.attach(Mock(), initial=tray.settings)
                else:
                    tray.reading_setup.wizard = Mock()
                try:
                    with patch.object(tray, "_stop_live_then") as stop:
                        tray.choose_capture_source(chosen)
                    stop.assert_not_called()
                    self.assertEqual(tray.settings.game_window_title, "Original")
                    self.assertEqual(
                        tray.dashboard.game_window.currentText(), "Original"
                    )
                    self.assertIn("Finish or cancel", tray.status_action.text())
                finally:
                    tray.voice_editor.current = None
                    tray.reading_setup.wizard = None

    def test_window_choice_waits_for_runtime_model_loading(self):
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Original"),
            controller_factory=Mock(return_value=Mock()),
        )
        tray._begin_controller_lifecycle()
        with patch.object(tray, "_stop_live_then") as stop:
            tray.choose_capture_source(WindowInfo(42, "Chosen game", 123))
        stop.assert_not_called()
        self.assertEqual(tray.settings.game_window_title, "Original")
        self.assertIn("updating", tray.status_action.text())

    def test_settings_keeps_scene_choice_on_profile_left_before_save(self):
        from vntts.profiles import resolve_story_region
        from vntts.profiles_ui import GameProfilesDialog

        root = Path(os.environ["VNTTS_SETTINGS_FILE"]).parent
        dialogue = DialogRegion(0.1, 0.6, 0.8, 0.3)
        scene = DialogRegion(0, 0.2, 1, 0.8)
        split = OCRRegions(
            speaker=DialogRegion(0.1, 0.61, 0.3, 0.07),
            dialogue=DialogRegion(0.1, 0.7, 0.8, 0.2),
        )
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                settings = AppSettings(
                    capture_mode="window",
                    game_window_title="Game",
                    discover_text_layouts=not enabled,
                    onboarding_completed=True,
                )
                store = GameProfileStore(root / f"profiles-{enabled}.json")
                profile = store.create(
                    "Game",
                    settings,
                    region=dialogue,
                    ocr_regions=split,
                    story_region=DialogRegion(0, 0, 1, 1),
                )
                tray = TrayApplication(
                    self.application,
                    profile.apply(settings),
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=store,
                )
                dialog = tray._create_settings_dialog()
                dialog.read_map_content.setChecked(False)
                dialog.select_draft_areas(ReadingAreas(dialogue, scene, enabled))
                dialog.capture_mode.setCurrentIndex(
                    dialog.capture_mode.findData("screen")
                )
                dialog.select_draft_areas(ReadingAreas(dialogue, scene, not enabled))
                dialog.validate_and_accept()
                self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
                with patch.object(tray, "_start_configuration_apply"):
                    tray._accept_settings(dialog, dialog.area_edits)
                selected = tray.settings
                self.assertIsNone(selected.active_profile_id)
                self.assertEqual(
                    load_app_settings(
                        tray._settings_path, environment={}
                    ).discover_text_layouts,
                    not enabled,
                )

                reopened = GameProfileStore.load(store.path)
                profiles = GameProfilesDialog(selected, reopened)
                self.addCleanup(delete_dialog, profiles)
                profiles.use_profile()
                restored = profiles.settings()
                self.assertEqual(restored.active_profile_id, profile.id)
                self.assertEqual(resolve_story_region(restored, reopened), scene)
                self.assertEqual(reopened.get(profile.id).ocr_regions, split)
                self.assertEqual(restored.discover_text_layouts, enabled)
                self.assertFalse(restored.read_map_content)
                # Returning via window selection also reuses the saved OCR split.
                tray._save_capture_selection(
                    selected.updated(capture_mode="window", game_window_title="Game")
                )
                self.assertEqual(
                    load_ocr_regions(os.environ["VNTTS_DIALOG_REGION_FILE"]), split
                )
                tray.shutdown()

    def test_window_choice_preserves_old_profile_and_clears_global_story_binding(self):
        from vntts.ocr.regions import save_story_region
        from vntts.profiles import resolve_story_region

        original = AppSettings(capture_mode="window", game_window_title="Original")
        region = DialogRegion(0, 0, 1, 1)
        region_path = Path(os.environ["VNTTS_DIALOG_REGION_FILE"])
        save_story_region(
            region,
            region_path,
            capture_mode="window",
            game_window_title=original.game_window_title,
        )
        with TemporaryDirectory() as directory:
            store = GameProfileStore(Path(directory) / "profiles.json")
            profile = store.create("Game", original)
            store.update_story_region(profile.id, region)
            tray = TrayApplication(
                self.application,
                original.updated(active_profile_id=profile.id),
                controller_factory=Mock(return_value=Mock()),
                profile_store=store,
            )
            chosen = WindowInfo(42, "Chosen game", 123)
            with (
                patch("vntts.app.list_windows", return_value=[chosen]),
                patch.object(tray, "_start_configuration_apply"),
            ):
                tray._apply_capture_source(chosen)
            saved_profile = GameProfileStore.load(store.path).get(profile.id)
            self.assertEqual(
                saved_profile.game_window_title, original.game_window_title
            )
            self.assertEqual(saved_profile.story_region, region)
            self.assertIsNone(tray.settings.active_profile_id)
            self.assertIsNone(resolve_story_region(tray.settings, store))
            self.assertNotIn("story_region", json.loads(region_path.read_text()))

    def test_new_game_requires_dialogue_setup_on_cold_and_ready_controller(self):
        for ready in (False, True):
            with self.subTest(ready=ready):
                original = AppSettings(
                    onboarding_completed=True,
                    capture_mode="window",
                    game_window_title="Original",
                    live_sequence_mode="off",
                )
                controller = Mock(
                    settings=original, is_ready=ready, is_live_running=False
                )
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(ready)
                chosen = WindowInfo(42, "Different game", 123)
                with (
                    patch("vntts.app.list_windows", return_value=[chosen]),
                    patch.object(tray, "_start_configuration_apply"),
                ):
                    tray._apply_capture_source(chosen)
                controller.settings = tray.settings
                tray.set_ready(ready)
                self.assertFalse(tray.settings.onboarding_completed)
                self.assertFalse(
                    load_app_settings(
                        tray._settings_path, environment={}
                    ).onboarding_completed
                )
                self.assertFalse(tray.reading_controls.state().can_read)
                self.assertEqual(
                    tray.dashboard.prepare_reading_button.text(), "Set up and start"
                )
                self.assertFalse(tray.dashboard.prepare_reading_button.isHidden())
                with (
                    patch.object(tray, "run_onboarding") as setup,
                    patch.object(tray.live_scope, "start") as start,
                ):
                    self.assertFalse(tray.toggle_live())
                    setup.assert_called_once_with(
                        reading_settings=None, start_live=True
                    )
                    start.assert_not_called()

    def test_same_target_rebinding_keeps_completed_dialogue_setup(self):
        from vntts.ocr.regions import save_story_region
        from vntts.profiles import resolve_story_region

        for use_profile in (False, True):
            for source in ("picker", "settings"):
                with (
                    self.subTest(use_profile=use_profile, source=source),
                    TemporaryDirectory() as directory,
                ):
                    original = AppSettings(
                        onboarding_completed=True,
                        capture_mode="window",
                        game_window_title="Game",
                    )
                    region = DialogRegion(0, 0, 1, 1)
                    region_path = Path(os.environ["VNTTS_DIALOG_REGION_FILE"])
                    save_dialog_region(region, region_path)
                    save_story_region(
                        region,
                        region_path,
                        capture_mode="window",
                        game_window_title="Game",
                    )
                    store = GameProfileStore(Path(directory) / "profiles.json")
                    if use_profile:
                        profile = store.create("Saved game", original, region=region)
                        store.update_story_region(profile.id, region)
                        original = original.updated(active_profile_id=profile.id)
                    tray = TrayApplication(
                        self.application,
                        original,
                        controller_factory=Mock(return_value=Mock(settings=original)),
                        profile_store=store,
                    )
                    with patch.object(tray, "_start_configuration_apply"):
                        if source == "picker":
                            chosen = WindowInfo(42, "GAME", 123)
                            with patch("vntts.app.list_windows", return_value=[chosen]):
                                tray._apply_capture_source(chosen)
                        else:
                            dialog = Mock()
                            dialog.exec.return_value = QDialog.DialogCode.Accepted
                            dialog.settings.return_value = original.updated(
                                game_window_title=" GAME "
                            )
                            with (
                                patch.object(
                                    tray, "_create_settings_dialog", return_value=dialog
                                ),
                                patch.object(
                                    tray, "_needs_modal_stop", return_value=False
                                ),
                            ):
                                tray.open_settings()
                    self.assertTrue(tray.settings.onboarding_completed)
                    self.assertEqual(tray.settings.game_window_title, "Game")
                    self.assertEqual(resolve_story_region(tray.settings, store), region)
                    saved = load_app_settings(tray._settings_path, environment={})
                    self.assertTrue(saved.onboarding_completed)
                    self.assertEqual(
                        resolve_story_region(saved, GameProfileStore.load(store.path)),
                        region,
                    )

    def test_settings_capture_change_requires_new_dialogue_setup(self):
        for mode, title, requires_setup in (
            ("window", "Other game", True),
            ("screen", None, True),
            ("window", " GAME ", False),
        ):
            with self.subTest(mode=mode, title=title):
                original = AppSettings(
                    onboarding_completed=True,
                    capture_mode="window",
                    game_window_title="Game",
                )
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=Mock(settings=original)),
                )
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = original.updated(
                    capture_mode=mode, game_window_title=title
                )
                tray.set_ready(True)
                with (
                    patch.object(tray, "_create_settings_dialog", return_value=dialog),
                    patch.object(tray, "_needs_modal_stop", return_value=False),
                    patch.object(tray, "_start_configuration_apply"),
                ):
                    tray.open_settings()
                self.assertEqual(tray.settings.onboarding_completed, not requires_setup)
                self.assertEqual(
                    tray.reading_controls.state().ready, not requires_setup
                )

    def test_window_choice_rejects_missing_replaced_and_ambiguous_windows(self):
        chosen = WindowInfo(42, "Chosen game", 123)
        cases = ([], [WindowInfo(42, chosen.title, 456)], [chosen, chosen])
        for windows in cases:
            with self.subTest(windows=windows):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock()),
                )
                with (
                    patch("vntts.app.list_windows", return_value=windows),
                    patch.object(tray, "_save_settings_candidate") as save,
                    patch.object(tray, "_start_configuration_apply") as apply,
                ):
                    tray._apply_capture_source(chosen)
                save.assert_not_called()
                apply.assert_not_called()
                self.assertIsNone(tray.settings.game_window_title)
                self.assertIn("unavailable or", tray.status_action.text())

    def test_failed_window_choice_write_keeps_current_configuration(self):
        original = AppSettings(capture_mode="window", game_window_title="Original")
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=Mock()),
        )
        chosen = WindowInfo(42, "Chosen game", 123)
        with (
            patch("vntts.app.list_windows", return_value=[chosen]),
            patch.object(tray, "_save_settings_candidate", side_effect=OSError("disk")),
            patch.object(tray, "_start_configuration_apply") as apply,
        ):
            tray._apply_capture_source(chosen)
        self.assertEqual(tray.settings, original)
        apply.assert_not_called()
        self.assertIn("Unable to save", tray.status_action.text())

    def test_reselecting_current_game_window_can_replace_stale_process_identity(self):
        chosen = WindowInfo(42, "Chosen game", 123)
        target = WindowCaptureTarget(chosen.title, Mock())
        target.bind_window(WindowInfo(42, chosen.title, 99))
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title=chosen.title),
            controller_factory=Mock(return_value=Mock(capture_target=target)),
        )
        with patch.object(tray, "_stop_live_then") as stop:
            tray.dashboard.game_window_requested.emit(chosen)
        stop.assert_called_once()
        self.assertEqual(stop.call_args.args[0].args, (chosen,))

    def test_reselecting_bound_game_window_does_not_stop_narration(self):
        chosen = WindowInfo(42, "Chosen game", 123)
        target = WindowCaptureTarget(chosen.title, Mock())
        target.bind_window(chosen)
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title=chosen.title),
            controller_factory=Mock(return_value=Mock(capture_target=target)),
        )
        with patch.object(tray, "_stop_live_then") as stop:
            tray.dashboard.game_window_requested.emit(chosen)
        stop.assert_not_called()

    def test_game_window_enumeration_os_error_keeps_previous_configuration(self):
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Original"),
            controller_factory=Mock(return_value=Mock()),
        )
        with (
            patch("vntts.app.list_windows", side_effect=OSError("enumeration failed")),
            patch.object(tray, "_save_settings_candidate") as save,
        ):
            tray._apply_capture_source(WindowInfo(42, "Chosen game", 123))
        save.assert_not_called()
        self.assertEqual(tray.settings.game_window_title, "Original")
        self.assertIn("enumeration failed", tray.status_action.text())

    def test_dashboard_can_toggle_auto_advance_while_reading(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=False,
            ),
            controller_factory=Mock(return_value=controller),
        )

        tray_application.set_status("Existing reading status")
        tray_application.dashboard.auto_advance_check.setChecked(True)

        self.assertTrue(tray_application.auto_advance_action.isChecked())
        self.assertTrue(tray_application.settings.auto_advance_enabled)
        controller.set_auto_advance_enabled.assert_called_once_with(True)
        tray_application.auto_advance_action.setChecked(False)
        self.assertFalse(tray_application.dashboard.auto_advance_check.isChecked())
        self.assertFalse(tray_application.settings.auto_advance_enabled)
        self.assertFalse(
            load_app_settings(
                tray_application._settings_path, environment={}
            ).auto_advance_enabled
        )
        tray_application._save_settings_candidate(tray_application.settings)
        settings_events = [
            event
            for event in tray_application.support_log.snapshot()
            if event["level"] == "settings"
        ]
        self.assertEqual(
            [event["message"] for event in settings_events],
            ["Auto advance enabled", "Auto advance disabled"],
        )
        self.assertTrue(all(event["recorded_at"] for event in settings_events))
        self.assertEqual(
            tray_application.status_action.text(), "Existing reading status"
        )
        tray_application.shutdown()

    def test_auto_advance_waits_for_running_configuration_apply(self):
        controller = Mock()
        controller.settings = AppSettings(capture_mode="screen")
        tray_application = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", auto_advance_enabled=False),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.lifecycle.busy = True
        tray_application._update_auto_advance_action()

        self.assertFalse(tray_application.dashboard.auto_advance_check.isEnabled())
        self.assertFalse(tray_application.auto_advance_action.isEnabled())
        with patch("vntts.app.TrayApplication._save_settings_candidate") as save:
            tray_application.toggle_auto_advance(True)

        save.assert_not_called()
        controller.set_auto_advance_enabled.assert_not_called()
        self.assertFalse(tray_application.settings.auto_advance_enabled)
        self.assertFalse(tray_application.dashboard.auto_advance_check.isChecked())
        self.assertIn(
            "Try again when ready",
            tray_application.dashboard.auto_advance_reason.text(),
        )

        tray_application.lifecycle.busy = False
        tray_application._update_auto_advance_action()
        self.assertTrue(tray_application.dashboard.auto_advance_check.isEnabled())
        tray_application.shutdown()

    def test_failed_dashboard_auto_advance_write_restores_checkbox(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", auto_advance_enabled=False),
            controller_factory=Mock(return_value=controller),
        )

        with patch(
            "vntts.app.TrayApplication._save_settings_candidate",
            side_effect=OSError("read-only directory"),
        ):
            tray_application.dashboard.auto_advance_check.setChecked(True)

        self.assertFalse(tray_application.dashboard.auto_advance_check.isChecked())
        self.assertFalse(tray_application.auto_advance_action.isChecked())
        self.assertFalse(tray_application.settings.auto_advance_enabled)
        controller.set_auto_advance_enabled.assert_not_called()
        self.assertFalse(
            any(
                event["level"] == "settings"
                for event in tray_application.support_log.snapshot()
            )
        )
        tray_application.shutdown()

    def test_failed_auto_advance_write_restores_action_without_runtime_change(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
                auto_advance_enabled=False,
            ),
            controller_factory=Mock(return_value=controller),
        )

        with patch(
            "vntts.app.TrayApplication._save_settings_candidate",
            side_effect=OSError("read-only directory"),
        ):
            tray_application.auto_advance_action.setChecked(True)

        self.assertFalse(tray_application.auto_advance_action.isChecked())
        self.assertFalse(tray_application.dashboard.auto_advance_check.isChecked())
        self.assertFalse(tray_application.settings.auto_advance_enabled)
        controller.set_auto_advance_enabled.assert_not_called()
        self.assertIn(
            "read-only directory", tray_application.auto_advance_reason_action.text()
        )
        self.assertIn(
            "read-only directory", tray_application.dashboard.auto_advance_reason.text()
        )
        with patch("vntts.app.TrayApplication._save_settings_candidate"):
            tray_application.auto_advance_action.setChecked(True)
        self.assertNotIn(
            "read-only directory", tray_application.dashboard.auto_advance_reason.text()
        )
        tray_application.shutdown()

    def test_tray_rejects_auto_advance_without_capture_authority(self):
        cases = (
            ("screen", "audio-auto", "selected game window"),
            ("window", "audio-manual", "never sends advance keys"),
        )
        for capture_mode, sequence_mode, expected_reason in cases:
            with self.subTest(capture_mode=capture_mode, sequence_mode=sequence_mode):
                controller = Mock()
                controller_factory = Mock(return_value=controller)
                tray_application = TrayApplication(
                    self.application,
                    AppSettings(
                        capture_mode=capture_mode,
                        game_window_title="Reverse: 1999",
                        live_sequence_mode=sequence_mode,
                        auto_advance_enabled=True,
                    ),
                    controller_factory=controller_factory,
                )

                self.assertFalse(tray_application.auto_advance_action.isEnabled())
                self.assertTrue(tray_application.auto_advance_action.isChecked())
                self.assertFalse(
                    tray_application.dashboard.auto_advance_check.isEnabled()
                )
                self.assertTrue(
                    tray_application.dashboard.auto_advance_check.isChecked()
                )
                self.assertTrue(tray_application.auto_advance_reason_action.isVisible())
                self.assertIn(
                    expected_reason,
                    tray_application.auto_advance_reason_action.text(),
                )
                with patch(
                    "vntts.app.TrayApplication._save_settings_candidate"
                ) as save:
                    tray_application.toggle_auto_advance(True)
                save.assert_not_called()
                controller.set_auto_advance_enabled.assert_not_called()
                self.assertTrue(tray_application.auto_advance_action.isChecked())
                self.assertTrue(tray_application.settings.auto_advance_enabled)
                tray_application.shutdown()

    def test_failed_profile_asset_and_compact_writes_do_not_publish(self):
        original = AppSettings(compact_controls=False)
        candidate = original.updated(game_window_title="Changed")
        dialog_cases = (
            ("GameProfilesDialog", "open_profiles"),
            ("AssetManagerDialog", "open_assets"),
        )
        for dialog_name, method_name in dialog_cases:
            with self.subTest(method=method_name):
                controller = Mock(settings=original)
                tray_application = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = candidate
                with (
                    patch(f"vntts.app.{dialog_name}", return_value=dialog),
                    patch.object(
                        tray_application.profile_store,
                        "get",
                        return_value=Mock(
                            dialog_region=DialogRegion(0.1, 0.6, 0.8, 0.3)
                        ),
                    ),
                    patch(
                        "vntts.app.TrayApplication._save_settings_candidate",
                        side_effect=OSError("disk full"),
                    ),
                ):
                    getattr(tray_application, method_name)()

                self.assertIs(tray_application.settings, original)
                controller.apply_settings.assert_not_called()
                self.assertFalse(tray_application.profile_restart_runner.active)
                self.assertIn("disk full", tray_application.status_action.text())
                tray_application.shutdown()

        tray_application = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=Mock(settings=original)),
        )
        with patch(
            "vntts.app.TrayApplication._save_settings_candidate",
            side_effect=OSError("disk full"),
        ):
            tray_application._save_compact_preference(True)
        self.assertIs(tray_application.settings, original)
        self.assertIn("disk full", tray_application.status_action.text())
        tray_application.shutdown()

    def test_live_diagnostics_refresh_captures_a_fresh_snapshot(self):
        stale = DiagnosticSnapshot(None, text="Already captured")
        fresh = DiagnosticSnapshot(None, text="Fresh capture")
        controller = Mock()
        controller.is_live_running = True
        controller.get_latest_diagnostic.return_value = stale
        controller.inspect_current_dialog.return_value = fresh
        controller.commit_diagnostic_snapshot.return_value = fresh
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        diagnostics_dialog = Mock(refresh_in_flight=True)
        tray_application.live_diagnostics.dialog = diagnostics_dialog

        with (
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True, "accessibility": True},
            ),
            patch(
                "vntts.reading.ui.diagnostics.QTimer.singleShot",
                side_effect=lambda _delay, *args: args[-1](),
            ),
        ):
            tray_application.live_diagnostics.refresh()
            self.wait_until(lambda: not tray_application.live_diagnostics.runner.active)

        controller.inspect_current_dialog.assert_called_once_with(
            notify=False, publish=False, cancel=ANY
        )
        controller.commit_diagnostic_snapshot.assert_called_once_with(fresh)
        diagnostics_dialog.set_snapshot.assert_called_once_with(fresh)
        diagnostics_dialog.conceal_for_capture.assert_called_once_with()
        tray_application.shutdown()

    def test_manual_diagnostics_hides_window_before_capture(self):
        controller = Mock()
        controller.is_live_running = False
        controller.commit_diagnostic_snapshot.side_effect = lambda snapshot: snapshot
        controller.inspect_current_dialog.return_value = DiagnosticSnapshot(
            None,
            text="Fresh manual capture",
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        diagnostics_dialog = Mock()
        tray_application.live_diagnostics.dialog = diagnostics_dialog

        with (
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True, "accessibility": True},
            ),
            patch(
                "vntts.reading.ui.diagnostics.QTimer.singleShot",
                side_effect=lambda _delay, *args: args[-1](),
            ),
        ):
            tray_application.live_diagnostics.refresh()
            self.wait_until(lambda: not tray_application.live_diagnostics.runner.active)

        diagnostics_dialog.conceal_for_capture.assert_called_once_with()
        controller.inspect_current_dialog.assert_called_once_with(
            notify=False, publish=False, cancel=ANY
        )
        tray_application.shutdown()

    def test_diagnostic_refresh_keeps_latest_result_and_drops_after_close(self):

        pool = ManualThreadPool()
        controller = Mock()
        controller.commit_diagnostic_snapshot.side_effect = lambda snapshot: snapshot
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        diagnostics_dialog = Mock(refresh_in_flight=True)
        tray_application.live_diagnostics.dialog = diagnostics_dialog
        tray_application.live_diagnostics.runner.thread_pool = pool
        tray_application.live_diagnostics.runner.start(
            lambda: DiagnosticSnapshot(None, text="Stale capture")
        )
        tray_application.live_diagnostics.runner.start(
            lambda: DiagnosticSnapshot(None, text="Latest capture")
        )

        pool.tasks.pop(0).run()
        self.application.processEvents()
        diagnostics_dialog.set_snapshot.assert_not_called()

        pool.tasks.pop(0).run()
        self.application.processEvents()
        diagnostics_dialog.set_snapshot.assert_called_once()

        diagnostics_dialog.reset_mock()
        tray_application.live_diagnostics.runner.start(
            lambda: DiagnosticSnapshot(None, text="Closed capture")
        )
        tray_application.live_diagnostics._retire()
        pool.tasks.pop(0).run()
        self.application.processEvents()

        diagnostics_dialog.set_snapshot.assert_not_called()
        tray_application.shutdown()

    def test_closed_diagnostics_dialog_drops_its_pending_result(self):

        pool = ManualThreadPool()
        controller = AppController(AppSettings())
        controller.commit_diagnostic_snapshot(
            DiagnosticSnapshot(None, text="Current capture")
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.live_diagnostics.runner.thread_pool = pool
        tray_application.live_diagnostics.open()
        dialog = tray_application.live_diagnostics.dialog

        with (
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True, "accessibility": True},
            ),
            patch(
                "vntts.reading.ui.diagnostics.QTimer.singleShot",
                side_effect=lambda _delay, *args: args[-1](),
            ),
            patch.object(dialog, "set_snapshot") as set_snapshot,
        ):
            dialog.request_refresh()
            dialog.close()
            with patch(
                "vntts.dialog_capture.analyze_dialog_snapshot",
                side_effect=lambda *_args, diagnostic_handler, **_kwargs: (
                    diagnostic_handler(DiagnosticSnapshot(None, text="Closed capture"))
                ),
            ) as inspect:
                pool.tasks.pop(0).run()
            inspect.assert_not_called()
            self.application.processEvents()

        self.assertFalse(tray_application.live_diagnostics.runner.active)
        self.assertEqual(controller.get_latest_diagnostic().text, "Current capture")
        set_snapshot.assert_not_called()
        tray_application.shutdown()

    def test_diagnostics_retry_invalidates_worker_before_deferred_launch(self):

        pool = ManualThreadPool()
        controller = Mock()
        controller.get_latest_diagnostic.return_value = None
        controller.inspect_current_dialog.side_effect = (
            DiagnosticSnapshot(None, text="Obsolete capture"),
            DiagnosticSnapshot(None, text="Retry capture"),
        )
        controller.commit_diagnostic_snapshot.side_effect = lambda snapshot: snapshot
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.live_diagnostics.runner.thread_pool = pool
        tray.live_diagnostics.open()
        dialog = tray.live_diagnostics.dialog
        pending = []
        try:
            with (
                patch(
                    "vntts.reading.ui.diagnostics.macos_permission_warnings",
                    return_value=[],
                ),
                patch(
                    "vntts.reading.ui.diagnostics.get_macos_permission_status",
                    return_value={"screen_capture": True},
                ),
                patch(
                    "vntts.reading.ui.diagnostics.QTimer.singleShot",
                    side_effect=lambda _delay, *args: pending.append(args[-1]),
                ),
            ):
                dialog.request_refresh()
                pending.pop()()
                # Finish the first inspection without delivering its queued Qt result.
                with ThreadPoolExecutor(max_workers=1) as worker:
                    worker.submit(pool.run_next).result(timeout=3)
                dialog._refresh_timed_out(dialog.refresh_generation)
                dialog.request_refresh()
                self.application.processEvents()
                controller.commit_diagnostic_snapshot.assert_not_called()
                self.assertTrue(dialog.refresh_in_flight)

                pending.pop()()
                pool.tasks.pop().run()
                self.application.processEvents()
                self.assertEqual(dialog.text.text(), "Retry capture")
                self.assertFalse(dialog.refresh_in_flight)

                controller.inspect_current_dialog.reset_mock()
                dialog.request_refresh()
                dialog._refresh_timed_out(dialog.refresh_generation)
                pending.pop()()
                self.assertEqual(pool.tasks, [])
                controller.inspect_current_dialog.assert_not_called()
        finally:
            tray.shutdown()
            dialog.deleteLater()

    def test_closed_diagnostics_dialog_cancels_deferred_capture(self) -> None:
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock(refresh_in_flight=True)
        tray_application.live_diagnostics.dialog = dialog
        runner = Mock(active=False)
        tray_application.live_diagnostics.runner = runner
        callbacks = []

        with (
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True, "accessibility": True},
            ),
            patch(
                "vntts.reading.ui.diagnostics.QTimer.singleShot",
                side_effect=lambda _delay, *args: callbacks.append(args[-1]),
            ),
        ):
            tray_application.live_diagnostics.refresh()
            tray_application.live_diagnostics._retire()
            callbacks.pop()()

        runner.start.assert_not_called()
        tray_application.shutdown()

    def test_diagnostics_close_cancels_delayed_capture_before_worker_starts(self):
        controller = Mock()
        controller.get_latest_diagnostic.return_value = None
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.live_diagnostics.open()
        dialog = tray_application.live_diagnostics.dialog
        pending = []

        with (
            patch(
                "vntts.reading.ui.diagnostics.get_macos_permission_status",
                return_value={"screen_capture": True, "accessibility": True},
            ),
            patch(
                "vntts.reading.ui.diagnostics.QTimer.singleShot",
                side_effect=lambda _delay, *args: pending.append(args[-1]),
            ),
        ):
            dialog.request_refresh()
            dialog.close()
            self.application.processEvents()
            pending.pop()()

        controller.inspect_current_dialog.assert_not_called()
        self.assertFalse(tray_application.live_diagnostics.runner.active)
        tray_application.shutdown()

    def test_empty_diagnostics_result_is_reported(self) -> None:
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        dialog = Mock(refresh_in_flight=True)
        tray_application.live_diagnostics.dialog = dialog

        tray_application.live_diagnostics._finished(None, None)

        dialog.set_warning.assert_called_once()
        self.assertIn("no result", dialog.set_warning.call_args.args[0])
        tray_application.shutdown()

    def test_live_diagnostics_update_does_not_complete_manual_refresh(self):
        controller = Mock()
        controller.commit_diagnostic_snapshot.side_effect = lambda snapshot: snapshot
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock(refresh_in_flight=True)
        tray_application.live_diagnostics.dialog = dialog
        live = DiagnosticSnapshot(None, text="Older live update")
        manual = DiagnosticSnapshot(None, text="Fresh manual capture")

        controller.get_latest_diagnostic.return_value = live
        tray_application.live_diagnostics.update(live)
        dialog.set_snapshot.assert_not_called()
        tray_application.live_diagnostics._finished(manual, None)

        dialog.set_snapshot.assert_called_once_with(manual)
        tray_application.shutdown()

    def test_open_diagnostics_keeps_permission_warning_with_existing_snapshot(self):
        controller = Mock()
        controller.get_latest_diagnostic.return_value = DiagnosticSnapshot(
            None, text="Earlier captured dialogue"
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )

        with patch(
            "vntts.reading.ui.diagnostics.macos_permission_warnings",
            return_value=["Screen Recording permission is missing"],
        ):
            tray_application.live_diagnostics.open()

        dialog = tray_application.live_diagnostics.dialog
        self.assertEqual(dialog.text.text(), "Earlier captured dialogue")
        self.assertIn("Screen Recording permission", dialog.warning.toPlainText())
        self.assertTrue(dialog.warning.isVisible())
        tray_application.shutdown()

    def test_reopening_diagnostics_does_not_discard_pending_capture(self):
        release = Event()
        controller = Mock()
        controller.commit_diagnostic_snapshot.side_effect = lambda snapshot: snapshot
        controller.get_latest_diagnostic.return_value = DiagnosticSnapshot(
            None, text="Previous capture"
        )

        def inspect(*, notify, publish, cancel):
            release.wait(10)
            return DiagnosticSnapshot(None, text="Fresh capture")

        controller.inspect_current_dialog.side_effect = inspect
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.live_diagnostics.open()
        dialog = tray_application.live_diagnostics.dialog

        try:
            with (
                patch(
                    "vntts.reading.ui.diagnostics.get_macos_permission_status",
                    return_value={"screen_capture": True, "accessibility": True},
                ),
                patch(
                    "vntts.reading.ui.diagnostics.QTimer.singleShot",
                    side_effect=lambda _ms, *args: args[-1](),
                ),
            ):
                dialog.request_refresh()
                self.wait_until(lambda: controller.inspect_current_dialog.called)
                self.assertFalse(dialog.isVisible())

                tray_application.live_diagnostics.open()
                self.assertTrue(dialog.refresh_in_flight)
                self.assertFalse(dialog.isVisible())

                release.set()
                self.wait_until(lambda: not dialog.refresh_in_flight)
            self.assertEqual(dialog.text.text(), "Fresh capture")
            self.assertTrue(dialog.isVisible())
        finally:
            release.set()
            tray_application.shutdown()

    def test_diagnostic_result_restores_concealed_window(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        from vntts.diagnostics_ui import DiagnosticsDialog

        diagnostics_dialog = DiagnosticsDialog()
        tray_application.live_diagnostics.dialog = diagnostics_dialog
        snapshot = DiagnosticSnapshot(None, text="Visible after capture")
        tray_application.controller.get_latest_diagnostic.return_value = snapshot
        try:
            for warning in (False, True):
                with self.subTest(warning=warning):
                    diagnostics_dialog.show()
                    diagnostics_dialog.conceal_for_capture()
                    if warning:
                        tray_application.live_diagnostics.warning("Window unavailable")
                    else:
                        tray_application.live_diagnostics.update(snapshot)
                        self.assertEqual(diagnostics_dialog.text.text(), snapshot.text)
                    self.assertTrue(diagnostics_dialog.isVisible())
                    self.assertFalse(diagnostics_dialog.concealed_for_capture)
        finally:
            tray_application.shutdown()
            diagnostics_dialog.deleteLater()

    def test_diagnostic_warning_routes_one_typed_recovery_action(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        diagnostics_dialog = Mock()
        tray_application.live_diagnostics.dialog = diagnostics_dialog
        remediation = ("settings", "Open Settings")

        with patch(
            "vntts.reading.ui.diagnostics.diagnostic_remediation",
            return_value=remediation,
        ):
            tray_application.live_diagnostics.warning("Window unavailable")

        diagnostics_dialog.set_warning.assert_called_once_with(
            "Window unavailable",
            remediation=remediation,
        )
        with patch.object(tray_application, "open_settings") as settings:
            tray_application.live_diagnostics._remediate("settings")
        settings.assert_called_once_with()
        tray_application.shutdown()

    def test_indexed_current_read_is_available_on_all_controls_without_position_picker(
        self,
    ):
        controller = Mock(is_live_running=True, is_one_shot_read_running=False)
        controller.runtime_control_snapshot.return_value = {
            "starting": False,
            "speaking": False,
            "queued": False,
        }
        controller.poll_live_sequence_status.return_value = LiveSequenceStatus(
            "audio-auto", "waiting-transition", indexed_current_event_id="event-111"
        )
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        try:
            tray.set_ready(True)
            self.assertTrue(tray.read_action.isEnabled())
            self.assertTrue(tray.dashboard.read_button.isEnabled())
            self.assertTrue(tray.compact_controller.read_button.isEnabled())
            self.assertEqual(tray.dashboard.read_button.text(), "Indexed line")
            with patch.object(tray, "choose_sequence_position") as picker:
                tray.read_once()
            controller.read_indexed_current_dialogue.assert_called_once_with()
            controller.read_once.assert_not_called()
            picker.assert_not_called()
        finally:
            tray.shutdown()

    def test_native_hotkey_callbacks_are_queued_on_the_qt_thread(self):
        actions = []
        controller = Mock(is_live_running=False, live_reader=None)
        controller.read_once.side_effect = lambda: actions.append(("read", get_ident()))
        tray = TrayApplication(
            self.application,
            AppSettings(read_hotkey="<ctrl>+j", live_hotkey="<ctrl>+k"),
            controller_factory=Mock(return_value=controller),
        )
        try:
            with (
                patch("vntts.app.sys.platform", "win32"),
                patch("vntts.app.keyboard.GlobalHotKeys") as listener_factory,
                patch.object(
                    tray.live_scope,
                    "start",
                    side_effect=lambda: actions.append(("live", get_ident())),
                ),
            ):
                tray.start_hotkeys()
                callbacks = listener_factory.call_args.args[0]

                with ThreadPoolExecutor(max_workers=1) as executor:
                    with patch.object(
                        tray.reading_controls,
                        "state",
                        return_value=RuntimeControlState(ready=True),
                    ):
                        executor.submit(callbacks["<ctrl>+j"]).result(timeout=2)
                        self.assertEqual(actions, [])
                        self.wait_until(lambda: bool(actions))
                        self.assertEqual(actions, [("read", get_ident())])

                        executor.submit(callbacks["<ctrl>+k"]).result(timeout=2)
                        self.assertEqual(actions, [("read", get_ident())])
                        self.wait_until(lambda: len(actions) == 2)

                    expected = [("read", get_ident()), ("live", get_ident())]
                    self.assertEqual(actions, expected)
                    for callback in callbacks.values():
                        executor.submit(callback).result(timeout=2)
                tray.shutdown()
                self.application.processEvents()
                self.assertEqual(actions, expected)
        finally:
            tray.shutdown()

    def test_hotkey_toggle_cannot_start_during_controller_reconfiguration(self):
        controller = Mock(is_live_running=False, live_reader=None)
        controller.toggle_live.return_value = True
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        try:
            tray.lifecycle.busy = True
            self.assertFalse(tray.toggle_live())
            controller.toggle_live.assert_not_called()
            controller.unresolved_live_speakers.assert_not_called()
        finally:
            tray.shutdown()

    def test_invalid_hotkey_replacement_preserves_the_current_listener(self):
        tray = TrayApplication(
            self.application,
            AppSettings(read_hotkey="<ctrl>+h", live_hotkey="<ctrl>+h"),
            controller_factory=Mock(return_value=Mock()),
        )
        current = Mock()
        tray.hotkey_listener = current
        try:
            with self.assertRaises(ValueError):
                tray.start_hotkeys()
            current.stop.assert_not_called()
            self.assertIs(tray.hotkey_listener, current)
        finally:
            tray.shutdown()

    def test_invalid_saved_hotkey_falls_back_without_preventing_startup(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(read_hotkey="not a hotkey"),
            controller_factory=Mock(return_value=controller),
        )

        with (
            patch("vntts.app.sys.platform", "win32"),
            patch("vntts.app.keyboard.GlobalHotKeys") as listener_factory,
        ):
            tray_application.start_hotkeys()

        registered_hotkeys = listener_factory.call_args.args[0]
        self.assertEqual(
            set(registered_hotkeys),
            {
                AppSettings().read_hotkey,
                AppSettings().live_hotkey,
            },
        )
        listener_factory.return_value.start.assert_called_once_with()
        tray_application.shutdown()

    def test_failed_hotkey_start_preserves_the_current_listener_and_reports_error(self):
        tray = TrayApplication(
            self.application,
            AppSettings(read_hotkey="<ctrl>+h", live_hotkey="<ctrl>+l"),
            controller_factory=Mock(return_value=Mock()),
        )
        current = Mock()
        tray.hotkey_listener = current
        try:
            for error in (
                RuntimeError("thread unavailable"),
                OSError("listener unavailable"),
            ):
                for cleanup_error in (None, RuntimeError("cleanup unavailable")):
                    candidate = Mock()
                    candidate.start.side_effect = error
                    candidate.stop.side_effect = cleanup_error
                    with (
                        self.subTest(error=error, cleanup_error=cleanup_error),
                        patch("vntts.app.sys.platform", "win32"),
                        patch(
                            "vntts.app.keyboard.GlobalHotKeys", return_value=candidate
                        ),
                        patch.object(tray, "show_error") as show_error,
                    ):
                        tray._start_hotkeys_safely()
                        self.assertIs(tray.hotkey_listener, current)
                        current.stop.assert_not_called()
                        candidate.stop.assert_called_once_with()
                        show_error.assert_called_once_with(
                            f"Unable to register hotkeys: {error}"
                        )
                        if cleanup_error is not None:
                            self.assertIn(str(cleanup_error), error.__notes__[0])
        finally:
            tray.shutdown()

    def test_hotkey_replacement_starts_before_stopping_the_current_listener(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        current, candidate = Mock(), Mock()
        events = []
        candidate.start.side_effect = lambda: events.append("start")
        current.stop.side_effect = lambda: events.append("stop")
        tray.hotkey_listener = current
        try:
            with (
                patch("vntts.app.sys.platform", "win32"),
                patch("vntts.app.keyboard.GlobalHotKeys", return_value=candidate),
            ):
                tray.start_hotkeys()
            self.assertEqual(events, ["start", "stop"])
            self.assertIs(tray.hotkey_listener, candidate)
        finally:
            tray.shutdown()

    def test_hotkey_start_preserves_fatal_start_error_when_cleanup_is_fatal(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        candidate = Mock()
        start_error = KeyboardInterrupt()
        candidate.start.side_effect = start_error
        candidate.stop.side_effect = SystemExit("cleanup interrupted")
        try:
            with (
                patch("vntts.app.sys.platform", "win32"),
                patch("vntts.app.keyboard.GlobalHotKeys", return_value=candidate),
                self.assertRaises(KeyboardInterrupt) as raised,
            ):
                tray.start_hotkeys()
            self.assertIs(raised.exception, start_error)
            self.assertIn("Hotkey listener cleanup failed", start_error.__notes__[0])
            candidate.stop.assert_called_once_with()
        finally:
            tray.shutdown()

    def test_hotkey_registration_is_deferred_on_the_qt_thread(self):
        settings = AppSettings()
        controller = Mock(settings=settings)
        controller.start.return_value = True
        tray_application = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(return_value=controller),
        )

        with patch("vntts.app.QTimer.singleShot") as single_shot:
            generation = tray_application._begin_controller_lifecycle()
            tray_application.lifecycle.reading_start = ReadingStart(generation)
            ready = tray_application.session_owner.start(
                generation, settings=tray_application._runtime_settings()
            )
            tray_application.reading_startup.finished(ready, None)

        single_shot.assert_called_once_with(
            250,
            tray_application,
            tray_application._start_hotkeys_safely,
        )
        tray_application.shutdown()

    def test_hotkey_refresh_keeps_current_ui_across_platforms(
        self,
    ):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray.show_dashboard()
        tray.set_status("Saved configuration.")
        for platform in ("darwin", "win32", "linux"):
            with (
                self.subTest(platform=platform),
                patch("vntts.app.sys.platform", platform),
                patch(
                    "vntts.app.QTimer.singleShot",
                    side_effect=lambda ms, owner, fn: fn(),
                ),
                patch.object(tray, "start_hotkeys") as start_hotkeys,
            ):
                tray.signals.hotkeys_requested.emit()
                start_hotkeys.assert_called_once_with()
                self.assertTrue(tray.dashboard.isVisible())
                self.assertFalse(tray.compact_controller.isVisible())
                self.assertEqual(tray.status_action.text(), "Saved configuration.")
        tray.shutdown()

    def test_cold_reading_state_offers_read_only_after_setup(self):
        for configured in (False, True):
            with self.subTest(configured=configured):
                controller = Mock(is_ready=False, is_live_running=False)
                controller.runtime_control_snapshot.return_value = {}
                tray = TrayApplication(
                    self.application,
                    AppSettings(onboarding_completed=configured),
                    controller_factory=Mock(return_value=controller),
                )
                for _ in range(2):
                    tray.set_status("Settings saved")
                    tray._refresh_speech_runtime()
                    state = tray.reading_controls.state()
                    self.assertFalse(state.ready)
                    self.assertEqual(state.can_initialize, configured)
                    self.assertEqual(state.can_toggle_live, configured)
                    self.assertFalse(state.can_read)
                    self.assertFalse(tray.lifecycle.busy)
                    self.assertIsNone(state.unavailable_reason)
                    self.assertEqual(
                        tray.compact_controller.mode.text(),
                        "Ready" if configured else "Not ready",
                    )
                    self.assertEqual(
                        tray.compact_controller.action_reason.toPlainText(),
                        "" if configured else "Open Reading to finish setup.",
                    )
                    self.assertTrue(tray.dashboard.action_reason.isHidden())
                    self.assertEqual(
                        tray.live_action.toolTip(),
                        "Start reading"
                        if configured
                        else "Finish setup before reading.",
                    )
                    for control in (
                        tray.dashboard.live_button,
                        tray.compact_controller.live_button,
                        tray.live_action,
                    ):
                        self.assertEqual(control.isEnabled(), configured)
                    self.assertFalse(tray.dashboard.read_button.isEnabled())
                    self.assertFalse(tray.compact_controller.read_button.isEnabled())
                    self.assertEqual(
                        tray.dashboard.prepare_reading_button.isHidden(), configured
                    )
                controller.start.assert_not_called()

                tray._begin_controller_lifecycle()
                self.assertIn(
                    "loading", tray.reading_controls.state().unavailable_reason
                )
                self.assertNotIn(
                    "finish setup", tray.compact_controller.action_reason.toPlainText()
                )
                tray._finish_controller_lifecycle(tray.session_owner.generation)
                self.assertIsNone(tray.reading_controls.state().unavailable_reason)

                tray.last_controller_error = "Speech model failed to load"
                tray.reading_controls.refresh()
                self.assertIn(
                    "Check readiness", tray.reading_controls.state().unavailable_reason
                )
                self.assertNotIn(
                    "finish setup", tray.compact_controller.action_reason.toPlainText()
                )
                tray.set_ready(True)
                self.assertIsNone(tray.reading_controls.state().unavailable_reason)
                self.assertEqual(tray.compact_controller.mode.text(), "Ready")
                self.assertTrue(tray.compact_controller.live_button.isEnabled())
                tray.shutdown()

    def _cold_reading_tray(self):
        settings = AppSettings(onboarding_completed=True)
        controller = Mock(
            settings=settings,
            is_ready=False,
            is_live_running=False,
            is_one_shot_read_running=False,
        )
        controller.runtime_control_snapshot.return_value = {}
        controller.unresolved_live_speakers.return_value = ()
        controller.start.return_value = True
        controller.apply_settings.side_effect = lambda selected, **_kwargs: (
            setattr(controller, "settings", selected) or True
        )
        controller.toggle_live.side_effect = lambda: (
            setattr(controller, "is_live_running", True) or True
        )
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        return tray, controller, pool

    def test_read_initializes_once_then_starts_from_all_entry_points(self):
        for entry in ("main", "compact", "menu", "hotkey"):
            with self.subTest(entry=entry):
                tray, controller, pool = self._cold_reading_tray()
                controller.capture.story_region.return_value = None
                with patch.object(tray, "schedule_hotkeys"):
                    if entry == "main":
                        tray.dashboard.live_button.click()
                    elif entry == "compact":
                        tray.compact_controller.live_button.click()
                    elif entry == "menu":
                        tray.live_action.trigger()
                    else:
                        tray.signals.live_requested.emit()
                        self.application.processEvents()
                    self.assertTrue(tray.lifecycle.busy)
                    self.assertEqual(len(pool.tasks), 1)
                    controller.toggle_live.assert_not_called()
                    for _ in range(2):
                        self.assertFalse(tray.toggle_live())
                        tray.signals.live_requested.emit()
                        self.application.processEvents()
                    self.assertEqual(len(pool.tasks), 1)
                    pool.run_next()
                    self.application.processEvents()
                controller.start.assert_called_once_with()
                controller.toggle_live.assert_called_once_with()
                self.assertTrue(controller.is_live_running)
                self.assertIsNone(tray.lifecycle.reading_start)
                tray.shutdown()

    def test_unconfigured_screen_source_opens_reading_setup_for_both_areas(self):
        path = Path(os.environ["VNTTS_SETTINGS_FILE"])
        path.write_text(
            json.dumps({"capture_mode": "screen", "onboarding_completed": False})
        )
        controller = Mock(
            is_ready=False, is_live_running=False, is_one_shot_read_running=False
        )
        controller.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application, controller_factory=Mock(return_value=controller)
        )
        self.assertEqual(
            tray.dashboard.prepare_reading_button.text(), "Set up and start"
        )
        self.assertEqual(tray.dashboard.game_window.currentText(), "Screen region")
        tray.dashboard.prepare_reading_button.click()
        wizard = tray.reading_setup.wizard
        self.assertIsNotNone(wizard)
        self.assertTrue(wizard.reading_setup)
        self.assertEqual(wizard.draft_settings.capture_mode, "screen")
        wizard.reject()
        self.assertFalse(load_app_settings(path).onboarding_completed)
        tray.shutdown()

    def test_unavailable_window_keeps_start_available_to_retry_without_setup(self):
        for error, hint in (
            (WindowNotFoundError(), "Open the game or choose another window."),
            (
                WindowAmbiguousError(),
                "Close duplicate game windows or choose another window.",
            ),
            (
                WindowMinimizedError(),
                "Restore the game window or choose another window.",
            ),
        ):
            with self.subTest(error=error):
                tray, controller, pool = self._cold_reading_tray()
                tray.settings = controller.settings = tray.settings.updated(
                    capture_mode="window", game_window_title="Game"
                )
                tray.show_dashboard()
                tray.dashboard.show_reading()
                controller.check_reading_window.side_effect = error
                with (
                    patch.object(tray, "run_onboarding") as setup,
                    patch.object(tray, "_show_tray_notification") as notify,
                ):
                    for _ in range(2):
                        self.assertFalse(tray.toggle_live())
                        self.assertEqual(pool.tasks, [])
                        self.assertTrue(tray.dashboard.live_button.isEnabled())
                        self.assertTrue(
                            tray.dashboard.prepare_reading_button.isHidden()
                        )
                        self.assertEqual(tray.dashboard.reading_state.text(), hint)
                        self.assertEqual(tray.status_action.text(), "")
                    notify.assert_not_called()
                    controller.check_reading_window.side_effect = None
                    tray.dashboard.live_button.click()
                    self.assertEqual(len(pool.tasks), 1)
                    self.assertIsNone(tray.reading_controls.state().window_hint)
                    self.assertIsNone(tray.last_controller_error)
                    setup.assert_not_called()
                controller.capture_target_factory.assert_not_called()
                controller.start.assert_not_called()
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_ready_window_retry_does_not_reload_model_or_repeat_validation(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        tray.set_ready(True)
        controller.check_reading_window.side_effect = [WindowNotFoundError(), None]
        with patch.object(tray, "run_onboarding") as setup:
            tray.dashboard.live_button.click()
            self.assertTrue(tray.dashboard.live_button.isEnabled())
            self.assertFalse(tray.live_scope.waiting_for_focus)
            controller.toggle_live.assert_not_called()
            tray.dashboard.live_button.click()
            self.assertEqual(
                controller.check_reading_window.call_args_list,
                [call("Game", retry=False), call("Game", retry=True)],
            )
            controller.toggle_live.assert_called_once_with()
            controller.start.assert_not_called()
            self.assertEqual(pool.tasks, [])
            self.assertIsNone(tray.last_controller_error)
            setup.assert_not_called()
        tray.shutdown()

    def test_cold_reading_starts_with_the_checked_window_and_recognition_settings(self):
        tray, controller, pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Previous game"
        )
        requested = tray.settings.updated(
            game_window_title="New game", ocr_language="rus", speech_rate_percent=125
        )
        started = []
        controller.start.side_effect = lambda: (
            started.append(controller.settings) or True
        )
        with patch.object(tray, "schedule_hotkeys"):
            tray.prepare_reading(start_live=True, reading_settings=requested)
            controller.check_reading_window.assert_called_once_with(
                "New game", retry=False
            )
            pool.run_next()
            self.application.processEvents()
        controller.prepare_reading_recognition.assert_called_once_with(
            requested, cancellation=ANY
        )
        self.assertEqual(started, [requested])
        controller.shutdown.assert_not_called()
        controller.toggle_live.assert_called_once_with()
        self.assertEqual(controller.settings, requested)

    def test_cold_engine_setup_does_not_require_a_capture_window(self):
        tray, controller, pool = self._cold_reading_tray()
        controller.check_reading_window.side_effect = WindowNotFoundError("Gone")
        with patch.object(tray.reading_startup.runner, "start") as initialize:
            tray.prepare_reading()
            controller.check_reading_window.assert_not_called()
            initialize.assert_called_once()
        self.assertEqual(pool.tasks, [])
        tray.shutdown()

    def test_returning_reader_waits_for_missing_pocket_before_starting(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            speech_backend="pocket-tts", live_model_selected=True
        )
        with (
            patch.object(
                tray.model_setup, "is_ready_for_use", return_value=False
            ) as ready,
            patch.object(tray.model_setup, "request_ready") as request,
        ):
            tray.prepare_reading()
            request.assert_not_called()
            self.assertEqual(pool.tasks, [])
            ready.return_value = True
            tray.prepare_reading()
            self.assertEqual(len(pool.tasks), 1)
        tray.shutdown()

    def test_returning_reader_can_repair_a_broken_pocket_worker_in_models(self):
        tray, controller, pool = self._cold_reading_tray()
        controller.settings = tray.settings.updated(
            speech_backend="pocket-tts", live_model_selected=True
        )
        reason = "Pocket worker dependency could not be loaded"
        with patch.object(tray.model_setup, "require_pocket_repair") as repair:
            tray.report_controller_error(SpeechRuntimeError(reason))
            repair.assert_called_once_with(reason)
            self.assertEqual(pool.tasks, [])
        tray.shutdown()

    def test_late_window_failure_keeps_typed_recovery_after_initialization(self):
        tray, controller, _pool = self._cold_reading_tray()
        tray.set_ready(True)
        failure = ScreenCaptureError("Selected game window disappeared")
        failure.__cause__ = WindowNotFoundError(str(failure))
        worker = Thread(target=tray.report_controller_error, args=(failure,))
        worker.start()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.application.processEvents()
        self.assertEqual(tray._notification_recovery, "reading")
        self.assertTrue(tray.dashboard.live_button.isEnabled())
        self.assertTrue(tray.dashboard.prepare_reading_button.isHidden())
        self.assertFalse(tray.reading_controls.state().can_read)
        tray.set_live(False)
        tray.set_ready(False)
        self.assertEqual(tray.status_action.text(), "")
        self.assertEqual(
            tray.dashboard.reading_state.text(),
            "Open the game or choose another window.",
        )
        with patch.object(tray, "run_onboarding") as setup:
            tray._activate_notification_recovery()
            self.assertTrue(tray.dashboard.isVisible())
            self.assertEqual(tray.dashboard.sections.currentIndex(), 2)
            setup.assert_not_called()
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()
        tray.report_controller_error(RuntimeError("Model failed"))
        self.assertEqual(tray._notification_recovery, "support")
        self.assertIsNone(tray.reading_startup.retry_settings)
        tray.shutdown()

    def test_changing_capture_in_settings_releases_window_recovery_block(self):
        tray, controller, _pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        tray.set_ready(True)
        tray.report_controller_error(WindowNotFoundError("Game window is unavailable"))
        self.assertTrue(tray.dashboard.live_button.isEnabled())
        self.assertIsNotNone(tray.reading_controls.state().window_hint)
        pool = ManualThreadPool()
        tray.configuration_runner.thread_pool = pool
        tray.settings = tray.settings.updated(capture_mode="screen")
        tray._start_configuration_apply(
            tray.settings, progress_status="Applying...", success_status="Saved"
        )
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(tray.dashboard.live_button.isEnabled())
        self.assertIsNone(tray.reading_startup.retry_settings)
        controller.capture_target.get_geometry.assert_not_called()
        tray.shutdown()

    def test_window_retry_keeps_requested_story_and_capture_target(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        selected = tray.settings.updated(story_index="selected-story.jsonl")
        controller.check_reading_window.side_effect = WindowNotFoundError(
            "Game window is unavailable"
        )
        tray.prepare_reading(start_live=True, reading_settings=selected)
        self.assertEqual(tray.reading_startup.retry_settings, selected)
        self.assertEqual(pool.tasks, [])
        controller.check_reading_window.side_effect = None
        with patch.object(tray, "run_onboarding") as setup:
            tray.dashboard.live_button.click()
            setup.assert_not_called()
        self.assertEqual(tray.lifecycle.reading_start.settings, selected)
        self.assertEqual(len(pool.tasks), 1)
        controller.capture_target_factory.assert_not_called()
        tray.shutdown()

    def test_window_failure_during_model_initialization_keeps_retry_story(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        selected = tray.settings.updated(story_index="selected-story.jsonl")
        controller.start.side_effect = WindowMinimizedError("The game was minimized")
        tray.prepare_reading(start_live=True, reading_settings=selected)
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(tray.reading_startup.retry_settings, selected)
        self.assertEqual(tray.status_action.text(), "")
        self.assertEqual(
            tray.reading_controls.state().window_hint,
            "Restore the game window or choose another window.",
        )
        self.assertTrue(tray.dashboard.live_button.isEnabled())
        self.assertFalse(tray.reading_controls.state().can_read)
        tray.shutdown()

    def test_window_picker_discards_previous_target_retry_and_prepared_story(self):
        tray, controller, _pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        root = Path(self.enterContext(TemporaryDirectory()))
        story = root / "selected-story.jsonl"
        manifest = root / "selected-audio.json"
        story.touch()
        manifest.touch()
        selected = tray.settings.updated(
            story_index=str(story), generated_audio_manifest=str(manifest)
        )
        tray.reading_startup.retry_settings = selected
        panel = Mock()
        panel.runtime_playback_settings.return_value = selected
        panel.has_pending_work.return_value = True
        with patch.object(tray, "pregeneration_dialog", panel):
            tray.preparation_reading.retain(
                selected, sequence_reason=SequenceUnavailableReason.MANUAL_BOUNDARY
            )
        self.assertTrue(tray.preparation_reading.preparing)
        self.assertEqual(tray._runtime_settings().story_index, str(story))
        tray.reading_startup.window_hint = "Open the game or choose another window."
        pool = ManualThreadPool()
        tray.configuration_runner.thread_pool = pool
        chosen = WindowInfo(42, "Another game", 123)
        with patch("vntts.app.list_windows", return_value=[chosen]):
            tray._apply_capture_source(chosen)
        pool.run_next()
        self.application.processEvents()
        self.assertIsNone(tray.reading_startup.retry_settings)
        self.assertIsNone(tray.preparation_reading.selected)
        self.assertIsNone(tray.preparation_reading.sequence_reason)
        self.assertFalse(tray.preparation_reading.preparing)
        self.assertIsNone(tray._runtime_settings().story_index)
        self.assertIsNone(tray._runtime_settings().generated_audio_manifest)
        with patch.object(tray, "run_onboarding") as setup:
            tray.dashboard.prepare_reading_button.click()
            setup.assert_called_once()
            self.assertIsNone(setup.call_args.kwargs["reading_settings"])
            self.assertTrue(setup.call_args.kwargs["start_live"])
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()
        tray.shutdown()

    def test_window_hint_yields_to_unrelated_voice_selection_blocker(self):
        tray, controller, _pool = self._cold_reading_tray()
        tray.reading_startup.retry_settings = controller.settings
        tray.reading_startup.window_hint = "Open the game or choose another window."
        tray.voice_editor.attach(Mock(), initial=tray.settings)
        try:
            state = tray.reading_controls.state()
            self.assertIsNone(state.window_hint)
            self.assertIn("narrator selection", state.unavailable_reason)
            self.assertFalse(state.can_toggle_live)
        finally:
            tray.voice_editor.current = None
            tray.shutdown()

    def test_explicit_window_retry_rebinds_reopened_game_by_unique_exact_title(self):
        original = WindowInfo(10, "Game", 20)
        replacement = WindowInfo(30, "Game", 40)
        for windows, expected in (
            ([replacement], True),
            ([replacement, WindowInfo(31, "Game", 41)], False),
            ([WindowInfo(32, "Game launcher", 42)], False),
            ([], False),
        ):
            with self.subTest(windows=windows):
                backend = Mock()
                backend.get_window.return_value = None
                backend.list_windows.return_value = []
                backend.get_client_geometry.return_value = WindowGeometry(
                    0, 0, 800, 600
                )
                settings = AppSettings(
                    onboarding_completed=True,
                    capture_mode="window",
                    game_window_title=original.title,
                )
                tray = TrayApplication(
                    self.application,
                    settings,
                    controller_factory=lambda settings, **options: AppController(
                        settings,
                        capture_target_factory=lambda title: WindowCaptureTarget(
                            title, backend
                        ),
                        tts_factory=Mock(),
                        **options,
                    ),
                )
                target = tray.controller.capture_target
                target.bind_window(original)
                target._process_identity = (original.process_id, "old process")
                selected = settings.updated(story_index="selected-story.jsonl")
                self.assertFalse(tray.reading_startup.window_available(selected))
                backend.list_windows.return_value = windows
                backend.get_window.side_effect = lambda handle: next(
                    (window for window in windows if window.handle == handle), None
                )
                self.assertEqual(
                    tray.reading_startup.window_available(selected), expected
                )
                if expected:
                    rebound = tray.controller.capture_target
                    self.assertIs(rebound, target)
                    self.assertEqual(rebound.selected_window, replacement)
                    self.assertEqual(
                        rebound.get_geometry(), WindowGeometry(0, 0, 800, 600)
                    )
                    self.assertIsNone(rebound._process_identity)
                    self.assertIsNone(tray.last_controller_error)
                else:
                    self.assertIs(tray.controller.capture_target, target)
                    self.assertIsNone(tray.controller.selected_game_window)
                    self.assertEqual(tray.reading_startup.retry_settings, selected)
                tray.shutdown()

    def test_background_window_error_notifies_once_and_keeps_diagnostics(self):
        tray, controller, _pool = self._cold_reading_tray()
        tray.settings = controller.settings = tray.settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        with patch.object(tray, "_show_tray_notification") as notify:
            for _ in range(2):
                tray.report_controller_error(WindowNotFoundError("Game window closed"))
            notify.assert_called_once()
            self.assertEqual(notify.call_args.kwargs["recovery"], "reading")
        self.assertIn("Game window closed", tray.last_controller_error)
        self.assertEqual(
            [
                entry["message"]
                for entry in tray.support_log.snapshot()
                if entry["level"] == "error"
            ],
            ["Screen capture unavailable: Game window closed"],
        )
        tray.shutdown()

    def test_failed_read_initialization_blocks_retry_with_specific_recovery(self):
        for error in (None, RuntimeError("model unavailable")):
            with self.subTest(error=error):
                tray, controller, pool = self._cold_reading_tray()
                controller.start.return_value = False
                controller.start.side_effect = error
                with patch.object(tray, "show_error"):
                    self.assertFalse(tray.toggle_live())
                    pool.run_next()
                    self.application.processEvents()
                self.assertFalse(tray.reading_controls.state().can_initialize)
                self.assertIn("Check readiness", tray.dashboard.action_reason.text())
                if error is not None:
                    self.assertIn(str(error), tray.dashboard.action_reason.text())
                self.assertFalse(tray.toggle_live())
                controller.start.assert_called_once_with()
                controller.toggle_live.assert_not_called()
                self.assertIsNone(tray.lifecycle.reading_start)
                with (
                    patch(
                        "vntts.app.OnboardingDiagnostics.run",
                        return_value=(
                            DiagnosticResult("Audio output", "ok", "Speakers"),
                        ),
                    ),
                    patch.object(tray, "schedule_hotkeys"),
                ):
                    tray.open_readiness()
                    self.wait_until(
                        lambda: tray.readiness_dialog.reading_button.isVisible()
                    )
                    tray.readiness_dialog.reading_button.click()
                    self.assertIsNone(tray.last_controller_error)
                    self.assertFalse(tray.lifecycle.ready)
                    self.assertTrue(tray.dashboard.live_button.isEnabled())
                    controller.start.assert_called_once_with()
                    controller.toggle_live.assert_not_called()
                    controller.start.side_effect = None
                    controller.start.return_value = True
                    self.assertFalse(tray.toggle_live())
                    pool.run_next()
                    self.application.processEvents()
                    self.wait_until(lambda: not tray.readiness_dialog.runner.active)
                self.assertEqual(controller.start.call_count, 2)
                controller.toggle_live.assert_called_once_with()
                tray.shutdown()

    def test_interrupted_initialization_never_starts_reading_later(self):
        for interruption in (
            "emergency_stop",
            "_request_stop_reading",
            "_begin_controller_lifecycle",
            "shutdown",
        ):
            with self.subTest(interruption=interruption):
                tray, controller, pool = self._cold_reading_tray()
                self.assertFalse(tray.toggle_live())
                with (
                    patch.object(tray, "schedule_hotkeys"),
                    patch.object(tray.live_stop_runner, "start"),
                ):
                    getattr(tray, interruption)()
                    pool.run_next()
                    self.application.processEvents()
                    tray.reading_startup.finished(True, None)
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_quit_during_start_settles_without_reading_or_registering_hotkeys(self):
        tray, controller, pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        with (
            patch.object(self.application, "quit") as quit_application,
            patch.object(tray, "schedule_hotkeys") as schedule,
            patch.object(tray, "start_hotkeys") as register,
        ):
            self.assertFalse(tray.toggle_live())
            tray.request_quit()
            pool.run_next()
            self.application.processEvents()
            tray._start_hotkeys_safely()
            self.assertFalse(tray.lifecycle.busy)
            self.assertTrue(tray.lifecycle.ready)
            controller.toggle_live.assert_not_called()
            schedule.assert_not_called()
            register.assert_not_called()
            quit_application.assert_called_once()

    def test_ready_signal_that_replaces_session_prevents_stale_autostart(self):
        tray, controller, pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        self.assertFalse(tray.toggle_live())
        tray.signals.ready_changed.connect(lambda _: tray._begin_controller_lifecycle())
        with patch.object(tray, "schedule_hotkeys") as schedule:
            pool.run_next()
            self.application.processEvents()
        self.assertTrue(tray.lifecycle.busy)
        schedule.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_stop_from_ready_signal_revokes_already_consumed_autostart(self):
        tray, _controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        tray.lifecycle.reading_start = ReadingStart(
            tray._begin_controller_lifecycle(), start_live=True
        )
        tray.signals.ready_changed.connect(lambda _ready: tray.emergency_stop())
        with patch.object(tray, "toggle_live") as start:
            tray.reading_startup.finished(True, None)
            start.assert_not_called()
        self.assertFalse(tray.lifecycle.busy)

    def test_initial_start_completion_preserves_nested_start_intent(self):
        tray, _controller, _pool = self._cold_reading_tray()
        tray.lifecycle.reading_start = ReadingStart(
            tray._begin_controller_lifecycle(), start_live=True
        )

        def initialize_again(*, window_checked):
            tray.lifecycle.reading_start = ReadingStart(
                tray._begin_controller_lifecycle(), start_live=True
            )

        with (
            patch.object(tray, "schedule_hotkeys"),
            patch.object(tray, "toggle_live", side_effect=initialize_again) as start,
        ):
            tray.reading_startup.finished(True, None)
            self.assertTrue(tray.lifecycle.reading_start.start_live)
            start.side_effect = None
            tray.reading_startup.finished(True, None)
            self.assertEqual(start.call_count, 2)
        self.assertIsNone(tray.lifecycle.reading_start)
        self.assertFalse(tray.lifecycle.busy)
        tray.shutdown()

    def test_ready_read_starts_without_initializing_again(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.set_ready(True)
        self.assertTrue(tray.toggle_live())
        controller.toggle_live.assert_called_once_with()
        controller.start.assert_not_called()
        self.assertEqual(pool.tasks, [])
        tray.shutdown()

    def test_resume_waits_for_audio_output_and_ignores_a_stale_interruption(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        tray.set_ready(True)
        controller.runtime_control_snapshot.return_value = {
            "paused": True,
            "output_interrupted": True,
        }
        pause = tray.dashboard.pause_button
        with patch(
            "vntts.reading.ui.controls.system_output_available", return_value=False
        ) as available:
            tray._refresh_speech_runtime()
            self.assertFalse(pause.isEnabled())
            self.assertFalse(tray.pause_action.isEnabled())
            self.assertIn("Connect", pause.toolTip())
            available.return_value = True
            tray._refresh_speech_runtime()
            self.assertTrue(pause.isEnabled())
            self.assertEqual(pause.accessibleName(), "Resume speech")

            controller.runtime_control_snapshot.return_value = {"paused": True}
            pause.click()
            controller.toggle_speech_pause.assert_not_called()

            controller.runtime_control_snapshot.return_value["output_interrupted"] = (
                True
            )
            controller.toggle_speech_pause.return_value = False
            pause.click()
            controller.toggle_speech_pause.assert_called_once_with()

    def test_changed_reading_pack_initializes_before_live_start(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.set_ready(True)
        tray.settings = tray.settings.updated(story_index="changed-story.jsonl")
        controller.apply_settings.side_effect = lambda settings, **_kwargs: (
            setattr(controller, "settings", settings) or True
        )
        state = tray.reading_controls.state()
        self.assertFalse(state.ready)
        self.assertTrue(state.can_initialize)
        with patch.object(tray, "schedule_hotkeys"):
            self.assertFalse(tray.toggle_live())
            controller.toggle_live.assert_not_called()
            pool.run_next()
            self.application.processEvents()
        controller.apply_settings.assert_called_once_with(
            user_preferences(tray.settings), cancellation=ANY, for_reading_start=True
        )
        controller.start.assert_called_once_with()
        controller.toggle_live.assert_called_once_with()
        tray.shutdown()

    def test_unconfigured_read_stays_blocked_until_explicit_setup(self):
        tray, controller, pool = self._cold_reading_tray()
        tray.settings = tray.settings.updated(onboarding_completed=False)
        tray.reading_controls.refresh()
        with patch.object(tray, "run_onboarding") as setup:
            self.assertFalse(tray.toggle_live())
            setup.assert_not_called()
            tray.dashboard.prepare_reading_button.click()
            setup.assert_called_once_with(reading_settings=None, start_live=True)
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()
        self.assertEqual(pool.tasks, [])
        tray.shutdown()

    def test_pending_preparation_does_not_choose_or_block_ordinary_read(self):
        for source in ("active-pack", "progressive", "unavailable"):
            with self.subTest(source=source):
                tray, controller, pool = self._cold_reading_tray()
                preparation = Mock()
                preparation.has_pending_work.return_value = True
                directory = TemporaryDirectory()
                self.addCleanup(directory.cleanup)
                story = Path(directory.name) / "progress-story.jsonl"
                manifest = Path(directory.name) / "progress-audio.json"
                story.touch()
                manifest.touch()
                progress = tray.settings.updated(
                    story_index=str(story),
                    generated_audio_manifest=str(manifest),
                )
                preparation.runtime_playback_settings.return_value = (
                    None if source == "unavailable" else progress
                )
                tray.pregeneration_dialog = preparation

                def attach(settings, **_kwargs):
                    controller.settings = settings
                    return True

                controller.apply_settings.side_effect = attach
                reading = user_preferences(tray.settings)
                with patch.object(tray, "schedule_hotkeys"):
                    tray.reading_controls.refresh()
                    state = tray.reading_controls.state()
                    self.assertTrue(state.can_initialize)
                    self.assertFalse(tray.toggle_live())
                    self.assertEqual(len(pool.tasks), 1)
                    controller.apply_settings.assert_not_called()
                    controller.prepare_reading_recognition.assert_not_called()
                    pool.run_next()
                    self.application.processEvents()
                    controller.start.assert_called_once_with()
                    controller.toggle_live.assert_called_once_with()
                    controller.apply_settings.assert_not_called()
                    controller.prepare_reading_recognition.assert_called_once_with(
                        reading, cancellation=ANY
                    )
                tray.pregeneration_dialog = None
                tray.shutdown()

    def test_controller_lifecycle_shows_main_window_loading_state(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )

        tray_application._begin_controller_lifecycle()

        self.assertFalse(tray_application.dashboard.loading_panel.isHidden())
        self.assertFalse(tray_application.dashboard.settings_button.isEnabled())
        self.assertFalse(tray_application.pregeneration_action.isEnabled())
        for button in (
            tray_application.dashboard.live_button,
            tray_application.dashboard.read_button,
        ):
            self.assertFalse(button.isEnabled())
        self.assertIn(
            "unlock automatically", tray_application.dashboard.action_reason.text()
        )

        tray_application._finish_controller_lifecycle(
            tray_application.session_owner.generation
        )

        self.assertTrue(tray_application.dashboard.loading_panel.isHidden())
        self.assertTrue(tray_application.dashboard.settings_button.isEnabled())
        self.assertTrue(tray_application.pregeneration_action.isEnabled())
        tray_application.shutdown()

    def test_stopped_reading_clears_paused_ui_before_restart(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.set_live(True)
        tray_application.set_speech_paused(True)
        self.assertEqual(
            tray_application.dashboard.live_button.accessibleName(), "Stop reading"
        )

        tray_application.set_live(False)
        self.assertEqual(
            tray_application.dashboard.live_button.accessibleName(), "Start reading"
        )
        tray_application.set_live(True)
        self.assertEqual(
            tray_application.dashboard.live_button.accessibleName(), "Stop reading"
        )
        tray_application.shutdown()

    def test_quit_during_initial_start_forces_late_controller_cleanup(self):
        started = Event()
        release = Event()
        runtime = {"live": False}
        settings = AppSettings(onboarding_completed=True, live_sequence_mode="off")
        controller = Mock(settings=settings, is_ready=False, is_live_running=False)

        def start():
            started.set()
            release.wait(2)
            runtime["live"] = True
            return True

        def shutdown():
            runtime["live"] = False

        controller.start.side_effect = start
        controller.shutdown.side_effect = shutdown
        controller.request_shutdown.side_effect = release.set
        tray_application = TrayApplication(
            self.application,
            settings,
            controller_factory=Mock(return_value=controller),
        )
        ready_events = []
        hotkey_events = []
        tray_application.signals.ready_changed.connect(ready_events.append)
        tray_application.signals.hotkeys_requested.connect(
            lambda: hotkey_events.append(True)
        )

        with (
            patch.object(tray_application, "show_dashboard"),
            patch.object(tray_application, "show_compact_controls"),
            patch.object(tray_application.tray, "show"),
        ):
            tray_application.prepare_reading()
            self.assertTrue(started.wait(1))
            tray_application.shutdown()
            self.wait_until(lambda: controller.shutdown.call_count == 1)

        self.assertFalse(runtime["live"])
        self.assertEqual(ready_events, [])
        self.assertEqual(hotkey_events, [])
        self.assertTrue(tray_application.lifecycle.shutting_down)
        controller.request_shutdown.assert_called_once_with()

    def test_reading_guidance_tracks_focus_and_speech_across_status_updates(self):
        controller = Mock(is_live_running=True, game_focused=False)
        controller.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        tray.set_status("Game focus lost")
        with patch("vntts.app.sys.platform", "darwin"):
            tray._start_hotkeys_safely()
        self.assertEqual(tray.dashboard.status.text(), "Game focus lost")
        self.assertEqual(
            tray.dashboard.reading_state.text(),
            "Return to the game to continue reading",
        )
        tray.set_status("Model is already downloaded and verified")
        self.assertEqual(
            tray.dashboard.reading_state.text(),
            "Return to the game to continue reading",
        )
        controller.game_focused = True
        controller.runtime_control_snapshot.return_value = {
            "speaking": True,
            "speaking_character": "Mira",
        }
        tray._refresh_speech_runtime()
        self.assertEqual(tray.dashboard.reading_state.text(), "Speaking: Mira")

    def test_macos_shortcuts_follow_registration_and_show_on_the_controls(self):
        controller = Mock(is_live_running=False, is_one_shot_read_running=False)
        controller.runtime_control_snapshot.return_value = {}
        tray = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=True),
            controller_factory=Mock(return_value=controller),
        )
        with patch("vntts.app.sys.platform", "darwin"):
            with patch.object(tray, "schedule_hotkeys") as schedule:
                tray.start()
                schedule.assert_called_once_with()
            tray.set_ready(True)
            listener = self.mac_hotkeys.return_value
            listener.active = True
            tray.start_hotkeys()
            self.mac_hotkeys.assert_called_once()
            combos = self.mac_hotkeys.call_args.args[0]
            self.assertEqual(
                set(combos), {tray.settings.read_hotkey, tray.settings.live_hotkey}
            )
            listener.start.assert_called_once_with()

            def check_tooltips():
                tray.reading_controls.refresh()
                for kind, sequence in (
                    ("read", tray._shortcut_labels[0]),
                    ("live", tray._shortcut_labels[1]),
                ):
                    self.assertTrue(sequence)
                    tip = getattr(tray.dashboard, f"{kind}_button").toolTip()
                    self.assertTrue(tip.endswith(f"({sequence})"), tip)
                    self.assertEqual(tip, getattr(tray, f"{kind}_action").toolTip())
                    self.assertEqual(
                        tip,
                        getattr(tray.compact_controller, f"{kind}_button").toolTip(),
                    )

            check_tooltips()
            previous = tray._shortcut_labels
            tray.settings = tray.settings.updated(read_hotkey="<cmd>+j")
            with patch.object(
                listener, "replace", side_effect=OSError("already in use")
            ):
                with self.assertRaises(OSError):
                    tray.start_hotkeys()
            self.assertEqual(tray._shortcut_labels, previous)
            tray.start_hotkeys()
            self.assertNotEqual(tray._shortcut_labels, previous)
            check_tooltips()

            editor = HotkeyRecorder(tray.settings.read_hotkey)
            self.addCleanup(delete_dialog, editor)
            tray._hotkey_editor_focus_changed(None, editor)
            listener.replace.assert_called_with({})
            tray._hotkey_editor_focus_changed(editor, None)
            self.assertIn("<cmd>+j", listener.replace.call_args.args[0])
            check_tooltips()
            listener.active = False
            tray.reading_controls.refresh()
            self.assertNotIn(
                tray._shortcut_labels[0], tray.dashboard.read_button.toolTip()
            )
        tray.shutdown()
        listener.stop.assert_called_once_with()

    def _open_area_editor(self, tray, background):
        calibration = tray.reading_calibration
        calibration.runner.thread_pool = ImmediateTaskPool()
        with (
            patch("vntts.reading.ui.calibration.QTimer") as timer,
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(None, background),
            ) as capture,
        ):
            calibration.start()
            timer.singleShot.call_args.args[-1]()
        return capture.call_args.args[0]

    def test_area_editor_and_setup_use_the_saved_profile_after_cancelled_apply(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        store = GameProfileStore(root / "profiles.json")
        previous = AppSettings(capture_mode="window", game_window_title="Previous game")
        old = store.create("Old", previous, region=DialogRegion(0, 0.6, 1, 0.4))
        tray = TrayApplication(
            self.application, old.apply(previous), profile_store=store
        )
        self.addCleanup(tray.shutdown)
        stale = tray.controller.capture_target = WindowCaptureTarget("Previous game")
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        scene = DialogRegion(0, 0.1, 1, 0.9)
        saved = AppSettings(
            capture_mode="window",
            game_window_title="Reverse: 1999",
            discover_text_layouts=True,
            onboarding_completed=True,
        )
        current = store.create("New", saved, region=dialogue, story_region=scene)
        tray.settings = current.apply(saved)
        with patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor:
            target = self._open_area_editor(tray, Image.new("RGB", (800, 600)))
            options = editor.call_args.kwargs
            self.assertIsInstance(target, WindowCaptureTarget)
            self.assertEqual(target.window_title, saved.game_window_title)
            self.assertIs(options["story_recognizer"].keywords["target"], target)
            self.assertEqual(options["capture_region"], dialogue)
            self.assertEqual(options["story_region"], scene)
            self.assertTrue(options["game_layout"].prefer_scene_text)
            tray.reading_calibration.cancel()

            tray.settings = AppSettings(capture_mode="screen")
            target = self._open_area_editor(tray, Image.new("RGB", (800, 600)))
            self.assertIs(type(target), DisplayCaptureTarget)
            self.assertEqual(
                editor.call_args.kwargs["game_layout"], DEFAULT_READING_LAYOUT
            )
            tray.reading_calibration.cancel()

        tray.settings = current.apply(saved)
        tray.run_onboarding()
        page = tray.reading_setup.wizard.calibration_page
        self.assertEqual((page.capture_region, page.story_region), (dialogue, scene))
        self.assertIs(tray.controller.capture_target, stale)
        self.assertEqual(tray.controller.settings.active_profile_id, old.id)

    def test_direct_calibration_rejects_another_window_with_the_same_title(self):
        controller = Mock(
            is_live_running=False, selected_game_window=WindowInfo(1, "Game", 10)
        )
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Game"),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        calibration = tray.reading_calibration
        areas = ReadingAreas(DialogRegion(0, 0.7, 1, 0.3), None, False)
        with (
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as editor,
            patch.object(tray, "_save_settings_candidate") as persist,
            patch.object(tray, "show_error") as error,
        ):
            with (
                patch("vntts.reading.ui.calibration.QTimer") as timer,
                patch(
                    "vntts.reading.ui.calibration.capture_calibration_preview"
                ) as capture,
            ):
                calibration.start()
                controller.selected_game_window = WindowInfo(2, "Game", 20)
                timer.singleShot.call_args.args[-1]()
                capture.assert_not_called()
                self.assertIn("selected game changed", error.call_args.args[0])
            self._open_area_editor(tray, Image.new("RGB", (800, 600)))
            save = editor.call_args.kwargs["save_areas"]
            controller.selected_game_window = WindowInfo(1, "Game", 10)
            with self.assertRaisesRegex(ValueError, "selected game changed"):
                save(areas)
            calibration.cancel()
            controller.selected_game_window = WindowInfo(2, "Game", 20)
            with self.assertRaisesRegex(ValueError, "selected game changed"):
                save(areas)
            persist.assert_not_called()

    def test_unified_area_editor_confirms_both_bounds_for_the_same_game(self):
        controller = Mock()
        dialogue = DialogRegion(0, 0.7, 1, 0.3)
        scene = DialogRegion(0, 0.1, 1, 0.9)
        controller.capture.calibration.return_value = Mock(
            dialogue=dialogue, scene=scene
        )
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Selected game"),
            controller_factory=Mock(return_value=controller),
        )
        self.assertIn(tray.calibrate_action, tray.setup_menu.actions())
        with (
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as show,
            patch.object(tray, "_save_settings_candidate") as persist,
        ):
            self._open_area_editor(tray, Image.new("RGB", (800, 600)))
            args = show.call_args.kwargs
            self.assertEqual(args["story_region"], scene)
            self.assertEqual(args["capture_region"], dialogue)
            self.assertEqual(
                args["story_recognizer"].func, controller.preview_story_area
            )
            persist.assert_not_called()
            args["save_areas"](ReadingAreas(dialogue, scene, True))
            persist.assert_called_once_with(
                tray.settings, dialog_region=dialogue, story_region=scene
            )
            tray.settings = tray.settings.updated(game_window_title="Another game")
            with self.assertRaisesRegex(ValueError, "selected game changed"):
                args["save_areas"](ReadingAreas(dialogue, scene, True))
            self.assertEqual(persist.call_count, 1)

    def test_reading_areas_toggle_preserves_bounds_and_applies_only_after_save(self):
        controller = Mock(is_live_running=False)
        settings = AppSettings(discover_text_layouts=True)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        scene = DialogRegion(0, 0.1, 1, 0.9)
        selection = ReadingAreas(dialogue, scene, False)
        binding = tray.reading_calibration._binding()
        with patch.object(tray, "_start_configuration_apply") as apply:
            with patch.object(
                tray, "_save_settings_candidate", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    tray.reading_calibration._save_runtime(selection, binding=binding)
            self.assertTrue(tray.settings.discover_text_layouts)
            apply.assert_not_called()
            tray.reading_calibration._save_runtime(selection, binding=binding)
            self.assertFalse(tray.settings.discover_text_layouts)
            self.assertFalse(tray._last_saved_settings.discover_text_layouts)
            apply.assert_called_once()
            from vntts.ocr.regions import get_story_region

            self.assertEqual(
                get_story_region(
                    capture_mode=settings.capture_mode,
                    game_window_title=settings.game_window_title,
                ),
                scene,
            )

    def test_reading_areas_missing_profile_reports_error_without_global_fallback(self):
        tray = TrayApplication(
            self.application,
            AppSettings(active_profile_id="removed"),
            controller_factory=Mock(return_value=Mock()),
        )
        with patch("vntts.durable_settings.write_json_if_unchanged") as global_save:
            with self.assertRaisesRegex(ValueError, "profile changed"):
                tray.reading_calibration._save_runtime(
                    ReadingAreas(DialogRegion(0, 0, 1, 1), None, False),
                    binding=tray.reading_calibration._binding(),
                )
            global_save.assert_not_called()

    def test_settings_remain_available_when_story_coordinates_need_calibration(self):
        controller = Mock()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        with (
            patch(
                "vntts.app.resolve_capture_calibration",
                side_effect=CaptureRegionNeedsCalibration("Recalibrate"),
            ),
            patch("vntts.app.SettingsDialog") as factory,
        ):
            tray._create_settings_dialog()
            self.assertIsNone(factory.call_args.kwargs["story_region"])

    def test_window_calibration_uses_selected_client_geometry(self):
        controller = Mock()
        geometry = WindowGeometry(100, 200, 1600, 900)
        controller.get_capture_geometry.return_value = geometry
        tray_application = TrayApplication(
            self.application,
            AppSettings(
                capture_mode="window",
                game_window_title="Reverse: 1999",
            ),
            controller_factory=Mock(return_value=controller),
        )
        background = object()

        with (
            patch(
                "vntts.reading.ui.calibration.show_calibration_overlay"
            ) as show_overlay,
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(geometry, background),
            ),
            patch(
                "vntts.reading.ui.calibration.QTimer.singleShot",
                side_effect=lambda _delay, *args: args[-1](),
            ),
        ):
            tray_application.reading_calibration.start()
            self.wait_until(lambda: show_overlay.called)

            show_overlay.assert_called_once_with(
                geometry,
                background=background,
                save_areas=ANY,
                capture_region=controller.capture.calibration.return_value.dialogue,
                story_region=controller.capture.calibration.return_value.scene,
                draft=False,
                language=tray_application.settings.ocr_language,
                minimum_confidence=tray_application.settings.ocr_minimum_confidence,
                discover_text_layouts=tray_application.settings.discover_text_layouts,
                game_layout=reading_layout(tray_application.settings),
                read_screen_pages=tray_application.settings.read_screen_pages,
                story_recognizer=ANY,
            )
        tray_application.shutdown()

    def test_calibration_completion_reports_outcome_after_capture(self):
        for scene_on in (False, True):
            for outcome in ("save", "cancel", "retry", "error-cancel"):
                with (
                    self.subTest(scene_on=scene_on, outcome=outcome),
                    TemporaryDirectory() as directory,
                ):
                    dialogue = DialogRegion(0.1, 0.7, 0.8, 0.25)
                    scene = DialogRegion(0.04, 0.1, 0.92, 0.87)
                    settings = AppSettings(
                        capture_mode="window",
                        game_window_title="Game",
                        discover_text_layouts=scene_on,
                    )
                    store = GameProfileStore(Path(directory) / "profiles.json")
                    profile = store.create("Game", settings, region=dialogue)
                    controller = Mock(is_live_running=False)
                    controller.capture.calibration.return_value = Mock(
                        dialogue=dialogue, scene=scene if scene_on else None
                    )
                    tray = TrayApplication(
                        self.application,
                        settings.updated(active_profile_id=profile.id),
                        controller_factory=Mock(return_value=controller),
                        profile_store=store,
                    )
                    pool = ManualThreadPool()
                    tray.reading_calibration.runner.thread_pool = pool

                    def editor(_geometry, **kwargs):
                        return DialogRegionOverlay(
                            recognizer=lambda image: OCRResult(
                                "Mira", "Hello.", 99, "gray", 1
                            ),
                            **kwargs,
                        )

                    with (
                        patch(
                            "vntts.reading.ui.calibration.QTimer.singleShot"
                        ) as schedule,
                        patch(
                            "vntts.reading.ui.calibration.capture_calibration_preview",
                            return_value=(None, Image.new("RGB", (800, 600))),
                        ),
                        patch(
                            "vntts.reading.ui.calibration.show_calibration_overlay",
                            side_effect=editor,
                        ),
                    ):
                        tray.reading_calibration.start()
                        self.assertEqual(
                            tray.dashboard.status.text(),
                            "Capturing the game window…",
                        )
                        schedule.call_args.args[-1]()
                        pool.run_next()
                        self.application.processEvents()
                    overlay = tray.reading_calibration.overlay
                    self.assertIsNotNone(overlay)
                    self.assertFalse(tray.reading_calibration.runner.active)
                    self.assertIn(
                        "Adjust the reading areas", tray.dashboard.status.text()
                    )
                    overlay.show()
                    QTest.keyClick(overlay.canvas, Qt.Key.Key_Left)
                    self.wait_until(overlay.save_button.isEnabled)
                    areas = overlay.canvas.areas
                    self.assertEqual(areas.enabled, scene_on)
                    self.assertNotEqual(
                        areas.scene if scene_on else areas.dialogue,
                        scene if scene_on else dialogue,
                    )
                    if outcome in ("retry", "error-cancel"):
                        with patch.object(
                            store, "_save_profiles", side_effect=OSError("disk full")
                        ):
                            overlay.save_button.click()
                        self.assertIs(tray.reading_calibration.overlay, overlay)
                        self.assertTrue(overlay.isVisible())
                        self.assertIsNone(overlay.saved_areas)
                        self.assertIn("disk full", tray.dashboard.status.text())
                        self.assertEqual(store.get(profile.id), profile)
                        self.assertEqual(
                            GameProfileStore.load(store.path).get(profile.id), profile
                        )
                    if outcome in ("cancel", "error-cancel"):
                        QTest.keyClick(overlay, Qt.Key.Key_Escape)
                        expected = "Reading area changes cancelled"
                    else:
                        overlay.save_button.click()
                        expected = "Reading areas saved"
                    self.assertIsNone(tray.reading_calibration.overlay)
                    self.assertFalse(tray.reading_calibration.runner.active)
                    self.assertEqual(tray.dashboard.status.text(), expected)
                    self.assertEqual(tray.status_action.text(), expected)
                    self.assertNotIn(
                        "Adjust the reading areas",
                        tray.compact_controller.action_reason.toPlainText(),
                    )
                    saved = GameProfileStore.load(store.path).get(profile.id)
                    if outcome in ("save", "retry"):
                        self.assertEqual(overlay.saved_areas, areas)
                        self.assertEqual(saved.dialog_region, areas.dialogue)
                        self.assertEqual(saved.story_region, areas.scene)
                    else:
                        self.assertEqual(saved, profile)
                    tray.shutdown()

    def test_calibration_capture_and_overlay_errors_replace_pending_status(self):
        for stage in ("capture", "overlay"):
            with self.subTest(stage=stage):
                tray = TrayApplication(
                    self.application,
                    AppSettings(capture_mode="window"),
                    controller_factory=Mock(return_value=Mock(is_live_running=False)),
                )
                pool = ManualThreadPool()
                tray.reading_calibration.runner.thread_pool = pool
                failure = RuntimeError(f"{stage} unavailable")
                with (
                    patch("vntts.reading.ui.calibration.QTimer.singleShot") as schedule,
                    patch(
                        "vntts.reading.ui.calibration.capture_calibration_preview",
                        side_effect=failure if stage == "capture" else None,
                        return_value=(None, Image.new("RGB", (800, 600))),
                    ),
                    patch(
                        "vntts.reading.ui.calibration.show_calibration_overlay",
                        side_effect=failure,
                    ),
                ):
                    tray.reading_calibration.start()
                    schedule.call_args.args[-1]()
                    pool.run_next()
                    self.application.processEvents()
                self.assertIsNone(tray.reading_calibration.overlay)
                self.assertFalse(tray.reading_calibration.runner.active)
                self.assertEqual(
                    tray.dashboard.status.text(),
                    f"Unable to capture the game image: {failure}",
                )
                tray.shutdown()

    def test_calibration_overlay_blocks_reentry_until_it_closes(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock(is_live_running=False)),
        )
        overlay = Mock(saved_areas=None, save_error=None)
        try:
            with (
                patch(
                    "vntts.reading.ui.calibration.show_calibration_overlay",
                    return_value=overlay,
                ),
                patch(
                    "vntts.reading.ui.calibration.QTimer.singleShot"
                ) as schedule_capture,
                patch.object(
                    tray.reading_calibration,
                    "_finish",
                    wraps=tray.reading_calibration._finish,
                ) as restore,
            ):
                self._open_area_editor(tray, Mock())
                close_overlay = overlay.closed.connect.call_args.args[0]

                tray.reading_calibration.start()
                schedule_capture.assert_not_called()

                close_overlay()
                self.assertIsNone(tray.reading_calibration.overlay)
                overlay.deleteLater.assert_called_once_with()
                restore.assert_called_once()

                tray.reading_calibration.start()
                schedule_capture.assert_called_once()
                self.assertEqual(
                    schedule_capture.call_args.args[:2], (200, tray.reading_calibration)
                )
                status = tray.dashboard.status.text()
                close_overlay()
                self.assertEqual(tray.dashboard.status.text(), status)
                restore.assert_called_once()
        finally:
            tray.shutdown()

    def test_offscreen_selected_window_calibration_uses_native_frame_without_hiding_controls(
        self,
    ):
        window = WindowInfo(123, "Selected game", 42)
        geometry = WindowGeometry(799, 599, 400, 300)
        backend = Mock()
        backend.list_windows.return_value = [window]
        backend.get_window.return_value = window
        backend.get_client_geometry.return_value = geometry
        target = WindowCaptureTarget("Selected game", backend)
        controller = Mock(is_live_running=False, capture_target=target)
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window", game_window_title="Selected game"),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        pool = ManualThreadPool()
        tray.reading_calibration.runner.thread_pool = pool
        tray.dashboard.show()
        native_image = Image.new("RGB", (400, 300), "red")
        frame = SimpleNamespace(
            width=400,
            height=300,
            desktop_bounds=(799, 599, 400, 300),
            content_rect=(20, 10, 360, 280),
            to_image=lambda: native_image,
        )

        def capture(**_kwargs):
            self.assertTrue(tray.dashboard.isVisible())
            return frame

        with (
            patch.object(
                target, "capture_native", side_effect=capture
            ) as capture_native,
            patch.object(target, "close") as close,
            patch("vntts.reading.ui.calibration.QTimer.singleShot") as schedule,
            patch("vntts.reading.ui.calibration.show_calibration_overlay") as show,
            patch.object(tray, "show_error") as error,
        ):
            tray.reading_calibration.start()
            self.assertTrue(tray.dashboard.isVisible())
            backend.get_client_geometry.assert_not_called()
            schedule.call_args.args[-1]()
            pool.run_next()
            self.application.processEvents()
            capture_native.assert_called_once()
            close.assert_called_once_with()
            error.assert_not_called()
            show.assert_called_once()
            self.assertEqual(show.call_args.args, (WindowGeometry(819, 609, 360, 280),))
            backend.get_client_geometry.assert_not_called()
            self.assertEqual(show.call_args.kwargs["background"].size, (360, 280))
            self.assertEqual(
                show.call_args.kwargs["background"].getpixel((0, 0)), (255, 0, 0)
            )
            self.assertIs(controller.capture_target, target)
            self.assertTrue(tray.dashboard.isVisible())
            self.assertFalse(tray.reading_calibration.runner.active)

    def test_calibration_captures_without_any_visible_controls_and_restores_ownership(
        self,
    ):
        for fails in (False, True):
            with self.subTest(fails=fails):
                controller = Mock(is_live_running=False)
                controller.get_capture_geometry.return_value = None
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                pool = ManualThreadPool()
                tray.reading_calibration.runner.thread_pool = pool
                visible, hidden, closed = QWidget(), QWidget(), QWidget()
                tray.dashboard.show()
                visible.show()
                closed.show()
                overlay = Mock(saved_areas=None, save_error=None)
                background = object()

                def capture(_target, *, cancel):
                    self.assertFalse(cancel.is_set())
                    self.assertFalse(tray.dashboard.isVisible())
                    self.assertFalse(visible.isVisible())
                    self.assertFalse(closed.isVisible())
                    if fails:
                        raise RuntimeError("capture failed")
                    return None, background

                try:
                    with (
                        patch(
                            "vntts.reading.ui.calibration.QTimer.singleShot"
                        ) as schedule,
                        patch(
                            "vntts.reading.ui.calibration.capture_calibration_preview",
                            side_effect=capture,
                        ),
                        patch(
                            "vntts.reading.ui.calibration.show_calibration_overlay",
                            return_value=overlay,
                        ) as show,
                        patch.object(tray, "show_error") as error,
                        patch.object(visible, "activateWindow") as activate,
                        patch.object(visible, "raise_") as raise_window,
                    ):
                        tray.reading_calibration.start()
                        self.assertEqual(
                            schedule.call_args.args[:2], (200, tray.reading_calibration)
                        )
                        schedule.call_args.args[-1]()
                        closed.close()
                        pool.run_next()
                        self.application.processEvents()
                        if fails:
                            error.assert_called_once()
                            show.assert_not_called()
                        else:
                            self.assertIs(
                                show.call_args.kwargs["background"], background
                            )
                            overlay.closed.connect.call_args.args[0]()
                        activate.assert_not_called()
                        raise_window.assert_not_called()
                    self.assertTrue(tray.dashboard.isVisible())
                    self.assertTrue(visible.isVisible())
                    self.assertFalse(hidden.isVisible())
                    self.assertFalse(closed.isVisible())
                finally:
                    tray.shutdown()
                    for window in (visible, hidden, closed):
                        window.close()
                        window.deleteLater()

    def test_calibration_ignores_stale_settle_callbacks_and_pending_shutdown_results(
        self,
    ):
        for mode in ("screen", "window"):
            with self.subTest(mode=mode):
                controller = Mock(is_live_running=False)
                tray = TrayApplication(
                    self.application,
                    AppSettings(capture_mode=mode),
                    controller_factory=Mock(return_value=controller),
                )
                pool = ManualThreadPool()
                tray.reading_calibration.runner.thread_pool = pool
                visible = QWidget()
                visible.show()
                try:
                    with (
                        patch(
                            "vntts.reading.ui.calibration.QTimer.singleShot"
                        ) as schedule,
                        patch(
                            "vntts.reading.ui.calibration.capture_calibration_preview"
                        ) as capture,
                        patch(
                            "vntts.reading.ui.calibration.show_calibration_overlay"
                        ) as show,
                    ):
                        tray.reading_calibration.start()
                        stale = schedule.call_args.args[-1]
                        tray.reading_calibration.cancel()
                        self.assertTrue(visible.isVisible())
                        tray.reading_calibration.start()
                        current = schedule.call_args.args[-1]
                        stale()
                        self.assertEqual(pool.tasks, [])
                        current()
                        self.assertTrue(tray.reading_calibration.runner.active)
                        tray.shutdown()
                        pool.run_next()
                        self.application.processEvents()
                        capture.assert_not_called()
                        show.assert_not_called()
                        self.assertEqual(visible.isVisible(), mode == "window")
                finally:
                    tray.shutdown()
                    visible.close()
                    visible.deleteLater()

    def test_shutdown_closes_calibration_overlay_without_restoring_controls(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        overlay = Mock(saved_areas=None, save_error=None)
        try:
            with (
                patch(
                    "vntts.reading.ui.calibration.show_calibration_overlay",
                    return_value=overlay,
                ),
                patch.object(
                    tray.reading_calibration,
                    "_finish",
                    wraps=tray.reading_calibration._finish,
                ) as restore,
            ):
                self._open_area_editor(tray, Mock())
                close_overlay = overlay.closed.connect.call_args.args[0]
                overlay.close.side_effect = close_overlay
                status = tray.dashboard.status.text()

                tray.shutdown()

                overlay.close.assert_called_once_with()
                overlay.deleteLater.assert_called_once_with()
                self.assertIsNone(tray.reading_calibration.overlay)
                restore.assert_not_called()
                self.assertEqual(tray.dashboard.status.text(), status)
        finally:
            tray.shutdown()

    def test_slow_calibration_capture_keeps_ui_responsive(self):
        started = Event()
        release = Event()
        heartbeat = []
        controller = Mock(is_live_running=False)
        controller.get_capture_geometry.return_value = None
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )

        def slow_capture(_target, *, cancel):
            started.set()
            release.wait(2)
            return None, object()

        with (
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                side_effect=slow_capture,
            ),
            patch(
                "vntts.reading.ui.calibration.show_calibration_overlay"
            ) as show_overlay,
        ):
            try:
                tray.reading_calibration.start()
                self.wait_until(started.is_set)
                self.assertTrue(tray.reading_calibration.runner.active)
                QTimer.singleShot(0, lambda: heartbeat.append(True))
                self.wait_until(lambda: bool(heartbeat))
                show_overlay.assert_not_called()
            finally:
                release.set()
            self.wait_until(lambda: show_overlay.called)

        tray.shutdown()

    def test_diagnostics_region_button_shows_pending_live_stop(self):
        release = Event()
        controller = Mock(is_live_running=True)
        controller.get_latest_diagnostic.return_value = None

        def stop_live():
            controller.is_live_running = False
            return False

        controller.stop_live.side_effect = stop_live
        controller.wait_for_reading.side_effect = lambda **_kwargs: release.wait(2)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.live_diagnostics.open()
        dialog = tray.live_diagnostics.dialog

        with (
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(None, object()),
            ),
            patch.object(tray.reading_calibration, "_open_overlay") as overlay,
        ):
            dialog.calibrate_button.click()
            self.assertFalse(dialog.calibrate_button.isEnabled())
            self.assertEqual(dialog.calibrate_button.text(), "Stopping reading...")
            release.set()
            self.wait_until(lambda: overlay.called)

        self.assertFalse(dialog.isVisible())
        tray.shutdown()

    def test_diagnostics_region_submission_failure_restores_calibration_button(self):
        controller = Mock(is_ready=True, is_live_running=True)
        controller.get_latest_diagnostic.return_value = None
        controller.stop_live.side_effect = lambda: False
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        tray.set_ready(True)
        tray.live_diagnostics.open()
        dialog = tray.live_diagnostics.dialog
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        with (
            patch.object(pool, "start", side_effect=RuntimeError("pool unavailable")),
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview"
            ) as capture,
        ):
            dialog.calibrate_button.click()
            self.application.processEvents()
        capture.assert_not_called()
        controller.wait_for_reading.assert_not_called()
        self.assertFalse(tray.live_stop_runner.active)
        self.assertIsNone(tray.reading_stop.running)
        self.assertTrue(dialog.calibrate_button.isEnabled())
        self.assertEqual(dialog.calibrate_button.text(), "Edit reading areas…")
        self.assertIn("pool unavailable", dialog.warning.toPlainText())
        self.assertIn("pool unavailable", tray.dashboard.status.text())

    def test_superseded_calibration_releases_the_diagnostics_button(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        controller.is_live_running = True
        controller.get_latest_diagnostic.return_value = None
        tray.live_diagnostics.open()
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        button = tray.live_diagnostics.dialog.calibrate_button
        with patch.object(tray.reading_calibration, "_begin") as edit:
            button.click()
            self.assertFalse(button.isEnabled())
            self.assertEqual(button.text(), "Stopping reading...")
            generation = tray._begin_controller_lifecycle()
            self.assertEqual(button.text(), "Edit reading areas…")
            pool.run_next()
            self.application.processEvents()
            self.assertFalse(button.isEnabled())
            self.assertTrue(tray._finish_controller_lifecycle(generation))
            self.assertTrue(button.isEnabled())
            edit.assert_not_called()

    def test_diagnostics_region_stop_timeout_allows_retry(self):
        controller = Mock(is_live_running=True)
        controller.get_latest_diagnostic.return_value = None
        controller.stop_live.side_effect = lambda: False
        controller.wait_for_reading.side_effect = TimeoutError("reader stuck")
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.live_diagnostics.open()
        dialog = tray.live_diagnostics.dialog

        dialog.calibrate_button.click()
        self.wait_until(lambda: not tray.live_stop_runner.active)

        self.assertTrue(dialog.calibrate_button.isEnabled())
        self.assertEqual(
            dialog.warning.toPlainText(),
            "Unable to stop reading: reader stuck",
        )
        tray.shutdown()

    def test_diagnostics_can_change_region_and_refresh_after_calibration(self):
        controller = Mock()
        controller.get_latest_diagnostic.return_value = None
        geometry = WindowGeometry(100, 200, 1600, 900)
        controller.get_capture_geometry.return_value = geometry
        tray_application = TrayApplication(
            self.application,
            AppSettings(capture_mode="window"),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.live_diagnostics.open()
        dialog = tray_application.live_diagnostics.dialog
        self.assertTrue(dialog.calibrate_button.isVisible())
        self.assertEqual(
            dialog.calibrate_button.accessibleDescription(),
            "Edit the dialogue box and the optional scene area.",
        )
        overlay = Mock(saved_areas=None, save_error=None)
        background = object()

        with (
            patch(
                "vntts.reading.ui.calibration.show_calibration_overlay",
                return_value=overlay,
            ) as show,
            patch(
                "vntts.reading.ui.calibration.capture_calibration_preview",
                return_value=(geometry, background),
            ),
            patch(
                "vntts.reading.ui.calibration.QTimer.singleShot",
                side_effect=lambda _delay, *args: args[-1](),
            ),
            patch.object(dialog, "request_refresh") as refresh,
        ):
            dialog.calibrate_button.click()
            self.assertTrue(dialog.isVisible())
            self.wait_until(lambda: show.called)
            show.assert_called_once_with(
                geometry,
                background=background,
                save_areas=ANY,
                capture_region=controller.capture.calibration.return_value.dialogue,
                story_region=controller.capture.calibration.return_value.scene,
                draft=False,
                language=tray_application.settings.ocr_language,
                minimum_confidence=tray_application.settings.ocr_minimum_confidence,
                discover_text_layouts=tray_application.settings.discover_text_layouts,
                read_screen_pages=False,
                game_layout=DEFAULT_READING_LAYOUT,
                story_recognizer=ANY,
            )

            overlay.closed.connect.call_args.args[0]()

            self.assertTrue(dialog.isVisible())
            refresh.assert_called_once_with()

        tray_application.shutdown()

    def test_calibration_updates_the_active_game_profile(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            region = DialogRegion(0.1, 0.6, 0.8, 0.3)
            profile = store.create(
                "Game",
                AppSettings(),
                region=region,
                ocr_regions=OCRRegions(
                    DialogRegion(0, 0, 1, 0.2), DialogRegion(0, 0.2, 1, 0.8)
                ),
            )
            tray_application = TrayApplication(
                self.application,
                AppSettings(active_profile_id=profile.id),
                controller_factory=Mock(return_value=Mock()),
                profile_store=store,
            )
            scene = DialogRegion(0, 0.1, 1, 0.9)
            binding = tray_application.reading_calibration._binding()
            tray_application.reading_calibration._save_runtime(
                ReadingAreas(region, scene, True), binding=binding
            )
            edited = GameProfileStore.load(store.path).get(profile.id)
            self.assertEqual(edited.ocr_regions, profile.ocr_regions)
            self.assertEqual(edited.story_region, scene)
            moved = DialogRegion(0.1, 0.65, 0.8, 0.3)
            tray_application.reading_calibration._save_runtime(
                ReadingAreas(moved, scene, False), binding=binding
            )

            self.assertEqual(store.get(profile.id).dialog_region, moved)
            self.assertIsNone(store.get(profile.id).ocr_regions)
            reloaded = GameProfileStore.load(store.path)
            self.assertEqual(reloaded.get(profile.id).dialog_region, moved)
            self.assertIsNone(reloaded.get(profile.id).ocr_regions)
            self.assertEqual(reloaded.get(profile.id).story_region, scene)
            tray_application.shutdown()

    def test_calibration_profile_save_failure_keeps_previous_region(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create(
                "Game",
                AppSettings(),
                ocr_regions=OCRRegions(
                    DialogRegion(0, 0, 1, 0.2), DialogRegion(0, 0.2, 1, 0.8)
                ),
            )
            tray_application = TrayApplication(
                self.application,
                AppSettings(active_profile_id=profile.id),
                controller_factory=Mock(return_value=Mock()),
                profile_store=store,
            )
            region = DialogRegion(0.1, 0.6, 0.8, 0.3)
            with patch.object(
                store, "_save_profiles", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    tray_application.reading_calibration._save_runtime(
                        ReadingAreas(region, None, False),
                        binding=tray_application.reading_calibration._binding(),
                    )

            self.assertEqual(store.get(profile.id).dialog_region, profile.dialog_region)
            self.assertEqual(store.get(profile.id).ocr_regions, profile.ocr_regions)
            self.assertEqual(GameProfileStore.load(store.path).get(profile.id), profile)
            tray_application.shutdown()

    def test_calibration_replaces_global_manual_regions_with_one_capture_area(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "region.json"
            region = DialogRegion(0.1, 0.6, 0.8, 0.3)
            save_dialog_region(
                region,
                path,
                ocr_regions=OCRRegions(
                    DialogRegion(0, 0, 1, 0.2), DialogRegion(0, 0.2, 1, 0.8)
                ),
            )
            tray = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=Mock()),
            )
            with patch.dict(os.environ, {"VNTTS_DIALOG_REGION_FILE": str(path)}):
                manual = load_ocr_regions(path)
                self.assertIsNotNone(manual)
                scene = DialogRegion(0, 0.1, 1, 0.9)
                binding = tray.reading_calibration._binding()
                tray.reading_calibration._save_runtime(
                    ReadingAreas(region, scene, True),
                    binding=binding,
                )
                self.assertEqual(load_ocr_regions(path), manual)
                moved = DialogRegion(0.1, 0.65, 0.8, 0.3)
                tray.reading_calibration._save_runtime(
                    ReadingAreas(moved, scene, False),
                    binding=binding,
                )

            self.assertEqual(load_dialog_region(path), moved)
            self.assertIsNone(load_ocr_regions(path))
            tray.shutdown()

    def test_profile_selection_reloads_runtime_with_profile_settings(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create(
                "Reverse: 1999",
                AppSettings(game_window_title="Reverse: 1999"),
            )
            selected_settings = profile.apply(AppSettings())
            controller = Mock()
            controller.start.return_value = True
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
                profile_store=store,
            )
            dialog = Mock()
            dialog.exec.return_value = SettingsDialog.DialogCode.Accepted
            dialog.settings.return_value = selected_settings

            with (
                patch("vntts.app.GameProfilesDialog", return_value=dialog),
                patch.object(tray_application, "start_hotkeys"),
                patch(
                    "vntts.app.TrayApplication._save_settings_candidate",
                    return_value=Path("settings.json"),
                ),
                patch("vntts.durable_settings.write_json_if_unchanged") as save_region,
            ):
                tray_application.open_profiles()
                self.wait_until(
                    lambda: not tray_application.profile_restart_runner.active
                )

            controller.shutdown.assert_called_once_with()
            save_region.assert_not_called()
            controller.apply_settings.assert_called_once_with(
                selected_settings, cancellation=ANY
            )
            controller.start.assert_called_once_with()
            self.assertEqual(tray_application.settings.active_profile_id, profile.id)
            self.assertEqual(tray_application.dashboard.status.text(), "")
            self.assertFalse(tray_application.settings.onboarding_completed)
            self.assertFalse(tray_application.reading_controls.state().ready)
            tray_application.shutdown()

    def test_failed_settings_write_keeps_previous_profile_active(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create("Game", AppSettings())
            original = AppSettings()
            selected = profile.apply(original)
            tray_application = TrayApplication(
                self.application,
                original,
                controller_factory=Mock(return_value=Mock()),
                profile_store=store,
            )
            dialog = Mock()
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.settings.return_value = selected
            with (
                patch("vntts.app.GameProfilesDialog", return_value=dialog),
                patch(
                    "vntts.app.TrayApplication._save_settings_candidate",
                    side_effect=OSError("disk full"),
                ),
            ):
                tray_application.open_profiles()

            self.assertIs(tray_application.settings, original)
            self.assertFalse(tray_application.profile_restart_runner.active)
            self.assertIn("disk full", tray_application.status_action.text())
            tray_application.shutdown()

    def test_profile_manager_repairs_saved_profile_without_persisting_environment_override(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            store_path = root / "profiles.json"
            settings_path = root / "settings.json"
            store = GameProfileStore(store_path)
            profile = store.create("Game", AppSettings(game_window_title="Old"))
            profile.apply(AppSettings()).updated(game_window_title="Saved").save(
                settings_path
            )
            runtime = load_app_settings(
                settings_path,
                environment={"VNTTS_GAME_WINDOW_TITLE": "Temporary"},
            )
            restored_store = GameProfileStore.load(store_path)
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(settings_path)}):
                tray = TrayApplication(
                    self.application,
                    runtime,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=restored_store,
                )
                with patch("vntts.app.GameProfilesDialog") as dialog:
                    dialog.return_value.exec.return_value = QDialog.DialogCode.Rejected
                    tray.open_profiles()

            self.assertEqual(tray.settings.game_window_title, "Temporary")
            self.assertEqual(
                GameProfileStore.load(store_path).get(profile.id).game_window_title,
                "Saved",
            )
            tray.shutdown()

    def test_profile_manager_stays_closed_when_profile_recovery_fails(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            store_path = root / "profiles.json"
            settings_path = root / "settings.json"
            store = GameProfileStore(store_path)
            profile = store.create("Game", AppSettings(game_window_title="Old"))
            saved = profile.apply(AppSettings()).updated(game_window_title="Saved")
            saved.save(settings_path)
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(settings_path)}):
                tray = TrayApplication(
                    self.application,
                    load_app_settings(settings_path, environment={}),
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore.load(store_path),
                )
                with (
                    patch.object(
                        tray.profile_store,
                        "update_from_settings",
                        side_effect=OSError("disk full"),
                    ),
                    patch("vntts.app.GameProfilesDialog") as dialog,
                ):
                    tray.open_profiles()

            dialog.assert_not_called()
            self.assertEqual(tray.settings.game_window_title, "Saved")
            self.assertEqual(
                GameProfileStore.load(store_path).get(profile.id).game_window_title,
                "Old",
            )
            self.assertIn("disk full", tray.status_action.text())
            tray.shutdown()

    def test_profile_recovery_preserves_changes_from_another_store(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            store_path = root / "profiles.json"
            settings_path = root / "settings.json"
            store = GameProfileStore(store_path)
            profile = store.create("Game", AppSettings(game_window_title="Old"))
            profile.apply(AppSettings()).updated(game_window_title="Saved").save(
                settings_path
            )
            stale = GameProfileStore.load(store_path)
            GameProfileStore.load(store_path).rename(profile.id, "Externally renamed")
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(settings_path)}):
                tray = TrayApplication(
                    self.application,
                    load_app_settings(settings_path, environment={}),
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=stale,
                )
                with patch("vntts.app.GameProfilesDialog") as dialog:
                    tray.open_profiles()

            dialog.assert_not_called()
            self.assertEqual(
                GameProfileStore.load(store_path).get(profile.id).name,
                "Externally renamed",
            )
            self.assertIn(
                "active profile could not be updated", tray.status_action.text()
            )
            tray.shutdown()

    def reading_stop_with_running_speech(self, *, live=True, interrupt=True):
        speech, queued = Future(), Future()
        speech.set_running_or_notify_cancel()
        self.addCleanup(lambda: speech.set_result(None) if not speech.done() else None)
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
            interrupt_speech=Mock(
                side_effect=lambda: (
                    speech.set_result(None) if interrupt and not speech.done() else None
                )
            ),
        )
        prepared = Future()
        prepared.set_result("prepared")
        reader.speech_executor.submit.side_effect = (prepared, queued)
        reader.playback_executor.submit.return_value = speech
        speech.add_done_callback(lambda _: setattr(reader.playback, "current", None))
        reader.playback.current = reader.speech.admit(
            SpeechChunk(0, "Alice", "Current speech")
        )
        reader.speech.admit(SpeechChunk(0, "Alice", "Queued speech"))
        reader.speech.dispatch()
        for attribute in ("capture_future", "ocr_future"):
            future = Future()
            if live:
                future.set_running_or_notify_cancel()
            else:
                future.set_result(None)
            setattr(reader.workers, attribute, future)

        class ReadingController(Mock):
            def wait_for_reading(self, timeout_seconds=5.0, *, include_speech=True):
                self.wait_requested(
                    timeout_seconds=timeout_seconds, include_speech=include_speech
                )
                self.live_reader.wait(
                    timeout_seconds=0.02, include_speech=include_speech
                )

        controller = ReadingController(
            is_ready=True,
            is_live_running=live,
            is_one_shot_read_running=False,
            live_reader=reader,
        )
        controller.runtime_control_snapshot.side_effect = (
            reader.runtime_control_snapshot
        )

        def stop_capture():
            reader.stop()
            controller.is_live_running = False
            for future in (reader.workers.capture_future, reader.workers.ocr_future):
                if not future.done():
                    future.set_result(None)

        controller.stop_live.side_effect = stop_capture

        def stop_reading():
            reader.emergency_stop()
            stop_capture()

        controller.emergency_stop.side_effect = stop_reading
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        return tray, controller, reader, speech, queued, pool

    def test_preparation_interrupts_running_speech_and_queue_before_opening_once(self):
        for live in (True, False):
            with self.subTest(live=live):
                tray, controller, reader, speech, queued, pool = (
                    self.reading_stop_with_running_speech(live=live)
                )
                self.assertFalse(speech.cancel())
                with patch.object(tray, "open_pregeneration") as opened:
                    TrayApplication.open_pregeneration(tray)
                    TrayApplication.open_pregeneration(tray)
                    opened.assert_not_called()
                    self.assertTrue(tray.live_stop_runner.active)
                    pool.run_next()
                    self.wait_until(lambda: opened.called)
                    self.application.processEvents()
                    opened.assert_called_once_with()
                controller.emergency_stop.assert_called_once_with()
                controller.stop_live.assert_not_called()
                controller.wait_requested.assert_called_once_with(
                    timeout_seconds=5.0, include_speech=True
                )
                reader.interrupt_speech.assert_called_once_with()
                self.assertTrue(speech.done())
                self.assertFalse(speech.cancelled())
                self.assertTrue(queued.cancelled())
                self.assertTrue(reader.workers.capture_future.done())
                self.assertTrue(reader.workers.ocr_future.done())
                self.assertFalse(tray._needs_modal_stop())
                self.assertIsNone(tray.reading_stop.pending)
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_settings_and_history_interrupt_speech_before_opening(self):
        for target in ("settings", "history"):
            with self.subTest(target=target):
                tray, controller, reader, speech, queued, pool = (
                    self.reading_stop_with_running_speech()
                )
                controller.unresolved_live_speakers.return_value = ()
                controller.toggle_live.side_effect = lambda: (
                    setattr(controller, "is_live_running", True) or True
                )
                dialog = Mock()

                def inspect_dialog():
                    self.assertFalse(controller.is_live_running)
                    self.assertTrue(speech.done())
                    return QDialog.DialogCode.Rejected

                dialog.exec.side_effect = inspect_dialog
                with (
                    patch.object(tray, "_create_settings_dialog", return_value=dialog),
                    patch("vntts.app.DialogueHistoryDialog", return_value=dialog),
                ):
                    getattr(tray, f"open_{target}")()
                    dialog.exec.assert_not_called()
                    pool.run_next()
                    self.wait_until(lambda: dialog.exec.called)
                    dialog.exec.assert_called_once_with()
                controller.emergency_stop.assert_called_once_with()
                controller.stop_live.assert_not_called()
                reader.interrupt_speech.assert_called_once_with()
                self.assertTrue(queued.cancelled())
                if target == "history":
                    controller.toggle_live.assert_called_once_with()
                    self.assertTrue(controller.is_live_running)
                else:
                    controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_preparation_real_speech_timeout_discards_continuation_without_retry(self):
        tray, controller, reader, speech, queued, pool = (
            self.reading_stop_with_running_speech(interrupt=False)
        )
        with patch.object(tray, "open_pregeneration") as opened:
            TrayApplication.open_pregeneration(tray)
            pool.run_next()
            self.wait_until(lambda: not tray.live_stop_runner.active)
            self.assertEqual(
                tray.dashboard.status.text(),
                "Unable to stop reading: Timed out while waiting for reading to stop. "
                "Please try again.",
            )
            self.assertFalse(speech.done())
            self.assertTrue(queued.cancelled())
            self.assertTrue(reader.workers.capture_future.done())
            self.assertTrue(reader.workers.ocr_future.done())
            self.assertTrue(tray.reading_stop.needs_drain)
            self.assertIsNone(tray.reading_stop.pending)
            opened.assert_not_called()
            speech.set_result(None)
            self.application.processEvents()
            self.assertEqual(pool.tasks, [])
            opened.assert_not_called()
        controller.emergency_stop.assert_called_once_with()
        controller.wait_requested.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        controller.toggle_live.assert_not_called()

    def test_capture_only_stop_preserves_running_speech_and_queue(self):
        tray, controller, reader, speech, queued, _pool = (
            self.reading_stop_with_running_speech()
        )
        opened = Mock()
        tray._stop_live_then(opened, "", wait_for_speech=False)
        _pool.run_next()
        self.wait_until(lambda: opened.called)
        controller.stop_live.assert_called_once_with()
        controller.emergency_stop.assert_not_called()
        controller.wait_requested.assert_called_once_with(
            timeout_seconds=5.0, include_speech=False
        )
        reader.interrupt_speech.assert_not_called()
        self.assertFalse(speech.done())
        self.assertFalse(queued.done())
        self.assertTrue(reader.workers.capture_future.done())
        self.assertTrue(reader.workers.ocr_future.done())

    def test_live_stop_errors_preserve_details_and_explain_empty_exceptions(self):
        for error, detail in (
            (
                TimeoutError(),
                "Timed out while waiting for reading to stop. Please try again.",
            ),
            (TimeoutError("reader stuck"), "reader stuck"),
            (RuntimeError(), "RuntimeError"),
            (RuntimeError("backend unavailable"), "backend unavailable"),
        ):
            with self.subTest(error=repr(error)):
                controller = Mock(is_ready=True, is_live_running=True)
                controller.wait_for_reading.side_effect = error
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.live_stop_runner.thread_pool = ImmediateTaskPool()
                opened = Mock()
                tray._stop_live_then(opened, "Stopping reading...")
                self.wait_until(lambda: not tray.live_stop_runner.active)
                self.assertEqual(
                    tray.dashboard.status.text(), f"Unable to stop reading: {detail}"
                )
                self.assertIsNone(tray.reading_stop.pending)
                opened.assert_not_called()
                tray.shutdown()

    def test_live_modal_stop_wait_does_not_block_qt_events(self):
        controller = Mock()
        controller.is_live_running = True
        release = Event()

        def toggle_live():
            controller.is_live_running = False
            return False

        controller.emergency_stop.side_effect = toggle_live
        controller.wait_for_reading.side_effect = lambda **_kwargs: release.wait(2)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        opened = []
        heartbeat = []

        with patch.object(
            tray_application,
            "_open_history_dialog",
            side_effect=lambda resume, *, paused, from_ocr: opened.append(
                (resume, paused, from_ocr)
            ),
        ):
            tray_application.open_history()
            QTimer.singleShot(0, lambda: heartbeat.append(True))
            self.application.processEvents()
            self.assertEqual(heartbeat, [True])
            self.assertEqual(opened, [])
            self.assertTrue(tray_application.live_stop_runner.active)
            release.set()
            self.wait_until(lambda: opened == [(True, False, False)])

        tray_application.shutdown()

    def test_live_modal_stop_timeout_restores_actions_for_retry(self):
        controller = Mock()
        controller.is_live_running = True

        def toggle_live():
            controller.is_live_running = False
            return False

        controller.emergency_stop.side_effect = toggle_live
        controller.wait_for_reading.side_effect = TimeoutError("reader stuck")
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.live_stop_runner.thread_pool = Mock(
            start=lambda task: task.run()
        )
        tray_application.set_ready(True)

        with patch.object(tray_application, "_open_history_dialog") as opened:
            tray_application.open_history()
            self.wait_until(lambda: not tray_application.live_stop_runner.active)

        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        opened.assert_not_called()
        self.assertTrue(tray_application.history_action.isEnabled())
        self.assertIn(
            "Unable to stop reading: reader stuck",
            tray_application.status_action.text(),
        )
        controller.wait_for_reading.side_effect = None
        resumed = Mock()
        tray_application._stop_live_then(resumed, "Retrying stop...")
        self.wait_until(lambda: resumed.called)
        self.assertEqual(controller.emergency_stop.call_count, 2)
        controller.toggle_live.assert_not_called()
        tray_application.shutdown()

    def test_modal_retry_waits_for_speech_after_capture_already_stopped(self):
        for target in ("settings", "history", "preparation"):
            with self.subTest(target=target):
                controller = Mock(is_ready=True, is_live_running=True)
                controller.live_reader.runtime_control_snapshot.return_value = {}
                controller.emergency_stop.side_effect = lambda: setattr(
                    controller, "is_live_running", False
                )
                controller.wait_for_reading.side_effect = TimeoutError("speech busy")
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                tray.live_stop_runner.thread_pool = ImmediateTaskPool()
                opener = {
                    "settings": tray.open_settings,
                    "history": tray.open_history,
                    "preparation": tray.open_pregeneration,
                }[target]
                with (
                    patch.object(tray, "_create_settings_dialog") as settings,
                    patch.object(tray, "_open_history_dialog") as history,
                    patch.object(tray, "open_pregeneration") as preparation,
                ):
                    settings.return_value.exec.return_value = (
                        QDialog.DialogCode.Rejected
                    )
                    opener()
                    self.wait_until(lambda: not tray.live_stop_runner.active)
                    self.assertFalse(controller.is_live_running)
                    self.assertTrue(tray._needs_modal_stop())
                    pool = ManualThreadPool()
                    tray.live_stop_runner.thread_pool = pool
                    controller.wait_for_reading.side_effect = None
                    opener()
                    self.assertTrue(tray.live_stop_runner.active)
                    for opened in (settings, history, preparation):
                        opened.assert_not_called()
                    heartbeat = []
                    QTimer.singleShot(0, lambda: heartbeat.append(True))
                    self.application.processEvents()
                    self.assertEqual(heartbeat, [True])
                    pool.run_next()
                    self.wait_until(lambda: not tray.live_stop_runner.active)
                    self.wait_until(lambda: not tray._needs_modal_stop())
                    self.application.processEvents()
                    if target == "settings":
                        settings.assert_called_once_with()
                    elif target == "history":
                        history.assert_called_once_with(
                            False, paused=False, from_ocr=False
                        )
                    else:
                        preparation.assert_called_once_with()
                    controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_settings_waits_for_one_shot_capture_and_speech_without_live_capture(self):
        class WaitingController(Mock):
            def wait_for_reading(self, timeout_seconds=5.0, *, include_speech=True):
                self.drain(
                    timeout_seconds=timeout_seconds, include_speech=include_speech
                )

        controller = WaitingController(
            is_ready=True, is_live_running=False, is_one_shot_read_running=True
        )
        controller.runtime_control_snapshot.return_value = {
            "starting": True,
            "queued": True,
        }
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool

        def drained(**_kwargs):
            controller.is_one_shot_read_running = False
            controller.runtime_control_snapshot.return_value = {}

        controller.drain.side_effect = drained
        with patch.object(tray, "_create_settings_dialog") as settings:
            settings.return_value.exec.return_value = QDialog.DialogCode.Rejected
            tray.open_settings()
            self.assertTrue(tray.live_stop_runner.active)
            settings.assert_not_called()
            pool.run_next()
            self.wait_until(lambda: settings.called)
        controller.drain.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )
        controller.emergency_stop.assert_called_once_with()
        controller.stop_live.assert_not_called()
        controller.live_reader.wait.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_one_shot_lifecycle_snapshot_refreshes_all_reading_controls(self):
        controller = Mock(is_ready=True, is_live_running=False)
        snapshot = {"starting": False, "speaking": True, "queued": False}
        controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)
        controller.live_reader.runtime_control_snapshot.return_value = {
            "speaking": True
        }
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        self.assertEqual(tray.dashboard.reading_state.text(), "Reading current line")
        self.assertEqual(tray.compact_controller.mode.text(), "Speaking")
        self.assertEqual(tray.live_action.text(), "Stop reading")
        self.assertFalse(tray.read_action.isEnabled())

        snapshot["speaking"] = False
        tray.speech_runtime_timer.timeout.emit()
        self.assertEqual(tray.dashboard.reading_state.text(), "Reading stopped")
        self.assertEqual(tray.compact_controller.mode.text(), "Ready")
        self.assertEqual(tray.live_action.text(), "Start reading")
        self.assertTrue(tray.read_action.isEnabled())
        self.assertTrue(tray.dashboard.read_button.isEnabled())
        self.assertTrue(tray.compact_controller.read_button.isEnabled())

    def test_playback_updates_both_views_without_polling_or_replacing_status(self):
        controller = Mock(is_ready=True, is_live_running=True, game_focused=True)
        factory = Mock(return_value=controller)
        snapshot = {"queued": True, "speaking": False}
        controller.runtime_control_snapshot.side_effect = snapshot.copy
        tray = TrayApplication(
            self.application, AppSettings(), controller_factory=factory
        )
        tray.speech_runtime_timer.stop()
        tray.set_ready(True)
        tray.set_status("Keep this message")
        changed = factory.call_args.kwargs["playback_state_handler"]
        self.assertEqual(tray.compact_controller.mode.text(), "Preparing line")
        tray.set_dialog("Mira", "Hello.")
        snapshot.update(
            speaking=True,
            speaking_character="Narrator",
            speaking_text="Mira.",
            audio_source="Speaker announcement",
        )
        changed()
        self.assertEqual(tray.dashboard.reading_state.text(), "Announcing speaker")
        self.assertEqual(tray.dashboard.dialogue_card.title(), "Last detected line")
        self.assertEqual(tray.compact_controller.dialogue.toPlainText(), "Mira.")
        snapshot.update(
            speaking_character="Mira",
            speaking_text="Hello.",
            audio_source="Live TTS (pocket-tts)",
        )
        changed()
        self.assertEqual(tray.dashboard.reading_state.text(), "Speaking")
        self.assertEqual(tray.dashboard.dialogue_card.title(), "Current line")
        self.assertEqual(tray.compact_controller.mode.text(), "Speaking")
        snapshot.clear()
        changed()
        self.assertEqual(tray.compact_controller.mode.text(), "Waiting for next line")
        self.assertEqual(tray.dashboard.status.text(), "Keep this message")

    def test_compact_playback_pair_comes_from_snapshot_and_survives_new_ocr(self):
        controller = Mock(is_ready=True, is_live_running=True)
        snapshot = {
            "speaking": True,
            "speaking_character": "Mira",
            "speaking_text": "The line being spoken.",
        }
        controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        tray.set_dialog("Ada", "A later OCR observation.")
        self.assertEqual(tray.compact_controller.speaker.toPlainText(), "Mira")
        self.assertEqual(
            tray.compact_controller.dialogue.toPlainText(), snapshot["speaking_text"]
        )
        snapshot.update(speaking=False, paused=True, output_interrupted=True)
        tray._refresh_speech_runtime()
        self.assertEqual(tray.compact_controller.speaker.toPlainText(), "Mira")
        self.assertEqual(
            tray.compact_controller.dialogue.toPlainText(), snapshot["speaking_text"]
        )
        snapshot.clear()
        tray._refresh_speech_runtime()
        self.assertEqual(
            tray.compact_controller.dialogue.toPlainText(), "The line being spoken."
        )
        tray.compact_controller.reset_session()
        self.assertEqual(tray.compact_controller.dialogue.toPlainText(), "")

    def test_routine_auto_advance_statuses_only_reach_support_log(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        controller = tray.controller
        tray.show_error("Support bundle export failed")
        for state, message in (
            ("dispatched", "Auto advance key sent; waiting for dialogue change"),
            ("dialogue-hidden", "Waiting for dialogue to return"),
            ("confirmed", "Auto advance confirmed by new dialogue"),
        ):
            with self.subTest(state=state):
                controller.reading_feedback.advance_changed(state, 3, 1)
                self.assertEqual(tray.support_log.snapshot()[-1]["message"], message)
                self.assertEqual(
                    tray.status_action.text(), "Support bundle export failed"
                )
                self.assertEqual(
                    tray.dashboard.status.text(), "Support bundle export failed"
                )

        sequence_status = controller.get_live_sequence_status()
        cursor = Mock()
        cursor.bounded_visible_successors.return_value = (
            Mock(event_id="next", is_speech=True),
        )
        with (
            patch.object(controller.navigation, "cursor", cursor),
            patch.object(
                controller, "poll_live_sequence_status", return_value=sequence_status
            ),
        ):
            controller.reading_feedback.advance_changed("dispatched", 3, 1)
            self.assertIn("in-game decision", tray.dashboard.status.text())

    def test_reading_shows_anecdote_mode_alongside_continuation_notice(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        tray.controller.live_reader = reader
        tray.set_ready(True)
        self.assertTrue(tray.dashboard.anecdote_mode.isHidden())

        for kind in ("anecdote", "pending"):
            with self.subTest(kind=kind):
                reader.frames.latest = FrameSnapshot(
                    SimpleNamespace(layout_id="anecdote", layout_kind=kind)
                )
                notice = "Select a route. Reading resumes with the next entry."
                reader.notices.set_message(reader.active_generation, notice)
                tray._refresh_speech_runtime()
                self.assertFalse(tray.dashboard.anecdote_mode.isHidden())
                self.assertEqual(tray.dashboard.anecdote_mode.text(), "Anecdote")
                self.assertEqual(tray.dashboard.reading_notice.text(), notice)
                self.assertFalse(tray.dashboard.reading_notice.isHidden())
                self.assertEqual(
                    tray.dashboard.auto_advance_check.text(),
                    "Auto advance by clicking text",
                )

        reader.frames.latest = FrameSnapshot(SimpleNamespace(layout_id="dialogue"))
        tray._refresh_speech_runtime()
        self.assertTrue(tray.dashboard.anecdote_mode.isHidden())
        self.assertEqual(
            tray.dashboard.auto_advance_check.text(), "Auto advance after speech"
        )

        reader.frames.latest = FrameSnapshot(SimpleNamespace(layout_id="anecdote"))
        reader.request_emergency_stop()
        tray._refresh_speech_runtime()
        self.assertTrue(tray.dashboard.anecdote_mode.isHidden())
        self.assertTrue(tray.dashboard.reading_notice.isHidden())
        tray.controller.live_reader = None

    def test_compact_actionable_notice_uses_typed_generation_bound_state(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=lambda settings, **options: AppController(
                settings, tts_factory=Mock(), **options
            ),
        )
        controller = tray.controller
        reader = LiveDialogReader(
            capture_executor=Mock(),
            ocr_executor=Mock(),
            speech_executor=Mock(),
            playback_executor=Mock(),
            capture_frame=Mock(),
            recognize_frame=Mock(),
            prepare_chunk=Mock(),
            play_prepared=Mock(),
            report_error=Mock(),
        )
        controller.live_reader = reader
        tray.set_ready(True)
        reader.active_generation = 3
        for event, copy in (
            ("failed", "Advance manually with Space"),
            ("successor-unavailable", "Read once or advance manually"),
            ("blocked", "Open Reading to resynchronize"),
        ):
            controller.reading_feedback.advance_changed(event, 3, 1)
            tray._refresh_speech_runtime()
            self.assertIn(copy, tray.compact_controller.action_reason.toPlainText())
            tray.set_status("Reading resumed")
            self.assertIn(copy, tray.dashboard.reading_notice.text())
        reader._set_generation(4)
        controller.live_reader_session_id = "current-session"
        controller.reading_feedback.advance_changed(
            "failed", 4, 1, session_id="previous-session"
        )
        tray._refresh_speech_runtime()
        self.assertEqual(reader.runtime_control_snapshot()["reading_notice"], "")
        self.assertTrue(tray.dashboard.reading_notice.isHidden())
        self.assertNotIn(
            "resynchronize", tray.compact_controller.action_reason.toPlainText()
        )
        reader.advance.blocked_generation = 4
        controller.reading_feedback.advance_changed("preparation-failed", 4, 2)
        tray._refresh_speech_runtime()
        self.assertIn(
            "could not be prepared", tray.compact_controller.action_reason.toPlainText()
        )
        reader.clear_queue()
        tray._refresh_speech_runtime()
        self.assertNotIn(
            "could not be prepared", tray.compact_controller.action_reason.toPlainText()
        )
        reader._set_generation(5)
        controller.dialogue_playback.guard_original_completion(
            reader,
            SpeechChunk(5, "Mira", "An original voiced line."),
            PreparedSourceAudioPassThrough("line-5", "hash", "voice-5"),
        )
        tray._refresh_speech_runtime()
        self.assertIn(
            "Advance manually when the line ends",
            tray.compact_controller.action_reason.toPlainText(),
        )
        controller.live_reader = None

    def test_compact_start_failure_is_actionable_and_next_start_clears_it(self):
        controller = Mock(is_ready=True, is_live_running=False)
        controller.runtime_control_snapshot.return_value = {}
        controller.live_scope_identification_match_result = None
        controller.unresolved_live_speakers.return_value = ()
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        tray.compact_controller.set_runtime_controls(
            RuntimeControlState(
                ready=True,
                speaking=True,
                speaking_character="Mira",
                speaking_text="Old source line.",
            )
        )
        for failure, instruction in (
            ("no-dialog-text", "try Start again"),
            ("ocr-uncertain", "check its area in Reading"),
            ("capture-target-unavailable", "check the capture source"),
            (None, "try Start again"),
        ):
            tray.live_scope._report_failure(failure)
            self.assertIn(
                instruction, tray.compact_controller.action_reason.toPlainText()
            )

        def start_live():
            tray.signals.sequence_status_changed.emit(
                LiveSequenceStatus(
                    mode="audio-manual",
                    state="manual",
                    recovery_required=True,
                    expected_candidate_count=1,
                )
            )
            return True

        controller.toggle_live.side_effect = start_live
        self.assertTrue(tray.live_scope.start())
        self.assertEqual(tray.compact_controller._warning, "")
        self.assertEqual(tray.compact_controller.dialogue.toPlainText(), "")
        self.assertFalse(tray.compact_controller.sequence_expected_button.isHidden())

    def test_compact_open_reading_preserves_active_playback(self):
        controller = Mock(is_ready=True, is_live_running=True)
        controller.runtime_control_snapshot.return_value = {"speaking": True}
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.dashboard.show_voices()
        tray.show_compact_controls(persist=False)
        with patch.object(tray, "_save_compact_preference"):
            tray.compact_controller.full_button.click()
        self.assertTrue(tray.dashboard.isVisible())
        self.assertEqual(
            tray.dashboard.sections.tabText(tray.dashboard.sections.currentIndex()),
            "Reading",
        )
        controller.emergency_stop.assert_not_called()
        controller.toggle_live.assert_not_called()
        self.assertTrue(controller.is_live_running)

    def test_presented_stop_cannot_start_a_read_that_just_finished(self):
        for control in ("tray", "dashboard", "compact"):
            with self.subTest(control=control):
                controller = Mock(is_ready=True, is_live_running=False)
                snapshot = {"starting": False, "speaking": True}
                controller.runtime_control_snapshot.side_effect = lambda: dict(snapshot)
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.set_ready(True)
                snapshot["speaking"] = False
                with patch.object(tray, "_request_stop_reading") as stop:
                    if control == "tray":
                        tray.live_action.trigger()
                    elif control == "dashboard":
                        tray.dashboard.live_button.click()
                    else:
                        tray.compact_controller.live_button.click()
                    stop.assert_called_once_with()
                controller.toggle_live.assert_not_called()
                controller.read_once.assert_not_called()

    def test_live_modal_backend_stop_does_not_block_qt_events(self):
        controller = Mock(is_live_running=True)
        entered, release = Event(), Event()

        def stop_live():
            entered.set()
            release.wait(2)
            controller.is_live_running = False
            return True

        controller.emergency_stop.side_effect = stop_live
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        opened, heartbeat = Mock(), []
        try:
            tray._stop_live_then(opened, "Stopping before opening...")
            self.wait_until(entered.is_set)
            QTimer.singleShot(0, lambda: heartbeat.append(True))
            self.wait_until(lambda: bool(heartbeat))
            self.assertTrue(tray.live_stop_runner.active)
            opened.assert_not_called()
            controller.wait_for_reading.assert_not_called()
        finally:
            release.set()
        self.wait_until(lambda: opened.called)
        controller.toggle_live.assert_not_called()
        tray.shutdown()

    def test_stale_live_stop_worker_cannot_stop_or_open_a_new_session(self):
        controller = Mock(is_live_running=True)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        pool, opened = ManualThreadPool(), Mock()
        tray.live_stop_runner.thread_pool = pool

        tray._stop_live_then(opened, "Stopping before opening...")
        tray.session_owner.begin()
        pool.run_next()
        self.application.processEvents()

        controller.stop_live.assert_not_called()
        controller.emergency_stop.assert_not_called()
        controller.wait_for_reading.assert_not_called()
        opened.assert_not_called()

    def test_stop_from_live_changed_cannot_rearm_a_deferred_window(self):
        tray, _controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        tray.live_stop_runner.thread_pool = ImmediateTaskPool()
        opened, cancelled = Mock(), Mock()

        def stop_again(_running):
            tray.signals.live_changed.disconnect(stop_again)
            tray.emergency_stop()

        tray.signals.live_changed.connect(stop_again)
        tray._stop_live_then(opened, "", on_failure=cancelled)
        self.application.processEvents()
        opened.assert_not_called()
        cancelled.assert_called_once_with(None)

    def test_stop_during_history_wait_uses_the_same_drain_and_drops_the_window(self):
        tray, controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = pool
        controller.is_live_running = True
        with patch.object(tray, "_open_history_dialog") as history:
            tray.open_history()
            tray._request_stop_reading()
            pool.run_next()
            self.application.processEvents()
            self.assertEqual(pool.tasks, [])
            history.assert_not_called()
        controller.emergency_stop.assert_called_once_with()
        controller.wait_for_reading.assert_called_once_with(
            timeout_seconds=5.0, include_speech=True
        )

    def test_quit_discards_queued_live_stop_continuation(self):
        tray, _controller, _pool = self._cold_reading_tray()
        self.addCleanup(tray.shutdown)
        opened, cancelled = Mock(), Mock()
        tray.live_stop_runner.thread_pool = ImmediateTaskPool()
        with patch.object(self.application, "quit"):
            tray._stop_live_then(opened, "", on_failure=cancelled)
            tray.request_quit()
            self.application.processEvents()
        opened.assert_not_called()
        cancelled.assert_called_once_with(None)

    def test_queued_live_stop_continuation_checks_shutdown_again(self):
        controller = Mock(is_live_running=True)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        opened = Mock()
        tray.live_stop_runner.thread_pool = ImmediateTaskPool()
        tray._stop_live_then(opened, "")
        tray.shutdown()
        self.application.processEvents()

        opened.assert_not_called()

    def test_profile_restart_does_not_block_qt_events(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create("Reverse: 1999", AppSettings())
            selected_settings = profile.apply(AppSettings())
            started = Event()
            release = Event()
            controller = Mock()
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
                profile_store=store,
            )
            self.addCleanup(tray_application.shutdown)

            def start_with_notice():
                tray_application.signals.status_changed.emit("Warming speech model")
                started.set()
                return release.wait(2)

            controller.start.side_effect = start_with_notice
            previous_status = "Diagnostic recording failed"
            tray_application.set_status(previous_status)
            dialog = Mock()
            dialog.exec.return_value = SettingsDialog.DialogCode.Accepted
            dialog.settings.return_value = selected_settings
            heartbeat = []

            with (
                patch("vntts.app.GameProfilesDialog", return_value=dialog),
                patch(
                    "vntts.app.TrayApplication._save_settings_candidate",
                    return_value=Path("settings.json"),
                ),
            ):
                tray_application.open_profiles()
                self.assertTrue(started.wait(1))
                QTimer.singleShot(0, lambda: heartbeat.append(True))
                self.application.processEvents()
                self.assertEqual(heartbeat, [True])
                self.assertTrue(tray_application.profile_restart_runner.active)
                self.assertFalse(tray_application.profiles_action.isEnabled())
                self.assertFalse(tray_application.dashboard.loading_panel.isHidden())
                self.assertEqual(
                    tray_application.dashboard.status.text(), previous_status
                )
                release.set()
                self.wait_until(
                    lambda: not tray_application.profile_restart_runner.active
                )

            self.assertTrue(tray_application.profiles_action.isEnabled())
            self.assertTrue(tray_application.dashboard.loading_panel.isHidden())
            self.assertEqual(tray_application.dashboard.status.text(), previous_status)

    def test_profile_restart_failure_keeps_the_detailed_reason(self):
        cases = (
            (False, None, "Game window is unavailable"),
            (None, OSError("Unable to start speech engine"), None),
        )
        for ready, error, reported_error in cases:
            with self.subTest(error=error, reported_error=reported_error):
                controller = Mock(is_ready=False, is_live_running=False)
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                self.addCleanup(tray.shutdown)
                tray._profile_restart_generation = tray._begin_controller_lifecycle()
                tray.last_controller_error = reported_error
                tray._profile_restart_finished(ready, error)

                self.assertTrue(tray.dashboard.loading_panel.isHidden())
                self.assertIn(
                    reported_error or str(error), tray.dashboard.status.text()
                )

    def test_settings_save_keeps_existing_and_newer_status_through_apply(self):
        for restart in (False, True):
            for existing in ("", "Diagnostic recording failed"):
                with self.subTest(restart=restart, existing=existing):
                    original = AppSettings(speech_backend="pocket-tts")
                    candidate = original.updated(
                        speech_backend="moss-tts" if restart else "pocket-tts",
                        output_volume_percent=45,
                    )
                    controller = Mock(settings=original, is_ready=restart)
                    controller.is_live_running = False
                    controller.start.return_value = True
                    tray = TrayApplication(
                        self.application,
                        original,
                        controller_factory=Mock(return_value=controller),
                    )
                    tray.lifecycle.ready = restart

                    def reload_with_notice():
                        tray.signals.status_changed.emit("Speech runtime ready")
                        return True

                    controller.start.side_effect = reload_with_notice
                    pool = ManualThreadPool()
                    tray.configuration_runner.thread_pool = pool
                    dialog = Mock()
                    dialog.exec.return_value = QDialog.DialogCode.Accepted
                    dialog.settings.return_value = candidate
                    details = f"{existing}: recorder stream stopped" if existing else ""
                    tray.set_status(existing, details=details)
                    with (
                        patch.object(
                            tray, "_create_settings_dialog", return_value=dialog
                        ),
                        patch.object(
                            tray,
                            "_save_settings_candidate",
                            return_value=Path("settings.json"),
                        ),
                    ):
                        tray.open_settings()
                    self.assertTrue(tray.configuration_runner.active)
                    self.assertEqual(tray.dashboard.status.text(), existing)
                    self.assertEqual(tray.dashboard.status.toolTip(), details)
                    self.assertEqual(tray.status_action.toolTip(), details)
                    if existing:
                        existing = "Audio output failed while settings were applying"
                        details = f"{existing}: device disconnected"
                        tray.set_status(existing, details=details)
                    pool.run_next()
                    self.application.processEvents()
                    self.assertFalse(tray.configuration_runner.active)
                    self.assertEqual(tray.dashboard.status.text(), existing)
                    self.assertEqual(tray.dashboard.status.toolTip(), details)
                    self.assertEqual(tray.status_action.toolTip(), details)
                    controller.apply_settings.assert_called_once_with(
                        candidate, cancellation=ANY
                    )
                    self.assertEqual(controller.start.called, restart)
                    tray.shutdown()

    def test_settings_profile_failure_prevents_runtime_apply(self):
        root = Path(os.environ["VNTTS_SETTINGS_FILE"]).parent
        store = GameProfileStore(root / "profiles.json")
        profile = store.create("Game", AppSettings())
        original = profile.apply(AppSettings())
        controller = Mock(settings=original, is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application,
            original,
            profile_store=store,
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = original.updated(ocr_language="fr")
        with (
            patch.object(tray, "_create_settings_dialog", return_value=dialog),
            patch.object(
                store, "update_from_settings", side_effect=OSError("profile disk full")
            ),
        ):
            tray.open_settings()
        self.assertIn("profile disk full", tray.dashboard.status.text())
        self.assertEqual(tray.settings, original)
        self.assertFalse(tray._settings_path.exists())
        controller.apply_settings.assert_not_called()
        tray.shutdown()

    def test_quiet_settings_save_reports_runtime_apply_and_reload_failures(self):
        for failure in ("apply failed", "reload failed", "reload refused"):
            with self.subTest(failure=failure):
                restart = failure.startswith("reload")
                original = AppSettings(speech_backend="pocket-tts")
                controller = Mock(settings=original, is_ready=restart)
                controller.is_live_running = False
                if failure == "reload refused":
                    controller.start.side_effect = [False, True]
                elif restart:
                    controller.start.side_effect = [RuntimeError(failure), True]
                else:
                    controller.apply_settings.side_effect = RuntimeError(failure)
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
                tray.lifecycle.ready = restart
                pool = ManualThreadPool()
                tray.configuration_runner.thread_pool = pool
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = original.updated(
                    speech_backend="moss-tts" if restart else "pocket-tts",
                    output_volume_percent=45,
                )
                with (
                    patch.object(tray, "_create_settings_dialog", return_value=dialog),
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        return_value=Path("settings.json"),
                    ),
                ):
                    tray.open_settings()
                pool.run_next()
                self.application.processEvents()
                self.assertIn(
                    "runtime reconfiguration failed", tray.dashboard.status.text()
                )
                if failure != "reload refused":
                    self.assertIn(failure, tray.status_action.toolTip())
                self.assertNotIn("cancelled", tray.status_action.toolTip())
                tray.shutdown()

    def test_settings_and_assets_apply_without_blocking_qt_events(self):
        original = AppSettings()
        candidate = original.updated(game_window_title="Changed")
        for dialog_name, method_name in (
            ("SettingsDialog", "open_settings"),
            ("AssetManagerDialog", "open_assets"),
        ):
            with self.subTest(method=method_name):
                started = Event()
                release = Event()
                controller = Mock(settings=original)

                def blocked_apply(_settings, **_options):
                    started.set()
                    release.wait(2)

                controller.apply_settings.side_effect = blocked_apply
                tray_application = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=controller),
                )
                dialog = Mock()
                dialog.exec.return_value = QDialog.DialogCode.Accepted
                dialog.settings.return_value = candidate
                heartbeat = []
                with (
                    patch(f"vntts.app.{dialog_name}", return_value=dialog),
                    patch(
                        "vntts.app.TrayApplication._save_settings_candidate",
                        return_value=Path("settings.json"),
                    ),
                ):
                    getattr(tray_application, method_name)()
                    QTimer.singleShot(0, lambda: heartbeat.append(True))
                    self.wait_until(lambda: started.is_set() and bool(heartbeat))
                    self.assertTrue(tray_application.configuration_runner.active)
                    self.assertFalse(tray_application.settings_action.isEnabled())
                    self.assertFalse(tray_application.assets_action.isEnabled())
                    release.set()
                    self.wait_until(
                        lambda: not tray_application.configuration_runner.active
                    )

                controller.apply_settings.assert_called_once_with(
                    candidate,
                    cancellation=ANY,
                )
                self.assertTrue(tray_application.settings_action.isEnabled())
                tray_application.shutdown()

    def test_saved_settings_runtime_apply_can_be_cancelled(self):
        original = AppSettings()
        candidate = original.updated(game_window_title="Changed")
        started = Event()
        controller = Mock(settings=original)

        def blocked_apply(_settings, *, cancellation):
            started.set()
            cancellation.wait(2)
            return False

        def cancel(cancellation, *, allow_pending):
            cancellation.set()
            return True

        controller.apply_settings.side_effect = blocked_apply
        controller.cancel_settings_apply.side_effect = cancel
        tray_application = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = candidate
        with (
            patch("vntts.app.SettingsDialog", return_value=dialog),
            patch(
                "vntts.app.TrayApplication._save_settings_candidate",
                return_value=Path("settings.json"),
            ),
        ):
            tray_application.open_settings()
            self.wait_until(started.is_set)
            self.assertTrue(tray_application.cancel_configuration_action.isVisible())
            self.assertTrue(tray_application.cancel_configuration_action.isEnabled())
            tray_application.cancel_configuration_action.trigger()
            self.wait_until(lambda: not tray_application.configuration_runner.active)

        cancellation = controller.apply_settings.call_args.kwargs["cancellation"]
        controller.cancel_settings_apply.assert_called_once_with(
            cancellation, allow_pending=True
        )
        self.assertIs(tray_application.settings, candidate)
        self.assertIn("saved settings", tray_application.status_action.text().lower())
        self.assertFalse(tray_application.cancel_configuration_action.isVisible())
        controller.request_shutdown.assert_not_called()
        tray_application._request_stop_reading()
        self.wait_until(lambda: not tray_application.live_stop_runner.active)
        controller.emergency_stop.assert_called_once_with()
        tray_application.shutdown()

    def test_profile_restart_disables_runtime_and_quit_prevents_restart(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create("Reverse: 1999", AppSettings())
            selected_settings = profile.apply(AppSettings())
            entered = Event()
            release = Event()
            controller = Mock()

            def blocked_shutdown():
                entered.set()
                release.wait(2)

            controller.shutdown.side_effect = blocked_shutdown
            controller.start.return_value = True
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
                profile_store=store,
            )
            tray_application.set_ready(True)
            dialog = Mock()
            dialog.exec.return_value = SettingsDialog.DialogCode.Accepted
            dialog.settings.return_value = selected_settings

            with (
                patch("vntts.app.GameProfilesDialog", return_value=dialog),
                patch(
                    "vntts.app.TrayApplication._save_settings_candidate",
                    return_value=Path("settings.json"),
                ),
            ):
                tray_application.open_profiles()
                self.assertTrue(entered.wait(1))
                self.application.processEvents()
                self.assertFalse(tray_application.read_action.isEnabled())
                self.assertFalse(tray_application.live_action.isEnabled())
                self.assertFalse(tray_application.dashboard.read_button.isEnabled())
                tray_application.shutdown()
                release.set()
                tray_application.profile_restart_runner.thread_pool.waitForDone(2_000)
                self.application.processEvents()

            controller.start.assert_not_called()
            controller.apply_settings.assert_not_called()
            self.assertFalse(tray_application.read_action.isEnabled())
            self.assertFalse(tray_application.history_action.isEnabled())

    def test_quit_during_profile_start_cleans_up_the_late_runtime(self):
        with TemporaryDirectory() as temporary_directory:
            store = GameProfileStore(Path(temporary_directory) / "profiles.json")
            profile = store.create("Reverse: 1999", AppSettings())
            selected_settings = profile.apply(AppSettings())
            entered = Event()
            release = Event()
            controller = Mock()

            def blocked_start():
                entered.set()
                release.wait(2)
                return True

            controller.start.side_effect = blocked_start
            tray_application = TrayApplication(
                self.application,
                AppSettings(),
                controller_factory=Mock(return_value=controller),
                profile_store=store,
            )
            tray_application.set_ready(True)
            dialog = Mock()
            dialog.exec.return_value = SettingsDialog.DialogCode.Accepted
            dialog.settings.return_value = selected_settings

            with (
                patch("vntts.app.GameProfilesDialog", return_value=dialog),
                patch(
                    "vntts.app.TrayApplication._save_settings_candidate",
                    return_value=Path("settings.json"),
                ),
            ):
                tray_application.open_profiles()
                self.assertTrue(entered.wait(1))
                tray_application.shutdown()
                release.set()
                tray_application.profile_restart_runner.thread_pool.waitForDone(2_000)
                self.application.processEvents()

            controller.start.assert_called_once_with()
            self.assertEqual(controller.shutdown.call_count, 2)
            self.assertFalse(tray_application.read_action.isEnabled())

    def test_shutdown_cancels_a_pending_live_stop_continuation(self):
        controller = Mock()
        controller.is_live_running = True
        release = Event()

        def toggle_live():
            controller.is_live_running = False
            return False

        controller.emergency_stop.side_effect = toggle_live
        controller.wait_for_reading.side_effect = lambda **_kwargs: release.wait(2)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.set_ready(True)

        with patch.object(tray_application, "_open_history_dialog") as opened:
            tray_application.open_history()
            self.assertTrue(tray_application.live_stop_runner.active)
            self.assertFalse(tray_application.history_action.isEnabled())
            tray_application.shutdown()
            release.set()
            tray_application.live_stop_runner.thread_pool.waitForDone(2_000)
            self.application.processEvents()

        opened.assert_not_called()
        self.assertFalse(tray_application.history_action.isEnabled())

    def test_start_opens_reading_and_waits_for_stories_before_loading_the_library(self):
        controller = Mock(is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(capture_mode="window"),
            controller_factory=Mock(return_value=controller),
        )
        self.addCleanup(tray.shutdown)
        with (
            patch.object(tray.tray, "show"),
            patch("vntts.app.QTimer.singleShot"),
            patch.object(tray, "_save_settings_candidate") as save,
            patch.object(tray, "_audio_runtime_available"),
            patch.object(tray, "open_pregeneration") as open_library,
        ):
            tray.start()
            tray._check_startup_audio()
            open_library.assert_not_called()
            self.assertTrue(tray.dashboard.first_reading_button.isVisible())
            self.assertFalse(tray.dashboard.game_window.isVisible())
            self.assertEqual(
                tray.dashboard.sections.tabText(tray.dashboard.sections.currentIndex()),
                "Reading",
            )
            self.assertTrue(tray.dashboard.status.isHidden())
            tray.dashboard.show_voices()
            tray.dashboard.show_stories()
            open_library.assert_called_once_with(show=False)
            save.assert_not_called()
        self.assertIsNone(tray.reading_setup.wizard)
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_fallback_settings_cannot_replace_future_document(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            path.write_text(
                json.dumps({"schema_version": settings_schema_version + 1}),
                encoding="utf-8",
            )
            original = path.read_bytes()
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(path)}):
                tray = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=Mock()),
                )
                with self.assertRaisesRegex(OSError, "changed on disk"):
                    tray._save_settings_candidate(tray.settings)
                tray.shutdown()
            self.assertEqual(path.read_bytes(), original)

    def test_loaded_settings_and_save_baseline_share_the_exact_snapshot(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            AppSettings(game_window_title="Original game").save(path)
            original = path.read_bytes()
            AppSettings(game_window_title="Intervening game").save(path)
            intervening = path.read_bytes()
            path.write_bytes(original)

            def read_intervening_snapshot(source, **kwargs):
                if Path(source) != path:
                    return read_versioned_json_snapshot(source, **kwargs)
                path.write_bytes(intervening)
                snapshot = read_versioned_json_snapshot(source, **kwargs)
                path.write_bytes(original)
                return snapshot

            with (
                patch.dict(
                    os.environ,
                    {
                        "VNTTS_SETTINGS_FILE": str(path),
                        "VNTTS_GAME_WINDOW_TITLE": "Temporary game",
                    },
                ),
                patch(
                    "vntts.versioned_json.read_versioned_json_snapshot",
                    side_effect=read_intervening_snapshot,
                ) as read_snapshot,
            ):
                tray = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore(Path(directory) / "profiles.json"),
                )
                self.addCleanup(tray.shutdown)
                settings_reads = [
                    call
                    for call in read_snapshot.call_args_list
                    if Path(call.args[0]) == path
                ]
                self.assertEqual(len(settings_reads), 1)
                self.assertEqual(tray.settings.game_window_title, "Temporary game")
                self.assertEqual(
                    tray._last_saved_settings.game_window_title, "Intervening game"
                )
                with self.assertRaisesRegex(OSError, "changed on disk"):
                    tray._save_settings_candidate(
                        tray.settings.updated(compact_controls=True)
                    )
            self.assertEqual(path.read_bytes(), original)

    def test_settings_replacement_while_saving_requires_reload_and_preserves_foreign_preferences(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "settings.json"
            original = AppSettings()
            original.save(path)
            foreign_settings = original.updated(
                game_window_title="Foreign game", output_volume_percent=42
            )
            replacement = root / "external-settings.json"
            foreign_settings.save(replacement)
            foreign = replacement.read_bytes()
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(path)}):
                tray = TrayApplication(
                    self.application,
                    original,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore(root / "profiles.json"),
                    correction_store=OCRCorrectionStore(root / "ocr.json"),
                )
                self.addCleanup(tray.shutdown)
                revision, last_saved = (
                    tray._settings_revision,
                    tray._last_saved_settings,
                )

                def replace_after_write(destination, payload):
                    result = atomic_write_bytes(destination, payload)
                    if Path(destination) == path:
                        replacement.replace(path)
                    return result

                with (
                    patch(
                        "vntts.versioned_json.atomic_write_bytes",
                        side_effect=replace_after_write,
                    ) as write,
                    self.assertRaisesRegex(OSError, "changed while saving"),
                ):
                    tray._save_settings_candidate(
                        original.updated(compact_controls=True)
                    )
                write.assert_called_once()
                self.assertEqual(tray.settings, original)
                self.assertEqual(tray._settings_revision, revision)
                self.assertIs(tray._last_saved_settings, last_saved)
                self.assertEqual(path.read_bytes(), foreign)
                with self.assertRaisesRegex(OSError, "changed on disk"):
                    tray._save_settings_candidate(
                        original.updated(compact_controls=True)
                    )
                self.assertEqual(path.read_bytes(), foreign)
                tray.shutdown()

                reloaded = TrayApplication(
                    self.application,
                    load_app_settings(path, environment={}),
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore(root / "profiles.json"),
                    correction_store=OCRCorrectionStore(root / "ocr.json"),
                )
                self.addCleanup(reloaded.shutdown)
                recovered = foreign_settings.updated(compact_controls=True)
                reloaded._save_settings_candidate(recovered)
                self.assertEqual(reloaded._last_saved_settings, recovered)
                self.assertEqual(load_app_settings(path, environment={}), recovered)
                reloaded.shutdown()

    def test_second_application_cannot_replace_newer_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            original = AppSettings()
            original.save(path)
            with patch.dict(os.environ, {"VNTTS_SETTINGS_FILE": str(path)}):
                first = TrayApplication(
                    self.application,
                    load_app_settings(path, environment={}),
                    controller_factory=Mock(return_value=Mock()),
                )
                second = TrayApplication(
                    self.application,
                    load_app_settings(path, environment={}),
                    controller_factory=Mock(return_value=Mock()),
                )
                first._save_compact_preference(True)
                second._save_compact_preference(True)

            saved = load_app_settings(path, environment={})
            self.assertTrue(saved.compact_controls)
            self.assertEqual(first.settings, saved)
            self.assertEqual(second.settings, original)
            self.assertIn("changed on disk", second.status_action.toolTip())
            first.shutdown()
            second.shutdown()

    def test_unrelated_preference_save_does_not_persist_environment_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            AppSettings(game_window_title="Saved game").save(path)
            with patch.dict(
                os.environ,
                {
                    "VNTTS_SETTINGS_FILE": str(path),
                    "VNTTS_GAME_WINDOW_TITLE": "Temporary game",
                },
            ):
                tray = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore(Path(directory) / "profiles.json"),
                )
                self.assertEqual(tray.settings.game_window_title, "Temporary game")
                tray._save_compact_preference(True)
                self.assertEqual(
                    load_app_settings(path, environment={}).game_window_title,
                    "Saved game",
                )
                chosen = tray.settings.updated(game_window_title="Chosen game")
                tray._save_settings_candidate(chosen)
                tray.settings = chosen
                tray.shutdown()

            saved = load_app_settings(path, environment={})
            self.assertEqual(saved.game_window_title, "Chosen game")
            self.assertTrue(saved.compact_controls)

    def test_unrelated_save_preserves_external_pack_under_internal_pack_environment_override(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            external_pack, *_unused = write_synthetic_game_pack(
                root / "external", include_sequence=True
            )
            local = root / "local"
            internal_pack, *_unused = write_synthetic_game_pack(
                local / "pregeneration" / "internal", include_sequence=True
            )
            path = root / "settings.json"
            AppSettings(
                game_pack=str(external_pack),
                audio_source_policy="live-tts-only",
                force_live_narrator=True,
            ).save(path)
            saved = load_app_settings(path, environment={})
            with (
                patch.dict(
                    os.environ,
                    {
                        "VNTTS_SETTINGS_FILE": str(path),
                        "VNTTS_GAME_PACK": str(internal_pack),
                        "VNTTS_AUDIO_SOURCE_POLICY": "prefer-generated",
                    },
                ),
                isolated_application_error_log(),
                patch("vntts.settings.get_local_data_directory", return_value=local),
                patch("vntts.app.get_local_data_directory", return_value=local),
            ):
                tray = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=GameProfileStore(root / "profiles.json"),
                )
                self.assertEqual(tray.settings.game_pack, str(internal_pack))
                tray._save_compact_preference(True)
                self.assertEqual(tray.settings.game_pack, str(internal_pack))
                self.assertEqual(tray.settings.audio_source_policy, "prefer-generated")
                persisted = load_app_settings(path, environment={})
                self.assertEqual(
                    persisted,
                    saved.updated(compact_controls=True),
                )
                document = json.loads(path.read_bytes())
                for name in (
                    "game_pack",
                    "story_index",
                    "voice_manifest",
                    "live_sequence_plan",
                    "generated_audio_manifest",
                ):
                    self.assertEqual(document[name], getattr(saved, name), name)
                self.assertEqual(document["audio_source_policy"], "live-tts-only")
                self.assertTrue(document["force_live_narrator"])
                tray.shutdown()

    def test_profile_sync_uses_saved_settings_without_environment_override(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            store = GameProfileStore(Path(directory) / "profiles.json")
            profile = store.create("Game", AppSettings(game_window_title="Saved game"))
            AppSettings(
                active_profile_id=profile.id, game_window_title="Saved game"
            ).save(path)
            with patch.dict(
                os.environ,
                {
                    "VNTTS_SETTINGS_FILE": str(path),
                    "VNTTS_GAME_WINDOW_TITLE": "Temporary game",
                },
            ):
                tray = TrayApplication(
                    self.application,
                    controller_factory=Mock(return_value=Mock()),
                    profile_store=store,
                )
                tray._save_compact_preference(True)
                self.assertEqual(store.get(profile.id).game_window_title, "Saved game")
                tray.shutdown()

    def test_prepared_narration_recovery_preserves_voice_and_active_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, generated, _items = fixture(root / "source")
            pack = OfflinePackPublisher().publish(job, inputs, generated)
            profiles = GameProfileStore(root / "profiles.json")
            original = AppSettings(
                force_live_narrator=True,
                tts_speaker_wav="existing-narrator.wav",
                story_index=str(inputs.story_index),
            )
            profile = profiles.create("Game", original)
            original = original.updated(active_profile_id=profile.id)
            original = pack.imported.apply_to(original).updated(
                force_live_narrator=True
            )
            original.save()
            tray = TrayApplication(
                self.application,
                original,
                controller_factory=Mock(return_value=Mock(is_ready=False)),
                profile_store=profiles,
            )
            self.assertTrue(tray._runtime_settings().force_live_narrator)
            preparation = Mock()
            preparation.has_pending_work.return_value = False
            tray.pregeneration_dialog = preparation
            with patch.object(tray.configuration_runner, "start") as apply:
                tray._restore_prepared_narration(preparation)
                applied = apply.call_args.args[2]
                self.assertFalse(applied.force_live_narrator)
                self.assertEqual(applied.game_pack, str(pack.manifest))
            stored = load_app_settings(tray._settings_path, environment={})
            self.assertEqual(stored, original.updated(force_live_narrator=False))
            self.assertFalse(profiles.get(profile.id).force_live_narrator)
            tray.pregeneration_dialog = None

    def test_explicit_pack_preserves_manual_recovery_and_rejects_auto_advance(
        self,
    ):
        from tests.pregeneration.jobs.test_pack import game_fixture, linear_plan

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, generated, _items = game_fixture(
                root / "source", provider_id="local-story-index", game_id="custom-game"
            )
            plan = linear_plan(inputs.story_index, "custom-game")
            pack = OfflinePackPublisher().publish(
                job, inputs, generated, live_sequence_plan=plan
            )
            preferences = AppSettings(
                capture_mode="window",
                game_window_title="Game",
                live_sequence_mode="audio-manual",
                auto_advance_enabled=True,
            )
            preferences = pack.imported.apply_to(preferences)
            controller = Mock(is_ready=False, is_live_running=False)
            tray = TrayApplication(
                self.application,
                preferences,
                controller_factory=Mock(return_value=controller),
            )
            self.assertEqual(
                tray._runtime_settings().live_sequence_mode, "audio-manual"
            )
            self.assertFalse(tray.auto_advance_action.isEnabled())
            with patch.object(tray, "_save_settings_candidate") as save:
                tray.toggle_auto_advance(True)
            save.assert_not_called()
            controller.set_auto_advance_enabled.assert_not_called()
            self.assertIs(tray.settings, preferences)
            self.assertEqual(tray._runtime_settings().game_pack, str(pack.manifest))
            tray.shutdown()

    def test_prepared_runtime_keeps_paths_when_explicit_routing_preferences_change(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, generated, _items = fixture(root / "source")
            pack = OfflinePackPublisher().publish(job, inputs, generated)
            preferences = AppSettings(
                capture_mode="window",
                game_window_title="Game",
                audio_source_policy="prefer-game-audio",
            )
            preferences = pack.imported.apply_to(preferences)
            tray = TrayApplication(
                self.application,
                preferences,
                controller_factory=Mock(
                    return_value=Mock(is_ready=False, is_live_running=False)
                ),
            )
            self.assertEqual(
                tray._runtime_settings().audio_source_policy, "prefer-generated"
            )
            selected = preferences.updated(
                audio_source_policy="live-tts-only",
                force_live_narrator=True,
                live_sequence_mode="off",
                auto_advance_enabled=False,
            )
            tray.settings = selected
            with patch.object(tray.configuration_runner, "start") as apply:
                tray._start_configuration_apply(
                    selected, progress_status="Apply", success_status="Applied"
                )
                runtime = apply.call_args.args[2]
            self.assertEqual(runtime.game_pack, str(pack.manifest))
            self.assertEqual(runtime.audio_source_policy, "live-tts-only")
            self.assertTrue(runtime.force_live_narrator)
            self.assertEqual(runtime.live_sequence_mode, "off")
            self.assertFalse(runtime.auto_advance_enabled)
            self.assertEqual(tray.settings, selected)
            self.assertEqual(
                tray.settings.generated_audio_manifest,
                preferences.generated_audio_manifest,
            )
            tray.shutdown()

    def test_incomplete_setup_does_not_load_model_at_startup(self):
        controller = Mock()
        tray_application = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=False),
            controller_factory=Mock(return_value=controller),
        )

        with (
            patch.object(tray_application.tray, "show"),
            patch("vntts.app.QTimer.singleShot") as single_shot,
        ):
            tray_application.start()

        controller.start.assert_not_called()
        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertFalse(tray_application.compact_controller.isVisible())
        self.assertEqual(single_shot.call_args.args[0], 0)
        self.assertIs(single_shot.call_args.args[1], tray_application)
        self.assertEqual(
            single_shot.call_args.args[2], tray_application._check_startup_audio
        )
        tray_application.shutdown()

    def test_first_launch_defers_setup_until_reading_is_requested(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=False),
            controller_factory=Mock(return_value=Mock()),
        )

        with (
            patch.object(tray_application.tray, "show"),
            patch("vntts.app.QTimer.singleShot"),
        ):
            tray_application.start()
            self.assertIsNone(tray_application.reading_setup.wizard)
            tray_application.prepare_reading()

        wizard = tray_application.reading_setup.wizard
        self.assertIsNotNone(wizard)
        self.assertTrue(wizard.isVisible())
        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertFalse(tray_application.compact_controller.isVisible())

        wizard.reject()
        self.application.processEvents()

        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertIsNone(tray_application.reading_setup.wizard)
        tray_application.shutdown()

    def test_onboarding_wizard_runs_without_nested_modal_event_loop(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=False),
            controller_factory=Mock(return_value=Mock()),
        )

        tray_application.run_onboarding()
        wizard = tray_application.reading_setup.wizard

        self.assertIsNotNone(wizard)
        self.assertTrue(wizard.isVisible())
        region = DialogRegion(0.1, 0.7, 0.8, 0.2)
        page = wizard.calibration_page
        page._capture_binding = (
            wizard.draft_settings.capture_mode,
            wizard.draft_settings.game_window_title,
        )
        wizard.draft_settings = wizard.draft_settings.updated(
            ocr_minimum_confidence=75, detect_anecdotes=False, read_map_content=False
        )
        image = Image.new("RGB", (800, 600))
        with (
            patch.object(tray_application, "_save_setup_capture_regions") as save,
            patch("vntts.onboarding_ui.show_calibration_overlay") as show,
        ):
            page._capture_finished((None, image), None)
            options = show.call_args.kwargs
            options["save_areas"](ReadingAreas(region, None, False))
            page._overlay_closed(show.return_value)
        save.assert_not_called()
        story = DialogRegion(0, 0.1, 1, 0.9)
        cancelled = Event()
        options["story_recognizer"](image, story, region, cancelled)
        tray_application.controller.preview_story_area.assert_called_once_with(
            image,
            story,
            region,
            cancelled,
            minimum_confidence=75,
            detect_anecdotes=False,
            read_map_content=False,
            read_screen_pages=False,
            target=ANY,
        )
        self.assertEqual(
            wizard.calibration_page.capture_region,
            tray_application.controller.capture.calibration.return_value.dialogue,
        )

        wizard.reject()
        self.application.processEvents()

        self.assertIsNone(tray_application.reading_setup.wizard)
        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertEqual(
            tray_application.status_action.text(),
            "Reading setup cancelled. Select Read to try again.",
        )
        tray_application.shutdown()

    def test_onboarding_requests_fresh_areas_for_unknown_capture_coordinates(self):
        controller = Mock()
        controller.capture.calibration.side_effect = CaptureRegionNeedsCalibration(
            "Recalibrate the saved area"
        )
        tray = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=True),
            controller_factory=Mock(return_value=controller),
        )

        tray.run_onboarding()
        wizard = tray.reading_setup.wizard

        self.assertIsNotNone(wizard)
        self.assertTrue(wizard.isVisible())
        self.assertEqual(wizard.capture_regions(), (None, None))
        self.assertIsNone(wizard.calibration_page.capture_region)
        self.assertIsNone(wizard.calibration_page.story_region)
        self.assertFalse(wizard.calibration_page.isComplete())
        self.assertEqual(
            wizard.remembered_capture_areas(
                tray.settings.capture_mode,
                tray.settings.game_window_title or "",
            ),
            (None, None),
        )
        wizard.accept()
        self.assertIs(tray.reading_setup.wizard, wizard)
        wizard.reject()
        self.application.processEvents()
        tray.shutdown()

    def test_onboarding_voice_editor_returns_to_unsaved_game_window(self):
        tray_application = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=False),
            controller_factory=Mock(return_value=Mock()),
        )
        tray_application.run_onboarding()
        wizard = tray_application.reading_setup.wizard
        wizard.configuration_page.game_window.setCurrentText("Manually chosen")

        wizard.request_voices()

        self.assertIs(tray_application.reading_setup.wizard, wizard)
        self.assertFalse(wizard.isVisible())
        self.assertIsNotNone(tray_application.narrator_dialog)
        tray_application.narrator_dialog.reject()
        self.application.processEvents()
        self.assertTrue(wizard.isVisible())
        self.assertEqual(
            wizard.configuration_page.game_window.currentText(), "Manually chosen"
        )
        self.assertEqual(wizard.draft_settings.game_window_title, "Manually chosen")
        wizard.reject()
        self.application.processEvents()
        tray_application.shutdown()

    def test_successful_onboarding_returns_to_focused_start_action_without_playing(
        self,
    ):
        controller = Mock()
        controller.is_ready = True
        tray_application = TrayApplication(
            self.application,
            AppSettings(onboarding_completed=False),
            controller_factory=Mock(return_value=controller),
        )
        tray_application.reading_startup.retry_settings = tray_application.settings
        tray_application.reading_startup.window_hint = (
            "Open the game or choose another window."
        )
        tray_application.run_onboarding()
        wizard = tray_application.reading_setup.wizard
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.test_page.set_result(True, "Rhiannon: Hello.")

        with patch(
            "vntts.app.TrayApplication._save_settings_candidate",
            return_value=Path("settings.json"),
        ):
            wizard.accept()
            self.application.processEvents()

        self.assertIsNone(tray_application.reading_setup.wizard)
        self.assertIsNone(tray_application.reading_startup.retry_settings)
        self.assertIsNone(tray_application.reading_controls.state().window_hint)
        self.assertTrue(tray_application.dashboard.isVisible())
        self.assertIs(
            tray_application.dashboard.focusWidget(),
            tray_application.dashboard.live_button,
        )
        self.assertIn(
            "Click Start reading when ready", tray_application.status_action.text()
        )
        controller.toggle_live.assert_not_called()
        controller.apply_settings.assert_not_called()
        tray_application.shutdown()

    def test_macos_setup_save_keeps_reading_handoff_after_deferred_hotkey_refresh(self):
        with patch("vntts.app.sys.platform", "darwin"):
            saved, controller, tray, pool, wizard = self._onboarding_preview_case(
                "success"
            )
            self._complete_onboarding_preview(wizard, pool)
            wizard.finish_button.click()
            self.application.processEvents()
            saved_status = tray.dashboard.status.text()
            QTest.qWait(350)
            self.assertIsNone(tray.reading_setup.wizard)
            self.assertTrue(tray.dashboard.isVisible())
            self.assertFalse(tray.compact_controller.isVisible())
            self.assertIn("Reading setup saved", saved_status)
            self.assertEqual(tray.dashboard.status.text(), saved_status)
            self.assertEqual(
                tray.dashboard.live_button.accessibleName(), "Start reading"
            )
            self.assertTrue(tray.dashboard.live_button.isEnabled())
            self.assertEqual(
                load_app_settings(tray._settings_path, environment={}), tray.settings
            )
            self.assertEqual(tray.settings.game_window_title, "Preview")
            self.assertEqual(tray.settings.speech_backend, saved.speech_backend)
            self.assertEqual(controller.settings.game_window_title, "Preview")
            controller.toggle_live.assert_not_called()
            tray.shutdown()

    def _onboarding_preview_case(self, outcome, *, start_live=False):
        saved = AppSettings(onboarding_completed=True, game_window_title="Saved")
        controller = Mock(settings=saved, is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application, saved, controller_factory=Mock(return_value=controller)
        )
        pool = ManualThreadPool()
        tray.reading_setup.test_runner.thread_pool = pool
        tray.configuration_runner.thread_pool = pool
        tray.run_onboarding(start_live=start_live)
        wizard = tray.reading_setup.wizard
        wizard.draft_settings = (
            saved
            if outcome == "same-settings"
            else saved.updated(game_window_title="Preview")
        )

        def apply_settings(settings, **_kwargs):
            controller.settings = settings
            if outcome == "apply-error" and settings is wizard.draft_settings:
                raise RuntimeError("Preview apply failed after publishing settings")
            return True

        def cancel_during_test(**_kwargs):
            wizard.reject()
            self.assertIs(tray.reading_setup.wizard, wizard)
            self.assertTrue(wizard.test_page.running)
            return "Narrator", "Cancelled dialogue."

        controller.apply_settings.side_effect = apply_settings
        controller.start.side_effect = lambda: (
            setattr(controller, "is_ready", True) or True
        )
        controller.shutdown.side_effect = lambda: setattr(controller, "is_ready", False)
        controller.test_current_dialog.return_value = ("Narrator", "Test dialogue.")
        if outcome == "failure":
            controller.test_current_dialog.side_effect = RuntimeError("OCR failed")
        elif outcome == "cancel-test":
            controller.test_current_dialog.side_effect = cancel_during_test
        return saved, controller, tray, pool, wizard

    def _complete_onboarding_preview(self, wizard, pool):
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.show_page(len(wizard.pages) - 1)
        wizard.test_page.run_test()
        pool.run_next()
        self.application.processEvents()
        self.assertFalse(wizard.test_page.running)

    def test_replay_uses_the_recognized_dialogue_until_setup_changes(self):
        _, controller, tray, pool, wizard = self._onboarding_preview_case("success")
        self.addCleanup(tray.shutdown)
        self._complete_onboarding_preview(wizard, pool)
        page = wizard.test_page
        self.assertEqual(page.button.text(), "Play again")
        controller.test_current_dialog.return_value = ("Other", "New line.")
        page.button.click()
        pool.run_next()
        self.application.processEvents()
        controller.test_current_dialog.assert_called_once()
        controller.replay_test_dialog.assert_called_once_with(
            "Narrator",
            "Test dialogue.",
            prepare_live=None,
            cancel=tray.reading_setup.cancel_event,
        )
        self.assertEqual(page.sample_text.text(), "Narrator: Test dialogue.")
        wizard.previous_page()
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.6, 0.7, 0.25),
                wizard.calibration_page.story_region,
                True,
            )
        )
        wizard.next_button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(page.sample_text.text(), "Other: New line.")
        self.assertEqual(controller.test_current_dialog.call_count, 2)

    def test_onboarding_preview_uses_draft_areas_without_saving_them(self):
        saved_dialogue = DialogRegion(0.1, 0.7, 0.8, 0.2)
        draft_dialogue = DialogRegion(0.2, 0.6, 0.6, 0.3)
        draft_story = DialogRegion(0.1, 0.2, 0.8, 0.8)
        path = Path(os.environ["VNTTS_DIALOG_REGION_FILE"])
        save_dialog_region(saved_dialogue, path)
        saved_bytes = path.read_bytes()
        _saved, controller, tray, pool, wizard = self._onboarding_preview_case(
            "success"
        )
        draft_window = WindowInfo(20, "Preview", 101)
        wizard.draft_settings = wizard.draft_settings.updated(capture_mode="window")
        wizard.draft_window = draft_window
        page = wizard.calibration_page
        page._capture_binding = wizard.capture_binding()
        with patch("vntts.onboarding_ui.show_calibration_overlay") as show:
            page._capture_finished((None, Image.new("RGB", (800, 600))), None)
        areas = ReadingAreas(draft_dialogue, draft_story, True)
        show.call_args.kwargs["save_areas"](areas)
        show.return_value.selected.connect.call_args.args[0](areas)
        self.assertEqual(path.read_bytes(), saved_bytes)
        wizard.show_page(len(wizard.pages) - 1)
        wizard.test_page.run_test()
        page.capture_region = saved_dialogue
        page.story_region = None
        wizard.draft_window = WindowInfo(21, draft_window.title, 101)
        pool.run_next()
        self.application.processEvents()
        controller.test_current_dialog.assert_called_once_with(
            capture_context=ANY,
            prepare_live=None,
            region=draft_dialogue,
            story_region=draft_story,
            window=draft_window,
            cancel=tray.reading_setup.cancel_event,
        )
        self.assertTrue(wizard.test_page.successful)
        self.assertEqual(path.read_bytes(), saved_bytes)

    def test_reading_preview_retries_a_capture_timeout_with_the_same_areas(self):
        for mode, source in (("window", "game window"), ("screen", "screen area")):
            with self.subTest(mode=mode):
                _, controller, tray, pool, wizard = self._onboarding_preview_case(
                    "success", start_live=True
                )
                wizard.draft_settings = wizard.draft_settings.updated(capture_mode=mode)
                if mode == "window":
                    wizard.draft_window = WindowInfo(20, "Preview", 101)
                failure = ScreenCaptureError("Native capture response timed out")
                failure.__cause__ = CaptureError(str(failure), code="timeout")
                controller.test_current_dialog.side_effect = [
                    failure,
                    ("Ada", "Hello."),
                ]
                with self.assertLogs(
                    "vntts.reading.ui.preview", level="ERROR"
                ) as logged:
                    self._complete_onboarding_preview(wizard, pool)
                self.assertIs(logged.records[-1].exc_info[1], failure)
                page = wizard.test_page
                message = page.error_notice.label.text()
                self.assertIn(source, message)
                self.assertIn("Read this line", message)
                self.assertNotIn(str(failure), message)
                self.assertFalse(wizard.finish_button.isEnabled())
                self.assertTrue(page.button.isEnabled())
                page.button.click()
                pool.run_next()
                self.application.processEvents()
                self.assertTrue(page.error_notice.isHidden())
                self.assertTrue(wizard.finish_button.isEnabled())
                self.assertEqual(page.sample_text.text(), "Ada: Hello.")
                first, retry = controller.test_current_dialog.call_args_list
                for key in ("region", "story_region", "window"):
                    self.assertEqual(first.kwargs.get(key), retry.kwargs.get(key))
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_explicit_start_intent_runs_once_only_after_setup_is_saved(self):
        for outcome in ("success", "cancel", "save-error"):
            with self.subTest(outcome=outcome):
                _saved, _controller, tray, pool, wizard = self._onboarding_preview_case(
                    outcome, start_live=True
                )
                self._complete_onboarding_preview(wizard, pool)
                self.assertEqual(wizard.finish_button.text(), "Save and start reading")
                with (
                    patch.object(tray, "prepare_reading") as prepare,
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        side_effect=OSError("disk full")
                        if outcome == "save-error"
                        else None,
                    ),
                ):
                    if outcome == "cancel":
                        wizard.reject()
                    else:
                        wizard.accept()
                    wizard.finished.emit(QDialog.DialogCode.Accepted)
                if outcome == "success":
                    prepare.assert_called_once_with(
                        start_live=True, reading_settings=None
                    )
                else:
                    prepare.assert_not_called()

    def test_cancelled_or_unsaved_onboarding_restores_its_applied_preview(self):
        for outcome in (
            "success",
            "failure",
            "cancel-test",
            "apply-error",
            "save-error",
        ):
            with self.subTest(outcome=outcome):
                saved, controller, tray, pool, wizard = self._onboarding_preview_case(
                    outcome
                )
                self._complete_onboarding_preview(wizard, pool)
                self.assertIs(controller.settings, wizard.draft_settings)
                starts_before_close = controller.start.call_count
                shutdowns_before_close = controller.shutdown.call_count
                with (
                    patch.object(
                        tray,
                        "_save_settings_candidate",
                        side_effect=OSError("Disk full"),
                    ),
                    patch.object(tray, "show_error") as show_error,
                ):
                    if outcome == "save-error":
                        wizard.accept()
                        show_error.assert_called_once()
                    else:
                        wizard.reject()
                self.assertIsNone(tray.reading_setup.wizard)
                self.assertIsNone(tray.reading_setup.preview_settings)
                self.assertTrue(tray.configuration_runner.active)
                self.assertTrue(tray.lifecycle.busy)
                pool.run_next()
                self.application.processEvents()
                self.assertIs(controller.settings, saved)
                self.assertIs(tray.settings, saved)
                self.assertFalse(tray.lifecycle.busy)
                self.assertIn("Saved Reading setup restored", tray.status_action.text())
                self.assertEqual(controller.start.call_count, starts_before_close)
                self.assertEqual(controller.shutdown.call_count, shutdowns_before_close)
                tray.shutdown()

    def test_onboarding_cancel_keeps_unchanged_or_unrelated_runtime(self):
        for outcome in (
            "same-settings",
            "no-preview",
            "unrelated-settings",
            "shutdown",
        ):
            with self.subTest(outcome=outcome):
                saved, controller, tray, pool, wizard = self._onboarding_preview_case(
                    outcome
                )
                if outcome != "no-preview":
                    self._complete_onboarding_preview(wizard, pool)
                if outcome in {"no-preview", "unrelated-settings"}:
                    controller.settings = saved.updated(
                        game_window_title="Other configuration"
                    )
                runtime_before_close = controller.settings
                starts_before_close = controller.start.call_count
                shutdowns_before_close = controller.shutdown.call_count
                tray.lifecycle.shutting_down = outcome == "shutdown"
                wizard.reject()
                self.assertIsNone(tray.reading_setup.wizard)
                self.assertIsNone(tray.reading_setup.preview_settings)
                self.assertFalse(tray.configuration_runner.active)
                self.assertFalse(tray.lifecycle.busy)
                self.assertIs(controller.settings, runtime_before_close)
                self.assertIs(tray.settings, saved)
                self.assertEqual(controller.start.call_count, starts_before_close)
                self.assertEqual(controller.shutdown.call_count, shutdowns_before_close)
                tray.lifecycle.shutting_down = False
                tray.shutdown()

    def test_setup_capture_preserves_primary_error_when_restore_also_times_out(self):
        for capture_fails in (False, True):
            with self.subTest(capture_fails=capture_fails):
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=Mock()),
                )
                generation = tray._begin_controller_lifecycle()
                request = _CaptureRequest(generation, Event())
                request.ready.set()
                request.restored = Mock(wait=Mock(return_value=False))
                primary = RuntimeError("capture failed")

                def capture():
                    with tray.reading_setup._capture(generation, request.cancelled):
                        if capture_fails:
                            raise primary

                try:
                    with (
                        patch(
                            "vntts.reading.ui.setup._CaptureRequest",
                            return_value=request,
                        ),
                        ThreadPoolExecutor(max_workers=1) as pool,
                    ):
                        with self.assertRaises(RuntimeError) as caught:
                            pool.submit(capture).result(timeout=1)
                    if capture_fails:
                        self.assertIs(caught.exception, primary)
                        self.assertTrue(
                            any(
                                "Timed out restoring setup controls" in note
                                for note in primary.__notes__
                            )
                        )
                    else:
                        self.assertIn(
                            "Timed out restoring setup controls", str(caught.exception)
                        )
                    request.restored.wait.assert_called_once_with(5.0)
                    self.assertTrue(request.finished.is_set())
                    self.application.processEvents()
                finally:
                    tray.shutdown()

    def test_setup_capture_discards_cancelled_late_requests_and_closed_wizard(self):
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=Mock()),
        )
        visible, old_wizard, replacement = QWidget(), QWidget(), QWidget()
        tray.reading_setup.wizard = old_wizard
        visible.show()
        old_wizard.show()
        generation = tray._begin_controller_lifecycle()
        cancelled = Event()
        cancelled.set()
        late = _CaptureRequest(generation, cancelled)
        try:
            tray.reading_setup._hide_capture_windows(late)
            self.assertTrue(visible.isVisible())
            self.assertTrue(late.ready.is_set())
            request = _CaptureRequest(generation, Event())
            tray.reading_setup._hide_capture_windows(request)
            self.assertFalse(visible.isVisible())
            tray.reading_setup.wizard = replacement
            tray.reading_setup._restore_capture_windows(request)
            self.assertTrue(visible.isVisible())
            self.assertFalse(old_wizard.isVisible())
            self.assertFalse(replacement.isVisible())
            self.assertTrue(request.restored.is_set())
        finally:
            tray.reading_setup.wizard = None
            tray.shutdown()
            for window in (visible, old_wizard, replacement):
                window.close()
                window.deleteLater()

    def test_setup_hides_windows_only_while_capture_pixels_are_acquired(self):
        for outcome in ("success", "capture-error", "cancel"):
            with self.subTest(outcome=outcome):
                controller = Mock(settings=AppSettings(), is_live_running=False)
                controller.start.return_value = True
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                pool = QThreadPool()
                tray.reading_setup.test_runner.thread_pool = pool
                visible = QWidget()
                hidden = QWidget()
                visible.show()
                self.application.processEvents()
                results = []
                tray.reading_setup.test_finished.connect(
                    lambda success, text: results.append((success, text))
                )
                full_text = "Recognized dialogue. " * 30 + "The final sentence."
                observed = []
                controller.prepare_startup.side_effect = lambda: observed.append(
                    ("prepare", visible.isVisible())
                )

                def capture(
                    *, capture_context, prepare_live, region, story_region, cancel
                ):
                    with capture_context():
                        observed.append(("capture", visible.isVisible()))
                        if outcome == "capture-error":
                            raise RuntimeError("capture failed")
                        if outcome == "cancel":
                            cancel.set()
                    observed.append(("ocr-and-playback", visible.isVisible()))
                    return "Ada", full_text

                controller.test_current_dialog.side_effect = capture
                try:
                    tray.reading_setup.run_test(AppSettings())
                    self.wait_until(lambda: bool(results))
                    self.assertEqual(observed[0], ("prepare", True))
                    self.assertIn(("capture", False), observed)
                    if outcome == "success":
                        self.assertIn(("ocr-and-playback", True), observed)
                    elif outcome == "cancel":
                        self.assertNotIn(("ocr-and-playback", True), observed)
                    self.assertTrue(visible.isVisible())
                    self.assertFalse(hidden.isVisible())
                    self.assertFalse(
                        visible.testAttribute(
                            Qt.WidgetAttribute.WA_ShowWithoutActivating
                        )
                    )
                    if outcome == "success":
                        self.assertEqual(results, [(True, f"Ada: {full_text}")])
                    else:
                        self.assertFalse(results[0][0])
                    controller.toggle_live.assert_not_called()
                finally:
                    tray.shutdown()
                    self.assertTrue(pool.waitForDone(3000))
                    pool.deleteLater()
                    visible.close()
                    hidden.close()
                    visible.deleteLater()
                    hidden.deleteLater()

    def test_onboarding_actual_onset_is_scoped_to_current_running_test(self):
        controller = Mock(settings=AppSettings())
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        wizard = OnboardingWizard(AppSettings())
        self.addCleanup(wizard.deleteLater)
        tray.reading_setup.wizard = wizard
        page = wizard.test_page
        page.run_test()
        states = []
        generations = []
        admissions = []
        messages = []

        def start():
            messages.append(page.status.text())
            return True

        def test_current_dialog(**_kwargs):
            generations.append(tray.reading_setup.test_generation)
            admissions.append(pcm_admission_context.get())
            messages.append(page.status.text())
            states.append(page.button.property("playbackState"))
            playback_started_context.get()()
            messages.append(page.status.text())
            states.append(page.button.property("playbackState"))
            return "Marcus", "Hello."

        controller.start.side_effect = start
        controller.test_current_dialog.side_effect = test_current_dialog
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray.reading_setup.run_test(
            AppSettings(speech_backend="pocket-tts", live_model_selected=True)
        )
        self.assertEqual(states, ["preparing", "playing"])
        self.assertEqual(
            messages,
            [
                ReadingTestPhase.VOICE.value,
                ReadingTestPhase.RECOGNIZING.value,
                ReadingTestPhase.PLAYING.value,
            ],
        )
        tray.reading_setup.cancel_event.set()
        with self.assertRaises(PcmAdmissionRejected):
            admissions[0].admit()
        page.set_result(False, "A later test")
        page.run_test()
        tray.reading_setup.test_progress.emit(generations[0], ReadingTestPhase.PLAYING)
        self.assertEqual(page.button.property("playbackState"), "preparing")
        self.assertEqual(page.status.text(), ReadingTestPhase.PREPARING.value)
        page.request_cancel()
        page.set_result(False, "Cancelled")
        tray.shutdown()

    def test_reading_test_waits_for_model_choice_and_uses_the_selected_draft(self):
        controller = Mock(settings=AppSettings(), is_ready=False, is_live_running=False)
        controller.start.return_value = True
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        original = AppSettings(speech_backend="qwen-tts", live_model_selected=False)
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        wizard = OnboardingWizard(original)
        self.addCleanup(wizard.deleteLater)
        tray.reading_setup.wizard = wizard
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        with patch.object(tray.model_setup, "request_ready") as request:
            tray.reading_setup.run_test(original)
            request.assert_not_called()
            controller.start.assert_not_called()
            wizard.select_live_model("pocket-tts")
            tray.reading_setup.run_test(wizard.draft_settings)

        controller.start.assert_called_once_with()
        applied = controller.apply_settings.call_args.args[0]
        self.assertEqual(applied.speech_backend, "pocket-tts")
        self.assertTrue(applied.live_model_selected)
        self.assertEqual(wizard.draft_settings.speech_backend, "pocket-tts")
        tray.shutdown()

    def test_reading_test_missing_model_waits_for_a_new_request_after_installation(
        self,
    ):
        controller = Mock(settings=AppSettings(), is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        pool = ManualThreadPool()
        tray.model_setup.runner.thread_pool = pool
        settings = AppSettings().with_live_model("pocket-tts")
        with patch.object(tray.model_setup, "is_ready_for_use", return_value=False):
            tray.reading_setup.run_test(settings)
            self.assertFalse(pool.tasks)
            self.assertIsNone(tray.model_setup._dialog)
            controller.prepare_startup.assert_not_called()
            self.assertFalse(results[-1][0])

        controller.start.return_value = True
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray.reading_setup.run_test(settings)
        self.assertTrue(results[-1][0])
        controller.start.assert_called_once_with()
        tray.shutdown()

    def test_prepared_test_requests_missing_live_components_only_on_fallback(self):
        controller = Mock(settings=AppSettings(), is_ready=False, is_live_running=False)
        controller.start.return_value = True
        controller.last_audio_source_description = "Live TTS"

        def fallback(**kwargs):
            kwargs["prepare_live"]()
            return "Narrator", "Live fallback."

        controller.test_current_dialog.side_effect = fallback
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        phases = []
        tray.reading_setup.test_progress.connect(
            lambda _generation, phase: phases.append(phase)
        )
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        settings = AppSettings(
            speech_backend="pocket-tts",
            live_model_selected=True,
            story_index="story.jsonl",
            audio_source_policy="prefer-generated",
        )
        with (
            patch.object(
                tray.model_setup, "is_ready_for_use", return_value=False
            ) as ready,
            patch.object(tray.model_setup, "request_ready") as request,
        ):
            tray.reading_setup.run_test(settings)
            controller.test_current_dialog.assert_called_once()
            controller.start.assert_not_called()
            request.assert_not_called()
            self.assertFalse(results[-1][0])
            self.assertFalse(tray.lifecycle.busy)
            ready.return_value = True
            phases.clear()
            tray.reading_setup.run_test(settings)

        self.assertEqual(phases, [ReadingTestPhase.RECOGNIZING, ReadingTestPhase.VOICE])
        controller.start.assert_called_once_with()
        self.assertTrue(results[-1][0])
        tray.shutdown()

    def test_configured_native_moss_test_requires_model_setup_without_changing_choice(
        self,
    ):
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                controller = Mock(
                    settings=AppSettings(), is_ready=False, is_live_running=False
                )
                controller.start.return_value = True
                controller.last_audio_source_description = "Live TTS"

                def dialogue(**kwargs):
                    if kwargs["prepare_live"] is not None:
                        kwargs["prepare_live"]()
                    return "Narrator", "Ready."

                controller.test_current_dialog.side_effect = dialogue
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
                results = []
                tray.reading_setup.test_finished.connect(
                    lambda success, message: results.append((success, message))
                )
                settings = AppSettings(
                    speech_backend="moss-tts",
                    live_model_selected=True,
                    tts_model="configured.gguf",
                    story_index="story.jsonl" if prepared else None,
                    audio_source_policy="prefer-generated",
                )
                with (
                    patch.object(
                        tray.model_setup, "is_ready_for_use", return_value=False
                    ) as ready,
                    patch.object(tray.model_setup, "request_ready") as request,
                ):
                    tray.reading_setup.run_test(settings)
                    request.assert_not_called()
                    ready.assert_called_with("moss-tts", model_name="configured.gguf")
                    controller.start.assert_not_called()
                    self.assertFalse(results[-1][0])
                    ready.return_value = True
                    tray.reading_setup.run_test(settings)

                controller.start.assert_called_once_with()
                self.assertTrue(results[-1][0])
                applied = controller.apply_settings.call_args.args[0]
                self.assertEqual(applied.speech_backend, "moss-tts")
                self.assertEqual(applied.tts_model, "configured.gguf")
                tray.shutdown()

    def test_cached_pocket_runtime_failure_waits_for_repair_before_retrying_reading(
        self,
    ):
        settings = AppSettings(speech_backend="pocket-tts", live_model_selected=True)
        controller = Mock(settings=settings, is_ready=False, is_live_running=False)
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        factory = Mock(return_value=controller)
        tray = TrayApplication(self.application, settings, controller_factory=factory)
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        reason = "Pocket runtime loaded a dependency from the wrong environment"

        def broken_runtime():
            factory.call_args.kwargs["error_handler"](SpeechRuntimeError(reason))
            return False

        controller.start.side_effect = broken_runtime
        with patch.object(tray.model_setup, "require_pocket_repair") as repair:
            tray.reading_setup.run_test(settings)
            repair.assert_any_call(reason)
            controller.test_current_dialog.assert_not_called()
            controller.start.side_effect = None
            controller.start.return_value = True
            tray.reading_setup.run_test(settings)
            controller.test_current_dialog.assert_called_once()
        tray.shutdown()

    def test_cancelled_pocket_fallback_does_not_open_repair(self):
        settings = AppSettings(
            speech_backend="pocket-tts",
            live_model_selected=True,
            story_index="story.jsonl",
            audio_source_policy="prefer-generated",
        )
        controller = Mock(settings=settings, is_ready=False, is_live_running=False)
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()

        def cancel_fallback(**_kwargs):
            tray.reading_setup.cancel_event.set()
            raise SpeechRuntimeError("Dependency is unavailable")

        controller.test_current_dialog.side_effect = cancel_fallback
        with patch.object(tray.model_setup, "request_ready") as request:
            tray.reading_setup.run_test(settings)
            controller.test_current_dialog.assert_called_once()
            request.assert_not_called()
        tray.shutdown()

    def test_missing_story_recognizer_reports_error_without_using_speech_catalog(self):
        settings = AppSettings(speech_backend="pocket-tts", live_model_selected=True)
        controller = Mock(settings=settings, is_ready=False, is_live_running=False)
        controller.start.return_value = True
        controller.test_current_dialog.side_effect = [
            StoryTextModelRequired("Missing detector. Run the developer command."),
            ("Narrator", "Evening."),
        ]
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        self.addCleanup(tray.shutdown)
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        with patch.object(tray.model_setup, "request_ready") as request:
            tray.reading_setup.run_test(settings)
            request.assert_not_called()
            self.assertFalse(results[0][0])
            self.assertIn("desktop build", results[0][1])
            self.assertNotIn("developer command", results[0][1])
            tray.reading_setup.run_test(settings)
            self.assertEqual([success for success, _ in results], [False, True])
            self.assertEqual(controller.settings.speech_backend, "pocket-tts")

    def test_present_but_invalid_native_moss_requests_explicit_repair(self):
        controller = Mock(settings=AppSettings(), is_ready=False, is_live_running=False)
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        factory = Mock(return_value=controller)
        tray = TrayApplication(
            self.application, AppSettings(), controller_factory=factory
        )
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        report_error = factory.call_args.kwargs["error_handler"]

        def invalid_model():
            report_error(MossCppInstallRequired(4096, 8192, 16384))
            return False

        controller.start.side_effect = invalid_model
        settings = AppSettings(
            speech_backend="moss-tts",
            live_model_selected=True,
            tts_model="configured.gguf",
        )
        with patch.object(tray.model_setup, "request_ready") as request:
            tray.reading_setup.run_test(settings)
            controller.start.assert_called_once_with()
            request.assert_not_called()
            controller.test_current_dialog.assert_not_called()
            controller.start.side_effect = None
            controller.start.return_value = True
            tray.reading_setup.run_test(settings)
        controller.test_current_dialog.assert_called_once()
        tray.shutdown()

    def test_prepared_setup_does_not_start_or_download_an_unrelated_live_model(self):
        for engine in ("coqui-xtts", "pocket-tts"):
            with self.subTest(engine=engine):
                controller = Mock(settings=AppSettings())
                controller.is_ready = False
                controller.test_current_dialog.return_value = (
                    "Narrator",
                    "Ready recording.",
                )
                controller.last_audio_source_description = (
                    "Generated audio (line game:1)"
                )
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                results = []
                tray.reading_setup.test_finished.connect(
                    lambda success, message: results.append((success, message))
                )
                tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
                tray.reading_setup.run_test(
                    AppSettings(
                        speech_backend=engine,
                        tts_model=None,
                        story_index="story.jsonl",
                        generated_audio_manifest="generated.json",
                        audio_source_policy="prefer-generated",
                    )
                )
                controller.test_current_dialog.assert_called_once_with(
                    capture_context=ANY,
                    prepare_live=ANY,
                    region=None,
                    story_region=None,
                    cancel=tray.reading_setup.cancel_event,
                )
                controller.start.assert_not_called()
                controller.model_assets.download.assert_not_called()
                self.assertTrue(results[0][0])
                self.assertIn("Prepared recording", results[0][1])
                self.assertFalse(tray.lifecycle.ready)
                tray.shutdown()

    def test_setup_keeps_explicit_pack_in_draft_runtime_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, inputs, generated, _items = fixture(root / "source")
            pack = OfflinePackPublisher().publish(job, inputs, generated)
            preferences = AppSettings(
                capture_mode="window",
                game_window_title="Game",
                speech_backend="coqui-xtts",
                tts_model=None,
            )
            preferences = pack.imported.apply_to(preferences)
            controller = Mock(
                settings=preferences,
                is_ready=False,
                is_live_running=False,
                last_audio_source_description="Generated audio (line game:1)",
            )
            controller.test_current_dialog.return_value = (
                "Narrator",
                "Ready recording.",
            )

            def apply(settings, **_kwargs):
                controller.settings = settings
                return True

            controller.apply_settings.side_effect = apply
            tray = TrayApplication(
                self.application,
                preferences,
                controller_factory=Mock(return_value=controller),
            )
            results = []
            tray.reading_setup.test_finished.connect(
                lambda success, message: results.append((success, message))
            )
            tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
            draft = preferences.updated(capture_mode="window", game_window_title="Game")
            tray.reading_setup.run_test(draft)

            runtime = controller.apply_settings.call_args.args[0]
            self.assertEqual(runtime.game_pack, str(pack.manifest))
            self.assertEqual(runtime.story_index, str(pack.imported.story_index))
            self.assertEqual(
                runtime.generated_audio_manifest,
                str(pack.imported.generated_audio_manifest),
            )
            self.assertEqual(runtime.audio_source_policy, "prefer-generated")
            self.assertEqual(runtime.game_window_title, "Game")
            controller.test_current_dialog.assert_called_once_with(
                capture_context=ANY,
                prepare_live=ANY,
                region=None,
                story_region=None,
                cancel=tray.reading_setup.cancel_event,
            )
            controller.start.assert_not_called()
            controller.model_assets.download.assert_not_called()
            self.assertTrue(results[0][0])
            self.assertIn("Prepared recording", results[0][1])
            self.assertIs(tray.settings, preferences)
            self.assertEqual(draft.story_index, preferences.story_index)
            self.assertEqual(
                draft.generated_audio_manifest, preferences.generated_audio_manifest
            )
            self.assertEqual(draft.audio_source_policy, "prefer-generated")
            self.assertIs(tray.reading_setup.preview_settings, runtime)
            tray.shutdown()

    def test_reading_requires_the_configured_coqui_model_before_retrying(self):
        model_name = "tts_models/multilingual/multi-dataset/xtts_v2"
        settings = AppSettings(
            speech_backend="coqui-xtts", tts_model=model_name, xtts_terms_accepted=True
        )
        controller = Mock(settings=AppSettings(), is_ready=False, is_live_running=False)
        controller.model_assets.is_ready.return_value = False
        controller.start.return_value = True
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        tray = TrayApplication(
            self.application, settings, controller_factory=Mock(return_value=controller)
        )
        self.addCleanup(tray.shutdown)
        tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        with patch.object(tray.model_setup, "request_ready") as request:
            tray.reading_setup.run_test(settings)
            controller.model_assets.is_ready.assert_called_once_with(model_name)
            controller.model_assets.download.assert_not_called()
            controller.start.assert_not_called()
            request.assert_not_called()
            self.assertFalse(results[-1][0])
            controller.model_assets.is_ready.return_value = True
            tray.reading_setup.run_test(settings)
        controller.start.assert_called_once_with()
        self.assertTrue(results[-1][0])
        self.assertEqual(
            controller.apply_settings.call_args.args[0].tts_model, model_name
        )

    def test_coqui_test_and_prepared_fallback_require_accepted_terms(self):
        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                controller = Mock(
                    settings=AppSettings(), is_ready=False, is_live_running=False
                )

                def fallback(**kwargs):
                    kwargs["prepare_live"]()
                    return "Narrator", "Live fallback."

                controller.test_current_dialog.side_effect = fallback
                tray = TrayApplication(
                    self.application,
                    AppSettings(),
                    controller_factory=Mock(return_value=controller),
                )
                tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
                results = []
                tray.reading_setup.test_finished.connect(
                    lambda success, message: results.append((success, message))
                )
                settings = AppSettings(
                    speech_backend="coqui-xtts",
                    live_model_selected=True,
                    tts_model="tts_models/multilingual/multi-dataset/xtts_v2",
                    xtts_terms_accepted=False,
                    story_index="story.jsonl" if prepared else None,
                    audio_source_policy="prefer-generated",
                )
                wizard = OnboardingWizard(
                    settings, reading_setup=True, needs_live_speech=not prepared
                )
                self.addCleanup(wizard.deleteLater)
                tray.reading_setup.wizard = wizard
                wizard.show_page(wizard.pages.index(wizard.test_page))
                self.assertEqual(wizard.test_page.speech_controls.isHidden(), prepared)
                tray.reading_setup.run_test(settings)
                self.assertFalse(results[-1][0])
                self.assertIn("Accept the XTTS CPML terms", results[-1][1])
                self.assertFalse(wizard.test_page.speech_controls.isHidden())
                self.assertTrue(wizard.configuration_page.terms.isVisibleTo(wizard))
                controller.start.assert_not_called()
                controller.model_assets.download.assert_not_called()
                tray.shutdown()

    def test_onboarding_reading_recovery_stays_with_its_requested_window(self):
        tray, _controller, _pool = self._cold_reading_tray()
        first = tray.settings.updated(capture_mode="window", game_window_title="First")
        selected = first.updated(story_index="selected-story.jsonl")
        tray.reading_setup.reading_settings = selected
        second = first.updated(game_window_title="Second")
        self.assertEqual(tray.reading_setup._runtime_settings(second), second)
        self.assertEqual(tray.reading_setup._runtime_settings(first), selected)
        tray.shutdown()

    def test_onboarding_test_requires_a_coqui_model(self):
        controller = Mock(settings=AppSettings())
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray_application.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        tray_application.reading_setup.run_test(
            AppSettings(speech_backend="coqui-xtts", tts_model=None)
        )
        self.assertEqual(
            results, [(False, "Select a Coqui model before testing speech.")]
        )
        controller.model_assets.download.assert_not_called()
        controller.start.assert_not_called()
        tray_application.shutdown()

    def test_onboarding_test_shuts_down_after_preview_error(self):
        controller = Mock(settings=AppSettings())
        controller.start.return_value = True
        controller.test_current_dialog.side_effect = RuntimeError("preview failed")
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray_application.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )

        tray_application.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray_application.reading_setup.run_test(AppSettings())

        controller.shutdown.assert_called_once_with()
        self.assertEqual(
            results,
            [(False, "Unexpected dialog processing failure: preview failed")],
        )
        tray_application.shutdown()

    def test_onboarding_preview_failure_waits_for_controller_cleanup(self):
        cleanup_entered = Event()
        release_cleanup = Event()
        controller = Mock(settings=AppSettings())
        controller.start.return_value = True
        controller.test_current_dialog.side_effect = RuntimeError("preview failed")

        def blocked_shutdown():
            cleanup_entered.set()
            release_cleanup.wait(2)

        controller.shutdown.side_effect = blocked_shutdown
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        try:
            tray.reading_setup.run_test(AppSettings())
            self.wait_until(cleanup_entered.is_set)

            self.assertEqual(results, [])
            self.assertTrue(tray.lifecycle.busy)
            self.assertTrue(tray.reading_setup.test_runner.active)

            release_cleanup.set()
            self.wait_until(
                lambda: bool(results) and not tray.reading_setup.test_runner.active
            )

            self.assertEqual(
                results,
                [(False, "Unexpected dialog processing failure: preview failed")],
            )
            self.assertFalse(tray.lifecycle.busy)
        finally:
            release_cleanup.set()
            tray.shutdown()

    def test_onboarding_test_shuts_down_when_cancelled_after_start(self):
        controller = Mock(settings=AppSettings(), is_ready=False)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        controller.start.side_effect = lambda: (
            tray_application.reading_setup.cancel_test(),
            True,
        )[1]
        results = []
        tray_application.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )

        tray_application.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray_application.reading_setup.run_test(AppSettings())

        controller.shutdown.assert_called_once_with()
        controller.test_current_dialog.assert_not_called()
        self.assertEqual(results, [(False, "OCR-to-speech test cancelled.")])
        self.assertEqual(tray_application.status_action.text(), "")
        tray_application.shutdown()

    def test_onboarding_test_displays_the_controller_startup_error(self):
        controller = Mock(settings=AppSettings())
        controller.start.return_value = False
        controller_factory = Mock(return_value=controller)
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=controller_factory,
        )
        report_error = controller_factory.call_args.kwargs["error_handler"]
        controller.start.side_effect = lambda: (
            report_error(RuntimeError("invalid Pioneer reference")),
            False,
        )[1]
        results = []
        tray_application.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )

        tray_application.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray_application.reading_setup.run_test(AppSettings())

        self.assertFalse(results[0][0])
        self.assertIn("invalid Pioneer reference", results[0][1])
        tray_application.shutdown()

    def test_onboarding_worker_errors_report_failure_and_allow_retry(self):
        controller = Mock(settings=AppSettings())
        controller.start.return_value = True
        controller.test_current_dialog.return_value = ("Narrator", "Ready.")
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        try:
            tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
            for operation in (
                controller.apply_settings,
                controller.prepare_startup,
                controller.start,
            ):
                with self.subTest(operation=operation):
                    operation.side_effect = RuntimeError("setup failure")
                    tray.reading_setup.run_test(AppSettings())
                    self.assertFalse(tray.reading_setup.test_runner.active)
                    self.assertFalse(results[-1][0])
                    self.assertIn("setup failure", results[-1][1])
                    operation.side_effect = None
                    tray.reading_setup.run_test(AppSettings())
                    self.assertTrue(results[-1][0])
        finally:
            tray.shutdown()

    def test_onboarding_test_waits_for_settings_apply_then_settles_lifecycle(self):
        original = AppSettings()
        candidate = original.updated(output_volume_percent=42)
        entered = Event()
        release = Event()
        controller = Mock(settings=original, is_ready=True, is_live_running=False)

        def blocked_apply(settings, **_options):
            entered.set()
            release.wait(2)
            controller.settings = settings
            return True

        controller.apply_settings.side_effect = blocked_apply
        tray = TrayApplication(
            self.application,
            original,
            controller_factory=Mock(return_value=controller),
        )
        tray.set_ready(True)
        dialog = Mock()
        dialog.exec.return_value = QDialog.DialogCode.Accepted
        dialog.settings.return_value = candidate
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        try:
            with (
                patch("vntts.app.SettingsDialog", return_value=dialog),
                patch.object(
                    tray,
                    "_save_settings_candidate",
                    return_value=Path("settings.json"),
                ),
            ):
                tray.open_settings()
                self.wait_until(entered.is_set)
                tray.reading_setup.run_test(candidate)

                self.assertTrue(tray.configuration_runner.active)
                self.assertFalse(tray.reading_setup.test_runner.active)
                self.assertEqual(
                    results,
                    [
                        (
                            False,
                            "Reading controls are updating. "
                            "Try the test again when ready.",
                        )
                    ],
                )
                controller.request_shutdown.assert_not_called()

                release.set()
                self.wait_until(lambda: not tray.configuration_runner.active)

            controller.apply_settings.side_effect = lambda settings, **_kwargs: (
                setattr(controller, "settings", settings) or True
            )
            controller.start.return_value = True
            controller.test_current_dialog.return_value = ("Narrator", "Ready.")
            tray.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
            tray.reading_setup.run_test(candidate)

            self.assertTrue(results[-1][0])
            self.assertFalse(tray.lifecycle.busy)
            self.assertFalse(tray.reading_setup.test_runner.active)
        finally:
            release.set()
            tray.shutdown()

    def test_shutdown_discards_late_onboarding_test_completion(self):
        entered = Event()
        release = Event()
        completed = Event()
        controller = Mock(settings=AppSettings(), is_ready=True)

        def blocked_apply(_settings, **_kwargs):
            entered.set()
            release.wait(2)
            completed.set()
            return True

        controller.apply_settings.side_effect = blocked_apply
        tray = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        results = []
        tray.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )
        try:
            tray.reading_setup.run_test(AppSettings())
            self.wait_until(entered.is_set)

            tray.shutdown()
            self.assertFalse(tray.reading_setup.test_runner.active)
            release.set()
            self.wait_until(completed.is_set)
            self.application.processEvents()

            self.assertEqual(results, [])
            self.assertTrue(tray.lifecycle.busy)
        finally:
            release.set()

    def test_pocket_onboarding_cancellation_stops_startup_and_reports_cancelled(self):
        controller = Mock(settings=AppSettings())
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        controller.start.side_effect = lambda: (
            tray_application.reading_setup.cancel_test(),
            False,
        )[1]
        results = []
        tray_application.reading_setup.test_finished.connect(
            lambda success, message: results.append((success, message))
        )

        tray_application.reading_setup.test_runner.thread_pool = ImmediateTaskPool()
        tray_application.reading_setup.run_test(
            AppSettings(speech_backend="pocket-tts")
        )

        controller.shutdown.assert_called_once_with()
        controller.test_current_dialog.assert_not_called()
        self.assertEqual(results, [(False, "OCR-to-speech test cancelled.")])
        tray_application.shutdown()

    def test_onboarding_cancel_only_signals_the_background_owner(self):
        controller = Mock()
        controller.shutdown.side_effect = AssertionError(
            "Qt cancellation must not shut the controller down"
        )
        tray_application = TrayApplication(
            self.application,
            AppSettings(),
            controller_factory=Mock(return_value=controller),
        )
        heartbeat = []

        QTimer.singleShot(0, lambda: heartbeat.append(True))
        tray_application.reading_setup.cancel_test()
        self.application.processEvents()

        self.assertEqual(heartbeat, [True])
        controller.shutdown.assert_not_called()
        controller.shutdown.side_effect = None
        tray_application.shutdown()

    def test_package_self_test_does_not_start_qt_application(self):
        with (
            patch("vntts.app.configure_bundled_dependencies"),
            patch(
                "vntts.app.run_package_self_test",
                return_value=CLIReportResult(True, Path("report.json")),
            ) as self_test,
            patch("vntts.app.QApplication") as application,
        ):
            result = main(
                [
                    "--package-self-test",
                    "--package-self-test-report",
                    "custom-report.json",
                ]
            )

        self.assertEqual(result, 0)
        self_test.assert_called_once_with("custom-report.json")
        application.assert_not_called()

    def test_package_ocr_mode_runs_without_qt_or_speech_checks(self):
        with (
            patch("vntts.app.configure_bundled_dependencies"),
            patch(
                "vntts.app.run_package_ocr_self_test",
                return_value=CLIReportResult(False, Path("ocr.json")),
            ) as ocr,
            patch("vntts.app.run_package_self_test") as full,
            patch("vntts.app.QApplication") as application,
        ):
            result = main(
                ["--package-self-test", "ocr", "--package-self-test-report", "ocr.json"]
            )
        self.assertNotEqual(result, 0)
        ocr.assert_called_once_with("ocr.json")
        full.assert_not_called()
        application.assert_not_called()

    def test_release_smoke_test_does_not_start_qt_application(self):
        with (
            patch("vntts.app.configure_bundled_dependencies"),
            patch(
                "vntts.app.run_release_smoke_test",
                return_value=CLIReportResult(True, Path("report.json")),
            ) as smoke_test,
            patch("vntts.app.QApplication") as application,
        ):
            result = main(
                [
                    "--release-smoke-test-image",
                    "dialog.png",
                    "--release-smoke-test-report",
                    "custom-report.json",
                    "--release-smoke-test-expected-speaker",
                    "Marcus",
                ]
            )

        self.assertEqual(result, 0)
        smoke_test.assert_called_once_with(
            image_path="dialog.png",
            window_title=None,
            report_path="custom-report.json",
            model_name="tts_models/en/vctk/vits",
            expected_speaker="Marcus",
            auto_advance_expected_text=None,
        )
        application.assert_not_called()

    def test_release_smoke_test_passes_auto_advance_acknowledgement_text(self):
        with (
            patch("vntts.app.configure_bundled_dependencies"),
            patch(
                "vntts.app.run_release_smoke_test",
                return_value=CLIReportResult(True, Path("report.json")),
            ) as smoke_test,
            patch("vntts.app.QApplication") as application,
        ):
            result = main(
                [
                    "--release-smoke-test-window-title",
                    "VNTTS fixture",
                    "--release-smoke-test-auto-advance-expected-text",
                    "Auto advance acknowledged.",
                ]
            )

        self.assertEqual(result, 0)
        self.assertEqual(
            smoke_test.call_args.kwargs["auto_advance_expected_text"],
            "Auto advance acknowledged.",
        )
        application.assert_not_called()

    def test_incomplete_release_smoke_options_do_not_start_qt(self):
        for option in (
            "--release-smoke-test-auto-advance-expected-text",
            "--release-smoke-test-expected-speaker",
            "--release-smoke-test-model",
        ):
            with self.subTest(option=option), TemporaryDirectory() as directory:
                report_path = Path(directory) / "report.json"
                with (
                    patch("vntts.app.configure_bundled_dependencies"),
                    patch("vntts.app.QApplication") as application,
                ):
                    result = main(
                        [
                            option,
                            "value",
                            "--release-smoke-test-report",
                            str(report_path),
                        ]
                    )
                self.assertEqual(result, 1)
                application.assert_not_called()
                report = json.loads(report_path.read_text(encoding="utf-8"))
                self.assertFalse(report["success"])
                self.assertIn("exactly one", report["checks"][0]["message"])


if __name__ == "__main__":
    unittest.main()
