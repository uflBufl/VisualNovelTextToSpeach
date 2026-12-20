"""Reading owns its selected progress source after preparation is closed."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import (  # noqa: E402
    QCoreApplication,
    QEvent,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QWidget  # noqa: E402
from shiboken6 import isValid  # noqa: E402

from tests.error_logging_fixtures import isolated_application_error_log  # noqa: E402
from tests.qt_task_fixtures import ManualThreadPool  # noqa: E402
from tests.story_fixtures import write_synthetic_game_pack  # noqa: E402
from vntts.app import TrayApplication  # noqa: E402
from vntts.game_pack import import_game_pack  # noqa: E402
from vntts.ocr.regions import DialogRegion  # noqa: E402
from vntts.pregeneration.state import PreparationStage, PreparationState  # noqa: E402
from vntts.reading.areas import ReadingAreas  # noqa: E402
from vntts.settings import AppSettings, load_app_settings  # noqa: E402


class PreparationPanel(QDialog):
    activityChanged = Signal()
    closeCancelled = Signal()
    readingLineObserved = Signal(str, str)

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.current_settings = settings
        self.current_job = SimpleNamespace(identity=settings.generated_audio_manifest)
        self.workflow = PreparationState(stage=PreparationStage.GENERATING)
        self.requests = []
        self.observations = []
        self.reading_position = None
        self.publisher = SimpleNamespace(base_pack=None)
        self.reading_status = QLabel(self)
        self.readingLineObserved.connect(self._observe_reading_line)

    def _observe_reading_line(self, line_id, text_hash):
        self.reading_position = (line_id, text_hash)
        self.observations.append(self.reading_position)

    def clear_reading_position(self):
        self.reading_position = None

    def runtime_playback_settings(self):
        self.isEnabled()
        return self.current_settings

    def has_pending_work(self):
        return self.workflow.busy

    def set_reading_status(self, message):
        self.reading_status.setText(message)

    def apply_playback_settings(self, settings):
        self.playback_settings = settings

    def apply_narrator_settings(self, settings):
        self.settings = settings

    def job(self):
        return self.current_job

    def prioritize_line(self, line_id, text_hash):
        self.isEnabled()
        self.requests.append((line_id, text_hash))
        return True


class ReadingTrayTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(isolated_application_error_log())
        self.root = Path(directory.name)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "VNTTS_SETTINGS_FILE": str(self.root / "settings.json"),
                    "VNTTS_DIALOG_REGION_FILE": str(self.root / "region.json"),
                },
            )
        )
        self.enterContext(patch("vntts.app.check_audio_runtime"))
        self.enterContext(
            patch(
                "vntts.reading.ui.controls.system_output_available", return_value=True
            )
        )
        self.trays = []
        self.panels = []
        self.addCleanup(self._cleanup_qt)

    def _cleanup_qt(self):
        for tray in self.trays:
            tray.shutdown()
        self.assertTrue(QThreadPool.globalInstance().waitForDone(3000))
        self.application.processEvents()
        objects = [*self.panels]
        for tray in self.trays:
            objects.extend(
                value for value in vars(tray).values() if isinstance(value, QWidget)
            )
        objects.extend(self.trays)
        for obj in objects:
            if isValid(obj):
                obj.deleteLater()
                QCoreApplication.sendPostedEvents(obj, QEvent.Type.DeferredDelete)

    def _progress_settings(self, name, saved):
        pack, *_ = write_synthetic_game_pack(self.root / name)
        return (
            import_game_pack(pack)
            .apply_to(saved)
            .updated(
                game_pack=None,
                audio_source_policy="prefer-game-audio",
                force_live_narrator=False,
            )
        )

    def _tray(self):
        saved = AppSettings(onboarding_completed=True)
        controller = Mock(
            settings=saved,
            is_ready=True,
            is_live_running=False,
            is_one_shot_read_running=False,
        )
        controller.runtime_control_snapshot.return_value = {}

        def apply(settings, **_kwargs):
            controller.settings = settings
            return True

        controller.apply_settings.side_effect = apply
        tray = TrayApplication(
            self.application, saved, controller_factory=Mock(return_value=controller)
        )
        self.trays.append(tray)
        tray.speech_runtime_timer.stop()
        panel = self._panel(tray, self._progress_settings("first", saved))
        return tray, controller, panel, saved

    def _panel(self, tray, settings):
        panel = PreparationPanel(settings)
        panel.activityChanged.connect(
            tray._preparation_activity_changed, Qt.ConnectionType.QueuedConnection
        )
        self.panels.append(panel)
        tray.pregeneration_dialog = panel
        tray.dashboard.embed_preparation(panel, show=False)
        return panel

    def _queue_reading(self, tray):
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        return pool

    def _finish_reading(self, pool):
        self.assertEqual(len(pool.tasks), 1)
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(pool.tasks, [])

    def _attach(self, tray, settings, *, start_live=False):
        pool = self._queue_reading(tray)
        with patch.object(tray, "schedule_hotkeys"):
            tray.prepare_reading(reading_settings=settings, start_live=start_live)
            self.assertTrue(tray.lifecycle.busy)
            self._finish_reading(pool)


class PreparationReadingLifecycleTest(ReadingTrayTestCase):
    def _read(self, tray, controller):
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        with (
            patch.object(tray, "toggle_live") as start,
            patch.object(tray, "schedule_hotkeys"),
        ):
            tray._read_prepared_story(True)
            self._finish_reading(pool)
        start.assert_called_once_with(window_checked=True)
        controller.is_live_running = True

    def _close(self, tray, panel):
        self.assertIsNone(tray._pregeneration_finished(QDialog.DialogCode.Rejected))
        QCoreApplication.sendPostedEvents(panel, QEvent.Type.DeferredDelete)
        self.application.processEvents()
        self.assertFalse(isValid(panel))
        self.assertIsNone(tray.pregeneration_dialog)

    def _setup_during_generation(self, *, start_live=True):
        tray, controller, panel, saved = self._tray()
        saved = saved.updated(
            onboarding_completed=False,
            speech_rate_percent=125,
            force_live_narrator=True,
            audio_source_policy="prefer-generated",
        )
        tray.settings = controller.settings = saved
        tray.lifecycle.ready = controller.is_ready = False
        controller.unresolved_live_speakers.return_value = ()
        controller.toggle_live.return_value = True
        controller.start.side_effect = lambda: (
            setattr(controller, "is_ready", True) or True
        )
        controller.test_current_dialog.return_value = ("Narrator", "Ready dialogue.")
        controller.last_audio_source_description = "prepared"
        tray.dashboard.show_stories()
        tray.prepare_reading(start_live=start_live, require_preparation=True)
        wizard = tray.reading_setup.wizard
        self.assertIsNotNone(wizard)
        self.assertTrue(wizard.isVisible())
        self.assertIn("setup", panel.reading_status.text())
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        pool = ManualThreadPool()
        tray.reading_setup.test_runner.thread_pool = pool
        tray.configuration_runner.thread_pool = pool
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
        self.assertTrue(wizard.test_page.successful, wizard.test_page.status.text())
        self.assertEqual(
            controller.settings.generated_audio_manifest,
            panel.current_settings.generated_audio_manifest,
        )
        self.assertEqual(controller.settings.speech_rate_percent, 100)
        controller.start.assert_not_called()
        return tray, controller, panel, saved, wizard, pool

    def test_setup_preserves_progress_source_without_saving_playback_overrides(self):
        tray, controller, panel, saved, wizard, pool = self._setup_during_generation()
        tray.reading_startup.runner.thread_pool = pool
        with (
            patch.object(tray, "schedule_hotkeys"),
            patch.object(tray.live_scope, "start", return_value=True) as start,
        ):
            wizard.accept()
            self.application.processEvents()
            pool.run_next()
            self.application.processEvents()
        start.assert_called_once_with()
        self.assertIsNone(tray.reading_setup.wizard)
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        self.assertTrue(panel.has_pending_work())
        self.assertEqual(panel.settings.speech_rate_percent, 100)
        self.assertTrue(tray.settings.onboarding_completed)
        persisted = load_app_settings(self.root / "settings.json", environment={})
        for name in (
            "speech_rate_percent",
            "force_live_narrator",
            "audio_source_policy",
        ):
            self.assertEqual(getattr(persisted, name), getattr(saved, name))
        self.assertIsNone(persisted.generated_audio_manifest)
        self.assertEqual(
            tray._runtime_settings().generated_audio_manifest,
            panel.current_settings.generated_audio_manifest,
        )
        controller.toggle_live.assert_not_called()
        self.assertEqual(
            controller.settings.generated_audio_manifest,
            panel.current_settings.generated_audio_manifest,
        )
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)

    def test_cancelled_or_unsaved_setup_restores_runtime_and_leaves_generation_running(
        self,
    ):
        for outcome in ("cancel", "save-error"):
            with self.subTest(outcome=outcome):
                tray, controller, panel, saved, wizard, pool = (
                    self._setup_during_generation()
                )
                with patch.object(
                    tray, "_save_settings_candidate", side_effect=OSError("disk full")
                ):
                    if outcome == "cancel":
                        wizard.reject()
                    else:
                        wizard.accept()
                    self.application.processEvents()
                self.assertIsNone(tray.reading_setup.reading_settings)
                self.assertFalse(tray.settings.onboarding_completed)
                self.assertIn("Select Read", panel.reading_status.text())
                pool.run_next()
                self.application.processEvents()
                self.assertEqual(controller.settings, saved)
                self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
                controller.toggle_live.assert_not_called()
                tray.shutdown()

    def test_reading_status_tracks_pending_preparation_for_the_attached_story(self):
        tray, _controller, panel, _saved = self._tray()
        for stage, expected in (
            (PreparationStage.GENERATING, "preparation continues"),
            (PreparationStage.IDLE, "Reading is ready"),
        ):
            with self.subTest(stage=stage):
                panel.workflow.stage = stage
                self._attach(tray, panel.current_settings)
                self.assertIn(expected, panel.reading_status.text())

    def test_stories_model_switch_updates_ready_reader_and_pending_window_retry(self):
        tray, controller, _panel, saved = self._tray()
        retry = saved.updated(game_window_title="Pending game")
        tray.reading_startup.retry_settings = retry
        selected = saved.updated(offline_speech_backend="fish-s2-pro")
        tray._save_offline_preferences(selected)
        controller.update_recording_preference.assert_called_once_with(selected)
        self.assertEqual(
            tray.reading_startup.retry_settings,
            retry.updated(offline_speech_backend="fish-s2-pro"),
        )
        self.assertEqual(tray.settings.speech_backend, saved.speech_backend)
        controller.apply_settings.assert_not_called()
        controller.start.assert_not_called()

    def test_prepared_setup_without_start_intent_only_saves(self):
        tray, controller, panel, _saved, wizard, pool = self._setup_during_generation(
            start_live=False
        )
        with patch.object(tray, "prepare_reading") as prepare:
            wizard.accept()
            self.application.processEvents()
        prepare.assert_not_called()
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()
        self.assertEqual(pool.tasks, [])
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        self.assertEqual(
            tray._runtime_settings().generated_audio_manifest,
            panel.current_settings.generated_audio_manifest,
        )

    def test_setup_tracks_finished_story_order_and_keeps_the_same_generation_source(
        self,
    ):
        for completed in (False, True):
            with self.subTest(completed=completed):
                tray, controller, panel, _saved, wizard, pool = (
                    self._setup_during_generation()
                )
                sequence = self.root / "finished-sequence.json"
                sequence.write_text("{}")
                panel.current_settings = panel.current_settings.updated(
                    live_sequence_plan=str(sequence), live_sequence_mode="audio-auto"
                )
                panel.workflow.stage = (
                    PreparationStage.IDLE if completed else PreparationStage.GENERATING
                )
                tray.reading_startup.runner.thread_pool = pool
                with patch.object(tray, "schedule_hotkeys"):
                    wizard.accept()
                    self.application.processEvents()
                    pool.run_next()
                    self.application.processEvents()
                self.assertEqual(controller.settings.live_sequence_plan, str(sequence))
                self.assertEqual(
                    tray._runtime_settings().live_sequence_plan, str(sequence)
                )
                self.assertEqual(panel.has_pending_work(), not completed)
                controller.speech_backend.progress_line_observed("line", "hash")
                self.application.processEvents()
                self.assertIn(("line", "hash"), panel.observations)
                tray.shutdown()

    def test_setup_does_not_switch_to_another_preparation_opened_before_save(self):
        tray, controller, panel, saved, wizard, pool = self._setup_during_generation()
        selected = controller.settings.generated_audio_manifest
        panel.current_settings = self._progress_settings("another", saved)
        tray.reading_startup.runner.thread_pool = pool
        with patch.object(tray, "schedule_hotkeys"):
            wizard.accept()
            self.application.processEvents()
            pool.run_next()
            self.application.processEvents()
        self.assertEqual(controller.settings.generated_audio_manifest, selected)
        self.assertEqual(tray._runtime_settings().generated_audio_manifest, selected)
        controller.speech_backend.progress_line_observed("old", "hash")
        self.application.processEvents()
        self.assertEqual(panel.observations, [])

    def test_setup_from_reading_is_available_during_generation(
        self,
    ):
        tray, _controller, panel, _saved = self._tray()
        tray.settings = tray.settings.updated(
            onboarding_completed=False, game_window_title="Game"
        )
        tray.dashboard.set_configuration(tray.settings)
        tray.set_ready(False)
        tray.dashboard.prepare_reading_button.click()
        self.assertIsNotNone(tray.reading_setup.wizard)
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        tray.reading_setup.wizard.reject()

    def test_stories_read_explains_when_another_setup_is_already_open(self):
        tray, _controller, panel, _saved = self._tray()
        tray.settings = tray.settings.updated(onboarding_completed=False)
        tray.run_onboarding()
        wizard = tray.reading_setup.wizard
        tray._read_prepared_story(True)
        self.assertIs(tray.reading_setup.wizard, wizard)
        self.assertIsNone(tray.reading_setup.reading_settings)
        self.assertIn("Finish or cancel", panel.reading_status.text())
        wizard.reject()

    def test_stories_read_explains_runtime_and_source_blockers_locally(self):
        for blocker, reason in (
            ("loading", "updating"),
            ("audio", "audio missing"),
            ("source", "Resume generation to make Read available"),
        ):
            with self.subTest(blocker=blocker):
                tray, controller, panel, _saved = self._tray()
                if blocker == "loading":
                    tray.lifecycle.busy = True
                elif blocker == "source":
                    panel.current_settings = None
                with patch(
                    "vntts.app.check_audio_runtime",
                    side_effect=RuntimeError("audio missing")
                    if blocker == "audio"
                    else None,
                ):
                    tray._read_prepared_story(True)
                self.assertIn(reason, panel.reading_status.text())
                controller.toggle_live.assert_not_called()
                self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
                tray.lifecycle.busy = False
                tray.shutdown()

    def test_failed_reading_initialization_is_reported_beside_stories_read(self):
        tray, controller, panel, _saved = self._tray()
        tray.lifecycle.ready = controller.is_ready = False
        controller.start.return_value = False
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        tray._read_prepared_story(True)
        pool.run_next()
        self.application.processEvents()
        self.assertIn("Unable to initialize reading", panel.reading_status.text())
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        controller.toggle_live.assert_not_called()

    def test_close_during_speech_pause_or_audio_wait_keeps_reading_source(self):
        for snapshot in ({"speaking": True}, {"paused": True}, {"queued": True}):
            with self.subTest(snapshot=snapshot):
                tray, controller, panel, saved = self._tray()
                self._read(tray, controller)
                selected = controller.settings
                controller.runtime_control_snapshot.return_value = snapshot
                before = tray.reading_controls.state()
                controller.apply_settings.reset_mock()
                controller.start.reset_mock()
                with (
                    patch.object(tray, "_start_configuration_apply") as reconfigure,
                    patch.object(tray, "_save_settings_candidate") as save,
                ):
                    self._close(tray, panel)
                reconfigure.assert_not_called()
                save.assert_not_called()
                controller.apply_settings.assert_not_called()
                controller.start.assert_not_called()
                controller.stop_live.assert_not_called()
                controller.emergency_stop.assert_not_called()
                self.assertEqual(controller.settings, selected)
                self.assertEqual(tray._runtime_settings(), selected)
                self.assertEqual(tray.reading_controls.state(), before)
                self.assertEqual(tray.settings, saved)

    def test_stopped_reading_releases_position_and_keeps_preparation_running(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        controller.speech_backend.progress_line_observed("line", "hash")
        self.application.processEvents()
        self.assertEqual(panel.reading_position, ("line", "hash"))

        controller.speech_backend.progress_line_observed("queued", "hash")
        tray.set_live(False)
        controller.speech_backend.progress_line_observed("late", "hash")
        self.application.processEvents()

        self.assertIsNone(panel.reading_position)
        self.assertEqual(panel.observations, [("line", "hash")])
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
        self.assertTrue(panel.has_pending_work())
        controller.emergency_stop.assert_not_called()

    def test_restart_discards_queued_observations_and_old_wait_requests(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        backend = controller.speech_backend
        old_wait = backend.progress_wait_request
        backend.progress_line_observed("queued", "hash")
        tray.set_live(False)
        tray.set_live(True)
        old_wait("late", "hash")
        backend.progress_line_observed("current", "hash")
        self.application.processEvents()

        self.assertEqual(panel.requests, [])
        self.assertEqual(panel.observations, [("current", "hash")])

    def test_same_source_rebind_keeps_queued_lines_only_for_the_current_backend(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        backend = controller.speech_backend
        backend.progress_line_observed("queued", "hash")
        self._attach(tray, panel.current_settings)
        self.application.processEvents()
        self.assertEqual(panel.observations, [("queued", "hash")])

        backend.progress_wait_request("retired", "hash")
        controller.speech_backend = Mock()
        tray.preparation_reading.bind()
        backend.progress_line_observed("late", "hash")
        controller.speech_backend.progress_wait_request("current", "hash")
        controller.speech_backend.progress_line_observed("current", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [("current", "hash")])
        self.assertEqual(panel.observations, [("queued", "hash"), ("current", "hash")])

    def test_returning_to_previous_source_discards_its_old_callbacks(self):
        tray, controller, panel, saved = self._tray()
        first = panel.current_settings
        second = self._progress_settings("second", saved)
        self._attach(tray, first, start_live=False)
        old_wait = controller.speech_backend.progress_wait_request
        old_observe = controller.speech_backend.progress_line_observed
        old_observe("before", "hash")
        self.application.processEvents()
        self.assertEqual(panel.reading_position, ("before", "hash"))

        old_wait("queued", "hash")
        old_observe("queued", "hash")
        for source in (second, first):
            panel.current_settings = source
            self._attach(tray, source, start_live=False)
            self.assertEqual(controller.settings, source)
            self.assertIsNone(panel.reading_position)

        old_wait("late", "hash")
        old_observe("late", "hash")
        controller.speech_backend.progress_wait_request("current", "hash")
        controller.speech_backend.progress_line_observed("current", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [("current", "hash")])
        self.assertEqual(panel.observations, [("before", "hash"), ("current", "hash")])

    def test_missing_manifest_releases_source_and_its_callbacks_immediately(self):
        tray, controller, panel, saved = self._tray()
        tray.settings = saved.updated(live_sequence_mode="audio-auto")
        selected = panel.current_settings
        self._attach(tray, selected, start_live=False)
        old_observe = controller.speech_backend.progress_line_observed
        old_observe("before", "hash")
        self.application.processEvents()
        self.assertEqual(panel.reading_position, ("before", "hash"))

        manifest = Path(selected.generated_audio_manifest)
        moved = manifest.rename(self.root / "unavailable.json")
        ordinary = tray.settings.updated(live_sequence_mode="off")
        self.assertEqual(tray._runtime_settings(), ordinary)
        self.assertIsNone(panel.reading_position)
        moved.rename(manifest)
        self.assertEqual(tray._runtime_settings(), ordinary)

        self._attach(tray, selected, start_live=False)
        old_observe("late", "hash")
        controller.speech_backend.progress_line_observed("current", "hash")
        self.application.processEvents()
        self.assertEqual(panel.observations, [("before", "hash"), ("current", "hash")])

    def test_one_shot_after_stop_can_observe_the_selected_preparation(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        tray.set_live(False)
        controller.is_live_running = False
        controller.read_indexed_current_dialogue.side_effect = lambda: (
            controller.speech_backend.progress_line_observed("once", "hash")
        )

        with (
            patch.object(
                tray.reading_controls,
                "state",
                return_value=SimpleNamespace(can_read=True, indexed_current=True),
            ),
            patch.object(tray.reading_controls, "refresh"),
        ):
            tray.read_once()
        self.application.processEvents()

        self.assertEqual(panel.reading_position, ("once", "hash"))
        self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)

    def test_source_change_releases_position_and_keeps_preparation_running(self):
        for update in (
            {"active_profile_id": "other-profile"},
            {"story_index": "other-story.jsonl"},
        ):
            with self.subTest(update=update):
                tray, controller, panel, saved = self._tray()
                self._read(tray, controller)
                controller.speech_backend.progress_line_observed("line", "hash")
                self.application.processEvents()

                tray.settings = saved.updated(**update)
                tray._runtime_settings()

                self.assertIsNone(panel.reading_position)
                self.assertIs(panel.workflow.stage, PreparationStage.GENERATING)
                self.assertTrue(panel.has_pending_work())

    def test_progress_callbacks_are_safe_after_real_qt_deletion(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        wait = controller.speech_backend.progress_wait_request
        observed = controller.speech_backend.progress_line_observed
        description = controller.speech_backend.progress_wait_description
        self.assertIsNone(description())
        wait("line", "hash")
        observed("line", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [("line", "hash")])
        self.assertEqual(panel.observations, [("line", "hash")])
        wait("closing", "hash")
        observed("closing", "hash")
        self._close(tray, panel)
        self.assertIsNone(panel.reading_position)
        wait("late", "hash")
        observed("late", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [("line", "hash")])
        self.assertEqual(panel.observations, [("line", "hash")])
        self.assertIn("Preparation is stopped", description())

    def test_stop_then_start_reuses_selected_source_after_close(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        self._close(tray, panel)

        def stop():
            controller.is_live_running = False
            controller.runtime_control_snapshot.return_value = {}

        controller.emergency_stop.side_effect = stop
        with patch.object(tray.live_stop_runner, "start") as run:
            self.assertFalse(tray.toggle_live())
            worker, *arguments = run.call_args.args
            self.assertTrue(worker(*arguments))
            tray._live_stop_finished(True, None)
        controller.apply_settings.reset_mock()
        self.assertEqual(tray.reading_startup.source_settings(), saved)
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertTrue(tray.reading_controls.state().ready)
        with patch.object(tray.live_scope, "start", return_value=True) as start:
            self.assertTrue(tray.toggle_live())
        start.assert_called_once_with()
        controller.apply_settings.assert_not_called()
        self.assertEqual(controller.settings, selected)

    def test_opening_different_preparation_does_not_hijack_selected_source(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        self._close(tray, panel)
        new_panel = self._panel(tray, self._progress_settings("second", saved))
        controller.apply_settings.reset_mock()
        self.assertEqual(tray.reading_startup.source_settings(), saved)
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertTrue(tray.reading_controls.state().ready)
        controller.apply_settings.assert_not_called()
        controller.is_live_running = False
        self._read(tray, controller)
        self.assertEqual(controller.settings, new_panel.current_settings)
        self.assertEqual(tray._runtime_settings(), new_panel.current_settings)
        self.assertEqual(tray.settings, saved)

    def test_late_story_order_keeps_reading_connected_until_preparation_stops(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        self.assertIsNone(selected.live_sequence_plan)
        controller.apply_settings.reset_mock()
        wait = controller.speech_backend.progress_wait_request
        observed = controller.speech_backend.progress_line_observed
        description = controller.speech_backend.progress_wait_description

        sequence = self.root / "finished-sequence.json"
        sequence.write_text("{}")
        wait("queued", "hash")
        observed("queued", "hash")
        panel.current_settings = selected.updated(
            live_sequence_plan=str(sequence), live_sequence_mode="audio-auto"
        )
        panel.activityChanged.emit()
        self.application.processEvents()
        self.assertEqual(panel.reading_position, ("queued", "hash"))
        self.assertIsNone(description())

        wait("next", "hash")
        observed("next", "hash")
        self.application.processEvents()
        expected = [("queued", "hash"), ("next", "hash")]
        self.assertEqual(panel.requests, expected)
        self.assertEqual(panel.observations, expected)
        controller.apply_settings.assert_not_called()
        self.assertEqual(controller.settings, selected)
        self.assertEqual(tray._runtime_settings(), selected)

        panel.workflow.finish()
        panel.activityChanged.emit()
        self.application.processEvents()
        self.assertIn("Preparation is stopped", description())

    def test_replaced_job_in_same_panel_does_not_receive_old_callbacks(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        wait = controller.speech_backend.progress_wait_request
        observed = controller.speech_backend.progress_line_observed
        wait("queued", "hash")
        observed("queued", "hash")
        replacement = self._progress_settings("second", saved)
        panel.current_settings = selected.updated(
            generated_audio_manifest=replacement.generated_audio_manifest
        )
        panel.current_job = SimpleNamespace(
            identity=panel.current_settings.generated_audio_manifest
        )
        panel.activityChanged.emit()
        self.application.processEvents()
        self.assertIn(
            "Preparation is stopped",
            controller.speech_backend.progress_wait_description(),
        )
        wait("old-line", "hash")
        observed("old-line", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [])
        self.assertEqual(panel.observations, [])
        self.assertEqual(tray.reading_startup.source_settings(), saved)
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertTrue(tray.reading_controls.state().ready)

    def test_reopening_selected_job_reconnects_callbacks_without_handoff(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        wait = controller.speech_backend.progress_wait_request
        observed = controller.speech_backend.progress_line_observed
        # The panel may have released its input before the queued activity update.
        panel.current_settings = None
        self._close(tray, panel)
        self.assertIn(
            "Preparation is stopped",
            controller.speech_backend.progress_wait_description(),
        )
        reopened = self._panel(tray, selected)
        tray._preparation_activity_changed()
        controller.apply_settings.reset_mock()
        wait("resumed", "hash")
        observed("resumed", "hash")
        self.application.processEvents()
        self.assertEqual(reopened.requests, [("resumed", "hash")])
        self.assertEqual(reopened.observations, [("resumed", "hash")])
        self.assertIsNone(controller.speech_backend.progress_wait_description())
        controller.apply_settings.assert_not_called()
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertEqual(tray.settings, saved)

    def test_playback_preference_changes_keep_transient_source(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        self._close(tray, panel)
        for update in (
            {"output_volume_percent": 37},
            {"audio_source_policy": "live-tts-only"},
        ):
            with self.subTest(update=update):
                tray.settings = saved.updated(**update)
                self.assertEqual(tray._runtime_settings(), selected.updated(**update))
                self.assertTrue(tray.reading_controls.state().ready)

    def test_stories_veto_revokes_story_lookup_focus_wait_and_recovery(self):
        for stage in ("worker", "focus", "prompt", "click", "retry"):
            with self.subTest(stage=stage):
                tray, controller, panel, _saved = self._tray()
                scope = tray.live_scope
                pool = ManualThreadPool()
                scope.runner.thread_pool = pool
                match = Mock(accept=Mock(return_value=True))
                controller.prepare_live_scope.return_value = (
                    match if stage == "worker" else None
                )
                controller.live_scope_identification_failure = (
                    "focus-wait" if stage == "focus" else "story-line-no-match"
                )
                controller.live_scope_identification_match_result = None
                controller.can_start_live_from_ocr.return_value = stage != "retry"
                panel.closeCancelled.connect(tray._preparation_close_cancelled)
                scope.identify()
                request = scope.request
                if stage != "worker":
                    pool.run_next()
                    self.application.processEvents()
                    if stage == "focus":
                        self.assertTrue(scope.waiting_for_focus)
                    else:
                        self.assertTrue(scope.prompt.isVisible())
                        if stage != "prompt":
                            scope.prompt.continue_button.click()

                def veto():
                    panel.closeCancelled.emit()
                    if stage == "worker":
                        pool.run_next()
                    self.application.processEvents()

                with patch.object(panel, "reject", side_effect=veto):
                    tray.request_quit()
                    self.application.processEvents()
                self.assertFalse(tray.lifecycle.closing)
                self.assertTrue(request.cancellation.is_set())
                self.assertFalse(scope.pending)
                self.assertFalse(scope.waiting_for_focus)
                self.assertIsNone(scope.prompt)
                self.assertEqual(pool.tasks, [])
                match.accept.assert_not_called()
                controller.start_live_from_ocr.assert_not_called()
                controller.toggle_live.assert_not_called()

    def test_stories_veto_cannot_restore_an_old_speaker_prompt_or_click(self):
        for click in (None, "choose_button", "continue_button"):
            with self.subTest(click=click):
                tray, controller, panel, _saved = self._tray()
                mapping = tray.speaker_mapping
                mapping.offer("Selone")
                mapping.offer("Hotelier")
                mapping.finish("Selone", resolved=False, resume_live=True)
                panel.closeCancelled.connect(tray._preparation_close_cancelled)

                def veto():
                    panel.closeCancelled.emit()
                    self.application.processEvents()

                with (
                    patch.object(panel, "reject", side_effect=veto),
                    patch.object(tray, "open_voice_previews") as voices,
                    patch.object(self.application, "quit") as quit_application,
                ):
                    if click:
                        self.application.processEvents()
                        getattr(mapping.prompt, click).click()
                    tray.request_quit()
                    self.application.processEvents()
                    self.assertFalse(tray.lifecycle.closing)
                    quit_application.assert_not_called()
                    voices.assert_not_called()
                    controller.allow_narrator_fallback.assert_not_called()
                    controller.toggle_live.assert_not_called()
                    self.assertIsNone(mapping.prompt)
                    self.assertEqual(mapping.queue.pending, ("Selone", "Hotelier"))

    def test_stories_veto_does_not_reopen_deferred_speaker_mapping(self):
        for queued in (False, True):
            with self.subTest(queued=queued):
                tray, controller, panel, _saved = self._tray()
                controller.is_live_running = True
                controller.emergency_stop.side_effect = lambda: setattr(
                    controller, "is_live_running", False
                )
                tray.speaker_mapping.offer("Selone")
                pool = ManualThreadPool()
                tray.live_stop_runner.thread_pool = pool
                panel.closeCancelled.connect(tray._preparation_close_cancelled)

                def veto():
                    panel.closeCancelled.emit()
                    self.application.processEvents()

                with (
                    patch.object(panel, "reject", side_effect=veto),
                    patch.object(tray, "open_voice_previews") as voices,
                    patch.object(self.application, "quit") as quit_application,
                ):
                    tray.speaker_mapping.open()
                    if queued:
                        pool.run_next()
                    tray.request_quit()
                    if not queued:
                        pool.run_next()
                    self.application.processEvents()
                    quit_application.assert_not_called()
                    voices.assert_not_called()
                    self.assertFalse(tray.lifecycle.closing)
                    self.assertIsNone(tray.voice_editor.current)
                    self.assertIsNone(tray.speaker_mapping.prompt)
                    tray.speaker_mapping.open()
                    voices.assert_called_once_with(
                        character="Selone", resume_live=False, recovery=True
                    )

    def test_stories_veto_restores_controls_after_start_finishes_during_quit(self):
        for warm in (False, True):
            with self.subTest(warm=warm):
                tray, controller, panel, _saved = (
                    self._warm_tray() if warm else self._tray()
                )
                controller.is_ready = warm
                controller.start.return_value = True
                pool = ManualThreadPool()
                tray.reading_startup.runner.thread_pool = pool
                panel.closeCancelled.connect(tray._preparation_close_cancelled)
                with (
                    patch.object(panel, "reject") as close,
                    patch.object(tray, "toggle_live") as start,
                    patch.object(tray, "schedule_hotkeys") as schedule,
                ):
                    tray._read_prepared_story(True)
                    tray.request_quit()
                    close.assert_called_once()
                    pool.run_next()
                    self.application.processEvents()
                    self.assertTrue(tray.lifecycle.ready)
                    self.assertFalse(tray.lifecycle.busy)
                    self.assertFalse(tray.lifecycle.controller_available)
                    schedule.assert_not_called()
                    panel.closeCancelled.emit()
                    self.assertTrue(tray.lifecycle.controller_available)
                    self.assertTrue(tray.dashboard.live_button.isEnabled())
                    schedule.assert_called_once_with()
                    start.assert_not_called()

    def _warm_tray(self):
        tray, controller, panel, saved = self._tray()
        controller.settings = saved.updated(
            voice_manifest=panel.settings.voice_manifest
        )
        tray.set_ready(True)
        return tray, controller, panel, controller.settings

    def test_stop_revokes_warm_autostart_before_or_after_settings_commit(self):
        for committed in (False, True):
            with self.subTest(committed=committed):
                tray, controller, panel, _saved = self._warm_tray()
                start_pool = self._queue_reading(tray)
                stop_pool = ManualThreadPool()
                tray.live_stop_runner.thread_pool = stop_pool
                with (
                    patch.object(tray, "toggle_live") as start,
                    patch.object(tray, "schedule_hotkeys"),
                ):
                    tray._read_prepared_story(True)
                    self.assertTrue(tray.lifecycle.reading_start.reuse_runtime)
                    if committed:
                        worker = Thread(target=start_pool.run_next)
                        worker.start()
                        worker.join(timeout=3)
                        self.assertFalse(worker.is_alive())
                        self.assertEqual(controller.settings, panel.current_settings)
                        self.assertTrue(tray.lifecycle.busy)
                    self.assertTrue(tray.dashboard.live_button.isEnabled())
                    self.assertEqual(tray.dashboard.live_button.text(), "Cancel")
                    tray.dashboard.live_button.click()
                    if not committed:
                        start_pool.run_next()
                    stop_pool.run_next()
                    self.application.processEvents()
                    self.assertFalse(tray.lifecycle.busy)
                    self.assertTrue(tray.lifecycle.ready)
                    start.assert_not_called()
                    controller.toggle_live.assert_not_called()

    def test_warm_attachment_keeps_pending_fallback_voice_alive(self):
        tray, controller, panel, _saved = self._warm_tray()
        controller.tts.startup_pending = True
        self._attach(tray, panel.settings, start_live=False)
        controller.request_shutdown.assert_not_called()
        controller.tts.cancel_startup.assert_not_called()
        self.assertTrue(tray.lifecycle.controller_available)
        tray.shutdown()
        controller.tts.cancel_startup.assert_called_once_with()
        controller.request_shutdown.assert_called_once_with()

    def test_attachment_error_releases_reading_and_allows_retry(self):
        tray, controller, panel, saved = self._warm_tray()
        tray.readiness_dialog = Mock()
        with (
            patch.object(
                controller,
                "apply_settings",
                side_effect=TimeoutError("reader still busy"),
            ),
            patch.object(tray, "show_error") as error,
            patch.object(tray, "toggle_live") as start,
        ):
            self._attach(tray, panel.settings, start_live=True)
            self.application.processEvents()
        start.assert_not_called()
        self.assertIn("reader still busy", error.call_args.args[0])
        self.assertIn("try again", panel.reading_status.text())
        self.assertFalse(tray.lifecycle.busy)
        self.assertEqual(controller.settings, saved)
        tray.readiness_dialog.resume_checks.assert_called_once()
        tray.readiness_dialog = None
        with patch.object(tray, "toggle_live") as start:
            self._attach(tray, panel.settings, start_live=True)
        start.assert_called_once_with(window_checked=True)

    def test_failed_handoff_keeps_previous_selected_source(self):
        tray, controller, panel, saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        self._close(tray, panel)
        self._panel(tray, self._progress_settings("second", saved))
        controller.apply_settings.side_effect = lambda *_args, **_kwargs: False
        controller.is_live_running = False
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool
        with (
            patch.object(tray, "toggle_live") as start,
            patch.object(tray, "show_error") as error,
        ):
            tray._read_prepared_story(True)
            self.assertEqual(len(pool.tasks), 1)
            pool.run_next()
            self.application.processEvents()
        start.assert_not_called()
        error.assert_called_once()
        self.assertEqual(controller.settings, selected)
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertFalse(tray.reading_controls.state().ready)
        self.assertIn(
            "Unable to restore previous speech settings", tray.last_controller_error
        )
        self.assertEqual(tray.settings, saved)

    def test_terminal_preparation_activity_keeps_source_and_reports_stopped(self):
        tray, controller, panel, _saved = self._tray()
        self._read(tray, controller)
        selected = controller.settings
        panel.workflow.stage = PreparationStage.IDLE
        tray._preparation_activity_changed()
        self.assertIn(
            "Preparation is stopped",
            controller.speech_backend.progress_wait_description(),
        )
        controller.speech_backend.progress_wait_request("missing", "hash")
        self.application.processEvents()
        self.assertEqual(panel.requests, [])
        self.assertEqual(tray._runtime_settings(), selected)
        self.assertTrue(tray.reading_controls.state().ready)

    def test_source_or_profile_change_releases_transient_selection(self):
        for update in (
            {"active_profile_id": "other-profile"},
            {"story_index": "other-story.jsonl"},
        ):
            with self.subTest(update=update):
                tray, controller, panel, saved = self._tray()
                self._read(tray, controller)
                self._close(tray, panel)
                changed = saved.updated(**update)
                tray.settings = changed
                self.assertEqual(tray._runtime_settings(), changed)
                self.assertFalse(tray.reading_controls.state().ready)


if __name__ == "__main__":
    unittest.main()
