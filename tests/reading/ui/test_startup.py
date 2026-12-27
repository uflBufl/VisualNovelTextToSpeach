"""Reading retries belong to the requested story and capture target."""

from dataclasses import replace
from functools import partial
from threading import Event, Thread
from unittest.mock import Mock, call, patch

from PySide6.QtCore import QThreadPool, QTimer

from tests.qt_task_fixtures import ManualThreadPool, release_and_wait_for_pool
from tests.reading.ui.test_preparation_lifecycle import ReadingTrayTestCase
from tests.story_fixtures import write_story_index, write_synthetic_game_pack
from vntts.app import TrayApplication
from vntts.capture.window import WindowNotFoundError
from vntts.controller import AppController
from vntts.game_pack import apply_game_pack
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.prepared_audio.store import PreparedAudioStore
from vntts.reading.content.discovery import discover_prepared_audio
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.speech.errors import SpeechRuntimeError


class ReadingStartupTest(ReadingTrayTestCase):
    def _window_tray(self):
        tray, controller, panel, saved = self._tray()
        tray.settings = controller.settings = saved.updated(
            capture_mode="window", game_window_title="Game"
        )
        panel.current_settings = panel.current_settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        tray.set_ready(True)
        return tray, controller, panel

    def test_first_import_respects_title_and_explicit_sources(self):
        tray, controller, _panel = self._window_tray()
        controller.prepared_audio.snapshot = discover_prepared_audio(
            catalog_root=self.root / "game-content"
        )
        imported = inspect_story_index(write_story_index(self.root / "imported"))
        cases = (
            {"game_window_title": "Another game"},
            {"game_window_title": "Reverse: 1999", "game_pack": "other.pack"},
            {"game_window_title": "Reverse: 1999", "story_index": "other.jsonl"},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides):
                controller.settings = tray.settings.updated(**overrides)
                tray.reading_startup.catalog_imported(imported)
                self.assertFalse(tray.reading_startup.catalog_changed())

    def test_hotkey_admits_first_matching_catalog_before_start(self):
        self._check_catalog_import(previously_installed=False)

    def test_hotkey_reads_replaced_catalog_only_after_the_current_run(self):
        self._check_catalog_import(previously_installed=True)

    def _check_catalog_import(self, *, previously_installed):
        root = self.root / "game-content" / "reverse1999" / "reverse1999"
        path = write_story_index(root) if previously_installed else None
        settings = AppSettings(
            onboarding_completed=True,
            capture_mode="window",
            game_window_title="Reverse: 1999 - client",
            discover_text_layouts=False,
            story_index=str(path) if path else None,
            audio_source_policy="prefer-game-audio",
        )
        tray = TrayApplication(
            self.application,
            settings,
            controller_factory=partial(
                AppController,
                prepared_audio_store=PreparedAudioStore(
                    self.root / "pregeneration" / "jobs"
                ),
            ),
        )
        self.trays.append(tray)
        tray.speech_runtime_timer.stop()
        controller = tray.controller
        controller.live_reader = Mock(is_running=True)
        controller.live_reader.runtime_control_snapshot.return_value = {}
        controller.speech_backend = Mock()
        controller.prepared_audio.refresh(force=True)
        tray.set_ready(True)
        self.assertEqual(
            bool(controller.prepared_audio.snapshot.catalogs), previously_installed
        )
        matcher = controller.dialogue_matcher
        backend = controller.speech_backend
        pool = self._queue_reading(tray)
        updated = inspect_story_index(
            write_story_index(root, generated_text="New line.")
        )
        tray.reading_startup.catalog_imported(updated)
        self.assertIs(controller.dialogue_matcher, matcher)
        self.assertIs(controller.speech_backend, backend)
        self.assertFalse(pool.tasks)

        controller.live_reader.is_running = False
        with (
            patch.object(controller, "check_reading_window"),
            patch.object(tray.model_setup, "is_ready_for_use", return_value=True),
            patch.object(tray, "schedule_hotkeys"),
            patch.object(tray.live_scope, "start", return_value=True) as start,
        ):
            tray.signals.live_requested.emit()
            self.application.processEvents()
            start.assert_not_called()
            self.assertTrue(tray.lifecycle.reading_start.reuse_runtime)
            self._finish_reading(pool)
            start.assert_called_once_with()
            line = controller.dialogue_matcher.line_for_id("reverse1999:2")
            self.assertEqual(line.text, "New line.")
            tray.reading_startup.catalog_imported(updated)
            self.assertTrue(tray.toggle_live())
            self.assertFalse(pool.tasks)

    def test_catalog_reload_keeps_progressive_selection_and_read_once_intent(self):
        tray, controller, panel = self._window_tray()
        selected = panel.current_settings
        self._attach(tray, selected)
        root = self.root / "game-content"
        path = write_story_index(root / "reverse1999" / "reverse1999")
        previous = discover_prepared_audio(catalog_root=root)
        controller.prepared_audio.snapshot = previous
        updated = inspect_story_index(
            write_story_index(path.parent, generated_text="New line.")
        )
        tray.reading_startup.catalog_imported(
            replace(updated, story_index=self.root / "other.jsonl")
        )
        self.assertFalse(tray.reading_startup.catalog_changed())
        tray.reading_startup.catalog_imported(updated)
        pool = self._queue_reading(tray)
        with patch.object(tray, "schedule_hotkeys"):
            tray.read_once()
            self.assertEqual(tray.lifecycle.reading_start.settings, selected)
            controller.read_once.assert_not_called()
            tray.lifecycle.begin_stop()
            self._finish_reading(pool)
            controller.read_once.assert_not_called()
            tray.set_ready(True)
            tray.read_once()
            controller.prepared_audio.snapshot = discover_prepared_audio(
                catalog_root=root, previous=previous, revalidate_previous=True
            )
            self._finish_reading(pool)
        controller.read_once.assert_called_once_with()
        controller.toggle_live.assert_not_called()
        self.assertEqual(tray.preparation_reading.loaded_settings(), selected)

    def test_warm_plan_loading_keeps_qt_responsive_and_finishes_once(self):
        self._check_plan_loading(configuring=False)

    def test_settings_plan_loading_keeps_qt_responsive_and_publishes_status(self):
        self._check_plan_loading(configuring=True)

    def _check_plan_loading(self, *, configuring):
        pack, *_ = write_synthetic_game_pack(self.root, include_sequence=True)
        requested = apply_game_pack(
            AppSettings(
                onboarding_completed=True,
                capture_mode="screen",
                discover_text_layouts=False,
            ),
            pack,
        ).updated(live_sequence_mode="audio-auto")
        tray = TrayApplication(self.application, requested)
        self.trays.append(tray)
        tray.speech_runtime_timer.stop()
        controller = tray.controller
        controller.live_reader = Mock(is_running=False)
        controller.settings = requested.updated(live_sequence_plan=None)
        tray.set_ready(True)
        pool = QThreadPool()
        runner = (
            tray.configuration_runner if configuring else tray.reading_startup.runner
        )
        runner.thread_pool = pool
        entered, release, timed_out = Event(), Event(), Event()
        load = controller.live_sequence_plan_factory

        def load_plan(*args):
            entered.set()
            if not release.wait(5):
                timed_out.set()
            return load(*args)

        controller.live_sequence_plan_factory = load_plan
        refreshed = []

        def refresh():
            tray.reading_controls.refresh()
            refreshed.append(tray.reading_controls.state().ready)

        with (
            patch.object(tray, "toggle_live") as start,
            patch.object(tray, "schedule_hotkeys"),
        ):
            with release_and_wait_for_pool(pool, release):
                if configuring:
                    tray._start_configuration_apply(
                        requested, progress_status=None, success_status=None
                    )
                else:
                    tray.prepare_reading(start_live=True, reading_settings=requested)
                    self.assertTrue(tray.lifecycle.reading_start.reuse_runtime)
                self.assertTrue(entered.wait(3))
                QTimer.singleShot(0, tray, refresh)
                self.application.processEvents()
                self.assertEqual(refreshed, [False])
                self.assertFalse(timed_out.is_set())
                start.assert_not_called()
            self.application.processEvents()
            self.assertTrue(tray.lifecycle.controller_available)
            self.assertIsNotNone(controller.navigation.plan)
            self.assertTrue(tray.sequence_resync_action.isVisible())
            if configuring:
                start.assert_not_called()
            else:
                tray.reading_startup.finished(True, None)
                start.assert_called_once_with(window_checked=True)

    def test_replaced_worker_cannot_report_a_window_for_the_next_request(self):
        tray, controller, panel = self._window_tray()
        controller.settings = controller.settings.updated(
            voice_manifest=panel.settings.voice_manifest
        )
        entered, release = Event(), Event()
        pool = QThreadPool()
        tray.reading_startup.runner.thread_pool = pool

        def fail(*args, **kwargs):
            entered.set()
            release.wait(3)
            tray.report_controller_error(WindowNotFoundError("Closed old window"))
            return False

        controller.apply_settings.side_effect = fail
        with release_and_wait_for_pool(pool, release):
            tray._read_prepared_story(True)
            self.assertTrue(entered.wait(2))
            tray.lifecycle.begin_stop()
        self.application.processEvents()
        self.assertIsNone(tray.reading_startup.retry_settings)
        self.assertIsNone(tray.reading_startup.window_hint)
        controller.toggle_live.assert_not_called()

    def test_saved_story_start_supersedes_failed_progressive_start(self):
        tray, controller, panel = self._window_tray()
        saved = self._progress_settings("saved", tray.settings)
        tray.settings = controller.settings = saved
        pool = self._queue_reading(tray)
        controller.check_reading_window.side_effect = [WindowNotFoundError(), None]
        with patch.object(tray.live_scope, "start", return_value=True) as start:
            tray._read_prepared_story(True)
            start.assert_not_called()
            self.assertIsNotNone(tray.reading_controls.state().window_hint)
            panel.current_settings = None
            tray._read_prepared_story(False)
            self._finish_reading(pool)
        start.assert_called_once_with()
        self.assertEqual(controller.settings, saved)
        self.assertIsNone(tray.preparation_reading.selected)
        self.assertIsNone(tray.reading_controls.state().window_hint)

    def test_changing_sequence_mode_prepares_recognition_but_respects_cancel(self):
        tray, controller, panel = self._window_tray()
        requested = panel.current_settings.updated(live_sequence_mode="audio-auto")
        controller.settings = requested.updated(live_sequence_mode="off")
        pool = self._queue_reading(tray)
        stop_pool = ManualThreadPool()
        tray.live_stop_runner.thread_pool = stop_pool
        with patch.object(tray, "schedule_hotkeys"):
            tray.prepare_reading(start_live=True, reading_settings=requested)
            self.assertFalse(tray.lifecycle.reading_start.reuse_runtime)
            tray.dashboard.live_button.click()
            stop_pool.run_next()
            self._finish_reading(pool)
        controller.prepare_reading_recognition.assert_called_once()
        self.assertTrue(controller.apply_settings.call_args.kwargs["for_reading_start"])
        self.assertEqual(controller.settings, requested)
        controller.toggle_live.assert_not_called()
        self.assertTrue(tray.lifecycle.controller_available)

    def test_new_target_is_checked_before_allowing_window_rebinding(self):
        tray, controller, panel = self._window_tray()
        controller.check_reading_window.side_effect = WindowNotFoundError()
        tray._read_prepared_story(True)
        panel.current_settings = panel.current_settings.updated(
            game_window_title="Another game"
        )
        tray._read_prepared_story(True)
        tray.dashboard.live_button.click()
        self.assertEqual(
            controller.check_reading_window.call_args_list,
            [
                call("Game", retry=False),
                call("Another game", retry=False),
                call("Another game", retry=True),
            ],
        )
        controller.toggle_live.assert_not_called()

    def test_window_lost_during_warm_attachment_retries_the_requested_story(self):
        tray, controller, panel = self._window_tray()
        # A change in the voice manifest would require a cold start.
        controller.settings = controller.settings.updated(
            voice_manifest=panel.current_settings.voice_manifest
        )
        apply = controller.apply_settings.side_effect
        pool = self._queue_reading(tray)

        def lose_window(settings, **kwargs):
            apply(settings, **kwargs)
            raise WindowNotFoundError("Window closed")

        controller.apply_settings.side_effect = lose_window
        with (
            patch.object(tray, "show_error") as generic_error,
            patch.object(tray.live_scope, "start", return_value=True) as start,
        ):
            tray._read_prepared_story(True)
            self._finish_reading(pool)
            start.assert_not_called()
            controller.apply_settings.assert_called_once()
            generic_error.assert_not_called()
            self.assertIsNotNone(tray.reading_controls.state().window_hint)
            controller.apply_settings.side_effect = apply
            tray.dashboard.live_button.click()
            start.assert_not_called()
            self._finish_reading(pool)
        self.assertEqual(controller.apply_settings.call_count, 2)
        start.assert_called_once_with()
        self.assertEqual(controller.settings, panel.current_settings)
        self.assertIsNone(tray.reading_controls.state().window_hint)

    def test_reported_window_failure_before_settings_apply_keeps_requested_story(self):
        tray, controller, panel = self._window_tray()
        controller.is_ready = False
        tray.set_ready(False)
        pool = ManualThreadPool()
        tray.reading_startup.runner.thread_pool = pool

        def fail_before_apply(*_args, **_kwargs):
            tray.report_controller_error(WindowNotFoundError("Window closed"))
            return False

        controller.apply_settings.side_effect = fail_before_apply
        tray._read_prepared_story(True)
        pool.run_next()
        self.application.processEvents()
        self.assertIsNotNone(tray.reading_controls.state().window_hint)
        self.assertEqual(controller.settings, tray.settings)
        tray.dashboard.live_button.click()
        self.assertEqual(tray.lifecycle.reading_start.settings, panel.current_settings)
        controller.toggle_live.assert_not_called()

    def test_screen_start_retires_window_error_before_checking_model(self):
        tray, controller, _panel = self._window_tray()
        controller.check_reading_window.side_effect = WindowNotFoundError()
        tray._read_prepared_story(True)
        self.assertIsNotNone(tray.reading_controls.state().window_hint)
        screen = tray.settings.updated(capture_mode="screen", live_model_selected=False)
        tray.prepare_reading(start_live=True, reading_settings=screen)
        self.assertIsNone(tray.reading_controls.state().window_hint)
        self.assertIsNone(tray.last_controller_error)
        controller.start.assert_not_called()
        controller.toggle_live.assert_not_called()

    def test_scrolling_page_mode_starts_without_catalog_identification(self):
        tray, controller, _panel = self._window_tray()
        tray.settings = controller.settings = tray.settings.updated(
            read_screen_pages=True
        )
        with (
            patch.object(tray.live_scope, "start") as identify,
            patch.object(tray, "_toggle_controller_live", return_value=True) as start,
        ):
            self.assertTrue(tray.toggle_live())
        identify.assert_not_called()
        start.assert_called_once_with()

    def test_retired_errors_cannot_change_recovery_or_request_model_repair(self):
        tray, controller, _panel = self._window_tray()
        controller.settings = controller.settings.updated(speech_backend="pocket-tts")
        for error in (
            RuntimeError("retired reader"),
            SpeechRuntimeError("retired voice"),
            MossCppInstallRequired(4096, 8192, 16384),
            RecognitionFilesUnavailable("retired OCR"),
        ):
            with (
                self.subTest(error=type(error).__name__),
                patch.object(tray, "show_error") as show,
                patch.object(tray.model_setup, "require_pocket_repair") as repair,
                patch.object(tray, "_set_reading_status") as status,
            ):
                worker = Thread(target=tray.report_controller_error, args=(error,))
                worker.start()
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
                self.assertIsNone(tray.last_controller_error)
                self.assertFalse(tray._moss_setup_required)
                self.assertFalse(tray._speech_runtime_failure)
                tray.lifecycle.begin_stop()
                tray.reading_startup.retry_settings = controller.settings
                self.application.processEvents()
                self.assertEqual(
                    tray.reading_startup.retry_settings, controller.settings
                )
                self.assertIsNone(tray.last_controller_error)
                show.assert_not_called()
                repair.assert_not_called()
                status.assert_not_called()

    def test_current_worker_error_is_applied_on_the_ui_thread(self):
        tray, _controller, _panel = self._window_tray()
        with patch.object(tray, "show_error") as show:
            worker = Thread(
                target=tray.report_controller_error,
                args=(RuntimeError("current reader"),),
            )
            worker.start()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertIsNone(tray.last_controller_error)
            show.assert_not_called()
            self.application.processEvents()
            show.assert_called_once_with(tray.last_controller_error)
            self.assertIn("current reader", tray.last_controller_error)

    def test_queued_window_error_cannot_block_new_screen_capture(self):
        tray, controller, _panel = self._window_tray()
        pool = ManualThreadPool()
        tray.configuration_runner.thread_pool = pool
        worker = Thread(
            target=tray.report_controller_error, args=(WindowNotFoundError(),)
        )
        worker.start()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        tray.settings = tray.settings.updated(capture_mode="screen")
        tray._start_configuration_apply(
            tray.settings, progress_status=None, success_status=None
        )
        pool.run_next()
        self.application.processEvents()
        self.assertEqual(controller.settings.capture_mode, "screen")
        state = tray.reading_controls.state()
        self.assertIsNone(state.window_hint)
        self.assertTrue(state.can_read)
        self.assertIsNone(tray.last_controller_error)
