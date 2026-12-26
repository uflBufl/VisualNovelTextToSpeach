"""Reading setup owns its preview runtime and calibration capture."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

from PIL import Image

from tests.qt_task_fixtures import ManualThreadPool
from tests.reading.ui.test_preparation_lifecycle import ReadingTrayTestCase
from vntts.app import TrayApplication
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo, WindowNotFoundError
from vntts.ocr.regions import DialogRegion
from vntts.reading.areas import ReadingAreas
from vntts.settings import AppSettings, preserve_loaded_runtime_settings


class ReadingSetupTest(ReadingTrayTestCase):
    def _open_setup(self):
        saved = AppSettings(capture_mode="screen", onboarding_completed=True)
        shutdown_complete = Event()
        shutdown_requested = Event()
        controller = Mock(
            settings=saved,
            tts=None,
            speech_backend=None,
            is_ready=False,
            is_live_running=False,
            is_one_shot_read_running=False,
            shutdown_complete=shutdown_complete,
            shutdown_requested=shutdown_requested,
        )
        controller.capture.calibration.return_value = Mock(dialogue=None, scene=None)
        controller.runtime_control_snapshot.return_value = {}
        controller.request_shutdown.side_effect = shutdown_requested.set
        controller.prepare_startup.side_effect = shutdown_requested.clear

        def apply(requested, **_kwargs):
            controller.settings = (
                preserve_loaded_runtime_settings(controller.settings, requested)
                if controller.is_ready
                else requested
            )
            return True

        def start():
            controller.is_ready = True
            controller.speech_backend = Mock()
            shutdown_complete.clear()
            return True

        def shutdown():
            shutdown_requested.set()
            controller.is_ready = False
            controller.speech_backend = None
            shutdown_complete.set()

        controller.apply_settings.side_effect = apply
        controller.start.side_effect = start
        controller.shutdown.side_effect = shutdown
        controller.test_current_dialog.return_value = ("Ada", "Hello.")
        tray = TrayApplication(
            self.application, saved, controller_factory=Mock(return_value=controller)
        )
        self.trays.append(tray)
        tray.speech_runtime_timer.stop()
        self.enterContext(
            patch.object(
                tray.model_setup,
                "ready_models",
                return_value={"pocket-tts": "Pocket TTS", "qwen-tts": "Qwen3-TTS"},
            )
        )
        self.enterContext(
            patch.object(tray.model_setup, "is_ready_for_use", return_value=True)
        )
        pool = ManualThreadPool()
        tray.reading_setup.test_runner.thread_pool = pool
        tray.configuration_runner.thread_pool = pool
        tray.run_onboarding()
        wizard = tray.reading_setup.wizard
        self.assertIsNotNone(wizard)
        self.panels.append(wizard)
        return tray, wizard, controller, pool

    def _open_test_page(self, wizard):
        wizard.calibration_page.finish_calibration(
            ReadingAreas(
                DialogRegion(0.1, 0.7, 0.8, 0.2),
                DialogRegion(0.05, 0.1, 0.9, 0.8),
                True,
            )
        )
        wizard.show_page(wizard.pages.index(wizard.test_page))
        return wizard.test_page

    def test_story_preview_uses_the_window_captured_for_the_editor(self):
        _, wizard, controller, _ = self._open_setup()
        page = wizard.calibration_page
        wizard.draft_settings = wizard.draft_settings.updated(
            capture_mode="window", game_window_title="Game", read_screen_pages=True
        )
        chosen = WindowInfo(2, "Game", 20)
        capture_target = WindowCaptureTarget(chosen.title)
        capture_target.bind_window(chosen)
        wizard.draft_window = chosen
        page._capture_binding = wizard.capture_binding()
        page.pending_capture_target = capture_target
        image = Image.new("RGB", (640, 480))
        with patch("vntts.onboarding_ui.show_calibration_overlay") as editor:
            page._capture_finished((None, image), None)

        later = WindowInfo(3, chosen.title, 30)
        next_target = WindowCaptureTarget(later.title)
        next_target.bind_window(later)
        wizard.draft_window = later
        page.pending_capture_target = next_target
        recognize = editor.call_args.kwargs["story_recognizer"]
        recognize(
            image,
            DialogRegion(0.05, 0.1, 0.9, 0.8),
            DialogRegion(0.1, 0.7, 0.8, 0.2),
            Event(),
        )

        preview_options = controller.preview_story_area.call_args.kwargs
        self.assertIs(preview_options["target"], capture_target)
        self.assertTrue(preview_options["read_screen_pages"])

    def test_capture_failure_reports_only_the_current_window(self):
        _, wizard, _, _ = self._open_setup()
        page = wizard.calibration_page
        wizard.draft_settings = wizard.draft_settings.updated(
            capture_mode="window", game_window_title="Game"
        )
        chosen = WindowInfo(2, "Game", 20)
        replacement = WindowInfo(3, "Game", 30)
        target = WindowCaptureTarget(chosen.title)
        target.bind_window(chosen)
        page.capture_target_factory = Mock(return_value=target)
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        with (
            patch(
                "vntts.onboarding_ui.capture_calibration_preview",
                side_effect=WindowNotFoundError("The captured window closed"),
            ),
            patch("vntts.onboarding_ui.show_calibration_overlay") as editor,
        ):
            for selection, message in (
                (replacement, "The selected game changed"),
                (chosen, "The game window is unavailable"),
            ):
                with self.subTest(selection=selection):
                    wizard.draft_window = chosen
                    page.calibrate()
                    page.open_overlay()
                    wizard.draft_window = selection
                    pool.run_next()
                    self.assertIn(message, page.status.text())
                    editor.assert_not_called()

    def test_scrolling_page_mode_uses_live_voice_with_a_prepared_story(self):
        settings = AppSettings(
            story_index="prepared-story.jsonl",
            audio_source_policy="prefer-game-audio",
        )
        self.assertFalse(settings.needs_live_speech)
        self.assertTrue(settings.updated(read_screen_pages=True).needs_live_speech)

    def test_refused_preview_settings_require_a_new_test(self):
        tray, wizard, controller, pool = self._open_setup()
        wizard.select_live_model("qwen-tts")
        page = self._open_test_page(wizard)

        with patch.object(controller, "apply_settings", return_value=False):
            page.button.click()
            pool.run_next()
            self.application.processEvents()

        self.assertFalse(page.successful)
        self.assertFalse(wizard.finish_button.isEnabled())
        self.assertTrue(page.button.isEnabled())
        self.assertFalse(page.error_notice.isHidden())
        self.assertIs(controller.settings, tray.settings)
        controller.prepare_startup.assert_not_called()
        controller.start.assert_not_called()
        controller.test_current_dialog.assert_not_called()

        page.button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(page.successful)
        self.assertEqual(controller.settings.speech_backend, "qwen-tts")

    def test_changed_model_is_loaded_before_retrying_the_preview(self):
        _, wizard, controller, pool = self._open_setup()
        page = self._open_test_page(wizard)
        heard = []

        def read(**_kwargs):
            heard.append(controller.settings.speech_backend)
            return "Ada", "Hello."

        controller.test_current_dialog.side_effect = read
        page.button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(page.successful)
        self.assertTrue(controller.is_ready)

        wizard.show_page(wizard.pages.index(wizard.configuration_page))
        wizard.select_live_model("qwen-tts")
        wizard.show_page(wizard.pages.index(page))
        page.button.click()
        pool.run_next()
        self.application.processEvents()

        self.assertEqual(heard, ["pocket-tts", "qwen-tts"])
        self.assertTrue(page.successful)

    def test_cancelling_before_result_delivery_releases_the_preview_for_retry(self):
        tray, wizard, controller, pool = self._open_setup()
        page = self._open_test_page(wizard)
        page.button.click()
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(pool.run_next).result(timeout=3)
        self.assertTrue(page.running)
        self.assertTrue(controller.is_ready)
        cancelled = controller.test_current_dialog.call_args.kwargs["cancel"]
        self.assertIs(cancelled, tray.reading_setup.cancel_event)
        self.assertFalse(cancelled.is_set())

        page.button.click()
        self.assertTrue(cancelled.is_set())
        self.application.processEvents()
        while pool.tasks:
            pool.run_next()
            self.application.processEvents()

        self.assertFalse(page.running)
        self.assertFalse(page.successful)
        self.assertTrue(page.button.isEnabled())
        self.assertFalse(controller.is_ready)
        self.assertFalse(tray.lifecycle.busy)
        self.assertFalse(tray.lifecycle.ready)

        page.button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(page.successful)

    def test_retry_waits_for_the_previous_runtime_even_with_the_same_model(self):
        tray, wizard, controller, pool = self._open_setup()
        page = self._open_test_page(wizard)
        controller.is_ready = True
        controller.shutdown_requested.set()
        controller.shutdown.side_effect = None
        with patch.object(
            controller.shutdown_complete, "wait", return_value=False
        ) as wait:
            page.button.click()
            pool.run_next()
            self.application.processEvents()
            wait.assert_called_once_with(timeout=5.0)

        self.assertFalse(page.successful)
        self.assertFalse(tray.lifecycle.ready)
        self.assertTrue(page.button.isEnabled())
        controller.apply_settings.assert_not_called()
        controller.prepare_startup.assert_not_called()
        controller.test_current_dialog.assert_not_called()

        controller.is_ready = False
        controller.shutdown_complete.set()
        page.button.click()
        pool.run_next()
        self.application.processEvents()
        self.assertTrue(page.successful)
        self.assertTrue(tray.lifecycle.ready)
        self.assertIs(
            controller.apply_settings.call_args.kwargs["cancellation"],
            tray.reading_setup.cancel_event,
        )

    def test_shutdown_cancels_queued_calibration_capture(self):
        tray, wizard, _, _ = self._open_setup()
        page = wizard.calibration_page
        wizard.show_page(wizard.pages.index(page))
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool

        with (
            patch("vntts.onboarding_ui.capture_calibration_preview") as capture,
            patch("vntts.onboarding_ui.show_calibration_overlay") as overlay,
        ):
            page.calibrate()
            page.open_overlay()
            self.assertTrue(page.capture_runner.active)
            tray.shutdown()
            pool.run_next()
            self.application.processEvents()

        capture.assert_not_called()
        overlay.assert_not_called()
        self.assertIsNone(tray.reading_setup.wizard)

    def test_reopening_setup_keeps_it_hidden_during_screen_calibration(self):
        tray, wizard, _, _ = self._open_setup()
        page = wizard.calibration_page
        wizard.show_page(wizard.pages.index(page))
        pool = ManualThreadPool()
        page.capture_runner.thread_pool = pool
        with patch(
            "vntts.onboarding_ui.capture_calibration_preview",
            return_value=(None, None),
        ):
            self.assertTrue(wizard.isVisible())
            page.calibrate()
            self.assertFalse(wizard.isVisible())

            tray.run_onboarding()

            self.assertIs(tray.reading_setup.wizard, wizard)
            self.assertFalse(wizard.isVisible())
            page.open_overlay()
            pool.run_next()
            self.application.processEvents()

        self.assertTrue(wizard.isVisible())
