"""Reading requests overlap model startup with their content preparation."""

import unittest
from threading import Event
from unittest.mock import Mock, patch

from vntts.controller import AppController
from vntts.player_session import PlayerSessionOwner
from vntts.settings import AppSettings


class ReadingRecognitionStartupTest(unittest.TestCase):
    def test_recognition_overlaps_content_loading_with_requested_settings(self):
        for restart in (False, True):
            with self.subTest(restart=restart):
                previous = AppSettings(ocr_language="eng")
                requested = previous.updated(
                    story_index="requested-story.jsonl",
                    ocr_language="rus",
                    speech_backend="pocket-tts" if restart else previous.speech_backend,
                )
                controller = AppController(previous)
                self.addCleanup(controller.shutdown)
                entered_layout, entered_ocr, release = Event(), Event(), Event()
                self.addCleanup(release.set)

                def layout(stop, *, settings):
                    self.assertIs(settings, requested)
                    entered_layout.set()
                    self.assertTrue(release.wait(2))

                def ocr(stop, *, language):
                    self.assertEqual(language, "rus")
                    entered_ocr.set()
                    self.assertTrue(release.wait(2))

                def apply(settings, **kwargs):
                    self.assertTrue(entered_layout.wait(2))
                    self.assertTrue(entered_ocr.wait(2))
                    self.assertFalse(release.is_set())
                    controller.settings = settings
                    return True

                with (
                    patch.object(
                        controller, "_prepare_live_layout", side_effect=layout
                    ),
                    patch.object(controller, "_prepare_live_ocr", side_effect=ocr),
                    patch.object(controller, "apply_settings", side_effect=apply),
                    patch.object(controller, "start", return_value=True),
                ):
                    owner = PlayerSessionOwner(controller)
                    generation = owner.begin()
                    self.assertTrue(owner.start(generation, settings=requested))
                    self.assertFalse(release.is_set())
                    release.set()
                    for future in controller.recognition_prepare_futures:
                        future.result(timeout=2)
                controller.shutdown()

    def test_completed_start_cancellation_reaches_pending_recognition(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        entered, cancelled = Event(), Event()

        def prepare(stop, **kwargs):
            entered.set()
            self.assertTrue(stop.wait(2))
            cancelled.set()

        with (
            patch.object(controller, "_prepare_live_layout", side_effect=prepare),
            patch.object(controller, "_prepare_live_ocr"),
            patch.object(controller, "start", return_value=True),
        ):
            owner = PlayerSessionOwner(controller)
            generation = owner.begin()
            self.assertTrue(owner.start(generation))
            self.assertTrue(entered.wait(2))
            owner.cancel()
            self.assertTrue(cancelled.wait(2))
            for future in controller.recognition_prepare_futures:
                future.result(timeout=2)

    def test_failed_start_cancels_pending_recognition(self):
        for fails in (False, True):
            with self.subTest(fails=fails):
                controller = Mock(settings=AppSettings())
                controller.start.side_effect = ValueError("startup") if fails else None
                controller.start.return_value = False
                owner = PlayerSessionOwner(controller)
                cancellation = Event()
                generation = owner.begin(cancellation)
                if fails:
                    with self.assertRaisesRegex(ValueError, "startup"):
                        owner.start(generation)
                else:
                    self.assertFalse(owner.start(generation))
                self.assertTrue(cancellation.is_set())
                controller.prepare_reading_recognition.assert_called_once_with(
                    controller.settings, cancellation=cancellation
                )

    def test_shutdown_drains_recognition_before_reopening(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        entered, release = Event(), Event()
        self.addCleanup(release.set)

        def prepare(stop, **kwargs):
            entered.set()
            self.assertTrue(release.wait(2))

        with (
            patch.object(controller, "_prepare_live_layout", side_effect=prepare),
            patch.object(controller, "_prepare_live_ocr"),
        ):
            controller.prepare_reading_recognition(
                controller.settings, cancellation=Event()
            )
            self.assertTrue(entered.wait(2))
            controller.shutdown()
            self.assertFalse(controller.shutdown_complete.is_set())
            controller.prepare_startup()
            self.assertTrue(controller.shutdown_requested.is_set())
            release.set()
            self.assertTrue(controller.shutdown_complete.wait(2))
            self.assertIsNone(controller.recognition_prepare_executor)
            controller.prepare_startup()
            self.assertFalse(controller.shutdown_requested.is_set())

    def test_settings_refresh_preserves_warmed_detection_worker(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        worker = controller.caption_discovery = Mock()
        controller.caption_discovery_unavailable = True

        controller.runtime_lifecycle._refresh_live_reader_settings()

        self.assertIs(controller.caption_discovery, worker)
        self.assertFalse(controller.caption_discovery_unavailable)
        worker.close.assert_not_called()

    def test_live_reader_reuses_early_ocr_preparation_until_worker_shutdown(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        with patch("vntts.controller.probe_native_ocr") as probe:
            controller._prepare_live_ocr(Event())
            controller._prepare_live_ocr(Event())
            probe.assert_called_once()
            controller.shutdown()
            controller.prepare_startup()
            controller._prepare_live_ocr(Event())
            self.assertEqual(probe.call_count, 2)

    def test_native_worker_configuration_precedes_probe_for_requested_language(self):
        controller = AppController(AppSettings(ocr_language="eng"))
        self.addCleanup(controller.shutdown)
        requested = controller.settings.updated(ocr_language="rus")
        calls = []
        with (
            patch(
                "vntts.controller_components.configure_sparse_ocr",
                side_effect=lambda model: calls.append(("configure", model)),
            ),
            patch(
                "vntts.controller.probe_native_ocr",
                side_effect=lambda **kwargs: calls.append(
                    ("probe", kwargs["language"])
                ),
            ),
        ):
            controller.runtime_lifecycle._prepare_reading_ocr(requested, Event())
        self.assertEqual(calls, [("configure", None), ("probe", "rus")])

    def test_early_layout_uses_requested_discovery_setting(self):
        controller = AppController(AppSettings(discover_text_layouts=True))
        self.addCleanup(controller.shutdown)
        requested = controller.settings.updated(discover_text_layouts=False)
        with patch.object(controller, "_prepare_caption_discovery") as prepare:
            controller._prepare_live_layout(Event(), settings=requested)
        prepare.assert_not_called()

    def test_initialization_and_settings_attach_do_not_start_recognition(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        with patch.object(controller, "_prepare_live_layout") as layout:
            controller.prepare_startup()
            owner = PlayerSessionOwner(controller)
            controller.live_reader = Mock(is_running=False)
            generation = owner.begin(preserve_runtime=True)
            with patch.object(controller, "apply_settings", return_value=True):
                self.assertTrue(
                    owner.start(
                        generation, settings=controller.settings, reuse_runtime=True
                    )
                )
            self.assertIsNone(controller.recognition_prepare_executor)
            layout.assert_not_called()

    def test_cold_controller_cannot_reuse_a_matching_configuration(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        owner = PlayerSessionOwner(controller)
        self.assertFalse(owner.can_reuse_runtime(controller.settings))

    def test_warm_settings_do_not_cancel_the_idle_fallback_or_restart_live(self):
        for was_live in (False, True):
            with self.subTest(was_live=was_live):
                controller = AppController(AppSettings(capture_mode="screen"))
                self.addCleanup(controller.shutdown)
                controller.live_reader = Mock(is_running=was_live)
                controller.tts = Mock(startup_pending=True)
                backend = controller.speech_backend = Mock()
                owner = PlayerSessionOwner(controller)
                generation = owner.begin(preserve_runtime=True)
                with (
                    patch.object(type(controller.live_session), "toggle") as resume,
                    patch.object(
                        type(controller.reading_content), "cancel_pending"
                    ) as cancel_pending,
                ):
                    self.assertTrue(
                        owner.start(
                            generation, settings=controller.settings, reuse_runtime=True
                        )
                    )
                cancel_pending.assert_called()
                if was_live:
                    backend.set_live_mode_active.assert_called_once_with(False)
                else:
                    backend.set_live_mode_active.assert_not_called()
                resume.assert_not_called()
