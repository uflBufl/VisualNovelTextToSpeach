"""Reading requests overlap model startup with their content preparation."""

import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

from vntts.controller import AppController
from vntts.ocr.regions import DialogRegion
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

                def ocr(stop, *, settings):
                    self.assertIs(settings, requested)
                    entered_ocr.set()
                    self.assertTrue(release.wait(2))

                def apply(settings, **kwargs):
                    self.assertTrue(entered_layout.wait(2))
                    self.assertTrue(entered_ocr.wait(2))
                    self.assertFalse(release.is_set())
                    controller.settings = settings
                    return True

                with (
                    patch.object(controller.ocr, "prepare_scene", side_effect=layout),
                    patch.object(controller.ocr, "prepare_native", side_effect=ocr),
                    patch.object(controller, "apply_settings", side_effect=apply),
                    patch.object(controller, "start", return_value=True),
                ):
                    owner = PlayerSessionOwner(controller)
                    generation = owner.begin()
                    self.assertTrue(owner.start(generation, settings=requested))
                    self.assertFalse(release.is_set())
                    release.set()
                    for future in controller.ocr._futures:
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
            patch.object(controller.ocr, "prepare_scene", side_effect=prepare),
            patch.object(controller.ocr, "prepare_native"),
            patch.object(controller, "start", return_value=True),
        ):
            owner = PlayerSessionOwner(controller)
            generation = owner.begin()
            self.assertTrue(owner.start(generation))
            self.assertTrue(entered.wait(2))
            owner.cancel()
            self.assertTrue(cancelled.wait(2))
            for future in controller.ocr._futures:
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
            patch.object(controller.ocr, "prepare_scene", side_effect=prepare),
            patch.object(controller.ocr, "prepare_native"),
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
            self.assertIsNone(controller.ocr._executor)
            controller.prepare_startup()
            self.assertFalse(controller.shutdown_requested.is_set())

    def test_shutdown_returns_while_scene_files_are_being_verified(self):
        controller = AppController(AppSettings(discover_text_layouts=True))
        entered, release, returned = Event(), Event(), Event()

        def lookup():
            entered.set()
            release.wait(5)
            return "detector", "recognizer"

        def close():
            controller.shutdown()
            returned.set()

        with (
            patch(
                "vntts.reading.ocr_runtime.resolve_story_region",
                return_value=DialogRegion(0, 0, 1, 1),
            ),
            patch(
                "vntts.reading.ocr_runtime.cached_text_detection_models",
                side_effect=lookup,
            ),
            patch.object(controller.ocr, "prepare_native"),
            patch("vntts.reading.ocr_runtime.TextDetectionWorker") as worker,
        ):
            controller.prepare_reading_recognition(
                controller.settings, cancellation=Event()
            )
            self.assertTrue(entered.wait(2))
            closing = Thread(target=close)
            closing.start()
            try:
                self.assertTrue(returned.wait(2))
                self.assertFalse(controller.shutdown_complete.is_set())
                controller.prepare_startup()
                self.assertTrue(controller.shutdown_requested.is_set())
            finally:
                release.set()
                closing.join(2)
            self.assertTrue(controller.shutdown_complete.wait(2))
            worker.assert_not_called()

    def test_settings_refresh_preserves_warmed_detection_worker(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        worker = controller.ocr._scene_worker = Mock()
        controller.ocr.scene_unavailable = True

        controller.runtime_lifecycle._refresh_live_reader_settings()

        self.assertIs(controller.ocr._scene_worker, worker)
        self.assertFalse(controller.ocr.scene_unavailable)
        worker.close.assert_not_called()

    def test_live_reader_reuses_early_ocr_preparation_until_worker_shutdown(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        with patch("vntts.reading.ocr_runtime.probe_native_ocr") as probe:
            controller.ocr.prepare_native(Event())
            controller.ocr.prepare_native(Event())
            probe.assert_called_once()
            controller.shutdown()
            controller.prepare_startup()
            controller.ocr.prepare_native(Event())
            self.assertEqual(probe.call_count, 2)

    def test_native_worker_configuration_precedes_probe_for_requested_language(self):
        controller = AppController(AppSettings(ocr_language="eng"))
        self.addCleanup(controller.shutdown)
        requested = controller.settings.updated(ocr_language="rus")
        calls = []
        with (
            patch(
                "vntts.reading.ocr_runtime.configure_sparse_ocr",
                side_effect=lambda model: calls.append(("configure", model)),
            ),
            patch(
                "vntts.reading.ocr_runtime.probe_native_ocr",
                side_effect=lambda **kwargs: calls.append(
                    ("probe", kwargs["language"])
                ),
            ),
        ):
            controller.ocr.prepare_native(Event(), settings=requested)
        self.assertEqual(calls, [("configure", None), ("probe", "rus")])

    def test_cancelled_model_lookup_cannot_replace_the_active_sparse_model(self):
        controller = AppController(AppSettings(ocr_language="rus"))
        stop = Event()

        def find_model():
            stop.set()
            return Path("models/short-text.onnx")

        with (
            patch(
                "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
                side_effect=find_model,
            ),
            patch("vntts.reading.ocr_runtime.configure_sparse_ocr") as configure,
            patch("vntts.reading.ocr_runtime.probe_native_ocr") as probe,
        ):
            controller.ocr.prepare_native(
                stop, settings=controller.settings.updated(ocr_language="eng")
            )
        configure.assert_not_called()
        probe.assert_not_called()

    def test_cancelled_probe_and_changed_model_both_require_a_fresh_warmup(self):
        controller = AppController(AppSettings(ocr_language="eng"))
        stop = Event()
        with (
            patch("vntts.reading.ocr_runtime.probe_native_ocr") as probe,
            patch("vntts.reading.ocr_runtime.configure_sparse_ocr"),
            patch(
                "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
                return_value=Path("models/short-text.onnx"),
            ),
        ):
            probe.side_effect = lambda **kwargs: stop.set()
            controller.ocr.prepare_native(stop)
            probe.side_effect = None
            controller.ocr.prepare_native(Event())
            self.assertEqual(probe.call_count, 2)
            controller.ocr.configure_native(controller.settings)
            controller.ocr.prepare_native(Event())
            controller.ocr.configure_native(controller.settings)
            controller.ocr.prepare_native(Event())
            self.assertEqual(probe.call_count, 3)

    def test_early_layout_uses_requested_discovery_setting(self):
        controller = AppController(AppSettings(discover_text_layouts=True))
        self.addCleanup(controller.shutdown)
        requested = controller.settings.updated(discover_text_layouts=False)
        with patch.object(controller.ocr, "_worker") as prepare:
            controller.ocr.prepare_scene(Event(), settings=requested)
        prepare.assert_not_called()

    def test_initialization_and_settings_attach_do_not_start_recognition(self):
        controller = AppController(AppSettings())
        self.addCleanup(controller.shutdown)
        with patch.object(controller.ocr, "prepare_scene") as layout:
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
            self.assertIsNone(controller.ocr._executor)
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
