"""Reading settings, one-shot admission and controls on already loaded speech engines."""

import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from tests.audio.output_fixtures import FakeAudioOutput
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.controller import AppController
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.ocr.regions import DialogRegion
from vntts.reading.areas import CaptureCalibration
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.settings import AppSettings
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.voices import CharacterVoiceRegistry, CharacterVoiceRouter


class ReadingRuntimeSettingsTest(unittest.TestCase):
    def test_reverse_scene_detection_can_take_priority_over_dialogue(self):
        settings = AppSettings(
            capture_mode="window",
            game_window_title=" reverse: 1999 ",
            discover_text_layouts=True,
            detect_anecdotes=True,
            read_map_content=False,
        )
        controller = AppController(settings)
        controller.capture_executor = Mock()
        controller.voice_router = Mock()
        controller.capture.calibration = Mock()
        controller.dialog_read_scheduler_factory = Mock()
        for overrides, prefer_dialogue in (
            ({}, False),
            ({"detect_anecdotes": False, "read_map_content": True}, False),
            ({"detect_anecdotes": False}, True),
            ({"discover_text_layouts": False}, True),
            ({"capture_mode": "screen"}, True),
            ({"game_window_title": "Reverse: 1999 launcher"}, True),
        ):
            with self.subTest(overrides=overrides):
                controller.settings = settings.updated(**overrides)
                controller.capture.calibration.return_value = CaptureCalibration(
                    (
                        controller.settings.capture_mode,
                        controller.settings.game_window_title,
                    ),
                    DialogRegion(0, 0.7, 1, 0.3),
                    None,
                    DialogRegion(0, 0, 1, 1),
                )
                self.assertTrue(controller.runtime_settings.configure_one_shot())
                prepare = controller.dialog_read_scheduler_factory.call_args.args[1]
                read = prepare(Event())
                self.assertEqual(read.prefer_dialogue, prefer_dialogue)
                self.assertEqual(
                    read.frame_selector is not None,
                    controller.settings.discover_text_layouts,
                )

    def test_startup_and_settings_refresh_wire_current_dialog_read_inputs(self):
        backend = Mock()
        reader = Mock(is_running=False)
        scheduler_factory = Mock()
        self.enterContext(
            patch(
                "vntts.reading.capture.resolve_capture_calibration",
                return_value=CaptureCalibration(
                    ("screen", None),
                    DialogRegion(0, 0.7, 1, 0.3),
                    None,
                    DialogRegion(0, 0, 1, 1),
                ),
            )
        )
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
                return_value=Path("models/short-text.onnx"),
            ),
            patch(
                "vntts.controller.initialize_voice_registry",
                return_value=CharacterVoiceRegistry(),
            ),
            patch("vntts.controller.ThreadPoolExecutor", return_value=Mock()),
            patch("vntts.controller.LiveDialogReader", return_value=reader),
            patch("vntts.controller.DialogReadScheduler", scheduler_factory),
        ):
            controller = AppController(
                AppSettings(speech_backend="pocket-tts", warm_up_voices=False),
                pocket_backend_factory=Mock(return_value=backend),
                model_asset_manager_factory=Mock(),
            )
            self.addCleanup(controller.shutdown)
            self.assertTrue(controller.start())
            initial_capture_target = controller.capture_target
            initial_settings = controller.settings
            self.assertEqual(scheduler_factory.call_count, 1)
            initial_read = scheduler_factory.call_args.args[1](Event())
            self.assertTrue(
                controller.apply_settings(
                    controller.settings.updated(
                        screenshot_directory="new-screenshots",
                        ocr_language="rus",
                        ocr_minimum_confidence=80,
                    )
                )
            )

        scheduler_factory.assert_called_once()
        self.assertIsNot(initial_capture_target, controller.capture_target)
        binding = scheduler_factory.call_args
        refreshed_read = binding.args[1](Event())
        self.assertIs(binding.args[0], controller.capture_executor)
        self.assertIs(initial_read.voice_router, refreshed_read.voice_router)
        self.assertIs(initial_read.capture_target, initial_capture_target)
        self.assertIs(
            initial_read.frame_selector.keywords["request"].settings, initial_settings
        )
        self.assertEqual(initial_read.minimum_confidence, 60)
        self.assertEqual(initial_read.ocr_language, "eng")
        self.assertEqual(refreshed_read.screenshot_directory, Path("new-screenshots"))
        self.assertIs(refreshed_read.capture_target, controller.capture_target)
        self.assertIs(
            refreshed_read.frame_selector.keywords["request"].settings,
            controller.settings,
        )
        self.assertEqual(refreshed_read.minimum_confidence, 80)
        self.assertEqual(refreshed_read.ocr_language, "rus")
        self.assertIs(
            refreshed_read.correction_dictionary, controller.correction_dictionary
        )
        self.assertIs(
            refreshed_read.uncertain_frame_recorder, controller.uncertain_frame_recorder
        )
        self.assertEqual(
            refreshed_read.diagnostic_handler, controller.diagnostics.publish
        )
        self.assertEqual(refreshed_read.voice_resolver, controller._resolve_voice_label)
        self.assertTrue(refreshed_read.prefer_dialogue)
        self.assertEqual(
            binding.kwargs,
            {
                "live_reader": reader,
                "error_handler": controller.error_handler,
                "shutdown_requested": controller.shutdown_requested,
            },
        )

    def test_one_shot_uses_the_rebound_window_and_rejects_late_delivery_from_it(self):
        controller = AppController(
            AppSettings(
                capture_mode="window",
                game_window_title="Game",
                live_sequence_mode="off",
            ),
        )
        controller.voice_router = Mock()
        controller.live_reader = Mock(is_running=False)
        controller.capture_executor = Mock()
        controller.dialogues.enqueue = Mock()
        initial = WindowCaptureTarget("Game")
        initial.bind_window(WindowInfo(11, "Game", 42))
        controller.capture_target = initial
        controller.runtime_settings.configure_one_shot()
        schedule = controller.schedule_dialog_read

        selected = WindowInfo(12, "Game", 42)
        controller.select_game_window(selected)
        with patch.object(WindowCaptureTarget, "get_geometry"):
            controller.check_reading_window("Game")
        self.assertIsNot(controller.capture_target, initial)
        self.assertTrue(schedule())
        read = controller.capture_executor.submit.call_args.args[1]
        self.assertIs(read.capture_target, controller.capture_target)
        self.assertEqual(read.capture_target.selected_window, selected)

        self.assertTrue(controller.set_auto_advance_enabled(True))
        self.assertFalse(read.cancelled())
        controller.select_game_window(WindowInfo(13, "Game", 42), bind_current=True)
        self.assertTrue(read.cancelled())
        read.deliver("Name", "Late result")
        controller.dialogues.enqueue.assert_not_called()

    def test_one_shot_cannot_enter_while_the_capture_source_is_being_reconfigured(self):
        controller = AppController(AppSettings(capture_mode="screen"))
        controller.voice_router = Mock()
        controller.live_reader = Mock(is_running=False)
        controller.capture_executor = Mock()
        controller.runtime_settings.configure_one_shot()
        schedule = controller.schedule_dialog_read

        def rebind():
            self.assertFalse(schedule())
            controller.capture_executor.submit.assert_not_called()
            return WindowCaptureTarget("Game")

        with patch.object(
            controller.capture, "create_target", side_effect=rebind
        ) as bind:
            self.assertTrue(
                controller.apply_settings(
                    controller.settings.updated(
                        capture_mode="window", game_window_title="Game"
                    )
                )
            )
        bind.assert_called_once_with()
        self.assertIs(controller.schedule_dialog_read, schedule)
        self.assertTrue(schedule())
        read = controller.capture_executor.submit.call_args.args[1]
        self.assertIs(read.capture_target, controller.capture_target)
        self.assertFalse(read.cancelled())

    def test_correction_refresh_updates_next_read_without_replacing_pending_read(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corrections.json"
            store = OCRCorrectionStore(path)
            store.upsert_entries({"Mareus": "Marcus"})
            controller = AppController(
                AppSettings(active_profile_id="game"), correction_store=store
            )
            self.addCleanup(controller.shutdown)
            controller.voice_router = Mock()
            controller.live_reader = Mock(is_running=False)
            controller.capture_executor = executor = Mock()
            first_read, second_read = Future(), Future()
            executor.submit.side_effect = [first_read, second_read]
            controller.runtime_settings.configure_one_shot()
            schedule = controller.schedule_dialog_read
            self.assertTrue(schedule())
            pending = executor.submit.call_args.args[1]

            external = OCRCorrectionStore.load(path)
            external.upsert_entries({"Mareus": "Profile Marcus"}, "game")
            controller.refresh_corrections()

            self.assertIs(controller.schedule_dialog_read, schedule)
            self.assertEqual(
                pending.correction_dictionary.correct_text("Mareus")[0], "Marcus"
            )
            self.assertFalse(schedule())
            self.assertEqual(executor.submit.call_count, 1)
            first_read.set_result(None)
            self.assertTrue(schedule())
            current = executor.submit.call_args.args[1]
            self.assertEqual(
                current.correction_dictionary.correct_text("Mareus")[0],
                "Profile Marcus",
            )
            second_read.set_result(None)

    def test_audio_settings_update_each_owner_once(self):
        for route in (
            "tts-only",
            "live",
            "generated-live",
            "xtts",
            "generated-xtts",
            "distinct",
        ):
            with self.subTest(route=route):
                controller = AppController(
                    AppSettings(
                        output_volume_percent=35,
                        speech_rate_percent=125,
                        tts_profile="fast",
                    )
                )
                tts = Mock()
                if route == "tts-only":
                    backend = None
                elif route.endswith("live"):
                    backend = tts
                elif route.endswith("xtts"):
                    backend = XTTSVoiceRouterBackend(CharacterVoiceRouter(tts))
                else:
                    backend = Mock()
                controller.tts = tts
                controller.speech_backend = backend
                if route.startswith("generated"):
                    controller.speech_backend = GeneratedAudioFallbackBackend(
                        backend,
                        None,
                        controller.dialogue_matcher,
                        audio_output=FakeAudioOutput(),
                        audio_source_policy="prefer-game-audio",
                    )
                with patch.object(controller.audio_routing, "configure_backend"):
                    controller.apply_settings(controller.settings)
                if route.endswith("live"):
                    tts.set_generation_profile.assert_called_once_with("fast")
                tts.set_volume.assert_called_once_with(0.35)
                tts.set_speed.assert_called_once_with(1.25)
                if route == "distinct":
                    backend.set_volume.assert_called_once_with(0.35)
                    backend.set_speed.assert_called_once_with(1.25)
                    backend.set_generation_profile.assert_called_once_with("fast")
                if route.startswith("generated"):
                    self.assertEqual(
                        controller.speech_backend.playback_owner.volume, 0.35
                    )
                    self.assertEqual(controller.speech_backend.speed, 1.25)
