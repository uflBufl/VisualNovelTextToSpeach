"""A cancelled speech startup leaves the reading runtime stopped."""

import unittest
from unittest.mock import Mock, patch

from tests.pocket_model_fixtures import pocket_model_readiness
from vntts.controller import AppController
from vntts.controller_components import RuntimeLifecycleComponent
from vntts.settings import AppSettings
from vntts.voices import CharacterVoiceRegistry


class SpeechStartupCancellationTest(unittest.TestCase):
    def test_cancellation_before_model_construction_skips_the_factory(self):
        for backend_name in ("coqui-xtts", "pocket-tts"):
            with (
                self.subTest(backend=backend_name),
                pocket_model_readiness(False) as ready,
            ):
                factory = Mock()
                assets = Mock()
                controller = AppController(
                    AppSettings(speech_backend=backend_name),
                    tts_factory=factory,
                    pocket_backend_factory=factory,
                    model_asset_manager_factory=Mock(return_value=assets),
                )
                self.addCleanup(controller.shutdown)
                controller.voice_registry_initializer = Mock(
                    return_value=CharacterVoiceRegistry()
                )
                last_step = (
                    assets.configure_environment
                    if backend_name == "coqui-xtts"
                    else ready
                )
                last_step.side_effect = lambda *args: controller.request_shutdown()
                with patch.object(controller.ocr, "open"):
                    self.assertFalse(controller.start())
                last_step.assert_called_once()
                factory.assert_not_called()
                self.assertIsNone(controller.tts)

    def test_cancelled_startup_releases_backend_before_reading_is_ready(self):
        for stage in ("routing", "load", "warm-up"):
            with self.subTest(stage=stage):
                statuses, errors = [], []
                registry = CharacterVoiceRegistry()
                backend = Mock(registry=registry, deferred_startup=True)
                controller = AppController(
                    AppSettings(
                        speech_backend="chatterbox-nano",
                        audio_source_policy="live-tts-only",
                        warm_up_voices=True,
                    ),
                    chatterbox_backend_factory=Mock(return_value=backend),
                    model_asset_manager_factory=Mock(),
                    status_handler=statuses.append,
                    error_handler=errors.append,
                )
                self.addCleanup(controller.shutdown)
                controller.voice_registry_initializer = Mock(return_value=registry)

                def cancel_startup(*args, **kwargs):
                    controller.shutdown_requested.set()
                    return 1 if stage == "warm-up" else None

                with (
                    patch.object(controller.ocr, "open"),
                    patch.object(controller.prepared_audio, "refresh") as refresh,
                    patch.object(
                        RuntimeLifecycleComponent, "_construct_live_runtime"
                    ) as construct_runtime,
                ):
                    operation = {
                        "routing": refresh,
                        "load": backend.load,
                        "warm-up": backend.warm_up,
                    }[stage]
                    operation.side_effect = cancel_startup
                    started = controller.start()

                operation.assert_called_once()
                self.assertFalse(started)
                self.assertFalse(controller.is_ready)
                self.assertFalse(controller.is_live_running)
                construct_runtime.assert_not_called()
                self.assertFalse(any("ready" in status.lower() for status in statuses))
                self.assertEqual(errors, [])
                if stage == "routing":
                    backend.load.assert_not_called()
                if stage != "warm-up":
                    backend.warm_up.assert_not_called()
                backend.shutdown.assert_called_once_with()
                self.assertIsNone(controller.tts)
                self.assertIsNone(controller.voice_router)
                self.assertIsNone(controller.speech_backend)
