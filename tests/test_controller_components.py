import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from tests.reading.test_shutdown import create_reader
from vntts.audio.observer import observe_playback_start, playback_started_context
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowGeometry, WindowInfo, WindowNotFoundError
from vntts.controller import AppController
from vntts.controller_components import RuntimeLifecycleComponent
from vntts.game_audio_decoder import DecoderSetupCancelled
from vntts.games.reverse1999.voices import LiveGameVoiceReferences
from vntts.reading.ocr_runtime import ReadingOCR
from vntts.settings import AppSettings
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.voices import CharacterVoiceRegistry


class ControllerComponentsTest(unittest.TestCase):
    def test_start_identifies_screenshot_directory_as_saved_diagnostics(self):
        for warm_up in (False, True):
            with self.subTest(warm_up=warm_up):
                statuses = []
                directory = Path("internal-captures").resolve()
                controller = SimpleNamespace(
                    settings=AppSettings(warm_up_voices=warm_up),
                    shutdown_requested=Event(),
                    is_ready=False,
                    status_handler=statuses.append,
                    speech_startup=Mock(),
                )
                controller.ocr = ReadingOCR(controller)
                lifecycle = RuntimeLifecycleComponent(controller)

                def ready():
                    if warm_up:
                        statuses.append("Speech model and voices ready")
                    return True

                with (
                    patch("vntts.reading.ocr_runtime.open_ocr_worker"),
                    patch.object(controller.speech_startup, "start", side_effect=ready),
                    patch.object(
                        RuntimeLifecycleComponent,
                        "_construct_live_runtime",
                        return_value=directory,
                    ),
                    self.assertLogs(
                        "vntts.controller_components", level="INFO"
                    ) as logs,
                ):
                    self.assertTrue(lifecycle.start())
                self.assertEqual(
                    statuses[-1],
                    "Speech model and voices ready"
                    if warm_up
                    else "Reading is ready; voice warm-up skipped",
                )
                self.assertFalse(any(str(directory) in status for status in statuses))
                self.assertIn(
                    f"Screenshot directory for saved diagnostics: {directory}",
                    "\n".join(logs.output),
                )

    def test_start_preserves_native_moss_install_required_for_the_models_dialog(self):
        error = MossCppInstallRequired(4096, 8192, 16384)
        errors = []
        controller = AppController(
            AppSettings(speech_backend="moss-tts"),
            moss_backend_factory=Mock(side_effect=error),
            model_asset_manager_factory=Mock(),
            error_handler=errors.append,
        )
        self.addCleanup(controller.shutdown)
        controller.voice_registry_initializer = Mock(
            return_value=CharacterVoiceRegistry()
        )
        with patch("vntts.reading.ocr_runtime.open_ocr_worker"):
            self.assertFalse(controller.start())
        self.assertEqual(errors, [error])

    def test_screen_runtime_captures_without_focus_and_never_auto_advances(self):
        factory = Mock()
        controller = AppController(
            AppSettings(capture_mode="screen", auto_advance_enabled=True),
        )
        controller.live_reader_factory = factory
        controller.thread_pool_executor_factory = Mock()
        lifecycle = RuntimeLifecycleComponent(controller)
        with (
            patch.object(controller.ocr, "configure_native"),
            patch.object(
                controller,
                "_is_game_focused",
                side_effect=AssertionError("Window focus"),
            ),
        ):
            lifecycle._construct_live_runtime()
            self.assertTrue(factory.call_args.kwargs["focus_probe"]())
        self.assertIsNone(factory.call_args.kwargs["auto_advance"])
        self.assertFalse(controller._is_game_focused())
        self.assertFalse(controller._auto_advance_dialog())
        controller.settings = controller.settings.updated(capture_mode="window")
        with patch.object(controller, "_is_game_focused", return_value=False) as focus:
            self.assertFalse(factory.call_args.kwargs["focus_probe"]())
        focus.assert_called_once_with()

    def test_explicit_window_binding_survives_runtime_reconfiguration_until_reselected(
        self,
    ):
        selected = WindowInfo(100, "Game", 42)
        backend = Mock()
        backend.get_window.return_value = selected
        backend.get_client_geometry.return_value = WindowGeometry(0, 0, 1280, 720)
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        self.addCleanup(controller.shutdown)
        controller.select_game_window(selected)
        controller.apply_settings(controller.settings)
        bound = controller.capture_target
        self.assertEqual(bound.get_geometry().width, 1280)
        controller.apply_settings(controller.settings.updated(output_volume_percent=25))
        self.assertIs(controller.capture_target, bound)
        self.assertIs(controller.window_capture_target("Game"), bound)
        controller.shutdown()
        controller.apply_settings(
            controller.settings.updated(live_sequence_mode="audio-manual")
        )
        self.assertIs(controller.capture_target, bound)
        replacement = WindowInfo(200, "Game", 84)
        backend.get_window.return_value = replacement
        controller.select_game_window(replacement)
        controller.apply_settings(controller.settings)
        self.assertIsNot(controller.capture_target, bound)
        self.assertEqual(controller.capture_target.get_geometry().width, 1280)
        backend.get_client_geometry.assert_called_with(replacement.handle)
        controller.apply_settings(controller.settings.updated(capture_mode="screen"))
        self.assertIsNone(controller.selected_game_window)

    def test_committing_setup_rebinds_the_target_already_used_by_the_reader(self):
        first, second = (WindowInfo(handle, "Game", 42) for handle in (10, 20))
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, Mock()),
        )
        self.addCleanup(controller.shutdown)
        reader_target = controller.capture_target
        reader_target.bind_window(first)
        controller.select_game_window(second, bind_current=True)

        self.assertIs(controller.window_capture_target("Game"), reader_target)
        self.assertEqual(reader_target.selected_window, second)

    def test_explicit_retry_refreshes_runtime_and_cached_binding_after_reopen(self):
        for explicit_selection in (False, True):
            with self.subTest(explicit_selection=explicit_selection):
                title = "Game" if explicit_selection else "Game - Story"
                original = WindowInfo(100, title, 42)
                reopened = WindowInfo(200, title, 84)
                backend = Mock()
                backend.list_windows.return_value = [original]
                backend.get_window.return_value = original
                backend.get_client_geometry.return_value = WindowGeometry(
                    0, 0, 1280, 720
                )
                controller = AppController(
                    AppSettings(capture_mode="window", game_window_title="Game"),
                    capture_target_factory=lambda title: WindowCaptureTarget(
                        title, backend
                    ),
                )
                self.addCleanup(controller.shutdown)
                if explicit_selection:
                    controller.select_game_window(original)
                controller.check_reading_window("Game")
                runtime_target = controller.capture_target
                backend.get_window.side_effect = lambda handle: (
                    reopened if handle == reopened.handle else None
                )
                backend.list_windows.return_value = [reopened]

                with (
                    patch.object(controller, "live_reader", Mock(is_running=True)),
                    self.assertRaises(WindowNotFoundError),
                ):
                    controller.check_reading_window("Game", retry=True)
                with self.assertRaises(WindowNotFoundError):
                    controller.check_reading_window("Game")
                controller.check_reading_window("Game", retry=True)

                self.assertIs(controller.capture_target, runtime_target)
                self.assertEqual(controller.selected_game_window, reopened)
                self.assertIs(controller.window_capture_target("Game"), runtime_target)
                self.assertIs(controller._create_capture_target(), runtime_target)
                controller.capture_target.get_geometry()
                backend.get_client_geometry.assert_called_with(reopened.handle)

    def test_explicit_start_honors_reselection_before_runtime_settings_are_applied(
        self,
    ):
        selected = WindowInfo(200, "Game", 84)
        backend = Mock()
        backend.get_window.return_value = selected
        controller = AppController(
            AppSettings(capture_mode="window", game_window_title="Game"),
            capture_target_factory=lambda title: WindowCaptureTarget(title, backend),
        )
        self.addCleanup(controller.shutdown)
        previous = controller.capture_target
        controller.select_game_window(selected)

        with patch.object(previous, "close") as close:
            controller.check_reading_window("Game")

        close.assert_called_once_with()
        self.assertEqual(controller.capture_target.selected_window, selected)
        self.assertIs(
            controller.window_capture_target("Game"), controller.capture_target
        )

    def test_history_replay_carries_actual_start_observer_into_speech_executor(self):
        controller = AppController(AppSettings())
        controller.voice_router = Mock()
        controller.live_reader = Mock(is_running=False)
        observed = Mock()
        controller._speak_with_live_backend = lambda *_args: (
            playback_started_context.get()()
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            controller.speech_executor = executor
            with observe_playback_start(observed):
                controller.preview_voice("Marcus", "Hello.").result()
        observed.assert_called_once_with()

    def test_live_dispatch_requires_typed_outcome_from_dynamic_backend(self):
        class Backend:
            def __init__(self, outcome):
                self.outcome = outcome

            def play_prepared(self, _prepared, *, playback_guard):
                self.guard = playback_guard
                return self.outcome

        controller = AppController(AppSettings())
        reader, chunk = Mock(), Mock()
        prepared = PreparedPlayback(object(), None, None, None, "test")
        for outcome in (None, True, "completed", object()):
            with self.subTest(outcome=outcome):
                controller.speech_backend = Backend(outcome)
                with self.assertRaisesRegex(TypeError, "typed playback"):
                    controller.dialogue_playback.dispatch(reader, chunk, prepared)
        for status in PlaybackStatus:
            with self.subTest(status=status):
                outcome = PlaybackOutcome(status, 10.0)
                backend = Backend(outcome)
                controller.speech_backend = backend
                self.assertIs(
                    controller.dialogue_playback.dispatch(reader, chunk, prepared),
                    outcome,
                )
                backend.guard()
                reader.playback.is_allowed.assert_called_with(chunk)
                reader.playback.wait_until_playable.assert_not_called()

    def test_interruption_uses_the_playback_backend_before_the_synthesis_engine(self):
        controller = AppController(AppSettings())
        controller.tts = Mock()
        controller.speech_backend = Mock()
        controller.speech_backend.stop.return_value = True

        self.assertTrue(controller._interrupt_speech())
        controller.speech_backend.stop.assert_called_once_with()
        controller.tts.stop.assert_not_called()
        controller.speech_backend = object()
        controller.tts.stop.return_value = False
        self.assertFalse(controller._interrupt_speech())
        controller.tts.stop.assert_called_once_with()

    def test_shutdown_request_wakes_unfocused_capture_and_ocr_before_source_close(self):
        controller = AppController(AppSettings())
        unfocused, preparing = Event(), Event()
        with ThreadPoolExecutor(max_workers=2) as pool:
            reader = controller.live_reader = create_reader(
                pool,
                shutdown_requested=controller.shutdown_requested,
                prepare_ocr=lambda _: preparing.set(),
                focus_probe=lambda: False,
                capture_state_changed=lambda *_: unfocused.set(),
                adaptive_options={"unfocused_interval": 60},
            )
            stopped_at_close = []
            try:
                self.assertTrue(reader.start())
                self.assertTrue(preparing.wait(1))
                self.assertTrue(unfocused.wait(1))
                with patch.object(
                    controller,
                    "_close_capture_source",
                    side_effect=lambda: stopped_at_close.append(
                        reader.stop_event.is_set()
                    ),
                ):
                    controller.request_shutdown()
                self.assertEqual(stopped_at_close, [True])
                reader.wait(timeout_seconds=1)
                self.assertFalse(reader.is_running)
                self.assertFalse(reader.shutdown_started)
                self.assertFalse(reader.emergency_stopped)
                reader.report_error.assert_not_called()
            finally:
                reader.stop()

    def test_read_once_after_emergency_uses_fresh_voice_cancellation(self):
        controller = AppController(AppSettings())
        harness = AutoAdvanceFakeFrameHarness()
        reader = harness.reader
        controller.live_reader = reader
        reader.prepare_chunk = controller.audio_routing.prepare_chunk
        voice = LiveGameVoiceReferences(Mock())
        voice._resolved["alice"] = None
        line = SimpleNamespace(speaker="Alice", text="Hello", line_id="line")
        controller.prepared_audio = Mock(
            active=True,
            snapshot=SimpleNamespace(
                catalogs=[
                    SimpleNamespace(
                        game_id="reverse1999",
                        store=SimpleNamespace(line_for_id=lambda _: line),
                        live_voice_references=voice,
                    )
                ]
            ),
        )
        controller.dialogue_matcher = Mock(current_match=None)
        controller.dialogue_matcher.resolve_complete_among.return_value = (
            line,
            "exact",
        )
        backend = Mock()
        backend.name = "pocket-tts"
        backend.registry = CharacterVoiceRegistry()
        backend.prepare_route = None
        backend.prepare_playback.return_value = PreparedPlayback(
            object(), None, None, None, "test"
        )
        controller.speech_backend = backend
        controller.schedule_dialog_read = Mock(
            side_effect=lambda: controller._enqueue_dialog("Alice", "Hello"),
            is_running=False,
        )
        reader.emergency_stop()
        old_stop = reader.stop_event
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_ready",
                return_value=True,
            ),
            patch.object(
                controller.recognition, "canonical_character", return_value="Alice"
            ),
            patch.object(
                controller.recognition, "resolve_early_dialogue", return_value=None
            ),
            patch.object(
                controller, "_dialog_observed", return_value=("Alice", "Hello")
            ),
            patch.object(controller, "_offer_unknown_speaker_mapping"),
        ):
            self.assertTrue(controller.read_once())
            harness.speech_executor.run_next().result()
            backend.prepare_playback.assert_called_once_with("Alice", "Hello")
            harness.playback_executor.run_next().result()
            self.assertTrue(controller.repeat_last_speech())
            harness.speech_executor.run_next().result()
            self.assertEqual(backend.prepare_playback.call_count, 2)
            reader.emergency_stop()
            voice._resolved.clear()
            with patch.object(
                voice, "_prepare", side_effect=lambda *_: reader.emergency_stop()
            ):
                self.assertTrue(controller.read_once())
                harness.speech_executor.run_next().result()
        self.assertTrue(old_stop.is_set())
        self.assertIsInstance(harness.errors[-1], DecoderSetupCancelled)
        self.assertEqual(backend.prepare_playback.call_count, 2)


class ReadingOCRTest(unittest.TestCase):
    def test_only_installed_english_sparse_model_is_enabled(self):
        controller = SimpleNamespace(
            settings=AppSettings(ocr_language="eng"),
            model_assets=Mock(),
            status_handler=Mock(),
            error_handler=Mock(),
            shutdown_requested=Event(),
        )
        ocr = ReadingOCR(controller)
        model = Path("models/short-text.onnx")
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
                return_value=model,
            ) as prepare,
            patch("vntts.reading.ocr_runtime.configure_sparse_ocr") as configure,
        ):
            ocr.configure_native(controller.settings)
            prepare.assert_called_once_with()
            self.assertEqual(configure.call_args.args, (model,))
            prepare.reset_mock()
            configure.reset_mock()
            controller.settings = controller.settings.updated(ocr_language="rus")
            ocr.configure_native(controller.settings)
            prepare.assert_not_called()
            configure.assert_called_once_with(None)

    def test_missing_optional_sparse_model_does_not_interrupt_reading(self):
        controller = SimpleNamespace(
            settings=AppSettings(),
            model_assets=Mock(),
            status_handler=Mock(),
            error_handler=Mock(),
            shutdown_requested=Event(),
        )
        ocr = ReadingOCR(controller)
        with (
            patch(
                "vntts.reading.ocr_runtime.cached_sparse_ocr_model",
                side_effect=OSError("offline"),
            ),
            patch("vntts.reading.ocr_runtime.configure_sparse_ocr") as configure,
        ):
            ocr.configure_native(controller.settings)
            configure.assert_called_with(None)
            controller.error_handler.assert_not_called()
            controller.status_handler.assert_not_called()


if __name__ == "__main__":
    unittest.main()
