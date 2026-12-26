import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.audio.output_fixtures import FakeAudioOutput
from tests.reading.test_live import AutoAdvanceFakeFrameHarness
from tests.reading.test_shutdown import create_reader
from vntts.audio.observer import observe_playback_start, playback_started_context
from vntts.audio.playback import PlaybackOutcome, PlaybackStatus, PreparedPlayback
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowGeometry, WindowInfo, WindowNotFoundError
from vntts.controller import AppController
from vntts.controller_components import (
    LiveSessionComponent,
    RuntimeLifecycleComponent,
)
from vntts.game_audio_decoder import DecoderSetupCancelled
from vntts.games.reverse1999.voices import LiveGameVoiceReferences
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.ocr.regions import DialogRegion
from vntts.reading.announcements import ReadingSpeakerAnnouncements
from vntts.reading.areas import CaptureCalibration
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routing import ReadingAudioRouting
from vntts.reading.dialogue import ChapterDialogue, ChapterMatch
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.ocr_runtime import ReadingOCR
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.speech.backends.moss.cpp_installation import MossCppInstallRequired
from vntts.voices import CharacterVoice, CharacterVoiceRegistry, CharacterVoiceRouter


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
                )
                controller.ocr = ReadingOCR(controller)
                lifecycle = RuntimeLifecycleComponent(controller)

                def ready(_use_xtts):
                    if warm_up:
                        statuses.append("Speech model and voices ready")
                    return True

                with (
                    patch("vntts.reading.ocr_runtime.open_ocr_worker"),
                    patch.object(
                        RuntimeLifecycleComponent,
                        "_initialize_backend",
                        return_value=True,
                    ),
                    patch.object(
                        RuntimeLifecycleComponent,
                        "_initialize_voice_routing",
                        side_effect=ready,
                    ),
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

    def test_restoring_paused_reading_keeps_the_current_story_position(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        reader.workers.ocr_executor.submit.return_value = Future()
        reader.workers.capture_executor.submit.return_value = Future()
        controller.navigation.cursor = Mock()
        controller.speech_backend = Mock()
        with patch.object(controller.navigation, "publish_status"):
            self.assertTrue(controller.resume_paused_live())

        self.assertTrue(reader.paused)
        self.assertTrue(reader.is_running)
        controller.navigation.cursor.reset.assert_not_called()
        controller.speech_backend.set_live_mode_active.assert_called_once_with(True)

    def test_restoring_paused_ocr_reading_keeps_the_visible_dialogue_mode(self):
        controller = AppController(AppSettings())
        reader = Mock()
        controller.live_reader = reader

        def start(*, paused, prepare):
            self.assertTrue(paused)
            self.assertTrue(prepare(Event()))
            self.assertTrue(controller.allow_unscoped_live_reading)
            return reader.is_running

        reader.start.side_effect = start
        for running in (True, False):
            with self.subTest(running=running):
                reader.is_running = running
                self.assertEqual(controller.start_live_from_ocr(paused=True), running)
                self.assertEqual(controller.allow_unscoped_live_reading, running)

    def test_keyboard_resume_waits_for_available_output(self):
        for available in (False, True):
            with self.subTest(available=available):
                controller = AppController(AppSettings())
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                reader.toggle_pause()
                controller.status_handler = Mock()
                with patch(
                    "vntts.controller_components.system_output_available",
                    return_value=available,
                ) as probe:
                    self.assertEqual(controller.toggle_speech_pause(), not available)
                probe.assert_called_once_with()
                self.assertEqual(reader.playback_pause.is_paused(), not available)
                self.assertFalse(reader.speech.accepted)

    def test_ordinary_pause_does_not_check_output_availability(self):
        controller = AppController(AppSettings())
        controller.live_reader = Mock()
        controller.live_reader.runtime_control_snapshot.return_value = {
            "output_interrupted": False
        }
        with patch("vntts.controller_components.system_output_available") as available:
            controller.toggle_speech_pause()
        available.assert_not_called()

    def test_interrupted_repeat_hotkey_uses_guarded_resume_without_a_duplicate(self):
        for available in (False, True):
            with self.subTest(available=available):
                controller = AppController(AppSettings())
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                chunk = SpeechChunk(0, "Ada", "Interrupted.")
                reader.playback.last_dispatched = chunk
                self.assertTrue(reader.mark_output_interrupted(chunk))
                controller.status_handler = Mock()
                with patch(
                    "vntts.controller_components.system_output_available",
                    return_value=available,
                ) as probe:
                    self.assertEqual(controller.repeat_last_speech(), available)
                probe.assert_called_once_with()
                self.assertEqual(reader.paused, not available)
                if available:
                    (replay,) = reader.speech.accepted.values()
                    self.assertTrue(replay.explicit_replay)
                    self.assertEqual(replay.resumed_part, chunk.dialogue_part)
                else:
                    self.assertFalse(reader.speech.accepted)

    def test_output_probe_cannot_resume_a_stopped_or_replaced_interruption(self):
        for change in ("stop", "replace"):
            for action in ("toggle_speech_pause", "repeat_last_speech"):
                with self.subTest(change=change, action=action):
                    controller = AppController(AppSettings())
                    reader = controller.live_reader = (
                        AutoAdvanceFakeFrameHarness().reader
                    )
                    self.assertTrue(
                        reader.mark_output_interrupted(SpeechChunk(0, "Ada", "Old."))
                    )
                    controller.status_handler = Mock()

                    def check_output():
                        self.assertFalse(reader.state_lock._is_owned())
                        if change == "stop":
                            reader.emergency_stop()
                        else:
                            self.assertTrue(
                                reader.mark_output_interrupted(
                                    SpeechChunk(0, "Ada", "New.")
                                )
                            )
                        return True

                    with patch(
                        "vntts.controller_components.system_output_available",
                        side_effect=check_output,
                    ) as probe:
                        result = getattr(controller, action)()
                    probe.assert_called_once_with()
                    self.assertIs(
                        result, action == "toggle_speech_pause" and change == "replace"
                    )
                    self.assertFalse(reader.speech.accepted)
                    self.assertIs(reader.paused, change == "replace")
                    controller.status_handler.assert_not_called()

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
            patch.object(RuntimeLifecycleComponent, "_configure_dialog_read"),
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

    def test_automatic_start_uses_prepared_metadata_without_reading_recordings(self):
        routed = Mock(spec=GeneratedAudioFallbackBackend)
        routed.library = SimpleNamespace(index=SimpleNamespace(entries=[object()]))
        routed.reserve_generated_line_for_early_playback.side_effect = AssertionError(
            "Recording read"
        )
        routed.will_use_source_audio.side_effect = AssertionError("Story scan")
        backend = Mock(deferred_startup=True)
        controller = SimpleNamespace(
            tts=backend,
            speech_backend=routed,
            prepared_audio=SimpleNamespace(active=True),
            settings=AppSettings(warm_up_voices=False),
            _warmup_progress=Mock(),
            status_handler=Mock(),
        )
        controller.audio_routing = ReadingAudioRouting(controller)
        controller.speaker_announcements = ReadingSpeakerAnnouncements(controller)
        lifecycle = RuntimeLifecycleComponent(controller)
        self.assertTrue(lifecycle._start_prepared_audio_fallback())
        backend.load.assert_not_called()
        backend.load_in_background.assert_called_once_with(
            warm_up=False, progress=controller._warmup_progress
        )
        routed.library.index.entries = []
        self.assertFalse(lifecycle._start_prepared_audio_fallback())
        backend.load.assert_called_once_with()

    def test_prepared_start_respects_narrator_override_without_reading_audio(self):
        routed = Mock(spec=GeneratedAudioFallbackBackend)
        routed.library = SimpleNamespace(
            index=SimpleNamespace(entries=[SimpleNamespace(line_id="narrator")])
        )
        routed.reserve_generated_line_for_early_playback.side_effect = AssertionError(
            "Recording read"
        )
        routed.will_use_source_audio.side_effect = AssertionError("Story scan")
        backend = Mock(deferred_startup=True)
        lines = {
            "narrator": SimpleNamespace(speaker="Narrator"),
            "character": SimpleNamespace(speaker="Ada"),
        }
        controller = SimpleNamespace(
            tts=backend,
            speech_backend=routed,
            prepared_audio=SimpleNamespace(active=True),
            settings=AppSettings(force_live_narrator=True, warm_up_voices=False),
            dialogue_matcher=SimpleNamespace(line_for_id=lines.get),
            _warmup_progress=Mock(),
            status_handler=Mock(),
        )
        controller.audio_routing = ReadingAudioRouting(controller)
        controller.speaker_announcements = ReadingSpeakerAnnouncements(controller)
        lifecycle = RuntimeLifecycleComponent(controller)
        self.assertFalse(lifecycle._start_prepared_audio_fallback())
        backend.load.assert_called_once_with()
        backend.load_in_background.assert_not_called()
        routed.library.index.entries.append(SimpleNamespace(line_id="character"))
        self.assertTrue(lifecycle._start_prepared_audio_fallback())
        backend.load_in_background.assert_called_once_with(
            warm_up=False, progress=controller._warmup_progress
        )

    @staticmethod
    def _prepared_announcement_startup(
        mode, *, fallback=False, unknown=False, original=False, source_only=False
    ):
        from vntts_artifacts.generated_audio import GeneratedAudioRecord

        speaker = "???" if unknown else "Poacher I"
        document = {
            "speaker": speaker,
            "requested_voice_character": "Narrator" if unknown else speaker,
            "voice_character": "Narrator" if unknown or fallback else speaker,
        }
        if fallback:
            document["synthesis_fallback"] = {
                "schema_version": 1,
                "kind": "missing_voice_to_narrator",
                "policy": {
                    "schema_version": 1,
                    "mode": "narrator_roles",
                    "roles": [speaker],
                },
                "source_voice_character": speaker,
                "synthesis_voice_character": "Narrator",
                "narrator_character": "Centurion",
            }
        entry = GeneratedAudioRecord(
            "game:1",
            "a" * 64,
            Path("line.wav"),
            "wav-pcm16-mono",
            "b" * 64,
            24_000,
            4,
            document=document,
        )
        line = ChapterDialogue(
            "game:1",
            "1",
            1,
            speaker,
            "Hello.",
            "a" * 64,
            source_audio_status="available" if original else "unknown",
            source_audio_authoritative=original,
            source_audio_completeness="full" if original else "unknown",
            source_audio_duration_seconds=0.1 if original else None,
            source_audio_id="cue-1" if original else None,
        )
        backend = Mock(deferred_startup=True)
        routed = Mock(spec=GeneratedAudioFallbackBackend)
        routed.live_backend = backend
        routed.library = (
            None
            if source_only
            else Mock(
                spec=GeneratedAudioLibrary, index=SimpleNamespace(entries=[entry])
            )
        )
        if routed.library is not None:
            routed.library.has_speaker_announcement.return_value = False
        routed.reserve_generated_line_for_early_playback.side_effect = AssertionError(
            "Recording read"
        )
        routed.will_use_source_audio.return_value = original
        controller = SimpleNamespace(
            tts=backend,
            speech_backend=routed,
            prepared_audio=SimpleNamespace(active=not source_only),
            settings=AppSettings(speaker_announcement_mode=mode, warm_up_voices=False),
            dialogue_matcher=DialogueMatcher((line,)),
            _warmup_progress=Mock(),
            status_handler=Mock(),
            shutdown_requested=Event(),
        )
        controller.speaker_announcements = ReadingSpeakerAnnouncements(controller)
        controller.audio_routing = ReadingAudioRouting(controller)
        controller.audio_routing.has_manual_voice_override = Mock(return_value=False)
        return controller, backend

    def test_prepared_start_waits_only_for_applicable_speaker_announcements(self):
        for mode, options, wait in (
            ("off", {"fallback": True}, False),
            ("all-speakers", {}, True),
            ("narrator-fallback-roles", {"fallback": True}, True),
            ("narrator-fallback-roles", {"unknown": True}, True),
            ("narrator-fallback-roles", {}, False),
            ("all-speakers", {"original": True}, False),
            ("narrator-fallback-roles", {"fallback": True, "original": True}, False),
            ("all-speakers", {"original": True, "source_only": True}, False),
        ):
            with self.subTest(mode=mode, options=options):
                controller, backend = self._prepared_announcement_startup(
                    mode, **options
                )
                lifecycle = RuntimeLifecycleComponent(controller)
                self.assertEqual(lifecycle._start_prepared_audio_fallback(), not wait)
                if wait:
                    backend.load.assert_called_once_with()
                    backend.load_in_background.assert_not_called()
                    controller.status_handler.assert_called_once_with(
                        "Preparing speaker announcements before reading..."
                    )
                else:
                    backend.load.assert_not_called()
                    backend.load_in_background.assert_called_once_with(
                        warm_up=False, progress=controller._warmup_progress
                    )

    def test_prepared_start_uses_stored_name_metadata_without_loading_recordings(self):
        for mode, options, label in (
            ("all-speakers", {}, "Poacher I"),
            ("narrator-fallback-roles", {"fallback": True}, "Poacher I"),
            ("narrator-fallback-roles", {"unknown": True}, "Unknown"),
        ):
            with self.subTest(mode=mode, options=options):
                controller, backend = self._prepared_announcement_startup(
                    mode, **options
                )
                library = controller.speech_backend.library
                library.has_speaker_announcement.return_value = True
                lifecycle = RuntimeLifecycleComponent(controller)
                self.assertTrue(lifecycle._start_prepared_audio_fallback())
                library.has_speaker_announcement.assert_called_once_with(
                    "game:1", "a" * 64, label
                )
                library.find_speaker_announcement.assert_not_called()
                backend.load.assert_not_called()
                backend.load_in_background.assert_called_once()

    def test_prepared_announcement_metadata_respects_manual_voice_override(self):
        for mode, needed in (
            ("narrator-fallback-roles", False),
            ("all-speakers", True),
        ):
            with self.subTest(mode=mode):
                controller, _backend = self._prepared_announcement_startup(
                    mode, fallback=True
                )
                controller.audio_routing.has_manual_voice_override.return_value = True
                self.assertEqual(
                    controller.speaker_announcements.needs_live_engine(
                        controller.speech_backend
                    ),
                    needed,
                )

    def test_prepared_speaker_announcement_loading_failure_keeps_dialogue_optional(
        self,
    ):
        controller, backend = self._prepared_announcement_startup("all-speakers")
        error = RuntimeError("Fallback speech model failed to load")
        backend.load.side_effect = error
        lifecycle = RuntimeLifecycleComponent(controller)
        with self.assertLogs("vntts.reading.announcements", level="WARNING") as logs:
            self.assertTrue(lifecycle._start_prepared_audio_fallback())
        self.assertIn(str(error), logs.output[0])
        self.assertEqual(
            controller.speaker_announcements.prepare(
                SpeechChunk(1, "Ada", "Hello."),
                PreparedPlayback("dialogue", None, None, None, "live"),
            ),
            (None, None),
        )
        backend.prepare_speaker_announcement.assert_not_called()
        backend.load_in_background.assert_not_called()

    def test_prepared_speaker_announcement_loading_preserves_shutdown(self):
        controller, backend = self._prepared_announcement_startup("all-speakers")
        controller.shutdown_requested.set()
        backend.load.side_effect = RuntimeError("Startup cancelled")
        lifecycle = RuntimeLifecycleComponent(controller)
        with (
            self.assertNoLogs("vntts.reading.announcements", level="WARNING"),
            self.assertRaisesRegex(RuntimeError, "Startup cancelled"),
        ):
            lifecycle._start_prepared_audio_fallback()

    def test_history_replay_carries_actual_start_observer_into_speech_executor(self):
        controller = AppController(AppSettings())
        controller.voice_router = Mock()
        controller.live_reader = Mock(is_running=False)
        observed = Mock()
        controller._preview_voice = lambda *_args: playback_started_context.get()()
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

    def test_read_once_does_not_resume_emergency_during_live_shutdown(self):
        controller = Mock()
        controller.live_reader.is_running = True

        self.assertFalse(LiveSessionComponent(controller).read_once())

        controller.live_reader.resume_after_emergency.assert_not_called()
        controller.schedule_dialog_read.assert_not_called()

    def test_stop_during_window_preflight_cannot_reopen_live_reading(self):
        for emergency in (False, True):
            with self.subTest(emergency=emergency):
                controller = AppController(AppSettings())
                controller.prepared_audio = Mock(active=True)
                previous = ChapterMatch("chapter", 1, 1.0)
                controller.dialogue_matcher.current_match = previous
                reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
                stop = controller.emergency_stop if emergency else controller.stop_live
                stopped = []

                def geometry():
                    stopped.append((controller.is_live_running, stop()))

                target = controller.capture_target = Mock()
                target.get_geometry.side_effect = geometry
                with patch.object(controller.navigation, "start_session") as begin:
                    self.assertFalse(controller.toggle_live())
                    begin.assert_not_called()
                self.assertEqual(stopped, [(True, True)])
                self.assertIs(controller.dialogue_matcher.current_match, previous)
                self.assertFalse(controller.is_live_running)
                self.assertTrue(reader.stop_event.is_set())
                reader.workers.ocr_executor.submit.assert_not_called()
                reader.workers.capture_executor.submit.assert_not_called()

    def test_stop_can_cancel_start_while_speaker_announcement_is_draining(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.prepared_audio = Mock(active=True)
        previous = ChapterMatch("chapter", 1, 1.0)
        controller.dialogue_matcher.current_match = previous
        controller.capture_target = Mock()
        entered, release = Event(), Event()

        def wait_for_announcement():
            entered.set()
            release.wait()

        with (
            patch.object(
                controller.speaker_announcements, "reset_speaker", wait_for_announcement
            ),
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            start = pool.submit(controller.toggle_live)
            try:
                self.assertTrue(entered.wait(2))
                self.assertTrue(pool.submit(controller.stop_live).result(timeout=2))
            finally:
                release.set()
            self.assertFalse(start.result(timeout=2))
        self.assertIs(controller.dialogue_matcher.current_match, previous)
        reader.workers.capture_executor.submit.assert_not_called()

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

    def test_ocr_alone_keeps_live_reading_busy_until_it_finishes(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.schedule_dialog_read = Mock(is_running=False, return_value=True)
        reader.workers.capture_future = Future()
        reader.workers.capture_future.set_result(None)
        reader.workers.ocr_future = Future()
        with patch.object(reader, "clear_queue") as clear:
            self.assertTrue(controller.is_live_running)
            self.assertFalse(controller.read_once())
            self.assertFalse(reader.start())
            self.assertFalse(reader.toggle())
            clear.assert_not_called()
        self.assertTrue(reader.stop_event.is_set())
        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        reader.workers.ocr_future.set_result(None)
        self.assertFalse(controller.is_live_running)
        self.assertTrue(controller.read_once())
        controller.schedule_dialog_read.assert_called_once_with()

    def test_read_once_waits_for_emergency_output_cleanup(self):
        controller = AppController(AppSettings())
        reader = controller.live_reader = AutoAdvanceFakeFrameHarness().reader
        controller.schedule_dialog_read = Mock(is_running=False, return_value=True)
        reader.request_emergency_stop()

        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        self.assertTrue(reader.emergency_stopped)

        reader.emergency_stop()
        reader.request_emergency_stop()
        self.assertFalse(controller.read_once())
        controller.schedule_dialog_read.assert_not_called()
        reader.emergency_stop()
        self.assertTrue(controller.read_once())
        controller.schedule_dialog_read.assert_called_once_with()
        self.assertFalse(reader.emergency_stopped)
        self.assertTrue(reader.stop_event.is_set())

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
            self.assertTrue(LiveSessionComponent(controller).read_once())
            harness.speech_executor.run_next().result()
            backend.prepare_playback.assert_called_once_with("Alice", "Hello")
            harness.playback_executor.run_next().result()
            self.assertTrue(LiveSessionComponent(controller).repeat_last_speech())
            harness.speech_executor.run_next().result()
            self.assertEqual(backend.prepare_playback.call_count, 2)
            reader.emergency_stop()
            voice._resolved.clear()
            with patch.object(
                voice, "_prepare", side_effect=lambda *_: reader.emergency_stop()
            ):
                self.assertTrue(LiveSessionComponent(controller).read_once())
                harness.speech_executor.run_next().result()
        self.assertTrue(old_stop.is_set())
        self.assertIsInstance(harness.errors[-1], DecoderSetupCancelled)
        self.assertEqual(backend.prepare_playback.call_count, 2)

    def test_emergency_stop_cancels_pending_one_time_read(self):
        controller = Mock()
        controller.schedule_dialog_read.cancel.return_value = True
        controller.live_reader.emergency_stop.return_value = False

        self.assertTrue(LiveSessionComponent(controller).emergency_stop())

        controller.schedule_dialog_read.cancel.assert_called_once_with()
        controller.live_reader.emergency_stop.assert_called_once_with()

    def test_stop_live_never_starts_a_reader_that_finished_before_the_worker(self):
        controller = AppController(AppSettings())
        reader = Mock(is_running=False)
        reader.stop.return_value = False
        controller.live_reader = reader
        controller.narrator_fallback_speakers.add("A")
        controller.narrator_fallback_names["A"] = "A"
        controller.allow_unscoped_live_reading = True
        controller._set_backend_live_mode = Mock()

        self.assertFalse(controller.stop_live())

        reader.stop.assert_called_once_with()
        reader.toggle.assert_not_called()
        reader.start.assert_not_called()
        self.assertFalse(controller.narrator_fallback_speakers)
        self.assertFalse(controller.narrator_fallback_names)
        self.assertFalse(controller.allow_unscoped_live_reading)
        controller._set_backend_live_mode.assert_called_once_with(False)

    def test_settings_change_cancels_pending_one_time_read(self):
        controller = Mock(is_live_running=False)

        self.assertFalse(
            RuntimeLifecycleComponent(controller)._stop_live_for_settings()
        )

        controller.schedule_dialog_read.cancel.assert_called_once_with()

    def test_auto_advance_toggle_does_not_report_routine_status(self):
        controller = Mock()
        controller.settings = AppSettings(
            capture_mode="window", live_sequence_mode="off"
        )
        controller.live_reader = Mock()
        component = LiveSessionComponent(controller)

        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                self.assertEqual(component.set_auto_advance_enabled(enabled), enabled)
                self.assertEqual(controller.settings.auto_advance_enabled, enabled)

        controller.status_handler.assert_not_called()
        self.assertEqual(controller.live_reader.advance.set_callback.call_count, 2)

    def test_auto_advance_enable_fails_closed_without_capture_authority(self):
        for capture_mode, sequence_mode, expected_reason in (
            ("screen", "off", "selected game window"),
            ("window", "audio-manual", "never sends advance keys"),
        ):
            with self.subTest(capture_mode=capture_mode, sequence_mode=sequence_mode):
                controller = Mock()
                controller.settings = AppSettings(
                    capture_mode=capture_mode,
                    live_sequence_mode=sequence_mode,
                    auto_advance_enabled=False,
                )
                controller.speech_backend = None
                controller.live_reader = Mock()
                component = LiveSessionComponent(controller)

                self.assertFalse(component.set_auto_advance_enabled(True))

                self.assertFalse(controller.settings.auto_advance_enabled)
                controller.live_reader.advance.set_callback.assert_called_once_with(
                    controller.navigation.advance.callback.return_value
                )
                self.assertIn(
                    expected_reason,
                    controller.status_handler.call_args.args[0],
                )


if __name__ == "__main__":
    unittest.main()


class RuntimeLifecycleTest(unittest.TestCase):
    def test_reverse_scene_detection_can_take_priority_over_dialogue(self):
        settings = AppSettings(
            capture_mode="window",
            game_window_title=" reverse: 1999 ",
            discover_text_layouts=True,
            detect_anecdotes=True,
            read_map_content=False,
        )
        controller = Mock(shutdown_requested=Event())
        lifecycle = RuntimeLifecycleComponent(controller)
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
                controller._capture_calibration.return_value = CaptureCalibration(
                    (
                        controller.settings.capture_mode,
                        controller.settings.game_window_title,
                    ),
                    DialogRegion(0, 0.7, 1, 0.3),
                    None,
                    DialogRegion(0, 0, 1, 1),
                )
                self.assertTrue(lifecycle._configure_dialog_read())
                prepare = controller.dialog_read_scheduler_factory.call_args.args[1]
                read = prepare(Event())
                self.assertEqual(read.prefer_dialogue, prefer_dialogue)
                self.assertEqual(
                    read.frame_selector is not None,
                    controller.settings.discover_text_layouts,
                )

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

    def test_startup_and_settings_refresh_wire_current_dialog_read_inputs(self):
        backend = Mock()
        reader = Mock(is_running=False)
        scheduler_factory = Mock()
        self.enterContext(
            patch(
                "vntts.controller.resolve_capture_calibration",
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
                "observation_handler": controller._enqueue_dialog,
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
        controller._enqueue_dialog = Mock()
        initial = WindowCaptureTarget("Game")
        initial.bind_window(WindowInfo(11, "Game", 42))
        controller.capture_target = initial
        controller.runtime_lifecycle._configure_dialog_read()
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
        controller._enqueue_dialog.assert_not_called()

    def test_one_shot_cannot_enter_while_the_capture_source_is_being_reconfigured(self):
        controller = AppController(AppSettings(capture_mode="screen"))
        controller.voice_router = Mock()
        controller.live_reader = Mock(is_running=False)
        controller.capture_executor = Mock()
        controller.runtime_lifecycle._configure_dialog_read()
        schedule = controller.schedule_dialog_read

        def rebind():
            self.assertFalse(schedule())
            controller.capture_executor.submit.assert_not_called()
            return WindowCaptureTarget("Game")

        with patch.object(
            controller, "_create_capture_target", side_effect=rebind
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
            controller.runtime_lifecycle._configure_dialog_read()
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

    def test_backend_initialization_resolves_narrator_once(self):
        for voice in (
            None,
            CharacterVoice("Narrator", "Ada"),
            CharacterVoice("Narrator", "Ada", references=(Path("ada.wav"),)),
        ):
            with self.subTest(voice=voice):
                registry = CharacterVoiceRegistry(() if voice is None else (voice,))
                backend_factory = Mock(return_value=Mock())
                controller = AppController(
                    AppSettings(speech_backend="moss-tts"),
                    allow_model_downloads=False,
                    moss_backend_factory=backend_factory,
                    model_asset_manager_factory=Mock(),
                )
                controller.voice_registry_initializer = Mock(return_value=registry)
                with patch.object(
                    registry, "resolve", wraps=registry.resolve
                ) as resolve:
                    self.assertTrue(
                        controller.runtime_lifecycle._initialize_backend(False)
                    )
                resolve.assert_called_once_with("Narrator")
                self.assertEqual(
                    backend_factory.call_args.kwargs["narrator_reference"],
                    None if voice is None or not voice.references else Path("ada.wav"),
                )
                self.assertFalse(backend_factory.call_args.kwargs["allow_download"])
                controller.shutdown()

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
                controller.runtime_lifecycle._apply_runtime_audio_settings()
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
