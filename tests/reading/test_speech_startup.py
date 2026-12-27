"""Speech startup contracts shared by live and prepared reading."""

import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

from tests.pocket_model_fixtures import pocket_model_readiness
from vntts.audio.playback import PreparedPlayback
from vntts.controller import AppController
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.reading.announcements import ReadingSpeakerAnnouncements
from vntts.reading.audio_backend import GeneratedAudioFallbackBackend
from vntts.reading.audio_routing import ReadingAudioRouting
from vntts.reading.dialogue import ChapterDialogue
from vntts.reading.matching.matcher import DialogueMatcher
from vntts.reading.speech_startup import ReadingSpeechStartup
from vntts.reading.tracking import SpeechChunk
from vntts.settings import AppSettings
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


def startup_library(*entries):
    library = Mock(
        spec=GeneratedAudioLibrary, index=SimpleNamespace(entries=list(entries))
    )
    library.iter_entries.side_effect = lambda include=None: (
        GeneratedAudioLibrary.iter_entries(library, include)
    )
    library.has_speaker_announcement.return_value = False
    return library


class ReadingSpeechStartupTest(unittest.TestCase):
    @pocket_model_readiness(False)
    def test_controller_disables_implicit_model_downloads_only_when_requested_by_gui(
        self,
    ):
        factory_names = {
            "coqui-xtts": "tts_factory",
            "chatterbox-nano": "chatterbox_backend_factory",
            "pocket-tts": "pocket_backend_factory",
            "moss-tts": "moss_backend_factory",
            "qwen-tts": "qwen_backend_factory",
            "fish-s2-pro": "fish_backend_factory",
            "zonos3-mini": "zonos_backend_factory",
        }
        for backend_name, selected in factory_names.items():
            for allow_downloads in (True, False):
                with self.subTest(
                    backend=backend_name, allow_downloads=allow_downloads
                ):
                    factories = {key: Mock() for key in factory_names.values()}
                    controller = AppController(
                        AppSettings(
                            speech_backend=backend_name,
                            tts_model="tts_models/multilingual/multi-dataset/xtts_v2"
                            if backend_name == "coqui-xtts"
                            else None,
                        ),
                        allow_model_downloads=allow_downloads,
                        model_asset_manager_factory=Mock(),
                        **factories,
                    )
                    controller.voice_registry_initializer = Mock(
                        return_value=CharacterVoiceRegistry()
                    )
                    controller.voice_router_initializer = Mock(return_value=Mock())
                    self.assertTrue(controller.speech_startup.initialize())
                    self.assertEqual(
                        [key for key, factory in factories.items() if factory.called],
                        [selected],
                    )
                    factory = factories[selected]
                    factory.assert_called_once()
                    options = factory.call_args.kwargs
                    self.assertEqual(
                        options.get("allow_download", True),
                        allow_downloads,
                    )
                    if backend_name in {"qwen-tts", "zonos3-mini"}:
                        self.assertEqual(options["generation_profile"], "stable")
                    if backend_name == "fish-s2-pro":
                        self.assertEqual(
                            options["model_name"],
                            controller.settings.effective_tts_model,
                        )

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
                    self.assertTrue(controller.speech_startup.initialize())
                resolve.assert_called_once_with("Narrator")
                self.assertEqual(
                    backend_factory.call_args.kwargs["narrator_reference"],
                    None if voice is None or not voice.references else Path("ada.wav"),
                )
                self.assertFalse(backend_factory.call_args.kwargs["allow_download"])
                controller.shutdown()

    def test_pocket_keeps_saved_presets_over_unavailable_manifest_voices(self):
        registry = CharacterVoiceRegistry(
            [
                CharacterVoice(role, role, references=(Path("voice.wav"),))
                for role in ("Narrator", "Ada", "Other")
            ]
        )
        registry.set_assignment("Narrator", "preset:anna")
        registry.set_assignment("Ada", "preset:marius")
        factory = Mock()
        app = AppController(
            AppSettings(speech_backend="pocket-tts", tts_speaker_wav="fallback.wav"),
            pocket_backend_factory=factory,
            model_asset_manager_factory=Mock(),
        )
        app.voice_registry_initializer = Mock(return_value=registry)
        with pocket_model_readiness(False) as ready:
            self.assertTrue(app.speech_startup.initialize())

        ready.assert_called_once_with(app.settings.effective_tts_model)
        self.assertEqual(factory.call_args.kwargs["narrator_reference"], "anna")
        self.assertEqual(registry.resolve("Narrator").speaker, "anna")
        self.assertEqual(registry.resolve("Ada").speaker, "marius")
        self.assertIsNone(registry.resolve("Other"))

    def test_background_warmup_reports_only_for_its_own_backend(self):
        app, backend = self._prepared_announcement_startup("off")
        app.settings = app.settings.updated(warm_up_voices=True)
        ReadingSpeechStartup(app).prepare_voices()
        progress = backend.load_in_background.call_args.kwargs["progress"]
        app.status_handler.reset_mock()
        progress(1, 3, "Ada")
        app.shutdown_requested.set()
        progress(2, 3, "Old")
        app.tts = Mock()
        app.shutdown_requested.clear()
        progress(3, 3, "Late")
        app.status_handler.assert_called_once_with("Warming voice 1/3: Ada")

    def test_automatic_start_uses_prepared_metadata_without_reading_recordings(self):
        routed = Mock(spec=GeneratedAudioFallbackBackend)
        routed.library = startup_library(object())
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
            status_handler=Mock(),
            shutdown_requested=Event(),
        )
        controller.audio_routing = ReadingAudioRouting(controller)
        controller.speaker_announcements = ReadingSpeakerAnnouncements(controller)
        startup = ReadingSpeechStartup(controller)
        startup.prepare_voices()
        backend.load.assert_not_called()
        backend.load_in_background.assert_called_once_with(warm_up=False, progress=ANY)
        routed.library.index.entries = []
        startup.prepare_voices()
        backend.load.assert_called_once_with()

    def test_prepared_start_respects_narrator_override_without_reading_audio(self):
        routed = Mock(spec=GeneratedAudioFallbackBackend)
        routed.library = startup_library(SimpleNamespace(line_id="narrator"))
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
            status_handler=Mock(),
            shutdown_requested=Event(),
        )
        controller.audio_routing = ReadingAudioRouting(controller)
        controller.speaker_announcements = ReadingSpeakerAnnouncements(controller)
        startup = ReadingSpeechStartup(controller)
        startup.prepare_voices()
        backend.load.assert_called_once_with()
        backend.load_in_background.assert_not_called()
        routed.library.index.entries.append(SimpleNamespace(line_id="character"))
        startup.prepare_voices()
        backend.load_in_background.assert_called_once_with(warm_up=False, progress=ANY)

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
        routed.library = None if source_only else startup_library(entry)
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
                startup = ReadingSpeechStartup(controller)
                startup.prepare_voices()
                if wait:
                    backend.load.assert_called_once_with()
                    backend.load_in_background.assert_not_called()
                    controller.status_handler.assert_called_once_with(
                        "Preparing speaker announcements before reading..."
                    )
                else:
                    backend.load.assert_not_called()
                    backend.load_in_background.assert_called_once_with(
                        warm_up=False, progress=ANY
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
                startup = ReadingSpeechStartup(controller)
                startup.prepare_voices()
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
        startup = ReadingSpeechStartup(controller)
        with self.assertLogs("vntts.reading.announcements", level="WARNING") as logs:
            startup.prepare_voices()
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

        def cancel():
            controller.shutdown_requested.set()
            raise RuntimeError("Startup cancelled")

        backend.load.side_effect = cancel
        startup = ReadingSpeechStartup(controller)
        with (
            self.assertNoLogs("vntts.reading.announcements", level="WARNING"),
            self.assertRaisesRegex(RuntimeError, "Startup cancelled"),
        ):
            startup.prepare_voices()
