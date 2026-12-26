"""Keep live Pocket voice choices compatible with the loaded model."""

import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from tests.pocket_model_fixtures import pocket_model_readiness
from tests.speech.backends.fakes import FakePocketModel
from vntts.controller import AppController
from vntts.ocr.corrections import OCRCorrectionStore
from vntts.settings import AppSettings
from vntts.speech.backends.pocket.backend import PocketTTSVoiceRouterBackend
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class PocketLiveVoicesTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.library = VoiceLibrary(self.root / "library")
        self.references = {}
        for sample, role in enumerate(("Narrator", "Ada", "Bea", "fallback"), start=1):
            path = self.root / f"{role.lower()}.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 24_000, 0, "NONE", "not compressed"))
                audio.writeframes(sample.to_bytes(2, "little") * 240)
            self.references[role] = path

    def start_pocket(self, *, cloning, fallback_wav=True):
        readiness = self.enterContext(pocket_model_readiness(cloning))
        registry = CharacterVoiceRegistry(
            tuple(
                CharacterVoice(role, role, references=(self.references[role],))
                for role in ("Narrator", "Ada", "Bea")
            )
        )
        app = AppController(
            AppSettings(
                speech_backend="pocket-tts",
                narrator_speaker="anna",
                tts_speaker_wav=str(self.references["fallback"])
                if fallback_wav
                else None,
            ),
            voice_library=self.library,
            correction_store=OCRCorrectionStore(self.root / "corrections.json"),
            pocket_backend_factory=partial(
                PocketTTSVoiceRouterBackend,
                model_factory=FakePocketModel,
                voice_state_cache_directory=self.root / "voice-states",
                persistent_audio_cache_directory=self.root / "audio-cache",
            ),
            model_asset_manager_factory=Mock(),
        )
        self.addCleanup(app.shutdown)
        app.voice_registry_initializer = Mock(return_value=registry)
        self.assertTrue(app.speech_startup.initialize())
        return app, app.tts, readiness

    def assert_preset_choices(self, app):
        choices = {choice.id for choice in app.available_voice_choices()}
        self.assertLessEqual({"preset:anna", "preset:marius"}, choices)
        self.assertFalse(any(choice.startswith("character:") for choice in choices))

    def test_current_voice_refresh_keeps_unavailable_recordings_hidden(self):
        app, backend, readiness = self.start_pocket(cloning=False)
        self.assertEqual(app.available_voice_characters(), ["Narrator", "Ada", "Bea"])
        startup_narrator = backend.narrator_reference
        self.assertEqual(startup_narrator, "anna")
        self.library.select("Ada", route="voice", source_id="preset:marius")
        recording = self.library.discover(
            "Cora", self.references["Bea"], bind_if_missing=True
        )
        saved = self.library.bindings()

        app.voice_assignments.refresh_current_voices(self.library.read_snapshot())

        self.assertEqual(backend.registry.resolve("Ada").speaker, "marius")
        for role in ("Bea", "Cora", "Narrator"):
            with self.subTest(role=role):
                self.assertIsNone(backend.registry.resolve(role))
        self.assert_preset_choices(app)
        self.assertEqual(backend.narrator_reference, startup_narrator)
        self.assertEqual(self.library.bindings(), saved)
        self.assertEqual(
            recording.path.read_bytes(), self.references["Bea"].read_bytes()
        )
        readiness.assert_called_once_with(app.settings.effective_tts_model)

    def test_interrupted_preview_does_not_add_a_role_to_the_next_refresh(self):
        app, backend, _ = self.start_pocket(cloning=False)
        registry = backend.registry
        assignments = registry.assignments.copy()
        names = registry.assignment_names.copy()
        app.live_reader = Mock(is_running=False)

        def interrupt(character, text):
            self.assertEqual(registry.resolve(character).speaker, "marius")
            return False

        app._speak_with_live_backend = interrupt
        with ThreadPoolExecutor(max_workers=1) as app.speech_executor:
            result = app.preview_voice_choice("preset:marius", "Hello.").result()

        self.assertIs(result, False)
        self.assertEqual(registry.assignments, assignments)
        self.assertEqual(registry.assignment_names, names)
        app.voice_assignments.refresh_current_voices(self.library.read_snapshot())
        self.assertEqual(registry.assignment_names, names)

    def test_clearing_manual_presets_keeps_unavailable_recordings_hidden(self):
        app, backend, readiness = self.start_pocket(cloning=False)
        startup_narrator = backend.narrator_reference
        app.assign_voice("Ada", "preset:marius")
        app.assign_voice("Narrator", "preset:marius")
        self.assertEqual(app.voice_assignment_for("Ada"), "preset:marius")
        self.assertEqual(backend.narrator_reference, "marius")

        app.clear_voice_assignment("Ada")
        app.clear_voice_assignment("Narrator")

        self.assertIsNone(app.voice_assignment_for("Ada"))
        self.assertIsNone(backend.registry.resolve("Ada"))
        self.assert_preset_choices(app)
        self.assertEqual(backend.narrator_reference, startup_narrator)
        with self.assertRaises(ValueError):
            app.assign_voice("Ada", "character:bea")
        self.assertIsNone(app.voice_assignment_for("Ada"))
        readiness.assert_called_once_with(app.settings.effective_tts_model)

    def test_configured_narrator_preset_is_used_without_a_fallback_recording(self):
        app, backend, _ = self.start_pocket(cloning=False, fallback_wav=False)
        self.assertEqual(backend.narrator_reference, "anna")
        app.assign_voice("Narrator", "preset:marius")
        self.assertEqual(backend.narrator_reference, "marius")
        app.clear_voice_assignment("Narrator")
        self.assertEqual(backend.narrator_reference, "anna")

    def test_recorded_voices_remain_selectable_with_cloning(self):
        app, backend, readiness = self.start_pocket(cloning=True)
        self.assertEqual(backend.narrator_reference, self.references["Narrator"])
        self.library.select("Ada", route="voice", source_id="preset:marius")
        app.voice_assignments.refresh_current_voices(self.library.read_snapshot())

        choices = {choice.id for choice in app.available_voice_choices()}
        self.assertIn("character:bea", choices)
        app.assign_voice("Ada", "character:bea")

        saved_reference = self.library.resolve_source_path("Ada")
        self.assertEqual(
            saved_reference.read_bytes(), self.references["Bea"].read_bytes()
        )
        self.assertTrue(backend.prime("Ada"))
        self.assertEqual(backend.model.prompt_calls, [str(saved_reference)])
        readiness.assert_called_once_with(app.settings.effective_tts_model)
