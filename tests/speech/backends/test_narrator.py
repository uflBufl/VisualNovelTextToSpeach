"""Verify narrator changes on local adapters without loading voice models."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from vntts.audio.cache import PersistentAudioCache
from vntts.reading.voice_assignments import ReadingVoiceAssignments
from vntts.speech.backends.chatterbox.backend import ChatterboxNanoVoiceRouterBackend
from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.moss.backend import MossTTSVoiceRouterBackend
from vntts.speech.backends.pocket.backend import PocketTTSVoiceRouterBackend
from vntts.speech.backends.qwen.backend import QwenTTSVoiceRouterBackend
from vntts.speech.backends.zonos.backend import ZonosTTSVoiceRouterBackend
from vntts.speech.cache import SpeechCacheKeyFactory
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class NarratorVoiceTest(unittest.TestCase):
    def test_chatterbox_switches_narrator_and_restores_cached_conditioning(self):
        router = object.__new__(ChatterboxNanoVoiceRouterBackend)
        router.registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            source = Path(directory) / "narrator.wav"
            source.write_bytes(b"selected")
            fallback = Path(directory) / "default.wav"
            fallback.write_bytes(b"default")
            controller = SimpleNamespace(
                voice_router=router,
                settings=SimpleNamespace(tts_speaker_wav=fallback),
            )
            voice = CharacterVoice("Narrator", "Custom", references=(source,))
            assignments = ReadingVoiceAssignments(controller)
            assignments._apply_narrator_voice(voice)
            selected = router._voice_prompt("Narrator")
            self.assertEqual(selected.source, source)
            prompt = object()
            router.conditionals = {selected.state_key: prompt}
            assignments._apply_narrator_voice(None)
            default = router._voice_prompt("Narrator")
            self.assertEqual(default.source, fallback)
            self.assertNotIn(default.state_key, router.conditionals)
            assignments._apply_narrator_voice(voice)
            restored = router._voice_prompt("Narrator")
            self.assertIs(router._resolve_conditionals(restored), prompt)

    def test_streaming_narrator_switch_uses_the_selected_recording(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "narrator.wav"
            source.write_bytes(b"selected")
            fallback = Path(directory) / "default.wav"
            fallback.write_bytes(b"default")
            voice = CharacterVoice("Narrator", "Custom", references=(source,))
            for adapter in (
                MossTTSVoiceRouterBackend,
                QwenTTSVoiceRouterBackend,
                FishTTSVoiceRouterBackend,
                ZonosTTSVoiceRouterBackend,
            ):
                with self.subTest(backend=adapter.name):
                    router = object.__new__(adapter)
                    router.registry = CharacterVoiceRegistry()
                    router.persistent_cache_keys = SpeechCacheKeyFactory(
                        PersistentAudioCache(
                            Path(directory) / "cache", sample_rate=16_000, max_entries=0
                        ),
                        backend=adapter.name,
                        model=object(),
                        sample_rate=16_000,
                    )
                    controller = SimpleNamespace(
                        voice_router=router,
                        settings=SimpleNamespace(tts_speaker_wav=fallback),
                    )
                    assignments = ReadingVoiceAssignments(controller)
                    assignments._apply_narrator_voice(voice)
                    selected = router._resolve_conditioning("Narrator")
                    self.assertEqual(selected.source, source.resolve())
                    prompt = object()
                    router.prompt_audio_codes = {selected.cache_identity: prompt}
                    assignments._apply_narrator_voice(None)
                    default = router._resolve_conditioning("Narrator")
                    self.assertEqual(default.source, fallback.resolve())
                    self.assertNotIn(default.cache_identity, router.prompt_audio_codes)
                    assignments._apply_narrator_voice(voice)
                    restored = router._resolve_conditioning("Narrator")
                    self.assertIs(
                        router.prompt_audio_codes[restored.cache_identity], prompt
                    )

    def test_pocket_presets_and_fallbacks_match_in_process_and_isolated(self):
        source = Path("narrator.wav")
        preset = CharacterVoice("Narrator", "bella")
        custom = CharacterVoice("Narrator", "Custom", references=(source,))
        for adapter in (PocketTTSVoiceRouterBackend, IsolatedSpeechBackend):
            with self.subTest(adapter=adapter.__name__):
                router = object.__new__(adapter)
                router.name = "pocket-tts"
                router.set_narrator_voice(custom, "fallback")
                self.assertEqual(router.narrator_reference, source)
                router.set_narrator_voice(preset, "fallback")
                self.assertEqual(router.narrator_reference, "bella")
                router.set_narrator_voice(None, "fallback")
                self.assertEqual(router.narrator_reference, "fallback")
                router.set_narrator_voice(None)
                self.assertEqual(router.narrator_reference, "alba")
