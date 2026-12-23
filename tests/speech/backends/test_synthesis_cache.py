import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vntts.audio.cache import PersistentAudioCache
from vntts.document_identity import file_sha256
from vntts.speech.backends.chatterbox.backend import ChatterboxNanoVoiceRouterBackend
from vntts.speech.backends.chatterbox.mlx_host import voice_reference
from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.moss.backend import MossTTSVoiceRouterBackend
from vntts.speech.backends.pocket.backend import PocketTTSVoiceRouterBackend
from vntts.speech.backends.qwen.backend import QwenTTSVoiceRouterBackend
from vntts.speech.backends.zonos.backend import ZonosTTSVoiceRouterBackend
from vntts.speech.cache import SpeechCacheKeyFactory
from vntts.speech.synthesis import SynthesisCachePolicy, SynthesisRequest
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class SynthesisKeyTest(unittest.TestCase):
    def test_reference_is_hashed_once_per_request_without_reusable_file_stamps(self):
        for backend_type in (
            MossTTSVoiceRouterBackend,
            FishTTSVoiceRouterBackend,
            QwenTTSVoiceRouterBackend,
            ZonosTTSVoiceRouterBackend,
        ):
            with (
                self.subTest(backend=backend_type.name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                source = root / "reference.wav"
                backend = object.__new__(backend_type)
                if backend_type is FishTTSVoiceRouterBackend:
                    backend._is_drama = False
                    backend.sample_rate = 44_100
                backend.narrator_reference = source
                backend.registry = CharacterVoiceRegistry(
                    [
                        CharacterVoice(name, name, source, reference_root=root)
                        for name in ("Ada", "Narrator")
                    ]
                )
                backend.speed = 1.0
                backend.language = "English"
                backend.generation_profile = "stable"
                backend.generation_options = {}
                backend.streaming_first_chunk_frames = 4
                backend.streaming_interval = 0.25
                backend.persistent_cache_keys = SpeechCacheKeyFactory(
                    PersistentAudioCache(
                        Path(directory) / "cache", sample_rate=16_000, max_entries=0
                    ),
                    backend=backend_type.name,
                    model=object(),
                    sample_rate=16_000,
                )

                def identities(character):
                    with patch.object(
                        Path, "resolve", autospec=True, side_effect=Path.resolve
                    ) as resolve:
                        voice = backend._resolve_conditioning(character)
                        saved = backend._persistent_conditioning_key(voice, "A line.")
                    self.assertEqual(
                        sum(call.args[0] == source for call in resolve.call_args_list),
                        1,
                    )
                    return voice.cache_identity, saved

                with (
                    patch(
                        "vntts.content_revision.reusable_file_signature",
                        return_value=None,
                    ),
                    patch("vntts.speech.cache.file_sha256", wraps=file_sha256) as reads,
                ):
                    for character in ("Narrator", "Ada"):
                        with self.subTest(character=character):
                            reads.reset_mock()
                            source.write_bytes(b"first")
                            memory, saved = identities(character)
                            reads.assert_called_once()
                            source.write_bytes(b"other")
                            changed_memory, changed_saved = identities(character)
                            self.assertNotEqual(memory, changed_memory)
                            self.assertNotEqual(saved, changed_saved)
                            self.assertEqual(reads.call_count, 2)

    def test_owned_prompt_uses_one_resolution_for_model_and_audio_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            ref = root / "hero.wav"
            ref.write_bytes(b"first")
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Hero", "hero", ref, reference_root=root)]
            )
            pocket = object.__new__(PocketTTSVoiceRouterBackend)
            pocket.registry = registry
            pocket.narrator_reference = "alba"
            nano = object.__new__(ChatterboxNanoVoiceRouterBackend)
            nano.registry = registry
            for name, prompt in (
                (
                    "Pocket",
                    lambda: (
                        pocket._voice_prompt(
                            pocket._resolve_voice_source("Hero")
                        ).source_identity
                    ),
                ),
                ("Nano", lambda: nano._voice_prompt("Hero").source_identity),
                (
                    "Nano MLX",
                    lambda: voice_reference(registry, "Hero", None)[
                        "chatterbox_reference_identity"
                    ],
                ),
            ):
                with self.subTest(backend=name):
                    with patch.object(
                        Path, "resolve", autospec=True, side_effect=Path.resolve
                    ) as resolve:
                        identity = prompt()
                    self.assertEqual(
                        identity, f"sha256:{file_sha256(ref)}:{ref.stat().st_size}"
                    )
                    self.assertEqual(
                        sum(call.args[0] == ref for call in resolve.call_args_list), 1
                    )

    def test_request_identity_ignores_storage_policy_without_loading_conditioning(self):
        for backend_type in (
            ChatterboxNanoVoiceRouterBackend,
            PocketTTSVoiceRouterBackend,
            MossTTSVoiceRouterBackend,
        ):
            with (
                self.subTest(backend=backend_type.name),
                TemporaryDirectory() as directory,
            ):
                backend = object.__new__(backend_type)
                backend.registry = CharacterVoiceRegistry()
                reference = Path(directory) / "reference.wav"
                reference.write_bytes(b"voice")
                backend.narrator_reference = reference
                backend.speed = 1.0
                backend.language = "English"
                backend.generation_profile = (
                    "stable" if backend_type is MossTTSVoiceRouterBackend else "default"
                )
                backend.generation_options = {"temperature": 0.8}
                backend.streaming_first_chunk_frames = 4
                backend.streaming_interval = 0.25
                backend.persistent_audio_cache = PersistentAudioCache(
                    Path(directory) / "cache", sample_rate=16_000, max_entries=0
                )
                backend.persistent_cache_keys = SpeechCacheKeyFactory(
                    backend.persistent_audio_cache,
                    backend=backend_type.name,
                    model=object(),
                    model_identity="fixture-model",
                    sample_rate=16_000,
                )
                backend.model = Mock()
                backend._resolve_voice_state = Mock(
                    side_effect=AssertionError("loaded voice state")
                )
                backend._resolve_conditioning_prompt = Mock(
                    side_effect=AssertionError("loaded prompt codes")
                )
                request = SynthesisRequest(
                    voice="Narrator",
                    text="  Hello   world.  ",
                    generation_profile=backend.generation_profile,
                    cache_policy=SynthesisCachePolicy.BYPASS,
                )
                first = backend.synthesis_key(request)
                backend.persistent_audio_cache.max_entries = 20
                second = backend.synthesis_key(
                    SynthesisRequest(
                        voice=request.voice,
                        text="Hello world.",
                        generation_profile=backend.generation_profile,
                        cache_policy=SynthesisCachePolicy.USE,
                    )
                )
                self.assertEqual(first, second)
                backend.speed = 1.1
                self.assertNotEqual(first, backend.synthesis_key(request))
                backend.model.generate.assert_not_called()
                backend._resolve_voice_state.assert_not_called()
                backend._resolve_conditioning_prompt.assert_not_called()
                self.assertEqual(list(Path(directory).iterdir()), [reference])


if __name__ == "__main__":
    unittest.main()
