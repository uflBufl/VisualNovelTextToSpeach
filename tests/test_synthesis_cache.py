import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from vntts.audio.cache import PersistentAudioCache
from vntts.speech_backend import (
    ChatterboxNanoVoiceRouterBackend,
    MossTTSVoiceRouterBackend,
    PocketTTSVoiceRouterBackend,
)
from vntts.speech_backend_runtime import SpeechCacheKeyFactory
from vntts.synthesis import SynthesisCachePolicy, SynthesisRequest
from vntts.voices import CharacterVoiceRegistry


class SynthesisKeyTest(unittest.TestCase):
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
                backend.narrator_reference = "alba"
                backend.speed = 1.0
                backend.language = "English"
                backend.generation_profile = (
                    "stable" if backend_type is MossTTSVoiceRouterBackend else "default"
                )
                backend.generation_options = {"temperature": 0.8}
                backend.streaming_first_chunk_frames = 4
                backend.streaming_interval = 0.25
                backend.persistent_audio_cache = PersistentAudioCache(
                    directory, sample_rate=16_000, max_entries=0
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
                backend._resolve_prompt_codes = Mock(
                    side_effect=AssertionError("loaded prompt codes")
                )
                if backend_type is not ChatterboxNanoVoiceRouterBackend:
                    backend._resolve_voice_source = Mock(
                        return_value=("narrator", Path(directory) / "reference.wav")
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
                backend._resolve_prompt_codes.assert_not_called()
                self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
