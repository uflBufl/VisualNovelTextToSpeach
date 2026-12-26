import unittest
from threading import Event
from unittest.mock import Mock

import numpy as np

from vntts.audio.playback import (
    PlaybackOutcome,
    PlaybackStatus,
    PreparedPlayback,
)
from vntts.speech.backends.coqui.backend import XTTSVoiceRouterBackend
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry, CharacterVoiceRouter


class XTTSBackendTest(unittest.TestCase):
    def create_backend(self, *, clock=None):
        voice_router = Mock()
        voice_router.tts.sample_rate = 24_000
        voice_router.prepare_playback.return_value = PreparedPlayback(
            np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32),
            125.0,
            None,
            "fresh-generation",
            "live:coqui-xtts",
        )
        options = {} if clock is None else {"clock": clock}
        return XTTSVoiceRouterBackend(voice_router, **options), voice_router

    def test_exposes_the_wrapped_engine_underflow_status(self):
        voice_router = Mock()
        voice_router.tts.sample_rate = 24_000
        voice_router.tts.last_playback_underrun = True
        backend = XTTSVoiceRouterBackend(voice_router)

        self.assertTrue(backend.last_playback_underrun)

    def test_render_returns_typed_pcm_through_voice_router(self):
        backend, voice_router = self.create_backend(clock=iter((1.0, 1.125)).__next__)

        result = backend.render(
            SynthesisRequest(
                voice="Lucy",
                text="  Render   this. ",
                generation_profile="configured",
            )
        ).collect()

        self.assertEqual(result.pcm.shape, (4, 1))
        self.assertEqual(result.sample_rate, 24_000)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.timing.first_chunk_ms, 125.0)
        self.assertIsNone(result.limits.max_tokens)
        voice_router.prepare_playback.assert_called_once_with(
            "Lucy",
            "Render this.",
            synthesis_options=None,
            cache_policy=SynthesisCachePolicy.USE,
            cancellation=unittest.mock.ANY,
        )
        voice_router.play.assert_not_called()

    def test_reusing_xtts_backend_replaces_the_rendering_registry(self):
        backend, voice_router = self.create_backend()
        registry = CharacterVoiceRegistry(
            (CharacterVoice("Ana Florence", "Ana Florence"),)
        )
        backend.registry = registry
        self.assertIs(voice_router.registry, registry)

    def test_xtts_render_removes_only_the_final_synthesizer_padding(self):
        backend, voice_router = self.create_backend()
        speech = np.array([0.25, 0.0, -0.5], dtype=np.float32)
        padding = np.zeros(backend.trailing_padding_samples, dtype=np.float32)
        audio = np.concatenate((speech, padding, speech, padding))
        voice_router.prepare_playback.return_value = PreparedPlayback(
            audio, 12.0, None, "fresh-generation", "live:coqui-xtts"
        )
        result = backend.render(
            SynthesisRequest(voice="Narrator", text="Yes.")
        ).collect()
        np.testing.assert_array_equal(
            result.pcm[:, 0], np.concatenate((speech, padding, speech))
        )

    def test_named_profile_is_passed_as_explicit_synthesis_options(self):
        backend, voice_router = self.create_backend()

        backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Natural line.",
                generation_profile="natural",
            )
        ).collect()

        options = voice_router.prepare_playback.call_args.kwargs["synthesis_options"]
        self.assertEqual(options["temperature"], 0.85)
        self.assertFalse(options["split_sentences"])

    def test_play_and_speak_use_rendered_audio(self):
        engine = Mock(sample_rate=24_000)
        audio = np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32)
        engine.prepare_synthesis.return_value = PreparedPlayback(
            audio, 125.0, None, "fresh-generation", "live:coqui-xtts"
        )
        engine.play_prepared.return_value = PlaybackOutcome(
            PlaybackStatus.COMPLETED, 10.0
        )
        backend = XTTSVoiceRouterBackend(
            CharacterVoiceRouter(engine, narrator_speaker="Ana Florence")
        )

        self.assertTrue(backend.speak("Narrator", "Shared path."))

        engine.prepare_synthesis.assert_called_once()
        self.assertEqual(engine.prepare_synthesis.call_args.args, ("Shared path.",))
        self.assertEqual(
            engine.prepare_synthesis.call_args.kwargs["speaker"], "Ana Florence"
        )
        engine.play_prepared.assert_called_once()
        np.testing.assert_array_equal(
            engine.play_prepared.call_args.args[0].payload, audio
        )

    def test_cancelled_render_returns_no_pcm(self):
        backend, voice_router = self.create_backend()
        cancelled = Event()

        def prepare_playback(*_args, **_kwargs):
            cancelled.set()
            return PreparedPlayback(
                np.array([0.0, 0.5, 0.0], dtype=np.float32),
                5.0,
                None,
                "fresh-generation",
                "live:coqui-xtts",
                generation_completed=False,
            )

        voice_router.prepare_playback.side_effect = prepare_playback

        result = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Cancel this.",
                generation_profile="configured",
                cancellation=cancelled,
            )
        ).collect()

        self.assertEqual(result.completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(result.pcm.size, 0)
        self.assertFalse(
            backend.prepare_playback("Narrator", "Cancel this.").generation_completed
        )

    def test_seeded_xtts_render_is_rejected(self):
        backend, _voice_router = self.create_backend()

        with self.assertRaisesRegex(
            TTSConfigurationError,
            "does not expose deterministic seeded generation",
        ):
            backend.render(
                SynthesisRequest(
                    voice="Narrator",
                    text="Seeded.",
                    seed=3,
                    generation_profile="configured",
                )
            )
