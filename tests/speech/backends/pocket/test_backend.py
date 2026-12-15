import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.speech.backends.fakes import (
    FakeOutputStream,
    FakePocketModel,
    FakeStreamingAudioOutput,
    FakeTensor,
    _default_audio_output,
    check_prompt_replacement,
)
from vntts.audio.observer import playback_preparation_context
from vntts.audio.playback import (
    PlaybackStatus,
    replay_audio_capture_context,
)
from vntts.speech.backends.pocket.backend import (
    PocketTTSVoiceRouterBackend,
    activate_pocket_tts_runtime,
)
from vntts.speech.errors import AudioPlaybackError, TTSConfigurationError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class PocketTTSBackendTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def create_backend(
        self,
        registry=None,
        *,
        model=None,
        audio_output=_default_audio_output,
        cache_directory=None,
        model_name=None,
    ):
        model = model or FakePocketModel()
        if audio_output is _default_audio_output:
            audio_output = FakeStreamingAudioOutput()

        def export_state(state, path):
            Path(path).write_text(state, encoding="utf-8")

        backend = PocketTTSVoiceRouterBackend(
            registry or CharacterVoiceRegistry(),
            model_factory=Mock(return_value=model),
            model_name=model_name,
            state_exporter=export_state,
            audio_output=audio_output,
            voice_state_cache_directory=(
                cache_directory
                or Path(self.temporary_directory.name) / "voice-state-cache"
            ),
            persistent_audio_cache_directory=(
                Path(self.temporary_directory.name) / "audio-cache"
            ),
        )
        return backend, model, audio_output

    def test_variants_keep_generated_audio_and_voice_states_separate(self):
        default, _model, _output = self.create_backend()
        small, small_model, _output = self.create_backend(
            model_name="english_18m_2026-10"
        )
        request = SynthesisRequest(
            "Narrator", "A quiet morning.", generation_profile="default"
        )
        self.assertNotEqual(
            default.synthesis_key(request), small.synthesis_key(request)
        )
        self.assertNotEqual(
            default._voice_state_cache_path("Narrator", "alba"),
            small._voice_state_cache_path("Narrator", "alba"),
        )
        default.render(request).collect()
        result = small.render(request)
        result.collect()
        self.assertEqual(len(small_model.stream_calls), 1)
        self.assertEqual(small_model.prompt_calls, ["alba"])
        self.assertEqual(small.model_name, "english_18m_2026-10")

    def test_full_english_selection_preserves_legacy_cache_identity(self):
        legacy, _model, _output = self.create_backend()
        selected, _model, _output = self.create_backend(model_name="english_2026-10")
        request = SynthesisRequest(
            "Narrator", "An old saved line.", generation_profile="default"
        )
        self.assertEqual(legacy.synthesis_key(request), selected.synthesis_key(request))
        self.assertEqual(
            legacy._voice_state_cache_path("Narrator", "alba"),
            selected._voice_state_cache_path("Narrator", "alba"),
        )
        self.assertEqual(selected.model_name, "pocket-tts")

    def test_selected_model_loader_supplies_variant_presets(self):
        model = FakePocketModel()
        small_preset = Path(self.temporary_directory.name) / "small-alba.safetensors"
        pocket = SimpleNamespace(TTSModel=Mock(), export_model_state=Mock())
        with (
            patch("vntts.speech.backends.pocket.backend.activate_pocket_tts_runtime"),
            patch.dict(sys.modules, {"pocket_tts": pocket}),
            patch("vntts.speech.backends.pocket.model.verify_pocket_runtime_version"),
            patch(
                "vntts.speech.backends.pocket.model.load_prepared_pocket_model",
                return_value=(model, {"alba": small_preset}),
            ) as load,
        ):
            backend = PocketTTSVoiceRouterBackend(
                CharacterVoiceRegistry(),
                model_name="english_18m_2026-10",
                runtime_directory="runtime",
                voice_state_cache_directory=Path(self.temporary_directory.name)
                / "voices",
                persistent_audio_cache_directory=Path(self.temporary_directory.name)
                / "audio",
            )
        load.assert_called_once_with(
            pocket.TTSModel.load_model,
            explicit_runtime=True,
            model_name="english_18m_2026-10",
        )
        self.assertTrue(backend.prime("Narrator"))
        self.assertEqual(model.prompt_calls, [str(small_preset)])
        self.assertIn("english_18m_2026-10", backend._model_identity)

    def test_runtime_activation_requires_an_installed_private_environment(self):
        with TemporaryDirectory() as temporary_directory:
            missing_runtime = Path(temporary_directory) / "missing"

            with self.assertRaisesRegex(TTSConfigurationError, "uv sync --project"):
                activate_pocket_tts_runtime(missing_runtime)

    def test_preparation_phases_follow_real_voice_and_audio_cache_misses(self):
        backend, model, _output = self.create_backend()
        phases = []
        token = playback_preparation_context.set(phases.append)
        try:
            backend.render(
                SynthesisRequest(
                    "Narrator", "First line.", generation_profile="default"
                )
            ).collect()
            self.assertEqual(phases, ["preparing-voice", "generating-first-chunk"])
            phases.clear()
            backend.render(
                SynthesisRequest(
                    "Narrator", "First line.", generation_profile="default"
                )
            ).collect()
            self.assertEqual(phases, [])
            backend.render(
                SynthesisRequest(
                    "Narrator", "Another line.", generation_profile="default"
                )
            ).collect()
            self.assertEqual(phases, ["generating-first-chunk"])
        finally:
            playback_preparation_context.reset(token)
        self.assertEqual(len(model.prompt_calls), 1)
        self.assertEqual(len(model.stream_calls), 2)

    def test_closing_pocket_stream_cancels_and_drains_sdk_before_next_render(self):
        model = FakePocketModel()
        backend, _model, _output = self.create_backend(model=model)
        stream_done = Event()
        cancellation_event = Event()
        cancellation = SimpleNamespace(
            is_set=cancellation_event.is_set, set=cancellation_event.set
        )

        def sdk_stream(_state, _text, *, stop):
            self.assertIs(stop, cancellation)
            yield FakeTensor([0.1, 0.2])
            self.assertTrue(stop.is_set())
            self.assertTrue(backend.model_lock.locked())
            stream_done.set()

        with patch.object(model, "generate_audio_stream", side_effect=sdk_stream):
            stream = backend.render(
                SynthesisRequest(
                    "Narrator",
                    "Stop this.",
                    generation_profile="default",
                    cancellation=cancellation,
                )
            )
            next(stream)
            stream.close()

        self.assertTrue(stream_done.is_set())
        self.assertFalse(backend.model_lock.locked())
        self.assertIsNone(backend.active_generation_cancel)
        next_result = backend.render(
            SynthesisRequest("Narrator", "Continue.", generation_profile="default")
        ).collect()
        self.assertEqual(next_result.completion, SynthesisCompletion.COMPLETE)

    def test_streams_generated_chunks_without_waiting_for_full_waveform(self):
        backend, model, audio_output = self.create_backend()

        prepared = backend.prepare("Narrator", "  Hello   world. ")
        self.assertTrue(backend.play(prepared))

        self.assertEqual(model.stream_calls, [("state:alba", "Hello world.")])
        self.assertEqual(len(audio_output.streams), 1)
        self.assertEqual(len(audio_output.streams[0].writes), 1)
        self.assertEqual(audio_output.streams[0].writes[0].shape, (6, 1))
        self.assertEqual(audio_output.streams[0].options["samplerate"], 24_000)
        self.assertIsNotNone(backend.last_first_audio_ms)

    def test_reference_free_allowlisted_character_uses_embedded_pocket_voice(self):
        registry = CharacterVoiceRegistry([CharacterVoice("Hotelier", "anna")])
        backend, model, _audio_output = self.create_backend(registry)

        result = backend.render(
            SynthesisRequest(
                voice="Hotelier",
                text="Embedded voice.",
                generation_profile="default",
            )
        ).collect()

        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(model.stream_calls, [("state:anna", "Embedded voice.")])

    def test_prepared_reference_identity_matches_prompt_for_fresh_and_cached_audio(
        self,
    ):
        reference = Path(self.temporary_directory.name) / "hero.wav"
        reference.write_bytes(b"reference")
        backend, model, _audio_output = self.create_backend(
            CharacterVoiceRegistry(
                (CharacterVoice("Horropedia", "horropedia-reference", reference),)
            )
        )
        for character, key, source, kind in (
            ("Unknown", "narrator", "alba", "built-in"),
            (
                "Horropedia",
                "horropedia-reference",
                str(reference),
                "reference-1",
            ),
        ):
            with self.subTest(character=character):
                text = f"Line for {character}."
                prepared = backend.prepare(character, text)
                self.assertEqual(prepared.voice_key, key)
                self.assertEqual(prepared.voice_reference_id, f"voice:{key}:{kind}")
                backend.play(prepared)
                self.assertEqual(model.stream_calls[-1], (f"state:{source}", text))
                cached = backend.prepare(character, text)
                self.assertIsNotNone(cached.cached_audio)
                self.assertEqual(cached.voice_reference_id, prepared.voice_reference_id)

    def test_scoped_voice_keeps_reference_caches_and_registry_separate(self):
        root = Path(self.temporary_directory.name)
        original, selected = root / "original.wav", root / "selected.wav"
        original.write_bytes(b"original")
        selected.write_bytes(b"selected")
        registry = CharacterVoiceRegistry(
            (CharacterVoice("Horropedia", "same-speaker", original),)
        )
        backend, model, _audio_output = self.create_backend(registry)
        voice = CharacterVoice("Other role", "same-speaker", selected)
        scoped = backend.prepare_playback_with_voice("Horropedia", "Same line.", voice)
        self.assertEqual(
            scoped.payload.voice_reference_id, "voice:same-speaker:reference-1"
        )
        self.assertTrue(backend.play_prepared(scoped).successful)
        ordinary = backend.prepare_playback("Horropedia", "Same line.")
        self.assertIsNone(ordinary.payload.cached_audio)
        self.assertTrue(backend.play_prepared(ordinary).successful)
        self.assertEqual(
            model.stream_calls,
            [(f"state:{selected}", "Same line."), (f"state:{original}", "Same line.")],
        )
        self.assertIsNotNone(
            backend.prepare_playback_with_voice(
                "Horropedia", "Same line.", voice
            ).payload.cached_audio
        )
        self.assertEqual(registry.resolve("Horropedia").reference, original)
        self.assertIsNone(registry.resolve("Other role"))

    def test_render_returns_typed_pcm_without_opening_output_stream(self):
        backend, model, audio_output = self.create_backend()

        stream = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="  Render   this. ",
                generation_profile="default",
            )
        )
        chunks = list(stream)
        result = stream.result

        self.assertEqual(audio_output.streams, [])
        self.assertEqual(model.stream_calls, [("state:alba", "Render this.")])
        self.assertEqual([chunk.pcm.shape for chunk in chunks], [(3, 1), (3, 1)])
        self.assertEqual(result.pcm.shape, (6, 1))
        self.assertEqual(result.sample_rate, 24_000)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertIsNone(result.limits.max_tokens)
        self.assertIsNone(result.limits.max_audio_seconds)
        self.assertEqual(result.diagnostics.generation_profile, "default")
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")

    def test_render_only_backend_does_not_import_sounddevice(self):
        original_import = __import__

        def reject_sounddevice(name, *args, **kwargs):
            if name == "sounddevice":
                raise AssertionError("render-only construction imported sounddevice")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_sounddevice):
            backend, _model, audio_output = self.create_backend(audio_output=None)
            result = backend.render(
                SynthesisRequest(
                    voice="Narrator",
                    text="Offline Pocket render.",
                    generation_profile="default",
                )
            ).collect()

        self.assertIsNone(audio_output)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)

    def test_render_cancellation_returns_partial_pcm_without_caching(self):
        backend, model, audio_output = self.create_backend()
        cancellation = Event()
        stream = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Cancel this.",
                generation_profile="default",
                cancellation=cancellation,
            )
        )

        first = next(stream)
        cancellation.set()
        list(stream)

        self.assertEqual(audio_output.streams, [])
        self.assertEqual(stream.result.completion, SynthesisCompletion.CANCELLED)
        np.testing.assert_array_equal(stream.result.pcm, first.pcm)
        self.assertEqual(len(model.stream_calls), 1)
        self.assertEqual(
            backend.prepare("Narrator", "Cancel this.").cache_source,
            "fresh-generation",
        )

    def test_render_cache_policies_refresh_and_bypass_generation(self):
        backend, model, _audio_output = self.create_backend()
        base = {
            "voice": "Narrator",
            "text": "Cache this.",
            "generation_profile": "default",
        }

        backend.persistent_audio_cache.max_entries = 0
        disabled_request = SynthesisRequest(
            **{**base, "text": "Memory cache without durable storage."}
        )
        with patch.object(
            backend.persistent_cache_keys, "key", side_effect=AssertionError
        ):
            disabled = backend.render(disabled_request).collect()
            disabled_memory = backend.render(disabled_request).collect()
        self.assertFalse(backend.persistent_audio_cache.directory.exists())
        backend.persistent_audio_cache.max_entries = 256
        fresh = backend.render(SynthesisRequest(**base)).collect()
        memory = backend.render(SynthesisRequest(**base)).collect()
        refreshed = backend.render(
            SynthesisRequest(**base, cache_policy=SynthesisCachePolicy.REFRESH)
        ).collect()
        with patch.object(
            backend.persistent_cache_keys, "key", side_effect=AssertionError
        ):
            bypassed = backend.render(
                SynthesisRequest(**base, cache_policy=SynthesisCachePolicy.BYPASS)
            ).collect()

        self.assertEqual(fresh.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(memory.diagnostics.cache_source, "memory-cache")
        self.assertEqual(refreshed.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(bypassed.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(disabled.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(disabled_memory.diagnostics.cache_source, "memory-cache")
        self.assertEqual(len(model.stream_calls), 4)

    def test_zero_persistence_reuses_existing_wav_without_generation_or_disk_writes(
        self,
    ):
        backend, model, _audio_output = self.create_backend()
        request = SynthesisRequest(
            voice="Narrator", text="Saved expensive work.", generation_profile="default"
        )
        original = backend.render(request).collect()
        cache = backend.persistent_audio_cache
        saved_files = {
            path: path.read_bytes()
            for path in cache.directory.rglob("*")
            if path.is_file()
        }
        cache.max_entries = 0
        backend.audio_cache.clear()
        with (
            patch.object(
                model,
                "generate_audio_stream",
                side_effect=AssertionError("Must reuse saved WAV"),
            ),
            patch.object(
                cache.store,
                "put",
                side_effect=AssertionError("Persistence is disabled"),
            ),
        ):
            restored = backend.render(request).collect()
        self.assertEqual(restored.diagnostics.cache_source, "persistent-cache")
        np.testing.assert_allclose(restored.pcm, original.pcm, atol=1 / 32768)
        self.assertEqual(
            saved_files,
            {
                path: path.read_bytes()
                for path in cache.directory.rglob("*")
                if path.is_file()
            },
        )

    def test_seeded_pocket_render_is_rejected_instead_of_silently_ignored(self):
        backend, _model, _audio_output = self.create_backend()

        with self.assertRaisesRegex(
            TTSConfigurationError,
            "does not expose deterministic seeded generation",
        ):
            backend.render(
                SynthesisRequest(
                    voice="Narrator",
                    text="Seeded.",
                    seed=3,
                    generation_profile="default",
                )
            )

    def test_stream_prefill_collects_enough_audio_before_first_write(self):
        model = FakePocketModel()
        model.generate_audio_stream = Mock(
            return_value=iter(
                (
                    FakeTensor(np.zeros(1_200)),
                    FakeTensor(np.zeros(1_200)),
                    FakeTensor(np.zeros(1_200)),
                    FakeTensor(np.zeros(600)),
                )
            )
        )
        backend, _model, audio_output = self.create_backend(model=model)

        self.assertTrue(backend.speak("Narrator", "Buffered line."))

        writes = audio_output.streams[0].writes
        self.assertEqual(writes[0].shape, (4_200, 1))

    def test_playback_prefill_starts_at_250ms_then_keeps_natural_chunks(self):
        model = FakePocketModel()
        model.generate_audio_stream = Mock(
            return_value=iter(FakeTensor(np.zeros(1_200)) for _index in range(7))
        )
        backend, _model, audio_output = self.create_backend(model=model)

        self.assertTrue(backend.speak("Narrator", "Long buffered line."))

        self.assertEqual(
            [write.shape for write in audio_output.streams[0].writes],
            [(6_000, 1), (1_200, 1), (1_200, 1)],
        )

    def test_repeated_line_reuses_complete_audio_cache(self):
        backend, model, audio_output = self.create_backend()

        self.assertTrue(backend.speak("Narrator", "Same line."))
        self.assertTrue(backend.speak("Narrator", "Same line."))

        self.assertEqual(len(model.stream_calls), 1)
        self.assertEqual(len(audio_output.streams), 2)
        self.assertEqual(backend.last_synthesis_ms, 0.0)

    def test_playback_retains_unscaled_pcm_only_for_history_listener(self):
        backend, _model, audio_output = self.create_backend()
        backend.set_volume(0.5)
        prepared = backend.prepare_playback("Narrator", "Retain this line.")
        self.assertIsNone(backend.play_prepared(prepared).replay_audio)
        token = replay_audio_capture_context.set(True)
        try:
            outcome = backend.play_prepared(
                backend.prepare_playback("Narrator", "Retain this line.")
            )
        finally:
            replay_audio_capture_context.reset(token)

        self.assertTrue(outcome.replay_audio.complete)
        np.testing.assert_array_equal(
            outcome.replay_audio.pcm.reshape(-1),
            np.array([0.0, 0.25, -0.25, 0.1, -0.1, 0.0], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            audio_output.streams[-1].writes[0], outcome.replay_audio.pcm * 0.5
        )

    def test_interrupted_playback_retains_submitted_prefix_without_caching_it(self):
        backend, _model, _audio_output = self.create_backend()
        backend.stream_prefill_samples = 1
        original_write = FakeOutputStream.write

        def write_and_stop(stream, audio):
            result = original_write(stream, audio)
            backend.stop()
            return result

        token = replay_audio_capture_context.set(True)
        try:
            with patch.object(FakeOutputStream, "write", write_and_stop):
                outcome = backend.play_prepared(
                    backend.prepare_playback("Narrator", "Interrupted line.")
                )
        finally:
            replay_audio_capture_context.reset(token)

        self.assertEqual(outcome.status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(outcome.replay_audio.complete)
        np.testing.assert_array_equal(
            outcome.replay_audio.pcm.reshape(-1),
            np.array([0.0, 0.25, -0.25], dtype=np.float32),
        )
        self.assertEqual(
            backend.prepare_playback("Narrator", "Interrupted line.").cache_source,
            "fresh-generation",
        )

    def test_complete_audio_cache_survives_backend_restart(self):
        backend, first_model, _output = self.create_backend()
        self.assertTrue(backend.speak("Narrator", "Persistent line."))
        second_model = FakePocketModel()
        second_backend, _model, _output = self.create_backend(model=second_model)

        self.assertTrue(second_backend.speak("Narrator", "Persistent line."))

        self.assertEqual(len(first_model.stream_calls), 1)
        self.assertEqual(second_model.prompt_calls, [])
        self.assertEqual(second_model.stream_calls, [])

    def test_complete_audio_cache_survives_reference_copy_path_change(self):
        root = Path(self.temporary_directory.name)
        first_reference = root / "first-job" / "voice.wav"
        second_reference = root / "second-job" / "voice.wav"
        first_reference.parent.mkdir()
        second_reference.parent.mkdir()
        first_reference.write_bytes(b"identical reference audio")
        second_reference.write_bytes(first_reference.read_bytes())
        first_registry = CharacterVoiceRegistry(
            [CharacterVoice("Hero", "hero", first_reference)]
        )
        second_registry = CharacterVoiceRegistry(
            [CharacterVoice("Hero", "hero", second_reference)]
        )
        first_backend, first_model, _output = self.create_backend(first_registry)
        self.assertTrue(first_backend.speak("Hero", "Shared generated line."))
        second_model = FakePocketModel()
        second_backend, _model, _output = self.create_backend(
            second_registry,
            model=second_model,
        )

        self.assertTrue(second_backend.speak("Hero", "Shared generated line."))

        self.assertEqual(len(first_model.stream_calls), 1)
        self.assertEqual(second_model.stream_calls, [])

    def test_same_path_prompt_replacement_invalidates_audio_and_voice_state(self):
        root = Path(self.temporary_directory.name)
        reference = root / "hero.wav"
        reference.write_bytes(b"old prompt")
        registry = CharacterVoiceRegistry([CharacterVoice("Hero", "hero", reference)])
        model = FakePocketModel()
        model.get_state_for_audio_prompt = Mock(
            side_effect=lambda source: Path(source).read_text(encoding="utf-8")
        )
        backend, _model, _output = self.create_backend(registry, model=model)
        check_prompt_replacement(self, backend, reference)
        self.assertEqual(
            model.stream_calls,
            [
                ("old prompt", "Same line."),
                ("old prompt", "Another line."),
                ("new prompt", "Same line."),
            ],
        )
        self.assertEqual(model.get_state_for_audio_prompt.call_count, 2)

    def test_voice_state_is_exported_and_reloaded_after_restart(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference = root / "selone.wav"
            reference.touch()
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Selone", "selone", reference)]
            )
            first_backend, first_model, _output = self.create_backend(
                registry,
                cache_directory=root / "cache",
            )
            self.assertTrue(first_backend.prime("Selone"))

            second_model = FakePocketModel()
            second_backend, _model, _output = self.create_backend(
                registry,
                model=second_model,
                cache_directory=root / "cache",
            )
            self.assertTrue(second_backend.prime("Selone"))

        self.assertEqual(first_model.prompt_calls, [str(reference)])
        self.assertEqual(len(second_model.prompt_calls), 1)
        self.assertTrue(second_model.prompt_calls[0].endswith(".safetensors"))

    def test_playback_guard_prevents_opening_stream(self):
        backend, _model, audio_output = self.create_backend()
        prepared = backend.prepare("Narrator", "Stale line.")

        self.assertFalse(backend.play(prepared, playback_guard=lambda: False))

        self.assertEqual(audio_output.streams, [])

    def test_cancelled_playback_does_not_cache_completed_prefill(self):
        backend, model, _audio_output = self.create_backend()
        guard_values = iter([True, True, True, True, True, False, False])

        self.assertFalse(
            backend.speak(
                "Narrator",
                "Do not cache stale audio.",
                playback_guard=lambda: next(guard_values, False),
            )
        )

        self.assertEqual(len(model.stream_calls), 1)
        self.assertEqual(
            backend.prepare("Narrator", "Do not cache stale audio.").cache_source,
            "fresh-generation",
        )

    def test_legacy_pocket_play_normalizes_synthesis_failure(self):
        model = FakePocketModel()
        model.generate_audio_stream = Mock(side_effect=RuntimeError("stream failed"))
        backend, _model, _audio_output = self.create_backend(model=model)
        prepared = backend.prepare("Narrator", "Broken stream.")

        with self.assertRaisesRegex(AudioPlaybackError, "stream failed"):
            backend.play(prepared)

    def test_locked_voice_cloning_reports_actionable_setup(self):
        model = FakePocketModel()
        model.get_state_for_audio_prompt = Mock(
            side_effect=ValueError("accept the terms before using voice cloning")
        )
        backend, _model, _output = self.create_backend(model=model)

        with self.assertRaisesRegex(
            TTSConfigurationError,
            "Add voice cloning to Pocket TTS in Settings > Models",
        ):
            backend.prepare("Narrator", "Test.")

    def test_output_is_scaled_and_clipped_per_stream_chunk(self):
        backend, _model, _output = self.create_backend()
        backend.set_volume(0.5)

        prepared = backend._prepare_audio(np.array([np.nan, 3.0, -3.0]))

        self.assertTrue(np.all(np.isfinite(prepared)))
        self.assertLessEqual(float(np.max(np.abs(prepared))), 0.95)

    def test_stop_cancels_generation_and_aborts_admitted_pcm(self):
        backend, _model, audio_output = self.create_backend()
        backend.playback_active = True
        backend.active_generation_cancel = Event()
        stream = audio_output.OutputStream()
        backend.active_stream = stream

        self.assertTrue(backend.stop())

        self.assertTrue(backend.active_generation_cancel.is_set())
        self.assertTrue(stream.aborted)

    def test_cancelled_stream_is_drained_without_writing_later_chunks(self):
        backend, _model, audio_output = self.create_backend()
        stream = audio_output.OutputStream()
        generated = []

        def chunks():
            generated.append(1)
            yield FakeTensor([0.1, -0.1])
            backend.playback_stop.set()
            generated.append(2)
            yield FakeTensor([0.2, -0.2])
            generated.append(3)

        completed, underflowed, first_audio_ms = backend._write_chunks(
            stream, chunks(), None
        )

        self.assertFalse(completed)
        self.assertFalse(underflowed)
        self.assertIsNone(first_audio_ms)
        self.assertEqual(generated, [1, 2, 3])
        self.assertEqual(len(stream.writes), 1)


if __name__ == "__main__":
    unittest.main()
