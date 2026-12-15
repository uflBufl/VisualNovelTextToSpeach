import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np

from tests.speech.backends.fakes import (
    BlockingAudioOutput,
    CacheableChatterboxModel,
    CacheableConditionals,
    DtypePromotingChatterboxModel,
    FakeChatterboxModel,
    FakeStreamingAudioOutput,
    FakeTensor,
    _default_audio_output,
    check_prompt_replacement,
)
from vntts.audio.playback import (
    PlaybackStatus,
    PreparedPlayback,
    replay_audio_capture_context,
)
from vntts.speech.backends.chatterbox.backend import (
    ChatterboxNanoVoiceRouterBackend,
    activate_chatterbox_runtime,
    configure_cpu_synthesis_threads,
    select_torch_device,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class ChatterboxNanoBackendTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_runtime_activation_requires_an_installed_private_environment(self):
        with TemporaryDirectory() as temporary_directory:
            missing_runtime = Path(temporary_directory) / "missing"

            with self.assertRaisesRegex(TTSConfigurationError, "uv sync --project"):
                activate_chatterbox_runtime(missing_runtime)

    def test_runtime_activation_prepends_private_site_packages(self):
        with TemporaryDirectory() as temporary_directory:
            runtime = Path(temporary_directory)
            if sys.platform == "win32":
                site_packages = runtime / "Lib" / "site-packages"
            else:
                site_packages = (
                    runtime
                    / "lib"
                    / f"python{sys.version_info.major}.{sys.version_info.minor}"
                    / "site-packages"
                )
            site_packages.mkdir(parents=True)

            try:
                result = activate_chatterbox_runtime(runtime)
                self.assertEqual(result, site_packages.resolve())
                self.assertEqual(sys.path[0], str(site_packages.resolve()))
            finally:
                if str(site_packages.resolve()) in sys.path:
                    sys.path.remove(str(site_packages.resolve()))

    def create_backend(
        self,
        registry,
        model=None,
        audio_output=_default_audio_output,
        conditioning_cache_directory=None,
    ):
        model = model or FakeChatterboxModel()
        if audio_output is _default_audio_output:
            audio_output = Mock()
        model_factory = Mock(return_value=model)
        torch_module = Mock()
        torch_module.cuda.is_available.return_value = False
        torch_module.backends.mps.is_available.return_value = False
        backend = ChatterboxNanoVoiceRouterBackend(
            registry,
            model_factory=model_factory,
            torch_module=torch_module,
            audio_output=audio_output,
            conditioning_cache_directory=conditioning_cache_directory,
            persistent_audio_cache_directory=(
                Path(self.temporary_directory.name) / "audio-cache"
            ),
        )
        model_factory.assert_called_once_with(device="cpu", nano=True)
        return backend, model

    def test_uses_measured_cpu_path_when_only_apple_metal_is_available(self):
        torch_module = Mock()
        torch_module.cuda.is_available.return_value = False
        torch_module.backends.mps.is_available.return_value = True

        self.assertEqual(select_torch_device(torch_module), "cpu")

    def test_cpu_backend_disables_synthesis_during_playback(self):
        backend, _model = self.create_backend(CharacterVoiceRegistry())

        self.assertFalse(backend.capabilities.concurrent_prepare_and_play)

    def test_configured_narrator_reference_overrides_embedded_default(self):
        with TemporaryDirectory() as temporary_directory:
            reference = Path(temporary_directory) / "narrator.wav"
            reference.touch()
            model = FakeChatterboxModel()
            backend, model = self.create_backend(CharacterVoiceRegistry(), model=model)
            backend.narrator_reference = reference

            self.assertTrue(backend.prime("Narrator"))
            backend.prepare("Narrator", "Once upon a time.")
            backend.prepare("Unknown", "Another line.")
            backend.narrator_reference = None
            backend.prepare("Narrator", "Once upon a time.")

        self.assertEqual(model.prepared_references, [str(reference)])
        self.assertEqual(model.generated[-1], ("default narrator", "Once upon a time."))

    def test_reference_loudness_normalization_preserves_model_input_dtype(self):
        with TemporaryDirectory() as temporary_directory:
            reference = Path(temporary_directory) / "narrator.wav"
            reference.touch()
            model = DtypePromotingChatterboxModel()
            backend, model = self.create_backend(CharacterVoiceRegistry(), model=model)
            backend.narrator_reference = reference

            backend.prepare("Narrator", "Once upon a time.")

        self.assertEqual(model.prepared_references, [str(reference)])
        self.assertEqual(
            model.norm_loudness(np.ones(1, dtype=np.float32), 24_000).dtype,
            np.float64,
        )

    def test_reserves_cpu_threads_for_ocr_and_playback(self):
        torch_module = Mock()
        torch_module.get_num_threads.return_value = 6

        self.assertTrue(configure_cpu_synthesis_threads(torch_module))
        torch_module.set_num_threads.assert_called_once_with(4)

    def test_live_mode_reduces_cpu_synthesis_to_two_threads(self):
        torch_module = Mock()
        torch_module.cuda.is_available.return_value = False
        torch_module.get_num_threads.return_value = 6
        backend = ChatterboxNanoVoiceRouterBackend(
            CharacterVoiceRegistry(),
            model_factory=Mock(return_value=FakeChatterboxModel()),
            torch_module=torch_module,
            audio_output=Mock(),
        )

        backend.set_live_mode_active(True)
        backend.set_live_mode_active(False)

        self.assertEqual(
            [call.args[0] for call in torch_module.set_num_threads.call_args_list],
            [4, 2, 6],
        )

    def test_output_underflow_disables_concurrent_prefetch(self):
        audio_output = FakeStreamingAudioOutput()
        audio_output.write_results = [True]
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(),
            audio_output=audio_output,
        )

        backend.play(np.zeros(100, dtype=np.float32))

        self.assertTrue(backend.last_playback_underrun)
        self.assertFalse(backend.capabilities.concurrent_prepare_and_play)

    def test_reuses_persistent_conditioning_when_returning_to_a_voice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            alice_reference = root / "alice.wav"
            bob_reference = root / "bob.wav"
            alice_reference.touch()
            bob_reference.touch()
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice("Alice", "alice", alice_reference),
                    CharacterVoice("Bob", "bob", bob_reference),
                ]
            )
            backend, model = self.create_backend(registry)

            backend.prepare("Alice", "First line.")
            backend.prepare("Bob", "Second line.")
            backend.prepare("Alice", "Third line.")

        self.assertEqual(
            model.prepared_references,
            [str(alice_reference), str(bob_reference)],
        )
        self.assertEqual(model.generated[0][0], model.generated[2][0])
        self.assertNotEqual(model.generated[0][0], model.generated[1][0])

    def test_reuses_conditioning_after_backend_restart(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            reference = root / "alice.wav"
            reference.touch()
            registry = CharacterVoiceRegistry(
                [CharacterVoice("Alice", "alice", reference)]
            )
            first_model = CacheableChatterboxModel()
            first_backend, _model = self.create_backend(
                registry,
                model=first_model,
                conditioning_cache_directory=root / "cache",
            )
            self.assertTrue(first_backend.prime("Alice"))

            second_model = CacheableChatterboxModel()
            second_backend, _model = self.create_backend(
                registry,
                model=second_model,
                conditioning_cache_directory=root / "cache",
            )
            self.assertTrue(second_backend.prime("Alice"))
            second_backend.prepare("Alice", "Read from the restored voice.")

        self.assertEqual(first_model.prepared_references, [str(reference)])
        self.assertEqual(second_model.prepared_references, [])
        self.assertTrue(second_model.generated[0][0].value.endswith("@cpu"))

    def test_repeated_line_uses_audio_cache(self):
        backend, model = self.create_backend(CharacterVoiceRegistry())

        first = backend.prepare("Narrator", "Same line.")
        second = backend.prepare("Narrator", "Same line.")

        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(model.generated), 1)
        self.assertEqual(backend.last_synthesis_ms, 0.0)

    def test_same_path_prompt_replacement_invalidates_audio_and_conditioning(self):
        root = Path(self.temporary_directory.name)
        reference = root / "hero.wav"
        reference.write_bytes(b"old prompt")
        registry = CharacterVoiceRegistry([CharacterVoice("Hero", "hero", reference)])
        model = CacheableChatterboxModel()

        def prepare_conditionals(source):
            model.conds = CacheableConditionals(
                Path(source).read_text(encoding="utf-8")
            )

        model.prepare_conditionals = Mock(side_effect=prepare_conditionals)
        backend, _model = self.create_backend(
            registry, model=model, conditioning_cache_directory=root / "conditioning"
        )
        check_prompt_replacement(self, backend, reference)
        self.assertEqual(
            [(conds.value, text) for conds, text in model.generated],
            [
                ("old prompt", "Same line."),
                ("old prompt", "Another line."),
                ("new prompt", "Same line."),
            ],
        )
        self.assertEqual(model.prepare_conditionals.call_count, 2)

    def test_render_returns_typed_pcm_without_playback(self):
        audio_output = Mock()
        backend, model = self.create_backend(
            CharacterVoiceRegistry(),
            audio_output=audio_output,
        )

        result = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="  Render   this. ",
                generation_profile="default",
            )
        ).collect()

        self.assertEqual(model.generated, [("default narrator", "Render this.")])
        self.assertEqual(result.pcm.shape, (4, 1))
        self.assertEqual(result.sample_rate, 24_000)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertIsNone(result.limits.max_tokens)
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        audio_output.play.assert_not_called()

    def test_render_only_backend_does_not_import_sounddevice(self):
        original_import = __import__

        def reject_sounddevice(name, *args, **kwargs):
            if name == "sounddevice":
                raise AssertionError("render-only construction imported sounddevice")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=reject_sounddevice):
            backend, _model = self.create_backend(
                CharacterVoiceRegistry(),
                audio_output=None,
            )
            result = backend.render(
                SynthesisRequest(
                    voice="Narrator",
                    text="Offline Chatterbox render.",
                    generation_profile="default",
                )
            ).collect()

        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)

    def test_render_cache_policies_refresh_and_bypass_generation(self):
        backend, model = self.create_backend(CharacterVoiceRegistry())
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
        self.assertEqual(len(model.generated), 4)

    def test_zero_persistence_reuses_existing_wav_without_generation_or_disk_writes(
        self,
    ):
        backend, model = self.create_backend(CharacterVoiceRegistry())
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
                model, "generate", side_effect=AssertionError("Must reuse saved WAV")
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

    def test_cancelled_generation_is_not_returned_or_cached(self):
        cancelled = Event()
        model = FakeChatterboxModel()

        def generate(text):
            model.generated.append((model.conds, text))
            cancelled.set()
            return FakeTensor([[0.0, 0.25, -0.25, 0.0]])

        model.generate = generate
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(),
            model=model,
        )
        request = SynthesisRequest(
            voice="Narrator",
            text="Cancel this.",
            generation_profile="default",
            cancellation=cancelled,
        )

        result = backend.render(request).collect()
        cancelled.clear()
        retry = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Cancel this.",
                generation_profile="default",
            )
        ).collect()

        self.assertEqual(result.completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(result.pcm.size, 0)
        self.assertEqual(retry.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(len(model.generated), 2)

    def test_seeded_chatterbox_render_is_rejected(self):
        backend, _model = self.create_backend(CharacterVoiceRegistry())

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

    def test_audio_cache_survives_backend_restart(self):
        registry = CharacterVoiceRegistry()
        first_backend, first_model = self.create_backend(registry)
        first_backend.prepare("Narrator", "Persistent line.")
        second_model = FakeChatterboxModel()
        second_backend, _model = self.create_backend(registry, model=second_model)

        second_backend.prepare("Narrator", "Persistent line.")

        self.assertEqual(len(first_model.generated), 1)
        self.assertEqual(second_model.generated, [])

    def test_playback_guard_prevents_stale_audio(self):
        audio_output = Mock()
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(),
            audio_output=audio_output,
        )

        self.assertFalse(
            backend.play(np.zeros(10, dtype=np.float32), playback_guard=lambda: False)
        )
        audio_output.play.assert_not_called()

    def test_chatterbox_stop_interrupts_only_its_active_typed_call(self):
        audio_output = BlockingAudioOutput()
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(), audio_output=audio_output
        )
        prepared = PreparedPlayback(
            np.zeros(10, dtype=np.float32),
            5.0,
            5.0,
            "fresh-generation",
            "live:chatterbox-nano",
        )
        outcomes = []
        thread = Thread(target=lambda: outcomes.append(backend.play_prepared(prepared)))
        thread.start()
        self.assertTrue(audio_output.entered_write.wait(timeout=1))

        self.assertTrue(backend.stop())
        self.assertFalse(audio_output.streams[0].aborted)
        audio_output.release_write.set()
        thread.join(timeout=1)

        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertFalse(backend.stop())

    def test_play_uses_backend_sample_rate_and_volume(self):
        audio_output = FakeStreamingAudioOutput()
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(),
            audio_output=audio_output,
        )
        backend.set_volume(0.5)

        self.assertTrue(backend.play(np.array([0.0, 1.0, 1.0, 0.0])))

        stream = audio_output.streams[0]
        played_audio = np.concatenate(stream.writes)
        self.assertEqual(stream.options["samplerate"], 24_000)
        self.assertLessEqual(float(np.max(played_audio)), 0.5)

    def test_play_resamples_nano_audio_to_the_native_output_rate(self):
        audio_output = FakeStreamingAudioOutput()
        audio_output.sample_rate = 48_000
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(),
            audio_output=audio_output,
        )

        backend.play(np.linspace(-0.5, 0.5, 24_000, dtype=np.float32))

        stream = audio_output.streams[0]
        played_audio = np.concatenate(stream.writes)
        self.assertEqual(stream.options["samplerate"], 48_000)
        self.assertGreaterEqual(len(played_audio), 47_999)
        self.assertLessEqual(float(np.max(np.abs(played_audio))), 0.95)

    def test_history_retains_original_pcm_before_volume_and_output_resampling(self):
        audio_output = FakeStreamingAudioOutput()
        audio_output.sample_rate = 48_000
        backend, _model = self.create_backend(
            CharacterVoiceRegistry(), audio_output=audio_output
        )
        backend.set_volume(0.5)
        pcm = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
        prepared = PreparedPlayback(pcm, None, None, "test", "test")
        token = replay_audio_capture_context.set(True)
        try:
            outcome = backend.play_prepared(prepared)
        finally:
            replay_audio_capture_context.reset(token)

        self.assertTrue(outcome.replay_audio.complete)
        self.assertEqual(outcome.replay_audio.sample_rate, 24_000)
        np.testing.assert_array_equal(outcome.replay_audio.pcm.reshape(-1), pcm)

    def test_playback_removes_invalid_samples_dc_offset_and_clipping(self):
        backend, _model = self.create_backend(CharacterVoiceRegistry())

        prepared = backend._prepare_audio(
            np.array([np.nan, 2.0, 2.0, 2.0, np.inf, -2.0, -2.0, -2.0])
        )

        self.assertTrue(np.all(np.isfinite(prepared)))
        self.assertLessEqual(float(np.max(np.abs(prepared))), 0.95)
