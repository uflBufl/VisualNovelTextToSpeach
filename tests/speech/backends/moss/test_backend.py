import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock, patch

import numpy as np

from vntts.audio.control import PlaybackPause, playback_pause_context
from vntts.audio.playback import PlaybackStatus, replay_audio_capture_context
from vntts.audio.store import AudioCatalogError
from vntts.speaker_announcements import MOSS_ANNOUNCEMENT_INSTRUCTION
from vntts.speech.backends.moss.backend import (
    MossTTSVoiceRouterBackend,
    activate_moss_tts_runtime,
)
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.profiles import normalize_speech_language
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
    moss_generation_limits,
    normalize_short_trailing_ellipsis,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry

_default_audio_output = object()


class FakeMossResult:
    def __init__(self, audio, token_count=1):
        self.audio = np.asarray(audio, dtype=np.float32)
        self.token_count = token_count


class FakeMossModel:
    sample_rate = 48_000

    def __init__(self):
        self.encoded_references = []
        self.generate_calls = []

    def encode_reference_audio(self, reference):
        self.encoded_references.append(reference)
        return f"codes:{reference}"

    def generate(self, **arguments):
        self.generate_calls.append(arguments)
        yield FakeMossResult([[0.0, 0.2, -0.2], [0.0, -0.2, 0.2]])
        yield FakeMossResult([[0.1, 0.0], [-0.1, 0.0]])


class CoordinatedMossModel(FakeMossModel):
    def __init__(self):
        super().__init__()
        self.second_chunk_ready = Event()

    def generate(self, **arguments):
        self.generate_calls.append(arguments)
        yield FakeMossResult([[0.0, 0.2, -0.2], [0.0, -0.2, 0.2]])
        self.second_chunk_ready.set()
        yield FakeMossResult([[0.1, 0.0], [-0.1, 0.0]])


class EndlessMossModel(FakeMossModel):
    sample_rate = 10

    def generate(self, **arguments):
        self.generate_calls.append(arguments)
        while True:
            yield FakeMossResult(np.full(10, 0.1, dtype=np.float32))


class BudgetedMossModel(FakeMossModel):
    def __init__(self, *, sampled_eos):
        super().__init__()
        self.sampled_eos = sampled_eos
        self.closed = False

    def generate(self, **arguments):
        self.generate_calls.append(arguments)
        try:
            yield FakeMossResult([0.1, 0.2], token_count=4)
            remaining_frames = arguments["max_tokens"] - 4 - int(self.sampled_eos)
            yield FakeMossResult([0.1, 0.2], token_count=remaining_frames)
            yield FakeMossResult(np.empty((0, 2)), token_count=0)
        finally:
            self.closed = True


class ErrorAfterFirstMossModel(FakeMossModel):
    def generate(self, **arguments):
        self.generate_calls.append(arguments)
        yield FakeMossResult([[0.0, 0.2], [0.0, -0.2]])
        raise RuntimeError("generation was closed")


class FakeOutputStream:
    def __init__(self, owner, **options):
        self.owner = owner
        self.options = options
        self.writes = []
        self.aborted = False

    def __enter__(self):
        self.owner.streams.append(self)
        return self

    def __exit__(self, _type, _value, _traceback):
        return False

    def write(self, audio):
        self.writes.append(np.asarray(audio))
        return False

    def abort(self):
        self.aborted = True


class FakeAudioOutput:
    def __init__(self):
        self.streams = []

    def OutputStream(self, **options):
        return FakeOutputStream(self, **options)


class CoordinatedOutputStream(FakeOutputStream):
    def write(self, audio):
        if not self.writes:
            self.owner.generated_while_first_chunk_played = (
                self.owner.model.second_chunk_ready.wait(0.5)
            )
        return super().write(audio)


class CoordinatedAudioOutput(FakeAudioOutput):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.generated_while_first_chunk_played = False

    def OutputStream(self, **options):
        return CoordinatedOutputStream(self, **options)


class BlockingOutputStream(FakeOutputStream):
    def write(self, audio):
        self.owner.write_started.set()
        self.owner.release_write.wait(timeout=1)
        return super().write(audio)

    def abort(self):
        super().abort()
        if self.owner.abort_unblocks:
            self.owner.release_write.set()


class BlockingAudioOutput(FakeAudioOutput):
    def __init__(self, *, abort_unblocks=True):
        super().__init__()
        self.abort_unblocks = abort_unblocks
        self.write_started = Event()
        self.release_write = Event()

    def OutputStream(self, **options):
        return BlockingOutputStream(self, **options)


class FailingOutputStream(FakeOutputStream):
    def __enter__(self):
        if self.owner.failure_stage == "open":
            raise RuntimeError("device open failed")
        return super().__enter__()

    def write(self, audio):
        if self.owner.failure_stage == "write":
            raise RuntimeError("device write failed")
        return super().write(audio)


class FailingAudioOutput(FakeAudioOutput):
    def __init__(self, failure_stage):
        super().__init__()
        self.failure_stage = failure_stage

    def OutputStream(self, **options):
        return FailingOutputStream(self, **options)


class MossTTSBackendTest(unittest.TestCase):
    def test_real_loader_requires_codec_before_model_is_ready(self):
        with TemporaryDirectory() as root:
            model_dir = Path(root).resolve()
            codec_dir = model_dir / "audio_tokenizer"
            codec_dir.mkdir()
            model = Mock(sample_rate=48000)
            loader = Mock(return_value=model)
            backend = object.__new__(MossTTSVoiceRouterBackend)
            backend.model_name = str(model_dir)
            mx = SimpleNamespace()
            utils = SimpleNamespace(
                DEFAULT_ALLOW_PATTERNS=[],
                get_model_name_parts=lambda name: [name],
                _is_local_path=lambda source: Path(source).is_absolute(),
            )
            modules = {
                "mlx": SimpleNamespace(core=mx),
                "mlx.core": mx,
                "mlx_audio.tts": SimpleNamespace(load=loader),
                "mlx_audio.utils": utils,
                "mlx_audio.codec.models.moss_audio_tokenizer.moss_audio_tokenizer": SimpleNamespace(
                    _is_audio_tokenizer_dir=lambda path: path == codec_dir
                ),
                "mlx_audio.tts.models.moss_tts.config": SimpleNamespace(
                    DEFAULT_AUDIO_TOKENIZER_REPO="fallback/codec"
                ),
            }
            with (
                patch("vntts.speech.backends.moss.backend.activate_moss_tts_runtime"),
                patch(
                    "vntts.speech.backends.moss.compat.install_moss_quantized_codec_compat"
                ),
                patch.dict(sys.modules, modules),
                self.assertLogs(
                    "vntts.speech.backends.moss.mlx_assets", level="INFO"
                ) as logs,
            ):
                progress = []
                self.assertIs(backend._load_model(None, None, progress.append), model)
                self.assertEqual(
                    progress,
                    [
                        "Loading MOSS model",
                        "Loading MOSS codec",
                    ],
                )
                self.assertIn(str(model_dir), "\n".join(logs.output))
                self.assertIn(str(codec_dir), "\n".join(logs.output))
                loader.assert_called_once_with(
                    model_dir, lazy=False, model_name_parts=[str(model_dir)]
                )
                model._ensure_audio_tokenizer.assert_called_once_with(
                    source=str(codec_dir)
                )
                model._ensure_audio_tokenizer.side_effect = OSError("invalid weights")
                with self.assertRaisesRegex(
                    TTSConfigurationError, "MOSS codec .*invalid weights"
                ):
                    backend._load_model(None, None)
                loader.side_effect = ValueError("bad model config")
                with self.assertRaisesRegex(
                    TTSConfigurationError, "MOSS model .*bad model config"
                ):
                    backend._load_model(None, None)

    def test_hub_file_scan_only_reports_download_for_uncached_bytes(self):
        from vntts.speech.backends.moss.mlx_assets import open_asset

        class Progress:
            def __init__(self, *, unit, total):
                self.total = total

            def refresh(self):
                pass

        with TemporaryDirectory() as root:
            for required_bytes in (0, 128):
                with self.subTest(required_bytes=required_bytes):

                    def snapshot(repo, *, allow_patterns, tqdm_class, token):
                        self.assertEqual(token, "shared-login")
                        tqdm_class(unit="files", total=1).refresh()
                        transfer = tqdm_class(unit="B", total=required_bytes)
                        transfer.refresh()
                        transfer.refresh()
                        return root

                    progress = []
                    with (
                        patch.dict(
                            sys.modules,
                            {
                                "mlx_audio.utils": SimpleNamespace(
                                    _is_local_path=lambda _: False
                                ),
                            },
                        ),
                        patch(
                            "vntts.huggingface_auth.hub_download_token",
                            return_value="shared-login",
                        ),
                        patch("huggingface_hub.snapshot_download", snapshot),
                        patch("huggingface_hub.utils.tqdm.tqdm", Progress),
                        self.assertLogs(
                            "vntts.speech.backends.moss.mlx_assets", level="INFO"
                        ) as logs,
                        open_asset(
                            "codec", "example/codec", ["*.json"], progress.append
                        ) as snapshot_dir,
                    ):
                        self.assertEqual(snapshot_dir, Path(root).resolve())
                    expected = ["Resolving MOSS codec example/codec..."]
                    if required_bytes:
                        expected.append("Downloading MOSS codec example/codec...")
                    expected.append("Loading MOSS codec example/codec")
                    self.assertEqual(progress, expected)
                    self.assertIn(str(snapshot_dir), "\n".join(logs.output))

    def test_cached_asset_reports_model_identity_without_snapshot_path(self):
        from vntts.speech.backends.moss.mlx_assets import open_asset

        with TemporaryDirectory() as root:
            progress = []
            with (
                patch.dict(
                    sys.modules,
                    {
                        "mlx_audio.utils": SimpleNamespace(
                            _is_local_path=lambda _: False
                        )
                    },
                ),
                patch(
                    "vntts.speech.catalog.cached_remote_model", return_value=Path(root)
                ),
                patch(
                    "vntts.speech.backends.moss.mlx_assets.download_snapshot"
                ) as download,
                self.assertLogs(
                    "vntts.speech.backends.moss.mlx_assets", level="INFO"
                ) as logs,
                open_asset(
                    "codec", "example/codec", ["*.json"], progress.append
                ) as asset,
            ):
                self.assertEqual(asset, Path(root).resolve())
            self.assertEqual(progress, ["Loading MOSS codec example/codec"])
            self.assertIn(str(asset), "\n".join(logs.output))
            download.assert_not_called()

    def test_constructor_keeps_subclass_profiles_and_late_volume_setter(self):
        class CheckedBackend(MossTTSVoiceRouterBackend):
            _generation_profiles: ClassVar = {"custom": {"audio_temperature": 1.2}}

            def set_volume(self, volume):
                self.setter_model = self.model
                self.setter_volume = volume
                super().set_volume(volume)

        model = FakeMossModel()
        backend = CheckedBackend(
            CharacterVoiceRegistry(),
            volume=1,
            generation_profile="custom",
            model_factory=Mock(return_value=model),
            persistent_audio_cache_directory=self.root / "cache",
        )
        self.assertEqual(backend.generation_profile, "custom")
        self.assertEqual(backend.generation_options, {"audio_temperature": 1.2})
        self.assertIs(backend.setter_model, model)
        self.assertIs(type(backend.setter_volume), int)

    def test_invalid_configuration_never_activates_runtime_or_loads_model(self):
        invalid_options = [
            {"volume": value}
            for value in (True, "0.5", None, -0.1, 1.1, float("nan"), float("inf"))
        ] + [{"generation_profile": "chaotic"}]
        for options in invalid_options:
            for injected in (False, True):
                with self.subTest(options=options, injected=injected):
                    factory = Mock()
                    with (
                        patch(
                            "vntts.speech.backends.moss.backend.activate_moss_tts_runtime"
                        ) as activate,
                        self.assertRaises(TTSConfigurationError),
                    ):
                        MossTTSVoiceRouterBackend(
                            CharacterVoiceRegistry(),
                            model_factory=factory if injected else None,
                            **options,
                        )
                    activate.assert_not_called()
                    factory.assert_not_called()

    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.narrator_reference = self.root / "narrator.wav"
        self.narrator_reference.touch()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def create_backend(
        self,
        *,
        model=None,
        registry=None,
        narrator_reference=None,
        prompt_cache_directory=None,
        audio_output=_default_audio_output,
        generation_profile="stable",
        playback_consumer_join_timeout=5.0,
    ):
        model = model or FakeMossModel()
        model_factory = Mock(return_value=model)
        if audio_output is _default_audio_output:
            audio_output = FakeAudioOutput()
        resolved_narrator_reference = (
            None
            if narrator_reference is False
            else self.narrator_reference
            if narrator_reference is None
            else narrator_reference
        )

        def save_codes(codes, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(codes, encoding="utf-8")

        backend = MossTTSVoiceRouterBackend(
            registry or CharacterVoiceRegistry(),
            narrator_reference=resolved_narrator_reference,
            language="en",
            model_factory=model_factory,
            audio_output=audio_output,
            prompt_cache_directory=(
                prompt_cache_directory or self.root / "prompt-cache"
            ),
            persistent_audio_cache_directory=self.root / "audio-cache",
            prompt_code_loader=lambda path: path.read_text(encoding="utf-8"),
            prompt_code_saver=save_codes,
            array_evaluator=lambda _value: None,
            generation_profile=generation_profile,
            playback_consumer_join_timeout=playback_consumer_join_timeout,
        )
        model_factory.assert_called_once_with(backend.model_name, lazy=False)
        return backend, model, audio_output

    def test_streams_stereo_audio_with_realtime_buffering(self):
        backend, model, output = self.create_backend()

        prepared = backend.prepare("Narrator", "  Hello   Timekeeper. ")
        self.assertEqual(prepared.cache_source, "fresh-generation")
        self.assertTrue(backend.play(prepared))

        self.assertEqual(len(model.generate_calls), 1)
        call = model.generate_calls[0]
        self.assertEqual(call["text"], "Hello Timekeeper.")
        self.assertEqual(call["language"], "English")
        self.assertEqual(call["mode"], "generation")
        self.assertTrue(call["do_sample"])
        self.assertEqual(call["audio_temperature"], 1.7)
        self.assertEqual(call["audio_top_p"], 0.8)
        self.assertEqual(call["audio_top_k"], 25)
        self.assertEqual(call["audio_repetition_penalty"], 1.0)
        self.assertTrue(call["stream"])
        self.assertEqual(call["streaming_first_chunk_frames"], 4)
        self.assertEqual(call["streaming_interval"], 0.25)
        self.assertEqual(call["max_tokens"], prepared.max_tokens)
        self.assertEqual(output.streams[0].options["samplerate"], 48_000)
        self.assertEqual(output.streams[0].options["channels"], 2)
        self.assertEqual(output.streams[0].writes[0].shape, (3, 2))
        self.assertIsNotNone(backend.last_first_audio_ms)

    def test_history_retains_original_stereo_pcm_from_the_playback_consumer(self):
        backend, _model, output = self.create_backend()
        backend.set_volume(0.5)
        token = replay_audio_capture_context.set(True)
        try:
            outcome = backend.play_prepared(
                backend.prepare_playback("Narrator", "Retained stereo line.")
            )
        finally:
            replay_audio_capture_context.reset(token)

        self.assertTrue(outcome.successful)
        self.assertTrue(outcome.replay_audio.complete)
        self.assertEqual(outcome.replay_audio.sample_rate, 48_000)
        np.testing.assert_array_equal(
            np.concatenate(output.streams[0].writes), outcome.replay_audio.pcm * 0.5
        )

    def test_render_returns_typed_pcm_without_opening_an_audio_device(self):
        backend, model, output = self.create_backend()

        stream = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Render this line.",
                seed=7,
                generation_profile="natural",
            )
        )
        chunks = list(stream)
        result = stream.result

        self.assertEqual(output.streams, [])
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.sample_rate, 48_000)
        self.assertEqual(result.pcm.shape, (5, 2))
        self.assertEqual([chunk.index for chunk in chunks], [0, 1])
        self.assertTrue(all(chunk.sample_rate == 48_000 for chunk in chunks))
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(result.diagnostics.generation_profile, "natural")
        self.assertEqual(result.diagnostics.seed, 7)
        self.assertEqual(
            result.limits,
            backend.render(
                SynthesisRequest(
                    voice="Narrator",
                    text="Render this line.",
                    seed=7,
                    generation_profile="natural",
                )
            )
            .collect()
            .limits,
        )
        self.assertEqual(len(model.generate_calls), 1)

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
                    text="Offline MOSS render.",
                )
            ).collect()

        self.assertIsNone(audio_output)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)

    def test_render_cancellation_returns_partial_pcm_without_caching_it(self):
        backend, model, output = self.create_backend()
        cancelled = Event()
        stream = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Cancel this line.",
                cancellation=cancelled,
            )
        )

        first = next(stream)
        cancelled.set()
        remaining = list(stream)

        self.assertEqual(output.streams, [])
        self.assertEqual(remaining, [])
        self.assertEqual(stream.result.completion, SynthesisCompletion.CANCELLED)
        np.testing.assert_array_equal(stream.result.pcm, first.pcm)
        self.assertEqual(len(model.generate_calls), 1)
        self.assertEqual(
            backend.prepare("Narrator", "Cancel this line.").cache_source,
            "fresh-generation",
        )

    def test_render_cancellation_keeps_typed_result_when_generator_raises(self):
        backend, _model, _output = self.create_backend(model=ErrorAfterFirstMossModel())
        cancelled = Event()
        stream = backend.render(
            SynthesisRequest(
                voice="Narrator",
                text="Cancel while closing.",
                cancellation=cancelled,
            )
        )

        next(stream)
        cancelled.set()
        list(stream)

        self.assertEqual(stream.result.completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(stream.result.diagnostics.chunk_count, 1)

    def test_bypass_cache_renders_each_seeded_request_fresh(self):
        primed_backend, _model, _output = self.create_backend()
        primed_backend.prime("Narrator")
        backend, model, _output = self.create_backend()
        initialization = Mock()
        model._ensure_audio_tokenizer = initialization.ensure_codec
        backend._mlx = SimpleNamespace(random=initialization.random)
        request = SynthesisRequest(
            voice="Narrator",
            text="Retry this line.",
            seed=11,
            cache_policy=SynthesisCachePolicy.BYPASS,
        )

        with patch.object(backend, "_persistent_cache_key", side_effect=AssertionError):
            first = backend.render(request).collect()
            second = backend.render(request).collect()

        self.assertEqual(first.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(second.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(model.encoded_references, [])
        self.assertEqual(len(model.generate_calls), 2)
        self.assertEqual(
            initialization.mock_calls,
            [unittest.mock.call.ensure_codec(), unittest.mock.call.random.seed(11)] * 2,
        )

        backend.persistent_audio_cache.max_entries = 0
        disabled_request = SynthesisRequest(
            voice="Narrator", text="Memory cache without durable storage."
        )
        with patch.object(backend, "_persistent_cache_key", side_effect=AssertionError):
            disabled = backend.render(disabled_request).collect()
            memory = backend.render(disabled_request).collect()
        self.assertEqual(disabled.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(memory.diagnostics.cache_source, "memory-cache")

    def test_refresh_cache_skips_read_then_replaces_reusable_audio(self):
        backend, model, _output = self.create_backend()
        base = {
            "voice": "Narrator",
            "text": "Refresh this line.",
            "seed": 5,
        }

        first = backend.render(SynthesisRequest(**base)).collect()
        refreshed = backend.render(
            SynthesisRequest(**base, cache_policy=SynthesisCachePolicy.REFRESH)
        ).collect()
        reused = backend.render(SynthesisRequest(**base)).collect()

        self.assertEqual(first.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(refreshed.diagnostics.cache_source, "fresh-generation")
        self.assertEqual(reused.diagnostics.cache_source, "memory-cache")
        self.assertEqual(len(model.generate_calls), 2)

    def test_render_reports_missed_eos_limit_without_caching_partial_audio(self):
        model = EndlessMossModel()
        backend, _model, output = self.create_backend(model=model)

        result = backend.render(
            SynthesisRequest(voice="Narrator", text="I, erhm ...")
        ).collect()

        self.assertEqual(output.streams, [])
        self.assertEqual(result.completion, SynthesisCompletion.LIMITED)
        self.assertLessEqual(
            len(result.pcm),
            round(model.sample_rate * result.limits.max_audio_seconds),
        )
        self.assertEqual(
            backend.prepare("Narrator", "I, erhm ...").cache_source,
            "fresh-generation",
        )

    def test_render_distinguishes_token_exhaustion_from_eos_on_last_step(self):
        request = SynthesisRequest("Narrator", "Wait.")
        for sampled_eos in (False, True):
            with self.subTest(sampled_eos=sampled_eos):
                model = BudgetedMossModel(sampled_eos=sampled_eos)
                backend, _, _ = self.create_backend(model=model)

                result = backend.render(request).collect()

                self.assertEqual(len(result.pcm), 4)
                self.assertEqual(result.limits.max_tokens, 38)
                self.assertEqual(model.generate_calls[0]["max_tokens"], 38)
                self.assertTrue(model.closed)
                self.assertIs(
                    result.completion,
                    SynthesisCompletion.COMPLETE
                    if sampled_eos
                    else SynthesisCompletion.LIMITED,
                )
                self.assertEqual(
                    backend.prepare("Narrator", "Wait.").cache_source,
                    "memory-cache" if sampled_eos else "fresh-generation",
                )

    def test_interrupted_render_releases_lock_with_its_frame_retained(self):
        for outcome in ("limited", "cancelled", "closed", "failed"):
            with self.subTest(outcome=outcome):
                model = (
                    EndlessMossModel()
                    if outcome == "limited"
                    else ErrorAfterFirstMossModel()
                    if outcome == "failed"
                    else FakeMossModel()
                )
                backend, _model, _output = self.create_backend(model=model)
                cancelled = Event()
                stream = backend.render(
                    SynthesisRequest(
                        voice="Narrator", text="Retry this.", cancellation=cancelled
                    )
                )
                frame = stream._producer.gi_frame
                try:
                    next(stream)
                    if outcome == "closed":
                        stream.close()
                    elif outcome == "failed":
                        with self.assertRaises(TTSSynthesisError):
                            stream.collect()
                    else:
                        if outcome == "cancelled":
                            cancelled.set()
                        result = stream.collect()
                        self.assertEqual(result.completion.value, outcome)
                    self.assertIsNone(backend.active_generation)
                    self.assertFalse(backend.model_lock.locked())
                    cancelled.clear()
                    self.assertEqual(
                        backend.prepare("Narrator", "Retry this.").cache_source,
                        "fresh-generation",
                    )
                finally:
                    stream.close()
                    frame.clear()

    def test_cache_key_computes_generation_limits_once(self):
        backend = object.__new__(MossTTSVoiceRouterBackend)
        backend.generation_profile = "stable"
        backend.generation_options = {"audio_temperature": 1.7}
        backend.speed = 1.0
        backend.language = "en"
        backend.streaming_first_chunk_frames = 12
        backend.streaming_interval = 8
        backend.persistent_cache_keys = Mock()
        backend.persistent_cache_keys.key.return_value = "same-key"
        text = "Keep this complete sentence."
        limits = moss_generation_limits(text)
        with patch(
            "vntts.speech.backends.streaming.moss_generation_limits",
            wraps=moss_generation_limits,
        ) as count:
            key = backend._persistent_cache_key(
                "voice", text, Path("reference.wav"), seed=123
            )
        count.assert_called_once_with(text)
        self.assertEqual(key, "same-key")
        backend.persistent_cache_keys.key.assert_called_once_with(
            voice_key="voice",
            source_identity="reference.wav",
            text=text,
            speed=1.0,
            language="en",
            generation_profile="stable",
            audio_temperature=1.7,
            seed=123,
            max_tokens=limits[0],
            max_audio_seconds=limits[1],
            streaming_first_chunk_frames=12,
            streaming_interval=8,
        )

    def test_short_text_has_a_bounded_generation_budget_in_cache_identity(self):
        backend, _model, _output = self.create_backend()
        backend.persistent_cache_keys.key = Mock(return_value="bounded-key")

        prepared = backend.prepare("Narrator", "I, erhm ...")

        self.assertEqual(prepared.text, "I, erhm ...")
        self.assertEqual(normalize_short_trailing_ellipsis("Wait..."), "Wait.")
        self.assertEqual(
            normalize_short_trailing_ellipsis("I, erhm ..."),
            "I, erhm ...",
        )
        self.assertEqual(
            normalize_short_trailing_ellipsis("I don't know yet..."),
            "I don't know yet...",
        )
        self.assertEqual(
            (prepared.max_tokens, prepared.max_audio_seconds),
            moss_generation_limits("I, erhm ..."),
        )
        self.assertEqual(prepared.max_audio_seconds, 3.0)
        self.assertEqual(prepared.max_tokens, 38)
        self.assertEqual(prepared.persistent_cache_key, "bounded-key")
        cache_settings = backend.persistent_cache_keys.key.call_args.kwargs
        self.assertEqual(cache_settings["audio_temperature"], 1.7)
        self.assertEqual(cache_settings["max_tokens"], prepared.max_tokens)
        self.assertEqual(
            cache_settings["max_audio_seconds"],
            prepared.max_audio_seconds,
        )

    def test_natural_sentences_have_bounded_slow_cadence_reserve(self):
        self.assertEqual(
            moss_generation_limits("Wait for me now.")[1], 5.166666666666666
        )
        self.assertEqual(
            moss_generation_limits("The poachers shove her forward, and they set off."),
            (107, 8.5),
        )
        self.assertEqual(moss_generation_limits("word " * 100), (865, 2.5 + 100 / 1.5))
        self.assertEqual(moss_generation_limits("word " * 300), (1126, 90.0))

    def test_missed_eos_is_cut_at_the_text_length_audio_budget(self):
        model = EndlessMossModel()
        backend, _model, output = self.create_backend(model=model)

        prepared = backend.prepare("Narrator", "I, erhm ...")
        self.assertTrue(backend.play(prepared))

        written_samples = sum(len(chunk) for chunk in output.streams[0].writes)
        self.assertLessEqual(
            written_samples,
            round(model.sample_rate * prepared.max_audio_seconds),
        )
        self.assertTrue(backend.last_generation_limited)
        self.assertEqual(
            backend.prepare("Narrator", "I, erhm ...").cache_source,
            "fresh-generation",
        )

    def test_expressive_profile_uses_upstream_moss_sampling_temperature(self):
        backend, model, _output = self.create_backend(generation_profile="expressive")

        self.assertTrue(backend.speak("Narrator", "An expressive line."))

        self.assertEqual(model.generate_calls[0]["audio_temperature"], 1.7)

    def test_switching_profile_invalidates_in_memory_generated_audio(self):
        backend, model, _output = self.create_backend()
        self.assertTrue(backend.speak("Narrator", "The same line."))

        self.assertTrue(backend.set_generation_profile("natural"))
        self.assertTrue(backend.speak("Narrator", "The same line."))

        self.assertEqual(len(model.generate_calls), 2)
        self.assertEqual(model.generate_calls[-1]["audio_temperature"], 1.2)

    def test_invalid_generation_profile_is_actionable(self):
        with self.assertRaisesRegex(
            TTSConfigurationError,
            "Unknown MOSS-TTS voice profile",
        ):
            self.create_backend(generation_profile="chaotic")

    def test_generates_next_chunk_while_current_chunk_is_playing(self):
        model = CoordinatedMossModel()
        output = CoordinatedAudioOutput(model)
        backend, _model, _output = self.create_backend(
            model=model,
            audio_output=output,
        )

        self.assertTrue(backend.speak("Narrator", "Keep streaming."))

        self.assertTrue(output.generated_while_first_chunk_played)

    def test_stream_keeps_writing_after_an_underrun(self):
        backend, _model, output = self.create_backend()
        write_chunk = backend._write_stream_chunk

        def underflow_once(stream, audio):
            write_chunk(stream, audio)
            return len(stream.writes) == 1

        with patch.object(backend, "_write_stream_chunk", side_effect=underflow_once):
            outcome = backend.play_prepared(
                backend.prepare_playback("Narrator", "Keep every chunk.")
            )

        self.assertTrue(outcome.successful)
        self.assertTrue(outcome.underflowed)
        self.assertEqual(len(output.streams[0].writes), 2)
        np.testing.assert_array_equal(
            np.concatenate(output.streams[0].writes), backend.last_generated_audio
        )

    def test_repeated_line_reuses_complete_stereo_audio_cache(self):
        backend, model, output = self.create_backend()

        first = backend.prepare("Narrator", "Same line.")
        self.assertEqual(first.cache_source, "fresh-generation")
        self.assertTrue(backend.play(first))
        second = backend.prepare("Narrator", "Same line.")
        self.assertEqual(second.cache_source, "memory-cache")
        self.assertTrue(backend.play(second))

        self.assertEqual(len(model.generate_calls), 1)
        self.assertEqual(len(output.streams), 2)
        self.assertEqual(backend.last_synthesis_ms, 0.0)

    def test_single_stereo_frame_from_persistent_cache_keeps_two_channels(self):
        backend, model, output = self.create_backend()
        first = backend.prepare("Narrator", "One stereo frame.")
        expected = np.array([[0.1, -0.1]], dtype=np.float32)
        backend.persistent_audio_cache.put(first.persistent_cache_key, expected)

        cached = backend.prepare("Narrator", "One stereo frame.")
        self.assertEqual(cached.cache_source, "persistent-cache")
        self.assertTrue(backend.play(cached))

        self.assertEqual(model.generate_calls, [])
        self.assertEqual(output.streams[0].options["channels"], 2)
        expected_pcm16 = np.floor(expected * 32768) / 32768
        np.testing.assert_array_equal(output.streams[0].writes[0], expected_pcm16)

    def test_name_instruction_reaches_moss_and_separates_both_audio_caches(self):
        backend, model, _ = self.create_backend()
        text = "Vertin."
        ordinary = backend.prepare_playback("Narrator", text)
        self.assertTrue(backend.play_prepared(ordinary).successful)
        cue = MOSS_ANNOUNCEMENT_INSTRUCTION
        name = backend.prepare_playback("Narrator", text, instruction=cue)
        self.assertEqual(name.cache_source, "fresh-generation")
        self.assertTrue(backend.play_prepared(name).successful)
        self.assertNotIn("instruction", model.generate_calls[0])
        self.assertEqual(model.generate_calls[1]["instruction"], cue)
        self.assertEqual(model.generate_calls[1]["text"], text)
        self.assertNotEqual(
            name.payload.persistent_cache_key, ordinary.payload.persistent_cache_key
        )
        reopened, _, _ = self.create_backend()
        saved = reopened.prepare_playback("Narrator", text, instruction=cue)
        self.assertEqual(saved.cache_source, "persistent-cache")
        with self.assertRaises(TTSConfigurationError):
            reopened.prepare_playback("Narrator", text, instruction="Scene context")

    def test_complete_audio_cache_survives_backend_restart(self):
        first_backend, first_model, _output = self.create_backend()
        first = first_backend.prepare("Narrator", "Persistent line.")
        self.assertTrue(first_backend.play(first))

        second_model = FakeMossModel()
        second_backend, _model, _output = self.create_backend(model=second_model)
        second = second_backend.prepare("Narrator", "Persistent line.")

        self.assertEqual(first.cache_source, "fresh-generation")
        self.assertEqual(second.cache_source, "persistent-cache")
        self.assertTrue(second_backend.play(second))
        self.assertEqual(len(first_model.generate_calls), 1)
        self.assertEqual(second_model.generate_calls, [])

    def test_offline_backend_reuses_saved_wav_without_new_intermediate_writes(self):
        backend, model, _output = self.create_backend()
        request = SynthesisRequest(voice="Narrator", text="Saved work.")
        key = backend.synthesis_key(request)
        cache = backend.persistent_audio_cache
        saved = cache.put(key, np.asarray([0.1, -0.1, 0.2], dtype=np.float32))
        self.assertIsNotNone(saved)
        identity = saved.stat()
        cache.max_entries = 0
        with patch.object(cache.store, "put", side_effect=AssertionError("raw write")):
            result = backend.render(request).collect()
        self.assertEqual(result.diagnostics.cache_source, "persistent-cache")
        self.assertEqual(model.generate_calls, [])
        self.assertEqual(model.encoded_references, [])
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(saved.stat().st_ino, identity.st_ino)
        self.assertEqual(list(cache.directory.glob("*.npy")), [])

    def test_missing_paid_wav_never_reaches_model_or_conditioning(self):
        backend, model, _output = self.create_backend()
        request = SynthesisRequest(voice="Narrator", text="Saved paid work.")
        cache = backend.persistent_audio_cache
        saved = cache.put(backend.synthesis_key(request), [0.1, -0.1])
        saved.unlink()
        with self.assertRaises(AudioCatalogError):
            backend.render(request).collect()
        self.assertEqual(model.generate_calls, [])
        self.assertEqual(model.encoded_references, [])

    def test_prompt_codes_survive_backend_restart(self):
        first_backend, first_model, _output = self.create_backend()
        self.assertTrue(first_backend.prime("Narrator"))

        second_model = FakeMossModel()
        second_backend, _model, _output = self.create_backend(model=second_model)
        self.assertTrue(second_backend.prime("Narrator"))

        self.assertEqual(
            first_model.encoded_references,
            [str(self.narrator_reference.resolve())],
        )
        self.assertEqual(second_model.encoded_references, [])
        self.assertEqual(
            second_backend.prompt_audio_codes[
                second_backend._resolve_conditioning("Narrator").cache_identity
            ],
            f"codes:{self.narrator_reference.resolve()}",
        )

    def test_changed_reference_invalidates_both_live_audio_and_prompt_codes(self):
        backend, model, _output = self.create_backend()
        path = self.narrator_reference
        path.write_bytes(b"first")
        info = path.stat()
        model.encode_reference_audio = Mock(
            side_effect=lambda source: Path(source).read_text()
        )
        request = SynthesisRequest(voice="Narrator", text="Same line.")
        key = backend.synthesis_key(request)
        self.assertEqual(
            key, backend._persistent_cache_key("narrator", request.text, path)
        )
        first = backend.render(request).collect()
        self.assertEqual(first.diagnostics.cache_source, "fresh-generation")
        self.assertFalse(backend.prime("Narrator"))
        path.write_bytes(b"other")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
        self.assertNotEqual(backend.synthesis_key(request), key)
        second = backend.prepare(request.voice, request.text)
        self.assertEqual(second.cache_source, "fresh-generation")
        self.assertEqual(second.prompt_audio_codes, "other")
        self.assertEqual(model.encode_reference_audio.call_count, 2)

    def test_character_reference_is_encoded_instead_of_narrator(self):
        reference = self.root / "matilda.wav"
        reference.touch()
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Matilda", "matilda", reference)]
        )
        backend, model, _output = self.create_backend(registry=registry)

        backend.prepare("Matilda", "Bonjour!")

        self.assertEqual(model.encoded_references, [str(reference.resolve())])

    def test_unknown_character_falls_back_to_narrator_reference(self):
        backend, model, _output = self.create_backend()

        backend.prepare("Hotelier", "Welcome to the hotel.")

        self.assertEqual(
            model.encoded_references,
            [str(self.narrator_reference.resolve())],
        )

    def test_missing_narrator_reference_is_actionable(self):
        backend, _model, _output = self.create_backend(narrator_reference=False)

        with self.assertRaisesRegex(
            TTSConfigurationError,
            "requires a narrator reference",
        ):
            backend.prepare("Narrator", "Once upon a time.")

    def test_stop_aborts_admitted_pcm_without_waiting_for_the_producer(self):
        backend, _model, output = self.create_backend()
        backend.playback_active = True
        stream = output.OutputStream()
        backend.active_stream = stream

        self.assertTrue(backend.stop())

        self.assertTrue(stream.aborted)

    def test_stream_drain_timeout_excludes_a_long_pause(self):
        backend, model, _output = self.create_backend()
        prepared = backend.prepare_playback("Narrator", "Keep the buffered ending.")
        now = [0.0]
        pause = PlaybackPause()
        consumer = Mock()
        consumer.is_alive.side_effect = (True, True, False, False)

        with (
            patch("vntts.audio.control.monotonic", side_effect=lambda: now[0]),
            patch(
                "vntts.speech.backends.streaming.Thread", return_value=consumer
            ) as thread,
        ):
            pause.set_paused(True)

            def join(*, timeout):
                self.assertLessEqual(timeout, 0.1)
                if now[0] == 0:
                    now[0] = 3600.0
                else:
                    pause.set_paused(False)
                    thread.call_args.kwargs["args"][5]["completed"] = True

            consumer.join.side_effect = join
            token = playback_pause_context.set(pause)
            try:
                outcome = backend.play_prepared(prepared)
            finally:
                playback_pause_context.reset(token)

        self.assertEqual(outcome.status, PlaybackStatus.COMPLETED)
        self.assertEqual(consumer.join.call_count, 2)
        self.assertFalse(backend.playback_stop.is_set())
        self.assertEqual(len(model.generate_calls), 1)

    def test_stop_unblocks_the_owner_of_a_blocked_stream(self):
        output = BlockingAudioOutput()
        backend, _model, _output = self.create_backend(audio_output=output)
        prepared = backend.prepare_playback("Narrator", "Stop this stream.")
        outcomes = []
        thread = Thread(target=lambda: outcomes.append(backend.play_prepared(prepared)))
        thread.start()
        self.assertTrue(output.write_started.wait(timeout=1))

        self.assertTrue(backend.stop())
        self.assertTrue(output.streams[0].aborted)
        thread.join(timeout=1)

        self.assertFalse(thread.is_alive())
        self.assertEqual(outcomes[0].status, PlaybackStatus.INTERRUPTED)
        self.assertIsNone(backend.active_stream)
        self.assertFalse(backend.playback_active)

    def test_ignored_cancellation_fails_but_retains_stream_ownership(self):
        output = BlockingAudioOutput(abort_unblocks=False)
        backend, _model, _output = self.create_backend(
            audio_output=output,
            playback_consumer_join_timeout=0.01,
        )
        prepared = backend.prepare_playback("Narrator", "Blocked stream.")

        outcome = backend.play_prepared(prepared)

        self.assertEqual(outcome.status, PlaybackStatus.FAILED)
        self.assertIn("remains active", outcome.error)
        self.assertIsNotNone(backend.active_stream)
        self.assertTrue(backend.playback_active)
        retry = backend.play_prepared(prepared)
        self.assertEqual(retry.status, PlaybackStatus.FAILED)
        output.release_write.set()
        for _index in range(100):
            if backend.active_stream is None:
                break
            Event().wait(0.001)
        self.assertIsNone(backend.active_stream)

    def test_legacy_moss_play_preserves_synthesis_error_type(self):
        backend, _model, _output = self.create_backend(model=ErrorAfterFirstMossModel())
        prepared = backend.prepare("Narrator", "Broken generation.")

        with self.assertRaisesRegex(TTSSynthesisError, "generation was closed"):
            backend.play(prepared)

    def test_device_open_and_write_errors_are_failed_not_interrupted(self):
        for stage in ("open", "write"):
            with self.subTest(stage=stage):
                backend, _model, _output = self.create_backend(
                    audio_output=FailingAudioOutput(stage)
                )
                prepared = backend.prepare_playback("Narrator", "Device error.")

                outcome = backend.play_prepared(prepared)

                self.assertEqual(outcome.status, PlaybackStatus.FAILED)
                self.assertIn(f"device {stage} failed", outcome.error)

    def test_runtime_activation_requires_private_environment(self):
        with TemporaryDirectory() as temporary_directory:
            missing_runtime = Path(temporary_directory) / "missing"
            machine = SimpleNamespace(machine="arm64")
            with (
                patch("vntts.speech.backends.moss.backend.sys.platform", "darwin"),
                patch(
                    "vntts.speech.backends.moss.backend.os.uname",
                    return_value=machine,
                    create=True,
                ),
                self.assertRaisesRegex(TTSConfigurationError, "uv sync --project"),
            ):
                activate_moss_tts_runtime(missing_runtime)

    def test_runtime_import_failure_reports_actual_cause(self):
        import_module = __import__

        def importing(name, *args, **kwargs):
            if name == "mlx.core":
                raise ImportError("[metal::load_device] No Metal device available")
            return import_module(name, *args, **kwargs)

        with (
            patch(
                "vntts.speech.backends.moss.backend.activate_moss_tts_runtime",
                return_value=Path("runtime"),
            ),
            patch("builtins.__import__", side_effect=importing),
            self.assertRaisesRegex(
                TTSConfigurationError, "No Metal device available"
            ) as raised,
        ):
            MossTTSVoiceRouterBackend(CharacterVoiceRegistry())
        self.assertNotIn("uv sync", str(raised.exception))

    def test_runtime_reports_unsupported_platform(self):
        unsupported = "win32" if sys.platform != "win32" else "linux"
        with (
            patch("vntts.speech.backends.moss.backend.sys.platform", unsupported),
            self.assertRaisesRegex(TTSConfigurationError, "Apple Silicon"),
        ):
            activate_moss_tts_runtime()

    def test_language_codes_are_expanded_for_v15(self):
        self.assertEqual(normalize_speech_language("en"), "English")
        self.assertEqual(normalize_speech_language("fr"), "French")
        self.assertEqual(normalize_speech_language(None), "English")


if __name__ == "__main__":
    unittest.main()
