"""ZONOS conditioning, PCM ownership and native streaming cancellation."""

import threading
import unittest
import wave
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vntts.speech.backends.zonos.backend import (
    ZONOS_ANNOUNCEMENT_PROFILE,
    ZonosTTSVoiceRouterBackend,
    _GeneratedChunk,
    _reference_pcm,
    _ZonosMLXModel,
)
from vntts.speech.backends.zonos.model import ZONOS_MODEL
from vntts.speech.synthesis import SynthesisCompletion, SynthesisRequest
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.speech.worker.factories import create_zonos_worker_backend
from vntts.speech.worker.protocol import _asset_progress_document, _asset_progress_value
from vntts.speech.worker.registry import _REQUIRED_MODULES, backend_class
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class Model:
    sample_rate = 44_100

    def __init__(self):
        self.references = []
        self.requests = []
        self.closed = False
        self.finished = False
        self.limited = False

    def encode_reference_audio(self, source):
        self.references.append(source)
        return (source, len(self.references))

    def generate(self, **options):
        self.requests.append(options)
        self.finished = False
        try:
            yield _GeneratedChunk(np.full(100, 0.4, dtype=np.float32))
            if not options["cancelled"]():
                yield _GeneratedChunk(
                    np.full(100, -0.2, dtype=np.float32), self.limited
                )
                self.finished = True
        finally:
            self.closed = True

    def close(self):
        self.closed = True


class ZonosBackendTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.model = Model()

    def backend(self, registry=None, **options):
        backend = ZonosTTSVoiceRouterBackend(
            registry or CharacterVoiceRegistry(),
            model_factory=lambda *_args, **_options: self.model,
            persistent_audio_cache_directory=self.root / "audio",
            **options,
        )
        self.addCleanup(backend.shutdown)
        return backend

    def reference(self, name="reference.wav"):
        path = self.root / name
        path.write_bytes(b"reference")
        return path

    def test_render_startup_requires_settings_prepared_weights(self):
        from vntts.speech.errors import TTSConfigurationError

        for allow_download in (False, True):
            with (
                self.subTest(allow_download=allow_download),
                patch("vntts.speech.backends.zonos.backend.sys.platform", "darwin"),
                patch(
                    "vntts.speech.backends.zonos.model.zonos_model_files",
                    side_effect=TTSConfigurationError(
                        "Download ZONOS3-Mini in Settings > Models."
                    ),
                ) as files,
            ):
                with self.assertRaisesRegex(TTSConfigurationError, "Settings > Models"):
                    ZonosTTSVoiceRouterBackend(
                        CharacterVoiceRegistry(), allow_download=allow_download
                    )
                files.assert_called_once_with(allow_download=False, progress=None)

    def test_auto_speaker_is_available_without_reference_and_audio_is_unscaled(self):
        backend = self.backend(volume=0.1)
        request = SynthesisRequest("Narrator", "The ferry is leaving.", seed=12)
        stream = backend.render(request)
        first = next(stream)
        self.assertFalse(self.model.finished)
        np.testing.assert_array_equal(first.pcm[:, 0], np.full(100, 0.4, np.float32))
        result = stream.collect()
        self.assertIsNone(self.model.requests[0]["speaker"])
        self.assertEqual(self.model.requests[0]["seed"], 12)
        self.assertEqual(result.sample_rate, 44_100)
        self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
        self.assertEqual(result.diagnostics.backend, "zonos3-mini")
        cached = backend.render(request).collect()
        self.assertEqual(cached.diagnostics.cache_source, "memory-cache")
        self.assertEqual(backend.last_audio_source, "zonos3-mini:memory-cache")
        self.assertEqual(len(self.model.requests), 1)

    def test_narrator_and_unassigned_character_share_narrator_conditioning(self):
        reference = self.reference()
        backend = self.backend(narrator_reference=reference)
        for character in ("Narrator", "Unknown"):
            backend.render(SynthesisRequest(character, "A line.", seed=9)).collect()
        self.assertEqual(self.model.references, [str(reference.resolve())])
        self.assertEqual(len(self.model.requests), 1)

    def test_custom_character_reference_and_changed_content_invalidate_caches(self):
        reference = self.reference()
        registry = CharacterVoiceRegistry([CharacterVoice("Ada", "ada", reference)])
        backend = self.backend(registry)
        request = SynthesisRequest("Ada", "A line.", seed=5)
        key = backend.synthesis_key(request)
        backend.render(request).collect()
        first_speaker = self.model.requests[-1]["speaker"]
        reference.write_bytes(b"updated recording with different content")
        self.assertNotEqual(backend.synthesis_key(request), key)
        backend.render(request).collect()
        self.assertNotEqual(self.model.requests[-1]["speaker"], first_speaker)
        self.assertEqual(len(self.model.references), 2)
        self.assertNotEqual(
            backend.synthesis_key(request),
            backend.synthesis_key(SynthesisRequest("Ada", "A line.", seed=6)),
        )

    def test_cancellation_closes_incremental_generator_and_never_caches_partial_audio(
        self,
    ):
        backend = self.backend()
        cancelled = threading.Event()
        request = SynthesisRequest("Narrator", "A longer line.", cancellation=cancelled)
        stream = backend.render(request)
        next(stream)
        cancelled.set()
        result = stream.collect()
        self.assertEqual(result.completion, SynthesisCompletion.CANCELLED)
        self.assertTrue(self.model.closed)
        self.assertFalse(backend.audio_cache._values)
        self.assertFalse(backend.persistent_audio_cache.store.has_saved_entries())

    def test_limited_output_is_marked_and_not_cached(self):
        backend = self.backend()
        self.model.limited = True
        result = backend.render(SynthesisRequest("Narrator", "A line.")).collect()
        self.assertEqual(result.completion, SynthesisCompletion.LIMITED)
        self.assertFalse(backend.audio_cache._values)

    def test_speaker_announcements_do_not_reuse_unaligned_cached_audio(self):
        backend = self.backend()
        ordinary = SynthesisRequest("Narrator", "Unknown.")
        announcement = SynthesisRequest(
            "Narrator", "Unknown.", generation_profile=ZONOS_ANNOUNCEMENT_PROFILE
        )
        backend.render(ordinary).collect()
        self.assertNotEqual(
            backend.synthesis_key(ordinary), backend.synthesis_key(announcement)
        )
        result = backend.render(announcement).collect()
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        self.assertTrue(self.model.requests[-1]["announcement"])

        reopened = self.backend()
        result = reopened.render(announcement).collect()
        self.assertEqual(result.diagnostics.cache_source, "persistent-cache")
        self.assertEqual(len(self.model.requests), 2)

    def test_reference_decode_resamples_stereo_wav_without_ffmpeg(self):
        path = self.root / "stereo.wav"
        signal = np.column_stack((np.full(1600, 1000), np.full(1600, 3000))).astype(
            "<i2"
        )
        with wave.open(str(path), "wb") as writer:
            writer.setnchannels(2)
            writer.setsampwidth(2)
            writer.setframerate(16000)
            writer.writeframes(signal.tobytes())
        pcm = _reference_pcm(str(path))
        self.assertEqual(pcm.shape, (4410,))
        self.assertEqual(pcm.dtype, np.float32)
        self.assertAlmostEqual(float(np.mean(pcm[100:-100])), 2000 / 32768, places=4)


class NativeStreamingTests(unittest.TestCase):
    def test_native_rows_decode_before_completion_and_cancellation_aborts_job(self):
        released = threading.Event()
        produced = threading.Event()
        cancelled = threading.Event()
        jobs = []

        class Scheduler:
            def submit(self, fn, *args):
                return self.codec_submit(fn, *args)

            def codec_submit(self, fn, *args, **kwargs):
                future = Future()
                try:
                    future.set_result(fn(*args, **kwargs))
                except Exception as error:
                    future.set_exception(error)
                return future

            def enqueue(self, job):
                jobs.append(job)

                def produce():
                    job.sink(("row", [0], None))
                    produced.set()
                    released.wait(2)
                    if not job.aborted:
                        job.sink(("row", [1], 1))
                        job.sink(("done", None))

                threading.Thread(target=produce, daemon=True).start()

            def abort(self, job):
                job.aborted = True
                released.set()

        class Decoder:
            def __init__(self, *_args, **options):
                self.options = options

            def push(self, *_args):
                return np.full(10, 0.25, dtype=np.float32)

            def finish(self):
                return np.full(5, 0.1, dtype=np.float32)

        def new_job(plan, sampling, sink, stop_id, laci_hold):
            return SimpleNamespace(plan=plan, sink=sink, aborted=False)

        request = SimpleNamespace(
            decoder=None, stream_codebooks=2, stream_codebooks_scope="first"
        )
        plan = SimpleNamespace(
            request=request, prefill_rows=None, context_codes=None, max_tokens=50
        )
        native_decoder = SimpleNamespace(
            decode=Mock(), stream=lambda: object(), hop=2940, early_decode=True
        )
        model = _ZonosMLXModel.__new__(_ZonosMLXModel)
        model.scheduler = Scheduler()
        model.engine = SimpleNamespace(
            decoder_of=lambda _: native_decoder,
            output_gain=lambda *_: 1.0,
            config=SimpleNamespace(n_codebooks=2, audio_pad_id=1025, eoa_id=1024),
        )
        modules = {
            "zonos3.reference.synth": SimpleNamespace(
                Sampling=SimpleNamespace(from_request=lambda _: object())
            ),
            "zonos3.tts.audio": SimpleNamespace(
                output_pcm=lambda pcm, gain: pcm * gain
            ),
            "zonos3.tts.stream": SimpleNamespace(
                StreamDecoder=Decoder, StreamSettings=lambda: object()
            ),
            "zonos3_mlx.engine": SimpleNamespace(plan_request=lambda *_: plan),
            "zonos3_mlx.scheduler": SimpleNamespace(Job=new_job),
        }
        with patch.dict("sys.modules", modules):
            stream = model.generate(
                text="A line.",
                speaker=None,
                max_tokens=50,
                seed=9,
                cancelled=cancelled.is_set,
            )
            first = next(stream)
            self.assertTrue(produced.wait(1))
            self.assertFalse(released.is_set())
            np.testing.assert_array_equal(first.audio, np.full(10, 0.25, np.float32))
            cancelled.set()
            self.assertEqual(list(stream), [])
        self.assertTrue(jobs[0].aborted)
        self.assertTrue(released.is_set())


class ZonosWorkerTests(unittest.TestCase):
    def test_model_transfer_progress_roundtrip_preserves_model_bytes(self):
        from vntts.huggingface_assets import AssetProgress

        progress = AssetProgress(
            "downloading",
            "ZONOS3-Mini model",
            100,
            1000,
            0,
            3,
            reconstructed_bytes=400,
            percent=40,
            model_bytes=(500, 3000),
        )
        self.assertEqual(
            _asset_progress_value(_asset_progress_document(progress)), progress
        )

    def test_worker_factory_defers_runtime_and_forwards_local_asset_policy(self):
        backend = create_zonos_worker_backend(
            CharacterVoiceRegistry(),
            defer_startup=True,
            allow_download=False,
            generation_profile="default",
        )
        self.addCleanup(backend.shutdown)
        self.assertIsInstance(backend, IsolatedSpeechBackend)
        self.assertIsNone(backend.process)
        self.assertEqual(backend.generation_profile, "stable")
        self.assertFalse(backend.set_generation_profile("default"))
        self.assertTrue(backend.capabilities.streaming)
        announcement = backend.prepare_speaker_announcement("Unknown").payload
        self.assertEqual(announcement.text, "Unknown:")
        self.assertEqual(announcement.voice, "Narrator")
        self.assertEqual(announcement.generation_profile, ZONOS_ANNOUNCEMENT_PROFILE)
        dialogue = backend.prepare_playback("Narrator", "Unknown:").payload
        self.assertEqual(dialogue.generation_profile, "stable")
        backend.runtime_root = Path("runtime")
        self.assertFalse(backend._json_worker_options()["allow_download"])
        self.assertIs(backend_class("zonos3-mini"), ZonosTTSVoiceRouterBackend)
        self.assertTrue(
            {"zonos3_mlx", "zonos3", "mlx.core", "soundfile"}.issubset(
                _REQUIRED_MODULES["zonos3-mini"]
            )
        )
        self.assertTrue(create_zonos_worker_backend.supports_deferred_startup)

    def test_runtime_download_option_does_not_authorize_weight_downloads(self):
        backend = create_zonos_worker_backend(
            CharacterVoiceRegistry(), defer_startup=True, allow_download=True
        )
        self.addCleanup(backend.shutdown)
        backend.runtime_root = Path("runtime")
        self.assertFalse(backend._json_worker_options()["allow_download"])

    def test_benchmark_uses_shared_worker_and_pinned_model(self):
        from vntts.tts_benchmark import create_backend

        registry = CharacterVoiceRegistry()
        with patch("vntts.tts_benchmark.create_zonos_worker_backend") as factory:
            backend = factory.return_value
            backend.render = Mock()
            backend.registry = registry
            create_backend(
                "zonos3-mini",
                registry,
                "cache",
                model_name=ZONOS_MODEL,
                allow_download=False,
            )
        self.assertFalse(factory.call_args.kwargs["allow_download"])
        self.assertEqual(
            factory.call_args.kwargs["persistent_audio_cache_directory"],
            Path("cache/audio"),
        )
