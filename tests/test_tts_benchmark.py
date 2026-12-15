import hashlib
import json
import os
import unittest
import wave
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from tests.symlink_support import symlink_or_skip
from vntts.bounded_cache import BoundedCache
from vntts.speech.contracts import SpeechBackendCapabilities
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.tts_benchmark import (
    benchmark_backend,
    benchmark_seconds_per_audio_minute,
    create_backend,
    load_tts_benchmark_corpus,
    main,
    write_report,
    write_wav,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class FakeBackend:
    capabilities = SpeechBackendCapabilities(True, False, True)
    sample_rate = 4

    def __init__(self):
        self.primed = []
        self.stop_calls = 0

    def prime(self, character):
        self.primed.append(character)

    def prepare(self, character, text):
        del character, text
        return np.array([0.0, 0.5, -0.5, 0.0], dtype=np.float32)

    def stop(self):
        self.stop_calls += 1
        return False


class FakeRenderingBackend(FakeBackend):
    capabilities = SpeechBackendCapabilities(True, True, True)
    generation_profile = "stable"

    def __init__(
        self,
        *,
        completions=(SynthesisCompletion.COMPLETE,),
        result_sample_rate=None,
        pcm=None,
        diagnostics_profile=None,
        cache_sources=None,
    ):
        super().__init__()
        self.render_requests = []
        self.completions = tuple(completions)
        self.result_sample_rate = (
            result_sample_rate if result_sample_rate is not None else self.sample_rate
        )
        self.pcm = pcm
        self.diagnostics_profile = diagnostics_profile
        self.cache_sources = tuple(cache_sources or ())
        self.audio_cache = BoundedCache(2)
        self.persistent_audio_cache = object()
        self.persistent_cached = False

    def render(self, request):
        self.render_requests.append(request)
        call_index = len(self.render_requests) - 1
        if request.cache_policy is SynthesisCachePolicy.REFRESH:
            cache_source = "fresh-generation"
            self.audio_cache.put("sample", True)
            self.persistent_cached = True
        elif self.audio_cache.get("sample"):
            cache_source = "memory-cache"
        elif self.persistent_cached:
            cache_source = "persistent-cache"
            self.audio_cache.put("sample", True)
        else:
            cache_source = "fresh-generation"
        if self.cache_sources:
            cache_source = self.cache_sources[
                min(call_index, len(self.cache_sources) - 1)
            ]
        completion = self.completions[min(call_index, len(self.completions) - 1)]
        audio = (
            self.pcm
            if self.pcm is not None
            else np.array([[0.0], [0.5], [-0.5], [0.0]], dtype=np.float32)
        )

        def produce():
            yield SynthesisChunk(audio, self.sample_rate, 0, 25.0)
            return SynthesisResult(
                pcm=audio,
                sample_rate=self.result_sample_rate,
                completion=completion,
                limits=SynthesisLimits(256, 3.0),
                timing=SynthesisTiming(25.0, 50.0),
                diagnostics=SynthesisDiagnostics(
                    backend="fake",
                    cache_source=cache_source,
                    generation_profile=(
                        self.diagnostics_profile or request.generation_profile
                    ),
                    seed=request.seed,
                    chunk_count=1,
                    sample_count=4,
                ),
            )

        return SynthesisChunkStream(produce())

    def play(self, _prepared):
        raise AssertionError("benchmark must not open playback for renderable backends")


class TTSBenchmarkTest(unittest.TestCase):
    def test_xtts_throughput_routes_presets_and_warm_clones_separately(self):
        registry = CharacterVoiceRegistry()
        with (
            TemporaryDirectory() as directory,
            patch("vntts.tts_benchmark.TTSEngine") as engine,
            patch("vntts.tts_benchmark.CharacterVoiceRouter") as router,
            patch("vntts.tts_benchmark.XTTSVoiceRouterBackend"),
        ):
            create_backend(
                "coqui-xtts",
                registry,
                directory,
                narrator_preset="Ana Florence",
                terms_accepted=True,
            )
            self.assertEqual(
                router.call_args.kwargs["narrator_speaker"], "Ana Florence"
            )
            self.assertNotIn("narrator_voice", router.call_args.kwargs)

            reference = Path(directory) / "reference.wav"
            create_backend(
                "coqui-xtts",
                registry,
                directory,
                narrator_reference=reference,
                warm_reference_voice=True,
                terms_accepted=True,
            )
            self.assertFalse(router.call_args.kwargs["force_reference_audio"])
            self.assertEqual(
                router.call_args.kwargs["narrator_voice"].reference, reference
            )
            self.assertEqual(
                engine.call_args.kwargs["synthesis_options"]["voice_dir"],
                str(Path(directory) / "voices"),
            )

    def test_throughput_uses_uncached_render_time_and_pcm_length(self):
        backend = FakeRenderingBackend()

        self.assertAlmostEqual(
            benchmark_seconds_per_audio_minute(backend, ("First", "Second")), 3.0
        )
        self.assertEqual(
            [r.text for r in backend.render_requests], ["First", "First", "Second"]
        )
        self.assertTrue(
            all(
                r.cache_policy is SynthesisCachePolicy.BYPASS
                for r in backend.render_requests
            )
        )

        cached = FakeRenderingBackend(
            cache_sources=("fresh-generation", "memory-cache")
        )
        with self.assertRaisesRegex(RuntimeError, "expected 'fresh-generation'"):
            benchmark_seconds_per_audio_minute(cached, ("First",))

    def test_throughput_cli_reports_one_metric_with_hardware(self):
        backend = FakeRenderingBackend()
        output = StringIO()
        with (
            patch("vntts.tts_benchmark.create_backend", return_value=backend) as create,
            redirect_stdout(output),
        ):
            self.assertEqual(
                main(
                    [
                        "--backend",
                        "pocket-tts",
                        "--throughput-only",
                        "--hardware",
                        "Test chip, 32 GB",
                    ]
                ),
                0,
            )
        report = json.loads(output.getvalue())
        self.assertEqual(report["hardware"], "Test chip, 32 GB")
        self.assertEqual(report["seconds_per_audio_minute"], 3.0)
        self.assertEqual(
            set(report),
            {
                "backend",
                "seconds_per_audio_minute",
                "hardware",
                "platform",
                "voice",
            },
        )
        self.assertFalse(create.call_args.kwargs["allow_download"])
        self.assertEqual(backend.stop_calls, 1)

    def test_pocket_factory_forwards_selected_model(self):
        registry = CharacterVoiceRegistry()
        backend = FakeRenderingBackend()
        backend.registry = registry
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.tts_benchmark.create_pocket_worker_backend", return_value=backend
            ) as create,
        ):
            create_backend(
                "pocket-tts", registry, directory, model_name="english_18m_2026-10"
            )
        self.assertEqual(create.call_args.kwargs["model_name"], "english_18m_2026-10")

    def test_speech_workers_forward_offline_startup_policy(self):
        registry = CharacterVoiceRegistry()
        backend = FakeRenderingBackend()
        backend.registry = registry
        for name, factory in (
            ("pocket-tts", "create_pocket_worker_backend"),
            ("chatterbox-nano", "create_chatterbox_worker_backend"),
            ("qwen-tts", "create_qwen_worker_backend"),
            ("moss-tts", "create_moss_worker_backend"),
        ):
            with (
                self.subTest(backend=name),
                TemporaryDirectory() as directory,
                patch(f"vntts.tts_benchmark.{factory}", return_value=backend) as create,
            ):
                self.assertIs(
                    create_backend(name, registry, directory, allow_download=False),
                    backend,
                )
                self.assertFalse(create.call_args.kwargs["allow_download"])

    def test_gui_generation_environment_forces_local_worker_assets(self):
        registry = CharacterVoiceRegistry()
        backend = FakeRenderingBackend()
        backend.registry = registry
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"VNTTS_SPEECH_LOCAL_ASSETS_ONLY": "1"}),
            patch(
                "vntts.tts_benchmark.create_chatterbox_worker_backend",
                return_value=backend,
            ) as create,
        ):
            create_backend("chatterbox-nano", registry, directory)
        self.assertFalse(create.call_args.kwargs["allow_download"])

    def test_checked_in_rhiannon_corpus_has_strict_stable_identity(self):
        samples = Path(__file__).parents[1] / "samples"
        path = samples / "rhiannon-moss-benchmark.json"

        corpus = load_tts_benchmark_corpus(path)

        self.assertEqual(corpus["name"], "Rhiannon reported-line regression")
        self.assertEqual(len(corpus["samples"]), 3)
        self.assertEqual(
            [sample["line_id"] for sample in corpus["samples"]],
            [
                "fixture:rhiannon:1",
                "regression:rhiannon:ocr-noise-boundary",
                "regression:rhiannon:clone-probe",
            ],
        )
        generated = load_tts_benchmark_corpus(
            samples / "rhiannon-moss-generated-benchmark.json"
        )
        self.assertEqual(
            [sample["line_id"] for sample in generated["samples"]],
            [sample["line_id"] for sample in corpus["samples"][1:]],
        )

    def test_xtts_backend_requires_explicit_cpml_acceptance(self):
        registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "explicit acceptance"):
                create_backend("coqui-xtts", registry, directory)

            engine = object()
            router = object()
            wrapped = object()
            with (
                patch("vntts.tts_benchmark.TTSEngine", return_value=engine) as create,
                patch(
                    "vntts.tts_benchmark.CharacterVoiceRouter", return_value=router
                ) as route,
                patch(
                    "vntts.tts_benchmark.XTTSVoiceRouterBackend",
                    return_value=wrapped,
                ) as wrap,
            ):
                backend = create_backend(
                    "coqui-xtts",
                    registry,
                    directory,
                    model_name="tts_models/multilingual/multi-dataset/xtts_v2",
                    terms_accepted=True,
                    language="ru",
                )

        self.assertIs(backend, wrapped)
        create.assert_called_once_with(
            model_name="tts_models/multilingual/multi-dataset/xtts_v2",
            language="ru",
            persisted_voice_cache=False,
            synthesis_options=None,
            allow_download=True,
        )
        route.assert_called_once_with(engine, registry, force_reference_audio=True)
        wrap.assert_called_once_with(
            router, model_name="tts_models/multilingual/multi-dataset/xtts_v2"
        )

    def test_xtts_builtin_narrator_is_not_used_as_a_reference_path(self):
        registry = CharacterVoiceRegistry()
        with (
            TemporaryDirectory() as directory,
            patch("vntts.tts_benchmark.TTSEngine") as create,
            patch("vntts.tts_benchmark.CharacterVoiceRouter") as route,
            patch("vntts.tts_benchmark.XTTSVoiceRouterBackend"),
        ):
            create_backend(
                "coqui-xtts",
                registry,
                directory,
                terms_accepted=True,
                narrator_reference="Ana Florence",
                allow_download=False,
            )
        route.assert_called_once_with(
            create.return_value,
            registry,
            force_reference_audio=True,
            narrator_speaker="Ana Florence",
        )

    def test_cli_reports_missing_manifest_to_stderr(self):
        errors = StringIO()
        with (
            patch("vntts.tts_benchmark.find_default_voice_manifest", return_value=None),
            redirect_stderr(errors),
        ):
            exit_code = main(["--backend", "pocket-tts"])

        self.assertEqual(exit_code, 1)
        self.assertIn("No complete voice manifest", errors.getvalue())

    def test_cli_allows_narrator_reference_without_a_voice_manifest(self):
        report = {"backend": "chatterbox-nano", "samples": []}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            reference = output / "narrator.wav"
            reference.touch()
            with (
                patch(
                    "vntts.tts_benchmark.find_default_voice_manifest",
                    return_value=None,
                ),
                patch("vntts.tts_benchmark.create_backend") as create,
                patch(
                    "vntts.tts_benchmark.benchmark_backend", return_value=report
                ) as benchmark,
                patch(
                    "vntts.tts_benchmark.write_report",
                    return_value=output / "chatterbox-nano.json",
                ),
            ):
                exit_code = main(
                    [
                        "--backend",
                        "chatterbox-nano",
                        "--character",
                        "Narrator",
                        "--narrator-reference",
                        str(reference),
                        "--output",
                        str(output),
                    ]
                )
                factory = benchmark.call_args.kwargs["backend_factory"]
                registry = CharacterVoiceRegistry()
                factory("chatterbox-nano", registry, output)

        self.assertEqual(exit_code, 0)
        create.assert_called_once_with(
            "chatterbox-nano",
            registry,
            output,
            model_name=None,
            moss_streaming_first_chunk_frames=None,
            moss_streaming_interval=None,
            terms_accepted=False,
            narrator_reference=reference.resolve(),
        )

    def test_cli_forwards_explicit_xtts_terms_acceptance(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        report = {"backend": "coqui-xtts", "samples": []}
        with TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch(
                    "vntts.tts_benchmark.CharacterVoiceRegistry.from_file",
                    return_value=registry,
                ),
                patch("vntts.tts_benchmark.create_backend") as create,
                patch(
                    "vntts.tts_benchmark.benchmark_backend", return_value=report
                ) as benchmark,
                patch(
                    "vntts.tts_benchmark.write_report",
                    return_value=output / "coqui-xtts.json",
                ),
            ):
                exit_code = main(
                    [
                        "--backend",
                        "coqui-xtts",
                        "--manifest",
                        str(output / "voices.json"),
                        "--character",
                        "Kamuta",
                        "--output",
                        str(output),
                        "--accept-xtts-terms",
                    ]
                )
                factory = benchmark.call_args.kwargs["backend_factory"]
                factory("coqui-xtts", registry, output)

        self.assertEqual(exit_code, 0)
        create.assert_called_once_with(
            "coqui-xtts",
            registry,
            output,
            model_name=None,
            moss_streaming_first_chunk_frames=None,
            moss_streaming_interval=None,
            terms_accepted=True,
        )

    def test_reads_audio_only_from_typed_render_result(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()

        def create_fake_backend(name, registry, cache):
            del name, registry, cache
            return backend

        with TemporaryDirectory() as temporary_directory:
            report = benchmark_backend(
                "fake",
                registry,
                ["Kamuta"],
                "A line.",
                temporary_directory,
                backend_factory=create_fake_backend,
            )

        sample = report["samples"][0]
        self.assertEqual(report["schema"], "vntts.tts-benchmark-report")
        self.assertEqual(report["model_id"], "fake")
        self.assertEqual(sample["duration_seconds"], 1.0)
        self.assertEqual(sample["first_audio_ms"], 25.0)
        self.assertEqual(sample["line_id"], "Kamuta")
        self.assertRegex(sample["text_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(sample["audio_sha256"], r"^[0-9a-f]{64}$")

    def test_benchmark_uses_device_independent_rendering_when_available(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()

        with TemporaryDirectory() as temporary_directory:
            report = benchmark_backend(
                "fake",
                registry,
                ["Kamuta"],
                "A line.",
                temporary_directory,
                backend_factory=lambda _name, _registry, _cache: backend,
            )

        sample = report["samples"][0]
        self.assertEqual(len(backend.render_requests), 3)
        self.assertEqual(backend.render_requests[0].voice, "Kamuta")
        self.assertEqual(sample["fresh"]["cache_source"], "fresh-generation")
        self.assertEqual(sample["memory_cache"]["cache_source"], "memory-cache")
        self.assertEqual(sample["first_audio_ms"], 25.0)

    def test_rejects_incomplete_or_mismatched_render_before_publishing_wav(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        cases = (
            FakeRenderingBackend(completions=(SynthesisCompletion.LIMITED,)),
            FakeRenderingBackend(
                completions=(
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.CANCELLED,
                )
            ),
            FakeRenderingBackend(diagnostics_profile="different"),
            FakeRenderingBackend(
                cache_sources=("fresh-generation", "fresh-generation")
            ),
            FakeRenderingBackend(
                cache_sources=(
                    "fresh-generation",
                    "memory-cache",
                    "memory-cache",
                )
            ),
        )
        for backend in cases:
            with self.subTest(backend=backend), TemporaryDirectory() as directory:
                with self.assertRaises(RuntimeError):
                    benchmark_backend(
                        "fake",
                        registry,
                        ["Kamuta"],
                        "A line.",
                        directory,
                        backend_factory=lambda _name, _registry, _cache: backend,
                    )
                self.assertEqual(list(Path(directory).glob("*.wav")), [])
                self.assertEqual(backend.stop_calls, 1)

    def test_late_sample_failure_publishes_nothing_and_stops_backend(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend(
            completions=(
                SynthesisCompletion.COMPLETE,
                SynthesisCompletion.COMPLETE,
                SynthesisCompletion.LIMITED,
            )
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            sentinel = output / "existing.txt"
            sentinel.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "limited"):
                benchmark_backend(
                    "fake",
                    registry,
                    [],
                    "unused",
                    output,
                    benchmark_samples=[
                        {"id": "one", "character": "Kamuta", "text": "One"},
                        {"id": "two", "character": "Kamuta", "text": "Two"},
                    ],
                    backend_factory=lambda _name, _registry, _cache: backend,
                )

            self.assertEqual(list(output.glob("*.wav")), [])
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")
            self.assertEqual(backend.stop_calls, 1)

    def test_concurrent_wav_publication_does_not_overwrite(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            original_link = os.link

            def publish_first(source, destination):
                Path(destination).write_bytes(b"published elsewhere")
                return original_link(source, destination)

            with (
                patch("vntts.tts_benchmark.os.link", side_effect=publish_first),
                self.assertRaisesRegex(FileExistsError, "refusing to overwrite"),
            ):
                benchmark_backend(
                    "fake",
                    registry,
                    ["Kamuta"],
                    "A line.",
                    output,
                    backend_factory=lambda _name, _registry, _cache: backend,
                )

            wavs = list(output.glob("*.wav"))
            self.assertEqual(len(wavs), 1)
            self.assertEqual(wavs[0].read_bytes(), b"published elsewhere")

    def test_wav_symlink_is_not_followed_and_retry_keeps_other_outputs(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        for target_exists in (False, True):
            with (
                self.subTest(target_exists=target_exists),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                output = root / "output"
                output.mkdir()
                sentinel = output / "existing.txt"
                sentinel.write_bytes(b"keep")
                target = output / "target.wav"
                if target_exists:
                    target.write_bytes(b"original")
                destination = output / "fake-Kamuta-Kamuta.wav"
                symlink_or_skip(destination, target)
                backend = FakeRenderingBackend()
                with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                    benchmark_backend(
                        "fake",
                        registry,
                        ["Kamuta"],
                        "A line.",
                        output,
                        backend_factory=lambda *_args: backend,
                    )
                self.assertEqual(backend.stop_calls, 1)
                self.assertTrue(destination.is_symlink())
                self.assertEqual(target.exists(), target_exists)
                if target_exists:
                    self.assertEqual(target.read_bytes(), b"original")
                self.assertEqual(sentinel.read_bytes(), b"keep")
                self.assertEqual(list(root.glob(".tts-benchmark-*")), [])
                destination.unlink()
                report = benchmark_backend(
                    "fake",
                    registry,
                    ["Kamuta"],
                    "A line.",
                    output,
                    backend_factory=lambda *_args: FakeRenderingBackend(),
                )
                self.assertEqual(
                    Path(report["samples"][0]["audio"]), destination.resolve()
                )
                self.assertTrue(destination.is_file())
                self.assertEqual(sentinel.read_bytes(), b"keep")
                self.assertEqual(target.exists(), target_exists)

    def test_failed_staging_cleanup_removes_published_wav(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            original_unlink = Path.unlink

            def fail_staged_unlink(path, *args, **kwargs):
                if path.parent.name.startswith(".tts-benchmark-"):
                    raise OSError("staging cleanup failed")
                return original_unlink(path, *args, **kwargs)

            with (
                patch(
                    "vntts.tts_benchmark.Path.unlink",
                    autospec=True,
                    side_effect=fail_staged_unlink,
                ),
                self.assertRaisesRegex(OSError, "staging cleanup failed"),
            ):
                benchmark_backend(
                    "fake",
                    registry,
                    ["Kamuta"],
                    "A line.",
                    output,
                    backend_factory=lambda _name, _registry, _cache: (
                        FakeRenderingBackend()
                    ),
                )

            self.assertEqual(list(output.glob("*.wav")), [])

    def test_temporary_cleanup_keeps_benchmark_failure_for_cache_and_staging(self):
        for fail_staging in (False, True):
            with (
                self.subTest(fail_staging=fail_staging),
                TemporaryDirectory() as directory,
            ):
                output = Path(directory).resolve() / "output"
                primary = ValueError("benchmark rendering failed")
                original_cleanup = TemporaryDirectory.cleanup

                def cleanup_then_fail(temporary):
                    original_cleanup(temporary)
                    is_staging = Path(temporary.name).name.startswith(".tts-benchmark-")
                    if is_staging == fail_staging:
                        raise OSError("temporary cleanup failed")

                def fail_backend(*_args):
                    raise primary

                with (
                    patch.object(
                        TemporaryDirectory,
                        "cleanup",
                        autospec=True,
                        side_effect=cleanup_then_fail,
                    ),
                    self.assertRaises(ValueError) as raised,
                ):
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        ["Narrator"],
                        "A line.",
                        output,
                        backend_factory=fail_backend,
                    )
                self.assertIs(raised.exception, primary)
                self.assertTrue(
                    any(
                        "temporary cleanup failed" in note for note in primary.__notes__
                    )
                )
                self.assertFalse(tuple(output.glob("*.wav")))

    def test_publication_rollback_failures_keep_staging_error_and_attempt_all_wavs(
        self,
    ):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        with TemporaryDirectory() as directory:
            output = Path(directory).resolve() / "output"
            original_unlink = type(output).unlink
            staged_unlinks = 0
            rollback_attempts = []

            def fail_cleanup(path, *args, **kwargs):
                nonlocal staged_unlinks
                if path.parent == output:
                    rollback_attempts.append(path)
                    raise OSError("published cleanup failed")
                if path.parent.name.startswith(".tts-benchmark-"):
                    staged_unlinks += 1
                    if staged_unlinks == 2:
                        raise OSError("staging cleanup failed")
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(
                    type(output),
                    "unlink",
                    autospec=True,
                    side_effect=fail_cleanup,
                ),
                self.assertRaisesRegex(OSError, "staging cleanup failed") as raised,
            ):
                benchmark_backend(
                    "fake",
                    registry,
                    [],
                    "unused",
                    output,
                    benchmark_samples=[
                        {"id": "one", "character": "Kamuta", "text": "One"},
                        {"id": "two", "character": "Kamuta", "text": "Two"},
                    ],
                    backend_factory=lambda _name, _registry, _cache: (
                        FakeRenderingBackend()
                    ),
                )

            self.assertEqual(len(rollback_attempts), 2)
            self.assertEqual(
                sum(
                    "published cleanup failed" in note
                    for note in raised.exception.__notes__
                ),
                2,
            )

    def test_uses_typed_render_sample_rate_for_published_wav(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend(result_sample_rate=8)
        with TemporaryDirectory() as directory:
            report = benchmark_backend(
                "fake",
                registry,
                ["Kamuta"],
                "A line.",
                directory,
                backend_factory=lambda _name, _registry, _cache: backend,
            )
            with wave.open(report["samples"][0]["audio"], "rb") as stream:
                self.assertEqual(stream.getframerate(), 8)
        self.assertEqual(report["samples"][0]["duration_seconds"], 0.5)

    def test_records_cold_generation_cache_and_audio(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()
        wall_times = iter([0.0, 0.1, 1.0, 1.2, 2.0, 2.4, 3.0, 3.01, 4.0, 4.01])
        cpu_times = iter([0.0, 0.05, 1.0, 1.1])

        def create_fake_backend(name, registry, cache):
            del name, registry, cache
            return backend

        with TemporaryDirectory() as temporary_directory:
            report = benchmark_backend(
                "fake",
                registry,
                ["Kamuta"],
                "A line.",
                temporary_directory,
                backend_factory=create_fake_backend,
                clock=lambda: next(wall_times),
                cpu_clock=lambda: next(cpu_times),
            )

            sample = report["samples"][0]
            self.assertTrue(Path(sample["audio"]).is_file())
            self.assertEqual(sample["duration_seconds"], 1.0)
            self.assertAlmostEqual(sample["first_audio_ms"], 25.0)
            self.assertAlmostEqual(sample["conditioning_ms"], 200.0)
            self.assertAlmostEqual(sample["generation_wall_ms"], 400.0)
            self.assertAlmostEqual(sample["generation_cpu_ms"], 100.0)
            self.assertAlmostEqual(sample["fresh"]["wall_ms"], 400.0)
            self.assertAlmostEqual(sample["memory_cache"]["wall_ms"], 10.0)
            self.assertAlmostEqual(sample["persistent_cache"]["wall_ms"], 10.0)
            self.assertEqual(backend.primed, ["Kamuta"])

    def test_writes_valid_wave_and_json_report(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            audio = write_wav(root / "sample.wav", [0.0, 0.5], 24_000)
            report = write_report({"backend": "fake"}, root)

            self.assertTrue(audio.is_file())
            self.assertIn('"backend": "fake"', report.read_text(encoding="utf-8"))

    def test_wav_writer_downmixes_channels_without_flattening_time(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            stereo = np.array([[0.25, 0.75], [-0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
            audio = write_wav(root / "stereo.wav", stereo, 24_000)

            with wave.open(str(audio), "rb") as stream:
                self.assertEqual(stream.getnchannels(), 1)
                self.assertEqual(stream.getnframes(), 3)
                self.assertEqual(stream.getframerate(), 24_000)

    def test_loads_versioned_per_line_corpus(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "corpus.json"
            path.write_text(
                '{"schema_version": 1, "name": "Rhiannon", "samples": ['
                '{"id": "short", "character": "Rhiannon", '
                '"text": "I,  erhm ..."}]}',
                encoding="utf-8",
            )

            corpus = load_tts_benchmark_corpus(path)

        self.assertEqual(corpus["name"], "Rhiannon")
        self.assertEqual(
            corpus["samples"],
            [
                {
                    "id": "short",
                    "line_id": "short",
                    "character": "Rhiannon",
                    "text": "I, erhm ...",
                    "text_sha256": hashlib.sha256(b"I, erhm ...").hexdigest(),
                }
            ],
        )

    def test_strict_corpus_preserves_exact_text_and_identity(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "corpus.json"
            text = "I,  erhm ...\nStill exact."
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            path.write_text(
                json.dumps(
                    {
                        "schema": "vntts.tts-benchmark-corpus",
                        "schema_version": 1,
                        "samples": [
                            {
                                "id": "queue:1",
                                "line_id": "line:1",
                                "character": "Rhiannon",
                                "text": text,
                                "text_sha256": digest,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            corpus = load_tts_benchmark_corpus(path)

        self.assertEqual(corpus["samples"][0]["text"], text)
        self.assertEqual(corpus["samples"][0]["line_id"], "line:1")
        self.assertEqual(corpus["samples"][0]["text_sha256"], digest)

    def test_rejects_conflicting_schema_identity_and_duplicate_ids(self):
        documents = (
            {"schema": [], "schema_version": 1, "samples": []},
            {
                "schema": "unrelated.corpus",
                "schema_version": 1,
                "samples": [{"id": "one", "text": "Text"}],
            },
            {
                "schema_version": 1,
                "samples": [{"id": "one", "line_id": "line", "text": "Text"}],
            },
            {
                "schema_version": 1,
                "samples": [
                    {"id": "one", "text": "First"},
                    {"id": "one", "text": "Second"},
                ],
            },
        )
        for document in documents:
            with self.subTest(document=document), TemporaryDirectory() as directory:
                path = Path(directory) / "corpus.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_tts_benchmark_corpus(path)

    def test_strict_corpus_rejects_coerced_or_blank_identity_fields(self):
        text = "Text"
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        valid = {
            "id": "one",
            "line_id": "line",
            "character": "Rhiannon",
            "text": text,
            "text_sha256": digest,
        }
        for field, invalid in (
            ("id", 1),
            ("line_id", 2),
            ("character", 3),
            ("text", 4),
            ("id", "  "),
        ):
            sample = {**valid, field: invalid}
            if field == "text" and isinstance(invalid, str):
                sample["text_sha256"] = hashlib.sha256(invalid.encode()).hexdigest()
            document = {
                "schema": "vntts.tts-benchmark-corpus",
                "schema_version": 1,
                "samples": [sample],
            }
            with (
                self.subTest(field=field, invalid=invalid),
                TemporaryDirectory() as directory,
            ):
                path = Path(directory) / "corpus.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, field):
                    load_tts_benchmark_corpus(path)

    def test_output_names_are_contained_and_collisions_rejected(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("../Kamuta", "kamuta", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report = benchmark_backend(
                "../escaped",
                registry,
                [],
                "unused",
                root,
                benchmark_samples=[
                    {"id": "../sample", "character": "../Kamuta", "text": "Text"}
                ],
                backend_factory=lambda _name, _registry, _cache: backend,
            )
            audio = Path(report["samples"][0]["audio"])
            self.assertEqual(audio.parent, root.resolve())
            report_path = write_report(report, root)
            self.assertEqual(report_path.parent, root.resolve())
            self.assertFalse((root.parent / "escaped.json").exists())

            with self.assertRaisesRegex(ValueError, "collide"):
                benchmark_backend(
                    "fake",
                    registry,
                    [],
                    "unused",
                    root,
                    benchmark_samples=[
                        {"id": "A/B", "character": "../Kamuta", "text": "One"},
                        {"id": "A B", "character": "../Kamuta", "text": "Two"},
                    ],
                    backend_factory=lambda _name, _registry, _cache: backend,
                )

    def test_benchmarks_each_corpus_line_with_cache_stage_fields(self):
        registry = CharacterVoiceRegistry(
            [CharacterVoice("Rhiannon", "rhiannon", references=(Path("voice.wav"),))]
        )
        backend = FakeRenderingBackend()

        with TemporaryDirectory() as temporary_directory:
            report = benchmark_backend(
                "fake",
                registry,
                [],
                "unused",
                temporary_directory,
                benchmark_samples=[
                    {
                        "id": "short-line",
                        "character": "Rhiannon",
                        "text": "I, erhm ...",
                    }
                ],
                corpus_name="Rhiannon regression",
                seed=7,
                backend_factory=lambda _name, _registry, _cache: backend,
            )

        sample = report["samples"][0]
        self.assertEqual(report["corpus"], "Rhiannon regression")
        self.assertEqual(report["seed"], 7)
        self.assertEqual(sample["id"], "short-line")
        self.assertEqual(sample["fresh"]["first_pcm_ms"], 25.0)
        self.assertEqual(sample["memory_cache"]["first_pcm_ms"], 25.0)
        self.assertEqual(sample["persistent_cache"]["first_pcm_ms"], 25.0)
        self.assertIsNotNone(sample["persistent_cache"]["wall_ms"])
        self.assertEqual(
            [request.cache_policy for request in backend.render_requests],
            [
                SynthesisCachePolicy.REFRESH,
                SynthesisCachePolicy.USE,
                SynthesisCachePolicy.USE,
            ],
        )
        self.assertEqual({request.seed for request in backend.render_requests}, {7})
        identities = {
            (request.voice, request.text, request.generation_profile, request.seed)
            for request in backend.render_requests
        }
        self.assertEqual(len(identities), 1)

    def test_cache_lives_until_backend_shutdown_on_every_exit(self):
        class CacheFinalizingBackend(FakeRenderingBackend):
            def __init__(self, cache, limited, shutdown_fails):
                super().__init__(
                    completions=(
                        SynthesisCompletion.LIMITED
                        if limited
                        else SynthesisCompletion.COMPLETE,
                    )
                )
                self.cache = Path(cache)
                (self.cache / "state").write_text("backend state", encoding="utf-8")
                self.shutdown_fails = shutdown_fails
                self.shutdown_calls = 0
                self.finalized_state = None

            def shutdown(self):
                self.shutdown_calls += 1
                self.finalized_state = (self.cache / "state").read_text(
                    encoding="utf-8"
                )
                if self.shutdown_fails:
                    raise RuntimeError("shutdown failed")

        for limited, shutdown_fails, error in (
            (False, False, None),
            (False, True, "shutdown failed"),
            (True, False, "limited"),
            (True, True, "limited"),
        ):
            with (
                self.subTest(error=error, limited=limited),
                TemporaryDirectory() as directory,
            ):
                created = []

                def factory(_name, _registry, cache):
                    backend = CacheFinalizingBackend(cache, limited, shutdown_fails)
                    created.append(backend)
                    return backend

                output = Path(directory) / "output"
                expected = (
                    self.assertRaisesRegex(RuntimeError, error)
                    if error
                    else nullcontext()
                )
                with expected:
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        ["Kamuta"],
                        "Text",
                        output,
                        backend_factory=factory,
                    )
                backend = created[0]
                self.assertEqual(backend.shutdown_calls, 1)
                self.assertEqual(backend.finalized_state, "backend state")
                self.assertFalse(backend.cache.exists())
                self.assertEqual(len(list(output.glob("*.wav"))), 0 if error else 1)

    def test_shutdown_releases_backend_and_preserves_primary_errors(self):
        class ShutdownBackend(FakeRenderingBackend):
            def __init__(self, limited, shutdown_fails):
                super().__init__(
                    completions=(
                        SynthesisCompletion.LIMITED
                        if limited
                        else SynthesisCompletion.COMPLETE,
                    )
                )
                self.shutdown_fails = shutdown_fails
                self.shutdown_calls = 0

            def stop(self):
                raise AssertionError("stop cannot release an owned worker")

            def shutdown(self):
                self.shutdown_calls += 1
                if self.shutdown_fails:
                    raise RuntimeError("shutdown failed")

        for limited, shutdown_fails, error in (
            (False, False, None),
            (False, True, "shutdown failed"),
            (True, True, "limited"),
        ):
            with self.subTest(error=error), TemporaryDirectory() as directory:
                backend = ShutdownBackend(limited, shutdown_fails)
                output = Path(directory) / "output"
                expected = (
                    self.assertRaisesRegex(RuntimeError, error)
                    if error
                    else nullcontext()
                )
                with expected:
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        ["Kamuta"],
                        "Text",
                        output,
                        backend_factory=lambda _name, _registry, _cache: backend,
                    )
                self.assertEqual(backend.shutdown_calls, 1)
                self.assertEqual(len(list(output.glob("*.wav"))), 0 if error else 1)

    def test_unrelated_outer_error_cannot_hide_shutdown_failure_or_publish_audio(self):
        with TemporaryDirectory() as directory:
            backend = FakeRenderingBackend()
            backend.shutdown = Mock(side_effect=RuntimeError("shutdown failed"))
            output = Path(directory) / "output"
            try:
                raise ValueError("unrelated outer error")
            except ValueError:
                with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        ["Kamuta"],
                        "Text",
                        output,
                        backend_factory=lambda *_arguments: backend,
                    )
            backend.shutdown.assert_called_once_with()
            self.assertFalse(output.exists())

    def test_rejects_invalid_samples_before_starting_backend(self):
        for text, digest in (("Text", "0" * 64), ("  ", None)):
            with self.subTest(text=text), TemporaryDirectory() as directory:
                factory = Mock(return_value=FakeRenderingBackend())
                output = Path(directory) / "output"
                sample = {"id": "one", "character": "Kamuta", "text": text}
                if digest is not None:
                    sample["text_sha256"] = digest
                with self.assertRaises(ValueError):
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        [],
                        "unused",
                        output,
                        benchmark_samples=[sample],
                        backend_factory=factory,
                    )
                factory.assert_not_called()
                self.assertFalse(output.exists())

    def test_utf8_report_labels_are_admitted_before_backend_startup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.json"
            corpus.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "name": "\ud800",
                        "samples": [
                            {"id": "one", "character": "Kamuta", "text": "Text"}
                        ],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                load_tts_benchmark_corpus(corpus)
            for field in ("backend_name", "model_id", "corpus_name"):
                with self.subTest(field=field):
                    options = {"backend_name": "fake", field: "Broken\ud800"}
                    factory = Mock(return_value=FakeRenderingBackend())
                    with self.assertRaisesRegex(ValueError, "UTF-8"):
                        benchmark_backend(
                            registry=CharacterVoiceRegistry(),
                            characters=["Kamuta"],
                            text="Text",
                            output_directory=root / "output",
                            backend_factory=factory,
                            **options,
                        )
                    factory.assert_not_called()
                    self.assertFalse((root / "output").exists())

    def test_utf8_sample_fields_are_admitted_before_backend_startup(self):
        original = {
            "id": "one",
            "line_id": "line-one",
            "character": "Kamuta",
            "text": "Text",
        }
        for field in original:
            with self.subTest(field=field), TemporaryDirectory() as directory:
                root = Path(directory)
                sample = {**original, field: "Broken \ud800 value"}
                sample["text_sha256"] = hashlib.sha256(b"Text").hexdigest()
                corpus = root / "corpus.json"
                for strict in (False, True):
                    document = {"schema_version": 1, "samples": [dict(sample)]}
                    if strict:
                        document["schema"] = "vntts.tts-benchmark-corpus"
                    else:
                        document["samples"][0].pop("line_id")
                        document["samples"][0].pop("text_sha256")
                        if field == "line_id":
                            continue
                    corpus.write_text(json.dumps(document), encoding="utf-8")
                    with self.subTest(strict=strict):
                        with self.assertRaisesRegex(ValueError, "UTF-8"):
                            load_tts_benchmark_corpus(corpus)
                factory = Mock(return_value=FakeRenderingBackend())
                with self.assertRaisesRegex(ValueError, "UTF-8"):
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        [],
                        "unused",
                        root / "output",
                        benchmark_samples=[sample],
                        backend_factory=factory,
                    )
                factory.assert_not_called()
                self.assertFalse((root / "output").exists())

    def test_samples_remain_bound_if_factory_mutates_original_inputs(self):
        class ModelLabel:
            value = "original-model"

            def __str__(self):
                return self.value

        model_id = ModelLabel()
        sample = {
            "id": "one",
            "line_id": "line:1",
            "character": "Kamuta",
            "text": "Original",
            "text_sha256": hashlib.sha256(b"Original").hexdigest(),
        }
        backend = FakeRenderingBackend()

        def factory(_name, _registry, _cache):
            sample.update(id="replacement", text="Replaced")
            model_id.value = "replaced-model"
            return backend

        with TemporaryDirectory() as directory:
            report = benchmark_backend(
                "fake",
                CharacterVoiceRegistry(),
                [],
                "unused",
                directory,
                benchmark_samples=[sample],
                model_id=model_id,
                backend_factory=factory,
            )
        self.assertEqual(report["model_id"], "original-model")
        self.assertEqual(report["samples"][0]["id"], "one")
        self.assertEqual(report["samples"][0]["text"], "Original")
        self.assertEqual(
            {request.text for request in backend.render_requests}, {"Original"}
        )

    def test_reports_unmeasured_persistent_cache_when_not_supported(self):
        backend = FakeRenderingBackend()
        del backend.persistent_audio_cache
        with TemporaryDirectory() as directory:
            report = benchmark_backend(
                "fake",
                CharacterVoiceRegistry(),
                ["Kamuta"],
                "Text",
                directory,
                backend_factory=lambda _name, _registry, _cache: backend,
            )
        self.assertEqual(len(backend.render_requests), 2)
        self.assertEqual(set(report["samples"][0]["persistent_cache"].values()), {None})

    def test_rejects_invalid_complete_audio_before_publishing(self):
        for options, error in (
            ({"pcm": np.empty((0, 1), dtype=np.float32)}, "no audio"),
            ({"result_sample_rate": True}, "sample rate"),
        ):
            with self.subTest(error=error), TemporaryDirectory() as directory:
                backend = FakeRenderingBackend(**options)
                with self.assertRaisesRegex(RuntimeError, error):
                    benchmark_backend(
                        "fake",
                        CharacterVoiceRegistry(),
                        ["Kamuta"],
                        "Text",
                        directory,
                        backend_factory=lambda _name, _registry, _cache: backend,
                    )
                self.assertEqual(len(backend.render_requests), 1)
                self.assertEqual(list(Path(directory).glob("*.wav")), [])

    def test_cli_report_cannot_replace_inputs_before_starting_backend(self):
        for collision in ("manifest", "corpus", "reference", "narrator"):
            for alias in ("direct", "hardlink", "symlink"):
                with (
                    self.subTest(collision=collision, alias=alias),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory).resolve()
                    report_path = root / "pocket-tts.json"
                    inputs = {
                        "manifest": root / "manifest.json",
                        "corpus": root / "corpus.json",
                        "reference": root / "reference.wav",
                        "narrator": root / "narrator.wav",
                    }
                    if alias == "direct":
                        inputs[collision] = report_path
                    inputs["reference"].write_bytes(b"voice reference")
                    inputs["narrator"].write_bytes(b"narrator reference")
                    inputs["manifest"].write_text(
                        json.dumps(
                            {
                                "voices": [
                                    {
                                        "character": "Kamuta",
                                        "speaker": "kamuta",
                                        "references": [inputs["reference"].name],
                                    }
                                ]
                            }
                        )
                    )
                    inputs["corpus"].write_text(
                        json.dumps(
                            {
                                "schema_version": 1,
                                "samples": [
                                    {"character": "Kamuta", "text": "Sentence"}
                                ],
                            }
                        )
                    )
                    if alias == "hardlink":
                        report_path.hardlink_to(inputs[collision])
                    elif alias == "symlink":
                        symlink_or_skip(report_path, inputs[collision])
                    before = {path.name: path.read_bytes() for path in root.iterdir()}
                    with (
                        patch("vntts.tts_benchmark.benchmark_backend") as benchmark,
                        redirect_stderr(StringIO()) as errors,
                    ):
                        result = main(
                            [
                                "--backend",
                                "pocket-tts",
                                "--output",
                                str(root),
                                "--manifest",
                                str(inputs["manifest"]),
                                "--corpus",
                                str(inputs["corpus"]),
                                "--narrator-reference",
                                str(inputs["narrator"]),
                            ]
                        )
                    self.assertEqual(result, 1)
                    self.assertIn("must differ from input files", errors.getvalue())
                    benchmark.assert_not_called()
                    self.assertEqual(
                        {path.name: path.read_bytes() for path in root.iterdir()},
                        before,
                    )
                    self.assertTrue(report_path.samefile(inputs[collision]))
                    if alias == "symlink":
                        self.assertTrue(report_path.is_symlink())

    def test_cli_replaces_unrelated_report_with_real_benchmark_results(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "narrator.wav"
            reference.write_bytes(b"narrator reference")
            report_path = root / "pocket-tts.json"
            report_path.write_text("old report")
            with (
                patch(
                    "vntts.tts_benchmark.find_default_voice_manifest", return_value=None
                ),
                patch(
                    "vntts.tts_benchmark.create_backend",
                    return_value=FakeRenderingBackend(),
                ),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(
                    main(
                        [
                            "--backend",
                            "pocket-tts",
                            "--output",
                            str(root),
                            "--character",
                            "Narrator",
                            "--narrator-reference",
                            str(reference),
                        ]
                    ),
                    0,
                )
            report = json.loads(report_path.read_text())
            self.assertEqual(report["backend"], "pocket-tts")
            self.assertEqual(report["samples"][0]["character"], "Narrator")
            self.assertEqual(reference.read_bytes(), b"narrator reference")
            self.assertTrue(Path(report["samples"][0]["audio"]).is_file())

    def test_cli_handles_malformed_corpus_without_starting_or_publishing(self):
        errors = StringIO()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus.json"
            corpus.write_text("{", encoding="utf-8")
            output = root / "output"
            with (
                patch(
                    "vntts.tts_benchmark.find_default_voice_manifest",
                    return_value=root / "manifest",
                ),
                patch(
                    "vntts.tts_benchmark.CharacterVoiceRegistry.from_file",
                    return_value=CharacterVoiceRegistry(),
                ),
                patch("vntts.tts_benchmark.benchmark_backend") as benchmark,
                redirect_stderr(errors),
            ):
                self.assertEqual(
                    main(
                        [
                            "--backend",
                            "pocket-tts",
                            "--corpus",
                            str(corpus),
                            "--output",
                            str(output),
                        ]
                    ),
                    1,
                )
            benchmark.assert_not_called()
            self.assertFalse(output.exists())
        self.assertIn("line 1 column 2", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())

    def test_cli_prints_unmeasured_first_audio(self):
        registry = CharacterVoiceRegistry([CharacterVoice("Kamuta", "kamuta")])
        report = {
            "backend": "fake",
            "samples": [
                {
                    "character": "Kamuta",
                    "first_audio_ms": None,
                    "realtime_factor": 1.0,
                    "cached_replay_ms": 2.5,
                }
            ],
        }
        messages = StringIO()
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.tts_benchmark.CharacterVoiceRegistry.from_file",
                return_value=registry,
            ),
            patch("vntts.tts_benchmark.benchmark_backend", return_value=report),
            redirect_stdout(messages),
        ):
            self.assertEqual(
                main(
                    [
                        "--backend",
                        "pocket-tts",
                        "--manifest",
                        "manifest.json",
                        "--character",
                        "Kamuta",
                        "--output",
                        directory,
                    ]
                ),
                0,
            )
            self.assertTrue((Path(directory) / "fake.json").is_file())
        self.assertIn("first audio not measured", messages.getvalue())
        self.assertIn("RTF 1.00, cache 2.5 ms", messages.getvalue())


if __name__ == "__main__":
    unittest.main()
