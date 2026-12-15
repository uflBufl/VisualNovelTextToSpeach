"""Qwen's reference transcript must survive routing into its model call."""

import logging
import os
import unittest
import wave
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vntts.pregeneration.jobs.queue import _write_effective_voices
from vntts.pregeneration.jobs.voices import _materialize_voice_catalog
from vntts.speech.backends.qwen.backend import (
    QwenTTSVoiceRouterBackend,
    _require_qwen_model,
)
from vntts.speech.backends.qwen.model import (
    QWEN_CUDA_MODEL,
    QWEN_CUDA_REVISION,
    QWEN_MODEL,
    QWEN_REVISION,
)
from vntts.speech.errors import TTSConfigurationError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.speech.worker.factories import create_qwen_worker_backend
from vntts.speech.worker.protocol import _registry_from_document, _serialize_registry
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class _ConditioningModel:
    sample_rate = 24000
    speech_tokenizer = SimpleNamespace(has_encoder=True)

    def __init__(self):
        self.conditionings = []
        self.prompts = []

    def create_voice_clone_prompt(self, **options):
        self.prompts.append(options)
        return options

    def generate_voice_clone(self, **options):
        prompt = options["voice_clone_prompt"]
        self.conditionings.append((prompt["ref_audio"], prompt["ref_text"]))
        return [np.zeros(2400, dtype=np.float32)], self.sample_rate

    def generate(self, **options):
        self.conditionings.append((options["ref_audio"], options["ref_text"]))
        yield SimpleNamespace(audio=np.zeros(2400, dtype=np.float32), token_count=10)


class QwenBackendTest(unittest.TestCase):
    @patch("vntts.huggingface_auth.hub_download_token", return_value="shared-login")
    def test_qwen_reports_hub_acquisition_before_loading_local_weights(self, _token):
        class Progress:
            def __init__(self, *, unit, total):
                self.total = total

            def refresh(self):
                pass

        for platform, repository, revision in (
            ("darwin", QWEN_MODEL, QWEN_REVISION),
            ("win32", QWEN_CUDA_MODEL, QWEN_CUDA_REVISION),
        ):
            # Older Hub versions expose only file counts; newer ones report bytes.
            for byte_total, download_log in (
                (None, False),
                (None, True),
                (0, False),
                (128, True),
            ):
                with self.subTest(
                    platform=platform, byte_total=byte_total, download_log=download_log
                ):
                    statuses = []
                    model = SimpleNamespace(
                        sample_rate=24000,
                        speech_tokenizer=SimpleNamespace(has_encoder=True),
                        generate=lambda **_options: iter(()),
                    )

                    def snapshot(source, *, revision, token, tqdm_class):
                        self.assertEqual(source, repository)
                        self.assertEqual(revision, expected_revision)
                        self.assertEqual(token, "shared-login")
                        self.assertEqual(statuses, ["Resolving Qwen3-TTS model..."])
                        tqdm_class(unit="files", total=10).refresh()
                        if byte_total is not None:
                            transfer = tqdm_class(unit="B", total=byte_total)
                            transfer.refresh()
                            transfer.refresh()
                        if download_log:
                            logger.info(
                                "Downloading 'weights' to '/cache/private-path'"
                            )
                            logger.info("Downloading 'config' to '/cache/private-path'")
                        self.assertNotIn("Loading local Qwen3-TTS model...", statuses)
                        return "cached-model"

                    def load(*_args, **_options):
                        self.assertEqual(
                            statuses[-1], "Loading local Qwen3-TTS model..."
                        )
                        return model

                    expected_revision = revision
                    logger = logging.getLogger("huggingface_hub.file_download")
                    previous_level = logger.level
                    previous_handlers = logger.handlers[:]
                    previous_filters = logger.filters[:]
                    mx = SimpleNamespace(
                        metal=SimpleNamespace(is_available=lambda: True)
                    )
                    modules = {
                        "huggingface_hub": SimpleNamespace(snapshot_download=snapshot),
                        "huggingface_hub.utils.tqdm": SimpleNamespace(tqdm=Progress),
                        "mlx": SimpleNamespace(core=mx),
                        "mlx.core": mx,
                        "mlx_audio.tts.utils": SimpleNamespace(load_model=load),
                        "torch": Mock(),
                    }
                    with (
                        patch(
                            "vntts.speech.backends.qwen.backend.sys.platform", platform
                        ),
                        patch.dict("sys.modules", modules),
                        patch(
                            "vntts.speech.backends.qwen.backend._cuda_inference_dtype"
                        ),
                        patch(
                            "vntts.speech.backends.qwen.backend._load_cuda_qwen_model",
                            side_effect=load,
                        ),
                    ):
                        QwenTTSVoiceRouterBackend(
                            CharacterVoiceRegistry(), asset_progress=statuses.append
                        )
                    expected = ["Resolving Qwen3-TTS model..."]
                    if byte_total or download_log:
                        expected.append("Downloading Qwen3-TTS model...")
                    expected.append("Loading local Qwen3-TTS model...")
                    self.assertEqual(statuses, expected)
                    self.assertEqual(logger.level, previous_level)
                    self.assertEqual(logger.handlers, previous_handlers)
                    self.assertEqual(logger.filters, previous_filters)

    def test_hub_transfer_observer_preserves_existing_log_verbosity(self):
        from vntts.huggingface_assets import download_snapshot

        logger = logging.getLogger("huggingface_hub.file_download")
        previous_level = logger.level
        records, statuses = [], []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        handler = Capture()

        def snapshot(*_args, **_options):
            logger.info("Downloading 'weights' to '/cache/private-path'")
            logger.warning("Existing warning")
            return "snapshot"

        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        try:
            with patch.dict(
                "sys.modules",
                {
                    "huggingface_hub": SimpleNamespace(snapshot_download=snapshot),
                    "huggingface_hub.utils.tqdm": SimpleNamespace(tqdm=object),
                },
            ):
                download_snapshot(
                    QWEN_CUDA_MODEL, asset="Qwen3-TTS model", report=statuses.append
                )
            self.assertEqual(records, ["Existing warning"])
            self.assertEqual(
                statuses,
                ["Resolving Qwen3-TTS model...", "Downloading Qwen3-TTS model..."],
            )
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)

    def test_qwen_acquisition_failure_does_not_report_local_loading(self):
        from vntts.huggingface_assets import download_snapshot

        logger = logging.getLogger("huggingface_hub.file_download")
        previous_level, previous_filters = logger.level, logger.filters[:]
        statuses = []
        with (
            patch.dict(
                "sys.modules",
                {
                    "huggingface_hub": SimpleNamespace(
                        snapshot_download=Mock(side_effect=OSError("download failed"))
                    ),
                    "huggingface_hub.utils.tqdm": SimpleNamespace(tqdm=object),
                },
            ),
            self.assertRaisesRegex(OSError, "download failed"),
        ):
            download_snapshot(
                QWEN_CUDA_MODEL, asset="Qwen3-TTS model", report=statuses.append
            )
        self.assertEqual(statuses, ["Resolving Qwen3-TTS model..."])
        self.assertEqual(logger.level, previous_level)
        self.assertEqual(logger.filters, previous_filters)

    def test_cuda_loads_qwen_with_native_bf16_or_full_precision(self):
        torch = Mock()
        provider = Mock()
        hub = SimpleNamespace(snapshot_download=Mock(return_value="model"))
        with (
            patch("vntts.speech.backends.qwen.backend.sys.platform", "win32"),
            patch("vntts.huggingface_auth.hub_download_token", return_value=False),
            patch.dict(
                "sys.modules",
                {"torch": torch, "qwen_tts": provider, "huggingface_hub": hub},
            ),
        ):
            for capability, dtype in (
                ((7, 5), torch.float32),
                ((8, 0), torch.bfloat16),
            ):
                with self.subTest(capability=capability):
                    torch.cuda.get_device_capability.return_value = capability
                    QwenTTSVoiceRouterBackend(CharacterVoiceRegistry())
                    provider.Qwen3TTSModel.from_pretrained.assert_called_with(
                        "model",
                        device_map="cuda:0",
                        dtype=dtype,
                        attn_implementation="sdpa",
                    )

    def test_invalid_volume_never_downloads_or_loads_model(self):
        for platform in ("darwin", "win32"):
            for volume in (True, "0.5", None, -0.1, 1.1, float("nan"), float("inf")):
                for injected in (False, True):
                    with self.subTest(
                        platform=platform, volume=volume, injected=injected
                    ):
                        download = Mock()
                        factory = Mock()
                        with (
                            patch(
                                "vntts.speech.backends.qwen.backend.sys.platform",
                                platform,
                            ),
                            patch.dict(
                                "sys.modules",
                                {
                                    "huggingface_hub": SimpleNamespace(
                                        snapshot_download=download
                                    )
                                },
                            ),
                            patch(
                                "vntts.speech.backends.qwen.backend._cuda_inference_dtype"
                            ) as cuda,
                            self.assertRaises(TTSConfigurationError),
                        ):
                            QwenTTSVoiceRouterBackend(
                                CharacterVoiceRegistry(),
                                volume=volume,
                                model_factory=factory if injected else None,
                            )
                        download.assert_not_called()
                        factory.assert_not_called()
                        cuda.assert_not_called()

    def test_unsupported_platform_refusal_precedes_volume_admission(self):
        with (
            patch("vntts.speech.backends.qwen.backend.sys.platform", "linux"),
            self.assertRaisesRegex(
                TTSConfigurationError, "requires Apple Silicon or Windows CUDA"
            ),
        ):
            QwenTTSVoiceRouterBackend(CharacterVoiceRegistry(), volume=False)

    def test_qwen_factory_rejects_invalid_volume_before_runtime_install(self):
        for options in ({}, {"runtime_directory": Path("/tmp/qwen-runtime")}):
            with self.subTest(options=options):
                with (
                    patch(
                        "vntts.speech.runtime.installation.ensure_speech_runtime"
                    ) as prepare,
                    patch(
                        "vntts.speech.worker.factories._isolated_backend_constructor"
                    ) as construct,
                    self.assertRaises(TTSConfigurationError),
                ):
                    create_qwen_worker_backend(
                        CharacterVoiceRegistry(), volume=False, **options
                    )
                prepare.assert_not_called()
                construct.assert_not_called()

    def test_qwen_accepts_mlx_dynamic_speech_tokenizer(self):
        class DynamicModel:
            sample_rate = 24000

            def __init__(self):
                self._tokenizer = SimpleNamespace(has_encoder=True)

            def __getattr__(self, name):
                if name == "speech_tokenizer":
                    return self._tokenizer
                raise AttributeError(name)

            def generate(self, **_options):
                return iter(())

        model = DynamicModel()
        self.assertIs(_require_qwen_model(model), model)
        model._tokenizer.has_encoder = False
        with self.assertRaisesRegex(TTSConfigurationError, "encoder is missing"):
            _require_qwen_model(model)

    def test_qwen_reuses_the_installed_mlx_runtime(self):
        root = Path("/tmp/test-moss-mlx-runtime")
        registry = CharacterVoiceRegistry()
        with (
            patch("vntts.speech.worker.factories.sys.platform", "darwin"),
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                return_value=(root, None, None),
            ) as prepare,
            patch(
                "vntts.speech.worker.factories._isolated_backend_constructor",
                return_value="worker",
            ) as construct,
        ):
            self.assertEqual(create_qwen_worker_backend(registry), "worker")
        prepare.assert_called_once()
        self.assertEqual(prepare.call_args.args, ("moss-tts",))
        self.assertEqual(construct.call_args.args, ("qwen-tts", registry))
        self.assertEqual(construct.call_args.kwargs["runtime_directory"], root)

    def test_qwen_offline_factory_resolves_existing_runtime_without_installing(self):
        root = Path("/tmp/existing-qwen-runtime")
        with (
            patch(
                "vntts.speech.backends.qwen.model.resolve_qwen_runtime_paths",
                return_value=(root, root / "python", root / "site"),
            ) as resolve,
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as install,
            patch(
                "vntts.speech.worker.factories._isolated_backend_constructor"
            ) as construct,
        ):
            create_qwen_worker_backend(CharacterVoiceRegistry(), allow_download=False)
        resolve.assert_called_once_with()
        install.assert_not_called()
        self.assertEqual(construct.call_args.kwargs["runtime_directory"], root)

    def test_qwen_deferred_offline_runtime_uses_shared_selection_without_installation(
        self,
    ):
        root = Path("/tmp/existing-qwen-runtime")
        backend = IsolatedSpeechBackend(
            "qwen-tts",
            CharacterVoiceRegistry(),
            defer_startup=True,
            allow_download=False,
        )
        self.addCleanup(backend.shutdown)
        with (
            patch(
                "vntts.speech.backends.qwen.model.resolve_qwen_runtime_paths",
                return_value=(root, root / "python", root / "site"),
            ) as resolve,
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as install,
        ):
            backend._prepare_runtime(None)
        resolve.assert_called_once_with(None)
        install.assert_not_called()
        self.assertEqual(backend.runtime_root, root)

    def test_qwen_runtime_override_matches_for_eager_and_deferred_loading(self):
        root = Path("/tmp/configured-qwen-runtime")
        for deferred in (False, True):
            with (
                self.subTest(deferred=deferred),
                patch.dict(os.environ, {"VNTTS_QWEN_RUNTIME": str(root)}),
                patch("vntts.speech.worker.factories.sys.platform", "darwin"),
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime",
                    return_value=(root, root / "python", root / "site"),
                ) as ensure,
            ):
                if deferred:
                    backend = IsolatedSpeechBackend(
                        "qwen-tts", CharacterVoiceRegistry(), defer_startup=True
                    )
                    self.addCleanup(backend.shutdown)
                    backend._prepare_runtime(None)
                else:
                    with patch(
                        "vntts.speech.worker.factories._isolated_backend_constructor"
                    ):
                        create_qwen_worker_backend(CharacterVoiceRegistry())
                ensure.assert_called_once_with(
                    "qwen-tts",
                    runtime_directory=str(root),
                    cancellation=None,
                    progress=None,
                )

    def test_qwen_rejects_invalid_startup_callbacks_before_runtime_install(self):
        registry = CharacterVoiceRegistry()
        for option in ("startup_cancellation", "startup_progress"):
            for runtime_options in (
                {},
                {"runtime_directory": Path("/tmp/qwen-runtime")},
            ):
                with self.subTest(option=option, runtime_options=runtime_options):
                    with (
                        patch(
                            "vntts.speech.runtime.installation.ensure_speech_runtime"
                        ) as prepare,
                        patch(
                            "vntts.speech.worker.factories._isolated_backend_constructor"
                        ) as construct,
                    ):
                        with self.assertRaises(TTSConfigurationError):
                            create_qwen_worker_backend(
                                registry, **runtime_options, **{option: 42}
                            )
                    prepare.assert_not_called()
                    construct.assert_not_called()

    def test_windows_uses_its_own_cuda_runtime(self):
        root = Path("C:/qwen-runtime")
        registry = CharacterVoiceRegistry()
        with (
            patch("vntts.speech.worker.factories.sys.platform", "win32"),
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                return_value=(root, None, None),
            ) as prepare,
            patch(
                "vntts.speech.worker.factories._isolated_backend_constructor",
                return_value="worker",
            ) as construct,
        ):
            self.assertEqual(create_qwen_worker_backend(registry), "worker")
        self.assertEqual(prepare.call_args.args, ("qwen-tts",))
        self.assertEqual(construct.call_args.kwargs["runtime_directory"], root)

    def test_windows_cuda_uses_exact_prompt_and_bounded_pcm(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 24000)
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Narrator",
                        "Narrator",
                        references=(reference,),
                        reference_transcript="The original words.",
                    )
                ]
            )
            prompts = []
            calls = []

            class FakeCudaModel:
                sample_rate = 24000

                def create_voice_clone_prompt(self, **options):
                    prompts.append(options)
                    return "cached-prompt"

                def generate_voice_clone(self, **options):
                    calls.append(options)
                    return [np.zeros(2400, dtype=np.float32)], 24000

            fake_torch = SimpleNamespace(
                inference_mode=nullcontext, manual_seed=lambda _: None
            )
            with (
                patch("vntts.speech.backends.qwen.backend.sys.platform", "win32"),
                patch.dict("sys.modules", {"torch": fake_torch}),
            ):
                backend = QwenTTSVoiceRouterBackend(
                    registry,
                    narrator_reference=reference,
                    model_factory=lambda _name, lazy=False: FakeCudaModel(),
                    persistent_audio_cache_directory=Path(directory) / "cache",
                )
                self.assertEqual(backend.device, "cuda")
                self.assertIs(backend.torch, fake_torch)
                with patch.object(
                    backend, "_persistent_cache_key", side_effect=AssertionError
                ):
                    for _ in range(2):
                        result = backend.render(
                            SynthesisRequest(
                                voice="Narrator",
                                text="A new line.",
                                cache_policy=SynthesisCachePolicy.BYPASS,
                            )
                        ).collect()
                        self.assertEqual(
                            result.completion, SynthesisCompletion.COMPLETE
                        )
                        self.assertEqual(result.sample_rate, 24000)
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0]["ref_text"], "The original words.")
            self.assertFalse(prompts[0]["x_vector_only_mode"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["voice_clone_prompt"], "cached-prompt")
            self.assertGreater(calls[0]["max_new_tokens"], 0)

            backend.registry = CharacterVoiceRegistry(
                [CharacterVoice("Narrator", "Narrator", references=(reference,))]
            )
            with (
                patch("vntts.speech.backends.qwen.backend.sys.platform", "win32"),
                patch.dict("sys.modules", {"torch": fake_torch}),
            ):
                result = backend.render(
                    SynthesisRequest(
                        voice="Narrator",
                        text="Another line.",
                        cache_policy=SynthesisCachePolicy.BYPASS,
                    )
                ).collect()
            self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
            self.assertIsNone(prompts[1]["ref_text"])
            self.assertTrue(prompts[1]["x_vector_only_mode"])

    def test_reference_text_reaches_model_when_available(self):
        with TemporaryDirectory() as directory:
            reference = Path(directory) / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(24000)
                output.writeframes(b"\0\0" * 24000)

            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Narrator",
                        "Narrator",
                        references=(reference,),
                        reference_transcript="The exact original line.",
                    )
                ]
            )
            restored = _registry_from_document(_serialize_registry(registry))
            calls = []

            class FakeModel:
                sample_rate = 24000
                speech_tokenizer = SimpleNamespace(has_encoder=True)

                def generate(self, **options):
                    calls.append(options)
                    yield SimpleNamespace(
                        audio=np.zeros(2400, dtype=np.float32), token_count=10
                    )

            with patch("vntts.speech.backends.qwen.backend.sys.platform", "darwin"):
                backend = QwenTTSVoiceRouterBackend(
                    restored,
                    narrator_reference=reference,
                    model_factory=lambda _name, lazy=False: FakeModel(),
                    persistent_audio_cache_directory=Path(directory) / "cache",
                )
                result = backend.render(
                    SynthesisRequest(voice="Narrator", text="A new line.")
                ).collect()
                self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
                self.assertEqual(calls[0]["ref_text"], "The exact original line.")
                self.assertEqual(calls[0]["ref_audio"], str(reference.resolve()))
                self.assertFalse(calls[0]["stream"])

                missing = CharacterVoiceRegistry(
                    [CharacterVoice("Narrator", "Narrator", references=(reference,))]
                )
                backend.registry = missing
                result = backend.render(
                    SynthesisRequest(voice="Narrator", text="Another line.")
                ).collect()
                self.assertEqual(result.completion, SynthesisCompletion.COMPLETE)
                self.assertIsNone(calls[-1]["ref_text"])
                self.assertNotEqual(
                    backend._persistent_cache_key(
                        "narrator", "Another line.", reference.resolve()
                    ),
                    QwenTTSVoiceRouterBackend(
                        restored,
                        narrator_reference=reference,
                        model_factory=lambda _name, lazy=False: FakeModel(),
                        persistent_audio_cache_directory=Path(directory) / "cache",
                    )._persistent_cache_key(
                        "narrator", "Another line.", reference.resolve()
                    ),
                )

    def test_narrator_override_binds_transcript_to_effective_wav(self):
        for platform in ("darwin", "win32"):
            with self.subTest(platform=platform), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                first, donor, unknown = (
                    root / name for name in ("first.wav", "donor.wav", "unknown.wav")
                )
                for sample, source in enumerate((first, donor, unknown)):
                    with wave.open(str(source), "wb") as output:
                        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        output.writeframes(bytes((sample, 0)) * 2400)
                registry = CharacterVoiceRegistry(
                    [
                        CharacterVoice(
                            "Narrator",
                            "Narrator",
                            references=(first, unknown),
                            reference_transcript="Words from the first recording.",
                        ),
                    ]
                )
                # Runtime assignments can supply references absent from the catalog.
                registry.assignments["assigned"] = CharacterVoice(
                    "Donor",
                    "Donor",
                    references=(donor,),
                    reference_transcript="  Words from the donor recording.  ",
                )
                model = _ConditioningModel()
                fake_torch = SimpleNamespace(inference_mode=nullcontext)
                with (
                    patch("vntts.speech.backends.qwen.backend.sys.platform", platform),
                    patch.dict("sys.modules", {"torch": fake_torch}),
                ):
                    backend = QwenTTSVoiceRouterBackend(
                        registry,
                        narrator_reference=donor,
                        model_factory=lambda _name, lazy=False: model,
                        persistent_audio_cache_directory=root / "cache",
                    )
                    request = SynthesisRequest(
                        voice="Narrator",
                        text="A new line.",
                        cache_policy=SynthesisCachePolicy.BYPASS,
                    )
                    key = backend.synthesis_key(request)
                    self.assertEqual(
                        key,
                        backend._persistent_cache_key("narrator", request.text, donor),
                    )
                    for character in ("Narrator", "Unknown character"):
                        backend.render(
                            SynthesisRequest(
                                voice=character,
                                text=request.text,
                                cache_policy=SynthesisCachePolicy.BYPASS,
                            )
                        ).collect()
                    self.assertEqual(
                        model.conditionings,
                        [(str(donor), "Words from the donor recording.")] * 2,
                    )
                    backend.narrator_reference = unknown
                    self.assertNotEqual(key, backend.synthesis_key(request))
                    backend.render(request).collect()
                    self.assertEqual(model.conditionings[-1], (str(unknown), None))
                    if platform == "win32":
                        self.assertFalse(model.prompts[0]["x_vector_only_mode"])
                        self.assertTrue(model.prompts[-1]["x_vector_only_mode"])

    def test_audio_cache_tracks_reference_content_and_transcript(self):
        for platform in ("darwin", "win32"):
            with self.subTest(platform=platform), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                reference = root / "reference.wav"

                def write_reference(sample):
                    with wave.open(str(reference), "wb") as output:
                        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                        output.writeframes(bytes((sample, 0)) * 2400)

                def registry(transcript):
                    return CharacterVoiceRegistry(
                        [
                            CharacterVoice(
                                "Narrator",
                                "Shared speaker",
                                references=(reference,),
                                reference_transcript=transcript,
                            )
                        ]
                    )

                write_reference(0)
                model = _ConditioningModel()
                with (
                    patch("vntts.speech.backends.qwen.backend.sys.platform", platform),
                    patch.dict(
                        "sys.modules",
                        {"torch": SimpleNamespace(inference_mode=nullcontext)},
                    ),
                ):
                    backend = QwenTTSVoiceRouterBackend(
                        registry("Original words."),
                        narrator_reference=reference,
                        model_factory=lambda _name, lazy=False: model,
                        persistent_audio_cache_directory=root / "cache",
                        persistent_audio_cache_max_entries=0,
                    )
                    request = SynthesisRequest(voice="Narrator", text="A new line.")
                    original_key = backend.synthesis_key(request)
                    backend.render(request).collect()
                    self.assertEqual(
                        backend.render(request).collect().diagnostics.cache_source,
                        "memory-cache",
                    )
                    backend.registry = registry("Corrected words.")
                    self.assertNotEqual(original_key, backend.synthesis_key(request))
                    backend.render(request).collect()
                    corrected_key = backend.synthesis_key(request)
                    write_reference(1)
                    self.assertNotEqual(corrected_key, backend.synthesis_key(request))
                    backend.render(request).collect()
                    self.assertEqual(
                        model.conditionings,
                        [
                            (str(reference), "Original words."),
                            (str(reference), "Corrected words."),
                            (str(reference), "Corrected words."),
                        ],
                    )
                    if platform == "win32":
                        self.assertEqual(len(model.prompts), len(model.conditionings))

    def test_named_voices_keep_selected_transcript_and_speaker_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 2400)
            voices = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        name,
                        "Shared speaker",
                        references=(reference,),
                        reference_transcript=transcript,
                    )
                    for name, transcript in (
                        ("First", "First words."),
                        ("Second", "Second words."),
                    )
                ]
            )
            model = _ConditioningModel()
            with patch("vntts.speech.backends.qwen.backend.sys.platform", "darwin"):
                backend = QwenTTSVoiceRouterBackend(
                    voices,
                    model_factory=lambda _name, lazy=False: model,
                    persistent_audio_cache_directory=root / "cache",
                )
                voices.set_assignment("Guest", "character:second")
                with patch.object(voices, "unique_voices", side_effect=AssertionError):
                    for character, donor in (
                        ("First", "First"),
                        ("Second", "Second"),
                        ("Guest", "Second"),
                    ):
                        text = (
                            "Another line." if character == "Guest" else "A new line."
                        )
                        with patch.object(
                            voices,
                            "resolve_with_reference",
                            wraps=voices.resolve_with_reference,
                        ) as resolve:
                            prepared = backend.prepare(character, text)
                        resolve.assert_called_once_with(character)
                        self.assertEqual(prepared.voice_key, "Shared speaker")
                        self.assertEqual(
                            prepared.prompt_audio_codes[1], f"{donor} words."
                        )
                        backend.render(
                            SynthesisRequest(voice=character, text=text)
                        ).collect()
            self.assertEqual(
                model.conditionings,
                [
                    (str(reference), "First words."),
                    (str(reference), "Second words."),
                    (str(reference), "Second words."),
                ],
            )

    def test_preparation_uses_one_conditioning_snapshot_for_prompt_and_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 2400)
            voice = CharacterVoice(
                "Narrator",
                "Narrator",
                references=(reference,),
                reference_transcript="Original words.",
            )
            with patch("vntts.speech.backends.qwen.backend.sys.platform", "darwin"):
                backend = QwenTTSVoiceRouterBackend(
                    CharacterVoiceRegistry([voice]),
                    narrator_reference=reference,
                    model_factory=lambda _name, lazy=False: _ConditioningModel(),
                    persistent_audio_cache_directory=root / "cache",
                )
                request = SynthesisRequest(voice="Narrator", text="A new line.")
                key = backend.synthesis_key(request)
                original = backend._persistent_conditioning_key

                def change_registry(*args, **kwargs):
                    result = original(*args, **kwargs)
                    backend.registry = CharacterVoiceRegistry(
                        [
                            CharacterVoice(
                                "Narrator", "Narrator", references=(reference,)
                            )
                        ]
                    )
                    return result

                with patch.object(
                    backend, "_persistent_conditioning_key", side_effect=change_registry
                ):
                    prepared = backend.prepare("Narrator", request.text)
                self.assertEqual(prepared.persistent_cache_key, key)
                self.assertEqual(
                    prepared.prompt_audio_codes, (str(reference), "Original words.")
                )

    def test_offline_reference_carries_optional_transcript(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 24000)
            digest = sha256(reference.read_bytes()).hexdigest()
            voice = CharacterVoice(
                "Narrator",
                "Narrator",
                references=(reference,),
                reference_root=root,
                reference_transcript="The original line.",
            )
            staging = root / "jobs" / "job" / "staging"
            staging.mkdir(parents=True)
            effective = {
                "routes": {"Narrator": (voice, (digest,), "Narrator")},
                "narrator_roles": (),
                "line_voice_characters": {},
            }
            entries = _write_effective_voices(staging, effective)
            self.assertEqual(
                entries[0]["vntts.reference_transcript"], "The original line."
            )
            effective["routes"]["Narrator"] = (
                CharacterVoice(
                    "Narrator", "Narrator", references=(reference,), reference_root=root
                ),
                (digest,),
                "Narrator",
            )
            missing_staging = root / "jobs" / "job" / "missing-staging"
            missing_staging.mkdir(parents=True)
            entries = _write_effective_voices(missing_staging, effective)
            self.assertNotIn("vntts.reference_transcript", entries[0])

    def test_voice_catalog_snapshot_keeps_reference_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            with wave.open(str(reference), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes(b"\0\0" * 24000)
            registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Matilda",
                        "Matilda",
                        references=(reference,),
                        reference_root=root,
                        reference_transcript="The original line.",
                    )
                ]
            )
            store = SimpleNamespace(directory_for=lambda _job_id: root / "job")
            manifest = _materialize_voice_catalog(
                store, SimpleNamespace(job_id="job"), registry
            )
            restored = CharacterVoiceRegistry.from_file(manifest)
            self.assertEqual(
                restored.resolve("Matilda").reference_transcript,
                "The original line.",
            )
