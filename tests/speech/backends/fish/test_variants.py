"""Keep Fish model precision attached to cached audio and retained workers."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tests.pregeneration.job_fixtures import ambiguous_fixture
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.missing_voice_policy import MissingVoicePolicy
from vntts.authoring.workspace_creation import _resume_run_config
from vntts.pregeneration.jobs.queue import _generation_controls_match
from vntts.pregeneration.jobs.voices import _synthesis_controls
from vntts.pregeneration.playback.audition import BackendConfig, preview_identity
from vntts.settings import AppSettings
from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.fish.model import (
    MODEL_4BIT_IDENTITY,
    MODEL_4BIT_REPO,
    MODEL_GGUF,
    MODEL_GGUF_IDENTITY,
    MODEL_GGUF_Q8,
    MODEL_GGUF_Q8_IDENTITY,
    MODEL_IDENTITY,
    MODEL_REPO,
    fish_model_bits,
    fish_model_identity,
)
from vntts.speech.backends.streaming import StreamingVoiceRouterBackend
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.speech.worker.factories import (
    RetainedWorkerRuntime,
    create_fish_worker_backend,
)
from vntts.voices import CharacterVoiceRegistry


@patch("sys.platform", "darwin")
class FishVariantTests(unittest.TestCase):
    def test_precision_separates_audio_and_reference_conditioning_cache_keys(self):
        registry = CharacterVoiceRegistry()
        with (
            TemporaryDirectory() as directory,
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch.object(
                StreamingVoiceRouterBackend,
                "_load_model",
                return_value=SimpleNamespace(sample_rate=44100),
            ),
        ):
            keys = []
            for model, identity in (
                (MODEL_REPO, MODEL_IDENTITY),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
            ):
                backend = FishTTSVoiceRouterBackend(
                    registry,
                    model_name=model,
                    persistent_audio_cache_directory=Path(directory),
                )
                self.assertEqual(backend.model_name, identity)
                keys.append(
                    tuple(
                        backend.persistent_cache_keys.key(
                            voice_key="Narrator",
                            source_identity="reference.wav",
                            text=text,
                            speed=1.0,
                            reference_transcript="Reference.",
                        )
                        for text in ("", "Speech.")
                    )
                )
            self.assertTrue(
                all(left != right for left, right in zip(*keys, strict=True))
            )

    def test_worker_reports_precision_without_starting_or_reading_model_assets(self):
        with patch(
            "vntts.speech.runtime.paths.resolve_speech_runtime_paths"
        ) as runtime:
            for model, identity in (
                (None, MODEL_IDENTITY),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
                (MODEL_4BIT_IDENTITY, MODEL_4BIT_IDENTITY),
            ):
                worker = create_fish_worker_backend(
                    CharacterVoiceRegistry(), model_name=model, defer_startup=True
                )
                self.addCleanup(worker.shutdown)
                self.assertEqual(worker.model_identity, identity)
            runtime.assert_not_called()

    def test_retained_worker_reuses_precision_aliases_and_reloads_when_it_changes(self):
        first, second = MagicMock(), MagicMock()
        for worker in (first, second):
            worker.process.poll.return_value = None
        factory = MagicMock(side_effect=(first, second))
        runtime = RetainedWorkerRuntime("fish-s2-pro", backend_factory=factory)
        self.addCleanup(runtime.shutdown)
        registry = CharacterVoiceRegistry()
        for model in (None, MODEL_REPO, MODEL_IDENTITY):
            runtime(registry, model_name=model)
        factory.assert_called_once()
        for model in (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY):
            runtime(registry, model_name=model)
        self.assertEqual(factory.call_count, 2)
        first.shutdown.assert_called_once_with()

    def test_preview_evidence_and_configuration_distinguish_precision(self):
        candidate = VoiceCandidate("actor", "Actor", "Actor", ("a" * 64,))

        def identity(model):
            return preview_identity(
                candidate,
                "Preview.",
                backend="fish-s2-pro",
                model=model,
                language=None,
                profile="stable",
            )

        with patch(
            "vntts.speech.runtime.paths.source_runtime_project", return_value=None
        ):
            self.assertEqual(identity(None), identity(MODEL_IDENTITY))
            self.assertEqual(identity(MODEL_4BIT_REPO), identity(MODEL_4BIT_IDENTITY))
            self.assertNotEqual(identity(None), identity(MODEL_4BIT_REPO))
        configurations = [
            BackendConfig.for_preview(
                "fish-s2-pro", model, None, "stable", xtts_terms_accepted=False
            )
            for model in (None, MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY)
        ]
        self.assertNotEqual(configurations[0], configurations[1])
        self.assertEqual(configurations[1], configurations[2])

    def test_planned_models_and_reused_recordings_keep_selected_precision(self):
        with TemporaryDirectory() as directory:
            plan, _, _ = ambiguous_fixture(Path(directory))
            for model, identity in (
                (None, MODEL_IDENTITY),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
            ):
                settings = AppSettings(speech_backend="fish-s2-pro", tts_model=model)
                controls = _synthesis_controls(settings)
                self.assertEqual(controls["model"], identity)
                self.assertEqual(controls["model_identity"], identity)
                fish = replace(
                    plan,
                    synthesis_backend="fish-s2-pro",
                    synthesis_model=model,
                    synthesis_profile="stable",
                )
                recording = {
                    "provider": "fish-s2-pro",
                    "generation_profile": "stable",
                    "model": identity,
                }
                self.assertTrue(_generation_controls_match(recording, fish))
                other = MODEL_IDENTITY if model else MODEL_4BIT_IDENTITY
                self.assertFalse(
                    _generation_controls_match({**recording, "model": other}, fish)
                )

    def test_workspace_resume_pins_each_precision_and_preserves_local_sources(self):
        with TemporaryDirectory() as directory:
            for model, expected in (
                (None, MODEL_IDENTITY),
                (MODEL_REPO, MODEL_IDENTITY),
                (MODEL_4BIT_REPO, MODEL_4BIT_IDENTITY),
                (MODEL_4BIT_IDENTITY, MODEL_4BIT_IDENTITY),
                (directory, directory),
            ):
                config = _resume_run_config(
                    "fish-s2-pro",
                    model,
                    None,
                    MissingVoicePolicy(),
                    FailureRepairPolicy(),
                    (),
                )
                self.assertEqual(config["model"], expected)
                self.assertEqual(config["generation_profile"], "stable")


@patch("sys.platform", "win32")
@patch("platform.machine", lambda: "AMD64")
class WindowsFishVariants(unittest.TestCase):
    def test_distinct_gguf_recordings_workspace_and_preview_controls(self):
        from vntts.release_backends import speech_model_choice

        candidate = VoiceCandidate("actor", "Actor", "Actor", ("a" * 64,))
        previews = set()
        with TemporaryDirectory() as directory:
            plan, _, _ = ambiguous_fixture(Path(directory))
            for model, identity, bits in (
                (MODEL_GGUF, MODEL_GGUF_IDENTITY, 4),
                (MODEL_GGUF_Q8, MODEL_GGUF_Q8_IDENTITY, 8),
            ):
                controls = _synthesis_controls(
                    AppSettings(speech_backend="fish-s2-pro", tts_model=model)
                )
                self.assertEqual(controls["model"], identity)
                self.assertEqual(controls["model_identity"], identity)
                fish = replace(
                    plan,
                    synthesis_backend="fish-s2-pro",
                    synthesis_model=identity,
                    synthesis_profile="stable",
                )
                for recorded in (
                    MODEL_GGUF_IDENTITY,
                    MODEL_GGUF_Q8_IDENTITY,
                    MODEL_IDENTITY,
                    MODEL_4BIT_IDENTITY,
                ):
                    self.assertEqual(
                        _generation_controls_match(
                            {
                                "provider": "fish-s2-pro",
                                "generation_profile": "stable",
                                "model": recorded,
                            },
                            fish,
                        ),
                        recorded == identity,
                    )
                for source in (model, identity):
                    self.assertEqual(fish_model_bits(source), bits)
                    self.assertEqual(fish_model_identity(source), identity)
                    self.assertEqual(speech_model_choice("fish-s2-pro", source), model)
                    config = _resume_run_config(
                        "fish-s2-pro",
                        source,
                        None,
                        MissingVoicePolicy(),
                        FailureRepairPolicy(),
                        (),
                    )
                    self.assertEqual(config["model"], identity)
                    previews.add(
                        preview_identity(
                            candidate,
                            "Hello.",
                            backend="fish-s2-pro",
                            model=source,
                            language=None,
                            profile="stable",
                        )
                    )
        self.assertEqual(len(previews), 2)
        self.assertEqual(
            speech_model_choice("fish-s2-pro", MODEL_IDENTITY), "fish-s2-pro"
        )
