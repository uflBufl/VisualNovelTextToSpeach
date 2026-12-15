"""Exercise the actual authoring process, frame protocol and caches without GPU weights."""

import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from tests.pregeneration.jobs.test_generation import generation_inputs
from vntts.pregeneration.jobs.generation import OfflineGenerationWorker
from vntts.pregeneration.playback.audition import (
    BackendConfig,
    VoiceAuditionPreviewService,
)
from vntts.pregeneration.playback.coordinator import VoiceAuditionCoordinator
from vntts.speech.backends.fish.backend import FishTTSVoiceRouterBackend
from vntts.speech.backends.fish.model import (
    MODEL_4BIT_IDENTITY,
    MODEL_4BIT_REPO,
    MODEL_IDENTITY,
)
from vntts.speech.backends.streaming import StreamingVoiceRouterBackend
from vntts.speech.errors import TTSSynthesisError
from vntts.speech.synthesis import (
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.worker.factories import create_fish_worker_backend
from vntts.speech.worker.server import worker_main
from vntts.support import PerformanceLog
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class _SyntheticFish(FishTTSVoiceRouterBackend):
    def __init__(self, registry, *, startup_stage=None, **options):
        StreamingVoiceRouterBackend.__init__(
            self,
            registry,
            model_factory=lambda *a, **k: SimpleNamespace(sample_rate=16000),
            **options,
        )
        if startup_stage:
            startup_stage("load-model")
        self.preview_cancelled = False

    def render(self, request):
        def generate():
            pcm = np.ones((1600, 1), dtype=np.float32)
            yield SynthesisChunk(pcm, self.sample_rate, 0, 1.0)
            if request.text == "Interrupt this preview.":
                self.preview_cancelled = request.cancellation.wait(5)
            return SynthesisResult(
                pcm,
                self.sample_rate,
                SynthesisCompletion.CANCELLED
                if request.cancellation_requested()
                else SynthesisCompletion.COMPLETE,
                SynthesisLimits(None, None),
                SynthesisTiming(1.0, 2.0),
                SynthesisDiagnostics(
                    self.name, "fresh-generation", "stable", 0, 1, len(pcm)
                ),
            )

        return SynthesisChunkStream(generate())

    def synthesis_key(self, request):
        if request.text == "Fail after binding.":
            raise RuntimeError("Key unavailable")
        return json.dumps(
            {
                "pid": os.getpid(),
                "cancelled": self.preview_cancelled,
                "cache": str(self.persistent_audio_cache.directory),
                "entries": self.persistent_audio_cache.max_entries,
                "bound": self.persistent_cache_keys.cache
                is self.persistent_audio_cache,
                "transcript": self.registry.voices["actor"].reference_transcript,
                "narrator": self.narrator_reference,
            }
        )


def _serve():
    return worker_main(
        backend_classes={"fish-s2-pro": _SyntheticFish},
        required_modules={"fish-s2-pro": ()},
    )


class FishWorkerHandoffTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch("vntts.speech.backends.fish.model.is_windows_x64", return_value=False)
        )
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.log = PerformanceLog()
        self.enterContext(patch("vntts.support.performance_log", self.log))
        self.inputs, self.plan = generation_inputs(
            self.root, backend="fish-s2-pro", model=MODEL_IDENTITY
        )
        self.paths = (Path(sys.prefix), Path(sys.executable), self.root)
        self.enterContext(
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=self.paths,
            )
        )
        self.process_factory = Mock(side_effect=self.launch)
        self.preview_cancel = Event()
        self.preview = create_fish_worker_backend(
            self.registry("Preview."),
            allow_download=False,
            persistent_audio_cache_directory=self.root / "preview",
            process_factory=self.process_factory,
            startup_cancellation=self.preview_cancel,
            request_timeout=8,
        )
        self.enterContext(self.preview.process)
        self.addCleanup(self.preview.shutdown)
        self.service = VoiceAuditionPreviewService(self.root / "previews")
        self.service._backend = self.preview
        self.service._backend_config = BackendConfig.for_preview(
            "fish-s2-pro", None, None, "stable", xtts_terms_accepted=False
        )
        self.owner = VoiceAuditionCoordinator(self.service)
        self.addCleanup(self.owner.close)
        session = self.owner.session()
        self.new_worker = Mock(side_effect=AssertionError("Unexpected second model"))
        self.generator = OfflineGenerationWorker(
            backend_factory=self.new_worker, retain_isolated_backend=True
        )
        self.generator.backend_reservation = lambda name, cancel: (
            session.reserve_generation_backend(name, cancel_event=cancel)
        )

    @staticmethod
    def registry(transcript):
        return CharacterVoiceRegistry(
            [CharacterVoice("Actor", "Actor", reference_transcript=transcript)]
        )

    @staticmethod
    def launch(_command, **kwargs):
        return subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                "from tests.speech.worker.test_fish_handoff import _serve; raise SystemExit(_serve())",
            ],
            **kwargs,
        )

    def test_worker_confirms_changed_registry_only_after_a_successful_reply(self):
        request = SynthesisRequest("Actor", "Read.")
        initial = self.preview.registry
        send = self.enterContext(
            patch.object(self.preview, "_send", wraps=self.preview._send)
        )

        def check(transcript, *, sent):
            state = json.loads(self.preview.synthesis_key(request))
            self.assertEqual(state["transcript"], transcript)
            self.assertEqual("registry" in send.call_args.args[1], sent)

        check("Preview.", sent=False)
        self.preview.registry = self.registry("Preview.")
        check("Preview.", sent=False)
        for revert in (True, False):
            self.preview.registry = self.registry("Changed.")
            with self.assertRaisesRegex(TTSSynthesisError, "Key unavailable"):
                self.preview.synthesis_key(replace(request, text="Fail after binding."))
            if revert:
                self.preview.registry = initial
            check("Preview." if revert else "Changed.", sent=True)
            check("Preview." if revert else "Changed.", sent=False)

        self.preview.registry = initial
        self.preview.render(request).collect()
        self.assertIn("registry", send.call_args.args[1])
        check("Preview.", sent=False)

    def test_cancelled_preview_cannot_confirm_or_restore_the_previous_registry(self):
        initial = self.preview.registry
        self.preview.registry = self.registry("Temporary.")
        cancel = Event()
        request = SynthesisRequest(
            "Actor", "Interrupt this preview.", preview=True, cancellation=cancel
        )
        stream = self.preview.render(request)
        next(stream)
        cancel.set()
        self.assertIs(stream.collect().completion, SynthesisCompletion.CANCELLED)
        self.preview.registry = initial
        state = json.loads(
            self.preview.synthesis_key(SynthesisRequest("Actor", "Read."))
        )
        self.assertTrue(state["cancelled"])
        self.assertEqual(state["transcript"], "Preview.")
        self.process_factory.assert_called_once()

    def test_interrupted_preview_and_story_share_one_pid_and_rebind_voice_and_cache(
        self,
    ):
        process = self.preview.process
        preview = SynthesisRequest(
            "Actor",
            "Interrupt this preview.",
            preview=True,
            cancellation=self.preview_cancel,
        )
        # A Windows venv launcher can have a different PID from its interpreter.
        worker_pid = json.loads(self.preview.synthesis_key(preview))["pid"]
        self.assertNotEqual(worker_pid, os.getpid())
        stream = self.preview.render(preview)
        next(stream)
        self.preview_cancel.set()
        self.assertIs(stream.collect().completion, SynthesisCompletion.CANCELLED)
        self.assertIsNone(process.poll())
        cancellation = Event()
        with self.generator.generation_session(self.inputs, self.plan):
            session = self.generator._backend_session
            self.assertIsNone(self.service.backend)
            options = dict(
                model_name=MODEL_IDENTITY,
                narrator_reference="Narrator",
                persistent_audio_cache_max_entries=0,
                startup_cancellation=cancellation,
            )
            registry = self.registry("Story.")
            lease = session.factory(
                "fish-s2-pro", registry, session.cache_root, **options
            )
            self.assertIs(lease.process, process)
            self.assertIs(lease.startup_cancellation, cancellation)
            self.owner.close()
            line = SynthesisRequest("Actor", "Read the story.")
            state = json.loads(lease.synthesis_key(line))
            self.assertEqual(
                state,
                {
                    "pid": worker_pid,
                    "cancelled": True,
                    "cache": str(session.cache_root / "audio"),
                    "entries": 0,
                    "bound": True,
                    "transcript": "Story.",
                    "narrator": "Narrator",
                },
            )
            self.assertIs(
                lease.render(line).collect().completion, SynthesisCompletion.COMPLETE
            )
            lease.shutdown()
            retry = session.factory(
                "fish-s2-pro",
                self.registry("Updated."),
                session.cache_root,
                **{**options, "model_name": None},
            )
            self.assertIs(retry.process, process)
            retry_state = json.loads(retry.synthesis_key(line))
            self.assertEqual(retry_state["pid"], worker_pid)
            self.assertEqual(retry_state["transcript"], "Updated.")
            self.assertIsNone(process.poll())
        self.assertIsNotNone(process.poll())
        self.process_factory.assert_called_once()
        self.new_worker.assert_not_called()
        self.assertEqual(self.story_workers(), [(process.pid, "hit")])
        self.assertEqual(
            [
                event["worker_pid"]
                for event in self.log.snapshot()
                if event["operation"] == "fish-startup-load-model"
            ],
            [process.pid],
        )

    def story_workers(self):
        return [
            (event["worker_pid"], event["cache_state"])
            for event in self.log.report()["events"]
            if event["operation"] == "fish-story-worker"
        ]

    def test_four_bit_preview_and_story_share_worker_across_model_aliases(self):
        self.preview.shutdown()
        self.preview = create_fish_worker_backend(
            self.registry("Preview."),
            model_name=MODEL_4BIT_REPO,
            allow_download=False,
            persistent_audio_cache_directory=self.root / "preview",
            process_factory=self.process_factory,
            startup_cancellation=self.preview_cancel,
            request_timeout=8,
        )
        self.enterContext(self.preview.process)
        self.addCleanup(self.preview.shutdown)
        self.service._backend = self.preview
        self.service._backend_config = BackendConfig.for_preview(
            "fish-s2-pro",
            MODEL_4BIT_IDENTITY,
            None,
            "stable",
            xtts_terms_accepted=False,
        )
        process = self.preview.process
        plan = replace(self.plan, synthesis_model=MODEL_4BIT_IDENTITY)
        with self.generator.generation_session(self.inputs, plan):
            session = self.generator._backend_session
            for model in (MODEL_4BIT_IDENTITY, MODEL_4BIT_REPO):
                lease = session.factory(
                    "fish-s2-pro",
                    self.registry("Story."),
                    session.cache_root,
                    model_name=model,
                )
                self.assertIs(lease.process, process)
                self.assertEqual(lease.model_identity, MODEL_4BIT_IDENTITY)
                lease.render(SynthesisRequest("Actor", "Read the story.")).collect()
                self.assertEqual(self.log.report()["events"][-1]["fish_model_bits"], 4)
                lease.shutdown()
            self.assertIsNone(process.poll())
        self.assertIsNotNone(process.poll())
        self.new_worker.assert_not_called()
        self.assertEqual(self.story_workers(), [(process.pid, "hit")])

    def test_dead_preview_starts_a_fresh_story_worker(self):
        process = self.preview.process
        process.terminate()
        process.wait(timeout=5)

        def fresh_worker(name, registry, cache_root, **options):
            worker = create_fish_worker_backend(
                registry,
                process_factory=self.process_factory,
                persistent_audio_cache_directory=cache_root / "audio",
                **options,
            )
            self.enterContext(worker.process)
            self.addCleanup(worker.shutdown)
            return worker

        self.new_worker.side_effect = fresh_worker
        with self.generator.generation_session(self.inputs, self.plan):
            session = self.generator._backend_session
            lease = session.factory(
                "fish-s2-pro", self.registry("Story."), session.cache_root
            )
            replacement = lease.process
            self.assertIsNot(replacement, process)
            self.assertEqual(self.story_workers(), [(replacement.pid, "miss")])
        self.assertIsNotNone(replacement.poll())

    def test_cancelling_generation_terminates_the_transferred_worker(self):
        process = self.preview.process
        cancelled = Event()
        with self.generator.generation_session(self.inputs, self.plan):
            session = self.generator._backend_session
            lease = session.factory(
                "fish-s2-pro", self.registry("Story."), session.cache_root
            )
            stream = lease.render(
                SynthesisRequest(
                    "Actor", "Interrupt this preview.", cancellation=cancelled
                )
            )
            next(stream)
            cancelled.set()
            self.assertIs(stream.collect().completion, SynthesisCompletion.CANCELLED)
            self.assertIsNotNone(process.poll())
        self.new_worker.assert_not_called()

    def test_unclaimed_worker_is_released_on_early_exit(self):
        process = self.preview.process
        with self.generator.generation_session(self.inputs, self.plan):
            self.assertIsNone(process.poll())
        self.assertIsNotNone(process.poll())

    def test_incompatible_model_is_closed_before_replacement(self):
        process = self.preview.process
        plan = replace(self.plan, synthesis_model=MODEL_4BIT_IDENTITY)
        with self.generator.generation_session(self.inputs, plan):
            session = self.generator._backend_session
            with self.assertRaisesRegex(AssertionError, "second model"):
                session.factory(
                    "fish-s2-pro",
                    self.registry("Other."),
                    session.cache_root,
                    model_name=plan.synthesis_model,
                )
            self.assertIsNotNone(process.poll())
        self.new_worker.assert_called_once()
