import json
import os
import queue
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import replace
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from tests.speech.worker.process_fixtures import FakeProcess
from tests.symlink_support import symlink_or_skip
from vntts.audio.control import AudioDeviceChangedError
from vntts.audio.observer import playback_preparation_context
from vntts.audio.playback import replay_audio_capture_context
from vntts.model_assets import ModelAssetManager
from vntts.speech.backends.fish.batch import FISH_MAX_BATCH_SIZE
from vntts.speech.errors import (
    SpeechRuntimeError,
    TTSConfigurationError,
    TTSInputError,
    TTSSynthesisError,
)
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisRequest,
    SynthesisResult,
    SynthesisTiming,
)
from vntts.speech.worker.bootstrap import write_frame
from vntts.speech.worker.client import (
    FatalSpeechWorkerError,
    IsolatedSpeechBackend,
    _is_worker_process,
)
from vntts.speech.worker.factories import (
    RetainedWorkerRuntime,
    create_moss_worker_backend,
)
from vntts.speech.worker.protocol import (
    _read_frame,
    _registry_from_document,
    _result_document,
    _result_document_value,
    _serialize_registry,
)
from vntts.speech.worker.registry import _REQUIRED_MODULES
from vntts.speech.worker.server import (
    _backend_runtime_metadata,
    _is_worker_backend,
    _module_health,
    worker_main,
)
from vntts.voices import CharacterVoice, CharacterVoiceRegistry, VoiceManifestError

SYNTHETIC_RUNTIME_PATHS = (
    Path("/runtime").resolve(),
    Path("/runtime/python").resolve(),
    Path("/site").resolve(),
)


class FakeWorkerBackend:
    sample_rate = 24_000
    device = "cpu"

    def __init__(self, registry, *, narrator_reference=None):
        self.registry = registry
        self.narrator_reference = narrator_reference

    def prime(self, voice):
        return voice == "Narrator"

    def set_live_mode_active(self, active):
        return bool(active)

    def render(self, request):
        def produce():
            pcm = np.array([[0.25], [-0.25]], dtype=np.float32)
            yield SynthesisChunk(pcm, self.sample_rate, 0, 12.5)
            return SynthesisResult(
                pcm=pcm,
                sample_rate=self.sample_rate,
                completion=SynthesisCompletion.COMPLETE,
                limits=SynthesisLimits(None, None),
                timing=SynthesisTiming(12.5, 20.0),
                diagnostics=SynthesisDiagnostics(
                    "fake",
                    "fresh-generation",
                    request.generation_profile,
                    request.seed,
                    1,
                    len(pcm),
                ),
            )

        return SynthesisChunkStream(produce())


class BackendFactoryTests(unittest.TestCase):
    def test_invalid_retained_options_preserve_worker_and_configuration(self):
        registry = CharacterVoiceRegistry()
        cancellation = Event()
        progress = MagicMock()
        worker = MagicMock(
            registry=registry,
            narrator_reference="alba",
            startup_cancellation=cancellation,
            startup_progress=progress,
        )
        worker.process.poll.return_value = None
        factory = MagicMock(return_value=worker)
        runtime = RetainedWorkerRuntime("pocket-tts", backend_factory=factory)
        runtime(
            registry,
            narrator_reference="alba",
            startup_cancellation=cancellation,
            startup_progress=progress,
        )
        identity = runtime._identity
        for options in (
            {"narrator_reference": "bella", "volume": False},
            {"narrator_reference": 42},
            {"narrator_reference": "bella", "startup_cancellation": 42},
            {"startup_cancellation": Event(), "startup_progress": 42},
        ):
            with self.subTest(options=options):
                with self.assertRaises(TTSConfigurationError):
                    runtime(CharacterVoiceRegistry(), **options)
                self.assertIs(runtime._instance, worker)
                self.assertEqual(runtime._identity, identity)
                self.assertIs(worker.registry, registry)
                self.assertEqual(worker.narrator_reference, "alba")
                self.assertIs(worker.startup_cancellation, cancellation)
                self.assertIs(worker.startup_progress, progress)
                worker.shutdown.assert_not_called()
                worker.set_volume.assert_not_called()
                factory.assert_called_once()

    def test_retained_reuse_preserves_omitted_narrator_and_raw_volume_setter(self):
        registry = CharacterVoiceRegistry()
        worker = MagicMock(narrator_reference="alba")
        worker.process.poll.return_value = None
        runtime = RetainedWorkerRuntime(
            "pocket-tts", backend_factory=MagicMock(return_value=worker)
        )
        runtime(registry)
        runtime(registry, volume=1)
        self.assertEqual(worker.narrator_reference, "alba")
        worker.set_volume.assert_called_once_with(1)
        self.assertIs(type(worker.set_volume.call_args.args[0]), int)

    def test_retained_worker_reuses_only_unchanged_live_process(self):
        registry = CharacterVoiceRegistry()
        first = MagicMock(narrator_reference="alba")
        first.process.poll.return_value = None
        second = MagicMock(narrator_reference="bella")
        second.process.poll.return_value = None
        factory = MagicMock(side_effect=(first, second))
        runtime = RetainedWorkerRuntime(
            "pocket-tts",
            backend_factory=factory,
        )

        runtime(registry, narrator_reference="alba", volume=0.5).shutdown()
        runtime(registry, narrator_reference="alba", volume=0.8).shutdown()

        factory.assert_called_once()
        first.set_volume.assert_called_once_with(0.8)

        runtime(registry, narrator_reference="bella", volume=0.8).shutdown()
        self.assertEqual(factory.call_count, 2)
        first.shutdown.assert_called_once_with()

        runtime.shutdown()
        second.shutdown.assert_called_once_with()

    def test_retained_pocket_cache_lookup_uses_selected_variant(self):
        registry = CharacterVoiceRegistry()
        worker = MagicMock(narrator_reference="alba")
        worker.process.poll.return_value = None
        runtime = RetainedWorkerRuntime(
            "pocket-tts", backend_factory=MagicMock(return_value=worker)
        )
        self.addCleanup(runtime.shutdown)
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_cache",
                return_value=None,
            ) as cloning,
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                return_value=None,
            ) as public,
        ):
            runtime(registry, model_name="english_18m_2026-10").shutdown()
        cloning.assert_called_once_with("english_18m_2026-10")
        public.assert_called_once_with("english_18m_2026-10")

    def test_retained_pocket_worker_reloads_after_local_model_setup(self):
        registry = CharacterVoiceRegistry()
        public = MagicMock(narrator_reference="alba")
        public.process.poll.return_value = None
        original = MagicMock(narrator_reference="alba")
        original.process.poll.return_value = None
        factory = MagicMock(side_effect=(public, original))
        runtime = RetainedWorkerRuntime("pocket-tts", backend_factory=factory)
        self.addCleanup(runtime.shutdown)
        with (
            patch(
                "vntts.speech.backends.pocket.model.pocket_model_cache",
                side_effect=[None, Path("/same-hub")],
            ),
            patch(
                "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                return_value=Path("/same-hub"),
            ),
        ):
            runtime(registry).shutdown()
            runtime(registry).shutdown()
        self.assertEqual(factory.call_count, 2)
        public.shutdown.assert_called_once_with()

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=True,
    )
    @patch("vntts.speech.backends.moss.cpp_backend.MossCppVoiceRouterBackend")
    def test_native_moss_passes_model_options(self, native, _requested):
        registry = CharacterVoiceRegistry()

        create_moss_worker_backend(
            registry,
            model_name="model.gguf",
        )

        native.assert_called_once_with(registry, model_name="model.gguf")


class DeferredWorkerStartupTests(unittest.TestCase):
    def test_loading_assets_keeps_cache_paths_in_diagnostics_without_a_callback(self):
        backend = self.backend()
        for overrides, expected in (
            ({"HF_HUB_CACHE": "explicit-cache"}, "explicit-cache"),
            ({"HUGGINGFACE_HUB_CACHE": "legacy-cache"}, "legacy-cache"),
            ({}, str(Path("model-home") / "hub")),
        ):
            with self.subTest(overrides=overrides):
                with self.assertLogs(
                    "vntts.speech.worker.client", level="INFO"
                ) as logs:
                    backend._report_loading_assets(
                        {"HF_HOME": "model-home", **overrides}
                    )
                self.assertIn(expected, "\n".join(logs.output))

    def test_background_failures_keep_exception_paths_out_of_statuses(self):
        statuses = []
        backend = self.backend(startup_progress=statuses.append)
        error = TTSConfigurationError("Cannot read /internal-cache/model.bin")
        with (
            patch.object(backend, "_prepare_runtime", side_effect=error),
            self.assertLogs("vntts.speech.worker.client", level="ERROR") as logs,
        ):
            future = backend.load_in_background()
            with self.assertRaises(TTSConfigurationError) as raised:
                future.result(3)
            self.assertTrue(backend._startup.finished.wait(3))
        self.assertIs(raised.exception, error)
        self.assertEqual(
            statuses, ["Fallback speech model failed to load; retry on demand"]
        )
        self.assertIn(str(error), "\n".join(logs.output))
        statuses.clear()
        with (
            patch.object(backend, "warm_up", side_effect=error),
            self.assertLogs("vntts.speech.worker.client", level="ERROR") as logs,
        ):
            backend._warm_background_voices(None, lambda: False)
        self.assertEqual(
            statuses, ["Voice warm-up was incomplete; voices will load on demand"]
        )
        self.assertIn(str(error), "\n".join(logs.output))

    def test_pocket_worker_uses_its_only_profile_when_settings_retain_stable(self):
        backend = IsolatedSpeechBackend(
            "pocket-tts",
            CharacterVoiceRegistry(),
            generation_profile="stable",
            defer_startup=True,
        )
        self.addCleanup(backend.shutdown)
        self.assertEqual(backend.generation_profile, "default")

    def test_pocket_worker_exposes_distinct_variant_and_legacy_full_model(self):
        small = self.backend(model_name="english_18m_2026-10")
        full = self.backend(model_name="english_2026-10")
        self.assertEqual(small.model_name, "english_18m_2026-10")
        self.assertEqual(small.worker_options["model_name"], "english_18m_2026-10")
        self.assertEqual(full.model_name, "pocket-tts")

    def backend(self, **options):
        backend = IsolatedSpeechBackend(
            "pocket-tts", CharacterVoiceRegistry(), defer_startup=True, **options
        )
        self.addCleanup(backend.shutdown)
        return backend

    @staticmethod
    def ready(backend):
        backend.process = FakeProcess(None)
        backend.health = {"type": "health"}

    def test_configuration_and_prepared_request_do_not_install_or_launch(self):
        with patch(
            "vntts.speech.runtime.installation.ensure_speech_runtime"
        ) as install:
            process_factory = MagicMock()
            backend = self.backend(process_factory=process_factory)
            prepared = backend.prepare_playback("Bob", "Prepared line")
        self.assertIsNone(backend.process)
        self.assertIsNotNone(backend.capabilities)
        self.assertIsInstance(backend.registry, CharacterVoiceRegistry)
        self.assertEqual(prepared.payload.voice, "Bob")
        self.assertEqual(prepared.payload.voice_key, "narrator")
        self.assertEqual(prepared.payload.voice_reference_id, "voice:narrator:built-in")
        install.assert_not_called()
        process_factory.assert_not_called()

    def test_observed_worker_load_reports_only_actual_cold_start(self):
        backend = self.backend()
        phases = []
        token = playback_preparation_context.set(phases.append)
        try:
            with (
                patch.object(backend, "_prepare_runtime"),
                patch.object(
                    backend,
                    "_start_worker",
                    side_effect=lambda **_: self.ready(backend),
                ),
            ):
                backend._ensure_worker()
                self.assertEqual(phases, ["loading-model", "worker-ready"])
                phases.clear()
                backend._ensure_worker()
                self.assertEqual(phases, [])
        finally:
            playback_preparation_context.reset(token)

    def test_parent_forwards_only_scoped_preparation_before_first_pcm(self):
        backend = self.backend()
        phases = []
        result = (
            FakeWorkerBackend(backend.registry)
            .render(SynthesisRequest("Narrator", "Private line."))
            .collect()
        )
        process = FakeProcess(None)
        for observed in (True, False):
            with self.subTest(observed=observed):
                index = 0

                def next_frame(*_args, **_kwargs):
                    nonlocal index
                    request_id = send.call_args.args[1]["request_id"]
                    documents = [
                        {
                            "type": "preparation-phase",
                            "request_id": "other",
                            "phase": "preparing-voice",
                        },
                        {
                            "type": "preparation-phase",
                            "request_id": request_id,
                            "phase": ["invalid"],
                        },
                        {
                            "type": "preparation-phase",
                            "request_id": request_id,
                            "phase": "preparing-voice",
                        },
                        {
                            "type": "preparation-phase",
                            "request_id": request_id,
                            "phase": "generating-first-chunk",
                        },
                        {
                            "type": "chunk",
                            "shape": list(result.pcm.shape),
                            "sample_rate": result.sample_rate,
                            "index": 0,
                            "elapsed_ms": 0.0,
                        },
                        {
                            "type": "preparation-phase",
                            "request_id": request_id,
                            "phase": "preparing-voice",
                        },
                        {"type": "result", "result": _result_document(result)},
                    ]
                    document = documents[index]
                    index += 1
                    return document, result.pcm.tobytes() if document[
                        "type"
                    ] == "chunk" else b""

                token = playback_preparation_context.set(
                    phases.append if observed else None
                )
                try:
                    with (
                        patch.object(backend, "_ensure_worker", return_value=process),
                        patch.object(backend, "_send") as send,
                        patch.object(backend, "_next_frame", side_effect=next_frame),
                    ):
                        rendered = backend.render(
                            SynthesisRequest("Narrator", "Private line.")
                        ).collect()
                        send.assert_called_once()
                        self.assertIs(
                            send.call_args.args[1].get("observe_preparation", False),
                            observed,
                        )
                    np.testing.assert_array_equal(rendered.pcm, result.pcm)
                finally:
                    playback_preparation_context.reset(token)
        self.assertEqual(
            phases,
            ["preparing-voice", "generating-first-chunk", "first-chunk-ready"],
        )

    def test_request_lock_wait_keeps_cold_load_before_worker_ready(self):
        for warm in (False, True):
            with self.subTest(warm=warm):
                backend = self.backend()
                if warm:
                    self.ready(backend)
                phases = []

                def report(phase):
                    phases.append(phase)
                    if phase == "waiting-for-worker":
                        backend._request_lock.release()

                backend._request_lock.acquire()
                result = (
                    FakeWorkerBackend(backend.registry)
                    .render(SynthesisRequest("Narrator", "Line."))
                    .collect()
                )
                token = playback_preparation_context.set(report)
                try:
                    with (
                        patch.object(backend, "_prepare_runtime"),
                        patch.object(
                            backend,
                            "_start_worker",
                            side_effect=lambda **_: self.ready(backend),
                        ),
                        patch.object(backend, "_send"),
                        patch.object(
                            backend,
                            "_next_frame",
                            return_value=(
                                {"type": "result", "result": _result_document(result)},
                                b"",
                            ),
                        ),
                    ):
                        backend.render(SynthesisRequest("Narrator", "Line.")).collect()
                finally:
                    playback_preparation_context.reset(token)
                self.assertEqual(
                    phases,
                    ["waiting-for-worker", "worker-ready"]
                    if warm
                    else ["waiting-for-worker", "loading-model", "worker-ready"],
                )

    def test_pocket_prepared_request_reports_resolved_reference_and_preset(self):
        backend = self.backend(narrator_reference=Path("narrator.wav"))
        backend.registry = CharacterVoiceRegistry(
            (
                CharacterVoice(
                    "Horropedia", "horropedia-reference", reference=Path("hero.wav")
                ),
                CharacterVoice("Hotelier", "anna"),
            )
        )
        for character, key, identifier in (
            ("Unknown", "narrator", "voice:narrator:reference-1"),
            (
                "Horropedia",
                "horropedia-reference",
                "voice:horropedia-reference:reference-1",
            ),
            ("Hotelier", "anna", "voice:anna:built-in"),
        ):
            with self.subTest(character=character):
                prepared = backend.prepare_playback(character, "Prepared line")
                self.assertEqual(prepared.payload.voice_key, key)
                self.assertEqual(prepared.payload.voice_reference_id, identifier)
        self.assertIsNone(backend.process)

    def test_worker_rechecks_the_original_pocket_recording_before_render(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            original, other = root / "voice.wav", root / "other.wav"
            other.write_bytes(b"same audio")
            voice = CharacterVoice("Donor", "donor", original, reference_root=root)
            client = self.backend(audio_output=MagicMock())
            for mode in ("assigned", "scoped", "narrator", "fallback"):
                with self.subTest(mode=mode):
                    original.write_bytes(other.read_bytes())
                    link = root / "replacement.wav"
                    symlink_or_skip(link, other)
                    client.registry = CharacterVoiceRegistry([voice])
                    if mode == "scoped":
                        prepared = client.prepare_playback_with_voice(
                            "Hero", "Line.", voice
                        )
                    else:
                        if mode == "assigned":
                            client.registry.set_assignment("Hero", "character:donor")
                        elif mode == "narrator":
                            client.registry = CharacterVoiceRegistry()
                            client.set_narrator_voice(voice)
                        else:
                            client.narrator_reference = str(original)
                        prepared = client.prepare_playback("Hero", "Line.")

                    client.registry = CharacterVoiceRegistry()
                    client.set_narrator_voice(None)
                    self.ready(client)
                    process = client.process
                    backend = FakeWorkerBackend(client.registry)
                    backend.render_with_voice_source = MagicMock()
                    write_frame(
                        process.stdin,
                        {
                            "type": "initialize",
                            "backend": "pocket-tts",
                            "runtime_site": str(root),
                            "registry": _serialize_registry(client.registry),
                            "options": {},
                        },
                    )

                    def replies():
                        # Change the file after the host has sent the command.
                        link.replace(original)
                        write_frame(process.stdin, {"type": "shutdown"})
                        process.stdin.seek(0)
                        worker_main(
                            input_stream=process.stdin,
                            output_stream=process.stdout,
                            backend_classes={"pocket-tts": lambda registry: backend},
                            required_modules={"pocket-tts": ()},
                        )
                        process.stdout.seek(0)
                        _read_frame(process.stdout)  # Health
                        while (frame := _read_frame(process.stdout)) is not None:
                            yield frame

                    with (
                        patch.object(client, "_ensure_worker", return_value=process),
                        patch.object(client, "_next_frame", side_effect=replies()),
                    ):
                        outcome = client.play_prepared(prepared)
                    self.assertIn("symlink", outcome.error or "")
                    backend.render_with_voice_source.assert_not_called()
                    original.unlink()

    def test_scoped_pocket_voice_is_sent_only_for_its_prepared_playback(self):
        backend = self.backend(audio_output=MagicMock())
        original = CharacterVoice("Horropedia", "anna")
        selected = CharacterVoice("Other role", "reference-voice", Path("selected.wav"))
        backend.registry = CharacterVoiceRegistry((original,))
        scoped = backend.prepare_playback_with_voice(
            "Horropedia", "Same line.", selected
        )
        self.assertIsNone(backend.registry.resolve("Other role"))
        self.assertEqual(
            scoped.payload.voice_reference_id, "voice:reference-voice:reference-1"
        )
        ordinary = backend.prepare_playback("Horropedia", "Same line.")
        result = (
            FakeWorkerBackend(backend.registry)
            .render(SynthesisRequest("Horropedia", "Same line."))
            .collect()
        )
        frames = [
            (
                {
                    "type": "chunk",
                    "shape": list(result.pcm.shape),
                    "sample_rate": result.sample_rate,
                    "index": 0,
                    "elapsed_ms": 0.0,
                },
                result.pcm.tobytes(),
            ),
            ({"type": "result", "result": _result_document(result)}, b""),
        ]
        process = FakeProcess(None)
        replies = iter(frames * 2)

        def reply(*_args, **_kwargs):
            document, payload = next(replies)
            return {
                **document,
                "request_id": send.call_args.args[1]["request_id"],
            }, payload

        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send") as send,
            patch.object(backend, "_next_frame", side_effect=reply),
        ):
            self.assertTrue(backend.play_prepared(scoped).successful)
            self.assertTrue(backend.play_prepared(ordinary).successful)
        scoped_command = send.call_args_list[0].args[1]
        normal_command = send.call_args_list[1].args[1]
        self.assertEqual(
            scoped_command["pocket_voice_source"],
            {"voice_key": selected.speaker, "source": str(selected.reference)},
        )
        self.assertEqual(
            normal_command["pocket_voice_source"],
            {"voice_key": "anna", "source": "anna"},
        )
        self.assertEqual(
            scoped_command["registry"], _serialize_registry(backend.registry)
        )
        self.assertNotIn("registry", normal_command)
        self.assertIs(backend.registry.resolve("Horropedia"), original)

    def test_prepared_pocket_source_survives_later_default_and_assignment_changes(self):
        backend = self.backend(audio_output=MagicMock())
        prepared = backend.prepare_playback("Unknown", "Prepared line")
        backend.narrator_reference = "bella"
        backend.registry.set_assignment("Unknown", "preset:anna")
        result = (
            FakeWorkerBackend(backend.registry)
            .render(SynthesisRequest("Unknown", "Prepared line"))
            .collect()
        )
        process = FakeProcess(None)
        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send") as send,
            patch.object(
                backend,
                "_next_frame",
                return_value=(
                    {"type": "result", "result": _result_document(result)},
                    b"",
                ),
            ),
        ):
            backend.play_prepared(prepared)
        self.assertEqual(
            send.call_args.args[1]["pocket_voice_source"],
            {"voice_key": "narrator", "source": "alba"},
        )
        self.assertEqual(prepared.payload.voice_reference_id, "voice:narrator:built-in")

    def test_background_and_concurrent_demand_share_one_blocked_startup(self):
        backend = self.backend()
        entered, release = Event(), Event()

        def start(**_options):
            entered.set()
            self.assertTrue(release.wait(3))
            self.ready(backend)

        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(backend, "_start_worker", side_effect=start) as launch,
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            future = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                demands = [executor.submit(backend._ensure_worker) for _ in range(2)]
                self.assertIs(backend.load_in_background(), future)
                self.assertTrue(all(not demand.done() for demand in demands))
            finally:
                release.set()
            future.result(3)
            for demand in demands:
                self.assertIs(demand.result(3), backend.process)
            launch.assert_called_once()

    def test_timeout_wait_observes_same_failure_then_explicit_demand_retries(self):
        backend = self.backend()
        entered, release = Event(), Event()

        def fail(**_options):
            entered.set()
            self.assertTrue(release.wait(3))
            raise TTSConfigurationError("model is unavailable")

        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(backend, "_start_worker", side_effect=fail),
        ):
            future = backend.load_in_background()
            self.assertTrue(entered.wait(3))
            original_result = future.result
            first = True

            def wait_then_fail(timeout=None):
                nonlocal first
                if first:
                    first = False
                    release.set()
                    self.assertTrue(backend._startup.finished.wait(3))
                    raise FutureTimeout()
                return original_result(timeout)

            with (
                patch.object(future, "result", side_effect=wait_then_fail),
                patch.object(
                    backend, "_begin_startup", wraps=backend._begin_startup
                ) as begin,
            ):
                with self.assertRaisesRegex(TTSConfigurationError, "unavailable"):
                    backend._ensure_worker()
                begin.assert_called_once()
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ) as retry,
        ):
            backend.load_in_background().result(3)
            retry.assert_called_once()

    def test_health_is_not_ready_until_initial_mode_is_flushed(self):
        backend = self.backend()
        entered, release = Event(), Event()
        backend.runtime_root = Path("/synthetic-runtime")

        def exchange(_process, command, **options):
            self.assertEqual((command, options["active"]), ("set-live-mode", True))
            entered.set()
            self.assertTrue(release.wait(3))
            return True

        with (
            patch.object(backend, "_prepare_runtime"),
            patch("vntts.speech.runtime.ownership.claim_runtime", return_value=None),
            patch.object(
                backend, "_launch_worker", side_effect=lambda **_: self.ready(backend)
            ),
            patch.object(backend, "_exchange_value", side_effect=exchange),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            backend.set_live_mode_active(True)
            try:
                self.assertTrue(entered.wait(3))
                self.assertIsNotNone(backend.health)
                demand = executor.submit(backend._ensure_worker)
                self.assertFalse(backend._startup.future.done())
                self.assertFalse(demand.done())
            finally:
                release.set()
            self.assertIs(demand.result(3), backend.process)

    def test_inactive_mode_is_flushed_before_prime_and_render(self):
        for work in ("prime", "render"):
            with self.subTest(work=work):
                backend = self.backend()
                self.ready(backend)
                backend._live_mode_active = backend._worker_live_mode = True
                backend.set_live_mode_active(False)
                commands = []

                def exchange(_process, command, **options):
                    commands.append((command, options.get("active")))
                    return True

                def send(_process, document):
                    commands.append((document["type"], None))
                    raise RuntimeError("render dispatched")

                with (
                    patch.object(backend, "_exchange_value", side_effect=exchange),
                    patch.object(backend, "_send", side_effect=send),
                ):
                    if work == "prime":
                        backend.prime("Narrator")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "render dispatched"):
                            backend.render(
                                SynthesisRequest("Narrator", "Line")
                            ).collect()
                self.assertEqual(commands, [("set-live-mode", False), (work, None)])

    def test_stop_cancels_old_warmup_even_after_ready_and_resume(self):
        entered, release = Event(), Event()

        def progress(message):
            if "is ready" in message:
                entered.set()
                self.assertTrue(release.wait(3))

        backend = self.backend(startup_progress=progress)
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ),
            patch.object(backend, "prime") as prime,
        ):
            future = backend.load_in_background(warm_up=True)
            future.result(3)
            try:
                self.assertTrue(entered.wait(3))
                startup = backend._startup
                self.assertTrue(backend.stop())
                backend._stop_requested.clear()
                backend.set_live_mode_active(True)
            finally:
                release.set()
            self.assertTrue(startup.finished.wait(3))
            self.assertTrue(startup.cancelled.is_set())
            prime.assert_not_called()

    def test_shutdown_during_runtime_preparation_prevents_late_launch(self):
        backend = self.backend()
        entered, release = Event(), Event()

        def prepare(_cancellation):
            entered.set()
            self.assertTrue(release.wait(3))

        with (
            patch.object(backend, "_prepare_runtime", side_effect=prepare),
            patch.object(backend, "_start_worker") as launch,
        ):
            future = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                backend.shutdown()
            finally:
                release.set()
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                future.result(3)
            launch.assert_not_called()

    def test_process_arriving_after_shutdown_is_terminated(self):
        backend = self.backend()
        backend.runtime_root = Path("/synthetic-runtime")
        entered, release = Event(), Event()
        process = FakeProcess(None)

        def launch(**_options):
            entered.set()
            self.assertTrue(release.wait(3))
            backend.process = process
            backend.health = {"type": "health"}

        with (
            patch.object(backend, "_prepare_runtime"),
            patch("vntts.speech.runtime.ownership.claim_runtime", return_value=None),
            patch.object(backend, "_launch_worker", side_effect=launch),
        ):
            future = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                backend.shutdown()
            finally:
                release.set()
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                future.result(3)
            self.assertIsNone(backend.process)
            self.assertEqual(process.returncode, -15)

    def test_retained_runtime_reuses_configured_and_loading_worker(self):
        backend = self.backend()
        factory = MagicMock(return_value=backend)
        runtime = RetainedWorkerRuntime("pocket-tts", backend_factory=factory)
        self.addCleanup(runtime.shutdown)
        registry = backend.registry
        runtime(registry, defer_startup=True)
        runtime(registry, defer_startup=True)
        entered, release = Event(), Event()

        def prepare(_cancellation):
            entered.set()
            self.assertTrue(release.wait(3))

        with (
            patch.object(backend, "_prepare_runtime", side_effect=prepare),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ),
        ):
            future = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                runtime(registry, defer_startup=True)
                factory.assert_called_once()
            finally:
                release.set()
            future.result(3)

    def test_startup_timeout_error_is_propagated_and_explicit_demand_retries(self):
        backend = self.backend()
        failure = TimeoutError("runtime installation timed out")
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(backend, "_start_worker", side_effect=failure) as launch,
        ):
            with self.assertRaises(TimeoutError) as raised:
                backend._ensure_worker()
            self.assertIs(raised.exception, failure)
            launch.assert_called_once()
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ) as retry,
        ):
            self.assertIs(backend._ensure_worker(), backend.process)
            retry.assert_called_once()

    def test_thread_start_failure_finishes_owner_and_allows_explicit_retry(self):
        backend = self.backend()
        failure = RuntimeError("cannot start worker thread")
        with patch(
            "vntts.speech.worker.client.threading.Thread.start", side_effect=failure
        ):
            future = backend.load_in_background()
        with self.assertRaises(RuntimeError) as raised:
            future.result(0)
        self.assertIs(raised.exception, failure)
        self.assertTrue(backend._startup.finished.is_set())
        self.assertFalse(backend.startup_pending)
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ) as launch,
        ):
            backend.load_in_background().result(3)
            launch.assert_called_once()

    def test_queued_successor_thread_failure_finishes_owner_and_allows_retry(self):
        backend = self.backend()
        entered, release = Event(), Event()
        failure = RuntimeError("cannot start successor thread")

        def prepare(_cancellation):
            entered.set()
            self.assertTrue(release.wait(3))

        with (
            patch.object(backend, "_prepare_runtime", side_effect=prepare),
            patch.object(backend, "_start_worker") as launch,
        ):
            previous = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                backend.cancel_startup()
                successor = backend.load_in_background()
                owner = backend._startup
                with patch(
                    "vntts.speech.worker.client.threading.Thread.start",
                    side_effect=failure,
                ):
                    release.set()
                    with self.assertRaises(RuntimeError) as raised:
                        successor.result(3)
                    self.assertIs(raised.exception, failure)
                    self.assertTrue(owner.finished.wait(3))
            finally:
                release.set()
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                previous.result(3)
            self.assertFalse(backend.startup_pending)
            launch.assert_not_called()
        with (
            patch.object(backend, "_prepare_runtime"),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ) as retry,
        ):
            backend.load_in_background().result(3)
            retry.assert_called_once()

    def test_new_intent_waits_for_cancelled_flight_before_retrying(self):
        backend = self.backend()
        entered, release = Event(), Event()
        attempts = []

        def prepare(cancellation):
            attempts.append(cancellation)
            if len(attempts) == 1:
                entered.set()
                self.assertTrue(release.wait(3))

        with (
            patch.object(backend, "_prepare_runtime", side_effect=prepare),
            patch.object(
                backend, "_start_worker", side_effect=lambda **_: self.ready(backend)
            ) as launch,
        ):
            previous = backend.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                backend.cancel_startup()
                successor = backend.load_in_background()
                self.assertIsNot(previous, successor)
                self.assertEqual(len(attempts), 1)
                self.assertFalse(successor.done())
            finally:
                release.set()
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                previous.result(3)
            successor.result(3)
            self.assertEqual(len(attempts), 2)
            self.assertTrue(attempts[0]())
            self.assertFalse(attempts[1]())
            launch.assert_called_once()

    def test_retained_runtime_retires_cancelled_pending_owner(self):
        first, replacement = self.backend(), self.backend()
        factory = MagicMock(side_effect=(first, replacement))
        runtime = RetainedWorkerRuntime("pocket-tts", backend_factory=factory)
        self.addCleanup(runtime.shutdown)
        registry = first.registry
        runtime(registry, defer_startup=True)
        entered, release = Event(), Event()

        def prepare(_cancellation):
            entered.set()
            self.assertTrue(release.wait(3))

        with (
            patch.object(first, "_prepare_runtime", side_effect=prepare),
            patch.object(first, "_start_worker") as launch,
        ):
            future = first.load_in_background()
            try:
                self.assertTrue(entered.wait(3))
                first.cancel_startup()
                runtime(registry, defer_startup=True)
                self.assertIs(runtime._instance, replacement)
                self.assertTrue(first._closed)
            finally:
                release.set()
            with self.assertRaisesRegex(TTSSynthesisError, "cancelled"):
                future.result(3)
            launch.assert_not_called()

    def test_deferred_qwen_factory_does_not_install_runtime_in_caller(self):
        from vntts.speech.worker.factories import create_qwen_worker_backend

        with (
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as install,
            patch(
                "vntts.speech.worker.factories._isolated_backend_constructor"
            ) as constructor,
        ):
            create_qwen_worker_backend(CharacterVoiceRegistry(), defer_startup=True)
        install.assert_not_called()
        self.assertTrue(create_qwen_worker_backend.supports_deferred_startup)
        self.assertTrue(constructor.call_args.kwargs["defer_startup"])


class WorkerRenderCancellationTests(unittest.TestCase):
    def backend(self):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), audio_output=MagicMock()
            )
        backend.process = FakeProcess(None)
        backend.sample_rate = 24_000
        self.addCleanup(backend.shutdown)
        return backend

    @staticmethod
    def chunk_frame(pcm):
        return (
            {
                "type": "chunk",
                "shape": list(pcm.shape),
                "sample_rate": 24_000,
                "index": 0,
                "elapsed_ms": 0.0,
            },
            pcm.tobytes(),
        )

    def test_stop_during_receive_cancels_render_and_preserves_partial_pcm(self):
        pcm = np.array([[0.25], [-0.25]], dtype=np.float32)
        for partial in (False, True):
            for reader_raises in (False, True):
                with self.subTest(partial=partial, reader_raises=reader_raises):
                    backend = self.backend()
                    process = backend.process
                    received = []

                    def receive(*_args, **_options):
                        if partial and not received:
                            received.append(True)
                            return self.chunk_frame(pcm)
                        self.assertTrue(backend.stop())
                        if reader_raises:
                            raise TTSSynthesisError("worker pipe closed")
                        return {"type": "eof"}, b""

                    with patch.object(backend, "_next_frame", side_effect=receive):
                        result = backend.render(
                            SynthesisRequest("Narrator", "Stopped line.")
                        ).collect()

                    self.assertIs(result.completion, SynthesisCompletion.CANCELLED)
                    np.testing.assert_array_equal(
                        result.pcm,
                        pcm if partial else np.empty((0, 1), dtype=np.float32),
                    )
                    self.assertEqual(process.returncode, -15)
                    self.assertIsNone(backend.process)
                    self.assertFalse(backend._request_lock.locked())

    def test_history_retains_unscaled_pcm_after_worker_stops_mid_playback(self):
        backend = self.backend()
        backend.volume = 0.5
        pcm = np.array([[0.25], [-0.25]], dtype=np.float32)
        stream = backend.audio_output.OutputStream.return_value.__enter__.return_value

        def write_and_stop(_audio):
            backend.stop()
            return False

        stream.write.side_effect = write_and_stop
        token = replay_audio_capture_context.set(True)
        try:
            with patch.object(
                backend, "_next_frame", return_value=self.chunk_frame(pcm)
            ):
                outcome = backend.play_prepared(
                    backend.prepare_playback("Narrator", "Interrupted line.")
                )
        finally:
            replay_audio_capture_context.reset(token)

        self.assertEqual(outcome.status.value, "interrupted")
        self.assertFalse(outcome.replay_audio.complete)
        np.testing.assert_array_equal(outcome.replay_audio.pcm, pcm)
        np.testing.assert_array_equal(stream.write.call_args.args[0], pcm * 0.5)

    def test_history_uses_first_chunk_sample_rate_before_worker_metadata_exists(self):
        backend = self.backend()
        del backend.sample_rate
        rendered = FakeWorkerBackend(backend.registry).render(
            SynthesisRequest("Narrator", "Cold worker.")
        )
        token = replay_audio_capture_context.set(True)
        try:
            with patch.object(backend, "render", return_value=rendered):
                outcome = backend.play_prepared(
                    backend.prepare_playback("Narrator", "Cold worker.")
                )
        finally:
            replay_audio_capture_context.reset(token)

        self.assertTrue(outcome.successful)
        self.assertEqual(outcome.replay_audio.sample_rate, 24_000)
        self.assertTrue(outcome.replay_audio.complete)

    def test_stop_during_receive_discards_late_chunk_and_result(self):
        for message_type in ("chunk", "result"):
            with self.subTest(message_type=message_type):
                backend = self.backend()
                request = SynthesisRequest("Narrator", "Stopped line.")
                result = FakeWorkerBackend(backend.registry).render(request).collect()
                frame = (
                    self.chunk_frame(result.pcm)
                    if message_type == "chunk"
                    else ({"type": "result", "result": _result_document(result)}, b"")
                )

                def receive(*_args, **_options):
                    backend.stop()
                    return frame

                with patch.object(backend, "_next_frame", side_effect=receive) as read:
                    cancelled = backend.render(request).collect()

                self.assertIs(cancelled.completion, SynthesisCompletion.CANCELLED)
                self.assertEqual(cancelled.pcm.shape, (0, 1))
                read.assert_called_once()

    def test_expired_guard_during_receive_interrupts_before_audio(self):
        for reader_raises in (False, True):
            with self.subTest(reader_raises=reader_raises):
                backend = self.backend()
                active = Event()
                active.set()

                def receive(*_args, **_options):
                    active.clear()
                    if reader_raises:
                        raise TTSSynthesisError("worker pipe closed")
                    return {"type": "eof"}, b""

                with patch.object(backend, "_next_frame", side_effect=receive):
                    outcome = backend.play_prepared(
                        backend.prepare_playback("Narrator", "Outdated line."),
                        playback_guard=active.is_set,
                    )

                self.assertEqual(outcome.status.value, "interrupted")
                self.assertIsNone(outcome.error)
                self.assertIsNone(outcome.error_type)
                backend.audio_output.OutputStream.assert_not_called()
                self.assertFalse(backend._request_lock.locked())
                self.assertFalse(backend._playback_lock.locked())
                self.assertIsNone(backend._active_stream)

    def test_receive_failure_without_cancellation_remains_an_error(self):
        for reader_raises in (False, True):
            with self.subTest(reader_raises=reader_raises):
                backend = self.backend()

                def receive(*_args, **_options):
                    if reader_raises:
                        raise TTSSynthesisError("worker pipe closed")
                    return {"type": "eof"}, b""

                with patch.object(backend, "_next_frame", side_effect=receive):
                    with self.assertRaises(TTSSynthesisError):
                        backend.render(
                            SynthesisRequest("Narrator", "Broken line.")
                        ).collect()
                    if not reader_raises:
                        self.assertIsNone(backend.process)
                        backend.process = FakeProcess(None)
                    rendered = backend.render(
                        SynthesisRequest("Narrator", "Broken line.")
                    )
                    with (
                        patch.object(backend, "render", return_value=rendered),
                        patch.object(rendered, "close", wraps=rendered.close) as close,
                    ):
                        outcome = backend.play_prepared(
                            backend.prepare_playback("Narrator", "Broken line.")
                        )

                self.assertEqual(outcome.status.value, "failed")
                self.assertIn(
                    "worker pipe closed" if reader_raises else "stopped during render",
                    outcome.error,
                )
                self.assertIs(
                    outcome.error_type,
                    TTSSynthesisError if reader_raises else FatalSpeechWorkerError,
                )
                close.assert_called_once_with()
                backend.audio_output.OutputStream.assert_not_called()
                self.assertFalse(backend._request_lock.locked())
                self.assertFalse(backend._playback_lock.locked())
                self.assertIsNone(backend._active_stream)

    def test_expired_guard_during_startup_error_interrupts_before_audio(self):
        backend = self.backend()
        active = Event()
        active.set()

        def ensure_worker(**_options):
            active.clear()
            raise TTSSynthesisError("worker startup was cancelled")

        with patch.object(backend, "_ensure_worker", side_effect=ensure_worker):
            outcome = backend.play_prepared(
                backend.prepare_playback("Narrator", "Outdated line."),
                playback_guard=active.is_set,
            )

        self.assertEqual(outcome.status.value, "interrupted")
        self.assertIsNone(outcome.error)
        self.assertIsNone(outcome.error_type)
        backend.audio_output.OutputStream.assert_not_called()
        self.assertFalse(backend._request_lock.locked())
        self.assertFalse(backend._playback_lock.locked())

    def test_playback_retries_with_a_fresh_worker_after_stop_during_receive(self):
        backend = self.backend()
        original = backend.process

        def receive(*_args, **_options):
            backend.stop()
            return {"type": "eof"}, b""

        with patch.object(backend, "_next_frame", side_effect=receive):
            stopped = backend.play_prepared(
                backend.prepare_playback("Narrator", "Stopped line.")
            )
        self.assertEqual(stopped.status.value, "interrupted")
        self.assertIsNone(stopped.error)
        self.assertEqual(original.returncode, -15)
        self.assertIsNone(backend.process)
        backend.audio_output.OutputStream.assert_not_called()

        replacement = FakeProcess(None)
        backend.process_factory = MagicMock(return_value=replacement)
        backend._runtime_use = MagicMock()
        result = (
            FakeWorkerBackend(backend.registry)
            .render(SynthesisRequest("Narrator", "Retry."))
            .collect()
        )
        frames = (
            (
                {
                    "type": "health",
                    "backend": "moss-tts",
                    "runtime_site": "/site",
                    "interpreter": "/runtime/python",
                    "prefix": "/runtime",
                    "sample_rate": 24_000,
                },
                b"",
            ),
            self.chunk_frame(result.pcm),
            ({"type": "result", "result": _result_document(result)}, b""),
        )
        with (
            patch("vntts.speech.worker.client.threading.Thread.start"),
            patch.object(backend, "_next_frame", side_effect=frames),
        ):
            retried = backend.play_prepared(
                backend.prepare_playback("Narrator", "Retry.")
            )

        self.assertTrue(retried.successful)
        self.assertIsNone(retried.error)
        self.assertIs(backend.process, replacement)
        backend.process_factory.assert_called_once()
        stream = backend.audio_output.OutputStream.return_value.__enter__.return_value
        stream.write.assert_called_once()
        np.testing.assert_array_equal(stream.write.call_args.args[0], result.pcm)


class FishBatchWorkerTests(unittest.TestCase):
    def test_cold_start_records_worker_stages_for_the_selected_precision(self):
        from vntts.speech.backends.fish.model import MODEL_4BIT_REPO
        from vntts.support import PerformanceLog

        process = FakeProcess(None)
        process.pid = 76
        incoming = BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fish-s2-pro",
                "runtime_site": ".",
                "registry": _serialize_registry(CharacterVoiceRegistry()),
                "options": {},
                "fish_startup_trace": True,
            },
        )
        incoming.seek(0)

        def create_backend(registry, *, startup_stage):
            for stage in (
                "verify-weights",
                "stage-files",
                "load-model",
                "Private path",
            ):
                startup_stage(stage)
            return FakeWorkerBackend(registry)

        with patch("vntts.speech.worker.server._module_health", return_value={}):
            self.assertEqual(
                worker_main(
                    input_stream=incoming,
                    output_stream=process.stdout,
                    backend_classes={"fish-s2-pro": create_backend},
                    required_modules={"fish-s2-pro": ("mlx.core",)},
                ),
                0,
            )
        process.stdout.seek(0)
        paths = (Path(sys.prefix), Path(sys.executable), Path.cwd())
        log = PerformanceLog()
        with (
            patch("vntts.support.performance_log", log),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=paths,
            ),
            patch("vntts.speech.runtime.ownership.claim_runtime", return_value=None),
        ):
            backend = IsolatedSpeechBackend(
                "fish-s2-pro",
                CharacterVoiceRegistry(),
                model_name=MODEL_4BIT_REPO,
                allow_download=False,
                process_factory=MagicMock(return_value=process),
            )
            self.addCleanup(backend.shutdown)
            self.assertTrue(
                _read_frame(BytesIO(process.stdin.getvalue()))[0]["fish_startup_trace"]
            )
        events = log.snapshot()
        self.assertEqual(
            [e["operation"] for e in events],
            [
                f"fish-startup-{stage}"
                for stage in (
                    "launch",
                    "imports",
                    "verify-weights",
                    "stage-files",
                    "load-model",
                    "ready",
                )
            ],
        )
        self.assertEqual(len({e["operation_id"] for e in events}), 1)
        self.assertEqual(events[0]["fish_model_bits"], 4)
        self.assertEqual(events[0]["worker_pid"], 76)
        self.assertNotIn("Private", json.dumps(log.report()))

    def make_backend(self, **options):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "fish-s2-pro", CharacterVoiceRegistry(), **options
            )
        backend.sample_rate = 24000
        backend.process = FakeProcess(None)
        return backend

    @staticmethod
    def result_frame(lane, request):
        result = FakeWorkerBackend(CharacterVoiceRegistry()).render(request).collect()
        result.pcm[:] *= lane + 1
        return (
            {
                "type": "batch-lane",
                "request_id": "batch-1",
                "lane": lane,
                "shape": list(result.pcm.shape),
                "result": _result_document(result),
            },
            result.pcm.tobytes(),
        )

    def test_fish_stream_reports_first_pcm_and_synthesis_timings(self):
        from vntts.support import PerformanceLog

        backend = self.make_backend()
        backend.process.pid = 76
        worker = FakeWorkerBackend(backend.registry)
        worker.sample_rate = 1000
        request = SynthesisRequest(
            "Private voice", "Private line", queue_id_sha256="b" * 64
        )
        log = PerformanceLog()
        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fish-s2-pro",
                "runtime_site": ".",
                "registry": _serialize_registry(backend.registry),
                "options": {},
            },
        )

        def receive(*args, **kwargs):
            if outgoing.tell():
                return _read_frame(outgoing)
            incoming.write(backend.process.stdin.getvalue())
            incoming.seek(0)
            self.assertEqual(
                worker_main(
                    input_stream=incoming,
                    output_stream=outgoing,
                    backend_classes={"fish-s2-pro": lambda _registry: worker},
                    required_modules={"fish-s2-pro": ()},
                ),
                0,
            )
            outgoing.seek(0)
            self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
            return _read_frame(outgoing)

        with (
            patch("vntts.support.performance_log", log),
            patch.object(backend, "_next_frame", side_effect=receive),
        ):
            stream = backend.render(request)
            self.assertEqual(next(stream).index, 0)
            (first,) = log.snapshot()
            self.assertEqual(first["operation"], "fish-first-chunk")
            self.assertEqual(first["elapsed_ms"], 12.5)
            self.assertEqual(stream.collect().completion, SynthesisCompletion.COMPLETE)

        report = log.report()
        final = report["events"][-1]
        self.assertEqual(final["operation"], "fish-synthesis")
        self.assertEqual(final["operation_id"], first["operation_id"])
        self.assertEqual(final["worker_pid"], 76)
        self.assertEqual(final["fish_model_bits"], 8)
        self.assertEqual(final["queue_id_sha256"], "b" * 64)
        self.assertEqual(final["first_chunk_ms"], 12.5)
        self.assertEqual(final["elapsed_ms"], 20.0)
        self.assertEqual(final["audio_ms"], 2.0)
        self.assertEqual(final["real_time_factor"], 10.0)
        self.assertNotIn("Private", json.dumps(report))
        self.assertNotIn(b"queue_id_sha256", backend.process.stdin.getvalue())

    def test_worker_out_of_memory_is_visible_without_copying_error_text(self):
        from vntts.support import PerformanceLog

        log = PerformanceLog()
        backend = self.make_backend()
        error = {
            "type": "error",
            "error": "Out of memory while processing Private line",
        }
        with (
            patch("vntts.support.performance_log", log),
            patch.object(backend, "_next_frame", return_value=(error, b"")),
            self.assertRaisesRegex(TTSSynthesisError, "Out of memory"),
        ):
            backend.render(SynthesisRequest("Ada", "Private line")).collect()
        (event,) = log.snapshot()
        self.assertEqual(event["reason"], "out-of-memory")
        self.assertNotIn("Private", json.dumps(log.report()))

    def test_cached_audio_has_no_synthesis_speed(self):
        from vntts.support import PerformanceLog

        log = PerformanceLog()
        backend = self.make_backend()
        request = SynthesisRequest("Ada", "Cached.")
        frame, payload = self.result_frame(0, request)
        frame["result"]["diagnostics"]["cache_source"] = "memory-cache"
        frames = [
            (
                {
                    "type": "chunk",
                    "index": 0,
                    "sample_rate": 24000,
                    "shape": [2, 1],
                    "elapsed_ms": 1.0,
                },
                payload,
            ),
            ({"type": "result", "result": frame["result"]}, b""),
        ]
        with (
            patch("vntts.support.performance_log", log),
            patch.object(backend, "_next_frame", side_effect=frames),
        ):
            backend.render(request).collect()
        final = log.snapshot()[-1]
        self.assertEqual(final["cache_state"], "hit")
        self.assertNotIn("real_time_factor", final)

    def test_preparation_progress_does_not_extend_chunk_deadline(self):
        from vntts.support import PerformanceLog

        backend = self.make_backend(request_timeout=1)
        request = SynthesisRequest("Ada", "Private line")
        log = PerformanceLog()
        now = [0.0]

        def receive(*args, **kwargs):
            now[0] += 0.6
            return {"type": "preparation-phase", "phase": "preparing-voice"}, b""

        with (
            patch("vntts.support.performance_log", log),
            patch("vntts.speech.worker.client.monotonic", side_effect=lambda: now[0]),
            patch.object(backend, "_next_frame", side_effect=receive) as read,
        ):
            with self.assertRaisesRegex(TTSSynthesisError, "did not answer"):
                backend.render(request).collect()
        self.assertEqual(read.call_count, 2)
        self.assertEqual(log.snapshot()[-1]["outcome"], "timeout")
        self.assertNotIn("real_time_factor", log.snapshot()[-1])

    def test_batch_round_trip_keeps_lane_inputs_pcm_and_scalar_cache_policy(self):
        from vntts.support import PerformanceLog

        log = PerformanceLog()
        backend = self.make_backend()
        requests = [
            SynthesisRequest(
                name, f"{name} speaks.", seed=lane, instruction=f"Context: {name}"
            )
            for lane, name in enumerate(("Ada", "Bea", "Cleo", "Dan", "Eva", "Fay"))
        ]
        frames = [
            *(
                self.result_frame(lane, requests[lane])
                for lane in reversed(range(len(requests)))
            ),
            ({"type": "result", "request_id": "batch-1"}, b""),
        ]
        with (
            patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
            patch.object(backend, "_next_frame", side_effect=frames),
            patch("vntts.support.performance_log", log),
        ):
            uuid4.return_value.hex = "batch-1"
            results = backend.render_batch(requests)
        for lane, event in zip(
            reversed(range(len(requests))), log.snapshot(), strict=True
        ):
            self.assertEqual(event["lane"], lane)
            self.assertEqual(event["batch_size"], len(requests))
            self.assertEqual(event["first_chunk_ms"], 12.5)
            self.assertIn("real_time_factor", event)
        backend.process.stdin.seek(0)
        command, _ = _read_frame(backend.process.stdin)
        self.assertEqual(command["type"], "render-batch")
        self.assertEqual(
            [
                (
                    lane["voice"],
                    lane["text"],
                    lane["seed"],
                    lane["instruction"],
                    lane["cache_policy"],
                )
                for lane in command["requests"]
            ],
            [
                (
                    request.voice,
                    request.text,
                    request.seed,
                    request.instruction,
                    "bypass",
                )
                for request in requests
            ],
        )
        self.assertEqual(len(results), len(requests))
        for lane, (result, request) in enumerate(zip(results, requests, strict=True)):
            np.testing.assert_array_equal(
                result.pcm, np.array([[0.25], [-0.25]]) * (lane + 1)
            )
            self.assertIs(result.completion, SynthesisCompletion.COMPLETE)
            self.assertEqual(result.diagnostics.seed, request.seed)
        self.assertIsNone(backend.process.returncode)

    def test_batch_cancels_one_lane_without_stopping_the_other(self):
        backend = self.make_backend()
        cancellation = Event()
        requests = [
            SynthesisRequest(
                name,
                f"{name} speaks.",
                cancellation=cancellation if lane == 0 else None,
            )
            for lane, name in enumerate(("Ada", "Bea", "Cleo", "Dan", "Eva", "Fay"))
        ]
        frames = iter(
            [
                *(
                    self.result_frame(lane, request)
                    for lane, request in enumerate(requests)
                ),
                ({"type": "result", "request_id": "batch-1"}, b""),
            ]
        )

        def receive(*_args, **_options):
            cancellation.set()
            return next(frames)

        with (
            patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
            patch.object(backend, "_next_frame", side_effect=receive),
        ):
            uuid4.return_value.hex = "batch-1"
            results = backend.render_batch(requests)
        self.assertIs(results[0].completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(results[0].pcm.shape, (0, 1))
        for result in results[1:]:
            self.assertIs(result.completion, SynthesisCompletion.COMPLETE)
        self.assertIsNone(backend.process.returncode)

    def test_batch_timeout_and_all_lane_cancellation_terminate_worker(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                backend = self.make_backend(request_timeout=0.001)
                process = backend.process
                cancellation = Event()
                requests = [
                    SynthesisRequest("Ada", "First.", cancellation=cancellation)
                    for _ in range(FISH_MAX_BATCH_SIZE)
                ]

                def receive(*_args, **_options):
                    if cancel:
                        cancellation.set()
                    raise queue.Empty

                with patch.object(backend, "_next_frame", side_effect=receive):
                    if cancel:
                        results = backend.render_batch(requests)
                        self.assertEqual(len(results), len(requests))
                        for result in results:
                            self.assertIs(
                                result.completion, SynthesisCompletion.CANCELLED
                            )
                    else:
                        with self.assertRaisesRegex(
                            TTSSynthesisError, "did not answer 'render-batch'"
                        ):
                            backend.render_batch(requests)
                self.assertEqual(process.returncode, -15)

    def test_batch_rejects_bad_size_and_non_fish_backends_before_sending(self):
        backend = self.make_backend()
        for requests in (
            [],
            [SynthesisRequest("Ada", "First.")] * (FISH_MAX_BATCH_SIZE + 1),
        ):
            with self.assertRaisesRegex(TTSConfigurationError, "1 to 6 requests"):
                backend.render_batch(requests)
        backend.name = "moss-tts"
        with self.assertRaisesRegex(TTSConfigurationError, "Only Fish S2 Pro"):
            backend.render_batch([SynthesisRequest("Ada", "First.")])
        self.assertEqual(backend.process.stdin.getvalue(), b"")

    def test_worker_rejects_bad_batch_size_and_non_fish_backends(self):
        for backend_name, lanes in (
            ("fish-s2-pro", []),
            ("fish-s2-pro", [{}] * (FISH_MAX_BATCH_SIZE + 1)),
            ("fish-s2-pro", {}),
            ("moss-tts", [{"voice": "Ada", "text": "First."}]),
        ):
            with self.subTest(backend=backend_name, lanes=lanes):
                registry = CharacterVoiceRegistry()
                worker = FakeWorkerBackend(registry)
                worker.render_batch = MagicMock()
                incoming, outgoing = BytesIO(), BytesIO()
                write_frame(
                    incoming,
                    {
                        "type": "initialize",
                        "backend": backend_name,
                        "runtime_site": "/isolated/site-packages",
                        "registry": _serialize_registry(registry),
                        "options": {},
                    },
                )
                write_frame(
                    incoming,
                    {
                        "type": "render-batch",
                        "request_id": "batch-1",
                        "registry": _serialize_registry(registry),
                        "requests": lanes,
                    },
                )
                write_frame(incoming, {"type": "shutdown"})
                incoming.seek(0)
                self.assertEqual(
                    worker_main(
                        input_stream=incoming,
                        output_stream=outgoing,
                        backend_classes={backend_name: lambda _registry: worker},
                        required_modules={backend_name: ()},
                    ),
                    0,
                )
                outgoing.seek(0)
                self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
                document, _ = _read_frame(outgoing)
                self.assertEqual(document["type"], "error")
                self.assertEqual(document["request_id"], "batch-1")
                self.assertEqual(document["error_type"], "TTSConfigurationError")
                self.assertIn("1 to 6 requests", document["error"])
                worker.render_batch.assert_not_called()

    def test_worker_reuses_registry_until_voice_configuration_changes(self):
        observed = []
        handoff_clear_counts = []
        backends = []
        voice = CharacterVoice("Ada", "ada", reference_transcript="Original words.")
        initial = _serialize_registry(CharacterVoiceRegistry((voice,)))
        revised = replace(voice, reference_transcript="Revised words.")
        registry = CharacterVoiceRegistry((revised,))
        revised_transcript = _serialize_registry(registry)
        registry.set_assignment("Ada", "preset:alba")
        revised_assignment = _serialize_registry(registry)

        class ObservedBackend(FakeWorkerBackend):
            def __init__(self, registry):
                super().__init__(registry)
                self.audio_cache = MagicMock()
                backends.append(self)
                observed.append(self.registry)

            def configure_audio_cache(self, directory, max_entries):
                observed.append(self.registry)
                handoff_clear_counts.append(self.audio_cache.clear.call_count)

            def prime(self, voice):
                observed.append(self.registry)
                return super().prime(voice)

            def synthesis_key(self, request):
                observed.append(self.registry)
                return request.voice

            def render(self, request):
                observed.append(self.registry)
                return super().render(request)

            def render_batch(self, batch):
                observed.append(self.registry)
                render = super().render
                return [render(lane).collect() for lane in batch]

        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fish-s2-pro",
                "runtime_site": "/isolated/site-packages",
                "registry": initial,
                "options": {},
            },
        )
        request = {
            "voice": "Ada",
            "text": "Same phrase.",
            "generation_profile": "stable",
            "cache_policy": "use",
        }
        cases = (
            ("prime", {}, None, "primed"),
            ("synthesis-key", {}, None, "synthesis-key"),
            ("render", {"registry": initial}, None, "result"),
            ("render-batch", {}, None, "result"),
            ("render", {}, "bella", "result"),
            ("fish-story-cache", {}, "bella", "fish-story-ready"),
            (
                "fish-story-cache",
                {"registry": revised_transcript},
                "bella",
                "fish-story-ready",
            ),
            ("render", {}, "bella", "result"),
            ("render", {"registry": revised_assignment}, "bella", "result"),
            ("render", {"registry": None}, "alba", "error"),
            ("render", {}, "bella", "result"),
            ("render", {"registry": initial}, 42, "error"),
        )
        for index, (command, registry_fields, narrator, _) in enumerate(cases):
            if command == "fish-story-cache":
                payload = {"directory": "cache"}
            elif command == "render-batch":
                payload = {"requests": [request]}
            else:
                payload = request
            write_frame(
                incoming,
                {
                    "type": command,
                    "request_id": str(index),
                    "narrator_reference": narrator,
                    **registry_fields,
                    **payload,
                },
            )
        write_frame(incoming, {"type": "shutdown"})
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"fish-s2-pro": ObservedBackend},
                required_modules={"fish-s2-pro": ()},
            ),
            0,
        )
        outgoing.seek(0)
        self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
        replies = []
        while (frame := _read_frame(outgoing)) is not None:
            reply, _ = frame
            if reply["type"] not in {"chunk", "batch-lane"}:
                replies.append(reply)
        self.assertEqual(
            [(reply["request_id"], reply["type"]) for reply in replies],
            [(str(index), case[-1]) for index, case in enumerate(cases)],
        )
        null_registry, invalid_narrator = (
            reply for reply in replies if reply["type"] == "error"
        )
        self.assertEqual(null_registry["error_type"], "TTSConfigurationError")
        self.assertIn("voice registry", null_registry["error"])
        self.assertEqual(invalid_narrator["error_type"], "TTSConfigurationError")
        self.assertIn("narrator_reference", invalid_narrator["error"])
        initialized, *unchanged, updated, transcribed, assigned, after_null = observed
        for reused in unchanged:
            self.assertIs(reused, initialized)
        self.assertIs(updated, transcribed)
        self.assertIsNot(transcribed, initialized)
        self.assertEqual(transcribed.resolve("Ada"), revised)
        self.assertIsNot(assigned, transcribed)
        self.assertEqual(assigned.resolve("Ada").speaker, "alba")
        self.assertIs(after_null, assigned)
        (backend,) = backends
        self.assertIs(backend.registry, assigned)
        self.assertEqual(backend.narrator_reference, "bella")
        # Narrator change, each handoff (including a transcript change), assignment.
        self.assertEqual(handoff_clear_counts, [2, 3])
        self.assertEqual(backend.audio_cache.clear.call_count, 4)

    def _pending_voice_factory(self):
        from vntts.voice_library import VoiceBinding

        def pending_voice(name, recording):
            binding = VoiceBinding(name, None, "voice", (), None, {})
            return CharacterVoice(
                name, name, recording, pending_subtitles=(binding, MagicMock())
            )

        def recognize(candidate, read_original, *, transcriber):
            return replace(
                candidate, reference_transcript=f"{candidate.source_character} speaks."
            )

        self.enterContext(
            patch("vntts.reference_transcripts.resolve_candidate_transcript", recognize)
        )
        return pending_voice

    def test_batch_syncs_transcripts_and_tracks_assignment_and_worker_changes(self):
        backend = self.make_backend()
        self.addCleanup(backend.shutdown)
        roles = ("Ada", "Bea")
        requests = [SynthesisRequest(role, "Read.") for role in roles]
        pending_voice = self._pending_voice_factory()
        for role in roles:
            backend.registry.assignments[role.lower()] = pending_voice(
                role, Path(f"{role}.wav")
            )

        uuid4 = self.enterContext(patch("vntts.speech.worker.client.uuid.uuid4"))
        uuid4.return_value.hex = "batch-1"
        primed = ({"type": "primed", "request_id": "batch-1", "value": True}, b"")
        self.enterContext(
            patch.object(
                backend,
                "_next_frame",
                side_effect=[
                    primed,
                    *(self.result_frame(i, req) for i, req in enumerate(requests)),
                    ({"type": "result", "request_id": "batch-1"}, b""),
                    primed,
                    primed,
                    primed,
                ],
            )
        )
        send = self.enterContext(patch.object(backend, "_send", wraps=backend._send))
        backend.prime("Narrator")
        initial = send.call_args.args[1]["registry"]["assignments"]
        backend.render_batch(requests)
        updated = send.call_args.args[1]["registry"]["assignments"]
        for role in roles:
            self.assertIsNone(initial[role.lower()]["reference_transcript"])
            self.assertEqual(
                updated[role.lower()]["reference_transcript"], f"{role} speaks."
            )
        backend.prime("Ada")
        self.assertNotIn("registry", send.call_args.args[1])
        backend.registry.set_assignment("Ada", "preset:alba")
        backend.prime("Ada")
        changed = send.call_args.args[1]["registry"]
        self.assertEqual(changed["assignments"]["ada"]["speaker"], "alba")
        backend.process = FakeProcess(None)
        backend.prime("Ada")
        self.assertEqual(send.call_args.args[1]["registry"], changed)

    def test_worker_keeps_warm_transcripts_across_roles_and_batches(self):
        pending_voice = self._pending_voice_factory()
        observed = []
        cleared = []

        class ObservedBackend(FakeWorkerBackend):
            def __init__(self, registry):
                super().__init__(registry)
                self.audio_cache = SimpleNamespace(
                    clear=lambda: cleared.append(self.registry)
                )

            def prime(self, voice):
                observed.append(self.registry)
                return True

            def render_batch(self, batch):
                observed.append(self.registry)
                return [self.render(request).collect() for request in batch]

            def set_live_mode_active(self, active):
                observed.append(self.registry)
                return active

        root = Path(self.enterContext(TemporaryDirectory()))
        bea = pending_voice("Bea", root / "bea.wav")

        def registry_for(recording):
            registry = CharacterVoiceRegistry((pending_voice("Ada", recording), bea))
            registry.set_assignment("Guest", "character:Ada")
            return registry

        registry = registry_for(root / "ada.wav")
        incoming = BytesIO()

        def send(command, active_characters=(), **payload):
            snapshot = _serialize_registry(registry, active_characters)
            write_frame(incoming, {"type": command, "registry": snapshot, **payload})

        send("initialize", backend="fish-s2-pro", runtime_site=".")
        roles = ("Guest", "Bea")
        for role in roles * 2:
            send("prime", (role,), voice=role)
        request = dict(text="Hello.", generation_profile="stable", cache_policy="use")
        lanes = [dict(request, voice=role) for role in roles]
        send("render-batch", roles, requests=lanes)
        write_frame(incoming, {"type": "set-live-mode", "active": True})
        replacement = root / "new.wav"
        registry = registry_for(replacement)
        send("prime", ("Guest",), voice="Guest")
        cleared_voice = replace(registry.resolve("Guest"), pending_subtitles=None)
        registry.assignments["guest"] = cleared_voice
        send("prime", ("Guest",), voice="Guest")
        registry.assignments["guest"] = replace(
            cleared_voice, reference_transcript="Edited words."
        )
        send("prime", ("Guest",), voice="Guest")
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=BytesIO(),
                backend_classes={"fish-s2-pro": ObservedBackend},
                required_modules={"fish-s2-pro": ()},
            ),
            0,
        )
        first, warmed, *reused, replaced, removed, edited = observed
        self.assertEqual(len(reused), 4)
        self.assertIsNone(first.resolve("Bea").reference_transcript)
        self.assertEqual(warmed.resolve("Guest").reference_transcript, "Ada speaks.")
        self.assertEqual(warmed.resolve("Bea").reference_transcript, "Bea speaks.")
        for snapshot in reused:
            self.assertIs(snapshot, warmed)
        self.assertIsNot(replaced, warmed)
        self.assertEqual(replaced.resolve("Guest").reference, replacement)
        self.assertEqual(replaced.resolve("Guest").reference_transcript, "Ada speaks.")
        self.assertIsNone(removed.resolve("Guest").reference_transcript)
        self.assertEqual(edited.resolve("Guest").reference_transcript, "Edited words.")
        self.assertEqual(cleared, [replaced, removed, edited])

    def test_worker_batch_frames_use_the_same_registry_and_independent_instructions(
        self,
    ):
        registry = CharacterVoiceRegistry()
        worker = FakeWorkerBackend(registry)
        requests = []
        names = ("Ada", "Bea", "Cleo", "Dan", "Eva", "Fay")

        def render_batch(batch):
            requests.extend(batch)
            return [worker.render(request).collect() for request in batch]

        worker.render_batch = render_batch
        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fish-s2-pro",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(registry),
                "options": {},
            },
        )
        write_frame(
            incoming,
            {
                "type": "render-batch",
                "request_id": "batch-1",
                "registry": _serialize_registry(registry),
                "requests": [
                    {
                        "voice": name,
                        "text": f"{name} speaks.",
                        "seed": lane,
                        "generation_profile": "stable",
                        "cache_policy": "bypass",
                        "instruction": f"Context: {name}",
                    }
                    for lane, name in enumerate(names)
                ],
            },
        )
        write_frame(incoming, {"type": "shutdown"})
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"fish-s2-pro": lambda _registry: worker},
                required_modules={"fish-s2-pro": ()},
            ),
            0,
        )
        self.assertEqual(
            [request.instruction for request in requests],
            [f"Context: {name}" for name in names],
        )
        outgoing.seek(0)
        self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
        for lane in range(len(requests)):
            document, payload = _read_frame(outgoing)
            self.assertEqual((document["type"], document["lane"]), ("batch-lane", lane))
            self.assertEqual(document["result"]["diagnostics"]["seed"], lane)
            np.testing.assert_array_equal(
                np.frombuffer(payload, dtype=np.float32), [0.25, -0.25]
            )
        self.assertEqual(
            _read_frame(outgoing)[0], {"type": "result", "request_id": "batch-1"}
        )


class SpeechWorkerTest(unittest.TestCase):
    def test_cuda_device_failure_preserves_traceback_and_exits_before_next_request(
        self,
    ):
        for command in ("render", "prime", "synthesis-key"):
            with self.subTest(command=command):
                registry = CharacterVoiceRegistry()
                backend = FakeWorkerBackend(registry)
                calls = []

                def fail_request(_request):
                    calls.append(_request)
                    raise RuntimeError(
                        "CUDA error: device-side assert triggered\n"
                        "CUDA kernel errors might be asynchronously reported."
                    )

                setattr(backend, command.replace("-", "_"), fail_request)
                incoming, outgoing = BytesIO(), BytesIO()
                write_frame(
                    incoming,
                    {
                        "type": "initialize",
                        "backend": "qwen-tts",
                        "runtime_site": "/isolated/site-packages",
                        "registry": _serialize_registry(registry),
                        "options": {},
                    },
                )
                for request_id in ("first", "second"):
                    write_frame(
                        incoming,
                        {
                            "type": command,
                            "request_id": request_id,
                            "voice": "Narrator",
                            "text": "Hello.",
                            "seed": None,
                            "generation_profile": "stable",
                            "cache_policy": "use",
                            "registry": _serialize_registry(registry),
                        },
                    )
                incoming.seek(0)
                self.assertEqual(
                    worker_main(
                        input_stream=incoming,
                        output_stream=outgoing,
                        backend_classes={"qwen-tts": lambda _registry: backend},
                        required_modules={"qwen-tts": ()},
                    ),
                    1,
                )
                self.assertEqual(len(calls), 1)
                outgoing.seek(0)
                self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
                failure, _payload = _read_frame(outgoing)
                self.assertEqual(failure["type"], "fatal")
                self.assertEqual(failure["request_id"], "first")
                self.assertEqual(
                    failure["error"], "CUDA error: device-side assert triggered"
                )
                self.assertIn("fail_request", failure["traceback"])
                self.assertIn("asynchronously reported", failure["traceback"])
                self.assertIsNone(_read_frame(outgoing))

    def test_nonfatal_errors_keep_worker_available_for_next_request(self):
        registry = CharacterVoiceRegistry()
        backend = FakeWorkerBackend(registry)
        backend.prime = MagicMock(
            side_effect=(
                RuntimeError("CUDA out of memory"),
                TTSInputError("Rejected input mentioning CUDA launch failure"),
                True,
            )
        )
        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "qwen-tts",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(registry),
                "options": {},
            },
        )
        for request_id in ("first", "second", "third"):
            write_frame(
                incoming,
                {
                    "type": "prime",
                    "request_id": request_id,
                    "voice": "Narrator",
                    "registry": _serialize_registry(registry),
                },
            )
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"qwen-tts": lambda _registry: backend},
                required_modules={"qwen-tts": ()},
            ),
            0,
        )
        outgoing.seek(0)
        self.assertEqual(_read_frame(outgoing)[0]["type"], "health")
        self.assertEqual(_read_frame(outgoing)[0]["type"], "error")
        failure, _ = _read_frame(outgoing)
        self.assertEqual(failure["type"], "error")
        self.assertEqual(failure["error_type"], "TTSInputError")
        self.assertEqual(
            _read_frame(outgoing)[0],
            {"type": "primed", "request_id": "third", "value": True},
        )

    def test_parent_retires_fatal_worker_and_preserves_remote_traceback(self):
        for command in ("prime", "render", "synthesis-key"):
            with self.subTest(command=command):
                with (
                    patch.object(IsolatedSpeechBackend, "_start_worker"),
                    patch(
                        "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                        return_value=SYNTHETIC_RUNTIME_PATHS,
                    ),
                ):
                    backend = IsolatedSpeechBackend(
                        "qwen-tts", CharacterVoiceRegistry()
                    )
                process = FakeProcess(None)
                backend.process = process
                response = (
                    {
                        "type": "fatal",
                        "request_id": None if command == "prime" else "request-1",
                        "error": "CUDA error: device-side assert triggered",
                        "error_type": "RuntimeError",
                        "traceback": "First CUDA failure inside generate_voice_clone",
                    },
                    b"",
                )
                with (
                    patch.object(backend, "_ensure_worker", return_value=process),
                    patch.object(backend, "_send"),
                    patch.object(backend, "_next_frame", return_value=response),
                    patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
                    self.assertLogs(
                        "vntts.speech.worker.client", level="ERROR"
                    ) as logs,
                    self.assertRaises(FatalSpeechWorkerError) as caught,
                ):
                    uuid4.return_value.hex = "request-1"
                    if command == "prime":
                        backend.prime("Narrator")
                    elif command == "synthesis-key":
                        backend.synthesis_key(SynthesisRequest("Narrator", "Hello."))
                    else:
                        backend.render(SynthesisRequest("Narrator", "Hello.")).collect()
                self.assertEqual(
                    str(caught.exception), "CUDA error: device-side assert triggered"
                )
                self.assertIn(
                    "First CUDA failure inside generate_voice_clone",
                    "\n".join(caught.exception.__notes__),
                )
                self.assertEqual(process.returncode, -15)
                self.assertIsNone(backend.process)
                self.assertIn(
                    "First CUDA failure inside generate_voice_clone", logs.output[0]
                )

    def test_live_controls_remain_available_while_pocket_restarts_for_speech(self):
        # Stop can retire the eagerly loaded process during synthesis.
        with (
            patch.object(IsolatedSpeechBackend, "_prepare_runtime"),
            patch.object(IsolatedSpeechBackend, "_start_worker") as launch,
        ):
            backend = IsolatedSpeechBackend("pocket-tts", CharacterVoiceRegistry())
            self.addCleanup(backend.shutdown)
            launch.reset_mock()
            self.assertTrue(backend.set_live_mode_active(True))
            launch.assert_not_called()

        loading, release = Event(), Event()

        def restart(**_options):
            loading.set()
            release.wait()
            backend.process = FakeProcess(None)

        with (
            patch.object(backend, "_start_worker", side_effect=restart),
            patch.object(backend, "_exchange_value", return_value=True) as exchange,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            prime = pool.submit(backend.prime, "Narrator")
            try:
                self.assertTrue(loading.wait(3))
                self.assertFalse(
                    pool.submit(backend.set_live_mode_active, False).result(3)
                )
            finally:
                release.set()
            self.assertTrue(prime.result(3))
        self.assertEqual(
            [
                (call.args[1], call.kwargs.get("active"))
                for call in exchange.call_args_list
            ],
            [("set-live-mode", False), ("prime", None)],
        )

    def test_parent_preserves_known_worker_error_types(self):
        for command in ("prime", "render"):
            for wire_error, expected in (
                ("TTSConfigurationError", TTSConfigurationError),
                ("TTSInputError", TTSInputError),
                ("TTSSynthesisError", TTSSynthesisError),
                ("ValueError", TTSSynthesisError),
                (None, TTSSynthesisError),
            ):
                with self.subTest(command=command, wire_error=wire_error):
                    with (
                        patch.object(IsolatedSpeechBackend, "_start_worker"),
                        patch(
                            "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                            return_value=(
                                Path("runtime"),
                                Path("runtime/python"),
                                Path("site"),
                            ),
                        ),
                    ):
                        backend = IsolatedSpeechBackend(
                            "pocket-tts", CharacterVoiceRegistry()
                        )
                    response = (
                        {
                            "type": "error",
                            "request_id": "request-1",
                            "error": "Voice cloning unavailable",
                            "error_type": wire_error,
                        },
                        b"",
                    )
                    with (
                        patch.object(
                            backend, "_ensure_worker", return_value=FakeProcess(None)
                        ),
                        patch.object(backend, "_send"),
                        patch.object(backend, "_next_frame", return_value=response),
                        patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
                    ):
                        uuid4.return_value.hex = "request-1"
                        with self.assertRaisesRegex(
                            expected, "Voice cloning unavailable"
                        ) as caught:
                            if command == "prime":
                                backend.prime("Narrator")
                            else:
                                backend.render(
                                    SynthesisRequest("Narrator", "Hello.")
                                ).collect()
                    self.assertIs(type(caught.exception), expected)

    def test_mlx_metadata_uses_selected_device_not_accelerator_availability(self):
        for selected_type, metal_available, expected in (
            ("cpu", True, "cpu"),
            ("gpu", True, "metal"),
            ("gpu", False, "gpu"),
            ("unrecognized", True, "unknown"),
        ):
            with self.subTest(selected=selected_type, metal=metal_available):
                selected = SimpleNamespace(type=selected_type)
                mlx = SimpleNamespace(
                    cpu="cpu",
                    gpu="gpu",
                    default_device=MagicMock(return_value=selected),
                    metal=SimpleNamespace(is_available=lambda: metal_available),
                    device_info=MagicMock(return_value={"device_name": " Test chip "}),
                )
                metadata = _backend_runtime_metadata(SimpleNamespace(_mlx=mlx))
                self.assertEqual(metadata["device"], expected)
                if selected_type == "gpu":
                    self.assertEqual(metadata["accelerator"], {"name": "Test chip"})
                    mlx.device_info.assert_called_once_with(selected)
                else:
                    self.assertNotIn("accelerator", metadata)
                    mlx.device_info.assert_not_called()

    def test_missing_mlx_device_details_do_not_fail_worker_startup(self):
        failures = (
            AttributeError("missing"),
            OSError("unavailable"),
            RuntimeError("probe failed"),
        )
        for failure in failures:
            for stage in ("default_device", "metal", "device_info"):
                with self.subTest(stage=stage, error=type(failure).__name__):
                    mlx = SimpleNamespace(
                        cpu="cpu",
                        gpu="gpu",
                        default_device=MagicMock(
                            return_value=SimpleNamespace(type="gpu")
                        ),
                        metal=SimpleNamespace(
                            is_available=MagicMock(return_value=True)
                        ),
                        device_info=MagicMock(
                            return_value={"device_name": "Test chip"}
                        ),
                    )
                    probe = (
                        mlx.metal.is_available
                        if stage == "metal"
                        else getattr(mlx, stage)
                    )
                    probe.side_effect = failure
                    metadata = _backend_runtime_metadata(SimpleNamespace(_mlx=mlx))
                    self.assertEqual(
                        metadata["device"],
                        {
                            "default_device": "unknown",
                            "metal": "gpu",
                            "device_info": "metal",
                        }[stage],
                    )
                    self.assertNotIn("accelerator", metadata)
        mlx = SimpleNamespace(
            cpu="cpu",
            gpu="gpu",
            default_device=lambda: SimpleNamespace(type="gpu"),
            metal=SimpleNamespace(is_available=lambda: True),
        )
        for info in ({}, {"device_name": " "}, {"device_name": 42}, None):
            with self.subTest(info=info):
                mlx.device_info = MagicMock(return_value=info)
                metadata = _backend_runtime_metadata(SimpleNamespace(_mlx=mlx))
                self.assertEqual(metadata["device"], "metal")
                self.assertNotIn("accelerator", metadata)

    def test_cuda_metadata_keeps_confirmed_device_properties(self):
        torch = SimpleNamespace(
            version=SimpleNamespace(cuda="runtime-version"),
            cuda=SimpleNamespace(
                current_device=lambda: 1,
                get_device_properties=lambda _index: SimpleNamespace(
                    name="CUDA chip", total_memory=123
                ),
                get_device_capability=lambda _index: (8, 6),
            ),
        )
        metadata = _backend_runtime_metadata(
            SimpleNamespace(device="cuda", torch=torch)
        )
        self.assertEqual(metadata["device"], "cuda")
        self.assertEqual(
            metadata["accelerator"],
            {
                "runtime": "runtime-version",
                "device_index": 1,
                "name": "CUDA chip",
                "total_memory_bytes": 123,
                "capability": [8, 6],
            },
        )

    def test_installed_only_startup_never_installs_missing_runtime(self):
        with (
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                side_effect=TTSConfigurationError("not installed"),
            ),
            patch("vntts.speech.runtime.installation.ensure_speech_runtime") as install,
            self.assertRaisesRegex(TTSConfigurationError, "not installed"),
        ):
            IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), allow_download=False
            )
        install.assert_not_called()

    def test_installed_only_worker_uses_offline_environment_and_existing_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            captured = {}

            def process_factory(_command, **options):
                captured.update(options)
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "moss-tts",
                        "interpreter": str(paths[1]),
                        "prefix": str(root),
                        "runtime_site": str(paths[2]),
                        "sample_rate": 24000,
                        "modules": {},
                    }
                )

            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=paths,
            ):
                backend = IsolatedSpeechBackend(
                    "moss-tts",
                    CharacterVoiceRegistry(),
                    process_factory=process_factory,
                    allow_download=False,
                )
            self.addCleanup(backend.shutdown)
            self.assertEqual(captured["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(captured["env"]["TRANSFORMERS_OFFLINE"], "1")
            self.assertNotIn("allow_download", backend.worker_options)

    def test_installed_only_worker_does_not_repair_an_invalid_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            process = FakeProcess(
                {
                    "type": "fatal",
                    "error": "invalid installed dependencies",
                    "runtime_error": True,
                }
            )
            launch = MagicMock(return_value=process)
            with (
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=paths,
                ),
                patch("vntts.speech.worker.runtime.probe_speech_runtime") as probe,
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime"
                ) as prepare,
                self.assertRaisesRegex(SpeechRuntimeError, "invalid installed"),
            ):
                IsolatedSpeechBackend(
                    "pocket-tts",
                    CharacterVoiceRegistry(),
                    process_factory=launch,
                    allow_download=False,
                )
            launch.assert_called_once()
            probe.assert_not_called()
            prepare.assert_not_called()

    def test_broken_interpreter_reports_import_error_before_worker_initialization(self):
        root = Path(__file__).resolve().parents[3]
        from vntts.speech.worker.runtime import _worker_bootstrap

        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                _worker_bootstrap("pocket-tts"),
                str(root),
            ],
            input=b"",
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 1)
        message, _ = _read_frame(BytesIO(result.stdout))
        self.assertTrue(message["runtime_error"])
        self.assertIn("numpy", message["error"])

    def test_playback_rejects_health_from_another_backend_or_runtime_site(self):
        root, interpreter, site = SYNTHETIC_RUNTIME_PATHS
        health = {
            "type": "health",
            "backend": "pocket-tts",
            "prefix": str(root),
            "interpreter": str(interpreter),
            "runtime_site": str(site),
            "sample_rate": 24000,
        }
        for field, wrong in (
            ("backend", "moss-tts"),
            ("runtime_site", str(root / "other")),
        ):
            with (
                self.subTest(field=field),
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=SYNTHETIC_RUNTIME_PATHS,
                ),
                self.assertRaisesRegex(TTSConfigurationError, f"unexpected {field}"),
            ):
                IsolatedSpeechBackend(
                    "pocket-tts",
                    CharacterVoiceRegistry(),
                    allow_download=False,
                    process_factory=MagicMock(
                        return_value=FakeProcess({**health, field: wrong})
                    ),
                )

    def test_pocket_installed_only_worker_cannot_use_sdk_download_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            captured = {}

            def process_factory(_command, **options):
                captured.update(options)
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "pocket-tts",
                        "interpreter": str(paths[1]),
                        "prefix": str(root),
                        "runtime_site": str(paths[2]),
                        "sample_rate": 24000,
                        "modules": {},
                    }
                )

            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=paths,
            ):
                backend = IsolatedSpeechBackend(
                    "pocket-tts",
                    CharacterVoiceRegistry(),
                    process_factory=process_factory,
                    runtime_directory=root,
                    allow_download=False,
                )
            self.addCleanup(backend.shutdown)
            self.assertEqual(captured["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(captured["env"]["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(captured["env"]["VNTTS_POCKET_TTS_LOCAL_ASSETS_ONLY"], "1")

    def test_worker_import_in_isolated_process_does_not_load_gui_or_models(self):
        source = """
import importlib.abc
import sys

sys.path.insert(0, sys.argv[1])
forbidden = {
    "vntts.model_assets", "vntts.settings", "pynput", "PySide6",
    "torch", "mlx", "mlx_audio", "sounddevice", "psutil",
}

class RejectHostDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in forbidden):
            raise ImportError("Forbidden worker import: " + fullname)
        return None

sys.meta_path.insert(0, RejectHostDependencies())
from vntts.speech.worker.runtime import probe_speech_runtime
from vntts.speech.worker.server import worker_main
assert callable(probe_speech_runtime) and callable(worker_main)
print("worker-import-ready")
"""
        result = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                source,
                str(Path(__file__).resolve().parents[3]),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "worker-import-ready")

    def test_parent_worker_launch_preserves_explicit_huggingface_cache_overrides(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            overrides = {
                "HF_HOME": str(root / "explicit-home"),
                "HF_HUB_CACHE": str(root / "explicit-hub"),
                "HUGGINGFACE_HUB_CACHE": str(root / "legacy-hub"),
                "TRANSFORMERS_CACHE": str(root / "transformers"),
            }
            captured, statuses = {}, []

            def process_factory(_command, **options):
                captured.update(options["env"])
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "moss-tts",
                        "interpreter": str(paths[1]),
                        "prefix": str(root),
                        "runtime_site": str(paths[2]),
                        "sample_rate": 24000,
                        "modules": {},
                    }
                )

            with (
                patch.dict(os.environ, overrides),
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=paths,
                ),
                self.assertLogs("vntts.speech.worker.client", level="INFO") as logs,
            ):
                backend = IsolatedSpeechBackend(
                    "moss-tts",
                    CharacterVoiceRegistry(),
                    process_factory=process_factory,
                    startup_progress=statuses.append,
                )
                backend.shutdown()
                for name, value in overrides.items():
                    self.assertEqual(captured[name], value)
                    self.assertEqual(os.environ[name], value)
            self.assertIn("Loading speech model assets...", statuses)
            self.assertFalse(any(str(root) in status for status in statuses))
            self.assertIn(overrides["HF_HUB_CACHE"], "\n".join(logs.output))

    def test_offline_first_and_reading_first_use_the_same_worker_model_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            environments = []
            statuses = []

            def process_factory(_command, **options):
                environments.append(options["env"])
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "moss-tts",
                        "interpreter": str(paths[1]),
                        "prefix": str(root),
                        "runtime_site": str(paths[2]),
                        "sample_rate": 24000,
                        "modules": {},
                    }
                )

            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.model_assets.get_local_data_directory",
                    return_value=root / "appdata",
                ),
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=paths,
                ),
                self.assertLogs("vntts.speech.worker.client", level="INFO") as logs,
            ):
                for reading_first in (False, True):
                    if reading_first:
                        ModelAssetManager().configure_huggingface_environment()
                    backend = IsolatedSpeechBackend(
                        "moss-tts",
                        CharacterVoiceRegistry(),
                        process_factory=process_factory,
                        startup_progress=statuses.append,
                    )
                    backend.shutdown()
                    if not reading_first:
                        self.assertNotIn("HF_HOME", os.environ)
            expected = str(root / "appdata/models/huggingface")
            self.assertEqual([e["HF_HOME"] for e in environments], [expected, expected])
            self.assertIn("Loading speech model assets...", statuses)
            self.assertFalse(any(str(root) in status for status in statuses))
            self.assertIn(str(Path(expected) / "hub"), "\n".join(logs.output))

    def test_invalid_volume_never_installs_runtime_or_launches_process(self):
        for backend in (
            "pocket-tts",
            "chatterbox-nano",
            "moss-tts",
            "qwen-tts",
            "moss-tts-delay",
        ):
            for volume in (True, "0.5", None, -0.1, 1.1, float("nan"), float("inf")):
                with self.subTest(backend=backend, volume=volume):
                    factory = MagicMock()
                    with (
                        patch(
                            "vntts.speech.runtime.installation.ensure_speech_runtime"
                        ) as prepare,
                        self.assertRaises(TTSConfigurationError),
                    ):
                        IsolatedSpeechBackend(
                            backend,
                            CharacterVoiceRegistry(),
                            volume=volume,
                            process_factory=factory,
                        )
                    prepare.assert_not_called()
                    factory.assert_not_called()

    def test_worker_integer_boundaries_reject_booleans(self):
        backend = FakeWorkerBackend(CharacterVoiceRegistry())
        self.assertTrue(_is_worker_backend(backend))
        document = _result_document(
            backend.render(SynthesisRequest("Narrator", "A line.")).collect()
        )
        document["limits"]["max_tokens"] = 256
        document["diagnostics"]["seed"] = 7
        self.assertEqual(_result_document_value(document), document)

        for value in (False, True):
            with self.subTest(payload_bytes=value):
                header = json.dumps({"payload_bytes": value}).encode()
                stream = BytesIO(len(header).to_bytes(4, "big") + header + b"x")
                with self.assertRaisesRegex(ValueError, "invalid payload size"):
                    _read_frame(stream)
            with self.subTest(sample_rate=value):
                backend.sample_rate = value
                self.assertFalse(_is_worker_backend(backend))
            for group, field in (("limits", "max_tokens"), ("diagnostics", "seed")):
                with self.subTest(field=field, value=value):
                    original = document[group][field]
                    document[group][field] = value
                    with self.assertRaisesRegex(
                        TTSConfigurationError, "render result is malformed"
                    ):
                        _result_document_value(document)
                    document[group][field] = original

    def test_result_decoder_rejects_missing_or_malformed_required_fields(self):
        backend = FakeWorkerBackend(CharacterVoiceRegistry())
        document = _result_document(
            backend.render(SynthesisRequest("Narrator", "A line.")).collect()
        )
        del document["completion"]
        with self.assertRaises(TTSConfigurationError):
            _result_document_value(document)
        document["completion"] = SynthesisCompletion.COMPLETE.value
        document["diagnostics"]["chunk_count"] = "one"
        with self.assertRaises(TTSConfigurationError):
            _result_document_value(document)

    def test_worker_frames_ignore_previous_process_and_report_current_exit(self):
        backend = object.__new__(IsolatedSpeechBackend)
        backend.name = "pocket-tts"
        backend._messages = queue.Queue()
        backend._stderr = ["native failure"]
        process = FakeProcess(None)
        previous = FakeProcess(None)
        document = {"type": "chunk", "request_id": "current"}
        payload = b"current PCM"
        backend._messages.put((previous, {"type": "eof"}, b""))
        backend._messages.put((process, document, payload))

        self.assertEqual(backend._next_frame(process, timeout=0), (document, payload))
        with self.assertRaises(queue.Empty):
            backend._next_frame(process, timeout=0)
        process.returncode = 1
        with self.assertRaisesRegex(
            TTSSynthesisError, "exited unexpectedly: native failure"
        ):
            backend._next_frame(process, timeout=0)

    def test_worker_process_guard_checks_stream_contracts(self):
        self.assertTrue(_is_worker_process(FakeProcess(None)))
        for name, incomplete in (
            ("stdin", SimpleNamespace(write=lambda data: None)),
            ("stdin", SimpleNamespace(flush=lambda: None)),
            ("stdout", SimpleNamespace(readline=lambda size=-1: b"")),
            ("stderr", SimpleNamespace(read=lambda size=-1: b"")),
        ):
            with self.subTest(stream=name, methods=vars(incomplete)):
                process = FakeProcess(None)
                setattr(process, name, incomplete)
                self.assertFalse(_is_worker_process(process))
        process = FakeProcess(None)
        process.stdout = SimpleNamespace(read=lambda size=-1: b"")
        process.stderr = SimpleNamespace(readline=lambda size=-1: b"")
        self.assertTrue(_is_worker_process(process))
        for name in ("stdin", "stdout", "stderr"):
            with self.subTest(optional_stream=name):
                process = FakeProcess(None)
                setattr(process, name, None)
                self.assertTrue(_is_worker_process(process))

    def test_rejected_worker_process_is_terminated(self):
        process = FakeProcess(None)
        process.stdin = object()
        with (
            TemporaryDirectory() as directory,
            patch(
                "vntts.speech.runtime.installation.ensure_speech_runtime",
                return_value=tuple(
                    Path(directory) / name for name in ("runtime", "python", "site")
                ),
            ),
            self.assertRaisesRegex(
                TTSConfigurationError, "process factory is malformed"
            ),
        ):
            IsolatedSpeechBackend(
                "pocket-tts",
                CharacterVoiceRegistry(),
                process_factory=lambda *args, **kwargs: process,
            )
        self.assertEqual(process.returncode, -15)

    def test_worker_registry_follows_retargeted_external_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first, second = root / "first.wav", root / "second.wav"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            link = root / "reference.wav"
            symlink_or_skip(link, first)
            registry = CharacterVoiceRegistry(
                (CharacterVoice("Narrator", "ada", link),)
            )
            registry.set_assignment("Hero", "character:Narrator")
            restored = _registry_from_document(_serialize_registry(registry))

            self.assertEqual(restored.resolve("Hero").reference.read_bytes(), b"first")
            link.unlink()
            symlink_or_skip(link, second)
            for role in ("Narrator", "Hero"):
                self.assertEqual(
                    restored.resolve(role).reference.read_bytes(), b"second"
                )

    def test_worker_registry_rejects_replaced_managed_reference_on_every_use(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            reference = root / "reference.wav"
            reference.write_bytes(b"first")
            voice = CharacterVoice("Ada", "ada", reference, reference_root=root)
            registry = CharacterVoiceRegistry((voice,))
            registry.set_assignment("Hero", "character:Ada")
            document = _serialize_registry(registry)
            restored = _registry_from_document(document)
            self.assertEqual(restored.resolve("Hero"), voice)

            other = root / "other.wav"
            reference.rename(other)
            symlink_or_skip(reference, other)
            for worker_registry in (restored, _registry_from_document(document)):
                for role in ("Ada", "Hero"):
                    with self.assertRaisesRegex(VoiceManifestError, "symlink"):
                        worker_registry.resolve(role)

    def test_registry_serializes_voice_and_assignment_with_same_fields(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            voice = CharacterVoice(
                "Narrator",
                "Narrator",
                aliases=("Guide",),
                references=(root / "reference.wav",),
                reference_root=root,
                reference_transcript="Original words.",
            )
            registry = CharacterVoiceRegistry((voice,))
            registry.assignments["hero"] = voice

            document = _serialize_registry(registry)
            self.assertEqual(document["voices"][0], document["assignments"]["hero"])
            restored = _registry_from_document(document)
            self.assertEqual(
                restored.assignments["hero"].reference_transcript, "Original words."
            )
            self.assertTrue(restored.assignments["hero"].reference_root.samefile(root))

    def test_forced_worker_shutdown_stays_bounded_when_wait_never_finishes(self):
        process = MagicMock()
        process.poll.return_value = None
        process.wait.side_effect = (
            subprocess.TimeoutExpired("worker", 2),
            subprocess.TimeoutExpired("worker", 2),
        )
        backend = object.__new__(IsolatedSpeechBackend)
        backend.process = process

        backend._terminate_process(process)

        process.terminate.assert_called_once_with()
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)
        self.assertIsNone(backend.process)

    def test_health_gate_covers_shared_and_binary_sensitive_dependencies(self):
        common = {
            "numpy",
            "scipy",
            "platformdirs",
            "vntts_artifacts",
            "durable_file",
        }
        for modules in _REQUIRED_MODULES.values():
            self.assertTrue(common.issubset(modules))
        self.assertTrue(
            {"pocket_tts", "torch", "safetensors"}.issubset(
                _REQUIRED_MODULES["pocket-tts"]
            )
        )
        self.assertTrue(
            {"torch", "torchaudio", "transformers", "tokenizers"}.issubset(
                _REQUIRED_MODULES["chatterbox-nano"]
            )
        )
        self.assertTrue(
            {"mlx.core", "mlx_audio", "transformers", "tokenizers"}.issubset(
                _REQUIRED_MODULES["moss-tts"]
            )
        )

    def test_worker_updates_voice_caches_between_complete_render_requests(self):
        registry = CharacterVoiceRegistry()
        registry.set_assignment("Ada", "preset:alba")
        backend = FakeWorkerBackend(registry)
        cache_names = (
            "audio_cache",
            "voice_states",
            "prompt_audio_codes",
            "conditionals",
        )
        for name in cache_names:
            setattr(backend, name, {"old": object()})
        backend.clear_runtime_cache = MagicMock(
            side_effect=AssertionError("Worker stopped")
        )
        observations = []
        render = backend.render

        def observe_render(request):
            observations.append(
                (
                    backend.registry.resolve("Ada").speaker,
                    all(bool(getattr(backend, name)) for name in cache_names),
                )
            )
            for name in cache_names:
                getattr(backend, name)["rendered"] = object()
            return render(request)

        backend.render = observe_render
        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fake",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(registry),
                "options": {},
            },
        )
        for index, narrator in enumerate((None, None, None, "bella")):
            if index == 2:
                registry.set_assignment("Ada", "preset:marius")
            write_frame(
                incoming,
                {
                    "type": "render",
                    "request_id": str(index),
                    "voice": "Ada",
                    "text": "Same phrase.",
                    "seed": None,
                    "generation_profile": "stable",
                    "cache_policy": "use",
                    "registry": _serialize_registry(registry),
                    "narrator_reference": narrator,
                },
            )
        write_frame(incoming, {"type": "shutdown"})
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"fake": lambda _registry: backend},
                required_modules={"fake": ()},
            ),
            0,
        )
        self.assertEqual(
            observations,
            [
                ("alba", True),
                ("alba", True),
                ("marius", False),
                ("marius", False),
            ],
        )
        backend.clear_runtime_cache.assert_not_called()
        outgoing.seek(0)
        results = []
        while (frame := _read_frame(outgoing)) is not None:
            if frame[0]["type"] == "result":
                results.append(frame[0]["request_id"])
        self.assertEqual(results, ["0", "1", "2", "3"])

    def test_worker_reuses_scoped_pocket_sources_across_speaker_switches(self):
        from tests.speech.backends.fakes import FakePocketModel
        from vntts.speech.backends.pocket.backend import PocketTTSVoiceRouterBackend

        registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = FakePocketModel()
            backend = PocketTTSVoiceRouterBackend(
                registry,
                model_factory=lambda: model,
                voice_state_cache_directory=root / "voice-states",
                persistent_audio_cache_directory=root / "audio",
            )
            incoming, outgoing = BytesIO(), BytesIO()
            write_frame(
                incoming,
                {
                    "type": "initialize",
                    "backend": "pocket-tts",
                    "runtime_site": "/isolated/site-packages",
                    "registry": _serialize_registry(registry),
                    "options": {},
                },
            )
            for index, source in enumerate(("anna", "alba", "anna")):
                write_frame(
                    incoming,
                    {
                        "type": "render",
                        "request_id": str(index),
                        "observe_preparation": index != 1,
                        "voice": "Unregistered role",
                        "text": "Same phrase.",
                        "seed": None,
                        "generation_profile": "default",
                        "cache_policy": "use",
                        "registry": _serialize_registry(registry),
                        "narrator_reference": "alba",
                        "pocket_voice_source": {
                            "voice_key": "same-speaker",
                            "source": source,
                        },
                    },
                )
            write_frame(incoming, {"type": "shutdown"})
            incoming.seek(0)
            with patch("vntts.speech.worker.server.clear_voice_memory_caches") as clear:
                self.assertEqual(
                    worker_main(
                        input_stream=incoming,
                        output_stream=outgoing,
                        backend_classes={"pocket-tts": lambda _registry: backend},
                        required_modules={"pocket-tts": ()},
                    ),
                    0,
                )
            clear.assert_not_called()
            outgoing.seek(0)
            results = []
            phases = []
            while (frame := _read_frame(outgoing)) is not None:
                document, _pcm = frame
                self.assertNotEqual(document["type"], "error", document)
                if document["type"] == "preparation-phase":
                    self.assertEqual(set(document), {"type", "request_id", "phase"})
                    self.assertEqual(_pcm, b"")
                    phases.append((document["request_id"], document["phase"]))
                if document["type"] == "result":
                    results.append(document["result"]["diagnostics"]["cache_source"])
            self.assertEqual(
                results, ["fresh-generation", "fresh-generation", "memory-cache"]
            )
            self.assertEqual(
                phases,
                [("0", "preparing-voice"), ("0", "generating-first-chunk")],
            )
            self.assertEqual(
                model.stream_calls,
                [("state:anna", "Same phrase."), ("state:alba", "Same phrase.")],
            )
        self.assertIsNone(registry.resolve("Unregistered role"))

    def test_parent_requests_and_receives_qwen_asset_progress(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = root, root / "bin/python", root / "lib/site-packages"
            statuses = []
            process = FakeProcess(None)
            write_frame(
                process.stdout,
                {"type": "asset_progress", "message": "Downloading Qwen3-TTS model..."},
            )
            write_frame(
                process.stdout,
                {
                    "type": "health",
                    "backend": "qwen-tts",
                    "interpreter": str(paths[1]),
                    "prefix": str(root),
                    "runtime_site": str(paths[2]),
                    "sample_rate": 24000,
                    "modules": {},
                },
            )
            process.stdout.seek(0)
            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=paths,
            ):
                backend = IsolatedSpeechBackend(
                    "qwen-tts",
                    CharacterVoiceRegistry(),
                    process_factory=lambda *_args, **_options: process,
                    startup_progress=statuses.append,
                )
                backend.shutdown()
            process.stdin.seek(0)
            self.assertTrue(_read_frame(process.stdin)[0]["asset_progress"])
            self.assertEqual(
                statuses,
                [
                    "Checking Qwen3-TTS runtime...",
                    "Starting Qwen3-TTS model worker...",
                    "Downloading Qwen3-TTS model...",
                ],
            )

    def test_qwen_worker_forwards_asset_stages_before_ready(self):
        registry = CharacterVoiceRegistry()
        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "qwen-tts",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(registry),
                "options": {},
                "asset_progress": True,
            },
        )
        incoming.seek(0)

        def create_backend(registry, *, asset_progress):
            asset_progress("Resolving Qwen3-TTS model...")
            asset_progress("Loading local Qwen3-TTS model...")
            return FakeWorkerBackend(registry)

        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"qwen-tts": create_backend},
                required_modules={"qwen-tts": ()},
            ),
            0,
        )
        outgoing.seek(0)
        self.assertEqual(
            _read_frame(outgoing)[0],
            {"type": "asset_progress", "message": "Resolving Qwen3-TTS model..."},
        )
        self.assertEqual(
            _read_frame(outgoing)[0],
            {"type": "asset_progress", "message": "Loading local Qwen3-TTS model..."},
        )
        self.assertEqual(_read_frame(outgoing)[0]["type"], "health")

    def test_worker_protocol_streams_typed_pcm_and_results(self):
        registry = CharacterVoiceRegistry()
        input_stream = BytesIO()
        write_frame(
            input_stream,
            {
                "type": "initialize",
                "backend": "fake",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(registry),
                "options": {},
            },
        )
        common = {
            "request_id": "request-1",
            "registry": _serialize_registry(registry),
            "narrator_reference": None,
        }
        write_frame(input_stream, {"type": "prime", "voice": "Narrator", **common})
        write_frame(
            input_stream,
            {
                "type": "render",
                "voice": "Narrator",
                "text": "A line.",
                "seed": 7,
                "generation_profile": "stable",
                "cache_policy": "use",
                **common,
            },
        )
        write_frame(
            input_stream,
            {"type": "set-live-mode", "active": True, **common},
        )
        write_frame(input_stream, {"type": "shutdown"})
        input_stream.seek(0)
        output_stream = BytesIO()

        exit_code = worker_main(
            input_stream=input_stream,
            output_stream=output_stream,
            backend_classes={"fake": FakeWorkerBackend},
            required_modules={"fake": ()},
        )

        self.assertEqual(exit_code, 0)
        output_stream.seek(0)
        frames = []
        while (frame := _read_frame(output_stream)) is not None:
            frames.append(frame)
        self.assertEqual(
            [document["type"] for document, _payload in frames],
            ["health", "primed", "chunk", "result", "live-mode"],
        )
        self.assertEqual(frames[0][0]["device"], "cpu")
        self.assertTrue(frames[0][0]["platform"])
        self.assertTrue(frames[0][0]["machine"])
        chunk_document, chunk_payload = frames[2]
        self.assertEqual(chunk_document["shape"], [2, 1])
        np.testing.assert_allclose(
            np.frombuffer(chunk_payload, dtype=np.float32), [0.25, -0.25]
        )
        self.assertEqual(frames[3][0]["result"]["completion"], "complete")

    def test_worker_health_reports_loaded_mlx_device(self):
        def loaded_backend(registry, **options):
            backend = FakeWorkerBackend(registry, **options)
            backend._mlx = SimpleNamespace(
                cpu="cpu",
                gpu="gpu",
                default_device=lambda: SimpleNamespace(type="gpu"),
                metal=SimpleNamespace(is_available=lambda: True),
                device_info=lambda _device: {"device_name": "Test chip"},
            )
            return backend

        incoming, outgoing = BytesIO(), BytesIO()
        write_frame(
            incoming,
            {
                "type": "initialize",
                "backend": "fake",
                "runtime_site": "/isolated/site-packages",
                "registry": _serialize_registry(CharacterVoiceRegistry()),
                "options": {},
            },
        )
        incoming.seek(0)
        self.assertEqual(
            worker_main(
                input_stream=incoming,
                output_stream=outgoing,
                backend_classes={"fake": loaded_backend},
                required_modules={"fake": ()},
            ),
            0,
        )
        outgoing.seek(0)
        health, _payload = _read_frame(outgoing)
        self.assertEqual(health["type"], "health")
        self.assertEqual(health["device"], "metal")
        self.assertEqual(health["accelerator"], {"name": "Test chip"})

    def test_worker_protocol_returns_underlying_identity_without_rendering(self):
        for supported in (False, True):
            with self.subTest(supported=supported):
                registry = CharacterVoiceRegistry()
                backend = FakeWorkerBackend(registry)
                backend.render = MagicMock(
                    side_effect=AssertionError("unexpected render")
                )
                if supported:
                    backend.synthesis_key = MagicMock(
                        return_value="exact-loaded-model-key"
                    )
                input_stream, output_stream = BytesIO(), BytesIO()
                write_frame(
                    input_stream,
                    {
                        "type": "initialize",
                        "backend": "fake",
                        "runtime_site": "/isolated/site-packages",
                        "registry": _serialize_registry(registry),
                        "options": {},
                    },
                )
                write_frame(
                    input_stream,
                    {
                        "type": "synthesis-key",
                        "request_id": "identity-1",
                        "voice": "Narrator",
                        "text": " A line. ",
                        "seed": 17,
                        "generation_profile": "stable",
                        "cache_policy": "bypass",
                        "registry": _serialize_registry(registry),
                        "narrator_reference": "/references/narrator.wav",
                    },
                )
                write_frame(input_stream, {"type": "shutdown"})
                input_stream.seek(0)
                self.assertEqual(
                    worker_main(
                        input_stream=input_stream,
                        output_stream=output_stream,
                        backend_classes={"fake": lambda _registry: backend},
                        required_modules={"fake": ()},
                    ),
                    0,
                )
                output_stream.seek(0)
                self.assertEqual(_read_frame(output_stream)[0]["type"], "health")
                document, payload = _read_frame(output_stream)
                self.assertEqual(
                    document,
                    {
                        "type": "synthesis-key",
                        "request_id": "identity-1",
                        "value": "exact-loaded-model-key" if supported else None,
                    },
                )
                self.assertEqual(payload, b"")
                self.assertIsNone(_read_frame(output_stream))
                self.assertEqual(backend.narrator_reference, "/references/narrator.wav")
                backend.render.assert_not_called()
                if supported:
                    backend.synthesis_key.assert_called_once_with(
                        SynthesisRequest(
                            voice="Narrator",
                            text=" A line. ",
                            seed=17,
                            generation_profile="stable",
                            cache_policy=SynthesisCachePolicy.BYPASS,
                        )
                    )

    def test_runtime_probe_preserves_packaged_dll_error_before_system_fallback(self):
        def load_failed(_site, _names):
            try:
                raise OSError("cannot load packaged libsndfile_x64.dll")
            except OSError as error:
                raise OSError("cannot load system libsndfile.dll") from error

        incoming = BytesIO()
        write_frame(
            incoming,
            {"type": "runtime_probe", "backend": "qwen-tts", "runtime_site": "."},
        )
        incoming.seek(0)
        with (
            patch("vntts.speech.worker.server._module_health", side_effect=load_failed),
            patch("sys.stderr", new_callable=StringIO) as errors,
        ):
            self.assertEqual(
                worker_main(
                    input_stream=incoming,
                    output_stream=BytesIO(),
                    required_modules={"qwen-tts": ("soundfile",)},
                ),
                1,
            )
        self.assertIn("cannot load packaged libsndfile_x64.dll", errors.getvalue())
        self.assertIn("cannot load system libsndfile.dll", errors.getvalue())

    def test_module_provenance_rejects_dependency_outside_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            runtime_site = root / "runtime" / "site-packages"
            runtime_site.mkdir(parents=True)
            outside = root / "root-environment" / "numpy" / "__init__.py"
            outside.parent.mkdir(parents=True)
            outside.touch()
            module = SimpleNamespace(__file__=str(outside), __version__="1")

            with (
                patch(
                    "vntts.speech.worker.server.importlib.import_module",
                    return_value=module,
                ),
                self.assertRaisesRegex(TTSConfigurationError, "outside"),
            ):
                _module_health(runtime_site, ("numpy",))

    def test_parent_launches_isolated_interpreter_without_host_support_paths(self):
        registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            interpreter = root / "bin/python"
            runtime_site = root / "lib/python3.14/site-packages"
            captured = {}

            def process_factory(command, **options):
                captured["command"] = command
                captured["options"] = options
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "pocket-tts",
                        "interpreter": str(interpreter.resolve()),
                        "prefix": str(root),
                        "runtime_site": str(runtime_site),
                        "sample_rate": 24_000,
                        "modules": {},
                    }
                )

            with (
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(root, interpreter, runtime_site),
                ),
            ):
                backend = IsolatedSpeechBackend(
                    "pocket-tts", registry, process_factory=process_factory
                )

            command = captured["command"]
            self.assertEqual(command[0], str(interpreter))
            self.assertIn("-I", command)
            self.assertIn("-B", command)
            self.assertEqual(command[-1], str(Path(__file__).resolve().parents[3]))
            self.assertNotIn("site-packages", command)
            backend._terminate_process(backend.process)
            backend.health = {"device": "cuda", "accelerator": {"name": "Old GPU"}}

            def restart(command, **options):
                self.assertIsNone(backend.health)
                return process_factory(command, **options)

            backend.process_factory = restart
            backend._launch_worker()
            backend.shutdown()

    def test_frozen_parent_imports_worker_from_bundled_runtime(self):
        registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory).resolve()
            runtime_root = bundle_root / "speech-runtimes/pocket-tts"
            interpreter = runtime_root / "bin/python"
            runtime_site = runtime_root / "lib/python3.14/site-packages"
            captured = {}

            def process_factory(command, **options):
                captured["command"] = command
                captured["options"] = options
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "pocket-tts",
                        "interpreter": str(interpreter.resolve()),
                        "prefix": str(runtime_root),
                        "runtime_site": str(runtime_site),
                        "sample_rate": 24_000,
                        "modules": {},
                    }
                )

            with (
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(runtime_root, interpreter, runtime_site),
                ),
                patch(
                    "vntts.speech.worker.client.get_bundle_root",
                    return_value=bundle_root,
                ),
                patch(
                    "vntts.speech.backends.pocket.model.pocket_model_cache",
                    return_value=None,
                ),
                patch(
                    "vntts.speech.backends.pocket.model.pocket_public_model_cache",
                    return_value=None,
                ),
                patch.dict(
                    os.environ,
                    {
                        "HF_TOKEN": "developer-token",
                        "HUGGING_FACE_HUB_TOKEN": "legacy-token",
                        "HF_HUB_CACHE": "/developer/huggingface-cache",
                    },
                ),
            ):
                backend = IsolatedSpeechBackend(
                    "pocket-tts", registry, process_factory=process_factory
                )

            self.assertEqual(captured["command"][-1], "")
            self.assertEqual(captured["options"]["cwd"], str(bundle_root))
            self.assertEqual(
                captured["options"]["env"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"],
                "1",
            )
            self.assertNotIn("HF_TOKEN", captured["options"]["env"])
            self.assertNotIn("HUGGING_FACE_HUB_TOKEN", captured["options"]["env"])
            self.assertNotIn("HF_HUB_CACHE", captured["options"]["env"])
            backend.shutdown()

    def test_frozen_pocket_worker_uses_original_model_offline_without_credentials(self):
        registry = CharacterVoiceRegistry()
        with TemporaryDirectory() as directory:
            bundle_root = Path(directory).resolve()
            runtime_root = bundle_root / "speech-runtimes/pocket-tts"
            interpreter = runtime_root / "bin/python"
            runtime_site = runtime_root / "lib/python3.14/site-packages"
            captured = {}

            def process_factory(command, **options):
                captured["options"] = options
                return FakeProcess(
                    {
                        "type": "health",
                        "backend": "pocket-tts",
                        "interpreter": str(interpreter.resolve()),
                        "prefix": str(runtime_root),
                        "runtime_site": str(runtime_site),
                        "sample_rate": 24_000,
                        "modules": {},
                    }
                )

            with (
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(runtime_root, interpreter, runtime_site),
                ),
                patch(
                    "vntts.speech.worker.client.get_bundle_root",
                    return_value=bundle_root,
                ),
                patch(
                    "vntts.speech.backends.pocket.model.pocket_model_cache",
                    return_value=bundle_root / "prepared-model",
                ),
                patch.dict(
                    os.environ,
                    {
                        "HF_TOKEN": "explicit-token",
                        "HF_HUB_CACHE": "/developer/huggingface-cache",
                    },
                ),
            ):
                backend = IsolatedSpeechBackend(
                    "pocket-tts",
                    registry,
                    process_factory=process_factory,
                )

            self.assertNotIn("HF_TOKEN", captured["options"]["env"])
            self.assertEqual(
                captured["options"]["env"]["HF_HUB_CACHE"],
                str(bundle_root / "prepared-model"),
            )
            self.assertEqual(captured["options"]["env"]["HF_HUB_OFFLINE"], "1")
            self.assertEqual(
                captured["options"]["env"]["HF_HUB_DISABLE_IMPLICIT_TOKEN"], "1"
            )
            backend.shutdown()

    def test_moss_worker_defaults_to_its_supported_stable_profile(self):
        backend = object.__new__(IsolatedSpeechBackend)

        with patch.object(IsolatedSpeechBackend, "_start_worker"):
            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ):
                IsolatedSpeechBackend.__init__(
                    backend,
                    "moss-tts",
                    CharacterVoiceRegistry(),
                )

        self.assertEqual(backend.generation_profile, "stable")
        self.assertEqual(backend.model_name, "moss-tts")

    def test_announcement_trims_playback_without_modifying_render_or_dialogue(self):
        output = MagicMock()
        stream = output.OutputStream.return_value.__enter__.return_value
        stream.write.return_value = False
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), audio_output=output
            )
        pcm = np.zeros((24000, 1), np.float32)
        pcm[9600:14400] = 0.1
        original = pcm.copy()

        def render(request):
            result = FakeWorkerBackend(backend.registry).render(request).collect()

            def chunks():
                for index, part in enumerate(np.split(pcm, 5)):
                    yield SynthesisChunk(part, result.sample_rate, index, 0)
                return replace(result, pcm=pcm)

            return SynthesisChunkStream(chunks())

        prepared = backend.prepare_playback("Narrator", "Ada.")
        with patch.object(backend, "render", side_effect=render):
            for announce, expected in ((True, original[7920:17280]), (False, original)):
                stream.write.reset_mock()
                outcome = backend.play_prepared(
                    replace(prepared, speaker_announcement=announce)
                )
                self.assertTrue(outcome.successful)
                played = np.concatenate(
                    [call.args[0] for call in stream.write.call_args_list]
                )
                np.testing.assert_array_equal(played, expected)
            stream.write.reset_mock()
            outcome = backend.play_prepared(
                replace(prepared, speaker_announcement=True),
                playback_guard=lambda: not stream.write.called,
            )
            self.assertEqual(outcome.status.value, "interrupted")
            stream.write.assert_called_once()
        np.testing.assert_array_equal(pcm, original)

    def test_stream_keeps_writing_after_an_underrun(self):
        output = MagicMock()
        stream = output.OutputStream.return_value.__enter__.return_value
        stream.write.side_effect = (True, False)
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), audio_output=output
            )

        def render(request):
            result = FakeWorkerBackend(backend.registry).render(request).collect()

            def chunks():
                for index, frame in enumerate(result.pcm):
                    yield SynthesisChunk(frame[None, :], result.sample_rate, index, 0.0)
                return result

            return SynthesisChunkStream(chunks())

        with patch.object(backend, "render", side_effect=render):
            outcome = backend.play_prepared(
                backend.prepare_playback("Narrator", "Keep every chunk.")
            )

        self.assertTrue(outcome.successful)
        self.assertTrue(outcome.underflowed)
        self.assertEqual(stream.write.call_count, 2)
        np.testing.assert_array_equal(
            np.concatenate([call.args[0] for call in stream.write.call_args_list]),
            np.array([[0.25], [-0.25]], dtype=np.float32),
        )

    def test_stream_failure_preserves_first_audio_time(self):
        output = MagicMock()
        stream = output.OutputStream.return_value.__enter__.return_value
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), audio_output=output
            )

        def render(request):
            result = FakeWorkerBackend(backend.registry).render(request).collect()

            def chunks():
                for index, frame in enumerate(result.pcm):
                    yield SynthesisChunk(frame[None, :], result.sample_rate, index, 0.0)
                return result

            return SynthesisChunkStream(chunks())

        for error, status in (
            (RuntimeError, "failed"),
            (AudioDeviceChangedError, "interrupted"),
        ):
            with (
                self.subTest(error=error),
                patch.object(backend, "render", side_effect=render),
            ):
                stream.write.side_effect = (False, error("device write failed"))
                backend.clock = iter((1.0, 1.01, 1.02)).__next__
                outcome = backend.play_prepared(
                    backend.prepare_playback("Narrator", "Keep the first write time.")
                )
                self.assertEqual(outcome.status.value, status)
                self.assertIs(outcome.error_type, error)
                self.assertAlmostEqual(outcome.first_audio_ms, 10.0)
                self.assertIn("device write failed", outcome.error)

    def test_pocket_worker_ignores_an_inapplicable_saved_profile(self):
        backend = object.__new__(IsolatedSpeechBackend)
        backend.name = "pocket-tts"
        backend.generation_profile = "default"

        self.assertFalse(backend.set_generation_profile("stable"))
        self.assertEqual(backend.generation_profile, "default")

    def test_worker_exposes_the_exact_configured_model_identity(self):
        backend = object.__new__(IsolatedSpeechBackend)

        with patch.object(IsolatedSpeechBackend, "_start_worker"):
            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ):
                IsolatedSpeechBackend.__init__(
                    backend,
                    "moss-tts",
                    CharacterVoiceRegistry(),
                    model_name="/models/moss-local",
                )

        self.assertEqual(backend.model_name, "/models/moss-local")
        self.assertEqual(backend.worker_options["model_name"], "/models/moss-local")

    def test_scalar_worker_request_waits_across_an_idle_poll(self):
        backend = object.__new__(IsolatedSpeechBackend)
        with patch.object(IsolatedSpeechBackend, "_start_worker"):
            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ):
                IsolatedSpeechBackend.__init__(
                    backend,
                    "moss-tts",
                    CharacterVoiceRegistry(),
                )
        process = FakeProcess(None)
        response = ({"request_id": "request-1", "value": True}, b"")
        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send"),
            patch.object(
                backend,
                "_next_frame",
                side_effect=(queue.Empty(), response),
            ),
            patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
        ):
            uuid4.return_value.hex = "request-1"
            self.assertTrue(backend.prime("Narrator"))

    def test_parent_identity_uses_bounded_scalar_protocol_and_validates_results(self):
        for response_value in ("exact-loaded-model-key", None, 3, ""):
            with self.subTest(value=response_value):
                with (
                    patch.object(IsolatedSpeechBackend, "_start_worker"),
                    patch(
                        "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                        return_value=SYNTHETIC_RUNTIME_PATHS,
                    ),
                ):
                    backend = IsolatedSpeechBackend(
                        "moss-tts", CharacterVoiceRegistry()
                    )
                process = FakeProcess(None)
                request = SynthesisRequest(
                    "Narrator",
                    " A line. ",
                    seed=7,
                    generation_profile="stable",
                    cache_policy=SynthesisCachePolicy.REFRESH,
                )
                response = (
                    {
                        "type": "synthesis-key",
                        "request_id": "identity-1",
                        "value": response_value,
                    },
                    b"",
                )
                with (
                    patch.object(backend, "_ensure_worker", return_value=process),
                    patch.object(backend, "_send") as send,
                    patch.object(
                        backend, "_next_frame", side_effect=(queue.Empty(), response)
                    ),
                    patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
                ):
                    uuid4.return_value.hex = "identity-1"
                    if (
                        response_value is None
                        or isinstance(response_value, str)
                        and response_value
                    ):
                        self.assertEqual(backend.synthesis_key(request), response_value)
                    else:
                        with self.assertRaisesRegex(
                            TTSConfigurationError, "synthesis key is malformed"
                        ):
                            backend.synthesis_key(request)
                command = send.call_args.args[1]
                self.assertEqual(command["type"], "synthesis-key")
                self.assertEqual(command["voice"], request.voice)
                self.assertEqual(command["text"], request.text)
                self.assertEqual(command["seed"], request.seed)
                self.assertEqual(command["cache_policy"], "refresh")
                self.assertIsNone(process.returncode)

    def test_parent_identity_cancellation_and_timeout_terminate_worker(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled):
                with (
                    patch.object(IsolatedSpeechBackend, "_start_worker"),
                    patch(
                        "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                        return_value=SYNTHETIC_RUNTIME_PATHS,
                    ),
                ):
                    backend = IsolatedSpeechBackend(
                        "moss-tts", CharacterVoiceRegistry(), request_timeout=0.001
                    )
                process = FakeProcess(None)
                cancellation = Event()

                def wait_for_response(*arguments, **options):
                    if cancelled:
                        cancellation.set()
                    raise queue.Empty

                with (
                    patch.object(backend, "_ensure_worker", return_value=process),
                    patch.object(backend, "_send"),
                    patch.object(backend, "_next_frame", side_effect=wait_for_response),
                    self.assertRaisesRegex(
                        TTSSynthesisError,
                        "cancelled" if cancelled else "did not answer 'synthesis-key'",
                    ),
                ):
                    backend.synthesis_key(
                        SynthesisRequest(
                            "Narrator", "A line.", cancellation=cancellation
                        )
                    )
                self.assertEqual(process.returncode, -15)

    def test_scalar_worker_request_times_out_and_terminates_worker(self):
        backend = object.__new__(IsolatedSpeechBackend)
        with patch.object(IsolatedSpeechBackend, "_start_worker"):
            with patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ):
                IsolatedSpeechBackend.__init__(
                    backend,
                    "moss-tts",
                    CharacterVoiceRegistry(),
                    request_timeout=0.001,
                )
        process = FakeProcess(None)
        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send"),
            patch.object(backend, "_next_frame", side_effect=queue.Empty),
            self.assertRaisesRegex(TTSSynthesisError, "did not answer 'prime'"),
        ):
            backend.prime("Narrator")

        self.assertEqual(process.returncode, -15)

    def test_render_timeout_resets_after_each_chunk_and_terminates_idle_worker(self):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), request_timeout=1
            )
        process = FakeProcess(None)
        payload = np.zeros((1, 1), dtype=np.float32).tobytes()
        chunks = [
            (
                {
                    "type": "chunk",
                    "request_id": "request-1",
                    "shape": [1, 1],
                    "sample_rate": 24_000,
                    "index": index,
                    "elapsed_ms": 0.0,
                },
                payload,
            )
            for index in range(2)
        ]
        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send"),
            patch.object(backend, "_next_frame", side_effect=(*chunks, queue.Empty())),
            patch("vntts.speech.worker.client.uuid.uuid4") as uuid4,
            patch(
                "vntts.speech.worker.client.monotonic",
                side_effect=(0, 0.4, 0.5, 1.2, 1.3, 1.8, 2.4),
            ),
        ):
            uuid4.return_value.hex = "request-1"
            rendered = backend.render(SynthesisRequest("Narrator", "Hello"))
            self.assertEqual(next(rendered).index, 0)
            self.assertEqual(next(rendered).index, 1)
            with self.assertRaisesRegex(TTSSynthesisError, "did not answer 'render'"):
                next(rendered)

        self.assertEqual(process.returncode, -15)

    def test_render_timeout_excludes_consumer_backpressure(self):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), request_timeout=1
            )
        process = FakeProcess(None)
        now = [0.0]
        payload = np.zeros((1, 1), dtype=np.float32).tobytes()
        chunks = [
            (
                {
                    "type": "chunk",
                    "shape": [1, 1],
                    "sample_rate": 24_000,
                    "index": index,
                    "elapsed_ms": 0.0,
                },
                payload,
            )
            for index in range(2)
        ]
        with (
            patch.object(backend, "_ensure_worker", return_value=process),
            patch.object(backend, "_send"),
            patch.object(backend, "_next_frame", side_effect=chunks),
            patch("vntts.speech.worker.client.monotonic", side_effect=lambda: now[0]),
        ):
            rendered = backend.render(SynthesisRequest("Narrator", "Hello"))
            try:
                self.assertEqual(next(rendered).index, 0)
                now[0] = 3600.0
                self.assertEqual(next(rendered).index, 1)
                self.assertIsNone(process.returncode)
            finally:
                rendered.close()

    def test_startup_failures_have_one_cleanup_owner(self):
        for failure in (
            "cancelled",
            "timeout",
            "health",
            "interpreter",
            "prefix",
            "send",
        ):
            with self.subTest(failure=failure):
                with (
                    patch.object(IsolatedSpeechBackend, "_start_worker"),
                    patch(
                        "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                        return_value=SYNTHETIC_RUNTIME_PATHS,
                    ),
                ):
                    backend = IsolatedSpeechBackend(
                        "moss-tts", CharacterVoiceRegistry()
                    )
                process = FakeProcess(None)
                process.terminate = MagicMock()
                process.kill = MagicMock()
                process.wait = MagicMock(
                    side_effect=subprocess.TimeoutExpired("worker", 2)
                )
                backend.process_factory = lambda *_args, **_options: process
                use = MagicMock()
                backend._runtime_use = use
                message = {
                    "type": "health",
                    "backend": "moss-tts",
                    "runtime_site": "/site",
                    "interpreter": "/runtime/python",
                    "prefix": "/runtime",
                    "sample_rate": 24_000,
                }
                if failure == "health":
                    message = {"type": "error", "error": "model failed"}
                elif failure in {"interpreter", "prefix"}:
                    message[failure] = "/wrong"
                expected = (
                    TTSSynthesisError
                    if failure == "cancelled"
                    else TTSConfigurationError
                )
                send_error = ValueError("initialize failed")
                if failure == "send":
                    expected = ValueError
                with (
                    patch("vntts.speech.worker.client.threading.Thread.start"),
                    patch.object(
                        backend,
                        "_startup_cancelled",
                        return_value=failure == "cancelled",
                    ),
                    patch(
                        "vntts.speech.worker.client.monotonic", side_effect=(0, 9999)
                    ),
                    patch.object(backend, "_next_frame", return_value=(message, b"")),
                    patch.object(
                        backend,
                        "_send",
                        side_effect=send_error if failure == "send" else None,
                    ),
                    patch.object(
                        backend, "_terminate_process", wraps=backend._terminate_process
                    ) as terminate,
                    self.assertRaises(expected),
                ):
                    # Use a live deadline for the health-response cases.
                    if failure != "timeout":
                        with patch(
                            "vntts.speech.worker.client.monotonic", return_value=0
                        ):
                            backend._start_worker()
                    else:
                        backend._start_worker()
                terminate.assert_called_once_with(process)
                process.terminate.assert_called_once_with()
                process.kill.assert_called_once_with()
                self.assertEqual(process.wait.call_count, 2)
                use.close.assert_called_once_with()
                self.assertIsNone(backend.process)
                self.assertIsNone(backend._runtime_use)

    def test_cancelled_render_restarts_same_backend_with_fresh_request(self):
        cancellation = Event()
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend(
                "moss-tts", CharacterVoiceRegistry(), startup_cancellation=cancellation
            )
        original = FakeProcess(None)
        backend.process = original

        def cancel_render(*_args, **_options):
            cancellation.set()
            raise queue.Empty

        with patch.object(backend, "_next_frame", side_effect=cancel_render):
            result = backend.render(
                SynthesisRequest("Narrator", "First.", cancellation=cancellation)
            ).collect()
        self.assertIs(result.completion, SynthesisCompletion.CANCELLED)
        self.assertEqual(original.returncode, -15)
        self.assertIsNone(backend.process)

        restarted = FakeProcess(None)
        backend.process_factory = MagicMock(return_value=restarted)
        backend._runtime_use = MagicMock()
        request = SynthesisRequest("Narrator", "Retry.")
        generated = FakeWorkerBackend(backend.registry).render(request)
        chunk = next(generated)
        expected = generated.collect()
        frames = (
            (
                {
                    "type": "health",
                    "backend": "moss-tts",
                    "runtime_site": "/site",
                    "interpreter": "/runtime/python",
                    "prefix": "/runtime",
                    "sample_rate": 24_000,
                },
                b"",
            ),
            (
                {
                    "type": "chunk",
                    "shape": list(chunk.pcm.shape),
                    "sample_rate": chunk.sample_rate,
                    "index": 0,
                    "elapsed_ms": 0.0,
                },
                chunk.pcm.tobytes(),
            ),
            ({"type": "result", "result": _result_document(expected)}, b""),
        )
        with (
            patch("vntts.speech.worker.client.threading.Thread.start"),
            patch.object(backend, "_next_frame", side_effect=frames),
        ):
            result = backend.render(request).collect()
        self.assertIs(result.completion, SynthesisCompletion.COMPLETE)
        np.testing.assert_array_equal(result.pcm, expected.pcm)
        self.assertIs(backend.process, restarted)
        self.assertIs(backend.startup_cancellation, cancellation)

        backend.clear_runtime_cache()
        rejected = FakeProcess(None)
        backend.process_factory.return_value = rejected
        with (
            patch("vntts.speech.worker.client.threading.Thread.start"),
            self.assertRaisesRegex(TTSSynthesisError, "startup was cancelled"),
        ):
            backend.prime("Narrator")
        self.assertEqual(rejected.returncode, -15)
        self.assertIsNone(backend.process)

    def test_current_render_cancellation_stops_worker_restart(self):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend("moss-tts", CharacterVoiceRegistry())
        cancellation = Event()
        process = FakeProcess(None)
        backend._runtime_use = MagicMock()

        def start_process(*_args, **_options):
            cancellation.set()
            return process

        backend.process_factory = start_process
        with (
            patch("vntts.speech.worker.client.threading.Thread.start"),
            patch.object(backend, "_next_frame") as next_frame,
            self.assertRaisesRegex(TTSSynthesisError, "startup was cancelled"),
        ):
            backend.render(
                SynthesisRequest("Narrator", "Test.", cancellation=cancellation)
            ).collect()
        next_frame.assert_not_called()
        self.assertEqual(process.returncode, -15)
        self.assertIsNone(backend.process)
        self.assertIsNone(backend._runtime_use)

    def test_startup_error_survives_process_and_claim_cleanup_failures(self):
        with (
            patch.object(IsolatedSpeechBackend, "_start_worker"),
            patch(
                "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                return_value=SYNTHETIC_RUNTIME_PATHS,
            ),
        ):
            backend = IsolatedSpeechBackend("moss-tts", CharacterVoiceRegistry())
        use = MagicMock()
        backend._runtime_use = use
        use.close.side_effect = OSError("claim cleanup failed")
        for error in (ValueError("launch failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                backend._runtime_use = use
                use.reset_mock()
                with (
                    patch.object(backend, "_launch_worker", side_effect=error),
                    patch.object(
                        backend,
                        "_terminate_process",
                        side_effect=OSError("terminate failed"),
                    ) as terminate,
                    self.assertRaises(type(error)) as raised,
                ):
                    backend._start_worker()
                self.assertIs(raised.exception, error)
                self.assertEqual(len(error.__notes__), 2)
                terminate.assert_called_once()
                use.close.assert_called_once_with()
                self.assertIsNone(backend._runtime_use)

    def test_factory_failures_preserve_cause_and_conservative_claim(self):
        for failure in ("spawn", "malformed-terminate", "malformed-poll"):
            with self.subTest(failure=failure):
                with (
                    patch.object(IsolatedSpeechBackend, "_start_worker"),
                    patch(
                        "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                        return_value=SYNTHETIC_RUNTIME_PATHS,
                    ),
                ):
                    backend = IsolatedSpeechBackend(
                        "moss-tts", CharacterVoiceRegistry()
                    )
                use = MagicMock()
                backend._runtime_use = use
                if failure == "spawn":
                    original = OSError("spawn failed")
                    backend.process_factory = MagicMock(side_effect=original)
                    use.launched.side_effect = OSError("launch reset failed")
                    expected = OSError
                else:
                    process = SimpleNamespace(
                        poll=MagicMock(return_value=None),
                        terminate=MagicMock(),
                        kill=MagicMock(),
                        wait=MagicMock(return_value=0),
                    )
                    backend.process_factory = MagicMock(return_value=process)
                    if failure == "malformed-terminate":
                        process.terminate.side_effect = OSError("termination failed")
                    else:
                        process.poll.side_effect = OSError("poll failed")
                    expected = TTSConfigurationError
                with self.assertRaises(expected) as raised:
                    backend._start_worker()
                self.assertEqual(len(raised.exception.__notes__), 1)
                if failure == "spawn":
                    self.assertIs(raised.exception, original)
                    use.launched.assert_called_once_with(None)
                else:
                    self.assertIn("factory is malformed", str(raised.exception))
                    use.launched.assert_not_called()
                use.close.assert_called_once_with()
                self.assertIsNone(backend.process)

    def test_worker_rejects_nonfinite_timeouts(self):
        for options in (
            {"startup_timeout": float("nan")},
            {"request_timeout": float("inf")},
        ):
            with self.subTest(options=options):
                with self.assertRaisesRegex(
                    TTSConfigurationError, "timeout must be positive and finite"
                ):
                    IsolatedSpeechBackend(
                        "moss-tts", CharacterVoiceRegistry(), **options
                    )

    def test_worker_rejects_unrepresentable_timeouts_before_process_acquisition(self):
        for name in ("startup_timeout", "request_timeout"):
            for value in (10**400, -(10**400)):
                process_factory = MagicMock()
                with self.subTest(field=name, negative=value < 0):
                    with (
                        patch(
                            "vntts.speech.runtime.installation.ensure_speech_runtime"
                        ) as prepare,
                        self.assertRaisesRegex(
                            TTSConfigurationError, "timeout must be positive and finite"
                        ) as caught,
                    ):
                        IsolatedSpeechBackend(
                            "moss-tts",
                            CharacterVoiceRegistry(),
                            process_factory=process_factory,
                            **{name: value},
                        )
                    self.assertIsInstance(caught.exception.__cause__, OverflowError)
                    prepare.assert_not_called()
                    process_factory.assert_not_called()

    def test_worker_timeout_conversion_keeps_string_bool_and_large_finite_values(self):
        for value, expected in (("12.5", 12.5), (True, 1.0), (10**300, 1e300)):
            with (
                self.subTest(value=value),
                patch.object(IsolatedSpeechBackend, "_start_worker"),
                patch(
                    "vntts.speech.runtime.installation.ensure_speech_runtime",
                    return_value=SYNTHETIC_RUNTIME_PATHS,
                ),
            ):
                backend = IsolatedSpeechBackend(
                    "moss-tts",
                    CharacterVoiceRegistry(),
                    startup_timeout=value,
                    request_timeout=value,
                )
                self.assertEqual(
                    (backend.startup_timeout, backend.request_timeout),
                    (expected, expected),
                )

    def test_cancelled_startup_terminates_the_exact_worker(self):
        registry = CharacterVoiceRegistry()
        cancellation = Event()
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            interpreter = root / "bin/python"
            runtime_site = root / "lib/python3.14/site-packages"
            process = FakeProcess(None)

            def start_process(*_args, **_options):
                cancellation.set()
                return process

            with (
                patch(
                    "vntts.speech.runtime.paths.resolve_speech_runtime_paths",
                    return_value=(root, interpreter, runtime_site),
                ),
                self.assertRaisesRegex(TTSSynthesisError, "cancelled"),
            ):
                IsolatedSpeechBackend(
                    "pocket-tts",
                    registry,
                    process_factory=start_process,
                    startup_cancellation=cancellation,
                )

            self.assertEqual(process.returncode, -15)


if __name__ == "__main__":
    unittest.main()
