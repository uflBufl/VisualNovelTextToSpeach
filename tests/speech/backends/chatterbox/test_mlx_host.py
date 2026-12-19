"""Exercise the normal host render protocol without model or audio devices."""

import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np

from tests.speech.worker.process_fixtures import FakeProcess
from vntts.document_identity import file_sha256
from vntts.pregeneration.jobs.voices import _synthesis_controls
from vntts.settings import AppSettings
from vntts.speech.backends.chatterbox.backend import ChatterboxNanoVoiceRouterBackend
from vntts.speech.backends.chatterbox.mlx_host import MODEL_IDENTITY
from vntts.speech.cache import SpeechCacheKeyFactory
from vntts.speech.offline_settings import resolve_pregeneration_settings
from vntts.speech.runtime.platform import runtime_project_name, runtime_python_version
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
    SynthesisRequest,
)
from vntts.speech.worker.client import IsolatedSpeechBackend
from vntts.speech.worker.protocol import _read_frame
from vntts.speech.worker.runtime import _worker_bootstrap
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class CommandSink(BytesIO):
    def __init__(self, process):
        super().__init__()
        self.process = process

    def flush(self):
        self.seek(0)
        frame = _read_frame(self)
        self.seek(0)
        self.truncate()
        if frame is not None:
            self.process.respond(frame[0])


class ProtocolProcess(FakeProcess):
    def __init__(self, backend):
        super().__init__(None)
        self.backend = backend
        self.stdin = CommandSink(self)
        self.commands = []
        self.render_count = 0
        self.delay_terminal = False
        self.cancelled = set()
        self.requests = {}

    def emit(self, document, payload=b""):
        self.backend._messages.put((self, document, payload))

    def chunk(self, request_id, value, index=0):
        pcm = np.full((2, 1), value, dtype=np.float32)
        self.emit(
            {
                "type": "chunk",
                "request_id": request_id,
                "sample_rate": 24000,
                "shape": [2, 1],
                "index": index,
                "elapsed_ms": 4.0 + index,
            },
            pcm.tobytes(),
        )

    def terminal(self, request_id, *, cancelled=False):
        self.emit(
            {
                "type": "result",
                "request_id": request_id,
                "result": {
                    "sample_rate": 24000,
                    "completion": "cancelled" if cancelled else "complete",
                    "limits": {"max_tokens": None, "max_audio_seconds": None},
                    "timing": {"first_chunk_ms": 4.0, "total_ms": 5.0},
                    "diagnostics": {
                        "backend": "chatterbox-nano",
                        "cache_source": "fresh-generation",
                        "generation_profile": "default",
                        "seed": self.requests[request_id].get("seed"),
                        "chunk_count": 2,
                        "sample_count": 4,
                    },
                },
            }
        )

    def respond(self, command):
        self.commands.append(command)
        kind, request_id = command["type"], command.get("request_id")
        if kind == "render":
            self.requests[request_id] = command
            self.render_count += 1
            self.chunk(request_id, self.render_count / 10)
            if not self.delay_terminal:
                self.chunk(request_id, self.render_count / 10, index=1)
                self.terminal(request_id)
        elif kind == "cancel" and request_id not in self.cancelled:
            self.cancelled.add(request_id)
            self.delay_terminal = False
            # A cancelled next() may already have produced another old chunk.
            self.chunk(request_id, -0.75, index=1)
            self.terminal(request_id, cancelled=True)
        elif kind in {"prime", "warm-up"}:
            reply = "primed" if kind == "prime" else "warmed"
            self.emit({"type": reply, "request_id": request_id, "value": True})


class ChatterboxMlxHostTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.platform_patch = patch(
            "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=True
        )
        self.platform_patch.start()
        self.addCleanup(self.platform_patch.stop)

    def backend(self, registry=None):
        backend = IsolatedSpeechBackend(
            "chatterbox-nano",
            registry or CharacterVoiceRegistry(),
            defer_startup=True,
            persistent_audio_cache_directory=self.root / "audio",
        )
        backend.deferred_startup = False
        process = ProtocolProcess(backend)
        backend.process = process
        self.addCleanup(backend.shutdown)
        return backend, process

    def request(self, voice="Narrator", **options):
        return SynthesisRequest(
            voice, "A line.", generation_profile="default", **options
        )

    def references(self):
        first, second = self.root / "first.wav", self.root / "second.wav"
        first.write_bytes(b"first-reference")
        second.write_bytes(b"other-reference")
        return first, second

    def test_platform_selects_mlx_only_on_apple_silicon(self):
        self.platform_patch.stop()
        for system, machine, mlx in (
            ("darwin", "arm64", True),
            ("darwin", "aarch64", True),
            ("darwin", "x86_64", False),
            ("win32", "AMD64", False),
            ("linux", "aarch64", False),
        ):
            with (
                self.subTest(system=system, machine=machine),
                patch("vntts.speech.runtime.platform.sys.platform", system),
                patch(
                    "vntts.speech.runtime.platform.platform.machine",
                    return_value=machine,
                ),
            ):
                self.assertEqual(
                    runtime_project_name("chatterbox-nano"),
                    "chatterbox-nano-mlx" if mlx else "chatterbox-nano",
                )
                self.assertEqual(
                    runtime_python_version("chatterbox-nano"), "3.12" if mlx else "3.14"
                )
                self.assertEqual(
                    "vntts.speech.backends.chatterbox.mlx_worker"
                    in _worker_bootstrap("chatterbox-nano"),
                    mlx,
                )
                backend, _ = self.backend()
                self.assertEqual(backend._mlx_cache is not None, mlx)
                self.assertEqual(backend.capabilities.streaming, mlx)
                self.assertNotIn(
                    "vntts.speech.backends.chatterbox.mlx_worker",
                    _worker_bootstrap("pocket-tts"),
                )

    def test_assignment_and_narrator_references_reach_prime_and_render(self):
        first, second = self.references()
        hero = CharacterVoice(
            "Hero",
            "hero",
            aliases=("Alias",),
            references=(first,),
            reference_root=self.root,
        )
        other = CharacterVoice(
            "Other", "other", references=(second,), reference_root=self.root
        )
        registry = CharacterVoiceRegistry((hero, other))
        backend, process = self.backend(registry)
        self.assertTrue(backend.prime("Alias"))
        self.assertEqual(process.commands[-1]["chatterbox_reference"], str(first))
        backend.render(self.request("Alias")).collect()
        self.assertEqual(process.commands[-1]["chatterbox_reference"], str(first))
        registry.set_assignment("Alias", "character:other")
        backend.render(self.request("Alias")).collect()
        self.assertEqual(process.commands[-1]["chatterbox_reference"], str(second))
        backend.set_narrator_voice(other)
        backend.prime("Narrator")
        self.assertEqual(process.commands[-1]["chatterbox_reference"], str(second))
        backend.set_narrator_voice(None)
        backend.prime("Narrator")
        self.assertIsNone(process.commands[-1]["chatterbox_reference"])

    def test_worker_and_audio_cache_share_the_current_reference(self):
        first, second = self.references()
        backend, process = self.backend(
            CharacterVoiceRegistry([CharacterVoice("Hero", "hero", first)])
        )
        request = self.request("Hero")
        with patch(
            "vntts.speech.worker.client._registry_snapshot", side_effect=AssertionError
        ):
            backend.warm_up()
            self.assertIsNone(process.commands[-1]["chatterbox_reference_identity"])
            backend.prime("Hero")
            original = process.commands[-1]["chatterbox_reference_identity"]
            self.assertIsNotNone(original)
            backend.render(request).collect()
        self.assertEqual(
            process.commands[-1]["chatterbox_reference_identity"], original
        )

        stamp = first.stat()
        first.write_bytes(second.read_bytes())
        os.utime(first, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        with (
            patch("vntts.content_revision.reusable_file_signature", return_value=None),
            patch("vntts.speech.cache.file_sha256", wraps=file_sha256) as reads,
        ):
            result = backend.render(request).collect()
            reads.assert_called_once()
        self.assertEqual(result.diagnostics.cache_source, "fresh-generation")
        self.assertNotEqual(
            process.commands[-1]["chatterbox_reference_identity"], original
        )
        self.assertEqual(
            backend.render(request).collect().diagnostics.cache_source, "memory-cache"
        )

    def test_identity_tracks_content_and_assignment_and_excludes_legacy_model(self):
        first, second = self.references()
        hero = CharacterVoice("Hero", "hero", aliases=("Alias",), references=(first,))
        other = CharacterVoice("Other", "other", references=(second,))
        registry = CharacterVoiceRegistry((hero, other))
        backend, process = self.backend(registry)
        original = backend.synthesis_key(self.request("Hero"))
        self.assertEqual(original, backend.synthesis_key(self.request("Alias")))
        registry.set_assignment("Alias", "character:other")
        self.assertNotEqual(original, backend.synthesis_key(self.request("Alias")))
        stat = first.stat()
        first.write_bytes(b"third-reference")
        os.utime(first, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertNotEqual(original, backend.synthesis_key(self.request("Hero")))
        self.assertEqual(process.commands, [])
        cache = backend._mlx_cache
        legacy = SpeechCacheKeyFactory(
            cache.disk,
            backend="chatterbox-nano",
            model=object.__new__(ChatterboxNanoVoiceRouterBackend),
            sample_rate=24000,
        )
        self.assertEqual(cache.keys.model, MODEL_IDENTITY)
        legacy_key = legacy.key(
            voice_key="builtin", source_identity="default", text="A line.", speed=1.0
        )
        self.assertNotEqual(legacy_key, backend.synthesis_key(self.request()))
        cache.disk.put(legacy_key, np.full(4, -0.5, dtype=np.float32))
        rendered = backend.render(self.request()).collect()
        self.assertEqual(rendered.diagnostics.cache_source, "fresh-generation")
        np.testing.assert_allclose(rendered.pcm, 0.1)

    def test_production_protocol_populates_memory_and_disk_and_honors_cache_policy(
        self,
    ):
        backend, process = self.backend()
        initial = backend.render(self.request()).collect()
        self.assertEqual(initial.diagnostics.chunk_count, 2)
        self.assertEqual(initial.diagnostics.cache_source, "fresh-generation")
        memory = backend.render(self.request()).collect()
        self.assertEqual(memory.diagnostics.cache_source, "memory-cache")
        np.testing.assert_array_equal(initial.pcm, memory.pcm)
        backend._mlx_cache.memory.clear()
        persisted = backend.render(self.request()).collect()
        self.assertEqual(persisted.diagnostics.cache_source, "persistent-cache")
        np.testing.assert_allclose(initial.pcm, persisted.pcm, atol=1e-4)
        self.assertEqual(process.render_count, 1)
        refreshed = backend.render(
            self.request(cache_policy=SynthesisCachePolicy.REFRESH)
        ).collect()
        np.testing.assert_allclose(refreshed.pcm, 0.2)
        bypassed = backend.render(
            self.request(cache_policy=SynthesisCachePolicy.BYPASS)
        ).collect()
        np.testing.assert_allclose(bypassed.pcm, 0.3)
        saved = backend.render(self.request()).collect()
        np.testing.assert_array_equal(refreshed.pcm, saved.pcm)
        self.assertEqual(process.render_count, 3)

    def test_cancel_and_early_close_drain_old_chunks_and_retain_process(self):
        for mode in ("cancel", "close", "stop"):
            with self.subTest(mode=mode):
                backend, process = self.backend()
                process.delay_terminal = True
                cancellation = Event()
                stream = backend.render(
                    self.request(
                        cancellation=cancellation,
                        cache_policy=SynthesisCachePolicy.BYPASS,
                    )
                )
                self.assertEqual(next(stream).index, 0)
                if mode == "close":
                    stream.close()
                else:
                    if mode == "stop":
                        self.assertTrue(backend.stop())
                    else:
                        cancellation.set()
                    self.assertEqual(list(stream), [])
                    self.assertIs(
                        stream.result.completion, SynthesisCompletion.CANCELLED
                    )
                self.assertIs(backend.process, process)
                self.assertIsNone(process.returncode)
                self.assertTrue(backend._messages.empty())
                self.assertTrue(
                    any(command["type"] == "cancel" for command in process.commands)
                )
                reused = backend.render(
                    self.request(cache_policy=SynthesisCachePolicy.BYPASS)
                ).collect()
                np.testing.assert_allclose(reused.pcm, 0.2)
                self.assertIs(reused.completion, SynthesisCompletion.COMPLETE)
                self.assertIs(backend.process, process)

    def test_seed_reaches_worker_and_separates_cached_waveforms(self):
        backend, process = self.backend()
        seeded = self.request(seed=23)
        key = backend.synthesis_key(seeded)
        self.assertEqual(key, backend.synthesis_key(self.request(seed=23)))
        self.assertNotEqual(key, backend.synthesis_key(self.request(seed=24)))
        self.assertNotEqual(key, backend.synthesis_key(self.request()))
        rendered = backend.render(seeded).collect()
        self.assertEqual(process.commands[-1]["seed"], 23)
        self.assertEqual(rendered.diagnostics.seed, 23)
        np.testing.assert_array_equal(
            rendered.pcm, backend.render(seeded).collect().pcm
        )
        self.assertEqual(process.render_count, 1)
        different = backend.render(self.request(seed=24)).collect()
        self.assertEqual(different.diagnostics.seed, 24)
        self.assertEqual(process.render_count, 2)

    def test_synthesize_uses_the_backend_default_profile(self):
        backend, process = self.backend()
        np.testing.assert_allclose(backend.synthesize("Narrator", "A line."), 0.1)
        self.assertEqual(process.commands[-1]["generation_profile"], "default")

    def test_bundled_preview_identity_separates_mlx_from_legacy_runtime(self):
        from vntts.pregeneration.playback.audition import preview_identity
        from vntts.speech.voice_candidate import VoiceCandidate

        candidate = VoiceCandidate("character:hero", "Hero", "hero", ("a" * 64,))

        def identity():
            return preview_identity(
                candidate,
                "A line.",
                backend="chatterbox-nano",
                model=None,
                language="en",
                profile="default",
            )

        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "vntts.speech.runtime.paths.source_runtime_project", return_value=None
            ),
        ):
            with patch(
                "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=False
            ):
                legacy = identity()
            with patch(
                "vntts.speech.runtime.platform.uses_chatterbox_mlx", return_value=True
            ):
                mlx = identity()
                self.assertNotEqual(mlx, legacy)
                self.assertEqual(identity(), mlx)
                with patch(
                    "vntts.speech.backends.chatterbox.mlx_host.MODEL_IDENTITY",
                    MODEL_IDENTITY + ":changed",
                ):
                    self.assertNotEqual(identity(), mlx)

    def test_voice_plan_controls_normalize_saved_profiles_for_chatterbox(self):
        settings = AppSettings(speech_backend="chatterbox-nano", tts_profile="stable")
        controls = _synthesis_controls(settings)
        self.assertEqual(controls["profile"], "default")
        offline = resolve_pregeneration_settings(
            AppSettings(
                speech_backend="pocket-tts",
                offline_speech_backend="chatterbox-nano",
                offline_tts_profile="stable",
            )
        )
        self.assertEqual(offline.speech_backend, "chatterbox-nano")
        self.assertEqual(offline.tts_profile, "default")


if __name__ == "__main__":
    unittest.main()
