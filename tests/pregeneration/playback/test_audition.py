import builtins
import errno
import io
import json
import os
import shutil
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import numpy as np
import soundfile as sf
from vntts_artifacts.audio import write_pcm16_wav

import vntts.pregeneration.playback.audition as audition_module
from tests.pregeneration.job_fixtures import (
    FakeBackend,
    ambiguous_fixture,
    clean_wav_bytes,
)
from tests.story_fixtures import write_content
from tests.voice_manifest_fixtures import write_manifest
from vntts.audio.store import SharedAudioStore
from vntts.document_identity import sha256_file
from vntts.game_narrator import narrator_preview_plan
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore
from vntts.pregeneration.playback.audition import (
    VoiceAuditionCancelled,
    VoiceAuditionError,
    VoiceAuditionIncomplete,
    VoiceAuditionPreviewService,
    VoiceAuditionReference,
    _staging_path,
    _validate_request,
    preview_identity,
)
from vntts.reading.content.story_index import inspect_story_index
from vntts.settings import AppSettings
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.errors import TTSSynthesisError
from vntts.speech.synthesis import (
    SynthesisCachePolicy,
    SynthesisCompletion,
)
from vntts.speech.voice_candidate import VoiceCandidate
from vntts.support import PerformanceLog
from vntts.voices import resolve_required_voice_reference


class VoiceAuditionPreviewServiceTest(unittest.TestCase):
    def test_startup_performance_records_cancellation_and_the_safe_failure_cause(self):
        for cancelled in (False, True):
            with self.subTest(cancelled=cancelled), TemporaryDirectory() as directory:
                cancellation = Event()
                performance = PerformanceLog()

                def start(*_args, **_kwargs):
                    if cancelled:
                        cancellation.set()
                    raise ModuleNotFoundError(
                        "private dialogue /tmp/private.wav token=private-response",
                        name="required_runtime",
                    )

                service = VoiceAuditionPreviewService(directory, backend_factory=start)
                self.addCleanup(service.close)
                with (
                    patch("vntts.support.performance_log", performance),
                    self.assertRaises(
                        VoiceAuditionCancelled if cancelled else VoiceAuditionError
                    ),
                ):
                    service.warmup(
                        AppSettings(speech_backend="moss-tts"),
                        cancel_event=cancellation,
                    )
                event = performance.report()["events"][0]
                self.assertEqual(
                    event["operation"], "pregeneration-audition-model-startup"
                )
                self.assertEqual(
                    event["outcome"], "cancelled" if cancelled else "failed"
                )
                self.assertNotIn("private-response", event["reason"])
                if not cancelled:
                    self.assertEqual(
                        event["reason"],
                        "ModuleNotFoundError: Python import failed: required_runtime",
                    )

    def test_uncached_preview_never_installs_a_missing_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _ = ambiguous_fixture(root)
            factory = Mock(side_effect=OSError("local model unavailable"))
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            with self.assertRaises(VoiceAuditionError):
                service.generate(plan, group, group.candidates[0].source_id)
            self.assertFalse(factory.call_args.kwargs["allow_download"])

    def test_preview_reuses_the_existing_story_audio_store_object(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            story_wav = root / "paid-story.wav"
            write_pcm16_wav(story_wav, np.full(1600, 0.1, dtype=np.float32), 16000)
            store = SharedAudioStore(root / "jobs/audio-store")
            canonical = store.put("story-synthesis-key", story_wav)
            original = canonical.read_bytes()
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            self.addCleanup(service.close)
            preview = service.generate(plan, group, group.candidates[0].source_id)
            self.assertTrue(preview.path.samefile(canonical))
            self.assertEqual(preview.path.read_bytes(), original)
            self.assertTrue(store.get("story-synthesis-key").samefile(preview.path))
            self.assertEqual(len(tuple((store.directory / "objects").glob("*.wav"))), 1)
            self.assertFalse((service.root / "audio-store").exists())

    def test_distinct_preview_identities_share_identical_wav_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            first = service.generate(plan, group, group.candidates[0].source_id)
            second = service.generate(
                plan,
                group,
                group.candidates[0].source_id,
                text="A distinct preview phrase.",
            )
            self.assertNotEqual(first.identity, second.identity)
            self.assertNotEqual(first.text, second.text)
            self.assertEqual(first.audio_sha256, second.audio_sha256)
            self.assertTrue(first.path.samefile(second.path))
            self.assertEqual(
                len(tuple((root / "jobs/audio-store/objects").glob("*.wav"))), 1
            )
            for preview in (first, second):
                sidecar = json.loads(preview.path.with_suffix(".json").read_text())
                self.assertEqual(sidecar["identity"], preview.identity)
                self.assertEqual(sidecar["audio_sha256"], preview.audio_sha256)
            self.assertEqual(len(backend.requests), 2)

    def test_restart_adopts_existing_independent_previews_without_rendering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            previews = [
                service.generate(plan, group, group.candidates[0].source_id, text=text)
                for text in (None, "A distinct preview phrase.")
            ]
            service.close()
            sidecars = {}
            for preview in previews:
                payload = preview.path.read_bytes()
                preview.path.unlink()
                preview.path.write_bytes(payload)
                sidecar = preview.path.with_suffix(".json")
                sidecars[sidecar] = sidecar.read_bytes()
            shutil.rmtree(root / "jobs/audio-store")
            self.assertFalse(previews[0].path.samefile(previews[1].path))
            restarted = VoiceAuditionPreviewService(
                service.root,
                backend_factory=Mock(
                    side_effect=AssertionError("rendered existing preview")
                ),
            )
            self.addCleanup(restarted.close)
            first = restarted.lookup(plan, group, previews[0].candidate_source_id)
            second = restarted.generate(
                plan, group, previews[1].candidate_source_id, text=previews[1].text
            )
            self.assertTrue(first.reused)
            self.assertTrue(second.reused)
            self.assertTrue(first.path.samefile(second.path))
            self.assertEqual(first.audio_sha256, previews[0].audio_sha256)
            self.assertEqual(second.audio_sha256, previews[1].audio_sha256)
            for sidecar, payload in sidecars.items():
                self.assertEqual(sidecar.read_bytes(), payload)

    def test_cached_preview_link_failure_preserves_audio_and_request_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            preview = service.generate(plan, group, group.candidates[0].source_id)
            payload = preview.path.read_bytes()
            preview.path.unlink()
            preview.path.write_bytes(payload)
            sidecar = preview.path.with_suffix(".json")
            metadata = sidecar.read_bytes()
            with patch(
                "vntts.audio.store.os.link",
                side_effect=OSError(errno.EXDEV, "cross-device link"),
            ):
                with self.assertRaisesRegex(OSError, "same filesystem"):
                    service.lookup(plan, group, preview.candidate_source_id)
            self.assertEqual(preview.path.read_bytes(), payload)
            self.assertEqual(sidecar.read_bytes(), metadata)
            self.assertEqual(len(backend.requests), 1)

    def test_recorded_narrator_preview_uses_selected_voice_on_a_warm_backend(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = write_manifest(root, rhiannon=clean_wav_bytes())
            donor = root / "references" / "centurion.wav"
            donor.write_bytes(clean_wav_bytes(amplitude=0.2))
            document = json.loads(manifest.read_text())
            document["voices"][0]["character"] = "Narrator"
            manifest.write_text(json.dumps(document))
            settings = AppSettings(speech_backend="moss-tts")
            backend = FakeBackend("moss-tts")
            recordings = []

            def start(_name, registry, _cache_root, **_options):
                backend.registry = registry
                return backend

            def record_source():
                reference = resolve_required_voice_reference(
                    backend.registry,
                    backend.requests[-1].voice,
                    None,
                    backend_name="MOSS-TTS",
                    missing_message="No narrator fallback",
                )
                recordings.append(reference.source)

            backend.on_render = record_source
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=start
            )
            self.addCleanup(service.close)
            for name in ("centurion", "narrator", "centurion"):
                source = f"character:{name}"
                plan = narrator_preview_plan(settings, manifest, source, "A phrase.")
                service.generate(
                    plan, plan.groups[0], source, text=f"Phrase {len(recordings)}."
                )
            self.assertEqual(
                recordings,
                [
                    donor.resolve(),
                    (root / "references/rhiannon.wav").resolve(),
                    donor.resolve(),
                ],
            )
            self.assertEqual(backend.shutdown_count, 0)

    def test_qwen_empty_transcript_clears_manifest_conditioning_and_cache_identity(
        self,
    ):
        from vntts.game_narrator import narrator_preview_plan

        with TemporaryDirectory() as directory:
            root = Path(directory)
            _plan, _group, manifest = ambiguous_fixture(root)
            document = json.loads(manifest.read_text())
            for voice in document["voices"]:
                voice["vntts.reference_transcript"] = "Existing reference words."
            manifest.write_text(json.dumps(document))
            settings = AppSettings(speech_backend="qwen-tts")
            inherited = narrator_preview_plan(
                settings, manifest, "character:rhiannon", "A comparison phrase."
            )
            cleared = narrator_preview_plan(
                settings,
                manifest,
                "character:rhiannon",
                "A comparison phrase.",
                reference_transcript="",
            )
            self.assertEqual(
                inherited.groups[0].candidates[0].reference_transcript,
                "Existing reference words.",
            )
            self.assertEqual(cleared.groups[0].candidates[0].reference_transcript, "")
            backend = FakeBackend("qwen-tts")
            conditioning = []

            def factory(_name, registry, _cache_root, **_options):
                backend.registry = registry
                return backend

            backend.on_render = lambda: conditioning.append(
                backend.registry.resolve("Rhiannon").reference_transcript
            )
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            first = service.generate(
                inherited, inherited.groups[0], "character:rhiannon"
            )
            second = service.generate(cleared, cleared.groups[0], "character:rhiannon")
            self.assertNotEqual(first.identity, second.identity)
            self.assertEqual(conditioning, ["Existing reference words.", ""])

    def test_warm_preview_reuses_registry_and_captured_checksum_preflight(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            # Exercise the audition service's own cache for a restored plan.
            plan = replace(plan, catalog=None)
            source = group.candidates[0].source_id
            backend = FakeBackend("moss-tts")
            writer = VoiceAuditionPreviewService(
                root / "previews", backend_factory=lambda *_args, **_kwargs: backend
            )
            writer.generate(plan, group, source)
            writer.close()
            service = VoiceAuditionPreviewService(root / "previews")
            self.addCleanup(service.close)
            with (
                patch.object(
                    audition_module.CharacterVoiceRegistry,
                    "from_document",
                    wraps=audition_module.CharacterVoiceRegistry.from_document,
                ) as parse,
                patch.object(
                    audition_module,
                    "read_voice_reference_bytes",
                    wraps=audition_module.read_voice_reference_bytes,
                ) as read,
                patch.object(
                    audition_module,
                    "analyze_reference_bytes",
                    wraps=audition_module.analyze_reference_bytes,
                ) as preflight,
            ):
                first = service.lookup(plan, group, source)
                self.assertEqual(service.lookup(plan, group, source), first)
                parse.assert_called_once()
                preflight.assert_called_once()
                self.assertEqual(read.call_count, 2)
            reference = manifest.parent / "references" / "rhiannon.wav"
            original_stat = reference.stat()
            payload = bytearray(reference.read_bytes())
            payload[-1] ^= 1
            reference.write_bytes(payload)
            os.utime(
                reference, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns)
            )
            with self.assertRaisesRegex(VoiceAuditionError, "changed after planning"):
                service.lookup(plan, group, source)

    def test_cached_generate_rejects_mutation_and_cancel_during_admission(self):
        for action in ("reference", "manifest", "cancel"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                plan, group, manifest = ambiguous_fixture(root)
                backend = FakeBackend("moss-tts")
                service = VoiceAuditionPreviewService(
                    root / "previews", backend_factory=lambda *_args, **_kwargs: backend
                )
                self.addCleanup(service.close)
                source = group.candidates[0].source_id
                service.generate(plan, group, source)
                cancel = Event()
                cached = audition_module._cached_preview_for_request

                def changed(*args, **kwargs):
                    result = cached(*args, **kwargs)
                    if action == "cancel":
                        cancel.set()
                    elif action == "manifest":
                        manifest.write_bytes(manifest.read_bytes() + b" ")
                    else:
                        reference = manifest.parent / "references" / "rhiannon.wav"
                        reference.write_bytes(b"changed reference")
                    return result

                with patch.object(
                    audition_module, "_cached_preview_for_request", side_effect=changed
                ):
                    error = (
                        VoiceAuditionCancelled
                        if action == "cancel"
                        else VoiceAuditionError
                    )
                    with self.assertRaises(error):
                        service.generate(plan, group, source, cancel_event=cancel)
                self.assertEqual(len(backend.requests), 1)

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=False,
    )
    def test_warmup_reuses_the_same_backend_for_real_preview(self, _native):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _ = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            factory = Mock(return_value=backend)
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            settings = AppSettings(
                speech_backend="moss-tts",
                tts_profile="stable",
                xtts_terms_accepted=True,
            )
            with patch.object(pocket_model, "pocket_model_ready") as pocket_ready:
                service.warmup(settings, cancel_event=Event())
                self.assertFalse(factory.call_args.kwargs["allow_download"])
                self.assertEqual(
                    factory.call_args.kwargs["moss_streaming_interval"], 1.0
                )
                self.assertEqual(backend.requests, [])
                for cloning in (False, True):
                    self.assertTrue(
                        service.can_prefetch(
                            replace(plan, pocket_voice_cloning=cloning)
                        )
                    )
                service.generate(plan, group, group.candidates[0].source_id)
                pocket_ready.assert_not_called()
            factory.assert_called_once()
            self.assertEqual(len(backend.requests), 1)

    def test_pocket_warmup_and_immediate_preview_share_one_offline_backend(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = VoiceCandidate("preset:alba", "alba", "alba", ())
            group = replace(group, candidates=(candidate,))
            plan = replace(
                plan,
                voice_manifest=None,
                voice_manifest_sha256=None,
                synthesis_backend="pocket-tts",
                synthesis_model=None,
                synthesis_profile="default",
                pocket_voice_cloning=False,
                xtts_terms_accepted=True,
                groups=(group,),
            )
            backend = FakeBackend("pocket-tts")
            started, release = Event(), Event()

            def load(*_args, **options):
                self.assertFalse(options["allow_download"])
                self.assertNotIn("moss_streaming_interval", options)
                started.set()
                self.assertTrue(release.wait(5))
                return backend

            factory = Mock(side_effect=load)
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            settings = AppSettings(
                speech_backend="pocket-tts",
                tts_profile="stable",
                xtts_terms_accepted=True,
            )
            with (
                patch.object(pocket_model, "pocket_model_ready", return_value=True),
                patch.object(
                    pocket_model,
                    "pocket_public_assets_status",
                    return_value=SimpleNamespace(ready=True),
                ),
                ThreadPoolExecutor(max_workers=2) as pool,
            ):
                warmup = pool.submit(service.warmup, settings, cancel_event=Event())
                try:
                    self.assertTrue(started.wait(5))
                    preview = pool.submit(
                        service.generate, plan, group, candidate.source_id
                    )
                    self.assertEqual(backend.requests, [])
                    self.assertFalse(tuple(service.root.glob("*.wav")))
                finally:
                    release.set()
                warmup.result(timeout=5)
                self.assertFalse(preview.result(timeout=5).reused)
                self.assertTrue(service.can_prefetch(plan))
                with patch(
                    "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                    return_value=True,
                ):
                    service.warmup(settings, cancel_event=Event())
            factory.assert_called_once()
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(
                backend.registry.resolve_source(candidate.source_id).speaker, "alba"
            )

    def test_voices_warmup_keeps_story_model_until_a_different_preview_is_requested(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _ = ambiguous_fixture(root)
            fish = FakeBackend("fish-s2-pro")
            pocket = FakeBackend("pocket-tts")
            factory = Mock(side_effect=[fish, pocket])
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            story = replace(plan, synthesis_backend="fish-s2-pro")
            service.generate(story, group, group.candidates[0].source_id)
            with (
                patch.object(pocket_model, "pocket_model_ready", return_value=False),
                patch.object(
                    pocket_model,
                    "pocket_public_assets_status",
                    return_value=SimpleNamespace(ready=True),
                ),
            ):
                settings = AppSettings(speech_backend="pocket-tts")
                service.warmup(settings, cancel_event=Event())
                self.assertIs(service.backend, fish)
                self.assertEqual(fish.shutdown_count, 0)
                factory.assert_called_once()

                live = narrator_preview_plan(settings, None, "preset:alba", "Hello.")
                service.generate(live, live.groups[0], "preset:alba")
            self.assertIs(service.backend, pocket)
            self.assertEqual(fish.shutdown_count, 1)

    def test_pocket_warmup_skips_missing_assets_without_starting_backend(self):
        factory = Mock()
        service = VoiceAuditionPreviewService(backend_factory=factory)
        self.addCleanup(service.close)
        with patch.object(
            pocket_model,
            "pocket_public_assets_status",
            return_value=SimpleNamespace(ready=False),
        ):
            service.warmup(
                AppSettings(speech_backend="pocket-tts"), cancel_event=Event()
            )
        factory.assert_not_called()
        self.assertIsNone(service.backend)

    def test_close_cancels_in_progress_warmup_and_releases_its_backend(self):
        started = Event()
        backend = FakeBackend("moss-tts")

        def load(*_args, **options):
            started.set()
            tick = Event()
            for _attempt in range(500):
                if options["startup_cancellation"].is_set():
                    break
                tick.wait(0.01)
            else:
                self.fail("Warmup did not receive shutdown cancellation")
            return backend

        service = VoiceAuditionPreviewService(backend_factory=load)
        self.addCleanup(service.close)
        with ThreadPoolExecutor(max_workers=2) as pool:
            warmup = pool.submit(
                service.warmup,
                AppSettings(speech_backend="moss-tts"),
                cancel_event=Event(),
            )
            self.assertTrue(started.wait(5))
            closed = pool.submit(service.close)
            with self.assertRaises(VoiceAuditionCancelled):
                warmup.result(timeout=5)
            closed.result(timeout=5)
        self.assertIsNone(service.backend)
        self.assertEqual(backend.shutdown_count, 1)

    def test_cancelled_warmup_does_not_publish_backend(self):
        cancel = Event()
        backend = FakeBackend("moss-tts")

        def factory(*_args, **_kwargs):
            cancel.set()
            return backend

        service = VoiceAuditionPreviewService(backend_factory=factory)
        self.addCleanup(service.close)
        with self.assertRaises(VoiceAuditionCancelled):
            service.warmup(AppSettings(speech_backend="moss-tts"), cancel_event=cancel)
        self.assertIsNone(service.backend)
        self.assertEqual(backend.shutdown_count, 1)

    def test_before_render_checkpoint_keeps_loaded_model_without_rendering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _ = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            factory = Mock(return_value=backend)
            service = VoiceAuditionPreviewService(
                root / "previews", backend_factory=factory
            )
            self.addCleanup(service.close)
            source = group.candidates[0].source_id

            def checkpoint():
                self.assertIs(service.backend, backend)
                raise VoiceAuditionCancelled("Relinquished preview render")

            with self.assertRaisesRegex(VoiceAuditionCancelled, "Relinquished"):
                service.generate(plan, group, source, before_render=checkpoint)
            self.assertEqual(backend.requests, [])
            self.assertTrue(service.can_prefetch(plan))
            service.generate(plan, group, source)
            factory.assert_called_once()
            self.assertEqual(len(backend.requests), 1)

    def test_new_preparation_reloads_an_explicitly_unloaded_native_lease(self):
        backend = FakeBackend("moss-tts")
        backend.runtime_status = "ready"
        replacement = FakeBackend("moss-tts")
        factory = Mock(side_effect=(backend, replacement))
        service = VoiceAuditionPreviewService(backend_factory=factory)
        self.addCleanup(service.close)
        settings = AppSettings(speech_backend="moss-tts")
        with patch(
            "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
            return_value=True,
        ):
            service.warmup(settings, cancel_event=Event())
            service.warmup(settings, cancel_event=Event())
            factory.assert_called_once()
            backend.runtime_status = None
            service.warmup(settings, cancel_event=Event())
        self.assertIs(service.backend, replacement)
        self.assertEqual(factory.call_count, 2)

    def test_local_moss_identity_keeps_snapshot_without_importing_huggingface(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "local-model"
            model.mkdir()
            candidate = VoiceCandidate("preset:alba", "alba", "alba", ())
            original_import = builtins.__import__

            def reject_huggingface(name, *args, **kwargs):
                if name == "huggingface_hub":
                    raise AssertionError("Local models must not import Hugging Face")
                return original_import(name, *args, **kwargs)

            def identity():
                return preview_identity(
                    candidate,
                    "Preview text.",
                    backend="moss-tts",
                    model=str(model),
                    language="en",
                    profile="stable",
                )

            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.source_runtime_project",
                    return_value=None,
                ),
                patch(
                    "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                    return_value=False,
                ),
                patch("builtins.__import__", side_effect=reject_huggingface),
            ):
                missing_snapshot = identity()
                config = model / "config.json"
                config.write_bytes(b'{"model_type":"moss_tts"}')
                first = identity()
                self.assertNotEqual(first, missing_snapshot)
                self.assertEqual(identity(), first)
                config.write_bytes(b'{"model_type":"moss_tts","revision":2}')
                self.assertNotEqual(identity(), first)

    def test_remote_moss_identity_resolves_and_hashes_cached_snapshot(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_bytes(b'{"model_type":"moss_tts"}')
            resolver = Mock(return_value=None)
            candidate = VoiceCandidate("preset:alba", "alba", "alba", ())

            def identity():
                return preview_identity(
                    candidate,
                    "Preview text.",
                    backend="moss-tts",
                    model="OpenMOSS/test-model",
                    language="en",
                    profile="stable",
                )

            with (
                patch.dict(os.environ, {}, clear=True),
                patch(
                    "vntts.speech.runtime.paths.source_runtime_project",
                    return_value=None,
                ),
                patch(
                    "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                    return_value=False,
                ),
                patch.dict(
                    "sys.modules",
                    {
                        "huggingface_hub": SimpleNamespace(
                            try_to_load_from_cache=resolver
                        )
                    },
                ),
            ):
                missing_snapshot = identity()
                resolver.return_value = str(config)
                self.assertNotEqual(identity(), missing_snapshot)
                resolver.assert_any_call("OpenMOSS/test-model", "config.json")

    def test_request_prefers_inventory_and_retains_narrator_fallback(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            candidate = group.candidates[0]
            inventoried = replace(candidate, recommendation="Reviewed inventory")
            narrator = VoiceCandidate("preset:alba", "alba", "alba", ())
            group = replace(
                group,
                candidates=(candidate, candidate),
                candidate_inventory=(inventoried,),
                narrator_candidate=narrator,
            )
            plan = replace(plan, groups=(group,))
            self.assertIs(
                _validate_request(plan, group, candidate.source_id), inventoried
            )
            self.assertIs(_validate_request(plan, group, narrator.source_id), narrator)
            for source_id in ("unavailable", [], None):
                with self.subTest(source_id=source_id):
                    with self.assertRaisesRegex(
                        VoiceAuditionError, "not uniquely available"
                    ):
                        _validate_request(plan, group, source_id)

    def test_each_preview_validation_phase_decodes_its_wav_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: backend,
            )
            self.addCleanup(service.close)
            original_inspect = audition_module._inspect_preview

            def inspect_once(source, text):
                with patch.object(wave, "open", wraps=wave.open) as open_wav:
                    quality = original_inspect(source, text)
                decoded = [
                    call for call in open_wav.call_args_list if call.args[1] == "rb"
                ]
                self.assertEqual(len(decoded), 1)
                return quality

            with patch.object(
                audition_module, "_inspect_preview", side_effect=inspect_once
            ):
                preview = service.generate(plan, group, group.candidates[0].source_id)
                cached = service.generate(plan, group, group.candidates[0].source_id)
            self.assertTrue(cached.reused)
            self.assertEqual(cached.audio_sha256, preview.audio_sha256)
            self.assertEqual(len(backend.requests), 1)

    def test_rejects_changed_audio_between_preview_validation_phases(self):
        for cached in (False, True):
            with self.subTest(cached=cached), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                backend = FakeBackend("moss-tts")
                service = VoiceAuditionPreviewService(
                    root / "auditions",
                    backend_factory=lambda *_args, **_kwargs: backend,
                )
                self.addCleanup(service.close)
                if cached:
                    service.generate(plan, group, group.candidates[0].source_id)
                import vntts.pregeneration.playback.audition as audition

                original_inspect = audition._inspect_preview

                def replace_before_inspection(source, text):
                    if isinstance(source, io.BytesIO):
                        target = next(
                            path
                            for path in service.root.glob("*.wav")
                            if not path.name.startswith(".")
                        )
                        target.write_bytes(clean_wav_bytes(amplitude=0.2, seconds=0.2))
                    return original_inspect(source, text)

                with patch.object(
                    audition, "_inspect_preview", side_effect=replace_before_inspection
                ):
                    with self.assertRaisesRegex(VoiceAuditionError, "changed while"):
                        service.generate(plan, group, group.candidates[0].source_id)
                self.assertEqual(len(backend.requests), 1)
                self.assertEqual(len(tuple(service.root.glob("*.wav"))), 1)

    def test_transient_cached_replacement_cannot_mix_metadata_and_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            first = service.generate(plan, group, group.candidates[0].source_id)
            payload = first.path.read_bytes()
            original_inspect = audition_module._inspect_preview

            def temporary_replacement(source, text):
                first.path.write_bytes(clean_wav_bytes(amplitude=0.2, seconds=0.2))
                try:
                    return original_inspect(source, text)
                finally:
                    first.path.write_bytes(payload)

            with patch.object(
                audition_module, "_inspect_preview", side_effect=temporary_replacement
            ):
                cached = service.generate(plan, group, group.candidates[0].source_id)
            self.assertTrue(cached.reused)
            self.assertEqual(cached.audio_sha256, first.audio_sha256)
            self.assertEqual(cached.sample_rate, first.sample_rate)
            self.assertEqual(cached.duration_seconds, first.duration_seconds)
            self.assertEqual(first.path.read_bytes(), payload)
            self.assertEqual(len(backend.requests), 1)

    def test_legacy_preview_rejects_replacement_after_inspection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            first = service.generate(plan, group, group.candidates[0].source_id)
            sidecar = first.path.with_suffix(".json")
            sidecar.unlink()
            original_inspect = audition_module._inspect_preview

            def replace_after_decode(source, text):
                quality = original_inspect(source, text)
                first.path.write_bytes(clean_wav_bytes(amplitude=0.2, seconds=0.2))
                return quality

            with patch.object(
                audition_module, "_inspect_preview", side_effect=replace_after_decode
            ):
                with self.assertRaisesRegex(VoiceAuditionError, "changed while"):
                    service.generate(plan, group, group.candidates[0].source_id)
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(tuple(service.root.glob("*.wav")), (first.path,))
            self.assertFalse(sidecar.exists())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_preview_target_hashes_reject_fifo_swaps_and_cache_recovers(self):
        for phase in ("metadata", "post-inspection"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                backend = FakeBackend("moss-tts")
                service = VoiceAuditionPreviewService(
                    root / "auditions",
                    backend_factory=lambda *_args, **_kwargs: backend,
                )
                self.addCleanup(service.close)
                first = service.generate(plan, group, group.candidates[0].source_id)
                payload = first.path.read_bytes()
                native_open = os.open
                descriptors = []
                target_opens = 0

                def swap_on_target_hash(candidate, flags, mode=0o777, *, dir_fd=None):
                    nonlocal target_opens
                    if Path(candidate) == first.path:
                        target_opens += 1
                        if target_opens == (1 if phase == "metadata" else 3):
                            self.assertTrue(flags & os.O_NONBLOCK)
                            first.path.unlink()
                            os.mkfifo(first.path)
                    descriptor = native_open(candidate, flags, mode, dir_fd=dir_fd)
                    descriptors.append(descriptor)
                    return descriptor

                with patch(
                    "vntts.path_safety.os.open", side_effect=swap_on_target_hash
                ):
                    with self.assertRaisesRegex(VoiceAuditionError, "regular file"):
                        service.generate(plan, group, group.candidates[0].source_id)
                self.assertEqual(target_opens, 1 if phase == "metadata" else 3)
                for descriptor in descriptors:
                    with self.assertRaises(OSError):
                        os.fstat(descriptor)
                first.path.unlink()
                first.path.write_bytes(payload)
                cached = service.generate(plan, group, group.candidates[0].source_id)
                self.assertTrue(cached.reused)
                self.assertEqual(cached.audio_sha256, first.audio_sha256)
                self.assertEqual(len(backend.requests), 1)

    def test_reuses_legacy_preview_without_a_manifest(self):
        for backend_name, expected_seed in (("moss-tts", 0), ("pocket-tts", None)):
            with self.subTest(backend=backend_name), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                plan = replace(plan, synthesis_backend=backend_name)
                backend = FakeBackend(backend_name)
                service = VoiceAuditionPreviewService(
                    root / "auditions",
                    backend_factory=lambda *_args, **_kwargs: backend,
                )
                self.addCleanup(service.close)
                preview = service.generate(plan, group, group.candidates[0].source_id)
                preview.path.with_suffix(".json").unlink()
                cached = service.generate(plan, group, group.candidates[0].source_id)
                self.assertTrue(cached.reused)
                self.assertEqual(cached.seed, expected_seed)
                self.assertEqual(cached.audio_sha256, preview.audio_sha256)
                self.assertEqual(len(backend.requests), 1)

    def test_xtts_preview_uses_the_planned_language(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan = replace(
                plan,
                synthesis_backend="coqui-xtts",
                synthesis_language="ru",
                xtts_terms_accepted=True,
            )
            factory = Mock(return_value=FakeBackend("coqui-xtts"))
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            try:
                service.generate(plan, group, group.candidates[0].source_id)
            finally:
                service.close()

            self.assertEqual(factory.call_args.kwargs["language"], "ru")
            self.assertTrue(factory.call_args.kwargs["terms_accepted"])

    def test_automatic_voice_route_can_be_previewed(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, ambiguous, _manifest = ambiguous_fixture(root)
            group = replace(
                ambiguous, route="voice", resolution="known-character-voice"
            )
            plan = replace(
                plan,
                groups=tuple(
                    group if value.group_id == group.group_id else value
                    for value in plan.groups
                ),
            )
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            try:
                preview = service.generate(plan, group, group.source_id)
                self.assertTrue(preview.path.is_file())
            finally:
                service.close()

    def test_pocket_installed_capability_change_reloads_worker_without_access_flag(
        self,
    ):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan = replace(
                plan, synthesis_backend="pocket-tts", synthesis_profile="default"
            )
            created = []

            def factory(_name, _registry, _root, **options):
                backend = FakeBackend("pocket-tts")
                self.assertNotIn("allow_gated_model_access", options)
                self.assertFalse(options["allow_download"])
                created.append(backend)
                return backend

            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            try:
                source = group.candidates[0].source_id
                with patch.object(
                    pocket_model, "pocket_model_ready", return_value=False
                ):
                    service.generate(plan, group, source)
                enabled = replace(plan, pocket_voice_cloning=True)
                with patch.object(
                    pocket_model, "pocket_model_ready", return_value=True
                ):
                    service.generate(
                        enabled, group, source, text=group.alternate_sample_text
                    )
                self.assertEqual(len(created), 2)
                self.assertEqual(created[0].shutdown_count, 1)
            finally:
                service.close()

    def test_returns_only_a_checksum_verified_playable_original_anchor(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            manifest = write_manifest(root / "voices")
            reference = manifest.parent / "references" / "rhiannon.wav"
            sf.write(reference, np.tile((0.1, -0.1), 9_600), 16_000, subtype="PCM_16")
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(speech_backend="moss-tts", tts_profile="stable"),
                manifest_path=manifest,
            )
            selected = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            group = replace(
                selected,
                route="needs-audition",
                resolution="ambiguous-voice-evidence",
                anchor_source_id=selected.candidates[0].source_id,
            )
            plan = replace(
                plan,
                groups=tuple(
                    group if value.group_id == group.group_id else value
                    for value in plan.groups
                ),
            )
            service = VoiceAuditionPreviewService(root / "auditions")

            self.assertEqual(
                service.reference_audio(plan, group, group.anchor_source_id),
                VoiceAuditionReference(reference.resolve(), reference.read_bytes()),
            )
            service.close()

    def test_imported_voice_display_identity_does_not_invalidate_candidate(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            manifest = write_manifest(root / "voices")
            document = json.loads(manifest.read_text(encoding="utf-8"))
            document["voices"][0]["vntts.source_character"] = (
                "Player candidate Rhiannon 123abc"
            )
            manifest.write_text(json.dumps(document), encoding="utf-8")
            reference = manifest.parent / "references" / "rhiannon.wav"
            sf.write(reference, np.tile((0.1, -0.1), 9_600), 16_000, subtype="PCM_16")
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(speech_backend="moss-tts", tts_profile="stable"),
                manifest_path=manifest,
            )
            group = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            candidate = next(
                candidate
                for candidate in group.candidates
                if candidate.source_character == "Player candidate Rhiannon 123abc"
            )
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: backend,
            )
            try:
                self.assertEqual(
                    service.reference_audio(plan, group, candidate.source_id),
                    VoiceAuditionReference(reference.resolve(), reference.read_bytes()),
                )
                service.generate(plan, group, candidate.source_id)
                self.assertEqual(backend.requests[0].voice, "Rhiannon")
            finally:
                service.close()

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=True,
    )
    def test_generates_one_exact_preview_then_reuses_persistent_wav(self, _native):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            original_group = group
            group = replace(
                group,
                sample_text="Are you certain? We can leave before the storm arrives.",
            )
            plan = replace(
                plan,
                groups=tuple(
                    group if value is original_group else value for value in plan.groups
                ),
            )
            backend = FakeBackend("moss-tts")
            factory_calls = []
            progress = []

            def factory(name, registry, cache_root, **options):
                factory_calls.append((name, registry, cache_root, options))
                options["startup_progress"]("Loading native model...")
                backend.registry = registry
                return backend

            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            source_id = group.candidates[0].source_id
            self.assertIsNone(service.backend)
            first = service.generate(plan, group, source_id, progress=progress.append)
            self.assertIs(service.backend, backend)
            self.assertIn("Loading native model...", progress)
            service.close()
            self.assertIsNone(service.backend)
            second_service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: self.fail(
                    "A persisted preview must not restart the model"
                ),
            )
            with (
                patch(
                    "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                    return_value=True,
                ),
                patch("vntts.support.record_native_speech") as native_event,
            ):
                second = second_service.generate(plan, group, source_id)
                native_event.assert_has_calls(
                    [
                        call(
                            operation="cached-preview",
                            outcome="complete",
                            cache="preview-file",
                            reference="not-used",
                            audio_s=second.duration_seconds,
                            gen_s=None,
                            decode_s=None,
                        ),
                        call(
                            operation="preview-outcome",
                            backend="moss-tts",
                            profile="stable",
                            requested_seed=0,
                            outcome="success",
                            reason="accepted",
                            stage="cache",
                            cache_source="preview-file",
                            elapsed_ms=ANY,
                        ),
                    ]
                )
            second_service.close()

            self.assertTrue(first.path.is_file())
            pcm, sample_rate = sf.read(first.path)
            self.assertEqual(sample_rate, 16000)
            self.assertEqual(pcm.shape, (1600,))
            np.testing.assert_allclose(pcm, 0.1, atol=1 / 32768)
            self.assertFalse(first.reused)
            self.assertTrue(second.reused)
            self.assertEqual(first.audio_sha256, second.audio_sha256)
            self.assertEqual(first.text, group.sample_text)
            self.assertEqual(first.seed, 0)
            self.assertEqual(len(factory_calls), 1)
            self.assertEqual(len(backend.requests), 1)
            self.assertEqual(backend.requests[0].voice, "Rhiannon")
            self.assertEqual(backend.requests[0].text, group.sample_text)
            self.assertEqual(backend.shutdown_count, 1)

    def test_native_preview_does_not_reuse_old_sampling_caches(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kw: backend
            )
            self.addCleanup(service.close)
            source_id = group.candidates[0].source_id
            # MLX retains the pre-fix identity, previously shared with native.
            with patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                return_value=False,
            ):
                old = service.generate(plan, group, source_id)
            with patch(
                "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                return_value=True,
            ):
                with patch(
                    "vntts.speech.backends.moss.cpp_backend.NATIVE_GENERATION_CONTRACT",
                    "nonzero-seed-v1",
                ):
                    old_native = service.generate(plan, group, source_id)
                native = service.generate(plan, group, source_id)
                repeated = service.generate(plan, group, source_id)
            self.assertNotEqual(old.identity, native.identity)
            self.assertNotEqual(old_native.identity, native.identity)
            self.assertTrue(old_native.path.is_file())
            self.assertTrue(old.path.is_file())
            self.assertFalse(native.reused)
            self.assertTrue(repeated.reused)
            self.assertEqual(len(backend.requests), 3)

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=True,
    )
    def test_native_limit_retry_uses_a_fresh_seed_and_persists_it(self, _native):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts", completion=SynthesisCompletion.LIMITED)
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            source_id = group.candidates[0].source_id

            with self.assertRaises(VoiceAuditionIncomplete):
                service.generate(plan, group, source_id)
            backend.completion = SynthesisCompletion.COMPLETE
            preview = service.generate(plan, group, source_id)
            service.close()

            self.assertEqual([request.seed for request in backend.requests], [0, 2])
            self.assertEqual(
                [request.cache_policy for request in backend.requests],
                [SynthesisCachePolicy.USE, SynthesisCachePolicy.REFRESH],
            )
            self.assertEqual(preview.seed, 2)
            self.assertEqual(
                json.loads(preview.path.with_suffix(".json").read_text()),
                {
                    "audio_sha256": preview.audio_sha256,
                    "identity": preview.identity,
                    "seed": 2,
                },
            )

            restarted = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: self.fail(
                    "A saved retry must not restart the model"
                ),
            )
            self.addCleanup(restarted.close)
            cached = restarted.generate(plan, group, source_id)
            self.assertTrue(cached.reused)
            self.assertEqual(cached.seed, 2)

    def test_link_failure_keeps_committed_preview_and_restart_does_not_render(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            source_id = group.candidates[0].source_id
            with patch(
                "vntts.pregeneration.playback.audition.link_shared_audio",
                side_effect=OSError("link failed"),
            ):
                with self.assertRaisesRegex(OSError, "link failed"):
                    service.generate(plan, group, source_id)
            (target,) = (root / "auditions").glob("*.wav")
            payload = target.read_bytes()
            metadata = target.with_suffix(".json").read_bytes()
            document = json.loads(metadata)
            self.assertEqual(document["identity"], target.stem)
            self.assertEqual(document["audio_sha256"], sha256_file(target))
            self.assertEqual(len(backend.requests), 1)
            service.close()
            restarted = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: self.fail(
                    "A committed preview must not render after link failure"
                ),
            )
            self.addCleanup(restarted.close)
            cached = restarted.generate(plan, group, source_id)
            self.assertTrue(cached.reused)
            self.assertEqual(cached.seed, document["seed"])
            self.assertEqual(cached.path.read_bytes(), payload)
            self.assertEqual(cached.path.with_suffix(".json").read_bytes(), metadata)
            self.assertTrue(
                cached.path.samefile(
                    root / "jobs/audio-store/objects" / f"{cached.audio_sha256}.wav"
                )
            )
            self.assertEqual(len(backend.requests), 1)

    def test_wav_commit_failure_removes_unpublished_preview_and_sidecar(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            self.addCleanup(service.close)
            original_replace = os.replace

            def fail_wav_commit(source, destination):
                if Path(destination).suffix == ".wav":
                    raise OSError("commit failed")
                return original_replace(source, destination)

            with patch(
                "vntts.pregeneration.playback.audition.os.replace",
                side_effect=fail_wav_commit,
            ):
                with self.assertRaisesRegex(OSError, "commit failed"):
                    service.generate(plan, group, group.candidates[0].source_id)
            self.assertFalse(tuple(service.root.glob("*.wav")))
            self.assertFalse(tuple(service.root.glob("*.json")))

    def test_growing_cached_manifest_is_read_with_a_bound(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            source_id = group.candidates[0].source_id
            preview = service.generate(plan, group, source_id)
            source = io.BytesIO(b"{}" + b" " * 4096)
            read = Mock(wraps=source.read)
            source.read = read

            with (
                patch(
                    "vntts.pregeneration.playback.audition.open_regular_binary",
                    return_value=source,
                ),
                self.assertRaisesRegex(VoiceAuditionError, "manifest is too large"),
            ):
                service.generate(plan, group, source_id)
            read.assert_called_once_with(1025)
            self.assertTrue(preview.path.is_file())
            self.assertEqual(len(backend.requests), 1)

    def test_preview_manifest_write_failure_leaves_no_wav(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            self.addCleanup(service.close)

            with patch(
                "vntts.pregeneration.playback.audition._write_preview_manifest",
                side_effect=OSError("manifest failed"),
            ):
                with self.assertRaisesRegex(OSError, "manifest failed"):
                    service.generate(plan, group, group.candidates[0].source_id)

            self.assertFalse(tuple((root / "auditions").glob("*.wav")))

    def test_preview_stage_close_failure_cleans_up_before_handoff(self):
        for fail_cleanup in (False, True):
            with (
                self.subTest(fail_cleanup=fail_cleanup),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                target = root / "preview.wav"
                target.write_bytes(b"existing preview")
                primary = OSError("stage descriptor close failed")
                cleanup_error = OSError("stage unlink failed")
                cleanup_error.add_note("nested unlink note")
                original_close, original_unlink = os.close, Path.unlink
                cleanup_paths = []

                def close(descriptor):
                    original_close(descriptor)
                    raise primary

                def unlink(path, *, missing_ok=False):
                    cleanup_paths.append(path)
                    self.assertTrue(missing_ok)
                    if fail_cleanup:
                        raise cleanup_error
                    original_unlink(path, missing_ok=missing_ok)

                with (
                    patch(
                        "vntts.pregeneration.playback.audition.os.close",
                        side_effect=close,
                    ) as close_mock,
                    patch.object(Path, "unlink", autospec=True, side_effect=unlink),
                    self.assertRaises(OSError) as raised,
                ):
                    _staging_path(target)

                self.assertIs(raised.exception, primary)
                close_mock.assert_called_once()
                self.assertEqual(len(cleanup_paths), 1)
                self.assertEqual(cleanup_paths[0].parent, root)
                self.assertTrue(cleanup_paths[0].name.startswith(".preview-"))
                self.assertEqual(
                    getattr(primary, "__notes__", []),
                    [
                        "Voice preview stage acquisition cleanup failed: stage unlink failed",
                        "nested unlink note",
                    ]
                    if fail_cleanup
                    else [],
                )
                self.assertEqual(
                    len(list(root.glob(".preview-*.wav"))), int(fail_cleanup)
                )
                self.assertEqual(target.read_bytes(), b"existing preview")

    def test_preview_cleanup_failures_keep_publish_error_and_attempt_all_owners(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve()
            plan, group, _manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: FakeBackend("moss-tts"),
            )
            self.addCleanup(service.close)
            original_unlink = type(root).unlink
            cleanup_attempts = []

            def fail_audition_cleanup(path, *args, **kwargs):
                if path.parent == root / "auditions":
                    cleanup_attempts.append(path)
                    raise OSError(f"cleanup failed for {path.name}")
                return original_unlink(path, *args, **kwargs)

            with (
                patch(
                    "vntts.pregeneration.playback.audition._write_preview_manifest",
                    side_effect=OSError("manifest failed"),
                ),
                patch.object(
                    type(root / "auditions"),
                    "unlink",
                    autospec=True,
                    side_effect=fail_audition_cleanup,
                ),
            ):
                with self.assertRaisesRegex(OSError, "manifest failed") as raised:
                    service.generate(plan, group, group.candidates[0].source_id)

            self.assertEqual(len(cleanup_attempts), 3)
            self.assertGreaterEqual(
                sum("cleanup failed" in note for note in raised.exception.__notes__), 3
            )

    def test_competing_service_cannot_publish_the_same_preview(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            source_id = group.candidates[0].source_id
            first_rendering = Event()
            release_first = Event()

            def wait_during_render():
                first_rendering.set()
                self.assertTrue(release_first.wait(5))

            first_backend = FakeBackend("moss-tts", on_render=wait_during_render)
            second_backend = FakeBackend("moss-tts")
            first = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kw: first_backend
            )
            second = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kw: second_backend
            )
            self.addCleanup(first.close)
            self.addCleanup(second.close)
            with ThreadPoolExecutor(max_workers=2) as executor:
                first_result = executor.submit(first.generate, plan, group, source_id)
                self.assertTrue(first_rendering.wait(5))
                second_result = executor.submit(second.generate, plan, group, source_id)
                try:
                    with self.assertRaisesRegex(
                        VoiceAuditionError, "already being generated"
                    ):
                        second_result.result(timeout=5)
                finally:
                    release_first.set()
                preview = first_result.result(timeout=5)

            self.assertTrue(preview.path.is_file())
            self.assertEqual(second_backend.requests, [])
            self.assertTrue(second.generate(plan, group, source_id).reused)

    @patch(
        "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
        return_value=True,
    )
    def test_native_quality_failure_refreshes_the_backend_cache(self, _native):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            # Deliberately return float64 PCM from a normally float32 provider.
            backend.pcm = np.concatenate(
                (np.full(1_600, 0.1, dtype=np.float32), np.zeros(19_200))
            )
            factory = Mock(return_value=backend)
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            source_id = group.candidates[0].source_id

            with patch("vntts.support.record_native_speech") as native_event:
                with self.assertRaisesRegex(VoiceAuditionError, "silence"):
                    service.generate(plan, group, source_id)
                self.assertNotIn("moss_streaming_interval", factory.call_args.kwargs)
                rejection = next(
                    item.kwargs
                    for item in native_event.call_args_list
                    if item.kwargs.get("operation") == "preview-quality"
                    and item.kwargs.get("outcome") == "rejected"
                )
            self.assertEqual(rejection["reason"], "speech-silence")
            self.assertGreater(rejection["quality"]["silence_ratio"], 0.5)
            self.assertNotIn("text", rejection)
            self.assertNotIn("path", rejection)
            self.assertNotIn("error", rejection)
            backend.pcm = None
            preview = service.generate(plan, group, source_id)

            self.assertEqual([request.seed for request in backend.requests], [0, 2])
            self.assertEqual(
                [request.cache_policy for request in backend.requests],
                [SynthesisCachePolicy.USE, SynthesisCachePolicy.REFRESH],
            )
            self.assertEqual(preview.seed, 2)

    def test_rejects_reference_changed_after_voice_plan(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, manifest = ambiguous_fixture(root)
            reference = manifest.parent / "references" / "rhiannon.wav"
            reference.write_bytes(b"changed")
            factory_called = False

            def factory(*_arguments, **_options):
                nonlocal factory_called
                factory_called = True
                return FakeBackend("moss-tts")

            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            with self.assertRaisesRegex(VoiceAuditionError, "candidate changed"):
                service.generate(plan, group, group.candidates[0].source_id)
            service.close()

            self.assertFalse(factory_called)

    def test_custom_game_and_edited_phrases_keep_exact_text_and_separate_caches(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            source = group.candidates[0].source_id
            phrases = ("Morning, traveller.", "  Моя изменённая реплика?!  ")
            previews = []
            for phrase in phrases:
                with self.subTest(phrase=phrase):
                    self.assertFalse(
                        service.has_cached_preview(plan, group, source, text=phrase)
                    )
                    self.assertIsNone(service.lookup(plan, group, source, text=phrase))
                    preview = service.generate(plan, group, source, text=phrase)
                    self.assertEqual(preview.text, phrase)
                    self.assertTrue(
                        service.has_cached_preview(plan, group, source, text=phrase)
                    )
                    self.assertEqual(
                        service.lookup(plan, group, source, text=phrase),
                        replace(preview, reused=True),
                    )
                    self.assertEqual(
                        service.generate(plan, group, source, text=phrase),
                        replace(preview, reused=True),
                    )
                    previews.append(preview)
            self.assertNotEqual(previews[0].identity, previews[1].identity)
            self.assertEqual(
                [request.text for request in backend.requests], list(phrases)
            )

    def test_inline_cues_are_omitted_from_synthesis_and_share_dialogue_cache(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            canonical = "*whimper* ... Doris ... *gasp*"
            group = replace(group, sample_text=canonical)
            plan = replace(plan, groups=(group,))
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            source = group.candidates[0].source_id

            preview = service.generate(plan, group, source)

            self.assertEqual(preview.text, "... Doris...")
            self.assertEqual(
                [request.text for request in backend.requests], ["... Doris..."]
            )
            self.assertTrue(
                service.has_cached_preview(plan, group, source, text=canonical)
            )
            self.assertEqual(
                service.lookup(plan, group, source, text="... Doris..."),
                replace(preview, reused=True),
            )
            self.assertEqual(group.sample_text, canonical)
            self.assertEqual(plan.groups[0].sample_text, canonical)

    def test_fish_preview_converts_mixed_and_explicit_cue_only_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            plan = replace(
                plan, synthesis_backend="fish-s2-pro", synthesis_profile="stable"
            )
            backend = FakeBackend("fish-s2-pro")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            source = group.candidates[0].source_id

            for authored, rendered in (
                ("*whimper* ... Doris ... *gasp*", "[whimper] ... Doris ... [gasp]"),
                ("*panting*", "[panting]"),
            ):
                preview = service.generate(plan, group, source, text=authored)
                self.assertEqual(preview.text, rendered)
                self.assertEqual(backend.requests[-1].text, rendered)
                self.assertEqual(
                    service.lookup(plan, group, source, text=rendered),
                    replace(preview, reused=True),
                )

    def test_empty_and_non_text_preview_requests_are_rejected_before_render(self):
        with TemporaryDirectory() as directory:
            plan, group, _manifest = ambiguous_fixture(Path(directory))
            factory = Mock()
            service = VoiceAuditionPreviewService(
                Path(directory) / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            for text in ("", " \n ", 17, "*whimper*", "*gasp* *gurgle*"):
                with self.subTest(text=text):
                    for request in (
                        service.generate,
                        service.lookup,
                        service.has_cached_preview,
                    ):
                        with self.assertRaisesRegex(
                            VoiceAuditionError, "text is invalid"
                        ):
                            request(
                                plan, group, group.candidates[0].source_id, text=text
                            )
            factory.assert_not_called()

    def test_rejects_objectively_bad_reference_before_starting_model(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("story",))
            manifest = write_manifest(
                root / "voices", rhiannon=clean_wav_bytes(amplitude=1.0)
            )
            plan = VoicePlanStore(jobs).create(
                job,
                AppSettings(speech_backend="moss-tts", tts_profile="stable"),
                manifest_path=manifest,
            )
            selected = next(
                group for group in plan.groups if group.character == "Rhiannon"
            )
            group = replace(selected, route="needs-audition")
            plan = replace(
                plan,
                groups=tuple(
                    group if value.group_id == group.group_id else value
                    for value in plan.groups
                ),
            )
            factory = Mock()
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )

            with (
                patch(
                    "vntts.speech.backends.moss.cpp_installation.moss_cpp_requested",
                    return_value=True,
                ),
                patch("vntts.support.record_native_speech") as native_event,
            ):
                with self.assertRaisesRegex(VoiceAuditionError, "excessive-clipping"):
                    service.generate(plan, group, group.candidates[0].source_id)
            service.close()

            factory.assert_not_called()
            native_event.assert_called_once_with(
                operation="preview-outcome",
                backend="moss-tts",
                profile="stable",
                requested_seed=None,
                outcome="reference_preflight_failed",
                reason="reference-preflight-failed",
                stage="reference-preflight",
                cache_source=None,
                elapsed_ms=ANY,
            )

    def test_nano_rechecks_the_first_clip_after_another_engine_accepts_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            factory = Mock()
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            candidate = group.candidates[0]
            service._preflight_preview(plan, candidate, Event())
            nano = replace(plan, synthesis_backend="chatterbox-nano")

            with self.assertRaisesRegex(VoiceAuditionError, "longer than 5 seconds"):
                service.generate(nano, group, candidate.source_id)

            factory.assert_not_called()

    def test_rejects_silent_generated_preview_without_publishing_wav(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts", pcm=np.zeros(1_600, dtype=np.float32))
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: backend,
            )

            with self.assertRaisesRegex(VoiceAuditionError, "effectively silent"):
                service.generate(plan, group, group.candidates[0].source_id)
            service.close()

            self.assertFalse(tuple((root / "auditions").glob("*.wav")))

    def test_embedded_pocket_candidate_needs_no_manifest_or_seed(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = VoiceCandidate("preset:alba", "alba", "alba", ())
            group = replace(group, candidates=(candidate,))
            plan = replace(
                plan,
                voice_manifest=None,
                voice_manifest_sha256=None,
                synthesis_backend="pocket-tts",
                synthesis_model=None,
                synthesis_profile="default",
                groups=tuple(
                    group if value.group_id == group.group_id else value
                    for value in plan.groups
                ),
            )
            backend = FakeBackend("pocket-tts")

            def factory(_name, registry, _cache_root, **_options):
                self.assertEqual(registry.resolve("alba").speaker, "alba")
                return backend

            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            preview = service.generate(plan, group, candidate.source_id)
            service.close()

            self.assertIsNone(preview.seed)
            self.assertIsNone(backend.requests[0].seed)

    def test_native_backend_failure_reason_reaches_preview_caller(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            self.addCleanup(service.close)
            failure = TTSSynthesisError(
                "MOSS C++ generation failed (HTTP 500): failed generation"
            )
            with (
                patch.object(backend, "render", side_effect=failure),
                self.assertRaises(VoiceAuditionError) as raised,
            ):
                service.generate(plan, group, group.candidates[0].source_id)
            self.assertEqual(
                str(raised.exception),
                f"Unable to generate the voice preview: {failure}",
            )
            self.assertIs(raised.exception.__cause__, failure)

    def test_rejects_incomplete_provider_result_without_publishing_wav(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts", completion=SynthesisCompletion.LIMITED)
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: backend,
            )

            with self.assertRaises(VoiceAuditionIncomplete):
                service.generate(plan, group, group.candidates[0].source_id)
            service.close()

            self.assertFalse(tuple((root / "auditions").glob("*.wav")))

    def test_close_releases_backend_state_when_shutdown_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan, group, _manifest = ambiguous_fixture(root)
            backend = FakeBackend("moss-tts")
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=lambda *_args, **_kwargs: backend
            )
            preview = service.generate(plan, group, group.candidates[0].source_id)
            with patch.object(
                backend, "shutdown", side_effect=RuntimeError("shutdown failed")
            ) as shutdown:
                with self.assertRaisesRegex(RuntimeError, "shutdown failed"):
                    service.close()
                self.assertIsNone(service._backend)
                self.assertIsNone(service._backend_config)
                self.assertTrue(preview.path.exists())
                service.close()
                shutdown.assert_called_once()
            with self.assertRaisesRegex(VoiceAuditionError, "closed"):
                service.generate(plan, group, group.candidates[0].source_id)

    def test_invalid_provider_sample_rates_never_publish_preview(self):
        for rate in (True, 16000.5, "16000", None, 0, -1, float("nan"), float("inf")):
            with self.subTest(rate=rate), TemporaryDirectory() as directory:
                root = Path(directory)
                plan, group, _manifest = ambiguous_fixture(root)
                backend = FakeBackend("moss-tts")
                backend.result_sample_rate = (
                    rate  # Deliberately violate the provider contract.
                )
                service = VoiceAuditionPreviewService(
                    root / "auditions",
                    backend_factory=lambda *_args, **_kwargs: backend,
                )
                try:
                    with self.assertRaisesRegex(VoiceAuditionError, "sample rate"):
                        service.generate(plan, group, group.candidates[0].source_id)
                    self.assertEqual(len(backend.requests), 1)
                    self.assertFalse(tuple((root / "auditions").glob("*.wav")))
                finally:
                    service.close()

    def test_cooperative_cancellation_does_not_publish_preview(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            plan, group, _manifest = ambiguous_fixture(root)
            cancellation = Event()
            backend = FakeBackend(
                "moss-tts",
                completion=SynthesisCompletion.CANCELLED,
                on_render=cancellation.set,
            )
            service = VoiceAuditionPreviewService(
                root / "auditions",
                backend_factory=lambda *_args, **_kwargs: backend,
            )

            with self.assertRaises(VoiceAuditionCancelled):
                service.generate(
                    plan,
                    group,
                    group.candidates[0].source_id,
                    cancel_event=cancellation,
                )
            self.assertFalse(tuple(service.root.glob("*.wav")))
            self.assertFalse(tuple(service.root.glob("*.json")))
            backend.completion = SynthesisCompletion.COMPLETE
            preview = service.generate(plan, group, group.candidates[0].source_id)
            service.close()

            self.assertEqual(len(tuple((root / "auditions").glob("*.wav"))), 1)
            self.assertEqual([request.seed for request in backend.requests], [0, 0])
            self.assertEqual(preview.seed, 0)

    def test_reference_audio_uses_checksum_bound_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            candidate = group.candidates[0]
            reference = manifest.parent / "references" / "rhiannon.wav"
            original_payload = reference.read_bytes()
            service = VoiceAuditionPreviewService(root / "auditions")
            probe = audition_module.pcm16_mono_layout

            def replace_before_decode(source):
                reference.write_bytes(b"replaced after checksum")
                return probe(source)

            try:
                with patch.object(
                    audition_module,
                    "pcm16_mono_layout",
                    side_effect=replace_before_decode,
                ):
                    self.assertEqual(
                        service.reference_audio(plan, group, candidate.source_id),
                        VoiceAuditionReference(reference, original_payload),
                    )
                self.assertEqual(reference.read_bytes(), b"replaced after checksum")
                with self.assertRaisesRegex(
                    VoiceAuditionError, "changed after planning"
                ):
                    service.reference_audio(plan, group, candidate.source_id)
            finally:
                service.close()

    def test_original_reads_once_reuses_registry_and_never_waits_for_render(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, _manifest = ambiguous_fixture(root)
            plan = replace(plan, catalog=None)
            factory = Mock()
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            with (
                patch.object(
                    audition_module,
                    "capture_authority_file",
                    wraps=audition_module.capture_authority_file,
                ) as capture,
                patch.object(
                    audition_module.CharacterVoiceRegistry,
                    "from_document",
                    wraps=audition_module.CharacterVoiceRegistry.from_document,
                ) as registry,
                patch.object(
                    audition_module,
                    "read_voice_reference_bytes",
                    wraps=audition_module.read_voice_reference_bytes,
                ) as read,
                ThreadPoolExecutor(max_workers=1) as pool,
            ):
                service._lock.acquire()
                try:
                    for _ in range(2):
                        reference = pool.submit(
                            service.reference_audio,
                            plan,
                            group,
                            group.candidates[0].source_id,
                        ).result(timeout=5)
                        self.assertIsInstance(reference, VoiceAuditionReference)
                finally:
                    service._lock.release()
                self.assertEqual(capture.call_count, 2)
                registry.assert_called_once()
                self.assertEqual(read.call_count, 2)
            factory.assert_not_called()

    def test_original_cached_registry_revalidates_changed_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(service.close)
            source = group.candidates[0].source_id
            service.reference_audio(plan, group, source)
            document = json.loads(manifest.read_bytes())
            document["voices"][0]["speaker"] = "changed-speaker"
            manifest.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(VoiceAuditionError, "Character voices changed"):
                service.reference_audio(plan, group, source)
            with self.assertRaisesRegex(VoiceAuditionError, "Voice candidate changed"):
                service.reference_audio(
                    replace(plan, voice_manifest_sha256=sha256_file(manifest)),
                    group,
                    source,
                )

    def test_original_registry_cache_keeps_identical_manifest_roots_separate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            copied_root = root / "copied-voices"
            shutil.copytree(manifest.parent, copied_root)
            service = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(service.close)
            source = group.candidates[0].source_id
            service.reference_audio(plan, group, source)
            reference = service.reference_audio(
                replace(plan, voice_manifest=str(copied_root / manifest.name)),
                group,
                source,
            )
            self.assertIsNotNone(reference)
            self.assertEqual(
                reference.path, copied_root / "references" / "rhiannon.wav"
            )

    def test_generated_preview_rechecks_manifest_after_capturing_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            factory = Mock()
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            read = audition_module.read_voice_reference_bytes

            def change_manifest_after_read(*args):
                payload = read(*args)
                manifest.write_bytes(manifest.read_bytes() + b" ")
                return payload

            with patch.object(
                audition_module,
                "read_voice_reference_bytes",
                side_effect=change_manifest_after_read,
            ):
                with self.assertRaisesRegex(
                    VoiceAuditionError, "changed while they were read"
                ):
                    service.generate(plan, group, group.candidates[0].source_id)
            factory.assert_not_called()

    def test_original_cached_registry_rechecks_all_selected_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            sibling = manifest.parent / "references" / "second.wav"
            sibling.write_bytes(clean_wav_bytes())
            document = json.loads(manifest.read_bytes())
            document["voices"][0]["references"].append("references/second.wav")
            manifest.write_text(json.dumps(document), encoding="utf-8")
            candidate = replace(
                group.candidates[0],
                reference_sha256s=(
                    *group.candidates[0].reference_sha256s,
                    sha256_file(sibling),
                ),
            )
            group = replace(group, candidates=(candidate,), candidate_inventory=())
            plan = replace(
                plan, groups=(group,), voice_manifest_sha256=sha256_file(manifest)
            )
            service = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(service.close)
            with patch.object(
                audition_module,
                "read_voice_reference_bytes",
                wraps=audition_module.read_voice_reference_bytes,
            ) as read:
                service.reference_audio(plan, group, candidate.source_id)
                self.assertEqual(read.call_count, 2)
            sibling.write_bytes(b"changed sibling")
            with self.assertRaisesRegex(VoiceAuditionError, "Voice candidate changed"):
                service.reference_audio(plan, group, candidate.source_id)

    def test_original_cached_registry_refuses_new_reference_symlinks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            service = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(service.close)
            source = group.candidates[0].source_id
            service.reference_audio(plan, group, source)
            references = manifest.parent / "references"
            moved = manifest.parent / "moved-references"
            references.rename(moved)
            try:
                references.symlink_to(moved, target_is_directory=True)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"Directory symlinks are unavailable: {error}")
            with self.assertRaisesRegex(VoiceAuditionError, "symlinks"):
                service.reference_audio(plan, group, source)

    def test_original_rejects_checksum_matching_malformed_pcm(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, manifest = ambiguous_fixture(root)
            reference = manifest.parent / "references" / "rhiannon.wav"
            service = VoiceAuditionPreviewService(root / "auditions")
            self.addCleanup(service.close)
            for bad in (b"not a WAV", reference.read_bytes()[:-1]):
                reference.write_bytes(bad)
                candidate = replace(
                    group.candidates[0], reference_sha256s=(sha256_file(reference),)
                )
                changed = replace(
                    group, candidates=(candidate,), candidate_inventory=()
                )
                with self.assertRaisesRegex(VoiceAuditionError, "not playable"):
                    service.reference_audio(
                        replace(plan, groups=(changed,)), changed, candidate.source_id
                    )

    def test_original_returns_none_for_presets_without_starting_tts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            plan, group, _manifest = ambiguous_fixture(root)
            candidate = VoiceCandidate("preset:alba", "alba", "alba", ())
            group = replace(group, candidates=(candidate,), candidate_inventory=())
            plan = replace(plan, groups=(group,))
            factory = Mock()
            service = VoiceAuditionPreviewService(
                root / "auditions", backend_factory=factory
            )
            self.addCleanup(service.close)
            self.assertIsNone(service.reference_audio(plan, group, candidate.source_id))
            factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
