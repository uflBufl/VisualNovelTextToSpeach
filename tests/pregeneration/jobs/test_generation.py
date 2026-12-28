import os
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.hashing import text_sha256
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.generation_state_fixtures import replace_generation_state
from tests.pregeneration.job_fixtures import FakeBackend, clean_wav_bytes, fixture
from tests.story_fixtures import write_story_index
from tests.symlink_support import symlink_or_skip
from tests.voice_manifest_fixtures import write_manifest
from vntts import generation_database, path_safety
from vntts.authoring import generation_manifest
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    GenerationProgressEvent,
    GenerationProgressItem,
    _generation_progress_event,
    run_bulk_generation,
)
from vntts.authoring.cli_generation import (
    _preflight_generation_output,
    create_generation_parser,
    run_generation,
)
from vntts.authoring.generation_state import STATE_SCHEMA, STATE_VERSION
from vntts.content_revision import source_signature
from vntts.game_narrator import narrator_preview_plan
from vntts.generation_profile import (
    FISH_SCALAR_PREFETCH,
    PROFILE_DIRECTORY,
    read_metrics,
)
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
    OfflineGenerationResult,
)
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationWorker,
    _cached_static_ready_line_ids,
    _load_result,
    _preflight_generation_authority,
    _static_ready_line_ids,
)
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.recovery import (
    OfflineRecoveryWorker,
    _saved_generation_state,
)
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.pregeneration.playback.audition import (
    VoiceAuditionError,
    VoiceAuditionPreviewService,
)
from vntts.pregeneration.playback.coordinator import VoiceAuditionCoordinator
from vntts.reading.content.story_source import load_verified_story_index_document
from vntts.settings import AppSettings
from vntts.speech.synthesis import SynthesisCompletion
from vntts.voices import CharacterVoice, CharacterVoiceRegistry


class FinishedProcess:
    stdin = stdout = stderr = None

    def __init__(self, returncode=0, *, stdout="", stderr=""):
        self.returncode = returncode
        self._output = stdout, stderr
        self.terminated = False
        self.killed = False

    def communicate(self, timeout=None):
        return self._output

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9


class RunningProcess(FinishedProcess):
    def __init__(self):
        super().__init__(None)

    def communicate(self, timeout=None):
        if self.terminated or self.killed:
            return "", ""
        raise subprocess.TimeoutExpired(("worker",), timeout)


class FailingProcess(RunningProcess):
    def communicate(self, timeout=None):
        raise OSError("captured output failed")


def generation_inputs(root, *, backend="pocket-tts", model=None):
    identity = "a" * 64
    directory = root / f"generation-input-{identity[:16]}"
    directory.mkdir(parents=True)
    queue = directory / "queue.jsonl"
    voices = directory / "voice-manifest.json"
    queue.write_text("queue", encoding="utf-8")
    voices.write_text("voices", encoding="utf-8")
    generation_input = PregenerationInput(
        identity=identity,
        directory=directory,
        story_index=directory / "story-index.jsonl",
        voice_manifest=voices,
        queue=queue,
        queue_sha256="b" * 64,
        queue_items=3,
        ready_items=3,
        narrator_fallback_roles=("Hotelier", "Poacher"),
        story_index_sha256="c" * 64,
        voice_manifest_sha256="d" * 64,
        source_audio_semantic_evidence_sha256=None,
    )
    plan = VoicePlan(
        job_id="c" * 24,
        created_at="2026-08-31T00:00:00+00:00",
        story_index_sha256="d" * 64,
        voice_manifest=None,
        voice_manifest_sha256=None,
        synthesis_backend=backend,
        synthesis_model=model,
        synthesis_language="en",
        synthesis_profile="stable",
        pocket_voice_cloning=False,
        synthesis_controls_sha256="e" * 64,
        groups=(),
    )
    return generation_input, plan


def cold_progress_inputs(root):
    inputs, _plan = generation_inputs(root)
    text = "Previously prepared dialogue."
    write_story_index_document(
        inputs.story_index,
        {"game": "Synthetic", "language": "en"},
        [
            {
                "record_type": "line",
                "line_id": "saved",
                "chapter": "1",
                "sequence": 1,
                "speaker": "Ada",
                "text": text,
                "kind": "dialogue",
                "source_audio_status": "absent",
                "speakable": True,
            }
        ],
    )
    inputs = replace(inputs, story_index_sha256=sha256_file(inputs.story_index))
    output = inputs.output_directory
    output.mkdir()
    audio = output / "line.wav"
    write_pcm16_wav(audio, np.linspace(-0.1, 0.1, 120, dtype=np.float32), 24_000)
    state = {
        "schema": STATE_SCHEMA,
        "schema_version": STATE_VERSION,
        "queue_sha256": inputs.queue_sha256,
        "items": {
            "saved": {
                "status": "approved",
                "review_status": "approved",
                "line_id": "saved",
                "text_sha256": text_sha256(text),
                "path": audio.name,
                "file_sha256": sha256_file(audio),
                "provider": "synthetic",
                "model": "synthetic-v1",
                "prompt_sha256": "a" * 64,
                "seed": 1,
                "quality": {"sample_rate": 24_000, "sample_count": 120},
            }
        },
        "active": None,
    }
    replace_generation_state(
        output / "generation-state.sqlite3",
        state,
    )
    return inputs, audio, state


class SessionBackend:
    def __init__(self, registry, **options):
        self.registry = registry
        self.narrator_reference = options.get("narrator_reference")
        self.startup_cancellation = options.get("startup_cancellation")
        self.startup_progress = options.get("startup_progress")
        self.process = RunningProcess()
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1
        self.process.terminate()


class OfflineGenerationSessionTest(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)
        self.generation_input, self.plan = generation_inputs(
            self.root, backend="moss-tts", model="model-id"
        )
        self.generation_input = replace(
            self.generation_input,
            voice_manifest_sha256=sha256_file(self.generation_input.voice_manifest),
        )
        self.registry = CharacterVoiceRegistry()
        self.backends = []
        self.factory_calls = []
        self.worker = OfflineGenerationWorker(
            backend_factory=self.create_backend, retain_isolated_backend=True
        )
        self.cpp = self.enterContext(
            patch(
                "vntts.pregeneration.jobs.generation.moss_cpp_requested",
                return_value=False,
            )
        )

    def create_backend(self, name, registry, cache_root, **options):
        self.factory_calls.append((name, cache_root, options))
        backend = SessionBackend(registry, **options)
        self.backends.append(backend)
        return backend

    def lease(self, **options):
        return self.worker._backend_session.factory(
            "moss-tts", self.registry, self.root / "synthesis-cache", **options
        )

    def test_per_line_generate_and_repair_share_worker_until_session_exit(self):
        self._check_worker_reuse_during_generation(self.plan)

    def retained_generation(self, root, backend):
        source, plan = generation_inputs(root, backend=backend, model="model-id")
        items = [
            queue_item(name, character="Narrator") for name in ("one", "two", "three")
        ]
        write_queue(source.queue, items)
        manifest = write_manifest(source.directory)
        manifest.write_text(manifest.read_text().replace("Rhiannon", "Narrator"))
        source = replace(
            source,
            voice_manifest=manifest,
            voice_manifest_sha256=sha256_file(manifest),
            queue_sha256=sha256_file(source.queue),
            queue_items=len(items),
            ready_items=len(items),
            narrator_fallback_roles=(),
        )
        renderer = SyntheticRenderer(diagnostics_backend=backend)
        renderer.name = backend
        renderer.model_name = plan.synthesis_model
        renderer.process = RunningProcess()
        renderer.shutdown = Mock()
        factory = Mock(return_value=renderer)
        worker = OfflineGenerationWorker(
            backend_factory=factory, retain_isolated_backend=True
        )
        return source, plan, items, renderer, factory, worker

    def test_reference_reads_follow_worker_lifetime_and_file_reliability(self):
        for backend in ("moss-tts", "fish-s2-pro"):
            for reliable in (True, False):
                with (
                    self.subTest(backend=backend, reliable=reliable),
                    TemporaryDirectory() as directory,
                ):
                    source, plan, items, renderer, factory, worker = (
                        self.retained_generation(Path(directory), backend)
                    )
                    paths = list(
                        (source.directory / "references").resolve().glob("*.wav")
                    )
                    with (
                        patch.object(
                            generation_manifest,
                            "reusable_file_signature",
                            side_effect=source_signature if reliable else None,
                            return_value=None,
                        ),
                        patch.object(
                            generation_manifest,
                            "sha256_file",
                            wraps=generation_manifest.sha256_file,
                        ) as reads,
                        patch(
                            "vntts.pregeneration.jobs.generation._load_fish_asr",
                            return_value=lambda _: "Exact text",
                        ),
                        worker.generation_session(source, plan),
                    ):

                        def generate(item):
                            reads.reset_mock()
                            worker.generate(source, plan, queue_ids=(item["queue_id"],))
                            return [call.args[0] for call in reads.call_args_list]

                        self.assertCountEqual(generate(items[0]), paths * 2)
                        self.assertCountEqual(
                            generate(items[1]), [] if reliable else paths * 2
                        )
                        # A dead process forces a fresh post-startup check.
                        renderer.process.terminate()
                        self.assertCountEqual(
                            generate(items[2]), paths if reliable else paths * 2
                        )
                        self.assertEqual(factory.call_count, 2)

    def test_retained_generation_refuses_changed_references_before_synthesis(self):
        for change in ("rewrite", "replace", "missing", "link"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                source, plan, items, renderer, factory, worker = (
                    self.retained_generation(Path(directory), "moss-tts")
                )
                path = source.directory / "references" / "centurion.wav"
                with worker.generation_session(source, plan):
                    first = worker.generate(
                        source, plan, queue_ids=(items[0]["queue_id"],)
                    )
                    original = first.state.read_bytes()
                    info = path.stat()
                    if change == "missing":
                        path.unlink()
                    elif change == "link":
                        other = path.rename(path.with_suffix(".other"))
                        symlink_or_skip(path, other)
                    else:
                        changed = (
                            path if change == "rewrite" else path.with_suffix(".other")
                        )
                        changed.write_bytes(b"x" * info.st_size)
                        os.utime(changed, ns=(info.st_atime_ns, info.st_mtime_ns))
                        if changed != path:
                            changed.replace(path)
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "references changed|symlinks"
                    ):
                        worker.generate(source, plan, queue_ids=(items[1]["queue_id"],))
                    self.assertEqual(first.state.read_bytes(), original)
                    self.assertEqual(len(renderer.requests), 1)
                    factory.assert_called_once()

    def test_warm_worker_rechecks_references_after_acquiring_the_backend(self):
        for change in ("rewrite", "directory-link"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                source, plan, items, renderer, factory, worker = (
                    self.retained_generation(Path(directory), "moss-tts")
                )
                path = source.directory / "references" / "centurion.wav"
                with worker.generation_session(source, plan):
                    first = worker.generate(
                        source, plan, queue_ids=(items[0]["queue_id"],)
                    )
                    original = first.state.read_bytes()
                    session = worker._backend_session
                    acquire = session.factory

                    def acquire_then_change(*args, **kwargs):
                        backend = acquire(*args, **kwargs)
                        if change == "directory-link":
                            other = path.parent.rename(path.parent.with_name("moved"))
                            symlink_or_skip(
                                path.parent, other, target_is_directory=True
                            )
                        else:
                            info = path.stat()
                            path.write_bytes(b"x" * info.st_size)
                            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
                        return backend

                    with (
                        patch.object(
                            session, "factory", side_effect=acquire_then_change
                        ),
                        self.assertRaisesRegex(
                            OfflineGenerationError, "changed before|symlinks"
                        ),
                    ):
                        worker.generate(source, plan, queue_ids=(items[1]["queue_id"],))
                    self.assertEqual(first.state.read_bytes(), original)
                    self.assertEqual(len(renderer.requests), 1)
                    factory.assert_called_once()

    def test_retained_generation_reuses_checked_queue_and_refuses_a_replacement(self):
        class CountingItems(tuple):
            passes = 0

            def __iter__(self):
                self.passes += 1
                return super().__iter__()

        for backend in ("moss-tts", "fish-s2-pro"):
            with self.subTest(backend=backend), TemporaryDirectory() as directory:
                root = Path(directory)
                source, plan, items, renderer, factory, worker = (
                    self.retained_generation(root, backend)
                )
                queue = source.checked_queue()
                rows = CountingItems(queue.items)
                source._queue_cache.queue = replace(queue, items=rows)
                with (
                    patch.object(
                        VoiceGenerationQueue,
                        "from_bytes",
                        side_effect=AssertionError("reparsed queue"),
                    ),
                    patch(
                        "vntts.pregeneration.jobs.generation._load_fish_asr",
                        return_value=lambda _: "Exact text",
                    ),
                    patch.object(
                        generation_database, "can_reuse_stat", return_value=True
                    ),
                    worker.generation_session(source, plan),
                ):
                    worker.generate(source, plan, queue_ids=(items[0]["queue_id"],))
                    self.assertEqual(rows.passes, 1)
                    worker.recover_unavailable_audio(source, voice_plan=plan)
                    after_audit = rows.passes
                    first_events = []
                    with (
                        patch.object(
                            generation_database,
                            "_has_publication_markers",
                            side_effect=AssertionError("Rescanned an audited story"),
                        ),
                        patch.object(
                            generation_database,
                            "_validate_item_headers",
                            wraps=generation_database._validate_item_headers,
                        ) as headers,
                        patch.object(
                            generation_database,
                            "_progress_counts",
                            side_effect=AssertionError("Regrouped all saved items"),
                        ),
                        patch.object(
                            generation_database,
                            "_failed_queue_items",
                            wraps=generation_database._failed_queue_items,
                        ) as failures,
                        patch.object(
                            worker, "_record_progress", wraps=worker._record_progress
                        ) as progress,
                    ):
                        for item in items[1:]:
                            start = progress.call_count
                            result = worker.generate(
                                source, plan, queue_ids=(item["queue_id"],)
                            )
                            first_events.append(progress.call_args_list[start].args[0])
                    headers.assert_called_once()
                    source.load_state(
                        result.state,
                        selected_queue_ids=frozenset({items[-1]["queue_id"]}),
                        validate_files=False,
                    )
                    self.assertEqual(rows.passes, after_audit)
                    # Recovery already read all failure evidence on this handle.
                    failures.assert_not_called()
                    self.assertTrue(first_events[0].reset)
                    self.assertEqual(len(first_events[0].items), 1)
                    self.assertFalse(first_events[1].reset)
                    self.assertEqual(first_events[1].items, ())
                    self.assertEqual(
                        worker.inspect_progress(source).generated, len(items)
                    )
                    self.assertEqual(result.generated, len(items))
                    saved = result.state.read_bytes()
                    write_queue(source.queue, list(reversed(items)))
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "queue changed"
                    ):
                        worker.generate(source, plan, queue_ids=(items[0]["queue_id"],))
                    self.assertEqual(result.state.read_bytes(), saved)
                factory.assert_called_once()
                self.assertEqual(
                    [request.text for request in renderer.requests],
                    [item["text"] for item in items],
                )

    def test_fresh_child_rejects_a_replaced_queue_before_opening_voices(self):
        source = self.generation_input
        write_queue(source.queue, [queue_item("original")])
        source = replace(source, queue_sha256=sha256_file(source.queue))
        arguments = self.worker._base_arguments(
            source, self.plan, source.output_directory
        )
        parsed = create_generation_parser().parse_args(
            arguments[arguments.index("generate") :]
        )
        self.assertEqual(parsed.expected_queue_sha256, source.queue_sha256)
        write_queue(source.queue, [queue_item("replacement")])
        factory = Mock()
        with self.assertRaisesRegex(BulkGenerationError, "queue changed"):
            run_generation(parsed, backend_factory=factory)
        factory.assert_not_called()
        self.assertFalse(source.output_directory.exists())

    def test_fish_generate_and_repair_share_worker_until_session_exit(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        self._check_worker_reuse_during_generation(plan)
        self.cpp.assert_not_called()

    def test_windows_fish_transfers_preview_residency_for_generation_and_repair(self):
        manifest = write_manifest(
            self.root / "preview-voices", rhiannon=clean_wav_bytes()
        )
        preview_plan = narrator_preview_plan(
            AppSettings(speech_backend="fish-s2-pro"),
            manifest,
            "character:rhiannon",
            "Narrator.",
        )
        preview_backends = []

        def create_preview(*_args, **_kwargs):
            backend = FakeBackend("fish-s2-pro")
            preview_backends.append(backend)
            return backend

        service = VoiceAuditionPreviewService(
            self.root / "previews", backend_factory=create_preview
        )
        owner = VoiceAuditionCoordinator(service)
        self.addCleanup(owner.close)
        session = owner.session()
        session.generate(preview_plan, preview_plan.groups[0], "character:rhiannon")
        session.close()
        self.assertEqual(preview_backends[0].shutdown_count, 0)
        reopened = owner.session()
        factory = self.worker.backend_factory

        def create_generation(*args, **options):
            self.assertEqual(preview_backends[0].shutdown_count, 1)
            self.assertIsNone(service.backend)
            saved = service.generate(
                preview_plan, preview_plan.groups[0], "character:rhiannon"
            )
            self.assertTrue(saved.path.exists())
            self.assertIsNone(service.backend)
            with self.assertRaisesRegex(VoiceAuditionError, "story audio"):
                service.generate(
                    preview_plan,
                    preview_plan.groups[0],
                    "character:rhiannon",
                    text="A preview requested during generation.",
                )
            backend = factory(*args, **options)
            shutdown = backend.shutdown

            def close_generation():
                self.assertTrue(service._generation_reservation.locked())
                shutdown()

            backend.shutdown = close_generation
            return backend

        self.worker.backend_factory = create_generation
        self.worker.backend_reservation = lambda backend, cancellation: (
            reopened.reserve_generation_backend(backend, cancel_event=cancellation)
        )
        with patch(
            "vntts.pregeneration.playback.audition.sys",
            SimpleNamespace(platform="win32"),
        ):
            self._check_worker_reuse_during_generation(
                replace(self.plan, synthesis_backend="fish-s2-pro")
            )
            reopened.generate(
                preview_plan,
                preview_plan.groups[0],
                "character:rhiannon",
                text="A preview after generation.",
            )
        self.assertEqual(len(preview_backends), 2)

    def test_reservation_releases_after_failure_for_subprocess_generation_and_repair(
        self,
    ):
        reserved = []
        active = False

        @contextmanager
        def reserve(backend, cancellation):
            nonlocal active
            self.assertFalse(active)
            self.assertEqual(backend, "fish-s2-pro")
            active = True
            reserved.append(cancellation)
            try:
                yield
            finally:
                active = False

        self.worker.backend_reservation = reserve
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        output = self.generation_input.output_directory
        result = OfflineGenerationResult(output, output / "state.sqlite3", 0, 1, 0)
        cancellation = Event()

        def run(*_args, **_kwargs):
            self.assertTrue(active)

        with (
            patch.object(
                self.worker,
                "_run_subprocess",
                side_effect=[OfflineGenerationError("failed"), None, None],
            ) as subprocess,
            patch(
                "vntts.pregeneration.jobs.generation._load_result", return_value=result
            ),
            patch("vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"),
        ):
            with self.assertRaisesRegex(OfflineGenerationError, "failed"):
                self.worker.generate(self.generation_input, plan, cancellation)
            self.assertFalse(active)
            subprocess.side_effect = run
            self.worker.generate(self.generation_input, plan, cancellation)
            self.worker.repair(
                self.generation_input,
                plan,
                result,
                action="bounded_seed_retry",
                queue_ids=("a",),
                cancel_event=cancellation,
            )
        self.assertFalse(active)
        self.assertEqual(reserved, [cancellation, cancellation, cancellation])

    def test_commands_without_a_backend_skip_model_reservation(self):
        self.worker.backend_reservation = Mock()
        with patch.object(self.worker, "_execute_reserved", return_value=Mock()) as run:
            self.worker._execute(
                ["worker", "inspect"],
                self.generation_input,
                self.generation_input.output_directory,
            )
        run.assert_called_once()
        self.worker.backend_reservation.assert_not_called()

    def test_native_fish_pair_is_opt_in_for_gguf_only(self):
        from vntts.speech.backends.fish.model import (
            MODEL_4BIT_IDENTITY,
            MODEL_GGUF_IDENTITY,
            MODEL_GGUF_Q8_IDENTITY,
        )

        for model, option, expected in (
            (MODEL_GGUF_IDENTITY, "", 1),
            (MODEL_GGUF_IDENTITY, "2", 2),
            (MODEL_GGUF_IDENTITY, "4", 1),
            (MODEL_GGUF_Q8_IDENTITY, "2", 2),
            (MODEL_4BIT_IDENTITY, "2", 1),
        ):
            plan = replace(
                self.plan, synthesis_backend="fish-s2-pro", synthesis_model=model
            )
            with (
                self.subTest(model=model, option=option),
                patch(
                    "vntts.speech.backends.fish.batch.sys",
                    SimpleNamespace(platform="win32"),
                ),
                patch.dict(os.environ, {"VNTTS_FISH_GGUF_BATCH_SIZE": option}),
                self.worker.generation_session(self.generation_input, plan),
            ):
                self.assertEqual(self.worker.generation_batch_size, expected)

    def test_fish_cuda_renders_one_story_line_even_with_abundant_host_ram(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        with (
            patch(
                "vntts.speech.backends.fish.batch.sys",
                SimpleNamespace(platform="win32"),
            ),
            patch("psutil.virtual_memory") as memory,
            self.worker.generation_session(self.generation_input, plan),
        ):
            self.assertEqual(self.worker.generation_batch_size, 1)
            memory.assert_not_called()

    def test_single_line_fish_overlap_defaults_to_windows_and_respects_overrides(self):
        from vntts.speech.backends.fish.model import MODEL_GGUF_IDENTITY

        for windows, override, enabled in (
            (True, None, True),
            (True, "0", False),
            (False, None, False),
            (False, "1", True),
        ):
            with (
                self.subTest(windows=windows, override=override),
                TemporaryDirectory() as directory,
                patch.dict(os.environ, {"VNTTS_FISH_GGUF_BATCH_SIZE": "1"}),
                patch(
                    "vntts.pregeneration.jobs.generation.is_windows_x64",
                    return_value=windows,
                ),
            ):
                if override is None:
                    os.environ.pop(FISH_SCALAR_PREFETCH, None)
                else:
                    os.environ[FISH_SCALAR_PREFETCH] = override
                root = Path(directory)
                source, plan, items, renderer, factory, generator = (
                    self.retained_generation(root, "fish-s2-pro")
                )
                if windows:
                    plan = replace(plan, synthesis_model=MODEL_GGUF_IDENTITY)
                    renderer.model_name = plan.synthesis_model
                worker = OfflineRecoveryWorker(generator)
                owner = get_ident()
                rendering, checking = Event(), Event()
                overlap = []
                threads = []
                checks = []

                def render(request):
                    threads.append(get_ident())
                    if request.text == items[0]["text"]:
                        worker.prioritize_line(
                            items[1]["line_id"], items[1]["text_sha256"]
                        )
                    if enabled and request.text == items[1]["text"]:
                        rendering.set()
                        overlap.append(checking.wait(5))

                def check(_wav):
                    if enabled and not checks:
                        checking.set()
                        overlap.append(rendering.wait(5))
                    checks.append(get_ident())
                    return "Exact text"

                renderer.inspect_state = render
                renderer.synthesis_key = lambda request: request.text
                renderer.render_batch = Mock(side_effect=AssertionError("scalar only"))
                with (
                    patch.dict(os.environ, {PROFILE_DIRECTORY: directory}),
                    patch(
                        "vntts.pregeneration.jobs.generation.fish_batch_capacity",
                        return_value=1,
                    ),
                    patch(
                        "vntts.pregeneration.jobs.generation._load_fish_asr",
                        return_value=check,
                    ),
                ):
                    result = worker.generate_and_recover(source, plan)
                self.assertEqual(result.generation.generated, len(items))
                self.assertEqual(
                    [r.text for r in renderer.requests], [i["text"] for i in items]
                )
                self.assertEqual(overlap, [True, True] if enabled else [])
                self.assertEqual(
                    [t != owner for t in threads], [False, enabled, enabled]
                )
                self.assertEqual(checks, [owner] * len(items))
                renderer.render_batch.assert_not_called()
                factory.assert_called_once()
                renderer.shutdown.assert_called_once()
                (sample,) = root.glob("*.json")
                metrics = read_metrics(sample)
                self.assertEqual(metrics["fish-scalar-overlap_count"], int(enabled))
                self.assertEqual(
                    metrics["fish-scalar-sequential_count"], int(not enabled)
                )
                self.assertEqual(
                    metrics["fish-prefetch-render_count"], 2 if enabled else 0
                )
                self.assertEqual(
                    metrics["fish-prefetch-hit_count"], 2 if enabled else 0
                )
                self.assertEqual(
                    metrics["fish-prefetch-wait_count"], 2 if enabled else 0
                )
                self.assertEqual(metrics["speech-content_count"], len(items))
                self.assertEqual(metrics["wav-store_count"], len(items))

    def test_single_line_fish_prefetch_looks_past_approved_dialogue_on_resume(self):
        source, plan, items, renderer, _, generator = self.retained_generation(
            self.root / "resume", "fish-s2-pro"
        )
        first, saved, last = items
        worker = OfflineRecoveryWorker(generator)
        threads = []
        owner = get_ident()
        with (
            patch.dict(os.environ, {FISH_SCALAR_PREFETCH: "1"}),
            patch(
                "vntts.pregeneration.jobs.generation.fish_batch_capacity",
                return_value=1,
            ),
            patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr",
                return_value=lambda _: "Exact text",
            ),
        ):
            with generator.generation_session(source, plan):
                initial = generator.generate(
                    source, plan, queue_ids=(saved["queue_id"],)
                )
            before = generation_database.read_state(initial.state)["items"][
                saved["queue_id"]
            ]

            def render(request):
                threads.append((request.text, get_ident() == owner))
                if request.text == first["text"]:
                    worker.prioritize_line(saved["line_id"], saved["text_sha256"])

            renderer.inspect_state = render
            result = worker.generate_and_recover(source, plan)

        self.assertEqual(threads, [(first["text"], True), (last["text"], False)])
        self.assertEqual(result.generation.generated, len(items))
        after = generation_database.read_state(initial.state)["items"][
            saved["queue_id"]
        ]
        self.assertEqual(after, before)

    @patch("vntts.speech.backends.fish.batch.sys", SimpleNamespace(platform="darwin"))
    def test_fish_batch_capacity_is_stable_for_the_session_and_follows_memory(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        for total, available, capacity in ((32, 8, 6), (24, 16, 3), (36, 7, 3)):
            with (
                self.subTest(total=total, available=available),
                patch("psutil.virtual_memory") as memory,
            ):
                memory.return_value = SimpleNamespace(
                    total=total * 2**30, available=available * 2**30
                )
                with self.worker.generation_session(self.generation_input, plan):
                    self.assertEqual(self.worker.generation_batch_size, capacity)
                    memory.return_value.available = 0
                    self.assertEqual(self.worker.generation_batch_size, capacity)
                self.assertEqual(self.worker.generation_batch_size, 1)

    def test_fish_session_uses_one_local_parakeet_and_survives_clip_errors(self):
        from vntts.authoring.generation_failures import SpeechCheckIncomplete
        from vntts.speech.asr_model import PARAKEET_V3

        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        with (
            patch(
                "vntts.speech.asr_model.resolve_managed_asr_model",
                return_value=self.root,
            ) as resolve,
            patch("onnx_asr.load_model") as load,
            self.worker.generation_session(self.generation_input, plan),
        ):
            session = self.worker._backend_session
            load.assert_not_called()
            recognize = load.return_value.recognize
            recognize.side_effect = [RuntimeError("bad clip"), "  Ready!  "]
            with self.assertRaises(SpeechCheckIncomplete):
                session.transcribe_fish_batch(clean_wav_bytes())
            text = session.transcribe_fish_batch(
                clean_wav_bytes(sample_rate=24_000, seconds=1)
            )
            self.assertEqual(text, "Ready!")
            resolve.assert_called_once_with(PARAKEET_V3)
            load.assert_called_once()
            options = load.call_args.kwargs
            self.assertEqual(options["path"], self.root)
            self.assertEqual(options["providers"], ["CPUExecutionProvider"])
            self.assertEqual(options["quantization"], "int8")
            self.assertEqual(recognize.call_args.kwargs["sample_rate"], 16_000)
            samples = recognize.call_args.args[0]
            self.assertEqual(samples.shape, (16_000,))
            self.assertEqual(samples.dtype, np.float32)

    def test_empty_transcript_blocks_only_the_unverified_fish_recording(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        items = [queue_item("empty"), queue_item("next")]
        queue = write_queue(self.root / "isolated-queue.jsonl", items)
        renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
        renderer.name = "fish-s2-pro"
        loading, rendering = Event(), Event()
        owner = get_ident()
        checks = []

        def verify(wav):
            checks.append(get_ident())
            if len(checks) == 1:
                return ""
            return items[1]["text"]

        def load():
            loading.set()
            self.assertTrue(rendering.wait(5))
            return verify

        def batch(requests):
            rendering.set()
            self.assertTrue(loading.wait(5))
            return [renderer.render(request).collect() for request in requests]

        renderer.render_batch = batch
        with (
            patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr", side_effect=load
            ) as loader,
            self.worker.generation_session(self.generation_input, plan),
        ):
            session = self.worker._backend_session
            result = run_bulk_generation(
                queue,
                self.root / "fish",
                renderer,
                provider="fish-s2-pro",
                model="synthetic-v1",
                batch_render=True,
                retries=0,
                fish_prefetch=session.fish_prefetch,
                transcribe_fish_batch=session.transcribe_fish_batch,
                approve_validated_audio=True,
            )
            loader.assert_called_once()
            self.assertEqual(checks, [owner, owner])
            state = generation_database.read_state(result.state)
            first, second = (state["items"][item["queue_id"]] for item in items)
            self.assertEqual(first["status"], "failed")
            self.assertEqual(first["failure"]["kind"], "speech_content")
            self.assertEqual(first["failure"]["error_type"], "SpeechCheckIncomplete")
            self.assertNotIn("speech_content", first["failure"])
            self.assertEqual(second["status"], "approved")

    def test_cancel_during_fish_asr_startup_discards_the_late_result(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        started, release = Event(), Event()
        abandoned = Mock()
        replacement = Mock(return_value="New result")

        def load():
            started.set()
            self.assertTrue(release.wait(5))
            return abandoned

        with patch(
            "vntts.pregeneration.jobs.generation._load_fish_asr", side_effect=load
        ):
            try:
                with self.worker.generation_session(self.generation_input, plan):
                    session = self.worker._backend_session
                    session.fish_prefetch.prepare_transcription()
                    self.assertTrue(started.wait(5))
                    pending = session._loading_fish_asr
                    cancel = Mock()
                    cancel.is_set.side_effect = [False, True]
                    with self.assertRaisesRegex(BulkGenerationError, "cancelled"):
                        session.transcribe_fish_batch(b"wav", cancel_event=cancel)
                self.assertIsNone(self.worker._backend_session)
                self.assertFalse(pending.done())
            finally:
                release.set()
            self.assertIs(pending.result(timeout=5), abandoned)
            self.assertIsNone(session._transcribe)
            self.assertIsNone(session._loading_fish_asr)
        with (
            patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr",
                return_value=replacement,
            ),
            self.worker.generation_session(self.generation_input, plan),
        ):
            fresh = self.worker._backend_session
            fresh.fish_prefetch.prepare_transcription()
            self.assertEqual(fresh.transcribe_fish_batch(b"wav"), "New result")
        abandoned.assert_not_called()

    def test_unavailable_fish_asr_is_reported_once_and_keeps_optional_check_behavior(
        self,
    ):
        from vntts.speech.asr_model import ManagedAsrModelError

        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        with (
            patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr",
                side_effect=ManagedAsrModelError("missing"),
            ) as load,
            self.worker.generation_session(self.generation_input, plan),
        ):
            session = self.worker._backend_session
            session.fish_prefetch.prepare_transcription()
            self.assertIsNone(session.transcribe_fish_batch(b"one"))
            self.assertIsNone(session.transcribe_fish_batch(b"two"))
            load.assert_called_once()

    def test_fish_without_a_retained_session_uses_subprocess_generation(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        with (
            patch.object(self.worker, "_run_subprocess") as run_subprocess,
            patch("vntts.pregeneration.jobs.generation._load_result"),
            patch("vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"),
        ):
            self.worker.generate(self.generation_input, plan, queue_ids=("a",))
        run_subprocess.assert_called_once()
        self.assertEqual(self.backends, [])

    def _check_worker_reuse_during_generation(self, plan):
        output = self.root / f"generation-output-{self.generation_input.identity[:16]}"
        result = OfflineGenerationResult(
            output,
            output / "generation-state.sqlite3",
            3,
            0,
            0,
        )
        calls = []

        def run(parsed, **options):
            calls.append(tuple(parsed.queue_ids))
            backend = options["backend_factory"](
                parsed.backend,
                self.registry,
                parsed.cache_directory,
                model_name=parsed.model,
                startup_cancellation=options["cancellation"],
                startup_progress=options["startup_progress"],
            )
            backend.shutdown()
            self.assertEqual(self.backends[0].shutdown_calls, 0)

        with (
            patch("vntts.authoring.cli_generation.run_generation", side_effect=run),
            patch.object(
                self.worker, "_run_subprocess", side_effect=AssertionError("subprocess")
            ),
            patch(
                "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                return_value={"items": {}},
            ),
            patch(
                "vntts.pregeneration.jobs.generation._load_result", return_value=result
            ),
            patch("vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"),
            self.worker.generation_session(self.generation_input, plan),
        ):
            self.worker.generate(self.generation_input, plan, queue_ids=("a",))
            self.worker.repair(
                self.generation_input,
                plan,
                result,
                action="safe_resume",
                queue_ids=("a",),
            )
            self.worker.generate(self.generation_input, plan, queue_ids=("b",))
            self.assertEqual(len(self.backends), 1)
        self.assertEqual(calls, [("a",), ("a",), ("b",)])
        self.assertEqual(self.backends[0].shutdown_calls, 1)
        self.assertEqual(self.factory_calls[0][0], plan.synthesis_backend)
        self.assertFalse(self.factory_calls[0][2]["allow_download"])
        self.assertEqual(
            self.factory_calls[0][1], (self.root / "synthesis-cache").resolve()
        )
        self.assertIsNone(self.worker._backend_session)

    def test_session_reuses_with_fresh_cancel_and_progress_then_closes_each_job(self):
        first_cancel, second_cancel = Event(), Event()
        first_progress, second_progress = Mock(), Mock()
        with self.worker.generation_session(self.generation_input, self.plan):
            first = self.lease(
                startup_cancellation=first_cancel, startup_progress=first_progress
            )
            second = self.lease(
                startup_cancellation=second_cancel, startup_progress=second_progress
            )
            self.assertIs(first._backend, second._backend)
            self.assertIs(second.startup_cancellation, second_cancel)
            self.assertIs(second.startup_progress, second_progress)
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease()
        self.assertEqual(len(self.backends), 2)
        self.assertEqual([b.shutdown_calls for b in self.backends], [1, 1])

    def test_session_replaces_model_registry_and_dead_worker(self):
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease(model_name="first")
            self.lease(model_name="second")
            self.backends[-1].process.returncode = 1
            self.lease(model_name="second")
            self.registry = CharacterVoiceRegistry(
                [CharacterVoice("Narrator", "changed-voice")]
            )
            self.lease(model_name="second")
        self.assertEqual(len(self.backends), 4)
        self.assertEqual([b.shutdown_calls for b in self.backends], [1, 1, 1, 1])

    def test_session_rejects_changed_input_plan_cache_and_concurrent_access(self):
        errors = []
        with self.worker.generation_session(self.generation_input, self.plan):
            with self.assertRaisesRegex(OfflineGenerationError, "identity"):
                self.worker.generate(
                    replace(self.generation_input, identity="f" * 64), self.plan
                )
            with self.assertRaisesRegex(OfflineGenerationError, "identity"):
                self.worker.generate(
                    self.generation_input, replace(self.plan, synthesis_model="changed")
                )
            with self.assertRaisesRegex(OfflineGenerationError, "cache identity"):
                self.worker._backend_session.factory(
                    "moss-tts", self.registry, self.root / "other"
                )
            with self.assertRaisesRegex(OfflineGenerationError, "already active"):
                with self.worker.generation_session(self.generation_input, self.plan):
                    self.fail("nested session entered")

            def concurrent():
                try:
                    self.worker.generate(
                        self.generation_input, self.plan, queue_ids=("a",)
                    )
                except OfflineGenerationError as error:
                    errors.append(str(error))

            thread = Thread(target=concurrent)
            thread.start()
            thread.join(2)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["Offline generation session identity changed"])
        self.assertEqual(self.backends, [])

    def test_cancel_and_primary_failure_close_once_without_replacing_error(self):
        for failure in (
            OfflineGenerationCancelled("cancelled"),
            RuntimeError("render failed"),
        ):
            with self.subTest(failure=type(failure)):
                with self.assertRaises(type(failure)) as caught:
                    with self.worker.generation_session(
                        self.generation_input, self.plan
                    ):
                        backend = self.lease()._backend
                        original_shutdown = backend.shutdown

                        def broken_shutdown():
                            original_shutdown()
                            raise OSError("cleanup failed")

                        backend.shutdown = broken_shutdown
                        raise failure
                self.assertIs(caught.exception, failure)
                self.assertEqual(backend.shutdown_calls, 1)
                self.assertIsNone(self.worker._backend_session)

    def test_fish_cancel_closes_the_worker_and_leaves_no_active_session(self):
        plan = replace(self.plan, synthesis_backend="fish-s2-pro")
        cancel = Event()

        def cancel_render(parsed, **options):
            options["backend_factory"](
                parsed.backend, self.registry, parsed.cache_directory
            )
            cancel.set()

        with (
            patch(
                "vntts.authoring.cli_generation.run_generation",
                side_effect=cancel_render,
            ),
            patch("vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"),
            self.assertRaises(OfflineGenerationCancelled),
            self.worker.generation_session(self.generation_input, plan),
        ):
            self.worker.generate(self.generation_input, plan, cancel, queue_ids=("a",))
        self.assertEqual([backend.shutdown_calls for backend in self.backends], [1])
        self.assertIsNone(self.worker._backend_session)

    def test_closed_session_factory_cannot_resurrect_worker(self):
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease()
            factory = self.worker._backend_session.factory
        with self.assertRaisesRegex(OfflineGenerationError, "session identity"):
            factory("moss-tts", self.registry, self.root / "synthesis-cache")
        self.assertEqual(len(self.backends), 1)

    def test_retained_session_trusts_admitted_reference_bytes_until_next_operation(
        self,
    ):
        reference = self.root / "reference.wav"
        reference.write_bytes(b"admitted reference")
        self.registry = CharacterVoiceRegistry(
            [CharacterVoice("Narrator", "voice", references=(reference,))]
        )
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease().shutdown()
            reference.write_bytes(b"changed reference")
            self.lease().shutdown()
            self.assertEqual(len(self.backends), 1)
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease()
        self.assertEqual(len(self.backends), 2)
        self.assertEqual([b.shutdown_calls for b in self.backends], [1, 1])

    def test_changed_reference_inventory_is_not_admitted_into_retained_job(self):
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease()
            self.registry = CharacterVoiceRegistry(
                [
                    CharacterVoice(
                        "Narrator", "voice", references=(self.root / "other.wav",)
                    )
                ]
            )
            with self.assertRaisesRegex(OfflineGenerationError, "control inventory"):
                self.lease()
        self.assertEqual(len(self.backends), 1)

    def test_native_backend_keeps_existing_factory_and_per_call_shutdown(self):
        self.cpp.return_value = True
        with self.worker.generation_session(self.generation_input, self.plan):
            self.lease(model_name="native.gguf").shutdown()
            self.lease(model_name="native.gguf").shutdown()
        self.assertEqual(len(self.backends), 2)
        self.assertEqual([b.shutdown_calls for b in self.backends], [1, 1])


class OfflineGenerationWorkerTest(unittest.TestCase):
    def test_retakes_issue_only_checked_ids_with_fresh_seed_and_separate_projections(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, plan = generation_inputs(
                Path(directory), backend="moss-tts", model="model-id"
            )
            inputs = replace(
                inputs, audio_event_projection_queue_ids=("mixed", "skipped")
            )
            worker = OfflineGenerationWorker(command=("worker",))
            with (
                patch.object(worker, "_execute") as execute,
                patch(
                    "vntts.pregeneration.jobs.generation.secrets.randbelow",
                    return_value=43,
                ),
            ):
                worker.render_retakes(
                    inputs, plan, ("line", "mixed"), Event(), progress=Mock()
                )
            self.assertEqual(execute.call_count, 2)
            for call, key in zip(
                execute.call_args_list, ("line", "mixed"), strict=True
            ):
                arguments = call.args[0]
                self.assertEqual(arguments.count("--queue-id"), 1)
                self.assertEqual(arguments[arguments.index("--queue-id") + 1], key)
                self.assertEqual(arguments[arguments.index("--seed") + 1], "44")
                self.assertEqual(arguments[arguments.index("--retries") + 1], "0")
                self.assertEqual(
                    "--audio-event-spoken-projection" in arguments, key == "mixed"
                )
                self.assertNotIn("skipped", arguments)
                self.assertNotIn("--regenerate-existing", arguments)
            with self.assertRaises(OfflineGenerationError):
                worker.render_retakes(inputs, plan, (), Event(), progress=Mock())

    def test_exact_scope_keeps_projection_flags_on_the_selected_dialogue(self):
        with TemporaryDirectory() as directory:
            generation_input, plan = generation_inputs(
                Path(directory), backend="moss-tts", model="model-id"
            )
            generation_input = replace(
                generation_input,
                audio_event_projection_queue_ids=("mixed-event",),
            )
            worker = OfflineGenerationWorker(command=("worker",))
            expected = Mock()

            with (
                patch.object(
                    worker, "_inspect_state", side_effect=OfflineGenerationError
                ) as inspect,
                patch.object(worker, "_execute", return_value=expected) as execute,
            ):
                result = worker.generate(
                    generation_input,
                    plan,
                    queue_ids=("mixed-event",),
                )

        arguments = execute.call_args.args[0]
        self.assertIs(result, expected)
        inspect.assert_not_called()
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(arguments.count("--queue-id"), 1)
        self.assertIn("mixed-event", arguments)
        self.assertIn("--audio-event-spoken-projection", arguments)

    def test_cancelled_records_remain_pending_in_progress(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            state = {
                "queue_sha256": inputs.queue_sha256,
                "active": None,
                "items": {
                    "cancelled": {"status": "failed", "failure": {"kind": "cancelled"}},
                    "failure": {
                        "status": "failed",
                        "failure": {"kind": "backend_error"},
                    },
                    "ready": {"status": "approved", "review_status": "approved"},
                    "omitted": {"status": "omitted", "review_status": "omitted"},
                },
            }
            with patch(
                "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                return_value=(),
            ):
                worker = OfflineGenerationWorker(backend_factory=Mock())
                worker._record_progress(
                    _generation_progress_event(state, state["items"], None), inputs
                )
                progress = worker.inspect_progress(inputs)
        self.assertEqual(
            (progress.generated, progress.failed, progress.other_terminal), (1, 1, 1)
        )
        self.assertEqual(progress.completed, 3)

    def test_result_reports_cancelled_work_for_recovery_without_another_audit(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            inputs = replace(inputs, queue_sha256=sha256_file(inputs.queue))
            output = inputs.output_directory
            output.mkdir()
            state = {
                "schema": STATE_SCHEMA,
                "schema_version": STATE_VERSION,
                "queue_sha256": inputs.queue_sha256,
                "items": {
                    "ready": {"status": "generated", "review_status": "pending_review"},
                    "cancelled": {
                        "status": "failed",
                        "failure": {"kind": "cancelled", "attempt_counted": False},
                    },
                },
            }
            replace_generation_state(output / "generation-state.sqlite3", state)
            with (
                patch(
                    "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                    side_effect=AssertionError(
                        "Result counters must not re-audit saved evidence"
                    ),
                ) as load,
                patch.object(
                    generation_database, "_ready_lines", side_effect=AssertionError
                ),
            ):
                _preflight_generation_authority(
                    output / "generation-state.sqlite3", inputs.queue_sha256
                )
                self.assertEqual(
                    _preflight_generation_output(output), inputs.queue_sha256
                )
                result = _load_result(output, inputs)

        self.assertEqual((result.generated, result.failed, result.cancelled), (1, 0, 1))
        self.assertEqual(result.recovery_queue_ids, {"cancelled"})
        self.assertEqual(result.total, 1)
        self.assertEqual(result.pending_review, 1)
        load.assert_not_called()

    def test_safe_resume_restores_the_cancelled_repair_and_custom_pause(self):
        with TemporaryDirectory() as directory:
            inputs, plan = generation_inputs(
                Path(directory), backend="moss-tts", model="model-id"
            )
            output = inputs.output_directory
            result = OfflineGenerationResult(
                output,
                output / "generation-state.sqlite3",
                0,
                0,
                0,
            )
            state = {
                "items": {
                    "one": {
                        "status": "failed",
                        "failure": {"kind": "cancelled"},
                        "failure_repair": {
                            "strategy": "sentence_boundary_segmentation",
                            "pause_ms": 250,
                        },
                    }
                }
            }
            worker = OfflineGenerationWorker(command=("worker",))
            with (
                patch(
                    "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                    return_value=state,
                ) as load,
                patch.object(worker, "_execute", return_value=result) as execute,
            ):
                worker.repair(
                    inputs, plan, result, action="safe_resume", queue_ids=("one",)
                )
            load.assert_called_once_with(
                result.state,
                selected_queue_ids=frozenset({"one"}),
                validate_files=False,
            )
            arguments = execute.call_args.args[0]
            self.assertEqual(
                arguments[arguments.index("--sentence-segment-failed") + 1], "one"
            )
            self.assertEqual(
                arguments[arguments.index("--segment-pause-ms") + 1], "250"
            )
            self.assertEqual(arguments[arguments.index("--retries") + 1], "0")

    def test_unavailable_audio_resume_refreshes_cache_even_after_cancellation(self):
        unavailable = {
            "status": "failed",
            "failure": {"kind": "generated_audio_unavailable"},
        }
        cancelled = {
            "status": "failed",
            "failure": {"kind": "cancelled", "previous_failure": unavailable},
        }
        for saved in (unavailable, cancelled):
            with self.subTest(saved=saved), TemporaryDirectory() as directory:
                inputs, plan = generation_inputs(
                    Path(directory), backend="moss-tts", model="model-id"
                )
                result = OfflineGenerationResult(
                    inputs.output_directory,
                    inputs.output_directory / "generation-state.sqlite3",
                    0,
                    1,
                    0,
                )
                worker = OfflineGenerationWorker(command=("worker",))
                with (
                    patch(
                        "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                        return_value={"items": {"one": saved}},
                    ),
                    patch.object(worker, "_execute", return_value=result) as execute,
                ):
                    worker.repair(
                        inputs, plan, result, action="safe_resume", queue_ids=("one",)
                    )
                self.assertIn("--regenerate-existing", execute.call_args.args[0])

    def test_progress_reports_generated_and_already_playable_story_lines(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            write_story_index_document(
                inputs.story_index,
                {
                    "game": "Synthetic",
                    "language": "en",
                    "source_audio_completion": "verified-media-duration-seconds",
                },
                [
                    {
                        "record_type": "line",
                        "line_id": "original",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Ada",
                        "text": "Already voiced.",
                        "kind": "dialogue",
                        "source_audio_status": "available",
                        "source_audio_completeness": "full",
                        "source_audio_completeness_reason": (
                            "exact-normalized-asr-transcript"
                        ),
                        "source_audio_duration_seconds": 1.0,
                        "source_audio_duration_media_id": 7,
                        "source_audio_duration_media_sha256": "c" * 64,
                        "source_audio_duration_sample_rate": 24000,
                        "source_audio_duration_sample_count": 24000,
                        "source_audio_duration_decoder": "synthetic",
                        "source_media_ids": [7],
                        "available_media_ids": [7],
                        "speakable": True,
                    },
                    {
                        "record_type": "line",
                        "line_id": "generated",
                        "chapter": "1",
                        "sequence": 2,
                        "speaker": "Ada",
                        "text": "Prepared now.",
                        "kind": "dialogue",
                        "source_audio_status": "absent",
                        "speakable": True,
                    },
                ],
            )
            inputs = replace(inputs, story_index_sha256=sha256_file(inputs.story_index))
            output = inputs.directory.parent / (
                f"generation-output-{inputs.identity[:16]}"
            )
            output.mkdir()
            audio = output / "generated.wav"
            write_pcm16_wav(audio, [0.1, -0.1] * 60, 24000)
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": inputs.queue_sha256,
                    "items": {
                        "generated": {
                            "status": "generated",
                            "review_status": "pending_review",
                            "line_id": "generated",
                            "text_sha256": text_sha256("Prepared now."),
                            "path": audio.name,
                            "file_sha256": sha256_file(audio),
                            "provider": "synthetic",
                            "model": "synthetic-v1",
                            "prompt_sha256": "a" * 64,
                            "seed": 1,
                            "quality": {"sample_rate": 24_000, "sample_count": 120},
                        }
                    },
                    "active": None,
                },
            )

            with patch(
                "vntts.pregeneration.jobs.generation.validated_source_audio_coverage",
                return_value={"original": "full"},
            ):
                progress = OfflineGenerationWorker().inspect_progress(inputs)

        self.assertEqual(progress.ready_line_ids, ("generated", "original"))

    def test_progress_refreshes_static_ready_lines_after_story_reimport(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            worker = OfflineGenerationWorker()
            for revision, line_id in (("c", "first"), ("d", "second")):
                write_story_index_document(
                    inputs.story_index,
                    {"game": "Synthetic", "language": "en"},
                    [
                        {
                            "record_type": "line",
                            "line_id": line_id,
                            "chapter": "1",
                            "sequence": 1,
                            "speaker": "Ada",
                            "text": "Silent cue.",
                            "kind": "dialogue",
                            "speakable": False,
                        }
                    ],
                )
                current = replace(
                    inputs,
                    identity=revision * 64,
                    story_index_sha256=sha256_file(inputs.story_index),
                )
                output = current.directory.parent / (
                    f"generation-output-{current.identity[:16]}"
                )
                output.mkdir()
                replace_generation_state(
                    output / "generation-state.sqlite3",
                    {
                        "schema": STATE_SCHEMA,
                        "schema_version": STATE_VERSION,
                        "queue_sha256": current.queue_sha256,
                        "items": {},
                    },
                )
                self.assertEqual(
                    worker.inspect_progress(current).ready_line_ids, (line_id,)
                )

    def test_static_ready_lines_require_the_bound_story_snapshot(self):
        with TemporaryDirectory() as directory:
            story = Path(directory) / "story-index.jsonl"
            metadata = {"game": "Synthetic", "language": "en"}
            records = [
                {
                    "record_type": "line",
                    "line_id": "silent",
                    "chapter": "1",
                    "sequence": 1,
                    "speaker": "Ada",
                    "text": "A silent cue.",
                    "kind": "dialogue",
                    "speakable": False,
                }
            ]
            write_story_index_document(story, metadata, records)
            expected_sha256 = sha256_file(story)
            _cached_static_ready_line_ids.cache_clear()
            self.addCleanup(_cached_static_ready_line_ids.cache_clear)
            self.assertEqual(
                _static_ready_line_ids(story, expected_sha256), ("silent",)
            )

            changed = [dict(records[0], text="Changed silent cue.")]
            write_story_index_document(story, metadata, changed)
            self.assertEqual(_static_ready_line_ids(story, expected_sha256), ())

            write_story_index_document(story, metadata, records)
            _cached_static_ready_line_ids.cache_clear()
            with patch(
                "vntts.pregeneration.jobs.generation.load_verified_story_index_document",
                wraps=load_verified_story_index_document,
            ) as load_verified:
                self.assertEqual(
                    _static_ready_line_ids(story, expected_sha256), ("silent",)
                )
                self.assertEqual(
                    _static_ready_line_ids(story, expected_sha256), ("silent",)
                )
            self.assertEqual(load_verified.call_count, 1)

    def test_static_ready_cache_rechecks_source_evidence_and_current_story(self):
        with TemporaryDirectory() as directory:
            story = write_story_index(Path(directory))
            checksum = sha256_file(story)
            evidence = story.parent / "source-audio-semantic-evidence.json"
            payload = evidence.read_bytes()
            story_payload = story.read_bytes()
            _cached_static_ready_line_ids.cache_clear()
            self.addCleanup(_cached_static_ready_line_ids.cache_clear)
            self.assertEqual(
                _static_ready_line_ids(story, checksum), ("reverse1999:1",)
            )
            evidence.unlink()
            self.assertEqual(_static_ready_line_ids(story, checksum), ())
            evidence.write_bytes(b"broken evidence")
            self.assertEqual(_static_ready_line_ids(story, checksum), ())
            evidence.write_bytes(payload)
            self.assertEqual(
                _static_ready_line_ids(story, checksum), ("reverse1999:1",)
            )
            story.write_bytes(story_payload + b"changed story")
            self.assertEqual(_static_ready_line_ids(story, checksum), ())
            story.unlink()
            self.assertIsNone(_static_ready_line_ids(story, checksum))
            story.write_bytes(story_payload)
            self.assertEqual(
                _static_ready_line_ids(story, checksum), ("reverse1999:1",)
            )

    def test_evidence_change_during_readiness_does_not_poison_a_valid_cache_key(self):
        with TemporaryDirectory() as directory:
            story = write_story_index(Path(directory))
            checksum = sha256_file(story)
            evidence = story.parent / "source-audio-semantic-evidence.json"
            payload = evidence.read_bytes()
            from vntts.reading.content.original_speech import (
                read_source_audio_evidence_bytes,
            )

            captures = 0

            def capture_then_remove(path, **kwargs):
                nonlocal captures
                captures += 1
                captured = read_source_audio_evidence_bytes(path, **kwargs)
                if captures == 1:
                    evidence.unlink()
                return captured

            _cached_static_ready_line_ids.cache_clear()
            self.addCleanup(_cached_static_ready_line_ids.cache_clear)
            with patch(
                "vntts.pregeneration.jobs.generation.read_source_audio_evidence_bytes",
                side_effect=capture_then_remove,
            ):
                self.assertEqual(_static_ready_line_ids(story, checksum), ())
            evidence.write_bytes(payload)
            self.assertEqual(
                _static_ready_line_ids(story, checksum), ("reverse1999:1",)
            )

    def test_missing_progress_is_not_a_report_of_zero_completed_work(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            self.assertFalse(
                OfflineGenerationWorker().inspect_progress(inputs).available
            )

    def test_in_process_startup_progress_is_visible_before_generation_state(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            worker = OfflineGenerationWorker(backend_factory=Mock())
            worker._in_process_active = True
            worker._set_startup_status("Downloading OpenMOSS: 12%")

            progress = worker.inspect_progress(inputs)

        self.assertFalse(progress.available)
        self.assertEqual(progress.runtime_status, "Downloading OpenMOSS: 12%")

    def test_cold_startup_preserves_admitted_recordings_and_startup_status(self):
        with TemporaryDirectory() as directory:
            inputs, _audio, _state = cold_progress_inputs(Path(directory))
            worker = OfflineGenerationWorker(backend_factory=Mock())
            worker._set_startup_status("Loading model...")
            progress = worker.inspect_progress(inputs)

        self.assertTrue(progress.available)
        self.assertEqual(progress.generated, 1)
        self.assertEqual(progress.ready_line_ids, ("saved",))
        self.assertEqual(progress.runtime_status, "Loading model...")
        self.assertIsNone(progress.active_phase)

    def test_cold_progress_uses_local_manifest_without_reopening_wavs(self):
        for failure in (
            "missing",
            "corrupt",
            "foreign-text",
            "malformed-record",
            "changed-story",
        ):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                inputs, audio, state = cold_progress_inputs(Path(directory))
                if failure == "missing":
                    audio.unlink()
                elif failure == "corrupt":
                    audio.write_bytes(b"modified WAV")
                elif failure in {"foreign-text", "malformed-record"}:
                    state["items"]["saved"]["text_sha256"] = (
                        "f" * 64 if failure == "foreign-text" else "invalid hash"
                    )
                    replace_generation_state(
                        inputs.output_directory / "generation-state.sqlite3", state
                    )
                else:
                    inputs.story_index.write_text("changed story")
                progress = OfflineGenerationWorker(
                    backend_factory=Mock()
                ).inspect_progress(inputs)
                self.assertEqual(progress.generated, 1)
                expected = ("saved",) if failure in {"missing", "corrupt"} else ()
                self.assertEqual(progress.ready_line_ids, expected)

    def test_invalid_sql_authority_refuses_models_and_retained_sessions_before_startup(
        self,
    ):
        for damage in ("corrupt", "future-database", "future-state", "foreign-queue"):
            with self.subTest(damage=damage), TemporaryDirectory() as directory:
                root = Path(directory)
                inputs, audio, state = cold_progress_inputs(root)
                _other, plan = generation_inputs(root / "plan", backend="moss-tts")
                path = inputs.output_directory / "generation-state.sqlite3"
                if damage == "corrupt":
                    path.write_bytes(b"corrupt saved authority")
                elif damage == "future-database":
                    with closing(sqlite3.connect(path)) as connection:
                        connection.execute("PRAGMA user_version = 999")
                else:
                    state[
                        "schema_version" if damage == "future-state" else "queue_sha256"
                    ] = 999 if damage == "future-state" else "f" * 64
                    replace_generation_state(path, state)
                before, audio_before = path.read_bytes(), audio.read_bytes()
                backend, process = Mock(), Mock()
                worker = OfflineGenerationWorker(
                    backend_factory=backend,
                    popen_factory=process,
                    retain_isolated_backend=True,
                )
                with self.assertRaises(OfflineGenerationError):
                    worker.generate(inputs, plan)
                with (
                    self.assertRaises(OfflineGenerationError),
                    worker.generation_session(inputs, plan),
                ):
                    self.fail("Invalid SQL authority admitted a retained model session")
                backend.assert_not_called()
                process.assert_not_called()
                self.assertEqual(path.read_bytes(), before)
                self.assertEqual(audio.read_bytes(), audio_before)

    def test_cold_progress_rejects_foreign_or_malformed_state(self):
        for failure in ("foreign", "malformed"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                inputs, _audio, state = cold_progress_inputs(Path(directory))
                state["queue_sha256"] = "f" * 64
                path = inputs.output_directory / "generation-state.sqlite3"
                if failure == "malformed":
                    path.write_bytes(b"broken SQLite")
                else:
                    replace_generation_state(path, state)
                with self.assertRaises(OfflineGenerationError):
                    OfflineGenerationWorker(backend_factory=Mock()).inspect_progress(
                        inputs
                    )

    def test_cold_progress_keeps_authoritative_originals_without_generated_manifest(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, _plan = generation_inputs(root)
            story = write_story_index(root / "source")
            inputs = replace(
                inputs, story_index=story, story_index_sha256=sha256_file(story)
            )
            output = inputs.output_directory
            output.mkdir()
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": inputs.queue_sha256,
                    "items": {},
                    "active": None,
                },
            )
            progress = OfflineGenerationWorker(backend_factory=Mock()).inspect_progress(
                inputs
            )

        self.assertEqual(progress.generated, 0)
        self.assertEqual(progress.ready_line_ids, ("reverse1999:1",))

    def test_live_callback_overtakes_cold_inspection_without_stale_counts(self):
        with TemporaryDirectory() as directory:
            inputs, _audio, state = cold_progress_inputs(Path(directory))
            worker = OfflineGenerationWorker(backend_factory=Mock())
            state["items"]["second"] = {
                "status": "approved",
                "review_status": "approved",
                "line_id": "second",
            }

            def callback(_inputs, _progress):
                worker._record_progress(
                    _generation_progress_event(state, state["items"], None), inputs
                )
                return ("saved",)

            with patch(
                "vntts.pregeneration.jobs.generation._durable_ready_line_ids",
                side_effect=callback,
            ):
                progress = worker.inspect_progress(inputs)
            self.assertEqual(progress.generated, 2)
            self.assertEqual(progress.ready_line_ids, ("saved", "second"))
            foreign = replace(inputs, identity="f" * 64)
            self.assertFalse(worker.inspect_progress(foreign).available)

    def test_progress_reads_partial_durable_state_before_manifest_publication(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generation_input, _plan = generation_inputs(root)
            output = root / f"generation-output-{generation_input.identity[:16]}"
            output.mkdir()
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": generation_input.queue_sha256,
                    "items": {
                        "one": {
                            "status": "generated",
                            "review_status": "pending_review",
                        },
                        "two": {"status": "failed"},
                        "three": {
                            "status": "live_fallback",
                            "review_status": "live_fallback",
                        },
                    },
                    "active": {
                        "phase": "validating",
                        "runtime_status": "GPU: RTX 2070 SUPER; auxiliary: CPU",
                        "runtime_worker_pid": 12345,
                    },
                },
            )

            worker = OfflineGenerationWorker()
            progress = worker.inspect_progress(generation_input)
            self.assertIsNone(progress.runtime_status)
            worker._process = Mock(pid=12345)
            worker._process.poll.return_value = None
            self.assertIn(
                "RTX 2070 SUPER",
                worker.inspect_progress(generation_input).runtime_status,
            )
            worker._process.pid = 999
            self.assertIsNone(worker.inspect_progress(generation_input).runtime_status)
            worker._process.pid = 12345
            worker._process.poll.return_value = 0
            self.assertIsNone(worker.inspect_progress(generation_input).runtime_status)

        self.assertEqual(progress.completed, 3)
        self.assertEqual(progress.generated, 1)
        self.assertEqual(progress.failed, 1)
        self.assertEqual(progress.other_terminal, 1)
        self.assertEqual(progress.live_fallbacks, 1)
        self.assertEqual(progress.active_phase, "validating")

    def test_sqlite_progress_uses_indexed_projection_and_owned_runtime_status(self):
        with TemporaryDirectory() as directory:
            inputs, _audio, state = cold_progress_inputs(Path(directory))
            state["items"]["saved"].update(
                review_status="approved",
                text_sha256=text_sha256("Previously prepared dialogue."),
            )
            state["items"]["cancelled"] = {
                "status": "failed",
                "failure": {"kind": "cancelled", "attempt_counted": False},
            }
            state["items"]["failed"] = {"status": "failed"}
            state["active"] = {
                "phase": "validating",
                "generation_owner_pid": 12345,
                "runtime_status": "GPU: owned worker",
            }
            path = inputs.output_directory / "generation-state.sqlite3"
            generation_database.write_state(path, state)
            before = path.read_bytes()
            worker = OfflineGenerationWorker()
            with patch(
                "vntts.generation_database.read_state",
                side_effect=AssertionError("Progress loaded full state evidence"),
            ):
                progress = worker.inspect_progress(inputs)
                self.assertEqual((progress.generated, progress.failed), (1, 1))
                self.assertEqual(progress.ready_line_ids, ("saved",))
                self.assertEqual(progress.active_phase, "validating")
                self.assertIsNone(progress.runtime_status)
                worker._process = Mock(pid=12345)
                worker._process.poll.return_value = None
                self.assertEqual(
                    worker.inspect_progress(inputs).runtime_status, "GPU: owned worker"
                )
                worker._process.pid = 999
                self.assertIsNone(worker.inspect_progress(inputs).runtime_status)
                worker._process.pid = 12345
                worker._process.poll.return_value = 0
                self.assertIsNone(worker.inspect_progress(inputs).runtime_status)
                with self.assertRaises(OfflineGenerationError):
                    worker.inspect_progress(replace(inputs, queue_sha256="f" * 64))
            self.assertEqual(path.read_bytes(), before)

    def test_sqlite_cold_progress_keeps_manifest_admission_and_exact_text_identity(
        self,
    ):
        with TemporaryDirectory() as directory:
            inputs, audio, state = cold_progress_inputs(Path(directory))
            state["items"]["saved"].update(
                review_status="approved",
                text_sha256=text_sha256("Previously prepared dialogue."),
            )
            path = inputs.output_directory / "generation-state.sqlite3"
            generation_database.write_state(path, state)
            worker = OfflineGenerationWorker(backend_factory=Mock())
            self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ("saved",))
            state["items"]["saved"]["text_sha256"] = "f" * 64
            generation_database.write_state(path, state)
            self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ())
            state["items"]["saved"]["text_sha256"] = text_sha256(
                "Previously prepared dialogue."
            )
            generation_database.write_state(path, state)
            audio.write_bytes(b"corrupt audio")
            self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ("saved",))

    def test_runs_exact_private_inputs_and_reports_terminal_counts(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generation_input, plan = generation_inputs(
                root, backend="moss-tts", model="model-id"
            )
            generation_input = replace(
                generation_input,
                audio_event_projection_queue_ids=("mixed-event",),
            )
            output = generation_input.directory.parent / (
                f"generation-output-{generation_input.identity[:16]}"
            )
            output.mkdir()
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": generation_input.queue_sha256,
                    "items": {},
                },
            )
            popen = Mock(return_value=FinishedProcess())
            worker = OfflineGenerationWorker(
                command=("vntts-worker",), popen_factory=popen
            )
            state = {
                "items": {
                    "one": {"status": "generated", "review_status": "pending_review"},
                    "two": {"status": "failed"},
                    "three": {
                        "status": "live_fallback",
                        "review_status": "live_fallback",
                    },
                }
            }

            def publish(*_args, **_kwargs):
                replace_generation_state(
                    output / "generation-state.sqlite3",
                    {
                        "schema": STATE_SCHEMA,
                        "schema_version": STATE_VERSION,
                        "queue_sha256": generation_input.queue_sha256,
                        **state,
                    },
                )
                return FinishedProcess()

            popen.side_effect = publish
            result = worker.generate(generation_input, plan)

        self.assertEqual(popen.call_count, 2)
        parser = create_generation_parser()
        ordinary = parser.parse_args(popen.call_args_list[0].args[0][1:])
        arguments = popen.call_args_list[1].args[0]
        projected = parser.parse_args(arguments[1:])
        self.assertIsNone(ordinary.audio_event_spoken_projection_queue_ids)
        self.assertEqual(arguments[:2], ("vntts-worker", "generate"))
        self.assertEqual(projected.queue, generation_input.queue)
        self.assertEqual(projected.voice_manifest, generation_input.voice_manifest)
        self.assertEqual(projected.output, output)
        self.assertEqual(projected.model, "model-id")
        self.assertEqual(projected.retries, 2)
        self.assertEqual(projected.cache_directory, root / "synthesis-cache")
        self.assertEqual(projected.narrator_fallback_roles, ["Hotelier", "Poacher"])
        self.assertEqual(projected.queue_ids, ["mixed-event"])
        self.assertEqual(
            projected.audio_event_spoken_projection_queue_ids, ["mixed-event"]
        )
        self.assertEqual(result.generated, 1)
        self.assertEqual(result.failed, 1)
        self.assertEqual(result.other_terminal, 1)
        self.assertEqual(result.live_fallbacks, 1)
        self.assertEqual(result.total, 3)

    def test_saved_recovery_result_separates_live_fallbacks_from_skipped_work(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            output = inputs.output_directory
            output.mkdir()
            generation_database.write_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": inputs.queue_sha256,
                    "items": {
                        status: {"status": status, "review_status": status}
                        for status in ("live_fallback", "omitted")
                    },
                },
            )
            # This input fixture has no authored queue; state loading is tested separately.
            with patch(
                "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                return_value=generation_database.read_state(
                    output / "generation-state.sqlite3"
                ),
            ):
                result, statuses = _saved_generation_state(inputs)
            self.assertIsNotNone(result)
            self.assertEqual((result.other_terminal, result.live_fallbacks), (2, 1))
            self.assertEqual(result.total, 2)
            self.assertEqual(statuses["omitted"], "omitted")

    def test_inspect_matches_committed_failures_and_cancellations(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            rows = [queue_item(name) for name in ("ready", "failed", "cancelled")]
            write_queue(inputs.queue, rows)
            inputs = replace(inputs, queue_sha256=sha256_file(inputs.queue))
            run_bulk_generation(
                inputs.queue,
                inputs.output_directory,
                SyntheticRenderer(
                    [
                        SynthesisCompletion.COMPLETE,
                        RuntimeError("failed"),
                        SynthesisCompletion.CANCELLED,
                    ]
                ),
                provider="synthetic",
                model="synthetic-v1",
                retries=0,
            )
            expected = _load_result(inputs.output_directory, inputs)
            with patch(
                "vntts.pregeneration.jobs.generation.read_progress",
                side_effect=AssertionError,
            ):
                result = OfflineGenerationWorker().inspect(inputs)
            self.assertEqual(result, expected)
            self.assertEqual(
                (result.generated, result.failed, result.cancelled), (1, 1, 1)
            )
            self.assertEqual(result.recovery_queue_ids, expected.recovery_queue_ids)
            self.assertEqual(
                result.recovery_queue_ids, {row["queue_id"] for row in rows[1:]}
            )

    def test_completed_story_reads_state_once_to_schedule_missing_names(self):
        with TemporaryDirectory() as directory:
            inputs, plan = generation_inputs(Path(directory))
            first = queue_item("first", character="Ada")
            other = queue_item("other", character="Ben")
            write_queue(
                inputs.queue, [first, queue_item("again", character="Ada"), other]
            )
            inputs = replace(inputs, queue_sha256=sha256_file(inputs.queue))
            saved = run_bulk_generation(
                inputs.queue,
                inputs.output_directory,
                SyntheticRenderer(),
                provider="synthetic",
                model="synthetic-v1",
            )
            state = generation_database.read_state(saved.state)
            for mode, recorded, expected in (
                ("all-speakers", (), [first["queue_id"], other["queue_id"]]),
                ("all-speakers", ("Ben",), [first["queue_id"]]),
                ("all-speakers", ("Ada", "Ben"), []),
                ("off", (), []),
            ):
                with self.subTest(mode=mode, recorded=recorded):
                    state["speaker_announcements"] = {name: {} for name in recorded}
                    generation_database.write_state(saved.state, state)
                    popen = Mock(return_value=FinishedProcess())
                    worker = OfflineGenerationWorker(
                        command=("worker",), popen_factory=popen
                    )
                    with (
                        patch.object(
                            generation_database,
                            "read_state",
                            wraps=generation_database.read_state,
                        ) as read,
                        patch.object(
                            PregenerationInput,
                            "checked_queue",
                            wraps=inputs.checked_queue,
                        ) as checked_queue,
                        patch(
                            "vntts.pregeneration.jobs.generation.read_progress_queue_sha256",
                            side_effect=AssertionError,
                        ),
                        patch(
                            "vntts.pregeneration.jobs.generation.read_progress",
                            wraps=generation_database.read_progress,
                        ) as progress,
                    ):
                        result = worker.generate(
                            inputs, replace(plan, speaker_announcement_mode=mode)
                        )
                    read.assert_called_once_with(saved.state)
                    checked_queue.assert_called_once()
                    self.assertEqual(result.total, inputs.progress_items)
                    self.assertEqual((result.generated, result.pending_review), (3, 3))
                    if not expected:
                        popen.assert_not_called()
                        progress.assert_not_called()
                        continue
                    popen.assert_called_once()
                    progress.assert_called_once_with(result.state, for_recovery=True)
                    arguments = create_generation_parser().parse_args(
                        popen.call_args.args[0][1:]
                    )
                    self.assertEqual(arguments.queue_ids, expected)
                    self.assertEqual(arguments.speaker_announcements, mode)
                    self.assertFalse(arguments.regenerate_existing)

    def test_inspect_admits_saved_state_before_trusting_result_counters(self):
        with TemporaryDirectory() as directory:
            _job, inputs, saved, rows = fixture(Path(directory))
            state = generation_database.read_state(saved.state)
            state["items"]["foreign"] = state["items"].pop(rows[0]["queue_id"])
            generation_database.write_state(saved.state, state)
            worker = OfflineGenerationWorker(command=("worker",))
            with self.assertRaisesRegex(OfflineGenerationError, "unknown queue_id"):
                worker.inspect(inputs)
            _other, plan = generation_inputs(Path(directory) / "plan")
            with patch.object(worker, "_execute") as execute:
                for selection in (None, (rows[1]["queue_id"],)):
                    with (
                        self.subTest(selection=selection),
                        self.assertRaisesRegex(
                            OfflineGenerationError, "unknown queue IDs"
                        ),
                    ):
                        worker.generate(inputs, plan, queue_ids=selection)
                execute.assert_not_called()

    def test_omitted_audio_event_does_not_hide_unfinished_dialogue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _job, inputs, saved, rows = fixture(root, include_omission=True)
            _other, plan = generation_inputs(root / "plan")
            state = generation_database.read_state(saved.state)
            key = rows[0]["queue_id"]
            approved = state["items"].pop(key)
            generation_database.write_state(saved.state, state)
            worker = OfflineGenerationWorker(command=("worker",))
            with (
                patch.object(worker, "_execute") as execute,
                patch(
                    "vntts.pregeneration.jobs.generation.estimate_generation_resources",
                    side_effect=AssertionError,
                ),
            ):
                self.assertIs(worker.generate(inputs, plan), execute.return_value)
                state["items"][key] = approved
                generation_database.write_state(saved.state, state)
                completed = worker.generate(inputs, plan)
                self.assertEqual(
                    completed, _load_result(inputs.output_directory, inputs)
                )
                self.assertEqual(completed.total, inputs.progress_items)
                self.assertEqual(
                    (completed.generated, completed.live_fallbacks), (1, 1)
                )
            execute.assert_called_once()

    def test_moss_generation_uses_the_in_process_retained_backend(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generation_input, plan = generation_inputs(
                root, backend="moss-tts", model="model-id"
            )
            output = root / f"generation-output-{generation_input.identity[:16]}"
            expected = OfflineGenerationResult(
                output,
                output / "generation-state.sqlite3",
                3,
                0,
                0,
            )
            backend_factory = Mock()
            popen = Mock()
            worker = OfflineGenerationWorker(
                command=("worker",),
                popen_factory=popen,
                backend_factory=backend_factory,
            )
            cancellation = Event()
            snapshots = []
            calls = 0
            open_text = path_safety.open_regular_text

            def reject_state_poll(path, *args, **kwargs):
                if Path(path).name == "generation-state.sqlite3":
                    raise AssertionError("disk poll")
                return open_text(path, *args, **kwargs)

            def generate_with_progress(_parsed, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    snapshots.append(worker.inspect_progress(generation_input))
                    return
                self.assertNotIn("progress_callback", kwargs)
                progress = kwargs["progress_observer"]
                state = {
                    "queue_sha256": generation_input.queue_sha256,
                    "items": {
                        "one": {
                            "status": "approved",
                            "review_status": "approved",
                            "line_id": "first",
                        }
                    },
                    "active": {
                        "phase": "publishing",
                        "runtime_status": "GPU: RTX 2070 SUPER",
                        "runtime_worker_pid": os.getpid(),
                    },
                }
                progress(_generation_progress_event(state, state["items"], None))
                snapshots.append(worker.inspect_progress(generation_input))
                state["items"]["two"] = {
                    "status": "approved",
                    "review_status": "approved",
                    "line_id": "second",
                }
                snapshots.append(worker.inspect_progress(generation_input))
                progress(_generation_progress_event(state, state["items"], ("two",)))
                snapshots.append(worker.inspect_progress(generation_input))

            with (
                patch(
                    "vntts.authoring.cli_generation.run_generation",
                    side_effect=generate_with_progress,
                ) as run_generation,
                patch(
                    "vntts.pregeneration.jobs.generation._load_result",
                    return_value=expected,
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                    return_value=(),
                ),
                patch.object(path_safety, "open_regular_text", reject_state_poll),
            ):
                result = worker.generate(
                    generation_input, plan, cancel_event=cancellation
                )
                snapshots.append(worker.inspect_progress(generation_input))
                worker.generate(generation_input, plan, cancel_event=cancellation)

        popen.assert_not_called()
        self.assertIs(result, expected)
        local_factory = run_generation.call_args.kwargs["backend_factory"]
        local_factory("moss-tts", CharacterVoiceRegistry(), Path("cache"))
        self.assertFalse(backend_factory.call_args.kwargs["allow_download"])
        self.assertIsNotNone(run_generation.call_args.kwargs["startup_progress"])
        self.assertIs(run_generation.call_args.kwargs["cancellation"], cancellation)
        self.assertEqual([value.generated for value in snapshots], [1, 1, 2, 2, 2])
        self.assertEqual(snapshots[0].active_phase, "publishing")
        self.assertIn("RTX 2070 SUPER", snapshots[0].runtime_status)

    def test_in_process_generation_uses_incremental_events_without_state_conversion(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, plan = generation_inputs(root, backend="moss-tts", model="model-id")
            write_queue(inputs.queue, [queue_item(str(index)) for index in range(6)])
            inputs = replace(
                inputs,
                queue_sha256=sha256_file(inputs.queue),
                queue_items=6,
                ready_items=6,
            )
            worker = OfflineGenerationWorker(backend_factory=Mock())
            events = []
            snapshots = []

            def generate(_parsed, **options):
                self.assertNotIn("progress_callback", options)
                observer = options["progress_observer"]

                def observe(event):
                    events.append(event)
                    observer(event)
                    snapshots.append(worker.inspect_progress(inputs))

                return run_bulk_generation(
                    inputs.queue,
                    inputs.output_directory,
                    SyntheticRenderer(),
                    provider="synthetic",
                    model="synthetic-v1",
                    progress_observer=observe,
                )

            with (
                patch(
                    "vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"
                ),
                patch(
                    "vntts.authoring.cli_generation.run_generation",
                    side_effect=generate,
                ),
                patch("vntts.pregeneration.jobs.generation._load_result"),
                patch(
                    "vntts.pregeneration.jobs.generation.generation_state_items",
                    side_effect=AssertionError("full state conversion"),
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._progress_readiness_stamp",
                    return_value=((), True),
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                    return_value=("source",),
                ) as static_ready,
            ):
                worker.generate(inputs, plan)

            static_ready.assert_called_once_with(
                inputs.story_index, inputs.story_index_sha256
            )
            self.assertTrue(events[0].reset)
            self.assertEqual(len(events), 1 + 4 * 6)
            self.assertEqual(sum(len(event.items) for event in events), 6)
            for previous, current, event in zip(
                snapshots[:-1], snapshots[1:], events[1:], strict=True
            ):
                if not event.items:
                    self.assertIs(previous.ready_line_ids, current.ready_line_ids)
            self.assertEqual(snapshots[-1].generated, 6)
            self.assertEqual(
                snapshots[-1].ready_line_ids,
                tuple(sorted(("source", *(f"line:{index}" for index in range(6))))),
            )

    def test_incremental_progress_retries_cancellation_duplicate_lines_and_reset(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            worker = OfflineGenerationWorker(backend_factory=Mock())
            queue_sha256 = inputs.queue_sha256
            with (
                patch(
                    "vntts.pregeneration.jobs.generation._progress_readiness_stamp",
                    return_value=((), True),
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                    return_value=("source",),
                ) as static_ready,
            ):
                worker._record_progress(
                    GenerationProgressEvent(
                        queue_sha256,
                        None,
                        (
                            GenerationProgressItem("one", "approved", "shared"),
                            GenerationProgressItem("two", "generated", "shared"),
                            GenerationProgressItem("failed", "failed", None),
                            GenerationProgressItem("cancelled", "cancelled", None),
                            GenerationProgressItem("omitted", "omitted", None),
                        ),
                        reset=True,
                    ),
                    inputs,
                )
                initial = worker.inspect_progress(inputs)
                self.assertEqual(
                    (initial.generated, initial.failed, initial.other_terminal),
                    (2, 1, 1),
                )
                worker._record_progress(
                    GenerationProgressEvent(
                        queue_sha256,
                        {"phase": "retrying"},
                        (GenerationProgressItem("one", "failed", None),),
                    ),
                    inputs,
                )
                retrying = worker.inspect_progress(inputs)
                self.assertEqual((retrying.generated, retrying.failed), (1, 2))
                self.assertEqual(retrying.ready_line_ids, ("shared", "source"))
                worker._record_progress(
                    GenerationProgressEvent(
                        queue_sha256,
                        None,
                        (GenerationProgressItem("two", "cancelled", None),),
                    ),
                    inputs,
                )
                cancelled = worker.inspect_progress(inputs)
                self.assertEqual((cancelled.generated, cancelled.failed), (0, 2))
                self.assertEqual(cancelled.ready_line_ids, ("source",))
                worker._record_progress(
                    GenerationProgressEvent(
                        queue_sha256,
                        None,
                        (GenerationProgressItem("failed", "approved", "repaired"),),
                    ),
                    inputs,
                )
                recovered = worker.inspect_progress(inputs)
                self.assertEqual((recovered.generated, recovered.failed), (1, 1))
                self.assertEqual(recovered.ready_line_ids, ("repaired", "source"))
                worker._record_progress(
                    GenerationProgressEvent(
                        queue_sha256,
                        None,
                        (GenerationProgressItem("cancelled", "cancelled", None),),
                        reset=True,
                    ),
                    inputs,
                )
                reset = worker.inspect_progress(inputs)
                self.assertEqual(reset.completed, 0)
                self.assertEqual(reset.ready_line_ids, ("source",))
            self.assertEqual(static_ready.call_count, 2)

    def test_incremental_progress_separates_live_fallbacks_and_skipped_work(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            worker = OfflineGenerationWorker(backend_factory=Mock())
            with patch(
                "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                return_value=(),
            ):
                worker._record_progress(
                    GenerationProgressEvent(
                        inputs.queue_sha256,
                        None,
                        (
                            GenerationProgressItem("fallback", "live_fallback", None),
                            GenerationProgressItem("omitted", "omitted", None),
                            GenerationProgressItem("skipped", "not_reproducible", None),
                        ),
                        reset=True,
                    ),
                    inputs,
                )
                progress = worker.inspect_progress(inputs)
                self.assertEqual(
                    (progress.other_terminal, progress.live_fallbacks), (3, 1)
                )
                self.assertEqual(progress.completed, 3)
                for status, expected in (
                    ("live_fallback", (3, 1)),
                    ("omitted", (3, 0)),
                    ("live_fallback", (3, 1)),
                    ("failed", (2, 0)),
                ):
                    with self.subTest(status=status):
                        worker._record_progress(
                            GenerationProgressEvent(
                                inputs.queue_sha256,
                                None,
                                (GenerationProgressItem("fallback", status, None),),
                            ),
                            inputs,
                        )
                        progress = worker.inspect_progress(inputs)
                        self.assertEqual(
                            (progress.other_terminal, progress.live_fallbacks), expected
                        )
                        self.assertEqual(progress.completed, 3)
                worker._record_progress(
                    GenerationProgressEvent(inputs.queue_sha256, None, reset=True),
                    inputs,
                )
                self.assertEqual(worker.inspect_progress(inputs).live_fallbacks, 0)

    def test_progress_retries_transient_source_errors_without_a_reset(self):
        for failure in ("story", "evidence"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                inputs, _plan = generation_inputs(Path(directory))
                story = write_story_index(inputs.directory)
                inputs = replace(inputs, story_index_sha256=sha256_file(story))
                worker = OfflineGenerationWorker(backend_factory=Mock())
                target = (
                    "vntts.pregeneration.jobs.generation.sha256_file"
                    if failure == "story"
                    else "vntts.reading.content.original_speech.read_regular_bytes"
                )
                with (
                    patch(
                        "vntts.pregeneration.jobs.generation._progress_readiness_stamp",
                        return_value=((), True),
                    ),
                    patch(target, side_effect=OSError("busy")),
                ):
                    worker._record_progress(
                        GenerationProgressEvent(inputs.queue_sha256, None, reset=True),
                        inputs,
                    )
                    self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ())
                with patch(
                    "vntts.pregeneration.jobs.generation._progress_readiness_stamp",
                    return_value=((), True),
                ):
                    worker._record_progress(
                        GenerationProgressEvent(inputs.queue_sha256, None), inputs
                    )
                    self.assertEqual(
                        worker.inspect_progress(inputs).ready_line_ids,
                        ("reverse1999:1",),
                    )

    def test_interrupted_notification_reloads_committed_progress(self):
        with TemporaryDirectory() as directory:
            inputs, _, state = cold_progress_inputs(Path(directory))
            _, plan = generation_inputs(
                Path(directory) / "plan", backend="moss-tts", model="model-id"
            )
            worker = OfflineGenerationWorker(backend_factory=Mock())

            def fail_after_commit(_parsed, **options):
                options["progress_observer"](
                    GenerationProgressEvent(
                        inputs.queue_sha256, {"phase": "publishing"}, reset=True
                    )
                )
                state["items"]["new"] = {
                    "status": "generated",
                    "review_status": "pending_review",
                    "line_id": "new",
                }
                generation_database.write_state(
                    generation_database.state_path(inputs.output_directory),
                    state,
                    changed_items=("new",),
                )
                raise BulkGenerationError("lost lease")

            with (
                patch(
                    "vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"
                ),
                patch(
                    "vntts.authoring.cli_generation.run_generation",
                    side_effect=fail_after_commit,
                ),
                self.assertRaisesRegex(OfflineGenerationError, "lost lease"),
            ):
                worker.generate(inputs, plan)
            current = worker.inspect_progress(inputs)
            self.assertIsNone(current.active_phase)
            self.assertEqual(current.generated, 2)

    def test_incremental_static_readiness_rechecks_source_changes_and_windows(self):
        for platform in ("darwin", "win32"):
            for changed in ("story-index.jsonl", "source-audio-semantic-evidence.json"):
                with (
                    self.subTest(platform=platform, changed=changed),
                    TemporaryDirectory() as directory,
                ):
                    inputs, _plan = generation_inputs(Path(directory))
                    inputs.story_index.write_bytes(b"original")
                    evidence = inputs.story_index.with_name(
                        "source-audio-semantic-evidence.json"
                    )
                    evidence.write_bytes(b"original")
                    target = inputs.story_index.with_name(changed)
                    original = target.stat()
                    worker = OfflineGenerationWorker(backend_factory=Mock())
                    with (
                        # Model both fine POSIX ctime and unreliable file signatures.
                        patch(
                            "vntts.pregeneration.jobs.generation.reusable_file_signature",
                            side_effect=(
                                lambda path: (path.stat().st_size, path.read_bytes())
                            )
                            if platform == "darwin"
                            else (lambda path: None),
                        ),
                        patch(
                            "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                            side_effect=[("source",), ()],
                        ) as static_ready,
                    ):
                        worker._record_progress(
                            GenerationProgressEvent(
                                inputs.queue_sha256, None, reset=True
                            ),
                            inputs,
                        )
                        self.assertEqual(
                            worker.inspect_progress(inputs).ready_line_ids, ("source",)
                        )
                        target.write_bytes(b"modified")
                        os.utime(
                            target, ns=(original.st_atime_ns, original.st_mtime_ns)
                        )
                        worker._record_progress(
                            GenerationProgressEvent(
                                inputs.queue_sha256, {"phase": "validating"}
                            ),
                            inputs,
                        )
                        self.assertEqual(
                            worker.inspect_progress(inputs).ready_line_ids, ()
                        )
                        self.assertEqual(static_ready.call_count, 2)

    def test_incremental_static_readiness_checks_symlink_targets(self):
        for filename in ("story-index.jsonl", "source-audio-semantic-evidence.json"):
            with self.subTest(filename=filename), TemporaryDirectory() as directory:
                inputs, _plan = generation_inputs(Path(directory))
                inputs.story_index.write_bytes(b"original")
                evidence = inputs.story_index.with_name(
                    "source-audio-semantic-evidence.json"
                )
                evidence.write_bytes(b"original")
                linked = inputs.story_index.with_name(filename)
                target = linked.with_name("target-" + filename)
                linked.replace(target)
                symlink_or_skip(linked, target)
                worker = OfflineGenerationWorker(backend_factory=Mock())
                with (
                    patch(
                        "vntts.pregeneration.jobs.generation.sys",
                        SimpleNamespace(platform="darwin", executable=sys.executable),
                    ),
                    patch(
                        "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                        side_effect=[("source",), ()],
                    ) as static_ready,
                ):
                    worker._record_progress(
                        GenerationProgressEvent(inputs.queue_sha256, None, reset=True),
                        inputs,
                    )
                    target.write_bytes(b"modified")
                    worker._record_progress(
                        GenerationProgressEvent(
                            inputs.queue_sha256, {"phase": "validating"}
                        ),
                        inputs,
                    )
                    self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ())
                self.assertEqual(static_ready.call_count, 2)

    def test_incremental_static_readiness_rejects_sources_changed_during_check(self):
        with TemporaryDirectory() as directory:
            inputs, _plan = generation_inputs(Path(directory))
            inputs.story_index.write_bytes(b"original")
            worker = OfflineGenerationWorker(backend_factory=Mock())

            def changing_source(*_args):
                inputs.story_index.write_bytes(b"changed during check")
                return ("source",)

            with patch(
                "vntts.pregeneration.jobs.generation._static_ready_line_ids",
                side_effect=changing_source,
            ):
                worker._record_progress(
                    GenerationProgressEvent(inputs.queue_sha256, None, reset=True),
                    inputs,
                )
            self.assertEqual(worker.inspect_progress(inputs).ready_line_ids, ())

    def test_stalled_second_retry_progress_callback_is_captured_until_cancel_settles(
        self,
    ):
        from vntts.pregeneration.jobs.stall import GenerationStallWatchdog

        entered = Event()
        release = Event()
        captured = Event()
        cancellation = Event()
        snapshots = []
        errors = []

        with TemporaryDirectory() as directory:
            inputs, plan = generation_inputs(
                Path(directory), backend="moss-tts", model="model-id"
            )
            worker = OfflineGenerationWorker(backend_factory=Mock())

            def progress_callback(_state, _inputs):
                entered.set()
                release.wait(3)

            def render(_parsed, **kwargs):
                kwargs["progress_observer"](
                    GenerationProgressEvent(
                        inputs.queue_sha256,
                        {"phase": "generating", "attempt": 2, "seed": 1},
                    )
                )

            def record(**details):
                snapshots.append(details)
                captured.set()

            def generate():
                try:
                    worker.generate(inputs, plan, cancellation)
                except BaseException as error:
                    errors.append(error)

            with (
                patch(
                    "vntts.pregeneration.jobs.generation._ensure_remaining_disk_space"
                ),
                patch.object(worker, "_record_progress", side_effect=progress_callback),
                patch(
                    "vntts.authoring.cli_generation.run_generation", side_effect=render
                ),
                patch.object(GenerationStallWatchdog, "STALL_SECONDS", 0.02),
                patch.object(GenerationStallWatchdog, "CANCEL_SECONDS", 0.02),
                patch.object(GenerationStallWatchdog, "POLL_SECONDS", 0.005),
                patch(
                    "vntts.pregeneration.jobs.stall.record_generation_stall",
                    side_effect=record,
                ),
            ):
                thread = Thread(target=generate)
                thread.start()
                try:
                    self.assertTrue(entered.wait(2))
                    self.assertTrue(captured.wait(2))
                    self.assertFalse(snapshots[-1]["cancellation_requested"])
                    captured.clear()
                    cancellation.set()
                    self.assertTrue(captured.wait(2))
                    self.assertTrue(snapshots[-1]["cancellation_requested"])
                finally:
                    release.set()
                    thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], OfflineGenerationCancelled)
            self.assertEqual(snapshots[0]["attempt"], 2)
            frames = next(t["frames"] for t in snapshots[0]["threads"] if t["worker"])
            self.assertIn("progress_callback", [f["function"] for f in frames])
            self.assertIn("_execute", [f["function"] for f in frames])

    def test_pocket_cloning_worker_uses_local_capability_without_access_flag(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(Path(temporary_directory))
            plan = replace(plan, pocket_voice_cloning=True)

            arguments = OfflineGenerationWorker(command=("worker",))._base_arguments(
                generation_input,
                plan,
                generation_input.directory.parent / "output",
            )

        self.assertNotIn("--allow-gated-model-access", arguments)

    def test_xtts_terms_acceptance_reaches_isolated_worker(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(
                Path(temporary_directory), backend="coqui-xtts"
            )
            plan = replace(plan, xtts_terms_accepted=True, synthesis_language="ru")
            arguments = OfflineGenerationWorker(command=("worker",))._base_arguments(
                generation_input,
                plan,
                generation_input.directory.parent / "output",
            )

        self.assertIn("--accept-xtts-terms", arguments)
        self.assertEqual(arguments[arguments.index("--language") + 1], "ru")

    def test_selection_jobs_share_one_content_addressed_synthesis_cache(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "jobs"
            first_input, first_plan = generation_inputs(root / ("a" * 24))
            second_input, second_plan = generation_inputs(root / ("b" * 24))
            worker = OfflineGenerationWorker(command=("worker",))

            first = worker._base_arguments(
                first_input,
                first_plan,
                first_input.directory.parent / "output",
            )
            second = worker._base_arguments(
                second_input,
                second_plan,
                second_input.directory.parent / "output",
            )

        first_cache = first[first.index("--cache-directory") + 1]
        second_cache = second[second.index("--cache-directory") + 1]
        self.assertEqual(first_cache, str(root / "synthesis-cache"))
        self.assertEqual(second_cache, first_cache)

    def test_pocket_generation_uses_one_unseeded_attempt(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(Path(temporary_directory))
            process = FinishedProcess(2, stderr="details\nmodel unavailable\n")
            popen = Mock(return_value=process)

            with self.assertRaisesRegex(OfflineGenerationError, "model unavailable"):
                OfflineGenerationWorker(
                    command=("worker",), popen_factory=popen
                ).generate(generation_input, plan)

        arguments = popen.call_args.args[0]
        environment = popen.call_args.kwargs["env"]
        self.assertEqual(environment["VNTTS_SPEECH_LOCAL_ASSETS_ONLY"], "1")
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")
        self.assertEqual(environment["TRANSFORMERS_OFFLINE"], "1")
        retries = arguments.index("--retries")
        self.assertEqual(arguments[retries + 1], "0")
        profile = arguments.index("--generation-profile")
        self.assertEqual(arguments[profile + 1], "default")

    def test_repair_scopes_one_typed_batch_without_regenerating_successes(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generation_input, plan = generation_inputs(
                root, backend="moss-tts", model="model-id"
            )
            generation_input = replace(
                generation_input,
                audio_event_projection_queue_ids=("two",),
            )
            output = generation_input.directory.parent / (
                f"generation-output-{generation_input.identity[:16]}"
            )
            output.mkdir()
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": generation_input.queue_sha256,
                    "items": {},
                },
            )
            generation_result = OfflineGenerationResult(
                output,
                output / "generation-state.sqlite3",
                1,
                2,
                0,
            )
            popen = Mock(return_value=FinishedProcess())
            worker = OfflineGenerationWorker(command=("worker",), popen_factory=popen)
            state = {
                "items": {
                    "one": {"status": "generated", "review_status": "pending_review"}
                }
            }

            with patch(
                "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                return_value=state,
            ):
                worker.repair(
                    generation_input,
                    plan,
                    generation_result,
                    action="sentence_boundary_segmentation",
                    queue_ids=("two", "one"),
                )

        self.assertEqual(popen.call_count, 2)
        parser = create_generation_parser()
        ordinary, projection = (
            parser.parse_args(call.args[0][1:]) for call in popen.call_args_list
        )
        self.assertEqual(ordinary.queue_ids, ["one"])
        self.assertIsNone(ordinary.audio_event_spoken_projection_queue_ids)
        self.assertEqual(projection.queue_ids, ["two"])
        self.assertEqual(projection.audio_event_spoken_projection_queue_ids, ["two"])
        for arguments, selected in ((ordinary, "one"), (projection, "two")):
            self.assertEqual(arguments.sentence_segment_failed, [selected])
            self.assertEqual(arguments.retries, 0)
            self.assertFalse(arguments.regenerate_existing)
            self.assertTrue(arguments.approve_validated_audio)

    def test_pre_cancelled_generation_does_not_start_a_worker(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(Path(temporary_directory))
            process = RunningProcess()
            popen = Mock(return_value=process)
            cancellation = Event()
            cancellation.set()

            with self.assertRaises(OfflineGenerationCancelled):
                OfflineGenerationWorker(
                    command=("worker",), popen_factory=popen
                ).generate(generation_input, plan, cancellation)

        popen.assert_not_called()
        self.assertFalse(process.terminated)
        self.assertFalse(process.killed)

    def test_offline_fallback_repair_uses_exact_pocket_option(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            generation_input, plan = generation_inputs(root)
            output = root / f"generation-output-{generation_input.identity[:16]}"
            output.mkdir()
            state = output / "generation-state.sqlite3"
            replace_generation_state(
                state,
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": STATE_VERSION,
                    "queue_sha256": generation_input.queue_sha256,
                    "items": {},
                },
            )
            result = OfflineGenerationResult(output, state, 1, 2, 0)
            popen = Mock(return_value=FinishedProcess())
            worker = OfflineGenerationWorker(command=("worker",), popen_factory=popen)

            with patch(
                "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                return_value={
                    "items": {
                        "a": {"status": "generated", "review_status": "pending_review"}
                    }
                },
            ):
                worker.repair(
                    generation_input,
                    plan,
                    result,
                    action="offline_fallback_backend",
                    queue_ids=("a", "b"),
                )

        arguments = create_generation_parser().parse_args(popen.call_args.args[0][1:])
        self.assertEqual(arguments.queue_ids, ["a", "b"])
        self.assertEqual(arguments.offline_fallback_failed, ["a", "b"])
        self.assertEqual(arguments.retries, 0)

    def test_running_cancellation_terminates_the_owned_worker(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(Path(temporary_directory))
            process = RunningProcess()
            cancellation = Event()

            def cancel_while_waiting(timeout=None):
                cancellation.set()
                return RunningProcess.communicate(process, timeout)

            with (
                patch.object(process, "communicate", side_effect=cancel_while_waiting),
                self.assertRaises(OfflineGenerationCancelled) as raised,
            ):
                OfflineGenerationWorker(
                    command=("worker",), popen_factory=Mock(return_value=process)
                ).generate(generation_input, plan, cancellation)

        self.assertTrue(process.terminated)
        self.assertFalse(process.killed)
        self.assertTrue(raised.exception.__suppress_context__)

    def test_communicate_failure_terminates_the_owned_worker(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, plan = generation_inputs(Path(temporary_directory))
            process = FailingProcess()

            with self.assertRaisesRegex(OSError, "captured output failed"):
                OfflineGenerationWorker(
                    command=("worker",), popen_factory=Mock(return_value=process)
                ).generate(generation_input, plan)

        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)

    def test_frozen_app_uses_hidden_generation_worker(self):
        worker = OfflineGenerationWorker()

        with patch.object(sys, "frozen", True, create=True):
            command = worker.command()

        self.assertEqual(command, (sys.executable, "--offline-generation-worker"))

    def test_source_app_uses_generation_only_worker(self):
        self.assertEqual(
            OfflineGenerationWorker().command(),
            (sys.executable, "-m", "vntts.authoring.cli_generation"),
        )


if __name__ == "__main__":
    unittest.main()
