import hashlib
import itertools
import json
import os
import socket
import sqlite3
import unittest
import wave
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np
from vntts_artifacts.atomic_io import atomic_write_json
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import write_voice_generation_queue

import vntts.authoring.bulk_generation as bulk_module
import vntts.authoring.generation_failures as failure_module
import vntts.authoring.generation_fallback as fallback_module
import vntts.authoring.generation_lease as generation_lease_module
import vntts.authoring.generation_manifest as manifest_module
import vntts.authoring.generation_review as review_module
import vntts.authoring.generation_state as state_module
from tests.authoring_fixtures import tree_hashes
from tests.bulk_generation_fixtures import (
    SyntheticRenderer,
    audio_samples,
    queue_item,
    write_queue,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database, path_safety
from vntts.advisory_lock import exclusive_advisory_lock
from vntts.audio.cache import PersistentAudioCache
from vntts.authoring.bulk_generation import (
    STATE_SCHEMA,
    BulkGenerationError,
    load_generation_state,
    recover_unavailable_generation_audio,
    run_bulk_generation,
)
from vntts.authoring.cli import create_parser
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.cli_generation import run_generation as run_cli_generation
from vntts.authoring.failed_audio import read_failed_audio
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.generation_failures import (
    generation_failure_repair_plan,
    generation_failure_report,
)
from vntts.authoring.generation_fallback import (
    authorize_live_fallback,
)
from vntts.authoring.generation_review import (
    generation_review_authorities,
    generation_review_authority,
    review_generation_item,
)
from vntts.authoring.generation_state import (
    control_directory_digest,
    load_generation_queue_snapshot,
    validate_synthesis_controls,
)
from vntts.authoring.missing_voice_policy import NARRATOR_ROLES, MissingVoicePolicy
from vntts.authoring.silence_evidence import (
    SilenceFailureEvidenceError,
    load_silence_failure_evidence,
)
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.process_status import process_started_at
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
from vntts.support import PerformanceLog


class CacheAwareSyntheticRenderer:
    name = "pocket-tts"
    model_name = "pocket-tts"

    def __init__(self, cache_root):
        self.cache = PersistentAudioCache(
            Path(cache_root) / "audio", sample_rate=16_000
        )
        self.fresh_renders = 0
        self.stop_calls = 0

    def synthesis_key(self, request):
        return self.cache.key(
            backend=self.name,
            model=self.model_name,
            voice=request.voice,
            text=request.text,
            settings={
                "generation_profile": request.generation_profile,
                "seed": request.seed,
            },
        )

    def render(self, request):
        key = self.synthesis_key(request)
        pcm = (
            self.cache.get(key)
            if request.cache_policy is SynthesisCachePolicy.USE
            else None
        )
        cache_source = "persistent-cache" if pcm is not None else "fresh-generation"
        if pcm is None:
            self.fresh_renders += 1
            pcm = audio_samples()
            if request.cache_policy is not SynthesisCachePolicy.BYPASS:
                self.cache.put(key, pcm)

        def produce():
            yield SynthesisChunk(pcm, 16_000, 0, 1.0)
            return SynthesisResult(
                pcm=pcm,
                sample_rate=16_000,
                completion=SynthesisCompletion.COMPLETE,
                limits=SynthesisLimits(256, 180.0),
                timing=SynthesisTiming(0.0, 0.0),
                diagnostics=SynthesisDiagnostics(
                    backend=self.name,
                    cache_source=cache_source,
                    generation_profile=request.generation_profile,
                    seed=request.seed,
                    chunk_count=1,
                    sample_count=len(pcm),
                ),
            )

        return SynthesisChunkStream(produce())

    def stop(self):
        self.stop_calls += 1


class AuthoringBulkGenerationTest(unittest.TestCase):
    def run_generation(self, queue, output, renderer, **options):
        return run_bulk_generation(
            queue,
            output,
            renderer,
            provider="synthetic",
            model="synthetic-v1",
            generation_profile="stable",
            **options,
        )

    def approved_entries(self, state_path, *, validate_files=True):
        return manifest_module.approved_manifest_entries(
            generation_database.read_state(state_path),
            state_path.parent,
            validate_files=validate_files,
        )

    def test_generation_stage_measurements_are_bounded_and_keep_progress(self):
        log = PerformanceLog()
        events = []
        with (
            TemporaryDirectory() as directory,
            patch("vntts.support.performance_log", log),
        ):
            root = Path(directory)
            queue = write_queue(
                root / "queue.jsonl", [queue_item("one"), queue_item("two")]
            )
            renderer = SyntheticRenderer(
                inspect_state=lambda request: self.assertEqual(log.snapshot(), [])
            )
            result = self.run_generation(
                queue, root / "output", renderer, progress_observer=events.append
            )
            self.assertEqual(result.generated, 2)
            measurements = {event["operation"]: event for event in log.snapshot()}
            for phase in (
                "wav-quality",
                "wav-store",
                "render-wait",
            ):
                self.assertEqual(measurements[f"bulk-generation-{phase}"]["count"], 2)
            self.assertNotIn("bulk-generation-controls-validation", measurements)
            self.assertNotIn("bulk-generation-state-validation", measurements)
            self.assertNotIn("bulk-generation-final-validation", measurements)
            self.assertNotIn("bulk-generation-database-read", measurements)
            self.assertIn("bulk-generation-database-write", measurements)
            self.assertEqual(len(log.snapshot()), len(measurements))
            self.assertEqual(
                len({event["operation_id"] for event in measurements.values()}), 1
            )
            self.assertGreater(
                measurements["bulk-generation-progress-observer"]["count"], 2
            )
            self.assertEqual({item.status for item in events[-1].items}, {"generated"})

    def test_generation_measurements_distinguish_render_wait_from_saved_wav_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            renderer = CacheAwareSyntheticRenderer(root / "backend-cache")
            logs = []
            for name in ("first", "second"):
                log = PerformanceLog()
                with patch("vntts.support.performance_log", log):
                    run_bulk_generation(
                        queue,
                        root / name,
                        renderer,
                        provider=renderer.name,
                        model=renderer.model_name,
                        retries=0,
                        synthesis_cache_policy=SynthesisCachePolicy.USE,
                    )
                logs.append({event["operation"]: event for event in log.snapshot()})
            self.assertEqual(renderer.fresh_renders, 1)
            self.assertEqual(logs[0]["bulk-generation-render-wait"]["count"], 1)
            self.assertNotIn("bulk-generation-saved-wav-reuse", logs[0])
            self.assertNotIn("bulk-generation-render-wait", logs[1])
            self.assertEqual(logs[1]["bulk-generation-saved-wav-reuse"]["count"], 1)
            self.assertTrue(
                all(
                    log["bulk-generation-cached-wav-lookup"]["count"] == 1
                    for log in logs
                )
            )

    def test_repeated_state_loads_reuse_numerical_quality_but_keep_authority_checks(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            manifest_module._audio_quality_cache.clear()
            manifest_module._speech_quality_cache.clear()
            with (
                patch.object(
                    manifest_module,
                    "inspect_generated_wav_with_samples",
                    wraps=manifest_module.inspect_generated_wav_with_samples,
                ) as decode,
                patch.object(
                    manifest_module,
                    "measure_generated_speech_samples",
                    wraps=manifest_module.measure_generated_speech_samples,
                ) as measure,
                patch.object(
                    state_module,
                    "_validate_success_audio_event_composition",
                    wraps=state_module._validate_success_audio_event_composition,
                ) as composition,
            ):
                first = load_generation_state(result.state, queue)
                second = load_generation_state(result.state, queue)
                self.assertEqual(first, second)
                self.assertEqual(decode.call_count, 1)
                self.assertEqual(measure.call_count, 1)
                self.assertEqual(composition.call_count, 2)

    def test_queue_snapshot_uses_original_path_and_never_stages_or_reopens_data(self):
        with TemporaryDirectory() as directory:
            path = write_queue(Path(directory) / "original.jsonl", [queue_item()])
            expected = bulk_module.VoiceGenerationQueue.load(path)
            payload = path.read_bytes()
            path.unlink()
            with patch.object(Path, "open", side_effect=AssertionError("queue I/O")):
                self.assertEqual(
                    load_generation_queue_snapshot(path, payload), expected
                )
                with self.assertRaisesRegex(BulkGenerationError, "original.jsonl"):
                    load_generation_queue_snapshot(path, b"{")

    def test_state_loader_uses_queue_bytes_from_one_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue_path = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(
                queue_path, root / "output", SyntheticRenderer()
            )
            original_load = bulk_module.VoiceGenerationQueue.from_bytes

            def replace_queue_after_parse(path, payload):
                parsed = original_load(path, payload)
                write_queue(queue_path, [{**item, "speaker": "Other"}])
                return parsed

            with patch.object(
                bulk_module.VoiceGenerationQueue,
                "from_bytes",
                side_effect=replace_queue_after_parse,
            ):
                state = load_generation_state(result.state, queue_path)

            self.assertNotEqual(state["queue_sha256"], sha256_file(queue_path))
            self.assertIn(item["queue_id"], state["items"])

    def test_failure_report_uses_one_queue_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue_path = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(
                queue_path,
                root / "output",
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            original_load = bulk_module.VoiceGenerationQueue.from_bytes

            def replace_queue_after_parse(path, payload):
                queue = original_load(path, payload)
                write_queue(queue_path, [{**item, "speaker": "Other"}])
                return queue

            with patch.object(
                bulk_module.VoiceGenerationQueue,
                "from_bytes",
                side_effect=replace_queue_after_parse,
            ):
                report = generation_failure_report(result.state, queue_path)

            self.assertEqual(report["records"][0]["speaker"], item["speaker"])
            self.assertNotEqual(report["queue_sha256"], sha256_file(queue_path))

    def test_failure_report_hashes_the_state_used_for_records(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue_path = write_queue(root / "queue.jsonl", [queue_item()])
            result = self.run_generation(
                queue_path,
                root / "output",
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            state_payload = result.state.read_bytes()
            original_normalize = failure_module.normalized_failure_record

            def replace_state_after_read(item, *, text):
                result.state.write_bytes(state_payload + b" ")
                return original_normalize(item, text=text)

            with patch.object(
                failure_module,
                "normalized_failure_record",
                side_effect=replace_state_after_read,
            ):
                report = generation_failure_report(result.state, queue_path)

            self.assertEqual(
                report["state_sha256"], hashlib.sha256(state_payload).hexdigest()
            )
            self.assertNotEqual(report["state_sha256"], sha256_file(result.state))

    def test_progress_callback_follows_each_state_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            snapshots = []

            def observe(state):
                self.assertEqual(
                    generation_database.read_state(output / "generation-state.sqlite3"),
                    state,
                )
                if any(
                    item["status"] == "generated" for item in state["items"].values()
                ):
                    library = GeneratedAudioLibrary.load_optional(
                        output / "generation-state.sqlite3"
                    )
                    self.assertIsNotNone(library)
                    self.assertTrue(
                        library.has_entry(item["line_id"], item["text_sha256"])
                    )
                snapshots.append(
                    (
                        state["active"]["phase"] if state["active"] else None,
                        sum(
                            item["status"] == "generated"
                            for item in state["items"].values()
                        ),
                    )
                )

            self.run_generation(
                queue, output, SyntheticRenderer(), progress_callback=observe
            )

        self.assertIn(("generating", 0), snapshots)
        self.assertIn(("validating", 0), snapshots)
        self.assertIn(("publishing", 0), snapshots)
        self.assertIn((None, 1), snapshots)

    def test_execution_validation_and_control_writes_do_not_grow_per_item(self):
        for failed in (False, True):
            counts = []
            for size in (2, 6):
                with (
                    self.subTest(failed=failed, size=size),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    queue = write_queue(
                        root / "queue.jsonl",
                        [queue_item(str(index)) for index in range(size)],
                    )
                    renderer = SyntheticRenderer(
                        [RuntimeError("provider failed")] * size if failed else None
                    )
                    events = []
                    with (
                        patch.object(
                            bulk_module, "_state_items", wraps=bulk_module._state_items
                        ) as validate_items,
                        patch.object(
                            generation_database,
                            "_write_controls",
                            wraps=generation_database._write_controls,
                        ) as write_controls,
                    ):
                        result = self.run_generation(
                            queue,
                            root / "output",
                            renderer,
                            retries=0,
                            progress_observer=events.append,
                        )
                    self.assertEqual(
                        result.failed if failed else result.generated, size
                    )
                    self.assertTrue(events[0].reset)
                    self.assertFalse(any(event.reset for event in events[1:]))
                    self.assertEqual(sum(len(event.items) for event in events), size)
                    counts.append(
                        (validate_items.call_count, write_controls.call_count)
                    )
            self.assertEqual(counts[0], counts[1])

    def test_resume_admits_saved_state_once_and_trusts_internal_steps(self):
        for size in (2, 6):
            with self.subTest(size=size), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(
                    root / "queue.jsonl",
                    [queue_item(str(index)) for index in range(size)],
                )
                output = root / "output"
                control = root / "reference.wav"
                control.write_bytes(b"admitted control")
                options = {"control_files": {"voice_reference": control}}
                self.run_generation(
                    queue, output, SyntheticRenderer(), limit=1, **options
                )
                with (
                    patch.object(
                        state_module,
                        "_validate_state_document",
                        wraps=state_module._validate_state_document,
                    ) as validate_state,
                    patch.object(
                        generation_database,
                        "read_state",
                        wraps=generation_database.read_state,
                    ) as read_state,
                    patch.object(
                        bulk_module,
                        "sha256_control_path",
                        wraps=bulk_module.sha256_control_path,
                    ) as hash_control,
                    patch.object(
                        bulk_module,
                        "validate_generation_output",
                        side_effect=AssertionError("Owned state must not be reloaded"),
                    ),
                    patch.object(
                        bulk_module,
                        "reusable_file_signature",
                        return_value=(1, 2, 3, 4, 5, 6),
                    ),
                    patch.object(
                        bulk_module, "file_sha256", wraps=bulk_module.file_sha256
                    ) as hash_file,
                ):
                    result = self.run_generation(
                        queue, output, SyntheticRenderer(), **options
                    )
                self.assertEqual(result.generated, size - 1)
                self.assertEqual(result.skipped_existing, 1)
                self.assertEqual(validate_state.call_count, 1)
                self.assertEqual(read_state.call_count, 1)
                self.assertEqual(hash_control.call_count, 1)
                self.assertEqual(
                    [call.args[0] for call in hash_file.call_args_list],
                    [control.resolve()],
                )

    def test_exact_retry_reads_selected_evidence_and_resets_whole_story_progress(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(name) for name in ("ready", "failed", "retry", "stop")]
            queue = write_queue(root / "queue.jsonl", items)
            output = root / "output"
            initial = self.run_generation(
                queue,
                output,
                SyntheticRenderer(
                    [
                        SynthesisCompletion.COMPLETE,
                        RuntimeError("unselected failure"),
                        RuntimeError("selected failure"),
                        SynthesisCompletion.CANCELLED,
                    ]
                ),
                retries=0,
            )
            before = load_generation_state(initial.state, queue)
            selected = items[2]["queue_id"]
            control = root / "reference.wav"
            control.write_bytes(b"new reference")
            events = []
            renderer = SyntheticRenderer([RuntimeError("retry failed")])
            with patch.object(
                generation_database, "_object", wraps=generation_database._object
            ) as decoded:
                result = self.run_generation(
                    queue,
                    output,
                    renderer,
                    include_queue_ids=[selected],
                    control_files={"voice_reference": control},
                    retries=1,
                    progress_observer=events.append,
                )
            records = [json.loads(call.args[0]) for call in decoded.call_args_list]
            self.assertEqual(
                [record for record in records if "status" in record],
                [before["items"][selected]],
            )
            self.assertTrue(events[0].reset)
            self.assertCountEqual(
                [(p.queue_id, p.line_id, p.status) for p in events[0].items],
                [
                    (key, item["line_id"], bulk_module.generation_item_status(item))
                    for key, item in before["items"].items()
                ],
            )
            self.assertFalse(any(event.reset for event in events[1:]))
            self.assertEqual(
                [(p.queue_id, p.status) for event in events[1:] for p in event.items],
                [(selected, "failed"), (selected, "generated")],
            )
            self.assertEqual([request.seed for request in renderer.requests], [1, 2])
            self.assertEqual(result.failed, 1)
            after = load_generation_state(result.state, queue)
            generated = after["items"].pop(selected)
            self.assertNotIn(
                generated["synthesis_provenance_sha256"], before["synthesis_controls"]
            )
            before["items"].pop(selected)
            self.assertEqual(after["items"], before["items"])

    def test_progress_observer_receives_detached_active_and_committed_retry_deltas(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            events = []

            def observe(event):
                events.append(event)
                stored = generation_database.read_state(
                    root / "output" / "generation-state.sqlite3"
                )
                for projection in event.items:
                    self.assertEqual(
                        projection.status,
                        bulk_module.generation_item_status(
                            stored["items"][projection.queue_id]
                        ),
                    )
                if isinstance(event.active, dict):
                    event.active["phase"] = "observer mutation"
                    event.active["synthesis_configuration"]["observer mutation"] = True

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer([RuntimeError("first attempt failed")]),
                retries=1,
                progress_observer=observe,
            )
            self.assertEqual(result.generated, 1)
            self.assertEqual(
                [projection.status for event in events for projection in event.items],
                ["failed", "generated"],
            )
            stored = generation_database.read_state(result.state)
            value = stored["items"][item["queue_id"]]
            self.assertEqual(value["attempts"], 2)
            self.assertNotIn("observer mutation", value["synthesis_configuration"])

    def test_watchdog_only_observer_tracks_phases_without_projecting_items(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item("one"), queue_item("two")]
            queue = write_queue(root / "queue.jsonl", items)
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer(),
                include_queue_ids=[items[0]["queue_id"]],
            )
            events = []
            with patch.object(
                generation_database,
                "_validate_item_headers",
                wraps=generation_database._validate_item_headers,
            ) as headers:
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    include_queue_ids=[items[1]["queue_id"]],
                    progress_observer=bulk_module.SessionProgressObserver(
                        events.append, track_items=False
                    ),
                )
            self.assertIsNone(headers.call_args.kwargs["cancelled_ids"])
            self.assertEqual(
                [event.active["phase"] for event in events if event.active],
                ["generating", "validating", "publishing"],
            )
            self.assertFalse(any(event.items or event.reset for event in events))
            self.assertIsNone(events[-1].active)

    def test_callback_path_keeps_two_item_validations_per_generated_item(self):
        counts = []
        for size in (2, 6):
            with self.subTest(size=size), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(
                    root / "queue.jsonl",
                    [queue_item(str(index)) for index in range(size)],
                )
                with patch.object(
                    bulk_module, "_state_items", wraps=bulk_module._state_items
                ) as validate_items:
                    self.run_generation(
                        queue,
                        root / "output",
                        SyntheticRenderer(),
                        progress_callback=lambda state: None,
                    )
                counts.append(validate_items.call_count)
        self.assertEqual(counts[1] - counts[0], 2 * (6 - 2))

    def test_progress_callback_replacement_items_are_used_for_later_writes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = queue_item("first"), queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            self.run_generation(queue, root / "output", SyntheticRenderer(), limit=1)
            replacements = []

            def replace_items(state):
                self.assertIn(first["queue_id"], state["items"])
                if state["active"] and state["active"]["phase"] == "publishing":
                    state["items"] = dict(state["items"])
                    replacements.append(state["items"])
                    state["synthesis_controls"]["f" * 64] = []

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(),
                include_queue_ids=[second["queue_id"]],
                progress_callback=replace_items,
            )
            persisted = generation_database.read_state(result.state)
            self.assertEqual(len(replacements), 1)
            self.assertEqual(replacements[0], persisted["items"])
            self.assertEqual(
                set(replacements[0]), {first["queue_id"], second["queue_id"]}
            )
            self.assertIn("f" * 64, persisted["synthesis_controls"])

    def test_progress_callback_replacement_is_retained_when_callback_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])

            def replace_then_fail(state):
                if state["active"] and state["active"]["phase"] == "publishing":
                    state["items"] = dict(state["items"])
                    raise RuntimeError("callback failed")

            events = []
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(),
                retries=0,
                progress_callback=replace_then_fail,
                progress_observer=events.append,
            )
            persisted = generation_database.read_state(result.state)
            self.assertEqual(result.failed, 1)
            self.assertEqual(len(persisted["items"]), 1)
            failure = next(iter(persisted["items"].values()))
            self.assertEqual(failure["status"], "failed")
            self.assertEqual(failure["last_error"], "callback failed")
            self.assertTrue(all(event.reset for event in events))
            self.assertEqual(events[-1].items[0].status, "failed")

    def test_progress_callback_malformed_items_are_not_persisted(self):
        for replace in (False, True):
            with self.subTest(replace=replace), TemporaryDirectory() as directory:
                root = Path(directory)
                queue = write_queue(root / "queue.jsonl", [queue_item()])
                renderer = SyntheticRenderer()

                def corrupt_items(state):
                    if state["active"]:
                        if replace:
                            state["items"] = []
                        else:
                            state["items"]["malformed"] = []

                with self.assertRaisesRegex(BulkGenerationError, "items are malformed"):
                    self.run_generation(
                        queue,
                        root / "output",
                        renderer,
                        progress_callback=corrupt_items,
                    )
                self.assertEqual(len(renderer.requests), 1)
                persisted = generation_database.read_state(
                    root / "output" / "generation-state.sqlite3"
                )
                self.assertEqual(persisted["items"], {})

    def test_persists_active_before_render_and_resumes_exact_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            observed = {}

            def inspect_state(_request):
                state = generation_database.read_state(
                    output / "generation-state.sqlite3"
                )
                observed.update(state["active"])

            renderer = SyntheticRenderer(inspect_state=inspect_state)
            renderer.runtime_status = "GPU: test accelerator; auxiliary model: CPU"
            first = self.run_generation(queue, output, renderer, seed=7)
            second = self.run_generation(queue, output, renderer, seed=7)
            state = load_generation_state(first.state, queue)
            approved_entries = self.approved_entries(first.state)
            progress_library = GeneratedAudioLibrary.load_optional(first.state)
            self.assertIsNotNone(progress_library)
            self.assertTrue(
                progress_library.has_entry(item["line_id"], item["text_sha256"])
            )
            result = state["items"][item["queue_id"]]
            audio = output / result["path"]
            audio_hash = sha256_file(audio)

        self.assertEqual(observed["phase"], "generating")
        self.assertIn("GPU: test accelerator", observed["runtime_status"])
        self.assertEqual(observed["generation_owner_pid"], os.getpid())
        self.assertIsNone(observed["runtime_worker_pid"])
        self.assertEqual(observed["attempt"], 1)
        self.assertEqual(observed["total_attempts"], 1)
        self.assertEqual(observed["seed"], 7)
        self.assertEqual(first.generated, 1)
        self.assertEqual(second.generated, 0)
        self.assertEqual(second.skipped_existing, 1)
        self.assertEqual(len(renderer.requests), 1)
        self.assertEqual(renderer.requests[0].cache_policy.value, "bypass")
        self.assertEqual(result["status"], "generated")
        self.assertEqual(result["review_status"], "pending_review")
        self.assertEqual(result["file_sha256"], audio_hash)
        self.assertEqual(result["quality"]["sample_rate"], 16_000)
        self.assertEqual(approved_entries, [])
        self.assertTrue(progress_library.runtime_progress)
        self.assertEqual(
            progress_library.index.metadata["source_queue_sha256"],
            state["queue_sha256"],
        )
        self.assertEqual(len(progress_library.index.entries), 1)
        self.assertEqual(
            progress_library.index.entries[0].review_status, "pending_review"
        )
        self.assertEqual(progress_library.index.entries[0].line_id, item["line_id"])

    def test_post_render_progress_refreshes_worker_device_and_pid(self):
        for device, exit_code, expected_status, expected_pid in (
            ("cuda", None, "Compute: CUDA (new accelerator)", 202),
            ("cuda", 0, "Compute: engine not running.", None),
            (
                "unknown",
                None,
                "Compute device: unknown (not reported by the engine yet).",
                202,
            ),
        ):
            with self.subTest(device=device, exit_code=exit_code):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    queue = write_queue(root / "queue.jsonl", [queue_item()])
                    output = root / "output"
                    observed = {}

                    def replace_worker(_request):
                        renderer.health = {
                            "device": device,
                            "accelerator": {"name": "new accelerator"},
                        }
                        renderer.process = Mock(
                            pid=202, poll=Mock(return_value=exit_code)
                        )

                    def observe(event):
                        if isinstance(event.active, dict):
                            active = event.active
                            observed[active["phase"]] = (
                                active["runtime_status"],
                                active["runtime_worker_pid"],
                            )
                            stored = generation_database.read_state(
                                output / "generation-state.sqlite3"
                            )
                            self.assertEqual(stored["active"], active)

                    renderer = SyntheticRenderer(inspect_state=replace_worker)
                    renderer.health = {"device": "cpu"}
                    renderer.process = Mock(pid=101, poll=Mock(return_value=None))
                    result = self.run_generation(
                        queue, output, renderer, progress_observer=observe
                    )

                    self.assertEqual(result.generated, 1)
                    self.assertEqual(
                        observed,
                        {
                            "generating": ("Compute: CPU", 101),
                            "validating": (expected_status, expected_pid),
                            "publishing": (expected_status, expected_pid),
                        },
                    )

    def test_rendered_wav_decodes_once_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            with (
                patch("wave.open", wraps=wave.open) as wav_open,
                patch.object(
                    bulk_module,
                    "inspect_generated_wav_with_samples",
                    wraps=bulk_module.inspect_generated_wav_with_samples,
                ) as inspect_staged,
            ):
                result = self.run_generation(queue, output, SyntheticRenderer())
            self.assertEqual(inspect_staged.call_count, 1)
            staged_input = inspect_staged.call_args.args[0]
            staged_reads = [
                call
                for call in wav_open.call_args_list
                if call.args[1] == "rb" and call.args[0] is staged_input
            ]
            self.assertEqual(result.generated, 1)
            self.assertEqual(len(staged_reads), 1)
            self.assertTrue(result.state.is_file())
            self.assertEqual(list(output.rglob("*.partial.wav")), [])

    def test_validated_player_audio_is_published_and_reused_without_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            renderer = SyntheticRenderer()
            first = self.run_generation(
                queue, output, renderer, approve_validated_audio=True
            )
            second = self.run_generation(
                queue, output, renderer, approve_validated_audio=True
            )
            state = load_generation_state(first.state, queue)
            approved_entries = self.approved_entries(first.state)

        self.assertEqual(first.generated, 1)
        self.assertEqual(second.skipped_existing, 1)
        self.assertEqual(len(renderer.requests), 1)
        self.assertEqual(
            (
                state["items"][item["queue_id"]]["status"],
                state["items"][item["queue_id"]]["review_status"],
            ),
            ("approved", "approved"),
        )
        self.assertEqual(len(approved_entries), 1)

    def test_explicit_synthesis_cache_policy_reaches_backend(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()

            self.run_generation(
                queue,
                root / "output",
                renderer,
                synthesis_cache_policy=SynthesisCachePolicy.USE,
            )

        self.assertEqual(renderer.requests[0].cache_policy, SynthesisCachePolicy.USE)

    def test_openmoss_waits_for_an_identical_recording_before_prefetching(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(name, text="Here we go.") for name in ("one", "two")]
            queue = write_queue(root / "queue.jsonl", items)
            renderer = SyntheticRenderer()
            renderer.name = "moss-tts"
            renderer.synthesis_key = lambda request: request.text
            result = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider=renderer.name,
                model=renderer.model_name,
                synthesis_cache_policy=SynthesisCachePolicy.USE,
            )
            self.assertEqual(len(renderer.requests), 1)
            self.assertEqual(result.generated, 2)

    def test_openmoss_renders_next_line_while_current_wav_is_validated(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item("one"), queue_item("two")]
            queue = write_queue(root / "queue.jsonl", items)
            output = root / "output"
            second_started = Event()
            active_during_second = []
            renderer = SyntheticRenderer()
            renderer.name = "moss-tts"
            renderer.model_name = "moss-test"

            def inspect_state(_request):
                if len(renderer.requests) == 2:
                    active = generation_database.read_state(
                        output / "generation-state.sqlite3"
                    )["active"]
                    active_during_second.append((active["queue_id"], active["phase"]))
                    second_started.set()

            renderer.inspect_state = inspect_state
            inspect_speech = bulk_module.inspect_generated_speech_samples

            def wait_for_next_render(samples, **options):
                self.assertTrue(second_started.wait(2))
                return inspect_speech(samples, **options)

            with patch(
                "vntts.authoring.bulk_generation.inspect_generated_speech_samples",
                side_effect=wait_for_next_render,
            ):
                result = run_bulk_generation(
                    queue,
                    output,
                    renderer,
                    provider="moss-tts",
                    model="moss-test",
                    generation_profile="stable",
                )

            state = load_generation_state(result.state, queue)
            state_published = result.state.is_file()

        self.assertEqual(result.generated, 2)
        self.assertEqual(active_during_second, [(items[0]["queue_id"], "validating")])
        self.assertEqual(
            [request.text for request in renderer.requests],
            [items[0]["text"], items[1]["text"]],
        )
        self.assertTrue(state_published)
        self.assertTrue(
            all(value["status"] == "generated" for value in state["items"].values())
        )

    def test_unknown_synthesis_cache_policy_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])

            with self.assertRaisesRegex(
                BulkGenerationError,
                "Unknown synthesis cache policy",
            ):
                self.run_generation(
                    queue,
                    root / "output",
                    SyntheticRenderer(),
                    synthesis_cache_policy="invented",
                )

    def test_self_service_pocket_failure_becomes_evidenced_live_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"
            failed = run_bulk_generation(
                queue,
                output,
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
            )

            decision = authorize_live_fallback(
                failed.state,
                queue,
                item["queue_id"],
                reason="automatic_recovery_exhausted",
                model="pocket-tts",
            )
            state = load_generation_state(failed.state, queue)
            stored = state["items"][item["queue_id"]]

        self.assertEqual(decision["schema_version"], 8)
        self.assertEqual(decision["evidence"]["recovery_action"], "bounded_seed_retry")
        self.assertEqual(stored["status"], "live_fallback")
        self.assertEqual(stored["review_status"], "live_fallback")
        self.assertEqual(
            stored["live_fallback"]["previous_result_sha256"],
            stored["live_fallback"]["evidence"]["base_result_sha256"],
        )

    def test_loader_rejects_non_integer_persisted_schema_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"
            failed = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
            )
            original = generation_database.read_state(failed.state)

            for version in (True, 1.0):
                forged = json.loads(json.dumps(original))
                forged["schema_version"] = version
                replace_generation_state(failed.state, forged)
                with self.assertRaisesRegex(BulkGenerationError, "Unsupported"):
                    load_generation_state(failed.state, queue)

                forged = json.loads(json.dumps(original))
                forged["items"][item["queue_id"]]["failure"]["schema_version"] = version
                replace_generation_state(failed.state, forged)
                with self.assertRaisesRegex(BulkGenerationError, "typed failure"):
                    load_generation_state(failed.state, queue)

            replace_generation_state(failed.state, original)
            authorize_live_fallback(
                failed.state,
                queue,
                item["queue_id"],
                reason="automatic_recovery_exhausted",
                model="pocket-tts",
            )
            forged = generation_database.read_state(failed.state)
            forged["items"][item["queue_id"]]["live_fallback"]["schema_version"] = 8.0
            replace_generation_state(failed.state, forged)
            with self.assertRaisesRegex(BulkGenerationError, "live fallback decision"):
                load_generation_state(failed.state, queue)

    def test_exhausted_moss_failure_becomes_evidenced_live_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED] * 3)
            renderer.name = "moss-tts"
            renderer.model_name = "moss-local"
            failed = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider="moss-tts",
                model="moss-local",
                generation_profile="stable",
                retries=2,
            )

            decision = authorize_live_fallback(
                failed.state,
                queue,
                item["queue_id"],
                reason="automatic_recovery_exhausted",
                model="pocket-tts",
            )
            stored = load_generation_state(failed.state, queue)["items"][
                item["queue_id"]
            ]

        self.assertEqual(
            decision["evidence"]["recovery_action"], "offline_fallback_backend"
        )
        self.assertEqual(decision["evidence"]["base_result"]["provider"], "moss-tts")
        self.assertEqual(stored["status"], "live_fallback")

    def test_review_commit_updates_existing_database_reader(self):
        for scope, decision in (
            ("single", "approved"),
            ("single", "rejected"),
            ("cohort", "approved"),
            ("cohort", "rejected"),
            ("cohort", "mixed"),
        ):
            with (
                self.subTest(scope=scope, decision=decision),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                items = [queue_item("one"), queue_item("two")]
                queue = write_queue(root / "queue.jsonl", items)
                result = self.run_generation(
                    queue, root / "output", SyntheticRenderer()
                )
                authorities = generation_review_authorities(
                    result.state, tuple(item["queue_id"] for item in items)
                )
                with closing(sqlite3.connect(result.state)) as reader:
                    self.assertEqual(
                        {
                            row[0]
                            for row in reader.execute("SELECT review_status FROM items")
                        },
                        {"pending_review"},
                    )
                    if scope == "single":
                        review_generation_item(
                            result.state,
                            items[0]["queue_id"],
                            decision,
                            expected_authority=authorities[items[0]["queue_id"]],
                            queue_path=queue,
                        )
                    else:
                        review_module.review_generation_cohort(
                            result.state,
                            queue,
                            authorities,
                            {
                                items[0]["queue_id"]: "approved",
                                items[1]["queue_id"]: "rejected",
                            }
                            if decision == "mixed"
                            else decision,
                            provenance={"test": "existing-reader"},
                        )
                    expected = generation_database.read_state(result.state)["items"]
                    self.assertEqual(
                        dict(
                            reader.execute("SELECT queue_id,review_status FROM items")
                        ),
                        {key: item["review_status"] for key, item in expected.items()},
                    )

    def test_interrupted_single_rejection_never_exposes_rejected_wav(self):
        from vntts.generated_audio import GeneratedAudioLibrary

        for exact in (False, True):
            with self.subTest(exact=exact), TemporaryDirectory() as directory:
                root = Path(directory)
                item = queue_item()
                queue = write_queue(root / "queue.jsonl", [item])
                result = self.run_generation(
                    queue, root / "output", SyntheticRenderer()
                )
                review_generation_item(result.state, item["queue_id"], "approved")
                authority = generation_review_authority(result.state, item["queue_id"])
                library = GeneratedAudioLibrary.load_optional(result.state)
                self.assertIsNotNone(library.find(item["line_id"], item["text_sha256"]))
                original = generation_database.review_item

                def interrupt_after_commit(path, queue_id, **options):
                    self.assertEqual(queue_id, item["queue_id"])
                    self.assertEqual(options["state_sha256"], authority.state_sha256)
                    original(path, queue_id, **options)
                    if Path(path).resolve() == result.state.resolve():
                        raise OSError("interrupted after rejection state commit")

                with (
                    patch.object(
                        generation_database,
                        "review_item",
                        side_effect=interrupt_after_commit,
                    ),
                    self.assertRaises(BulkGenerationError),
                ):
                    review_generation_item(
                        result.state,
                        item["queue_id"],
                        "rejected",
                        expected_authority=authority if exact else None,
                        queue_path=queue if exact else None,
                    )
                state = load_generation_state(result.state, queue)
                self.assertEqual(
                    state["items"][item["queue_id"]]["review_status"], "rejected"
                )
                library = GeneratedAudioLibrary.load_optional(result.state)
                self.assertIsNone(library.find(item["line_id"], item["text_sha256"]))
                self.assertEqual(list(result.state.parent.glob(".*.tmp")), [])

    def test_single_rejection_lease_takeover_preserves_state(self):
        from vntts.generated_audio import GeneratedAudioLibrary

        for exact in (False, True):
            with self.subTest(exact=exact), TemporaryDirectory() as directory:
                root = Path(directory)
                item = queue_item()
                queue = write_queue(root / "queue.jsonl", [item])
                result = self.run_generation(
                    queue, root / "output", SyntheticRenderer()
                )
                review_generation_item(result.state, item["queue_id"], "approved")
                authority = generation_review_authority(result.state, item["queue_id"])
                state_before = result.state.read_bytes()
                lease_path = result.state.parent / ".generation-lease.json"
                original = review_module._validate_review_locked_authority

                def steal_after_validation(*args, **kwargs):
                    original(*args, **kwargs)
                    lease = json.loads(lease_path.read_text(encoding="utf-8"))
                    lease["lease_id"] = "successor-before-rejection-commit"
                    atomic_write_json(lease_path, lease, sort_keys=True)

                with (
                    patch.object(
                        review_module,
                        "_validate_review_locked_authority",
                        side_effect=steal_after_validation,
                    ),
                    self.assertRaisesRegex(
                        BulkGenerationError, "lease ownership changed"
                    ),
                ):
                    review_generation_item(
                        result.state,
                        item["queue_id"],
                        "rejected",
                        expected_authority=authority if exact else None,
                        queue_path=queue if exact else None,
                    )
                self.assertEqual(result.state.read_bytes(), state_before)
                library = GeneratedAudioLibrary.load_optional(result.state)
                self.assertIsNotNone(library.find(item["line_id"], item["text_sha256"]))
                successor = json.loads(lease_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    successor["lease_id"], "successor-before-rejection-commit"
                )
                self.assertEqual(list(result.state.parent.glob(".*.tmp")), [])

    def test_review_authority_final_read_error_preserves_cause_and_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            before = tree_hashes(root)
            failure = PermissionError("Review state recheck was blocked")
            checksum = review_module.sha256_file

            def unreadable_state(path):
                if Path(path) == result.state:
                    raise failure
                return checksum(path)

            with (
                patch.object(
                    generation_database, "sha256_file", side_effect=unreadable_state
                ),
                self.assertRaises(BulkGenerationError) as caught,
            ):
                generation_review_authority(result.state, item["queue_id"])

            self.assertIs(caught.exception.__cause__, failure)
            self.assertEqual(tree_hashes(root), before)

    def test_cohort_final_read_errors_preserve_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item("first"), queue_item("second")]
            queue = write_queue(root / "queue.jsonl", items)
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authorities = generation_review_authorities(
                result.state, [item["queue_id"] for item in items]
            )
            decisions = {
                items[0]["queue_id"]: "rejected",
                items[1]["queue_id"]: "approved",
            }
            before = tree_hashes(root)
            for module, name in (
                (generation_database, "_review_digest"),
                (review_module, "sha256_file"),
            ):
                with self.subTest(recheck=name):
                    failure = PermissionError("Cohort recheck was blocked")
                    with (
                        patch.object(module, name, side_effect=failure),
                        self.assertRaises(BulkGenerationError) as caught,
                    ):
                        review_module.review_generation_cohort(
                            result.state,
                            queue,
                            authorities,
                            decisions,
                            provenance={"test": "unreadable-final-authority"},
                        )

                    self.assertIs(caught.exception.__cause__, failure)
                    self.assertEqual(tree_hashes(root), before)
                    self.assertFalse(list(result.state.parent.glob("*.tmp")))
                    self.assertFalse(
                        (result.state.parent / ".generation-lease.json").exists()
                    )

    def test_live_fallback_final_read_error_preserves_authority(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"
            result = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
            )
            before = tree_hashes(root)
            failure = PermissionError("Fallback authority recheck was blocked")
            check = fallback_module._assert_live_fallback_commit_sources

            def fail_final_check(*args, **kwargs):
                with patch.object(fallback_module, "sha256_file", side_effect=failure):
                    return check(*args, **kwargs)

            with (
                patch.object(
                    fallback_module,
                    "_assert_live_fallback_commit_sources",
                    side_effect=fail_final_check,
                ),
                self.assertRaises(BulkGenerationError) as caught,
            ):
                authorize_live_fallback(
                    result.state,
                    queue,
                    item["queue_id"],
                    reason="automatic_recovery_exhausted",
                    model="pocket-tts",
                )

            self.assertIs(caught.exception.__cause__, failure)
            self.assertEqual(tree_hashes(root), before)
            self.assertFalse(list(result.state.parent.glob("*.tmp")))
            self.assertFalse((result.state.parent / ".generation-lease.json").exists())

    def test_snapshot_validation_preserves_rows_and_public_results_are_isolated(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            state, _, payload = state_module.generation_state_snapshot(result.state)
            row = state["items"][item["queue_id"]]
            row["speech_quality"]["analysis_version"] = True
            with self.assertRaisesRegex(BulkGenerationError, "speech quality version"):
                state_module.validate_generation_state_snapshot(
                    state, result.state.parent, None, None
                )
            self.assertIs(row["speech_quality"]["analysis_version"], True)
            state = generation_database.read_snapshot(payload)
            row = state["items"][item["queue_id"]]
            checked = state_module.validate_generation_state_snapshot(
                state, result.state.parent, None, None
            )
            self.assertIs(checked, state)
            self.assertIs(checked["items"][item["queue_id"]], row)
            self.assertEqual(state, generation_database.read_snapshot(payload))
            detached = bulk_module.validate_generation_state_document(
                state, result.state.parent, None, None
            )
            detached["items"][item["queue_id"]]["quality"].clear()
            self.assertEqual(state, generation_database.read_snapshot(payload))

    def test_batch_review_authorities_share_one_state_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item("one"), queue_item("two")]
            queue = write_queue(root / "queue.jsonl", items)
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(),
            )

            with (
                patch.object(
                    manifest_module,
                    "capture_generated_wav",
                    wraps=manifest_module.capture_generated_wav,
                ) as captures,
                patch.object(
                    review_module, "sha256_file", wraps=review_module.sha256_file
                ) as rehash,
            ):
                authorities = generation_review_authorities(
                    result.state,
                    (items[1]["queue_id"], items[0]["queue_id"]),
                )
            self.assertEqual(captures.call_count, len(items))
            rehash.assert_not_called()
            state = generation_database.read_state(result.state)
            selected = items[0]["queue_id"]
            unchanged = items[1]["queue_id"]
            changes = review_module._cohort_review_changes(
                state["items"],
                authorities,
                {selected: "approved", unchanged: "pending_review"},
                {},
            )
            self.assertEqual(list(changes), [selected])
            self.assertEqual(changes[selected]["review_status"], "approved")
            self.assertEqual(
                state["items"][selected]["review_status"], "pending_review"
            )
            audio = result.state.parent / state["items"][selected]["path"]
            self.assertEqual(authorities[selected].audio_sha256, sha256_file(audio))
            audio.write_bytes(b"replaced")
            with self.assertRaisesRegex(BulkGenerationError, "authority changed"):
                review_generation_item(
                    result.state,
                    selected,
                    "approved",
                    expected_authority=authorities[selected],
                    queue_path=queue,
                )
            self.assertEqual(generation_database.read_state(result.state), state)

        self.assertEqual(set(authorities), {item["queue_id"] for item in items})
        self.assertEqual(
            len({authority.state_sha256 for authority in authorities.values()}),
            1,
        )

    def test_review_authorities_hash_the_state_used_for_items(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            original = result.state.read_bytes()
            original_sha256 = hashlib.sha256(original).hexdigest()
            baseline = generation_review_authority(result.state, item["queue_id"])
            self.assertEqual(baseline.state_sha256, original_sha256)
            self.assertEqual(
                generation_review_authorities(result.state, [item["queue_id"]]),
                {item["queue_id"]: baseline},
            )
            for queue_id in ("unknown-item", f" {item['queue_id']} "):
                with (
                    self.subTest(queue_id=queue_id),
                    self.assertRaisesRegex(
                        BulkGenerationError, "Generated queue item does not exist"
                    ),
                ):
                    generation_review_authority(result.state, queue_id)
            foreign_state = generation_database.read_snapshot(original)
            foreign_state["items"][item["queue_id"]]["model"] = "foreign-review-model"
            replace_generation_state(result.state, foreign_state)
            foreign = result.state.read_bytes()
            load_generation_state(result.state, queue)
            result.state.write_bytes(original)
            original_read = generation_database.read_regular_bytes
            for capture, selection in (
                (generation_review_authority, item["queue_id"]),
                (generation_review_authorities, [item["queue_id"]]),
            ):
                captured = False

                def read_replacement(path):
                    nonlocal captured
                    if Path(path) != result.state or captured:
                        return original_read(path)
                    captured = True
                    result.state.write_bytes(foreign)
                    try:
                        return original_read(path)
                    finally:
                        result.state.write_bytes(original)

                with (
                    self.subTest(capture=capture.__name__),
                    patch.object(
                        generation_database, "read_regular_bytes", read_replacement
                    ),
                    self.assertRaisesRegex(
                        BulkGenerationError,
                        "Generation state changed while review authorities were captured",
                    ),
                ):
                    capture(result.state, selection)
                self.assertTrue(captured)
                self.assertEqual(result.state.read_bytes(), original)

    def test_queue_change_before_publication_preserves_the_pending_take(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            original = queue.read_bytes()
            result = self.run_generation(queue, output, SyntheticRenderer())
            previous = load_generation_state(result.state, queue)["items"][
                item["queue_id"]
            ]
            audio = output / previous["path"]

            def replace_queue(state):
                if (state.get("active") or {}).get("phase") == "publishing":
                    queue.write_bytes(original + b" ")

            with self.assertRaisesRegex(BulkGenerationError, "queue changed"):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(pcm=audio_samples() * 0.5),
                    regenerate_existing=True,
                    include_queue_ids=(item["queue_id"],),
                    progress_callback=replace_queue,
                )
            self.assertEqual(sha256_file(audio), previous["file_sha256"])
            queue.write_bytes(original)
            resumed = self.run_generation(queue, output, SyntheticRenderer())
            self.assertEqual(resumed.skipped_existing, 1)
            self.assertEqual(
                load_generation_state(result.state, queue)["items"][item["queue_id"]],
                previous,
            )

    def test_unreliable_file_signature_requires_a_digest_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            original = queue.read_bytes()
            edited = original.replace(b"Synthetic Game", b"SYnthetic Game")
            self.assertNotEqual(edited, original)
            info = queue.stat()

            def edit_queue(state):
                if (state.get("active") or {}).get("phase") == "publishing":
                    queue.write_bytes(edited)
                    os.utime(queue, ns=(info.st_atime_ns, info.st_mtime_ns))

            with (
                patch.object(bulk_module, "reusable_file_signature", return_value=None),
                self.assertRaisesRegex(BulkGenerationError, "queue changed"),
            ):
                self.run_generation(
                    queue,
                    root / "output",
                    SyntheticRenderer(),
                    progress_callback=edit_queue,
                )
            self.assertFalse(list((root / "output").rglob("*.wav")))

    def test_cancelled_or_uncommitted_retake_keeps_previous_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            result = self.run_generation(queue, output, SyntheticRenderer())
            previous = load_generation_state(result.state, queue)["items"][
                item["queue_id"]
            ]
            options = dict(
                regenerate_existing=True, include_queue_ids=(item["queue_id"],)
            )
            cancelled = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.CANCELLED]),
                **options,
            )
            self.assertTrue(cancelled.cancelled)
            self.assertEqual(
                load_generation_state(result.state, queue)["items"][item["queue_id"]],
                previous,
            )

            write = bulk_module.write_generation_state

            def reject_retake(path, state, **kwargs):
                if (
                    state["active"] is None
                    and state["items"][item["queue_id"]] != previous
                ):
                    raise OSError("retake commit failed")
                return write(path, state, **kwargs)

            with (
                patch.object(
                    bulk_module, "write_generation_state", side_effect=reject_retake
                ),
                self.assertRaisesRegex(OSError, "retake commit failed"),
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(pcm=audio_samples() * 0.5),
                    **options,
                )
            self.assertEqual(
                load_generation_state(result.state, queue)["items"][item["queue_id"]],
                previous,
            )

            for scale in (0.6, 0.7):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(pcm=audio_samples() * scale),
                    **options,
                )
                current = load_generation_state(result.state, queue)["items"][
                    item["queue_id"]
                ]
                self.assertNotEqual(current["file_sha256"], previous["file_sha256"])
                self.assertEqual(
                    list((output / "audio").rglob("*.wav")), [output / current["path"]]
                )
                previous = current

    def test_explicit_regeneration_replaces_only_pending_review_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            first_renderer = SyntheticRenderer()
            self.run_generation(queue, output, first_renderer, seed=0)
            first_state = load_generation_state(
                output / "generation-state.sqlite3", queue
            )
            first_item = first_state["items"][item["queue_id"]]
            first_sha256 = first_item["file_sha256"]

            replacement_pcm = audio_samples() * 0.5
            replacement_renderer = SyntheticRenderer(pcm=replacement_pcm)
            result = self.run_generation(
                queue,
                output,
                replacement_renderer,
                seed=0,
                include_characters=("Hero",),
                regenerate_existing=True,
            )
            state = load_generation_state(result.state, queue)
            replaced = state["items"][item["queue_id"]]

            self.assertEqual(result.generated, 1)
            self.assertEqual(result.skipped_existing, 0)
            self.assertEqual(len(replacement_renderer.requests), 1)
            self.assertEqual(replacement_renderer.requests[0].seed, 1)
            self.assertEqual(replaced["attempts"], 2)
            self.assertNotEqual(replaced["file_sha256"], first_sha256)
            self.assertEqual(replaced["review_status"], "pending_review")

            review_generation_item(result.state, item["queue_id"], "approved")
            approved_payload = result.state.read_bytes()
            with self.assertRaisesRegex(
                BulkGenerationError, "cannot overwrite an approved or rejected"
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    include_queue_ids=(item["queue_id"],),
                    regenerate_existing=True,
                )
            self.assertEqual(result.state.read_bytes(), approved_payload)

    def test_regeneration_requires_an_explicit_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            with self.assertRaisesRegex(
                BulkGenerationError, "requires explicit queue IDs or characters"
            ):
                self.run_generation(
                    queue,
                    root / "output",
                    SyntheticRenderer(),
                    regenerate_existing=True,
                )

    def test_regeneration_rejects_protected_decisions_before_rendering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            output = root / "output"
            self.run_generation(queue, output, SyntheticRenderer())
            state_path = output / "generation-state.sqlite3"
            review_generation_item(state_path, second["queue_id"], "approved")
            before = state_path.read_bytes()
            renderer = SyntheticRenderer()

            with self.assertRaisesRegex(
                BulkGenerationError, "cannot overwrite an approved or rejected"
            ):
                self.run_generation(
                    queue,
                    output,
                    renderer,
                    include_characters=("Hero",),
                    regenerate_existing=True,
                )

            self.assertEqual(renderer.requests, [])
            self.assertEqual(state_path.read_bytes(), before)

    def test_exact_unknown_voice_character_renders_as_narrator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(character="Hero")
            item["speaker"] = "???"
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()

            result = self.run_generation(queue, root / "output", renderer)
            state = load_generation_state(result.state, queue)

        self.assertEqual(renderer.requests[0].voice, "Narrator")
        self.assertEqual(
            state["items"][item["queue_id"]]["voice_character"], "Narrator"
        )

    def test_explicit_missing_voice_fallback_preserves_source_and_narrator_provenance(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(character="Poacher I")
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()
            policy = MissingVoicePolicy(NARRATOR_ROLES, ("Poacher I",))
            narrator_reference = root / "centurion.wav"
            narrator_reference.write_bytes(b"bound narrator reference")
            voice_manifest = root / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Centurion",
                                "speaker": "Centurion",
                                "reference": "centurion.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = self.run_generation(
                queue,
                root / "output",
                renderer,
                synthesis_character_overrides={"Poacher I": "Narrator"},
                missing_voice_policy=policy.to_document(),
                narrator_character="Centurion",
                control_files={
                    "voice_manifest": voice_manifest,
                    "narrator_selection:Centurion": narrator_reference,
                },
            )
            state = load_generation_state(result.state, queue)
            generated = state["items"][item["queue_id"]]
            review_generation_item(result.state, item["queue_id"], "approved")
            published = self.approved_entries(result.state)[0]

        self.assertEqual(renderer.requests[0].voice, "Narrator")
        self.assertEqual(generated["requested_voice_character"], "Poacher I")
        self.assertEqual(generated["voice_character"], "Narrator")
        self.assertEqual(generated["narrator_character"], "Centurion")
        self.assertEqual(
            generated["synthesis_configuration"],
            {
                "missing_voice_policy": policy.to_document(),
                "synthesis_character_overrides": {"poacheri": "Narrator"},
                "failure_repair_policy": FailureRepairPolicy().to_document(),
            },
        )
        self.assertEqual(
            generated["synthesis_fallback"],
            {
                "schema_version": 1,
                "kind": "missing_voice_to_narrator",
                "policy": policy.to_document(),
                "source_voice_character": "Poacher I",
                "synthesis_voice_character": "Narrator",
                "narrator_character": "Centurion",
            },
        )
        self.assertEqual(
            published["synthesis_fallback"], generated["synthesis_fallback"]
        )
        self.assertEqual(published["requested_voice_character"], "Poacher I")
        self.assertEqual(published["speaker"], "Poacher I")
        self.assertEqual(published["voice_character"], "Narrator")
        self.assertEqual(
            published["synthesis_configuration"],
            generated["synthesis_configuration"],
        )

    def test_missing_voice_override_must_be_authorized_before_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(
                root / "queue.jsonl", [queue_item(character="Hotelier")]
            )
            output = root / "output"

            with self.assertRaisesRegex(
                BulkGenerationError, "does not authorize role 'Hotelier'"
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    synthesis_character_overrides={"Hotelier": "Narrator"},
                    missing_voice_policy=MissingVoicePolicy().to_document(),
                    narrator_character="Centurion",
                )

            self.assertFalse(output.exists())

    def test_pocket_fallback_accepts_allowlisted_reference_free_narrator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(character="Poacher I")
            queue = write_queue(root / "queue.jsonl", [item])
            voice_manifest = root / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Narrator",
                                "speaker": "alba",
                                "aliases": [],
                                "references": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            renderer = SyntheticRenderer()
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"
            policy = MissingVoicePolicy(NARRATOR_ROLES, ("Poacher I",))

            with (
                patch.object(
                    manifest_module, "decode_json", wraps=manifest_module.decode_json
                ) as parse,
                patch.object(
                    bulk_module,
                    "sha256_control_path",
                    wraps=bulk_module.sha256_control_path,
                ) as hash_again,
                patch.object(
                    bulk_module,
                    "read_regular_bytes",
                    wraps=bulk_module.read_regular_bytes,
                ) as read,
            ):
                result = run_bulk_generation(
                    queue,
                    root / "output",
                    renderer,
                    provider="pocket-tts",
                    model="pocket-tts",
                    generation_profile="default",
                    retries=0,
                    synthesis_character_overrides={"Poacher I": "Narrator"},
                    missing_voice_policy=policy.to_document(),
                    narrator_character="Narrator",
                    control_files={"voice_manifest": voice_manifest},
                )

            parse.assert_called_once()
            hash_again.assert_not_called()
            self.assertEqual(
                [call.args[0] for call in read.call_args_list].count(
                    voice_manifest.resolve()
                ),
                1,
            )

        self.assertEqual(result.generated, 1)
        self.assertEqual(renderer.requests[0].voice, "Narrator")

    def test_custom_manifest_is_optional_for_attribution_but_cannot_authorize_fallback(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            custom = root / "voices.json"
            custom.write_text('{"custom": true}')
            controls = {"voice_manifest": custom}
            generated = self.run_generation(
                queue, root / "direct", SyntheticRenderer(), control_files=controls
            )
            record = load_generation_state(generated.state, queue)["items"][
                item["queue_id"]
            ]
            self.assertNotIn("vntts.recorded_voice", record)
            renderer = SyntheticRenderer()
            with self.assertRaisesRegex(BulkGenerationError, "voices list"):
                self.run_generation(
                    queue,
                    root / "fallback",
                    renderer,
                    control_files=controls,
                    synthesis_character_overrides={"Hero": "Narrator"},
                    missing_voice_policy=MissingVoicePolicy(
                        NARRATOR_ROLES, ("Hero",)
                    ).to_document(),
                    narrator_character="Narrator",
                )
            self.assertFalse(renderer.requests)

    def test_fallback_manifest_checks_reference_symlinks_at_source_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_root = root / "voices"
            manifest_root.mkdir()
            reference = root / "outside.wav"
            reference.write_bytes(b"reference")
            symlink_or_skip(manifest_root / "narrator.wav", reference)
            manifest = manifest_root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Narrator",
                                "speaker": "Narrator",
                                "reference": "narrator.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            controls, payload = bulk_module._snapshot_control_files(
                {"voice_manifest": manifest}, capture_manifest=True
            )
            with self.assertRaisesRegex(BulkGenerationError, "symlinks"):
                manifest_module.generation_voice_manifest(
                    controls, payload, require_fallback=True
                )

    def test_fallback_manifest_preserves_legacy_and_missing_reference_policy(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            document = {
                "voices": [
                    {
                        "character": "Narrator",
                        "speaker": "Narrator",
                        "aliases": ["Storyteller"],
                        "reference": "missing.wav",
                    }
                ]
            }
            for version in (None, 2):
                with self.subTest(version=version):
                    if version is not None:
                        document["version"] = version
                    manifest.write_text(json.dumps(document), encoding="utf-8")
                    controls, payload = bulk_module._snapshot_control_files(
                        {"voice_manifest": manifest}, capture_manifest=True
                    )
                    entries = manifest_module.generation_voice_manifest(
                        controls, payload, require_fallback=True
                    ).entries
                    self.assertEqual(len(entries), 1)
                    self.assertEqual(entries[0].character, "Narrator")
                    self.assertEqual(entries[0].aliases, ("Storyteller",))
                    self.assertEqual(entries[0].references, ("missing.wav",))

    def test_fallback_refuses_a_role_that_still_has_manifest_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(
                root / "queue.jsonl", [queue_item(character="Hotelier")]
            )
            for name in ("hotelier.wav", "centurion.wav"):
                (root / name).write_bytes(name.encode("utf-8"))
            voice_manifest = root / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Hotelier",
                                "speaker": "Hotelier",
                                "reference": "hotelier.wav",
                            },
                            {
                                "character": "Centurion",
                                "speaker": "Centurion",
                                "reference": "centurion.wav",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            output = root / "output"

            with self.assertRaisesRegex(
                BulkGenerationError, "still has configured references"
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    synthesis_character_overrides={"Hotelier": "Narrator"},
                    missing_voice_policy=MissingVoicePolicy(
                        NARRATOR_ROLES, ("Hotelier",)
                    ).to_document(),
                    narrator_character="Centurion",
                    control_files={"voice_manifest": voice_manifest},
                )

            self.assertFalse(output.exists())

    def test_exact_queue_id_selection_validates_before_writes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            output = root / "output"
            renderer = SyntheticRenderer()

            result = self.run_generation(
                queue,
                output,
                renderer,
                include_queue_ids=[second["queue_id"]],
            )
            state = load_generation_state(result.state, queue)

            self.assertEqual(set(state["items"]), {second["queue_id"]})
            self.assertEqual(
                [request.text for request in renderer.requests], [second["text"]]
            )

            untouched = root / "unknown-output"
            with self.assertRaisesRegex(BulkGenerationError, "absent"):
                self.run_generation(
                    queue,
                    untouched,
                    SyntheticRenderer(),
                    include_queue_ids=["unknown:queue-id"],
                )
            self.assertFalse(untouched.exists())

    def test_stale_active_consumes_attempt_and_continues_next_seed_in_legacy_state(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            output.mkdir()
            state = {
                "schema": STATE_SCHEMA,
                "game": "Synthetic Game",
                "language": "en",
                "schema_version": 1,
                "queue_sha256": sha256_file(queue),
                "items": {
                    item["queue_id"]: {
                        "status": "failed",
                        "attempts": 2,
                        "seed": 1,
                        "last_error": "Earlier failure",
                        "updated_at": "2026-08-16T10:00:00+00:00",
                    }
                },
                "active": {
                    "queue_id": item["queue_id"],
                    "line_id": item["line_id"],
                    "phase": "generating",
                    "attempt": 1,
                    "attempt_limit": 3,
                    "total_attempts": 3,
                    "seed": 2,
                    "started_at": "2026-08-16T10:01:00+00:00",
                },
            }
            replace_generation_state(output / "generation-state.sqlite3", state)
            renderer = SyntheticRenderer()

            self.run_generation(queue, output, renderer, retries=0, seed=0)
            resumed = load_generation_state(output / "generation-state.sqlite3", queue)

        self.assertEqual(renderer.requests[0].seed, 3)
        self.assertEqual(resumed["schema"], STATE_SCHEMA)
        self.assertEqual(resumed["items"][item["queue_id"]]["attempts"], 4)
        self.assertEqual(resumed["interrupted_attempts"][0]["seed"], 2)

    def test_retry_and_limited_or_cancelled_results_never_publish_partial_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED, SynthesisCompletion.COMPLETE]
            )
            result = self.run_generation(
                queue, root / "retry", renderer, retries=1, seed=10
            )
            state = load_generation_state(result.state, queue)

            self.assertEqual([request.seed for request in renderer.requests], [10, 11])
            self.assertEqual(state["items"][item["queue_id"]]["attempts"], 2)
            self.assertEqual(state["items"][item["queue_id"]]["seed"], 11)

            for completion in (
                SynthesisCompletion.LIMITED,
                SynthesisCompletion.CANCELLED,
            ):
                with self.subTest(completion=completion):
                    output = root / completion.value
                    failed = self.run_generation(
                        queue,
                        output,
                        SyntheticRenderer([completion]),
                        retries=0,
                    )
                    failed_state = load_generation_state(failed.state, queue)
                    self.assertEqual(failed.generated, 0)
                    self.assertEqual(
                        failed.failed,
                        int(completion is not SynthesisCompletion.CANCELLED),
                    )
                    self.assertEqual(
                        failed_state["items"][item["queue_id"]]["status"], "failed"
                    )
                    self.assertEqual(list((output / "audio").rglob("*.wav")), [])
                    self.assertEqual(self.approved_entries(failed.state), [])
                    if completion is SynthesisCompletion.LIMITED:
                        failure = failed_state["items"][item["queue_id"]]["last_error"]
                        self.assertIn("sample_count=4000", failure)
                        self.assertIn("chunk_count=1", failure)
                        self.assertIn("max_audio_seconds=180.0", failure)
                        self.assertIn("max_tokens=256", failure)
                        typed = failed_state["items"][item["queue_id"]]["failure"]
                        self.assertEqual(typed["kind"], "missed_eos_audio_limit")
                        self.assertEqual(typed["render"]["sample_count"], 4000)
                        self.assertEqual(typed["text_features"]["word_count"], 4)
                    else:
                        self.assertEqual(
                            failed_state["items"][item["queue_id"]]["failure"]["kind"],
                            "cancelled",
                        )

    def test_cancelled_last_bounded_attempt_resumes_same_seed_without_touching_approved_audio(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protected, item = queue_item("protected"), queue_item("pending")
            queue = write_queue(root / "queue.jsonl", [protected, item])
            output = root / "output"
            initial = self.run_generation(
                queue,
                output,
                SyntheticRenderer(),
                include_queue_ids=[protected["queue_id"]],
            )
            review_generation_item(initial.state, protected["queue_id"], "approved")
            protected_record = load_generation_state(initial.state, queue)["items"][
                protected["queue_id"]
            ]
            protected_audio = (output / protected_record["path"]).read_bytes()
            self.run_generation(
                queue,
                output,
                SyntheticRenderer(
                    [SynthesisCompletion.LIMITED, SynthesisCompletion.LIMITED]
                ),
                retries=1,
                seed=0,
                include_queue_ids=[item["queue_id"]],
            )
            policy = FailureRepairPolicy(
                bounded_seed_retry_queue_ids=(item["queue_id"],)
            )
            cancelled = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.CANCELLED]),
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(cancelled.state, queue)
            record = state["items"][item["queue_id"]]
            self.assertTrue(cancelled.cancelled)
            self.assertEqual(cancelled.failed, 0)
            self.assertEqual(record["attempts"], 2)
            self.assertEqual(record["attempts_by_provider"], {"synthetic": 2})
            self.assertEqual(
                record["failure"]["previous_failure"]["failure"]["kind"],
                "missed_eos_audio_limit",
            )
            self.assertFalse(record["failure"]["attempt_counted"])
            report = generation_failure_report(cancelled.state, queue)
            self.assertEqual(report["records"][0]["attempts"], 2)
            self.assertEqual(
                report["records"][0]["attempts_by_provider"], {"synthetic": 2}
            )
            self.assertEqual(
                generation_failure_repair_plan(cancelled.state, queue)["records"][0][
                    "action"
                ],
                "safe_resume",
            )
            renderer = SyntheticRenderer()
            resumed = self.run_generation(
                queue,
                output,
                renderer,
                retries=2,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            after = load_generation_state(resumed.state, queue)
            self.assertEqual([request.seed for request in renderer.requests], [2])
            self.assertEqual(after["items"][item["queue_id"]]["attempts"], 3)
            self.assertEqual(after["items"][protected["queue_id"]], protected_record)
            self.assertEqual(
                (output / protected_record["path"]).read_bytes(), protected_audio
            )

    def test_cancelled_sentence_repair_stays_resumable_and_validates_attempt_marker(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            policy = FailureRepairPolicy((item["queue_id"],), segment_pause_ms=250)
            cancelled = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.CANCELLED]),
                retries=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            self.assertEqual(
                generation_failure_repair_plan(cancelled.state, queue)["records"][0][
                    "action"
                ],
                "safe_resume",
            )
            state = load_generation_state(cancelled.state, queue)
            self.assertEqual(state["items"][item["queue_id"]]["attempts"], 1)
            for invalid in (0, "false", None):
                state["items"][item["queue_id"]]["failure"]["attempt_counted"] = invalid
                replace_generation_state(cancelled.state, state)
                with self.assertRaisesRegex(
                    BulkGenerationError, "cancellation attempt marker"
                ):
                    load_generation_state(cancelled.state, queue)
            state["items"][item["queue_id"]]["failure"]["attempt_counted"] = False
            replace_generation_state(cancelled.state, state)
            renderer = SyntheticRenderer()
            resumed = self.run_generation(
                queue,
                output,
                renderer,
                retries=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            self.assertEqual(resumed.generated, 1)
            self.assertEqual(
                [request.text for request in renderer.requests],
                ["The gate is already open.", "We should leave before dawn."],
            )
            self.assertEqual([request.seed for request in renderer.requests], [1, 2])

    def test_invalid_result_sample_rates_fail_before_the_wav_writer(self):
        for rate in (True, 16000.5, "16000", None, 0, -1):
            with self.subTest(rate=rate), TemporaryDirectory() as directory:
                root = Path(directory)
                item = queue_item()
                queue = write_queue(root / "queue.jsonl", [item])
                renderer = SyntheticRenderer(result_sample_rate=rate)
                with patch.object(
                    bulk_module, "write_pcm16_wav", wraps=write_pcm16_wav
                ) as writer:
                    result = self.run_generation(
                        queue, root / "output", renderer, retries=0
                    )
                writer.assert_not_called()
                self.assertEqual(result.generated, 0)
                self.assertEqual(result.failed, 1)
                state = load_generation_state(result.state, queue)
                self.assertIn(
                    "invalid sample rate",
                    state["items"][item["queue_id"]]["last_error"],
                )
                self.assertEqual(list((root / "output/audio").rglob("*.wav")), [])

    def test_audio_limit_plan_retries_whole_multi_sentence_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            text = "Are you certain? We can leave before the storm arrives."
            item = queue_item(text=text)
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            failed = self.run_generation(
                queue,
                root / "output",
                renderer,
                retries=0,
                seed=0,
            )

            plan = generation_failure_repair_plan(failed.state, queue)

        self.assertEqual([request.text for request in renderer.requests], [text])
        self.assertEqual(plan["records"][0]["action"], "bounded_seed_retry")

    def test_failure_report_reconciles_typed_and_legacy_cohorts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            limited_item = queue_item("limited", character="Narrator")
            silence_item = queue_item("silence", character="Rhiannon")
            unbound_item = queue_item("unbound", character="Narrator")
            queue = write_queue(
                root / "queue.jsonl", [limited_item, silence_item, unbound_item]
            )
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                include_queue_ids=[limited_item["queue_id"]],
            )
            state = generation_database.read_state(result.state)
            limited = state["items"][limited_item["queue_id"]]
            limited["attempts"] = 5
            limited["attempts_by_provider"] = {
                "legacy-unbound": 3,
                limited["provider"]: 2,
            }
            state["items"][silence_item["queue_id"]] = {
                "status": "failed",
                "attempts": 3,
                "seed": 2,
                "last_error": "MOSS output failed speech quality: 3.20s internal silence",
                "provider": "moss-tts",
                "model": "moss-local",
                "generation_profile": "stable",
                "synthesis_provenance_sha256": "a" * 64,
                "updated_at": "2026-08-18T00:00:00+00:00",
            }
            state["items"][unbound_item["queue_id"]] = {
                "status": "failed",
                "attempts": 3,
                "seed": 2,
                "last_error": "MOSS generation hit the text-length audio limit before EOS",
                "updated_at": "2026-08-18T00:00:00+00:00",
            }
            replace_generation_state(result.state, state)

            report = generation_failure_report(result.state, queue)
            repair_plan = generation_failure_repair_plan(result.state, queue)
            output = StringIO()
            with redirect_stdout(output):
                exit_code = authoring_main(
                    [
                        "failure-report",
                        "--state",
                        str(result.state),
                        "--queue",
                        str(queue),
                    ]
                )
            repair_output = StringIO()
            with redirect_stdout(repair_output):
                repair_exit_code = authoring_main(
                    [
                        "failure-repair-plan",
                        "--state",
                        str(result.state),
                        "--queue",
                        str(queue),
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(repair_exit_code, 0)
        self.assertEqual(json.loads(output.getvalue()), report)
        self.assertEqual(json.loads(repair_output.getvalue()), repair_plan)
        self.assertEqual(report["failure_count"], 3)
        self.assertEqual(
            {entry["value"]: entry["count"] for entry in report["cohorts"]["kind"]},
            {"missed_eos_audio_limit": 2, "speech_silence": 1},
        )
        legacy = next(
            record
            for record in report["records"]
            if record["queue_id"] == silence_item["queue_id"]
        )
        self.assertTrue(legacy["failure"]["inferred_from_legacy_error"])
        self.assertEqual(legacy["requested_voice_character"], "Rhiannon")
        self.assertEqual(
            repair_plan["action_counts"],
            {
                "bounded_seed_retry": 1,
                "provenance_recovery_or_regeneration": 1,
                "reference_comparison": 1,
            },
        )
        actions = {
            record["queue_id"]: record["action"] for record in repair_plan["records"]
        }
        self.assertEqual(actions[limited_item["queue_id"]], "bounded_seed_retry")
        limited_plan = next(
            record
            for record in repair_plan["records"]
            if record["queue_id"] == limited_item["queue_id"]
        )
        self.assertEqual(limited_plan["attempts"], 5)
        self.assertIn("current provider", limited_plan["reason"])
        self.assertEqual(actions[silence_item["queue_id"]], "reference_comparison")
        self.assertEqual(
            actions[unbound_item["queue_id"]],
            "provenance_recovery_or_regeneration",
        )

    def test_stereo_renderer_is_downmixed_without_doubling_wav_duration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            mono = audio_samples()
            stereo = np.column_stack((mono, mono * 0.5))

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(pcm=stereo),
                retries=0,
            )
            state = load_generation_state(result.state, queue)
            generated = state["items"][item["queue_id"]]

        self.assertEqual(generated["quality"]["channels"], 1)
        self.assertEqual(generated["quality"]["sample_count"], len(mono))
        self.assertEqual(generated["quality"]["duration_seconds"], 0.25)

    def test_crash_leaves_active_and_resume_does_not_repeat_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ready, item, next_item = (
                queue_item("ready"),
                queue_item(),
                queue_item("next"),
            )
            queue = write_queue(root / "queue.jsonl", [ready, item, next_item])
            output = root / "output"
            with self.assertRaises(KeyboardInterrupt):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(
                        [SynthesisCompletion.COMPLETE, KeyboardInterrupt()]
                    ),
                    retries=0,
                    seed=4,
                )
            crashed = generation_database.read_state(
                output / "generation-state.sqlite3"
            )
            self.assertEqual(crashed["active"]["seed"], 4)
            self.assertFalse((output / ".generation-lease.json").exists())

            with patch.object(
                generation_database,
                "_write_items",
                wraps=generation_database._write_items,
            ) as writes:
                selected = self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    include_queue_ids=[next_item["queue_id"]],
                )
            self.assertEqual(
                [call.args[2] for call in writes.call_args_list if call.args[2] != ()],
                [(item["queue_id"],), (next_item["queue_id"],)],
            )
            self.assertEqual(selected.failed, 1)
            recovered = load_generation_state(selected.state, queue)["items"]
            self.assertEqual(
                recovered[ready["queue_id"]], crashed["items"][ready["queue_id"]]
            )
            self.assertEqual(
                recovered[item["queue_id"]]["failure"]["kind"], "interrupted"
            )

            renderer = SyntheticRenderer()
            self.run_generation(queue, output, renderer, retries=0, seed=4)
            resumed = load_generation_state(output / "generation-state.sqlite3", queue)

        self.assertEqual(renderer.requests[0].seed, 5)
        self.assertEqual(resumed["items"][item["queue_id"]]["attempts"], 2)

    def test_pocket_generation_is_one_unseeded_attempt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer(diagnostics_backend="pocket-tts")
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"

            result = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=17,
            )
            state = load_generation_state(result.state, queue)
            generated = state["items"][item["queue_id"]]

            with self.assertRaisesRegex(
                BulkGenerationError, "unseeded and permits exactly one attempt"
            ):
                run_bulk_generation(
                    queue,
                    root / "retry-output",
                    renderer,
                    provider="pocket-tts",
                    model="pocket-tts",
                    generation_profile="default",
                    retries=1,
                    seed=17,
                )

        self.assertIsNone(renderer.requests[0].seed)
        self.assertEqual(generated["seed"], 17)
        self.assertFalse(generated["seed_applied"])
        self.assertEqual(generated["attempts_by_provider"], {"pocket-tts": 1})

    def test_crash_after_wav_replace_preserves_orphan_before_regeneration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            original_state_write = bulk_module.write_generation_state

            def crash_after_replace(path, document, **options):
                if (
                    Path(path).name == "generation-state.sqlite3"
                    and document.get("active") is None
                    and document.get("items", {})
                    .get(item["queue_id"], {})
                    .get("status")
                    == "generated"
                ):
                    raise KeyboardInterrupt()
                return original_state_write(path, document, **options)

            with (
                patch.object(
                    bulk_module,
                    "write_generation_state",
                    side_effect=crash_after_replace,
                ),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.run_generation(
                    queue, output, SyntheticRenderer(), retries=0, seed=0
                )

            orphan = next((output / "audio").rglob("*.wav"))
            orphan_hash = sha256_file(orphan)
            renderer = SyntheticRenderer()
            self.run_generation(queue, output, renderer, retries=0, seed=0)

            archived = list((output / "interrupted").glob("*.wav"))
            archived_hash = sha256_file(archived[0])
            state = load_generation_state(output / "generation-state.sqlite3", queue)

        self.assertEqual(renderer.requests[0].seed, 1)
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived_hash, orphan_hash)
        self.assertEqual(state["items"][item["queue_id"]]["attempts"], 2)

    def test_state_write_failure_after_wav_replace_keeps_original_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            original_write = bulk_module.write_generation_state

            def fail_success_write(path, document, **options):
                if (
                    Path(path).name == "generation-state.sqlite3"
                    and document.get("active") is None
                    and document.get("items", {})
                    .get(item["queue_id"], {})
                    .get("status")
                    == "generated"
                ):
                    raise OSError("synthetic state write failure")
                return original_write(path, document, **options)

            with (
                patch.object(
                    bulk_module,
                    "write_generation_state",
                    side_effect=fail_success_write,
                ),
                self.assertRaisesRegex(OSError, "synthetic state write failure"),
            ):
                self.run_generation(queue, output, SyntheticRenderer(), retries=2)

            self.assertIsNotNone(
                generation_database.read_state(output / "generation-state.sqlite3")[
                    "active"
                ]
            )
            resumed = self.run_generation(queue, output, SyntheticRenderer(), retries=0)
            self.assertEqual(resumed.generated, 1)
            self.assertEqual(len(list((output / "interrupted").glob("*.wav"))), 1)

    def test_review_reject_reapprove_updates_working_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            library = GeneratedAudioLibrary.load_optional(result.state)
            review_generation_item(result.state, item["queue_id"], "approved")
            self.assertTrue(library.has_entry(item["line_id"], item["text_sha256"]))
            self.assertEqual(len(self.approved_entries(result.state)), 1)
            review_generation_item(result.state, item["queue_id"], "rejected")
            self.assertFalse(library.has_entry(item["line_id"], item["text_sha256"]))
            self.assertEqual(self.approved_entries(result.state), [])
            review_generation_item(result.state, item["queue_id"], "approved")
            self.assertTrue(library.has_entry(item["line_id"], item["text_sha256"]))
            recovered = self.approved_entries(result.state)
            state = load_generation_state(result.state, queue)
            self.assertFalse((result.state.parent / "manifest.json").exists())
        self.assertEqual(recovered[0]["queue_id"], item["queue_id"])
        self.assertEqual(
            recovered[0]["audio_sha256"],
            state["items"][item["queue_id"]]["file_sha256"],
        )

    def test_displayed_review_and_replay_read_only_the_selected_recording(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            items = [queue_item("first"), queue_item("second")]
            queue = write_queue(root / "queue.jsonl", items)
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            selected, neighbor = (row["queue_id"] for row in items)
            before = generation_database.read_state(result.state)
            audio = result.state.parent / before["items"][selected]["path"]
            original = audio.read_bytes()
            acquire = path_safety.open_regular_candidate
            read = generation_database._read_items
            opened, decoded = [], []

            def track_open(path, flags):
                if Path(path).suffix in {".wav", ".jsonl"}:
                    opened.append(Path(path))
                return acquire(path, flags)

            def track_rows(*args, **kwargs):
                rows = read(*args, **kwargs)
                decoded.extend(rows)
                return rows

            with (
                patch.object(path_safety, "open_regular_candidate", track_open),
                patch.object(generation_database, "_read_items", track_rows),
            ):
                authority = generation_review_authority(result.state, selected)
                self.assertEqual(opened, [audio])
                self.assertEqual(decoded, [selected])
                for decision in ("play", "approved", "rejected"):
                    opened.clear()
                    decoded.clear()
                    if decision == "play":
                        self.assertEqual(
                            review_module.load_review_audio_bytes(
                                result.state, queue, selected, authority
                            ),
                            original,
                        )
                    else:
                        commit = review_generation_item(
                            result.state,
                            selected,
                            decision,
                            expected_authority=authority,
                            queue_path=queue,
                        )
                        self.assertEqual(commit.review_status, decision)
                        authority = commit.authority
                        self.assertEqual(
                            authority.state_sha256, sha256_file(result.state)
                        )
                    self.assertCountEqual(opened, [queue, audio])
                    self.assertEqual(decoded, [selected])
            saved = generation_database.read_state(result.state)
            self.assertEqual(saved["items"][neighbor], before["items"][neighbor])
            self.assertEqual(saved["items"][selected]["review_status"], "rejected")
            self.assertEqual(audio.read_bytes(), original)

    def test_review_rejects_changed_neighbor_and_queue_after_lease_acquisition(self):
        for change in ("neighbor", "queue"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item("first"), queue_item("second")]
                queue = write_queue(root / "queue.jsonl", items)
                result = self.run_generation(
                    queue, root / "output", SyntheticRenderer()
                )
                selected, neighbor = (row["queue_id"] for row in items)
                authority = generation_review_authority(result.state, selected)
                before = generation_database.read_state(result.state)
                transaction = generation_database.review_item

                def change_input(path, key, **options):
                    self.assertTrue((path.parent / ".generation-lease.json").exists())
                    target = queue if change == "queue" else path
                    info = target.stat()
                    if change == "queue":
                        target.write_bytes(b"!" + queue.read_bytes()[1:])
                    else:
                        before["items"][neighbor]["review_status"] = "rejected"
                        generation_database.write_state(
                            path, before, changed_items=(neighbor,)
                        )
                    os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
                    return transaction(path, key, **options)

                with (
                    patch.object(generation_database, "review_item", change_input),
                    self.assertRaisesRegex(BulkGenerationError, "changed"),
                ):
                    review_generation_item(
                        result.state,
                        selected,
                        "approved",
                        expected_authority=authority,
                        queue_path=queue,
                    )
                self.assertEqual(generation_database.read_state(result.state), before)
                self.assertFalse(
                    (result.state.parent / ".generation-lease.json").exists()
                )

    def test_review_lease_loss_is_detected_before_state_write(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authority = generation_review_authority(result.state, item["queue_id"])
            state_before = result.state.read_bytes()
            original_writer = review_module._validate_review_locked_authority

            def steal_lease_after_validation(*arguments, **options):
                written = original_writer(*arguments, **options)
                lease_path = result.state.parent / ".generation-lease.json"
                lease = json.loads(lease_path.read_text(encoding="utf-8"))
                lease["lease_id"] = "stolen-after-review-validation"
                atomic_write_json(lease_path, lease, sort_keys=True)
                return written

            with (
                patch.object(
                    review_module,
                    "_validate_review_locked_authority",
                    side_effect=steal_lease_after_validation,
                ),
                self.assertRaisesRegex(BulkGenerationError, "lease ownership changed"),
            ):
                review_generation_item(
                    result.state,
                    item["queue_id"],
                    "approved",
                    expected_authority=authority,
                    queue_path=queue,
                )

            self.assertEqual(result.state.read_bytes(), state_before)

    def test_review_wav_change_before_commit_prevents_canonical_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authority = generation_review_authority(result.state, item["queue_id"])
            state = load_generation_state(result.state, queue)
            audio = result.state.parent / state["items"][item["queue_id"]]["path"]
            state_before = result.state.read_bytes()
            original_writer = review_module._validate_review_locked_authority

            def change_wav_after_validation(*arguments, **options):
                written = original_writer(*arguments, **options)
                write_pcm16_wav(audio, audio_samples() * 0.5, 16_000)
                return written

            with (
                patch.object(
                    review_module,
                    "_validate_review_locked_authority",
                    side_effect=change_wav_after_validation,
                ),
                self.assertRaisesRegex(BulkGenerationError, "authority changed"),
            ):
                review_generation_item(
                    result.state,
                    item["queue_id"],
                    "approved",
                    expected_authority=authority,
                    queue_path=queue,
                )

            self.assertEqual(result.state.read_bytes(), state_before)

    def test_lease_change_after_state_commit_reports_saved_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authority = generation_review_authority(result.state, item["queue_id"])
            original_write = generation_database.review_item

            def steal_after_state_commit(path, key, **options):
                saved = original_write(path, key, **options)
                if Path(path).resolve() == result.state.resolve():
                    lease_path = result.state.parent / ".generation-lease.json"
                    lease = json.loads(lease_path.read_text(encoding="utf-8"))
                    lease["lease_id"] = "stolen-after-state-commit"
                    atomic_write_json(lease_path, lease, sort_keys=True)
                return saved

            with (
                patch.object(
                    generation_database,
                    "review_item",
                    side_effect=steal_after_state_commit,
                ),
                self.assertRaisesRegex(BulkGenerationError, "decision was saved"),
            ):
                review_generation_item(
                    result.state,
                    item["queue_id"],
                    "approved",
                    expected_authority=authority,
                    queue_path=queue,
                )

            saved = generation_database.read_state(result.state)
            self.assertEqual(saved["items"][item["queue_id"]]["status"], "approved")

    def test_cohort_authority_uses_one_shared_state_and_queue_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = root / "queue.jsonl"
            queue.write_bytes(b"exact queue bytes\n")
            queue_sha256 = sha256_file(queue)
            audio_paths = {}
            items = {}
            for index in (1, 2):
                queue_id = f"queue-{index}"
                audio = root / f"audio-{index}.wav"
                audio.write_bytes(f"exact audio {index}".encode())
                audio_paths[queue_id] = audio
                items[queue_id] = {
                    "status": "generated",
                    "review_status": "pending_review",
                    "path": audio.name,
                }
            state_path = root / "generation-state.sqlite3"
            replace_generation_state(
                state_path, {"queue_sha256": queue_sha256, "items": items}
            )
            state_sha256 = sha256_file(state_path)
            authorities = {
                queue_id: review_module.ReviewAuthority(
                    queue_sha256=queue_sha256,
                    state_sha256=state_sha256,
                    item_sha256=review_module._canonical_sha256(item),
                    audio_sha256=sha256_file(audio_paths[queue_id]),
                )
                for queue_id, item in items.items()
            }
            reads = []
            real_read_bytes = review_module.read_regular_bytes

            def tracked_read_bytes(path):
                reads.append(Path(path).resolve())
                return real_read_bytes(path)

            with (
                patch.object(review_module, "read_regular_bytes", tracked_read_bytes),
                patch.object(
                    generation_database, "read_regular_bytes", tracked_read_bytes
                ),
            ):
                state, snapshots = review_module.assert_review_authorities(
                    state_path, authorities, queue
                )

            self.assertEqual(state["items"], items)
            self.assertEqual(set(snapshots), set(items))
            self.assertEqual(reads.count(state_path.resolve()), 1)
            self.assertEqual(reads.count(queue.resolve()), 1)
            audio_paths["queue-1"].write_bytes(b"changed audio")
            with self.assertRaisesRegex(BulkGenerationError, "authority changed"):
                review_module.assert_review_authorities(state_path, authorities, queue)

    def test_cohort_commit_validates_only_newly_approved_wavs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            first_authority = generation_review_authority(
                result.state, first["queue_id"]
            )
            review_generation_item(
                result.state,
                first["queue_id"],
                "approved",
                expected_authority=first_authority,
                queue_path=queue,
            )
            second_authority = generation_review_authority(
                result.state, second["queue_id"]
            )
            state = generation_database.read_state(result.state)
            first_wav = result.state.parent / state["items"][first["queue_id"]]["path"]
            write_pcm16_wav(first_wav, audio_samples() * 0.5, 16_000)
            checked = []
            original_validate = review_module._validate_success_file

            def track_validation(queue_id, item, audio):
                checked.append((queue_id, type(audio)))
                return original_validate(queue_id, item, audio)

            with (
                patch.object(
                    review_module,
                    "_validate_success_file",
                    side_effect=track_validation,
                ),
                patch.object(
                    generation_database,
                    "_read_items",
                    wraps=generation_database._read_items,
                ) as read_items,
            ):
                review_module.review_generation_cohort(
                    result.state,
                    queue,
                    {second["queue_id"]: second_authority},
                    "approved",
                    provenance={"test": "approved-manifest-integrity"},
                )
            state = generation_database.read_state(result.state)
            entries = self.approved_entries(result.state, validate_files=False)

            with self.assertRaisesRegex(BulkGenerationError, "checksum mismatch"):
                self.approved_entries(result.state)

        read_items.assert_called_once()
        self.assertEqual(read_items.call_args.args[2], frozenset({second["queue_id"]}))
        self.assertEqual(
            checked,
            [
                (second["queue_id"], review_module.AuthoritySnapshot),
                (second["queue_id"], type(first_wav)),
            ],
        )
        self.assertEqual(
            state["items"][second["queue_id"]]["review_status"], "approved"
        )
        self.assertEqual(len(entries), 2)

    def test_mixed_cohort_commit_projects_each_item_and_only_approved_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authorities = {
                item["queue_id"]: generation_review_authority(
                    result.state, item["queue_id"]
                )
                for item in (first, second)
            }

            commits = review_module.review_generation_cohort(
                result.state,
                queue,
                authorities,
                {
                    first["queue_id"]: "rejected",
                    second["queue_id"]: "approved",
                },
                provenance={"test": "mixed-cohort"},
            )

            state = load_generation_state(result.state)
            entries = self.approved_entries(result.state, validate_files=False)

        self.assertEqual(
            {
                queue_id: (item["status"], item["review_status"])
                for queue_id, item in state["items"].items()
            },
            {
                first["queue_id"]: ("generated", "rejected"),
                second["queue_id"]: ("approved", "approved"),
            },
        )
        self.assertEqual(
            [(commit.queue_id, commit.review_status) for commit in commits],
            [
                (first["queue_id"], "rejected"),
                (second["queue_id"], "approved"),
            ],
        )
        self.assertEqual(
            [entry["line_id"] for entry in entries],
            [second["line_id"]],
        )

    def test_partial_mixed_cohort_leaves_unsampled_authority_pending(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            third = queue_item("third")
            queue = write_queue(root / "queue.jsonl", [first, second, third])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authorities = {
                item["queue_id"]: generation_review_authority(
                    result.state, item["queue_id"]
                )
                for item in (first, second, third)
            }
            pending_before = load_generation_state(result.state)["items"][
                third["queue_id"]
            ]

            with patch.object(
                generation_database,
                "_write_items",
                wraps=generation_database._write_items,
            ) as write:
                commits = review_module.review_generation_cohort(
                    result.state,
                    queue,
                    authorities,
                    {
                        first["queue_id"]: "rejected",
                        second["queue_id"]: "approved",
                        third["queue_id"]: "pending_review",
                    },
                    provenance={"test": "partial-mixed-cohort"},
                )

            write.assert_called_once()
            self.assertEqual(
                write.call_args.args[2], (first["queue_id"], second["queue_id"])
            )
            self.assertEqual(
                {commit.authority.state_sha256 for commit in commits},
                {sha256_file(result.state)},
            )
            state = load_generation_state(result.state)
            entries = self.approved_entries(result.state, validate_files=False)

        self.assertEqual(
            [(commit.queue_id, commit.review_status) for commit in commits],
            [(first["queue_id"], "rejected"), (second["queue_id"], "approved")],
        )
        self.assertEqual(
            (
                state["items"][third["queue_id"]]["status"],
                state["items"][third["queue_id"]]["review_status"],
            ),
            ("generated", "pending_review"),
        )
        self.assertEqual(state["items"][third["queue_id"]], pending_before)
        self.assertEqual([entry["line_id"] for entry in entries], [second["line_id"]])

    def test_partial_cohort_detects_neighbor_edits_before_and_after_commit(self):
        for when in ("before", "after"):
            with self.subTest(when=when), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item("selected"), queue_item("neighbor")]
                queue = write_queue(root / "queue.jsonl", items)
                result = self.run_generation(
                    queue, root / "output", SyntheticRenderer()
                )
                selected, neighbor = (row["queue_id"] for row in items)
                authorities = generation_review_authorities(result.state, [selected])
                transaction = generation_database.review_cohort

                def edit_neighbor(path, ids, **options):
                    self.assertTrue((path.parent / ".generation-lease.json").exists())
                    if when == "after":
                        receipt = transaction(path, ids, **options)
                    info = path.stat()
                    state = generation_database.read_state(path)
                    state["items"][neighbor]["review_status"] = "rejected"
                    generation_database.write_state(
                        path, state, changed_items=(neighbor,)
                    )
                    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
                    if when == "after":
                        return receipt
                    return transaction(path, ids, **options)

                with (
                    patch.object(generation_database, "review_cohort", edit_neighbor),
                    self.assertRaisesRegex(BulkGenerationError, "changed") as error,
                ):
                    review_module.review_generation_cohort(
                        result.state, queue, authorities, "approved", provenance={}
                    )
                self.assertEqual(
                    "decision was saved" in str(error.exception), when == "after"
                )
                saved = generation_database.read_state(result.state)["items"]
                self.assertEqual(saved[neighbor]["review_status"], "rejected")
                self.assertEqual(
                    saved[selected]["review_status"],
                    "approved" if when == "after" else "pending_review",
                )
                self.assertFalse(
                    (result.state.parent / ".generation-lease.json").exists()
                )

    def test_mixed_cohort_wav_change_before_commit_commits_nothing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authorities = {
                item["queue_id"]: generation_review_authority(
                    result.state, item["queue_id"]
                )
                for item in (first, second)
            }
            state = load_generation_state(result.state, queue)
            audio = result.state.parent / state["items"][first["queue_id"]]["path"]
            state_before = result.state.read_bytes()
            original_writer = review_module._validate_cohort_approved_wavs
            writes = 0

            def mutate_after_validation(*arguments, **options):
                nonlocal writes
                written = original_writer(*arguments, **options)
                writes += 1
                if writes == 1:
                    write_pcm16_wav(audio, audio_samples() * 0.5, 16_000)
                return written

            with (
                patch.object(
                    review_module,
                    "_validate_cohort_approved_wavs",
                    side_effect=mutate_after_validation,
                ),
                self.assertRaisesRegex(BulkGenerationError, "authority changed"),
            ):
                review_module.review_generation_cohort(
                    result.state,
                    queue,
                    authorities,
                    {
                        first["queue_id"]: "rejected",
                        second["queue_id"]: "approved",
                    },
                    provenance={"test": "mixed-wav-race"},
                )

            self.assertEqual(result.state.read_bytes(), state_before)

    def test_mixed_cohort_lease_loss_after_state_reports_saved_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = queue_item("first")
            second = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first, second])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authorities = {
                item["queue_id"]: generation_review_authority(
                    result.state, item["queue_id"]
                )
                for item in (first, second)
            }
            original_write = generation_database.review_cohort

            def steal_after_state_commit(path, state, **options):
                saved = original_write(path, state, **options)
                if Path(path).resolve() == result.state.resolve():
                    lease_path = result.state.parent / ".generation-lease.json"
                    lease = json.loads(lease_path.read_text(encoding="utf-8"))
                    lease["lease_id"] = "stolen-after-mixed-state"
                    atomic_write_json(lease_path, lease, sort_keys=True)
                return saved

            with (
                patch.object(
                    generation_database,
                    "review_cohort",
                    side_effect=steal_after_state_commit,
                ),
                self.assertRaisesRegex(BulkGenerationError, "lease ownership changed"),
            ):
                review_module.review_generation_cohort(
                    result.state,
                    queue,
                    authorities,
                    {
                        first["queue_id"]: "rejected",
                        second["queue_id"]: "approved",
                    },
                    provenance={"test": "mixed-lease-race"},
                )

            state = load_generation_state(result.state, queue)
            entries = self.approved_entries(result.state, validate_files=False)

        self.assertEqual(state["items"][first["queue_id"]]["review_status"], "rejected")
        self.assertEqual(
            state["items"][second["queue_id"]]["review_status"], "approved"
        )
        self.assertEqual([entry["line_id"] for entry in entries], [second["line_id"]])

    def test_cohort_approval_wav_change_after_state_reports_saved_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item("cohort-race")
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            authority = generation_review_authority(result.state, item["queue_id"])
            state = load_generation_state(result.state, queue)
            audio = result.state.parent / state["items"][item["queue_id"]]["path"]
            original_write = generation_database.review_cohort

            def mutate_after_state_commit(path, state, **options):
                saved = original_write(path, state, **options)
                if Path(path).resolve() == result.state.resolve():
                    write_pcm16_wav(audio, audio_samples() * 0.5, 16_000)
                return saved

            with (
                patch.object(
                    generation_database,
                    "review_cohort",
                    side_effect=mutate_after_state_commit,
                ),
                self.assertRaisesRegex(BulkGenerationError, "decision was saved"),
            ):
                review_module.review_generation_cohort(
                    result.state,
                    queue,
                    {item["queue_id"]: authority},
                    "approved",
                    provenance={"test": "cohort-wav-race"},
                )

            committed = generation_database.read_state(result.state)
            entries = self.approved_entries(result.state, validate_files=False)
            library = GeneratedAudioLibrary.load_optional(result.state)
            # Playback trusts the committed local recording; explicit review checks bytes.
            self.assertIsNotNone(library.find(item["line_id"], item["text_sha256"]))

        self.assertEqual(
            committed["items"][item["queue_id"]]["review_status"], "approved"
        )
        self.assertEqual(len(entries), 1)

    def test_unavailable_repaired_audio_retains_valid_failure_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            repaired = self.run_generation(
                queue,
                output,
                SyntheticRenderer(),
                retries=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=FailureRepairPolicy(
                    bounded_seed_retry_queue_ids=(item["queue_id"],)
                ),
            )
            before = load_generation_state(repaired.state, queue)
            (output / before["items"][item["queue_id"]]["path"]).unlink()

            snapshot = bulk_module.GenerationQueueSnapshot.capture(queue)
            recover_unavailable_generation_audio(
                repaired.state,
                snapshot.index,
                snapshot.sha256,
                check_cancelled=lambda: None,
            )

            state = load_generation_state(repaired.state, queue)
            unavailable = state["items"][item["queue_id"]]
            self.assertEqual(
                unavailable["failure_repair"],
                before["items"][item["queue_id"]]["failure_repair"],
            )
            self.assertEqual(
                unavailable["failure"]["kind"], "generated_audio_unavailable"
            )
            self.assertEqual(
                generation_failure_repair_plan(repaired.state, queue)["records"][0][
                    "action"
                ],
                "safe_resume",
            )

    def test_resume_trusts_completed_wav_and_explicit_review_checks_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            state = generation_database.read_state(result.state)
            audio = result.state.parent / state["items"][item["queue_id"]]["path"]
            write_pcm16_wav(audio, audio_samples() * 0.5, 16_000)

            resumed = self.run_generation(queue, root / "output", SyntheticRenderer())
            self.assertEqual(resumed.skipped_existing, 1)
            with self.assertRaisesRegex(BulkGenerationError, "checksum"):
                review_generation_item(result.state, item["queue_id"], "approved")

    def test_local_resume_publication_and_failure_counts_do_not_read_completed_wavs(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(),
                approve_validated_audio=True,
            )
            renderer = SyntheticRenderer()
            with patch.object(
                manifest_module,
                "read_regular_bytes",
                side_effect=AssertionError("Completed local WAV must not be reopened"),
            ):
                for _ in range(2):
                    resumed = self.run_generation(queue, root / "output", renderer)
                    self.assertEqual(resumed.skipped_existing, 1)
                    self.assertEqual(
                        load_generation_state(
                            result.state, queue, validate_files=False
                        )["items"][item["queue_id"]]["status"],
                        "approved",
                    )
                    generation_failure_report(result.state, queue)
                    bulk_module.validate_generation_output(result.state)
            self.assertEqual(renderer.requests, [])

    def test_exact_selection_preserves_queue_order_and_counts_before_limit(self):
        filtered = queue_item("filtered")
        first = queue_item("zulu")
        source = queue_item("source", action="prefer_source_audio")
        second = queue_item("alpha")
        last = queue_item("last")
        selected = [
            filtered,
            queue_item("other", character="Other"),
            first,
            source,
            second,
            last,
        ]
        unselected = [
            queue_item("manual", action="manual_review"),
            queue_item("unselected"),
        ]
        for prefer_source, skipped_actions, eligible in (
            (False, 2, [first, second, last]),
            (True, 1, [first, source, second, last]),
        ):
            with (
                self.subTest(prefer_source=prefer_source),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                queue = write_queue(root / "queue.jsonl", unselected + selected)
                renderer = SyntheticRenderer()
                examined = []

                def item_filter(item):
                    examined.append(item.queue_id)
                    return item.queue_id != filtered["queue_id"]

                result = self.run_generation(
                    queue,
                    root / "output",
                    renderer,
                    include_queue_ids=[item["queue_id"] for item in reversed(selected)],
                    include_prefer_source=prefer_source,
                    include_characters=["Hero"],
                    item_filter=item_filter,
                    limit=2,
                )

                self.assertEqual(
                    [request.text for request in renderer.requests],
                    [item["text"] for item in eligible[:2]],
                )
                self.assertEqual(
                    examined, [item["queue_id"] for item in [filtered, *eligible]]
                )
                self.assertEqual(result.skipped_actions, skipped_actions)
                self.assertEqual(result.skipped_characters, 1)
                self.assertEqual(result.skipped_items, 2)

    def test_skip_filters_and_limit_apply_before_existing_skip(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [
                queue_item("existing"),
                queue_item("limited"),
                queue_item("other", character="Other"),
                queue_item("manual", action="manual_review"),
            ]
            queue = write_queue(root / "queue.jsonl", items)
            output = root / "output"
            self.run_generation(queue, output, SyntheticRenderer(), limit=1)
            renderer = SyntheticRenderer()
            result = self.run_generation(
                queue,
                output,
                renderer,
                limit=1,
                include_characters={"Hero"},
            )

        self.assertEqual(result.skipped_existing, 1)
        self.assertEqual(result.skipped_actions, 1)
        self.assertEqual(result.skipped_characters, 1)
        self.assertEqual(result.generated, 0)
        self.assertEqual(renderer.requests, [])

    def test_live_lease_blocks_and_stale_lease_recovery_ignores_legacy_job_decoy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "job" / "generated-audio"
            output.mkdir(parents=True)
            lease = {
                "schema": "vntts.authoring-generation-lease",
                "schema_version": 1,
                "queue_sha256": sha256_file(queue),
                "pid": 123,
            }
            atomic_write_json(output / ".generation-lease.json", lease)
            with self.assertRaisesRegex(BulkGenerationError, "Another generation"):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    process_checker=lambda _pid: True,
                )

            result = self.run_generation(
                queue,
                output,
                SyntheticRenderer(),
                process_checker=lambda _pid: False,
            )
            self.assertEqual(result.generated, 1)
            archived_lease = next((output / "interrupted").glob("*.json"))
            recovered = load_generation_state(result.state, queue)[
                "interrupted_processes"
            ][0]
            self.assertEqual(recovered["pid"], 123)
            self.assertEqual(recovered["lease_sha256"], sha256_file(archived_lease))

            second_output = root / "active-job" / "generated-audio"
            second_output.mkdir(parents=True)
            atomic_write_json(
                second_output.parent / "job.json",
                {"status": "running", "pid": os.getpid()},
            )
            with patch.object(
                bulk_module, "_load_json", side_effect=AssertionError("read legacy job")
            ):
                ignored = self.run_generation(
                    queue,
                    second_output,
                    SyntheticRenderer(),
                    process_checker=lambda _pid: True,
                )
            self.assertEqual(ignored.generated, 1)

    def test_stale_lease_recovery_cannot_archive_a_replacement_owner(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            output.mkdir()
            lease_path = output / ".generation-lease.json"
            stale = {
                "schema": "vntts.authoring-generation-lease",
                "schema_version": 1,
                "queue_sha256": sha256_file(queue),
                "pid": 999999,
                "hostname": socket.gethostname(),
                "process_started_at": "stale-start",
                "lease_id": "stale-owner",
            }
            replacement = {
                **stale,
                "pid": os.getpid(),
                "process_started_at": process_started_at(os.getpid()),
                "lease_id": "live-replacement",
            }
            atomic_write_json(lease_path, stale)
            archive = generation_lease_module.archive_interrupted_artifact

            def replace_before_archive(*args, **kwargs):
                atomic_write_json(lease_path, replacement)
                return archive(*args, **kwargs)

            with (
                patch.object(
                    generation_lease_module,
                    "archive_interrupted_artifact",
                    side_effect=replace_before_archive,
                ),
                self.assertRaisesRegex(BulkGenerationError, "changed before recovery"),
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    process_checker=lambda _pid: False,
                )

            self.assertEqual(
                json.loads(lease_path.read_text(encoding="utf-8")), replacement
            )
            self.assertEqual(list((output / "interrupted").glob("*.json")), [])

    def test_generation_lease_cleanup_waits_for_guard_and_removes_its_owner(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            lease = bulk_module._GenerationLease(
                output,
                "1" * 64,
                process_checker=lambda _pid: False,
            )
            lease.__enter__()
            acquired = Event()

            def hold_guard():
                with exclusive_advisory_lock(output / ".generation-lease.guard"):
                    acquired.set()
                    Event().wait(0.05)

            holder = Thread(target=hold_guard)
            holder.start()
            self.assertTrue(acquired.wait(1))

            lease.__exit__(None, None, None)
            holder.join(1)

            self.assertFalse((output / ".generation-lease.json").exists())
            self.assertFalse(holder.is_alive())

    def test_failed_generation_lease_write_leaves_no_partial_owner(self):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            output.mkdir()
            lease = bulk_module._GenerationLease(
                output,
                "1" * 64,
                process_checker=lambda _pid: False,
            )
            real_fsync = os.fsync

            def fail_lease_fsync(descriptor):
                if os.fstat(descriptor).st_size > 1:
                    raise OSError("disk full")
                return real_fsync(descriptor)

            with (
                patch(
                    "vntts.authoring.generation_lease.os.fsync",
                    side_effect=fail_lease_fsync,
                ),
                self.assertRaises((OSError, BulkGenerationError)),
            ):
                lease.__enter__()

            self.assertFalse(lease.path.exists())
            with bulk_module._GenerationLease(
                output,
                "1" * 64,
                process_checker=lambda _pid: False,
            ) as recovered:
                recovered.assert_owned()
            self.assertFalse(lease.path.exists())

    def test_live_lease_with_unknown_start_identity_blocks_takeover(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            output.mkdir()
            lease_path = output / ".generation-lease.json"
            atomic_write_json(
                lease_path,
                {
                    "schema": "vntts.authoring-generation-lease",
                    "schema_version": 1,
                    "queue_sha256": sha256_file(queue),
                    "pid": 123,
                    "hostname": socket.gethostname(),
                    "process_started_at": "known-start",
                    "lease_id": "live-unknown-start",
                },
            )

            with (
                patch(
                    "vntts.process_status.process_started_at",
                    return_value=None,
                ),
                self.assertRaisesRegex(BulkGenerationError, "Another generation"),
            ):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    process_checker=lambda _pid: True,
                )

            preserved = json.loads(lease_path.read_text(encoding="utf-8"))

        self.assertEqual(preserved["lease_id"], "live-unknown-start")

    def test_sparse_legacy_failure_resumes_without_rewriting_schema(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_item = queue_item("first")
            second_item = queue_item("second")
            queue = write_queue(root / "queue.jsonl", [first_item, second_item])
            output = root / "output"
            self.run_generation(queue, output, SyntheticRenderer(), limit=1)
            state_path = output / "generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["schema"] = STATE_SCHEMA
            state["items"][second_item["queue_id"]] = {
                "status": "failed",
                "attempts": 7,
                "seed": 6,
                "last_error": "Legacy limit",
                "updated_at": "2026-08-16T10:00:00+00:00",
            }
            replace_generation_state(state_path, state)
            renderer = SyntheticRenderer()

            result = self.run_generation(queue, output, renderer, retries=0, seed=0)
            resumed = load_generation_state(state_path, queue)

        self.assertEqual(result.generated, 1)
        self.assertEqual(renderer.requests[0].seed, 7)
        self.assertEqual(resumed["schema"], STATE_SCHEMA)
        self.assertEqual(resumed["items"][second_item["queue_id"]]["attempts"], 8)
        self.assertEqual(
            resumed["items"][first_item["queue_id"]]["status"], "generated"
        )
        self.assertEqual(resumed["schema"], STATE_SCHEMA)

    def test_explicit_legacy_failure_regeneration_starts_fresh_provider_seed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item("legacy")
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            state_path = output / "generation-state.sqlite3"
            output.mkdir()
            replace_generation_state(
                state_path,
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": 1,
                    "queue_sha256": sha256_file(queue),
                    "game": "Synthetic Game",
                    "language": "en",
                    "active": None,
                    "items": {
                        item["queue_id"]: {
                            "status": "failed",
                            "attempts": 7,
                            "seed": 6,
                            "last_error": "Legacy limit",
                            "updated_at": "2026-08-16T10:00:00+00:00",
                        }
                    },
                },
            )
            renderer = SyntheticRenderer()

            result = self.run_generation(
                queue,
                output,
                renderer,
                retries=0,
                seed=0,
                include_queue_ids=(item["queue_id"],),
                regenerate_existing=True,
            )
            regenerated = load_generation_state(state_path, queue)["items"][
                item["queue_id"]
            ]

        self.assertEqual(result.generated, 1)
        self.assertEqual(renderer.requests[0].seed, 0)
        self.assertEqual(regenerated["attempts"], 8)
        self.assertEqual(
            regenerated["attempts_by_provider"],
            {"legacy-unbound": 7, "synthetic": 1},
        )

    def test_rejects_forged_active_identity_before_consuming_attempt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            output.mkdir()
            replace_generation_state(
                output / "generation-state.sqlite3",
                {
                    "schema": STATE_SCHEMA,
                    "schema_version": 1,
                    "game": "Synthetic Game",
                    "language": "en",
                    "queue_sha256": sha256_file(queue),
                    "items": {},
                    "active": {
                        "queue_id": item["queue_id"],
                        "line_id": "wrong-line",
                        "text": "wrong text",
                        "phase": "generating",
                        "attempt": 1,
                        "attempt_limit": 1,
                        "total_attempts": 1,
                        "seed": 0,
                    },
                },
            )

            with self.assertRaisesRegex(BulkGenerationError, "line_id"):
                self.run_generation(queue, output, SyntheticRenderer())
            unchanged = generation_database.read_state(
                output / "generation-state.sqlite3"
            )

        self.assertEqual(unchanged["active"]["line_id"], "wrong-line")
        self.assertEqual(unchanged["items"], {})

    def test_control_snapshot_hashes_a_shared_reference_once_per_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            control = root / "reference.wav"
            control.write_bytes(b"first reference")
            original_digest = sha256_file(control)
            roles = ("narrator_selection:Narrator", "voice_reference:0001")
            controls = dict.fromkeys(roles, control)

            with patch.object(
                bulk_module,
                "sha256_control_path",
                wraps=bulk_module.sha256_control_path,
            ) as hash_control:
                original_snapshot = bulk_module.snapshot_generation_control_files(
                    controls
                )
                hash_control.assert_called_once_with(control)
                self.assertEqual(
                    [(record["role"], record["path"]) for record in original_snapshot],
                    [(role, control) for role in roles],
                )
                self.assertEqual(
                    [record["sha256"] for record in original_snapshot],
                    [original_digest] * len(roles),
                )

                replacement = root / "replacement.wav"
                replacement.write_bytes(b"replacement reference")
                replacement.replace(control)
                replacement_digest = sha256_file(control)
                hash_control.reset_mock()

                updated_snapshot = bulk_module.snapshot_generation_control_files(
                    controls
                )

                hash_control.assert_called_once_with(control)
                self.assertEqual(
                    [record["sha256"] for record in updated_snapshot],
                    [replacement_digest] * len(roles),
                )

    def test_control_snapshot_checks_expected_digest_for_each_role(self):
        with TemporaryDirectory() as directory:
            control = Path(directory) / "reference.wav"
            control.write_bytes(b"shared reference")
            digest = sha256_file(control)
            roles = ("narrator_selection:Narrator", "voice_reference:0001")

            for role in roles:
                with self.subTest(role=role):
                    controls = dict.fromkeys(roles, (control, digest))
                    controls[role] = (control, "0" * 64)
                    with self.assertRaisesRegex(
                        bulk_module.BulkGenerationSourceChangedError,
                        rf"{role!r} changed before",
                    ):
                        bulk_module.snapshot_generation_control_files(controls)

    def test_generation_uses_admitted_control_identity_until_next_operation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            control = root / "reference.wav"
            control.write_bytes(b"AAAA")
            original_stat = control.stat()

            def mutate_control(_request):
                control.write_bytes(b"BBBB")
                os.utime(
                    control,
                    ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns),
                )

            admitted_sha256 = sha256_file(control)
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(inspect_state=mutate_control),
                control_files={"voice_reference": control},
            )

            state = generation_database.read_state(result.state)
            stored = state["items"][item["queue_id"]]
            controls = state["synthesis_controls"][
                stored["synthesis_provenance_sha256"]
            ]
            self.assertEqual(result.generated, 1)
            self.assertIsNone(state["active"])
            self.assertEqual(controls[0]["sha256"], admitted_sha256)
            with self.assertRaisesRegex(BulkGenerationError, "changed before"):
                self.run_generation(
                    queue,
                    root / "output",
                    SyntheticRenderer(),
                    control_files={"voice_reference": (control, admitted_sha256)},
                )

    def test_synthesis_control_registry_rejects_embedded_nul_paths(self):
        for path in ("nested/weights.bin", "\x00", "nested/weights\x00.bin"):
            files = [{"path": path, "sha256": "a" * 64}]
            state = {
                "synthesis_controls": {
                    "b" * 64: [
                        {
                            "role": "model_artifact",
                            "kind": "directory",
                            "path": "model",
                            "sha256": control_directory_digest(files),
                            "files": files,
                        }
                    ]
                }
            }
            with self.subTest(path=path):
                if "\x00" in path:
                    with self.assertRaisesRegex(
                        BulkGenerationError, "file path is invalid"
                    ):
                        validate_synthesis_controls(state)
                else:
                    validate_synthesis_controls(state)

    def test_directory_control_inventory_binds_every_tree_entry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            model = root / "model"
            (model / "nested").mkdir(parents=True)
            (model / "config.json").write_text("{}", encoding="utf-8")
            (model / "nested" / "weights.bin").write_bytes(b"weights")

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(),
                control_files={"model_artifact": model},
            )

            state = generation_database.read_state(result.state)
            generated = state["items"][item["queue_id"]]
            controls = state["synthesis_controls"][
                generated["synthesis_provenance_sha256"]
            ]
            model_control = controls[0]
            self.assertEqual(model_control["kind"], "directory")
            self.assertEqual(
                [record["path"] for record in model_control["files"]],
                ["config.json", "nested/weights.bin"],
            )
            self.assertEqual(
                load_generation_state(result.state, queue)["synthesis_controls"],
                state["synthesis_controls"],
            )

    def test_cli_rechecks_local_model_directory_after_backend_start(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(
                root / "queue.jsonl", [queue_item(character="Narrator")]
            )
            (root / "reference.wav").write_bytes(b"voice")
            manifest = root / "voices.json"
            manifest.write_text(
                '{"voices":[{"character":"Narrator","speaker":"Narrator",'
                '"references":["reference.wav"]}]}',
                encoding="utf-8",
            )
            model = root / "model"
            model.mkdir()
            weights = model / "weights.bin"
            weights.write_bytes(b"AAAA")
            stat_before = weights.stat()
            replacement = root / "replacement.bin"
            replacement.write_bytes(b"BBBB")
            os.utime(replacement, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns))
            arguments = create_parser().parse_args(
                [
                    "generate",
                    "--backend",
                    "moss-tts",
                    "--model",
                    str(model),
                    "--queue",
                    str(queue),
                    "--voice-manifest",
                    str(manifest),
                    "--output",
                    str(root / "output"),
                ]
            )
            renderer = SyntheticRenderer(diagnostics_backend="moss-tts")
            renderer.name = "moss-tts"

            def start(*_args, **_kwargs):
                replacement.replace(weights)
                return renderer

            with self.assertRaisesRegex(
                bulk_module.BulkGenerationSourceChangedError,
                "'model_artifact' changed before",
            ):
                run_cli_generation(arguments, backend_factory=start)
            self.assertFalse(renderer.requests)
            self.assertFalse(generation_database.state_path(arguments.output).exists())

    def test_lease_takeover_is_detected_and_successor_lease_is_not_unlinked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"

            def replace_lease(_request):
                lease_path = output / ".generation-lease.json"
                lease = json.loads(lease_path.read_text(encoding="utf-8"))
                lease["lease_id"] = "successor"
                atomic_write_json(lease_path, lease, sort_keys=True)

            with self.assertRaisesRegex(BulkGenerationError, "ownership"):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(inspect_state=replace_lease),
                )

            successor = json.loads(
                (output / ".generation-lease.json").read_text(encoding="utf-8")
            )

        self.assertEqual(successor["lease_id"], "successor")

    def test_lease_takeover_before_final_wav_publication_leaves_state_unmodified(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            original_inspection = bulk_module.inspect_generated_speech_samples

            def lose_lease(*args, **kwargs):
                inspected = original_inspection(*args, **kwargs)
                lease_path = output / ".generation-lease.json"
                lease = json.loads(lease_path.read_text(encoding="utf-8"))
                lease["lease_id"] = "successor"
                atomic_write_json(lease_path, lease, sort_keys=True)
                return inspected

            with (
                patch.object(
                    bulk_module,
                    "inspect_generated_speech_samples",
                    side_effect=lose_lease,
                ),
                self.assertRaisesRegex(BulkGenerationError, "ownership"),
            ):
                self.run_generation(queue, output, SyntheticRenderer())

            state = generation_database.read_state(output / "generation-state.sqlite3")
            completed = [
                path
                for path in output.rglob("*.wav")
                if not path.name.endswith(".partial.wav")
            ]

        self.assertEqual(state["items"], {})
        self.assertEqual(completed, [])

    def test_state_validation_revalidates_canonical_queue_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(
                queue, root / "generated-audio", SyntheticRenderer()
            )
            (root / "workspace.json").write_text("{}", encoding="utf-8")
            state = generation_database.read_state(result.state)
            state["items"][item["queue_id"]]["line_id"] = "wrong-line"
            replace_generation_state(result.state, state)

            with self.assertRaisesRegex(BulkGenerationError, "identity"):
                load_generation_state(result.state, queue)

    def test_review_respects_live_generation_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            lease_path = result.state.parent / ".generation-lease.json"
            atomic_write_json(
                lease_path,
                {
                    "schema": "vntts.authoring-generation-lease",
                    "schema_version": 1,
                    "queue_sha256": sha256_file(queue),
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "process_started_at": process_started_at(os.getpid()),
                    "lease_id": "live",
                },
            )

            with self.assertRaisesRegex(BulkGenerationError, "Another generation"):
                review_generation_item(result.state, item["queue_id"], "approved")

            state = generation_database.read_state(result.state)

        self.assertEqual(state["items"][item["queue_id"]]["status"], "generated")

    def test_missing_current_provenance_fails_before_review_mutation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            state = generation_database.read_state(result.state)
            del state["items"][item["queue_id"]]["provider"]
            replace_generation_state(result.state, state)

            with self.assertRaisesRegex(BulkGenerationError, "provider"):
                review_generation_item(result.state, item["queue_id"], "approved")

            unchanged = generation_database.read_state(result.state)

        self.assertEqual(unchanged["items"][item["queue_id"]]["status"], "generated")

    def test_backend_provider_model_and_diagnostics_must_match(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()
            with self.assertRaisesRegex(BulkGenerationError, "provider"):
                run_bulk_generation(
                    queue,
                    root / "provider",
                    renderer,
                    provider="forged",
                    model="synthetic-v1",
                )
            renderer.model_name = "actual-model"
            with self.assertRaisesRegex(BulkGenerationError, "model"):
                self.run_generation(queue, root / "model", renderer)

            renderer.name = "synthetic"
            renderer.model_name = "synthetic-v1"
            renderer.diagnostics_backend = "other"
            with self.assertRaisesRegex(BulkGenerationError, "diagnostics"):
                self.run_generation(queue, root / "diagnostics", renderer, retries=0)

    def test_silence_gate_rejects_long_spans_that_pass_peak_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            pcm = np.zeros(16_000 * 2, dtype=np.float32)
            pcm[-4_000:] = audio_samples()[:4_000]
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(pcm=pcm),
                retries=0,
            )
            state = load_generation_state(result.state, queue)
            stored = state["items"][item["queue_id"]]
            diagnostic = read_failed_audio(
                root / "output", item["queue_id"], stored["failure_audio"]
            )
            self.assertTrue(diagnostic.startswith(b"RIFF"))
            self.assertEqual(stored["line_id"], item["line_id"])
            self.assertEqual(stored["text_sha256"], item["text_sha256"])
            self.assertEqual(self.approved_entries(result.state), [])

        self.assertEqual(result.generated, 0)
        self.assertIn("leading silence", state["items"][item["queue_id"]]["last_error"])
        failure = state["items"][item["queue_id"]]["failure"]
        self.assertEqual(failure["kind"], "speech_silence")
        self.assertGreater(failure["speech_quality"]["leading_silence_seconds"], 0.8)
        self.assertIn("leading silence", failure["silence_failures"][0])

    def test_failed_audio_tracks_latest_attempt_and_success_removes_it(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            for scale in (1, 0.5):
                result = self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(
                        [SynthesisCompletion.LIMITED], pcm=audio_samples() * scale
                    ),
                    retries=0,
                )
                stored = load_generation_state(result.state, queue)["items"][
                    item["queue_id"]
                ]
                payload = read_failed_audio(
                    output, item["queue_id"], stored["failure_audio"]
                )
                if scale == 1:
                    first_payload = payload
                else:
                    self.assertNotEqual(payload, first_payload)
                self.assertEqual(len(list((output / ".failed-audio").glob("*.wav"))), 1)
            self.run_generation(queue, output, SyntheticRenderer(), retries=0)
            self.assertEqual(list((output / ".failed-audio").glob("*.wav")), [])

    def test_failure_without_audio_replaces_previous_diagnostic(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            result = self.run_generation(
                queue, output, SyntheticRenderer([RuntimeError("no audio")]), retries=0
            )
            stored = load_generation_state(result.state, queue)["items"][
                item["queue_id"]
            ]
            self.assertEqual(stored["failure_audio"], {"created": False})
            self.assertEqual(stored["last_error"], "no audio")
            self.assertEqual(list((output / ".failed-audio").glob("*.wav")), [])

    def test_cancelled_attempt_preserves_previous_failed_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            failed = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            stored = load_generation_state(failed.state, queue)["items"][
                item["queue_id"]
            ]
            metadata = stored["failure_audio"]
            payload = read_failed_audio(output, item["queue_id"], metadata)
            for _ in range(2):
                cancelled = self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(
                        [SynthesisCompletion.CANCELLED], pcm=audio_samples() / 2
                    ),
                    retries=0,
                )
                stored = load_generation_state(cancelled.state, queue)["items"][
                    item["queue_id"]
                ]
                previous = stored["failure"]["previous_failure"]
                self.assertTrue(cancelled.cancelled)
                self.assertEqual(stored["failure_audio"], {"created": False})
                self.assertEqual(previous["failure_audio"], metadata)
                self.assertEqual(
                    read_failed_audio(
                        output, item["queue_id"], previous["failure_audio"]
                    ),
                    payload,
                )
                self.assertEqual(len(list((output / ".failed-audio").glob("*.wav"))), 1)

    def test_cancelled_retry_keeps_latest_failure_and_its_audio_from_same_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            for scale in (1, 0.5):
                result = self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(
                        [SynthesisCompletion.LIMITED, SynthesisCompletion.CANCELLED],
                        pcm=audio_samples() * scale,
                    ),
                    retries=1,
                )
                stored = load_generation_state(result.state, queue)["items"][
                    item["queue_id"]
                ]
                previous = stored["failure"]["previous_failure"]
                metadata = previous["failure_audio"]
                payload = read_failed_audio(output, item["queue_id"], metadata)
                self.assertTrue(result.cancelled)
                self.assertEqual(previous["attempts"], 1 if scale == 1 else 2)
                self.assertEqual(previous["failure"]["kind"], "missed_eos_audio_limit")
                self.assertEqual(
                    hashlib.sha256(payload).hexdigest(), metadata["sha256"]
                )
                if scale == 1:
                    first_payload = payload
                else:
                    self.assertNotEqual(payload, first_payload)

    def test_success_commit_failure_keeps_previous_failed_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            failed = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            stored = load_generation_state(failed.state, queue)["items"][
                item["queue_id"]
            ]
            metadata = stored["failure_audio"]
            payload = read_failed_audio(output, item["queue_id"], metadata)
            write_state = bulk_module.write_generation_state

            def fail_success_commit(path, state, **options):
                if state["items"][item["queue_id"]]["status"] == "generated":
                    raise OSError("state commit failed")
                return write_state(path, state, **options)

            with (
                patch.object(
                    bulk_module,
                    "write_generation_state",
                    side_effect=fail_success_commit,
                ),
                self.assertRaisesRegex(OSError, "state commit failed"),
            ):
                self.run_generation(queue, output, SyntheticRenderer(), retries=0)
            self.assertEqual(
                read_failed_audio(output, item["queue_id"], metadata), payload
            )

    def test_diagnostic_retention_failure_preserves_synthesis_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            result = self.run_generation(
                queue,
                output,
                SyntheticRenderer(
                    [SynthesisCompletion.LIMITED],
                    inspect_state=lambda request: (output / ".failed-audio").write_text(
                        "directory unavailable"
                    ),
                ),
                retries=0,
            )
            stored = load_generation_state(result.state, queue)["items"][
                item["queue_id"]
            ]
            self.assertEqual(stored["failure_audio"], {"created": True})
            self.assertEqual(stored["failure"]["kind"], "missed_eos_audio_limit")
            self.assertEqual(self.approved_entries(result.state), [])

    def test_selected_silence_failure_can_be_captured_only_as_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            tone = audio_samples()
            pcm = np.concatenate((tone, np.zeros(16_000 * 2, dtype=np.float32), tone))
            evidence = root / "evidence"

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(pcm=pcm),
                retries=0,
                include_queue_ids=(item["queue_id"],),
                silence_failure_evidence=evidence,
            )
            document = load_silence_failure_evidence(evidence)
            state = load_generation_state(result.state, queue)
            state_sha256 = sha256_file(result.state)
            published_wavs = list((root / "output" / "audio").rglob("*.wav"))
            for version in (True, 1.0, [], {}):
                with self.subTest(evidence_version=version):
                    malformed = dict(document, schema_version=version)
                    (evidence / "evidence.json").write_text(json.dumps(malformed))
                    with self.assertRaisesRegex(
                        SilenceFailureEvidenceError, "malformed"
                    ):
                        load_silence_failure_evidence(evidence)
            (evidence / "evidence.json").write_text(json.dumps(document))
            tampered = json.loads((evidence / "evidence.json").read_text())
            tampered["metadata"]["state_item"]["seed"] = 999
            (evidence / "evidence.json").write_text(json.dumps(tampered))
            with self.assertRaisesRegex(SilenceFailureEvidenceError, "state item"):
                load_silence_failure_evidence(evidence)

        self.assertEqual(result.generated, 0)
        self.assertEqual(state["items"][item["queue_id"]]["status"], "failed")
        self.assertFalse(document["reviewable"])
        self.assertFalse(document["generated_outcome"])
        self.assertEqual(document["metadata"]["queue_id"], item["queue_id"])
        self.assertEqual(document["metadata"]["state_sha256"], state_sha256)
        self.assertEqual(
            document["metadata"]["state_item"]["failure"]["kind"],
            "speech_silence",
        )
        self.assertEqual(published_wavs, [])

    def test_silence_evidence_publication_failure_preserves_checkpoint_and_recovers(
        self,
    ):
        for failure, target in (
            (
                SilenceFailureEvidenceError("synthetic evidence publication failure"),
                "vntts.authoring.bulk_generation.publish_silence_failure_evidence",
            ),
            (
                PermissionError("synthetic evidence write failure"),
                "vntts.authoring.silence_evidence.atomic_write_json",
            ),
        ):
            with (
                self.subTest(failure=type(failure).__name__),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                item = queue_item(
                    text="The gate is already open. We should leave before dawn."
                )
                queue = write_queue(root / "queue.jsonl", [item])
                source = queue.read_bytes()
                output = root / "output"
                evidence = root / "evidence"
                tone = audio_samples()
                pcm = np.concatenate(
                    (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
                )
                saved = {}

                def fail_publication(*arguments, **options):
                    for name in ("generation-state.sqlite3",):
                        saved[name] = (output / name).read_bytes()
                    raise failure

                with patch(target, side_effect=fail_publication):
                    with self.assertRaisesRegex(
                        BulkGenerationError, str(failure)
                    ) as caught:
                        self.run_generation(
                            queue,
                            output,
                            SyntheticRenderer(pcm=pcm),
                            retries=0,
                            include_queue_ids=(item["queue_id"],),
                            silence_failure_evidence=evidence,
                        )
                self.assertIs(caught.exception.__cause__, failure)
                for name, payload in saved.items():
                    self.assertEqual((output / name).read_bytes(), payload)
                state = load_generation_state(
                    output / "generation-state.sqlite3", queue
                )
                self.assertIsNone(state["active"])
                stored = state["items"][item["queue_id"]]
                self.assertEqual(stored["status"], "failed")
                self.assertEqual(stored["failure"]["kind"], "speech_silence")
                self.assertEqual(stored["attempts"], 1)
                self.assertEqual(
                    self.approved_entries(output / "generation-state.sqlite3"), []
                )
                self.assertEqual(queue.read_bytes(), source)
                self.assertFalse(evidence.exists())
                self.assertFalse(list(root.glob(".evidence.staging-*")))
                self.assertFalse((output / ".generation-lease.json").exists())
                self.assertFalse(list((output / "audio").rglob("*.wav")))

                recovered = self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(pcm=pcm),
                    retries=0,
                    include_queue_ids=(item["queue_id"],),
                    silence_failure_evidence=evidence,
                )
                document = load_silence_failure_evidence(evidence)
                self.assertEqual(recovered.generated, 0)
                self.assertEqual(recovered.failed, 1)
                self.assertEqual(document["metadata"]["state_item"]["attempts"], 2)
                self.assertEqual(
                    document["metadata"]["state_sha256"], sha256_file(recovered.state)
                )
                self.assertEqual(queue.read_bytes(), source)
                self.assertFalse(list((output / "audio").rglob("*.wav")))

    def test_cli_silence_evidence_write_failure_is_actionable_without_traceback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            voice_manifest = root / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Hero",
                                "speaker": "anna",
                                "aliases": [],
                                "references": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            sources = {path: path.read_bytes() for path in (queue, voice_manifest)}
            tone = audio_samples()
            pcm = np.concatenate((tone, np.zeros(16_000 * 2, dtype=np.float32), tone))
            renderer = SyntheticRenderer(pcm=pcm)
            renderer.shutdown = Mock()
            output = root / "output"
            evidence = root / "evidence"
            errors = StringIO()

            def create_renderer(name, _registry, _cache, **options):
                renderer.name = name
                renderer.model_name = name
                return renderer

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    side_effect=create_renderer,
                ),
                patch(
                    "vntts.authoring.silence_evidence.atomic_write_json",
                    side_effect=PermissionError("synthetic evidence write failure"),
                ),
                redirect_stderr(errors),
                redirect_stdout(StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                authoring_main(
                    [
                        "generate",
                        "--queue",
                        str(queue),
                        "--output",
                        str(output),
                        "--voice-manifest",
                        str(voice_manifest),
                        "--backend",
                        "pocket-tts",
                        "--queue-id",
                        item["queue_id"],
                        "--retries",
                        "0",
                        "--capture-silence-failure",
                        str(evidence),
                    ]
                )
            self.assertEqual(caught.exception.code, 2)
            self.assertIn("synthetic evidence write failure", errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
            renderer.shutdown.assert_called_once_with()
            self.assertEqual(len(renderer.requests), 1)
            state = load_generation_state(output / "generation-state.sqlite3", queue)
            self.assertIsNone(state["active"])
            self.assertEqual(
                state["items"][item["queue_id"]]["failure"]["kind"], "speech_silence"
            )
            self.assertEqual(
                self.approved_entries(output / "generation-state.sqlite3"), []
            )
            for path, payload in sources.items():
                self.assertEqual(path.read_bytes(), payload)
            self.assertFalse(evidence.exists())
            self.assertFalse(list(root.glob(".evidence.staging-*")))
            self.assertFalse((output / ".generation-lease.json").exists())
            self.assertFalse(list((output / "audio").rglob("*.wav")))

    def test_silence_failure_capture_requires_exact_one_attempt_scope(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            with self.assertRaisesRegex(BulkGenerationError, "one exact queue ID"):
                self.run_generation(
                    queue,
                    root / "output",
                    SyntheticRenderer(),
                    silence_failure_evidence=root / "evidence",
                )

    def test_silence_gate_normalizes_pcm16_before_applying_dbfs_threshold(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "room-tone-pause.wav"
            tone = audio_samples()
            room_tone = np.full(16_000 * 2, 0.001, dtype=np.float32)
            write_pcm16_wav(wav, np.concatenate((tone, room_tone, tone)), 16_000)

            legacy = bulk_module.inspect_generated_speech(
                wav,
                analysis_version=bulk_module.LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION,
            )
            with self.assertRaises(bulk_module.SpeechSilenceValidationError) as raised:
                bulk_module.inspect_generated_speech(wav)

        self.assertEqual(legacy.analysis_version, 1)
        self.assertEqual(legacy.longest_internal_silence_seconds, 0.0)
        self.assertEqual(raised.exception.quality.analysis_version, 2)
        self.assertGreater(
            raised.exception.quality.longest_internal_silence_seconds, 1.2
        )
        self.assertIn("internal silence", raised.exception.failures[0])

    def test_silence_failure_persists_versioned_pause_spans_and_text_shape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(text="What happened? You're hurt.")
            queue = write_queue(root / "queue.jsonl", [item])
            tone = audio_samples()
            pcm = np.concatenate(
                (
                    np.zeros(16_000, dtype=np.float32),
                    tone,
                    np.zeros(16_000 * 2, dtype=np.float32),
                    tone,
                    np.zeros(16_000, dtype=np.float32),
                )
            )

            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(pcm=pcm),
                retries=0,
            )
            failed = load_generation_state(result.state, queue)["items"][
                item["queue_id"]
            ]
            original = result.state.read_bytes()
            for version in (True, 2.0, [], {}, None, "2"):
                malformed = generation_database.read_snapshot(original)
                malformed["items"][item["queue_id"]]["failure"]["pause_diagnosis"][
                    "analysis_version"
                ] = version
                replace_generation_state(result.state, malformed)
                with (
                    self.subTest(analysis_version=version),
                    self.assertRaisesRegex(
                        BulkGenerationError, "pause diagnosis is invalid"
                    ),
                ):
                    load_generation_state(result.state, queue)
            for field in ("start_seconds", "end_seconds", "duration_seconds"):
                for value in (10**400, float("inf"), float("nan"), True, -1, "bad"):
                    malformed = generation_database.read_snapshot(original)
                    malformed["items"][item["queue_id"]]["failure"]["pause_diagnosis"][
                        "spans"
                    ][0][field] = value
                    if isinstance(value, float) and not np.isfinite(value):
                        with self.assertRaises(ValueError):
                            replace_generation_state(result.state, malformed)
                        continue
                    replace_generation_state(result.state, malformed)
                    before = result.state.read_bytes()
                    with (
                        self.subTest(field=field, value=value),
                        self.assertRaisesRegex(
                            BulkGenerationError, "pause span timing"
                        ),
                    ):
                        load_generation_state(result.state, queue)
                    self.assertEqual(result.state.read_bytes(), before)
            tampered = generation_database.read_snapshot(original)
            tampered["items"][item["queue_id"]]["failure"]["pause_diagnosis"][
                "attempt_binding"
            ]["seed"] = 999
            replace_generation_state(result.state, tampered)
            with self.assertRaisesRegex(BulkGenerationError, "binding changed"):
                load_generation_state(result.state, queue)

        diagnosis = failed["failure"]["pause_diagnosis"]
        self.assertEqual(diagnosis["schema_version"], 1)
        self.assertEqual(diagnosis["analysis_version"], 2)
        self.assertEqual(
            diagnosis["classification"], "sentence_boundary_pause_candidate"
        )
        self.assertEqual(diagnosis["sentence_boundary_count"], 2)
        self.assertFalse(diagnosis["repairable_by_safe_segmentation"])
        self.assertEqual(
            diagnosis["attempt_binding"],
            {
                "provider": "synthetic",
                "model": "synthetic-v1",
                "generation_profile": "stable",
                "seed": 0,
                "synthesis_provenance_sha256": failed["synthesis_provenance_sha256"],
            },
        )
        self.assertEqual(
            [span["kind"] for span in diagnosis["spans"]],
            ["leading", "internal", "trailing"],
        )
        self.assertGreater(diagnosis["spans"][1]["duration_seconds"], 1.2)

    def test_inline_pause_repair_binds_derived_prompt_without_changing_queue_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(text="What happened? You're hurt.")
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )
            failed_renderer = SyntheticRenderer(
                pcm=failed_pcm, diagnostics_backend="moss-tts"
            )
            failed_renderer.name = "moss-tts"
            failed_renderer.model_name = "moss-local"
            run_bulk_generation(
                queue,
                output,
                failed_renderer,
                provider="moss-tts",
                model="moss-local",
                retries=0,
                seed=0,
            )
            plan = generation_failure_repair_plan(
                output / "generation-state.sqlite3", queue
            )
            observed_active = {}

            def inspect_active(_request):
                observed_active.update(
                    load_generation_state(output / "generation-state.sqlite3", queue)[
                        "active"
                    ]
                )

            repair_renderer = SyntheticRenderer(
                diagnostics_backend="moss-tts", inspect_state=inspect_active
            )
            repair_renderer.name = "moss-tts"
            repair_renderer.model_name = "moss-local"
            policy = FailureRepairPolicy(
                inline_pause_queue_ids=(item["queue_id"],),
                inline_pause_ms=180,
            )

            repaired = run_bulk_generation(
                queue,
                output,
                repair_renderer,
                provider="moss-tts",
                model="moss-local",
                retries=0,
                seed=0,
                include_queue_ids=(item["queue_id"],),
                failure_repair_policy=policy,
            )
            stored = load_generation_state(repaired.state, queue)["items"][
                item["queue_id"]
            ]

        self.assertEqual(
            repair_renderer.requests[0].text,
            "What happened? [pause 0.18s] You're hurt.",
        )
        self.assertEqual(plan["records"][0]["action"], "inline_pause_marker_comparison")
        self.assertIn("failure_repair", observed_active, observed_active)
        self.assertEqual(
            observed_active["failure_repair"]["derived_prompt_sha256"],
            stored["failure_repair"]["derived_prompt_sha256"],
        )
        self.assertEqual(stored["status"], "generated")
        self.assertEqual(stored["failure_repair"]["strategy"], "inline_pause_marker")
        self.assertEqual(stored["failure_repair"]["marker_count"], 1)
        self.assertEqual(stored["failure_repair"]["pause_ms"], 180)
        self.assertEqual(stored["text_sha256"], item["text_sha256"])
        self.assertEqual(
            stored["synthesis_text_sha256"],
            stored["failure_repair"]["derived_prompt_sha256"],
        )

    def test_inline_pause_repair_stops_after_three_provider_attempts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(text="What happened? You're hurt.")
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )

            def renderer():
                value = SyntheticRenderer(
                    pcm=failed_pcm, diagnostics_backend="moss-tts"
                )
                value.name = "moss-tts"
                value.model_name = "moss-local"
                return value

            run_bulk_generation(
                queue,
                output,
                renderer(),
                provider="moss-tts",
                model="moss-local",
                retries=0,
                seed=0,
            )
            policy = FailureRepairPolicy(
                inline_pause_queue_ids=(item["queue_id"],), inline_pause_ms=180
            )
            first = renderer()
            run_bulk_generation(
                queue,
                output,
                first,
                provider="moss-tts",
                model="moss-local",
                retries=0,
                seed=0,
                include_queue_ids=(item["queue_id"],),
                failure_repair_policy=policy,
            )
            second = renderer()
            result = run_bulk_generation(
                queue,
                output,
                second,
                provider="moss-tts",
                model="moss-local",
                retries=0,
                seed=0,
                include_queue_ids=(item["queue_id"],),
                failure_repair_policy=policy,
            )
            state = load_generation_state(result.state, queue)
            before = result.state.read_bytes()
            plan = generation_failure_repair_plan(result.state, queue)
            with self.assertRaisesRegex(BulkGenerationError, "no longer matches"):
                run_bulk_generation(
                    queue,
                    output,
                    renderer(),
                    provider="moss-tts",
                    model="moss-local",
                    retries=0,
                    seed=0,
                    include_queue_ids=(item["queue_id"],),
                    failure_repair_policy=policy,
                )
            after = result.state.read_bytes()

        stored = state["items"][item["queue_id"]]
        self.assertEqual([request.seed for request in first.requests], [1])
        self.assertEqual([request.seed for request in second.requests], [2])
        self.assertEqual(stored["attempts"], 3)
        self.assertEqual(stored["attempts_by_provider"], {"moss-tts": 3})
        self.assertEqual(stored["status"], "failed")
        self.assertEqual(stored["failure_repair"]["strategy"], "inline_pause_marker")
        self.assertEqual(plan["records"][0]["action"], "offline_fallback_backend")
        self.assertEqual(after, before)
        self.assertEqual(list((output / "audio").rglob("*.wav")), [])

    def test_generated_quality_rejects_booleans_without_rewriting_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer(pcm=np.tile(audio_samples(), 4)),
            )
            original = generation_database.read_state(result.state)
            generated = original["items"][item["queue_id"]]
            audio = result.state.parent / generated["path"]
            for version in (1, 2):
                measured = bulk_module.inspect_generated_speech(
                    audio, analysis_version=version
                )
                generated["speech_quality"] = {
                    "silence_ratio": int(measured.silence_ratio),
                    "leading_silence_seconds": int(measured.leading_silence_seconds),
                    "trailing_silence_seconds": int(measured.trailing_silence_seconds),
                    "longest_internal_silence_seconds": int(
                        measured.longest_internal_silence_seconds
                    ),
                }
                if version == 2:
                    generated["speech_quality"]["analysis_version"] = version
                generated["quality"]["duration_seconds"] = 1
                generated["quality"]["channels"] = 1.0
                replace_generation_state(result.state, original)
                load_generation_state(result.state, queue)
                cases = [
                    ("quality", "duration_seconds", True),
                    ("quality", "channels", True),
                ]
                cases.extend(
                    ("speech_quality", field, False)
                    for field in generated["speech_quality"]
                    if field != "analysis_version"
                )
                for category, field, value in cases:
                    with self.subTest(version=version, category=category, field=field):
                        state = json.loads(json.dumps(original))
                        state["items"][item["queue_id"]][category][field] = value
                        replace_generation_state(result.state, state)
                        state_before = result.state.read_bytes()
                        with self.assertRaisesRegex(
                            BulkGenerationError, "quality.*mismatch"
                        ):
                            load_generation_state(result.state, queue)
                        with self.assertRaisesRegex(
                            BulkGenerationError, "quality.*mismatch"
                        ):
                            review_generation_item(
                                result.state, item["queue_id"], "approved"
                            )
                        self.assertEqual(result.state.read_bytes(), state_before)

    def test_current_state_records_v2_speech_quality_and_loads_legacy_metrics(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            state = generation_database.read_state(result.state)
            generated = state["items"][item["queue_id"]]
            self.assertEqual(generated["speech_quality"]["analysis_version"], 2)

            audio = result.state.parent / generated["path"]
            legacy = bulk_module.inspect_generated_speech(
                audio,
                analysis_version=bulk_module.LEGACY_SPEECH_QUALITY_ANALYSIS_VERSION,
            )
            generated["speech_quality"] = {
                "silence_ratio": legacy.silence_ratio,
                "leading_silence_seconds": legacy.leading_silence_seconds,
                "trailing_silence_seconds": legacy.trailing_silence_seconds,
                "longest_internal_silence_seconds": (
                    legacy.longest_internal_silence_seconds
                ),
            }
            replace_generation_state(result.state, state)

            loaded = load_generation_state(result.state, queue)

        self.assertNotIn(
            "analysis_version",
            loaded["items"][item["queue_id"]]["speech_quality"],
        )

    def test_exact_failed_sentence_repair_renders_segments_with_distinct_seeds(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
            )
            renderer = SyntheticRenderer()
            policy = FailureRepairPolicy((item["queue_id"],))

            def equivalent_text(text):
                return " \n" + text.replace(". ", ".  \n ") + " \t"

            repaired = self.run_generation(
                queue,
                output,
                renderer,
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
                text_transform=equivalent_text,
                text_transform_id="equivalent-sentence-whitespace-v1",
            )
            state = load_generation_state(repaired.state, queue)
            result = state["items"][item["queue_id"]]
            review_generation_item(repaired.state, item["queue_id"], "approved")
            approved_entries = self.approved_entries(repaired.state)

        self.assertEqual(repaired.generated, 1)
        self.assertEqual(
            [request.text for request in renderer.requests],
            ["The gate is already open.", "We should leave before dawn."],
        )
        self.assertEqual([request.seed for request in renderer.requests], [1, 2])
        self.assertEqual(result["attempts"], 2)
        self.assertEqual(result["seed"], 1)
        self.assertEqual(
            result["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(result["failure_repair"]["pause_ms"], 180)
        self.assertEqual(result["failure_repair"]["planned_segment_seeds"], [1, 2])
        self.assertEqual(
            approved_entries[0]["failure_repair"], result["failure_repair"]
        )

    def test_sentence_repair_rejects_transformed_segments_before_attempt_or_archive(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            failed = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
            )
            original_item = load_generation_state(failed.state, queue)["items"][
                item["queue_id"]
            ]
            destination = output / bulk_module._audio_relative_path(
                item["voice_character"], item["queue_id"]
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            write_pcm16_wav(destination, audio_samples(), 16_000)
            original_wav = destination.read_bytes()
            policy = FailureRepairPolicy((item["queue_id"],))

            for transformed in (
                item["text"] + " The guards will return soon.",
                item["text"].replace("already open", "firmly closed"),
            ):
                with self.subTest(transformed=transformed):
                    renderer = SyntheticRenderer()
                    with (
                        patch.object(
                            bulk_module, "_archive_interrupted_artifact"
                        ) as archive,
                        self.assertRaisesRegex(
                            BulkGenerationError, "changed authorized segments"
                        ),
                    ):
                        self.run_generation(
                            queue,
                            output,
                            renderer,
                            retries=0,
                            seed=0,
                            include_queue_ids=[item["queue_id"]],
                            failure_repair_policy=policy,
                            text_transform=lambda _text: transformed,
                            text_transform_id="changed-sentence-text-v1",
                        )
                    archive.assert_not_called()
                    self.assertEqual(renderer.requests, [])
                    state = load_generation_state(failed.state, queue)
                    self.assertIsNone(state["active"])
                    self.assertEqual(state["items"][item["queue_id"]], original_item)
                    self.assertEqual(destination.read_bytes(), original_wav)

    def test_failed_sentence_repair_transitions_and_cannot_repeat(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer(
                    [SynthesisCompletion.LIMITED, SynthesisCompletion.LIMITED]
                ),
                retries=1,
                seed=0,
            )
            policy = FailureRepairPolicy((item["queue_id"],))
            repair_renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            failed = self.run_generation(
                queue,
                output,
                repair_renderer,
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(failed.state, queue)
            stored = state["items"][item["queue_id"]]
            report = generation_failure_report(failed.state, queue)
            plan = generation_failure_repair_plan(failed.state, queue)
            before = failed.state.read_bytes()
            repeated_renderer = SyntheticRenderer()

            with self.assertRaisesRegex(
                BulkGenerationError, "Sentence repair already failed"
            ):
                self.run_generation(
                    queue,
                    output,
                    repeated_renderer,
                    retries=0,
                    seed=0,
                    include_queue_ids=[item["queue_id"]],
                    failure_repair_policy=policy,
                )
            after = failed.state.read_bytes()
            published_wavs = list((output / "audio").rglob("*.wav"))
            for seed in (True, "1"):
                with self.subTest(seed=seed):
                    tampered = generation_database.read_snapshot(after)
                    tampered["items"][item["queue_id"]]["seed"] = seed
                    replace_generation_state(failed.state, tampered)
                    with self.assertRaisesRegex(
                        BulkGenerationError, "sentence repair seed must be an integer"
                    ):
                        load_generation_state(failed.state, queue)

        self.assertEqual(failed.generated, 0)
        self.assertEqual(stored["status"], "failed")
        self.assertEqual(
            stored["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(
            report["records"][0]["failure_repair"], stored["failure_repair"]
        )
        self.assertEqual(
            plan["records"][0]["attempted_repair_strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(plan["records"][0]["action"], "offline_fallback_backend")
        self.assertEqual(after, before)
        self.assertEqual(repeated_renderer.requests, [])
        self.assertEqual(published_wavs, [])

    def test_failed_sentence_repair_keeps_last_bounded_provider_attempt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The gate is already open. We should leave before dawn."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
            )
            policy = FailureRepairPolicy((item["queue_id"],))
            repaired = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(repaired.state, queue)
            stored = state["items"][item["queue_id"]]
            before_plan = generation_failure_repair_plan(repaired.state, queue)
            bounded_policy = FailureRepairPolicy(
                bounded_seed_retry_queue_ids=(item["queue_id"],)
            )
            exhausted = self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=bounded_policy,
            )
            exhausted_item = load_generation_state(exhausted.state, queue)["items"][
                item["queue_id"]
            ]
            exhausted_plan = generation_failure_repair_plan(exhausted.state, queue)

        self.assertEqual(stored["attempts_by_provider"], {"synthetic": 2})
        self.assertEqual(
            stored["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(before_plan["records"][0]["action"], "bounded_seed_retry")
        self.assertEqual(exhausted_item["attempts_by_provider"], {"synthetic": 3})
        self.assertEqual(
            exhausted_item["failure_repair"]["strategy"], "bounded_seed_retry"
        )
        self.assertEqual(
            exhausted_plan["records"][0]["attempted_repair_strategy"],
            "bounded_seed_retry",
        )
        self.assertEqual(
            exhausted_plan["records"][0]["action"], "offline_fallback_backend"
        )

    def test_failed_silent_sentence_repair_requires_reference_comparison(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The first warning is clear. The second warning is equally clear."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )
            self.run_generation(
                queue,
                output,
                SyntheticRenderer(pcm=failed_pcm),
                retries=0,
                seed=0,
            )
            policy = FailureRepairPolicy((item["queue_id"],))
            repaired = self.run_generation(
                queue,
                output,
                SyntheticRenderer(pcm=failed_pcm),
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(repaired.state, queue)
            stored = state["items"][item["queue_id"]]
            plan = generation_failure_repair_plan(repaired.state, queue)

        self.assertEqual(repaired.generated, 0)
        self.assertEqual(stored["failure"]["kind"], "speech_silence")
        self.assertEqual(
            stored["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(plan["records"][0]["action"], "reference_comparison")

    def test_nested_repair_history_prevents_sentence_segmentation_cycle(self):
        result = {
            "failure_repair": {
                "schema_version": 1,
                "strategy": "bounded_seed_retry",
            },
            "carry_forward": {
                "source_repair_strategy": "sentence_boundary_segmentation",
                "source_parent_carry_forward": {
                    "source_repair_strategy": "bounded_seed_retry"
                },
            },
        }
        history = bulk_module._failure_repair_history(result)
        record = {
            "queue_id": "game:1:hash",
            "line_id": "game:1",
            "source_result_sha256": "e" * 64,
            "speaker": "Narrator",
            "text": "The first warning is clear. The second is clear.",
            "requested_voice_character": "Narrator",
            "synthesis_voice_character": "Narrator",
            "provider": "moss-tts",
            "model": "moss-local",
            "generation_profile": "stable",
            "synthesis_control_digest": "c" * 64,
            "attempts": 3,
            "attempts_by_provider": {"moss-tts": 3},
            "seed": 2,
            "last_error": "speech silence",
            "failure": {
                "kind": "speech_silence",
                "speech_quality": {
                    "leading_silence_seconds": 0.0,
                    "trailing_silence_seconds": 0.0,
                    "longest_internal_silence_seconds": 3.0,
                },
                "text_features": {"sentence_boundary_count": 2},
            },
            "failure_repair": result["failure_repair"],
            "failure_repair_history": history,
        }
        action, reason, _ = failure_module.failure_repair_action(record)

        self.assertEqual(
            history,
            ["bounded_seed_retry", "sentence_boundary_segmentation"],
        )
        self.assertEqual(action, "reference_comparison")
        self.assertIn("earlier sentence-boundary repair", reason)

    def test_short_ratio_failure_with_only_trailing_silence_is_edge_repairable(self):
        self.assertTrue(
            bulk_module._edge_silence_only(
                {
                    "speech_quality": {
                        "silence_ratio": 0.5714,
                        "leading_silence_seconds": 0.0,
                        "trailing_silence_seconds": 0.64,
                        "longest_internal_silence_seconds": 0.0,
                    }
                }
            )
        )

    def test_persisted_optional_silence_metrics_cannot_authorize_invalid_repairs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(text="The first sentence is complete. So is the second.")
            queue = write_queue(root / "queue.jsonl", [item])
            generated = self.run_generation(
                queue,
                root / "output",
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
            )
            state = generation_database.read_state(generated.state)
            failure = {
                "schema_version": 1,
                "kind": "speech_silence",
                "error_type": "SpeechSilenceValidationError",
                "text_features": bulk_module._text_failure_features(item["text"]),
            }
            state["items"][item["queue_id"]]["failure"] = failure
            for longest_internal, expected in (
                (2.0, "sentence_boundary_segmentation"),
                (0.0, "edge_silence_trim"),
            ):
                quality = {
                    "leading_silence_seconds": 0.0 if longest_internal else 1.0,
                    "trailing_silence_seconds": 0.0,
                    "longest_internal_silence_seconds": longest_internal,
                }
                failure["speech_quality"] = quality
                replace_generation_state(generated.state, state)
                self.assertEqual(
                    generation_failure_repair_plan(generated.state, queue)["records"][
                        0
                    ]["action"],
                    expected,
                )
                for field in quality:
                    for invalid in (10**400, True, -1, None):
                        with self.subTest(
                            field=field, invalid=invalid, repair=expected
                        ):
                            failure["speech_quality"] = quality | {field: invalid}
                            replace_generation_state(generated.state, state)
                            before = generated.state.read_bytes()
                            self.assertIn(
                                item["queue_id"],
                                load_generation_state(generated.state, queue)["items"],
                            )
                            self.assertEqual(
                                generation_failure_repair_plan(generated.state, queue)[
                                    "records"
                                ][0]["action"],
                                "reference_comparison",
                            )
                            self.assertEqual(generated.state.read_bytes(), before)

    def test_internal_silence_failure_repairs_only_at_safe_sentence_boundaries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item(
                text="The first warning is clear. The second warning is equally clear."
            )
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )
            failed = self.run_generation(
                queue,
                output,
                SyntheticRenderer(pcm=failed_pcm),
                retries=0,
                seed=0,
            )
            failed_state = load_generation_state(failed.state, queue)
            failed_item = failed_state["items"][item["queue_id"]]
            repair_plan = generation_failure_repair_plan(failed.state, queue)
            renderer = SyntheticRenderer()
            policy = FailureRepairPolicy((item["queue_id"],))

            repaired = self.run_generation(
                queue,
                output,
                renderer,
                retries=0,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            repaired_item = load_generation_state(repaired.state, queue)["items"][
                item["queue_id"]
            ]

        self.assertEqual(failed_item["failure"]["kind"], "speech_silence")
        self.assertGreater(
            failed_item["failure"]["speech_quality"][
                "longest_internal_silence_seconds"
            ],
            1.2,
        )
        self.assertEqual(
            repair_plan["records"][0]["action"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(repaired.generated, 1)
        self.assertEqual(
            [request.text for request in renderer.requests],
            ["The first warning is clear.", "The second warning is equally clear."],
        )
        self.assertEqual([request.seed for request in renderer.requests], [1, 2])
        self.assertEqual(
            repaired_item["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertLessEqual(
            repaired_item["speech_quality"]["longest_internal_silence_seconds"],
            1.2,
        )

    def test_exact_edge_silence_repair_trims_before_quality_gate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            pcm = np.concatenate(
                (np.zeros(16_000 * 2, dtype=np.float32), audio_samples())
            )
            self.run_generation(
                queue,
                output,
                SyntheticRenderer(pcm=pcm),
                retries=0,
            )
            policy = FailureRepairPolicy((), (item["queue_id"],))

            repaired = self.run_generation(
                queue,
                output,
                SyntheticRenderer(pcm=pcm),
                retries=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(repaired.state, queue)
            result = state["items"][item["queue_id"]]

        self.assertEqual(repaired.generated, 1)
        self.assertGreater(result["failure_repair"]["leading_trimmed_samples"], 0)
        self.assertLessEqual(result["speech_quality"]["leading_silence_seconds"], 0.08)

    def test_repair_policy_requires_exact_current_failed_selection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            policy = FailureRepairPolicy((item["queue_id"],))

            with self.assertRaisesRegex(BulkGenerationError, "exact --queue-id"):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    failure_repair_policy=policy,
                )

        self.assertFalse(output.exists())

    def test_bounded_seed_repair_never_exceeds_three_total_attempts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            self.run_generation(
                queue,
                output,
                SyntheticRenderer([SynthesisCompletion.LIMITED]),
                retries=0,
                seed=0,
            )
            renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED, SynthesisCompletion.LIMITED]
            )
            policy = FailureRepairPolicy(
                bounded_seed_retry_queue_ids=(item["queue_id"],)
            )

            repaired = self.run_generation(
                queue,
                output,
                renderer,
                retries=20,
                seed=0,
                include_queue_ids=[item["queue_id"]],
                failure_repair_policy=policy,
            )
            state = load_generation_state(repaired.state, queue)
            result = state["items"][item["queue_id"]]
            before = repaired.state.read_bytes()
            with self.assertRaisesRegex(BulkGenerationError, "no longer matches"):
                self.run_generation(
                    queue,
                    output,
                    SyntheticRenderer(),
                    retries=0,
                    seed=0,
                    include_queue_ids=[item["queue_id"]],
                    failure_repair_policy=policy,
                )
            after = repaired.state.read_bytes()
            wavs = list((output / "audio").rglob("*.wav"))

        self.assertEqual([request.seed for request in renderer.requests], [1, 2])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(result["seed"], 2)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure_repair"]["strategy"], "bounded_seed_retry")
        self.assertEqual(before, after)
        self.assertEqual(wavs, [])

    def test_short_ellipsis_transform_and_sfx_filter_are_recorded(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            spoken = queue_item("ellipsis")
            spoken["text"] = "Wait..."
            spoken["text_sha256"] = hashlib.sha256(b"Wait...").hexdigest()
            spoken["queue_id"] = f"line:ellipsis:{spoken['text_sha256'][:16]}"
            sfx = queue_item("sfx")
            sfx["text"] = "*Door closes*"
            sfx["text_sha256"] = hashlib.sha256(sfx["text"].encode()).hexdigest()
            sfx["queue_id"] = f"line:sfx:{sfx['text_sha256'][:16]}"
            mixed = queue_item("mixed-sfx")
            mixed["text"] = "N-No! *gurgle*"
            mixed["text_sha256"] = hashlib.sha256(mixed["text"].encode()).hexdigest()
            mixed["queue_id"] = f"line:mixed-sfx:{mixed['text_sha256'][:16]}"
            interjection = queue_item("interjection")
            interjection["text"] = "Tsk!"
            interjection["text_sha256"] = hashlib.sha256(b"Tsk!").hexdigest()
            interjection["queue_id"] = (
                f"line:interjection:{interjection['text_sha256'][:16]}"
            )
            queue = write_queue(
                root / "queue.jsonl", [spoken, sfx, mixed, interjection]
            )
            renderer = SyntheticRenderer()
            result = self.run_generation(
                queue,
                root / "output",
                renderer,
                item_filter=bulk_module.is_spoken_queue_item,
                text_transform=bulk_module.normalize_short_trailing_ellipsis,
                text_transform_id="short-trailing-ellipsis-v1",
            )
            state = load_generation_state(result.state, queue)
            generated = state["items"][spoken["queue_id"]]

        self.assertEqual(result.generated, 1)
        self.assertEqual(result.skipped_items, 3)
        self.assertEqual(renderer.requests[0].text, "Wait.")
        self.assertEqual(generated["text_transform"], "short-trailing-ellipsis-v1")
        self.assertEqual(
            generated["synthesis_text_sha256"],
            hashlib.sha256(b"Wait.").hexdigest(),
        )

    def test_mixed_audio_event_spoken_projection_is_exact_and_tamper_evident(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            mixed = queue_item("mixed-sigh")
            mixed["text"] = "I can't believe she'd ... *sigh*"
            mixed["text_sha256"] = hashlib.sha256(mixed["text"].encode()).hexdigest()
            mixed["queue_id"] = f"line:mixed-sigh:{mixed['text_sha256'][:16]}"
            queue = write_queue(root / "queue.jsonl", [mixed])
            renderer = SyntheticRenderer()

            result = self.run_generation(
                queue,
                root / "output",
                renderer,
                include_queue_ids=[mixed["queue_id"]],
                item_filter=lambda _item: True,
                text_transform=bulk_module.audio_event_spoken_projection,
                text_transform_id="audio-event-spoken-projection-v1",
                audio_event_spoken_projection_queue_ids=[mixed["queue_id"]],
            )
            state = load_generation_state(result.state, queue)
            generated = state["items"][mixed["queue_id"]]

            self.assertEqual(renderer.requests[0].text, "I can't believe she'd...")
            self.assertEqual(
                generated["text_transform"], "audio-event-spoken-projection-v1"
            )
            self.assertEqual(
                generated["synthesis_configuration"][
                    "audio_event_spoken_projection_queue_ids"
                ],
                [mixed["queue_id"]],
            )
            state["items"][mixed["queue_id"]]["synthesis_text_sha256"] = "0" * 64
            replace_generation_state(result.state, state)
            with self.assertRaisesRegex(
                BulkGenerationError, "audio-event spoken projection changed"
            ):
                load_generation_state(result.state, queue)

    def test_fish_renders_asterisk_events_with_canonical_identity_and_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pure = queue_item("pure-fish", text="*whimper*")
            mixed = queue_item("mixed-fish", text="*panting* Wait...")
            native = queue_item("native-fish", text="*cough* Who is there?")
            native["source_audio_completeness"] = "partial"
            disabled = queue_item("disabled-fish", text="*sigh*")
            disabled["speakable"] = False
            note = queue_item(
                "note",
                text="[A thick notebook in which the explorer recorded everything from her travels]",
            )
            recording = queue_item("recording", text='No. 00-1-2 "Wait!"')
            queue = write_queue(
                root / "queue.jsonl", [pure, mixed, native, disabled, note, recording]
            )
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            result = run_bulk_generation(
                queue,
                root / "output",
                renderer,
                provider="fish-s2-pro",
                model="synthetic-v1",
                retries=0,
                item_filter=lambda item: bulk_module.is_spoken_queue_item(
                    item, backend="fish-s2-pro"
                ),
            )
            state = load_generation_state(result.state, queue)
            self.assertEqual(
                [request.text for request in renderer.requests],
                [
                    "[whimper]",
                    "[panting] Wait...",
                    note["text"][1:-1],
                    'Number zero zero, one, two. "Wait!"',
                ],
            )
            for item, prompt in (
                (pure, "[whimper]"),
                (mixed, "[panting] Wait..."),
                (note, note["text"][1:-1]),
                (recording, 'Number zero zero, one, two. "Wait!"'),
            ):
                generated = state["items"][item["queue_id"]]
                self.assertEqual(generated["text_sha256"], item["text_sha256"])
                self.assertEqual(generated["text_transform"], "fish-audio-events-v2")
                self.assertEqual(
                    generated["synthesis_text_sha256"],
                    hashlib.sha256(prompt.encode()).hexdigest(),
                )
            state["items"][pure["queue_id"]]["synthesis_text_sha256"] = "0" * 64
            replace_generation_state(result.state, state)
            with self.assertRaisesRegex(
                BulkGenerationError, "Fish audio-event text changed"
            ):
                load_generation_state(result.state, queue)

    def test_fish_reads_literal_labels_when_the_game_supplies_the_cue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            mixed = queue_item("note", text="*gasp* [A folded note] Read this.")
            mixed["source_audio_completeness"] = "partial"
            queue = write_queue(root / "queue.jsonl", [mixed])
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                provider="fish-s2-pro",
                model="synthetic-v1",
                retries=0,
                include_queue_ids=[mixed["queue_id"]],
                item_filter=lambda _item: True,
                audio_event_spoken_projection_queue_ids=[mixed["queue_id"]],
            )
            self.assertEqual(renderer.requests[0].text, "A folded note Read this.")
            state = load_generation_state(result.state, queue)
            self.assertEqual(
                state["items"][mixed["queue_id"]]["text_sha256"], mixed["text_sha256"]
            )

    def test_fish_context_is_a_separate_bound_instruction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item("fish-context", text="*gasp* [Here] I am.")
            instruction = "Previous lines:\nHero: Where are you?"
            item["vntts.fish_context_instruction"] = instruction
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                provider="fish-s2-pro",
                model="synthetic-v1",
                retries=0,
            )
            request = renderer.requests[0]
            self.assertEqual(request.text, "[gasp] Here I am.")
            self.assertEqual(request.instruction, instruction)
            state = load_generation_state(result.state, queue)
            generated = state["items"][item["queue_id"]]
            self.assertIs(generated["prompt_applied"], True)
            self.assertEqual(
                generated["prompt_sha256"],
                hashlib.sha256(instruction.encode()).hexdigest(),
            )
            generated["prompt_sha256"] = bulk_module.NO_PROMPT_SHA256
            replace_generation_state(result.state, state)
            with self.assertRaisesRegex(
                BulkGenerationError, "Fish context instruction changed"
            ):
                load_generation_state(result.state, queue)

            other_renderer = SyntheticRenderer()
            other_result = self.run_generation(queue, root / "other", other_renderer)
            self.assertIsNone(other_renderer.requests[0].instruction)
            other_state = load_generation_state(other_result.state, queue)
            other_generated = other_state["items"][item["queue_id"]]
            self.assertIs(other_generated["prompt_applied"], False)
            self.assertEqual(
                other_generated["prompt_sha256"], bulk_module.NO_PROMPT_SHA256
            )

    def test_drama_reads_an_existing_s2_queue_without_directions(self):
        from vntts.speech.backends.fish.model import DRAMA_IDENTITY

        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item("note", text="[A thick notebook.]")
            item["vntts.fish_context_instruction"] = "Previous lines:\nHero: Hello."
            queue = write_queue(root / "queue.jsonl", [item])
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.model_name = DRAMA_IDENTITY
            result = run_bulk_generation(
                queue,
                root / "drama",
                renderer,
                provider=renderer.name,
                model=DRAMA_IDENTITY,
                retries=0,
            )
            self.assertEqual(renderer.requests[0].text, "A thick notebook.")
            self.assertIsNone(renderer.requests[0].instruction)
            state = load_generation_state(result.state, queue)
            generated = state["items"][item["queue_id"]]
            self.assertIs(generated["prompt_applied"], False)
            self.assertEqual(generated["prompt_sha256"], bulk_module.NO_PROMPT_SHA256)

    def test_fish_batch_publishes_separate_lines_and_retries_only_the_limited_lane(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [
                queue_item("one", character="Hero", text="*gasp* First line."),
                queue_item("two", character="Rival"),
                queue_item("three", character="Narrator"),
            ]
            instruction = "Previous lines:\nHero: Where are you?"
            items[1]["vntts.fish_context_instruction"] = instruction
            queue = write_queue(root / "queue.jsonl", items)
            first_pass = SyntheticRenderer(
                [
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.LIMITED,
                    SynthesisCompletion.COMPLETE,
                ],
                diagnostics_backend="fish-s2-pro",
            )
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.render_batch = Mock(
                side_effect=lambda requests: [
                    first_pass.render(request).collect() for request in requests
                ]
            )
            options = {
                "provider": "fish-s2-pro",
                "model": "synthetic-v1",
                "batch_render": True,
            }
            result = run_bulk_generation(queue, root / "fish", renderer, **options)
            state = load_generation_state(result.state, queue)
            renderer.render_batch.assert_called_once()
            self.assertEqual(
                [
                    (request.voice, request.text, request.instruction)
                    for request in first_pass.requests
                ],
                [
                    ("Hero", "[gasp] First line.", None),
                    ("Rival", "Exact text for two.", instruction),
                    ("Narrator", "Exact text for three.", None),
                ],
            )
            self.assertEqual(
                [(request.voice, request.seed) for request in renderer.requests],
                [("Rival", 1)],
            )
            self.assertEqual(result.generated, 3)
            wav_paths = set()
            for item, attempts in zip(items, (1, 2, 1), strict=True):
                generated = state["items"][item["queue_id"]]
                self.assertEqual(generated["attempts"], attempts)
                wav_paths.add(generated["path"])
                self.assertTrue((root / "fish" / generated["path"]).is_file())
            self.assertEqual(len(wav_paths), 3)
            resumed = run_bulk_generation(queue, root / "fish", renderer, **options)
            self.assertEqual(resumed.skipped_existing, 3)
            renderer.render_batch.assert_called_once()
            self.assertEqual(len(renderer.requests), 1)

    def test_fish_batch_checks_unrelated_speech_before_automatic_approval(self):
        cases = (
            ("But not me. I never saw it that way.", "I'm Emmo Calla Ray the High."),
            ("We arrived before sunset.", "She had love. We arrived before sunset."),
            (
                "Doris was the only one left. To the Nymphs born on Ephaistonos, "
                "it's a history soaked in horror.",
                "Doris was the only one left. Hang in the port in a yesterday, "
                "why is this in Vittola?",
            ),
        )
        for (correct, wrong), retries in itertools.product(cases, (0, 1)):
            with (
                self.subTest(text=correct, retries=retries),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                items = [
                    queue_item("one", text=correct),
                    queue_item("two", text="Our history fascinates me."),
                    queue_item("three", text="Yes."),
                ]
                queue = write_queue(root / "queue.jsonl", items)
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"
                batch = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.render_batch = Mock(
                    side_effect=lambda requests: [
                        batch.render(request).collect() for request in requests
                    ]
                )
                transcribe = Mock(
                    side_effect=[
                        wrong,
                        *([correct] if retries else []),
                        items[1]["text"],
                    ]
                )
                output = root / "fish"
                result = run_bulk_generation(
                    queue,
                    output,
                    renderer,
                    provider="fish-s2-pro",
                    model="synthetic-v1",
                    batch_render=True,
                    retries=retries,
                    approve_validated_audio=True,
                    transcribe_fish_batch=transcribe,
                )
                state = load_generation_state(result.state, queue)
                first, second, third = (
                    state["items"][item["queue_id"]] for item in items
                )
                renderer.render_batch.assert_called_once()
                self.assertEqual(transcribe.call_count, 2 + retries)
                self.assertEqual(
                    [request.text for request in renderer.requests],
                    [correct] if retries else [],
                )
                self.assertEqual(second["status"], "approved")
                self.assertEqual(third["status"], "approved")
                if retries:
                    self.assertEqual(first["status"], "approved")
                    self.assertEqual(first["attempts"], 2)
                else:
                    self.assertEqual(first["status"], "failed")
                    self.assertEqual(first["failure"]["kind"], "speech_content")
                    self.assertEqual(
                        first["failure"]["speech_content"],
                        {"expected": correct, "observed": wrong},
                    )
                    self.assertTrue((output / first["failure_audio"]["path"]).is_file())

    def test_fish_prepares_parakeet_only_for_recordings_with_a_speech_check(self):
        for language, texts, expected in (
            ("en", ["Yes.", "No."], 0),
            ("en", ["Yes."], 0),
            ("en", ["A single request."], 1),
            ("fr", ["Bonjour tout le monde."], 0),
            ("fr", ["Bonjour tout le monde.", "Bonsoir tout le monde."], 0),
            ("en", ["Yes.", "Check this recording."], 1),
        ):
            with self.subTest(texts=texts), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item(str(i), text=text) for i, text in enumerate(texts)]
                queue = write_voice_generation_queue(
                    root / "queue.jsonl",
                    {"game": "Synthetic", "language": language},
                    items,
                )
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"
                renderer.render_batch = lambda requests: [
                    renderer.render(request).collect() for request in requests
                ]
                prepare, check = Mock(), Mock(return_value=texts[-1])
                options = dict(
                    provider="fish-s2-pro",
                    model="synthetic-v1",
                    batch_render=True,
                    transcribe_fish_batch=check,
                    approve_validated_audio=True,
                    retries=0,
                )
                for _ in range(2):
                    run_bulk_generation(
                        queue,
                        root / "fish",
                        renderer,
                        fish_prefetch=bulk_module.FishBatchPrefetch(
                            prepare_transcription=prepare
                        ),
                        **options,
                    )
                self.assertEqual(prepare.call_count, expected)
                self.assertEqual(check.call_count, expected)

    def test_cancelled_fish_singleton_does_not_start_parakeet(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            renderer = SyntheticRenderer(
                [SynthesisCompletion.CANCELLED], diagnostics_backend="fish-s2-pro"
            )
            renderer.name = "fish-s2-pro"
            cancel = Event()
            cancel.set()
            prepare, check = Mock(), Mock()
            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                provider=renderer.name,
                model=renderer.model_name,
                cancellation=cancel,
                batch_render=True,
                fish_prefetch=bulk_module.FishBatchPrefetch(
                    prepare_transcription=prepare
                ),
                transcribe_fish_batch=check,
            )
            self.assertTrue(result.cancelled)
            prepare.assert_not_called()
            check.assert_not_called()

    @patch("vntts.speech.backends.fish.batch.sys.platform", "darwin")
    def test_fish_wide_batch_splits_in_order_when_available_memory_drops(self):
        requests = [SynthesisRequest("Ada", str(i)) for i in range(6)]
        render = Mock(side_effect=lambda group: list(group))
        batch = bulk_module._FishGenerationBatch(render, {}, None, ())
        with patch("psutil.virtual_memory") as memory:
            memory.return_value.total = 32 * 2**30
            memory.return_value.available = 4 * 2**30
            self.assertEqual(batch.render(requests), requests)
            render.assert_called_once_with(requests)
            memory.return_value.available -= 1
            render.reset_mock()
            self.assertEqual(batch.render(requests), requests)
            self.assertEqual(
                [call.args[0] for call in render.call_args_list],
                [requests[:3], requests[3:]],
            )

    @patch("vntts.authoring.bulk_generation.fish_batch_capacity", return_value=6)
    def test_fish_renders_one_unpublished_batch_during_content_check(self, capacity):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(str(i)) for i in range(9)]
            queue = write_queue(root / "queue.jsonl", items)
            ids = tuple(item["queue_id"] for item in items)
            renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            renderer.name = "fish-s2-pro"
            rendering, checking = Event(), Event()
            overlap = []

            def batch(requests):
                if requests[0].text == items[3]["text"]:
                    rendering.set()
                    overlap.append(checking.wait(5))
                return [renderer.render(request).collect() for request in requests]

            def transcribe(_wav):
                checking.set()
                overlap.append(rendering.wait(5))
                return "Exact text"

            renderer.render_batch = Mock(side_effect=batch)
            prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[3:])
            options = dict(
                provider="fish-s2-pro",
                model="synthetic-v1",
                batch_render=True,
                fish_prefetch=prefetch,
                approve_validated_audio=True,
                transcribe_fish_batch=transcribe,
                retries=0,
            )
            result = run_bulk_generation(
                queue, root / "fish", renderer, include_queue_ids=ids[:3], **options
            )
            capacity.assert_called_once_with(model_loaded=True)
            self.assertEqual(renderer.render_batch.call_count, 2)
            self.assertEqual(overlap, [True] * 4)
            state = load_generation_state(result.state, queue)
            self.assertEqual(set(state["items"]), set(ids[:3]))
            self.assertEqual(len(list((root / "fish").rglob("*.wav"))), 3)
            prefetch.next_queue_ids = ()
            checked = Mock(return_value="Entirely unrelated speech")
            options["transcribe_fish_batch"] = checked
            result = run_bulk_generation(
                queue, root / "fish", renderer, include_queue_ids=ids[3:], **options
            )
            self.assertEqual(renderer.render_batch.call_count, 2)
            self.assertEqual(checked.call_count, 6)
            state = load_generation_state(result.state, queue)
            for key in ids[3:]:
                self.assertEqual(
                    state["items"][key]["failure"]["kind"], "speech_content"
                )

    def test_fish_reuses_checked_batch_takes_across_lines_but_keeps_delivery(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [
                queue_item(str(i), character=speaker, text="Look here.")
                for i, speaker in enumerate(
                    ("Hero", "Rival", "Rival", "Rival", "Hero", "Hero")
                )
            ]
            context = "Previous lines:\nRival: Where are you?"
            items[-1]["vntts.fish_context_instruction"] = context
            queue = write_queue(root / "queue.jsonl", items)
            ids = tuple(item["queue_id"] for item in items)
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.synthesis_key = lambda request: repr(
                (request.voice, request.text, request.instruction, request.seed)
            )
            renderer.render_batch = lambda requests: [
                renderer.render(request).collect() for request in requests
            ]
            prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[3:])

            def generate(selection):
                return run_bulk_generation(
                    queue,
                    root / "fish",
                    renderer,
                    provider=renderer.name,
                    model=renderer.model_name,
                    include_queue_ids=selection,
                    batch_render=True,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=lambda _: "Look here.",
                    synthesis_cache_policy=SynthesisCachePolicy.USE,
                )

            generate(ids[:3])
            self.assertIsNone(prefetch.ready)
            prefetch.next_queue_ids = ()
            result = generate(ids[3:])
            self.assertEqual(
                [(r.voice, r.instruction) for r in renderer.requests],
                [("Hero", None), ("Rival", None), ("Hero", context)],
            )
            records = load_generation_state(result.state, queue)["items"]
            self.assertEqual(set(records), set(ids))
            self.assertEqual(
                len({entry["path"] for entry in records.values()}), len(ids)
            )

    def test_fish_duplicate_can_render_if_the_first_lane_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [
                queue_item(str(i), text=text)
                for i, text in enumerate(("Hi!", "Bye!", "Hi!"))
            ]
            queue = write_queue(root / "queue.jsonl", items)
            renderer = SyntheticRenderer([SynthesisCompletion.LIMITED])
            renderer.name = "fish-s2-pro"
            renderer.synthesis_key = lambda request: request.text
            renderer.render_batch = lambda requests: [
                renderer.render(request).collect() for request in requests
            ]
            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                provider=renderer.name,
                model=renderer.model_name,
                batch_render=True,
                retries=0,
                synthesis_cache_policy=SynthesisCachePolicy.USE,
            )
            records = load_generation_state(result.state, queue)["items"]
            self.assertEqual(records[items[0]["queue_id"]]["status"], "failed")
            self.assertEqual(result.generated, 2)
            self.assertEqual(
                [r.text for r in renderer.requests], ["Hi!", "Bye!", "Hi!"]
            )

    def test_fish_single_prefetch_respects_saved_wavs_and_populates_scalar_key(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [
                queue_item(name, text=f"Read {text}")
                for name, text in zip("abcd", "abbc", strict=True)
            ]
            queue = write_queue(root / "queue.jsonl", items)
            ids = tuple(item["queue_id"] for item in items)
            renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            renderer.name = "fish-s2-pro"
            renderer.synthesis_key = lambda request: request.text
            prefetch = bulk_module.FishBatchPrefetch()
            check = Mock(return_value="Read")

            def generate(output, index, following=()):
                prefetch.next_queue_ids = following
                return run_bulk_generation(
                    queue,
                    root / output,
                    renderer,
                    provider=renderer.name,
                    model=renderer.model_name,
                    include_queue_ids=(ids[index],),
                    synthesis_cache_policy=SynthesisCachePolicy.USE,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=check,
                )

            generate("warm", 3)
            first = generate("fish", 0, ids[1:2])
            self.assertEqual(
                set(load_generation_state(first.state, queue)["items"]), {ids[0]}
            )
            self.assertIsNotNone(prefetch.ready)
            # b and c share a key which b has not published yet.
            generate("fish", 1, ids[2:3])
            self.assertIsNone(prefetch.ready)
            generate("fish", 2, ids[3:])
            self.assertIsNone(prefetch.ready)
            generate("fish", 3)
            self.assertEqual(
                [r.text for r in renderer.requests], ["Read c", "Read a", "Read b"]
            )
            self.assertEqual(check.call_count, 5)

    def test_single_fish_prefetch_cannot_publish_or_consume_an_invalid_attempt(self):
        for scenario in ("cancel", "error", "cancelled-render", "new-seed"):
            with self.subTest(scenario=scenario), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item(name) for name in "ab"]
                queue = write_queue(root / "queue.jsonl", items)
                ids = tuple(item["queue_id"] for item in items)
                cancel = Event()
                started = Event()
                stopped = []

                def render(request):
                    if request.text == items[1]["text"] and not started.is_set():
                        started.set()
                        if scenario == "cancel":
                            stopped.append(
                                cancel.wait(5) and request.cancellation_requested()
                            )
                        if scenario == "error":
                            raise RuntimeError("Renderer interrupted")

                def check(_wav):
                    if scenario == "cancel":
                        self.assertTrue(started.wait(5))
                        cancel.set()
                    return "Exact text"

                renderer = SyntheticRenderer(
                    [SynthesisCompletion.COMPLETE, SynthesisCompletion.CANCELLED]
                    if scenario == "cancelled-render"
                    else None,
                    inspect_state=render,
                    diagnostics_backend="fish-s2-pro",
                )
                renderer.name = "fish-s2-pro"
                prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[1:])
                options = dict(
                    provider=renderer.name,
                    model=renderer.model_name,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=check,
                    cancellation=cancel,
                    retries=0,
                )
                result = run_bulk_generation(
                    queue, root / "fish", renderer, include_queue_ids=ids[:1], **options
                )
                self.assertEqual(result.cancelled, scenario == "cancel")
                self.assertTrue(started.is_set())
                state = load_generation_state(result.state, queue)
                self.assertNotIn(ids[1], state["items"])
                self.assertEqual(prefetch.ready is not None, scenario == "new-seed")
                if scenario == "cancel":
                    self.assertEqual(stopped, [True])
                    self.assertFalse(list((root / "fish").rglob("*.wav")))
                    continue
                prefetch.next_queue_ids = ()
                seed = int(scenario == "new-seed")
                result = run_bulk_generation(
                    queue,
                    root / "fish",
                    renderer,
                    include_queue_ids=ids[1:],
                    seed=seed,
                    **options,
                )
                state = load_generation_state(result.state, queue)
                self.assertEqual(state["items"][ids[1]]["attempts"], 1)
                self.assertEqual([r.seed for r in renderer.requests], [0, 0, seed])

    def test_fish_retries_first_lane_before_prefetch_but_joins_it_for_later_lanes(self):
        for failure in ("first-limited", "first-silence", "second-limited"):
            with self.subTest(failure=failure):
                self._check_fish_retry_order(failure)

    def _check_fish_retry_order(self, failure):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(str(i)) for i in range(4)]
            queue = write_queue(root / "queue.jsonl", items)
            ids = tuple(item["queue_id"] for item in items)
            prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[2:])
            outcomes = {
                "first-limited": [SynthesisCompletion.LIMITED],
                "first-silence": [SynthesisCompletion.COMPLETE],
                "second-limited": [
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.LIMITED,
                ],
            }
            renderer = SyntheticRenderer(
                outcomes[failure], diagnostics_backend="fish-s2-pro"
            )
            renderer.name = "fish-s2-pro"

            def batch(requests):
                results = []
                for request in requests:
                    if failure == "first-silence" and request.text == items[0]["text"]:
                        tone = audio_samples()
                        renderer.pcm = np.concatenate(
                            (tone, np.zeros(32_000, dtype=np.float32), tone)
                        )
                    results.append(renderer.render(request).collect())
                    renderer.pcm = None
                return results

            renderer.render_batch = Mock(side_effect=batch)
            retry_lookups = []

            def synthesis_key(request):
                if request.seed == 1:
                    retry_lookups.append(
                        (prefetch.ready is not None, renderer.render_batch.call_count)
                    )
                return None

            renderer.synthesis_key = synthesis_key
            options = dict(
                provider="fish-s2-pro",
                model="synthetic-v1",
                batch_render=True,
                fish_prefetch=prefetch,
                transcribe_fish_batch=lambda _: "Exact text",
            )
            first = run_bulk_generation(
                queue, root / "fish", renderer, include_queue_ids=ids[:2], **options
            )
            self.assertEqual(first.generated, 2)
            expected = (True, 2) if failure == "second-limited" else (False, 1)
            self.assertEqual(retry_lookups, [expected])
            self.assertIsNotNone(prefetch.ready)
            prefetch.next_queue_ids = ()
            second = run_bulk_generation(
                queue, root / "fish", renderer, include_queue_ids=ids[2:], **options
            )
            self.assertEqual(second.generated, 2)
            self.assertEqual(renderer.render_batch.call_count, 2)

    def test_deferred_fish_retry_keeps_attempt_limit_and_content_check(self):
        for retries in (0, 2):
            with self.subTest(retries=retries), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item(str(i)) for i in range(5)]
                queue = write_queue(root / "queue.jsonl", items)
                ids = tuple(item["queue_id"] for item in items)
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"

                def batch(requests):
                    if requests[0].text == items[3]["text"]:
                        raise RuntimeError("Speculative render unavailable")
                    return [renderer.render(r).collect() for r in requests]

                renderer.render_batch = Mock(side_effect=batch)
                pending = []
                prefetch = bulk_module.FishBatchPrefetch(
                    next_queue_ids=ids[3:], deferred_retries=pending
                )
                check = Mock(
                    side_effect=["Exact text", "Wrong speech", "Exact text"]
                    + ["Wrong speech"] * retries
                )
                options = dict(
                    provider=renderer.name,
                    model=renderer.model_name,
                    batch_render=True,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=check,
                    approve_validated_audio=True,
                    retries=retries,
                )
                result = run_bulk_generation(
                    queue, root / "fish", renderer, include_queue_ids=ids[:3], **options
                )
                state = load_generation_state(result.state, queue)
                self.assertIsNone(state.get("active"))
                self.assertEqual(state["items"][ids[1]]["attempts"], 1)
                self.assertEqual(state["items"][ids[2]]["status"], "approved")
                self.assertIsNone(prefetch.ready)
                self.assertEqual(pending, [ids[1]] if retries else [])
                if retries:
                    # The next call can be a new session after interruption.
                    options["fish_prefetch"] = bulk_module.FishBatchPrefetch()
                    result = run_bulk_generation(
                        queue,
                        root / "fish",
                        renderer,
                        include_queue_ids=tuple(pending),
                        **options,
                    )
                state = load_generation_state(result.state, queue)
                failed = state["items"][ids[1]]
                self.assertNotIn("fish_retry_pending", failed)
                self.assertEqual(failed["failure"]["kind"], "speech_content")
                self.assertEqual(
                    failed["attempts_by_provider"], {renderer.name: retries + 1}
                )
                self.assertEqual(
                    [r.seed for r in renderer.requests],
                    [0, 0, 0, *range(1, retries + 1)],
                )
                self.assertEqual(check.call_count, 3 + retries)
                self.assertEqual(set(state["items"]), set(ids[:3]))

    def test_cancelled_deferred_fish_lane_still_requires_parakeet_on_resume(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(str(i)) for i in range(3)]
            queue = write_queue(root / "queue.jsonl", items)
            renderer = SyntheticRenderer(
                [
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.LIMITED,
                    SynthesisCompletion.COMPLETE,
                    SynthesisCompletion.CANCELLED,
                ],
                diagnostics_backend="fish-s2-pro",
            )
            renderer.name = "fish-s2-pro"
            renderer.render_batch = lambda requests: [
                renderer.render(request).collect() for request in requests
            ]
            pending = []
            options = dict(
                provider=renderer.name,
                model=renderer.model_name,
                batch_render=True,
                approve_validated_audio=True,
                transcribe_fish_batch=Mock(
                    side_effect=["Exact text", "Exact text", "Wrong speech"]
                ),
            )
            run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                fish_prefetch=bulk_module.FishBatchPrefetch(deferred_retries=pending),
                **options,
            )
            self.assertEqual(pending, [items[1]["queue_id"]])
            options["include_queue_ids"] = pending
            cancelled = run_bulk_generation(queue, root / "fish", renderer, **options)
            self.assertTrue(cancelled.cancelled)
            resumed = run_bulk_generation(
                queue, root / "fish", renderer, retries=0, **options
            )
            item = load_generation_state(resumed.state, queue)["items"][pending[0]]
            self.assertEqual(item["failure"]["kind"], "speech_content")
            self.assertEqual(item["attempts"], 2)
            self.assertEqual([r.seed for r in renderer.requests], [0, 0, 0, 1, 1])

    def test_fish_prefetch_uses_saved_attempts_outside_the_current_group(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(str(i)) for i in range(5)]
            queue = write_queue(root / "queue.jsonl", items)
            ids = tuple(item["queue_id"] for item in items)
            renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="fish-s2-pro"
            )
            renderer.name = "fish-s2-pro"
            renderer.render_batch = lambda requests: [
                renderer.render(request).collect() for request in requests
            ]
            options = dict(
                provider=renderer.name,
                model=renderer.model_name,
                batch_render=True,
                transcribe_fish_batch=lambda _: "Exact text",
                retries=0,
            )
            run_bulk_generation(
                queue, root / "fish", renderer, include_queue_ids=ids[2:3], **options
            )
            prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[2:4])
            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                include_queue_ids=ids[:2],
                fish_prefetch=prefetch,
                **options,
            )
            self.assertEqual(result.failed, 1)
            self.assertEqual(
                [request.seed for request in prefetch.ready.requests], [1, 0]
            )
            prefetch.next_queue_ids = ()
            resumed = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                include_queue_ids=ids[2:4],
                fish_prefetch=prefetch,
                **options,
            )
            self.assertEqual(resumed.failed, 0)
            self.assertEqual(len(renderer.requests), 5)

    def test_fish_prefetch_miss_or_failure_renders_the_actual_group(self):
        for scenario in ("changed-seed", "changed-group", "error"):
            with self.subTest(scenario=scenario), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item(str(i)) for i in range(5)]
                queue = write_queue(root / "queue.jsonl", items)
                ids = tuple(item["queue_id"] for item in items)
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"

                def batch(requests):
                    if scenario == "error" and renderer.render_batch.call_count == 2:
                        raise RuntimeError("Speculative render failed")
                    return [renderer.render(request).collect() for request in requests]

                renderer.render_batch = Mock(side_effect=batch)
                prefetch = bulk_module.FishBatchPrefetch(next_queue_ids=ids[2:])
                options = dict(
                    provider="fish-s2-pro",
                    model="synthetic-v1",
                    batch_render=True,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=lambda _: "Exact text",
                    retries=0,
                )
                first = run_bulk_generation(
                    queue, root / "fish", renderer, include_queue_ids=ids[:2], **options
                )
                self.assertEqual(first.generated, 2)
                self.assertEqual(renderer.render_batch.call_count, 2)
                prefetch.next_queue_ids = ()
                selected = ids[2:4] if scenario == "changed-group" else ids[2:]
                result = run_bulk_generation(
                    queue,
                    root / "fish",
                    renderer,
                    include_queue_ids=selected,
                    seed=1 if scenario == "changed-seed" else 0,
                    **options,
                )
                self.assertEqual(result.generated, len(selected))
                self.assertEqual(renderer.render_batch.call_count, 3)
                self.assertIsNone(prefetch.ready)

    def test_fish_prefetch_respects_new_priority_and_discards_cancelled_work(self):
        for priority in (True, False):
            with self.subTest(priority=priority), TemporaryDirectory() as directory:
                root = Path(directory)
                items = [queue_item(str(i)) for i in range(4)]
                queue = write_queue(root / "queue.jsonl", items)
                ids = tuple(item["queue_id"] for item in items)
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                renderer.name = "fish-s2-pro"
                cancel, urgent = Event(), Event()
                prefetch = bulk_module.FishBatchPrefetch(
                    next_queue_ids=ids[2:], priority_pending=urgent.is_set
                )

                def batch(requests):
                    if priority:
                        urgent.set()
                    return [renderer.render(request).collect() for request in requests]

                def transcribe(_wav):
                    if not priority:
                        cancel.set()
                    return "Exact text"

                renderer.render_batch = Mock(side_effect=batch)
                result = run_bulk_generation(
                    queue,
                    root / "fish",
                    renderer,
                    provider="fish-s2-pro",
                    model="synthetic-v1",
                    include_queue_ids=ids[:2],
                    batch_render=True,
                    fish_prefetch=prefetch,
                    transcribe_fish_batch=transcribe,
                    cancellation=cancel,
                )
                self.assertEqual(renderer.render_batch.call_count, 1 if priority else 2)
                self.assertEqual(result.cancelled, not priority)
                self.assertIsNone(prefetch.ready)
                state = load_generation_state(result.state, queue)
                self.assertFalse(set(state["items"]).intersection(ids[2:]))

    def test_fish_batch_cancellation_preserves_only_the_published_line(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            items = [queue_item(name) for name in ("one", "two", "three")]
            queue = write_queue(root / "queue.jsonl", items)
            cancel = Event()
            first_pass = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.render_batch = Mock(
                side_effect=lambda requests: [
                    first_pass.render(request).collect() for request in requests
                ]
            )

            def cancel_after_first_line(progress):
                if any(
                    row.queue_id == items[0]["queue_id"] and row.status == "approved"
                    for row in progress.items
                ):
                    cancel.set()

            result = run_bulk_generation(
                queue,
                root / "fish",
                renderer,
                provider="fish-s2-pro",
                model="synthetic-v1",
                batch_render=True,
                approve_validated_audio=True,
                cancellation=cancel,
                progress_observer=cancel_after_first_line,
            )
            self.assertTrue(result.cancelled)
            self.assertEqual(result.generated, 1)
            renderer.render_batch.assert_called_once()
            self.assertEqual(renderer.requests, [])
            state = load_generation_state(result.state, queue)
            self.assertTrue(
                (root / "fish" / state["items"][items[0]["queue_id"]]["path"]).is_file()
            )
            self.assertNotIn(items[2]["queue_id"], state["items"])

    def test_fish_context_rejects_malformed_instruction_before_rendering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item("bad-fish-context")
            item["vntts.fish_context_instruction"] = {"text": "not a string"}
            valid = queue_item("selected")
            queue = write_queue(root / "queue.jsonl", [valid, item])
            for provider, selected in (
                ("fish-s2-pro", None),
                ("fish-s2-pro", [valid["queue_id"]]),
                ("moss-tts", [valid["queue_id"]]),
            ):
                with self.subTest(provider=provider, selected=selected):
                    renderer = SyntheticRenderer()
                    renderer.name = provider
                    with self.assertRaisesRegex(
                        BulkGenerationError, "Invalid Fish context"
                    ):
                        run_bulk_generation(
                            queue,
                            root / "output",
                            renderer,
                            provider=provider,
                            model="synthetic-v1",
                            retries=0,
                            include_queue_ids=selected,
                        )
                    self.assertFalse(renderer.requests)

    def test_state_game_and_language_must_match_bound_queue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            result = self.run_generation(queue, root / "output", SyntheticRenderer())
            state = generation_database.read_state(result.state)
            state["game"] = "Different Game"
            replace_generation_state(result.state, state)

            with self.assertRaisesRegex(BulkGenerationError, "game"):
                load_generation_state(result.state, queue)

    def write_hero_manifest(self, root):
        manifest = root / "voices.json"
        (root / "hero.wav").write_bytes(b"synthetic reference")
        manifest.write_text(
            json.dumps(
                {
                    "voices": [
                        {
                            "character": "Hero",
                            "speaker": "hero",
                            "references": ["hero.wav"],
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        return manifest

    def test_cli_generate_review_and_status_use_public_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            renderer = SyntheticRenderer()
            renderer.shutdown = Mock()
            generated_output = StringIO()
            voice_manifest = self.write_hero_manifest(root)

            def create_renderer(name, _registry, _cache, **_options):
                renderer.name = name
                renderer.model_name = name
                return renderer

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    side_effect=create_renderer,
                ),
                redirect_stdout(generated_output),
            ):
                exit_code = authoring_main(
                    [
                        "generate",
                        "--queue",
                        str(queue),
                        "--output",
                        str(output),
                        "--voice-manifest",
                        str(voice_manifest),
                        "--backend",
                        "pocket-tts",
                        "--narrator-character",
                        "Hero",
                        "--retries",
                        "0",
                    ]
                )
            generated = json.loads(generated_output.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertEqual(generated["generated"], 1)
            renderer.shutdown.assert_called_once_with()
            self.assertEqual(renderer.stop_calls, 0)
            state = load_generation_state(output / "generation-state.sqlite3", queue)
            self.assertEqual(
                state["items"][item["queue_id"]]["review_status"], "pending_review"
            )
            controls = next(iter(state["synthesis_controls"].values()))
            self.assertTrue(
                any(
                    control["role"] == "narrator_selection:Hero"
                    and control["sha256"] == sha256_file(root / "hero.wav")
                    for control in controls
                )
            )

            review_output = StringIO()
            with redirect_stdout(review_output):
                self.assertEqual(
                    authoring_main(
                        [
                            "review",
                            "--state",
                            str(output / "generation-state.sqlite3"),
                            item["queue_id"],
                            "approved",
                        ]
                    ),
                    0,
                )
            self.assertEqual(
                json.loads(review_output.getvalue())["decision"], "approved"
            )

            status_output = StringIO()
            with redirect_stdout(status_output):
                self.assertEqual(
                    authoring_main(
                        [
                            "status",
                            "--state",
                            str(output / "generation-state.sqlite3"),
                            "--queue",
                            str(queue),
                        ]
                    ),
                    0,
                )
            status = json.loads(status_output.getvalue())
            self.assertEqual(status["approved"], 1)
            self.assertEqual(status["schema"], STATE_SCHEMA)

    def test_cli_generate_records_resolved_openmoss_model_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = queue_item()
            queue = write_queue(root / "queue.jsonl", [item])
            output = root / "output"
            voice_manifest = self.write_hero_manifest(root)
            renderer = SyntheticRenderer()
            renderer.name = "moss-tts"
            renderer.model_name = "openmoss-cpp:sha256:resolved"
            renderer.shutdown = Mock()

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    return_value=renderer,
                ),
                redirect_stdout(StringIO()),
            ):
                self.assertEqual(
                    authoring_main(
                        [
                            "generate",
                            "--queue",
                            str(queue),
                            "--output",
                            str(output),
                            "--voice-manifest",
                            str(voice_manifest),
                            "--backend",
                            "moss-tts",
                            "--model",
                            "shraey/MOSS-TTS-Local-Transformer-v1.5-MLX-int8",
                            "--narrator-character",
                            "Hero",
                            "--retries",
                            "0",
                        ]
                    ),
                    0,
                )

            state = load_generation_state(output / "generation-state.sqlite3", queue)
            self.assertEqual(
                state["items"][item["queue_id"]]["model"],
                "openmoss-cpp:sha256:resolved",
            )

    def test_cli_persistent_cache_reuses_audio_across_independent_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            cache = root / "shared-cache"
            voice_manifest = self.write_hero_manifest(root)
            renderers = []

            def create_renderer(_name, _registry, cache_root, **_options):
                self.assertEqual(_options["persistent_audio_cache_max_entries"], 0)
                renderer = CacheAwareSyntheticRenderer(cache_root)
                renderers.append(renderer)
                return renderer

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    side_effect=create_renderer,
                ),
            ):
                for output_name in ("first-output", "second-output"):
                    with redirect_stdout(StringIO()):
                        self.assertEqual(
                            authoring_main(
                                [
                                    "generate",
                                    "--queue",
                                    str(queue),
                                    "--output",
                                    str(root / output_name),
                                    *(
                                        ["--cache-directory", str(cache)]
                                        if output_name == "first-output"
                                        else []
                                    ),
                                    "--voice-manifest",
                                    str(voice_manifest),
                                    "--backend",
                                    "pocket-tts",
                                    "--narrator-character",
                                    "Hero",
                                    "--retries",
                                    "0",
                                ]
                            ),
                            0,
                        )

            first_state = load_generation_state(
                root / "first-output" / "generation-state.sqlite3",
                queue,
            )
            second_state = load_generation_state(
                root / "second-output" / "generation-state.sqlite3",
                queue,
            )
            first = next((root / "first-output/audio").rglob("*.wav"))
            second = next((root / "second-output/audio").rglob("*.wav"))
            self.assertTrue(first.samefile(second))

        self.assertEqual([renderer.fresh_renders for renderer in renderers], [1, 0])
        self.assertEqual(len(first_state["items"]), 1)
        self.assertEqual(len(second_state["items"]), 1)
        self.assertIsNot(first_state, second_state)

    def test_cli_missing_manifest_is_actionable_without_traceback(self):
        errors = StringIO()
        with TemporaryDirectory() as directory, redirect_stderr(errors):
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            with self.assertRaises(SystemExit):
                authoring_main(
                    [
                        "generate",
                        "--queue",
                        str(queue),
                        "--output",
                        str(root / "output"),
                        "--voice-manifest",
                        str(root / "missing.json"),
                        "--backend",
                        "pocket-tts",
                    ]
                )
        self.assertIn("Unable to read voice manifest", errors.getvalue())
        self.assertNotIn("Traceback", errors.getvalue())

    def test_cli_pocket_generation_accepts_allowlisted_embedded_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue = write_queue(root / "queue.jsonl", [queue_item()])
            voice_manifest = root / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Hero",
                                "speaker": "anna",
                                "aliases": [],
                                "references": [],
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            renderer = SyntheticRenderer()
            options = []

            def create_renderer(name, _registry, _cache, **values):
                options.append(values)
                renderer.name = name
                renderer.model_name = name
                return renderer

            output = StringIO()
            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    side_effect=create_renderer,
                ),
                redirect_stdout(output),
            ):
                exit_code = authoring_main(
                    [
                        "generate",
                        "--queue",
                        str(queue),
                        "--output",
                        str(root / "output"),
                        "--voice-manifest",
                        str(voice_manifest),
                        "--backend",
                        "pocket-tts",
                        "--retries",
                        "0",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(json.loads(output.getvalue())["generated"], 1)
            self.assertEqual(options[0]["narrator_reference"], "alba")


if __name__ == "__main__":
    unittest.main()
