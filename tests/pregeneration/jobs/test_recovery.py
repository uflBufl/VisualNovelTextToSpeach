import hashlib
import os
import stat
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest.mock import Mock, patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import write_voice_generation_queue

from tests.bulk_generation_fixtures import SyntheticRenderer, queue_item, write_queue
from tests.generation_state_fixtures import replace_generation_state
from tests.pregeneration.job_fixtures import (
    InProcessPocketGenerator,
    InterruptingPocketGenerator,
    fixture,
)
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts import generation_database
from vntts.authoring import generation_manifest, generation_state
from vntts.authoring.bulk_generation import run_bulk_generation
from vntts.authoring.generation_failures import failure_record
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.speech_quality import SpeechQuality, SpeechSilenceValidationError
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.generation_database import measure_generation_phase, measure_generation_run
from vntts.generation_profile import FISH_SCALAR_PREFETCH
from vntts.pregeneration.contract import (
    OfflineGenerationCancelled,
    OfflineGenerationError,
    OfflineGenerationResult,
    PlannedLiveFallback,
)
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationWorker,
    runtime_generation_state_path,
)
from vntts.pregeneration.jobs.queue import PregenerationInput
from vntts.pregeneration.jobs.recovery import (
    OfflineRecoveryBatch,
    OfflineRecoveryError,
    OfflineRecoveryPlan,
    OfflineRecoveryResult,
    OfflineRecoveryWorker,
    _fish_generation_batch,
    _ordered_generation_queue_ids,
    _terminalize_exhausted_failures,
    plan_automatic_recovery,
)
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.speech.backends.fish.model import MODEL_GGUF_IDENTITY
from vntts.speech.errors import TTSInputError, TTSSynthesisError
from vntts.speech.synthesis import SynthesisCompletion
from vntts.support import PerformanceLog


def inputs(root):
    identity = "a" * 64
    directory = root / f"generation-input-{identity[:16]}"
    directory.mkdir()
    queue = directory / "queue.jsonl"
    queue.write_text("queue", encoding="utf-8")
    generation_input = PregenerationInput(
        identity,
        directory,
        directory / "story-index.jsonl",
        directory / "voice-manifest.json",
        queue,
        "b" * 64,
        3,
        3,
        (),
        "c" * 64,
        "d" * 64,
        None,
    )
    output = root / f"generation-output-{identity[:16]}"
    result = OfflineGenerationResult(
        output,
        output / "generation-state.sqlite3",
        1,
        2,
        0,
    )
    voice_plan = VoicePlan(
        job_id="c" * 24,
        created_at="2026-08-31T00:00:00+00:00",
        story_index_sha256="d" * 64,
        voice_manifest=None,
        voice_manifest_sha256=None,
        synthesis_backend="moss-tts",
        synthesis_model="model-id",
        synthesis_language="en",
        synthesis_profile="stable",
        pocket_voice_cloning=False,
        synthesis_controls_sha256="e" * 64,
        groups=(),
    )
    return generation_input, result, voice_plan


class OfflineRecoveryPlanTest(unittest.TestCase):
    def test_scoped_plan_binds_one_item_to_the_same_snapshot_as_the_batch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("tests.pregeneration.job_fixtures.authorize_live_fallback"):
                _, source, result, items = fixture(root)
            (root / "plan").mkdir()
            _, _, voices = inputs(root / "plan")
            full = plan_automatic_recovery(source, voices, result)
            ready, failed = (item["queue_id"] for item in items)
            source.checked_queue()
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery.generation_failure_repair_plan",
                    side_effect=AssertionError,
                ),
                patch(
                    "vntts.pregeneration.jobs.queue.load_stable_generation_queue",
                    side_effect=AssertionError,
                ),
                patch.object(
                    generation_database, "_object", wraps=generation_database._object
                ) as decode,
            ):
                selected = plan_automatic_recovery(
                    source, voices, result, queue_id=failed
                )
                self.assertEqual(selected, full)
                self.assertEqual(
                    decode.call_count, 2
                )  # Metadata and the selected failure.
                other = plan_automatic_recovery(source, voices, result, queue_id=ready)
                self.assertEqual(other.failure_count, 0)
                self.assertEqual(other.live_fallbacks, ())
            self.assertEqual(selected.state_sha256, sha256_file(result.state))
            self.assertEqual(selected.queue_sha256, source.queue_sha256)
            self.assertEqual(selected.live_fallbacks[0].queue_id, failed)
            state = generation_database.read_state(result.state)
            state["items"]["unknown"] = {"status": "failed"}
            generation_database.write_state(result.state, state)
            with self.assertRaisesRegex(OfflineRecoveryError, "unknown queue IDs"):
                plan_automatic_recovery(source, voices, result, queue_id=failed)

    def test_scoped_plan_uses_captured_bytes_when_a_cancelled_result_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, source, result, items = fixture(root)
            (root / "plan").mkdir()
            _, _, voices = inputs(root / "plan")
            key = items[1]["queue_id"]
            original = generation_database.read_state(result.state)
            cancelled = generation_database.read_state(result.state)
            row = cancelled["items"][key]
            row.pop("review_status")
            row.pop("live_fallback")
            row["status"] = "failed"
            row["failure"] = {
                "schema_version": 1,
                "kind": "cancelled",
                "completion": "cancelled",
                "attempt_counted": False,
                "error_type": "CancelledGenerationProcess",
                "text_features": row["failure"]["text_features"],
            }
            generation_database.write_state(result.state, cancelled)
            full = plan_automatic_recovery(source, voices, result)
            capture = generation_database.snapshot_file

            def replace_after_capture(path):
                payload = capture(path)
                generation_database.write_state(path, original)
                return payload

            with patch.object(
                generation_database, "snapshot_file", side_effect=replace_after_capture
            ):
                plan = plan_automatic_recovery(source, voices, result, queue_id=key)
            self.assertEqual(plan, full)
            self.assertEqual(plan.cancelled_queue_ids, (key,))
            self.assertEqual(
                plan.automatic_batches, (OfflineRecoveryBatch("safe_resume", (key,)),)
            )
            fresh = plan_automatic_recovery(source, voices, result, queue_id=key)
            self.assertNotEqual(fresh.state_sha256, plan.state_sha256)
            self.assertEqual(fresh.failure_count, 0)

    def test_fish_recovery_groups_by_transformed_synthesis_text_length(self):
        with TemporaryDirectory() as directory:
            generation_input, _result, voice_plan = inputs(Path(directory))
            pure = queue_item("pure-fish", character="Narrator", text="*panting*")
            mixed = queue_item("mixed-fish", character="Narrator", text="*gasp* Hello.")
            short = queue_item("short-fish", character="Narrator", text="Wait ...")
            items = [pure, mixed, short]
            write_queue(generation_input.queue, items)
            generation_input.voice_manifest.write_text(
                '{"version": 2, "voices": []}', encoding="utf-8"
            )
            generation_input = replace(
                generation_input,
                queue_sha256=sha256_file(generation_input.queue),
                voice_manifest_sha256=sha256_file(generation_input.voice_manifest),
                queue_items=len(items),
                ready_items=len(items),
                narrator_fallback_roles=("Narrator",),
            )
            queue_ids, _identities, lengths = _ordered_generation_queue_ids(
                generation_input, replace(voice_plan, synthesis_backend="fish-s2-pro")
            )
            self.assertEqual(queue_ids, tuple(item["queue_id"] for item in items))
            self.assertEqual(lengths[pure["queue_id"]], len("[panting]"))
            self.assertEqual(lengths[mixed["queue_id"]], len("[gasp] Hello."))
            self.assertEqual(lengths[short["queue_id"]], len("Wait."))

    def test_terminal_fallback_refreshes_in_memory_progress_after_commit(self):
        with TemporaryDirectory() as temporary_directory:
            with patch("tests.pregeneration.job_fixtures.authorize_live_fallback"):
                _job, generation_input, _result, items = fixture(
                    Path(temporary_directory)
                )
            generator = OfflineGenerationWorker(backend_factory=Mock())
            first = generator.inspect(generation_input)
            generator.refresh_progress(generation_input)
            before = generator.inspect_progress(generation_input)
            self.assertEqual(
                (before.generated, before.failed, before.other_terminal), (1, 1, 0)
            )

            plan_root = Path(temporary_directory) / "plan"
            plan_root.mkdir()
            _input, _result, voice_plan = inputs(plan_root)
            plan = plan_automatic_recovery(generation_input, voice_plan, first)
            stale = replace(plan.live_fallbacks[0], source_result_sha256="0" * 64)
            with self.assertRaisesRegex(OfflineRecoveryError, "no longer matches"):
                _terminalize_exhausted_failures(
                    generation_input, first, (stale,), None, generator=generator
                )
            result = _terminalize_exhausted_failures(
                generation_input,
                first,
                plan.live_fallbacks,
                None,
                generator=generator,
            )

            progress = generator.inspect_progress(generation_input)
            self.assertEqual(
                (progress.generated, progress.failed, progress.other_terminal),
                (1, 0, 1),
            )
            self.assertEqual(progress.ready_line_ids, (items[0]["line_id"],))
            self.assertEqual(result, generator.inspect(generation_input))
            state = generation_state.load_generation_state(
                result.state, generation_input.queue
            )
            self.assertEqual(
                state["items"][items[1]["queue_id"]]["status"], "live_fallback"
            )

    def test_recovery_order_ignores_queue_replacement_after_capture(self):
        with TemporaryDirectory() as directory:
            _job, generation_input, _result, items = fixture(Path(directory))
            generation_input = replace(
                generation_input, narrator_fallback_roles=("Narrator",)
            )
            recovery_root = Path(directory) / "recovery-fixture"
            recovery_root.mkdir()
            _unused, _unused_result, voice_plan = inputs(recovery_root)
            original_read = generation_state.read_regular_bytes
            replaced = []

            def read_then_replace(path):
                payload = original_read(path)
                if path == generation_input.queue:
                    replaced.append(path)
                    write_voice_generation_queue(
                        path,
                        {"game": "Synthetic Game", "language": "en"},
                        [
                            {
                                **items[0],
                                "speaker": "Other",
                                "voice_character": "Other",
                            },
                            items[1],
                        ],
                    )
                return payload

            with patch.object(
                generation_state, "read_regular_bytes", read_then_replace
            ):
                queue_ids, _index, _lengths = _ordered_generation_queue_ids(
                    generation_input,
                    replace(voice_plan, synthesis_backend="fish-s2-pro"),
                )

            self.assertEqual(replaced, [generation_input.queue])
            self.assertNotEqual(
                sha256_file(generation_input.queue), generation_input.queue_sha256
            )
            self.assertEqual(queue_ids, tuple(item["queue_id"] for item in items))
            self.assertEqual(
                _lengths,
                {item["queue_id"]: len(item["text"]) for item in items},
            )

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_recovery_plan_queue_capture_refuses_fifo_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _job, generation_input, result, _items = fixture(root)
            recovery_root = root / "recovery-fixture"
            recovery_root.mkdir()
            _unused, _unused_result, voice_plan = inputs(recovery_root)
            queue = generation_input.queue
            queue.chmod(0o444)
            mode = stat.S_IMODE(queue.stat().st_mode)
            before_paths = set(root.rglob("*"))
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            expected = plan_automatic_recovery(generation_input, voice_plan, result)
            original_read = generation_state.read_regular_bytes
            refused = []

            def refuse_at_capture(path):
                self.assertEqual(path, queue)
                gate: RegularFileGate = {"path": queue, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original_read(path)
                refused.append(caught.exception)
                raise caught.exception

            with (
                patch.object(generation_state, "read_regular_bytes", refuse_at_capture),
                self.assertRaisesRegex(
                    OfflineRecoveryError,
                    "Unable to inspect offline generation failures",
                ) as caught,
            ):
                plan_automatic_recovery(generation_input, voice_plan, result)

            self.assertEqual(len(refused), 1)
            self.assertIsInstance(caught.exception.__cause__, BulkGenerationError)
            self.assertIs(caught.exception.__cause__.__cause__, refused[0])
            self.assertEqual(str(caught.exception.__cause__), str(refused[0]))
            self.assertEqual(stat.S_IMODE(queue.stat().st_mode), mode)
            self.assertEqual(set(root.rglob("*")), before_paths)
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )
            self.assertEqual(
                plan_automatic_recovery(generation_input, voice_plan, result), expected
            )
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )
            self.assertEqual(set(root.rglob("*")), before_paths)

    def test_recovery_rejects_a_changed_voice_manifest_before_loading_the_queue(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, _result, voice_plan = inputs(Path(temporary_directory))
            manifest = generation_input.voice_manifest
            manifest.write_text("original voices", encoding="utf-8")
            generation_input = replace(
                generation_input,
                queue_sha256=sha256_file(generation_input.queue),
                voice_manifest_sha256=sha256_file(manifest),
            )
            manifest.write_text("changed voices", encoding="utf-8")

            with self.assertRaisesRegex(OfflineRecoveryError, "voice manifest changed"):
                _ordered_generation_queue_ids(generation_input, voice_plan)

    def test_groups_only_safe_actions_and_defers_ambiguous_work(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, result, _voice_plan = inputs(Path(temporary_directory))
            document = {
                "state_sha256": "1" * 64,
                "queue_sha256": "2" * 64,
                "failure_count": 4,
                "records": [
                    {
                        "queue_id": "d",
                        "action": "reference_comparison",
                        "source_result_sha256": "f" * 64,
                        "provider": "moss-tts",
                        "failure_kind": "speech_silence",
                    },
                    {
                        "queue_id": "b",
                        "action": "edge_silence_trim",
                        "source_result_sha256": "f" * 64,
                        "provider": "moss-tts",
                        "failure_kind": "speech_silence",
                    },
                    {
                        "queue_id": "c",
                        "action": "bounded_seed_retry",
                        "source_result_sha256": "f" * 64,
                        "provider": "moss-tts",
                        "failure_kind": "missed_eos_audio_limit",
                    },
                    {
                        "queue_id": "a",
                        "action": "edge_silence_trim",
                        "source_result_sha256": "f" * 64,
                        "provider": "moss-tts",
                        "failure_kind": "speech_silence",
                    },
                ],
            }

            with patch(
                "vntts.pregeneration.jobs.recovery.generation_failure_repair_plan",
                return_value=document,
            ):
                plan = plan_automatic_recovery(generation_input, _voice_plan, result)

        self.assertEqual(
            plan.automatic_batches,
            (
                OfflineRecoveryBatch("edge_silence_trim", ("a", "b")),
                OfflineRecoveryBatch("bounded_seed_retry", ("c",)),
            ),
        )
        self.assertEqual(plan.deferred_action_counts, (("reference_comparison", 1),))
        self.assertEqual(
            plan.deferred_batches,
            (OfflineRecoveryBatch("reference_comparison", ("d",)),),
        )
        self.assertEqual(tuple(d.queue_id for d in plan.live_fallbacks), ("d",))

    def test_unknown_actions_and_providerless_failures_remain_deferred(self):
        with TemporaryDirectory() as directory:
            generation_input, result, voice_plan = inputs(Path(directory))
            document = {
                "state_sha256": "1" * 64,
                "queue_sha256": "2" * 64,
                "failure_count": 3,
                "records": [
                    {
                        "queue_id": "a",
                        "action": "reference_comparison",
                        "source_result_sha256": "f" * 64,
                        "provider": None,
                        "failure_kind": "speech_silence",
                    },
                    {
                        "queue_id": "b",
                        "action": "future_action",
                        "source_result_sha256": "f" * 64,
                        "provider": "moss-tts",
                        "failure_kind": "backend_error",
                    },
                    {
                        "queue_id": "c",
                        "action": "safe_resume",
                        "source_result_sha256": "f" * 64,
                        "provider": None,
                        "failure_kind": "cancelled",
                    },
                ],
            }
            with patch(
                "vntts.pregeneration.jobs.recovery.generation_failure_repair_plan",
                return_value=document,
            ):
                plan = plan_automatic_recovery(generation_input, voice_plan, result)
        self.assertEqual(
            plan.automatic_batches, (OfflineRecoveryBatch("safe_resume", ("c",)),)
        )
        self.assertEqual(
            plan.deferred_action_counts,
            (("future_action", 1), ("reference_comparison", 1)),
        )
        self.assertEqual(
            plan.deferred_batches,
            (
                OfflineRecoveryBatch("future_action", ("b",)),
                OfflineRecoveryBatch("reference_comparison", ("a",)),
            ),
        )
        self.assertEqual(tuple(d.queue_id for d in plan.live_fallbacks), ())

    def test_pocket_runs_safe_repairs_before_deferring_real_failures(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, result, voice_plan = inputs(Path(temporary_directory))
            voice_plan = replace(
                voice_plan,
                synthesis_backend="pocket-tts",
                synthesis_model="pocket-tts",
            )
            document = {
                "state_sha256": "1" * 64,
                "queue_sha256": "2" * 64,
                "failure_count": 5,
                "records": [
                    {
                        "queue_id": "b",
                        "action": "bounded_seed_retry",
                        "source_result_sha256": "f" * 64,
                        "provider": "pocket-tts",
                        "failure_kind": "missed_eos_audio_limit",
                    },
                    {
                        "queue_id": "c",
                        "action": "offline_fallback_backend",
                        "source_result_sha256": "f" * 64,
                        "provider": "pocket-tts",
                        "failure_kind": "missed_eos_audio_limit",
                    },
                    {
                        "queue_id": "a",
                        "action": "safe_resume",
                        "source_result_sha256": "f" * 64,
                        "provider": "pocket-tts",
                        "failure_kind": "cancelled",
                    },
                    {
                        "queue_id": "d",
                        "action": "sentence_boundary_segmentation",
                        "source_result_sha256": "f" * 64,
                        "provider": "pocket-tts",
                        "failure_kind": "speech_silence",
                    },
                    {
                        "queue_id": "e",
                        "action": "edge_silence_trim",
                        "source_result_sha256": "f" * 64,
                        "provider": "pocket-tts",
                        "failure_kind": "speech_silence",
                    },
                ],
            }

            with patch(
                "vntts.pregeneration.jobs.recovery.generation_failure_repair_plan",
                return_value=document,
            ):
                plan = plan_automatic_recovery(generation_input, voice_plan, result)

        self.assertEqual(
            plan.automatic_batches,
            (
                OfflineRecoveryBatch("safe_resume", ("a",)),
                OfflineRecoveryBatch("sentence_boundary_segmentation", ("d",)),
                OfflineRecoveryBatch("edge_silence_trim", ("e",)),
            ),
        )
        self.assertEqual(
            plan.deferred_action_counts,
            (("bounded_seed_retry", 1), ("offline_fallback_backend", 1)),
        )
        self.assertEqual(tuple(d.queue_id for d in plan.live_fallbacks), ("b", "c"))


class OfflineRecoveryWorkerTest(unittest.TestCase):
    def test_wide_fish_groups_require_similar_lengths_within_36_items(self):
        pending = [str(n) for n in range(1, 37)]
        lengths = dict.fromkeys(pending, 100)
        lengths.update(
            first=40,
            **{
                "1": 44,
                "3": 30,
                "5": 29,
                "7": 49,
                "20": 45,
                "31": 48,
                "35": 40,
                "36": 40,
            },
        )
        self.assertEqual(
            _fish_generation_batch("first", pending, {}, set(), lengths, 6),
            ("first", "1", "7", "20", "31", "35"),
        )
        for statuses, projections in (({"31": "failed"}, set()), ({}, {"31"})):
            self.assertEqual(
                _fish_generation_batch(
                    "first", pending, statuses, projections, lengths, 6
                ),
                ("first", "1", "3", "7", "20"),
            )
        lengths["first"] = 100
        self.assertEqual(
            _fish_generation_batch("first", pending, {}, set(), lengths, 6),
            ("first", "2", "4"),
        )

    def test_medium_fish_groups_respect_both_length_limits_and_capacity(self):
        # A nearby line above the wide limit must not displace a shorter match.
        lengths = dict(a=80, b=81, c=60, d=59, e=76, f=78, g=79, h=80)
        for pending, expected in (
            ("bcdef", "acef"),
            ("bcdefg", "acefg"),
            ("bcdefgh", "acefgh"),
        ):
            with self.subTest(pending=pending):
                self.assertEqual(
                    _fish_generation_batch("a", pending, {}, set(), lengths, 6),
                    tuple(expected),
                )
        self.assertEqual(
            _fish_generation_batch("b", "acdefgh", {}, set(), lengths, 6),
            ("b", "a", "h"),
        )
        self.assertEqual(
            _fish_generation_batch("a", "bcdefgh", {}, set(), lengths, 3),
            ("a", "b", "h"),
        )

    def test_first_pending_fish_group_stays_small_then_prefetch_matches_wide_group(
        self,
    ):
        with TemporaryDirectory() as directory:
            generation_input, current, plan = inputs(Path(directory))
            plan = replace(plan, synthesis_backend="fish-s2-pro")
            current = replace(current, failed=0)
            generator = Mock(spec=OfflineGenerationWorker)
            generator.generation_batch_size = 6
            generator.prefetched_fish_queue_ids = ()
            generator.inspect.return_value = current
            generator.generate.return_value = current
            worker = OfflineRecoveryWorker(generator)
            ids = tuple("abcdefghij")
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(ids, {}, dict.fromkeys(ids, 80)),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                    return_value={"a": "approved"},
                ),
                patch.object(
                    worker,
                    "recover",
                    return_value=OfflineRecoveryResult(current, 0, 0, 0, ()),
                ),
            ):
                worker.generate_and_recover(generation_input, plan)
            groups = [
                call.kwargs["queue_ids"] for call in generator.generate.call_args_list
            ]
            self.assertEqual(groups, [tuple("bcd"), tuple("efghij")])
            generator.plan_fish_prefetch.assert_called_once()
            self.assertEqual(generator.plan_fish_prefetch.call_args.args[0], groups[1])

    def _fish_session(self, directory, items, renderer):
        source, _, plan = inputs(Path(directory))
        write_queue(source.queue, items)
        source.voice_manifest.write_text(
            '{"version": 2, "voices": []}', encoding="utf-8"
        )
        source = replace(
            source,
            queue_sha256=sha256_file(source.queue),
            voice_manifest_sha256=sha256_file(source.voice_manifest),
            queue_items=len(items),
            ready_items=len(items),
            narrator_fallback_roles=("Hero",),
        )
        renderer.name = "fish-s2-pro"

        class BatchGenerator(OfflineGenerationWorker):
            def _generate(self, source, _plan, cancel, *, queue_ids):
                session = self._backend_session
                run_bulk_generation(
                    source.queue,
                    source.output_directory,
                    renderer,
                    provider=renderer.name,
                    model=renderer.model_name,
                    include_queue_ids=queue_ids,
                    batch_render=self.generation_batch_size > 1,
                    fish_prefetch=session.fish_prefetch,
                    transcribe_fish_batch=session.transcribe_fish_batch,
                    approve_validated_audio=True,
                    cancellation=cancel,
                )
                return self.inspect(source)

        generator = BatchGenerator(backend_factory=Mock(), retain_isolated_backend=True)
        return (
            OfflineRecoveryWorker(generator),
            source,
            replace(plan, synthesis_backend=renderer.name),
        )

    @patch.dict(
        os.environ, {FISH_SCALAR_PREFETCH: "1", "VNTTS_FISH_GGUF_BATCH_SIZE": "1"}
    )
    def test_single_line_fish_keeps_the_rendered_line_across_a_seek_and_retry(self):
        with TemporaryDirectory() as directory:
            items = [queue_item(name) for name in "abc"]
            a, b, c = items
            renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            renderer.model_name = MODEL_GGUF_IDENTITY
            worker, source, plan = self._fish_session(directory, items, renderer)
            plan = replace(plan, synthesis_model=renderer.model_name)
            rendered = Event()
            publications = []

            def render(request):
                if request.text == b["text"]:
                    rendered.set()

            def verify(_wav):
                if not publications:
                    self.assertTrue(rendered.wait(5))
                    worker.prioritize_line(c["line_id"], c["text_sha256"])
                state = generation_state.load_generation_state(
                    runtime_generation_state_path(source), source.queue
                )
                publications.append(
                    {
                        key
                        for key, row in state["items"].items()
                        if row["status"] == "approved"
                    }
                )
                if len(publications) == 1:
                    return "Completely unrelated words"
                return "Exact text"

            renderer.inspect_state = render
            with patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr",
                return_value=verify,
            ):
                result = worker.generate_and_recover(source, plan)
            self.assertEqual(result.generation.generated, len(items))
            self.assertEqual(
                [(r.text, r.seed) for r in renderer.requests],
                [(a["text"], 0), (b["text"], 0), (a["text"], 1), (c["text"], 0)],
            )
            self.assertEqual(
                publications,
                [set(), set(), {a["queue_id"]}, {a["queue_id"], c["queue_id"]}],
            )

    def test_fish_opening_prefetch_survives_reading_the_current_then_next_line(self):
        with TemporaryDirectory() as directory:
            names = "abcdefghijklmnopqr"
            # The last six lines match the length of d better than e and f do.
            sizes = [10] * 3 + [40, 35, 44] + [75] * 6 + [40] * 6
            items = [
                queue_item(key, text="Line " + key * size)
                for key, size in zip(names, sizes, strict=True)
            ]
            renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            worker, generation_input, plan = self._fish_session(
                directory, items, renderer
            )
            rendered = []
            render_threads = []
            owner = get_ident()

            def render_batch(requests):
                rendered.append("".join(req.text[-1] for req in requests))
                render_threads.append(get_ident())
                # Reading waits for a, then requests d during the prefetch.
                if len(rendered) <= 2:
                    item = items[0 if len(rendered) == 1 else 3]
                    worker.prioritize_line(item["line_id"], item["text_sha256"])
                return [renderer.render(req).collect() for req in requests]

            renderer.render_batch = render_batch
            with (
                patch(
                    "vntts.pregeneration.jobs.generation.fish_batch_capacity",
                    return_value=6,
                ),
                patch(
                    "vntts.authoring.bulk_generation.fish_batch_capacity",
                    return_value=6,
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._load_fish_asr",
                    return_value=lambda _: "Line",
                ),
            ):
                result = worker.generate_and_recover(generation_input, plan)
            self.assertEqual(result.generation.generated, len(items))
            self.assertEqual(rendered, ["abc", "def", "ghijkl", "mnopqr"])
            self.assertNotEqual(render_threads[1], owner)
            self.assertEqual(len(renderer.requests), len(items))

    @patch("vntts.pregeneration.jobs.generation.fish_batch_capacity", return_value=3)
    def test_fish_publishes_staged_audio_before_retrying_failed_lanes(self, _capacity):
        for requested, failed, ready_at_retry in (
            ("d", "b", "acdef"),
            ("b", "b", "ac"),
            ("d", "bd", "acef"),
            ("g", "b", "acg"),
        ):
            with (
                self.subTest(requested=requested, failed=failed),
                TemporaryDirectory() as directory,
            ):
                items = [queue_item(name) for name in "abcdefghi"]
                renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
                worker, source, plan = self._fish_session(directory, items, renderer)
                snapshots = []

                def render_batch(requests):
                    if requests[0].text == items[3]["text"]:
                        item = items[ord(requested) - ord("a")]
                        worker.prioritize_line(item["line_id"], item["text_sha256"])
                    results = []
                    for request in requests:
                        result = renderer.render(request).collect()
                        if request.text[-2] in failed:
                            result = replace(
                                result, completion=SynthesisCompletion.LIMITED
                            )
                        results.append(result)
                    return results

                def synthesis_key(request):
                    if request.seed:
                        state = generation_state.load_generation_state(
                            runtime_generation_state_path(source), source.queue
                        )
                        approved = sorted(
                            value["line_id"][-1]
                            for value in state["items"].values()
                            if value["status"] == "approved"
                        )
                        snapshots.append(
                            ("".join(approved), state["active"]["attempt"])
                        )
                    return None

                renderer.synthesis_key = synthesis_key
                renderer.render_batch = Mock(side_effect=render_batch)
                check = Mock(return_value="Exact text")
                with patch(
                    "vntts.pregeneration.jobs.generation._load_fish_asr",
                    return_value=check,
                ):
                    result = worker.generate_and_recover(source, plan)

                self.assertEqual(snapshots[0], (ready_at_retry, 2))
                self.assertEqual(
                    [r.text[-2] for r in renderer.requests if r.seed],
                    sorted(failed, key=lambda name: name != requested),
                )
                self.assertEqual(renderer.render_batch.call_count, 3)
                # The urgent standalone line needs the same check as the batch.
                self.assertEqual(check.call_count, len(items))
                self.assertEqual(result.generation.generated, len(items))
                self.assertEqual(result.remaining_failed, 0)
                before = len(renderer.requests)
                worker.generate_and_recover(source, plan)
                self.assertEqual(len(renderer.requests), before)

    def test_fish_retries_only_transient_errors_and_logs_safe_line_identity(self):
        with TemporaryDirectory() as directory:
            items = [queue_item(name) for name in ("bad", "good")]
            message = "Private reference exceeds input limit"
            renderer = SyntheticRenderer(
                [TTSInputError(message), TTSSynthesisError(message)],
                diagnostics_backend="fish-s2-pro",
            )
            renderer.model_name = MODEL_GGUF_IDENTITY
            worker, source, plan = self._fish_session(directory, items, renderer)
            plan = replace(plan, synthesis_model=renderer.model_name)
            log = PerformanceLog()
            with (
                patch("vntts.support.performance_log", log),
                patch(
                    "vntts.pregeneration.jobs.generation._load_fish_asr",
                    return_value=lambda _: items[1]["text"],
                ),
            ):
                result = worker.generate_and_recover(source, plan)
                worker.generate_and_recover(source, plan)
            self.assertEqual(
                [(r.text, r.seed) for r in renderer.requests],
                [(items[0]["text"], 0), (items[1]["text"], 0), (items[1]["text"], 1)],
            )
            self.assertEqual(result.attempted_actions, 0)
            self.assertEqual(result.live_fallbacks, 1)
            self.assertEqual(result.generation.generated, 1)
            state = generation_state.load_generation_state(
                result.generation.state, source.queue
            )
            rejected = state["items"][items[0]["queue_id"]]
            self.assertEqual(rejected["attempts"], 1)
            self.assertEqual(rejected["failure"]["error_type"], "TTSInputError")
            self.assertEqual(rejected["status"], "live_fallback")
            failures = [
                event
                for event in log.report()["events"]
                if event["operation"] == "fish-gguf-line-failure"
            ]
            self.assertEqual(
                [e["error_type"] for e in failures],
                ["TTSInputError", "TTSSynthesisError"],
            )
            for event, item in zip(failures, items, strict=True):
                self.assertEqual(event["line_id"], item["line_id"])
                self.assertEqual(event["speaker"], item["speaker"])
                self.assertEqual(
                    event["queue_id_sha256"],
                    hashlib.sha256(item["queue_id"].encode()).hexdigest(),
                )
                self.assertNotIn(item["text"], str(event))
                self.assertNotIn(message, str(event))

    def test_fish_seek_retries_unrelated_speech_before_approving_a_single_line(self):
        with TemporaryDirectory() as directory:
            items = [queue_item(name) for name in "abcd"]
            renderer = SyntheticRenderer(diagnostics_backend="fish-s2-pro")
            renderer.render_batch = Mock(
                side_effect=lambda requests: [
                    renderer.render(req).collect() for req in requests
                ]
            )
            worker, source, plan = self._fish_session(directory, items, renderer)
            urgent = items[-1]
            worker.prioritize_line(urgent["line_id"], urgent["text_sha256"])
            urgent_id = urgent["queue_id"]
            transcripts = iter(
                ["Wrong speech", urgent["text"], *(item["text"] for item in items[:-1])]
            )
            checks = []

            def check(_wav):
                # Another line can render during transcription. Only validated
                # audio may become available to the reader.
                state = generation_state.load_generation_state(
                    runtime_generation_state_path(source), source.queue
                )
                status = state["items"].get(urgent_id, {}).get("status")
                checks.append((state["active"]["queue_id"], status))
                return next(transcripts)

            with patch(
                "vntts.pregeneration.jobs.generation._load_fish_asr", return_value=check
            ):
                result = worker.generate_and_recover(source, plan)

            self.assertEqual(renderer.requests[0].text, urgent["text"])
            self.assertEqual(
                [r.seed for r in renderer.requests if r.text == urgent["text"]],
                [0, 1],
            )
            self.assertEqual(
                checks,
                [
                    (urgent_id, None),
                    (urgent_id, "failed"),
                    *((item["queue_id"], "approved") for item in items[:-1]),
                ],
            )
            self.assertEqual(result.generation.generated, len(items))
            self.assertEqual(result.remaining_failed, 0)

    def test_stopped_fish_session_resumes_only_the_unfinished_retry(self):
        with TemporaryDirectory() as directory:
            items = [queue_item(name) for name in "abcdef"]
            renderer = SyntheticRenderer(
                [SynthesisCompletion.COMPLETE, SynthesisCompletion.LIMITED],
                diagnostics_backend="fish-s2-pro",
            )
            worker, source, plan = self._fish_session(directory, items, renderer)
            renderer.render_batch = lambda requests: [
                renderer.render(request).collect() for request in requests
            ]
            real_generate = worker.generator.generate

            def stop_before_retry(*args, queue_ids):
                if queue_ids == (items[1]["queue_id"],):
                    raise OfflineGenerationCancelled("Stopped before retry")
                return real_generate(*args, queue_ids=queue_ids)

            with (
                patch(
                    "vntts.pregeneration.jobs.generation.fish_batch_capacity",
                    return_value=3,
                ),
                patch(
                    "vntts.pregeneration.jobs.generation._load_fish_asr",
                    return_value=lambda _: "Exact text",
                ),
            ):
                with (
                    patch.object(
                        worker.generator, "generate", side_effect=stop_before_retry
                    ),
                    self.assertRaises(OfflineGenerationCancelled),
                ):
                    worker.generate_and_recover(source, plan)
                state = generation_state.load_generation_state(
                    runtime_generation_state_path(source), source.queue
                )
                self.assertIsNone(state.get("active"))
                failed = state["items"][items[1]["queue_id"]]
                self.assertTrue(failed["fish_retry_pending"])
                self.assertEqual(failed["attempts"], 1)
                pending = worker.generator.inspect(source)
                self.assertEqual(pending.failed, 1)
                self.assertEqual(pending.recovery_queue_ids, {items[1]["queue_id"]})
                self.assertEqual(
                    plan_automatic_recovery(
                        source, plan, pending, queue_id=items[1]["queue_id"]
                    ),
                    plan_automatic_recovery(source, plan, pending),
                )
                self.assertEqual(len(renderer.requests), 6)
                result = worker.generate_and_recover(source, plan)
                self.assertEqual(result.generation.generated, 6)
                self.assertEqual(result.attempted_actions, 0)
                self.assertEqual(len(renderer.requests), 7)
                self.assertEqual(renderer.requests[-1].seed, 1)
                self.assertEqual(renderer.requests[-1].text, items[1]["text"])

    def test_fish_opening_only_reaches_past_its_end_to_fill_a_base_batch(self):
        lengths = dict.fromkeys("klmnopqrst", 40)
        opening = frozenset("abcdefghijkl")
        for capacity in (3, 6):
            for statuses, projections, expected in (
                ({}, set(), "klm"),
                ({"m": "approved"}, set(), "kl"),
                ({}, {"m"}, "kl"),
            ):
                with self.subTest(capacity=capacity, expected=expected):
                    self.assertEqual(
                        _fish_generation_batch(
                            "k",
                            "lmnopqrst",
                            statuses,
                            projections,
                            lengths,
                            capacity,
                            opening=opening,
                        ),
                        tuple(expected),
                    )

    def _fish_reading_groups(self, lengths, finished, advance, *, projections=()):
        with TemporaryDirectory() as directory:
            source, current, plan = inputs(Path(directory))
            source = replace(source, audio_event_projection_queue_ids=projections)
            plan = replace(plan, synthesis_backend="fish-s2-pro")
            current = replace(current, failed=0)
            ids = tuple(lengths)
            identities = {(key, "hash"): key for key in ids}
            generator = Mock(spec=OfflineGenerationWorker)
            generator.generation_batch_size = 6
            generator.prefetched_fish_queue_ids = ()
            generator.inspect.return_value = current
            worker = OfflineRecoveryWorker(generator)
            groups = []

            def generate(*_args, queue_ids):
                groups.append(queue_ids)
                advance(len(groups), worker, generator)
                return current

            advance(0, worker, generator)
            generator.generate.side_effect = generate
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(ids, identities, lengths),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                    return_value=dict.fromkeys(finished, "approved"),
                ),
                patch.object(
                    worker,
                    "recover",
                    return_value=OfflineRecoveryResult(current, 0, 0, 0, ()),
                ),
            ):
                worker.generate_and_recover(source, plan)
            self.assertCountEqual(
                [key for group in groups for key in group],
                [key for key in ids if key not in finished],
            )
            return groups

    def test_reading_window_slides_only_when_pending_work_is_behind(self):
        ids = tuple(str(i) for i in range(90))
        lengths = dict.fromkeys(ids, 40)
        lengths["13"] = 48

        def advance(step, worker, _generator):
            if step < 3:
                worker.observe_reading_line(("11", "20", "54")[step], "hash")

        groups = self._fish_reading_groups(lengths, ids[:12] + ids[20:54], advance)
        # Keep length matching while ahead. A seek exposes only the last
        # two pending lines in the window until the reader advances again.
        self.assertEqual(groups[:3], [("12", "14", "15"), ids[54:56], ids[56:62]])
        self.assertEqual(groups[-1][0], "13")

    def test_reader_seek_preserves_completed_prefetch_and_stop_resumes_backlog(self):
        ids = tuple(str(i) for i in range(60))

        def advance(step, worker, generator):
            if step == 0:
                worker.observe_reading_line("25", "old-hash")
            elif step == 1:
                # The reader seeks to an already published line.
                worker.observe_reading_line("25", "hash")
            elif step in (2, 3):
                ready = generator.plan_fish_prefetch.call_args.args[0]
                generator.prefetched_fish_queue_ids = ready
                if step == 2:
                    worker.observe_reading_line("44", "hash")
                else:
                    # An explicit request inside the next group takes precedence.
                    worker.prioritize_line("45", "hash")
            elif step == 4:
                worker.prioritize_line("55", "hash")
                worker.clear_reading_position()

        groups = self._fish_reading_groups(
            dict.fromkeys(ids, 40), (*ids[:12], "25"), advance, projections=("38",)
        )
        self.assertEqual(
            groups[:5],
            [ids[12:15], ids[26:32], ids[32:38], ("45",), ids[15:21]],
        )
        self.assertIn(("38",), groups)

    def test_fish_batches_match_lengths_within_window_and_preserve_source_order(self):
        pending = {str(index): None for index in range(1, 14)}
        lengths = {queue_id: 100 for queue_id in pending}
        lengths.update({"first": 10, "2": 12, "4": 10, "12": 10})
        batch = _fish_generation_batch("first", pending, {}, set(), lengths, 3)
        self.assertEqual(batch, ("first", "2", "4"))
        self.assertEqual(tuple(pending), tuple(str(index) for index in range(1, 14)))
        for statuses, projections in (({"2": "failed"}, set()), ({}, {"2"})):
            with self.subTest(statuses=statuses, projections=projections):
                self.assertEqual(
                    _fish_generation_batch(
                        "first", pending, statuses, projections, lengths, 3
                    ),
                    ("first", "1"),
                )

    def test_fish_batch_prefetch_peeks_without_consuming_priority_or_pending_lines(
        self,
    ):
        for priority, cancel in ((False, False), (True, False), (False, True)):
            with (
                self.subTest(priority=priority, cancel=cancel),
                TemporaryDirectory() as directory,
            ):
                generation_input, current, voice_plan = inputs(Path(directory))
                voice_plan = replace(voice_plan, synthesis_backend="fish-s2-pro")
                current = replace(current, failed=0)
                cancellation = Event()
                events = []

                class BatchGenerator(OfflineGenerationWorker):
                    @property
                    def generation_batch_size(self):
                        return 3

                    def generation_session(self, *_args):
                        return nullcontext()

                    def recover_unavailable_audio(self, *_args):
                        pass

                    def inspect(self, *_args):
                        raise OfflineGenerationError("No saved state")

                    def plan_fish_prefetch(self, queue_ids, priority_pending):
                        self.priority_pending = priority_pending
                        events.append(("prefetch", queue_ids))

                    def generate(
                        self, _input, _plan, cancel_event=None, *, queue_ids=None
                    ):
                        self_outer.assertIs(cancel_event, cancellation)
                        events.append(("generate", queue_ids))
                        if queue_ids == ("a", "c", "e"):
                            if priority:
                                worker.prioritize_line("priority", "hash")
                            self_outer.assertEqual(self.priority_pending(), priority)
                            if cancel:
                                cancellation.set()
                                raise OfflineGenerationCancelled("Cancelled")
                        return current

                self_outer = self
                generator = BatchGenerator()
                worker = OfflineRecoveryWorker(generator)
                with (
                    patch(
                        "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                        return_value=(
                            tuple("abcdefgh"),
                            {("priority", "hash"): "g"},
                            dict(
                                zip(
                                    "abcdefgh",
                                    (10, 100, 11, 101, 12, 102, 13, 103),
                                    strict=True,
                                )
                            ),
                        ),
                    ),
                    patch.object(
                        worker,
                        "recover",
                        return_value=OfflineRecoveryResult(current, 0, 0, 0, ()),
                    ),
                ):
                    if cancel:
                        with self.assertRaises(OfflineGenerationCancelled):
                            worker.generate_and_recover(
                                generation_input, voice_plan, cancellation
                            )
                    else:
                        worker.generate_and_recover(
                            generation_input, voice_plan, cancellation
                        )
                expected = [
                    ("prefetch", ("b", "d", "f")),
                    ("generate", ("a", "c", "e")),
                ]
                if not cancel:
                    if priority:
                        expected.append(("generate", ("g",)))
                    else:
                        expected.append(("prefetch", ("g", "h")))
                    expected.extend(
                        [
                            ("generate", ("b", "d", "f")),
                            ("generate", ("h",) if priority else ("g", "h")),
                        ]
                    )
                self.assertEqual(events, expected)

    def test_terminal_silence_falls_back_and_generation_continues_for_any_engine(self):
        for provider in ("qwen-tts", "future-tts"):
            with self.subTest(provider=provider), TemporaryDirectory() as directory:
                root = Path(directory)
                _job, generation_input, saved, items = fixture(root)
                generation_input = replace(
                    generation_input, narrator_fallback_roles=("Narrator",)
                )
                failed_id, next_id = (item["queue_id"] for item in items)
                state = generation_state.load_generation_state(
                    saved.state, generation_input.queue
                )
                error = SpeechSilenceValidationError(
                    SpeechQuality(
                        silence_ratio=0.7,
                        leading_silence_seconds=0.0,
                        trailing_silence_seconds=0.0,
                        longest_internal_silence_seconds=2.0,
                    ),
                    ("internal silence exceeded the limit",),
                )
                failure = {
                    "status": "failed",
                    "line_id": items[0]["line_id"],
                    "text_sha256": items[0]["text_sha256"],
                    "speaker": "Narrator",
                    "requested_voice_character": "Narrator",
                    "voice_character": "Narrator",
                    "attempts": 3,
                    "attempts_by_provider": {provider: 3},
                    "seed": 0,
                    "seed_applied": True,
                    "provider": provider,
                    "model": "fixture-model",
                    "generation_profile": "default",
                    "synthesis_provenance_sha256": "e" * 64,
                    "last_error": str(error),
                    "failure": failure_record(error, text=items[0]["text"]),
                }
                state["items"] = {failed_id: failure}
                replace_generation_state(saved.state, state)
                plan_root = root / "plan"
                plan_root.mkdir()
                _unused, _unused_result, voice_plan = inputs(plan_root)
                voice_plan = replace(voice_plan, synthesis_backend="pocket-tts")
                generator = InProcessPocketGenerator()

                plan = plan_automatic_recovery(
                    generation_input, voice_plan, generator.inspect(generation_input)
                )
                self.assertEqual(plan.automatic_batches, ())
                self.assertEqual(
                    tuple(d.queue_id for d in plan.live_fallbacks), (failed_id,)
                )
                self.assertEqual(
                    plan.deferred_action_counts, (("reference_comparison", 1),)
                )

                result = OfflineRecoveryWorker(generator).generate_and_recover(
                    generation_input, voice_plan
                )

                persisted = generation_state.load_generation_state(
                    result.generation.state, generation_input.queue
                )["items"]
                fallback = persisted[failed_id]
                self.assertEqual(fallback["status"], "live_fallback")
                self.assertEqual(fallback["provider"], provider)
                self.assertEqual(fallback["failure"], failure["failure"])
                decision = fallback["live_fallback"]
                self.assertEqual(decision["reason"], "automatic_recovery_exhausted")
                self.assertEqual(decision["provider"], "pocket-tts")
                self.assertEqual(decision["evidence"]["base_result"], failure)
                self.assertEqual(persisted[next_id]["status"], "approved")
                self.assertEqual(generator.calls, 1)
                self.assertEqual(result.live_fallbacks, 1)
                self.assertEqual(result.remaining_failed, 0)
                self.assertEqual(result.generation.failed, 0)
                self.assertEqual(result.remaining_action_counts, ())
                library = GeneratedAudioLibrary.load_optional(result.generation.state)
                self.assertIsNotNone(library)
                self.assertIsNotNone(
                    library.find_live_fallback(
                        items[0]["line_id"], items[0]["text_sha256"]
                    )
                )
                self.assertIsNotNone(
                    library.find(items[1]["line_id"], items[1]["text_sha256"])
                )

    def test_successful_partial_generation_trusts_result_without_reopening_state(self):
        with TemporaryDirectory() as directory:
            generation_input, base, voice_plan = inputs(Path(directory))
            completed_line = replace(base, generated=1, failed=0)
            planner = Mock(side_effect=AssertionError("No repair is needed"))
            worker = OfflineRecoveryWorker(planner=planner)
            with patch(
                "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                side_effect=AssertionError(
                    "Successful results must not audit prior audio"
                ),
            ) as statuses:
                result = worker.recover(generation_input, voice_plan, completed_line)

        self.assertIs(result.generation, completed_line)
        statuses.assert_not_called()

    def test_only_the_failed_peer_needs_a_snapshot_and_fallback_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("tests.pregeneration.job_fixtures.authorize_live_fallback"):
                _, source, _, items = fixture(root)
            (root / "plan").mkdir()
            _, _, plan = inputs(root / "plan")
            ready, failed = (item["queue_id"] for item in items)
            committed = OfflineGenerationWorker().inspect(source)
            self.assertEqual(committed.recovery_queue_ids, {failed})
            generator = Mock()
            generator.generate.return_value = committed
            terminalize = Mock(
                return_value=replace(
                    committed,
                    failed=0,
                    other_terminal=1,
                    recovery_queue_ids=frozenset(),
                )
            )
            worker = OfflineRecoveryWorker(generator, terminalizer=terminalize)
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=((ready, failed), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._resume_generation",
                    return_value=(committed, {failed: "failed"}),
                ),
                patch.object(
                    generation_database,
                    "snapshot_file",
                    wraps=generation_database.snapshot_file,
                ) as capture,
            ):
                result = worker.generate_and_recover(source, plan)
                capture.assert_called_once_with(committed.state.resolve())
            self.assertEqual(terminalize.call_args.args[2][0].queue_id, failed)
            self.assertEqual((result.live_fallbacks, result.remaining_failed), (1, 0))

    def test_fish_lanes_use_latest_repair_ids_even_when_failure_count_is_unchanged(
        self,
    ):
        with TemporaryDirectory() as directory:
            source, base, plan = inputs(Path(directory))
            first = replace(base, failed=1, recovery_queue_ids=frozenset({"a"}))
            second = replace(first, recovery_queue_ids=frozenset({"b"}))
            done = replace(base, generated=3, failed=0, recovery_queue_ids=frozenset())
            generator = OfflineGenerationWorker()
            planner = Mock(
                side_effect=[
                    OfflineRecoveryPlan(
                        "1" * 64,
                        "2" * 64,
                        1,
                        (OfflineRecoveryBatch("safe_resume", (key,)),),
                        (),
                    )
                    for key in ("a", "b")
                ]
            )
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(tuple("abc"), {}, dict.fromkeys("abc", 10)),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._resume_generation",
                    return_value=(None, {}),
                ),
                patch.object(OfflineGenerationWorker, "generation_batch_size", 3),
                patch.object(generator, "generate", return_value=first) as generate,
                patch.object(generator, "repair", side_effect=[second, done]) as repair,
            ):
                result = OfflineRecoveryWorker(
                    generator, planner=planner
                ).generate_and_recover(
                    source, replace(plan, synthesis_backend="fish-s2-pro")
                )
            self.assertEqual(generate.call_args.kwargs["queue_ids"], tuple("abc"))
            self.assertEqual(
                [call.kwargs["queue_ids"] for call in repair.call_args_list],
                [("a",), ("b",)],
            )
            self.assertEqual((result.attempted_actions, result.recovered), (2, 2))
            self.assertIs(result.generation, done)

    def test_peer_shortcut_preserves_cancellation_and_checks_the_output(self):
        with TemporaryDirectory() as directory:
            source, base, plan = inputs(Path(directory))
            pending = replace(
                base, failed=0, cancelled=1, recovery_queue_ids=frozenset({"other"})
            )
            generator = Mock()
            generator.generate.return_value = pending
            worker = OfflineRecoveryWorker(
                generator, planner=Mock(side_effect=AssertionError)
            )
            cancel = Event()
            cancel.set()
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("ready",), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._resume_generation",
                    return_value=(None, {}),
                ),
            ):
                with self.assertRaises(OfflineGenerationCancelled):
                    worker.generate_and_recover(source, plan, cancel)
                generator.generate.return_value = replace(
                    pending, output=Path(directory)
                )
                with self.assertRaisesRegex(OfflineRecoveryError, "identity changed"):
                    worker.generate_and_recover(source, plan)

    def test_external_recovery_rechecks_a_previously_healthy_peer(self):
        with TemporaryDirectory() as directory:
            source, base, plan = inputs(Path(directory))
            old = replace(base, failed=1, recovery_queue_ids=frozenset({"other"}))
            planner = Mock(
                return_value=OfflineRecoveryPlan(
                    "1" * 64,
                    "2" * 64,
                    1,
                    (OfflineRecoveryBatch("safe_resume", ("changed",)),),
                    (),
                )
            )
            generator = Mock()
            generator.repair.return_value = replace(base, failed=0)
            result = OfflineRecoveryWorker(generator, planner=planner).recover(
                source, plan, old, queue_id="changed"
            )
            self.assertEqual(result.recovered, 1)
            self.assertEqual(
                generator.repair.call_args.kwargs["queue_ids"], ("changed",)
            )

    def test_engine_start_failure_stops_the_queue_before_line_recovery(self):
        with TemporaryDirectory() as directory:
            generation_input, _, voice_plan = inputs(Path(directory))
            generator = Mock()
            generator.inspect.side_effect = OfflineGenerationError("No saved state")
            startup_error = OfflineGenerationError("Model failed to load")
            generator.generate.side_effect = startup_error
            planner = Mock()
            worker = OfflineRecoveryWorker(generator, planner=planner)
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("first", "next"), {}, {}),
                ),
                self.assertRaises(OfflineGenerationError) as caught,
            ):
                worker.generate_and_recover(generation_input, voice_plan)
            self.assertIs(caught.exception, startup_error)
            generator.generate.assert_called_once_with(
                generation_input, voice_plan, None, queue_ids=("first",)
            )
            planner.assert_not_called()
        planner.assert_not_called()

    def test_real_generation_scope_covers_per_line_recovery_and_priority(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, result, voice_plan = inputs(Path(temporary_directory))
            generator = OfflineGenerationWorker(
                backend_factory=Mock(), retain_isolated_backend=True
            )
            worker = OfflineRecoveryWorker(generator)
            scopes, events = [], []
            generated_results = iter(
                replace(result, generated=count, failed=3 - count) for count in range(3)
            )

            def generate(*_args, **options):
                scopes.append(generator._backend_session)
                events.append(("generate", options["queue_ids"][0]))
                return next(generated_results)

            def recover(_input, _plan, current, _cancel=None, *, queue_id=None):
                scopes.append(generator._backend_session)
                events.append(("recover", queue_id))
                if queue_id == "a":
                    worker.prioritize_line("priority", "hash")
                repaired = replace(
                    current, generated=current.generated + 1, failed=current.failed - 1
                )
                return OfflineRecoveryResult(repaired, 1, 1, 0, ())

            with (
                patch.object(
                    generator,
                    "inspect",
                    side_effect=AssertionError("Reopened missing database after audit"),
                ),
                patch.object(generator, "generate", side_effect=generate),
                patch.object(worker, "recover", side_effect=recover),
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a", "b", "c"), {("priority", "hash"): "c"}, {}),
                ),
            ):
                recovered = worker.generate_and_recover(generation_input, voice_plan)
            self.assertEqual(
                recovered.generation, replace(result, generated=3, failed=0)
            )
            self.assertEqual(recovered.attempted_actions, 3)
            self.assertEqual(recovered.recovered, 3)
            self.assertIsNotNone(scopes[0])
            self.assertTrue(all(scope is scopes[0] for scope in scopes))
            self.assertTrue(scopes[0].closed)
            self.assertIsNone(generator._backend_session)
            self.assertEqual(
                events,
                [
                    ("generate", "a"),
                    ("recover", "a"),
                    ("generate", "c"),
                    ("recover", "c"),
                    ("generate", "b"),
                    ("recover", "b"),
                ],
            )

    def test_generation_scope_closes_when_recovery_raises(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, _result, voice_plan = inputs(Path(temporary_directory))
            generator = OfflineGenerationWorker(
                backend_factory=Mock(), retain_isolated_backend=True
            )
            worker = OfflineRecoveryWorker(generator)
            failure = OfflineRecoveryError("recovery failed")
            scopes = []

            def fail(*_args):
                scopes.append(generator._backend_session)
                raise failure

            with patch.object(worker, "_generate_and_recover", side_effect=fail):
                with self.assertRaises(OfflineRecoveryError) as caught:
                    worker.generate_and_recover(generation_input, voice_plan)
            self.assertIs(caught.exception, failure)
            self.assertTrue(scopes[0].closed)
            self.assertIsNone(generator._backend_session)

    def test_whole_recovery_flushes_nested_generation_measurements_once(self):
        log = PerformanceLog()
        worker = OfflineRecoveryWorker(Mock())
        sentinel = object()

        def recover(*_args):
            for _ in range(3):
                with measure_generation_run():
                    with measure_generation_phase("render-wait"):
                        pass
                self.assertEqual(log.snapshot(), [])
            return sentinel

        with (
            patch("vntts.support.performance_log", log),
            patch.object(worker, "_generate_and_recover", side_effect=recover),
        ):
            self.assertIs(worker.generate_and_recover(None, None), sentinel)
        events = {event["operation"]: event for event in log.snapshot()}
        self.assertEqual(len(log.snapshot()), 2)
        self.assertEqual(events["bulk-generation-render-wait"]["count"], 3)
        self.assertEqual(events["bulk-generation-total"]["count"], 1)
        self.assertEqual(len({event["operation_id"] for event in events.values()}), 1)

    def test_scoped_recovery_finishes_one_dialogue_without_touching_the_next(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, first, voice_plan = inputs(Path(temporary_directory))
            repaired = replace(first, generated=2, failed=1)
            plans = iter(
                (
                    OfflineRecoveryPlan(
                        "1" * 64,
                        "2" * 64,
                        2,
                        (OfflineRecoveryBatch("edge_silence_trim", ("a", "b")),),
                        (),
                    ),
                    OfflineRecoveryPlan(
                        "3" * 64,
                        "2" * 64,
                        1,
                        (),
                        (("reference_comparison", 1),),
                        (OfflineRecoveryBatch("reference_comparison", ("b",)),),
                    ),
                )
            )
            generator = Mock()
            generator.repair.return_value = repaired

            result = OfflineRecoveryWorker(
                generator, planner=lambda *_arguments: next(plans)
            ).recover(
                generation_input,
                voice_plan,
                first,
                queue_id="a",
            )

        generator.repair.assert_called_once_with(
            generation_input,
            voice_plan,
            first,
            action="edge_silence_trim",
            queue_ids=("a",),
            cancel_event=None,
        )
        self.assertEqual(result.recovered, 1)
        self.assertEqual(result.remaining_failed, 0)

    def test_scoped_report_counts_only_remaining_failures_for_that_dialogue(self):
        for queue_id, expected_failed, expected_counts in (
            ("a", 0, ()),
            ("b", 1, (("edge_silence_trim", 1),)),
        ):
            with self.subTest(queue_id=queue_id), TemporaryDirectory() as directory:
                generation_input, first, voice_plan = inputs(Path(directory))
                repaired = replace(first, generated=2, failed=1)
                plans = iter(
                    (
                        OfflineRecoveryPlan(
                            "1" * 64,
                            "2" * 64,
                            2,
                            (OfflineRecoveryBatch("edge_silence_trim", ("a", "b")),),
                            (),
                        ),
                        OfflineRecoveryPlan(
                            "3" * 64,
                            "2" * 64,
                            1,
                            (OfflineRecoveryBatch("edge_silence_trim", ("b",)),),
                            (),
                        ),
                    )
                )
                generator = Mock()
                generator.repair.return_value = repaired
                result = OfflineRecoveryWorker(
                    generator, planner=lambda *_arguments: next(plans)
                ).recover(generation_input, voice_plan, first, queue_id=queue_id)

            self.assertEqual(result.remaining_failed, expected_failed)
            self.assertEqual(result.remaining_action_counts, expected_counts)
            self.assertEqual(result.recovered, 1 - expected_failed)
            generator.repair.assert_called_once()
            self.assertEqual(
                generator.repair.call_args.kwargs["queue_ids"], (queue_id,)
            )

    def test_generation_and_recovery_skip_completed_dialogues_on_resume(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, current, voice_plan = inputs(Path(temporary_directory))
            current = replace(current, generated=2, failed=0)
            generator = Mock()
            generator.inspect.return_value = current
            generator.generate.return_value = current
            worker = OfflineRecoveryWorker(generator)
            recovered = OfflineRecoveryResult(current, 0, 0, 0, ())

            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a", "b"), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                    return_value={"a": "generated"},
                ),
                patch.object(worker, "recover", return_value=recovered),
            ):
                worker.generate_and_recover(generation_input, voice_plan)

        self.assertEqual(
            generator.generate.call_args.kwargs["queue_ids"],
            ("b",),
        )
        self.assertEqual(generator.generate.call_count, 1)

    def test_continue_restores_only_unavailable_wavs_and_can_resume_interruption(self):
        for damage in ("missing", "corrupt"):
            for interrupt in (False, True):
                with (
                    self.subTest(damage=damage, interrupt=interrupt),
                    TemporaryDirectory() as directory,
                ):
                    root = Path(directory)
                    _job, generation_input, saved, items = fixture(
                        root, names=("damaged", "fallback", "good")
                    )
                    generation_input = replace(
                        generation_input,
                        ready_items=3,
                        narrator_fallback_roles=("Narrator",),
                    )
                    plan_root = root / "plan"
                    plan_root.mkdir()
                    _unused, _result, plan = inputs(plan_root)
                    plan = replace(plan, synthesis_backend="pocket-tts")
                    before = generation_state.load_generation_state(
                        saved.state, generation_input.queue
                    )
                    damaged_id = items[0]["queue_id"]
                    good_id = items[2]["queue_id"]
                    audio = saved.output / before["items"][damaged_id]["path"]
                    good_audio = saved.output / before["items"][good_id]["path"]
                    good_bytes = good_audio.read_bytes()
                    if damage == "missing":
                        audio.unlink()
                    else:
                        audio.unlink()
                        audio.write_bytes(b"broken WAV")
                    generator = InterruptingPocketGenerator(interrupt=interrupt)
                    worker = OfflineRecoveryWorker(generator)
                    if interrupt:
                        generator.rendered_texts.append("previous dialogue")
                        with self.assertRaises(OfflineGenerationError):
                            worker.generate_and_recover(generation_input, plan)
                        pending = generation_state.load_generation_state(
                            saved.state, generation_input.queue, validate_files=False
                        )
                        self.assertEqual(
                            generation_state.generation_item_status(
                                pending["items"][damaged_id]
                            ),
                            "cancelled",
                        )
                        generator.rendered_texts.pop(0)
                        generator.interrupt = False
                    result = worker.generate_and_recover(generation_input, plan)
                    after = generation_state.load_generation_state(
                        result.generation.state, generation_input.queue
                    )
                    self.assertEqual(after["items"][damaged_id]["status"], "approved")
                    self.assertGreater(
                        after["items"][damaged_id]["attempts"],
                        before["items"][damaged_id]["attempts"],
                    )
                    for preserved in (items[1]["queue_id"], good_id):
                        self.assertEqual(
                            after["items"][preserved], before["items"][preserved]
                        )
                    self.assertEqual(good_audio.read_bytes(), good_bytes)
                    self.assertIsNone(after["active"])
                    self.assertFalse((saved.output / ".generation-lease.json").exists())
                    self.assertEqual(
                        generator.rendered_texts,
                        [items[0]["text"]] * (2 if interrupt else 1),
                    )
                    previous_requests = list(generator.rendered_texts)
                    worker.generate_and_recover(generation_input, plan)
                    self.assertEqual(generator.rendered_texts, previous_requests)

    def test_unavailable_audio_admission_preserves_invalid_authority_and_access_errors(
        self,
    ):
        for problem in (
            "access",
            "path",
            "identity",
            "schema",
            "queue",
            "checksum",
            "missing-with-invalid-checksum",
        ):
            with self.subTest(problem=problem), TemporaryDirectory() as directory:
                _job, source, result, items = fixture(Path(directory))
                state = generation_state.load_generation_state(
                    result.state, source.queue
                )
                if problem == "path":
                    state["items"][items[0]["queue_id"]]["path"] = "../outside.wav"
                elif problem == "identity":
                    state["items"][items[0]["queue_id"]]["text_sha256"] = "0" * 64
                elif problem == "schema":
                    state["schema_version"] = 999
                elif problem in {"checksum", "missing-with-invalid-checksum"}:
                    item = state["items"][items[0]["queue_id"]]
                    item["file_sha256"] = "invalid"
                    if problem == "missing-with-invalid-checksum":
                        (result.output / item["path"]).unlink()
                replace_generation_state(result.state, state)
                if problem == "queue":
                    source.queue.write_bytes(source.queue.read_bytes() + b"\n")
                before = result.state.read_bytes()
                access = (
                    patch(
                        "vntts.authoring.generation_manifest.read_regular_bytes",
                        side_effect=PermissionError("access denied"),
                    )
                    if problem == "access"
                    else nullcontext()
                )
                with access, self.assertRaises(OfflineGenerationError):
                    OfflineGenerationWorker().recover_unavailable_audio(source)
                self.assertEqual(result.state.read_bytes(), before)
                self.assertFalse((result.output / ".generation-lease.json").exists())

    def test_cancelled_audio_admission_does_not_commit_partial_invalidation(self):
        for already_cancelled in (False, True):
            with (
                self.subTest(already_cancelled=already_cancelled),
                TemporaryDirectory() as directory,
            ):
                _job, source, result, items = fixture(Path(directory))
                state = generation_state.load_generation_state(
                    result.state, source.queue
                )
                (result.output / state["items"][items[0]["queue_id"]]["path"]).unlink()
                before = result.state.read_bytes()
                cancellation = Event()
                if already_cancelled:
                    cancellation.set()
                original = generation_manifest._verified_success_payload

                def cancel_during_audit(*arguments):
                    try:
                        return original(*arguments)
                    finally:
                        cancellation.set()

                with (
                    patch.object(
                        generation_manifest,
                        "_verified_success_payload",
                        side_effect=cancel_during_audit,
                    ),
                    self.assertRaises(OfflineGenerationError),
                ):
                    OfflineGenerationWorker().recover_unavailable_audio(
                        source, cancellation
                    )
                self.assertEqual(result.state.read_bytes(), before)
                self.assertFalse((result.output / ".generation-lease.json").exists())

    def test_resume_without_manifest_starts_only_the_missing_dialogue(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, final, voice_plan = inputs(Path(temporary_directory))
            final.state.parent.mkdir()
            final.state.touch()
            generator = Mock()
            generator.inspect.side_effect = OfflineGenerationError("No manifest")
            generator.generate.return_value = final
            worker = OfflineRecoveryWorker(generator)
            recovered = OfflineRecoveryResult(final, 0, 0, 0, ())
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a", "b"), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                    return_value={
                        "items": {"a": {"status": "approved"}},
                        "active": None,
                    },
                ),
                patch.object(worker, "recover", return_value=recovered),
            ):
                worker.generate_and_recover(generation_input, voice_plan)

        generator.generate.assert_called_once_with(
            generation_input, voice_plan, None, queue_ids=("b",)
        )

    def test_resume_all_terminal_without_manifest_needs_no_generator(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, final, voice_plan = inputs(Path(temporary_directory))
            final.state.parent.mkdir()
            final.state.touch()
            generator = Mock()
            generator.inspect.side_effect = OfflineGenerationError("No manifest")
            worker = OfflineRecoveryWorker(generator)
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a", "b"), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.queue.PregenerationInput.load_state",
                    return_value={
                        "items": {
                            "a": {"status": "approved"},
                            "b": {"status": "live_fallback"},
                        },
                        "active": None,
                    },
                ),
            ):
                result = worker.generate_and_recover(generation_input, voice_plan)

        generator.generate.assert_not_called()
        self.assertEqual(result.generation.state, final.state)
        self.assertEqual(
            (result.generation.generated, result.generation.other_terminal), (1, 1)
        )

    def test_priority_changes_preserve_remaining_order_and_ignore_completed_lines(self):
        with TemporaryDirectory() as directory:
            generation_input, current, voice_plan = inputs(Path(directory))
            generator = Mock()
            generator.inspect.side_effect = OfflineGenerationError
            worker = OfflineRecoveryWorker(generator)
            worker.prioritize_line("line:b", "b" * 64)
            events = []

            def generate(*_arguments, **options):
                queue_id = options["queue_ids"][0]
                events.append(queue_id)
                if queue_id == "b":
                    worker.prioritize_line("line:c", "c" * 64)
                elif queue_id == "c":
                    worker.prioritize_line("line:b", "b" * 64)
                return current

            generator.generate.side_effect = generate
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(
                        ("a", "b", "c", "d"),
                        {
                            ("line:b", "b" * 64): "b",
                            ("line:c", "c" * 64): "c",
                        },
                        {},
                    ),
                ),
                patch.object(
                    worker,
                    "recover",
                    return_value=OfflineRecoveryResult(current, 0, 0, 0, ()),
                ),
            ):
                worker.generate_and_recover(generation_input, voice_plan)
        self.assertEqual(events, ["b", "c", "a", "d"])

    def test_generation_resume_repairs_existing_failure_before_new_generation(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, current, voice_plan = inputs(Path(temporary_directory))
            # The separately loaded resume state can be newer than inspect().
            current = replace(current, failed=1, recovery_queue_ids=frozenset({"b"}))
            generator = Mock()
            generator.inspect.return_value = current
            worker = OfflineRecoveryWorker(generator)
            recovered = OfflineRecoveryResult(current, 1, 1, 0, ())

            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a",), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                    return_value={"a": "failed"},
                ),
                patch.object(worker, "recover", return_value=recovered) as repair,
            ):
                worker.generate_and_recover(generation_input, voice_plan)

        generator.generate.assert_not_called()
        repair.assert_called_once()

    def test_cancelled_saved_line_resumes_without_new_generation_or_failure_count(self):
        with TemporaryDirectory() as directory:
            generation_input, base, voice_plan = inputs(Path(directory))
            current = replace(base, generated=0, failed=0, cancelled=1)
            completed = replace(base, generated=3, failed=0)
            generator = Mock()
            generator.inspect.return_value = current
            generator.repair.return_value = completed
            planner = Mock(
                return_value=OfflineRecoveryPlan(
                    "1" * 64,
                    "2" * 64,
                    1,
                    (OfflineRecoveryBatch("safe_resume", ("a",)),),
                    (),
                    cancelled_queue_ids=("a",),
                )
            )
            worker = OfflineRecoveryWorker(generator, planner=planner)
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a",), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.recovery._generation_queue_statuses",
                    return_value={"a": "cancelled"},
                ),
            ):
                result = worker.generate_and_recover(generation_input, voice_plan)
        planner.assert_called_once_with(generation_input, voice_plan, current)
        generator.generate.assert_not_called()
        self.assertEqual(generator.repair.call_args.kwargs["action"], "safe_resume")
        self.assertEqual(generator.repair.call_args.kwargs["queue_ids"], ("a",))
        self.assertEqual(result.remaining_failed, 0)
        self.assertEqual(result.recovered, 0)
        self.assertEqual(result.generation, completed)

    def test_audited_cancellation_resumes_even_with_another_active_line(self):
        with TemporaryDirectory() as directory:
            source, base, plan = inputs(Path(directory))
            completed = replace(base, generated=3, failed=0)
            generator = OfflineGenerationWorker(command=("worker",))
            audit = {
                "active": {"queue_id": "b"},
                "items": {"a": {"status": "failed", "failure": {"kind": "cancelled"}}},
            }
            planner = Mock(
                return_value=OfflineRecoveryPlan(
                    "1" * 64,
                    "2" * 64,
                    1,
                    (OfflineRecoveryBatch("safe_resume", ("a",)),),
                    (),
                    cancelled_queue_ids=("a",),
                )
            )
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(("a",), {}, {}),
                ),
                patch.object(
                    OfflineGenerationWorker,
                    "recover_unavailable_audio",
                    return_value=audit,
                ),
                patch.object(generator, "inspect", side_effect=AssertionError),
                patch.object(generator, "generate", side_effect=AssertionError),
                patch.object(generator, "repair", return_value=completed) as repair,
            ):
                result = OfflineRecoveryWorker(
                    generator, planner=planner
                ).generate_and_recover(source, plan)
            self.assertEqual(result.generation, completed)
            self.assertEqual(repair.call_args.kwargs["action"], "safe_resume")
            self.assertEqual(repair.call_args.kwargs["queue_ids"], ("a",))

    def test_fallback_only_resume_does_not_require_audio_storage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("tests.pregeneration.job_fixtures.authorize_live_fallback"):
                _, source, _, items = fixture(root)
            (root / "plan").mkdir()
            _, _, plan = inputs(root / "plan")
            generator = OfflineGenerationWorker(command=("worker",))
            with (
                patch(
                    "vntts.pregeneration.jobs.recovery._ordered_generation_queue_ids",
                    return_value=(tuple(item["queue_id"] for item in items), {}, {}),
                ),
                patch(
                    "vntts.pregeneration.jobs.generation.shutil.disk_usage",
                    side_effect=AssertionError,
                ),
                patch.object(generator, "_execute", side_effect=AssertionError),
            ):
                result = OfflineRecoveryWorker(generator).generate_and_recover(
                    source, plan
                )
            self.assertEqual(result.live_fallbacks, 1)
            self.assertEqual(result.generation, generator.inspect(source))

    def test_terminal_generation_skips_failure_planning(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, first, voice_plan = inputs(Path(temporary_directory))
            terminal = replace(first, generated=3, failed=0)
            planner = Mock()

            result = OfflineRecoveryWorker(planner=planner).recover(
                generation_input,
                voice_plan,
                terminal,
            )

        planner.assert_not_called()
        self.assertEqual(result.generation, terminal)

    def test_replans_and_never_repeats_a_queue_action_pair(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, first, voice_plan = inputs(Path(temporary_directory))
            second = OfflineGenerationResult(first.output, first.state, 2, 1, 0)
            plans = iter(
                (
                    OfflineRecoveryPlan(
                        "1" * 64,
                        "2" * 64,
                        2,
                        (OfflineRecoveryBatch("edge_silence_trim", ("a", "b")),),
                        (),
                    ),
                    OfflineRecoveryPlan(
                        "3" * 64,
                        "2" * 64,
                        1,
                        (OfflineRecoveryBatch("edge_silence_trim", ("b",)),),
                        (),
                    ),
                )
            )
            generator = Mock()
            generator.repair.return_value = second
            worker = OfflineRecoveryWorker(
                generator, planner=lambda *_arguments: next(plans)
            )

            result = worker.recover(generation_input, voice_plan, first)

        generator.repair.assert_called_once_with(
            generation_input,
            voice_plan,
            first,
            action="edge_silence_trim",
            queue_ids=("a", "b"),
            cancel_event=None,
        )
        self.assertEqual(result.attempted_actions, 2)
        self.assertEqual(result.recovered, 1)
        self.assertEqual(result.remaining_failed, 1)
        self.assertEqual(result.remaining_action_counts, (("edge_silence_trim", 1),))

    def test_runs_new_action_after_replanning_same_queue(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, first, voice_plan = inputs(Path(temporary_directory))
            still_failed = OfflineGenerationResult(first.output, first.state, 1, 2, 0)
            recovered = OfflineGenerationResult(first.output, first.state, 2, 1, 0)
            plans = iter(
                (
                    OfflineRecoveryPlan(
                        "1" * 64,
                        "2" * 64,
                        2,
                        (OfflineRecoveryBatch("safe_resume", ("a",)),),
                        (("reference_comparison", 1),),
                    ),
                    OfflineRecoveryPlan(
                        "3" * 64,
                        "2" * 64,
                        2,
                        (OfflineRecoveryBatch("bounded_seed_retry", ("a",)),),
                        (("reference_comparison", 1),),
                    ),
                    OfflineRecoveryPlan(
                        "4" * 64,
                        "2" * 64,
                        1,
                        (),
                        (("reference_comparison", 1),),
                    ),
                )
            )
            generator = Mock()
            generator.repair.side_effect = (still_failed, recovered)

            result = OfflineRecoveryWorker(
                generator, planner=lambda *_arguments: next(plans)
            ).recover(generation_input, voice_plan, first)

        self.assertEqual(
            [
                (call.kwargs["action"], call.kwargs["queue_ids"])
                for call in generator.repair.call_args_list
            ],
            [("safe_resume", ("a",)), ("bounded_seed_retry", ("a",))],
        )
        self.assertEqual(result.attempted_actions, 2)
        self.assertEqual(result.recovered, 1)
        self.assertEqual(result.remaining_action_counts, (("reference_comparison", 1),))

    def test_terminalizes_deferred_pocket_failures_without_human_review(self):
        with TemporaryDirectory() as temporary_directory:
            generation_input, first, voice_plan = inputs(Path(temporary_directory))
            voice_plan = replace(
                voice_plan,
                synthesis_backend="pocket-tts",
                synthesis_model="pocket-tts",
            )
            final = OfflineGenerationResult(first.output, first.state, 1, 0, 2)
            plans = iter(
                (
                    OfflineRecoveryPlan(
                        "1" * 64,
                        "2" * 64,
                        2,
                        (),
                        (("backend_diagnosis", 2),),
                        (OfflineRecoveryBatch("backend_diagnosis", ("a", "b")),),
                        tuple(
                            PlannedLiveFallback(key, "backend_diagnosis", "f" * 64)
                            for key in ("a", "b")
                        ),
                    ),
                    OfflineRecoveryPlan(
                        "3" * 64,
                        "2" * 64,
                        0,
                        (),
                        (),
                    ),
                )
            )
            terminalizer = Mock(return_value=final)

            result = OfflineRecoveryWorker(
                Mock(),
                planner=lambda *_arguments: next(plans),
                terminalizer=terminalizer,
            ).recover(generation_input, voice_plan, first)

        terminalizer.assert_called_once()
        self.assertEqual(
            tuple(d.queue_id for d in terminalizer.call_args.args[2]), ("a", "b")
        )
        self.assertEqual(result.recovered, 0)
        self.assertEqual(result.live_fallbacks, 2)
        self.assertEqual(result.remaining_failed, 0)


if __name__ == "__main__":
    unittest.main()
