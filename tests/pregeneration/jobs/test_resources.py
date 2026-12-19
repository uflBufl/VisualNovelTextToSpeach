import os
import stat
import unittest
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_generation_queue import write_voice_generation_queue

from tests.generation_state_fixtures import replace_generation_state
from tests.pregeneration.job_fixtures import fixture
from tests.pregeneration.job_fixtures import item as pack_item
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts import generation_database
from vntts.authoring import generation_manifest, generation_state
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.generation_database import read_state
from vntts.pregeneration.contract import (
    OfflineGenerationError,
)
from vntts.pregeneration.jobs.generation import (
    OfflineGenerationWorker,
)
from vntts.pregeneration.jobs.pack import (
    OfflinePackError,
    OfflinePackPublisher,
    load_saved_pack,
)
from vntts.pregeneration.jobs.setup import (
    PregenerationJob,
    PreparationEstimate,
    estimate_generation_resources,
    estimate_preparation,
    generation_resources_from_snapshot,
)
from vntts.pregeneration.jobs.voices import VoicePlan
from vntts.prepared_audio import PregenerationSetupError
from vntts.reading.content.story_index import inspect_story_index


def generation_plan(job, inputs):
    return VoicePlan(
        job_id=job.job_id,
        created_at=job.created_at,
        story_index_sha256=inputs.story_index_sha256,
        voice_manifest=None,
        voice_manifest_sha256=None,
        synthesis_backend="pocket-tts",
        synthesis_model=None,
        synthesis_language="en",
        synthesis_profile="default",
        pocket_voice_cloning=False,
        synthesis_controls_sha256="d" * 64,
        groups=(),
    )


@contextmanager
def without_full_generation_reads():
    read_items = generation_database._read_items

    def scoped_read(connection, selected_line_ids, selected_queue_ids, failures_only):
        if (
            selected_line_ids is None
            and selected_queue_ids is None
            and not failures_only
        ):
            raise AssertionError("Storage preflight loaded every generation item")
        return read_items(
            connection, selected_line_ids, selected_queue_ids, failures_only
        )

    with (
        patch.object(generation_database, "_read_items", scoped_read),
        patch.object(
            generation_manifest,
            "read_regular_bytes",
            side_effect=AssertionError("Storage preflight opened generated audio"),
        ),
    ):
        yield


class PregenerationResourcesTest(unittest.TestCase):
    def test_initial_estimate_uses_selected_text_not_machine_minutes(self):
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "story-index.jsonl"
            text = "A short line with twenty seven characters."
            write_story_index_document(
                path,
                {"game": "Synthetic", "language": "en"},
                [
                    {
                        "record_type": "line",
                        "line_id": "one",
                        "chapter": "1",
                        "sequence": 1,
                        "speaker": "Narrator",
                        "text": text,
                        "kind": "dialogue",
                        "source_audio_status": "absent",
                        "speakable": True,
                    }
                ],
            )

            content = inspect_story_index(path)
            estimate = estimate_preparation(
                content, (content.selections[0].selection_id,)
            )

        self.assertEqual(estimate.generation_text_characters, len(text))
        self.assertGreater(estimate.rough_audio_seconds, 0)
        self.assertEqual(estimate.estimated_generation_minutes, 0)

    def test_resource_estimate_ignores_queue_replacement_after_capture(self):
        with TemporaryDirectory() as directory:
            _job, generation_input, result, items = fixture(Path(directory))
            result.state.unlink()
            original_read = generation_state.read_regular_bytes
            replaced = []

            def read_then_replace(path):
                payload = original_read(path)
                if path == generation_input.queue:
                    replaced.append(path)
                    write_voice_generation_queue(
                        path,
                        {"game": "Synthetic Game", "language": "en"},
                        [pack_item("changed", items[0]["sequence"]), items[1]],
                    )
                return payload

            with patch.object(
                generation_state, "read_regular_bytes", read_then_replace
            ):
                estimate = estimate_generation_resources(generation_input)

            self.assertEqual(replaced, [generation_input.queue])
            self.assertNotEqual(
                sha256_file(generation_input.queue), generation_input.queue_sha256
            )
            self.assertEqual(estimate.total_items, 2)
            self.assertEqual(
                estimate.total_text_characters, sum(len(item["text"]) for item in items)
            )
            with self.assertRaisesRegex(
                PregenerationSetupError,
                "Generation queue changed before estimating storage",
            ):
                estimate_generation_resources(generation_input)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_resource_estimate_queue_capture_refuses_fifo_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            _job, generation_input, _result, _items = fixture(root)
            queue = generation_input.queue
            queue.chmod(0o444)
            mode = stat.S_IMODE(queue.stat().st_mode)
            before_paths = set(root.rglob("*"))
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            expected = estimate_generation_resources(generation_input)
            for prepared in (replace(generation_input), generation_input):
                gate: RegularFileGate = {"path": queue, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(
                        PregenerationSetupError,
                        "Unable to estimate remaining offline audio storage.*regular file",
                    ) as caught,
                ):
                    estimate_generation_resources(prepared)

                cause = caught.exception.__cause__
                self.assertIsInstance(cause, BulkGenerationError)
                self.assertIsInstance(cause.__cause__, OSError)
                self.assertEqual(str(cause), str(cause.__cause__))
                self.assertEqual(stat.S_IMODE(queue.stat().st_mode), mode)
                self.assertEqual(set(root.rglob("*")), before_paths)
                self.assertEqual(
                    {
                        path: path.read_bytes()
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    before,
                )
                self.assertEqual(estimate_generation_resources(prepared), expected)
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )
            self.assertEqual(set(root.rglob("*")), before_paths)

    def test_resource_estimate_excludes_completed_audio_when_resuming(self):
        with TemporaryDirectory() as temporary_directory:
            _job, inputs, result, items = fixture(
                Path(temporary_directory),
                ("approved", "fallback", "unfinished"),
                include_omission=True,
            )
            unfinished = items[2]
            state = read_state(result.state)
            del state["items"][unfinished["queue_id"]]
            replace_generation_state(result.state, state)

            with without_full_generation_reads():
                estimate = estimate_generation_resources(inputs)
                for source in (inputs.checked_queue(), inputs.checked_queue_index()):
                    self.assertEqual(
                        generation_resources_from_snapshot(
                            source,
                            state["items"],
                            inputs.audio_event_omission_queue_ids,
                        ),
                        estimate,
                    )

        self.assertEqual((estimate.total_items, estimate.remaining_items), (3, 1))
        self.assertEqual(estimate.remaining_text_characters, len(unfinished["text"]))
        self.assertGreater(estimate.remaining_disk_bytes, 0)

    def test_saved_job_without_new_rough_fields_still_loads(self):
        job = PregenerationJob(
            job_id="a" * 24,
            created_at="2026-01-01T00:00:00+00:00",
            updated_at="2026-01-01T00:00:00+00:00",
            status="planned",
            provider_id="test",
            game="Test",
            game_version=None,
            story_index="/test/story-index.jsonl",
            story_index_sha256="b" * 64,
            selected_story_ids=("one",),
            selected_line_ids=("line",),
            estimate=PreparationEstimate(1, 0, 1, 1, 1, 48_000),
        )
        document = job.to_document()
        document["estimate"].pop("generation_text_characters")
        document["estimate"].pop("rough_audio_seconds")

        loaded = PregenerationJob.from_document(document)

        self.assertEqual(loaded.estimate.generation_text_characters, 0)
        self.assertEqual(loaded.estimate.rough_audio_seconds, 0)

    def test_generation_stops_before_worker_when_remaining_audio_will_not_fit(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, inputs, result, items = fixture(root)
            state = read_state(result.state)
            del state["items"][items[1]["queue_id"]]
            replace_generation_state(result.state, state)
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            plan = generation_plan(job, inputs)
            popen = Mock(
                side_effect=AssertionError("worker started with no free space")
            )
            with (
                patch(
                    "vntts.pregeneration.jobs.generation.shutil.disk_usage",
                    return_value=SimpleNamespace(free=0),
                ),
                self.assertRaisesRegex(
                    OfflineGenerationError,
                    "Free space or choose fewer stories.*saved work stays",
                ),
            ):
                OfflineGenerationWorker(
                    command=("worker",), popen_factory=popen
                ).generate(inputs, plan)
            popen.assert_not_called()
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )

    def test_generation_rechecks_space_after_failure_and_between_sessions(self):
        with TemporaryDirectory() as directory:
            job, inputs, result, items = fixture(Path(directory))
            state = read_state(result.state)
            del state["items"][items[1]["queue_id"]]
            replace_generation_state(result.state, state)
            plan = generation_plan(job, inputs)
            worker = OfflineGenerationWorker(command=("worker",))
            with (
                patch(
                    "vntts.pregeneration.jobs.generation.shutil.disk_usage",
                    return_value=SimpleNamespace(free=10**12),
                ) as disk,
                patch.object(worker, "_execute", return_value=result) as execute,
            ):

                def repair():
                    worker.repair(
                        inputs,
                        plan,
                        result,
                        action="safe_resume",
                        queue_ids=(items[1]["queue_id"],),
                    )

                with worker.generation_session(inputs, plan):
                    worker.recover_unavailable_audio(inputs)
                    disk.assert_not_called()
                    with patch(
                        "vntts.pregeneration.jobs.generation.estimate_generation_resources",
                        side_effect=AssertionError,
                    ):
                        repair()
                        worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                        repair()
                    self.assertEqual(disk.call_count, 1)
                disk.return_value = SimpleNamespace(free=0)
                with worker.generation_session(inputs, plan):
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "Not enough free disk space"
                    ):
                        worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                disk.return_value = SimpleNamespace(free=10**12)
                with worker.generation_session(inputs, plan):
                    execute.side_effect = OfflineGenerationError("failed")
                    with self.assertRaisesRegex(OfflineGenerationError, "failed"):
                        worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                    disk.return_value = SimpleNamespace(free=0)
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "Not enough free disk space"
                    ):
                        worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                with worker.generation_session(inputs, plan):
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "Not enough free disk space"
                    ):
                        worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                with self.assertRaisesRegex(
                    OfflineGenerationError, "Not enough free disk space"
                ):
                    worker.generate(inputs, plan, queue_ids=(items[1]["queue_id"],))
                disk.return_value = SimpleNamespace(free=10**12)
                with worker.generation_session(inputs, plan):
                    with self.assertRaisesRegex(OfflineGenerationError, "failed"):
                        repair()
                    disk.return_value = SimpleNamespace(free=0)
                    with self.assertRaisesRegex(
                        OfflineGenerationError, "Not enough free disk space"
                    ):
                        repair()
                self.assertEqual(execute.call_count, 5)

    def test_selected_generation_and_repair_check_space_without_full_state_reads(self):
        with TemporaryDirectory() as directory:
            job, inputs, result, items = fixture(Path(directory), include_omission=True)
            plan = generation_plan(job, inputs)
            worker = OfflineGenerationWorker(command=("worker",))
            queue_ids = (items[1]["queue_id"],)

            def generate():
                return worker.generate(inputs, plan, queue_ids=queue_ids)

            def repair():
                return worker.repair(
                    inputs, plan, result, action="safe_resume", queue_ids=queue_ids
                )

            with (
                patch(
                    "vntts.pregeneration.jobs.generation.shutil.disk_usage",
                    return_value=SimpleNamespace(free=0),
                ) as disk,
                patch.object(worker, "_execute", return_value=result) as execute,
            ):
                with without_full_generation_reads():
                    self.assertIs(generate(), result)
                    self.assertIs(repair(), result)
                disk.assert_not_called()
                execute.reset_mock()

                state = read_state(result.state)
                del state["items"][queue_ids[0]]
                replace_generation_state(result.state, state)

                for operation in (generate, repair):
                    with (
                        self.subTest(operation=operation.__name__),
                        without_full_generation_reads(),
                        self.assertRaisesRegex(
                            OfflineGenerationError, "Not enough free disk space"
                        ),
                    ):
                        operation()
                execute.assert_not_called()

    def test_pack_stops_before_staging_when_audio_copy_will_not_fit(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, inputs, result, _items = fixture(root)
            before_paths = set(root.rglob("*"))
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            with (
                patch(
                    "vntts.pregeneration.jobs.pack.shutil.disk_usage",
                    return_value=SimpleNamespace(free=0),
                ),
                self.assertRaisesRegex(
                    OfflinePackError,
                    "Free space or choose fewer stories.*saved work stays",
                ),
            ):
                OfflinePackPublisher().publish(job, inputs, result)
            self.assertEqual(set(root.rglob("*")), before_paths)
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )

    def test_pack_wraps_disk_preflight_file_errors(self):
        with TemporaryDirectory() as temporary_directory:
            job, inputs, result, _items = fixture(Path(temporary_directory))
            with (
                patch(
                    "vntts.pregeneration.jobs.pack._pack_staging_bytes",
                    side_effect=FileNotFoundError("reference disappeared"),
                ),
                self.assertRaisesRegex(
                    OfflinePackError,
                    "Unable to inspect files needed for offline pack publication",
                ),
            ):
                OfflinePackPublisher().publish(job, inputs, result)

    def test_saved_pack_loader_rejects_any_damaged_generated_audio(self):
        from vntts_artifacts.generated_audio import load_generated_audio_document

        with TemporaryDirectory() as temporary_directory:
            job, inputs, result, _items = fixture(Path(temporary_directory))
            published = OfflinePackPublisher().publish(job, inputs, result)
            generated = load_generated_audio_document(
                published.imported.generated_audio_manifest
            )
            generated.records[0].audio.write_bytes(b"damaged")

            with self.assertRaisesRegex(OfflinePackError, "checksum does not match"):
                load_saved_pack(published.manifest)


if __name__ == "__main__":
    unittest.main()
