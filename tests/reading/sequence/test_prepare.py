import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from r1999extractor.live_sequence import (
    build_live_sequence_document,
)
from r1999extractor.live_sequence import (
    write_live_sequence_plan as write_reverse1999_live_sequence_plan,
)
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.live_sequence import write_live_sequence_plan
from vntts_artifacts.story_index import load_story_index_document, write_story_index

import vntts.reading.sequence.chapters as sequence_chapters
import vntts.reading.sequence.prepare as prepared_sequence
from tests.symlink_support import symlink_or_skip
from vntts.reading.sequence.prepare import (
    PreparedSequenceCancelled,
    PreparedSequenceError,
    SequencePreparation,
    prepare_reverse1999_sequence,
    prepare_sequence_for_prepared_story,
    reverse1999_live_sequence_command,
)
from vntts.reading.sequence.status import SequenceUnavailableReason


def write_story(path, *, source_bundle=None):
    write_story_index(
        path,
        {
            "game": "Reverse: 1999",
            "language": "en",
            **({"source_bundle": str(source_bundle)} if source_bundle else {}),
        },
        [
            {
                "record_type": "line",
                "line_id": "reverse1999:314501:1",
                "chapter": "314501",
                "sequence": 1,
                "speaker": "A",
                "text": "First.",
                "kind": "dialogue",
                "text_sha256": hashlib.sha256(b"First.").hexdigest(),
            },
            {
                "record_type": "line",
                "line_id": "reverse1999:314501:2",
                "chapter": "314501",
                "sequence": 2,
                "speaker": "B",
                "text": "Second.",
                "kind": "dialogue",
                "text_sha256": hashlib.sha256(b"Second.").hexdigest(),
            },
        ],
    )


def write_plan(path, story, bundle, *, mode="safe"):
    events = [
        {
            "event_id": "reverse1999:314501:event:1",
            "sequence": 1,
            "kind": "speech",
            "line_id": "reverse1999:314501:1",
            "control": "automatic",
            "successors": ["reverse1999:314501:event:2"],
        },
        {
            "event_id": "reverse1999:314501:event:2",
            "sequence": 2,
            "kind": "speech",
            "line_id": "reverse1999:314501:2",
            "control": "terminal",
            "successors": [],
        },
    ]
    if mode == "branch":
        events[0]["control"] = "manual"
        events[0]["successors"] = [
            "reverse1999:314501:event:2",
            "reverse1999:314501:event:3",
        ]
        events.append(
            {
                "event_id": "reverse1999:314501:event:3",
                "sequence": 3,
                "kind": "transition",
                "control": "terminal",
                "successors": [],
            }
        )
    elif mode == "gap":
        events[1] = {
            "event_id": "reverse1999:314501:event:2",
            "sequence": 2,
            "kind": "wait",
            "control": "manual",
            "successors": [],
        }
    document = {
        "schema": "vntts.live-sequence-plan",
        "schema_version": 1,
        "game_id": "reverse1999",
        "producer": {"name": "test", "version": "1"},
        "story_index_sha256": sha256_file(story),
        "source_extract_sha256": sha256_file(bundle),
        "chapters": [
            {
                "chapter": "314501",
                "entry_event_ids": ["reverse1999:314501:event:1"],
                "events": events,
            }
        ],
    }
    return write_live_sequence_plan(path, document, story)


class FinishedPublisher:
    stdin = stdout = stderr = None

    def __init__(self, arguments, publish):
        self.arguments = arguments
        self.returncode = 0
        self._publish = publish

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        del timeout
        self._publish(self.arguments)
        return "published", ""


class CancellingPublisher:
    stdin = stdout = stderr = None

    def __init__(self, cancellation):
        self.cancellation = cancellation
        self.returncode = None
        self.terminated = False

    def poll(self):
        return self.returncode

    def communicate(self, timeout=None):
        if self.terminated:
            return "", ""
        self.cancellation.set()
        raise subprocess.TimeoutExpired("publisher", timeout)

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        del timeout
        return self.returncode


class PreparedSequenceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.story = self.root / "story-index.jsonl"
        self.bundle = self.root / "story.dat"
        self.output = self.root / "live-sequence.json"
        self.bundle.write_bytes(b"source bundle")
        write_story(self.story)

    def _write_export_story(self):
        documents = {}
        records = []
        for chapter, texts in (
            ("315601", ("First chapter.",)),
            ("315602", ("Before.", "...?!", "...!", "…？！ — 「」 ♪", "After.")),
        ):
            steps = []
            for sequence, text in enumerate(texts, 1):
                payload = [None] * 18
                payload[11] = ["", "", "Ada"]
                payload[15] = ["", "", text]
                steps.append(
                    [sequence, f"step-{sequence}", payload, *[[] for _ in range(8)]]
                )
                if sequence in (1, len(texts)):
                    records.append(
                        {
                            "record_type": "line",
                            "line_id": f"reverse1999:{chapter}:{sequence}",
                            "chapter": chapter,
                            "sequence": sequence,
                            "speaker": "Ada",
                            "text": text,
                            "kind": "dialogue",
                        }
                    )
            documents[f"json_story_step_{chapter}"] = ["title", "", steps]
            documents[f"json_story_group_{chapter}"] = [
                [[sequence, sequence + 1, ""]] for sequence in range(1, len(texts))
            ]
        write_story_index(
            self.story,
            {
                "game": "Reverse: 1999",
                "language": "en",
                "source_bundle": str(self.bundle),
            },
            records,
        )
        return documents

    def _prepare_exported_story(self, documents, output):
        def publish(arguments):
            document = build_live_sequence_document(
                documents, self.story, self.bundle, producer_version="test"
            )
            write_reverse1999_live_sequence_plan(
                document,
                Path(arguments[arguments.index("--output") + 1]),
                self.story,
            )

        return prepare_sequence_for_prepared_story(
            self.story,
            output,
            command=("publisher",),
            popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                arguments, publish
            ),
        )

    def _chapter_publisher(self, documents):
        def publish(arguments, *_args):
            story = Path(arguments[arguments.index("--story-index") + 1])
            output = Path(arguments[arguments.index("--output") + 1])
            plan = build_live_sequence_document(
                documents, story, self.bundle, producer_version="test"
            )
            write_reverse1999_live_sequence_plan(plan, output, story)

        self.enterContext(
            patch.object(
                prepared_sequence,
                "reverse1999_live_sequence_command",
                return_value=(sys.executable, "-m", "r1999extractor.live_sequence"),
            )
        )
        self.producer = self.enterContext(
            patch.object(
                sequence_chapters,
                "_installed_extractor",
                return_value=("test", "revision-a"),
            )
        )
        return self.enterContext(
            patch.object(prepared_sequence, "_run", side_effect=publish)
        )

    def _runtime(self, filename, cancel=None):
        return SequencePreparation(cache_root=self.root / "cache").prepare(
            self.story,
            self.root / filename,
            sha256_file(self.story),
            None,
            cancel or Event(),
        )

    def test_assembles_separate_chapters_in_publisher_order_with_current_story_hash(
        self,
    ):
        documents = self._write_export_story()
        publish = self._chapter_publisher(documents)
        story = load_story_index_document(self.story)
        for chapter in ("315602", "315601"):
            write_story_index(
                self.story,
                story.metadata,
                [r for r in story.records if r.chapter == chapter],
            )
            self._runtime(f"{chapter}.json")
        self.assertEqual(publish.call_count, 2)
        publish.reset_mock()
        write_story_index(
            self.story,
            story.metadata,
            [
                {**r.to_record(), "speaker": "New speaker", "voice_character": "Edited"}
                for r in reversed(story.records)
            ],
        )
        result = self._runtime("combined.json")
        publish.assert_not_called()
        fresh = self.root / "fresh.json"
        self._prepare_exported_story(documents, fresh)
        self.assertEqual(result.read_bytes(), fresh.read_bytes())

    def test_cache_miss_on_revision_bundle_changed_lines_or_damaged_chapter(self):
        documents = self._write_export_story()
        publish = self._chapter_publisher(documents)
        self._runtime("first.json")
        files = list((self.root / "cache" / "sequence-chapters").iterdir())
        self.assertEqual(len(files), 2)
        files[0].write_bytes(files[1].read_bytes())
        self._runtime("damaged.json")
        self.assertEqual(publish.call_count, 2)
        self.producer.return_value = ("test", "revision-b")
        self._runtime("revision.json")
        self.bundle.write_bytes(b"other bundle")
        self._runtime("bundle.json")
        self.assertEqual(publish.call_count, 4)
        story = load_story_index_document(self.story)
        # A previously spoken line is absent. The extractor must emit a manual wait.
        write_story_index(self.story, story.metadata, story.records[:-1])
        with self.assertRaisesRegex(PreparedSequenceError, "manual boundary"):
            self._runtime("changed-lines.json")
        self.assertEqual(publish.call_count, 5)
        self.assertFalse((self.root / "changed-lines.json").exists())

    def test_cached_choice_remains_available_to_fish_but_blocks_automatic_playback(
        self,
    ):
        documents = self._write_export_story()
        documents["json_story_step_315602"][2][1][10] = [
            [False, 0, "", ["", "", ""], ["", "", "Continue"], 0, 0, "0", False, 0, 3]
        ]
        publish = self._chapter_publisher(documents)
        with self.assertRaisesRegex(PreparedSequenceError, "manual boundary"):
            self._runtime("unavailable.json")
        staged = prepared_sequence.stage_context_sequence(
            load_story_index_document(self.story),
            sha256_file(self.bundle),
            self.output,
            cancellation=None,
            cache_root=self.root / "cache",
            story_sha256=sha256_file(self.story),
        )
        self.assertEqual(
            staged.snapshot.automatic_issue[0],
            SequenceUnavailableReason.MANUAL_BOUNDARY,
        )
        with self.assertRaisesRegex(PreparedSequenceError, "manual boundary"):
            self._runtime("still-unavailable.json")
        publish.assert_called_once()
        self.assertFalse((self.root / "still-unavailable.json").exists())

    def test_cached_chapters_respect_cancellation_and_changed_bundle_before_publish(
        self,
    ):
        publish = self._chapter_publisher(self._write_export_story())
        self._runtime("first.json")
        cancel = Event()
        read = sequence_chapters.read_regular_bytes

        def interrupt(path):
            payload = read(path)
            cancel.set()
            return payload

        with (
            patch.object(
                sequence_chapters, "read_regular_bytes", side_effect=interrupt
            ),
            self.assertRaises(PreparedSequenceCancelled),
        ):
            self._runtime("cancelled.json", cancel)
        self.assertFalse((self.root / "cancelled.json").exists())

        def change(path):
            self.bundle.write_bytes(b"replaced")
            return read(path)

        with (
            patch.object(sequence_chapters, "read_regular_bytes", side_effect=change),
            self.assertRaisesRegex(PreparedSequenceError, "source bundle changed"),
        ):
            self._runtime("changed.json")
        self.assertFalse((self.root / "changed.json").exists())
        publish.assert_called_once()

    def test_graph_cache_is_optional_and_unknown_builds_are_never_shared(self):
        publish = self._chapter_publisher(self._write_export_story())
        with patch.object(sequence_chapters, "atomic_output_path", side_effect=OSError):
            self._runtime("uncached.json")
        self._runtime("cached.json")
        self.producer.return_value = None
        self._runtime("unknown.json")
        self.assertEqual(publish.call_count, 3)
        self.assertEqual(
            (self.root / "uncached.json").read_bytes(),
            (self.root / "unknown.json").read_bytes(),
        )

    def test_incomplete_or_broken_graph_is_extracted_again(self):
        publish = self._chapter_publisher(self._write_export_story())
        first = self._runtime("before.json")
        for damage in ("missing line", "missing successor"):
            for path in (self.root / "cache" / "sequence-chapters").iterdir():
                chapter = json.loads(path.read_bytes()[32:])
                if chapter["chapter"] == "315602":
                    break
            event = chapter["events"][-1]
            if damage == "missing line":
                del event["line_id"]
                event["kind"] = "silent"
            else:
                chapter["events"][0]["successors"] = ["absent"]
            payload = json.dumps(chapter).encode()
            checksum = hashlib.sha256(path.stem.encode() + payload).digest()
            path.write_bytes(checksum + payload)
            publish.reset_mock()
            with self.subTest(damage=damage):
                result = self._runtime(f"{damage}.json")
                publish.assert_called_once()
                self.assertEqual(result.read_bytes(), first.read_bytes())

    def test_cached_plan_write_failure_is_a_preparation_error(self):
        publish = self._chapter_publisher(self._write_export_story())
        self._runtime("before.json")
        write = Path.write_bytes

        def fail_output(path, data):
            if path.name == "blocked.json":
                raise OSError("no space")
            return write(path, data)

        with (
            patch.object(Path, "write_bytes", fail_output),
            self.assertRaisesRegex(PreparedSequenceError, "no space"),
        ):
            self._runtime("blocked.json")
        publish.assert_called_once()

    def test_symlinked_publisher_and_cache_do_not_cross_installations(self):
        external = self.root / "external"
        external.mkdir()
        executable = self.root / "r1999-live-sequence"
        symlink_or_skip(executable, external / executable.name)
        with (
            patch.object(sys, "executable", str(self.root / "python")),
            patch.object(
                sequence_chapters,
                "distribution",
                side_effect=AssertionError("foreign CLI"),
            ),
        ):
            self.assertIsNone(
                sequence_chapters._installed_extractor((str(executable),))
            )
        publish = self._chapter_publisher(self._write_export_story())
        symlink_or_skip(self.root / "cache", external, target_is_directory=True)
        self._runtime("uncached.json")
        publish.assert_called_once()
        self.assertEqual(list(external.iterdir()), [])

    def test_external_publisher_cannot_claim_the_installed_package_revision(self):
        command = (sys.executable, "-m", "r1999extractor.live_sequence")
        with patch.object(sequence_chapters, "distribution") as installed:
            installed.return_value.version = "1.0"
            installed.return_value.read_text.return_value = json.dumps(
                {"vcs_info": {"commit_id": "a" * 40}}
            )
            self.assertEqual(
                sequence_chapters._installed_extractor(command), ("1.0", "a" * 40)
            )
            self.assertIsNone(
                sequence_chapters._installed_extractor(
                    (str(self.root / "r1999-live-sequence"),)
                )
            )
            installed.return_value.read_text.return_value = None
            self.assertIsNone(sequence_chapters._installed_extractor(command))

    def test_exported_combined_chapters_prepare_with_mixed_silent_punctuation(self):
        documents = self._write_export_story()

        plan = self._prepare_exported_story(documents, self.output)

        self.assertEqual(
            tuple(chapter.chapter for chapter in plan.chapters), ("315601", "315602")
        )
        self.assertEqual(plan.source_extract_sha256, sha256_file(self.bundle))
        self.assertEqual(
            tuple(plan.event_id_by_line_id),
            (
                "reverse1999:315601:1",
                "reverse1999:315602:1",
                "reverse1999:315602:5",
            ),
        )
        for sequence in (2, 3, 4):
            with self.subTest(sequence=sequence):
                event = plan.events[f"reverse1999:315602:event:{sequence}"]
                self.assertEqual(event.kind, "silent")
                self.assertEqual(event.control, "automatic")
                self.assertIsNone(event.line_id)
                self.assertEqual(
                    event.successors,
                    (f"reverse1999:315602:event:{sequence + 1}",),
                )

    def test_exported_choice_or_unindexed_words_still_reject_combined_chapters(self):
        for boundary in ("choice", "unindexed-speech"):
            with self.subTest(boundary=boundary):
                documents = self._write_export_story()
                step = documents["json_story_step_315602"][2][1]
                if boundary == "choice":
                    step[10] = [
                        [
                            False,
                            0,
                            "",
                            ["", "", ""],
                            ["", "", "Continue"],
                            0,
                            0,
                            "0",
                            False,
                            0,
                            3,
                        ]
                    ]
                else:
                    step[2][15][2] = "Wait...?!"
                output = self.root / f"{boundary}.json"

                with self.assertRaisesRegex(
                    PreparedSequenceError, "manual boundary"
                ) as caught:
                    self._prepare_exported_story(documents, output)

                self.assertIs(
                    caught.exception.reason, SequenceUnavailableReason.MANUAL_BOUNDARY
                )
                self.assertFalse(output.exists())

    def test_reuses_exact_checksum_bound_plan_without_starting_publisher(self):
        write_plan(self.output, self.story, self.bundle)
        publisher = Mock()

        plan = prepare_reverse1999_sequence(
            self.story,
            self.bundle,
            ("314501",),
            self.output,
            command=("publisher",),
            popen_factory=publisher,
        )

        self.assertEqual(plan.path, self.output.resolve())
        publisher.assert_not_called()

    def test_runtime_reuses_matching_bytes_across_directories_and_rechecks_edits(self):
        write_story(self.story, source_bundle=self.bundle)
        write_plan(self.output, self.story, self.bundle)
        playback = SequencePreparation()
        digest = sha256_file(self.story)
        playback.prepare(self.story, self.output, digest, None, Event())
        edited = self.root / "edited"
        edited.mkdir()
        story, output = edited / self.story.name, edited / self.output.name
        story.write_bytes(self.story.read_bytes())
        output.write_bytes(self.output.read_bytes())
        with (
            patch.object(prepared_sequence, "load_story_index_snapshot") as read_story,
            patch.object(prepared_sequence, "load_live_sequence_snapshot") as read_plan,
        ):
            self.assertEqual(
                playback.prepare(story, output, digest, None, Event()), output
            )
            story.write_bytes(story.read_bytes() + b"\n")
            with self.assertRaisesRegex(PreparedSequenceError, "story changed"):
                playback.prepare(story, output, digest, None, Event())
            read_story.assert_not_called()
            read_plan.assert_not_called()
        story.write_bytes(self.story.read_bytes())
        write_plan(output, story, self.bundle, mode="branch")
        for expected in (None, sha256_file(output)):
            with self.assertRaises(PreparedSequenceError) as caught:
                playback.prepare(story, output, digest, expected, Event())
            self.assertIs(
                caught.exception.reason, SequenceUnavailableReason.MANUAL_BOUNDARY
            )
        output.write_bytes(self.output.read_bytes())
        self.assertEqual(playback.prepare(story, output, digest, None, Event()), output)

    def test_runtime_never_replaces_a_bound_context_plan_and_retries_missing_inputs(
        self,
    ):
        write_story(self.story, source_bundle=self.bundle)
        write_plan(self.output, self.story, self.bundle)
        expected = sha256_file(self.output)
        digest = sha256_file(self.story)
        original = self.output.read_bytes()
        source = self.bundle.read_bytes()
        playback = SequencePreparation()
        cancelled = Event()
        with patch.object(prepared_sequence, "_publish_sequence") as publish:

            def prepare():
                return playback.prepare(
                    self.story, self.output, digest, expected, cancelled
                )

            self.assertEqual(prepare(), self.output)
            self.bundle.write_bytes(b"x" * len(source))
            with self.assertRaises(PreparedSequenceError) as changed:
                prepare()
            self.assertIs(
                changed.exception.reason, SequenceUnavailableReason.INCOMPATIBLE_SOURCE
            )
            self.assertEqual(self.output.read_bytes(), original)
            self.bundle.unlink()
            with self.assertRaises(PreparedSequenceError) as missing:
                prepare()
            self.assertIs(
                missing.exception.reason, SequenceUnavailableReason.SOURCE_UNAVAILABLE
            )
            self.bundle.write_bytes(source)
            self.assertEqual(prepare(), self.output)
            self.output.write_bytes(original + b" ")
            with self.assertRaisesRegex(PreparedSequenceError, "Fish sequence changed"):
                prepare()
            self.output.unlink()
            with self.assertRaises(PreparedSequenceError):
                prepare()
            self.output.write_bytes(original)
            self.assertEqual(prepare(), self.output)
            cancelled.set()
            with self.assertRaises(PreparedSequenceCancelled):
                prepare()
            publish.assert_not_called()

    def test_prepared_story_uses_its_exact_bundle_and_chapters(self):
        write_story(self.story, source_bundle=self.bundle)
        started = []

        def publish(arguments):
            started.append(arguments)
            write_plan(
                Path(arguments[arguments.index("--output") + 1]),
                self.story,
                self.bundle,
            )

        plan = prepare_sequence_for_prepared_story(
            self.story,
            self.output,
            command=("publisher",),
            popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                arguments, publish
            ),
        )

        self.assertEqual(plan.path, self.output.resolve())
        self.assertEqual(started[0].count("--chapter"), 1)

    def test_runtime_keeps_the_published_plan_but_retries_after_a_bundle_change(self):
        write_story(self.story, source_bundle=self.bundle)
        digest = sha256_file(self.story)
        playback = SequencePreparation()

        def publish(arguments, *_args):
            output = Path(arguments[arguments.index("--output") + 1])
            write_plan(output, self.story, self.bundle)

        def prepare():
            return playback.prepare(self.story, self.output, digest, None, Event())

        with (
            patch.object(
                prepared_sequence,
                "reverse1999_live_sequence_command",
                return_value=("publisher",),
            ),
            patch.object(prepared_sequence, "_run", side_effect=publish) as run,
            patch.object(
                prepared_sequence, "reusable_file_signature", return_value=None
            ),
            patch.object(
                prepared_sequence,
                "load_live_sequence_snapshot",
                wraps=prepared_sequence.load_live_sequence_snapshot,
            ) as parse,
        ):
            self.assertEqual(prepare(), self.output)
            self.assertEqual(prepare(), self.output)
            run.assert_called_once()
            parse.assert_called_once()
            self.bundle.write_bytes(b"edited bundle")
            self.assertEqual(prepare(), self.output)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(parse.call_count, 2)
            self.assertEqual(playback.sequence.source_sha256, sha256_file(self.bundle))

    def test_runtime_rejects_replacement_during_publication(self):
        write_story(self.story, source_bundle=self.bundle)
        replace_file = prepared_sequence.os.replace

        def replace_and_change(candidate, output):
            replace_file(candidate, output)
            if Path(output) == self.output.resolve():
                self.output.write_bytes(b"{}")

        def publish(arguments):
            write_plan(
                Path(arguments[arguments.index("--output") + 1]),
                self.story,
                self.bundle,
            )

        with (
            patch.object(
                prepared_sequence.os, "replace", side_effect=replace_and_change
            ),
            self.assertRaisesRegex(PreparedSequenceError, "changed during publication"),
        ):
            prepare_sequence_for_prepared_story(
                self.story,
                self.output,
                command=("publisher",),
                popen_factory=lambda args, **_kwargs: FinishedPublisher(args, publish),
            )

    def test_replaces_stale_plan_with_selected_exact_inputs(self):
        stale_bundle = self.root / "old-story.dat"
        stale_bundle.write_bytes(b"old")
        write_plan(self.output, self.story, stale_bundle)
        started = []

        def publish(arguments):
            started.append(arguments)
            write_plan(
                Path(arguments[arguments.index("--output") + 1]),
                self.story,
                self.bundle,
            )

        plan = prepare_reverse1999_sequence(
            self.story,
            self.bundle,
            ("314501",),
            self.output,
            command=("publisher",),
            popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                arguments, publish
            ),
        )

        self.assertEqual(plan.source_extract_sha256, sha256_file(self.bundle))
        self.assertEqual(started[0][:1], ("publisher",))
        self.assertEqual(
            started[0][started[0].index("--story-index") + 1], str(self.story.resolve())
        )
        self.assertEqual(
            started[0][started[0].index("--bundle") + 1], str(self.bundle.resolve())
        )
        self.assertEqual(started[0].count("--chapter"), 1)

    def test_rejects_manual_branch_or_gap_without_replacing_output(self):
        for mode in ("branch", "gap"):
            with self.subTest(mode=mode):
                output = self.root / f"{mode}.json"

                def publish(arguments, mode=mode):
                    write_plan(
                        Path(arguments[arguments.index("--output") + 1]),
                        self.story,
                        self.bundle,
                        mode=mode,
                    )

                with self.assertRaisesRegex(PreparedSequenceError, "manual boundary"):
                    prepare_reverse1999_sequence(
                        self.story,
                        self.bundle,
                        ("314501",),
                        output,
                        command=("publisher",),
                        popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                            arguments, publish
                        ),
                    )
                self.assertFalse(output.exists())

    def test_context_accepts_branch_and_automatic_setup_preserves_its_saved_plan(self):
        write_story(self.story, source_bundle=self.bundle)

        def publish(arguments):
            write_plan(
                Path(arguments[arguments.index("--output") + 1]),
                self.story,
                self.bundle,
                mode="branch",
            )

        def publisher(arguments, **_kwargs):
            return FinishedPublisher(arguments, publish)

        plan = prepare_sequence_for_prepared_story(
            self.story,
            self.output,
            command=("publisher",),
            popen_factory=publisher,
            require_automatic=False,
        )
        self.assertEqual(plan.events["reverse1999:314501:event:1"].control, "manual")
        saved = self.output.read_bytes()

        with self.assertRaisesRegex(PreparedSequenceError, "manual boundary"):
            prepare_sequence_for_prepared_story(
                self.story,
                self.output,
                command=("publisher",),
                popen_factory=publisher,
            )
        self.assertEqual(self.output.read_bytes(), saved)

        unused_publisher = Mock()
        reused = prepare_sequence_for_prepared_story(
            self.story,
            self.output,
            command=("publisher",),
            popen_factory=unused_publisher,
            require_automatic=False,
        )
        self.assertEqual(reused, plan)
        unused_publisher.assert_not_called()

    def test_rejects_malformed_publisher_output_without_replacing_output(self):
        def publish(arguments):
            Path(arguments[arguments.index("--output") + 1]).write_text(
                "{}", encoding="utf-8"
            )

        with self.assertRaisesRegex(
            PreparedSequenceError, "Invalid live-sequence plan"
        ):
            prepare_reverse1999_sequence(
                self.story,
                self.bundle,
                ("314501",),
                self.output,
                command=("publisher",),
                popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                    arguments, publish
                ),
            )
        self.assertFalse(self.output.exists())

    def test_malformed_output_preserves_primary_when_staging_cleanup_fails(self):
        real_temporary_directory = tempfile.TemporaryDirectory
        cleanup_error = OSError("staging cleanup failed")

        def temporary_directory(*args, **kwargs):
            directory = real_temporary_directory(*args, **kwargs)
            if kwargs.get("prefix") == f".{self.output.name}-":
                cleanup = directory.cleanup

                def failing_cleanup():
                    cleanup()
                    raise cleanup_error

                directory.cleanup = failing_cleanup
            return directory

        def publish(arguments):
            Path(arguments[arguments.index("--output") + 1]).write_text(
                "{}", encoding="utf-8"
            )

        with (
            patch("vntts.cleanup.TemporaryDirectory", side_effect=temporary_directory),
            self.assertRaisesRegex(
                PreparedSequenceError, "Invalid live-sequence plan"
            ) as caught,
        ):
            prepare_reverse1999_sequence(
                self.story,
                self.bundle,
                ("314501",),
                self.output,
                command=("publisher",),
                popen_factory=lambda arguments, **_kwargs: FinishedPublisher(
                    arguments, publish
                ),
            )

        self.assertIn("staging cleanup failed", " ".join(caught.exception.__notes__))
        self.assertFalse(self.output.exists())

    def test_cancellation_terminates_publisher_without_publishing_output(self):
        cancellation = Event()
        process = CancellingPublisher(cancellation)

        with self.assertRaises(PreparedSequenceCancelled) as caught:
            prepare_reverse1999_sequence(
                self.story,
                self.bundle,
                ("314501",),
                self.output,
                command=("publisher",),
                cancellation=cancellation,
                popen_factory=lambda *_arguments, **_kwargs: process,
            )

        self.assertIs(caught.exception.reason, SequenceUnavailableReason.CANCELLED)
        self.assertTrue(process.terminated)
        self.assertFalse(self.output.exists())

    def test_missing_source_and_missing_publisher_have_distinct_reasons(self):
        with self.assertRaises(PreparedSequenceError) as caught:
            prepare_reverse1999_sequence(
                self.story, self.bundle, ("314501",), self.output, command=()
            )
        self.assertIs(
            caught.exception.reason, SequenceUnavailableReason.PUBLISHER_UNAVAILABLE
        )
        self.bundle.unlink()
        with self.assertRaises(PreparedSequenceError) as caught:
            prepare_reverse1999_sequence(
                self.story, self.bundle, ("314501",), self.output, command=()
            )
        self.assertIs(
            caught.exception.reason, SequenceUnavailableReason.SOURCE_UNAVAILABLE
        )

    def test_frozen_build_uses_planned_worker_flag(self):
        with (
            patch.object(prepared_sequence.shutil, "which", return_value=None),
            patch.object(
                prepared_sequence.importlib.util, "find_spec", return_value=object()
            ),
            patch.object(sys, "frozen", True, create=True),
        ):
            self.assertEqual(
                reverse1999_live_sequence_command(),
                (sys.executable, "--prepared-sequence-worker"),
            )


if __name__ == "__main__":
    unittest.main()
