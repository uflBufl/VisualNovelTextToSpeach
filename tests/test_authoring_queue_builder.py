import hashlib
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts import (
    StoryIndexDocument,
    StoryIndexError,
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
    load_story_index_document,
    write_story_index_document,
)
from vntts_artifacts.hashing import text_sha256
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    load_voice_manifest,
    write_voice_manifest,
)

import vntts.authoring.queue_builder as builder
from tests.authoring_fixtures import (
    queue_builder_story_metadata as story_metadata,
)
from tests.authoring_fixtures import (
    queue_builder_story_record as story_record,
)
from tests.authoring_fixtures import (
    write_queue_builder_inputs as write_inputs,
)
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts.audio.wav import pcm16_mono_layout
from vntts.authoring.audio_events import AUDIO_EVENT_PLAN_FIELD, STORY_AUDIO_CUES_FIELD
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.queue_builder import (
    GenerationQueueBuildError,
    inspect_generation_queue,
    plan_generation_queue,
    publish_generation_queue,
)


def story_audio_cue():
    return {
        "cue_index": 1,
        "source_audio_id": "25500117",
        "parameter_code_1": 0,
        "localized_parameter_2": 0.0,
        "parameter_code_3": 1,
        "scalar_parameter_4": 1.0,
        "localized_parameter_5": 0.0,
        "parameter_code_6": 1,
        "audio_status": "configured_unavailable",
        "audio_reason": "bank_not_installed",
        "source_audio_status": "unavailable",
        "source_event": "play_activitystorysfx_stream",
        "source_bank": "activity-story-sfx.bnk",
        "source_media_ids": [],
        "available_media_ids": [],
    }


class AuthoringQueueBuilderTest(unittest.TestCase):
    def test_preflight_counts_reference_free_presets_for_pocket_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story, manifest = write_inputs(root, [story_record("line-1", "absent")])
            document = json.loads(manifest.read_text())
            document["voices"][0]["speaker"] = "alba"
            document["voices"][0].pop("references")
            manifest.write_text(json.dumps(document), encoding="utf-8")
            for backend, expected in (("pocket-tts", 1), ("qwen-tts", 0)):
                with (
                    self.subTest(backend=backend),
                    redirect_stdout(io.StringIO()) as stdout,
                ):
                    result = authoring_main(
                        [
                            "preflight-queue",
                            "--story-index",
                            str(story),
                            "--voice-manifest",
                            str(manifest),
                            "--backend",
                            backend,
                        ]
                    )
                    self.assertEqual(result, 0)
                    summary = json.loads(stdout.getvalue())["summary"]
                    self.assertEqual(summary["ready"], expected)
                    self.assertEqual(summary["missing_reference"], 1 - expected)

    def test_inspection_rejects_surrogate_source_extensions_without_writes(self):
        for phase in ("metadata", "record", "voice-alias"):
            with self.subTest(phase=phase), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                story, manifest = write_inputs(root, [story_record("line-1", "absent")])
                if phase == "voice-alias":
                    document = json.loads(manifest.read_text())
                    document["voices"][1]["aliases"] = ["\ud800"]
                    manifest.write_text(json.dumps(document), encoding="utf-8")
                    label = "Source voice-manifest entries"
                else:
                    rows = [json.loads(row) for row in story.read_text().splitlines()]
                    rows[0 if phase == "metadata" else 1]["producer_extension"] = {
                        "label": "\ud800"
                    }
                    story.write_text(
                        "\n".join(json.dumps(row, sort_keys=True) for row in rows)
                        + "\n",
                        encoding="utf-8",
                    )
                    label = "Source story-index document"
                before = {
                    path: path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file()
                }

                with self.assertRaisesRegex(
                    GenerationQueueBuildError,
                    f"{label} contains invalid UTF-8 text",
                ) as caught:
                    inspect_generation_queue(story, manifest)

                self.assertIsInstance(caught.exception.__cause__, UnicodeEncodeError)
                self.assertEqual(
                    {
                        path: path.read_bytes()
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    before,
                )

    def test_unicode_source_extensions_preserve_inputs_and_canonical_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            record = story_record(
                "line-1", "absent", producer_extension={"label": "реплика 音声"}
            )
            story, manifest = write_inputs(root, [record])
            rows = [json.loads(row) for row in story.read_text().splitlines()]
            rows[0]["producer_extension"] = {"label": "источник 音声"}
            story.write_text(
                "\n".join(
                    json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows
                )
                + "\n",
                encoding="utf-8",
            )
            document = json.loads(manifest.read_text())
            document["voices"][1]["aliases"] = ["запасной 音声"]
            manifest.write_text(
                json.dumps(document, ensure_ascii=False), encoding="utf-8"
            )
            _manifest, entries = load_voice_manifest(manifest)
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }

            plan = inspect_generation_queue(story, manifest)
            output = publish_generation_queue(plan, root / "queue.jsonl")
            queue = VoiceGenerationQueue.load(output)

            self.assertEqual(
                plan.metadata["source_story_index_document_sha256"],
                builder.canonical_document_sha256(
                    {"metadata": rows[0], "records": rows[1:]}
                ),
            )
            self.assertEqual(
                queue.items[0].document["producer_extension"],
                record["producer_extension"],
            )
            self.assertEqual(entries[1].aliases, ("запасной 音声",))
            self.assertEqual(
                plan.metadata["source_voice_manifest_entries_sha256"],
                builder.canonical_document_sha256(
                    [
                        {
                            "character": entry.character,
                            "speaker": entry.speaker,
                            "aliases": list(entry.aliases),
                            "references": list(entry.references),
                        }
                        for entry in entries
                    ]
                ),
            )
            self.assertEqual({path: path.read_bytes() for path in before}, before)

    def test_source_replacement_after_capture_is_refused_during_inspection(self):
        for source_name in ("story", "manifest"):
            with self.subTest(source=source_name), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                story_path, manifest_path = write_inputs(
                    root, [story_record("line-1", "absent")]
                )
                source = story_path if source_name == "story" else manifest_path
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["voices"][0]["character"] = "Replacement Ada"
                read_bytes = builder.read_regular_bytes
                captured = False

                def replace_after_capture(path):
                    nonlocal captured
                    payload = read_bytes(path)
                    if path == source and not captured:
                        captured = True
                        if source_name == "story":
                            write_story_index_document(
                                source,
                                story_metadata(),
                                [story_record("line-2", "absent")],
                            )
                        else:
                            write_voice_manifest(source, manifest)
                    return payload

                with (
                    patch.object(builder, "read_regular_bytes", replace_after_capture),
                    self.assertRaisesRegex(
                        GenerationQueueBuildError, "changed during queue planning"
                    ),
                ):
                    inspect_generation_queue(story_path, manifest_path)
                self.assertTrue(captured)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_inspection_captures_refuse_fifo_preserve_inputs_and_recover(self):
        for role in ("story", "manifest"):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                story, manifest = write_inputs(root, [story_record("line-1", "absent")])
                selected = story if role == "story" else manifest
                selected.chmod(0o444)
                mode = selected.stat().st_mode
                before = {
                    path: path.read_bytes()
                    for path in root.rglob("*")
                    if path.is_file()
                }
                original = builder.read_regular_bytes
                refused = []

                def capture(candidate):
                    if Path(candidate) != selected:
                        return original(candidate)
                    gate: RegularFileGate = {"path": selected, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original(candidate)
                    refused.append(caught.exception)
                    raise caught.exception

                error_type = (
                    StoryIndexError if role == "story" else GenerationQueueBuildError
                )
                with (
                    patch.object(builder, "read_regular_bytes", capture),
                    self.assertRaisesRegex(error_type, "regular file") as caught,
                ):
                    inspect_generation_queue(story, manifest)
                self.assertEqual(len(refused), 1)
                cause = caught.exception.__cause__
                if role == "manifest":
                    cause = cause.__cause__
                self.assertIs(cause, refused[0])
                self.assertEqual(
                    {
                        path: path.read_bytes()
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    before,
                )
                self.assertEqual(selected.stat().st_mode, mode)
                plan = inspect_generation_queue(story, manifest)
                self.assertEqual(
                    plan.metadata["source_story_index_sha256"],
                    hashlib.sha256(before[story]).hexdigest(),
                )
                self.assertEqual(
                    plan.metadata["source_voice_manifest_sha256"],
                    hashlib.sha256(before[manifest]).hexdigest(),
                )
                self.assertEqual(len(plan.items), 1)
                self.assertEqual(
                    {
                        path: path.read_bytes()
                        for path in root.rglob("*")
                        if path.is_file()
                    },
                    before,
                )

    def test_only_needed_references_are_probed_once_per_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "unavailable")]
            )
            with patch(
                "vntts.authoring.queue_builder.pcm16_mono_layout",
                wraps=pcm16_mono_layout,
            ) as probe:
                plan = inspect_generation_queue(story_path, manifest_path)
                probe.assert_not_called()
                self.assertEqual(plan.summary.recoverable_source_audio, 1)

                write_story_index_document(
                    story_path,
                    story_metadata(),
                    [
                        story_record("line-1", "absent"),
                        story_record(
                            "line-2",
                            "absent",
                            speaker="Narrator",
                            voice_character="Narrator",
                        ),
                        story_record("line-3", "absent"),
                    ],
                )
                plan = inspect_generation_queue(story_path, manifest_path)
                self.assertEqual(plan.summary.ready, 3)
                probe.assert_called_once_with(
                    (root / "references" / "ada.wav").resolve()
                )

                reference = root / "references" / "ada.wav"
                for bad in (b"not a WAV", reference.read_bytes()[:-1]):
                    probe.reset_mock()
                    reference.write_bytes(bad)
                    plan = inspect_generation_queue(story_path, manifest_path)
                    self.assertEqual(plan.summary.ready, 0)
                    self.assertEqual(plan.summary.missing_reference, 3)
                    probe.assert_called_once_with(reference.resolve())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_reference_swapped_to_fifo_is_unavailable_for_one_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            story, manifest = write_inputs(root, [story_record("line-1", "absent")])
            reference = root / "references" / "ada.wav"
            gate: RegularFileGate = {"path": reference, "armed": True}
            with swap_at_acquisition(self, gate):
                plan = inspect_generation_queue(story, manifest)
                self.assertEqual(plan.summary.missing_reference, 1)
            self.assertEqual(inspect_generation_queue(story, manifest).summary.ready, 1)

    def test_unused_typed_reference_must_stay_inside_manifest_directory(self):
        with TemporaryDirectory() as directory:
            story_path, manifest_path = write_inputs(
                Path(directory), [story_record("line-1", "unavailable")]
            )
            document = StoryIndexDocument.load(story_path)
            entries = (
                VoiceManifestEntry(
                    character="Unused",
                    speaker="unused",
                    aliases=(),
                    references=("../outside.wav",),
                ),
            )
            with patch("vntts.authoring.queue_builder.pcm16_mono_layout") as probe:
                with self.assertRaisesRegex(GenerationQueueBuildError, "inside"):
                    plan_generation_queue(document, entries, manifest_path)
                probe.assert_not_called()

    def test_partial_source_audio_is_queued_for_complete_text_generation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root,
                [
                    story_record(
                        "line-1",
                        "available",
                        source_audio_duration_seconds=1.0,
                        source_audio_duration_media_id=7,
                        source_audio_duration_media_sha256="c" * 64,
                        source_audio_duration_sample_rate=24000,
                        source_audio_duration_sample_count=24000,
                        source_audio_duration_decoder="synthetic",
                        source_media_ids=[7],
                        available_media_ids=[7],
                        source_audio_completeness="partial",
                        source_audio_completeness_reason="asr-transcript-mismatch",
                        source_audio_semantic_evidence_id="a" * 64,
                        source_audio_semantic_evidence_entry_id="b" * 64,
                    ),
                    story_record(
                        "line-2",
                        "available",
                        source_audio_completeness="full",
                    ),
                    story_record(
                        "line-3",
                        "available",
                        source_audio_completeness="unknown",
                    ),
                ],
            )

            with patch(
                "vntts.authoring.queue_builder._validated_source_audio_coverage",
                return_value={"line-1": "partial"},
            ):
                document = load_story_index_document(story_path)
                document.metadata["source_audio_completion"] = (
                    "verified-media-duration-seconds"
                )
                entries = load_voice_manifest(manifest_path)[1]
                plan = plan_generation_queue(document, entries, manifest_path)
                partial_only = plan_generation_queue(
                    document,
                    entries,
                    manifest_path,
                    partial_source_audio_only=True,
                )
            published = VoiceGenerationQueue.load(
                publish_generation_queue(partial_only, root / "partial-queue.jsonl")
            )

        self.assertEqual(len(plan.items), 3)
        self.assertEqual(plan.items[0]["action"], "generate")
        self.assertEqual(plan.items[0]["source_audio_status"], "available")
        self.assertEqual(plan.items[0]["source_audio_completeness"], "partial")
        self.assertEqual(plan.items[0]["source_audio_semantic_evidence_id"], "a" * 64)
        self.assertEqual(plan.summary.partial_source_audio, 1)
        self.assertEqual(plan.summary.ready, 3)
        self.assertEqual(plan.summary.skipped_available, 0)
        self.assertEqual(plan.metadata["partial_source_audio_count"], 1)
        self.assertEqual([item["line_id"] for item in partial_only.items], ["line-1"])
        self.assertTrue(partial_only.metadata["filters"]["partial_source_audio_only"])
        self.assertEqual(published.items[0].source_audio_status, "available")

    def test_inline_audio_event_plan_is_additive_and_canonical(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            text = "N-No! *gurgle*"
            story_path, manifest_path = write_inputs(
                root,
                [
                    story_record(
                        "line-1",
                        "absent",
                        text=text,
                        text_sha256=text_sha256(text),
                        **{STORY_AUDIO_CUES_FIELD: [story_audio_cue()]},
                    )
                ],
            )

            plan = inspect_generation_queue(story_path, manifest_path)
            item = plan.items[0]

        self.assertEqual(item["text"], text)
        self.assertEqual(item["text_sha256"], text_sha256(text))
        self.assertEqual(item[AUDIO_EVENT_PLAN_FIELD]["spoken_text"], "N-No!")
        self.assertEqual(
            item[AUDIO_EVENT_PLAN_FIELD]["events"][0]["kind"], "human-gurgle"
        )
        self.assertEqual(item[AUDIO_EVENT_PLAN_FIELD]["story_audio_cue_count"], 1)
        self.assertEqual(
            item[AUDIO_EVENT_PLAN_FIELD]["story_audio_cues_sha256"],
            builder.canonical_document_sha256([story_audio_cue()]),
        )
        self.assertEqual(item[STORY_AUDIO_CUES_FIELD], [story_audio_cue()])
        self.assertEqual(plan.summary.audio_event_composition, 1)
        self.assertEqual(plan.summary.ready, 0)

    def test_invalid_story_audio_cue_provenance_fails_before_queue_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root,
                [
                    story_record(
                        "line-1",
                        "absent",
                        **{STORY_AUDIO_CUES_FIELD: [{"cue_index": 1}]},
                    )
                ],
            )

            with self.assertRaisesRegex(
                GenerationQueueBuildError,
                "Invalid story audio provenance.*source_audio_id is invalid",
            ):
                inspect_generation_queue(story_path, manifest_path)

    def test_source_cannot_spoof_reserved_audio_event_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root,
                [
                    story_record(
                        "line-1",
                        "absent",
                        **{AUDIO_EVENT_PLAN_FIELD: {"spoofed": True}},
                    )
                ],
            )

            with self.assertRaisesRegex(
                GenerationQueueBuildError, "reserved audio-event plan"
            ):
                inspect_generation_queue(story_path, manifest_path)

    def test_exact_unknown_voice_character_is_planned_as_narrator(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root,
                [
                    story_record(
                        "line-1",
                        "absent",
                        speaker="???",
                        voice_character="Ada Alias",
                    )
                ],
            )

            plan = inspect_generation_queue(story_path, manifest_path)

        self.assertEqual(plan.items[0]["speaker"], "???")
        self.assertEqual(plan.items[0]["voice_character"], "Narrator")
        self.assertEqual(plan.summary.ready, 1)
        self.assertEqual(plan.summary.missing_reference, 0)

    def test_collection_preflight_applies_canonical_policy_and_preserves_extensions(
        self,
    ):
        records = [
            story_record("line-1", "absent"),
            story_record("line-2", "available"),
            story_record("line-3", "unavailable"),
            story_record("line-4", "unknown"),
            story_record(
                "line-5",
                "absent",
                voice_character="No Local Reference",
                action="producer-must-not-override",
                queue_id="producer-must-not-override",
            ),
            story_record("line-6", "absent", speakable=False, kind="sound_effect"),
            story_record("line-7", "absent", collection="side"),
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(root, records)
            plan = inspect_generation_queue(
                story_path,
                manifest_path,
                collection_ids=("main",),
                unknown_action="manual_review",
                generated_at="2026-08-16T13:00:00+00:00",
            )
            output = publish_generation_queue(plan, root / "queue.jsonl")
            queue = VoiceGenerationQueue.load(output)
            story_hash = hashlib.sha256(story_path.read_bytes()).hexdigest()
            manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

        self.assertEqual(
            plan.summary.to_dict(),
            {
                "story_records": 7,
                "selected_records": 6,
                "queue_items": 5,
                "character_count": 2,
                "ready": 2,
                "missing_reference": 1,
                "recoverable_source_audio": 1,
                "manual_review": 1,
                "partial_source_audio": 0,
                "audio_event_composition": 0,
                "skipped_available": 0,
                "skipped_unspeakable": 1,
                "skipped_unselected": 1,
                "action_counts": {
                    "generate": 3,
                    "manual_review": 1,
                    "prefer_source_audio": 1,
                },
                "source_audio_status_counts": {
                    "absent": 2,
                    "available": 1,
                    "unavailable": 1,
                    "unknown": 1,
                },
                "missing_reference_characters": ["No Local Reference"],
            },
        )
        self.assertEqual(
            [item.line_id for item in queue.items],
            ["line-1", "line-2", "line-3", "line-4", "line-5"],
        )
        self.assertEqual(queue.items[0].voice_character, "Ada")
        self.assertEqual(queue.items[0].document["emotion"], {"primary": "quiet"})
        self.assertEqual(
            queue.items[0].document["prompt_adapters"], {"generic": "Speak softly."}
        )
        self.assertEqual(queue.items[0].document["context"], {"scene": "observatory"})
        self.assertEqual(queue.items[-1].action, "generate")
        self.assertEqual(
            queue.items[-1].queue_id,
            f"line-5:{queue.items[-1].text_sha256[:16]}",
        )
        self.assertEqual(queue.metadata["filters"]["collection_ids"], ["main"])
        self.assertEqual(
            queue.metadata["source_story_index_sha256"],
            story_hash,
        )
        self.assertEqual(
            queue.metadata["source_voice_manifest_sha256"],
            manifest_hash,
        )

    def test_unknown_source_audio_requires_an_explicit_policy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "unknown")]
            )
            with self.assertRaisesRegex(
                VoiceGenerationQueueError, "explicit unknown_action"
            ):
                inspect_generation_queue(story_path, manifest_path)
            resolved = inspect_generation_queue(
                story_path,
                manifest_path,
                unknown_action="resolve_audio",
            )

        self.assertEqual(resolved.items[0]["action"], "resolve_audio")
        self.assertEqual(resolved.summary.recoverable_source_audio, 1)
        self.assertEqual(resolved.summary.manual_review, 0)

    def test_collection_selection_rejects_unknown_and_empty_collections(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "absent")]
            )
            with self.assertRaisesRegex(
                StoryIndexError, "Unknown story-index collection_id"
            ):
                inspect_generation_queue(
                    story_path, manifest_path, collection_ids=("missing",)
                )
            with self.assertRaisesRegex(GenerationQueueBuildError, "non-empty"):
                inspect_generation_queue(story_path, manifest_path, collection_ids=())

    def test_preflight_is_read_only_and_build_cli_publishes_same_summary(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "absent")]
            )
            output = root / "queue.jsonl"
            before = {
                path: path.read_bytes() for path in root.rglob("*") if path.is_file()
            }
            preflight_stdout = io.StringIO()
            with redirect_stdout(preflight_stdout):
                result = authoring_main(
                    [
                        "preflight-queue",
                        "--story-index",
                        str(story_path),
                        "--voice-manifest",
                        str(manifest_path),
                        "--collection",
                        "main",
                    ]
                )
            self.assertEqual(result, 0)
            self.assertEqual(
                {path: path.read_bytes() for path in root.rglob("*") if path.is_file()},
                before,
            )
            build_stdout = io.StringIO()
            with redirect_stdout(build_stdout):
                result = authoring_main(
                    [
                        "build-queue",
                        "--story-index",
                        str(story_path),
                        "--voice-manifest",
                        str(manifest_path),
                        "--collection",
                        "main",
                        "--output",
                        str(output),
                    ]
                )

            self.assertEqual(result, 0)
            preflight = json.loads(preflight_stdout.getvalue())
            built = json.loads(build_stdout.getvalue())
            self.assertEqual(preflight["summary"]["ready"], 1)
            self.assertEqual(preflight["summary"], built["summary"])
            self.assertEqual(built["output"], str(output.resolve()))
            self.assertEqual(
                VoiceGenerationQueue.load(output).items[0].action, "generate"
            )

    def test_voice_manifest_must_use_current_validated_contract(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "absent")]
            )
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            del raw["version"]
            manifest_path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaisesRegex(
                GenerationQueueBuildError, "requires version 2"
            ):
                inspect_generation_queue(story_path, manifest_path)

    def test_non_integer_manifest_version_is_rejected_before_planning(self):
        for version in (2.0, True, "2", [], {}):
            with self.subTest(version=version), TemporaryDirectory() as directory:
                story_path, manifest_path = write_inputs(
                    Path(directory), [story_record("line-1", "absent")]
                )
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["version"] = version
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(
                    GenerationQueueBuildError, "Unsupported voice manifest version"
                ):
                    inspect_generation_queue(story_path, manifest_path)

    def test_unsafe_voice_reference_cannot_escape_preflight_or_publish_output(self):
        for reference in ("../outside.wav", "/absolute.wav", "..\\outside.wav"):
            with self.subTest(reference=reference), TemporaryDirectory() as directory:
                root = Path(directory)
                inputs = root / "inputs"
                inputs.mkdir()
                story_path, manifest_path = write_inputs(
                    inputs, [story_record("line-1", "absent")]
                )
                outside = root / "outside.wav"
                outside.write_bytes(b"outside")
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["voices"][0]["references"] = [reference]
                manifest_path.write_text(
                    json.dumps(manifest, sort_keys=True), encoding="utf-8"
                )
                output = root / "queue.jsonl"

                errors = io.StringIO()
                with self.assertRaises(SystemExit), redirect_stderr(errors):
                    authoring_main(
                        [
                            "build-queue",
                            "--story-index",
                            str(story_path),
                            "--voice-manifest",
                            str(manifest_path),
                            "--output",
                            str(output),
                        ]
                    )

                self.assertFalse(output.exists())
                self.assertRegex(errors.getvalue(), "POSIX-relative|manifest directory")

    def test_symlinked_voice_reference_cannot_leave_manifest_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            story_path, manifest_path = write_inputs(
                inputs, [story_record("line-1", "absent")]
            )
            outside = root / "outside-reference.wav"
            outside.write_bytes(b"outside")
            linked = inputs / "references" / "linked.wav"
            symlink_or_skip(linked, outside)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["voices"][0]["references"] = ["references/linked.wav"]
            write_voice_manifest(manifest_path, manifest)

            with self.assertRaisesRegex(GenerationQueueBuildError, "leaves"):
                inspect_generation_queue(story_path, manifest_path)

    def test_direct_typed_plan_is_publishable_and_binds_typed_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "absent")]
            )
            document = StoryIndexDocument.load(story_path)
            _manifest, entries = load_voice_manifest(manifest_path, allow_legacy=False)

            plan = plan_generation_queue(document, entries, manifest_path)
            output = publish_generation_queue(plan, root / "direct-queue.jsonl")
            queue = VoiceGenerationQueue.load(output)
            story_hash = hashlib.sha256(story_path.read_bytes()).hexdigest()
            manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

        self.assertEqual(queue.items[0].line_id, "line-1")
        self.assertEqual(plan.summary.ready, 1)
        self.assertEqual(plan.summary.missing_reference, 0)
        self.assertEqual(queue.metadata["source_story_index_sha256"], story_hash)
        self.assertEqual(queue.metadata["source_voice_manifest_sha256"], manifest_hash)

    def test_ready_requires_every_configured_reference_to_exist(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path, manifest_path = write_inputs(
                root, [story_record("line-1", "absent")]
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["voices"][0]["references"] = [
                "references/missing.wav",
                "references/ada.wav",
            ]
            write_voice_manifest(manifest_path, manifest)

            plan = inspect_generation_queue(story_path, manifest_path)

        self.assertEqual(plan.summary.ready, 0)
        self.assertEqual(plan.summary.missing_reference, 1)


if __name__ == "__main__":
    unittest.main()
