import hashlib
import json
import os
import shutil
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

from vntts_artifacts import write_story_index_document
from vntts_artifacts.atomic_io import atomic_write_json
from vntts_artifacts.audio import probe_pcm16_mono_wav, write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.live_sequence import write_live_sequence_plan
from vntts_artifacts.story_index import StoryIndexError, load_story_index_document
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

import vntts.audio.store as audio_store_module
import vntts.authoring.generation_state as generation_state
import vntts.pregeneration.jobs.queue as queue_module
import vntts.reading.sequence.chapters as sequence_chapters
import vntts.reading.sequence.prepare as prepared_sequence
from tests.bulk_generation_fixtures import (
    SyntheticRenderer,
    audio_samples,
    queue_item,
    write_queue,
)
from tests.pocket_model_fixtures import pocket_model_readiness
from tests.story_fixtures import semantic_evidence_document, semantic_evidence_entry
from tests.symlink_support import symlink_or_skip
from vntts.anecdote_speech import (
    ANECDOTE_SPEECH_FIELD,
    ANECDOTE_SPEECH_VERSION,
)
from vntts.audio.events import audio_event_plan_for_record, fish_audio_event_text
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    review_generation_item,
    run_bulk_generation,
)
from vntts.authoring.generation_fallback import authorize_live_fallback
from vntts.authoring.generation_lease import GenerationLease
from vntts.authoring.generation_manifest import (
    validate_success_file_with_speech_quality,
)
from vntts.authoring.generation_state import (
    load_generation_state,
    load_generation_state_from_snapshot,
    load_stable_generation_queue,
)
from vntts.authoring.missing_voice_policy import NARRATOR_ROLES, MissingVoicePolicy
from vntts.content_revision import reusable_file_signature
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.generation_database import state_path as generation_state_path
from vntts.pregeneration.contract import PlannedLiveFallback
from vntts.pregeneration.jobs.failures import accepted_preparation_line_ids
from vntts.pregeneration.jobs.pack import (
    OfflinePackError,
    OfflinePackPublisher,
    OfflinePreparationChanges,
    StoryAudioInspector,
)
from vntts.pregeneration.jobs.queue import (
    PregenerationInput,
    PregenerationInputStore,
    PregenerationQueueCancelled,
    PregenerationQueueError,
    _collect_effective_routes,
    _generation_input_identity,
    _generation_queue_routes,
    _may_have_saved_recordings,
    _queue_item_reuse_identities,
    _voice_content_identity,
    load_generation_input_metadata,
)
from vntts.pregeneration.jobs.setup import PregenerationJobStore
from vntts.pregeneration.jobs.voices import VoicePlanStore, _candidate_identity
from vntts.reading.content.story_index import inspect_story_index
from vntts.reading.sequence.prepare import PreparedSequenceError
from vntts.settings import AppSettings
from vntts.source_audio_semantics import (
    SEMANTIC_EVIDENCE_METHOD,
    SourceAudioSemanticEvidenceError,
    canonical_document_sha256,
    load_source_audio_semantic_evidence,
    project_source_audio_semantics,
    semantic_text_sha256,
    validate_source_audio_semantic_evidence,
    validate_story_semantic_evidence,
)
from vntts.speech.backends.fish.context import (
    FISH_CONTEXT_INSTRUCTION_FIELD,
    FISH_CONTEXT_VERSION,
)
from vntts.story_index_snapshot import load_story_index_snapshot
from vntts.voice_library import VoiceLibrary
from vntts.voices import CharacterVoiceRegistry, remember_voice_binding


class PocketRenderer(SyntheticRenderer):
    name = "pocket-tts"
    model_name = "pocket-tts"


def generate_prepared(prepared, renderer, **options):
    return run_bulk_generation(
        prepared.queue,
        prepared.output_directory,
        renderer,
        provider="pocket-tts",
        model="pocket-tts",
        generation_profile="default",
        retries=0,
        control_files={"voice_manifest": prepared.voice_manifest},
        narrator_character="Narrator",
        synthesis_character_overrides={
            role: "Narrator" for role in prepared.narrator_fallback_roles
        },
        missing_voice_policy=(
            MissingVoicePolicy(NARRATOR_ROLES, prepared.narrator_fallback_roles)
            if prepared.narrator_fallback_roles
            else MissingVoicePolicy()
        ),
        **options,
    )


def write_content(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "story-index.jsonl"
    write_story_index_document(
        path,
        {
            "game": "Reverse: 1999",
            "language": "en",
            "collections": [
                {
                    "collection_id": "selected",
                    "title": "Selected story",
                    "kind": "character-story",
                    "order": 1,
                },
                {
                    "collection_id": "later",
                    "title": "Later story",
                    "kind": "character-story",
                    "order": 2,
                },
            ],
        },
        [
            {
                "record_type": "line",
                "line_id": "original",
                "chapter": "1",
                "sequence": 1,
                "speaker": "Rhiannon",
                "voice_character": "Rhiannon",
                "text": "Original.",
                "kind": "dialogue",
                "collection_id": "selected",
                "source_audio_status": "available",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "rhiannon",
                "chapter": "1",
                "sequence": 2,
                "speaker": "Aderyn",
                "voice_character": "Rhiannon",
                "text": "Generate with Rhiannon.",
                "kind": "dialogue",
                "collection_id": "selected",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "hotelier",
                "chapter": "1",
                "sequence": 3,
                "speaker": "Hotelier",
                "voice_character": "Hotelier",
                "text": "Generate with narrator.",
                "kind": "dialogue",
                "collection_id": "selected",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "unknown",
                "chapter": "1",
                "sequence": 4,
                "speaker": "???",
                "voice_character": "Unknown",
                "text": "Narrator role.",
                "kind": "dialogue",
                "collection_id": "selected",
                "source_audio_status": "absent",
                "speakable": True,
            },
            {
                "record_type": "line",
                "line_id": "not-selected",
                "chapter": "2",
                "sequence": 1,
                "speaker": "Rhiannon",
                "voice_character": "Rhiannon",
                "text": "Do not include me.",
                "kind": "dialogue",
                "collection_id": "later",
                "source_audio_status": "absent",
                "speakable": True,
            },
        ],
    )
    return path


def write_manifest(root):
    references = root / "references"
    references.mkdir(parents=True, exist_ok=True)
    write_pcm16_wav(references / "rhiannon.wav", [0.0, 0.2, -0.2, 0.0], 16_000)
    write_pcm16_wav(references / "centurion.wav", [0.0, 0.3, -0.3, 0.0], 24_000)
    path = root / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "version": 2,
                "voices": [
                    {
                        "character": "Rhiannon",
                        "speaker": "rhiannon-v1",
                        "aliases": ["Aderyn"],
                        "references": ["references/rhiannon.wav"],
                    },
                    {
                        "character": "Centurion",
                        "speaker": "centurion-v1",
                        "aliases": [],
                        "references": ["references/centurion.wav"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def write_context_sequence(story_index, output, bundle, *, producer="fixture"):
    order = ["rhiannon", "original", "unknown", "hotelier"]
    events = [
        {
            "event_id": f"event:{index}",
            "sequence": index,
            "kind": "speech",
            "line_id": line_id,
            "control": "automatic" if index < len(order) else "terminal",
            "successors": [f"event:{index + 1}"] if index < len(order) else [],
        }
        for index, line_id in enumerate(order, 1)
    ]
    return write_live_sequence_plan(
        output,
        {
            "schema": "vntts.live-sequence-plan",
            "schema_version": 1,
            "game_id": "reverse1999",
            "producer": {"name": producer, "version": "1"},
            "story_index_sha256": sha256_file(story_index),
            "source_extract_sha256": sha256_file(bundle),
            "chapters": [
                {
                    "chapter": "1",
                    "entry_event_ids": ["event:1"],
                    "events": events,
                }
            ],
        },
        story_index,
    )


def publish_context_sequence(arguments, *_args, producer="fixture"):
    write_context_sequence(
        Path(arguments[arguments.index("--story-index") + 1]),
        Path(arguments[arguments.index("--output") + 1]),
        Path(arguments[arguments.index("--bundle") + 1]),
        producer=producer,
    )


def add_semantic_evidence(story_path):
    story = load_story_index_document(story_path)
    records = [record.to_record() for record in story.records]
    entries = []
    for index, line_id in enumerate(("original", "not-selected"), start=1):
        record = next(value for value in records if value["line_id"] == line_id)
        media_sha256 = hashlib.sha256(f"media-{index}".encode()).hexdigest()
        text_sha256 = hashlib.sha256(record["text"].encode()).hexdigest()
        record["text_sha256"] = text_sha256
        entry, entry_id = semantic_evidence_entry(
            line_id=line_id,
            text=record["text"],
            displayed_text_sha256=text_sha256,
            media_id=index,
            media_sha256=media_sha256,
            model_sha256="2" * 64,
        )
        record.update(
            source_audio_duration_media_sha256=media_sha256,
            source_audio_completeness="full",
            source_audio_completeness_reason="exact-normalized-asr-transcript",
            source_audio_semantic_evidence_entry_id=entry_id,
        )
        entries.append(entry)
    evidence, evidence_id = semantic_evidence_document(
        entries,
        model_sha256="2" * 64,
        source_story_index_sha256="3" * 64,
        generated_at="2026-08-31T00:00:00+00:00",
    )
    for record in records:
        if record.get("source_audio_semantic_evidence_entry_id") is not None:
            record["source_audio_semantic_evidence_id"] = evidence_id
    evidence_path = story_path.parent / "source-audio-semantic-evidence.json"
    atomic_write_json(evidence_path, evidence, sort_keys=True)
    metadata = dict(story.metadata)
    metadata["source_audio_semantics"] = {
        "evidence_id": evidence_id,
        "evidence_sha256": sha256_file(evidence_path),
        "method": SEMANTIC_EVIDENCE_METHOD,
        "selected_chapters": ["1", "2"],
        "applied_count": 2,
    }
    write_story_index_document(story_path, metadata, records)
    return story_path


class PregenerationInputStoreTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(pocket_model_readiness(False))

    def test_semantic_verdict_matches_the_transcript_and_preserves_authority(self):
        with TemporaryDirectory() as directory:
            story = add_semantic_evidence(write_content(Path(directory) / "content"))
            path = story.parent / "source-audio-semantic-evidence.json"
            original = json.loads(path.read_bytes())
            for observed in (
                original["entries"][0]["observed_transcript"],
                "Other words",
            ):
                for verdict in ("full", "partial", [], {}):
                    with self.subTest(observed=observed, verdict=verdict):
                        document = json.loads(json.dumps(original))
                        entry = document["entries"][0]
                        entry.update(
                            observed_transcript=observed,
                            normalized_observed_text_sha256=semantic_text_sha256(
                                observed
                            ),
                            verdict=verdict,
                            reason=(
                                "exact-normalized-asr-transcript"
                                if verdict == "full"
                                else "asr-transcript-mismatch"
                            ),
                            producer_extension={"keep": True},
                        )
                        entry["entry_id"] = canonical_document_sha256(
                            {
                                key: value
                                for key, value in entry.items()
                                if key not in {"entry_id", "source_line_ids"}
                            }
                        )
                        document["evidence_id"] = canonical_document_sha256(
                            {
                                key: value
                                for key, value in document.items()
                                if key not in {"evidence_id", "generated_at"}
                            }
                        )
                        expected = (
                            "full"
                            if entry["normalized_observed_text_sha256"]
                            == entry["normalized_displayed_text_sha256"]
                            else "partial"
                        )
                        if verdict == expected:
                            self.assertIs(
                                validate_source_audio_semantic_evidence(document),
                                document,
                            )
                            self.assertEqual(
                                entry["producer_extension"], {"keep": True}
                            )
                        else:
                            with self.assertRaisesRegex(
                                SourceAudioSemanticEvidenceError, "[Vv]erdict"
                            ):
                                validate_source_audio_semantic_evidence(document)

    def test_story_semantic_binding_rejects_malformed_ids_and_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = add_semantic_evidence(write_content(root / "content"))
            story = load_story_index_document(path)
            evidence_path = path.parent / "source-audio-semantic-evidence.json"
            evidence = load_source_audio_semantic_evidence(evidence_path)
            evidence_sha256 = sha256_file(evidence_path)
            for entry_id in ([], {}, 1):
                with self.subTest(entry_id=entry_id):
                    records = [record.to_record() for record in story.records]
                    record = next(
                        record for record in records if record["line_id"] == "original"
                    )
                    record["source_audio_semantic_evidence_entry_id"] = entry_id
                    write_story_index_document(path, story.metadata, records)
                    with self.assertRaisesRegex(
                        SourceAudioSemanticEvidenceError,
                        "Story semantic evidence changed",
                    ):
                        validate_story_semantic_evidence(
                            path, evidence_sha256, evidence
                        )
                    with self.assertRaisesRegex(
                        SourceAudioSemanticEvidenceError,
                        "Selected dialogue semantic entry ID",
                    ):
                        project_source_audio_semantics(story, records, root / "staging")
                    self.assertFalse((root / "staging").exists())
            for applied_count in (True, 2.0):
                with self.subTest(applied_count=applied_count):
                    metadata = dict(story.metadata)
                    metadata["source_audio_semantics"] = dict(
                        metadata["source_audio_semantics"], applied_count=applied_count
                    )
                    records = [record.to_record() for record in story.records]
                    if applied_count is True:
                        for record in records:
                            if record["line_id"] == "not-selected":
                                record.pop("source_audio_semantic_evidence_entry_id")
                    write_story_index_document(path, metadata, records)
                    with self.assertRaisesRegex(
                        SourceAudioSemanticEvidenceError, "applied count changed"
                    ):
                        validate_story_semantic_evidence(
                            path, evidence_sha256, evidence
                        )

    def test_story_semantic_binding_requires_line_provenance(self):
        with TemporaryDirectory() as directory:
            path = add_semantic_evidence(write_content(Path(directory) / "content"))
            story = load_story_index_document(path)
            evidence_path = path.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_bytes())
            evidence["entries"][0]["source_line_ids"] = ["unrelated-line"]
            evidence["evidence_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in evidence.items()
                    if key not in {"evidence_id", "generated_at"}
                }
            )
            atomic_write_json(evidence_path, evidence, sort_keys=True)
            metadata = dict(story.metadata)
            metadata["source_audio_semantics"] = dict(
                metadata["source_audio_semantics"],
                evidence_id=evidence["evidence_id"],
                evidence_sha256=sha256_file(evidence_path),
            )
            records = [record.to_record() for record in story.records]
            for record in records:
                if record.get("source_audio_semantic_evidence_entry_id") is not None:
                    record["source_audio_semantic_evidence_id"] = evidence[
                        "evidence_id"
                    ]
            write_story_index_document(path, metadata, records)
            with self.assertRaisesRegex(
                SourceAudioSemanticEvidenceError, "Story semantic evidence changed"
            ):
                load_source_audio_semantic_evidence(evidence_path, path)

    def test_semantic_evidence_rejects_invalid_utf8(self):
        with TemporaryDirectory() as directory:
            evidence = Path(directory) / "source-audio-semantic-evidence.json"
            evidence.write_bytes(b"\xff")
            with self.assertRaisesRegex(
                SourceAudioSemanticEvidenceError, "Unable to read"
            ):
                load_source_audio_semantic_evidence(evidence)

    def test_semantic_evidence_hash_matches_the_decoded_snapshot(self):
        with TemporaryDirectory() as directory:
            story = add_semantic_evidence(write_content(Path(directory) / "content"))
            evidence_path = story.parent / "source-audio-semantic-evidence.json"
            original = json.loads(evidence_path.read_text(encoding="utf-8"))
            replacement = story.parent / "replacement.json"
            changed = dict(original, generated_at="2026-09-01T00:00:00+00:00")
            atomic_write_json(replacement, changed, sort_keys=True)
            story_document = load_story_index_document(story)
            metadata = dict(story_document.metadata)
            metadata["source_audio_semantics"] = dict(
                metadata["source_audio_semantics"],
                evidence_sha256=sha256_file(replacement),
            )
            write_story_index_document(
                story,
                metadata,
                [record.to_record() for record in story_document.records],
            )
            original_json_loads = json.loads

            def replace_after_decode(value, *args, **kwargs):
                decoded = original_json_loads(value, *args, **kwargs)
                if replacement.exists():
                    replacement.replace(evidence_path)
                return decoded

            with (
                patch(
                    "vntts.source_audio_semantics.json.loads",
                    side_effect=replace_after_decode,
                ),
                self.assertRaisesRegex(
                    SourceAudioSemanticEvidenceError, "binding changed"
                ),
            ):
                load_source_audio_semantic_evidence(evidence_path, story)

            self.assertEqual(
                load_source_audio_semantic_evidence(evidence_path, story)[
                    "generated_at"
                ],
                changed["generated_at"],
            )

    def test_semantic_evidence_rejects_boolean_schema_version(self):
        with TemporaryDirectory() as temporary_directory:
            story = add_semantic_evidence(
                write_content(Path(temporary_directory) / "content")
            )
            evidence_path = story.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence["schema_version"] = True
            evidence["evidence_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in evidence.items()
                    if key not in {"evidence_id", "generated_at"}
                }
            )
            atomic_write_json(evidence_path, evidence, sort_keys=True)

            with self.assertRaisesRegex(
                SourceAudioSemanticEvidenceError,
                "Unsupported.*schema",
            ):
                load_source_audio_semantic_evidence(evidence_path)

    def test_semantic_evidence_requires_generation_timestamp(self):
        with TemporaryDirectory() as temporary_directory:
            story = add_semantic_evidence(
                write_content(Path(temporary_directory) / "content")
            )
            evidence_path = story.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence.pop("generated_at")
            atomic_write_json(evidence_path, evidence, sort_keys=True)

            with self.assertRaisesRegex(
                SourceAudioSemanticEvidenceError,
                "generation timestamp",
            ):
                load_source_audio_semantic_evidence(evidence_path)

    def test_semantic_evidence_rejects_non_string_source_line_ids(self):
        with TemporaryDirectory() as temporary_directory:
            story = add_semantic_evidence(
                write_content(Path(temporary_directory) / "content")
            )
            evidence_path = story.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            for source_line_ids in (["original", 1], [{}]):
                with self.subTest(source_line_ids=source_line_ids):
                    evidence["entries"][0]["source_line_ids"] = source_line_ids
                    atomic_write_json(evidence_path, evidence, sort_keys=True)
                    with self.assertRaisesRegex(
                        SourceAudioSemanticEvidenceError,
                        "source line IDs are invalid",
                    ):
                        load_source_audio_semantic_evidence(evidence_path)

    @pocket_model_readiness(True)
    def fixture(
        self,
        root,
        *,
        narrator=True,
        backend="pocket-tts",
        semantic_evidence=False,
        selected=("selected",),
    ):
        story = write_content(root / "content")
        if semantic_evidence:
            add_semantic_evidence(story)
        content = inspect_story_index(story)
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(content, selected)
        manifest = write_manifest(root / "voices")
        settings = AppSettings(
            speech_backend=backend,
        )
        library = VoiceLibrary(root / "library")
        if narrator:
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
        voice_plan = VoicePlanStore(jobs, voice_library=library).create(
            job, settings, manifest_path=manifest
        )
        return job, jobs, voice_plan, manifest

    @pocket_model_readiness(True)
    def test_selection_changes_reuse_semantic_lines_before_generation(self):
        for before_selection, after_selection in (
            (("selected",), ("selected", "later")),
            (("selected", "later"), ("selected",)),
            (("later", "selected"), ("selected", "later")),
        ):
            with (
                self.subTest(before=before_selection, after=after_selection),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                job, jobs, plan, manifest = self.fixture(
                    root, semantic_evidence=True, selected=before_selection
                )
                store = PregenerationInputStore(jobs)
                original = store.materialize(job, plan)
                generate_prepared(original, PocketRenderer())
                before = load_generation_state(
                    generation_state_path(original.output_directory),
                    original.queue,
                    validate_files=False,
                )
                old_queue_bytes = original.queue.read_bytes()
                catalog = root / "content/story-index.jsonl"
                if before_selection == ("selected",):
                    story = load_story_index_document(catalog)
                    records = [line.to_record() for line in story.records]
                    for record in records:
                        if record["line_id"] == "not-selected":
                            record["speaker"] = record["voice_character"] = "New role"
                    write_story_index_document(catalog, story.metadata, records)
                content = inspect_story_index(catalog)
                next_job = jobs.create_or_resume(content, after_selection)
                next_plan = VoicePlanStore(
                    jobs, voice_library=VoiceLibrary(root / "library")
                ).create(
                    next_job,
                    AppSettings(
                        speech_backend="pocket-tts",
                    ),
                    manifest_path=manifest,
                )
                with patch(
                    "vntts.pregeneration.jobs.queue.load_source_audio_semantic_evidence",
                    wraps=load_source_audio_semantic_evidence,
                ) as evidence_reads:
                    current = store.materialize(next_job, next_plan)
                # One current projection check and one binding read per input, not per line.
                self.assertLessEqual(evidence_reads.call_count, 3)
                if before_selection == ("selected",):
                    self.assertIn("New role", current.narrator_fallback_roles)
                    self.assertNotIn("New role", original.narrator_fallback_roles)
                after = load_generation_state(
                    generation_state_path(current.output_directory),
                    current.queue,
                    validate_files=False,
                )
                selected = {
                    item.queue_id
                    for item in VoiceGenerationQueue.load(current.queue).items
                }
                expected = before["items"].keys() & selected
                self.assertEqual(after["items"].keys(), expected)
                for queue_id in expected:
                    self.assertEqual(
                        after["items"][queue_id]["file_sha256"],
                        before["items"][queue_id]["file_sha256"],
                    )
                self.assertEqual(original.queue.read_bytes(), old_queue_bytes)
                restarted = PregenerationInputStore(PregenerationJobStore(jobs.root))
                self.assertEqual(restarted.materialize(next_job, next_plan), current)

    @pocket_model_readiness(True)
    def test_reopening_full_selection_replaces_only_failed_lines_with_approvals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, manifest = self.fixture(
                root, semantic_evidence=True, selected=("selected", "later")
            )
            store = PregenerationInputStore(jobs)
            full = store.materialize(job, plan)
            generate_prepared(
                full,
                PocketRenderer([RuntimeError("failed take")]),
            )
            target = generation_state_path(full.output_directory)
            before = load_generation_state(target, full.queue)["items"]
            key = next(k for k, item in before.items() if item["status"] == "failed")
            chapter = jobs.create_or_resume(
                inspect_story_index(root / "content/story-index.jsonl"), ("selected",)
            )
            chapter_plan = VoicePlanStore(
                jobs, voice_library=VoiceLibrary(root / "library")
            ).create(
                chapter,
                AppSettings(speech_backend="pocket-tts"),
                manifest_path=manifest,
            )
            first = store.materialize(chapter, chapter_plan)
            generate_prepared(first, PocketRenderer())
            second = store.materialize(
                chapter,
                replace(
                    chapter_plan,
                    groups=tuple(
                        replace(group, control_sha256="b" * 64)
                        for group in chapter_plan.groups
                    ),
                ),
            )
            earlier, later = sorted((first, second), key=lambda p: p.directory)
            review_generation_item(
                generation_state_path(earlier.output_directory), key, "rejected"
            )
            restarted = PregenerationInputStore(PregenerationJobStore(jobs.root))
            self.assertEqual(restarted.materialize(job, plan), full)
            self.assertEqual(load_generation_state(target, full.queue)["items"], before)
            source = generation_state_path(later.output_directory)
            review_generation_item(source, key, "approved")
            source_state = load_generation_state(source, later.queue)
            source_recording = source_state["items"][key]
            source_recording["story_retake"] = {
                "schema_version": 1,
                "queue_sha256": later.queue_sha256,
                "audio_sha256": source_recording["file_sha256"],
                "previous_result": before[key],
                "result_sha256": canonical_document_sha256(before[key]),
            }
            generation_state.write_generation_state(source, source_state)
            reopened = restarted.materialize(job, plan, defer_recordings=True)
            forecast = OfflinePackPublisher().inspect_changes(
                job, reopened, prepared_by=restarted
            )
            self.assertEqual(
                (forecast.failed, forecast.new, forecast.reused), (0, 0, len(before))
            )
            self.assertEqual(load_generation_state(target, full.queue)["items"], before)
            restarted.prepare_output(reopened)
            after = load_generation_state(target, full.queue)["items"]
            self.assertEqual(after[key]["status"], "approved")
            self.assertEqual(after, before | {key: after[key]})
            self.assertNotIn("story_retake", after[key])
            self.assertEqual(
                after[key]["reused_recording"]["previous_result"], before[key]
            )
            self.assertEqual(
                accepted_preparation_line_ids(full), {before[key]["line_id"]}
            )
            self.assertTrue(
                (full.output_directory / after[key]["path"]).samefile(
                    later.output_directory / source_recording["path"]
                )
            )

    def test_saved_gguf_automatic_fallback_uses_original_settings_and_selected_lines(
        self,
    ):
        from vntts.speech.backends.fish.model import MODEL_GGUF, MODEL_GGUF_Q8

        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, _, manifest = self.fixture(
                root, backend="fish-s2-pro", selected=("selected", "later")
            )
            settings = AppSettings(speech_backend="fish-s2-pro", tts_model=MODEL_GGUF)
            plans = VoicePlanStore(jobs, voice_library=VoiceLibrary(root / "library"))
            store = PregenerationInputStore(jobs)
            plan = plans.create(job, settings, manifest_path=manifest)
            full = store.materialize(job, plan)

            def generate(inputs, outcomes=(), *, voice_plan=plan):
                renderer = SyntheticRenderer(outcomes)
                renderer.name = voice_plan.synthesis_backend
                renderer.model_name = voice_plan.recording_model
                return run_bulk_generation(
                    inputs.queue,
                    inputs.output_directory,
                    renderer,
                    provider=renderer.name,
                    model=renderer.model_name,
                    generation_profile=voice_plan.synthesis_profile,
                    retries=0,
                    control_files={"voice_manifest": inputs.voice_manifest},
                )

            target = generate(full, [RuntimeError("failed take")] * 2).state
            before = load_generation_state(target, full.queue)["items"]
            keys = [k for k, item in before.items() if item["status"] == "failed"]
            key, other = keys
            authorize_live_fallback(
                target,
                full.queue,
                key,
                reason="automatic_recovery_exhausted",
                model="pocket-tts",
                planned=PlannedLiveFallback(
                    key, "backend_diagnosis", canonical_document_sha256(before[key])
                ),
            )
            saved = load_generation_state(target, full.queue)["items"]
            self.assertEqual(saved[key]["model"], plan.recording_model)
            chapter = jobs.create_or_resume(
                inspect_story_index(root / "content/story-index.jsonl"), ("selected",)
            )
            selected = frozenset({saved[key]["line_id"]})
            different = plans.create(
                chapter,
                settings.updated(tts_model=MODEL_GGUF_Q8),
                manifest_path=manifest,
            )
            q8 = store.materialize(chapter, different)
            wrong_model = generate(q8, voice_plan=different).state
            review_generation_item(wrong_model, key, "approved")
            self.assertFalse(store.reuse_approved_recordings(full, line_ids=selected))
            self.assertEqual(load_generation_state(target, full.queue)["items"], saved)
            part = store.materialize(
                chapter, plans.create(chapter, settings, manifest_path=manifest)
            )
            source = generate(part).state
            for candidate in keys:
                review_generation_item(source, candidate, "approved")
            restarted = PregenerationInputStore(PregenerationJobStore(jobs.root))
            reopened = restarted.load_for_review(job.job_id, full.identity)
            self.assertEqual(
                restarted.reuse_approved_recordings(reopened, line_ids=selected),
                selected,
            )
            after = load_generation_state(target, full.queue)["items"]
            self.assertEqual(after[key]["status"], "approved")
            self.assertEqual(after[other], saved[other])
            self.assertEqual(accepted_preparation_line_ids(reopened), selected)
            self.assertFalse(
                restarted.reuse_approved_recordings(reopened, line_ids=selected)
            )

            def schedule_retry_before_lease(*args, **kwargs):
                state = load_generation_state(target, full.queue)
                state["items"][other]["fish_retry_pending"] = True
                generation_state.write_generation_state(target, state)
                return GenerationLease(*args, **kwargs)

            retry_line = frozenset({saved[other]["line_id"]})
            with patch(
                "vntts.pregeneration.jobs.queue.GenerationLease",
                side_effect=schedule_retry_before_lease,
            ) as acquire:
                self.assertFalse(
                    restarted.reuse_approved_recordings(reopened, line_ids=retry_line)
                )
                acquire.assert_called_once()
            self.assertFalse(
                restarted.reuse_approved_recordings(reopened, line_ids=retry_line)
            )
            self.assertTrue(
                load_generation_state(target, full.queue)["items"][other][
                    "fish_retry_pending"
                ]
            )

    def test_reuse_identity_shares_semantic_parse_only_for_unchanged_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root, semantic_evidence=True)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            copied = root / "copied-input"
            copied.mkdir()
            for name in (
                "story-index.jsonl",
                "source-audio-semantic-evidence.json",
            ):
                shutil.copyfile(prepared.directory / name, copied / name)
            queue = VoiceGenerationQueue.load(prepared.queue)
            semantic_cache = {}
            with patch(
                "vntts.pregeneration.jobs.queue.load_story_index_snapshot",
                wraps=load_story_index_snapshot,
            ) as story_reads:
                baseline = _queue_item_reuse_identities(
                    prepared.directory, queue, semantic_cache=semantic_cache
                )
                self.assertEqual(
                    _queue_item_reuse_identities(
                        copied, queue, semantic_cache=semantic_cache
                    ),
                    baseline,
                )
                story_reads.assert_called_once()
            for name, error in (
                (
                    "source-audio-semantic-evidence.json",
                    SourceAudioSemanticEvidenceError,
                ),
                ("story-index.jsonl", StoryIndexError),
            ):
                with self.subTest(name=name):
                    (copied / name).write_bytes(b"not JSON")
                    with self.assertRaises(error):
                        _queue_item_reuse_identities(
                            copied, queue, semantic_cache=semantic_cache
                        )
                    shutil.copyfile(prepared.directory / name, copied / name)

    def test_reuse_identity_checks_queue_semantic_binding_and_keeps_other_fields(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory), semantic_evidence=True)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            baseline = _queue_item_reuse_identities(
                prepared.directory, VoiceGenerationQueue.load(prepared.queue)
            )
            for field in (
                "source_audio_semantic_evidence_id",
                "source_audio_semantic_evidence_entry_id",
            ):
                with self.subTest(field=field):
                    queue = VoiceGenerationQueue.load(prepared.queue)
                    item = next(
                        item for item in queue.items if item.line_id == "original"
                    )
                    item.document[field] = "f" * 64
                    with self.assertRaisesRegex(
                        SourceAudioSemanticEvidenceError, "queue semantic binding"
                    ):
                        _queue_item_reuse_identities(prepared.directory, queue)
            queue = VoiceGenerationQueue.load(prepared.queue)
            item = next(item for item in queue.items if item.line_id == "original")
            item.document["source_audio_extension"] = {"version": 2}
            self.assertNotEqual(
                _queue_item_reuse_identities(prepared.directory, queue)[item.queue_id],
                baseline[item.queue_id],
            )

    @pocket_model_readiness(True)
    def test_reopening_input_reports_unreadable_previous_semantic_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, manifest = self.fixture(root, semantic_evidence=True)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            content = inspect_story_index(root / "content/story-index.jsonl")
            next_job = jobs.create_or_resume(content, ("selected", "later"))
            next_plan = VoicePlanStore(
                jobs, voice_library=VoiceLibrary(root / "library")
            ).create(
                next_job,
                AppSettings(
                    speech_backend="pocket-tts",
                ),
                manifest_path=manifest,
            )
            store.materialize(next_job, next_plan)
            generate_prepared(original, PocketRenderer())
            original.source_audio_semantic_evidence.write_text("not JSON")
            with self.assertRaisesRegex(PregenerationQueueError, "semantic evidence"):
                store.materialize(next_job, next_plan)

    @pocket_model_readiness(True)
    def test_changed_semantic_model_authority_does_not_reuse_its_line(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, manifest = self.fixture(root, semantic_evidence=True)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            path = root / "content/story-index.jsonl"
            story = load_story_index_document(path)
            evidence_path = path.parent / "source-audio-semantic-evidence.json"
            evidence = json.loads(evidence_path.read_bytes())
            evidence["model"]["revision"] = "changed-model-authority"
            evidence["evidence_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in evidence.items()
                    if key not in {"evidence_id", "generated_at"}
                }
            )
            atomic_write_json(evidence_path, evidence, sort_keys=True)
            metadata = dict(story.metadata)
            metadata["source_audio_semantics"] = dict(
                metadata["source_audio_semantics"],
                evidence_id=evidence["evidence_id"],
                evidence_sha256=sha256_file(evidence_path),
            )
            records = [line.to_record() for line in story.records]
            for record in records:
                if record.get("source_audio_semantic_evidence_entry_id") is not None:
                    record["source_audio_semantic_evidence_id"] = evidence[
                        "evidence_id"
                    ]
            write_story_index_document(path, metadata, records)
            next_job = jobs.create_or_resume(inspect_story_index(path), ("selected",))
            next_plan = VoicePlanStore(
                jobs, voice_library=VoiceLibrary(root / "library")
            ).create(
                next_job,
                AppSettings(
                    speech_backend="pocket-tts",
                ),
                manifest_path=manifest,
            )
            current = store.materialize(next_job, next_plan)
            state = load_generation_state(
                generation_state_path(current.output_directory),
                current.queue,
                validate_files=False,
            )
            self.assertEqual(
                {item["line_id"] for item in state["items"].values()},
                {"rhiannon", "hotelier", "unknown"},
            )

    def test_voice_confirmation_survives_reopen_without_changing_input_metadata(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            metadata = load_generation_input_metadata(prepared.directory)
            self.assertFalse(store.has_saved_confirmation(job))
            self.assertFalse(store.was_confirmed(prepared))
            store.confirm(prepared)

            restarted = PregenerationInputStore(PregenerationJobStore(jobs.root))
            self.assertTrue(restarted.has_saved_confirmation(job))
            reopened = restarted.materialize(job, plan)
            self.assertTrue(restarted.was_confirmed(reopened))
            with patch("vntts.pregeneration.jobs.queue.write_versioned_json") as write:
                restarted.confirm(reopened)
            write.assert_not_called()
            self.assertEqual(
                load_generation_input_metadata(prepared.directory), metadata
            )
            receipt = json.loads(
                (prepared.directory / "voice-confirmation.json").read_bytes()
            )
            self.assertEqual(
                receipt,
                {
                    "schema_version": 1,
                    "confirmed": True,
                    "identity": prepared.identity,
                    "story_index_sha256": prepared.story_index_sha256,
                    "voice_manifest_sha256": prepared.voice_manifest_sha256,
                    "queue_sha256": prepared.queue_sha256,
                    "source_audio_semantic_evidence_sha256": None,
                },
            )

    def test_voice_confirmation_binds_every_input_identity_and_digest(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            for evidence in (None, "e" * 64):
                prepared = replace(
                    prepared, source_audio_semantic_evidence_sha256=evidence
                )
                store.confirm(prepared)
                self.assertTrue(store.was_confirmed(prepared))
                for field in (
                    "identity",
                    "story_index_sha256",
                    "voice_manifest_sha256",
                    "queue_sha256",
                    "source_audio_semantic_evidence_sha256",
                ):
                    with self.subTest(evidence=evidence, field=field):
                        self.assertFalse(
                            store.was_confirmed(replace(prepared, **{field: "0" * 64}))
                        )

    def test_voice_confirmation_is_portable_with_identical_input_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            store.confirm(prepared)
            copied = root / "copied-input"
            shutil.copytree(prepared.directory, copied)
            relocated = replace(
                prepared,
                directory=copied,
                story_index=copied / prepared.story_index.name,
                voice_manifest=copied / prepared.voice_manifest.name,
                queue=copied / prepared.queue.name,
            )
            self.assertTrue(store.was_confirmed(relocated))

    def test_selected_reference_transcript_changes_require_fresh_confirmation(self):
        def candidate_identity(candidate, reference_facts, *, legacy):
            identity = _candidate_identity(candidate, reference_facts)
            if legacy and identity is not None:
                identity.pop("reference_transcript", None)
            return identity

        for original, updated, legacy in (
            (None, "The first reference transcript.", False),
            (
                "The first reference transcript.",
                "A corrected reference transcript.",
                False,
            ),
            ("The first reference transcript.", None, False),
            ("The first reference transcript.", None, True),
            (None, None, True),
        ):
            with (
                self.subTest(original=original, updated=updated, legacy=legacy),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                job, jobs, _, manifest = self.fixture(root, backend="qwen-tts")
                document = json.loads(manifest.read_bytes())
                document["voices"][0]["vntts.reference_transcript"] = original
                manifest.write_text(json.dumps(document), encoding="utf-8")
                library = VoiceLibrary(root / "library")
                remember_voice_binding(
                    library,
                    CharacterVoiceRegistry.from_file(manifest),
                    "Rhiannon",
                    "character:rhiannon",
                )
                planner = VoicePlanStore(jobs, voice_library=library)
                settings = AppSettings(speech_backend="qwen-tts")
                with patch(
                    "vntts.pregeneration.jobs.voices._candidate_identity",
                    side_effect=lambda candidate, reference_facts: candidate_identity(
                        candidate, reference_facts, legacy=legacy
                    ),
                ):
                    plan = planner.create(job, settings, manifest_path=manifest)
                store = PregenerationInputStore(jobs)
                prepared = store.materialize(job, plan)
                store.confirm(prepared)

                document["voices"][0]["vntts.reference_transcript"] = updated
                manifest.write_text(json.dumps(document), encoding="utf-8")
                changed_plan = planner.create(job, settings, manifest_path=manifest)
                changed = store.materialize(job, changed_plan)

                if original == updated:
                    self.assertEqual(changed, prepared)
                    self.assertTrue(store.was_confirmed(changed))
                else:
                    self.assertNotEqual(changed.identity, prepared.identity)
                    self.assertFalse(store.was_confirmed(changed))
                self.assertTrue(store.was_confirmed(prepared))
                self.assertEqual(store.materialize(job, changed_plan), changed)
                for snapshot, expected in ((prepared, original), (changed, updated)):
                    voice = CharacterVoiceRegistry.from_file(
                        snapshot.voice_manifest
                    ).resolve("Rhiannon")
                    self.assertEqual(voice.reference_transcript, expected)
                if legacy and original != updated:
                    prepared.voice_manifest.write_bytes(b"damaged legacy input")
                    with self.assertRaisesRegex(PregenerationQueueError, "invalid"):
                        store.materialize(job, changed_plan)

    def test_damaged_voice_confirmation_requires_explicit_confirmation(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            store.confirm(prepared)
            path = prepared.directory / "voice-confirmation.json"
            accepted = json.loads(path.read_bytes())
            damaged = [b"{", b"\xff", b"[]", b"null", b"{}"]
            for version in (None, True, 0, 2, "1"):
                damaged.append(
                    json.dumps({**accepted, "schema_version": version}).encode()
                )
            for confirmed in (False, 1, "true", None):
                damaged.append(
                    json.dumps({**accepted, "confirmed": confirmed}).encode()
                )
            for field in accepted:
                damaged.append(
                    json.dumps(
                        {key: value for key, value in accepted.items() if key != field}
                    ).encode()
                )
            for raw in damaged:
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    self.assertFalse(store.was_confirmed(prepared))
                    self.assertEqual(path.read_bytes(), raw)
                    store.confirm(prepared)
                    self.assertTrue(store.was_confirmed(prepared))

    def test_voice_confirmation_read_errors_and_special_files_are_unconfirmed(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            store.confirm(prepared)
            with patch(
                "vntts.versioned_json.open_regular_binary",
                side_effect=PermissionError("blocked"),
            ):
                self.assertFalse(store.was_confirmed(prepared))
            with patch("vntts.versioned_json._DOCUMENT_READ_LIMIT", 32):
                self.assertFalse(store.was_confirmed(prepared))
            path = prepared.directory / "voice-confirmation.json"
            path.unlink()
            path.mkdir()
            self.assertFalse(store.was_confirmed(prepared))
            path.rmdir()
            if hasattr(os, "mkfifo"):
                os.mkfifo(path)
                self.assertFalse(store.was_confirmed(prepared))

    def test_voice_confirmation_write_failure_preserves_accepted_receipt(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            store.confirm(prepared)
            path = prepared.directory / "voice-confirmation.json"
            accepted = path.read_bytes()
            changed = replace(prepared, queue_sha256="0" * 64)
            with (
                patch(
                    "vntts.versioned_json.atomic_write_bytes",
                    side_effect=OSError("blocked"),
                ),
                self.assertRaisesRegex(OSError, "blocked"),
            ):
                store.confirm(changed)
            self.assertEqual(path.read_bytes(), accepted)
            self.assertTrue(store.was_confirmed(prepared))
            self.assertFalse(store.was_confirmed(changed))

    def test_generation_input_inventory_uses_sql_without_scans_and_sees_new_rows(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"HOME": str(root / "home")}):
                job, jobs, plan, _ = self.fixture(root)
                original = PregenerationInputStore(jobs).materialize(job, plan)
                generate_prepared(original, PocketRenderer())
                indexed = PregenerationJobStore(jobs.root)
                glob = Path.glob
                scans = []

                def counted_glob(path, pattern, *args, **kwargs):
                    if "generation-input-" in pattern:
                        scans.append((path, pattern))
                    return glob(path, pattern, *args, **kwargs)

                with patch.object(Path, "glob", counted_glob):
                    self.assertEqual(
                        indexed.generation_input_directories(),
                        (original.directory.resolve(),),
                    )
                    revised = replace(
                        plan,
                        groups=tuple(
                            replace(group, control_sha256="e" * 64)
                            for group in plan.groups
                        ),
                    )
                    current = PregenerationInputStore(indexed).materialize(job, revised)
                    self.assertNotEqual(
                        current.directory.resolve(), original.directory.resolve()
                    )
                    self.assertFalse(
                        (current.directory.resolve() / "input.json").exists()
                    )
                    self.assertEqual(
                        set(indexed.generation_input_directories()),
                        {original.directory.resolve(), current.directory.resolve()},
                    )
                    self.assertEqual(
                        set(
                            indexed.generation_input_directories(
                                job.catalog_story_index_sha256
                            )
                        ),
                        {original.directory.resolve(), current.directory.resolve()},
                    )
                    content = inspect_story_index(job.catalog_story_index)
                    inspector = StoryAudioInspector(content, indexed)
                    self.assertEqual(inspector.inspect("selected").generated, 4)
                    self.assertEqual(inspector.inspect("selected").generated, 4)
                    self.assertEqual(len(scans), 0)
                before = load_generation_state(
                    generation_state_path(original.output_directory), original.queue
                )
                after = load_generation_state(
                    generation_state_path(current.output_directory), current.queue
                )
                self.assertEqual(len(after["items"]), 4)
                for key, value in after["items"].items():
                    self.assertTrue(
                        (current.output_directory / value["path"]).samefile(
                            original.output_directory / before["items"][key]["path"]
                        )
                    )

    def test_pending_sql_publication_recovers_before_or_after_directory_rename(self):
        for renamed in (False, True):
            with self.subTest(renamed=renamed), TemporaryDirectory() as temporary:
                root = Path(temporary)
                job, jobs, plan, _ = self.fixture(root)
                store = PregenerationInputStore(jobs)
                prepared = store.materialize(job, plan)
                document = load_generation_input_metadata(prepared.directory)
                staging = prepared.directory.with_name(".generation-input-interrupted")
                if not renamed:
                    prepared.directory.rename(staging)
                jobs.catalog.save_input(
                    job.job_id, document, prepared.directory, staging=staging
                )
                recovered = store.materialize(job, plan)
                self.assertEqual(recovered, prepared)
                self.assertIsNone(jobs.catalog.input_staging(prepared.directory))
                self.assertFalse(staging.exists())
                self.assertFalse((prepared.directory / "input.json").exists())
                self.assertEqual(
                    load_generation_input_metadata(prepared.directory), document
                )

    def test_pending_sql_publication_rejects_corrupt_or_missing_staged_assets(self):
        for missing in (False, True):
            with self.subTest(missing=missing), TemporaryDirectory() as temporary:
                root = Path(temporary)
                job, jobs, plan, _ = self.fixture(root)
                prepared = PregenerationInputStore(jobs).materialize(job, plan)
                document = load_generation_input_metadata(prepared.directory)
                staging = prepared.directory.with_name(".generation-input-interrupted")
                prepared.directory.rename(staging)
                if missing:
                    (staging / "queue.jsonl").unlink()
                else:
                    (staging / "queue.jsonl").write_bytes(b"changed queue")
                jobs.catalog.save_input(
                    job.job_id, document, prepared.directory, staging=staging
                )
                with self.assertRaises((OSError, ValueError)):
                    load_generation_input_metadata(prepared.directory)
                self.assertFalse(prepared.directory.exists())
                self.assertEqual(
                    jobs.catalog.input_staging(prepared.directory), staging.resolve()
                )
                self.assertTrue(staging.exists())

    def test_pending_future_input_schema_is_rejected_without_publishing_or_rewriting(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            job, jobs, plan, _ = self.fixture(root)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            document = load_generation_input_metadata(prepared.directory)
            staging = prepared.directory.with_name(".generation-input-future")
            prepared.directory.rename(staging)
            jobs.catalog.save_input(
                job.job_id, document, prepared.directory, staging=staging
            )
            document["schema_version"] = 99
            with jobs.catalog._connection(write=True) as connection:
                connection.execute(
                    "UPDATE generation_inputs SET payload=? WHERE directory=?",
                    (json.dumps(document), str(prepared.directory.resolve())),
                )
            before = jobs.catalog.path.read_bytes()
            with self.assertRaisesRegex(
                PregenerationQueueError, "Unsupported offline generation input schema"
            ):
                PregenerationInputStore(jobs).materialize(job, plan)
            self.assertFalse(prepared.directory.exists())
            self.assertTrue(staging.is_dir())
            self.assertEqual(jobs.catalog.path.read_bytes(), before)
            self.assertEqual(
                jobs.catalog.input_staging(prepared.directory), staging.resolve()
            )

    def test_concurrent_same_input_publication_keeps_one_complete_sql_registration(
        self,
    ):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            job, jobs, plan, _ = self.fixture(root)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        PregenerationInputStore(jobs).materialize, job, plan
                    )
                    for _ in range(2)
                ]
                first, second = (future.result() for future in futures)
            self.assertEqual(first, second)
            self.assertIsNone(jobs.catalog.input_staging(first.directory))
            self.assertEqual(
                jobs.generation_input_directories(), (first.directory.resolve(),)
            )
            self.assertEqual(
                load_generation_input_metadata(first.directory)["identity"],
                first.identity,
            )

    def test_unindexed_metadata_is_not_admitted_and_expected_input_fails_closed(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), TemporaryDirectory() as directory:
                root = Path(directory)
                with patch.dict(os.environ, {"HOME": str(root / "home")}):
                    job, jobs, plan, _ = self.fixture(root)
                    original = PregenerationInputStore(jobs).materialize(job, plan)
                    generate_prepared(original, PocketRenderer())
                    document = load_generation_input_metadata(original.directory)
                    legacy = original.directory / "input.json"
                    legacy.write_text(
                        "broken legacy metadata" if corrupt else json.dumps(document)
                    )
                    payload = legacy.read_bytes()
                    with jobs.catalog._connection(write=True) as connection:
                        connection.execute(
                            "DELETE FROM generation_inputs WHERE directory=?",
                            (str(original.directory.resolve()),),
                        )
                    restarted = PregenerationJobStore(jobs.root)
                    self.assertEqual(restarted.generation_input_directories(), ())
                    with self.assertRaisesRegex(
                        ValueError, "clear saved preparation data"
                    ):
                        load_generation_input_metadata(original.directory)
                    with self.assertRaisesRegex(
                        PregenerationQueueError, "clear saved preparation data"
                    ):
                        PregenerationInputStore(restarted).materialize(job, plan)
                    self.assertEqual(legacy.read_bytes(), payload)
                    self.assertIsNone(
                        restarted.catalog.input_document(original.directory)
                    )
                    self.assertEqual(
                        len(list(original.output_directory.rglob("*.wav"))), 4
                    )

    @pocket_model_readiness(True)
    def test_indexed_inventory_reuses_unchanged_selected_lines_across_content_revisions(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"HOME": str(root / "home")}):
                job, jobs, plan, manifest = self.fixture(root)
                store = PregenerationInputStore(jobs)
                original = store.materialize(job, plan)
                generate_prepared(original, PocketRenderer())
                before = load_generation_state(
                    generation_state_path(original.output_directory), original.queue
                )
                story = load_story_index_document(job.story_index)
                records = [record.to_record() for record in story.records]
                for record in records:
                    if record["line_id"] == "not-selected":
                        record["text"] = "Revised unrelated chapter."
                        record.pop("text_sha256", None)
                write_story_index_document(job.story_index, story.metadata, records)
                content = inspect_story_index(job.story_index)
                updated_job = jobs.create_or_resume(content, ("selected",))
                self.assertNotEqual(
                    updated_job.catalog_story_index_sha256,
                    job.catalog_story_index_sha256,
                )
                updated_plan = VoicePlanStore(
                    jobs, voice_library=VoiceLibrary(root / "library")
                ).create(
                    updated_job,
                    AppSettings(
                        speech_backend="pocket-tts",
                    ),
                    manifest_path=manifest,
                )
                current = store.materialize(updated_job, updated_plan)
                after = load_generation_state(
                    generation_state_path(current.output_directory), current.queue
                )
                self.assertEqual(len(after["items"]), 4)
                self.assertNotIn(
                    original.directory.resolve(),
                    jobs.catalog.input_directories(
                        updated_job.catalog_story_index_sha256
                    ),
                )
                self.assertIn(
                    original.directory.resolve(), jobs.generation_input_directories()
                )
                for key, value in after["items"].items():
                    audio = current.output_directory / value["path"]
                    previous = original.output_directory / before["items"][key]["path"]
                    self.assertTrue(audio.samefile(previous))
                    self.assertEqual(
                        sha256_file(audio), before["items"][key]["file_sha256"]
                    )
                renderer = PocketRenderer()
                generate_prepared(current, renderer)
                self.assertEqual(renderer.requests, [])

    def test_effective_routes_keep_reference_transcripts_distinct(self):
        with TemporaryDirectory() as directory:
            _, _, plan, manifest = self.fixture(Path(directory), backend="qwen-tts")
            group = next(
                value for value in plan.groups if value.character == "Rhiannon"
            )
            voice = CharacterVoiceRegistry.from_file(manifest).resolve("Rhiannon")
            selections = [
                (
                    replace(group, group_id=key * 64, line_ids=(line_id,)),
                    "Rhiannon",
                    (
                        replace(voice, reference_transcript=transcript),
                        group.reference_sha256s,
                        voice.speaker,
                    ),
                )
                for key, line_id, transcript in (
                    ("a", "original", None),
                    ("b", "rhiannon", "Reference transcript."),
                )
            ]
            routes, overrides = _collect_effective_routes(selections)
            self.assertIsNone(routes["Rhiannon"][0].reference_transcript)
            self.assertEqual(
                routes[overrides["rhiannon"]][0].reference_transcript,
                "Reference transcript.",
            )
            self.assertNotIn("original", overrides)
            narrator_selections = [
                (replace(group, route="narrator"), "Narrator", choice)
                for group, _, choice in selections
            ]
            with self.assertRaisesRegex(PregenerationQueueError, "one narrator"):
                _collect_effective_routes(narrator_selections)

    def test_pack_only_original_is_excluded_from_generation_but_not_standalone(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_content(root / "content")
            story = load_story_index_document(path)
            records = [row.to_record() for row in story.records]
            records[0]["collection_kind"] = "main_story"
            write_story_index_document(
                path, story.metadata | {"game": "Synthetic Game"}, records
            )
            original_bytes = path.read_bytes()
            jobs = PregenerationJobStore(root / "jobs")
            inputs = PregenerationInputStore(jobs)
            plans = VoicePlanStore(jobs, voice_library=VoiceLibrary(root / "library"))
            manifest = write_manifest(root / "voices")
            for binding in (None, "reverse1999", None):
                with self.subTest(binding=binding):
                    content = inspect_story_index(path, game_id=binding)
                    job = jobs.create_or_resume(content, ("selected",))
                    plan = plans.create(
                        job,
                        AppSettings(speech_backend="pocket-tts"),
                        manifest_path=manifest,
                    )
                    prepared = inputs.materialize(job, plan)
                    projected = load_story_index_document(prepared.story_index)
                    self.assertEqual(projected.metadata.get("game_id"), binding)
                    queued = {
                        item.line_id
                        for item in VoiceGenerationQueue.load(prepared.queue).items
                    }
                    self.assertEqual("original" in queued, binding is None)
                    self.assertIn("rhiannon", queued)
            self.assertEqual(path.read_bytes(), original_bytes)

    def test_materializes_selected_story_effective_voices_and_queue(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(root)

            result = PregenerationInputStore(jobs).materialize(job, voice_plan)

            self.assertEqual(result.queue_items, 4)
            self.assertEqual(result.ready_items, 4)
            self.assertEqual(result.narrator_fallback_roles, ("Hotelier",))
            queue = VoiceGenerationQueue.load(result.queue)
            self.assertEqual(
                tuple(item.line_id for item in queue.items),
                ("original", "rhiannon", "hotelier", "unknown"),
            )
            manifest = json.loads(result.voice_manifest.read_text(encoding="utf-8"))
            self.assertEqual(
                [voice["character"] for voice in manifest["voices"]],
                ["Narrator", "Rhiannon"],
            )
            for voice in manifest["voices"]:
                for relative in voice["references"]:
                    probe_pcm16_mono_wav(result.directory / relative)
            self.assertNotIn("not-selected", result.story_index.read_text())

    def test_anecdote_requires_narrator_and_does_not_reuse_legacy_single_voice(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        story = root / "story-index.jsonl"
        written = '"Yes," she said.'
        mixed = "reverse1999:hero-story-plot:1"
        ordinary = "reverse1999:hero-story-plot:2"
        write_story_index_document(
            story,
            {
                "game": "Reverse: 1999",
                "language": "en",
                "collections": [
                    {
                        "collection_id": "selected",
                        "title": "Selected anecdote",
                        "kind": "character-story",
                        "order": 1,
                    }
                ],
            },
            [
                {
                    "record_type": "line",
                    "line_id": line_id,
                    "chapter": "1",
                    "sequence": sequence,
                    "speaker": "Rhiannon",
                    "text": text,
                    "kind": "dialogue",
                    "collection_id": "selected",
                    "source_audio_status": "absent",
                }
                for sequence, (line_id, text) in enumerate(
                    ((mixed, written), (ordinary, '"Just a quote."')), 1
                )
            ],
        )
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(inspect_story_index(story), ("selected",))
        library = VoiceLibrary(root / "library")
        library.select("Rhiannon", route="voice", source_id="preset:marius")
        library.select("Narrator", route="voice", source_id="preset:alba")
        plans = VoicePlanStore(jobs, voice_library=library)
        plan = plans.create(job, AppSettings())
        self.assertEqual(tuple(group.character for group in plan.groups), ("Rhiannon",))
        store = PregenerationInputStore(jobs)

        def recorded_line_ids(prepared):
            state = load_generation_state(
                generation_state_path(prepared.output_directory), prepared.queue
            )
            return {row["line_id"] for row in state["items"].values()}

        with (
            patch.object(queue_module, "_anecdote_speech_version", return_value=None),
            patch(
                "vntts.authoring.queue_builder.anecdote_parts_for_line", return_value=[]
            ),
        ):
            legacy = store.materialize(job, plan)
        self.assertIsNone(
            CharacterVoiceRegistry.from_file(legacy.voice_manifest).resolve("Narrator")
        )
        generate_prepared(legacy, PocketRenderer())

        current = store.materialize(job, plan)
        self.assertNotEqual(current.identity, legacy.identity)
        self.assertEqual(current.ready_items, 2)
        current_rows = current.checked_queue().items
        self.assertEqual(
            tuple(item.line_id for item in current_rows), (mixed, ordinary)
        )
        self.assertEqual(current_rows[0].text, written)
        self.assertEqual(
            current_rows[0].document[ANECDOTE_SPEECH_FIELD], ANECDOTE_SPEECH_VERSION
        )
        self.assertNotIn(ANECDOTE_SPEECH_FIELD, current_rows[1].document)
        voices = CharacterVoiceRegistry.from_file(current.voice_manifest)
        self.assertEqual(voices.resolve("Narrator").speaker, "alba")
        self.assertEqual(recorded_line_ids(current), {ordinary})
        store.confirm(current)

        generate_prepared(current, PocketRenderer())
        same_voices = replace(
            plan,
            groups=(replace(plan.groups[0], control_sha256="d" * 64),),
        )
        rebound = store.materialize(job, same_voices)
        self.assertNotEqual(rebound.identity, current.identity)
        self.assertEqual(recorded_line_ids(rebound), {mixed, ordinary})

        revised_version = ANECDOTE_SPEECH_VERSION + 1
        with (
            patch.object(queue_module, "ANECDOTE_SPEECH_VERSION", revised_version),
            patch(
                "vntts.authoring.queue_builder.ANECDOTE_SPEECH_VERSION", revised_version
            ),
        ):
            updated_split = store.materialize(job, plan)
        self.assertNotEqual(updated_split.identity, current.identity)
        self.assertEqual(recorded_line_ids(updated_split), {ordinary})

        library.select("Narrator", route="voice", source_id="preset:jean")
        revised = store.materialize(job, plans.create(job, AppSettings()))
        self.assertNotEqual(revised.identity, current.identity)
        self.assertFalse(store.was_confirmed(revised))
        self.assertEqual(
            CharacterVoiceRegistry.from_file(revised.voice_manifest)
            .resolve("Narrator")
            .speaker,
            "jean",
        )
        self.assertEqual(recorded_line_ids(revised), {ordinary})

    @pocket_model_readiness(True)
    def test_consecutive_voice_edits_match_clean_preparation_and_undo(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, manifest = self.fixture(root, semantic_evidence=True)
            library = VoiceLibrary(root / "library")
            registry = CharacterVoiceRegistry.from_file(manifest)
            planner = VoicePlanStore(jobs, voice_library=library)
            store = PregenerationInputStore(jobs)
            clean_jobs = PregenerationJobStore(root / "clean")
            clean_jobs.create_or_resume(
                inspect_story_index(job.story_index), ("selected",)
            )
            first = store.materialize(job, plan)
            baseline = {
                path: path.read_bytes()
                for path in (first.queue, first.voice_manifest, first.story_index)
            }
            for prepared in (
                first,
                PregenerationInputStore(clean_jobs).materialize(job, plan),
            ):
                generate_prepared(prepared, PocketRenderer())
            publisher = OfflinePackPublisher()
            publisher.inspect_changes(job, first)
            for role, source in (
                ("Rhiannon", "centurion"),
                ("Narrator", "rhiannon"),
                ("Rhiannon", "rhiannon"),
            ):
                remember_voice_binding(library, registry, role, f"character:{source}")
                updated = planner.create(
                    job,
                    AppSettings(speech_backend="pocket-tts"),
                    manifest_path=manifest,
                )
                with (
                    self.subTest(role=role, source=source),
                    patch.object(
                        queue_module,
                        "inspect_generation_queue",
                        side_effect=AssertionError("unchanged dialogue"),
                    ),
                    patch.object(
                        queue_module,
                        "_write_projected_story",
                        side_effect=AssertionError("unchanged selection"),
                    ),
                    patch.object(
                        queue_module,
                        "_normalized_reference_wav",
                        wraps=queue_module._normalized_reference_wav,
                    ) as normalize,
                ):
                    warm = store.materialize(job, updated)
                    self.assertLessEqual(normalize.call_count, 1)
                cold = PregenerationInputStore(clean_jobs).materialize(job, updated)
                self.assertEqual(warm.identity, cold.identity)
                self.assertEqual(warm.story_index_sha256, cold.story_index_sha256)
                self.assertEqual(warm.voice_manifest_sha256, cold.voice_manifest_sha256)
                self.assertEqual(
                    warm.source_audio_semantic_evidence_sha256,
                    cold.source_audio_semantic_evidence_sha256,
                )
                left, right = (
                    VoiceGenerationQueue.load(item.queue) for item in (warm, cold)
                )
                self.assertEqual(left.items, right.items)
                for key in ("source_story_index", "source_voice_manifest"):
                    self.assertTrue(Path(left.metadata.pop(key)).is_file())
                    self.assertTrue(Path(right.metadata.pop(key)).is_file())
                self.assertEqual(left.metadata, right.metadata)
                with (
                    patch(
                        "vntts.pregeneration.jobs.pack.load_story_index_snapshot",
                        side_effect=AssertionError("reparsed projection"),
                    ),
                    patch(
                        "vntts.pregeneration.jobs.pack.validated_source_audio_coverage",
                        side_effect=AssertionError("rechecked projection"),
                    ),
                ):
                    forecast = publisher.inspect_changes(job, warm)
                self.assertEqual(
                    forecast, OfflinePackPublisher().inspect_changes(job, cold)
                )

                def takes(item):
                    path = generation_state_path(item.output_directory)
                    if not path.exists():
                        return {}
                    state = load_generation_state(path, item.queue)
                    return {
                        key: (value["status"], value.get("file_sha256"))
                        for key, value in state["items"].items()
                    }

                self.assertEqual(takes(warm), takes(cold))
            expected_queue = VoiceGenerationQueue.load(first.queue)
            with (
                patch.object(
                    VoiceGenerationQueue,
                    "from_bytes",
                    wraps=VoiceGenerationQueue.from_bytes,
                ) as read,
                patch.object(
                    queue_module,
                    "_generation_queue_routes",
                    wraps=_generation_queue_routes,
                ) as routes,
            ):
                self.assertEqual(store.materialize(job, plan), first)
                snapshot, _ = store.resume_snapshot(first)
                self.assertEqual(snapshot, expected_queue)
                read.assert_not_called()
                routes.assert_not_called()
                self.assertEqual(
                    store.load_for_review(job.job_id, first.identity), first
                )
                read.assert_called_once()
            for path, payload in baseline.items():
                self.assertEqual(path.read_bytes(), payload)

    def test_review_uses_only_the_queue_admitted_with_its_digest(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)

            def change_after_read(path):
                captured = load_stable_generation_queue(path)
                path.write_bytes(path.read_bytes() + b" ")
                return captured

            with (
                patch.object(
                    queue_module,
                    "load_stable_generation_queue",
                    side_effect=change_after_read,
                ),
                self.assertRaisesRegex(
                    PregenerationQueueError, "generation queue changed"
                ),
            ):
                store.materialize(job, plan, defer_recordings=True)
            self.assertEqual(jobs.catalog.input_directories(), ())
            prepared = store.materialize(job, plan, defer_recordings=True)
            reopened = store.load_for_review(job.job_id, prepared.identity)
            with patch.object(
                queue_module, "load_stable_generation_queue", side_effect=AssertionError
            ):
                self.assertEqual(prepared.checked_queue(), reopened.checked_queue())
                prepared.queue.write_bytes(prepared.queue.read_bytes() + b" ")
                for source in (prepared, reopened):
                    with self.assertRaisesRegex(ValueError, "queue changed"):
                        source.checked_queue()

    def test_reopened_queue_checks_header_rows_and_fish_context(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan, defer_recordings=True)
            self.assertEqual(
                store.resume_snapshot(prepared)[0].path, prepared.queue.resolve()
            )
            loaded, digest = load_stable_generation_queue(prepared.queue)
            self.assertEqual(
                (loaded.path, digest), (prepared.queue.resolve(), prepared.queue_sha256)
            )
            header, *rows = [
                json.loads(line) for line in prepared.queue.read_bytes().splitlines()
            ]
            document = load_generation_input_metadata(prepared.directory)

            def reopen(metadata, first_row, separator=b"\n"):
                prepared.queue.write_bytes(
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True).encode()
                    + separator
                    + b"".join(
                        json.dumps(record, ensure_ascii=False, sort_keys=True).encode()
                        + b"\n"
                        for record in (first_row, *rows[1:])
                    )
                )
                with patch.object(
                    queue_module,
                    "load_generation_input_metadata",
                    return_value={
                        **document,
                        "queue_sha256": sha256_file(prepared.queue),
                    },
                ):
                    return store.materialize(job, plan, defer_recordings=True)

            prepared.queue.write_bytes(prepared.queue.read_bytes() + b" ")
            with self.assertRaisesRegex(PregenerationQueueError, "queue changed"):
                store.materialize(job, plan, defer_recordings=True)
            with self.assertRaisesRegex(PregenerationQueueError, "schema version"):
                reopen({**header, "schema_version": True}, rows[0])
            with self.assertRaisesRegex(PregenerationQueueError, "action_counts"):
                reopen({**header, "action_counts": {}}, rows[0])
            with self.assertRaisesRegex(
                PregenerationQueueError, "Fish scene queue context changed"
            ):
                reopen(
                    header,
                    {**rows[0], FISH_CONTEXT_INSTRUCTION_FIELD: "Changed context"},
                )
            updated = reopen(header, {**rows[0], "extra": "changed"})
            snapshot, _ = store.resume_snapshot(updated)
            self.assertEqual(snapshot.path, prepared.queue.resolve())
            self.assertEqual(snapshot.items[0].document["extra"], "changed")
            mixed = reopen(header, rows[0], b"\r")
            self.assertEqual(store.resume_snapshot(mixed)[0], loaded)
            legacy = header.copy()
            source = legacy.pop("source_story_index")
            legacy.pop("source_story_index_sha256")
            reopen(legacy, rows[0])
            with self.assertRaisesRegex(
                PregenerationQueueError, "source_story_index_sha256"
            ):
                reopen({**legacy, "source_story_index": source}, rows[0])
            reopen(legacy, rows[0], b"\r")
            edit = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="b" * 64) for group in plan.groups
                ),
            )
            edited = store.materialize(job, edit, defer_recordings=True)
            rebound = VoiceGenerationQueue.load(edited.queue)
            self.assertEqual(rebound.items, loaded.items)
            self.assertEqual(
                rebound.metadata["source_story_index_sha256"], edited.story_index_sha256
            )

    @pocket_model_readiness(True)
    def test_voice_changes_admit_only_matching_history_and_keep_its_rows_for_undo(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, original_plan, manifest = self.fixture(
                root, semantic_evidence=True
            )
            source = PregenerationInputStore(jobs).materialize(job, original_plan)
            generate_prepared(source, PocketRenderer())
            library = VoiceLibrary(root / "library")
            registry = CharacterVoiceRegistry.from_file(manifest)
            planner = VoicePlanStore(jobs, voice_library=library)
            store = PregenerationInputStore(jobs)
            publisher = OfflinePackPublisher()

            def forecast(
                character: str, voice: str, digit: str
            ) -> tuple[PregenerationInput, OfflinePreparationChanges, int]:
                remember_voice_binding(
                    library, registry, character, f"character:{voice}"
                )
                plan = planner.create(
                    job,
                    AppSettings(speech_backend="pocket-tts"),
                    manifest_path=manifest,
                )
                plan = replace(
                    plan,
                    groups=tuple(
                        replace(group, control_sha256=digit * 64)
                        for group in plan.groups
                    ),
                )
                preview = store.materialize(job, plan, defer_recordings=True)
                with (
                    patch.object(
                        VoiceGenerationQueue,
                        "from_bytes",
                        wraps=VoiceGenerationQueue.from_bytes,
                    ) as loaded,
                    patch.object(
                        queue_module,
                        "load_story_index_snapshot",
                        wraps=load_story_index_snapshot,
                    ) as parsed,
                ):
                    changes = publisher.inspect_changes(job, preview, prepared_by=store)
                parsed.assert_not_called()
                fresh = PregenerationInputStore(PregenerationJobStore(jobs.root))
                cold = fresh.materialize(job, plan, defer_recordings=True)
                with patch.object(
                    VoiceGenerationQueue,
                    "from_bytes",
                    wraps=VoiceGenerationQueue.from_bytes,
                ) as cold_reads:
                    self.assertEqual(
                        changes,
                        OfflinePackPublisher().inspect_changes(
                            job, cold, prepared_by=fresh
                        ),
                    )
                cold_reads.assert_not_called()
                return preview, changes, loaded.call_count

            _, changed, reads = forecast("Rhiannon", "centurion", "b")
            # The historical recording uses the same dialogue with a different
            # voice manifest, even before the first edit has a cached scan.
            self.assertEqual((changed.reused, reads), (2, 0))
            _, changed, reads = forecast("Narrator", "rhiannon", "c")
            self.assertEqual((changed.reused, reads), (0, 0))
            _, changed, reads = forecast("Rhiannon", "rhiannon", "d")
            self.assertEqual((changed.reused, reads), (2, 0))
            _, changed, reads = forecast("Narrator", "centurion", "e")
            self.assertEqual((changed.reused, reads), (4, 0))
            state = generation_state_path(source.output_directory)
            before = generation_state.generation_state_items(
                load_generation_state(state, source.queue)
            )
            key = next(iter(before))
            review_generation_item(state, key, "approved")
            restored, changed, _ = forecast("Narrator", "centurion", "f")
            self.assertEqual(changed.reused, 4)
            store.prepare_output(restored)
            after = generation_state.generation_state_items(
                load_generation_state(
                    generation_state_path(restored.output_directory), restored.queue
                )
            )
            self.assertEqual(
                {key: item["file_sha256"] for key, item in before.items()},
                {key: item["file_sha256"] for key, item in after.items()},
            )
            self.assertEqual(after[key]["review_status"], "approved")

    def test_covered_recordings_do_not_require_later_manifests(self) -> None:
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)

            def preview(digit: str) -> PregenerationInput:
                edited = replace(
                    plan,
                    groups=tuple(
                        replace(group, control_sha256=digit * 64)
                        for group in plan.groups
                    ),
                )
                return store.materialize(job, edited, defer_recordings=True)

            first, second = sorted(
                (preview("b"), preview("c")), key=lambda p: p.directory
            )
            for source in (first, second):
                generate_prepared(
                    source, PocketRenderer(), include_characters=("Rhiannon",)
                )
            second.voice_manifest.write_bytes(b"unrelated manifest")
            current = preview("d")
            changes = OfflinePackPublisher().inspect_changes(
                job, current, prepared_by=store
            )
            self.assertEqual((changes.reused, changes.new), (2, 2))
            first.voice_manifest.write_bytes(b"required manifest")
            with self.assertRaisesRegex(
                PregenerationQueueError, "voice_manifest changed"
            ):
                OfflinePackPublisher().inspect_changes(job, current, prepared_by=store)

    def test_intermediate_choices_forecast_without_publishing_saved_audio(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            source = generation_state_path(original.output_directory)
            original_bytes = source.read_bytes()
            publisher = OfflinePackPublisher()
            expected = publisher.inspect_changes(job, original)
            with patch.object(queue_module, "stage_shared_audio") as stage:
                for digit in "bc":
                    edited = replace(
                        plan,
                        groups=tuple(
                            replace(group, control_sha256=digit * 64)
                            for group in plan.groups
                        ),
                    )
                    preview = store.materialize(job, edited, defer_recordings=True)
                    self.assertEqual(
                        publisher.inspect_changes(job, preview, prepared_by=store),
                        expected,
                    )
                    self.assertFalse(preview.output_directory.exists())
                stage.assert_not_called()
            store.confirm(preview)
            self.assertFalse(preview.output_directory.exists())
            reopened = PregenerationInputStore(jobs)
            with patch.object(
                CharacterVoiceRegistry,
                "from_validated_manifest",
                wraps=CharacterVoiceRegistry.from_validated_manifest,
            ) as build:
                self.assertEqual(
                    reopened.materialize(job, edited, defer_recordings=True), preview
                )
                self.assertTrue(reopened.was_confirmed(preview))
                self.assertEqual(
                    publisher.inspect_changes(job, preview, prepared_by=reopened),
                    expected,
                )
                reopened.prepare_output(preview)
                manifests = [call.args[-1] for call in build.call_args_list]
                self.assertEqual(manifests.count(preview.voice_manifest.resolve()), 1)
                self.assertIn(original.voice_manifest.resolve(), manifests)
            self.assertEqual(publisher.inspect_changes(job, preview), expected)
            self.assertEqual(
                reopened.load_for_review(job.job_id, preview.identity), preview
            )
            saved = load_generation_state(
                generation_state_path(preview.output_directory), preview.queue
            )
            library = GeneratedAudioLibrary.load_optional(
                generation_state_path(preview.output_directory)
            )
            for item in saved["items"].values():
                self.assertIsNotNone(
                    library.reserve(item["line_id"], item["text_sha256"])
                )
            self.assertEqual(
                reopened.materialize(job, plan, defer_recordings=True), original
            )
            with self.assertRaises(PregenerationQueueError):
                reopened.prepare_output(preview)
            self.assertEqual(source.read_bytes(), original_bytes)

    def test_forecast_rechecks_active_manifest_and_references_before_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            edit = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="b" * 64) for group in plan.groups
                ),
            )
            preview = store.materialize(job, edit, defer_recordings=True)
            publisher = OfflinePackPublisher()

            def forecast():
                return publisher.inspect_changes(job, preview, prepared_by=store)

            self.assertEqual(forecast().reused, 4)
            payload = preview.voice_manifest.read_bytes()
            manifest = json.loads(payload)
            voice = manifest["voices"][0]
            voice["vntts.reference_transcript"] = "Changed transcript"
            preview.voice_manifest.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(
                PregenerationQueueError, "voice manifest changed"
            ):
                forecast()
            preview.voice_manifest.write_bytes(payload)
            reference = preview.directory / voice["references"][0]
            outside = root / "outside.wav"
            reference.rename(outside)
            with self.assertRaises(PregenerationQueueError):
                forecast()
            symlink_or_skip(reference, outside)
            with self.assertRaisesRegex(PregenerationQueueError, "symlinks"):
                forecast()
            with self.assertRaisesRegex(PregenerationQueueError, "symlinks"):
                store.prepare_output(preview)
            self.assertFalse(preview.output_directory.exists())

    def test_deferred_publication_refreshes_review_and_preserves_concurrent_work(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(
                original, PocketRenderer(), include_characters=("Rhiannon",)
            )
            edited = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="b" * 64) for group in plan.groups
                ),
            )
            preview = store.materialize(job, edited, defer_recordings=True)
            publisher = OfflinePackPublisher()
            self.assertEqual(
                publisher.inspect_changes(job, preview, prepared_by=store).reused, 2
            )
            source = generation_state_path(original.output_directory)
            ids = list(load_generation_state(source, original.queue)["items"])
            review_generation_item(source, ids[0], "approved")
            generate_prepared(
                original, PocketRenderer(), include_characters=("Hotelier",)
            )
            # A second generator finished a take in this exact output during confirmation.
            generate_prepared(preview, PocketRenderer(), include_queue_ids=(ids[1],))
            target = generation_state_path(preview.output_directory)
            review_generation_item(target, ids[1], "rejected")
            before = target.read_bytes()
            forecast = publisher.inspect_changes(job, preview, prepared_by=store)
            self.assertEqual((forecast.reused, forecast.new), (3, 1))
            self.assertEqual(target.read_bytes(), before)
            store.prepare_output(preview)
            self.assertEqual(publisher.inspect_changes(job, preview), forecast)
            items = load_generation_state(target, preview.queue)["items"]
            self.assertEqual(items[ids[0]]["review_status"], "approved")
            self.assertEqual(items[ids[1]]["review_status"], "rejected")

    def test_cancel_during_linking_leaves_only_the_original_playable_output(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            edited = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="b" * 64) for group in plan.groups
                ),
            )
            preview = store.materialize(job, edited, defer_recordings=True)
            cancel = Event()
            link = os.link

            def cancel_after_link(*args, **kwargs):
                link(*args, **kwargs)
                cancel.set()

            with (
                patch.object(
                    audio_store_module.os, "link", side_effect=cancel_after_link
                ),
                self.assertRaises(PregenerationQueueCancelled),
            ):
                store.prepare_output(preview, cancellation=cancel)
            self.assertFalse(preview.output_directory.exists())
            self.assertFalse(list(preview.directory.parent.glob(".generation-reuse-*")))
            load_generation_state(
                generation_state_path(original.output_directory), original.queue
            )
            store.prepare_output(preview)
            load_generation_state(
                generation_state_path(preview.output_directory), preview.queue
            )

    def test_first_edit_reuses_admitted_items_and_forecast_after_reopening(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            original = PregenerationInputStore(jobs).materialize(job, plan)
            generate_prepared(
                original, PocketRenderer(), include_characters=("Rhiannon",)
            )
            store = PregenerationInputStore(jobs)
            reopened = store.materialize(job, plan)
            publisher = OfflinePackPublisher()
            revised = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="b" * 64) for group in plan.groups
                ),
            )
            with (
                patch.object(
                    generation_state,
                    "_validate_state_item",
                    wraps=generation_state._validate_state_item,
                ) as checked,
                patch(
                    "vntts.pregeneration.jobs.pack.load_stable_generation_queue"
                ) as loaded,
                patch.object(
                    queue_module,
                    "load_stable_generation_queue",
                    wraps=load_stable_generation_queue,
                ) as historical_queue,
                patch(
                    "vntts.pregeneration.jobs.pack.load_generation_state_from_snapshot"
                ) as state,
            ):
                first = publisher.inspect_changes(job, reopened, prepared_by=store)
                edited = store.materialize(job, revised)
                after = publisher.inspect_changes(job, edited, prepared_by=store)
                checked.assert_not_called()
                loaded.assert_not_called()
                historical_queue.assert_not_called()
                state.assert_not_called()
            self.assertEqual((after.reused, after.new), (2, 2))
            self.assertEqual(first, after)
            self.assertEqual(after, publisher.inspect_changes(job, edited))
            self.assertEqual(store.materialize(job, plan), reopened)
            self.assertEqual(
                first, publisher.inspect_changes(job, reopened, prepared_by=store)
            )

    def test_first_edit_keeps_new_reviews_and_catalog_precedence(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))

            def edit(digit):
                return replace(
                    plan,
                    groups=tuple(
                        replace(group, control_sha256=digit * 64)
                        for group in plan.groups
                    ),
                )

            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            copied = store.materialize(job, edit("b"))
            earlier, later = sorted((original, copied), key=lambda p: p.directory)
            store = PregenerationInputStore(jobs)
            store.materialize(job, plan if later == original else edit("b"))
            path = generation_state_path(earlier.output_directory)
            key = next(iter(load_generation_state(path, earlier.queue)["items"]))
            review_generation_item(path, key, "approved")
            with patch.object(
                generation_state,
                "_validate_state_item",
                wraps=generation_state._validate_state_item,
            ) as checked:
                edited = store.materialize(job, edit("c"))
                self.assertEqual(
                    [call.args[0] for call in checked.call_args_list], [key]
                )
            state = load_generation_state(
                generation_state_path(edited.output_directory), edited.queue
            )
            self.assertEqual(state["items"][key]["review_status"], "approved")

    def test_forecast_reloads_concurrent_generation_review_and_queue_changes(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(
                original, PocketRenderer(), include_characters=("Rhiannon",)
            )
            prepared = store.materialize(job, plan)
            publisher = OfflinePackPublisher()
            path = generation_state_path(prepared.output_directory)
            key = next(iter(load_generation_state(path, prepared.queue)["items"]))
            review_generation_item(path, key, "approved")
            with patch(
                "vntts.pregeneration.jobs.pack.load_generation_state_from_snapshot",
                wraps=load_generation_state_from_snapshot,
            ) as loaded:
                publisher.inspect_changes(job, prepared, prepared_by=store)
                loaded.assert_called_once()
            prepared = store.materialize(job, plan)
            generate_prepared(
                prepared, PocketRenderer(), include_characters=("Hotelier",)
            )
            forecast = publisher.inspect_changes(job, prepared, prepared_by=store)
            self.assertEqual((forecast.reused, forecast.new), (3, 1))
            self.assertEqual(forecast, publisher.inspect_changes(job, prepared))
            prepared = store.materialize(job, plan)
            prepared.queue.write_bytes(prepared.queue.read_bytes() + b" ")
            with self.assertRaises((OfflinePackError, BulkGenerationError)):
                publisher.inspect_changes(job, prepared, prepared_by=store)

    def test_unchanged_state_does_not_authorize_replaced_recording_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            prepared = store.materialize(job, plan)
            state = load_generation_state(
                generation_state_path(prepared.output_directory), prepared.queue
            )
            wav = (
                prepared.output_directory / next(iter(state["items"].values()))["path"]
            )
            publisher = OfflinePackPublisher()
            for path in (wav, prepared.output_directory / "audio"):
                with self.subTest(path=path):
                    outside = root / path.name
                    path.rename(outside)
                    symlink_or_skip(path, outside, target_is_directory=outside.is_dir())
                    try:
                        with self.assertRaisesRegex(BulkGenerationError, "stay within"):
                            publisher.inspect_changes(job, prepared, prepared_by=store)
                    finally:
                        path.unlink()
                        outside.rename(path)

    def test_equal_looking_json_values_do_not_authorize_changed_evidence(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            prepared = store.materialize(job, plan)
            generate_prepared(prepared, PocketRenderer())
            store.materialize(job, plan)
            path = generation_state_path(prepared.output_directory)
            state = load_generation_state(path, prepared.queue)
            take = next(iter(state["items"].values()))
            self.assertIsInstance(take["seed_applied"], bool)
            take["seed_applied"] = int(take["seed_applied"])
            generation_state.write_generation_state(path, state)
            with self.assertRaisesRegex(BulkGenerationError, "seed_applied"):
                store.materialize(job, plan)

    def test_cached_source_cannot_supply_audio_from_a_redirected_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            plans = sorted(
                (
                    replace(
                        plan,
                        groups=tuple(
                            replace(group, control_sha256=digit * 64)
                            for group in plan.groups
                        ),
                    )
                    for digit in "bcd"
                ),
                key=lambda p: _generation_input_identity(job, p),
            )
            source = store.materialize(job, plans[0])
            generate_prepared(source, PocketRenderer())
            store.materialize(job, plans[1])
            audio = source.output_directory / "audio"
            outside = root / "outside"
            audio.rename(outside)
            symlink_or_skip(audio, outside, target_is_directory=True)
            with self.assertRaisesRegex(PregenerationQueueError, "stay within"):
                store.materialize(job, plans[2])

    def test_repeated_edits_preserve_line_decisions_until_saved_results_change(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            first = store.materialize(job, plan)

            def edit(digit):
                return replace(
                    plan,
                    groups=tuple(
                        replace(group, control_sha256=digit * 64)
                        for group in plan.groups
                    ),
                )

            generate_prepared(first, PocketRenderer(), include_characters=("Rhiannon",))
            original_state = generation_state_path(first.output_directory)
            second = store.materialize(job, edit("b"))
            publisher = OfflinePackPublisher()
            self.assertEqual(publisher.inspect_changes(job, second).reused, 2)
            with patch.object(
                queue_module,
                "load_stable_generation_queue",
                wraps=load_stable_generation_queue,
            ) as loaded:
                third = store.materialize(job, edit("c"))
                self.assertNotIn(
                    first.queue.resolve(),
                    [call.args[0].resolve() for call in loaded.call_args_list],
                )
            self.assertEqual(publisher.inspect_changes(job, third).reused, 2)
            generate_prepared(
                first, PocketRenderer(), include_characters=("Hotelier", "Narrator")
            )
            fourth = store.materialize(job, edit("d"))
            self.assertEqual(publisher.inspect_changes(job, fourth).reused, 4)
            self.assertEqual(
                len(load_generation_state(original_state, first.queue)["items"]), 4
            )

    def test_reused_catalog_admission_detects_a_changed_selected_reference(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            store = PregenerationInputStore(jobs)
            store.materialize(job, plan)
            voice = plan.prepared_registry().resolve("Rhiannon")
            path = voice.references[0]
            with patch.object(
                queue_module,
                "read_voice_reference_bytes",
                wraps=queue_module.read_voice_reference_bytes,
            ) as read:
                store.materialize(job, plan)
                if reusable_file_signature(path) is not None:
                    self.assertNotIn(
                        path, [call.args[1] for call in read.call_args_list]
                    )
            before = path.stat()
            payload = path.read_bytes()
            path.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            with self.assertRaisesRegex(PregenerationQueueError, "reference changed"):
                store.materialize(job, plan)

    def test_voice_revision_reuses_completed_other_characters_without_cache(self):
        for partial, cross_job in (
            (False, False),
            (True, False),
            (False, True),
            (True, True),
        ):
            with (
                self.subTest(partial=partial, cross_job=cross_job),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                job, jobs, plan, manifest = self.fixture(root)
                store = PregenerationInputStore(jobs)
                original = store.materialize(job, plan)
                generate_prepared(
                    original,
                    PocketRenderer(),
                    include_characters=("Narrator", "Hotelier") if partial else None,
                )
                before = load_generation_state(
                    generation_state_path(original.output_directory), original.queue
                )
                old_files = {
                    key: original.output_directory / value["path"]
                    for key, value in before["items"].items()
                }
                for source in old_files.values():
                    detached = source.with_suffix(".detached")
                    detached.write_bytes(source.read_bytes())
                    detached.replace(source)
                centurion = CharacterVoiceRegistry.from_file(manifest).resolve(
                    "Centurion"
                )
                revised = replace(
                    plan,
                    job_id="b" * 24 if cross_job else plan.job_id,
                    groups=tuple(
                        replace(
                            group,
                            source_id="character:centurion",
                            source_character="Centurion",
                            source_speaker="centurion-v1",
                            reference_sha256s=tuple(
                                sha256_file(path) for path in centurion.references
                            ),
                            control_sha256="f" * 64,
                        )
                        if group.character == "Rhiannon"
                        else group
                        for group in plan.groups
                    ),
                )
                if cross_job:
                    job = replace(job, job_id=revised.job_id)
                current = store.materialize(job, revised)
                state = load_generation_state(
                    generation_state_path(current.output_directory), current.queue
                )
                self.assertEqual(
                    {value["line_id"] for value in state["items"].values()},
                    {"hotelier", "unknown"},
                )
                for value in state["items"].values():
                    target = current.output_directory / value["path"]
                    self.assertTrue(
                        any(target.samefile(source) for source in old_files.values())
                    )
                    self.assertEqual(sha256_file(target), value["file_sha256"])
                changes = OfflinePackPublisher().inspect_changes(job, current)
                self.assertEqual((changes.reused, changes.new), (2, 2))
                with patch(
                    "vntts.pregeneration.jobs.queue._may_have_saved_recordings",
                    wraps=_may_have_saved_recordings,
                ) as lookup:
                    self.assertEqual(
                        PregenerationInputStore(jobs).materialize(job, revised), current
                    )
                self.assertEqual(
                    {
                        item.line_id
                        for call in lookup.call_args_list
                        for item in call.args[-1].values()
                    },
                    {"original", "rhiannon"},
                )
                renderer = PocketRenderer()
                generate_prepared(current, renderer)
                self.assertEqual(len(renderer.requests), 2)
                self.assertEqual(
                    {request.voice for request in renderer.requests}, {"Rhiannon"}
                )

    @pocket_model_readiness(True)
    def test_voice_revision_counts_partial_audio_across_chapters_and_restart(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first_job, jobs, _plan, manifest = self.fixture(root)
            story = load_story_index_document(first_job.story_index)
            templates = {record.line_id: record.to_record() for record in story.records}
            records = []
            # Each chapter has one changed recording, five reusable recordings
            # and ten missing lines. The reusable set alone exceeds the identity
            # call budget below, so per-line lookups still fail this test.
            chapter_size = 16
            for index in range(2 * chapter_size):
                chapter, offset = divmod(index, chapter_size)
                changed = offset == 0
                record = dict(templates["rhiannon" if changed else "hotelier"])
                record.pop("text_sha256", None)
                record.update(
                    line_id=f"line-{index}",
                    chapter=str(chapter + 1),
                    sequence=offset + 1,
                    text=f"Chapter dialogue {index}.",
                )
                records.append(record)
            write_story_index_document(first_job.story_index, story.metadata, records)
            content = inspect_story_index(first_job.story_index)
            job = jobs.create_or_resume(
                content,
                tuple(selection.selection_id for selection in content.selections),
            )
            plans = VoicePlanStore(jobs, voice_library=VoiceLibrary(root / "library"))
            settings = AppSettings(
                speech_backend="pocket-tts",
            )
            store = PregenerationInputStore(jobs)
            for chapter in range(2):
                start = chapter * chapter_size
                selected = tuple(
                    f"line-{index}" for index in range(start, start + chapter_size)
                )
                chapter_job = replace(
                    job, job_id=str(chapter + 1) * 24, selected_line_ids=selected
                )
                chapter_plan = plans.create(
                    chapter_job, settings, manifest_path=manifest
                )
                prepared = store.materialize(chapter_job, chapter_plan)
                queue = VoiceGenerationQueue.load(prepared.queue)
                generate_prepared(
                    prepared,
                    PocketRenderer(),
                    include_queue_ids=tuple(item.queue_id for item in queue.items[:6]),
                )
            plan = plans.create(job, settings, manifest_path=manifest)
            combined = store.materialize(job, plan)
            changes = OfflinePackPublisher().inspect_changes(job, combined)
            self.assertEqual((changes.reused, changes.new), (12, 20))
            centurion = CharacterVoiceRegistry.from_file(manifest).resolve("Centurion")
            revised = replace(
                plan,
                groups=tuple(
                    replace(
                        group,
                        source_id="character:centurion",
                        source_character="Centurion",
                        source_speaker="centurion-v1",
                        reference_sha256s=tuple(
                            sha256_file(path) for path in centurion.references
                        ),
                        control_sha256="f" * 64,
                    )
                    if group.character == "Rhiannon"
                    else group
                    for group in plan.groups
                ),
            )
            with patch(
                "vntts.pregeneration.jobs.queue._voice_content_identity",
                wraps=_voice_content_identity,
            ) as identity:
                current = store.materialize(job, revised)
            self.assertLessEqual(identity.call_count, 8)
            changes = OfflinePackPublisher().inspect_changes(job, current)
            self.assertEqual((changes.reused, changes.new), (10, 22))
            restarted = PregenerationInputStore(jobs).materialize(job, revised)
            changes = OfflinePackPublisher().inspect_changes(job, restarted)
            self.assertEqual((changes.reused, changes.new), (10, 22))
            renderer = PocketRenderer()
            generate_prepared(restarted, renderer)
            self.assertEqual(len(renderer.requests), 22)
            self.assertCountEqual(
                [
                    request.text
                    for request in renderer.requests
                    if request.voice == "Rhiannon"
                ],
                ["Chapter dialogue 0.", "Chapter dialogue 16."],
            )
            changes = OfflinePackPublisher().inspect_changes(job, restarted)
            self.assertEqual((changes.reused, changes.new), (32, 0))

    def test_story_coverage_includes_verified_unpublished_partial_recordings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _manifest = self.fixture(root)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            generate_prepared(
                prepared,
                PocketRenderer(),
                include_characters=("Narrator", "Hotelier"),
            )
            content = inspect_story_index(job.story_index)
            selection = content.selections[0].selection_id
            inspector = StoryAudioInspector(content, jobs)
            with patch(
                "vntts.pregeneration.jobs.pack.load_generation_state_from_snapshot",
                wraps=load_generation_state_from_snapshot,
            ) as loaded:
                coverage = inspector.inspect(selection)
                self.assertEqual((coverage.generated, coverage.missing), (2, 2))
                self.assertIsNone(coverage.manifest)
                self.assertEqual(inspector.inspect(selection), coverage)
                self.assertEqual(loaded.call_count, 1)
            generate_prepared(prepared, PocketRenderer())
            coverage = inspector.inspect(selection)
            self.assertEqual((coverage.generated, coverage.missing), (4, 0))
            restarted = StoryAudioInspector(content, jobs)
            with (
                patch(
                    "vntts.pregeneration.jobs.pack.load_stable_generation_queue"
                ) as parsed,
                patch(
                    "vntts.pregeneration.jobs.pack.load_generation_state_from_snapshot"
                ) as validated,
            ):
                self.assertEqual(restarted.inspect(selection), coverage)
                parsed.assert_not_called()
                validated.assert_not_called()
            state = load_generation_state(
                generation_state_path(prepared.output_directory), prepared.queue
            )
            audio = (
                prepared.output_directory / next(iter(state["items"].values()))["path"]
            )
            before = audio.stat()
            payload = audio.read_bytes()
            audio.write_bytes(payload[:-1] + bytes([payload[-1] ^ 1]))
            os.utime(audio, ns=(before.st_atime_ns, before.st_mtime_ns))
            self.assertEqual(inspector.inspect(selection), coverage)
            self.assertEqual(restarted.inspect(selection), coverage)
            self.assertEqual(
                StoryAudioInspector(content, jobs).inspect(selection), coverage
            )

    def test_recording_index_skips_unrelated_inputs_but_rechecks_changed_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            generate_prepared(
                prepared,
                PocketRenderer(),
                include_characters=("Narrator",),
            )
            content = inspect_story_index(job.story_index)
            StoryAudioInspector(content, jobs).inspect(
                content.selections[0].selection_id
            )
            queue = VoiceGenerationQueue.load(prepared.queue)
            unrelated = replace(queue.items[0], line_id="unrelated-line")
            document = load_generation_input_metadata(prepared.directory)
            state_path = generation_state_path(prepared.output_directory)
            arguments = (
                jobs,
                prepared.directory,
                state_path,
                document,
                {unrelated.queue_id: unrelated},
            )
            self.assertFalse(_may_have_saved_recordings(*arguments))
            original = state_path.read_bytes()
            try:
                state_path.write_bytes(original + b"changed")
                self.assertTrue(_may_have_saved_recordings(*arguments))
            finally:
                state_path.write_bytes(original)
            self.assertFalse(_may_have_saved_recordings(*arguments))

    def test_recording_index_keeps_sqlite_sidecar_admission_on_restart(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            generate_prepared(prepared, PocketRenderer())
            content = inspect_story_index(job.story_index)
            selection = content.selections[0].selection_id
            self.assertEqual(
                StoryAudioInspector(content, jobs).inspect(selection).generated, 4
            )
            queue = VoiceGenerationQueue.load(prepared.queue)
            unrelated = replace(queue.items[0], line_id="unrelated-line")
            state = generation_state_path(prepared.output_directory)
            target = root / "unrelated"
            target.write_bytes(b"keep this file")
            for suffix in ("-journal", "-wal", "-shm"):
                with self.subTest(suffix=suffix):
                    sidecar = state.with_name(state.name + suffix)
                    sidecar.symlink_to(target)
                    try:
                        with self.assertRaisesRegex(OfflinePackError, "regular file"):
                            StoryAudioInspector(content, jobs).inspect(selection)
                        with self.assertRaisesRegex(ValueError, "regular file"):
                            _may_have_saved_recordings(
                                jobs,
                                prepared.directory,
                                state,
                                load_generation_input_metadata(prepared.directory),
                                {unrelated.queue_id: unrelated},
                            )
                    finally:
                        sidecar.unlink()
            self.assertEqual(target.read_bytes(), b"keep this file")

    @pocket_model_readiness(True)
    def test_sql_readiness_keeps_unselected_path_validation_on_restart(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original, jobs, _plan, manifest = self.fixture(root)
            content = inspect_story_index(original.catalog_story_index)
            job = jobs.create_or_resume(content, ("selected", "later"))
            plan = VoicePlanStore(
                jobs, voice_library=VoiceLibrary(root / "library")
            ).create(
                job,
                AppSettings(
                    speech_backend="pocket-tts",
                ),
                manifest_path=manifest,
            )
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            generate_prepared(prepared, PocketRenderer())
            inspector = StoryAudioInspector(content, jobs)
            self.assertEqual(inspector.inspect("selected").generated, 4)
            self.assertTrue((jobs.root / "recordings.sqlite3").exists())
            state = load_generation_state(
                generation_state_path(prepared.output_directory), prepared.queue
            )
            saved = next(
                value
                for value in state["items"].values()
                if value["line_id"] == "not-selected"
            )
            audio = prepared.output_directory / saved["path"]
            target = root / "outside.wav"
            target.write_bytes(audio.read_bytes())
            audio.unlink()
            audio.symlink_to(target)
            with self.assertRaisesRegex(
                OfflinePackError, "stay within generation output"
            ):
                inspector.inspect("selected")
            with self.assertRaisesRegex(
                OfflinePackError, "stay within generation output"
            ):
                StoryAudioInspector(content, jobs).inspect("selected")

    @pocket_model_readiness(True)
    def test_story_coverage_uses_saved_metadata_without_reopening_wavs(self):
        for shared_state in (False, True):
            with (
                self.subTest(shared_state=shared_state),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                job, jobs, plan, manifest = self.fixture(root)
                content = inspect_story_index(job.catalog_story_index)
                store = PregenerationInputStore(jobs)
                if not shared_state:
                    prepared = store.materialize(job, plan)
                    generate_prepared(prepared, PocketRenderer())
                other_job = jobs.create_or_resume(
                    content, ("selected", "later") if shared_state else ("later",)
                )
                other_plan = VoicePlanStore(
                    jobs, voice_library=VoiceLibrary(root / "library")
                ).create(
                    other_job,
                    AppSettings(
                        speech_backend="pocket-tts",
                    ),
                    manifest_path=manifest,
                )
                other = store.materialize(other_job, other_plan)
                renderer = PocketRenderer()
                renderer.inspect_state = lambda request: setattr(
                    renderer,
                    "pcm",
                    audio_samples()
                    * (0.5 if request.text == "Do not include me." else 1.0),
                )
                if shared_state:
                    generate_prepared(other, renderer)
                else:
                    run_bulk_generation(
                        other.queue,
                        other.output_directory,
                        renderer,
                        provider="pocket-tts",
                        model="pocket-tts",
                        generation_profile="default",
                        retries=0,
                        control_files={"voice_manifest": other.voice_manifest},
                    )
                inspector = StoryAudioInspector(content, jobs)
                with patch(
                    "vntts.authoring.generation_state.validate_success_file_with_speech_quality",
                    wraps=validate_success_file_with_speech_quality,
                ) as validated:
                    for _ in range(2):
                        self.assertEqual(inspector.inspect("selected").generated, 4)
                        self.assertEqual(inspector.inspect("later").generated, 1)
                    validated.assert_not_called()
                state = load_generation_state(
                    generation_state_path(other.output_directory), other.queue
                )
                saved = next(
                    value
                    for value in state["items"].values()
                    if value["line_id"] == "not-selected"
                )
                audio = other.output_directory / saved["path"]
                audio.write_bytes(b"damaged unselected chapter")
                self.assertEqual(inspector.inspect("selected").generated, 4)
                self.assertEqual(
                    StoryAudioInspector(content, jobs).inspect("selected").generated, 4
                )
                self.assertEqual(inspector.inspect("later").generated, 1)
                self.assertEqual(
                    StoryAudioInspector(content, jobs).inspect("later").generated, 1
                )
                if shared_state:
                    revised = replace(
                        plan,
                        groups=tuple(
                            replace(group, control_sha256="e" * 64)
                            for group in plan.groups
                        ),
                    )
                    selected_input = store.materialize(job, revised)
                    changes = OfflinePackPublisher().inspect_changes(
                        job, selected_input
                    )
                    self.assertEqual((changes.reused, changes.new), (4, 0))
                queue, digest = load_stable_generation_queue(other.queue)
                for malformed in ("unknown_status", "unknown_queue"):
                    changed = json.loads(json.dumps(state))
                    if malformed == "unknown_status":
                        changed["items"][
                            next(
                                key
                                for key, value in changed["items"].items()
                                if value["line_id"] == "not-selected"
                            )
                        ]["status"] = "unknown"
                    else:
                        changed["items"]["unknown-queue"] = saved
                    with self.assertRaises(BulkGenerationError):
                        load_generation_state_from_snapshot(
                            generation_state_path(other.output_directory),
                            queue,
                            digest,
                            state_document=changed,
                            selected_line_ids=frozenset(job.selected_line_ids),
                        )

    def test_restart_imports_missing_results_without_changing_existing_decisions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            revised = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="e" * 64) for group in plan.groups
                ),
            )
            current = store.materialize(job, revised)
            generate_prepared(
                current,
                PocketRenderer(
                    [RuntimeError("recorded failure"), RuntimeError("recorded failure")]
                ),
                include_characters=("Rhiannon",),
            )
            state_path = generation_state_path(current.output_directory)
            before = load_generation_state(state_path, current.queue)
            protected = dict(before["items"])
            generate_prepared(
                original, PocketRenderer(), include_characters=("Narrator", "Hotelier")
            )
            candidates = load_generation_state(
                generation_state_path(original.output_directory), original.queue
            )["items"]
            reviewed_id = next(
                queue_id
                for queue_id, item in candidates.items()
                if item["line_id"] == "hotelier"
            )

            def review_before_reuse_lease(*args, **kwargs):
                generate_prepared(
                    current, PocketRenderer(), include_queue_ids=(reviewed_id,)
                )
                review_generation_item(state_path, reviewed_id, "rejected")
                protected[reviewed_id] = load_generation_state(
                    state_path, current.queue
                )["items"][reviewed_id]
                return GenerationLease(*args, **kwargs)

            with patch(
                "vntts.pregeneration.jobs.queue.GenerationLease",
                side_effect=review_before_reuse_lease,
            ):
                restarted = PregenerationInputStore(jobs)
                self.assertEqual(restarted.materialize(job, revised), current)

            published = load_generation_state(state_path, current.queue)
            for provenance, controls in before["synthesis_controls"].items():
                self.assertEqual(published["synthesis_controls"][provenance], controls)
            after = published["items"]
            self.assertEqual(len(after), 4)
            self.assertEqual(protected[reviewed_id]["review_status"], "rejected")
            for queue_id, item in protected.items():
                self.assertEqual(after[queue_id], item)
            for queue_id, item in candidates.items():
                if queue_id != reviewed_id:
                    self.assertEqual(
                        after[queue_id]["file_sha256"], item["file_sha256"]
                    )
                    self.assertTrue(
                        (current.output_directory / after[queue_id]["path"]).samefile(
                            original.output_directory / item["path"]
                        )
                    )

    def test_completed_recordings_are_linked_without_readmission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            state = load_generation_state(
                generation_state_path(original.output_directory), original.queue
            )
            sources = {
                original.output_directory / item["path"]
                for item in state["items"].values()
            }
            revised = replace(
                plan,
                groups=tuple(
                    replace(group, control_sha256="e" * 64) for group in plan.groups
                ),
            )
            with patch.object(
                audio_store_module, "_wav_digest", wraps=audio_store_module._wav_digest
            ) as admitted:
                current = store.materialize(job, revised)
            self.assertTrue(
                all(call.args[0] not in sources for call in admitted.call_args_list)
            )
            saved = load_generation_state(
                generation_state_path(current.output_directory),
                current.queue,
                validate_files=False,
            )
            self.assertEqual(len(saved["items"]), 4)
            self.assertEqual(store.materialize(job, revised), current)
            library = GeneratedAudioLibrary.load_optional(
                generation_state_path(current.output_directory)
            )
            self.assertIsNotNone(library)
            self.assertEqual(
                library.index.metadata["source_queue_sha256"], current.queue_sha256
            )
            for item in saved["items"].values():
                self.assertIsNotNone(
                    library.reserve(item["line_id"], item["text_sha256"])
                )
                target = current.output_directory / item["path"]
                self.assertTrue(any(target.samefile(source) for source in sources))

    def test_changed_generation_profile_does_not_reuse_completed_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            revised = replace(
                plan,
                synthesis_controls_sha256="d" * 64,
                synthesis_profile="natural",
                groups=tuple(
                    replace(group, control_sha256="e" * 64) for group in plan.groups
                ),
            )
            current = store.materialize(job, revised)
            self.assertFalse(current.output_directory.exists())

    def test_changed_narrator_controls_preserve_unaffected_completed_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, manifest = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            donor = CharacterVoiceRegistry.from_file(manifest).resolve("Rhiannon")
            self.assertIsNotNone(donor)
            revised = replace(
                plan,
                synthesis_controls_sha256="d" * 64,
                groups=tuple(
                    replace(
                        group,
                        source_id="character:rhiannon",
                        source_character="Rhiannon",
                        source_speaker=donor.speaker,
                        reference_sha256s=tuple(
                            sha256_file(path) for path in donor.references
                        ),
                        narrator_candidate=None,
                        control_sha256="e" * 64,
                    )
                    if group.route == "narrator"
                    else group
                    for group in plan.groups
                ),
            )
            current = store.materialize(job, revised)
            state = load_generation_state(
                generation_state_path(current.output_directory), current.queue
            )
            self.assertEqual(
                {value["line_id"] for value in state["items"].values()},
                {"rhiannon", "original"},
            )

    def test_unrelated_plan_controls_hash_does_not_invalidate_recordings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            revised = replace(
                plan,
                synthesis_controls_sha256="d" * 64,
                groups=tuple(
                    replace(group, control_sha256="e" * 64) for group in plan.groups
                ),
            )
            current = store.materialize(job, revised)
            state = load_generation_state(
                generation_state_path(current.output_directory), current.queue
            )
            self.assertEqual(
                {value["line_id"] for value in state["items"].values()},
                {
                    value["line_id"]
                    for value in load_generation_state(
                        generation_state_path(original.output_directory), original.queue
                    )["items"].values()
                },
            )

    def test_unrelated_damaged_previous_job_does_not_block_preparation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self.fixture(root)
            store = PregenerationInputStore(jobs)
            original = store.materialize(job, plan)
            generate_prepared(original, PocketRenderer())
            original.voice_manifest.write_bytes(b"damaged unrelated manifest")
            other_job = replace(
                job, job_id="b" * 24, selected_line_ids=("not-selected",)
            )
            current = store.materialize(
                other_job, replace(plan, job_id=other_job.job_id)
            )
            self.assertEqual(
                [
                    item.line_id
                    for item in VoiceGenerationQueue.load(current.queue).items
                ],
                ["not-selected"],
            )
            self.assertFalse(current.output_directory.exists())

    def test_materialization_rejects_duplicate_selected_line_ids(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(root)
            repeated = replace(job, selected_line_ids=(job.selected_line_ids[0],) * 2)

            with self.assertRaisesRegex(
                PregenerationQueueError, "duplicate identities"
            ):
                PregenerationInputStore(jobs).materialize(repeated, voice_plan)

    def test_materializes_narrator_by_source_id_not_friendly_label(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, manifest = self.fixture(root)
            voice_plan = replace(
                voice_plan,
                groups=tuple(
                    replace(group, source_character="Friendly narrator label")
                    if group.route == "narrator"
                    else group
                    for group in voice_plan.groups
                ),
            )

            result = PregenerationInputStore(jobs).materialize(job, voice_plan)

            self.assertEqual(result.narrator_fallback_roles, ("Hotelier",))
            narrator = CharacterVoiceRegistry.from_file(result.voice_manifest).resolve(
                "Narrator"
            )
            self.assertEqual(narrator.source_character, "Centurion")
            self.assertEqual(narrator.speaker, "centurion-v1")
            self.assertEqual(
                tuple(sha256_file(reference) for reference in narrator.references),
                (sha256_file(manifest.parent / "references" / "centurion.wav"),),
            )

    def test_materialization_records_build_and_reuse_phase_timings(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(root)
            store = PregenerationInputStore(jobs)
            with patch(
                "vntts.pregeneration.jobs.queue.record_background_operation"
            ) as record:
                store.materialize(job, voice_plan)
                store.materialize(job, voice_plan)

            operations = [call.args[0] for call in record.call_args_list]
            self.assertIn("pregeneration-input-publish", operations)
            self.assertIn("pregeneration-input-reuse", operations)
            self.assertTrue(
                all(
                    call.args[1] >= 0 and call.kwargs["cpu_ms"] >= 0
                    for call in record.call_args_list
                )
            )

    @pocket_model_readiness(True)
    def test_classifies_mixed_and_pure_audio_events(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story_path = write_content(root / "content")
            story = load_story_index_document(story_path)
            records = [record.to_record() for record in story.records]
            for line_id, sequence, text in (
                ("mixed-event", 5, "*cough* Who is there?"),
                ("pure-event", 6, "*chirp*"),
            ):
                records.append(
                    {
                        "record_type": "line",
                        "line_id": line_id,
                        "chapter": "1",
                        "sequence": sequence,
                        "speaker": "Narrator",
                        "voice_character": "Narrator",
                        "text": text,
                        "kind": "dialogue",
                        "collection_id": "selected",
                        "source_audio_status": "absent",
                        "speakable": True,
                    }
                )
            write_story_index_document(story_path, story.metadata, records)
            content = inspect_story_index(story_path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )

            with (
                patch(
                    "vntts.pregeneration.jobs.queue.audio_event_plan_for_record",
                    wraps=audio_event_plan_for_record,
                ) as parse_events,
                patch(
                    "vntts.pregeneration.jobs.queue.load_stable_generation_queue",
                    wraps=load_stable_generation_queue,
                ) as load_queue,
            ):
                store = PregenerationInputStore(jobs)
                result = store.materialize(job, plan, defer_recordings=True)
                forecast = OfflinePackPublisher().inspect_changes(
                    job, result, prepared_by=store
                )
                self.assertEqual(forecast.omissions, 1)
                self.assertFalse(result.output_directory.exists())
                store.prepare_output(result)
            # Materialization reads the queue once. Forecast and preparation reuse it.
            load_queue.assert_called_once()
            self.assertEqual(load_queue.call_args.args[0].name, "queue.jsonl")
            self.assertNotEqual(load_queue.call_args.args[0], result.queue)
            self.assertLessEqual(parse_events.call_count, result.queue_items + 1)
            queue = VoiceGenerationQueue.load(result.queue)
            queue_by_line = {item.line_id: item.queue_id for item in queue.items}
            omission = load_generation_state(
                generation_state_path(result.output_directory), result.queue
            )["items"][queue_by_line["pure-event"]]
            self.assertEqual(omission["status"], "omitted")
            library = GeneratedAudioLibrary.load_optional(
                generation_state_path(result.output_directory)
            )
            self.assertIsNotNone(library)
            self.assertIsNotNone(
                library.find_audio_event_omission("pure-event", omission["text_sha256"])
            )
            original = jobs.catalog.input_document(result.directory)
            self.assertIsNotNone(original)

            def replace_metadata(document):
                with (
                    closing(sqlite3.connect(jobs.catalog.path)) as connection,
                    connection,
                ):
                    updated = connection.execute(
                        "UPDATE generation_inputs SET payload = ? WHERE directory = ?",
                        (json.dumps(document), str(result.directory.resolve())),
                    )
                    self.assertEqual(updated.rowcount, 1)

            for field, value, error in (
                (
                    "audio_event_projection_queue_ids",
                    ["unknown"],
                    "projection queue ids changed",
                ),
                (
                    "audio_event_projection_queue_ids",
                    [queue_by_line["pure-event"]],
                    "projection queue ids changed",
                ),
                (
                    "audio_event_projection_queue_ids",
                    [],
                    "projection queue ids changed",
                ),
                (
                    "audio_event_omission_queue_ids",
                    [queue_by_line["mixed-event"]],
                    "omission queue ids changed",
                ),
                ("audio_event_omission_queue_ids", [], "omission queue ids changed"),
                (
                    "audio_event_projection_queue_ids",
                    [1],
                    "projection queue ids are invalid",
                ),
                ("queue_items", 5, "queue item counts changed"),
                ("queue_items", True, "queue items must be"),
                ("ready_items", 6, "queue item counts changed"),
                ("ready_items", 4, "queue item counts changed"),
                ("narrator_fallback_roles", [], "narrator fallback roles changed"),
                (
                    "narrator_fallback_roles",
                    ["Other"],
                    "narrator fallback roles changed",
                ),
                ("ready_items", -1, "ready items must be"),
                ("fish_audio_events", 1, "Fish audio event policy changed"),
            ):
                with self.subTest(field=field, value=value):
                    replace_metadata({**original, field: value})
                    with self.assertRaisesRegex(PregenerationQueueError, error):
                        PregenerationInputStore(jobs).materialize(job, plan)
                    with self.assertRaisesRegex(PregenerationQueueError, error):
                        store.materialize(job, plan, defer_recordings=True)
            replace_metadata(original)
            with patch(
                "vntts.pregeneration.jobs.queue.load_stable_generation_queue",
                wraps=load_stable_generation_queue,
            ) as load_queue:
                self.assertEqual(
                    PregenerationInputStore(jobs).materialize(job, plan), result
                )
            load_queue.assert_called_once_with(result.queue)

        self.assertEqual(result.queue_items, 6)
        self.assertEqual(result.ready_items, 5)
        self.assertEqual(result.progress_items, 6)
        self.assertEqual(
            result.audio_event_projection_queue_ids,
            (queue_by_line["mixed-event"],),
        )
        self.assertEqual(
            result.audio_event_omission_queue_ids,
            (queue_by_line["pure-event"],),
        )

    def test_fish_queue_routes_render_events_and_keep_native_partial_projection(self):
        with TemporaryDirectory() as directory:
            pure = queue_item("pure", text="*whimper*")
            mixed = queue_item("mixed", text="*panting* I'm here...")
            native = queue_item("native", text="*cough* Who is there?")
            native["source_audio_completeness"] = "partial"
            queue = VoiceGenerationQueue.load(
                write_queue(Path(directory) / "queue.jsonl", [pure, mixed, native])
            )
            routes = {"routes": {"Hero": (None, (), None)}, "narrator_roles": ()}
            projections, omissions, ready = _generation_queue_routes(
                queue, routes, backend="fish-s2-pro"
            )
            self.assertEqual(projections, (native["queue_id"],))
            self.assertEqual(omissions, ())
            self.assertEqual(ready, len(queue.items))
            legacy = _generation_queue_routes(queue, routes, backend="pocket-tts")
            self.assertEqual(set(legacy[0]), {mixed["queue_id"], native["queue_id"]})
            self.assertEqual(legacy[1], (pure["queue_id"],))

    def test_fish_contract_gets_new_input_without_reusing_legacy_omissions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path = write_content(root / "content")
            story = load_story_index_document(story_path)
            records = [record.to_record() for record in story.records]
            records[1]["text"] = "*whimper*"
            write_story_index_document(story_path, story.metadata, records)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(inspect_story_index(story_path), ("selected",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(speech_backend="fish-s2-pro"),
                manifest_path=manifest,
            )
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            queue = VoiceGenerationQueue.load(prepared.queue)
            self.assertFalse(prepared.audio_event_omission_queue_ids)
            self.assertFalse(prepared.audio_event_projection_queue_ids)
            self.assertEqual(prepared.ready_items, len(queue.items))
            self.assertFalse(generation_state_path(prepared.output_directory).exists())
            legacy_identity = canonical_document_sha256(
                {
                    "generation_input_schema_version": 4,
                    "job_id": job.job_id,
                    "story_index_sha256": job.story_index_sha256,
                    "selected_line_ids": list(job.selected_line_ids),
                    "groups": [
                        {
                            "group_id": group.group_id,
                            "control_sha256": group.control_sha256,
                            "route": group.route,
                            "source_id": group.source_id,
                        }
                        for group in plan.groups
                    ],
                }
            )
            self.assertNotEqual(_generation_input_identity(job, plan), legacy_identity)
            self.assertEqual(
                PregenerationInputStore(jobs).materialize(job, plan), prepared
            )

    def test_fish_reopens_changed_prompts_and_reuses_only_unchanged_takes(self):
        for source, prompt in (
            ("[A thick notebook]", "A thick notebook"),
            ("18:00 I hope so.", "Eighteen hundred. I hope so."),
            ("※On Credit※", "On Credit"),
        ):
            with self.subTest(source=source):
                self._check_fish_prompt_reuse(source, prompt)

    def _check_fish_prompt_reuse(self, source, prompt):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, _ = self._fish_inputs(root, note=source)
            self._cacheable_publisher()
            with patch("vntts.pregeneration.jobs.queue.FISH_AUDIO_EVENTS_VERSION", 1):
                old = PregenerationInputStore(jobs).materialize(job, plan)
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.model_name = plan.recording_model
            options = dict(
                provider=renderer.name,
                model=renderer.model_name,
                generation_profile=plan.synthesis_profile,
                retries=0,
                control_files={"voice_manifest": old.voice_manifest},
                narrator_character="Narrator",
                synthesis_character_overrides={
                    role: "Narrator" for role in old.narrator_fallback_roles
                },
                missing_voice_policy=MissingVoicePolicy(
                    NARRATOR_ROLES, old.narrator_fallback_roles
                ),
            )
            result = run_bulk_generation(
                old.queue,
                old.output_directory,
                renderer,
                text_transform=fish_audio_event_text,
                text_transform_id="fish-audio-events-v1",
                **options,
            )
            saved = load_generation_state(result.state, old.queue)["items"]
            self.assertIn(source, [r.text for r in renderer.requests])

            store = PregenerationInputStore(jobs)
            current = store.materialize(job, plan)
            self.assertNotEqual(old.identity, current.identity)
            self.assertEqual(store.load_for_review(job.job_id, old.identity), old)
            carried = load_generation_state(
                generation_state_path(current.output_directory), current.queue
            )["items"]
            self.assertEqual(
                set(carried),
                {key for key, row in saved.items() if row["line_id"] != "rhiannon"},
            )
            self.assertTrue(carried)
            renderer.requests.clear()
            options["control_files"] = {"voice_manifest": current.voice_manifest}
            run_bulk_generation(
                current.queue, current.output_directory, renderer, **options
            )
            self.assertEqual([r.text for r in renderer.requests], [prompt])
            self.assertEqual(
                PregenerationInputStore(jobs).materialize(job, plan), current
            )

    def test_drama_and_gguf_keep_events_without_building_scene_prompts(self):
        from vntts.speech.backends.fish.model import (
            DRAMA_IDENTITY,
            DRAMA_REPO,
            MODEL_GGUF,
            MODEL_GGUF_IDENTITY,
            MODEL_GGUF_Q8,
            MODEL_GGUF_Q8_IDENTITY,
        )

        for source, identity in (
            (DRAMA_REPO, DRAMA_IDENTITY),
            (MODEL_GGUF, MODEL_GGUF_IDENTITY),
            (MODEL_GGUF_Q8, MODEL_GGUF_Q8_IDENTITY),
        ):
            with self.subTest(model=source):
                self._check_fish_events_without_context(source, identity)

    def _check_fish_events_without_context(self, source, identity):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            story_path = write_content(root / "content")
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(inspect_story_index(story_path), ("selected",))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(speech_backend="fish-s2-pro", tts_model=source),
                manifest_path=manifest,
            )
            self.assertEqual(plan.synthesis_model, identity)
            with patch(
                "vntts.pregeneration.jobs.queue._prepare_fish_generation_context"
            ) as prepare:
                prepared = PregenerationInputStore(jobs).materialize(job, plan)
                prepare.assert_not_called()
            self.assertIsNone(prepared.fish_context_plan_sha256)
            self.assertFalse(prepared.audio_event_omission_queue_ids)

    def _fish_inputs(self, root, *, one_word=False, evidence=False, note=None):
        # Scene instructions are an MLX feature. Keep the host filesystem native.
        self.enterContext(
            patch(
                "vntts.speech.runtime.platform.sys", SimpleNamespace(platform="darwin")
            )
        )
        story_path = write_content(root / "content")
        story = load_story_index_document(story_path)
        bundle = root / "source-bundle.json"
        bundle.write_text("source bundle", encoding="utf-8")
        records = [record.to_record() for record in story.records]
        records[0]["text"] = "Original line."
        if note:
            records[1]["text"] = note
        if one_word:
            records[3]["text"] = "Narcissus."
        write_story_index_document(
            story_path,
            {**story.metadata, "source_bundle": str(bundle)},
            records,
        )
        if evidence:
            add_semantic_evidence(story_path)
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(inspect_story_index(story_path), ("selected",))
        manifest = write_manifest(root / "voices")
        library = VoiceLibrary(root / "library")
        remember_voice_binding(
            library,
            CharacterVoiceRegistry.from_file(manifest),
            "Narrator",
            "character:centurion",
        )
        plan = VoicePlanStore(jobs, voice_library=library).create(
            job, AppSettings(speech_backend="fish-s2-pro"), manifest_path=manifest
        )
        return job, jobs, plan, bundle

    def _cacheable_publisher(self):
        self.enterContext(
            patch.object(
                sequence_chapters,
                "_installed_extractor",
                return_value=("1", "fixture-revision"),
            )
        )
        self.enterContext(
            patch.object(
                prepared_sequence,
                "reverse1999_live_sequence_command",
                return_value=("publisher",),
            )
        )
        return self.enterContext(
            patch.object(
                prepared_sequence,
                "_run",
                side_effect=lambda *args: publish_context_sequence(
                    *args, producer="reverse1999-extractor"
                ),
            )
        )

    def test_cached_chapter_rebinds_fish_instructions_to_the_current_dialogue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            job, jobs, plan, bundle = self._fish_inputs(root)
            publish = self._cacheable_publisher()
            first = PregenerationInputStore(jobs).materialize(
                job, plan, defer_recordings=True
            )
            story = load_story_index_document(job.story_index)
            records = [r.to_record() for r in story.records]
            records[1].update(
                text="Another line of dialogue.", speaker="Changed speaker"
            )
            edited = root / "edited.jsonl"
            write_story_index_document(edited, story.metadata, records)
            changed_job = jobs.create_or_resume(
                inspect_story_index(edited), ("selected",)
            )
            changed_plan = VoicePlanStore(
                jobs, voice_library=VoiceLibrary(root / "library")
            ).create(
                changed_job,
                AppSettings(speech_backend="fish-s2-pro"),
                manifest_path=plan.voice_manifest,
            )
            result = PregenerationInputStore(jobs).materialize(
                changed_job, changed_plan, defer_recordings=True
            )
            publish.assert_called_once()
            result.verify_files()
            self.assertNotEqual(
                first.fish_context_plan_sha256, result.fish_context_plan_sha256
            )
            reference = root / "reference.json"
            write_context_sequence(
                result.story_index, reference, bundle, producer="reverse1999-extractor"
            )
            self.assertEqual(
                (result.directory / "live-sequence.json").read_bytes(),
                reference.read_bytes(),
            )
            item = next(
                row
                for row in VoiceGenerationQueue.load(result.queue).items
                if row.line_id == "original"
            )
            self.assertIn(
                "Changed speaker: Another line of dialogue.",
                item.document[FISH_CONTEXT_INSTRUCTION_FIELD],
            )

    def test_cancel_or_change_bundle_while_caching_cannot_publish_fish_context(self):
        self._cacheable_publisher()
        for action in ("cancel", "change"):
            with self.subTest(action=action), TemporaryDirectory() as directory:
                job, jobs, plan, bundle = self._fish_inputs(Path(directory))
                cancel = Event()
                remember = sequence_chapters.ChapterCache.remember

                def interrupt(cache, payload, check):
                    if action == "cancel":
                        cancel.set()
                    else:
                        bundle.write_bytes(b"changed")
                    remember(cache, payload, check)

                with (
                    patch.object(sequence_chapters.ChapterCache, "remember", interrupt),
                    patch.object(queue_module, "fish_context_instructions") as prompts,
                    self.assertRaises(
                        PregenerationQueueCancelled
                        if action == "cancel"
                        else PregenerationQueueError
                    ),
                ):
                    PregenerationInputStore(jobs).materialize(
                        job, plan, cancellation=cancel
                    )
                prompts.assert_not_called()
                self.assertEqual(jobs.catalog.input_directories(), ())

    def test_replaced_projection_cannot_supply_new_text_under_the_same_line_id(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self._fish_inputs(Path(directory))
            write = queue_module.write_story_index

            def replace_line(path, *args):
                write(path, *args)
                payload = path.read_bytes()
                self.assertIn(b"Generate with Rhiannon.", payload)
                path.write_bytes(
                    payload.replace(
                        b"Generate with Rhiannon.", b"First line was altered."
                    )
                )

            with (
                patch.object(
                    queue_module, "write_story_index", side_effect=replace_line
                ),
                patch.object(queue_module, "stage_context_sequence") as publish,
                self.assertRaisesRegex(
                    PregenerationQueueError, "Projected story changed"
                ),
            ):
                PregenerationInputStore(jobs).materialize(
                    job, plan, defer_recordings=True
                )
            publish.assert_not_called()
            self.assertEqual(jobs.catalog.input_directories(), ())

    def test_copied_inputs_must_match_their_bindings_at_publication(self):
        for filename, label in (
            ("source-audio-semantic-evidence.json", "source-audio semantic evidence"),
            ("story-index.jsonl", "story index"),
            ("voice-manifest.json", "voice manifest"),
        ):
            with self.subTest(filename=filename), TemporaryDirectory() as directory:
                job, jobs, plan, _ = self._fish_inputs(Path(directory), evidence=True)
                publish = queue_module.publish_generation_queue

                def change_after_planning(queue, output):
                    publish(queue, output)
                    target = output.parent / filename
                    target.write_bytes(target.read_bytes() + b" ")

                with (
                    patch.object(
                        prepared_sequence,
                        "reverse1999_live_sequence_command",
                        return_value=("publisher",),
                    ),
                    patch.object(
                        prepared_sequence, "_run", side_effect=publish_context_sequence
                    ),
                    patch.object(
                        queue_module,
                        "publish_generation_queue",
                        side_effect=change_after_planning,
                    ),
                    self.assertRaisesRegex(PregenerationQueueError, f"{label} changed"),
                ):
                    PregenerationInputStore(jobs).materialize(
                        job, plan, defer_recordings=True
                    )
                self.assertEqual(jobs.catalog.input_directories(), ())

    def test_fish_staging_rejects_changes_before_deriving_instructions(self):
        for change, message in (
            ("story", "Fish story changed"),
            ("plan", "Fish sequence changed"),
            ("removed", "Fish sequence is unavailable"),
            ("source", "Fish scene source changed"),
            ("failed_with_changed_source", "Fish scene source changed"),
            ("cancel", "cancelled"),
        ):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                job, jobs, plan, bundle = self._fish_inputs(Path(directory))
                store = PregenerationInputStore(jobs)
                cancel = Event()

                def change_after_validation(story, digest, output, **options):
                    if change == "failed_with_changed_source":
                        bundle.write_bytes(b"replaced")
                        raise PreparedSequenceError("publisher failed")
                    staged = prepared_sequence.stage_context_sequence(
                        story, digest, output, **options
                    )
                    if change == "cancel":
                        cancel.set()
                    elif change == "removed":
                        output.unlink()
                    else:
                        path = {"story": story.path, "plan": output, "source": bundle}[
                            change
                        ]
                        path.write_bytes(path.read_bytes() + b" ")
                    return staged

                error = (
                    PregenerationQueueCancelled
                    if change == "cancel"
                    else PregenerationQueueError
                )
                with (
                    patch.object(
                        prepared_sequence,
                        "reverse1999_live_sequence_command",
                        return_value=("publisher",),
                    ),
                    patch.object(
                        prepared_sequence, "_run", side_effect=publish_context_sequence
                    ),
                    patch.object(
                        queue_module,
                        "stage_context_sequence",
                        side_effect=change_after_validation,
                    ),
                    patch.object(
                        queue_module, "fish_context_instructions"
                    ) as instructions,
                    self.assertRaisesRegex(error, message),
                ):
                    store.materialize(job, plan, cancellation=cancel)
                instructions.assert_not_called()
                self.assertEqual(jobs.catalog.input_directories(), ())
                self.assertFalse(
                    list(jobs.directory_for(job.job_id).glob(".fish-context-*"))
                )

    def test_fish_uses_the_same_projection_for_prompts_evidence_and_queue(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self._fish_inputs(Path(directory), evidence=True)
            store = PregenerationInputStore(jobs)
            with (
                patch.object(
                    prepared_sequence,
                    "reverse1999_live_sequence_command",
                    return_value=("publisher",),
                ),
                patch.object(
                    prepared_sequence, "_run", side_effect=publish_context_sequence
                ),
                patch(
                    "vntts.authoring.queue_builder.load_story_index_snapshot"
                ) as parse_queue_story,
                patch.object(
                    prepared_sequence, "load_story_index_snapshot"
                ) as parse_sequence_story,
                patch.object(
                    queue_module,
                    "load_story_index_snapshot",
                    wraps=queue_module.load_story_index_snapshot,
                ) as parse_projection,
                patch.object(
                    queue_module,
                    "fish_context_instructions",
                    wraps=queue_module.fish_context_instructions,
                ) as prompts,
            ):
                result = store.materialize(job, plan, defer_recordings=True)
                prompts.assert_called_once()
                parse_queue_story.assert_not_called()
                parse_sequence_story.assert_not_called()
                parse_projection.assert_called_once()
            result.verify_files()
            evidence = load_source_audio_semantic_evidence(
                result.source_audio_semantic_evidence, result.story_index
            )
            self.assertEqual(evidence["entries"][0]["source_line_ids"], ["original"])
            with patch(
                "vntts.pregeneration.jobs.pack.load_story_index_snapshot",
                side_effect=AssertionError("reparsed story during first forecast"),
            ):
                forecast = OfflinePackPublisher().inspect_changes(
                    job, result, prepared_by=store
                )
            self.assertEqual(
                forecast, OfflinePackPublisher().inspect_changes(job, result)
            )
            with patch.object(
                queue_module,
                "load_live_sequence_snapshot",
                wraps=queue_module.load_live_sequence_snapshot,
            ) as parse:
                self.assertEqual(
                    store.load_for_review(job.job_id, result.identity), result
                )
                parse.assert_called_once()
            fresh = PregenerationInputStore(jobs)
            with patch.object(queue_module, "stage_context_sequence") as publish:
                self.assertEqual(
                    fresh.materialize(job, plan, defer_recordings=True), result
                )
                publish.assert_not_called()
            result.story_index.write_bytes(result.story_index.read_bytes() + b" ")
            with self.assertRaisesRegex(
                OfflinePackError, "Prepared story index changed"
            ):
                OfflinePackPublisher().inspect_changes(job, result, prepared_by=store)

    def test_queue_rejects_changes_when_planning_from_the_projected_story(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self.fixture(Path(directory))
            inspect = queue_module.inspect_generation_queue

            def change_before_planning(story, *args, **kwargs):
                story.write_bytes(story.read_bytes() + b" ")
                return inspect(story, *args, **kwargs)

            with (
                patch.object(
                    queue_module,
                    "inspect_generation_queue",
                    side_effect=change_before_planning,
                ),
                self.assertRaisesRegex(
                    PregenerationQueueError, "Story index changed during queue planning"
                ),
            ):
                PregenerationInputStore(jobs).materialize(job, plan)
            self.assertEqual(jobs.catalog.input_directories(), ())

    def test_fish_context_retries_unavailable_plan_and_reuses_verified_sequence(self):
        with TemporaryDirectory() as directory:
            job, jobs, plan, bundle = self._fish_inputs(Path(directory))
            store = PregenerationInputStore(jobs)

            with patch(
                "vntts.pregeneration.jobs.queue.stage_context_sequence",
                side_effect=PreparedSequenceError("temporarily unavailable"),
            ):
                without_context = store.materialize(job, plan)
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.model_name = plan.synthesis_model
            old_result = run_bulk_generation(
                without_context.queue,
                without_context.output_directory,
                renderer,
                provider=plan.synthesis_backend,
                model=plan.synthesis_model,
                generation_profile=plan.synthesis_profile,
                retries=0,
                control_files={"voice_manifest": without_context.voice_manifest},
            )
            self.assertTrue(old_result.state.is_file())
            with (
                patch.object(
                    prepared_sequence,
                    "reverse1999_live_sequence_command",
                    return_value=("publisher",),
                ),
                patch.object(
                    prepared_sequence, "_run", side_effect=publish_context_sequence
                ),
                patch.object(
                    prepared_sequence,
                    "load_live_sequence_snapshot",
                    wraps=prepared_sequence.load_live_sequence_snapshot,
                ) as parse_graph,
                patch.object(
                    queue_module,
                    "_write_projected_story",
                    wraps=queue_module._write_projected_story,
                ) as project,
                patch.object(
                    queue_module,
                    "_fish_context_snapshot",
                    wraps=queue_module._fish_context_snapshot,
                ) as read_context,
            ):
                prepared = store.materialize(job, plan)
                read_context.assert_not_called()
                project.assert_called_once()
                parse_graph.assert_called_once()
            self.assertNotEqual(prepared.identity, without_context.identity)
            reused = load_generation_state(
                generation_state_path(prepared.output_directory), prepared.queue
            )
            self.assertEqual(
                {item["line_id"] for item in reused["items"].values()}, {"rhiannon"}
            )
            queue = VoiceGenerationQueue.load(prepared.queue)
            by_line = {item.line_id: item for item in queue.items}
            instruction = by_line["original"].document["vntts.fish_context_instruction"]
            self.assertIn(
                "Previous lines:\nAderyn: Generate with Rhiannon.", instruction
            )
            self.assertNotIn("Following lines:", instruction)
            self.assertEqual(
                load_generation_input_metadata(prepared.directory)[
                    "fish_context_version"
                ],
                FISH_CONTEXT_VERSION,
            )
            self.assertTrue((prepared.directory / "live-sequence.json").is_file())
            OfflinePackPublisher().inspect_changes(job, prepared, prepared_by=store)
            playback = store.sequence_preparation(prepared)
            sequence = prepared.directory / "live-sequence.json"
            with (
                patch(
                    "vntts.reading.sequence.prepare.load_live_sequence_snapshot"
                ) as parse,
                patch(
                    "vntts.reading.sequence.prepare.load_story_index_snapshot"
                ) as parse_story,
            ):
                self.assertEqual(
                    playback.prepare(
                        prepared.story_index,
                        sequence,
                        prepared.story_index_sha256,
                        prepared.fish_context_plan_sha256,
                        Event(),
                    ),
                    sequence,
                )
                parse.assert_not_called()
                parse_story.assert_not_called()
            bundle.unlink()
            with (
                patch(
                    "vntts.pregeneration.jobs.queue.stage_context_sequence",
                    side_effect=AssertionError("verified plan must be reused"),
                ),
                patch(
                    "vntts.pregeneration.jobs.queue._fish_context_snapshot",
                    side_effect=AssertionError("unchanged scene was reparsed"),
                ),
                patch.object(
                    queue_module,
                    "canonical_document_sha256",
                    wraps=queue_module.canonical_document_sha256,
                ) as digest,
            ):
                self.assertEqual(store.materialize(job, plan), prepared)
                self.assertFalse(
                    any(
                        "instructions" in call.args[0] for call in digest.call_args_list
                    )
                )
            self.assertIsNot(store.sequence_preparation(prepared), playback)
            sequence.write_bytes(sequence.read_bytes() + b" ")
            with self.assertRaisesRegex(
                PregenerationQueueError, "Fish sequence changed"
            ):
                store.materialize(job, plan)
            with self.assertRaisesRegex(
                PregenerationQueueError, "Fish sequence changed"
            ):
                store.load_for_review(job.job_id, prepared.identity)

    def test_historical_fish_context_resumes_exact_prompts_and_reuses_only_its_graph(
        self,
    ):
        with TemporaryDirectory() as directory:
            job, jobs, plan, _ = self._fish_inputs(Path(directory), one_word=True)
            store = PregenerationInputStore(jobs)
            frozen_prompt = (
                "Previous lines:\nOld context.\nFollowing lines:\nFuture context."
            )
            frozen_instructions = {
                line_id: frozen_prompt
                for line_id in ("original", "rhiannon", "unknown", "hotelier")
            }
            with (
                patch("vntts.pregeneration.jobs.queue.FISH_CONTEXT_VERSION", 1),
                patch(
                    "vntts.pregeneration.jobs.queue.fish_context_instructions",
                    return_value=frozen_instructions,
                ),
                patch.object(
                    prepared_sequence,
                    "reverse1999_live_sequence_command",
                    return_value=("publisher",),
                ),
                patch.object(
                    prepared_sequence, "_run", side_effect=publish_context_sequence
                ),
            ):
                historical = store.materialize(job, plan)
            renderer = SyntheticRenderer()
            renderer.name = "fish-s2-pro"
            renderer.model_name = plan.synthesis_model
            options = {
                "provider": plan.synthesis_backend,
                "model": plan.synthesis_model,
                "generation_profile": plan.synthesis_profile,
                "retries": 0,
                "control_files": {"voice_manifest": historical.voice_manifest},
            }
            generated = run_bulk_generation(
                historical.queue, historical.output_directory, renderer, **options
            )
            self.assertTrue(
                all(
                    request.instruction == frozen_prompt
                    for request in renderer.requests
                )
            )
            historical_queue_sha256 = sha256_file(historical.queue)
            document = load_generation_input_metadata(historical.directory)
            for explicit_version in (True, False):
                saved = dict(document)
                if not explicit_version:
                    saved.pop("fish_context_version")
                with (
                    closing(sqlite3.connect(jobs.catalog.path)) as connection,
                    connection,
                ):
                    connection.execute(
                        "UPDATE generation_inputs SET payload = ? WHERE directory = ?",
                        (json.dumps(saved), str(historical.directory.resolve())),
                    )
                with patch(
                    "vntts.pregeneration.jobs.queue.fish_context_instructions",
                    side_effect=AssertionError(
                        "historical prompts must remain immutable"
                    ),
                ):
                    self.assertEqual(
                        store.load_for_review(job.job_id, historical.identity),
                        historical,
                    )
                state = load_generation_state(generated.state, historical.queue)
                self.assertTrue(
                    all(value["prompt_applied"] for value in state["items"].values())
                )
            renderer.requests.clear()
            run_bulk_generation(
                historical.queue, historical.output_directory, renderer, **options
            )
            self.assertFalse(renderer.requests)

            with patch(
                "vntts.pregeneration.jobs.queue.stage_context_sequence",
                side_effect=AssertionError("the historical graph is safe to reuse"),
            ):
                current = store.materialize(job, plan)
            self.assertNotEqual(current.identity, historical.identity)
            self.assertNotEqual(current.queue_sha256, historical.queue_sha256)
            self.assertFalse(generation_state_path(current.output_directory).exists())
            current_document = load_generation_input_metadata(current.directory)
            self.assertEqual(
                current_document["fish_context_version"], FISH_CONTEXT_VERSION
            )
            self.assertNotEqual(
                current_document["fish_context_sha256"], document["fish_context_sha256"]
            )
            queue = VoiceGenerationQueue.load(current.queue)
            by_line = {item.line_id: item for item in queue.items}
            self.assertNotIn(
                FISH_CONTEXT_INSTRUCTION_FIELD, by_line["unknown"].document
            )
            self.assertNotIn(
                "Following lines:",
                by_line["original"].document[FISH_CONTEXT_INSTRUCTION_FIELD],
            )
            self.assertEqual(sha256_file(historical.queue), historical_queue_sha256)
            self.assertEqual(
                store.load_for_review(job.job_id, current.identity), current
            )

    @pocket_model_readiness(True)
    def test_materializes_one_voice_despite_portrait_and_bank_variants(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story_path = write_content(root / "content")
            story = load_story_index_document(story_path)
            records = [record.to_record() for record in story.records]
            next(
                record for record in records if record["line_id"] == "not-selected"
            ).update(portrait="young", source_bank="young.bnk")
            write_story_index_document(story_path, story.metadata, records)
            content = inspect_story_index(story_path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected", "later"))
            manifest = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest,
            )
            variants = [group for group in plan.groups if group.character == "Rhiannon"]
            self.assertEqual(len(variants), 1)
            self.assertEqual(
                {group.source_character for group in variants}, {"Rhiannon"}
            )

            result = PregenerationInputStore(jobs).materialize(job, plan)
            queue = VoiceGenerationQueue.load(result.queue)
            routes = {item.line_id: item for item in queue.items}

        self.assertEqual(routes["rhiannon"].speaker, "Aderyn")
        self.assertEqual(routes["rhiannon"].voice_character, "Rhiannon")
        self.assertEqual(routes["not-selected"].speaker, "Rhiannon")
        self.assertEqual(routes["not-selected"].voice_character, "Rhiannon")

    @pocket_model_readiness(True)
    def test_projects_semantic_evidence_to_selected_lines(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(
                add_semantic_evidence(write_content(root / "content"))
            )
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            manifest = write_manifest(root / "voices")
            settings = AppSettings(
                speech_backend="pocket-tts",
            )
            library = VoiceLibrary(root / "library")
            remember_voice_binding(
                library,
                CharacterVoiceRegistry.from_file(manifest),
                "Narrator",
                "character:centurion",
            )
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                settings,
                manifest_path=manifest,
            )

            source_evidence = root / "content" / "source-audio-semantic-evidence.json"
            original_evidence = source_evidence.read_bytes()
            source_evidence.write_bytes(b"corrupt")
            with self.assertRaisesRegex(
                PregenerationQueueError, "source-audio evidence is invalid"
            ):
                PregenerationInputStore(jobs).materialize(job, plan)
            source_evidence.write_bytes(original_evidence)

            with (
                patch(
                    "vntts.source_audio_semantics.validate_source_audio_semantic_evidence",
                    wraps=validate_source_audio_semantic_evidence,
                ) as evidence_validation,
                patch(
                    "vntts.source_audio_semantics.load_story_index_document",
                    wraps=load_story_index_document,
                ) as story_load,
            ):
                result = PregenerationInputStore(jobs).materialize(job, plan)
            evidence = load_source_audio_semantic_evidence(
                result.source_audio_semantic_evidence,
                result.story_index,
            )
            selected_story = load_story_index_document(result.story_index)

        self.assertEqual(len(evidence["entries"]), 1)
        self.assertEqual(evidence["entries"][0]["source_line_ids"], ["original"])
        self.assertEqual(
            selected_story.metadata["source_audio_semantics"]["applied_count"],
            1,
        )
        self.assertEqual(evidence_validation.call_count, 2)
        story_load.assert_not_called()

    def test_same_identity_resumes_without_rewriting(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(root)
            store = PregenerationInputStore(jobs)

            first = store.materialize(job, voice_plan)
            timestamp = first.queue.stat().st_mtime_ns
            second = store.materialize(job, voice_plan)

            self.assertEqual(
                first.identity,
                "e0d9cb8704ab8f8acf460f38b645fdbfd8714dd38a2db045e4fe9cf392bd0e83",
            )
            self.assertEqual(first, second)
            self.assertEqual(second.queue.stat().st_mtime_ns, timestamp)

    @pocket_model_readiness(True)
    def test_resume_rebuilds_queue_for_changed_effect_coverage(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        covered = set()
        self.enterContext(
            patch(
                "vntts.reading.content.original_speech.native_story_effect",
                side_effect=lambda record, *, reverse_story: (
                    object() if reverse_story and record["line_id"] in covered else None
                ),
            )
        )
        job, jobs, _initial_plan, manifest = self.fixture(root)
        planner = VoicePlanStore(jobs, voice_library=VoiceLibrary(root / "library"))
        settings = AppSettings(speech_backend="pocket-tts")
        plan = planner.create(job, settings, manifest_path=manifest)
        store = PregenerationInputStore(jobs)
        old = store.materialize(job, plan)
        store.confirm(old)
        generate_prepared(old, PocketRenderer())
        old_state = generation_state_path(old.output_directory)
        old_items = load_generation_state(old_state, old.queue)["items"]
        old_queue = old.queue.read_bytes()
        publisher = OfflinePackPublisher()
        self.assertEqual(publisher.inspect_changes(job, old).original, 0)
        dialogue, _ = jobs._selected_dialogue(job)
        self.assertIn("rhiannon", {line.line_id for line in dialogue.to_voice})

        covered.add("not-selected")
        self.assertEqual(store.materialize(job, plan), old)

        covered.add("rhiannon")
        updated_plan = planner.create(job, settings, manifest_path=manifest)
        updated = store.materialize(job, updated_plan)
        self.assertNotEqual(updated.identity, old.identity)
        self.assertTrue(store.was_confirmed(updated))
        self.assertEqual(publisher.inspect_changes(job, updated).original, 1)
        dialogue, _ = jobs._selected_dialogue(job)
        self.assertNotIn("rhiannon", {line.line_id for line in dialogue.to_voice})
        remaining = {
            item.queue_id
            for item in old.checked_queue().items
            if item.line_id != "rhiannon"
        }
        self.assertEqual(
            {item.queue_id for item in updated.checked_queue().items}, remaining
        )
        updated_state = generation_state_path(updated.output_directory)
        updated_items = load_generation_state(updated_state, updated.queue)["items"]
        self.assertEqual(
            {key: value["file_sha256"] for key, value in updated_items.items()},
            {key: old_items[key]["file_sha256"] for key in remaining},
        )
        restarted = PregenerationInputStore(PregenerationJobStore(jobs.root))
        self.assertEqual(restarted.materialize(job, updated_plan), updated)
        self.assertTrue(restarted.was_confirmed(updated))

        covered.clear()
        self.assertEqual(store.materialize(job, plan), old)
        self.assertEqual(publisher.inspect_changes(job, old).original, 0)
        self.assertEqual(old.queue.read_bytes(), old_queue)
        self.assertEqual(
            load_generation_state(old_state, old.queue)["items"], old_items
        )

    def test_all_speaker_names_use_current_narrator_outside_the_cast(self):
        from vntts.authoring.cli_generation import (
            create_generation_parser,
            run_generation,
        )
        from vntts.pregeneration.jobs.generation import OfflineGenerationWorker
        from vntts.pregeneration.jobs.pack import OfflinePackPublisher
        from vntts.pregeneration.jobs.recovery import OfflineRecoveryWorker
        from vntts.reading.content.discovery import discover_prepared_audio

        root = Path(self.enterContext(TemporaryDirectory()))
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(
            inspect_story_index(write_content(root / "content")), ("later",)
        )
        library = VoiceLibrary(root / "library")
        library.select("Rhiannon", route="voice", source_id="preset:jean")
        plans = VoicePlanStore(jobs, voice_library=library)
        store = PregenerationInputStore(jobs)
        settings = AppSettings(speaker_announcement_mode="all-speakers")
        plan = plans.create(job, settings)
        self.assertEqual([group.character for group in plan.groups], ["Rhiannon"])
        self.assertEqual(plan.speaker_announcement_mode, "all-speakers")
        self.assertNotIn("speaker_announcement_mode", plan.to_document())

        def narrator(prepared):
            registry = CharacterVoiceRegistry.from_file(prepared.voice_manifest)
            return registry.resolve("Narrator")

        original = store.materialize(job, plan)
        self.assertEqual(original.narrator_fallback_roles, ())
        self.assertEqual(narrator(original).speaker, "alba")
        worker = OfflineGenerationWorker()
        renderer = PocketRenderer()

        def generate(command, *_args, **_kwargs):
            args = create_generation_parser().parse_args(
                command[len(worker.command()) :]
            )
            run_generation(args, backend_factory=lambda *_args, **_kwargs: renderer)

        self.enterContext(patch.object(worker, "_run_subprocess", side_effect=generate))
        recovery = OfflineRecoveryWorker(worker)
        recovery.generate_and_recover(original, plan)
        self.assertEqual(renderer.requests[-1].voice, "Narrator")
        self.assertEqual(renderer.requests[-1].text, "Rhiannon...")
        library.select("Narrator", route="voice", source_id="preset:marius")
        changed = plans.create(job, settings)
        current = store.materialize(job, changed)
        self.assertNotEqual(original.identity, current.identity)
        self.assertEqual(narrator(current).speaker, "marius")
        self.assertEqual(narrator(original).speaker, "alba")
        state = load_generation_state(
            generation_state_path(current.output_directory), current.queue
        )
        self.assertEqual(
            [item["line_id"] for item in state["items"].values()], ["not-selected"]
        )
        renderer.requests.clear()
        resumed = recovery.generate_and_recover(current, changed)
        self.assertEqual([r.text for r in renderer.requests], ["Rhiannon..."])
        renderer.requests.clear()
        recovery.generate_and_recover(current, changed)
        self.assertEqual(renderer.requests, [])
        stored = next(current.output_directory.glob("announcement-*.wav"))
        stored.unlink()
        recovery.generate_and_recover(current, changed)
        self.assertTrue(stored.is_file())
        self.assertEqual(renderer.requests, [])
        pack = OfflinePackPublisher().publish(job, current, resumed.generation)
        standalone = discover_prepared_audio(game_pack=pack.manifest)
        packed = standalone.sources[0].library
        self.assertEqual(len(packed.index.entries), 1)
        entry = packed.index.entries[0]
        name = packed.find_speaker_announcement(
            entry.line_id, entry.text_sha256, "Rhiannon"
        )
        self.assertTrue(name.audio_path.is_relative_to(pack.directory.resolve()))
        self.assertEqual(name.recorded_voice["speaker"], "marius")
        disabled = store.materialize(
            job, plans.create(job, settings.updated(speaker_announcement_mode="off"))
        )
        self.assertIsNone(narrator(disabled))
        self.assertEqual(
            disabled, store.materialize(job, plans.create(job, AppSettings()))
        )

    def test_dedicated_cast_keeps_the_narrator_required_by_the_backend(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        job, jobs, plan, _ = self.fixture(root, selected=("later",), backend="moss-tts")
        store = PregenerationInputStore(jobs)
        self.assertEqual([group.route for group in plan.groups], ["voice"])
        prepared = store.materialize(
            job, replace(plan, speaker_announcement_mode="off")
        )
        narrator = CharacterVoiceRegistry.from_file(prepared.voice_manifest).resolve(
            "Narrator"
        )
        self.assertEqual(narrator.source_character, "Centurion")
        self.assertEqual(
            tuple(sha256_file(path) for path in narrator.references),
            plan.groups[0].narrator_candidate.reference_sha256s,
        )
        self.assertEqual(
            prepared,
            store.materialize(
                job, replace(plan, speaker_announcement_mode="all-speakers")
            ),
        )

    def test_missing_narrator_voice_is_one_actionable_blocker(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(
                root, narrator=False, backend="moss-tts"
            )

            with self.assertRaisesRegex(
                PregenerationQueueError, "Choose a narrator voice"
            ):
                PregenerationInputStore(jobs).materialize(job, voice_plan)

            self.assertFalse(
                any((root / "jobs" / job.job_id).glob("generation-input-*"))
            )
            self.assertEqual(jobs.catalog.input_directories(), ())

    def test_optional_review_can_use_the_automatic_zonos_narrator(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        content = inspect_story_index(write_content(root / "content"))
        jobs = PregenerationJobStore(root / "jobs")
        job = jobs.create_or_resume(content, ("selected",))
        plan = VoicePlanStore(jobs).create(
            job, AppSettings(speech_backend="zonos3-mini")
        )
        groups = tuple(
            replace(
                group, route="needs-audition", resolution="ambiguous-voice-evidence"
            )
            if group.character == "Rhiannon"
            else group
            for group in plan.groups
        )
        plan = replace(plan, groups=groups)
        self.assertEqual(plan.audition_count, 1)
        result = PregenerationInputStore(jobs).materialize(job, plan)
        self.assertEqual(result.narrator_fallback_roles, ("Hotelier", "Rhiannon"))
        self.assertEqual(result.ready_items, plan.generation_line_count)

    def test_default_pocket_narrator_needs_no_manifest_or_human_decision(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            voice_plan = VoicePlanStore(jobs).create(job, AppSettings())

            result = PregenerationInputStore(jobs).materialize(job, voice_plan)

            manifest = json.loads(result.voice_manifest.read_text(encoding="utf-8"))
            self.assertEqual(
                manifest["voices"],
                [
                    {
                        "aliases": [],
                        "character": "Narrator",
                        "references": [],
                        "speaker": "alba",
                        "vntts.source_character": "alba",
                    }
                ],
            )
            self.assertEqual(result.ready_items, 4)
            self.assertEqual(tuple((result.directory / "references").glob("*.wav")), ())
            self.assertEqual(
                result.narrator_fallback_roles,
                ("Hotelier", "Rhiannon"),
            )

    def test_xtts_preset_queue_generates_recorded_speaker_attribution(self):
        from vntts.speech.backends.coqui.models import DEFAULT_XTTS

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:Ana Florence")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job, AppSettings(speech_backend="coqui-xtts")
            )
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            renderer = SyntheticRenderer()
            renderer.name = "coqui-xtts"
            renderer.model_name = DEFAULT_XTTS
            run_bulk_generation(
                prepared.queue,
                prepared.output_directory,
                renderer,
                provider="coqui-xtts",
                model=DEFAULT_XTTS,
                retries=0,
                control_files={"voice_manifest": prepared.voice_manifest},
                narrator_character="Narrator",
                synthesis_character_overrides={
                    role: "Narrator" for role in prepared.narrator_fallback_roles
                },
                missing_voice_policy=MissingVoicePolicy(
                    NARRATOR_ROLES, prepared.narrator_fallback_roles
                ),
            )
            state = load_generation_state(
                generation_state_path(prepared.output_directory)
            )
            generated = [
                item
                for item in state["items"].values()
                if item["status"] == "generated"
            ]
            self.assertTrue(generated)
            for item in generated:
                self.assertEqual(
                    item["vntts.recorded_voice"]["speaker"], "Ana Florence"
                )
                self.assertEqual(item["vntts.recorded_voice"]["reference_sha256s"], [])

    def test_public_pocket_selected_narrator_never_stages_reference_audio(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            content = inspect_story_index(write_content(root / "content"))
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            manifest_path = write_manifest(root / "voices")
            library = VoiceLibrary(root / "library")
            library.select("Narrator", route="voice", source_id="preset:marius")
            plan = VoicePlanStore(jobs, voice_library=library).create(
                job,
                AppSettings(),
                manifest_path=manifest_path,
            )

            result = PregenerationInputStore(jobs).materialize(job, plan)
            manifest = json.loads(result.voice_manifest.read_text(encoding="utf-8"))

            self.assertEqual(
                manifest["voices"],
                [
                    {
                        "aliases": [],
                        "character": "Narrator",
                        "references": [],
                        "speaker": "marius",
                        "vntts.source_character": "marius",
                    }
                ],
            )
            self.assertEqual(result.narrator_fallback_roles, ("Hotelier", "Rhiannon"))
            self.assertEqual(tuple((result.directory / "references").glob("*.wav")), ())

    def test_equivalent_display_roles_share_one_narrator_fallback(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            story_path = write_content(root / "content")
            story = load_story_index_document(story_path)
            records = [record.to_record() for record in story.records]
            next(record for record in records if record["line_id"] == "unknown").update(
                speaker='"Hotelier"',
                voice_character='"Hotelier"',
                portrait="disguise",
            )
            write_story_index_document(story_path, story.metadata, records)
            content = inspect_story_index(story_path)
            jobs = PregenerationJobStore(root / "jobs")
            job = jobs.create_or_resume(content, ("selected",))
            plan = VoicePlanStore(jobs).create(job, AppSettings())

            result = PregenerationInputStore(jobs).materialize(job, plan)

        self.assertEqual(result.narrator_fallback_roles, ("Hotelier", "Rhiannon"))

    def test_changed_source_reference_cannot_change_snapshotted_voice(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, manifest = self.fixture(root)
            reference = manifest.parent / "references" / "rhiannon.wav"
            write_pcm16_wav(reference, [0.0, 0.8, -0.8, 0.0], 16_000)

            result = PregenerationInputStore(jobs).materialize(job, voice_plan)
            staged_manifest = json.loads(result.voice_manifest.read_text())
            staged_voice = next(
                voice
                for voice in staged_manifest["voices"]
                if voice["character"] == "Rhiannon"
            )
            staged_reference = result.directory / staged_voice["references"][0]
            planned = next(
                group for group in voice_plan.groups if group.character == "Rhiannon"
            )

            self.assertEqual(
                sha256_file(staged_reference), planned.reference_sha256s[0]
            )

    def test_cancelled_materialization_does_not_publish(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            job, jobs, voice_plan, _manifest = self.fixture(root)
            cancellation = Event()
            cancellation.set()

            with self.assertRaisesRegex(PregenerationQueueError, "cancelled"):
                PregenerationInputStore(jobs).materialize(
                    job, voice_plan, cancellation=cancellation
                )

            self.assertFalse(
                any((root / "jobs" / job.job_id).glob("generation-input-*"))
            )
            self.assertEqual(jobs.catalog.input_directories(), ())


if __name__ == "__main__":
    unittest.main()
