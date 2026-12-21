import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.atomic_io import atomic_write_json
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.game_pack import load_game_pack
from vntts_artifacts.generated_audio import (
    GeneratedAudioIndex,
    write_generated_audio_manifest,
)
from vntts_artifacts.live_sequence import write_live_sequence_plan
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    write_voice_generation_queue,
)
from vntts_artifacts.voice_manifest import write_voice_manifest

import vntts.authoring.game_pack as game_pack_module
import vntts.authoring.generation_fallback as fallback_module
from tests.authoring_fixtures import tree_hashes
from tests.bulk_generation_fixtures import audio_samples
from tests.generation_state_fixtures import replace_generation_state
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.source_reference_fixtures import (
    write_reference_render_comparison_fixture as write_comparison,
)
from tests.story_fixtures import semantic_evidence_document, semantic_evidence_entry
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    _canonical_sha256,
    run_bulk_generation,
)
from vntts.authoring.cli import create_parser
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.cli_generation import run_generation
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.game_pack import FinalGamePackError, publish_final_game_pack
from vntts.authoring.generation_fallback import (
    authorize_live_fallback,
)
from vntts.authoring.generation_review import review_generation_item
from vntts.authoring.missing_voice_policy import NARRATOR_ROLES, MissingVoicePolicy
from vntts.authoring.render_hypothesis_review import (
    publish_render_hypothesis_review,
    record_render_hypothesis_decision,
)
from vntts.authoring.source_reference_bindings import (
    SOURCE_REFERENCE_BINDINGS_FIELD,
    SOURCE_REFERENCE_BINDINGS_SCHEMA,
    SOURCE_REFERENCE_BINDINGS_VERSION,
    queue_voice_overrides_sha256,
)
from vntts.game_pack import import_game_pack
from vntts.generated_audio import GeneratedAudioLibrary
from vntts.source_audio_semantics import (
    SEMANTIC_EVIDENCE_METHOD,
)
from vntts.speech.synthesis import (
    SynthesisChunk,
    SynthesisChunkStream,
    SynthesisCompletion,
    SynthesisDiagnostics,
    SynthesisLimits,
    SynthesisResult,
    SynthesisTiming,
)


class SyntheticRenderer:
    name = "synthetic"
    model_name = "synthetic-v1"

    def __init__(self, completion=SynthesisCompletion.COMPLETE):
        self.completion = completion

    def render(self, request):
        pcm = audio_samples()

        def produce():
            yield SynthesisChunk(pcm, 16_000, 0, 1.0)
            return SynthesisResult(
                pcm=pcm,
                sample_rate=16_000,
                completion=self.completion,
                limits=SynthesisLimits(256, 180.0),
                timing=SynthesisTiming(1.0, 2.0),
                diagnostics=SynthesisDiagnostics(
                    backend=self.name,
                    cache_source="fresh-generation",
                    generation_profile=request.generation_profile,
                    seed=request.seed,
                    chunk_count=1,
                    sample_count=len(pcm),
                ),
            )

        return SynthesisChunkStream(produce())


def queue_item(name):
    text = f"Exact text for {name}."
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "record_type": "generation_item",
        "queue_id": f"line:{name}:{text_hash[:16]}",
        "line_id": f"line:{name}",
        "text_sha256": text_hash,
        "text": text,
        "speaker": "Hero",
        "voice_character": "Hero",
        "action": "generate",
    }


def prepare_authoring_fixture(
    root,
    names=("one", "two"),
    *,
    bind_sources=True,
    legacy_narrator=False,
    narrator_selection_character=None,
    named_narrator_fallback=None,
    queue_voice_override=False,
    source_audio_semantics=False,
    source_character=None,
):
    root.mkdir(parents=True, exist_ok=True)
    items = [queue_item(name) for name in names]
    if legacy_narrator:
        for item in items:
            item["speaker"] = "???"
    if named_narrator_fallback is not None:
        for item in items:
            item["speaker"] = named_narrator_fallback
            item["voice_character"] = named_narrator_fallback
    semantic_evidence = None
    semantic_metadata = None
    semantic_entries = {}
    if source_audio_semantics:
        entries = []
        for index, item in enumerate(items, start=1):
            media_sha256 = hashlib.sha256(f"media-{index}".encode()).hexdigest()
            entry, _entry_id = semantic_evidence_entry(
                line_id=item["line_id"],
                text=item["text"],
                displayed_text_sha256=item["text_sha256"],
                media_id=index,
                media_sha256=media_sha256,
                model_sha256="2" * 64,
            )
            entries.append(entry)
            semantic_entries[item["line_id"]] = entry
        semantic_document, evidence_id = semantic_evidence_document(
            entries,
            model_sha256="2" * 64,
            source_story_index_sha256="3" * 64,
            generated_at="2026-08-30T00:00:00Z",
        )
        semantic_evidence = root / "inputs" / "source-audio-semantic-evidence.json"
        atomic_write_json(semantic_evidence, semantic_document, sort_keys=True)
        semantic_metadata = {
            "evidence_id": evidence_id,
            "evidence_sha256": sha256_file(semantic_evidence),
            "method": SEMANTIC_EVIDENCE_METHOD,
            "selected_chapters": ["chapter-one"],
            "applied_count": len(items),
        }

    story = root / "inputs" / "story-index.jsonl"
    write_story_index_document(
        story,
        {
            "game": "Synthetic Game",
            "language": "en",
            "generated_at": "2026-08-16T12:00:00+00:00",
            **(
                {"source_audio_semantics": semantic_metadata}
                if semantic_metadata is not None
                else {}
            ),
        },
        [
            {
                "record_type": "line",
                "line_id": item["line_id"],
                "chapter": "chapter-one",
                "sequence": index,
                "speaker": item["speaker"],
                "voice_character": item["voice_character"],
                "text": item["text"],
                "text_sha256": item["text_sha256"],
                "kind": "dialogue",
                "source_audio_status": "absent",
                **(
                    {
                        "source_audio_duration_media_sha256": semantic_entries[
                            item["line_id"]
                        ]["media_sha256"],
                        "source_audio_completeness": "full",
                        "source_audio_completeness_reason": (
                            "exact-normalized-asr-transcript"
                        ),
                        "source_audio_semantic_evidence_id": semantic_metadata[
                            "evidence_id"
                        ],
                        "source_audio_semantic_evidence_entry_id": semantic_entries[
                            item["line_id"]
                        ]["entry_id"],
                    }
                    if source_audio_semantics
                    else {}
                ),
            }
            for index, item in enumerate(items, start=1)
        ],
    )
    reference = root / "inputs" / "references" / "hero.wav"
    write_pcm16_wav(reference, audio_samples(), 16_000)
    voices = root / "inputs" / "voice-manifest.json"
    voice_document = {
        "version": 2,
        "voices": [
            {
                "character": "Hero",
                "speaker": "synthetic-hero",
                **(
                    {"vntts.source_character": source_character}
                    if source_character
                    else {}
                ),
                "references": ["references/hero.wav"],
            }
        ],
    }
    queue_voice_overrides = {}
    if queue_voice_override:
        variant_character = "Source reference Hero cluster-fixture-anchor-1"
        voice_document["voices"].append(
            {
                "character": variant_character,
                "speaker": "source-reference:fixture",
                "references": ["references/hero.wav"],
            }
        )
        queue_voice_overrides = {item["queue_id"]: variant_character for item in items}
        voice_document[SOURCE_REFERENCE_BINDINGS_FIELD] = {
            "schema": SOURCE_REFERENCE_BINDINGS_SCHEMA,
            "schema_version": SOURCE_REFERENCE_BINDINGS_VERSION,
            "source_reference_plan_sha256": "1" * 64,
            "selected_variants": [
                {
                    "variant_id": "cluster-fixture-anchor-1",
                    "voice_character": variant_character,
                }
            ],
            "queue_voice_overrides": queue_voice_overrides,
            "queue_voice_overrides_sha256": queue_voice_overrides_sha256(
                queue_voice_overrides
            ),
        }
    write_voice_manifest(
        voices,
        voice_document,
    )
    queue = root / "inputs" / "queue.jsonl"
    metadata = {"game": "Synthetic Game", "language": "en"}
    if bind_sources:
        metadata.update(
            {
                "source_story_index": str(story),
                "source_story_index_sha256": sha256_file(story),
                "source_voice_manifest": str(voices),
                "source_voice_manifest_sha256": sha256_file(voices),
            }
        )
    write_voice_generation_queue(queue, metadata, items)
    output = root / "authoring"
    control_files = {
        "voice_manifest": voices,
        "voice_reference:0001": reference,
    }
    if narrator_selection_character is not None:
        control_files[f"narrator_selection:{narrator_selection_character}"] = reference
    result = run_bulk_generation(
        queue,
        output,
        SyntheticRenderer(),
        provider="synthetic",
        model="synthetic-v1",
        generation_profile="stable",
        control_files=control_files,
        synthesis_character_overrides=(
            None
            if named_narrator_fallback is None
            else {named_narrator_fallback: "Narrator"}
        ),
        missing_voice_policy=(
            None
            if named_narrator_fallback is None
            else MissingVoicePolicy(
                NARRATOR_ROLES, (named_narrator_fallback,)
            ).to_document()
        ),
        narrator_character=(
            narrator_selection_character
            if named_narrator_fallback is not None
            else None
        ),
        queue_voice_overrides=queue_voice_overrides,
    )
    return {
        "items": items,
        "story": story,
        "reference": reference,
        "voices": voices,
        "queue": queue,
        "output": output,
        "state": result.state,
        "source_audio_semantic_evidence": semantic_evidence,
    }


def publish(fixture, destination, **overrides):
    options = {
        "state_path": fixture["state"],
        "queue_path": fixture["queue"],
        "story_index_path": fixture["story"],
        "voice_manifest_path": fixture["voices"],
        "game_id": "synthetic-game",
        "game_version": "1.0",
        "producers": [{"name": "synthetic-producer", "version": "1.0"}],
        "created_at": "2026-08-16T12:05:00+00:00",
    }
    options.update(overrides)
    return publish_final_game_pack(destination, **options)


def write_fixture_live_sequence(fixture, path, *, story_path=None):
    events = []
    for index, item in enumerate(fixture["items"]):
        is_last = index == len(fixture["items"]) - 1
        events.append(
            {
                "event_id": f"event-{index + 1}",
                "sequence": index + 1,
                "kind": "speech",
                "line_id": item["line_id"],
                "control": "terminal" if is_last else "automatic",
                "successors": [] if is_last else [f"event-{index + 2}"],
            }
        )
    write_live_sequence_plan(
        path,
        {
            "game_id": "synthetic-game",
            "producer": {"name": "synthetic-producer", "version": "1.0"},
            "source_extract_sha256": "1" * 64,
            "chapters": [
                {
                    "chapter": "chapter-one",
                    "entry_event_ids": ["event-1"],
                    "events": events,
                }
            ],
        },
        fixture["story"] if story_path is None else story_path,
    )
    return path


def prepare_failure_reference_overlay(fixture, binding):
    old_item, new_item = fixture["items"]
    review_generation_item(fixture["state"], old_item["queue_id"], "approved")
    selected = binding / "references" / ("a" * 64) / "selected.wav"
    selected.parent.mkdir(parents=True)
    shutil.copyfile(fixture["reference"], selected)
    selected_sha256 = sha256_file(selected)
    overrides = {new_item["queue_id"]: "Selected failure reference aaaaaaaaaaaaaaaa"}
    identity = {
        "schema": "vntts.authoring-failure-reference-binding",
        "schema_version": 1,
        "audit_id": "1" * 64,
        "decision_set_id": "2" * 64,
        "source_authority": {
            "workspace_id": "resume-" + "3" * 24 + "-" + "4" * 16,
            "workspace_sha256": "5" * 64,
            "queue_sha256": sha256_file(fixture["queue"]),
            "state_sha256": "6" * 64,
            "voice_manifest_sha256": sha256_file(fixture["voices"]),
            "audit_sha256": "7" * 64,
            "blind_key_sha256": "8" * 64,
            "decisions_sha256": "9" * 64,
        },
        "groups": [
            {
                "group_id": "a" * 64,
                "synthesis_voice_character": "Hero",
                "control_character": "Hero",
                "speaker": "synthetic-hero",
                "candidate_id": "candidate-01",
                "voice_character": overrides[new_item["queue_id"]],
                "reference": "references/" + "a" * 64 + "/selected.wav",
                "reference_sha256": selected_sha256,
                "source_reference": "references/hero.wav",
                "cases": [
                    {
                        "queue_id": new_item["queue_id"],
                        "failure_sha256": "b" * 64,
                    }
                ],
            }
        ],
        "queue_voice_overrides": overrides,
        "queue_voice_overrides_sha256": queue_voice_overrides_sha256(overrides),
        "authority": "Exact test overlay",
    }
    document = {
        **identity,
        "binding_id": _canonical_sha256(identity),
        "published_at": "2026-08-16T12:04:00+00:00",
    }
    binding_path = binding / "binding.json"
    binding_path.write_text(json.dumps(document, sort_keys=True))

    run_bulk_generation(
        fixture["queue"],
        fixture["output"],
        SyntheticRenderer(),
        provider="synthetic",
        model="synthetic-v1",
        generation_profile="stable",
        include_queue_ids=(new_item["queue_id"],),
        regenerate_existing=True,
        control_files={
            "voice_manifest": fixture["voices"],
            "voice_reference:0001": fixture["reference"],
            "failure_reference_binding": binding_path,
            "failure_reference_selected:0001": selected,
        },
        queue_voice_overrides=overrides,
    )
    review_generation_item(fixture["state"], new_item["queue_id"], "approved")
    return binding_path, selected, document


class AuthoringGamePackTest(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_public_control_copies_refuse_acquisition_clean_up_and_recover(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source_root = root / "source"
            fixture = prepare_authoring_fixture(
                source_root, names=("old", "new"), source_audio_semantics=True
            )
            binding, selected_reference, _document = prepare_failure_reference_overlay(
                fixture, source_root / "binding"
            )
            sequence = write_fixture_live_sequence(
                fixture, source_root / "inputs/live-sequence.json"
            )
            options = {
                "live_sequence_plan_path": sequence,
                "source_audio_semantic_evidence_path": fixture[
                    "source_audio_semantic_evidence"
                ],
                "failure_reference_binding_path": binding,
            }
            expected = publish(fixture, root / "expected", **options)
            expected_tree = tree_hashes(expected.directory)
            # Regeneration keeps the previous take on disk. Only the approved
            # path for the replacement is copied into the pack.
            _, regenerated = fixture["items"]
            state = generation_database.read_state(fixture["state"])
            recording = state["items"][regenerated["queue_id"]]["path"]
            before = tree_hashes(source_root)
            phases = (
                ("story index", fixture["story"]),
                ("voice manifest", fixture["voices"]),
                ("failure-reference binding", binding),
                ("selected reference", selected_reference),
                (
                    "source-audio semantic evidence",
                    fixture["source_audio_semantic_evidence"],
                ),
                ("live sequence plan", sequence),
                ("voice reference", fixture["reference"]),
                ("generated WAV", fixture["output"] / recording),
            )
            for index, (label, selected) in enumerate(phases):
                with self.subTest(artifact=label):
                    destination = root / f"pack-{index}"
                    original_copy = game_pack_module.copy_regular_file
                    refused = []

                    def copy(source, target):
                        if Path(source) != selected:
                            return original_copy(source, target)
                        gate: RegularFileGate = {"path": selected, "armed": True}
                        with (
                            swap_at_acquisition(self, gate),
                            self.assertRaisesRegex(OSError, "regular file") as caught,
                        ):
                            original_copy(source, target)
                        self.assertFalse(Path(target).exists())
                        refused.append(caught.exception)
                        raise caught.exception

                    with (
                        patch.object(game_pack_module, "copy_regular_file", copy),
                        self.assertRaisesRegex(
                            FinalGamePackError,
                            f"Unable to copy {label} .*regular file",
                        ) as caught,
                    ):
                        publish(fixture, destination, **options)
                    self.assertEqual(len(refused), 1)
                    self.assertIs(caught.exception.__cause__, refused[0])
                    self.assertEqual(tree_hashes(source_root), before)
                    self.assertFalse(destination.exists())
                    self.assertFalse(list(root.glob(f".{destination.name}.staging-*")))
                    self.assertFalse(
                        (root / f".{destination.name}.publication.json").exists()
                    )
                    self.assertFalse(list(source_root.rglob(".generation-lease.json")))
                    recovered = publish(fixture, destination, **options)
                    self.assertEqual(tree_hashes(recovered.directory), expected_tree)
                    self.assertEqual(tree_hashes(source_root), before)

    def test_state_reader_preserves_domain_error_for_invalid_encoding(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_bytes(b"\xff")
            with self.assertRaisesRegex(
                FinalGamePackError, "Unable to read generation state"
            ):
                game_pack_module._load_stable_state(path, None, "1" * 64)

    def test_publication_preserves_primary_when_staging_cleanup_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one",))
            for item in fixture["items"]:
                review_generation_item(fixture["state"], item["queue_id"], "approved")
            cleanup_error = OSError("staging cleanup failed")
            real_temporary_directory = tempfile.TemporaryDirectory

            def temporary_directory(*args, **kwargs):
                staging = real_temporary_directory(*args, **kwargs)
                if kwargs.get("prefix") == ".pack.staging-":
                    cleanup = staging.cleanup

                    def failing_cleanup():
                        cleanup()
                        raise cleanup_error

                    staging.cleanup = failing_cleanup
                return staging

            with (
                patch(
                    "vntts.cleanup.TemporaryDirectory", side_effect=temporary_directory
                ),
                patch.object(
                    game_pack_module,
                    "_write_staged_game_pack",
                    side_effect=RuntimeError("staging operation failed"),
                ),
                self.assertRaisesRegex(
                    RuntimeError, "staging operation failed"
                ) as caught,
            ):
                publish(fixture, root / "pack")

            self.assertIn(
                "staging cleanup failed", " ".join(caught.exception.__notes__)
            )
            self.assertFalse((root / "pack").exists())

    def test_publication_indexes_story_once_for_all_route_groups(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one", "two"))
            for item in fixture["items"]:
                review_generation_item(fixture["state"], item["queue_id"], "approved")
            reads = []
            original_validate = game_pack_module._validate_generated_story_records

            def count_story_reads(story, *groups):
                class CountedStory:
                    @property
                    def records(self):
                        reads.append(story)
                        return story.records

                return original_validate(CountedStory(), *groups)

            with patch.object(
                game_pack_module,
                "_validate_generated_story_records",
                side_effect=count_story_reads,
            ):
                result = publish(fixture, root / "pack")
            self.assertEqual(len(reads), 1)
            self.assertEqual(result.approved_count, 2)

    def test_self_service_preset_inputs_record_actual_narrator_and_character_voices(
        self,
    ):
        from tests.pregeneration.job_fixtures import voice_impact_fixture
        from vntts.pregeneration.jobs.queue import PregenerationInputStore
        from vntts.pregeneration.jobs.voices import VoicePlanStore

        with TemporaryDirectory() as directory:
            root = Path(directory)
            content, jobs, decisions, settings, _pack, library = voice_impact_fixture(
                root
            )
            library.select("Narrator", route="voice", source_id="preset:marius")
            job = jobs.create_or_resume(content, ("chapter:1", "chapter:2"))
            plan = VoicePlanStore(
                jobs, decisions=decisions, voice_library=library
            ).create(job, settings)
            prepared = PregenerationInputStore(jobs).materialize(job, plan)
            renderer = SyntheticRenderer()
            renderer.name = renderer.model_name = "pocket-tts"
            result = run_bulk_generation(
                prepared.queue,
                root / "generated",
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                narrator_character="Narrator",
                retries=0,
                synthesis_character_overrides={"Hotelier": "Narrator"},
                missing_voice_policy=MissingVoicePolicy(
                    NARRATOR_ROLES, prepared.narrator_fallback_roles
                ),
                control_files={
                    "voice_manifest": (
                        prepared.voice_manifest,
                        sha256_file(prepared.voice_manifest),
                    )
                },
            )
            state = generation_database.read_state(result.state)
            identities = {
                value["line_id"]: value["vntts.recorded_voice"]
                for value in state["items"].values()
            }
            self.assertEqual(identities["changed"]["speaker"], "alba")
            self.assertEqual(identities["fallback"]["speaker"], "marius")
            self.assertEqual(identities["unknown-speaker"]["speaker"], "marius")
            self.assertEqual(identities["fallback"]["reference_sha256s"], [])

    def test_recorded_source_identity_survives_approval_publication_and_source_removal(
        self,
    ):
        for narrator in (False, True):
            with self.subTest(narrator=narrator), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = prepare_authoring_fixture(
                    root / "source",
                    names=("one",),
                    source_character="Recorded Ada",
                    legacy_narrator=narrator,
                    narrator_selection_character="Hero" if narrator else None,
                )
                item = fixture["items"][0]
                state = generation_database.read_state(fixture["state"])
                identity = state["items"][item["queue_id"]]["vntts.recorded_voice"]
                self.assertEqual(identity["source_character"], "Recorded Ada")
                self.assertEqual(identity["speaker"], "synthetic-hero")
                self.assertEqual(
                    identity["reference_sha256s"], [sha256_file(fixture["reference"])]
                )
                self.assertEqual(
                    identity["voice_character"], "Narrator" if narrator else "Hero"
                )
                review_generation_item(fixture["state"], item["queue_id"], "approved")
                direct = GeneratedAudioLibrary.load_optional(fixture["state"])
                self.assertEqual(
                    direct.find(item["line_id"], item["text_sha256"]).recorded_voice,
                    identity,
                )
                result = publish(fixture, root / "final-pack")
                shutil.rmtree(root / "source")
                imported = import_game_pack(result.manifest)
                recorded = GeneratedAudioLibrary.load_optional(
                    imported.generated_audio_manifest
                )
                self.assertEqual(
                    recorded.find(item["line_id"], item["text_sha256"]).recorded_voice,
                    identity,
                )

    def test_publishes_and_imports_exact_source_audio_semantic_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, source_audio_semantics=True)
            for item in fixture["items"]:
                review_generation_item(fixture["state"], item["queue_id"], "approved")

            result = publish(
                fixture,
                root / "final-pack",
                source_audio_semantic_evidence_path=fixture[
                    "source_audio_semantic_evidence"
                ],
            )
            imported = import_game_pack(result.manifest)
            pack = load_game_pack(result.manifest)
            extension = pack.extensions["vntts.authoring"][
                "source_audio_semantic_evidence"
            ]

        self.assertEqual(
            result.source_audio_semantic_evidence,
            imported.source_audio_semantic_evidence,
        )
        self.assertEqual(extension["entry_count"], 2)
        self.assertEqual(extension["path"], "story/source-audio-semantic-evidence.json")

    def test_rejects_semantic_story_without_its_evidence_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, source_audio_semantics=True)
            for item in fixture["items"]:
                review_generation_item(fixture["state"], item["queue_id"], "approved")

            with self.assertRaisesRegex(
                FinalGamePackError,
                "require their exact evidence file",
            ):
                publish(fixture, root / "final-pack")

    def prepare_exhausted_hypothesis_fixture(self, root):
        fixture = prepare_authoring_fixture(
            root / "source", names=("one. Another sentence follows",)
        )
        base = root / "base"
        base.mkdir()
        queue = base / "queue.jsonl"
        shutil.copyfile(fixture["queue"], queue)
        workspace = {
            "schema": "vntts.authoring-workspace",
            "schema_version": 1,
            "workspace_id": "resume-" + "a" * 24 + "-" + "b" * 16,
            "source": {"import_id": "legacy-" + "a" * 24},
        }
        (base / "workspace.json").write_text(
            json.dumps(workspace, sort_keys=True), encoding="utf-8"
        )
        controls = {
            "voice_manifest": fixture["voices"],
            "voice_reference:0001": fixture["reference"],
        }
        renderer = SyntheticRenderer(SynthesisCompletion.LIMITED)
        renderer.name = "moss-tts"
        renderer.model_name = "moss-local"
        generated = run_bulk_generation(
            queue,
            base / "generated-audio",
            renderer,
            provider="moss-tts",
            model="moss-local",
            generation_profile="stable",
            retries=0,
            seed=0,
            control_files=controls,
        )
        queue_id = fixture["items"][0]["queue_id"]
        base_state = generation_database.read_state(generated.state)
        base_result_sha256 = _canonical_sha256(base_state["items"][queue_id])

        evidence = root / "evidence"
        evidence.mkdir()
        shutil.copyfile(queue, evidence / "queue.jsonl")
        evidence_workspace = {
            **workspace,
            "workspace_id": "resume-" + "a" * 24 + "-" + "c" * 16,
        }
        (evidence / "workspace.json").write_text(
            json.dumps(evidence_workspace, sort_keys=True), encoding="utf-8"
        )
        evidence_output = evidence / "generated-audio"
        evidence_output.mkdir()
        shutil.copyfile(generated.state, evidence_output / "generation-state.sqlite3")
        repair_renderer = SyntheticRenderer(SynthesisCompletion.LIMITED)
        repair_renderer.name = "moss-tts"
        repair_renderer.model_name = "moss-local"
        repaired = run_bulk_generation(
            evidence / "queue.jsonl",
            evidence_output,
            repair_renderer,
            provider="moss-tts",
            model="moss-local",
            generation_profile="stable",
            retries=0,
            seed=0,
            include_queue_ids=(queue_id,),
            failure_repair_policy=FailureRepairPolicy(
                sentence_segment_queue_ids=(queue_id,)
            ),
            control_files=controls,
        )
        evidence_state = generation_database.read_state(repaired.state)
        evidence_state["items"][queue_id]["carry_forward"] = {
            "source_item_sha256": base_result_sha256
        }
        replace_generation_state(repaired.state, evidence_state)
        fixture.update(
            {
                "queue": queue,
                "output": base / "generated-audio",
                "state": generated.state,
            }
        )
        return fixture, evidence, queue_id

    def prepare_rejected_render_hypothesis_fixture(
        self, root, *, decision="need_different"
    ):
        comparison = root / "comparison"
        queue_id = write_comparison(comparison)
        review = root / "review"
        publish_render_hypothesis_review(comparison, queue_id, "reference-02", review)
        if decision is not None:
            record_render_hypothesis_decision(review, decision)
        text = "A measured test line."
        queue = write_voice_generation_queue(
            root / "queue.jsonl",
            {"game": "Synthetic Game", "language": "en"},
            [
                {
                    "record_type": "generation_item",
                    "queue_id": queue_id,
                    "line_id": "reverse1999:1:2",
                    "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "text": text,
                    "speaker": "Hero",
                    "voice_character": "Hero",
                    "action": "generate",
                }
            ],
        )
        workspace = {
            "schema": "vntts.authoring-workspace",
            "schema_version": 1,
            "workspace_id": "resume-" + "d" * 24 + "-" + "e" * 16,
            "source": {"import_id": "legacy-" + "d" * 24},
        }
        (root / "workspace.json").write_text(
            json.dumps(workspace, sort_keys=True), encoding="utf-8"
        )
        renderer = SyntheticRenderer(SynthesisCompletion.LIMITED)
        renderer.name = "moss-tts"
        renderer.model_name = "moss-local"
        generated = run_bulk_generation(
            queue,
            root / "generated-audio",
            renderer,
            provider="moss-tts",
            model="moss-local",
            generation_profile="stable",
            retries=0,
            seed=0,
        )
        return queue, generated.state, review, queue_id

    def test_forged_config_rebase_provenance_cannot_enter_final_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one",))
            queue_id = fixture["items"][0]["queue_id"]
            review_generation_item(fixture["state"], queue_id, "approved")
            state = generation_database.read_state(fixture["state"])
            state["items"][queue_id]["config_rebase"] = {
                "source_item_sha256": "1" * 64,
                "audio_sha256": state["items"][queue_id]["file_sha256"],
            }
            replace_generation_state(fixture["state"], state)

            with self.assertRaisesRegex(
                FinalGamePackError, "canonical workspace ledger"
            ):
                publish(fixture, root / "pack")

            self.assertFalse((root / "pack").exists())

    def test_forged_terminal_provenance_cannot_enter_final_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one",))
            queue_id = fixture["items"][0]["queue_id"]
            review_generation_item(fixture["state"], queue_id, "approved")
            state = generation_database.read_state(fixture["state"])
            state["items"][queue_id]["terminal_conflict_resolution"] = {
                "source_workspace_id": "resume-" + "1" * 24 + "-" + "2" * 16,
                "source_state_sha256": "3" * 64,
                "source_item_sha256": "4" * 64,
                "audio_sha256": state["items"][queue_id]["file_sha256"],
                "status": "approved",
                "review_status": "approved",
                "selected_candidate_id": "5" * 64,
                "next_action": "apply_selected_approved_outcome",
            }
            replace_generation_state(fixture["state"], state)
            destination = root / "pack"

            with self.assertRaisesRegex(
                FinalGamePackError,
                "canonical workspace ledger",
            ):
                publish(fixture, destination)

            self.assertFalse(destination.exists())

    def test_mixed_state_accepts_exact_failure_reference_overlay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("old", "new"))
            binding_path, _selected, document = prepare_failure_reference_overlay(
                fixture, root / "binding"
            )

            result = publish(
                fixture,
                root / "pack",
                failure_reference_binding_path=binding_path,
            )
            pack_document = json.loads(result.manifest.read_text())

        self.assertEqual(result.approved_count, 2)
        self.assertEqual(
            pack_document["vntts.authoring"]["failure_reference_binding"]["binding_id"],
            document["binding_id"],
        )

    def test_exact_source_reference_binding_survives_final_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(
                root / "source", names=("one",), queue_voice_override=True
            )
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )

            result = publish(fixture, root / "pack")
            pack = load_game_pack(result.manifest)
            generated_record = json.loads(
                pack.generated_audio.path.read_text(encoding="utf-8")
            )["entries"][0]

        self.assertEqual(result.approved_count, 1)
        self.assertEqual(
            generated_record["voice_character"],
            "Source reference Hero cluster-fixture-anchor-1",
        )

    def test_explicit_live_fallback_is_terminal_and_published_losslessly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source")
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            review_generation_item(
                fixture["state"], fixture["items"][1]["queue_id"], "rejected"
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "live-fallback",
                        "--state",
                        str(fixture["state"]),
                        "--queue",
                        str(fixture["queue"]),
                        "--reason",
                        "generated_audio_rejected",
                        "--model",
                        "pocket-tts",
                        fixture["items"][1]["queue_id"],
                    ]
                )
            decision = json.loads(stdout.getvalue())
            progress_library = GeneratedAudioLibrary.load_optional(fixture["state"])
            progress_fallback = progress_library.find_live_fallback(
                fixture["items"][1]["line_id"],
                fixture["items"][1]["text_sha256"],
            )
            result = publish(fixture, root / "pack")
            pack = load_game_pack(result.manifest)
            generated = GeneratedAudioIndex.load(pack.generated_audio.path)
            ledger = generated.metadata["vntts.authoring.live_fallback"]
            status_stdout = io.StringIO()
            with redirect_stdout(status_stdout):
                status_exit = authoring_main(
                    [
                        "status",
                        "--state",
                        str(fixture["state"]),
                        "--queue",
                        str(fixture["queue"]),
                    ]
                )
            status = json.loads(status_stdout.getvalue())

        self.assertEqual(exit_code, 0)
        self.assertEqual(status_exit, 0)
        self.assertEqual(status["live_fallback"], 1)
        self.assertEqual(progress_fallback.reason, "generated_audio_rejected")
        self.assertEqual(status["generated"], 1)
        self.assertEqual(result.approved_count, 1)
        self.assertEqual(result.rejected_count, 1)
        self.assertEqual(result.live_fallback_count, 1)
        self.assertEqual(ledger["mode"], "explicit")
        self.assertEqual(len(ledger["entries"]), 1)
        self.assertEqual(ledger["entries"][0]["reason"], "generated_audio_rejected")
        self.assertEqual(ledger["entries"][0]["provider"], "pocket-tts")
        self.assertEqual(
            ledger["entries"][0]["decision_sha256"],
            game_pack_module._canonical_sha256(decision),
        )

    def test_exhausted_hypothesis_fallback_binds_repair_and_loads_from_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "live-fallback",
                        "--state",
                        str(fixture["state"]),
                        "--queue",
                        str(fixture["queue"]),
                        "--reason",
                        "generation_hypotheses_exhausted",
                        "--model",
                        "pocket-tts",
                        "--evidence-workspace",
                        str(evidence),
                        queue_id,
                    ]
                )
            decision = json.loads(stdout.getvalue())
            result = publish(fixture, root / "pack")
            pack = load_game_pack(result.manifest)
            library = GeneratedAudioLibrary.load_optional(pack.generated_audio.path)
            loaded = next(iter(library.live_fallbacks.values()))

        self.assertEqual(exit_code, 0)
        self.assertEqual(decision["schema_version"], 2)
        self.assertEqual(
            decision["evidence"]["hypotheses"][0]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(loaded.reason, "generation_hypotheses_exhausted")
        self.assertEqual(loaded.evidence, decision["evidence"])
        self.assertEqual(result.live_fallback_count, 1)

    def test_exhausted_hypothesis_requires_integer_evidence_state_version(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            before = fixture["state"].read_bytes()
            state_path = evidence / "generated-audio/generation-state.sqlite3"
            original = generation_database.read_state(state_path)
            for version in (True, float(original["schema_version"]), [], {}, None, "1"):
                replace_generation_state(
                    state_path, {**original, "schema_version": version}
                )
                with (
                    self.subTest(version=version),
                    self.assertRaisesRegex(
                        BulkGenerationError, "evidence generation state is malformed"
                    ),
                ):
                    authorize_live_fallback(
                        fixture["state"],
                        fixture["queue"],
                        queue_id,
                        reason="generation_hypotheses_exhausted",
                        model="pocket-tts",
                        evidence_workspaces=(evidence,),
                    )
                self.assertEqual(fixture["state"].read_bytes(), before)

            replace_generation_state(state_path, original)
            for workspace_path in (
                fixture["state"].parent.parent / "workspace.json",
                evidence / "workspace.json",
            ):
                saved_workspace = json.loads(workspace_path.read_bytes())
                for version in (True, 1.0, [], {}, None, "1"):
                    workspace_path.write_text(
                        json.dumps({**saved_workspace, "schema_version": version}),
                        encoding="utf-8",
                    )
                    with self.subTest(workspace=workspace_path, version=version):
                        with self.assertRaisesRegex(
                            BulkGenerationError, "workspace authority is malformed"
                        ):
                            authorize_live_fallback(
                                fixture["state"],
                                fixture["queue"],
                                queue_id,
                                reason="generation_hypotheses_exhausted",
                                model="pocket-tts",
                                evidence_workspaces=(evidence,),
                            )
                        self.assertEqual(fixture["state"].read_bytes(), before)
                workspace_path.write_text(json.dumps(saved_workspace), encoding="utf-8")

    def test_exhausted_hypothesis_fallback_rejects_stale_repair_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            before = fixture["state"].read_bytes()
            state_path = evidence / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["carry_forward"]["source_item_sha256"] = "0" * 64
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(BulkGenerationError, "exact current item"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    queue_id,
                    reason="generation_hypotheses_exhausted",
                    model="pocket-tts",
                    evidence_workspaces=(evidence,),
                )
            self.assertEqual(fixture["state"].read_bytes(), before)

    def test_exhausted_hypothesis_fallback_requires_exact_inactive_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            with self.assertRaisesRegex(BulkGenerationError, "evidence workspace"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    queue_id,
                    reason="generation_hypotheses_exhausted",
                    model="pocket-tts",
                )

            partial = evidence / "generated-audio/audio/render.partial.wav"
            partial.parent.mkdir(exist_ok=True)
            partial.write_bytes(b"partial")
            with self.assertRaisesRegex(BulkGenerationError, "active or incomplete"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    queue_id,
                    reason="generation_hypotheses_exhausted",
                    model="pocket-tts",
                    evidence_workspaces=(evidence,),
                )

    def test_exhausted_hypothesis_fallback_rejects_queue_or_import_mismatch(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            other = prepare_authoring_fixture(root / "other", names=("different",))
            shutil.copyfile(other["queue"], evidence / "queue.jsonl")
            with self.assertRaisesRegex(BulkGenerationError, "queue differs"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    queue_id,
                    reason="generation_hypotheses_exhausted",
                    model="pocket-tts",
                    evidence_workspaces=(evidence,),
                )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            workspace_path = evidence / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["source"]["import_id"] = "legacy-" + "f" * 24
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(BulkGenerationError, "import differs"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    queue_id,
                    reason="generation_hypotheses_exhausted",
                    model="pocket-tts",
                    evidence_workspaces=(evidence,),
                )

    def test_exhausted_hypothesis_fallback_rechecks_evidence_before_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, evidence, queue_id = self.prepare_exhausted_hypothesis_fixture(
                root
            )
            before = fixture["state"].read_bytes()
            real_validate = fallback_module._assert_live_fallback_commit_sources

            def mutate_evidence(*args, **kwargs):
                workspace_path = evidence / "workspace.json"
                workspace_path.write_text(
                    workspace_path.read_text(encoding="utf-8") + "\n",
                    encoding="utf-8",
                )
                return real_validate(*args, **kwargs)

            with patch.object(
                fallback_module,
                "_assert_live_fallback_commit_sources",
                side_effect=mutate_evidence,
            ):
                with self.assertRaisesRegex(BulkGenerationError, "evidence changed"):
                    authorize_live_fallback(
                        fixture["state"],
                        fixture["queue"],
                        queue_id,
                        reason="generation_hypotheses_exhausted",
                        model="pocket-tts",
                        evidence_workspaces=(evidence,),
                    )
            self.assertEqual(fixture["state"].read_bytes(), before)

    def test_rejected_render_hypothesis_fallback_loads_as_schema_v3(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue, state, review, queue_id = (
                self.prepare_rejected_render_hypothesis_fixture(root)
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "live-fallback",
                        "--state",
                        str(state),
                        "--queue",
                        str(queue),
                        "--reason",
                        "generation_hypotheses_exhausted",
                        "--model",
                        "pocket-tts",
                        "--evidence-review",
                        str(review),
                        queue_id,
                    ]
                )
            decision = json.loads(stdout.getvalue())
            record = {
                **decision,
                "decision_sha256": _canonical_sha256(decision),
            }
            manifest = root / "generated-audio-runtime.json"
            write_generated_audio_manifest(
                manifest,
                {
                    "vntts.authoring.live_fallback": {
                        "schema_version": 1,
                        "mode": "explicit",
                        "entries": [record],
                    }
                },
                [],
            )
            library = GeneratedAudioLibrary.load_optional(manifest)
            loaded = next(iter(library.live_fallbacks.values()))

        self.assertEqual(exit_code, 0)
        self.assertEqual(decision["schema_version"], 3)
        self.assertEqual(decision["evidence"]["schema_version"], 2)
        self.assertEqual(
            decision["evidence"]["hypotheses"][0]["decision"],
            "need_different",
        )
        self.assertEqual(loaded.evidence, decision["evidence"])

    def test_render_hypothesis_fallback_rejects_unfinished_or_accepted_review(self):
        for decision in (None, "accept_hypothesis"):
            with self.subTest(decision=decision), TemporaryDirectory() as directory:
                root = Path(directory)
                queue, state, review, queue_id = (
                    self.prepare_rejected_render_hypothesis_fixture(
                        root, decision=decision
                    )
                )
                with self.assertRaisesRegex(BulkGenerationError, "need_different"):
                    authorize_live_fallback(
                        state,
                        queue,
                        queue_id,
                        reason="generation_hypotheses_exhausted",
                        model="pocket-tts",
                        evidence_reviews=(review,),
                    )

    def test_render_hypothesis_fallback_rechecks_review_before_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            queue, state, review, queue_id = (
                self.prepare_rejected_render_hypothesis_fixture(root)
            )
            before = state.read_bytes()
            real_validate = fallback_module._assert_live_fallback_commit_sources

            def mutate_review(*args, **kwargs):
                decision_path = review / "decision.json"
                decision_path.write_text(
                    decision_path.read_text(encoding="utf-8") + "\n",
                    encoding="utf-8",
                )
                return real_validate(*args, **kwargs)

            with patch.object(
                fallback_module,
                "_assert_live_fallback_commit_sources",
                side_effect=mutate_review,
            ):
                with self.assertRaisesRegex(BulkGenerationError, "evidence changed"):
                    authorize_live_fallback(
                        state,
                        queue,
                        queue_id,
                        reason="generation_hypotheses_exhausted",
                        model="pocket-tts",
                        evidence_reviews=(review,),
                    )
            self.assertEqual(state.read_bytes(), before)

    def test_live_fallback_refuses_pending_or_unbound_backend(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one",))
            before = fixture["state"].read_bytes()
            with self.assertRaisesRegex(BulkGenerationError, "reviewed rejected WAV"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    fixture["items"][0]["queue_id"],
                    reason="generated_audio_rejected",
                    model="pocket-tts",
                )
            with self.assertRaisesRegex(BulkGenerationError, "Pocket TTS"):
                authorize_live_fallback(
                    fixture["state"],
                    fixture["queue"],
                    fixture["items"][0]["queue_id"],
                    reason="reference_unavailable_after_audit",
                    provider="moss-tts",
                    model="moss-v1",
                )
            after = fixture["state"].read_bytes()

        self.assertEqual(after, before)

    def test_live_fallback_rejects_state_change_before_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source", names=("one",))
            queue_id = fixture["items"][0]["queue_id"]
            review_generation_item(fixture["state"], queue_id, "rejected")
            real_validate = fallback_module._assert_live_fallback_commit_sources

            def mutate_state(*args, **kwargs):
                state = generation_database.read_state(fixture["state"])
                state["external_change"] = True
                replace_generation_state(fixture["state"], state)
                return real_validate(*args, **kwargs)

            with patch.object(
                fallback_module,
                "_assert_live_fallback_commit_sources",
                side_effect=mutate_state,
            ):
                with self.assertRaisesRegex(BulkGenerationError, "state changed"):
                    authorize_live_fallback(
                        fixture["state"],
                        fixture["queue"],
                        queue_id,
                        reason="generated_audio_rejected",
                        model="pocket-tts",
                    )

            state = generation_database.read_state(fixture["state"])

        self.assertNotIn("live_fallback", state["items"][queue_id])

    def test_audited_missing_reference_can_be_terminal_without_a_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root / "source")
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            state = generation_database.read_state(fixture["state"])
            state["items"].pop(fixture["items"][1]["queue_id"])
            replace_generation_state(fixture["state"], state)
            authorize_live_fallback(
                fixture["state"],
                fixture["queue"],
                fixture["items"][1]["queue_id"],
                reason="reference_unavailable_after_audit",
                model="pocket-tts",
            )
            result = publish(fixture, root / "pack")
            final_state = generation_database.read_state(fixture["state"])
            fallback_item = final_state["items"][fixture["items"][1]["queue_id"]]

        self.assertEqual(result.live_fallback_count, 1)
        self.assertEqual(
            (fallback_item["status"], fallback_item["review_status"]),
            ("live_fallback", "live_fallback"),
        )
        self.assertNotIn("path", fallback_item)

    def test_named_missing_voice_fallback_survives_final_pack_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(
                root / "named-fallback",
                names=("one",),
                named_narrator_fallback="Poacher I",
                narrator_selection_character="Hero",
            )
            queue_id = fixture["items"][0]["queue_id"]
            review_generation_item(fixture["state"], queue_id, "approved")

            result = publish(fixture, root / "final-pack")
            pack = load_game_pack(result.manifest)
            generated = json.loads(
                pack.generated_audio.path.read_text(encoding="utf-8")
            )["entries"][0]

        self.assertEqual(generated["requested_voice_character"], "Poacher I")
        self.assertEqual(generated["speaker"], "Poacher I")
        self.assertEqual(generated["voice_character"], "Narrator")
        self.assertEqual(generated["narrator_character"], "Hero")
        self.assertEqual(
            generated["synthesis_fallback"]["kind"],
            "missing_voice_to_narrator",
        )
        self.assertEqual(
            pack.extensions["vntts.authoring"]["narrator_selection"]["character"],
            "Hero",
        )

    def test_legacy_unknown_speaker_requires_role_bound_narrator_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(
                root / "valid",
                names=("one",),
                legacy_narrator=True,
                narrator_selection_character="Hero",
            )
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )

            result = publish(fixture, root / "valid-pack")
            pack = load_game_pack(result.manifest)
            state = generation_database.read_state(fixture["state"])

            self.assertEqual(
                state["items"][fixture["items"][0]["queue_id"]]["voice_character"],
                "Narrator",
            )
            self.assertEqual(
                pack.extensions["vntts.authoring"]["narrator_selection"],
                {
                    "character": "Hero",
                    "reference_sha256": sha256_file(fixture["reference"]),
                },
            )

            missing = prepare_authoring_fixture(
                root / "missing",
                names=("one",),
                legacy_narrator=True,
            )
            review_generation_item(
                missing["state"], missing["items"][0]["queue_id"], "approved"
            )
            with self.assertRaisesRegex(
                FinalGamePackError, "role-bound narrator selection"
            ):
                publish(missing, root / "missing-pack")

            misbound = prepare_authoring_fixture(
                root / "misbound",
                names=("one",),
                legacy_narrator=True,
                narrator_selection_character="Missing Character",
            )
            review_generation_item(
                misbound["state"], misbound["items"][0]["queue_id"], "approved"
            )
            with self.assertRaisesRegex(FinalGamePackError, "not role-bound"):
                publish(misbound, root / "misbound-pack")

            self.assertFalse((root / "missing-pack").exists())
            self.assertFalse((root / "misbound-pack").exists())

    def test_deliberate_voice_override_requires_and_preserves_state_controls(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root)
            original_voice_sha256 = sha256_file(fixture["voices"])
            replacement_root = root / "replacement"
            replacement_reference = replacement_root / "references" / "hero.wav"
            write_pcm16_wav(replacement_reference, audio_samples() * 0.5, 16_000)
            replacement_manifest = replacement_root / "voice-manifest.json"
            write_voice_manifest(
                replacement_manifest,
                {
                    "version": 2,
                    "voices": [
                        {
                            "character": "Hero",
                            "speaker": "replacement-hero",
                            "references": ["references/hero.wav"],
                        }
                    ],
                },
            )
            shutil.rmtree(fixture["output"])
            generated = run_bulk_generation(
                fixture["queue"],
                fixture["output"],
                SyntheticRenderer(),
                provider="synthetic",
                model="synthetic-v1",
                generation_profile="stable",
                control_files={
                    "voice_manifest": replacement_manifest,
                    "voice_reference:0001": replacement_reference,
                },
            )
            fixture["state"] = generated.state
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            review_generation_item(
                fixture["state"], fixture["items"][1]["queue_id"], "rejected"
            )

            result = publish(
                fixture,
                root / "final-pack",
                voice_manifest_path=replacement_manifest,
            )
            pack = load_game_pack(result.manifest)
            provenance = pack.extensions["vntts.authoring"]
            replacement_voice_sha256 = sha256_file(replacement_manifest)

        self.assertTrue(provenance["voice_manifest_override"])
        self.assertEqual(
            provenance["queue_voice_manifest_sha256"], original_voice_sha256
        )
        self.assertEqual(
            provenance["selected_voice_manifest_sha256"],
            replacement_voice_sha256,
        )

    def test_publishes_live_sequence_with_reviewed_audio_as_version_two_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root)
            for item in fixture["items"]:
                review_generation_item(fixture["state"], item["queue_id"], "approved")
            sequence = write_fixture_live_sequence(fixture, root / "live-sequence.json")

            result = publish(
                fixture,
                root / "final-pack",
                live_sequence_plan_path=sequence,
            )
            pack = load_game_pack(result.manifest)
            imported = import_game_pack(result.manifest)
            document = json.loads(result.manifest.read_text(encoding="utf-8"))
            self.assertEqual(document["schema_version"], 2)
            self.assertIsNotNone(pack.live_sequence_plan)
            self.assertEqual(result.live_sequence_plan, pack.live_sequence_plan.path)
            self.assertEqual(imported.live_sequence_plan, result.live_sequence_plan)
            self.assertEqual(
                result.live_sequence_plan.read_bytes(), sequence.read_bytes()
            )

    def test_rejects_live_sequence_bound_to_different_story_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            other_story = root / "other-story.jsonl"
            rows = fixture["story"].read_text(encoding="utf-8").splitlines()
            metadata = json.loads(rows[0])
            metadata["generated_at"] = "2026-08-16T12:01:00+00:00"
            other_story.write_text(
                "\n".join([json.dumps(metadata, sort_keys=True), *rows[1:]]) + "\n",
                encoding="utf-8",
            )
            sequence = write_fixture_live_sequence(
                fixture,
                root / "live-sequence.json",
                story_path=other_story,
            )

            with self.assertRaisesRegex(
                FinalGamePackError, "different story-index bytes"
            ):
                publish(
                    fixture,
                    root / "final-pack",
                    live_sequence_plan_path=sequence,
                )
            self.assertFalse((root / "final-pack").exists())

    def test_live_sequence_mutation_during_staging_aborts_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            sequence = write_fixture_live_sequence(fixture, root / "live-sequence.json")
            real_write = game_pack_module.write_game_pack

            def mutate_sequence(*args, **kwargs):
                result = real_write(*args, **kwargs)
                with sequence.open("ab") as stream:
                    stream.write(b"\n")
                return result

            with patch.object(
                game_pack_module, "write_game_pack", side_effect=mutate_sequence
            ):
                with self.assertRaisesRegex(FinalGamePackError, "changed"):
                    publish(
                        fixture,
                        root / "final-pack",
                        live_sequence_plan_path=sequence,
                    )
            self.assertFalse((root / "final-pack").exists())
            self.assertFalse(list(root.glob(".final-pack.staging-*")))

    def test_publishes_approved_projection_without_mutating_authoring_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root)
            self.assertFalse((fixture["output"] / "manifest.json").exists())
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            review_generation_item(
                fixture["state"], fixture["items"][1]["queue_id"], "rejected"
            )
            source_paths = (
                fixture["story"],
                fixture["voices"],
                fixture["reference"],
                fixture["queue"],
                fixture["state"],
                *fixture["output"].glob("audio/**/*.wav"),
            )
            before = {path: path.read_bytes() for path in source_paths}

            result = publish(fixture, root / "final-pack")

            self.assertFalse((fixture["output"] / "manifest.json").exists())

            pack = load_game_pack(result.manifest)
            generated = GeneratedAudioIndex.load(pack.generated_audio.path)
            generated_document = json.loads(
                pack.generated_audio.path.read_text(encoding="utf-8")
            )
            imported = import_game_pack(result.manifest)
            self.assertEqual(result.approved_count, 1)
            self.assertEqual(result.rejected_count, 1)
            self.assertIsNone(result.live_sequence_plan)
            self.assertEqual(
                json.loads(result.manifest.read_text(encoding="utf-8"))[
                    "schema_version"
                ],
                2,
            )
            self.assertEqual(len(generated.entries), 1)
            self.assertIn(
                "synthesis_provenance_sha256", generated_document["entries"][0]
            )
            self.assertEqual(
                generated.entries[0].line_id, fixture["items"][0]["line_id"]
            )
            self.assertEqual(imported.pack.game_id, "synthetic-game")
            self.assertEqual(
                pack.extensions["vntts.authoring"]["source_state_sha256"],
                sha256_file(fixture["state"]),
            )
            self.assertIsNone(
                pack.extensions["vntts.authoring"]["voice_reference_projection"]
            )
            self.assertEqual(before, {path: path.read_bytes() for path in source_paths})
            self.assertFalse(list(root.glob(".final-pack.staging-*")))

    def test_refuses_pending_failed_or_active_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            with self.assertRaisesRegex(FinalGamePackError, "pending review"):
                publish(fixture, root / "pending-pack")

            state = generation_database.read_state(fixture["state"])
            state["items"][fixture["items"][0]["queue_id"]] = {
                "status": "failed",
                "attempts": 1,
                "seed": 0,
                "last_error": "failed",
                "updated_at": "2026-08-16T12:05:00+00:00",
            }
            replace_generation_state(fixture["state"], state)
            with self.assertRaisesRegex(FinalGamePackError, "failed item"):
                publish(fixture, root / "failed-pack")

            state["items"] = {}
            state["active"] = {
                "queue_id": fixture["items"][0]["queue_id"],
                "line_id": fixture["items"][0]["line_id"],
                "text": fixture["items"][0]["text"],
                "phase": "generating",
                "attempt": 1,
                "attempt_limit": 1,
                "total_attempts": 1,
                "seed": 0,
            }
            replace_generation_state(fixture["state"], state)
            with self.assertRaisesRegex(FinalGamePackError, "active or interrupted"):
                publish(fixture, root / "active-pack")

    def test_refuses_missing_selected_queue_item(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root)
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            review_generation_item(
                fixture["state"], fixture["items"][1]["queue_id"], "rejected"
            )
            state = generation_database.read_state(fixture["state"])
            del state["items"][fixture["items"][1]["queue_id"]]
            replace_generation_state(fixture["state"], state)

            with self.assertRaisesRegex(FinalGamePackError, "missing 1 selected"):
                publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_existing_destination_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            destination = root / "final-pack"
            destination.mkdir()
            sentinel = destination / "keep.txt"
            sentinel.write_text("preserve", encoding="utf-8")

            with self.assertRaisesRegex(FinalGamePackError, "already exists"):
                publish(fixture, destination)

            self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")

    def test_destination_created_during_staging_wins_without_overwrite(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            destination = root / "final-pack"
            real_write = game_pack_module.write_game_pack

            def create_destination(*args, **kwargs):
                result = real_write(*args, **kwargs)
                destination.mkdir()
                (destination / "keep.txt").write_text("preserve", encoding="utf-8")
                return result

            real_exists = game_pack_module._path_exists

            def hide_destination(path):
                if Path(path) == destination:
                    return False
                return real_exists(path)

            with (
                patch.object(
                    game_pack_module, "write_game_pack", side_effect=create_destination
                ),
                patch.object(
                    game_pack_module, "_path_exists", side_effect=hide_destination
                ),
            ):
                with self.assertRaisesRegex(FinalGamePackError, "already exists"):
                    publish(fixture, destination)

            self.assertEqual(
                (destination / "keep.txt").read_text(encoding="utf-8"), "preserve"
            )
            self.assertFalse((destination / "game-pack.json").exists())
            self.assertFalse(list(root.glob(".final-pack.staging-*")))

    def test_source_mutation_during_staging_aborts_and_cleans_stage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            real_write = game_pack_module.write_game_pack

            def mutate_story(*args, **kwargs):
                result = real_write(*args, **kwargs)
                with fixture["story"].open("ab") as stream:
                    stream.write(b"\n")
                return result

            with patch.object(
                game_pack_module, "write_game_pack", side_effect=mutate_story
            ):
                with self.assertRaisesRegex(FinalGamePackError, "changed"):
                    publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())
            self.assertFalse(list(root.glob(".final-pack.staging-*")))

    def test_state_mutation_after_snapshot_cannot_change_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            real_copy = game_pack_module._copy_control
            mutated = False

            def mutate_state(*args, **kwargs):
                nonlocal mutated
                result = real_copy(*args, **kwargs)
                if not mutated:
                    mutated = True
                    state = generation_database.read_state(fixture["state"])
                    item = state["items"][fixture["items"][0]["queue_id"]]
                    item["status"] = "generated"
                    item["review_status"] = "rejected"
                    replace_generation_state(fixture["state"], state)
                return result

            with patch.object(
                game_pack_module, "_copy_control", side_effect=mutate_state
            ):
                with self.assertRaisesRegex(FinalGamePackError, "source changed"):
                    publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_publication_lease_tamper_aborts_before_commit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            real_write = game_pack_module.write_game_pack

            def replace_owner(*args, **kwargs):
                result = real_write(*args, **kwargs)
                lease = root / ".final-pack.publication.json"
                document = json.loads(lease.read_text(encoding="utf-8"))
                document["owner"] = "successor"
                lease.write_text(json.dumps(document), encoding="utf-8")
                return result

            with patch.object(
                game_pack_module, "write_game_pack", side_effect=replace_owner
            ):
                with self.assertRaisesRegex(FinalGamePackError, "ownership was lost"):
                    publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_malformed_publication_lease_aborts_before_commit(self):
        for payload in (b"\xff", b"null"):
            with self.subTest(payload=payload), TemporaryDirectory() as directory:
                destination = Path(directory) / "final-pack"
                with self.assertRaises(FinalGamePackError):
                    with game_pack_module._PublicationLease(destination) as lease:
                        lease.path.write_bytes(payload)
                        lease.assert_owned()
                self.assertFalse(destination.exists())

    def test_publication_lease_write_failure_leaves_no_blocking_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "final-pack"
            lease_path = root / ".final-pack.publication.json"

            with (
                patch(
                    "vntts.authoring.authority.os.fsync",
                    side_effect=OSError("injected fsync failure"),
                ),
                self.assertRaisesRegex(FinalGamePackError, "injected fsync failure"),
            ):
                game_pack_module._PublicationLease(destination).__enter__()

            self.assertFalse(lease_path.exists())
            with game_pack_module._PublicationLease(destination) as lease:
                self.assertTrue(lease_path.is_file())
                self.assertEqual(
                    json.loads(lease_path.read_text(encoding="utf-8"))["owner"],
                    lease.owner,
                )
            self.assertFalse(lease_path.exists())

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_publication_lease_captures_refuse_fifo_and_recover(self):
        for selected_call in (1, 2, 3):
            with self.subTest(capture=selected_call), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                fixture = prepare_authoring_fixture(root / "source", names=("one",))
                review_generation_item(
                    fixture["state"], fixture["items"][0]["queue_id"], "approved"
                )
                source_before = tree_hashes(root / "source")
                destination = root / "final-pack"
                publication = game_pack_module._PublicationLease(destination)
                payload = json.dumps(
                    {
                        "schema": "vntts.game-pack-publication-lease",
                        "schema_version": 1,
                        "owner": "stale-owner",
                        "pid": 999999,
                        "hostname": game_pack_module.socket.gethostname(),
                        "process_started_at": "stale-start",
                        "destination": str(destination),
                    }
                ).encode()
                publication.path.write_bytes(payload)
                publication.path.chmod(0o444)
                publication.guard_path.touch()
                guard_inode = publication.guard_path.stat().st_ino
                before = tree_hashes(root)
                original = game_pack_module.read_regular_bytes
                calls, refused = [], []

                def refuse_capture(path):
                    if path != publication.path:
                        return original(path)
                    calls.append(path)
                    if len(calls) != selected_call:
                        return original(path)
                    gate: RegularFileGate = {"path": path, "armed": True}
                    with (
                        swap_at_acquisition(self, gate),
                        self.assertRaisesRegex(OSError, "regular file") as caught,
                    ):
                        original(path)
                    refused.append(caught.exception)
                    raise caught.exception

                error_type = OSError if selected_call == 3 else FinalGamePackError
                label = {
                    1: "Unable to inspect publication lease: .*regular file",
                    2: "Unable to inspect stale publication lease: .*regular file",
                    3: "regular file",
                }[selected_call]
                with patch.object(
                    game_pack_module, "process_is_alive", return_value=False
                ):
                    with (
                        patch.object(
                            game_pack_module, "read_regular_bytes", refuse_capture
                        ),
                        self.assertRaisesRegex(error_type, label) as caught,
                    ):
                        publish(fixture, destination)
                    self.assertEqual(len(calls), selected_call)
                    self.assertEqual(len(refused), 1)
                    self.assertIs(
                        caught.exception
                        if selected_call == 3
                        else caught.exception.__cause__,
                        refused[0],
                    )
                    self.assertEqual(tree_hashes(root), before)
                    self.assertEqual(
                        stat.S_IMODE(publication.path.stat().st_mode), 0o444
                    )
                    self.assertFalse(destination.exists())
                    self.assertFalse(list(root.glob(".final-pack.staging-*")))
                    self.assertFalse(list(root.glob("*.interrupted-*")))
                    recovered = publish(fixture, destination)
                self.assertEqual(
                    load_game_pack(recovered.manifest).game_id, "synthetic-game"
                )
                self.assertEqual(tree_hashes(root / "source"), source_before)
                self.assertFalse(publication.path.exists())
                archives = list(root.glob("*.interrupted-*"))
                self.assertEqual(len(archives), 1)
                self.assertEqual(archives[0].read_bytes(), payload)
                self.assertEqual(publication.guard_path.stat().st_ino, guard_inode)

    def test_stale_publication_recovery_cannot_archive_a_replacement_owner(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "final-pack"
            lease_path = root / ".final-pack.publication.json"
            stale = {
                "schema": "vntts.game-pack-publication-lease",
                "schema_version": 1,
                "owner": "stale-owner",
                "pid": 999999,
                "hostname": game_pack_module.socket.gethostname(),
                "process_started_at": "stale-start",
                "destination": str(destination),
                "created_at": "2026-08-26T12:00:00+00:00",
            }
            replacement = {**stale, "owner": "live-replacement"}
            lease_path.write_text(json.dumps(stale), encoding="utf-8")
            publication = game_pack_module._PublicationLease(destination)
            archive = publication._archive_stale

            def replace_before_archive(expected_payload):
                lease_path.write_text(json.dumps(replacement), encoding="utf-8")
                return archive(expected_payload)

            with (
                patch.object(
                    game_pack_module,
                    "process_is_alive",
                    return_value=False,
                ),
                patch.object(
                    publication,
                    "_archive_stale",
                    side_effect=replace_before_archive,
                ),
                self.assertRaisesRegex(FinalGamePackError, "changed during stale"),
            ):
                publication.__enter__()

            self.assertEqual(
                json.loads(lease_path.read_text(encoding="utf-8")), replacement
            )
            self.assertEqual(list(root.glob("*.interrupted-*")), [])

    def test_post_commit_lease_cleanup_ambiguity_does_not_report_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            real_rename = game_pack_module._rename_directory_no_replace

            def rename_then_replace_leases(source, destination):
                real_rename(source, destination)
                publication_lease = root / ".final-pack.publication.json"
                publication = json.loads(publication_lease.read_text(encoding="utf-8"))
                publication["owner"] = "successor"
                publication_lease.write_text(json.dumps(publication), encoding="utf-8")
                generation_lease = fixture["output"] / ".generation-lease.json"
                generation = json.loads(generation_lease.read_text(encoding="utf-8"))
                generation["lease_id"] = "successor"
                generation_lease.write_text(json.dumps(generation), encoding="utf-8")

            with patch.object(
                game_pack_module,
                "_rename_directory_no_replace",
                side_effect=rename_then_replace_leases,
            ):
                result = publish(fixture, root / "final-pack")

            self.assertTrue(result.manifest.is_file())
            self.assertEqual(load_game_pack(result.manifest).game_id, "synthetic-game")

    def test_post_commit_malformed_lease_does_not_report_publication_failure(self):
        for payload in (b"\xff", b"null"):
            with self.subTest(payload=payload), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture = prepare_authoring_fixture(root, names=("one",))
                review_generation_item(
                    fixture["state"], fixture["items"][0]["queue_id"], "rejected"
                )
                real_rename = game_pack_module._rename_directory_no_replace

                def rename_then_corrupt_lease(source, destination):
                    real_rename(source, destination)
                    (root / ".final-pack.publication.json").write_bytes(payload)

                with patch.object(
                    game_pack_module,
                    "_rename_directory_no_replace",
                    side_effect=rename_then_corrupt_lease,
                ):
                    result = publish(fixture, root / "final-pack")

                self.assertTrue(result.manifest.is_file())
                self.assertEqual(
                    load_game_pack(result.manifest).game_id, "synthetic-game"
                )

    def test_post_commit_lease_unlink_failure_does_not_report_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            real_unlink = Path.unlink

            def fail_lease_cleanup(path, *args, **kwargs):
                if path.name in {
                    ".generation-lease.json",
                    ".final-pack.publication.json",
                }:
                    raise PermissionError("injected lease cleanup failure")
                return real_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_lease_cleanup):
                result = publish(fixture, root / "final-pack")

            self.assertTrue(result.manifest.is_file())
            self.assertEqual(load_game_pack(result.manifest).game_id, "synthetic-game")
            self.assertTrue((fixture["output"] / ".generation-lease.json").exists())
            self.assertTrue((root / ".final-pack.publication.json").exists())

    def test_rejects_voice_reference_symlink_escape(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            outside = root / "outside.wav"
            write_pcm16_wav(outside, audio_samples(), 16_000)
            fixture["reference"].unlink()
            symlink_or_skip(fixture["reference"], outside)

            with self.assertRaisesRegex(FinalGamePackError, "leaves its source root"):
                publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_rejects_voice_reference_changed_after_synthesis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            write_pcm16_wav(fixture["reference"], audio_samples() * 0.5, 16_000)

            with self.assertRaisesRegex(FinalGamePackError, "synthesis controls"):
                publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_restored_reference_only_requires_a_match_if_captured_during_generation(
        self,
    ):
        for available_at_generation in (False, True):
            with (
                self.subTest(available_at_generation=available_at_generation),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                fixture = prepare_authoring_fixture(root, names=("one",))
                unrelated = fixture["reference"].with_name("other.wav")
                voices = json.loads(fixture["voices"].read_text(encoding="utf-8"))
                voices["voices"].append(
                    {
                        "character": "Other role",
                        "speaker": "other",
                        "references": ["references/other.wav"],
                    }
                )
                write_voice_manifest(fixture["voices"], voices)
                queue = VoiceGenerationQueue.load(fixture["queue"])
                write_voice_generation_queue(
                    fixture["queue"],
                    {
                        **queue.metadata,
                        "source_voice_manifest_sha256": sha256_file(fixture["voices"]),
                    },
                    fixture["items"],
                )
                arguments = create_parser().parse_args(
                    [
                        "generate",
                        "--queue",
                        str(fixture["queue"]),
                        "--voice-manifest",
                        str(fixture["voices"]),
                        "--output",
                        str(root / "fresh-output"),
                        "--backend",
                        "pocket-tts",
                        "--narrator-character",
                        "Hero",
                        "--retries",
                        "0",
                    ]
                )

                def backend_factory(*_args, **_kwargs):
                    backend = SyntheticRenderer()
                    backend.name = "pocket-tts"
                    return backend

                if available_at_generation:
                    write_pcm16_wav(unrelated, audio_samples(), 16_000)
                result = run_generation(arguments, backend_factory=backend_factory)
                fixture["state"] = result.state
                item = fixture["items"][0]
                review_generation_item(result.state, item["queue_id"], "approved")
                approved = generation_database.read_state(result.state)["items"][
                    item["queue_id"]
                ]
                write_pcm16_wav(unrelated, audio_samples() * 0.5, 16_000)
                resumed = run_generation(arguments, backend_factory=backend_factory)
                self.assertEqual(resumed.generated, 0)
                self.assertEqual(
                    generation_database.read_state(result.state)["items"][
                        item["queue_id"]
                    ],
                    approved,
                )

                if available_at_generation:
                    with self.assertRaisesRegex(
                        FinalGamePackError, "other.wav.*synthesis controls"
                    ):
                        publish(fixture, root / "pack")
                else:
                    self.assertTrue(publish(fixture, root / "pack").manifest.is_file())

    def test_pack_requires_a_control_for_the_approved_lines_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            result = run_bulk_generation(
                fixture["queue"],
                root / "missing-control-output",
                SyntheticRenderer(),
                provider="synthetic",
                model="synthetic-v1",
                generation_profile="stable",
                control_files={"voice_manifest": fixture["voices"]},
            )
            fixture["state"] = result.state
            review_generation_item(
                result.state, fixture["items"][0]["queue_id"], "approved"
            )
            with self.assertRaisesRegex(
                FinalGamePackError, "hero.wav.*synthesis controls"
            ):
                publish(fixture, root / "missing-control-pack")

    def test_rejects_unbound_queue_and_state_without_control_inventory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            unbound = prepare_authoring_fixture(
                root / "unbound", names=("one",), bind_sources=False
            )
            review_generation_item(
                unbound["state"], unbound["items"][0]["queue_id"], "rejected"
            )
            with self.assertRaisesRegex(FinalGamePackError, "source path binding"):
                publish(unbound, root / "unbound-pack")

            fixture = prepare_authoring_fixture(root / "no-controls", names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            state = generation_database.read_state(fixture["state"])
            del state["synthesis_controls"]
            replace_generation_state(fixture["state"], state)
            with self.assertRaisesRegex(FinalGamePackError, "per-control"):
                publish(fixture, root / "no-controls-pack")

    def test_queue_rejects_different_story_checksum(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "rejected"
            )
            replacement = root / "replacement-story.jsonl"
            rows = fixture["story"].read_text(encoding="utf-8").splitlines()
            metadata = json.loads(rows[0])
            metadata["generated_at"] = "2026-08-16T12:01:00+00:00"
            replacement.write_text(
                "\n".join([json.dumps(metadata, sort_keys=True), *rows[1:]]) + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                FinalGamePackError, "story index (path|checksum)"
            ):
                publish(
                    fixture,
                    root / "final-pack",
                    story_index_path=replacement,
                )

    def test_rejects_bound_story_changed_only_for_rejected_line(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root)
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            review_generation_item(
                fixture["state"], fixture["items"][1]["queue_id"], "rejected"
            )
            rows = fixture["story"].read_text(encoding="utf-8").splitlines()
            rejected = json.loads(rows[2])
            rejected["chapter"] = "altered-unapproved-chapter"
            rows[2] = json.dumps(rejected, sort_keys=True)
            fixture["story"].write_text("\n".join(rows) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(FinalGamePackError, "story index checksum"):
                publish(fixture, root / "final-pack")

            self.assertFalse((root / "final-pack").exists())

    def test_cli_publishes_and_reports_verified_pack(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = prepare_authoring_fixture(root, names=("one",))
            review_generation_item(
                fixture["state"], fixture["items"][0]["queue_id"], "approved"
            )
            sequence = write_fixture_live_sequence(fixture, root / "live-sequence.json")
            destination = root / "final-pack"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "publish-pack",
                        "--state",
                        str(fixture["state"]),
                        "--queue",
                        str(fixture["queue"]),
                        "--story-index",
                        str(fixture["story"]),
                        "--voice-manifest",
                        str(fixture["voices"]),
                        "--live-sequence-plan",
                        str(sequence),
                        "--output",
                        str(destination),
                        "--game-id",
                        "synthetic-game",
                        "--game-version",
                        "1.0",
                        "--producer",
                        "synthetic=1.0",
                    ]
                )

            payload = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertEqual(payload["approved_count"], 1)
            pack = load_game_pack(payload["manifest"])
            self.assertEqual(pack.game_version, "1.0")
            self.assertEqual(
                Path(payload["live_sequence_plan"]), pack.live_sequence_plan.path
            )

    def test_reference_projection_decodes_checked_stereo_flac_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.flac"
            game_pack_module.sf.write(
                source, [[0.2, -0.1], [-0.2, 0.1]], 24_000, subtype="PCM_24"
            )
            source_payload = source.read_bytes()
            digest = hashlib.sha256(source_payload).hexdigest()
            destination = root / "projected.wav"
            read_audio = game_pack_module.sf.read

            def replace_before_decode(stream, **kwargs):
                source.write_bytes(b"replaced after checksum")
                return read_audio(stream, **kwargs)

            with patch.object(
                game_pack_module.sf, "read", side_effect=replace_before_decode
            ):
                record = game_pack_module._project_voice_reference(
                    source,
                    PurePosixPath(source.name),
                    PurePosixPath(destination.name),
                    destination,
                    "Role",
                    digest,
                )
            samples, sample_rate = read_audio(destination)
            self.assertEqual(sample_rate, 24_000)
            self.assertEqual(samples.shape, (2,))
            for actual, expected in zip(samples, (0.05, -0.05), strict=True):
                self.assertAlmostEqual(actual, expected, delta=1 / 32768)
            self.assertEqual(record["source_sha256"], digest)
            self.assertEqual(record["output_sha256"], sha256_file(destination))
            self.assertEqual(record["sample_count"], 2)
            self.assertEqual(record["channels"], 1)
            self.assertEqual(record["subtype"], "PCM_16")

    def test_reference_projection_metadata_and_hash_use_same_output_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.flac"
            game_pack_module.sf.write(source, [0.2, -0.2], 24_000)
            digest = sha256_file(source)
            destination = root / "projected.wav"
            probe = game_pack_module.pcm16_mono_layout
            copied = []

            def replace_before_decode(stream):
                copied.append(destination.read_bytes())
                destination.write_bytes(b"replaced after capture")
                return probe(stream)

            with patch.object(
                game_pack_module,
                "pcm16_mono_layout",
                side_effect=replace_before_decode,
            ):
                record = game_pack_module._project_voice_reference(
                    source,
                    PurePosixPath(source.name),
                    PurePosixPath(destination.name),
                    destination,
                    "Role",
                    digest,
                )
            self.assertEqual(len(copied), 1)
            self.assertEqual(
                record["output_sha256"], hashlib.sha256(copied[0]).hexdigest()
            )
            self.assertEqual(record["sample_rate"], 24_000)
            self.assertEqual(record["sample_count"], 2)
            self.assertEqual(destination.read_bytes(), b"replaced after capture")

    def test_reference_projection_rejects_source_checksum_before_decode(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.flac"
            source.write_bytes(b"changed source")
            destination = root / "projected.wav"
            with (
                patch.object(game_pack_module.sf, "read") as decode,
                self.assertRaisesRegex(FinalGamePackError, "changed before projection"),
            ):
                game_pack_module._project_voice_reference(
                    source,
                    PurePosixPath(source.name),
                    PurePosixPath(destination.name),
                    destination,
                    "Role",
                    "0" * 64,
                )
            decode.assert_not_called()
            self.assertFalse(destination.exists())
            self.assertEqual(source.read_bytes(), b"changed source")


if __name__ == "__main__":
    unittest.main()
