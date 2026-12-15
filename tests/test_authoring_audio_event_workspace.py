import io
import json
import os
import stat
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    write_voice_generation_queue,
)

import vntts.authoring.audio_event_workspace as audio_event_workspace_module
import vntts.authoring.workbench as workbench_module
import vntts.authoring.workspace_creation as workspace_creation_module
import vntts.authoring.workspace_foundation as workspace_foundation_module
from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_test_workspace,
    tree_hashes,
)
from tests.authoring_fixtures import (
    write_audio_event_source_story as write_source_story,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.audio_event_composition import (
    publish_audio_event_composition,
    record_audio_event_composition_decision,
)
from vntts.authoring.audio_event_review import (
    publish_source_audio_event_review,
    record_audio_event_review_decision,
)
from vntts.authoring.audio_event_workspace import (
    AudioEventWorkspaceError,
    validate_audio_event_composition_state_item,
    validate_audio_event_composition_workspace,
)
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    load_generation_state,
)
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.config_rebase import rebase_workspace_config
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.authoring.generation_review import review_generation_item
from vntts.authoring.model_benchmark import (
    ModelBenchmarkError,
    build_failure_comparison_corpus,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    create_audio_event_composition_workspace,
    create_resume_workspace,
    inspect_workspace,
    list_review_items,
)


class AudioEventWorkspaceTest(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_successor_audio_copy_refuses_fifo_cleans_up_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            base, queue_item, composition = self._base_and_composition(root)
            composition.audio.chmod(0o444)
            before = tree_hashes(root)
            destination = root / "successors"
            original = workspace_foundation_module.read_regular_file
            refused = []

            def read(source, label, **options):
                if Path(source) != composition.audio:
                    return original(source, label, **options)
                (staging,) = destination.iterdir()
                snapshot = staging / "inputs/audio-event-composition"
                target = snapshot / composition.audio.relative_to(composition.directory)
                self.assertTrue(snapshot.is_dir())
                gate: RegularFileGate = {"path": composition.audio, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "regular file"
                    ) as caught,
                ):
                    original(source, label, **options)
                self.assertIsInstance(caught.exception.__cause__, OSError)
                self.assertFalse(target.exists())
                refused.append(caught.exception)
                raise caught.exception

            with (
                patch.object(workspace_foundation_module, "read_regular_file", read),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "regular file"
                ) as caught,
            ):
                create_audio_event_composition_workspace(
                    base, composition.directory, destination
                )
            self.assertEqual(len(refused), 1)
            self.assertIs(caught.exception, refused[0])
            self.assertEqual(list(destination.iterdir()), [])
            self.assertEqual(tree_hashes(root), before)
            recovered = create_audio_event_composition_workspace(
                base, composition.directory, destination
            )
            state = load_generation_state(
                recovered.directory / "generated-audio/generation-state.sqlite3",
                recovered.directory / "queue.jsonl",
            )
            rendition = state["items"][queue_item.queue_id]
            audio = recovered.directory / "generated-audio" / rendition["path"]
            self.assertEqual(audio.read_bytes(), composition.audio.read_bytes())
            self.assertEqual(rendition["file_sha256"], composition.audio_sha256)
            self.assertTrue(stat.S_IMODE(audio.stat().st_mode) & stat.S_IWUSR)
            self.assertEqual(rendition["review_status"], "pending_review")
            self.assertFalse(
                create_audio_event_composition_workspace(
                    base, composition.directory, destination
                ).created
            )

    def test_final_source_recheck_translates_io_error_and_cleans_up(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item, composition = self._base_and_composition(root)
            before = {
                path: digest
                for path, digest in tree_hashes(root).items()
                if not path.endswith(".guard")
            }
            verifier = workspace_creation_module._verify_audio_event_publication_sources
            failure = PermissionError("final source is unreadable")

            def fail_final_hash(*args, **kwargs):
                with patch.object(
                    workspace_creation_module, "sha256_file", side_effect=failure
                ):
                    return verifier(*args, **kwargs)

            with (
                patch.object(
                    workspace_creation_module,
                    "_verify_audio_event_publication_sources",
                    side_effect=fail_final_hash,
                ),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "final source is unreadable"
                ) as caught,
            ):
                create_audio_event_composition_workspace(
                    base, composition.directory, root / "successors"
                )

            self.assertIs(caught.exception.__cause__, failure)
            self.assertEqual(
                {
                    path: digest
                    for path, digest in tree_hashes(root).items()
                    if not path.endswith(".guard")
                },
                before,
            )
            self.assertEqual(list((root / "successors").iterdir()), [])
            self.assertFalse(list(root.rglob(".generation-lease.json")))

    def _base_and_composition(
        self, root, *, approve=True, outcome_merge=False, item_count=1
    ):
        if item_count > 1:
            _fixture, _imported, created = create_carry_source_workspace(
                root, text="Tsk!", item_count=item_count
            )
        else:
            _fixture, _imported, created = create_test_workspace(root, text="Tsk!")
        base = created.directory
        queue_path = base / "queue.jsonl"
        queue_item = VoiceGenerationQueue.load(queue_path).items[0]
        state_path = base / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(state_path)
        result = state["items"][queue_item.queue_id]
        state["active"] = None
        result.update(
            {
                "status": "generated",
                "review_status": "rejected",
                "attempts_by_provider": {"moss-tts": result["attempts"]},
            }
        )
        replace_generation_state(state_path, state)
        if outcome_merge:
            workspace_path = base / "workspace.json"
            workspace = json.loads(workspace_path.read_text())
            source_workspace_id = "resume-" + "a" * 24 + "-" + "b" * 16
            source_state_sha256 = "d" * 64
            source_item_sha256 = canonical_document_sha256(result)
            outcome_item = {
                "queue_id": queue_item.queue_id,
                "source_workspace_id": source_workspace_id,
                "source_state_sha256": source_state_sha256,
                "source_item_sha256": source_item_sha256,
                "audio_sha256": result["file_sha256"],
                "status": "generated",
                "review_status": "rejected",
            }
            outcome = {
                "schema": "vntts.authoring-workspace-outcome-merge",
                "schema_version": 1,
                "base_workspace_id": workspace["workspace_id"],
                "base_state_sha256": "e" * 64,
                "sources": [
                    {
                        "workspace_id": source_workspace_id,
                        "config_fingerprint": "c" * 64,
                        "state_sha256": source_state_sha256,
                        "terminal_item_count": 1,
                    }
                ],
                "items": [outcome_item],
            }
            result["outcome_merge"] = {
                key: value for key, value in outcome_item.items() if key != "queue_id"
            }
            replace_generation_state(state_path, state)
            fingerprint = workbench_module._workspace_config_fingerprint(
                workspace["source"]["import_id"],
                workspace.get("story_index"),
                workspace.get("voice_manifest"),
                workspace["narrator_character"],
                workspace["run_config"],
                workspace.get("carry_forward"),
                outcome,
                workspace.get("failure_reference_binding"),
                workspace.get("terminal_conflict_merge"),
                workspace.get("config_rebase"),
                workspace.get("audio_event_composition"),
            )
            workspace["outcome_merge"] = outcome
            workspace["config_fingerprint"] = fingerprint
            workspace["workspace_id"] = (
                "resume-"
                + workspace["source"]["import_id"].removeprefix("legacy-")
                + "-"
                + fingerprint[:16]
            )
            workspace_path.write_text(json.dumps(workspace, sort_keys=True))
            renamed = base.with_name(workspace["workspace_id"])
            base.rename(renamed)
            base = renamed
            queue_path = base / "queue.jsonl"

        source_audio = root / "source-event.wav"
        samples = np.zeros(18_024, dtype=np.float32)
        samples[6_000:7_000] = 0.4
        write_pcm16_wav(source_audio, samples, 24_000)
        review = publish_source_audio_event_review(
            queue_path,
            queue_item.queue_id,
            write_source_story(root / "source-story.jsonl"),
            source_audio,
            root / "review",
            source_line_id="reverse1999:200308:6",
            source_speaker="Kanjira",
            source_event="play_activityvoc_hero3071_660",
            source_bank="activityvoc_hero3071molu1_3_part02.bnk",
            source_media_id=410389900,
            source_audio_id="610008734",
        )
        record_audio_event_review_decision(review.directory, "accept")
        composition = publish_audio_event_composition(
            review.directory, root / "composition"
        )
        if approve:
            composition = record_audio_event_composition_decision(
                composition.directory, "approved"
            )
        return base, queue_item, composition

    def test_preserves_shared_wav_for_the_other_queue_item(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(
                root, item_count=2
            )
            output = base / "generated-audio"
            database = output / "generation-state.sqlite3"
            state = generation_database.read_state(database)
            items = state["items"]
            original = items[queue_item.queue_id]
            (other_id,) = (
                queue_id for queue_id in items if queue_id != queue_item.queue_id
            )
            shared = f"audio/{original['file_sha256']}.wav"
            payload = (output / original["path"]).read_bytes()
            (output / shared).write_bytes(payload)
            for item in items.values():
                item["path"] = shared
            replace_generation_state(database, state)

            before = database.read_bytes()
            with patch.object(
                workspace_creation_module,
                "write_generation_state",
                wraps=workspace_creation_module.write_generation_state,
            ) as write:
                successor = create_audio_event_composition_workspace(
                    base, composition.directory, root / "successors"
                ).directory

            self.assertEqual(database.read_bytes(), before)
            self.assertEqual(
                write.call_args.kwargs,
                {"changed_items": (queue_item.queue_id,), "controls_unchanged": True},
            )
            successor_output = successor / "generated-audio"
            successor_items = load_generation_state(
                successor_output / database.name, successor / "queue.jsonl"
            )["items"]
            self.assertEqual(successor_items[other_id], items[other_id])
            self.assertEqual((successor_output / shared).read_bytes(), payload)
            self.assertEqual(
                (successor / "inputs/audio-event-base/rejected.wav").read_bytes(),
                payload,
            )
            replacement = successor_items[queue_item.queue_id]
            self.assertNotEqual(replacement["path"], shared)
            self.assertEqual(
                (successor_output / replacement["path"]).read_bytes(),
                composition.audio.read_bytes(),
            )

    def test_preserves_overridden_outcome_merge_as_base_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(
                root, outcome_merge=True
            )
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            summary = inspect_workspace(created.directory)
            workspace = json.loads((created.directory / "workspace.json").read_text())
            base_state = generation_database.read_state(
                created.directory / "inputs/audio-event-base/generation-state.sqlite3"
            )

            self.assertEqual(summary.generated, 1)
            self.assertEqual(workspace["audio_event_composition"]["schema_version"], 2)
            self.assertIn("outcome_merge", base_state["items"][queue_item.queue_id])

    def test_creates_exact_reviewable_successor_and_is_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(root)
            obsolete_manifest = base / "generated-audio/manifest.json"
            obsolete_manifest.write_bytes(b"obsolete derived output")
            state_path = base / "generated-audio/generation-state.sqlite3"
            base_state_before = state_path.read_bytes()
            base_audio = next((base / "generated-audio/audio").rglob("*.wav"))
            base_audio_before = base_audio.read_bytes()

            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            repeated = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            successor_state_path = (
                created.directory / "generated-audio/generation-state.sqlite3"
            )
            state = load_generation_state(
                successor_state_path, created.directory / "queue.jsonl"
            )
            result = state["items"][queue_item.queue_id]
            target = created.directory / "generated-audio" / result["path"]

            self.assertTrue(created.created)
            self.assertFalse(repeated.created)
            self.assertEqual(created.directory, repeated.directory)
            self.assertEqual(state_path.read_bytes(), base_state_before)
            self.assertEqual(base_audio.read_bytes(), base_audio_before)
            self.assertEqual(result["status"], "generated")
            self.assertEqual(result["review_status"], "pending_review")
            self.assertEqual(state["schema"], "vntts.authoring-generation-state")
            self.assertEqual(result["provider"], "original-game-audio-event")
            self.assertFalse(
                result["audio_event_composition"]["speaker_identity_claim"]
            )
            self.assertEqual(target.read_bytes(), composition.audio.read_bytes())
            self.assertEqual(sha256_file(target), composition.audio_sha256)
            self.assertFalse(
                (created.directory / "generated-audio/manifest.json").exists()
            )
            self.assertEqual(obsolete_manifest.read_bytes(), b"obsolete derived output")
            self.assertEqual(inspect_workspace(created.directory).generated, 1)
            review_item = next(
                item
                for item in list_review_items(created.directory)
                if item.queue_id == queue_item.queue_id
            )
            self.assertEqual(review_item.voice_character, "Audio Event")
            self.assertIsNone(review_item.words_per_minute)
            self.assertEqual(review_item.technical_flags, ())

            review_generation_item(
                successor_state_path,
                queue_item.queue_id,
                "approved",
                queue_path=created.directory / "queue.jsonl",
            )
            approved_state = generation_database.read_state(successor_state_path)
            approved = approved_manifest_entries(
                approved_state, successor_state_path.parent
            )
            self.assertEqual(len(approved), 1)
            self.assertEqual(
                approved[0]["audio_event_composition"],
                result["audio_event_composition"],
            )
            tampered_state = generation_database.read_state(successor_state_path)
            tampered_state["items"][queue_item.queue_id].pop("audio_event_composition")
            replace_generation_state(successor_state_path, tampered_state)
            for validate_files in (True, False):
                with (
                    self.subTest(validate_files=validate_files),
                    self.assertRaisesRegex(
                        BulkGenerationError, "composition ledger changed"
                    ),
                ):
                    load_generation_state(
                        successor_state_path,
                        created.directory / "queue.jsonl",
                        validate_files=validate_files,
                    )

    def test_config_rebase_carries_complete_composition_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(root)
            source = create_audio_event_composition_workspace(
                base, composition.directory, root / "composition-workspaces"
            )
            review_generation_item(
                source.directory / "generated-audio/generation-state.sqlite3",
                queue_item.queue_id,
                "approved",
                queue_path=source.directory / "queue.jsonl",
            )
            source_workspace = json.loads(
                (source.directory / "workspace.json").read_text(encoding="utf-8")
            )
            imported = root / "imports" / source_workspace["source"]["import_id"]
            target = create_resume_workspace(
                imported,
                root / "target-workspaces",
                story_index=source.directory / "inputs/story-index.jsonl",
                voice_manifest=source.directory / "inputs/voice/manifest.json",
                backend=source_workspace["run_config"]["backend"],
                model=source_workspace["run_config"]["model"],
                generation_profile=source_workspace["run_config"]["generation_profile"],
                narrator_character=source_workspace["narrator_character"],
            )
            target_state_path = (
                target.directory / "generated-audio/generation-state.sqlite3"
            )
            target_state = generation_database.read_state(target_state_path)
            target_state["active"] = None
            replace_generation_state(target_state_path, target_state)

            rebased = rebase_workspace_config(
                source.directory, target.directory, root / "rebased-workspaces"
            )
            summary = inspect_workspace(rebased.directory)
            rebased_workspace = json.loads(
                (rebased.directory / "workspace.json").read_text(encoding="utf-8")
            )

        self.assertEqual(summary.approved, 1)
        self.assertEqual(
            rebased_workspace["audio_event_composition"],
            source_workspace["audio_event_composition"],
        )

    def test_rejects_unapproved_or_tampered_composition_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item, composition = self._base_and_composition(
                root, approve=False
            )
            with self.assertRaisesRegex(AuthoringWorkbenchError, "approved"):
                create_audio_event_composition_workspace(
                    base, composition.directory, root / "unapproved"
                )
            record_audio_event_composition_decision(composition.directory, "approved")
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            decision = (
                created.directory
                / "inputs/audio-event-composition/composition-decision.json"
            )
            decision.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                AuthoringWorkbenchError,
                "changed|invalid|missing|required|Unsupported",
            ):
                inspect_workspace(created.directory)

    def test_rejects_base_mutation_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item, composition = self._base_and_composition(root)
            state_path = base / "generated-audio/generation-state.sqlite3"
            original_copy = workspace_creation_module._copy_workspace_tree_snapshot

            def copy_then_mutate(source, target, snapshots):
                original_copy(source, target, snapshots)
                if Path(source).resolve() == (base / "generated-audio").resolve():
                    document = generation_database.read_state(state_path)
                    document["test_only_race"] = True
                    replace_generation_state(state_path, document)

            with patch.object(
                workspace_creation_module,
                "_copy_workspace_tree_snapshot",
                copy_then_mutate,
            ):
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError,
                    "source changed before workspace publication",
                ):
                    create_audio_event_composition_workspace(
                        base, composition.directory, root / "successors"
                    )
            self.assertFalse(any((root / "successors").glob("resume-*")))

    def test_workspace_rechecks_every_captured_authority(self):
        paths = (
            "inputs/audio-event-composition/composition.json",
            "inputs/audio-event-composition/composition-decision.json",
            "inputs/audio-event-base/workspace.json",
            "inputs/audio-event-base/generation-state.sqlite3",
            "inputs/audio-event-base/rejected.wav",
        )
        for relative in paths:
            with self.subTest(path=relative), TemporaryDirectory() as directory:
                root = Path(directory)
                base, _queue_item, composition = self._base_and_composition(root)
                created = create_audio_event_composition_workspace(
                    base, composition.directory, root / "successors"
                )
                workspace = json.loads(
                    (created.directory / "workspace.json").read_text()
                )
                original = audio_event_workspace_module.load_audio_event_composition

                def load_then_mutate(path):
                    loaded = original(path)
                    target = created.directory / relative
                    target.write_bytes(target.read_bytes() + b" ")
                    return loaded

                with patch.object(
                    audio_event_workspace_module,
                    "load_audio_event_composition",
                    load_then_mutate,
                ):
                    with self.assertRaisesRegex(AudioEventWorkspaceError, "changed"):
                        validate_audio_event_composition_workspace(
                            created.directory, workspace
                        )

    def test_state_item_rechecks_workspace_document(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(root)
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            state = generation_database.read_state(
                created.directory / "generated-audio/generation-state.sqlite3"
            )
            original = validate_audio_event_composition_workspace

            def validate_then_mutate(directory, workspace):
                config = original(directory, workspace)
                path = Path(directory) / "workspace.json"
                path.write_bytes(path.read_bytes() + b" ")
                return config

            with patch.object(
                audio_event_workspace_module,
                "validate_audio_event_composition_workspace",
                validate_then_mutate,
            ):
                with self.assertRaisesRegex(AudioEventWorkspaceError, "changed"):
                    validate_audio_event_composition_state_item(
                        created.directory,
                        queue_item.queue_id,
                        state["items"][queue_item.queue_id],
                    )

    def test_failure_corpus_refuses_transitive_composition_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item, composition = self._base_and_composition(root)
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            queue_path = created.directory / "queue.jsonl"
            queue = VoiceGenerationQueue.load(queue_path)
            failed_item = {
                **queue.items[0].document,
                "queue_id": f"line:failed:{queue.items[0].text_sha256[:16]}",
                "line_id": "line:failed",
                "action": "generate",
            }
            write_voice_generation_queue(
                queue_path,
                queue.metadata,
                [*(item.document for item in queue.items), failed_item],
            )
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["queue_sha256"] = sha256_file(queue_path)
            state["items"][failed_item["queue_id"]] = {
                "status": "failed",
                "attempts": 1,
                "provider": "moss-tts",
            }
            replace_generation_state(state_path, state)
            workspace_path = created.directory / "workspace.json"
            config = json.loads(workspace_path.read_text())["audio_event_composition"]
            composition_path = created.directory / config["path"]
            composition_document = json.loads(composition_path.read_text())
            review_path = composition_path.parent / composition_document["review"]
            review = json.loads(review_path.read_text())
            candidate_audio = review_path.parent / review["candidate"]["audio"]
            sources = [
                workspace_path,
                *(
                    created.directory / config[key]
                    for key in (
                        "path",
                        "decision_path",
                        "base_workspace_path",
                        "base_state_path",
                        "base_audio_path",
                    )
                ),
                *(
                    composition_path.parent / composition_document[key]
                    for key in ("review", "review_decision", "queue", "final_audio")
                ),
                candidate_audio,
            ]

            def create(output):
                return build_failure_comparison_corpus(
                    queue_path,
                    state_path,
                    output,
                    pocket_sample_size=0,
                    control_sample_size=0,
                )

            output = created.directory / "corpus.json"
            output.write_text("old corpus", encoding="utf-8")
            corpus = create(output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), corpus)
            self.assertEqual(
                [sample["id"] for sample in corpus["samples"]],
                [failed_item["queue_id"]],
            )
            original = tree_hashes(created.directory)
            for source in sources:
                with self.subTest(source=source.relative_to(created.directory)):
                    with self.assertRaisesRegex(ModelBenchmarkError, "must differ"):
                        create(source)
                    self.assertEqual(tree_hashes(created.directory), original)

            for alias in ("hardlink", "symlink"):
                with self.subTest(alias=alias):
                    output = root / "alias.json"
                    if alias == "hardlink":
                        output.hardlink_to(candidate_audio)
                    else:
                        symlink_or_skip(output, workspace_path)
                    before = tree_hashes(root)
                    with self.assertRaisesRegex(ModelBenchmarkError, "must differ"):
                        create(output)
                    self.assertEqual(tree_hashes(root), before)
                    if alias == "symlink":
                        self.assertTrue(output.is_symlink())
                    output.unlink()

    def test_workspace_and_item_versions_have_exact_types(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(root)
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            workspace = json.loads((created.directory / "workspace.json").read_text())
            config = workspace["audio_event_composition"]
            config["schema_version"] = 2.0
            with self.assertRaisesRegex(AudioEventWorkspaceError, "malformed"):
                validate_audio_event_composition_workspace(created.directory, workspace)
            config["schema_version"] = 2
            base_path = created.directory / config["base_workspace_path"]
            document = json.loads(base_path.read_text())
            for version in (True, 1.0):
                with self.subTest(base_version=version):
                    document["schema_version"] = version
                    base_path.write_text(json.dumps(document, sort_keys=True))
                    config["base_workspace_sha256"] = sha256_file(base_path)
                    with self.assertRaisesRegex(
                        AudioEventWorkspaceError, "base authority changed"
                    ):
                        validate_audio_event_composition_workspace(
                            created.directory, workspace
                        )
            document["schema_version"] = 1
            base_path.write_text(json.dumps(document, sort_keys=True))
            # Restore the original copied workspace bytes and its config hash.
            base_path.write_bytes((base / "workspace.json").read_bytes())
            state = generation_database.read_state(
                created.directory / "generated-audio/generation-state.sqlite3"
            )
            result = state["items"][queue_item.queue_id]
            for field, value in (
                ("schema_version", True),
                ("schema_version", 1.0),
                ("speaker_identity_claim", 0),
            ):
                with self.subTest(field=field, value=value):
                    tampered = {
                        **result,
                        "audio_event_composition": {
                            **result["audio_event_composition"],
                            field: value,
                        },
                    }
                    with self.assertRaisesRegex(
                        AudioEventWorkspaceError, "ledger changed"
                    ):
                        validate_audio_event_composition_state_item(
                            created.directory, queue_item.queue_id, tampered
                        )

    def test_direct_state_validation_rejects_malformed_optional_merge_items(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, queue_item, composition = self._base_and_composition(root)
            created = create_audio_event_composition_workspace(
                base, composition.directory, root / "successors"
            )
            path = created.directory / "workspace.json"
            workspace = json.loads(path.read_text())
            state = generation_database.read_state(
                created.directory / "generated-audio/generation-state.sqlite3"
            )
            result = state["items"][queue_item.queue_id]
            for items in (None, {}, "", 1):
                with self.subTest(items=items):
                    workspace["outcome_merge"] = {"items": items}
                    path.write_text(json.dumps(workspace, sort_keys=True))
                    with self.assertRaisesRegex(AudioEventWorkspaceError, "outcome"):
                        validate_audio_event_composition_state_item(
                            created.directory, queue_item.queue_id, result
                        )
            for merge in ({}, {"items": []}, {"items": [{"queue_id": "another"}]}):
                workspace["outcome_merge"] = merge
                path.write_text(json.dumps(workspace, sort_keys=True))
                self.assertEqual(
                    validate_audio_event_composition_state_item(
                        created.directory, queue_item.queue_id, result
                    ),
                    result["audio_event_composition"],
                )

    def test_cli_creates_successor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base, _queue_item, composition = self._base_and_composition(root)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = authoring_main(
                    [
                        "audio-event-composition-workspace",
                        str(base),
                        str(composition.directory),
                        "--workspaces-root",
                        str(root / "successors"),
                    ]
                )
            result = json.loads(stdout.getvalue())
            self.assertEqual(code, 0)
            self.assertTrue(result["created"])
            self.assertTrue(Path(result["workspace"]).is_dir())


if __name__ == "__main__":
    unittest.main()
