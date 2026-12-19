import hashlib
import json
import mmap
import os
import shutil
import subprocess
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from vntts_artifacts.audio import write_pcm16_wav
from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.hashing import text_sha256
from vntts_artifacts.story_index import write_story_index_document
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    expected_voice_generation_queue_id,
    write_voice_generation_queue,
)

import vntts.authoring.bulk_generation as bulk_generation_module
import vntts.authoring.generation_manifest as generation_manifest_module
import vntts.authoring.generation_review as review_module
import vntts.authoring.workbench as workbench_module
import vntts.authoring.workspace_authority as workspace_authority_module
import vntts.authoring.workspace_creation as workspace_creation_module
import vntts.authoring.workspace_inspection as workspace_inspection_module
import vntts.authoring.workspace_outcome_merge as workspace_outcome_merge_module
import vntts.authoring.workspace_state as workspace_state_module
from tests.authoring_fixtures import (
    create_carry_source_workspace,
    create_failed_reference_workspace,
    create_outcome_merge_repair,
    create_test_workspace,
    current_carry_fields,
    tree_hashes,
    write_authority,
    write_carry_target_manifest,
    write_legacy_fixture,
)
from tests.generation_state_fixtures import (
    corrupt_generation_item,
    replace_generation_state,
)
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.failure_repair import FailureRepairPolicy
from vntts.authoring.generation_failures import generation_failure_repair_plan
from vntts.authoring.legacy_import import import_legacy_job
from vntts.authoring.missing_voice_policy import NARRATOR_ROLES, MissingVoicePolicy
from vntts.authoring.queue_extension import publish_additive_generation_queue
from vntts.authoring.reconciliation_merge import merge_reconciled_terminal_outcomes
from vntts.authoring.reference_selection import select_voice_reference
from vntts.authoring.workbench import (
    AuthoringRuntimeStatus,
    AuthoringWorkbenchError,
    create_resume_workspace,
    discover_imports,
    discover_workspaces,
    generation_command,
    generation_control_bindings,
    immutable_history_timestamps,
    inspect_collection_selection,
    inspect_generation_readiness,
    inspect_workspace,
    list_review_items,
    merge_workspace_outcomes,
    prepare_review_audio,
    review_selected_item,
    review_workspace_item,
)
from vntts.directory_publication import AtomicPublicationError
from vntts.process_status import process_is_alive


def downgrade_workspace_run_config_to_legacy(directory):
    directory = Path(directory)
    workspace_path = directory / "workspace.json"
    workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
    run_config = workspace["run_config"]
    run_config.pop("missing_voice_policy")
    run_config.pop("failure_repair_policy")
    fingerprint = workbench_module._workspace_config_fingerprint(
        workspace["source"]["import_id"],
        workspace.get("story_index"),
        workspace.get("voice_manifest"),
        workspace["narrator_character"],
        run_config,
        workspace.get("carry_forward"),
    )
    workspace["config_fingerprint"] = fingerprint
    workspace["workspace_id"] = (
        f"resume-{workspace['source']['import_id'].removeprefix('legacy-')}-"
        f"{fingerprint[:16]}"
    )
    workspace_path.write_text(json.dumps(workspace, sort_keys=True), encoding="utf-8")
    legacy_directory = directory.with_name(workspace["workspace_id"])
    directory.rename(legacy_directory)
    return legacy_directory


def write_terminal_merge_reconciliation(root, base, source, queue_id):
    queue = VoiceGenerationQueue.load(base.directory / "queue.jsonl")
    queue_item = next(item for item in queue.items if item.queue_id == queue_id)
    base_state_path = base.directory / "generated-audio/generation-state.sqlite3"
    source_state_path = source.directory / "generated-audio/generation-state.sqlite3"
    base_state = generation_database.read_state(base_state_path)
    source_state = generation_database.read_state(source_state_path)
    source_item = source_state["items"][queue_id]

    def workspace_record(created, *, terminal, actions):
        document = json.loads(
            (created.directory / "workspace.json").read_text(encoding="utf-8")
        )
        state_path = created.directory / "generated-audio/generation-state.sqlite3"
        return {
            "workspace": str(created.directory),
            "workspace_id": document["workspace_id"],
            "config_fingerprint": document["config_fingerprint"],
            "queue_sha256": sha256_file(created.directory / "queue.jsonl"),
            "state_sha256": sha256_file(state_path),
            "runtime_status": inspect_workspace(created.directory).runtime_status.value,
            "active": False,
            "report_scope": "complete_primary_workspace",
            "reported_queue_item_count": 1,
            "authoritative_counts": {
                "eligible": 1,
                "pending": 0,
                "generated": 0,
                "approved": 1 if terminal == "approved" else 0,
                "rejected": 1 if terminal == "rejected" else 0,
                "live_fallback": 0,
                "failed": 0 if terminal else 1,
                "missing_voice": 0,
            },
            "terminal_counts": ({terminal: 1} if terminal else {}),
            "action_counts": actions,
        }

    source_authority = (
        "approved"
        if (source_item["status"], source_item["review_status"])
        == ("approved", "approved")
        else "rejected"
    )
    action = {
        "action": "terminal_merge_required",
        "workspace_id": base.directory.name,
        "queue_id": queue_id,
        "line_id": queue_item.line_id,
        "text_sha256": queue_item.text_sha256,
        "speaker": queue_item.speaker,
        "voice_character": queue_item.voice_character,
        "status": base_state["items"][queue_id]["status"],
        "review_status": base_state["items"][queue_id].get("review_status"),
        "reason": "exact terminal outcome is available in a secondary workspace",
        "terminal_source": {
            "workspace_id": source.directory.name,
            "authority": source_authority,
            "state_item_sha256": canonical_document_sha256(source_item),
        },
    }
    body = {
        "schema": "vntts.authoring-authority-reconciliation",
        "schema_version": 2,
        "policy": {
            "authority_scope": "workspace-local",
            "cross_workspace_merge": "explicit terminal evidence only",
            "approval_inference": "forbidden",
            "mutation": "read-only",
        },
        "authoring_root": str(root.resolve()),
        "primary_workspace_id": base.directory.name,
        "summary": {
            "workspace_count": 2,
            "bundle_count": 0,
            "quality_review_count": 0,
            "nonterminal_action_count": 1,
            "action_counts": {"terminal_merge_required": 1},
            "terminal_conflict_count": 0,
        },
        "workspaces": sorted(
            (
                workspace_record(
                    base, terminal=None, actions={"terminal_merge_required": 1}
                ),
                workspace_record(source, terminal=source_authority, actions={}),
            ),
            key=lambda value: value["workspace_id"],
        ),
        "review_bundles": [],
        "quality_reviews": [],
        "actions": [action],
        "terminal_conflicts": [],
    }
    document = {**body, "report_id": canonical_document_sha256(body)}
    path = root / "reconciliation.json"
    path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
    return path, document


class AuthoringWorkbenchTest(unittest.TestCase):
    def test_workspace_final_read_errors_preserve_domain_cause_and_sources(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, workspace = create_test_workspace(root)
            workspace_path = workspace.directory / "workspace.json"
            state_path = (
                workspace.directory / "generated-audio/generation-state.sqlite3"
            )
            before = tree_hashes(root)
            for module, read, hook, target in (
                (
                    workspace_authority_module,
                    workspace_authority_module.load_workspace_authority,
                    "_load_workspace",
                    workspace_path,
                ),
                (workspace_inspection_module, inspect_workspace, None, state_path),
                (workspace_inspection_module, inspect_workspace, None, workspace_path),
                (
                    workspace_inspection_module,
                    workspace_inspection_module.load_review_items_snapshot,
                    "_list_review_items_from_read",
                    state_path,
                ),
            ):
                with self.subTest(read=read.__name__, target=target.name):
                    failure = PermissionError("Workspace authority recheck was blocked")
                    checksum_owner = (
                        generation_database if target == state_path else module
                    )
                    checksum = checksum_owner.sha256_file
                    final_read = hook is None
                    original = getattr(module, hook) if hook is not None else None

                    def unavailable(path):
                        if final_read and Path(path) == target:
                            raise failure
                        return checksum(path)

                    def block_after_read(*args, **kwargs):
                        nonlocal final_read
                        result = original(*args, **kwargs)
                        final_read = True
                        return result

                    with (
                        patch.object(
                            checksum_owner, "sha256_file", side_effect=unavailable
                        ),
                        patch.object(module, hook, side_effect=block_after_read)
                        if hook is not None
                        else nullcontext(),
                        self.assertRaises(AuthoringWorkbenchError) as caught,
                    ):
                        read(workspace.directory)

                    self.assertIs(caught.exception.__cause__, failure)
                    self.assertEqual(tree_hashes(root), before)

    def test_workspace_final_state_validation_error_stays_a_workbench_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, workspace = create_test_workspace(root)
            failure = ValueError("Workspace generation state became invalid")
            with (
                patch.object(
                    workspace_authority_module,
                    "_load_workspace_validation_state",
                    return_value=({}, "a" * 64, None),
                ),
                patch.object(
                    generation_database, "snapshot_sha256", side_effect=failure
                ),
                self.assertRaises(AuthoringWorkbenchError) as caught,
            ):
                workspace_authority_module.load_workspace_authority(workspace.directory)

            self.assertIs(caught.exception.__cause__, failure)

    def test_stable_workspace_final_read_error_uses_the_callers_error_type(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, workspace = create_test_workspace(root)
            document = json.loads(
                (workspace.directory / "workspace.json").read_text(encoding="utf-8")
            )
            before = tree_hashes(root)
            failure = PermissionError("Stable workspace state recheck was blocked")
            for error_type in (ValueError, AuthoringWorkbenchError):
                with (
                    self.subTest(error_type=error_type.__name__),
                    patch.object(
                        generation_database, "sha256_file", side_effect=failure
                    ),
                    self.assertRaises(error_type) as caught,
                ):
                    workspace_state_module.load_stable_workspace_generation_state(
                        workspace.directory,
                        document,
                        "unreadable",
                        error_type=error_type,
                    )

                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(tree_hashes(root), before)

    def test_workspace_state_rejects_non_object_generation_state(self):
        with TemporaryDirectory() as directory:
            _fixture, _imported, workspace = create_test_workspace(Path(directory))
            document = json.loads(
                (workspace.directory / "workspace.json").read_text(encoding="utf-8")
            )
            state_path = (
                workspace.directory / "generated-audio/generation-state.sqlite3"
            )
            state_path.write_text("[]", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "state is invalid"):
                workspace_state_module.load_stable_workspace_generation_state(
                    workspace.directory, document, "non-object"
                )

    def test_bounded_workspace_read_validates_generation_state_once(self):
        with TemporaryDirectory() as directory:
            _fixture, _imported, workspace = create_test_workspace(Path(directory))
            document = json.loads(
                (workspace.directory / "workspace.json").read_text(encoding="utf-8")
            )
            state_path = (
                workspace.directory / "generated-audio/generation-state.sqlite3"
            )
            state = generation_database.read_state(state_path)
            state["active"] = None
            replace_generation_state(state_path, state)
            for partial in state_path.parent.rglob("*.partial.wav"):
                partial.unlink()
            validate = workspace_state_module.validate_generation_state_snapshot
            with patch.object(
                workspace_state_module,
                "validate_generation_state_snapshot",
                wraps=validate,
            ) as validation:
                with workspace_state_module.shared_workspace_state_reads():
                    workspace_state_module.load_stable_workspace_generation_state(
                        workspace.directory, document, "first"
                    )
                    workspace_state_module.load_stable_workspace_generation_state(
                        workspace.directory, document, "second"
                    )

            validation.assert_called_once()

    def test_review_projection_state_validation_grows_linearly(self):
        visits_by_size = {}
        for item_count in (1, 8):
            with self.subTest(item_count=item_count), TemporaryDirectory() as directory:
                _, _, source = create_carry_source_workspace(
                    Path(directory), item_count=item_count
                )
                visited = []
                state_items = workspace_inspection_module._inspection_state_items

                def count_validation(state):
                    items = state_items(state)
                    visited.append(len(items))
                    return items

                with patch.object(
                    workspace_inspection_module,
                    "_inspection_state_items",
                    side_effect=count_validation,
                ):
                    reviews = list_review_items(source.directory)
                self.assertEqual(len(reviews), item_count)
                self.assertEqual(
                    {review.queue_id for review in reviews},
                    {
                        item.queue_id
                        for item in VoiceGenerationQueue.load(
                            source.directory / "queue.jsonl"
                        ).items
                    },
                )
                visits_by_size[item_count] = sum(visited)
        self.assertGreater(visits_by_size[1], 0)
        self.assertLessEqual(visits_by_size[8], 8 * visits_by_size[1])

    def test_review_paths_recheck_parent_links_between_rows(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        _, _, workspace = create_carry_source_workspace(root, item_count=2)
        expected = list_review_items(workspace.directory)
        audio = workspace.directory / "generated-audio/audio"
        moved = root / "moved"
        metrics = workspace_inspection_module._review_technical_metrics

        def move_after_first_row(*args, **kwargs):
            result = metrics(*args, **kwargs)
            if not moved.exists():
                audio.rename(moved)
                symlink_or_skip(audio, moved, target_is_directory=True)
            return result

        with (
            patch.object(
                workspace_inspection_module,
                "_review_technical_metrics",
                move_after_first_row,
            ),
            self.assertRaisesRegex(
                AuthoringWorkbenchError, "Generated audio leaves its owning directory"
            ),
        ):
            list_review_items(workspace.directory)
        audio.unlink()
        moved.rename(audio)
        self.assertEqual(list_review_items(workspace.directory), expected)

    def test_batch_review_state_validation_grows_linearly(self):
        visits_by_size = {}
        for item_count in (1, 8):
            with self.subTest(item_count=item_count), TemporaryDirectory() as directory:
                root = Path(directory)
                _, _, source = create_carry_source_workspace(
                    root, item_count=item_count
                )
                queue_path = source.directory / "queue.jsonl"
                state_path = (
                    source.directory / "generated-audio/generation-state.sqlite3"
                )
                queue = VoiceGenerationQueue.load(queue_path)
                visited = []
                state_items = review_module._state_items

                def count_validation(state):
                    items = state_items(state)
                    visited.append(len(items))
                    return items

                with patch.object(
                    review_module, "_state_items", side_effect=count_validation
                ):
                    authorities = review_module.generation_review_authorities(
                        state_path, [item.queue_id for item in queue.items]
                    )
                    commits = review_module.review_generation_cohort(
                        state_path,
                        queue_path,
                        authorities,
                        "approved",
                        provenance={"test": "linear-batch-review"},
                    )
                self.assertEqual(len(commits), item_count)
                self.assertTrue(all(commit.status == "approved" for commit in commits))
                self.assertEqual(
                    inspect_workspace(source.directory).approved, item_count
                )
                visits_by_size[item_count] = sum(visited)
        self.assertLessEqual(visits_by_size[8], 8 * visits_by_size[1])

    def test_carry_forward_state_validation_grows_linearly(self):
        for item_count in (1, 8):
            with self.subTest(item_count=item_count), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture, imported, source = create_carry_source_workspace(
                    root, item_count=item_count
                )
                queue = VoiceGenerationQueue.load(source.directory / "queue.jsonl")
                for item in queue.items:
                    review_workspace_item(source.directory, item.queue_id, "approved")
                source_directory = downgrade_workspace_run_config_to_legacy(
                    source.directory
                )
                source_hash = sha256_file(
                    source_directory / "generated-audio/generation-state.sqlite3"
                )
                visited = []
                validate_items = workspace_creation_module._is_generation_state_items

                def count_validation(value):
                    if isinstance(value, dict):
                        visited.append(len(value))
                    return validate_items(value)

                with patch.object(
                    workspace_creation_module,
                    "_is_generation_state_items",
                    side_effect=count_validation,
                ):
                    carried = create_resume_workspace(
                        imported,
                        root / "workspaces",
                        story_index=fixture["job"]["story_index"],
                        voice_manifest=write_carry_target_manifest(root),
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Paper Heron",
                        carry_forward_from=source_directory,
                        carry_forward_characters=("Rhiannon",),
                    )
                state = generation_database.read_state(
                    carried.directory / "generated-audio/generation-state.sqlite3"
                )
                self.assertEqual(len(state["items"]), item_count)
                self.assertTrue(
                    all(
                        item["status"] == "approved"
                        and item["carry_forward"]["mode"] == "review-only"
                        for item in state["items"].values()
                    )
                )
                self.assertLessEqual(sum(visited), 2 * item_count)
                self.assertEqual(
                    source_hash,
                    sha256_file(
                        source_directory / "generated-audio/generation-state.sqlite3"
                    ),
                )

    def test_carry_forward_rejects_another_seed_items_wav_path(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(
                root, item_count=2
            )
            queue = VoiceGenerationQueue.load(source.directory / "queue.jsonl")
            first, second = queue.items
            state_path = source.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            first_result = state["items"][first.queue_id]
            first_result["path"] = state["items"][second.queue_id]["path"]
            audio = source.directory / "generated-audio" / first_result["path"]
            first_result.update(current_carry_fields(source.directory, first, audio))
            replace_generation_state(state_path, state)
            source_directory = downgrade_workspace_run_config_to_legacy(
                source.directory
            )
            existing = set((root / "workspaces").iterdir())
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, f"WAV path collides with {second.queue_id!r}"
            ):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=write_carry_target_manifest(root),
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source_directory,
                    carry_forward_characters=("Rhiannon",),
                )
            self.assertEqual(existing, set((root / "workspaces").iterdir()))

    def test_carry_forward_projection_loads_generation_state_once(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            source_directory = downgrade_workspace_run_config_to_legacy(
                source.directory
            )
            carried = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=write_carry_target_manifest(root),
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Paper Heron",
                carry_forward_from=source_directory,
                carry_forward_characters=("Rhiannon",),
            )
            load_state = workspace_inspection_module.load_generation_state_from_snapshot
            with (
                patch.object(
                    workspace_inspection_module,
                    "load_generation_state_from_snapshot",
                    wraps=load_state,
                ) as loading,
                patch.object(
                    generation_manifest_module,
                    "validate_voice_manifest",
                    wraps=generation_manifest_module.validate_voice_manifest,
                ) as manifest,
            ):
                projection = workbench_module.load_workbench_projection_data(
                    carried.directory
                )
            loading.assert_called_once()
            manifest.assert_called_once()
            self.assertTrue(projection.voices)

    def test_source_controls_changed_after_carry_cannot_be_published(self):
        for relative in ("workspace.json", "queue.jsonl", "inputs/voice/rhiannon.wav"):
            with self.subTest(relative=relative), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture, imported, source = create_carry_source_workspace(root)
                review_workspace_item(source.directory, fixture["queue_id"], "approved")
                source_directory = downgrade_workspace_run_config_to_legacy(
                    source.directory
                )
                original = workspace_creation_module._publish_carry_forward_staging
                existing = set((root / "workspaces").iterdir())
                load_target = workspace_creation_module._load_resume_seed
                seeds = []

                def capture_seed(*args, **kwargs):
                    seed = load_target(*args, **kwargs)
                    path = args[0] / "generated-audio/generation-state.sqlite3"
                    seeds.append((seed.state, generation_database.read_state(path)))
                    return seed

                def replace_input(*args, **kwargs):
                    original(*args, **kwargs)
                    (source_directory / relative).write_bytes(b"changed")

                with (
                    patch.object(
                        workspace_creation_module,
                        "_load_resume_seed",
                        side_effect=capture_seed,
                    ),
                    patch.object(
                        workspace_creation_module,
                        "_publish_carry_forward_staging",
                        side_effect=replace_input,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "carry-forward .* changed"
                    ),
                ):
                    create_resume_workspace(
                        imported,
                        root / "workspaces",
                        story_index=fixture["job"]["story_index"],
                        voice_manifest=write_carry_target_manifest(root),
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Paper Heron",
                        carry_forward_from=source_directory,
                        carry_forward_characters=("Rhiannon",),
                    )
                self.assertEqual(existing, set((root / "workspaces").iterdir()))
                ((seed, before),) = seeds
                self.assertEqual(seed, before)

    def test_workspace_binds_selected_reference_extension_to_copied_wavs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, _workspace = create_test_workspace(root)
            manifest = Path(fixture["job"]["voice_manifest"])
            for index, name in enumerate(("rhiannon.wav", "rhiannon-2.wav"), start=1):
                samples = (
                    np.sin(np.linspace(0, np.pi * 2 * index * 220, 32_000)).astype(
                        np.float32
                    )
                    * 0.2
                )
                write_pcm16_wav(manifest.parent / name, samples, 16_000)
            selected = manifest.with_name("selected-voice-manifest.json")
            select_voice_reference(manifest, "Rhiannon", 2, selected)

            created = create_resume_workspace(
                imported,
                root / "selected-workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=selected,
                backend="moss-tts",
                model="model",
                generation_profile="stable",
                narrator_character="Rhiannon",
            )
            (manifest.parent / "rhiannon-2.wav").write_bytes(b"mutated")
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "selection candidate changed"
            ):
                create_resume_workspace(
                    imported,
                    root / "tampered-workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=selected,
                    backend="moss-tts",
                    model="model",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                )

        self.assertTrue(created.directory.name.startswith("resume-"))

    def create_workspace(self, root):
        return create_test_workspace(root)

    def test_exact_unknown_label_uses_configured_narrator_reference(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            workspace = json.loads(
                (created.directory / "workspace.json").read_text(encoding="utf-8")
            )
            manifest = created.directory / "inputs/voice/manifest.json"
            unknown_label = SimpleNamespace(
                queue_id="unknown-label",
                speaker="???",
                voice_character="Rhiannon",
            )
            named_unknown = SimpleNamespace(
                queue_id="named-unknown",
                speaker="Selone",
                voice_character="Selone",
            )

            missing, reasons = workspace_inspection_module._voice_readiness(
                workspace,
                (unknown_label, named_unknown),
                set(),
                manifest,
            )

        self.assertEqual(missing, {"named-unknown"})
        self.assertTrue(any("1 queued line" in reason for reason in reasons))

    def test_resume_workspace_is_separate_hash_bound_and_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, first = self.create_workspace(root)
            imported_hashes = tree_hashes(imported)
            second = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
            )
            workspace = json.loads(
                (first.directory / "workspace.json").read_text(encoding="utf-8")
            )
            imported_hashes_after = tree_hashes(imported)
            workspace_queue_hash = sha256_file(first.directory / "queue.jsonl")
            fixture_queue_hash = sha256_file(fixture["queue"])

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.directory, second.directory)
        self.assertNotEqual(first.directory, imported)
        self.assertEqual(workspace["source"]["import_id"], imported.name)
        self.assertEqual(imported_hashes, imported_hashes_after)
        self.assertEqual(workspace_queue_hash, fixture_queue_hash)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_base_queue_snapshot_refuses_fifo_cleans_up_and_recovers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            fixture = write_legacy_fixture(root / "legacy")
            state = generation_database.read_state(fixture["state"])
            state["active"] = None
            replace_generation_state(fixture["state"], state)
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            added = dict(VoiceGenerationQueue.load(fixture["queue"]).items[0].document)
            line_id = "reverse1999:315401:8"
            added.update(
                line_id=line_id,
                queue_id=expected_voice_generation_queue_id(
                    line_id, added["text_sha256"]
                ),
                sequence=8,
                story_order=1008,
            )
            addition = write_voice_generation_queue(
                root / "addition.jsonl",
                {"game": "Reverse: 1999", "language": "en"},
                [added],
            )
            combined = publish_additive_generation_queue(
                fixture["queue"], addition, root / "combined.jsonl"
            )
            before = tree_hashes(root)
            destination = root / "successors"
            original = workspace_creation_module.copy_regular_file
            refused = []

            def copy(source, target, **options):
                if Path(target).name != "seed-generation-queue.jsonl":
                    return original(source, target, **options)
                self.assertEqual(options, {})
                self.assertEqual(Path(source).parent, Path(target).parents[1])
                self.assertEqual(
                    Path(source).read_bytes(), (imported / "queue.jsonl").read_bytes()
                )
                gate: RegularFileGate = {"path": Path(source), "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original(source, target, **options)
                self.assertFalse(Path(target).exists())
                refused.append(caught.exception)
                raise caught.exception

            with (
                patch.object(workspace_creation_module, "copy_regular_file", copy),
                self.assertRaisesRegex(OSError, "regular file") as caught,
            ):
                create_resume_workspace(
                    imported, destination, generation_queue=combined
                )
            self.assertEqual(len(refused), 1)
            self.assertIs(caught.exception, refused[0])
            self.assertEqual(list(destination.iterdir()), [])
            self.assertEqual(tree_hashes(root), before)
            recovered = create_resume_workspace(
                imported, destination, generation_queue=combined
            )
            self.assertEqual(
                (
                    recovered.directory / "provenance/seed-generation-queue.jsonl"
                ).read_bytes(),
                (imported / "queue.jsonl").read_bytes(),
            )
            self.assertEqual(
                (recovered.directory / "inputs/generation-queue.jsonl").read_bytes(),
                combined.read_bytes(),
            )
            self.assertEqual(
                (recovered.directory / "queue.jsonl").read_bytes(),
                combined.read_bytes(),
            )
            self.assertEqual(inspect_workspace(recovered.directory).queue_items, 2)
            self.assertFalse(
                create_resume_workspace(
                    imported, destination, generation_queue=combined
                ).created
            )

    def test_resume_workspace_accepts_only_a_bound_additive_queue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            source_state = generation_database.read_state(fixture["state"])
            source_state["active"] = None
            replace_generation_state(fixture["state"], source_state)
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            text = "A newly classified partial source cue."
            text_hash = text_sha256(text)
            added = {
                "record_type": "generation_item",
                "queue_id": expected_voice_generation_queue_id(
                    "reverse1999:315401:8", text_hash
                ),
                "line_id": "reverse1999:315401:8",
                "text_sha256": text_hash,
                "text": text,
                "speaker": "Rhiannon",
                "voice_character": "Rhiannon",
                "action": "generate",
                "sequence": 8,
                "story_order": 1008,
                "source_audio_status": "available",
                "source_audio_reason": "resolved_local_media",
                "source_audio_completeness": "partial",
                "source_audio_completeness_reason": "duration-too-short",
            }
            extension = write_voice_generation_queue(
                root / "extension.jsonl",
                {"game": "Reverse: 1999", "language": "en"},
                [added],
            )
            combined = publish_additive_generation_queue(
                fixture["queue"], extension, root / "combined.jsonl"
            )
            first = create_resume_workspace(
                imported,
                root / "extended-workspaces",
                generation_queue=combined,
            )
            repeated = create_resume_workspace(
                imported,
                root / "extended-workspaces",
                generation_queue=combined,
            )
            inspected = inspect_workspace(first.directory)
            queue = VoiceGenerationQueue.load(first.directory / "queue.jsonl")
            state = generation_database.read_state(
                first.directory / "generated-audio/generation-state.sqlite3"
            )
            workspace = json.loads(
                (first.directory / "workspace.json").read_text(encoding="utf-8")
            )
            combined_sha256 = sha256_file(combined)

        self.assertTrue(first.created)
        self.assertFalse(repeated.created)
        self.assertEqual(first.directory, repeated.directory)
        self.assertEqual(len(queue.items), 2)
        self.assertEqual(state["queue_sha256"], combined_sha256)
        self.assertNotIn(added["queue_id"], state["items"])
        self.assertEqual(workspace["queue_extension"]["added_item_count"], 1)
        self.assertEqual(inspected.directory, first.directory)
        self.assertEqual(inspected.queue_items, 2)

    def test_workspace_binds_mixed_audio_event_spoken_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            source_state = generation_database.read_state(fixture["state"])
            source_state["active"] = None
            replace_generation_state(fixture["state"], source_state)
            (root / "legacy/rhiannon.wav").write_bytes(b"voice-reference")
            Path(fixture["job"]["voice_manifest"]).write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": "rhiannon.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            text = "I can't believe she'd ... *sigh*"
            text_hash = text_sha256(text)
            queue_id = expected_voice_generation_queue_id(
                "reverse1999:315401:8", text_hash
            )
            extension = write_voice_generation_queue(
                root / "projection-extension.jsonl",
                {"game": "Reverse: 1999", "language": "en"},
                [
                    {
                        "record_type": "generation_item",
                        "queue_id": queue_id,
                        "line_id": "reverse1999:315401:8",
                        "text_sha256": text_hash,
                        "text": text,
                        "speaker": "Narrator",
                        "voice_character": "Narrator",
                        "action": "generate",
                        "sequence": 8,
                        "story_order": 1008,
                        "source_audio_status": "available",
                        "source_audio_reason": "resolved_local_media",
                        "source_audio_completeness": "partial",
                        "source_audio_completeness_reason": "duration-too-short",
                    }
                ],
            )
            combined = publish_additive_generation_queue(
                fixture["queue"], extension, root / "combined.jsonl"
            )
            projection = create_resume_workspace(
                imported,
                root / "projection-workspaces",
                generation_queue=combined,
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                audio_event_spoken_projection_queue_ids=(queue_id,),
            )

            readiness = inspect_generation_readiness(projection.directory)
            command = generation_command(projection.directory)
            workspace = json.loads(
                (projection.directory / "workspace.json").read_text(encoding="utf-8")
            )

        self.assertEqual(readiness.selected, 1)
        self.assertEqual(readiness.ready, 1)
        self.assertEqual(readiness.queue_ids, (queue_id,))
        self.assertEqual(
            workspace["run_config"]["audio_event_spoken_projection_queue_ids"],
            [queue_id],
        )
        self.assertEqual(command.count("--audio-event-spoken-projection"), 1)
        self.assertIn(queue_id, command)

    def test_workspace_rejects_spoken_projection_for_ordinary_dialogue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, _seed = create_test_workspace(root)

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "requires mixed speech"
            ):
                create_resume_workspace(
                    imported,
                    root / "projection-workspaces",
                    audio_event_spoken_projection_queue_ids=(fixture["queue_id"],),
                )

    def test_carry_forward_preserves_exact_seed_review_and_is_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(
                root, item_count=2
            )
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            source_directory = downgrade_workspace_run_config_to_legacy(
                source.directory
            )
            source_state = source_directory / "generated-audio/generation-state.sqlite3"
            source_state_sha256 = sha256_file(source_state)
            target_manifest = write_carry_target_manifest(root)

            with patch.object(
                workspace_creation_module,
                "write_generation_state",
                wraps=workspace_creation_module.write_generation_state,
            ) as write:
                carried = create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=target_manifest,
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source_directory,
                    carry_forward_characters=("Rhiannon",),
                )
            self.assertEqual(
                write.call_args.kwargs,
                {"changed_items": (fixture["queue_id"],), "controls_unchanged": True},
            )
            repeated = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=target_manifest,
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Paper Heron",
                carry_forward_from=source_directory,
                carry_forward_characters=("Rhiannon",),
            )
            state = generation_database.read_state(
                carried.directory / "generated-audio/generation-state.sqlite3"
            )
            seed = generation_database.read_state(fixture["state"])
            (other_id,) = seed["items"].keys() - {fixture["queue_id"]}
            self.assertEqual(state["items"][other_id], seed["items"][other_id])
            self.assertEqual(
                state.get("synthesis_controls"), seed.get("synthesis_controls")
            )
            workspace = json.loads(
                (carried.directory / "workspace.json").read_text(encoding="utf-8")
            )
            self.assertFalse(
                (carried.directory / "generated-audio/manifest.json").exists()
            )
            source_state_sha256_after = sha256_file(source_state)
            source_item = generation_database.read_state(source_state)["items"][
                fixture["queue_id"]
            ]

        result = state["items"][fixture["queue_id"]]
        self.assertTrue(carried.created)
        self.assertFalse(repeated.created)
        self.assertEqual(carried.directory, repeated.directory)
        self.assertNotEqual(carried.directory, source_directory)
        self.assertEqual(
            (result["status"], result["review_status"]), ("approved", "approved")
        )
        self.assertEqual(result["carry_forward"]["mode"], "review-only")
        self.assertEqual(
            result["carry_forward"]["source_item_sha256"],
            canonical_document_sha256(source_item),
        )
        self.assertEqual(
            workspace["carry_forward"]["items"],
            [{"queue_id": fixture["queue_id"], **result["carry_forward"]}],
        )
        self.assertEqual(workspace["carry_forward"]["characters"], ["Rhiannon"])
        self.assertEqual(workspace["narrator_character"], "Paper Heron")
        self.assertEqual(source_state_sha256_after, source_state_sha256)

    def test_workspace_authority_rejects_non_integer_schema_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            source_directory = downgrade_workspace_run_config_to_legacy(
                source.directory
            )
            carried = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=write_carry_target_manifest(root),
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Paper Heron",
                carry_forward_from=source_directory,
                carry_forward_characters=("Rhiannon",),
            )
            workspace_path = carried.directory / "workspace.json"
            original = json.loads(workspace_path.read_text(encoding="utf-8"))

            for version in (True, 1.0):
                forged = json.loads(json.dumps(original))
                forged["schema_version"] = version
                workspace_path.write_text(json.dumps(forged), encoding="utf-8")
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "Unsupported authoring workspace"
                ):
                    workspace_authority_module.load_workspace_authority(
                        carried.directory
                    )

                forged = json.loads(json.dumps(original))
                forged["carry_forward"]["schema_version"] = version
                fingerprint = workbench_module._workspace_config_fingerprint(
                    forged["source"]["import_id"],
                    forged.get("story_index"),
                    forged.get("voice_manifest"),
                    forged["narrator_character"],
                    forged["run_config"],
                    forged.get("carry_forward"),
                )
                forged["config_fingerprint"] = fingerprint
                forged["workspace_id"] = (
                    f"resume-{forged['source']['import_id'].removeprefix('legacy-')}-"
                    f"{fingerprint[:16]}"
                )
                forged_directory = carried.directory.with_name(forged["workspace_id"])
                carried.directory.rename(forged_directory)
                forged_path = forged_directory / "workspace.json"
                forged_path.write_text(json.dumps(forged), encoding="utf-8")
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "carry-forward provenance is malformed"
                ):
                    workspace_authority_module.load_workspace_authority(
                        forged_directory
                    )
                forged_directory.rename(carried.directory)
                workspace_path.write_text(json.dumps(original), encoding="utf-8")

    def test_resume_rejects_non_integer_legacy_import_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, _source = create_carry_source_workspace(root)
            import_path = imported / "import.json"
            original = json.loads(import_path.read_text(encoding="utf-8"))
            target_manifest = write_carry_target_manifest(root)
            for version in (True, 1.0, [], {}, None, "1"):
                malformed = {**original, "schema_version": version}
                import_path.write_text(json.dumps(malformed), encoding="utf-8")
                with (
                    self.subTest(version=version),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError,
                        "Only validated VNTTS legacy imports can resume",
                    ),
                ):
                    create_resume_workspace(
                        imported,
                        root / "resume-workspaces",
                        story_index=fixture["job"]["story_index"],
                        voice_manifest=target_manifest,
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Rhiannon",
                    )

    def test_direct_extension_state_uses_one_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "queue.jsonl").write_bytes(b"queue")
            state_path = root / "generated-audio" / "generation-state.sqlite3"
            state_path.parent.mkdir()
            replace_generation_state(
                state_path, {"queue_sha256": "a" * 64, "items": {}, "revision": "A"}
            )
            replacement = root / "replacement.json"
            replace_generation_state(
                replacement, {"queue_sha256": "a" * 64, "items": {}, "revision": "B"}
            )
            observed = []

            def replace_after_validation_starts(
                path, _queue, _digest, *, state_document=None, validate_files=True
            ):
                self.assertFalse(validate_files)
                observed.append(state_document)
                replacement.replace(path)
                return (
                    state_document
                    if state_document is not None
                    else generation_database.read_state(path)
                )

            with (
                patch.object(
                    workspace_authority_module,
                    "_load_bound_workspace_queue",
                    return_value=object(),
                ),
                patch.object(
                    workspace_authority_module,
                    "workspace_queue_sha256",
                    return_value="a" * 64,
                ),
                patch.object(
                    workspace_authority_module,
                    "load_generation_state_from_snapshot",
                    side_effect=replace_after_validation_starts,
                ),
                patch.object(
                    workspace_authority_module, "share_workspace_generation_state"
                ) as cache,
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "changed while it was loaded"
                ),
            ):
                workspace_authority_module._load_workspace_validation_state(
                    root, {"config_rebase": {}}
                )

            self.assertEqual(
                observed, [{"queue_sha256": "a" * 64, "items": {}, "revision": "A"}]
            )
            cache.assert_not_called()

    def test_review_rows_use_one_generation_state_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "queue.jsonl").write_text("queue", encoding="utf-8")
            workspace = {"queue": "queue.jsonl", "output": "generated-audio"}
            workspace_payload = json.dumps(workspace).encode("utf-8")
            (root / "workspace.json").write_bytes(workspace_payload)
            output = root / "generated-audio"
            output.mkdir()
            state_path = output / "generation-state.sqlite3"
            replace_generation_state(
                state_path, {"queue_sha256": "a" * 64, "items": {}, "revision": "A"}
            )
            original_bytes = state_path.read_bytes()
            original_copy = root / "original.json"
            original_copy.write_bytes(original_bytes)
            replacement = root / "replacement.json"
            replace_generation_state(
                replacement, {"queue_sha256": "a" * 64, "items": {}, "revision": "B"}
            )

            def swap_then_restore(path, _queue, _digest, *, state_document=None):
                replacement.replace(path)
                parsed = (
                    state_document
                    if state_document is not None
                    else generation_database.read_state(path)
                )
                original_copy.replace(path)
                return parsed

            with (
                patch.object(
                    workspace_inspection_module,
                    "_load_workspace_snapshot",
                    return_value=(
                        root,
                        workspace,
                        hashlib.sha256(workspace_payload).hexdigest(),
                        None,
                    ),
                ),
                patch.object(
                    workspace_inspection_module,
                    "_load_bound_workspace_queue",
                    return_value=object(),
                ),
                patch.object(
                    workspace_inspection_module,
                    "_load_bound_story_document",
                    return_value=object(),
                ),
                patch.object(
                    workspace_inspection_module,
                    "workspace_queue_sha256",
                    return_value=hashlib.sha256(b"queue").hexdigest(),
                ),
                patch.object(
                    workspace_inspection_module,
                    "load_generation_state_from_snapshot",
                    side_effect=swap_then_restore,
                ),
                patch.object(
                    workspace_inspection_module,
                    "_list_review_items_from_read",
                    return_value=(),
                ) as project,
            ):
                self.assertEqual(
                    workspace_inspection_module.list_review_items(root), ()
                )

            self.assertEqual(
                project.call_args.args[3],
                {"queue_sha256": "a" * 64, "items": {}, "revision": "A"},
            )
            self.assertEqual(
                project.call_args.args[4], hashlib.sha256(original_bytes).hexdigest()
            )

    def test_offline_pocket_fallback_carries_exact_failure_with_fresh_seed_space(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            moss_renderer = SyntheticRenderer(
                [
                    SynthesisCompletion.LIMITED,
                    SynthesisCompletion.LIMITED,
                    SynthesisCompletion.LIMITED,
                ],
                diagnostics_backend="moss-tts",
            )
            moss_renderer.name = "moss-tts"
            moss_renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source_output,
                moss_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=2,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_state_path = source_output / "generation-state.sqlite3"
            source_state_before = source_state_path.read_bytes()
            source_state = load_generation_state(source_state_path, queue_path)
            moss_attempts = source_state["items"][fixture["queue_id"]]["attempts"]
            policy = FailureRepairPolicy(
                offline_fallback_queue_ids=(fixture["queue_id"],)
            )
            with self.assertRaisesRegex(AuthoringWorkbenchError, "Pocket TTS default"):
                create_resume_workspace(
                    imported,
                    root / "unsafe-same-backend",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="another-moss-model",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                    failure_repair_policy=policy,
                    carry_forward_from=source.directory,
                )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "require a source workspace"
            ):
                create_resume_workspace(
                    imported,
                    root / "unsafe-no-source",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="pocket-tts",
                    model="pocket-tts",
                    generation_profile="default",
                    narrator_character="Rhiannon",
                    failure_repair_policy=policy,
                )

            fallback = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            carried = load_generation_state(
                fallback.directory / "generated-audio/generation-state.sqlite3",
                fallback.directory / "queue.jsonl",
            )
            fallback_state_path = (
                fallback.directory / "generated-audio/generation-state.sqlite3"
            )
            fallback_state_bytes = fallback_state_path.read_bytes()
            tampered = generation_database.read_snapshot(fallback_state_bytes)
            tampered["items"][fixture["queue_id"]]["last_error"] = "tampered"
            replace_generation_state(fallback_state_path, tampered)
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "carried failure changed"
            ):
                generation_command(fallback.directory, retries=0, seed=0)
            fallback_state_path.write_bytes(fallback_state_bytes)
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "single backend-owned unseeded attempt"
            ):
                generation_command(fallback.directory, retries=1, seed=0)
            command = generation_command(fallback.directory, retries=0, seed=0)
            renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="pocket-tts"
            )
            renderer.name = "pocket-tts"
            renderer.model_name = "pocket-tts"
            first_result = run_bulk_generation(
                fallback.directory / "queue.jsonl",
                fallback.directory / "generated-audio",
                renderer,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=policy,
            )
            after_first = load_generation_state(
                first_result.state, fallback.directory / "queue.jsonl"
            )
            second_renderer = SyntheticRenderer(diagnostics_backend="pocket-tts")
            second_renderer.name = "pocket-tts"
            second_renderer.model_name = "pocket-tts"
            with self.assertRaisesRegex(
                bulk_generation_module.BulkGenerationError,
                "single attempt is exhausted",
            ):
                run_bulk_generation(
                    fallback.directory / "queue.jsonl",
                    fallback.directory / "generated-audio",
                    second_renderer,
                    provider="pocket-tts",
                    model="pocket-tts",
                    generation_profile="default",
                    retries=0,
                    seed=0,
                    include_queue_ids=(fixture["queue_id"],),
                    failure_repair_policy=policy,
                )
            final = load_generation_state(
                first_result.state, fallback.directory / "queue.jsonl"
            )
            source_state_after = source_state_path.read_bytes()

        carried_item = carried["items"][fixture["queue_id"]]
        final_item = final["items"][fixture["queue_id"]]
        self.assertEqual(carried_item["carry_forward"]["mode"], "failed-outcome")
        self.assertEqual(carried_item["provider"], "moss-tts")
        self.assertEqual([request.seed for request in renderer.requests], [None])
        self.assertEqual(second_renderer.requests, [])
        self.assertEqual(after_first["items"][fixture["queue_id"]]["status"], "failed")
        self.assertEqual(final_item["attempts"], moss_attempts + 1)
        self.assertEqual(
            final_item["attempts_by_provider"],
            {"moss-tts": moss_attempts, "pocket-tts": 1},
        )
        self.assertEqual(final_item["provider"], "pocket-tts")
        self.assertEqual(final_item["seed"], 0)
        self.assertFalse(final_item["seed_applied"])
        self.assertEqual(
            final_item["failure_repair"]["source_failure"]["source_provider"],
            "moss-tts",
        )
        self.assertEqual(
            command[command.index("--offline-fallback-failed") + 1],
            fixture["queue_id"],
        )
        self.assertEqual(source_state_after, source_state_before)

    def test_automatic_unresolved_authority_unlocks_exact_early_pocket_fallback(self):
        from tests.bulk_generation_fixtures import (
            SyntheticRenderer,
            audio_samples,
        )
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            queue_path = source.directory / "queue.jsonl"
            output = source.directory / "generated-audio"
            source_state_path = output / "generation-state.sqlite3"
            source_state = load_generation_state(source_state_path, queue_path)
            initial_item = source_state["items"].pop(fixture["queue_id"])
            (output / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, source_state)
            tone = audio_samples()
            renderer = SyntheticRenderer(
                diagnostics_backend="moss-tts",
                pcm=np.concatenate((tone, np.zeros(16_000 * 2), tone)),
            )
            renderer.name = "moss-tts"
            renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                output,
                renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_item = load_generation_state(
                output / "generation-state.sqlite3", queue_path
            )["items"][fixture["queue_id"]]
            self.assertLess(source_item["attempts_by_provider"]["moss-tts"], 3)
            self.assertEqual(source_item["failure"]["kind"], "speech_silence")
            policy = FailureRepairPolicy(
                offline_fallback_queue_ids=(fixture["queue_id"],)
            )
            create_arguments = {
                "story_index": fixture["job"]["story_index"],
                "voice_manifest": fixture["job"]["voice_manifest"],
                "backend": "pocket-tts",
                "model": "pocket-tts",
                "generation_profile": "default",
                "narrator_character": "Rhiannon",
                "failure_repair_policy": policy,
                "carry_forward_from": source.directory,
            }
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "compatible typed backend failure"
            ):
                create_resume_workspace(
                    imported, root / "no-authority", **create_arguments
                )

            authority_path = write_authority(
                root / "decision.json",
                fixture["queue_id"],
                bulk_generation_module._canonical_sha256(source_item),
            )
            fallback = create_resume_workspace(
                imported,
                root / "fallback",
                offline_fallback_authorities=(authority_path,),
                **create_arguments,
            )
            workspace = json.loads(
                (fallback.directory / "workspace.json").read_text(encoding="utf-8")
            )
            carried = load_generation_state(
                fallback.directory / "generated-audio/generation-state.sqlite3",
                fallback.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]["carry_forward"]
            inspect_workspace(fallback.directory)
            pocket = SyntheticRenderer(diagnostics_backend="pocket-tts")
            pocket.name = "pocket-tts"
            pocket.model_name = "pocket-tts"
            run_bulk_generation(
                fallback.directory / "queue.jsonl",
                fallback.directory / "generated-audio",
                pocket,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=policy,
            )
            review_workspace_item(fallback.directory, fixture["queue_id"], "approved")
            source_state_before_merge = source_state_path.read_bytes()
            fallback_state_path = (
                fallback.directory / "generated-audio/generation-state.sqlite3"
            )
            fallback_state_before_merge = fallback_state_path.read_bytes()
            merged = merge_workspace_outcomes(
                source.directory, (fallback.directory,), root / "merged"
            )
            repeated = merge_workspace_outcomes(
                source.directory, (fallback.directory,), root / "merged"
            )
            merged_item = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            snapshot = (
                fallback.directory
                / workspace["carry_forward"]["offline_fallback_authorities"][0]["path"]
            )
            snapshot_bytes = snapshot.read_bytes()
            snapshot.write_text("{}", encoding="utf-8")
            with self.assertRaises(AuthoringWorkbenchError):
                inspect_workspace(fallback.directory)
            with self.assertRaises(AuthoringWorkbenchError):
                merge_workspace_outcomes(
                    source.directory,
                    (fallback.directory,),
                    root / "tampered-merge",
                )
            snapshot.write_bytes(snapshot_bytes)
            inspect_workspace(fallback.directory)
            source_unchanged = (
                source_state_path.read_bytes() == source_state_before_merge
            )
            fallback_unchanged = (
                fallback_state_path.read_bytes() == fallback_state_before_merge
            )

        self.assertEqual(workspace["carry_forward"]["schema_version"], 4)
        self.assertEqual(
            carried["source_unresolved_authority"]["queue_id"], fixture["queue_id"]
        )
        self.assertEqual(
            carried["source_unresolved_authority"]["source_item_sha256"],
            bulk_generation_module._canonical_sha256(source_item),
        )
        self.assertTrue(merged.created)
        self.assertFalse(repeated.created)
        self.assertEqual(merged_item["status"], "approved")
        self.assertEqual(merged_item["review_status"], "approved")
        self.assertTrue(source_unchanged)
        self.assertTrue(fallback_unchanged)

    def test_sentence_repair_carries_exact_current_failure_between_workspaces(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        text = "The first sentence is complete. The second sentence is also complete."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root, text=text)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            failed_renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            failed_renderer.name = "moss-tts"
            failed_renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source_output,
                failed_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_state_path = source_output / "generation-state.sqlite3"
            source_state_before = source_state_path.read_bytes()
            source_item = load_generation_state(source_state_path, queue_path)["items"][
                fixture["queue_id"]
            ]
            policy = FailureRepairPolicy(
                sentence_segment_queue_ids=(fixture["queue_id"],)
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "exact source backend"
            ):
                create_resume_workspace(
                    imported,
                    root / "mismatched",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="different model",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                    failure_repair_policy=policy,
                    carry_forward_from=source.directory,
                )

            repaired = create_resume_workspace(
                imported,
                root / "repairs",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            repaired_state_path = (
                repaired.directory / "generated-audio/generation-state.sqlite3"
            )
            carried_item = load_generation_state(
                repaired_state_path, repaired.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            command = generation_command(repaired.directory, retries=0, seed=0)
            success_renderer = SyntheticRenderer(diagnostics_backend="moss-tts")
            success_renderer.name = "moss-tts"
            success_renderer.model_name = "model with spaces"
            result = run_bulk_generation(
                repaired.directory / "queue.jsonl",
                repaired.directory / "generated-audio",
                success_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=policy,
            )
            final_item = load_generation_state(
                result.state, repaired.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(repaired.directory)
            source_state_after = source_state_path.read_bytes()

        self.assertEqual(carried_item["status"], "failed")
        self.assertEqual(carried_item["attempts"], source_item["attempts"])
        self.assertEqual(carried_item["carry_forward"]["mode"], "failed-outcome")
        self.assertEqual(final_item["status"], "generated")
        self.assertEqual(final_item["attempts"], source_item["attempts"] + 1)
        self.assertEqual(
            final_item["failure_repair"]["strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(final_item["carry_forward"], carried_item["carry_forward"])
        self.assertEqual(source_state_after, source_state_before)
        self.assertEqual(
            command[command.index("--sentence-segment-failed") + 1],
            fixture["queue_id"],
        )

    def test_sentence_repair_carries_typed_internal_silence_failure(self):
        from tests.bulk_generation_fixtures import (
            SyntheticRenderer,
            audio_samples,
        )
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )

        text = "The first warning is clear. The second warning is equally clear."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root, text=text)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )
            failed_renderer = SyntheticRenderer(
                diagnostics_backend="moss-tts", pcm=failed_pcm
            )
            failed_renderer.name = "moss-tts"
            failed_renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source_output,
                failed_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_state_path = source_output / "generation-state.sqlite3"
            source_state_before = source_state_path.read_bytes()
            source_item = load_generation_state(source_state_path, queue_path)["items"][
                fixture["queue_id"]
            ]
            policy = FailureRepairPolicy(
                sentence_segment_queue_ids=(fixture["queue_id"],)
            )

            repaired = create_resume_workspace(
                imported,
                root / "repairs",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            repaired_state = load_generation_state(
                repaired.directory / "generated-audio/generation-state.sqlite3",
                repaired.directory / "queue.jsonl",
            )
            summary = inspect_workspace(repaired.directory)
            source_state_after = source_state_path.read_bytes()

        self.assertEqual(source_item["failure"]["kind"], "speech_silence")
        self.assertEqual(
            repaired_state["items"][fixture["queue_id"]]["carry_forward"]["mode"],
            "failed-outcome",
        )
        self.assertEqual(summary.failed, 1)
        self.assertEqual(source_state_after, source_state_before)

    def test_inline_pause_repair_carries_exact_internal_silence_failure(self):
        from tests.bulk_generation_fixtures import (
            SyntheticRenderer,
            audio_samples,
        )
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )

        text = "All of that is remarkable. But, Aderyn is still waiting."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root, text=text)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            source_state_path = source_output / "generation-state.sqlite3"
            initial = load_generation_state(source_state_path, queue_path)
            initial_item = initial["items"].pop(fixture["queue_id"])
            (source_output / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, initial)
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )
            failed_renderer = SyntheticRenderer(
                diagnostics_backend="moss-tts", pcm=failed_pcm
            )
            failed_renderer.name = "moss-tts"
            failed_renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source_output,
                failed_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_state_before = source_state_path.read_bytes()
            source_item = load_generation_state(source_state_path, queue_path)["items"][
                fixture["queue_id"]
            ]
            policy = FailureRepairPolicy(
                inline_pause_queue_ids=(fixture["queue_id"],), inline_pause_ms=180
            )
            repaired = create_resume_workspace(
                imported,
                root / "repairs",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            carried = load_generation_state(
                repaired.directory / "generated-audio/generation-state.sqlite3",
                repaired.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            command = generation_command(repaired.directory, retries=0, seed=0)
            success_renderer = SyntheticRenderer(diagnostics_backend="moss-tts")
            success_renderer.name = "moss-tts"
            success_renderer.model_name = "model with spaces"
            result = run_bulk_generation(
                repaired.directory / "queue.jsonl",
                repaired.directory / "generated-audio",
                success_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=policy,
            )
            final_item = load_generation_state(
                result.state, repaired.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(repaired.directory)
            review_workspace_item(repaired.directory, fixture["queue_id"], "approved")
            merged = merge_workspace_outcomes(
                source.directory, (repaired.directory,), root / "merged-inline"
            )
            merged_item = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            inspect_workspace(merged.directory)
            source_state_after = source_state_path.read_bytes()

        self.assertEqual(source_item["failure"]["kind"], "speech_silence")
        self.assertEqual(carried["carry_forward"]["mode"], "failed-outcome")
        self.assertEqual(final_item["status"], "generated")
        self.assertEqual(final_item["attempts"], source_item["attempts"] + 1)
        self.assertEqual(
            final_item["failure_repair"]["strategy"], "inline_pause_marker"
        )
        self.assertEqual(final_item["carry_forward"], carried["carry_forward"])
        self.assertEqual(merged_item["status"], "approved")
        self.assertEqual(
            merged_item["failure_repair"]["strategy"], "inline_pause_marker"
        )
        self.assertEqual(
            merged_item["outcome_merge"]["source_workspace_id"],
            repaired.directory.name,
        )
        self.assertEqual(source_state_after, source_state_before)
        self.assertEqual(
            command[command.index("--inline-pause-failed") + 1],
            fixture["queue_id"],
        )

    def test_exhausted_inline_pause_failure_moves_to_one_typed_pocket_attempt(self):
        from tests.bulk_generation_fixtures import (
            SyntheticRenderer,
            audio_samples,
        )
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        text = "What happened? You're hurt."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root, text=text)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            source_state_path = source_output / "generation-state.sqlite3"
            initial = load_generation_state(source_state_path, queue_path)
            initial_item = initial["items"].pop(fixture["queue_id"])
            (source_output / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, initial)
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )

            def failed_renderer():
                renderer = SyntheticRenderer(
                    diagnostics_backend="moss-tts", pcm=failed_pcm
                )
                renderer.name = "moss-tts"
                renderer.model_name = "model with spaces"
                return renderer

            run_bulk_generation(
                queue_path,
                source_output,
                failed_renderer(),
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            inline_policy = FailureRepairPolicy(
                inline_pause_queue_ids=(fixture["queue_id"],), inline_pause_ms=180
            )
            repaired = create_resume_workspace(
                imported,
                root / "inline",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=inline_policy,
                carry_forward_from=source.directory,
            )
            for attempt in range(2):
                renderer = (
                    failed_renderer()
                    if attempt == 0
                    else SyntheticRenderer(
                        [SynthesisCompletion.LIMITED],
                        diagnostics_backend="moss-tts",
                    )
                )
                renderer.name = "moss-tts"
                renderer.model_name = "model with spaces"
                run_bulk_generation(
                    repaired.directory / "queue.jsonl",
                    repaired.directory / "generated-audio",
                    renderer,
                    provider="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    retries=0,
                    seed=0,
                    include_queue_ids=(fixture["queue_id"],),
                    failure_repair_policy=inline_policy,
                )
            repaired_state_path = (
                repaired.directory / "generated-audio/generation-state.sqlite3"
            )
            repaired_state_before = repaired_state_path.read_bytes()
            repaired_item = load_generation_state(
                repaired_state_path, repaired.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            plan = generation_failure_repair_plan(
                repaired_state_path, repaired.directory / "queue.jsonl"
            )
            fallback_policy = FailureRepairPolicy(
                offline_fallback_queue_ids=(fixture["queue_id"],)
            )
            with patch.object(
                generation_database,
                "snapshot_file",
                wraps=generation_database.snapshot_file,
            ) as snapshots:
                fallback = create_resume_workspace(
                    imported,
                    root / "fallback",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="pocket-tts",
                    model="pocket-tts",
                    generation_profile="default",
                    narrator_character="Rhiannon",
                    failure_repair_policy=fallback_policy,
                    carry_forward_from=repaired.directory,
                )
            self.assertEqual(
                [call.args[0] for call in snapshots.call_args_list].count(
                    repaired_state_path.resolve()
                ),
                1,
            )
            fallback_state_path = (
                fallback.directory / "generated-audio/generation-state.sqlite3"
            )
            carried_item = load_generation_state(
                fallback_state_path, fallback.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            fallback_state_before = fallback_state_path.read_bytes()
            tampered = generation_database.read_snapshot(fallback_state_before)
            tampered["items"][fixture["queue_id"]]["carry_forward"][
                "source_repair_strategy"
            ] = "sentence_boundary_segmentation"
            replace_generation_state(fallback_state_path, tampered)
            with self.assertRaisesRegex(
                AuthoringWorkbenchError,
                "carried failure source changed",
            ):
                inspect_workspace(fallback.directory)
            fallback_state_path.write_bytes(fallback_state_before)
            command = generation_command(fallback.directory, retries=0, seed=0)
            pocket = SyntheticRenderer(diagnostics_backend="pocket-tts")
            pocket.name = "pocket-tts"
            pocket.model_name = "pocket-tts"
            result = run_bulk_generation(
                fallback.directory / "queue.jsonl",
                fallback.directory / "generated-audio",
                pocket,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=fallback_policy,
            )
            final_item = load_generation_state(
                result.state, fallback.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(fallback.directory)
            final_state_before = result.state.read_bytes()
            for field, value in (
                ("source_repair_strategy", "edge_silence_trim"),
                ("source_provider_attempts", 2),
            ):
                tampered = generation_database.read_snapshot(final_state_before)
                tampered["items"][fixture["queue_id"]]["failure_repair"][
                    "source_failure"
                ][field] = value
                replace_generation_state(result.state, tampered)
                with self.assertRaisesRegex(
                    bulk_generation_module.BulkGenerationError,
                    "offline fallback source "
                    "(is inconsistent|attempts are not exhausted|repair is invalid)",
                ):
                    load_generation_state(
                        result.state, fallback.directory / "queue.jsonl"
                    )
                result.state.write_bytes(final_state_before)
            repaired_state_after = repaired_state_path.read_bytes()

        source_failure = carried_item["carry_forward"]
        self.assertEqual(repaired_item["status"], "failed")
        self.assertEqual(repaired_item["attempts"], 3)
        self.assertEqual(repaired_item["attempts_by_provider"], {"moss-tts": 3})
        self.assertEqual(plan["records"][0]["action"], "offline_fallback_backend")
        self.assertEqual(
            source_failure["source_failure_kind"], "missed_eos_audio_limit"
        )
        self.assertEqual(
            source_failure["source_repair_strategy"], "inline_pause_marker"
        )
        self.assertEqual(source_failure["source_provider_attempts"], 3)
        self.assertEqual([request.seed for request in pocket.requests], [None])
        self.assertEqual(final_item["status"], "generated")
        self.assertEqual(final_item["attempts"], 4)
        self.assertEqual(
            final_item["attempts_by_provider"],
            {"moss-tts": 3, "pocket-tts": 1},
        )
        self.assertEqual(
            final_item["failure_repair"]["source_failure"]["source_repair_strategy"],
            "inline_pause_marker",
        )
        self.assertFalse(final_item["seed_applied"])
        self.assertEqual(repaired_state_after, repaired_state_before)
        self.assertEqual(
            command[command.index("--offline-fallback-failed") + 1],
            fixture["queue_id"],
        )

    def test_exhausted_raw_inline_pause_failure_moves_to_pocket(self):
        from tests.bulk_generation_fixtures import (
            SyntheticRenderer,
            audio_samples,
        )
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )

        text = "What happened? You're hurt."
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root, text=text)
            queue_path = source.directory / "queue.jsonl"
            source_output = source.directory / "generated-audio"
            source_state_path = source_output / "generation-state.sqlite3"
            initial = load_generation_state(source_state_path, queue_path)
            initial_item = initial["items"].pop(fixture["queue_id"])
            (source_output / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, initial)
            tone = audio_samples()
            failed_pcm = np.concatenate(
                (tone, np.zeros(16_000 * 2, dtype=np.float32), tone)
            )

            def failed_renderer():
                renderer = SyntheticRenderer(
                    diagnostics_backend="moss-tts", pcm=failed_pcm
                )
                renderer.name = "moss-tts"
                renderer.model_name = "model with spaces"
                return renderer

            for attempt in range(3):
                run_bulk_generation(
                    queue_path,
                    source_output,
                    failed_renderer(),
                    provider="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    retries=0,
                    seed=0,
                    include_queue_ids=(fixture["queue_id"],),
                    regenerate_existing=attempt == 0,
                )
            source_state_before = source_state_path.read_bytes()
            source_item = load_generation_state(source_state_path, queue_path)["items"][
                fixture["queue_id"]
            ]
            plan = generation_failure_repair_plan(source_state_path, queue_path)
            fallback_policy = FailureRepairPolicy(
                offline_fallback_queue_ids=(fixture["queue_id"],)
            )
            fallback = create_resume_workspace(
                imported,
                root / "fallback",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                narrator_character="Rhiannon",
                failure_repair_policy=fallback_policy,
                carry_forward_from=source.directory,
            )
            carried_item = load_generation_state(
                fallback.directory / "generated-audio/generation-state.sqlite3",
                fallback.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            pocket = SyntheticRenderer(diagnostics_backend="pocket-tts")
            pocket.name = "pocket-tts"
            pocket.model_name = "pocket-tts"
            generated = run_bulk_generation(
                fallback.directory / "queue.jsonl",
                fallback.directory / "generated-audio",
                pocket,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=fallback_policy,
            )
            final_item = load_generation_state(
                generated.state, fallback.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(fallback.directory)
            source_state_after = source_state_path.read_bytes()

        self.assertEqual(source_item["attempts_by_provider"], {"moss-tts": 3})
        self.assertNotIn("failure_repair", source_item)
        self.assertEqual(plan["records"][0]["action"], "offline_fallback_backend")
        self.assertNotIn("source_repair_strategy", carried_item["carry_forward"])
        self.assertEqual(
            carried_item["carry_forward"]["source_failure_kind"], "speech_silence"
        )
        self.assertEqual([request.seed for request in pocket.requests], [None])
        self.assertEqual(final_item["status"], "generated")
        self.assertEqual(
            final_item["attempts_by_provider"],
            {"moss-tts": 3, "pocket-tts": 1},
        )
        self.assertEqual(source_state_after, source_state_before)

    def test_bounded_seed_repair_carries_provider_attempts_and_stops_at_three(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            queue_path = source.directory / "queue.jsonl"
            source_state_path = (
                source.directory / "generated-audio/generation-state.sqlite3"
            )
            initial = load_generation_state(source_state_path, queue_path)
            initial_item = initial["items"].pop(fixture["queue_id"])
            (source.directory / "generated-audio" / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, initial)
            failed_renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            failed_renderer.name = "moss-tts"
            failed_renderer.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source.directory / "generated-audio",
                failed_renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
            )
            source_state_before = source_state_path.read_bytes()
            policy = FailureRepairPolicy(
                bounded_seed_retry_queue_ids=(fixture["queue_id"],)
            )
            repaired = create_resume_workspace(
                imported,
                root / "repairs",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            carried = load_generation_state(
                repaired.directory / "generated-audio/generation-state.sqlite3",
                repaired.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            command = generation_command(repaired.directory, retries=1, seed=0)
            renderer = SyntheticRenderer(
                [SynthesisCompletion.LIMITED, SynthesisCompletion.LIMITED],
                diagnostics_backend="moss-tts",
            )
            renderer.name = "moss-tts"
            renderer.model_name = "model with spaces"
            result = run_bulk_generation(
                repaired.directory / "queue.jsonl",
                repaired.directory / "generated-audio",
                renderer,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=1,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=policy,
            )
            final = load_generation_state(
                result.state, repaired.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(repaired.directory)
            fallback_policy = FailureRepairPolicy(
                offline_fallback_queue_ids=(fixture["queue_id"],)
            )
            fallback = create_resume_workspace(
                imported,
                root / "fallback",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                narrator_character="Rhiannon",
                failure_repair_policy=fallback_policy,
                carry_forward_from=repaired.directory,
            )
            fallback_item = load_generation_state(
                fallback.directory / "generated-audio/generation-state.sqlite3",
                fallback.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            inspect_workspace(fallback.directory)
            repaired_state_path = (
                repaired.directory / "generated-audio/generation-state.sqlite3"
            )
            repaired_state_before = repaired_state_path.read_bytes()
            pocket = SyntheticRenderer(diagnostics_backend="pocket-tts")
            pocket.name = "pocket-tts"
            pocket.model_name = "pocket-tts"
            pocket_result = run_bulk_generation(
                fallback.directory / "queue.jsonl",
                fallback.directory / "generated-audio",
                pocket,
                provider="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=fallback_policy,
            )
            pocket_item = load_generation_state(
                pocket_result.state, fallback.directory / "queue.jsonl"
            )["items"][fixture["queue_id"]]
            inspect_workspace(fallback.directory)
            review_workspace_item(fallback.directory, fixture["queue_id"], "approved")
            merged = merge_workspace_outcomes(
                source.directory, (fallback.directory,), root / "merged"
            )
            merged_item = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            inspect_workspace(merged.directory)
            source_state_after = source_state_path.read_bytes()
            repaired_state_after = repaired_state_path.read_bytes()

        self.assertEqual(carried["carry_forward"]["source_provider_attempts"], 1)
        self.assertEqual([request.seed for request in renderer.requests], [1, 2])
        self.assertEqual(final["status"], "failed")
        self.assertEqual(final["attempts"], 3)
        self.assertEqual(final["attempts_by_provider"], {"moss-tts": 3})
        self.assertEqual(final["failure_repair"]["strategy"], "bounded_seed_retry")
        self.assertEqual(
            fallback_item["carry_forward"]["source_parent_carry_forward"],
            final["carry_forward"],
        )
        self.assertEqual([request.seed for request in pocket.requests], [None])
        self.assertEqual(pocket_item["status"], "generated")
        self.assertFalse(pocket_item["seed_applied"])
        self.assertEqual(merged_item["status"], "approved")
        self.assertEqual(
            merged_item["outcome_merge"]["source_workspace_id"],
            fallback.directory.name,
        )
        self.assertEqual(repaired_state_after, repaired_state_before)
        self.assertEqual(source_state_after, source_state_before)
        self.assertEqual(
            command[command.index("--bounded-seed-failed") + 1],
            fixture["queue_id"],
        )

    def test_bounded_successor_preserves_prior_sentence_repair_strategy(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(
                root,
                text="The gate is already open. We should leave before dawn.",
            )
            queue_path = source.directory / "queue.jsonl"
            state_path = source.directory / "generated-audio/generation-state.sqlite3"
            state = load_generation_state(state_path, queue_path)
            old = state["items"].pop(fixture["queue_id"])
            (source.directory / "generated-audio" / old["path"]).unlink()
            replace_generation_state(state_path, state)
            initial = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            initial.name = "moss-tts"
            initial.model_name = "model with spaces"
            run_bulk_generation(
                queue_path,
                source.directory / "generated-audio",
                initial,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
            )
            sentence_policy = FailureRepairPolicy((fixture["queue_id"],))
            sentence = create_resume_workspace(
                imported,
                root / "sentence",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=sentence_policy,
                carry_forward_from=source.directory,
            )
            limited = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            limited.name = "moss-tts"
            limited.model_name = "model with spaces"
            run_bulk_generation(
                sentence.directory / "queue.jsonl",
                sentence.directory / "generated-audio",
                limited,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                failure_repair_policy=sentence_policy,
            )
            bounded_policy = FailureRepairPolicy(
                bounded_seed_retry_queue_ids=(fixture["queue_id"],)
            )
            bounded = create_resume_workspace(
                imported,
                root / "bounded",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=bounded_policy,
                carry_forward_from=sentence.directory,
            )
            carried = load_generation_state(
                bounded.directory / "generated-audio/generation-state.sqlite3",
                bounded.directory / "queue.jsonl",
            )["items"][fixture["queue_id"]]
            inspect_workspace(bounded.directory)

        self.assertEqual(
            carried["carry_forward"]["source_repair_strategy"],
            "sentence_boundary_segmentation",
        )
        self.assertEqual(
            bulk_generation_module._failure_repair_history(carried),
            ["sentence_boundary_segmentation"],
        )

    def test_outcome_merge_final_read_error_preserves_sources_and_cleans_up(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, repaired, _ = create_outcome_merge_repair(root)
            review_workspace_item(repaired.directory, fixture["queue_id"], "approved")
            sources_before = (
                tree_hashes(source.directory),
                tree_hashes(repaired.directory),
            )
            publisher = workspace_outcome_merge_module._publish_staged_outcome_merge
            failure = PermissionError("outcome merge authority is unreadable")

            def fail_final_hash(*args, **kwargs):
                with patch.object(
                    workspace_outcome_merge_module, "sha256_file", side_effect=failure
                ):
                    return publisher(*args, **kwargs)

            with (
                patch.object(
                    workspace_outcome_merge_module,
                    "_publish_staged_outcome_merge",
                    side_effect=fail_final_hash,
                ),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "outcome merge authority is unreadable"
                ) as caught,
            ):
                merge_workspace_outcomes(
                    source.directory, (repaired.directory,), root / "merged"
                )
            self.assertIs(caught.exception.__cause__, failure)
            self.assertEqual(
                (tree_hashes(source.directory), tree_hashes(repaired.directory)),
                sources_before,
            )
            self.assertEqual(list((root / "merged").iterdir()), [])
            self.assertFalse(list(root.rglob(".generation-lease.json")))

    def test_outcome_merge_copies_only_exact_reviewed_repair_and_is_idempotent(self):
        from vntts.authoring.bulk_generation import load_generation_state

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, repaired, source_state_before = (
                create_outcome_merge_repair(root)
            )
            source_state_path = (
                source.directory / "generated-audio/generation-state.sqlite3"
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "no reviewed repair outcomes"
            ):
                merge_workspace_outcomes(
                    source.directory, (repaired.directory,), root / "merged"
                )
            review_workspace_item(repaired.directory, fixture["queue_id"], "approved")
            repair_state_path = (
                repaired.directory / "generated-audio/generation-state.sqlite3"
            )
            repair_state_before = repair_state_path.read_bytes()
            merged = merge_workspace_outcomes(
                source.directory, (repaired.directory,), root / "merged"
            )
            repeated = merge_workspace_outcomes(
                source.directory, (repaired.directory,), root / "merged"
            )
            summary = inspect_workspace(merged.directory)
            merged_state = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )
            item = merged_state["items"][fixture["queue_id"]]
            self.assertFalse(
                (merged.directory / "generated-audio/manifest.json").exists()
            )
            workspace = json.loads(
                (merged.directory / "workspace.json").read_text(encoding="utf-8")
            )

            self.assertTrue(merged.created)
            self.assertFalse(repeated.created)
            self.assertEqual(summary.approved, 1)
            self.assertEqual(item["status"], "approved")
            self.assertEqual(item["review_status"], "approved")
            self.assertEqual(
                item["outcome_merge"]["source_workspace_id"],
                repaired.directory.name,
            )
            self.assertEqual(
                workspace["outcome_merge"]["items"][0]["queue_id"], fixture["queue_id"]
            )

            overlaid_state = json.loads(json.dumps(merged_state))
            overlaid_item = overlaid_state["items"][fixture["queue_id"]]
            overlaid_item["terminal_conflict_resolution"] = {
                "source_workspace_id": merged.directory.name,
                "source_state_sha256": "1" * 64,
                "source_item_sha256": workbench_module._canonical_sha256(item),
                "audio_sha256": item["file_sha256"],
                "status": "approved",
                "review_status": "approved",
                "selected_candidate_id": "2" * 64,
                "next_action": "apply_selected_approved_outcome",
            }
            with patch.object(
                workspace_authority_module,
                "load_generation_state",
                return_value=overlaid_state,
            ):
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "merged source item changed"
                ):
                    workspace_authority_module._validate_workspace_outcome_merge(
                        merged.directory, workspace
                    )
                stacked_workspace = json.loads(json.dumps(workspace))
                stacked_workspace["terminal_conflict_merge"] = {
                    "items": [{"queue_id": fixture["queue_id"]}]
                }
                workspace_authority_module._validate_workspace_outcome_merge(
                    merged.directory, stacked_workspace
                )

                fallback_state = json.loads(json.dumps(merged_state))
                fallback_item = fallback_state["items"][fixture["queue_id"]]
                fallback_item["live_fallback"] = {
                    "evidence": {"base_result": json.loads(json.dumps(item))}
                }
                fallback_item["updated_at"] = "2026-08-30T00:00:00+00:00"
                fallback_workspace = json.loads(json.dumps(workspace))
                fallback_workspace["reviewed_rejection_live_fallback"] = {
                    "items": [{"queue_id": fixture["queue_id"]}]
                }
                with patch.object(
                    workspace_authority_module,
                    "load_generation_state",
                    return_value=fallback_state,
                ):
                    workspace_authority_module._validate_workspace_outcome_merge(
                        merged.directory, fallback_workspace
                    )
                    fallback_state["items"][fixture["queue_id"]]["provider"] = (
                        "tampered"
                    )
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "fallback base changed"
                    ):
                        workspace_authority_module._validate_workspace_outcome_merge(
                            merged.directory, fallback_workspace
                        )
            self.assertEqual(source_state_path.read_bytes(), source_state_before)
            self.assertEqual(repair_state_path.read_bytes(), repair_state_before)

            tampered = generation_database.read_state(source_state_path)
            tampered["items"][fixture["queue_id"]]["last_error"] = "changed authority"
            replace_generation_state(source_state_path, tampered)
            with self.assertRaisesRegex(AuthoringWorkbenchError, "authority is stale"):
                merge_workspace_outcomes(
                    source.directory, (repaired.directory,), root / "different-root"
                )

    def test_outcome_merge_accepts_direct_reviewed_bounded_seed_repair(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            queue_id = fixture["queue_id"]
            source_state_path = (
                source.directory / "generated-audio/generation-state.sqlite3"
            )
            source_state = load_generation_state(
                source_state_path, source.directory / "queue.jsonl"
            )
            initial_item = source_state["items"].pop(queue_id)
            (source.directory / "generated-audio" / initial_item["path"]).unlink()
            replace_generation_state(source_state_path, source_state)
            failed = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            failed.name = "moss-tts"
            failed.model_name = "model with spaces"
            run_bulk_generation(
                source.directory / "queue.jsonl",
                source.directory / "generated-audio",
                failed,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(queue_id,),
                regenerate_existing=True,
            )
            policy = FailureRepairPolicy(bounded_seed_retry_queue_ids=(queue_id,))
            repaired = create_resume_workspace(
                imported,
                root / "repairs",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=policy,
                carry_forward_from=source.directory,
            )
            success = SyntheticRenderer(diagnostics_backend="moss-tts")
            success.name = "moss-tts"
            success.model_name = "model with spaces"
            run_bulk_generation(
                repaired.directory / "queue.jsonl",
                repaired.directory / "generated-audio",
                success,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(queue_id,),
                failure_repair_policy=policy,
            )
            review_workspace_item(repaired.directory, queue_id, "approved")

            merged = merge_workspace_outcomes(
                source.directory, (repaired.directory,), root / "merged"
            )
            item = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )["items"][queue_id]
            inspect_workspace(merged.directory)

        self.assertTrue(merged.created)
        self.assertEqual(item["status"], "approved")
        self.assertEqual(item["review_status"], "approved")
        self.assertEqual(item["failure_repair"]["strategy"], "bounded_seed_retry")
        self.assertEqual([request.seed for request in success.requests], [1])

    def test_reconciliation_merges_only_its_exact_terminal_source(self):
        from tests.bulk_generation_fixtures import SyntheticRenderer
        from vntts.authoring.bulk_generation import (
            load_generation_state,
            run_bulk_generation,
        )
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            base = create_resume_workspace(
                imported,
                root / "base-workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=write_carry_target_manifest(root),
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
            )
            failed = SyntheticRenderer(
                [SynthesisCompletion.LIMITED], diagnostics_backend="moss-tts"
            )
            failed.name = "moss-tts"
            failed.model_name = "model with spaces"
            run_bulk_generation(
                base.directory / "queue.jsonl",
                base.directory / "generated-audio",
                failed,
                provider="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=(fixture["queue_id"],),
                regenerate_existing=True,
            )
            source_before = (
                source.directory / "generated-audio/generation-state.sqlite3"
            ).read_bytes()
            base_before = (
                base.directory / "generated-audio/generation-state.sqlite3"
            ).read_bytes()
            report_path, report = write_terminal_merge_reconciliation(
                root, base, source, fixture["queue_id"]
            )

            live_lease = source.directory / "generated-audio/.generation-lease.json"
            live_lease.write_text(
                json.dumps(
                    {
                        "schema": "vntts.authoring-generation-lease",
                        "schema_version": 1,
                        "queue_sha256": sha256_file(source.directory / "queue.jsonl"),
                        "pid": os.getpid(),
                        "hostname": None,
                        "process_started_at": None,
                        "lease_id": "test-live-owner",
                        "started_at": "2026-08-27T00:00:00+00:00",
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(AuthoringWorkbenchError, "generation lease"):
                merge_reconciled_terminal_outcomes(
                    base.directory, report_path, root / "blocked-merged"
                )
            live_lease.unlink()

            original_rename = (
                workspace_outcome_merge_module._rename_directory_no_replace
            )

            def rename_while_source_is_locked(staging, destination):
                with self.assertRaisesRegex(
                    bulk_generation_module.BulkGenerationError,
                    "Another generation process is active",
                ):
                    with bulk_generation_module._GenerationLease(
                        source.directory / "generated-audio",
                        sha256_file(source.directory / "queue.jsonl"),
                        process_checker=process_is_alive,
                    ):
                        pass
                return original_rename(staging, destination)

            with patch.object(
                workspace_outcome_merge_module,
                "_rename_directory_no_replace",
                side_effect=rename_while_source_is_locked,
            ):
                merged = merge_reconciled_terminal_outcomes(
                    base.directory, report_path, root / "merged"
                )
            repeated = merge_reconciled_terminal_outcomes(
                base.directory, report_path, root / "merged"
            )
            merged_state = load_generation_state(
                merged.directory / "generated-audio/generation-state.sqlite3",
                merged.directory / "queue.jsonl",
            )
            merged_workspace = json.loads(
                (merged.directory / "workspace.json").read_text(encoding="utf-8")
            )

            self.assertTrue(merged.created)
            self.assertFalse(repeated.created)
            self.assertEqual(
                merged_state["items"][fixture["queue_id"]]["review_status"],
                "approved",
            )
            self.assertEqual(merged_workspace["outcome_merge"]["schema_version"], 2)
            self.assertEqual(
                merged_workspace["outcome_merge"]["source_reconciliation_id"],
                report["report_id"],
            )
            self.assertEqual(
                source_before,
                (
                    source.directory / "generated-audio/generation-state.sqlite3"
                ).read_bytes(),
            )
            self.assertEqual(
                base_before,
                (
                    base.directory / "generated-audio/generation-state.sqlite3"
                ).read_bytes(),
            )

            tampered = json.loads(report_path.read_text(encoding="utf-8"))
            tampered["actions"][0]["terminal_source"]["state_item_sha256"] = "f" * 64
            body = {key: value for key, value in tampered.items() if key != "report_id"}
            tampered["report_id"] = canonical_document_sha256(body)
            tampered_path = root / "tampered-reconciliation.json"
            tampered_path.write_text(
                json.dumps(tampered, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "terminal source is stale"
            ):
                merge_reconciled_terminal_outcomes(
                    base.directory, tampered_path, root / "tampered-merged"
                )

    def test_carry_forward_uses_the_same_narrator_reference_for_both_roles(self):
        with TemporaryDirectory() as directory:
            _, _, source = create_carry_source_workspace(Path(directory))
            workspace = json.loads((source.directory / "workspace.json").read_text())
            captured = {}
            controls_for = workspace_creation_module._workspace_generation_controls

            def capture(*args):
                captured.update(controls_for(*args))
                return captured

            with (
                patch(
                    "vntts.authoring.workspace_config.sha256_file", wraps=sha256_file
                ) as digest,
                patch.object(
                    generation_manifest_module,
                    "validate_voice_manifest",
                    wraps=generation_manifest_module.validate_voice_manifest,
                ) as validate,
                patch("vntts.voices.validate_voice_manifest", validate),
                patch.object(
                    workspace_creation_module,
                    "_workspace_generation_controls",
                    side_effect=capture,
                ),
                patch.object(
                    workspace_creation_module,
                    "canonical_document_sha256",
                    wraps=canonical_document_sha256,
                ) as fingerprint,
            ):
                workspace_creation_module._workspace_generation_provenance(
                    source.directory, workspace
                )
            validate.assert_called_once()
            snapshots = bulk_generation_module.snapshot_generation_control_files(
                captured
            )
            self.assertEqual(
                fingerprint.call_args.args[0]["controls"],
                [{"role": row["role"], "sha256": row["sha256"]} for row in snapshots],
            )
            controls = captured
            narrator = controls["narrator_selection:" + workspace["narrator_character"]]
            self.assertIn(
                narrator,
                [
                    value
                    for role, value in controls.items()
                    if role.startswith("voice_reference:")
                ],
            )
            self.assertEqual(
                [call.args[0] for call in digest.call_args_list].count(narrator[0]), 1
            )

    def test_carry_forward_copies_new_full_outcome_with_exact_controls(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            source_state_path = (
                source.directory / "generated-audio/generation-state.sqlite3"
            )
            source_state = generation_database.read_state(source_state_path)
            queue_item = VoiceGenerationQueue.load(
                source.directory / "queue.jsonl"
            ).items[0]
            item = source_state["items"][fixture["queue_id"]]
            audio = source.directory / "generated-audio" / item["path"]
            write_pcm16_wav(
                audio,
                np.sin(np.linspace(0, 6 * np.pi, 6_000, dtype=np.float32)) * 0.2,
                16_000,
            )
            item.update(current_carry_fields(source.directory, queue_item, audio))
            source_state["active"] = None
            replace_generation_state(source_state_path, source_state)
            source_audio = audio.read_bytes()
            target_manifest = write_carry_target_manifest(root)
            source_directory = downgrade_workspace_run_config_to_legacy(
                source.directory
            )

            carried = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=target_manifest,
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Paper Heron",
                carry_forward_from=source_directory,
                carry_forward_characters=("Rhiannon",),
            )
            target_state = generation_database.read_state(
                carried.directory / "generated-audio/generation-state.sqlite3"
            )
            target_item = target_state["items"][fixture["queue_id"]]
            target_audio = carried.directory / "generated-audio" / target_item["path"]
            target_audio_sha256 = sha256_file(target_audio)
            target_audio_payload = target_audio.read_bytes()

        self.assertEqual(target_item["carry_forward"]["mode"], "full-outcome")
        self.assertEqual(target_item["file_sha256"], target_audio_sha256)
        self.assertEqual(target_audio_payload, source_audio)

    def test_full_carry_forward_honors_exact_queue_voice_override(self):
        variant = "Rhiannon portrait variant"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(
                root, queue_voice_override=variant
            )
            source_state_path = (
                source.directory / "generated-audio/generation-state.sqlite3"
            )
            source_state = generation_database.read_state(source_state_path)
            queue_item = VoiceGenerationQueue.load(
                source.directory / "queue.jsonl"
            ).items[0]
            item = source_state["items"][fixture["queue_id"]]
            audio = source.directory / "generated-audio" / item["path"]
            write_pcm16_wav(
                audio,
                np.sin(np.linspace(0, 6 * np.pi, 6_000, dtype=np.float32)) * 0.2,
                16_000,
            )
            item.update(
                current_carry_fields(
                    source.directory,
                    queue_item,
                    audio,
                    voice_character=variant,
                )
            )
            source_state["active"] = None
            replace_generation_state(source_state_path, source_state)

            carried = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                carry_forward_from=source.directory,
                carry_forward_characters=("Rhiannon",),
            )
            target_state = bulk_generation_module.load_generation_state(
                carried.directory / "generated-audio/generation-state.sqlite3",
                carried.directory / "queue.jsonl",
            )
            target_item = target_state["items"][fixture["queue_id"]]

        self.assertEqual(target_item["carry_forward"]["mode"], "full-outcome")
        self.assertEqual(target_item["voice_character"], variant)
        self.assertEqual(target_item["status"], "approved")

    def test_full_carry_forward_rejects_changed_character_references(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            state_path = source.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_item = VoiceGenerationQueue.load(
                source.directory / "queue.jsonl"
            ).items[0]
            item = state["items"][fixture["queue_id"]]
            audio = source.directory / "generated-audio" / item["path"]
            item.update(current_carry_fields(source.directory, queue_item, audio))
            state["active"] = None
            replace_generation_state(state_path, state)
            target_manifest = write_carry_target_manifest(
                root,
                rhiannon_payloads=(b"different-rhiannon", b"rhiannon-reference-two"),
            )

            with self.assertRaisesRegex(AuthoringWorkbenchError, "references differ"):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=target_manifest,
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source.directory,
                    carry_forward_characters=("Rhiannon",),
                )
            remaining = [
                path
                for path in (root / "workspaces").iterdir()
                if not path.name.startswith(".")
            ]

        self.assertEqual(
            [path.resolve() for path in remaining], [source.directory.resolve()]
        )

    def test_carry_forward_rejects_narrator_and_moving_source_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            target_manifest = write_carry_target_manifest(root)
            with self.assertRaisesRegex(AuthoringWorkbenchError, "exclude Narrator"):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=target_manifest,
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source.directory,
                    carry_forward_characters=("Narrator",),
                )

            state_path = source.directory / "generated-audio/generation-state.sqlite3"
            real_validate = workspace_creation_module.validate_generation_publication

            def mutate_source_after_staging(*args, **kwargs):
                real_validate(*args, **kwargs)
                state = generation_database.read_state(state_path)
                state["external_change"] = True
                replace_generation_state(state_path, state)

            with (
                patch.object(
                    workspace_creation_module,
                    "validate_generation_publication",
                    side_effect=mutate_source_after_staging,
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "source state changed"),
            ):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=target_manifest,
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source.directory,
                    carry_forward_characters=("Rhiannon",),
                )
            remaining = [
                path.resolve()
                for path in (root / "workspaces").iterdir()
                if not path.name.startswith(".")
            ]

        self.assertEqual(remaining, [source.directory.resolve()])

    def test_carry_forward_rejects_source_commit_during_captured_state_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_workspace_item(source.directory, fixture["queue_id"], "approved")
            state_path = source.directory / "generated-audio/generation-state.sqlite3"
            capture = generation_database.snapshot_file

            def commit_after_capture(path):
                payload = capture(path)
                if path == state_path:
                    state = generation_database.read_state(path)
                    state["external_change"] = True
                    replace_generation_state(path, state)
                return payload

            with (
                patch.object(
                    generation_database,
                    "snapshot_file",
                    side_effect=commit_after_capture,
                ),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "source state changed while it was loaded"
                ),
            ):
                create_resume_workspace(
                    imported,
                    root / "successors",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=write_carry_target_manifest(root),
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Paper Heron",
                    carry_forward_from=source.directory,
                    carry_forward_characters=("Rhiannon",),
                )

            self.assertTrue(
                generation_database.read_state(state_path)["external_change"]
            )
            self.assertEqual(list((root / "successors").iterdir()), [])

    def test_idempotent_reopen_rejects_changed_voice_snapshot_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, created = self.create_workspace(root)
            manifest = created.directory / "inputs" / "voice" / "manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b"\n")

            with self.assertRaisesRegex(AuthoringWorkbenchError, "voice manifest"):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                )

    def test_resume_final_input_rechecks_translate_io_errors_and_clean_up(self):
        for verifier_name, failing_hash in (
            ("_verify_import_sources", 1),
            ("_verify_import_sources", 2),
            ("_verify_selected_sources", 1),
        ):
            with (
                self.subTest(verifier=verifier_name, failing_hash=failing_hash),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                fixture, imported, _created = self.create_workspace(root)
                before = tree_hashes(root)
                verifier = getattr(workspace_creation_module, verifier_name)
                hash_name = (
                    "file_sha256"
                    if verifier_name == "_verify_selected_sources"
                    else "sha256_file"
                )
                original_hash = getattr(workspace_creation_module, hash_name)
                failure = PermissionError("final input is unreadable")
                hash_calls = 0

                def fail_hash(path, **kwargs):
                    nonlocal hash_calls
                    hash_calls += 1
                    if hash_calls == failing_hash:
                        raise failure
                    return original_hash(path, **kwargs)

                def fail_final_hash(*args, **kwargs):
                    with patch.object(
                        workspace_creation_module, hash_name, side_effect=fail_hash
                    ):
                        return verifier(*args, **kwargs)

                with (
                    patch.object(
                        workspace_creation_module,
                        verifier_name,
                        side_effect=fail_final_hash,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "final input is unreadable"
                    ) as caught,
                ):
                    create_resume_workspace(
                        imported,
                        root / "successors",
                        story_index=fixture["job"]["story_index"],
                        voice_manifest=fixture["job"]["voice_manifest"],
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Rhiannon",
                    )

                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(tree_hashes(root), before)
                self.assertEqual(list((root / "successors").iterdir()), [])
                self.assertFalse(list(root.rglob(".generation-lease.json")))

    def test_carry_forward_final_rechecks_translate_source_errors_and_clean_up(self):
        for authority, failure in (
            ("state", PermissionError("carry-forward authority is unreadable")),
            ("state", ValueError("carry-forward authority is unreadable")),
            ("wav", PermissionError("carry-forward authority is unreadable")),
        ):
            with self.subTest(authority=authority), TemporaryDirectory() as directory:
                root = Path(directory)
                fixture, imported, source = create_carry_source_workspace(root)
                review_workspace_item(source.directory, fixture["queue_id"], "approved")
                target_manifest = write_carry_target_manifest(root)
                before = tree_hashes(root)
                publisher = workspace_creation_module._publish_carry_forward_staging
                hash_module = (
                    generation_database
                    if authority == "state"
                    else workspace_creation_module
                )
                hash_name = "snapshot_sha256" if authority == "state" else "file_sha256"
                original_hash = getattr(hash_module, hash_name)

                def fail_final_hash(
                    target_state_path, target_state, source, snapshots, changed_items
                ):
                    snapshots = tuple(snapshots)
                    failed_path = (
                        source.state_path if authority == "state" else snapshots[0][0]
                    )

                    def fail_hash(path, **kwargs):
                        if path == failed_path:
                            raise failure
                        return original_hash(path, **kwargs)

                    with patch.object(hash_module, hash_name, side_effect=fail_hash):
                        return publisher(
                            target_state_path,
                            target_state,
                            source,
                            snapshots,
                            changed_items,
                        )

                with (
                    patch.object(
                        workspace_creation_module,
                        "_publish_carry_forward_staging",
                        side_effect=fail_final_hash,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "carry-forward authority is unreadable"
                    ) as caught,
                ):
                    create_resume_workspace(
                        imported,
                        root / "successors",
                        story_index=fixture["job"]["story_index"],
                        voice_manifest=target_manifest,
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Paper Heron",
                        carry_forward_from=source.directory,
                        carry_forward_characters=("Rhiannon",),
                    )

                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(tree_hashes(root), before)
                self.assertEqual(list((root / "successors").iterdir()), [])
                self.assertFalse(list(root.rglob(".generation-lease.json")))

    def test_import_manifest_mutation_during_creation_aborts_without_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            reference = root / "legacy" / "rhiannon.wav"
            reference.write_bytes(b"voice-reference")
            Path(fixture["job"]["voice_manifest"]).write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": "rhiannon.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            import_path = imported / "import.json"
            original_validate = workspace_creation_module._validated_import_inventory

            def mutate_after_inventory(source, manifest):
                inventory = original_validate(source, manifest)
                changed = json.loads(import_path.read_text(encoding="utf-8"))
                changed["source"]["source_fingerprint"] = "0" * 64
                import_path.write_text(
                    json.dumps(changed, sort_keys=True), encoding="utf-8"
                )
                return inventory

            with (
                patch(
                    "vntts.authoring.workspace_creation._validated_import_inventory",
                    side_effect=mutate_after_inventory,
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "manifest changed"),
            ):
                create_resume_workspace(imported, root / "workspaces")

            self.assertEqual(list((root / "workspaces").iterdir()), [])

    def test_publication_race_never_replaces_competing_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            reference = root / "legacy" / "rhiannon.wav"
            reference.write_bytes(b"voice-reference")
            Path(fixture["job"]["voice_manifest"]).write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": "rhiannon.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            marker = b"competitor"

            def publish_competitor(_source, destination):
                destination.mkdir()
                (destination / "marker").write_bytes(marker)
                raise FileExistsError(destination)

            with (
                patch(
                    "vntts.authoring.workspace_creation._rename_directory_no_replace",
                    side_effect=publish_competitor,
                ),
                self.assertRaises(AuthoringWorkbenchError),
            ):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="moss-v1.5",
                    generation_profile="stable",
                )

            destinations = [
                path
                for path in (root / "workspaces").iterdir()
                if not path.name.startswith(".")
            ]
            self.assertEqual(len(destinations), 1)
            self.assertEqual((destinations[0] / "marker").read_bytes(), marker)

    def test_identical_publication_race_is_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination

            def publish_identical(staging, destination):
                shutil.copytree(staging, destination)
                raise AtomicPublicationError("simulated publication race")

            with patch(
                "vntts.authoring.workspace_creation._rename_directory_no_replace",
                side_effect=publish_identical,
            ):
                result = create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="moss-v1.5",
                    generation_profile="stable",
                )

        self.assertFalse(result.created)

    def test_rejects_noncanonical_import_identity_before_path_construction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            manifest_path = imported / "import.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["import_id"] = "legacy-foo/../../escaped"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(AuthoringWorkbenchError, "canonical"):
                create_resume_workspace(imported, root / "workspaces")

            self.assertFalse((root / "escaped").exists())

    def test_import_discovery_reflects_creation_removal_and_manifest_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            import_root = root / "imports"
            self.assertEqual(discover_imports(import_root), ())
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], import_root
            ).destination
            self.assertEqual(discover_imports(import_root), (imported,))
            manifest_path = imported / "import.json"
            original = manifest_path.read_bytes()
            manifest = json.loads(original)
            manifest["schema"] = "invalid"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(discover_imports(import_root), ())
            manifest_path.write_bytes(original)
            self.assertEqual(discover_imports(import_root), (imported,))
            shutil.rmtree(imported)
            self.assertEqual(discover_imports(import_root), ())

    def test_discovery_rejects_symlinked_imports_and_workspaces(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, created = self.create_workspace(root / "outside")
            import_root = root / "imports"
            workspace_root = root / "workspaces"
            import_root.mkdir()
            workspace_root.mkdir()
            symlink_or_skip(
                import_root / imported.name, imported, target_is_directory=True
            )
            symlink_or_skip(
                workspace_root / created.directory.name,
                created.directory,
                target_is_directory=True,
            )

            imports = discover_imports(import_root)
            workspaces = discover_workspaces(workspace_root)

        self.assertEqual(imports, ())
        self.assertEqual(workspaces, ())
        self.assertTrue(fixture["queue"].name)

    def test_workspace_discovery_does_not_validate_generated_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)

            with patch(
                "vntts.authoring.workspace_inspection._load_workspace",
                side_effect=AssertionError("deep validation is deferred"),
            ):
                workspaces = discover_workspaces(root / "workspaces")

        self.assertEqual(workspaces, (created.directory,))

    def test_workspace_inspection_rejects_queue_replaced_after_authority_load(self):
        with TemporaryDirectory() as directory:
            _fixture, _imported, created = self.create_workspace(Path(directory))
            (created.directory / "generated-audio/generation-state.sqlite3").unlink()
            queue_path = created.directory / "queue.jsonl"
            original_load = workspace_authority_module._load_workspace

            def replace_queue_after_workspace_load(workspace_directory):
                loaded = original_load(workspace_directory)
                payload = queue_path.read_bytes()
                self.assertIn(b"Rhiannon", payload)
                queue_path.write_bytes(payload.replace(b"Rhiannon", b"Other"))
                return loaded

            with (
                patch.object(
                    workspace_authority_module,
                    "_load_workspace",
                    side_effect=replace_queue_after_workspace_load,
                ),
                patch.object(
                    workspace_inspection_module,
                    "_load_workspace",
                    side_effect=replace_queue_after_workspace_load,
                ),
            ):
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "Workspace queue was modified"
                ):
                    inspect_workspace(created.directory)

    def test_immutable_queue_and_core_paths_are_anchored_to_import_snapshot(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, created = self.create_workspace(root)
            queue_path = created.directory / "queue.jsonl"
            queue_path.write_text("tampered\n", encoding="utf-8")
            workspace_path = created.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            original_workspace = json.loads(json.dumps(workspace))
            queue_seed = next(
                value
                for value in workspace["seed_inventory"]
                if value["path"] == "queue.jsonl"
            )
            queue_seed["sha256"] = sha256_file(queue_path)
            workspace_path.write_text(json.dumps(workspace), encoding="utf-8")

            with self.assertRaisesRegex(AuthoringWorkbenchError, "seed inventory"):
                inspect_workspace(created.directory)
            with self.assertRaises(AuthoringWorkbenchError):
                create_resume_workspace(
                    imported,
                    root / "workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                )

            original_workspace["output"] = "forked-history"
            workspace_path.write_text(json.dumps(original_workspace), encoding="utf-8")
            with self.assertRaisesRegex(AuthoringWorkbenchError, "core paths"):
                inspect_workspace(created.directory)

    def test_selected_inputs_are_self_contained_and_may_replace_legacy_voice(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            replacement = root / "replacement"
            replacement.mkdir()
            (replacement / "rhiannon.wav").write_bytes(b"new-reference")
            voice_manifest = replacement / "voices.json"
            voice_manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": "rhiannon.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            created = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=voice_manifest,
            )
            workspace = json.loads(
                (created.directory / "workspace.json").read_text(encoding="utf-8")
            )
            Path(fixture["job"]["story_index"]).unlink()
            voice_manifest.unlink()
            (replacement / "rhiannon.wav").unlink()

            summary = inspect_workspace(created.directory)

        self.assertFalse(workspace["voice_manifest"]["matches_legacy"])
        self.assertEqual(summary.runtime_status, AuthoringRuntimeStatus.INTERRUPTED)
        self.assertTrue(summary.voice_manifest.is_relative_to(created.directory))

    def test_progress_is_disjoint_and_review_changes_only_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["items"][queue_id]["status"] = "generated"
            state["items"][queue_id]["review_status"] = "pending_review"
            state["active"] = None
            replace_generation_state(state_path, state)
            source_state = imported / "generated-audio/generation-state.sqlite3"
            source_hash = sha256_file(source_state)

            before = inspect_workspace(created.directory)
            reviewed = review_workspace_item(created.directory, queue_id, "approved")
            items = list_review_items(created.directory)
            source_hash_after = sha256_file(source_state)

        self.assertEqual(before.runtime_status, AuthoringRuntimeStatus.NEEDS_REVIEW)
        self.assertEqual(before.generated, 1)
        self.assertEqual(before.approved, 0)
        self.assertEqual(before.rejected, 0)
        self.assertEqual(before.failed, 0)
        self.assertEqual(before.pending, 0)
        self.assertEqual(reviewed.approved, 1)
        self.assertEqual(items[0].review_status, "approved")
        self.assertEqual(items[0].collection_id, "main")
        self.assertEqual(items[0].voice_character, "Rhiannon")
        self.assertGreater(items[0].duration_seconds, 0)
        self.assertGreater(items[0].words_per_minute, 0)
        self.assertGreater(items[0].peak, 0)
        self.assertIsInstance(items[0].technical_flags, tuple)
        self.assertEqual(source_hash_after, source_hash)

    def test_review_projection_rejects_unencodable_result_extensions_without_mutation(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            result = state["items"][queue_id]
            for status in ("generated", "approved"):
                for extension in (
                    json.loads(r'{"nested": ["\ud800"]}'),
                    json.loads(r'{"\ud800": "label"}'),
                ):
                    with self.subTest(status=status, extension=extension):
                        result["status"] = status
                        result["review_status"] = (
                            "pending_review" if status == "generated" else "approved"
                        )
                        result["provider_extension"] = extension
                        corrupt_generation_item(state_path, queue_id, result)
                        self.assertIn(b"\\ud800", state_path.read_bytes())
                        before = tree_hashes(root)
                        for read in (
                            list_review_items,
                            workspace_inspection_module.load_workbench_projection_data,
                        ):
                            with (
                                self.subTest(read=read.__name__),
                                self.assertRaisesRegex(
                                    AuthoringWorkbenchError,
                                    f"Review outcome authority is invalid: {queue_id}",
                                ) as caught,
                            ):
                                read(created.directory)
                            self.assertIsInstance(
                                caught.exception.__cause__, UnicodeEncodeError
                            )
                            self.assertEqual(tree_hashes(root), before)

    def test_review_projection_keeps_full_unicode_result_authority_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            result = state["items"][queue_id]
            result["provider_extension"] = {"nested": ["证据 🦉", 1.5]}
            for status in ("generated", "approved"):
                with self.subTest(status=status):
                    result["status"] = status
                    result["review_status"] = (
                        "pending_review" if status == "generated" else "approved"
                    )
                    replace_generation_state(state_path, state)
                    expected = hashlib.sha256(
                        json.dumps(
                            result,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest()
                    before = tree_hashes(root)
                    item = list_review_items(created.directory)[0]
                    self.assertEqual(item.authority.item_sha256, expected)
                    projection = (
                        workspace_inspection_module.load_workbench_projection_data(
                            created.directory
                        )
                    )
                    self.assertEqual(
                        projection.reviews[0].authority.item_sha256, expected
                    )
                    self.assertEqual(tree_hashes(root), before)

    def test_failed_review_ignores_invalid_optional_metrics_without_rewriting_state(
        self,
    ):
        with TemporaryDirectory() as directory:
            workspace, queue_id = create_failed_reference_workspace(Path(directory))
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            result = state["items"][queue_id]
            for value in (10**400, True, -1, None):
                with self.subTest(value=value):
                    result["quality"] = {"duration_seconds": value, "peak": value}
                    result["speech_quality"] = {
                        "leading_silence_seconds": value,
                        "trailing_silence_seconds": value,
                        "longest_internal_silence_seconds": value,
                    }
                    result["failure"]["speech_quality"] = result["speech_quality"]
                    replace_generation_state(state_path, state)
                    before = state_path.read_bytes()
                    reviewed = list_review_items(workspace)[0]
                    self.assertEqual(reviewed.queue_id, queue_id)
                    self.assertIsNone(reviewed.duration_seconds)
                    self.assertIsNone(reviewed.words_per_minute)
                    self.assertIsNone(reviewed.internal_pause_seconds)
                    self.assertEqual(reviewed.technical_flags, ())
                    self.assertEqual(reviewed.peak, -1.0 if value == -1 else None)
                    self.assertEqual(state_path.read_bytes(), before)

            result["quality"] = {"duration_seconds": 5e-324, "peak": -0.2}
            result["speech_quality"] = {
                "leading_silence_seconds": 0,
                "trailing_silence_seconds": 0,
                "longest_internal_silence_seconds": 0,
            }
            result["failure"]["speech_quality"] = result["speech_quality"]
            replace_generation_state(state_path, state)
            reviewed = list_review_items(workspace)[0]
            self.assertEqual(reviewed.duration_seconds, 5e-324)
            self.assertIsNone(reviewed.words_per_minute)
            self.assertEqual(reviewed.peak, -0.2)
            self.assertEqual(reviewed.internal_pause_seconds, 0)

    def test_review_technical_metrics_are_conservative_attention_aids(self):
        result = {
            "quality": {"duration_seconds": 6.0, "peak": 0.99},
            "speech_quality": {
                "silence_ratio": 0.2,
                "leading_silence_seconds": 1.0,
                "trailing_silence_seconds": 1.0,
                "longest_internal_silence_seconds": 0.6,
            },
        }

        duration, words_per_minute, peak, flags = (
            workspace_inspection_module._review_technical_metrics(
                result, "Five deliberate words arrive slowly"
            )
        )

        self.assertEqual(duration, 6.0)
        self.assertEqual(words_per_minute, 75.0)
        self.assertEqual(peak, 0.99)
        self.assertEqual(flags, ("near clipping",))
        item = SimpleNamespace(
            duration_seconds=6.0,
            failure_category=None,
            internal_pause_seconds=None,
            words_per_minute=75.0,
            peak=0.99,
            technical_flags=flags,
            pace_advisories=(
                "slow relative outlier 75 WPM vs 150 WPM same voice/short lines median",
            ),
            repair_strategy=None,
        )
        summary = workbench_module.review_technical_summary(item)
        self.assertIn("advisory measurements (listen to decide):", summary)
        self.assertIn("pace report only:", summary)
        self.assertNotIn("notable silence", summary)
        self.assertEqual(
            workspace_inspection_module._review_technical_metrics({}, "No WAV"),
            (None, None, None, ()),
        )
        self.assertEqual(
            workbench_module.generation_failure_category(
                "Typed render completed as limited; WAV was not published"
            ),
            "audio limit / missed EOS",
        )
        self.assertEqual(
            workbench_module.generation_failure_category(
                "Generated WAV failed speech-silence validation"
            ),
            "speech silence",
        )

    def test_pace_report_is_relative_length_aware_and_never_a_technical_flag(self):
        def review(queue_id, voice, text, words_per_minute):
            return workbench_module.ReviewItem(
                queue_id=queue_id,
                line_id=f"line-{queue_id}",
                speaker=voice,
                voice_character=voice,
                text=text,
                status="generated",
                review_status="pending_review",
                attempts=1,
                seed=0,
                last_error=None,
                audio=Path(f"{queue_id}.wav"),
                duration_seconds=2.0,
                words_per_minute=words_per_minute,
                peak=0.2,
                technical_flags=(),
            )

        records = (
            review("slow", "Rhiannon", "one two three four five", 90.0),
            review("short-a", "Rhiannon", "alpha beta gamma delta epsilon", 150.0),
            review("short-b", "Rhiannon", "red blue green black white", 160.0),
            review(
                "medium-a",
                "Rhiannon",
                "one two three four five six seven eight nine ten",
                80.0,
            ),
            review(
                "medium-b",
                "Rhiannon",
                "alpha beta gamma delta epsilon zeta eta theta iota kappa",
                82.0,
            ),
            review(
                "medium-c",
                "Rhiannon",
                "red blue green black white orange purple silver gold bronze",
                84.0,
            ),
            review("other-voice", "Narrator", "one two three four five", 60.0),
            review("too-short", "Rhiannon", "one two three four", 20.0),
        )

        annotated = {
            item.queue_id: item
            for item in workspace_inspection_module._annotate_pace_advisories(records)
        }

        self.assertEqual(annotated["slow"].pace_baseline_wpm, 150.0)
        self.assertEqual(
            annotated["slow"].pace_baseline_scope, "same voice/short lines"
        )
        self.assertAlmostEqual(annotated["slow"].pace_ratio, 0.6)
        self.assertTrue(annotated["slow"].pace_advisories)
        self.assertEqual(annotated["slow"].technical_flags, ())
        self.assertEqual(annotated["medium-a"].pace_advisories, ())
        self.assertIsNone(annotated["too-short"].pace_baseline_wpm)
        self.assertEqual(annotated["too-short"].pace_advisories, ())
        for rates, expected_baseline in (
            ((1e308,) * 4, None),
            ((3e-306, 3e-306, 1e308), 3e-306),
        ):
            with self.subTest(rates=rates):
                measured = tuple(
                    review(str(index), "Rhiannon", "one two three four five", rate)
                    for index, rate in enumerate(rates)
                )
                projected = workspace_inspection_module._annotate_pace_advisories(
                    measured
                )
                self.assertEqual(projected[-1].words_per_minute, 1e308)
                self.assertEqual(projected[-1].pace_baseline_wpm, expected_baseline)
                self.assertIsNone(projected[-1].pace_ratio)
                self.assertEqual(projected[-1].pace_advisories, ())
        long_pause_failure = {
            "failure": {
                "schema_version": 1,
                "kind": "speech_silence",
                "error_type": "SpeechSilenceValidationError",
                "text_features": {},
                "speech_quality": {
                    "leading_silence_seconds": 0.0,
                    "trailing_silence_seconds": 0.0,
                    "longest_internal_silence_seconds": 2.4,
                    "silence_ratio": 0.4,
                },
            }
        }
        self.assertEqual(
            workbench_module.generation_failure_category(
                long_pause_failure,
                text="A complete first sentence. A complete second sentence.",
            ),
            "Long sentence-boundary pause",
        )
        raw_failure = workbench_module.ReviewItem(
            queue_id="queue-failed",
            line_id="line-failed",
            speaker="Dobharchú",
            voice_character="Dobharchú",
            text="A complete first sentence. A complete second sentence.",
            status="failed",
            review_status=None,
            attempts=1,
            seed=0,
            last_error="Generated WAV failed speech-silence validation",
            audio=None,
            failure_category="Long sentence-boundary pause",
            internal_pause_seconds=2.4,
        )
        self.assertEqual(
            workbench_module.review_technical_summary(raw_failure),
            "Failure: Long sentence-boundary pause | measured raw pause 2.40s",
        )
        repaired = workbench_module.ReviewItem(
            queue_id="queue-repaired",
            line_id="line-repaired",
            speaker="Dobharchú",
            voice_character="Dobharchú",
            text="A complete first sentence. A complete second sentence.",
            status="generated",
            review_status="pending_review",
            attempts=2,
            seed=1,
            last_error=None,
            audio=Path("repaired.wav"),
            duration_seconds=3.0,
            internal_pause_seconds=0.72,
            repair_strategy="sentence_boundary_segmentation",
        )
        self.assertEqual(
            workbench_module.review_technical_summary(repaired),
            "3.00s | technical pass | repaired pause 0.72s",
        )
        self.assertEqual(
            workspace_inspection_module._review_voice_character(
                SimpleNamespace(speaker="???", voice_character="Hero"), {}
            ),
            "Narrator",
        )

    def test_review_silence_attention_policy_v3_boundaries(self):
        def flags(silence_ratio, internal_pause):
            result = {
                "quality": {"duration_seconds": 1.5, "peak": 0.2},
                "speech_quality": {
                    "silence_ratio": silence_ratio,
                    "longest_internal_silence_seconds": internal_pause,
                },
            }
            return workspace_inspection_module._review_technical_metrics(
                result, "Three deliberate words"
            )[3]

        self.assertEqual(workbench_module.REVIEW_ATTENTION_POLICY_VERSION, 3)
        self.assertEqual(flags(0.2245, 0.96), ())
        self.assertEqual(flags(0.2999, 0.999), ())
        self.assertEqual(flags(0.30, 1.0), ())
        self.assertEqual(flags(0.40, 1.2), ("notable pause",))
        self.assertEqual(flags(0.50, 2.4), ("notable pause",))

        self.assertEqual(bulk_generation_module.MAX_SILENCE_RATIO, 0.5)
        self.assertEqual(
            bulk_generation_module.MAX_INTERNAL_SILENCE_SECONDS,
            1.2,
        )
        self.assertEqual(
            bulk_generation_module.MAX_LEADING_SILENCE_SECONDS,
            0.8,
        )
        self.assertEqual(
            bulk_generation_module.MAX_TRAILING_SILENCE_SECONDS,
            0.8,
        )

    def test_legacy_review_metrics_remeasure_digest_bound_nonzero_pause(self):
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "legacy-pause.wav"
            sample_rate = 16_000
            indexes = np.arange(sample_rate // 2, dtype=np.float32)
            tone = 0.2 * np.sin(2 * np.pi * 220 * indexes / sample_rate)
            room_tone = np.full(sample_rate * 2, 0.001, dtype=np.float32)
            write_pcm16_wav(
                wav,
                np.concatenate((tone, room_tone, tone)).astype(np.float32),
                sample_rate,
            )

            quality = workspace_inspection_module._corrected_legacy_speech_quality(
                str(wav), sha256_file(wav)
            )
            _duration, _wpm, _peak, flags = (
                workspace_inspection_module._review_technical_metrics(
                    {"quality": {"duration_seconds": 3.0, "peak": 0.2}},
                    "A measured phrase after another phrase",
                    projected_speech_quality=quality,
                )
            )

        self.assertEqual(quality["analysis_version"], 2)
        self.assertGreater(quality["longest_internal_silence_seconds"], 1.2)
        self.assertIn("notable pause", flags)

    def test_legacy_review_metric_remeasurement_rejects_changed_wav(self):
        with TemporaryDirectory() as directory:
            wav = Path(directory) / "legacy.wav"
            write_pcm16_wav(wav, np.zeros(1_600, dtype=np.float32), 16_000)

            digest = sha256_file(wav)
            workspace_inspection_module._corrected_legacy_speech_quality(
                str(wav), digest
            )
            write_pcm16_wav(wav, np.zeros(3_200, dtype=np.float32), 16_000)
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "Generated WAV changed"
            ):
                workspace_inspection_module._corrected_legacy_speech_quality(
                    str(wav), digest
                )

    def test_review_decision_is_compare_and_swap_bound_to_displayed_state_and_wav(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["items"][queue_id]["status"] = "generated"
            state["items"][queue_id]["review_status"] = "pending_review"
            state["active"] = None
            replace_generation_state(state_path, state)
            displayed = list_review_items(created.directory)[0]

            review_workspace_item(created.directory, queue_id, "approved")
            before = state_path.read_bytes()
            manifest = created.directory / "generated-audio/manifest.json"
            self.assertFalse(manifest.exists())
            with self.assertRaisesRegex(AuthoringWorkbenchError, "authority changed"):
                review_workspace_item(
                    created.directory,
                    queue_id,
                    "rejected",
                    displayed.authority,
                )

            self.assertEqual(state_path.read_bytes(), before)
            self.assertFalse(manifest.exists())

    def test_selected_review_and_replay_do_not_rescan_unrelated_outcomes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["items"][queue_id]["status"] = "generated"
            state["items"][queue_id]["review_status"] = "pending_review"
            state["active"] = None
            replace_generation_state(state_path, state)
            displayed = list_review_items(created.directory)[0]

            original_open = open
            wav_reads = []

            def track_audio_reads(path, *args, **kwargs):
                if path.suffix == ".wav":
                    wav_reads.append(path)
                return original_open(path, *args, **kwargs)

            with (
                patch(
                    "vntts.path_safety.open", side_effect=track_audio_reads, create=True
                ),
                patch.object(
                    generation_database,
                    "_read",
                    side_effect=AssertionError("full state scan is forbidden"),
                ),
                patch.object(
                    review_module,
                    "_validate_success_file",
                    side_effect=AssertionError("unrelated WAV scan is forbidden"),
                ),
                patch.object(
                    workbench_module,
                    "inspect_workspace",
                    side_effect=AssertionError("full workspace scan is forbidden"),
                ),
            ):
                audio = prepare_review_audio(displayed)
                committed = review_selected_item(displayed, "approved")

            self.assertEqual(
                hashlib.sha256(audio).hexdigest(), displayed.authority.audio_sha256
            )
            self.assertEqual(committed.queue_id, queue_id)
            self.assertEqual(committed.review_status, "approved")
            self.assertEqual(set(wav_reads), {displayed.audio})

    def test_review_decision_rejects_queue_change_before_state_write(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id = next(iter(state["items"]))
            state["items"][queue_id]["status"] = "generated"
            state["items"][queue_id]["review_status"] = "pending_review"
            state["active"] = None
            replace_generation_state(state_path, state)
            displayed = list_review_items(created.directory)[0]
            state_before = state_path.read_bytes()
            manifest = created.directory / "generated-audio/manifest.json"
            self.assertFalse(manifest.exists())
            (created.directory / "queue.jsonl").write_bytes(b"changed queue")

            with self.assertRaises(AuthoringWorkbenchError):
                review_workspace_item(
                    created.directory,
                    queue_id,
                    "approved",
                    displayed.authority,
                )

            self.assertEqual(state_path.read_bytes(), state_before)
            self.assertFalse(manifest.exists())

    def test_runtime_malformed_pid_blocks_without_inspection_or_record_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            output = created.directory / "generated-audio"
            state = generation_database.read_state(output / "generation-state.sqlite3")
            lease_path = output / ".generation-lease.json"
            lease = {
                "schema": "vntts.authoring-generation-lease",
                "schema_version": 1,
                "queue_sha256": state["queue_sha256"],
                "hostname": None,
                "process_started_at": "recorded-start",
                "lease_id": "owner",
            }
            for pid in (True, False, 0, -1, 42.0, "42", None, 0x100000000, 10**100):
                lease["pid"] = pid
                lease_path.write_bytes(json.dumps(lease, indent=2).encode() + b"\n")
                before = tree_hashes(created.directory)
                checker, started = Mock(return_value=False), Mock(return_value=None)
                with self.subTest(pid=pid):
                    summary = inspect_workspace(
                        created.directory,
                        process_checker=checker,
                        process_start_checker=started,
                    )
                    self.assertEqual(
                        summary.runtime_status, AuthoringRuntimeStatus.BLOCKED
                    )
                    checker.assert_not_called()
                    started.assert_not_called()
                    self.assertEqual(tree_hashes(created.directory), before)

            lease["pid"] = 0xFFFFFFFF
            lease["hostname"] = (
                "foreign-" + workspace_inspection_module.socket.gethostname()
            )
            lease_path.write_bytes(json.dumps(lease, indent=2).encode() + b"\n")
            before = tree_hashes(created.directory)
            with patch("vntts.process_status.native_os", "posix"):
                summary = inspect_workspace(
                    created.directory,
                    process_checker=checker,
                    process_start_checker=started,
                )
            self.assertEqual(
                summary.runtime_status, AuthoringRuntimeStatus.RUNNING_EXTERNAL
            )
            checker.assert_not_called()
            started.assert_not_called()
            self.assertEqual(tree_hashes(created.directory), before)

    def test_runtime_distinguishes_local_external_pid_reuse_and_interruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            output = created.directory / "generated-audio"
            state_path = output / "generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            replace_generation_state(state_path, state)
            lease = {
                "schema": "vntts.authoring-generation-lease",
                "schema_version": 1,
                "queue_sha256": state["queue_sha256"],
                "pid": 41,
                "hostname": None,
                "process_started_at": "start-a",
                "lease_id": "owner",
                "started_at": "2026-08-17T00:00:00+00:00",
            }
            (output / ".generation-lease.json").write_text(
                json.dumps(lease), encoding="utf-8"
            )

            local = inspect_workspace(
                created.directory,
                local_process_id=41,
                local_process_started_at="start-a",
                process_checker=lambda _pid: True,
                process_start_checker=lambda _pid: "start-a",
            )
            external = inspect_workspace(
                created.directory,
                process_checker=lambda _pid: True,
                process_start_checker=lambda _pid: "start-a",
            )
            reused = inspect_workspace(
                created.directory,
                process_checker=lambda _pid: True,
                process_start_checker=lambda _pid: "different-start",
            )
            dead = inspect_workspace(
                created.directory,
                process_checker=lambda _pid: False,
                process_start_checker=lambda _pid: None,
            )
            local_mismatch = inspect_workspace(
                created.directory,
                local_process_id=41,
                local_process_started_at="different-local-start",
                process_checker=lambda _pid: True,
                process_start_checker=lambda _pid: "start-a",
            )
            unknown_start = inspect_workspace(
                created.directory,
                process_checker=lambda _pid: True,
                process_start_checker=lambda _pid: None,
            )

        self.assertEqual(local.runtime_status, AuthoringRuntimeStatus.RUNNING_HERE)
        self.assertEqual(
            external.runtime_status, AuthoringRuntimeStatus.RUNNING_EXTERNAL
        )
        self.assertEqual(reused.runtime_status, AuthoringRuntimeStatus.INTERRUPTED)
        self.assertEqual(dead.runtime_status, AuthoringRuntimeStatus.INTERRUPTED)
        self.assertEqual(
            local_mismatch.runtime_status, AuthoringRuntimeStatus.RUNNING_EXTERNAL
        )
        self.assertEqual(
            unknown_start.runtime_status, AuthoringRuntimeStatus.RUNNING_EXTERNAL
        )

    def test_missing_voice_configuration_never_reports_ready_or_complete(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            created = create_resume_workspace(imported, root / "workspaces")
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)

            summary = inspect_workspace(created.directory)
            readiness = inspect_generation_readiness(created.directory)

        self.assertEqual(summary.runtime_status, AuthoringRuntimeStatus.BLOCKED)
        self.assertEqual(summary.pending, 1)
        self.assertIsNone(summary.missing_voice)
        self.assertEqual(readiness.ready, 0)
        self.assertTrue(
            any("voice manifest" in reason for reason in readiness.blocked_reasons)
        )

    def test_pocket_workspace_with_a_preset_voice_can_generate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            manifest = root / "pocket-voices.json"
            manifest.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "voices": [{"character": "Rhiannon", "speaker": "alba"}],
                    }
                ),
                encoding="utf-8",
            )
            created = create_resume_workspace(
                imported,
                root / "workspaces",
                voice_manifest=manifest,
                backend="pocket-tts",
                model="pocket-tts",
                generation_profile="default",
            )
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)

            readiness = inspect_generation_readiness(created.directory)
            self.assertEqual(readiness.ready, 1)
            self.assertEqual(readiness.missing_voice, 0)
            self.assertFalse(readiness.blocked_reasons)
            command = generation_command(created.directory, retries=0)
            self.assertIn("pocket-tts", command)

    def test_partial_voice_manifest_allows_exact_covered_failed_retry_only(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = write_legacy_fixture(root / "legacy")
            queue = VoiceGenerationQueue.load(fixture["queue"])
            rhiannon = queue.items[0]
            missing_text = "An uncovered speaker remains outside this retry."
            missing_hash = text_sha256(missing_text)
            missing_line = "reverse1999:missing:1"
            missing_queue_id = expected_voice_generation_queue_id(
                missing_line, missing_hash
            )
            write_voice_generation_queue(
                fixture["queue"],
                queue.metadata,
                [
                    rhiannon.document,
                    {
                        "record_type": "generation_item",
                        "queue_id": missing_queue_id,
                        "line_id": missing_line,
                        "text_sha256": missing_hash,
                        "text": missing_text,
                        "speaker": "Uncovered",
                        "voice_character": "Uncovered",
                        "action": "generate",
                        "state": "pending",
                    },
                ],
            )
            queue_digest = sha256_file(fixture["queue"])
            output = Path(fixture["job"]["output"])
            state_path = output / "generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["queue_sha256"] = queue_digest
            state["active"] = None
            state["items"] = {
                rhiannon.queue_id: {
                    "status": "failed",
                    "attempts": 3,
                    "seed": 2,
                    "last_error": "limited before EOS",
                    "updated_at": "2026-08-17T00:00:00+00:00",
                }
            }
            replace_generation_state(state_path, state)
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["source_queue_sha256"] = queue_digest
            manifest_path.write_text(
                json.dumps(manifest, sort_keys=True), encoding="utf-8"
            )
            write_story_index_document(
                fixture["job"]["story_index"],
                {
                    "game": "Reverse: 1999",
                    "language": "en",
                    "generated_at": "2026-08-16T15:00:00+00:00",
                    "collections": [
                        {
                            "collection_id": "covered",
                            "title": "Covered retry",
                            "kind": "story",
                            "order": 1,
                        },
                        {
                            "collection_id": "uncovered",
                            "title": "Uncovered pending",
                            "kind": "story",
                            "order": 2,
                        },
                    ],
                },
                [
                    {
                        "record_type": "line",
                        "line_id": rhiannon.line_id,
                        "text_sha256": rhiannon.text_sha256,
                        "text": rhiannon.text,
                        "speaker": "Rhiannon",
                        "voice_character": "Rhiannon",
                        "kind": "dialogue",
                        "chapter": "covered",
                        "sequence": 1,
                        "collection_id": "covered",
                        "source_audio_status": "absent",
                        "source_kind": "story",
                    },
                    {
                        "record_type": "line",
                        "line_id": missing_line,
                        "text_sha256": missing_hash,
                        "text": missing_text,
                        "speaker": "Uncovered",
                        "voice_character": "Uncovered",
                        "kind": "dialogue",
                        "chapter": "uncovered",
                        "sequence": 1,
                        "collection_id": "uncovered",
                        "source_audio_status": "absent",
                        "source_kind": "story",
                    },
                ],
            )
            reference = root / "legacy/rhiannon.wav"
            reference.write_bytes(b"voice-reference")
            Path(fixture["job"]["voice_manifest"]).write_text(
                json.dumps(
                    {
                        "version": 2,
                        "game": "Reverse: 1999",
                        "language": "en",
                        "voices": [
                            {
                                "character": "Rhiannon",
                                "speaker": "Rhiannon",
                                "reference": "rhiannon.wav",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            imported = import_legacy_job(
                fixture["job_directory"], root / "imports"
            ).destination
            created = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="moss-v1.5",
                generation_profile="stable",
                narrator_character="Rhiannon",
            )
            fallback_policy = MissingVoicePolicy(NARRATOR_ROLES, ("Uncovered",))
            fallback = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="moss-v1.5",
                generation_profile="stable",
                narrator_character="Rhiannon",
                missing_voice_policy=fallback_policy,
            )
            repair_policy = FailureRepairPolicy((rhiannon.queue_id,))
            repair = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=fixture["job"]["voice_manifest"],
                backend="moss-tts",
                model="moss-v1.5",
                generation_profile="stable",
                narrator_character="Rhiannon",
                failure_repair_policy=repair_policy,
            )
            repair_command = generation_command(repair.directory, retries=0)
            fallback_summary = inspect_workspace(fallback.directory)
            fallback_readiness = inspect_generation_readiness(fallback.directory)
            fallback_command = generation_command(fallback.directory)
            cli_output = StringIO()
            with redirect_stdout(cli_output):
                self.assertEqual(
                    authoring_main(
                        [
                            "create-workspace",
                            str(imported),
                            "--workspaces-root",
                            str(root / "workspaces"),
                            "--story-index",
                            str(fixture["job"]["story_index"]),
                            "--voice-manifest",
                            str(fixture["job"]["voice_manifest"]),
                            "--backend",
                            "moss-tts",
                            "--model",
                            "moss-v1.5",
                            "--generation-profile",
                            "stable",
                            "--narrator-character",
                            "Rhiannon",
                            "--narrator-fallback-role",
                            "Uncovered",
                        ]
                    ),
                    0,
                )
            cli_workspace = json.loads(cli_output.getvalue())

            summary = inspect_workspace(created.directory)
            covered = inspect_collection_selection(
                created.directory, collection_ids=("covered",)
            )
            command = generation_command(
                created.directory,
                queue_ids=covered.readiness.queue_ids,
                retries=0,
                seed=0,
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "Voice references are missing"
            ):
                generation_command(created.directory)
            review = next(
                item
                for item in list_review_items(created.directory)
                if item.queue_id == rhiannon.queue_id
            )
            from tests.bulk_generation_fixtures import SyntheticRenderer
            from vntts.authoring.bulk_generation import (
                load_generation_state,
                run_bulk_generation,
            )

            renderer = SyntheticRenderer()
            result = run_bulk_generation(
                created.directory / "queue.jsonl",
                created.directory / "generated-audio",
                renderer,
                provider="synthetic",
                model="synthetic-v1",
                generation_profile="stable",
                retries=0,
                seed=0,
                include_queue_ids=covered.readiness.queue_ids,
            )
            resumed = load_generation_state(
                created.directory / "generated-audio/generation-state.sqlite3",
                created.directory / "queue.jsonl",
            )

        self.assertEqual(summary.runtime_status, AuthoringRuntimeStatus.NEEDS_ATTENTION)
        self.assertNotEqual(created.directory, fallback.directory)
        self.assertNotEqual(created.directory, repair.directory)
        self.assertEqual(
            repair_command[repair_command.index("--sentence-segment-failed") + 1],
            rhiannon.queue_id,
        )
        self.assertEqual(
            repair_command[repair_command.index("--queue-id") + 1],
            rhiannon.queue_id,
        )
        self.assertEqual(fallback_summary.missing_voice, 0)
        self.assertEqual(fallback_readiness.ready, 2)
        self.assertEqual(
            fallback_command[fallback_command.index("--narrator-fallback-role") + 1],
            "Uncovered",
        )
        self.assertFalse(cli_workspace["created"])
        self.assertEqual(cli_workspace["directory"], str(fallback.directory))
        self.assertEqual(summary.missing_voice, 1)
        self.assertEqual(covered.readiness.failed, 1)
        self.assertEqual(covered.readiness.ready, 1)
        self.assertEqual(covered.readiness.queue_ids, (rhiannon.queue_id,))
        self.assertEqual(command[command.index("--queue-id") + 1], rhiannon.queue_id)
        self.assertEqual((review.attempts, review.seed), (3, 2))
        self.assertEqual([request.seed for request in renderer.requests], [3])
        self.assertEqual(result.generated, 1)
        self.assertEqual(
            (
                resumed["items"][rhiannon.queue_id]["attempts"],
                resumed["items"][rhiannon.queue_id]["seed"],
            ),
            (4, 3),
        )
        self.assertNotIn(missing_queue_id, resumed["items"])

    def test_active_attempt_and_generation_argv_are_exact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            queue_id, item = next(iter(state["items"].items()))
            from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

            queue = VoiceGenerationQueue.load(created.directory / "queue.jsonl")
            queue_item = next(
                value for value in queue.items if value.queue_id == queue_id
            )
            state["active"] = {
                "queue_id": queue_id,
                "line_id": item["line_id"],
                "speaker": "Rhiannon",
                "text": queue_item.text,
                "phase": "retrying",
                "attempt": 2,
                "attempt_limit": 3,
                "total_attempts": 4,
                "seed": 12,
                "started_at": "2026-08-17T00:00:00+00:00",
                "updated_at": "2026-08-17T00:01:00+00:00",
                "last_error": "Earlier limited render",
            }
            replace_generation_state(state_path, state)

            summary = inspect_workspace(created.directory)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)
            command = generation_command(
                created.directory,
                backend="moss-tts",
                model="model with spaces",
                retries=4,
                seed=9,
            )
            queue_id = (
                VoiceGenerationQueue.load(created.directory / "queue.jsonl")
                .items[0]
                .queue_id
            )
            regeneration = generation_command(
                created.directory,
                queue_ids=(queue_id,),
                regenerate_existing=True,
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "requires explicit queue IDs"
            ):
                generation_command(
                    created.directory,
                    regenerate_existing=True,
                )

        self.assertEqual(summary.runtime_status, AuthoringRuntimeStatus.INTERRUPTED)
        self.assertEqual(summary.active.phase, "retrying")
        self.assertEqual(summary.active.total_attempts, 4)
        self.assertEqual(summary.active.last_error, "Earlier limited render")
        self.assertEqual(command[0], os.sys.executable)
        self.assertIn("model with spaces", command)
        narrator_index = command.index("--narrator-character")
        self.assertEqual(command[narrator_index + 1], "Rhiannon")
        self.assertNotIn(" ".join(command), command)
        self.assertIn("--regenerate-existing", regeneration)
        self.assertEqual(regeneration[regeneration.index("--queue-id") + 1], queue_id)

    def test_generation_command_uses_one_stable_preflight_read(self):
        with TemporaryDirectory() as directory:
            _fixture, _imported, created = self.create_workspace(Path(directory))
            with (
                patch.object(
                    workspace_inspection_module,
                    "_inspect_workspace_from_read",
                    side_effect=AssertionError(
                        "generation does not need a workspace summary"
                    ),
                ),
                patch.object(
                    workspace_inspection_module,
                    "_load_workbench_projection_read",
                    wraps=workspace_inspection_module._load_workbench_projection_read,
                ) as stable_read,
                patch.object(
                    workspace_inspection_module,
                    "inspect_workspace",
                    wraps=workspace_inspection_module.inspect_workspace,
                ) as inspect_workspace_mock,
                patch.object(
                    workspace_inspection_module,
                    "inspect_generation_readiness",
                    wraps=workspace_inspection_module.inspect_generation_readiness,
                ) as inspect_readiness_mock,
            ):
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError,
                    "No pending or failed queue items are selected",
                ):
                    generation_command(created.directory)

        stable_read.assert_called_once_with(
            created.directory, load_projection_details=False
        )
        inspect_workspace_mock.assert_not_called()
        inspect_readiness_mock.assert_not_called()

    def test_cancelled_outcome_is_pending_and_ready_to_resume_in_workbench(self):
        from vntts.speech.synthesis import SynthesisCompletion

        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            queue = VoiceGenerationQueue.load(created.directory / "queue.jsonl")
            item = queue.items[0]
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            record = state["items"][item.queue_id]
            for field in ("path", "file_sha256", "quality", "review_status"):
                record.pop(field, None)
            record.update(
                status="failed",
                last_error="User cancelled synthesis",
                updated_at="2999-01-01T00:00:00+00:00",
                failure=bulk_generation_module._failure_record(
                    RuntimeError("cancelled"),
                    text=item.text,
                    completion=SynthesisCompletion.CANCELLED,
                ),
            )
            record["failure"]["attempt_counted"] = False
            state["active"] = None
            replace_generation_state(state_path, state)
            summary = inspect_workspace(created.directory)
            ready = inspect_generation_readiness(
                created.directory, queue_ids=(item.queue_id,)
            )
            review = list_review_items(created.directory)
        self.assertEqual((summary.failed, summary.pending), (0, 1))
        self.assertEqual(summary.latest_status, "cancelled")
        self.assertEqual((ready.failed, ready.pending, ready.ready), (0, 1, 1))
        self.assertEqual(ready.queue_ids, (item.queue_id,))
        self.assertEqual(review, ())

    def test_scoped_regeneration_accepts_only_pending_review_outcomes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            queue = VoiceGenerationQueue.load(created.directory / "queue.jsonl")
            queue_id = queue.items[0].queue_id
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["status"] = "generated"
            state["items"][queue_id]["review_status"] = "pending_review"
            replace_generation_state(state_path, state)

            ordinary = inspect_generation_readiness(
                created.directory,
                queue_ids=(queue_id,),
            )
            regeneration = inspect_generation_readiness(
                created.directory,
                queue_ids=(queue_id,),
                regenerate_existing=True,
            )
            command = generation_command(
                created.directory,
                queue_ids=(queue_id,),
                regenerate_existing=True,
            )

            self.assertEqual(ordinary.selected, 0)
            self.assertTrue(ordinary.blocked_reasons)
            self.assertEqual(regeneration.selected, 1)
            self.assertEqual(regeneration.ready, 1)
            self.assertEqual(regeneration.queue_ids, (queue_id,))
            self.assertFalse(regeneration.blocked_reasons)
            self.assertIn("--regenerate-existing", command)
            self.assertEqual(command[command.index("--queue-id") + 1], queue_id)

            review_workspace_item(created.directory, queue_id, "approved")
            protected = inspect_generation_readiness(
                created.directory,
                queue_ids=(queue_id,),
                regenerate_existing=True,
            )
            self.assertEqual(protected.selected, 0)
            self.assertTrue(protected.blocked_reasons)
            with self.assertRaisesRegex(
                AuthoringWorkbenchError,
                "No pending, failed, or regenerable pending-review",
            ):
                generation_command(
                    created.directory,
                    queue_ids=(queue_id,),
                    regenerate_existing=True,
                )

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "requires explicit queue IDs"
            ):
                inspect_generation_readiness(
                    created.directory,
                    regenerate_existing=True,
                )

    def test_collection_selection_maps_exact_queue_ids_and_empty_is_explicit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)

            selected = inspect_collection_selection(created.directory)
            main = inspect_collection_selection(
                created.directory, collection_ids=("main",)
            )
            source_only = inspect_collection_selection(
                created.directory, collection_ids=("source-only",)
            )
            empty = inspect_collection_selection(created.directory, collection_ids=())
            command = generation_command(
                created.directory,
                queue_ids=selected.readiness.queue_ids,
            )

        command_ids = tuple(
            command[index + 1]
            for index, value in enumerate(command)
            if value == "--queue-id"
        )
        self.assertEqual(selected.collection_count, 2)
        self.assertEqual(selected.story_records, 2)
        self.assertEqual(selected.queue_items, 1)
        self.assertEqual(selected.queue_ids, selected.readiness.queue_ids)
        self.assertEqual(main.queue_ids, selected.queue_ids)
        self.assertEqual(source_only.story_records, 1)
        self.assertEqual(source_only.queue_ids, ())
        self.assertEqual(command_ids, selected.readiness.queue_ids)
        self.assertEqual(empty.collection_ids, ())
        self.assertEqual(empty.queue_ids, ())
        self.assertEqual(empty.readiness.ready, 0)
        self.assertIn("No pending", empty.readiness.blocked_reasons[0])

    def test_collection_selection_rejects_unknown_id(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "absent from the story index"
            ):
                inspect_collection_selection(
                    created.directory, collection_ids=("missing",)
                )

    def test_collection_selection_rejects_transient_story_swap_and_restore(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            story = created.directory / "inputs/story-index.jsonl"
            original = story.read_bytes()
            rows = [
                json.loads(value) for value in original.decode("utf-8").splitlines()
            ]
            for row in rows[1:]:
                if row["collection_id"] == "main":
                    row["collection_id"] = "source-only"
                elif row["collection_id"] == "source-only":
                    row["collection_id"] = "main"
            swapped = (
                "\n".join(
                    json.dumps(value, ensure_ascii=False, sort_keys=True)
                    for value in rows
                )
                + "\n"
            ).encode("utf-8")
            original_load = workspace_authority_module._load_workspace
            changed = False

            def swap_after_workspace_validation(path):
                nonlocal changed
                result = original_load(path)
                if not changed:
                    story.write_bytes(swapped)
                    changed = True
                return result

            try:
                with (
                    patch(
                        "vntts.authoring.workspace_authority._load_workspace",
                        side_effect=swap_after_workspace_validation,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "Story index snapshot was modified"
                    ),
                ):
                    inspect_collection_selection(
                        created.directory, collection_ids=("source-only",)
                    )
            finally:
                story.write_bytes(original)

            restored = inspect_collection_selection(
                created.directory, collection_ids=("source-only",)
            )

        self.assertEqual(restored.queue_ids, ())

    def test_collection_selection_uses_one_workspace_for_scope_and_readiness(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        _, _, workspace = self.create_workspace(root)
        with patch.object(
            workspace_authority_module,
            "_load_workspace",
            wraps=workspace_authority_module._load_workspace,
        ) as load:
            selected = inspect_collection_selection(workspace.directory)
        load.assert_called_once()
        self.assertEqual(
            selected,
            workbench_module.load_workbench_projection_data(
                workspace.directory
            ).collection_selection,
        )

    def test_projection_rechecks_voice_files_after_authority_and_before_display(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        _, _, workspace = self.create_workspace(root)
        directory = workspace.directory
        load = workspace_authority_module._load_workspace
        project = workbench_module.load_workbench_projection_data
        database = directory / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(database)
        state.update(active=None, items={})
        replace_generation_state(database, state)
        self.assertIn("--voice-manifest", generation_command(directory))
        for name in ("manifest.json", "rhiannon.wav"):
            path = directory / "inputs/voice" / name
            original = path.read_bytes()
            changed = original[:-1] + bytes([original[-1] ^ 1])

            def swap():
                info = path.stat()
                path.write_bytes(changed)
                os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

            def swap_after_load(*args):
                result = load(*args)
                swap()
                return result

            for reliable in (True, False):
                with (
                    self.subTest(name=name, reliable=reliable),
                    nullcontext()
                    if reliable
                    else patch(
                        "vntts.content_revision.can_reuse_stat", return_value=False
                    ),
                ):
                    with (
                        patch.object(
                            workspace_authority_module,
                            "_load_workspace",
                            swap_after_load,
                        ),
                        self.assertRaisesRegex(
                            AuthoringWorkbenchError, "snapshot was modified"
                        ),
                    ):
                        project(directory)
                    path.write_bytes(original)
                    data = project(directory)
                    swap()
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "snapshot was modified"
                    ):
                        data.verify_voice_controls()
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError,
                        "voice (manifest snapshot|control inventory) was modified",
                    ):
                        generation_command(directory)
                    path.write_bytes(original)
                    project(directory).verify_voice_controls()

    def test_voice_verification_detects_writes_to_an_already_dirty_mapping(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        _, _, workspace = self.create_workspace(root)
        for name in ("manifest.json", "rhiannon.wav"):
            path = workspace.directory / "inputs/voice" / name
            with (
                self.subTest(name=name),
                path.open("r+b") as stream,
                mmap.mmap(stream.fileno(), 0) as mapping,
            ):
                # Subsequent stores to an already dirty page can leave all file
                # identity fields unchanged until the mapping is flushed.
                mapping[0] = mapping[0]
                data = workbench_module.load_workbench_projection_data(
                    workspace.directory
                )
                mapping[1] ^= 1
                try:
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "snapshot was modified"
                    ):
                        data.verify_voice_controls()
                finally:
                    mapping[1] ^= 1

    def test_workspace_voice_display_keeps_legacy_rules_and_checks_selection(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        fixture, imported, workspace = self.create_workspace(root)
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "Configure the workspace voice"
        ):
            inspect_workspace(
                workspace.directory, voice_manifest=fixture["job"]["voice_manifest"]
            )
        manifest = workspace.directory / "inputs/voice/manifest.json"
        document = json.loads(manifest.read_text())
        document.pop("version")
        legacy = manifest.with_name("legacy.json")
        legacy.write_text(json.dumps(document))
        created = create_resume_workspace(
            imported,
            root / "legacy-workspaces",
            story_index=fixture["job"]["story_index"],
            voice_manifest=legacy,
        )
        self.assertEqual(
            [
                voice.character
                for voice in workbench_module.workspace_voice_snapshot(
                    created.directory
                )
            ],
            [voice["character"] for voice in document["voices"]],
        )
        with self.assertRaisesRegex(AuthoringWorkbenchError, "requires version"):
            inspect_workspace(created.directory)

    def test_immutable_history_timestamps_are_utc_and_chronological(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)

            timestamps = immutable_history_timestamps(created.directory)

        self.assertEqual(
            [value.kind for value in timestamps],
            ["Source created", "Source updated", "Imported", "Workspace created"],
        )
        self.assertEqual(
            [value.instant for value in timestamps],
            sorted(value.instant for value in timestamps),
        )
        self.assertTrue(all(value.display.endswith(" UTC") for value in timestamps))
        for value in timestamps:
            self.assertRegex(
                value.display,
                r"^[A-Za-z ]+: \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC$",
            )

    def test_history_timestamps_keep_old_imports_compatible_without_mtime_inference(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            snapshot_path = created.directory / "provenance/import.json"
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            snapshot["schema_version"] = 1
            snapshot["legacy_job"].pop("created_at")
            snapshot["legacy_job"].pop("updated_at")
            snapshot_path.write_text(
                json.dumps(snapshot, sort_keys=True), encoding="utf-8"
            )
            snapshot_sha256 = sha256_file(snapshot_path)
            workspace_path = created.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["source"]["import_sha256"] = snapshot_sha256
            workspace["seed_inventory"][0]["sha256"] = snapshot_sha256
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )

            timestamps = immutable_history_timestamps(created.directory)

        self.assertEqual(
            [value.kind for value in timestamps], ["Imported", "Workspace created"]
        )

    def test_workspace_creation_timestamp_is_required_authoritative_data(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            workspace_path = created.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["created_at"] = "not-a-timestamp"
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "creation timestamp is missing or invalid"
            ):
                immutable_history_timestamps(created.directory)

    def test_history_timestamps_reject_import_snapshot_swap_after_workspace_load(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            snapshot_path = created.directory / "provenance/import.json"
            original = snapshot_path.read_bytes()
            original_loader = workspace_authority_module._load_json_snapshot
            calls = 0

            def swap_on_history_read(path, label):
                nonlocal calls
                calls += 1
                if calls != 2:
                    return original_loader(path, label)
                snapshot = json.loads(original)
                snapshot["imported_at"] = "2030-01-01T00:00:00+00:00"
                snapshot_path.write_text(
                    json.dumps(snapshot, sort_keys=True), encoding="utf-8"
                )
                try:
                    return original_loader(path, label)
                finally:
                    snapshot_path.write_bytes(original)

            with (
                patch(
                    "vntts.authoring.workspace_authority._load_json_snapshot",
                    side_effect=swap_on_history_read,
                ),
                patch(
                    "vntts.authoring.workspace_inspection._load_json_snapshot",
                    side_effect=swap_on_history_read,
                ),
                self.assertRaisesRegex(
                    AuthoringWorkbenchError, "import snapshot was modified"
                ),
            ):
                immutable_history_timestamps(created.directory)

    def test_version_two_import_rejects_naive_source_time_on_create_and_load(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, created = self.create_workspace(root)
            import_path = imported / "import.json"
            import_manifest = json.loads(import_path.read_text(encoding="utf-8"))
            import_manifest["legacy_job"]["created_at"] = "2026-08-16T16:00:00"
            import_path.write_text(
                json.dumps(import_manifest, sort_keys=True), encoding="utf-8"
            )

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "timezone-aware source created_at"
            ):
                create_resume_workspace(
                    imported,
                    root / "new-workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                )

            import_manifest["legacy_job"]["created_at"] = "2026-08-16T16:00:00+00:00"
            import_manifest["source"]["kind"] = (
                "reverse1999-extractor-standalone-generation"
            )
            import_path.write_text(
                json.dumps(import_manifest, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                AuthoringWorkbenchError,
                "inconsistent legacy job provenance",
            ):
                create_resume_workspace(
                    imported,
                    root / "new-workspaces",
                    story_index=fixture["job"]["story_index"],
                    voice_manifest=fixture["job"]["voice_manifest"],
                    backend="moss-tts",
                    model="model with spaces",
                    generation_profile="stable",
                    narrator_character="Rhiannon",
                )

            snapshot_path = created.directory / "provenance/import.json"
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            snapshot["legacy_job"]["created_at"] = "2026-08-16T16:00:00"
            snapshot_path.write_text(
                json.dumps(snapshot, sort_keys=True), encoding="utf-8"
            )
            snapshot_sha256 = sha256_file(snapshot_path)
            workspace_path = created.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["source"]["import_sha256"] = snapshot_sha256
            workspace["seed_inventory"][0]["sha256"] = snapshot_sha256
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "timezone-aware source created_at"
            ):
                immutable_history_timestamps(created.directory)

    def test_child_rejects_control_mutation_before_backend_construction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)
            command = generation_command(created.directory, backend="moss-tts")
            reference = created.directory / "inputs" / "voice" / "rhiannon.wav"
            reference.write_bytes(b"mutated-after-parent-preflight")

            completed = subprocess.run(command, capture_output=True, text=True)

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend"
                ) as create_backend,
                self.assertRaises(SystemExit),
            ):
                authoring_main(list(command[3:]))

            create_backend.assert_not_called()
            self.assertEqual(command[2], "vntts.authoring.cli_generation")
            self.assertEqual(completed.returncode, 2, completed.stderr)
            self.assertNotIn("Traceback", completed.stderr)
            self.assertIn("voice control inventory", completed.stderr)

    def test_child_rejects_queue_and_output_symlink_escape(self):
        for target_name in ("queue.jsonl", "generated-audio"):
            with (
                self.subTest(target_name=target_name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                _fixture, _imported, created = self.create_workspace(root)
                target = created.directory / target_name
                outside = root / f"outside-{target_name.replace('.', '-')}"
                target.rename(outside)
                symlink_or_skip(target, outside, target_is_directory=outside.is_dir())

                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "queue|generated-audio"
                ):
                    generation_control_bindings(
                        created.directory,
                        queue=created.directory / "queue.jsonl",
                        output=created.directory / "generated-audio",
                        voice_manifest=created.directory / "inputs/voice/manifest.json",
                        backend="moss-tts",
                        model="model with spaces",
                        generation_profile="stable",
                        narrator_character="Rhiannon",
                    )

    def test_child_detects_output_swap_after_backend_construction(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, _imported, created = self.create_workspace(root)
            state_path = created.directory / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["active"] = None
            state["items"] = {}
            replace_generation_state(state_path, state)
            command = generation_command(created.directory, backend="moss-tts")
            external = root / "external-output"
            external.mkdir()

            class Backend:
                name = "moss-tts"
                model_name = "model with spaces"

                def render(self, _request):
                    raise AssertionError("output identity must fail before render")

                def stop(self):
                    return None

            def swap_output(*_arguments, **_options):
                output = created.directory / "generated-audio"
                preserved = root / "preserved-output"
                shutil.move(output, preserved)
                symlink_or_skip(output, external, target_is_directory=True)
                return Backend()

            with (
                patch(
                    "vntts.authoring.cli_generation.create_backend",
                    side_effect=swap_output,
                ),
                self.assertRaises(SystemExit),
            ):
                authoring_main(list(command[3:]))

            self.assertEqual(list(external.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
