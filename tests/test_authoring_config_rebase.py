import copy
import hashlib
import json
import os
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from vntts_artifacts.file_integrity import sha256_file
from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    expected_voice_generation_queue_id,
    write_voice_generation_queue,
)

import vntts.authoring.config_rebase as config_rebase_module
import vntts.authoring.generation_manifest as generation_manifest
import vntts.authoring.workspace_authority as workspace_authority
import vntts.voices as voices
from tests.authoring_fixtures import (
    assert_single_voice_route_load,
    create_carry_source_workspace,
    write_carry_target_manifest,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from vntts import generation_database, path_safety
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    load_generation_state,
    validate_authoring_publication_authority,
)
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.config_rebase import (
    REBASE_PENDING_KNOWN_ROLE_REUSE,
    _failure_reference_route,
    _known_role_reuse_requeues_rejection,
    _prior_config_rebase_target_route,
    _target_route_status,
    rebase_workspace_config,
    validate_config_rebase_workspace,
)
from vntts.authoring.generation_fallback import (
    authorize_live_fallback,
)
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.authoring.generation_review import review_generation_item
from vntts.authoring.queue_extension import publish_additive_generation_queue
from vntts.authoring.reviewed_waveform_publication import (
    create_reviewed_waveform_publication_workspace,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    create_resume_workspace,
    load_workbench_projection_data,
    load_workspace_authority,
)
from vntts.authoring.workspace_state import (
    cached_workspace_generation_state,
    shared_workspace_state_reads,
)


def _tree_hashes(root):
    root = Path(root)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.endswith(".guard")
    }


def _prepare(
    root,
    *,
    target_reference_payloads=None,
    source_queue_override=None,
    review_status="approved",
    item_count=1,
):
    fixture, imported, source = create_carry_source_workspace(
        root, queue_voice_override=source_queue_override, item_count=item_count
    )
    review_generation_item(
        source.directory / "generated-audio" / "generation-state.sqlite3",
        fixture["queue_id"],
        review_status,
    )
    target_manifest = write_carry_target_manifest(
        root,
        rhiannon_payloads=target_reference_payloads,
    )
    target = create_resume_workspace(
        imported,
        root / "workspaces",
        story_index=fixture["job"]["story_index"],
        voice_manifest=target_manifest,
        backend="moss-tts",
        model="model with spaces",
        generation_profile="stable",
        narrator_character="Rhiannon",
    )
    return fixture, source.directory, target.directory


def _source_wav(source, queue_id):
    output = source / "generated-audio"
    state = load_generation_state(
        output / "generation-state.sqlite3", source / "queue.jsonl"
    )
    return output / state["items"][queue_id]["path"]


@contextmanager
def _rebase_audio_fixture(root, pending, *, item_count=1):
    status = "rejected" if pending else "approved"
    fixture, source, target = _prepare(
        root, review_status=status, item_count=item_count
    )
    wav = _source_wav(source, fixture["queue_id"])
    if pending:
        with patch.object(
            config_rebase_module,
            "_known_role_reuse_requeues_rejection",
            side_effect=lambda queue_id, *_: queue_id == fixture["queue_id"],
        ):
            yield source, target, wav
    else:
        yield source, target, wav


def _share_recording(output, items):
    first = next(iter(items.values()))
    shared = f"audio/{first['file_sha256']}.wav"
    (output / shared).write_bytes((output / first["path"]).read_bytes())
    for item in items.values():
        item["path"] = shared
    return shared


class AuthoringConfigRebaseTest(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_existing_composition_input_hash_refuses_fifo_without_writing_and_recovers(
        self,
    ):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            destination = root / "composition.json"
            payload = b"captured composition input"
            destination.write_bytes(payload)
            destination.chmod(0o444)
            mode = destination.stat().st_mode
            digest = hashlib.sha256(payload).hexdigest()
            original = config_rebase_module.sha256_file
            refused = []

            def checksum(path):
                self.assertEqual(path, destination)
                gate: RegularFileGate = {"path": destination, "armed": True}
                with (
                    swap_at_acquisition(self, gate),
                    self.assertRaisesRegex(OSError, "regular file") as caught,
                ):
                    original(path)
                refused.append(caught.exception)
                raise caught.exception

            with (
                patch.object(config_rebase_module, "sha256_file", checksum),
                self.assertRaisesRegex(OSError, "regular file") as caught,
            ):
                config_rebase_module._write_audio_event_composition_input(
                    destination, payload, digest
                )
            self.assertEqual(len(refused), 1)
            self.assertIs(caught.exception, refused[0])
            self.assertEqual(destination.read_bytes(), payload)
            self.assertEqual(destination.stat().st_mode, mode)
            self.assertEqual(list(root.iterdir()), [destination])
            with patch.object(Path, "write_bytes") as write:
                config_rebase_module._write_audio_event_composition_input(
                    destination, payload, digest
                )
                conflict = b"conflicting composition input"
                with self.assertRaisesRegex(AuthoringWorkbenchError, "input conflicts"):
                    config_rebase_module._write_audio_event_composition_input(
                        destination, conflict, hashlib.sha256(conflict).hexdigest()
                    )
                write.assert_not_called()
            self.assertEqual(destination.read_bytes(), payload)

    def test_missing_rebase_manifest_fails_before_publishing_workspace(self):
        for missing_side in ("source", "target"):
            with (
                self.subTest(missing_side=missing_side),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                _fixture, source, target = _prepare(root)
                before = _tree_hashes(root)
                original = config_rebase_module.load_workspace_voice_snapshot
                missing = source if missing_side == "source" else target

                def select(directory, workspace, **options):
                    if directory == missing:
                        return None
                    return original(directory, workspace, **options)

                with (
                    patch.object(
                        config_rebase_module,
                        "load_workspace_voice_snapshot",
                        side_effect=select,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "bound voice manifest"
                    ),
                ):
                    rebase_workspace_config(source, target, root / "rebased")
                self.assertEqual(_tree_hashes(root), before)
                self.assertEqual(list((root / "rebased").iterdir()), [])

    def test_final_rechecks_translate_io_errors_and_clean_up(self):
        for verifier_name in (
            "_assert_workspace_authority_snapshots",
            "_assert_rebase_snapshots",
        ):
            with (
                self.subTest(verifier=verifier_name),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                _fixture, source, target = _prepare(root)
                before = _tree_hashes(root)
                verifier = getattr(config_rebase_module, verifier_name)
                failure = PermissionError("final authority is unreadable")

                def fail_final_hash(*args, **kwargs):
                    with patch.object(
                        config_rebase_module, "sha256_file", side_effect=failure
                    ):
                        return verifier(*args, **kwargs)

                with (
                    patch.object(
                        config_rebase_module, verifier_name, side_effect=fail_final_hash
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "final authority is unreadable"
                    ) as caught,
                ):
                    rebase_workspace_config(source, target, root / "rebased")

                self.assertIs(caught.exception.__cause__, failure)
                self.assertEqual(_tree_hashes(root), before)
                self.assertEqual(list((root / "rebased").iterdir()), [])
                self.assertFalse(list(root.rglob(".generation-lease.json")))

    def test_projected_item_keeps_nested_evidence_and_detaches_workflow_fields(self):
        source = {
            "quality": {"samples": [1, 2]},
            "carry_forward": {"source_workspace_id": "original"},
            "live_fallback": {"evidence": {"attempts": 2}},
        }
        original = copy.deepcopy(source)
        projected = config_rebase_module._project_source_item(
            source, exclude_live_fallback=True
        )
        self.assertEqual(projected, {"quality": source["quality"]})
        self.assertIs(projected["quality"], source["quality"])
        projected["config_rebase"] = {"source_workspace_id": "new"}
        self.assertEqual(source, original)

    def test_rebase_projects_the_captured_target_state(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(
                root, item_count=2
            )
            review_generation_item(
                source.directory / "generated-audio/generation-state.sqlite3",
                fixture["queue_id"],
                "approved",
            )
            target = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=write_carry_target_manifest(root),
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
            ).directory
            state_path = target / "generated-audio/generation-state.sqlite3"
            original = state_path.read_bytes()
            original_state = generation_database.read_snapshot(original)
            retained_id = next(
                queue_id
                for queue_id in original_state["items"]
                if queue_id != fixture["queue_id"]
            )
            replacement = copy.deepcopy(original_state)
            replacement["items"][retained_id]["model"] = "foreign-target-model"
            replace_generation_state(state_path, replacement)
            replacement_payload = state_path.read_bytes()
            try:
                load_generation_state(state_path, target / "queue.jsonl")
            finally:
                state_path.write_bytes(original)
            load_state = config_rebase_module.load_generation_state
            captures = []

            def read_replacement(path, *arguments, **keywords):
                captures.append(Path(path).resolve())
                if Path(path).resolve() != state_path.resolve():
                    return load_state(path, *arguments, **keywords)
                path.write_bytes(replacement_payload)
                try:
                    return load_state(path, *arguments, **keywords)
                finally:
                    path.write_bytes(original)

            with patch.object(
                config_rebase_module,
                "load_generation_state",
                side_effect=read_replacement,
            ):
                output = rebase_workspace_config(
                    source.directory, target, root / "rebased"
                ).directory
            self.assertTrue(captures)
            self.assertNotIn(state_path.resolve(), captures)
            published = load_generation_state(
                output / "generated-audio/generation-state.sqlite3",
                output / "queue.jsonl",
            )
            workspace = load_workspace_authority(output)[1]
            provenance = (
                output / "provenance/config-rebase/target-root/generation-state.sqlite3"
            )
            self.assertEqual(
                published["items"][retained_id], original_state["items"][retained_id]
            )
            self.assertEqual(provenance.read_bytes(), original)
            self.assertEqual(
                workspace["config_rebase"]["target_state_sha256"],
                hashlib.sha256(original).hexdigest(),
            )
            self.assertEqual(state_path.read_bytes(), original)
            self.assertFalse(list((root / "rebased").glob(".config-rebase-staging-*")))

    def test_ledger_requires_integer_version_and_retains_legacy_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(root)
            output = rebase_workspace_config(source, target, root / "rebased").directory
            _directory, current, _digest = load_workspace_authority(output)
            saved = load_generation_state(
                output / "generated-audio/generation-state.sqlite3",
                output / "queue.jsonl",
            )
            for version in (1, 2, 3, 4):
                workspace = copy.deepcopy(current)
                state = copy.deepcopy(saved)
                ledger = workspace["config_rebase"]
                ledger["schema_version"] = version
                if version < 4:
                    ledger["queue_sha256"] = ledger.pop("target_queue_sha256")
                    ledger.pop("source_queue_sha256")
                for record in ledger["items"]:
                    if version < 3:
                        record.pop("successor_state")
                    if version < 2:
                        record.pop("target_route_status")
                    state["items"][record["queue_id"]]["config_rebase"] = {
                        key: value for key, value in record.items() if key != "queue_id"
                    }
                with self.subTest(version=version):
                    validate_config_rebase_workspace(output, workspace, state)
                for invalid in (True, float(version), [], {}, None, "1"):
                    with self.subTest(version=version, invalid=invalid):
                        ledger["schema_version"] = invalid
                        with self.assertRaisesRegex(
                            AuthoringWorkbenchError,
                            "Workspace config rebase ledger is malformed",
                        ):
                            validate_config_rebase_workspace(output, workspace, state)

    def test_rebase_replaces_inherited_target_overlay_in_config_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            carried = create_resume_workspace(
                next((root / "imports").glob("legacy-*")),
                root / "derived",
                story_index=fixture["job"]["story_index"],
                voice_manifest=target / "inputs/voice/manifest.json",
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
                carry_forward_from=source,
                carry_forward_characters=("Rhiannon",),
            ).directory
            self.assertIn("carry_forward", load_workspace_authority(carried)[1])
            output = rebase_workspace_config(
                source, carried, root / "rebased"
            ).directory
            _directory, workspace, _digest = load_workspace_authority(output)
            state = load_generation_state(
                output / "generated-audio/generation-state.sqlite3",
                output / "queue.jsonl",
            )
            self.assertNotIn("carry_forward", workspace)
            validate_config_rebase_workspace(output, workspace, state)
            self.assertFalse(
                rebase_workspace_config(source, carried, root / "rebased").created
            )

    def test_rebases_terminal_base_items_onto_strict_additive_queue(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, imported, source = create_carry_source_workspace(root)
            review_generation_item(
                source.directory / "generated-audio/generation-state.sqlite3",
                fixture["queue_id"],
                "approved",
            )
            text = "A newly classified partial source cue."
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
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
            target = create_resume_workspace(
                imported,
                root / "workspaces",
                story_index=fixture["job"]["story_index"],
                voice_manifest=write_carry_target_manifest(root),
                generation_queue=combined,
                backend="moss-tts",
                model="model with spaces",
                generation_profile="stable",
                narrator_character="Rhiannon",
            )

            result = rebase_workspace_config(
                source.directory, target.directory, root / "workspaces"
            )
            repeated = rebase_workspace_config(
                source.directory, target.directory, root / "workspaces"
            )
            workspace = json.loads(
                (result.directory / "workspace.json").read_text(encoding="utf-8")
            )
            state = load_generation_state(
                result.directory / "generated-audio/generation-state.sqlite3",
                result.directory / "queue.jsonl",
            )

            self.assertTrue(result.created)
            self.assertFalse(repeated.created)
            self.assertEqual(repeated.directory, result.directory)
            self.assertEqual(workspace["config_rebase"]["schema_version"], 4)
            self.assertNotEqual(
                workspace["config_rebase"]["source_queue_sha256"],
                workspace["config_rebase"]["target_queue_sha256"],
            )
            self.assertEqual(
                state["items"][fixture["queue_id"]]["review_status"], "approved"
            )
            self.assertNotIn(added["queue_id"], state["items"])
            validate_config_rebase_workspace(result.directory, workspace, state)

    def test_historical_failure_reference_uses_checksum_bound_repair_route(self):
        queue_id = "line:historical-reference"
        result = {
            "voice_character": "Selected failure reference exact",
            "source_reference_binding": {
                "schema_version": 1,
                "queue_id": queue_id,
                "source_voice_character": "Narrator",
                "synthesis_voice_character": "Selected failure reference exact",
                "queue_voice_overrides_sha256": "1" * 64,
            },
            "failure_repair": {
                "schema_version": 1,
                "strategy": "offline_fallback_backend",
                "source_failure": {
                    "source_voice_reference": {
                        "character": "Selected failure reference exact",
                        "speaker": "failure-reference:exact",
                        "aliases": [],
                        "references": ["3" * 64, "2" * 64],
                    }
                },
            },
        }

        self.assertEqual(
            _failure_reference_route(
                None,
                SimpleNamespace(queue_id=queue_id),
                result,
            ),
            (
                ("Selected failure reference exact", ("2" * 64, "3" * 64)),
                "Narrator",
            ),
        )

    def test_chained_rebase_uses_the_immediate_predecessor_target_route(self):
        result = {
            "voice_character": "Historical voice absent from current manifest",
            "config_rebase": {
                "target_effective_character": "Current selected route",
                "target_reference_sha256s": ["1" * 64, "2" * 64],
            },
        }

        self.assertEqual(
            _prior_config_rebase_target_route(result),
            ("Current selected route", ("1" * 64, "2" * 64)),
        )

    def test_chained_rebase_rejects_malformed_predecessor_target_route(self):
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "target reference SHA-256"
        ):
            _prior_config_rebase_target_route(
                {
                    "config_rebase": {
                        "target_effective_character": "Current selected route",
                        "target_reference_sha256s": ["not-a-digest"],
                    }
                }
            )

    def test_chained_retired_rejection_uses_its_preserved_source_route(self):
        result = {
            "config_rebase": {
                "source_effective_character": "Retired exact variant",
                "source_reference_sha256s": ["1" * 64],
                "target_effective_character": "Aderyn",
                "target_reference_sha256s": [],
                "target_route_status": "retired_rejected",
            }
        }

        self.assertEqual(
            _prior_config_rebase_target_route(result),
            ("Retired exact variant", ("1" * 64,)),
        )

    def test_retired_route_preserves_only_exact_rejection(self):
        queue_id = "line:child"
        source_route = ("Child variant", ("1" * 64,))
        target_route = ("Aderyn", ("2" * 64,))
        retirement = (
            {
                "variant_id": "child-variant",
                "source_reference_plan_sha256": "3" * 64,
                "voice_character": "Child variant",
                "reference_sha256": "1" * 64,
                "queue_ids": [queue_id],
                "reason": "real_story_quality_failure",
            },
        )

        self.assertEqual(
            _target_route_status(
                queue_id,
                "generated",
                "rejected",
                source_route,
                target_route,
                retirement,
            ),
            "retired_rejected",
        )
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "changes the effective reference"
        ):
            _target_route_status(
                queue_id,
                "approved",
                "approved",
                source_route,
                target_route,
                retirement,
            )
        self.assertEqual(
            _target_route_status(
                queue_id,
                "generated",
                "rejected",
                source_route,
                ("Aderyn", ()),
                retirement,
            ),
            "retired_rejected",
        )

    def test_known_role_reuse_preserves_exact_rejection_as_history(self):
        queue_id = "line:aderyn-rejected"
        source_item_sha256 = "4" * 64
        source_route = ("Adult Aderyn", ("1" * 64,))
        target_route = ("Rhiannon", ("2" * 64, "3" * 64))
        binding = {
            "reuse_voice_character": "Rhiannon",
            "reuse_reference_sha256s": ["2" * 64, "3" * 64],
            "source_rejected_state_item_sha256s": {queue_id: source_item_sha256},
        }

        self.assertEqual(
            _target_route_status(
                queue_id,
                "generated",
                "rejected",
                source_route,
                target_route,
                (),
                binding,
                source_item_sha256,
            ),
            "known_role_reuse_rejected",
        )
        self.assertTrue(
            _known_role_reuse_requeues_rejection(
                queue_id,
                "generated",
                "rejected",
                target_route,
                "known_role_reuse_rejected",
                {
                    **binding,
                    "queue_voice_overrides": {queue_id: "Rhiannon"},
                },
                source_item_sha256,
            )
        )
        self.assertEqual(
            REBASE_PENDING_KNOWN_ROLE_REUSE, "pending_after_known_role_reuse"
        )
        self.assertFalse(
            _known_role_reuse_requeues_rejection(
                queue_id,
                "generated",
                "rejected",
                target_route,
                "known_role_reuse_rejected",
                {
                    **binding,
                    "queue_voice_overrides": {queue_id: "Rhiannon"},
                },
                "5" * 64,
            )
        )
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "changes the effective reference"
        ):
            _target_route_status(
                queue_id,
                "generated",
                "rejected",
                source_route,
                target_route,
                (),
                binding,
                "5" * 64,
            )
        self.assertEqual(
            _prior_config_rebase_target_route(
                {
                    "config_rebase": {
                        "source_effective_character": "Adult Aderyn",
                        "source_reference_sha256s": ["1" * 64],
                        "target_effective_character": "Rhiannon",
                        "target_reference_sha256s": ["2" * 64, "3" * 64],
                        "target_route_status": "known_role_reuse_rejected",
                    }
                }
            ),
            source_route,
        )

    def test_allows_distinct_variant_labels_bound_to_same_reference_bytes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(
                root,
                source_queue_override="Source reference Rhiannon exact-variant",
            )

            result = rebase_workspace_config(source, target, root / "workspaces")
            state = load_generation_state(
                result.directory / "generated-audio" / "generation-state.sqlite3",
                result.directory / "queue.jsonl",
            )
            authority = state["items"][fixture["queue_id"]]["config_rebase"]
            self.assertEqual(
                authority["source_effective_character"],
                "Source reference Rhiannon exact-variant",
            )
            self.assertEqual(authority["target_effective_character"], "Rhiannon")
            self.assertTrue(
                set(authority["source_reference_sha256s"]).issubset(
                    authority["target_reference_sha256s"]
                )
            )

    def test_cli_publishes_config_rebase_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(root)
            stdout = StringIO()

            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "rebase-workspace-config",
                        str(source),
                        str(target),
                        "--workspaces-root",
                        str(root / "workspaces"),
                    ]
                )

            self.assertEqual(exit_code, 0)
            result = json.loads(stdout.getvalue())
            self.assertTrue(result["created"])
            self.assertTrue(Path(result["directory"]).is_dir())

    def test_cli_preserves_ascii_escaped_workspace_output_bytes(self):
        with TemporaryDirectory(prefix="рабочая-область-") as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(root)
            stdout = StringIO()

            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "rebase-workspace-config",
                        str(source),
                        str(target),
                        "--workspaces-root",
                        str(root / "рабочие-области"),
                    ]
                )

            self.assertEqual(exit_code, 0)
            published = next((root / "рабочие-области").iterdir()).resolve()
            expected = json.dumps(
                {"created": True, "directory": str(published)},
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            )
            self.assertEqual(stdout.getvalue(), f"{expected}\n")
            self.assertIn("\\u", stdout.getvalue())

    def test_selects_rebase_routes_from_one_load_per_workspace(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = _prepare(
                Path(directory), source_queue_override="Studio voice"
            )
            selection = config_rebase_module._select_rebase_authorities(source, target)
            queue_id = fixture["queue_id"]
            with assert_single_voice_route_load(
                self,
                queue_id,
                (source, selection.source_document),
                (target, selection.target_document),
            ):
                routes = config_rebase_module._select_rebase_routes(selection, None)

            for root, routing in ((source, routes.source), (target, routes.target)):
                self.assertEqual(routing.overrides[queue_id], "Repair voice")
                self.assertEqual(
                    routing.registry.resolve(routing.overrides[queue_id]).references,
                    (root / "inputs/failure-reference-binding/selected.wav",),
                )

    def test_rebase_checks_each_voice_once_across_distinct_queue_items(self):
        with TemporaryDirectory() as directory:
            _, source, target = _prepare(Path(directory))
            selection = config_rebase_module._select_rebase_authorities(source, target)
            routes = config_rebase_module._select_rebase_routes(selection, None)
            with (
                patch.object(
                    voices,
                    "_validate_voice_reference_ownership",
                    wraps=voices._validate_voice_reference_ownership,
                ) as ownership,
                patch.object(
                    config_rebase_module,
                    "sha256_file",
                    wraps=config_rebase_module.sha256_file,
                ) as digest,
            ):
                for queue_id in ("first", "second"):
                    item = SimpleNamespace(
                        queue_id=queue_id,
                        speaker="Rhiannon",
                        voice_character="Rhiannon",
                    )
                    before, after = config_rebase_module._projected_routes(
                        selection, routes, item, {}
                    )
                    self.assertEqual(before, after)
                self.assertCountEqual(
                    [call.args[0].reference_root for call in ownership.call_args_list],
                    [source / "inputs/voice", target / "inputs/voice"],
                )
                digest.assert_not_called()

    def test_projection_reuses_the_queue_loaded_for_state_validation(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = _prepare(Path(directory), item_count=2)
            selection = config_rebase_module._select_rebase_authorities(source, target)
            routes = config_rebase_module._select_rebase_routes(selection, None)
            with patch.object(
                VoiceGenerationQueue,
                "from_bytes",
                wraps=VoiceGenerationQueue.from_bytes,
            ) as load:
                state = config_rebase_module._load_rebase_state(selection)
                load.assert_called_once()
                projected, _ = config_rebase_module._project_terminal_state(
                    selection, state, routes
                )
            load.assert_called_once()
            self.assertEqual(
                state.target, generation_database.read_state(state.target_path)
            )
            self.assertEqual(
                state.source, generation_database.read_state(state.source_path)
            )
            self.assertIn("config_rebase", projected["items"][fixture["queue_id"]])
            for key, row in state.target_items.items():
                if key != fixture["queue_id"]:
                    self.assertIs(projected["items"][key], row)

    def test_rebase_rechecks_each_queue_after_selection_even_when_identical(self):
        for side in ("source", "target"):
            with self.subTest(side=side), TemporaryDirectory() as directory:
                root = Path(directory)
                _, source, target = _prepare(root)
                select = config_rebase_module._select_rebase_authorities

                def change_queue(*args, **kwargs):
                    selection = select(*args, **kwargs)
                    path = (source if side == "source" else target) / "queue.jsonl"
                    path.write_bytes(path.read_bytes() + b"\n")
                    return selection

                with (
                    patch.object(
                        config_rebase_module,
                        "_select_rebase_authorities",
                        side_effect=change_queue,
                    ),
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError, "queue changed during capture"
                    ),
                ):
                    rebase_workspace_config(source, target, root / "rebased")
                self.assertEqual(list((root / "rebased").iterdir()), [])

    @contextmanager
    def _assert_wav_reads(self, *transferred, audit_only=()):
        # Count below both read_regular_bytes and the streaming checksum reader.
        acquire = path_safety.open_regular_candidate
        verify = config_rebase_module._assert_rebase_snapshots
        expected = (*transferred, *audit_only)
        opened = []

        def track(path, flags):
            if Path(path) in expected:
                opened.append(Path(path))
            return acquire(path, flags)

        def recheck(snapshots):
            self.assertCountEqual(opened, expected)
            opened.clear()
            verify(snapshots)
            self.assertCountEqual(opened, transferred)

        with (
            patch.object(path_safety, "open_regular_candidate", track),
            patch.object(
                config_rebase_module, "_assert_rebase_snapshots", side_effect=recheck
            ) as final,
        ):
            yield
        final.assert_called_once()

    def test_rebase_reads_source_wav_once_for_carry_and_pending_history(self):
        for pending in (False, True):
            with (
                self.subTest(pending=pending),
                TemporaryDirectory() as directory,
                _rebase_audio_fixture(Path(directory), pending, item_count=2) as (
                    source,
                    target,
                    wav,
                ),
            ):
                root = Path(directory)
                output = source / "generated-audio"
                items = generation_database.read_state(
                    output / "generation-state.sqlite3"
                )["items"]
                unused = next(
                    output / item["path"]
                    for item in items.values()
                    if item["review_status"] == "pending_review"
                )
                retained = target / unused.relative_to(source)
                replaced = target / wav.relative_to(source)
                with self._assert_wav_reads(
                    wav, retained, audit_only=(unused, replaced)
                ):
                    result = rebase_workspace_config(source, target, root / "rebased")
                self.assertEqual(
                    (result.directory / retained.relative_to(target)).read_bytes(),
                    retained.read_bytes(),
                )
                destination = result.directory
                if pending:
                    destination /= "provenance/config-rebase/source-root"
                copied = destination / wav.relative_to(source)
                self.assertEqual(copied.read_bytes(), wav.read_bytes())

    def test_rebase_preserves_distinct_decisions_sharing_a_recording(self):
        for pending in (False, True):
            with (
                self.subTest(pending=pending),
                TemporaryDirectory() as directory,
                _rebase_audio_fixture(Path(directory), pending, item_count=2) as (
                    source,
                    target,
                    _,
                ),
            ):
                root = Path(directory)
                output = source / "generated-audio"
                database = output / "generation-state.sqlite3"
                state = generation_database.read_state(database)
                items = state["items"]
                shared = _share_recording(output, items)
                replace_generation_state(database, state)
                other = next(
                    key
                    for key, item in items.items()
                    if item["review_status"] == "pending_review"
                )
                review_generation_item(database, other, "approved")
                with self._assert_wav_reads(output / shared):
                    result = rebase_workspace_config(source, target, root / "rebased")
                workspace = load_workspace_authority(result.directory)[1]
                ledger = workspace["config_rebase"]["items"]
                self.assertCountEqual([row["queue_id"] for row in ledger], items)
                published = result.directory / "generated-audio"
                state = load_generation_state(
                    published / "generation-state.sqlite3",
                    result.directory / "queue.jsonl",
                )
                self.assertEqual(
                    {key: item["path"] for key, item in state["items"].items()},
                    dict.fromkeys([other] if pending else items, shared),
                )
                self.assertEqual(list(published.rglob("*.wav")), [published / shared])
                if pending:
                    history = (
                        result.directory
                        / "provenance/config-rebase/source-root/generated-audio"
                    )
                    self.assertEqual(
                        (history / shared).read_bytes(), (output / shared).read_bytes()
                    )

    def test_rebase_audits_unused_source_and_replaced_target_recordings(self):
        for side, damage in product(
            ("source", "target"), ("quality", "speech", "checksum", "bytes")
        ):
            with (
                self.subTest(side=side, damage=damage),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory)
                fixture, source, target = _prepare(root, item_count=2)
                output = (source if side == "source" else target) / "generated-audio"
                database = output / "generation-state.sqlite3"
                state = generation_database.read_state(database)
                items = state["items"]
                queue_id = fixture["queue_id"]
                if side == "source":
                    queue_id = next(key for key in items if key != fixture["queue_id"])
                item = items[queue_id]
                message = "Generated WAV checksum mismatch"
                if damage == "bytes":
                    (output / item["path"]).write_bytes(b"changed")
                else:
                    _share_recording(output, items)
                    if damage == "quality":
                        item["quality"]["sample_count"] += 1
                        message = "Generated WAV quality sample_count mismatch"
                    elif damage == "speech":
                        item["speech_quality"]["leading_silence_seconds"] += 1
                        message = "Generated WAV speech quality mismatch"
                    else:
                        item["file_sha256"] = "0" * 64
                    replace_generation_state(database, state)

                with self.assertRaisesRegex(AuthoringWorkbenchError, message) as caught:
                    rebase_workspace_config(source, target, root / "rebased")
                self.assertIn(queue_id, str(caught.exception))
                self.assertEqual(list((root / "rebased").iterdir()), [])

    def test_rebase_rejects_a_missing_terminal_digest_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            database = source / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(database)
            del state["items"][fixture["queue_id"]]["file_sha256"]
            replace_generation_state(database, state)
            with self.assertRaisesRegex(AuthoringWorkbenchError, "file_sha256"):
                rebase_workspace_config(source, target, root / "rebased")
            self.assertEqual(list((root / "rebased").iterdir()), [])

    def test_rebase_reads_shared_pending_history_once_per_validation(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        _, source, target = _prepare(root, item_count=2, review_status="rejected")
        database = source / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(database)
        shared = _share_recording(database.parent, state["items"])
        for item in state["items"].values():
            item["review_status"] = "rejected"
        replace_generation_state(database, state)
        with patch.object(
            config_rebase_module,
            "_known_role_reuse_requeues_rejection",
            return_value=True,
        ):
            base = rebase_workspace_config(source, target, root / "rebased").directory
            history = (
                base / "provenance/config-rebase/source-root/generated-audio" / shared
            )
            with patch.object(
                path_safety,
                "open_regular_candidate",
                wraps=path_safety.open_regular_candidate,
            ) as opens:
                load_workspace_authority(base)
            self.assertEqual(
                [Path(c.args[0]) for c in opens.call_args_list].count(history), 1
            )
            history.write_bytes(b"modified")
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "pending-history WAV changed"
            ):
                load_workspace_authority(base)

    def test_rebased_recordings_are_read_once_per_audit_and_rechecked_at_publish(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        _, source, target = _prepare(root, item_count=2)
        database = source / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(database)
        items = state["items"]
        shared = _share_recording(database.parent, items)
        for item in items.values():
            item.update(status="approved", review_status="approved")
        replace_generation_state(database, state)
        rebased = root / "rebased"
        destinations = root / "published"
        acquire = path_safety.open_regular_candidate
        opened = []

        def track(path, flags):
            candidate = Path(path)
            if candidate.name == Path(shared).name:
                if candidate.is_relative_to(rebased):
                    opened.append("base")
                elif candidate.is_relative_to(destinations):
                    opened.append("successor")
            return acquire(path, flags)

        with patch.object(path_safety, "open_regular_candidate", track):
            base = rebase_workspace_config(source, target, rebased).directory
            self.assertEqual(opened, ["base"])
            opened.clear()
            load_workspace_authority(base)
            self.assertEqual(opened, ["base"])
            opened.clear()
            result = create_reviewed_waveform_publication_workspace(base, destinations)
            self.assertEqual(opened, ["base", "successor", "base"])
            with shared_workspace_state_reads():
                for _ in range(2):
                    opened.clear()
                    load_workspace_authority(result.directory)
                    self.assertEqual(opened, ["successor"])

        persisted = base / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(persisted)
        second = list(state["items"].values())[1]
        second["quality"]["sample_count"] += 1
        replace_generation_state(persisted, state)
        with self.assertRaisesRegex(AuthoringWorkbenchError, "sample_count mismatch"):
            load_workspace_authority(base)

    def test_rebase_rechecks_wavs_even_when_the_ui_has_the_exact_state(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, source, target = _prepare(root, item_count=2)
        base = rebase_workspace_config(source, target, root / "rebased").directory
        database = base / "generated-audio/generation-state.sqlite3"
        later = next(
            key
            for key in generation_database.read_state(database)["items"]
            if key != fixture["queue_id"]
        )
        review_generation_item(database, later, "approved")
        published = create_reviewed_waveform_publication_workspace(
            base, root / "published"
        ).directory
        with shared_workspace_state_reads():
            _, workspace, _ = load_workspace_authority(published)
            _, state, _, _ = cached_workspace_generation_state(published, workspace)
            for key in (fixture["queue_id"], later):
                wav = published / "generated-audio" / state["items"][key]["path"]
                original = wav.read_bytes()
                stat = wav.stat()
                wav.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                os.utime(wav, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                if key == fixture["queue_id"]:
                    with self.assertRaisesRegex(AuthoringWorkbenchError, "WAV changed"):
                        validate_config_rebase_workspace(published, workspace, state)
                with self.assertRaisesRegex(
                    AuthoringWorkbenchError, "checksum mismatch"
                ):
                    load_workspace_authority(published)
                wav.write_bytes(original)

    def test_rebase_audits_audio_after_reading_input_controls(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        fixture, source, target = _prepare(root)
        base = rebase_workspace_config(source, target, root / "rebased").directory
        wav = _source_wav(base, fixture["queue_id"])
        validate = workspace_authority._validate_workspace_input_config

        def swap(*args):
            validate(*args)
            wav.write_bytes(b"changed")

        with (
            patch.object(workspace_authority, "_validate_workspace_input_config", swap),
            self.assertRaisesRegex(AuthoringWorkbenchError, "checksum mismatch"),
        ):
            load_workspace_authority(base)

    def test_projection_reads_the_current_catalog_once_and_checks_the_archive_separately(
        self,
    ):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        _, source, target = _prepare(root)
        rebased = rebase_workspace_config(source, target, root / "rebased").directory
        acquire = path_safety.open_regular_candidate
        for directory in (target, rebased):
            current = directory / "inputs/voice"
            archive = directory / "provenance/config-rebase/source-root/inputs/voice"
            opened = []

            def track(path, flags):
                if Path(path).is_relative_to(current) or Path(path).is_relative_to(
                    archive
                ):
                    opened.append(Path(path))
                return acquire(path, flags)

            with (
                self.subTest(directory=directory.name),
                patch.object(path_safety, "open_regular_candidate", track),
                patch.object(
                    generation_manifest,
                    "validate_voice_manifest",
                    wraps=generation_manifest.validate_voice_manifest,
                ) as parse,
                patch.object(
                    voices.CharacterVoiceRegistry,
                    "from_validated_manifest",
                    wraps=voices.CharacterVoiceRegistry.from_validated_manifest,
                ) as catalog,
                patch(
                    "vntts.authoring.workspace_authority.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
                patch(
                    "vntts.authoring.workbench_contracts.reusable_file_signature",
                    return_value=(1,) * 6,
                ),
            ):
                projection = load_workbench_projection_data(directory)
            parse.assert_called_once()
            catalog.assert_called_once()
            self.assertCountEqual(
                opened,
                [
                    path
                    for parent in (current, archive)
                    for path in parent.rglob("*")
                    if path.is_file()
                ],
            )
            projection.verify_voice_controls()
        archived = archive / "rhiannon.wav"
        archived.write_bytes(b"edited")
        with self.assertRaisesRegex(
            AuthoringWorkbenchError, "voice reference snapshot was modified"
        ):
            load_workbench_projection_data(rebased)

    def test_rebase_reuses_only_freshly_audited_wav_digests(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            output = rebase_workspace_config(source, target, root / "rebased").directory
            workspace = load_workspace_authority(output)[1]
            state_path = output / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            item = state["items"][fixture["queue_id"]]
            wav = state_path.parent / item["path"]
            with patch.object(
                config_rebase_module,
                "sha256_file",
                wraps=config_rebase_module.sha256_file,
            ) as digest:
                validate_config_rebase_workspace(output, workspace)
            self.assertNotIn(wav, [call.args[0] for call in digest.call_args_list])

            wav.write_bytes(b"changed")
            with self.assertRaisesRegex(AuthoringWorkbenchError, "WAV changed"):
                validate_config_rebase_workspace(output, workspace, state)
            with self.assertRaises(BulkGenerationError):
                validate_config_rebase_workspace(output, workspace)

    def test_rebase_compares_the_audited_digest_with_the_ledger(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            output = rebase_workspace_config(source, target, root / "rebased").directory
            workspace = load_workspace_authority(output)[1]
            state_path = output / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            item = state["items"][fixture["queue_id"]]
            workspace["config_rebase"]["items"][0]["audio_sha256"] = "0" * 64
            item["config_rebase"]["audio_sha256"] = "0" * 64
            replace_generation_state(state_path, state)
            with self.assertRaisesRegex(AuthoringWorkbenchError, "WAV changed"):
                validate_config_rebase_workspace(output, workspace)

    def test_rebases_exact_terminal_item_without_mutating_authorities(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            source_before = _tree_hashes(source)
            target_before = _tree_hashes(target)

            result = rebase_workspace_config(source, target, root / "workspaces")
            repeated = rebase_workspace_config(source, target, root / "workspaces")

            self.assertTrue(result.created)
            self.assertFalse(repeated.created)
            self.assertEqual(repeated.directory, result.directory)
            self.assertEqual(_tree_hashes(source), source_before)
            self.assertEqual(_tree_hashes(target), target_before)
            _loaded_directory, workspace, _workspace_sha256 = load_workspace_authority(
                result.directory
            )
            state = load_generation_state(
                result.directory / "generated-audio" / "generation-state.sqlite3",
                result.directory / "queue.jsonl",
            )
            item = state["items"][fixture["queue_id"]]
            self.assertEqual(item["review_status"], "approved")
            self.assertEqual(item["status"], "approved")
            self.assertEqual(
                item["config_rebase"]["source_effective_character"], "Rhiannon"
            )
            self.assertEqual(
                item["config_rebase"]["target_effective_character"], "Rhiannon"
            )
            self.assertEqual(len(workspace["config_rebase"]["items"]), 1)
            self.assertEqual(
                sha256_file(result.directory / "generated-audio" / item["path"]),
                item["file_sha256"],
            )
            self.assertEqual(
                len(
                    approved_manifest_entries(
                        state, result.directory / "generated-audio"
                    )
                ),
                1,
            )
            self.assertFalse(
                (result.directory / "generated-audio/manifest.json").exists()
            )

    def test_does_not_recursively_revalidate_authority_under_owned_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(root)
            original_loader = config_rebase_module.load_workspace_authority

            def reject_recursive_load_while_owned(path):
                resolved = Path(path).resolve()
                if (resolved / "generated-audio/.generation-lease.json").exists():
                    raise AssertionError(
                        "workspace authority was recursively loaded under its own lease"
                    )
                return original_loader(path)

            with patch.object(
                config_rebase_module,
                "load_workspace_authority",
                side_effect=reject_recursive_load_while_owned,
            ):
                result = rebase_workspace_config(source, target, root / "workspaces")

            self.assertTrue(result.created)

    def test_validation_allows_only_ledger_bound_later_terminal_overlay(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            result = rebase_workspace_config(source, target, root / "workspaces")
            workspace = json.loads(
                (result.directory / "workspace.json").read_text(encoding="utf-8")
            )
            state = load_generation_state(
                result.directory / "generated-audio/generation-state.sqlite3",
                result.directory / "queue.jsonl",
            )
            queue_id = fixture["queue_id"]
            extension = {
                "source_workspace_id": result.directory.name,
                "source_state_sha256": "1" * 64,
                "source_item_sha256": "2" * 64,
                "audio_sha256": state["items"][queue_id]["file_sha256"],
                "status": "approved",
                "review_status": "approved",
                "selected_candidate_id": "3" * 64,
                "next_action": "apply_selected_approved_outcome",
            }
            state["items"][queue_id]["terminal_conflict_resolution"] = extension

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "item projection changed"
            ):
                validate_config_rebase_workspace(result.directory, workspace, state)

            workspace["terminal_conflict_merge"] = {
                "items": [{"queue_id": queue_id, **extension}]
            }
            validate_config_rebase_workspace(result.directory, workspace, state)
            state["items"][queue_id].pop("config_rebase")
            validate_config_rebase_workspace(result.directory, workspace, state)
            state["items"][queue_id].pop("terminal_conflict_resolution")
            workspace.pop("terminal_conflict_merge")
            state["items"][queue_id]["outcome_merge"] = extension
            workspace["outcome_merge"] = {
                "items": [{"queue_id": queue_id, **extension}]
            }
            validate_config_rebase_workspace(result.directory, workspace, state)
            state["items"][queue_id]["config_rebase"] = {"changed": True}
            with self.assertRaisesRegex(AuthoringWorkbenchError, "state item changed"):
                validate_config_rebase_workspace(result.directory, workspace, state)

    def test_validation_allows_exact_rejected_live_fallback_extension(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root, review_status="rejected")
            result = rebase_workspace_config(source, target, root / "workspaces")
            state_path = result.directory / "generated-audio/generation-state.sqlite3"
            queue_path = result.directory / "queue.jsonl"
            authorize_live_fallback(
                state_path,
                queue_path,
                fixture["queue_id"],
                reason="generated_audio_rejected",
                model="pocket-tts",
            )
            workspace = json.loads(
                (result.directory / "workspace.json").read_text(encoding="utf-8")
            )
            state = load_generation_state(state_path, queue_path)

            validate_config_rebase_workspace(result.directory, workspace, state)
            state["items"][fixture["queue_id"]]["quality"]["peak"] = 0.25
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "item projection changed"
            ):
                validate_config_rebase_workspace(result.directory, workspace, state)
            state = load_generation_state(state_path, queue_path)
            state["items"][fixture["queue_id"]]["live_fallback"][
                "previous_result_sha256"
            ] = "0" * 64
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "live fallback base changed"
            ):
                validate_config_rebase_workspace(result.directory, workspace, state)

    def test_chained_rebase_preserves_exact_rejected_live_fallback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root, review_status="rejected")
            first = rebase_workspace_config(source, target, root / "workspaces")
            first_state_path = (
                first.directory / "generated-audio/generation-state.sqlite3"
            )
            queue_path = first.directory / "queue.jsonl"
            authorize_live_fallback(
                first_state_path,
                queue_path,
                fixture["queue_id"],
                reason="generated_audio_rejected",
                model="pocket-tts",
            )
            first_state = load_generation_state(first_state_path, queue_path)
            fallback = first_state["items"][fixture["queue_id"]]["live_fallback"]

            second = rebase_workspace_config(
                first.directory, target, root / "workspaces"
            )
            second_workspace = json.loads(
                (second.directory / "workspace.json").read_text(encoding="utf-8")
            )
            second_state = load_generation_state(
                second.directory / "generated-audio/generation-state.sqlite3",
                second.directory / "queue.jsonl",
            )
            item = second_state["items"][fixture["queue_id"]]

            self.assertEqual(item["live_fallback"], fallback)
            self.assertNotEqual(
                item["config_rebase"],
                first_state["items"][fixture["queue_id"]]["config_rebase"],
            )
            validate_config_rebase_workspace(
                second.directory, second_workspace, second_state
            )
            item["live_fallback"]["previous_result_sha256"] = "0" * 64
            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "carried live fallback changed"
            ):
                validate_config_rebase_workspace(
                    second.directory, second_workspace, second_state
                )

    def test_rejects_changed_reference_bytes_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(
                root,
                target_reference_payloads=(b"different-one", b"different-two"),
            )

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "omits source reference bytes"
            ):
                rebase_workspace_config(source, target, root / "workspaces")

            self.assertFalse(
                any(
                    path.name.startswith("resume-")
                    and path.resolve() not in {source.resolve(), target.resolve()}
                    for path in (root / "workspaces").iterdir()
                )
            )

    def test_rejects_reference_replaced_between_route_selection_and_copy(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, source, target = _prepare(root)
            project = config_rebase_module._project_terminal_state

            def replace_input(*args, **kwargs):
                result = project(*args, **kwargs)
                (source / "inputs/voice/rhiannon.wav").write_bytes(b"changed")
                return result

            with (
                patch.object(
                    config_rebase_module,
                    "_project_terminal_state",
                    side_effect=replace_input,
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "voice input changed"),
            ):
                rebase_workspace_config(source, target, root / "rebased")
            self.assertEqual(list((root / "rebased").iterdir()), [])

    def test_rejects_source_wav_changed_between_projection_and_copy(self):
        for pending in (False, True):
            with self.subTest(pending=pending), TemporaryDirectory() as directory:
                root = Path(directory)
                project = config_rebase_module._project_terminal_state

                def replace_wav(*args, **kwargs):
                    result = project(*args, **kwargs)
                    wav.write_bytes(b"changed")
                    return result

                with (
                    _rebase_audio_fixture(root, pending) as (source, target, wav),
                    patch.object(
                        config_rebase_module,
                        "_project_terminal_state",
                        side_effect=replace_wav,
                    ),
                    patch.object(
                        config_rebase_module,
                        "write_generation_state",
                        wraps=config_rebase_module.write_generation_state,
                    ) as write_state,
                    self.assertRaisesRegex(
                        AuthoringWorkbenchError,
                        "Generated WAV checksum mismatch",
                    ),
                ):
                    rebase_workspace_config(source, target, root / "rebased")
                write_state.assert_not_called()
                self.assertEqual(list((root / "rebased").iterdir()), [])

    def test_rejects_source_wav_mutation_during_staging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, target = _prepare(root)
            wav = _source_wav(source, fixture["queue_id"])
            stage_output = config_rebase_module._stage_rebase_output

            def mutate_after_staging(*args, **kwargs):
                result = stage_output(*args, **kwargs)
                wav.write_bytes(wav.read_bytes() + b"changed")
                return result

            try:
                with patch.object(
                    config_rebase_module,
                    "_stage_rebase_output",
                    side_effect=mutate_after_staging,
                ):
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "source changed during publication"
                    ):
                        rebase_workspace_config(source, target, root / "workspaces")
            finally:
                wav.write_bytes(wav.read_bytes()[: -len(b"changed")])

    def test_orphaned_rebase_provenance_has_no_publication_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fixture, source, _target = _prepare(root)
            state_path = source / "generated-audio" / "generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            item = state["items"][fixture["queue_id"]]
            item["config_rebase"] = {
                "source_item_sha256": "1" * 64,
                "audio_sha256": item["file_sha256"],
            }
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(
                BulkGenerationError, "canonical workspace ledger"
            ):
                validate_authoring_publication_authority(state_path, state)

    def test_tampered_snapshot_invalidates_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _fixture, source, target = _prepare(root)
            result = rebase_workspace_config(source, target, root / "workspaces")
            snapshot = (
                result.directory
                / "provenance"
                / "config-rebase"
                / "source-root"
                / "workspace.json"
            )
            snapshot.write_bytes(snapshot.read_bytes() + b"\n")

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "source workspace snapshot changed"
            ):
                load_workspace_authority(result.directory)


if __name__ == "__main__":
    unittest.main()
