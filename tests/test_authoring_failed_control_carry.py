import hashlib
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.authoring_fixtures import assert_single_voice_route_load
from tests.generation_state_fixtures import replace_generation_state
from tests.missing_voice_reuse_fixtures import create_missing_voice_reuse_workspace
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring import failed_control_carry as carry_module
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import load_generation_state
from vntts.authoring.failed_control_carry import (
    FailedControlCarryError,
    carry_failed_controls,
)
from vntts.authoring.workbench import create_resume_workspace, load_workspace_authority
from vntts.document_identity import sha256_file


class AuthoringFailedControlCarryTest(unittest.TestCase):
    def create_source_and_target(self, root, *, target_narrator="Centurion"):
        fixture, imported, base = create_missing_voice_reuse_workspace(root)
        base_workspace = json.loads((base / "workspace.json").read_text())
        run = base_workspace["run_config"]
        policy = {
            "schema_version": 1,
            "mode": "narrator_roles",
            "roles": ["Aderyn"],
        }
        source = create_resume_workspace(
            imported,
            root / "workspaces",
            story_index=base / "inputs/story-index.jsonl",
            voice_manifest=base / "inputs/voice/manifest.json",
            narrator_character="Centurion",
            backend=run["backend"],
            model=run["model"],
            generation_profile=run["generation_profile"],
            missing_voice_policy=policy,
            failure_repair_policy=run["failure_repair_policy"],
        ).directory
        source_state_path = source / "generated-audio/generation-state.sqlite3"
        source_state = generation_database.read_state(source_state_path)
        source_state["items"][fixture["queue_id"]] = {
            "status": "failed",
            "attempts": 3,
            "last_error": "Generated WAV failed speech-silence validation",
        }
        replace_generation_state(source_state_path, source_state)

        target_voice = root / f"target-voice-{target_narrator}"
        shutil.copytree(source / "inputs/voice", target_voice)
        manifest_path = target_voice / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        (target_voice / "experimental.wav").write_bytes(b"experimental")
        manifest["voices"].append(
            {
                "character": "Experimental Hotelier",
                "speaker": "experimental-hotelier",
                "references": ["experimental.wav"],
            }
        )
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        target = create_resume_workspace(
            imported,
            root / "workspaces",
            story_index=source / "inputs/story-index.jsonl",
            voice_manifest=manifest_path,
            narrator_character=target_narrator,
            backend=run["backend"],
            model=run["model"],
            generation_profile=run["generation_profile"],
            missing_voice_policy=policy,
            failure_repair_policy=run["failure_repair_policy"],
        ).directory
        return fixture, source, target

    def test_prepares_failed_routes_from_one_load_per_workspace(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(Path(directory))
            _, source_document, _ = load_workspace_authority(source)
            _, target_document, _ = load_workspace_authority(target)
            capture = carry_module._capture_carry_controls(
                source / "queue.jsonl",
                target / "queue.jsonl",
                source / "generated-audio/generation-state.sqlite3",
                target / "generated-audio/generation-state.sqlite3",
                sha256_file(source / "queue.jsonl"),
            )
            queue_id = fixture["queue_id"]
            before = canonical_document_sha256(capture.target_state)
            with assert_single_voice_route_load(
                self, queue_id, (source, source_document), (target, target_document)
            ):
                proposal = carry_module._prepare_carry_controls(
                    source,
                    source_document,
                    target,
                    target_document,
                    capture,
                    (queue_id,),
                )
            self.assertEqual(canonical_document_sha256(capture.target_state), before)
            self.assertEqual(proposal.base_state_id, before)
            self.assertIsNot(proposal.state["items"], capture.target_state["items"])
            self.assertIs(
                proposal.state["items"][queue_id],
                capture.source_state["items"][queue_id],
            )
            record = proposal.records[0]
            self.assertEqual(record["effective_voice_character"], "Repair voice")
            self.assertEqual(
                record["reference_sha256s"],
                [sha256_file(source / "inputs/voice/rhiannon.wav")],
            )

    def test_carries_exact_failed_item_and_is_idempotent(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(Path(directory))
            with patch.object(
                carry_module,
                "write_generation_state",
                wraps=carry_module.write_generation_state,
            ) as write:
                first = carry_failed_controls(source, target, (fixture["queue_id"],))
            self.assertEqual(
                write.call_args.kwargs,
                {"changed_items": (fixture["queue_id"],), "controls_unchanged": True},
            )
            second = carry_failed_controls(source, target, (fixture["queue_id"],))
            source_state = load_generation_state(
                source / "generated-audio/generation-state.sqlite3",
                source / "queue.jsonl",
            )
            target_state = load_generation_state(
                target / "generated-audio/generation-state.sqlite3",
                target / "queue.jsonl",
            )
            report = json.loads(first.report.read_text(encoding="utf-8"))

        self.assertTrue(first.created)
        self.assertFalse(second.created)
        self.assertEqual(first.carry_id, second.carry_id)
        self.assertEqual(
            target_state["items"][fixture["queue_id"]],
            source_state["items"][fixture["queue_id"]],
        )
        self.assertEqual(len(report["items"]), 1)
        self.assertIn("no audio", report["authority"])

    def test_voice_change_after_route_selection_prevents_publication(self):
        for role, linked in (("source", False), ("target", False), ("source", True)):
            with (
                self.subTest(role=role, linked=linked),
                TemporaryDirectory() as directory,
            ):
                fixture, source, target = self.create_source_and_target(Path(directory))
                state = target / "generated-audio/generation-state.sqlite3"
                before = state.read_bytes()
                original = carry_module._prepare_carry_controls
                reference = (
                    source if role == "source" else target
                ) / "inputs/voice/rhiannon.wav"

                def replace_reference(*args, **kwargs):
                    proposal = original(*args, **kwargs)
                    if linked:
                        moved = Path(directory) / "same-bytes.wav"
                        reference.rename(moved)
                        symlink_or_skip(reference, moved)
                    else:
                        reference.write_bytes(b"changed")
                    return proposal

                with (
                    patch.object(
                        carry_module,
                        "_prepare_carry_controls",
                        side_effect=replace_reference,
                    ),
                    self.assertRaisesRegex(
                        FailedControlCarryError, role + " voice input changed"
                    ),
                ):
                    carry_failed_controls(source, target, (fixture["queue_id"],))
                self.assertEqual(state.read_bytes(), before)
                self.assertFalse(
                    (state.parent / carry_module.FAILED_CONTROL_CARRY_FILENAME).exists()
                )

    def test_state_change_after_capture_cannot_publish_or_overwrite(self):
        for role in ("source", "target"):
            with self.subTest(role=role), TemporaryDirectory() as directory:
                fixture, source, target = self.create_source_and_target(Path(directory))
                source_state_path = source / "generated-audio/generation-state.sqlite3"
                target_state_path = target / "generated-audio/generation-state.sqlite3"
                changed_path = (
                    source_state_path if role == "source" else target_state_path
                )
                changed = generation_database.read_state(changed_path)
                changed["items"][fixture["queue_id"]] = {
                    "status": "failed",
                    "attempts": 1,
                    "last_error": "external update",
                }
                target_before = target_state_path.read_bytes()
                original_route = carry_module._route_reference_identity
                routes = 0

                def change_after_route(*arguments, **keywords):
                    nonlocal routes
                    result = original_route(*arguments, **keywords)
                    routes += 1
                    if routes == 2:
                        replace_generation_state(changed_path, changed)
                    return result

                with (
                    patch.object(
                        carry_module,
                        "_route_reference_identity",
                        side_effect=change_after_route,
                    ),
                    self.assertRaisesRegex(
                        FailedControlCarryError, role + " generation state changed"
                    ),
                ):
                    carry_failed_controls(source, target, (fixture["queue_id"],))
                self.assertFalse(
                    (
                        target_state_path.parent
                        / carry_module.FAILED_CONTROL_CARRY_FILENAME
                    ).exists()
                )
                if role == "source":
                    self.assertEqual(target_state_path.read_bytes(), target_before)
                else:
                    self.assertEqual(
                        generation_database.read_state(target_state_path), changed
                    )

    def test_existing_report_rechecks_source_after_validation(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(Path(directory))
            first = carry_failed_controls(source, target, (fixture["queue_id"],))
            report_before = first.report.read_bytes()
            source_path = source / "generated-audio/generation-state.sqlite3"
            changed = generation_database.read_state(source_path)
            changed["items"][fixture["queue_id"]]["last_error"] = "external update"
            original_validate = carry_module._validate_existing_report

            def change_after_validation(*arguments):
                original_validate(*arguments)
                replace_generation_state(source_path, changed)

            with (
                patch.object(
                    carry_module,
                    "_validate_existing_report",
                    side_effect=change_after_validation,
                ),
                self.assertRaisesRegex(
                    FailedControlCarryError, "source generation state changed"
                ),
            ):
                carry_failed_controls(source, target, (fixture["queue_id"],))
            self.assertEqual(first.report.read_bytes(), report_before)

    def test_carry_preserves_legacy_state_and_captured_source_checksum(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(Path(directory))
            path = source / "generated-audio/generation-state.sqlite3"
            document = generation_database.read_state(path)
            document["schema"] = "vntts.authoring-generation-state"
            replace_generation_state(path, document)
            payload = path.read_bytes()
            result = carry_failed_controls(source, target, (fixture["queue_id"],))
            report = json.loads(result.report.read_text())
            target_state = load_generation_state(
                target / "generated-audio/generation-state.sqlite3",
                target / "queue.jsonl",
            )
            self.assertEqual(
                report["source_state_sha256"], hashlib.sha256(payload).hexdigest()
            )
            self.assertEqual(
                target_state["items"][fixture["queue_id"]],
                document["items"][fixture["queue_id"]],
            )
            self.assertEqual(path.read_bytes(), payload)

    def test_rejects_changed_effective_reference(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(
                Path(directory), target_narrator="Adult Aderyn"
            )
            state_path = target / "generated-audio/generation-state.sqlite3"
            before = state_path.read_bytes()
            with self.assertRaisesRegex(
                FailedControlCarryError, "changes the effective reference"
            ):
                carry_failed_controls(source, target, (fixture["queue_id"],))
            self.assertEqual(state_path.read_bytes(), before)
            self.assertFalse(
                (
                    state_path.parent / carry_module.FAILED_CONTROL_CARRY_FILENAME
                ).exists()
            )

    def test_rejects_different_existing_target_item(self):
        with TemporaryDirectory() as directory:
            fixture, source, target = self.create_source_and_target(Path(directory))
            state_path = target / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][fixture["queue_id"]] = {
                "status": "failed",
                "attempts": 1,
                "last_error": "different",
            }
            replace_generation_state(state_path, state)
            with self.assertRaisesRegex(FailedControlCarryError, "already different"):
                carry_failed_controls(source, target, (fixture["queue_id"],))


if __name__ == "__main__":
    unittest.main()
