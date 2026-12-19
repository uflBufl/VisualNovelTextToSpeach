import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import vntts.authoring.terminal_conflict_workspace as terminal_workspace_module
import vntts.authoring.workbench as workbench_module
from tests.authoring_fixtures import tree_hashes
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from tests.terminal_conflict_fixtures import create_terminal_conflict_fixture
from vntts import generation_database, path_safety
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    _GenerationLease,
    load_generation_state,
    validate_authoring_publication_authority,
    validate_terminal_conflict_publication_authority,
)
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.cohort_review import _load_bound_review_workspace
from vntts.authoring.generation_manifest import approved_manifest_entries
from vntts.authoring.reconciliation import build_authoring_reconciliation
from vntts.authoring.terminal_conflict_resolution import (
    load_terminal_conflict_resolution_document,
    publish_terminal_conflict_resolution,
)
from vntts.authoring.terminal_conflict_review import (
    NEITHER_ACCEPTABLE,
    publish_terminal_conflict_review,
    record_terminal_conflict_decision,
)
from vntts.authoring.terminal_conflict_successor import (
    publish_terminal_conflict_successor,
)
from vntts.authoring.terminal_conflict_workspace import (
    merge_terminal_conflict_resolution,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    inspect_workspace,
    load_workspace_authority,
)
from vntts.process_status import process_is_alive


def _workspace_wav(workspace, queue_id):
    output = workspace / "generated-audio"
    state = generation_database.read_state(output / "generation-state.sqlite3")
    return output / state["items"][queue_id]["path"]


def _merge_wavs(root, primary, secondary, queue_id):
    resolution = root / "resolution"
    document = load_terminal_conflict_resolution_document(resolution)
    return {
        "resolution": resolution / document["resolutions"][0]["selected_audio"],
        "primary": _workspace_wav(primary, queue_id),
        "secondary": _workspace_wav(secondary, queue_id),
    }


def _is_staged_wav(path, destination):
    return (
        path.suffix == ".wav"
        and path.is_relative_to(destination)
        and "generated-audio" in path.relative_to(destination).parts
    )


class TerminalConflictWorkspaceTest(unittest.TestCase):
    def test_successor_refuses_derived_output_symlinks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            workspaces = root / "workspaces"
            created = merge_terminal_conflict_resolution(primary, successor, workspaces)
            self.assertTrue(created.created)
            self.assertFalse(
                merge_terminal_conflict_resolution(
                    primary, successor, workspaces
                ).created
            )
            destination = created.directory
            saved = destination.with_name("saved-successor")
            destination.rename(saved)
            empty = destination.with_name("empty-target")
            empty.mkdir()
            for target in (destination.with_name("missing-target"), empty, saved):
                with self.subTest(target=target.name):
                    symlink_or_skip(destination, target, target_is_directory=True)
                    before = tree_hashes(root)
                    paths = set(workspaces.iterdir())
                    with self.assertRaisesRegex(
                        AuthoringWorkbenchError, "symbolic link"
                    ):
                        merge_terminal_conflict_resolution(
                            primary, successor, workspaces
                        )
                    self.assertEqual(tree_hashes(root), before)
                    self.assertEqual(set(workspaces.iterdir()), paths)
                    self.assertTrue(destination.is_symlink())
                    self.assertEqual(destination.resolve(), target.resolve())
                    destination.unlink()
            self.assertFalse(destination.with_name("missing-target").exists())
            self.assertEqual(list(empty.iterdir()), [])

    def create_successor(self, root, authority):
        primary, secondary, queue_id, report_path = create_terminal_conflict_fixture(
            root
        )
        review_root = root / "conflict-review"
        review = publish_terminal_conflict_review(report_path, review_root)
        review_document = json.loads(review.review.read_text(encoding="utf-8"))
        case = review_document["cases"][0]
        if authority is None:
            decision = NEITHER_ACCEPTABLE
        else:
            decision = next(
                candidate["candidate_id"]
                for candidate in case["candidates"]
                if candidate["authority"] == authority
            )
        record_terminal_conflict_decision(review_root, case["case_id"], decision)
        resolution_root = root / "resolution"
        publish_terminal_conflict_resolution(review_root, resolution_root)
        successor_root = root / "successor"
        publish_terminal_conflict_successor(
            report_path, resolution_root, successor_root
        )
        return primary, secondary, queue_id, report_path, review_root, successor_root

    def source_hashes(self, root):
        return {
            key: value
            for key, value in tree_hashes(root).items()
            if not key.startswith("workspaces/")
        }

    def test_approved_and_rejected_choices_create_distinct_exact_workspaces(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for index, authority in enumerate(("approved", "rejected"), start=1):
                case_root = root / str(index)
                case_root.mkdir()
                primary, _secondary, queue_id, _report, _review, successor = (
                    self.create_successor(case_root, authority)
                )
                before = self.source_hashes(case_root)
                workspaces = case_root / "workspaces"

                created = merge_terminal_conflict_resolution(
                    primary, successor, workspaces
                )
                repeated = merge_terminal_conflict_resolution(
                    primary, successor, workspaces
                )

                self.assertTrue(created.created)
                self.assertFalse(repeated.created)
                self.assertEqual(created.directory, repeated.directory)
                document = load_workspace_authority(created.directory)[1]
                self.assertEqual(
                    document["terminal_conflict_merge"]["terminal_successor_id"],
                    json.loads(
                        (successor / "successor.json").read_text(encoding="utf-8")
                    )["successor_id"],
                )
                state = load_generation_state(
                    created.directory / "generated-audio/generation-state.sqlite3",
                    created.directory / "queue.jsonl",
                )
                item = state["items"][queue_id]
                expected = (
                    ("approved", "approved")
                    if authority == "approved"
                    else ("generated", "rejected")
                )
                self.assertEqual((item["status"], item["review_status"]), expected)
                self.assertIn("terminal_conflict_resolution", item)
                entries = approved_manifest_entries(
                    state, created.directory / "generated-audio"
                )
                self.assertFalse(
                    (created.directory / "generated-audio/manifest.json").exists()
                )
                manifest_ids = {entry["queue_id"] for entry in entries}
                self.assertEqual(queue_id in manifest_ids, authority == "approved")
                if authority == "approved":
                    manifest_item = next(
                        entry for entry in entries if entry["queue_id"] == queue_id
                    )
                    self.assertEqual(
                        manifest_item["terminal_conflict_resolution"],
                        item["terminal_conflict_resolution"],
                    )
                self.assertEqual(before, self.source_hashes(case_root))
                self.assertEqual(
                    inspect_workspace(created.directory).approved,
                    int(authority == "approved"),
                )
                refreshed = build_authoring_reconciliation(
                    created.directory, case_root / "review-bundles"
                )
                self.assertEqual(refreshed.document["terminal_conflicts"], [])

    def test_merge_binds_both_copies_of_the_same_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            primary, _, _, report, _, _ = self.create_successor(root, "approved")
            copy = root / "report-copy.json"
            copy.write_bytes(report.read_bytes() + b"\n")
            successor = root / "successor-copy"
            publish_terminal_conflict_successor(copy, root / "resolution", successor)
            result = merge_terminal_conflict_resolution(
                primary, successor, root / "merged"
            )
            self.assertTrue(result.created)

            validate = (
                terminal_workspace_module.validate_workspace_provenance_extensions
            )
            for path in (report, copy):
                with self.subTest(path=path):
                    original = path.read_bytes()

                    def replace_after_staging(*args):
                        validate(*args)
                        path.write_bytes(original + b"\n")

                    with (
                        patch.object(
                            terminal_workspace_module,
                            "validate_workspace_provenance_extensions",
                            replace_after_staging,
                        ),
                        self.assertRaises(AuthoringWorkbenchError),
                    ):
                        merge_terminal_conflict_resolution(
                            primary, successor, root / "late"
                        )
                    self.assertFalse(list((root / "late").iterdir()))
                    path.write_bytes(original)

    def test_merge_checks_each_wav_once_per_phase_and_writes_only_the_choice(self):
        for authority in ("approved", "rejected"):
            with self.subTest(authority=authority), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                primary, secondary, queue_id, _, _, successor = self.create_successor(
                    root, authority
                )
                destination = root / "merged"
                source = primary if authority == "approved" else secondary
                expected = list(
                    _merge_wavs(root, primary, secondary, queue_id).values()
                )
                for workspace in (primary, secondary):
                    expected.extend(
                        (
                            workspace / "queue.jsonl",
                            workspace / "generated-audio/generation-state.sqlite3",
                        )
                    )
                lease = source / "generated-audio/.generation-lease.json"
                acquire, write = path_safety.open_regular_candidate, Path.write_bytes
                prepared, verified, staged, written = [], [], [], []

                def track_read(path, flags):
                    wav = Path(path)
                    if wav in expected:
                        (verified if lease.exists() else prepared).append(wav)
                    elif _is_staged_wav(wav, destination):
                        staged.append(wav)
                    return acquire(path, flags)

                def track_write(path, payload):
                    if _is_staged_wav(path, destination):
                        written.append(path)
                    return write(path, payload)

                with (
                    patch.object(path_safety, "open_regular_candidate", track_read),
                    patch.object(Path, "write_bytes", track_write),
                ):
                    result = merge_terminal_conflict_resolution(
                        primary, successor, destination
                    )

                self.assertCountEqual(prepared, expected)
                self.assertCountEqual(verified, expected)
                self.assertEqual(len(written), 1)
                self.assertEqual(staged, written)
                self.assertEqual(
                    _workspace_wav(result.directory, queue_id).read_bytes(),
                    _workspace_wav(source, queue_id).read_bytes(),
                )

    def test_wav_change_under_source_leases_aborts_merge_and_cleans_up(self):
        for choice, target in (
            ("rejected", "resolution"),
            ("rejected", "secondary"),
            ("rejected", "primary"),
            ("approved", "secondary"),
        ):
            with (
                self.subTest(choice=choice, target=target),
                TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                primary, secondary, queue_id, _, _, successor = self.create_successor(
                    root, choice
                )
                destination = root / "merged"
                wav = _merge_wavs(root, primary, secondary, queue_id)[target]
                base_lease = primary / "generated-audio/.generation-lease.json"
                other_lease = secondary / "generated-audio/.generation-lease.json"
                acquire = path_safety.open_regular_candidate

                def swap(path, flags):
                    if Path(path) == wav and base_lease.exists():
                        self.assertTrue(other_lease.exists())
                        wav.write_bytes(b"changed")
                    return acquire(path, flags)

                with (
                    patch.object(path_safety, "open_regular_candidate", swap),
                    self.assertRaises(AuthoringWorkbenchError),
                ):
                    merge_terminal_conflict_resolution(primary, successor, destination)
                self.assertEqual(wav.read_bytes(), b"changed")
                self.assertFalse(base_lease.exists())
                self.assertFalse(other_lease.exists())
                self.assertFalse(list(destination.iterdir()))

    def test_late_sqlite_sidecar_on_unselected_source_blocks_merge(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            primary, secondary, _, _, _, successor = self.create_successor(
                root, "approved"
            )
            output = secondary / "generated-audio"
            sidecar = output / "generation-state.sqlite3-wal"
            acquire = path_safety.open_regular_candidate

            def redirect_before_publish(path, flags):
                if (
                    Path(path).name == "resolution.json"
                    and (output / ".generation-lease.json").exists()
                    and not sidecar.is_symlink()
                ):
                    symlink_or_skip(sidecar, root / "external")
                return acquire(path, flags)

            with (
                patch.object(
                    path_safety, "open_regular_candidate", redirect_before_publish
                ),
                self.assertRaisesRegex(AuthoringWorkbenchError, "source changed"),
            ):
                merge_terminal_conflict_resolution(primary, successor, root / "merged")
            self.assertTrue(sidecar.is_symlink())
            self.assertFalse((output / ".generation-lease.json").exists())
            self.assertFalse(list((root / "merged").iterdir()))

    def test_staged_wav_corruption_aborts_merge(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            primary, _, _, _, _, successor = self.create_successor(root, "rejected")
            destination = root / "merged"
            write = Path.write_bytes

            def corrupt(path, payload):
                if _is_staged_wav(path, destination):
                    payload = b"changed"
                return write(path, payload)

            with (
                patch.object(Path, "write_bytes", corrupt),
                self.assertRaisesRegex(AuthoringWorkbenchError, "checksum mismatch"),
            ):
                merge_terminal_conflict_resolution(primary, successor, destination)
            self.assertFalse(list(destination.iterdir()))

    def test_neither_choice_cannot_create_a_publishable_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, None)
            )
            workspaces = root / "workspaces"
            before = set(workspaces.glob("resume-*"))

            with self.assertRaisesRegex(
                AuthoringWorkbenchError, "requires a new repair hypothesis"
            ):
                merge_terminal_conflict_resolution(primary, successor, workspaces)

            self.assertEqual(set(workspaces.glob("resume-*")), before)

    def test_valid_merged_workspace_passes_canonical_publication_authority(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            merged = merge_terminal_conflict_resolution(
                primary, successor, root / "workspaces"
            ).directory
            state_path = merged / "generated-audio/generation-state.sqlite3"
            state = load_generation_state(state_path, merged / "queue.jsonl")

            with _GenerationLease(
                state_path.parent,
                state["queue_sha256"],
                process_checker=process_is_alive,
            ):
                validate_terminal_conflict_publication_authority(state_path, state)

    def test_self_consistent_successor_source_substitution_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            path = successor / "successor.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            document["source_report_id"] = "f" * 64
            document["successor_id"] = canonical_document_sha256(
                {key: value for key, value in document.items() if key != "successor_id"}
            )
            path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
            workspaces = root / "workspaces"
            before = set(workspaces.glob("resume-*"))

            with self.assertRaisesRegex(AuthoringWorkbenchError, "different reports"):
                merge_terminal_conflict_resolution(primary, successor, workspaces)

            self.assertEqual(set(workspaces.glob("resume-*")), before)

    def test_source_change_during_staging_removes_partial_workspace(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, review, successor = (
                self.create_successor(root, "rejected")
            )
            review_document = json.loads(
                (review / "review.json").read_text(encoding="utf-8")
            )
            candidate = next(
                item
                for item in review_document["cases"][0]["candidates"]
                if item["authority"] == "rejected"
            )
            state_path = Path(candidate["source_authorities"][0]["state"])
            original_validator = (
                terminal_workspace_module.validate_workspace_provenance_extensions
            )
            mutated = False

            def validate_and_mutate(workspace, document, import_snapshot):
                nonlocal mutated
                result = original_validator(workspace, document, import_snapshot)
                if not mutated and Path(workspace).name.startswith(
                    ".conflict-merge-staging-"
                ):
                    state_path.write_bytes(state_path.read_bytes() + b"\n")
                    mutated = True
                return result

            workspaces = root / "workspaces"
            before = set(workspaces.glob("resume-*"))
            with patch.object(
                terminal_workspace_module,
                "validate_workspace_provenance_extensions",
                side_effect=validate_and_mutate,
            ):
                with self.assertRaisesRegex(AuthoringWorkbenchError, "source changed"):
                    merge_terminal_conflict_resolution(primary, successor, workspaces)

            self.assertEqual(set(workspaces.glob("resume-*")), before)
            self.assertEqual(
                list(workspaces.glob(".conflict-merge-staging-*"))
                if workspaces.exists()
                else [],
                [],
            )

    def test_workspace_terminal_ledger_tamper_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            result = merge_terminal_conflict_resolution(
                primary, successor, root / "workspaces"
            )
            workspace_path = result.directory / "workspace.json"
            workspace = json.loads(workspace_path.read_text(encoding="utf-8"))
            workspace["terminal_conflict_merge"]["items"][0]["next_action"] = (
                "retain_explicit_rejection"
            )
            workspace["config_fingerprint"] = (
                workbench_module._workspace_config_fingerprint(
                    workspace["source"]["import_id"],
                    workspace["story_index"],
                    workspace["voice_manifest"],
                    workspace["narrator_character"],
                    workspace["run_config"],
                    workspace.get("carry_forward"),
                    workspace.get("outcome_merge"),
                    workspace.get("failure_reference_binding"),
                    workspace["terminal_conflict_merge"],
                )
            )
            workspace_path.write_text(
                json.dumps(workspace, sort_keys=True), encoding="utf-8"
            )

            with self.assertRaises(AuthoringWorkbenchError):
                load_workspace_authority(result.directory)

    def test_merged_workspace_is_accepted_by_cohort_authority_loader(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            result = merge_terminal_conflict_resolution(
                primary, successor, root / "workspaces"
            )
            workspace = load_workspace_authority(result.directory)[1]

            directory_path, _queue, state_path, rows = _load_bound_review_workspace(
                result.directory,
                {
                    "workspace_id": workspace["workspace_id"],
                    "workspace_config_fingerprint": workspace["config_fingerprint"],
                    "queue_sha256": hashlib.sha256(
                        (result.directory / "queue.jsonl").read_bytes()
                    ).hexdigest(),
                    "state_sha256": hashlib.sha256(
                        (
                            result.directory
                            / "generated-audio/generation-state.sqlite3"
                        ).read_bytes()
                    ).hexdigest(),
                },
                frozenset({queue_id}),
            )

            self.assertEqual(directory_path.name, workspace["workspace_id"])
            self.assertEqual(
                rows,
                {
                    queue_id: generation_database.read_state(state_path)["items"][
                        queue_id
                    ]
                },
            )

    def test_orphaned_terminal_provenance_cannot_enter_manifest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            result = merge_terminal_conflict_resolution(
                primary, successor, root / "workspaces"
            )
            merged_state = load_generation_state(
                result.directory / "generated-audio/generation-state.sqlite3"
            )
            state_path = primary / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["terminal_conflict_resolution"] = merged_state[
                "items"
            ][queue_id]["terminal_conflict_resolution"]
            replace_generation_state(state_path, state)

            load_generation_state(state_path, primary / "queue.jsonl")
            with self.assertRaisesRegex(
                BulkGenerationError, "merge ledger is missing or malformed"
            ):
                validate_authoring_publication_authority(state_path, state)

    def test_malformed_terminal_provenance_is_rejected_by_state_loader(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, queue_id, _report = create_terminal_conflict_fixture(
                root
            )
            state_path = primary / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["terminal_conflict_resolution"] = {"spoofed": True}
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(
                BulkGenerationError, "state-item provenance is malformed"
            ):
                load_generation_state(state_path, primary / "queue.jsonl")

    def test_source_generation_is_locked_through_final_workspace_rename(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, _report, _review, successor = (
                self.create_successor(root, "approved")
            )
            original_rename = terminal_workspace_module.rename_directory_no_replace
            observed = []

            def assert_source_locked(staging, destination):
                state = load_generation_state(
                    primary / "generated-audio/generation-state.sqlite3"
                )
                with self.assertRaisesRegex(
                    BulkGenerationError, "Another generation process is active"
                ):
                    with _GenerationLease(
                        primary / "generated-audio",
                        state["queue_sha256"],
                        process_checker=process_is_alive,
                    ):
                        pass
                observed.append(True)
                return original_rename(staging, destination)

            with patch.object(
                terminal_workspace_module,
                "rename_directory_no_replace",
                side_effect=assert_source_locked,
            ):
                result = merge_terminal_conflict_resolution(
                    primary, successor, root / "workspaces"
                )

            self.assertTrue(result.created)
            self.assertEqual(observed, [True])

    def test_supported_cli_applies_terminal_conflict_pipeline(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, _queue_id, report, review, _successor = (
                self.create_successor(root, "approved")
            )
            resolution = root / "cli-resolution"
            successor = root / "cli-successor"
            workspaces = root / "cli-workspaces"
            output = io.StringIO()

            with redirect_stdout(output):
                self.assertEqual(
                    authoring_main(
                        [
                            "terminal-conflict-resolution",
                            str(review),
                            str(resolution),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    authoring_main(
                        [
                            "terminal-conflict-successor",
                            str(report),
                            str(resolution),
                            str(successor),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    authoring_main(
                        [
                            "terminal-conflict-merge",
                            str(primary),
                            str(successor),
                            "--workspaces-root",
                            str(workspaces),
                        ]
                    ),
                    0,
                )

            payloads = [
                json.loads(chunk)
                for chunk in output.getvalue().replace("}\n{", "}\0{").split("\0")
            ]
            self.assertTrue(payloads[0]["created"])
            self.assertTrue(payloads[1]["created"])
            self.assertTrue(payloads[2]["created"])


if __name__ == "__main__":
    unittest.main()
