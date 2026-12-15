import json
import os
import socket
import stat
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.authoring_fixtures import tree_hashes
from tests.generation_state_fixtures import replace_generation_state
from tests.regular_file_fixtures import RegularFileGate, swap_at_acquisition
from tests.symlink_support import symlink_or_skip
from tests.terminal_conflict_fixtures import create_terminal_conflict_fixture
from vntts import generation_database, path_safety
from vntts.authoring import terminal_conflict_review as terminal_module
from vntts.authoring.advisory_lock import exclusive_advisory_lock
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.publication import AtomicPublicationError
from vntts.authoring.reconciliation import (
    build_authoring_reconciliation,
    write_authoring_reconciliation,
)
from vntts.authoring.terminal_conflict_review import (
    NEITHER_ACCEPTABLE,
    PROGRESS_LEASE_SCHEMA,
    PROGRESS_LEASE_VERSION,
    TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION,
    TerminalConflictReviewError,
    assert_terminal_conflict_review_source_authorities,
    carry_approved_cohort_terminal_conflict_decisions,
    carry_terminal_conflict_decisions,
    load_terminal_conflict_review,
    load_terminal_conflict_review_progress,
    publish_terminal_conflict_review,
    record_terminal_conflict_decision,
    validate_terminal_conflict_review_document,
)


class TerminalConflictReviewTest(unittest.TestCase):
    def test_progress_lock_cleanup_preserves_malformed_foreign_lease(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / ".progress.lock"
            path.write_bytes(b"\xff")
            terminal_module._remove_progress_lock(
                path,
                root / ".progress.lock.guard",
                terminal_module._new_progress_lease(),
            )
            self.assertEqual(path.read_bytes(), b"\xff")

    def create_fixture(self, root):
        return create_terminal_conflict_fixture(root)

    def test_review_control_reads_are_independent_of_conflict_count(self):
        counts = []
        for item_count in (1, 2):
            with TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                primary, secondary, _, report = create_terminal_conflict_fixture(
                    root, item_count=item_count
                )
                controls = [
                    workspace / name
                    for workspace in (primary, secondary)
                    for name in (
                        "queue.jsonl",
                        "generated-audio/generation-state.sqlite3",
                    )
                ]
                reads = []
                acquire = path_safety.open_regular_candidate

                def track(path, flags):
                    candidate = Path(path)
                    if candidate in controls or candidate == report:
                        reads.append(candidate)
                    return acquire(path, flags)

                with patch.object(path_safety, "open_regular_candidate", track):
                    created = publish_terminal_conflict_review(report, root / "review")
                self.assertEqual(created.case_count, item_count)
                self.assertEqual(reads.count(report), 2)
                self.assertTrue(all(path in reads for path in controls))
                counts.append([reads.count(path) for path in controls])
        self.assertEqual(counts[0], counts[1])

    def test_publish_collapses_only_identical_authorities_and_records_neither(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, secondary, queue_id, report_path = self.create_fixture(root)
            before = tree_hashes(root)
            output = root / "conflict-review"

            created = publish_terminal_conflict_review(report_path, output)
            repeated = publish_terminal_conflict_review(report_path, output)

            self.assertTrue(created.created)
            self.assertFalse(repeated.created)
            self.assertEqual(created.review_id, repeated.review_id)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            self.assertEqual(review["case_count"], 1)
            self.assertEqual(review["candidate_count"], 2)
            case = review["cases"][0]
            self.assertEqual(case["queue_id"], queue_id)
            self.assertEqual(
                {item["authority"] for item in case["candidates"]},
                {"approved", "rejected"},
            )
            self.assertEqual(
                len({item["audio_sha256"] for item in case["candidates"]}), 2
            )
            source_after_publish = {
                key: value
                for key, value in tree_hashes(root).items()
                if not key.startswith("conflict-review/")
            }
            self.assertEqual(before, source_after_publish)

            progress = record_terminal_conflict_decision(
                output, case["case_id"], NEITHER_ACCEPTABLE
            )

            self.assertEqual(progress["decisions"][0]["decision"], NEITHER_ACCEPTABLE)
            self.assertEqual(load_terminal_conflict_review(output).completed_count, 1)
            self.assertEqual(load_terminal_conflict_review_progress(output), progress)
            self.assertEqual(
                before,
                {
                    key: value
                    for key, value in tree_hashes(root).items()
                    if not key.startswith("conflict-review/")
                },
            )
            self.assertTrue(primary.is_dir())
            self.assertTrue(secondary.is_dir())

    def test_carries_only_content_identical_decision_with_predecessor_ledger(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            source = root / "source-review"
            target = root / "target-review"
            source_result = publish_terminal_conflict_review(report_path, source)
            target_result = publish_terminal_conflict_review(report_path, target)
            review = json.loads(source_result.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            chosen = case["candidates"][0]["candidate_id"]
            source_progress = record_terminal_conflict_decision(
                source, case["case_id"], chosen
            )

            carried = carry_terminal_conflict_decisions(source, target)

            self.assertEqual(
                carried["schema_version"], TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION
            )
            self.assertEqual(carried["review_id"], target_result.review_id)
            self.assertEqual(carried["decisions"], source_progress["decisions"])
            self.assertEqual(carried["carry_forward"]["case_ids"], [case["case_id"]])
            self.assertEqual(
                carried["carry_forward"]["source_review_id"], source_result.review_id
            )
            self.assertEqual(load_terminal_conflict_review(target).completed_count, 1)
            forged = json.loads((target / "progress.json").read_text(encoding="utf-8"))
            forged["schema_version"] = True
            forged.pop("carry_forward")
            (target / "progress.json").write_text(json.dumps(forged), encoding="utf-8")
            with self.assertRaisesRegex(TerminalConflictReviewError, "invalid"):
                load_terminal_conflict_review_progress(target)

            (target / "progress.json").write_text(json.dumps(carried), encoding="utf-8")
            target_progress_before = (target / "progress.json").read_bytes()
            with self.assertRaisesRegex(
                TerminalConflictReviewError, "decision identity changed"
            ):
                record_terminal_conflict_decision(
                    target, case["case_id"], NEITHER_ACCEPTABLE, overwrite=True
                )
            self.assertEqual(
                (target / "progress.json").read_bytes(), target_progress_before
            )
            with self.assertRaisesRegex(
                TerminalConflictReviewError, "already has progress"
            ):
                carry_terminal_conflict_decisions(source, target)

    def test_carry_survives_refreshed_source_state_for_same_candidate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, secondary, queue_id, report_path = self.create_fixture(root)
            source = root / "source-review"
            target = root / "target-review"
            source_result = publish_terminal_conflict_review(report_path, source)
            review = json.loads(source_result.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            chosen = case["candidates"][0]["candidate_id"]
            source_progress = record_terminal_conflict_decision(
                source, case["case_id"], chosen
            )

            state_path = secondary / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["updated_at"] = "2026-08-27T12:00:00+00:00"
            replace_generation_state(state_path, state)
            refreshed_report = build_authoring_reconciliation(
                primary, root / "review-bundles"
            )
            refreshed_report_path = root / "refreshed-reconciliation.json"
            write_authoring_reconciliation(refreshed_report, refreshed_report_path)
            publish_terminal_conflict_review(refreshed_report_path, target)

            carried = carry_terminal_conflict_decisions(source, target)

            self.assertEqual(carried["decisions"], source_progress["decisions"])
            self.assertEqual(load_terminal_conflict_review(target).completed_count, 1)
            with self.assertRaisesRegex(
                TerminalConflictReviewError, "authority changed"
            ):
                record_terminal_conflict_decision(
                    source,
                    case["case_id"],
                    case["candidates"][1]["candidate_id"],
                    overwrite=True,
                )

    def test_carries_only_exact_approved_cohort_candidate(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            approved = next(
                candidate
                for candidate in case["candidates"]
                if candidate["authority"] == "approved"
            )

            progress = carry_approved_cohort_terminal_conflict_decisions(output)

            self.assertEqual(
                progress["decisions"],
                [
                    {
                        "case_id": case["case_id"],
                        "decision": approved["candidate_id"],
                        "reviewed_at": progress["decisions"][0]["reviewed_at"],
                    }
                ],
            )
            self.assertEqual(load_terminal_conflict_review(output).completed_count, 1)

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "No exact approved cohort"
            ):
                carry_approved_cohort_terminal_conflict_decisions(output)

    def publish_cohort_cases(self, root, count, edit):
        primary, _, _, _ = create_terminal_conflict_fixture(root, item_count=count)
        database = primary / "generated-audio/generation-state.sqlite3"
        state = generation_database.read_state(database)
        cohorts = []
        for queue_id, item in state["items"].items():
            cohort = item["cohort_review"]
            cohort.update(
                decision="split",
                reviewed_samples=[
                    {"queue_id": queue_id, "audio_sha256": item["file_sha256"]}
                ],
                sample_assessments=[{"queue_id": queue_id, "assessment": "acceptable"}],
                item_review_statuses=[
                    {"queue_id": queue_id, "review_status": "approved"}
                ],
            )
            cohorts.append(cohort)
        edit(*cohorts)
        replace_generation_state(database, state)
        report = build_authoring_reconciliation(primary, root / "review-bundles")
        path = write_authoring_reconciliation(report, root / "refreshed.json")
        review = publish_terminal_conflict_review(path, root / "review")
        self.assertEqual(review.case_count, count)
        return primary / "queue.jsonl", review

    def test_cohort_carry_decodes_each_source_once_without_exact_approvals(self):
        def invalidate(heard, rejected, wrong_audio, wrong_assessment):
            heard["sample_assessments"][0]["assessment"] = "heard"
            rejected["item_review_statuses"][0]["review_status"] = "rejected"
            wrong_audio["decision"] = "accepted"
            wrong_audio["reviewed_samples"][0]["audio_sha256"] = "0" * 64
            wrong_assessment["decision"] = "accepted"
            wrong_assessment["sample_assessments"] = rejected["sample_assessments"]

        with TemporaryDirectory() as directory:
            _, review = self.publish_cohort_cases(Path(directory), 4, invalidate)
            with (
                patch.object(
                    generation_database,
                    "read_snapshot",
                    wraps=generation_database.read_snapshot,
                ) as reads,
                self.assertRaisesRegex(
                    TerminalConflictReviewError, "No exact approved"
                ),
            ):
                carry_approved_cohort_terminal_conflict_decisions(review.directory)
            self.assertEqual(reads.call_count, 2)
            self.assertEqual(len({call.args[0] for call in reads.call_args_list}), 2)
            self.assertFalse(review.progress.exists())

    def test_cohort_carry_rechecks_sources_between_decisions_and_resumes(self):
        def approve(accepted, _split):
            accepted["decision"] = "accepted"
            accepted["item_review_statuses"] = []

        with TemporaryDirectory() as directory:
            queue, review = self.publish_cohort_cases(
                Path(directory).resolve(), 2, approve
            )
            original = queue.read_bytes()
            write = terminal_module.write_json_document_no_replace

            def change_after_save(path, document, *args, **kwargs):
                result = write(path, document, *args, **kwargs)
                if path == review.progress:
                    queue.write_bytes(original + b"\n")
                return result

            with (
                patch.object(
                    terminal_module, "write_json_document_no_replace", change_after_save
                ),
                self.assertRaisesRegex(
                    TerminalConflictReviewError, "authority changed"
                ),
            ):
                carry_approved_cohort_terminal_conflict_decisions(review.directory)
            saved = load_terminal_conflict_review_progress(review.directory)
            self.assertEqual(len(saved["decisions"]), 1)

            queue.write_bytes(original)
            resumed = carry_approved_cohort_terminal_conflict_decisions(
                review.directory
            )
            self.assertIn(saved["decisions"][0], resumed["decisions"])
            self.assertCountEqual(
                [item["decision"] for item in resumed["decisions"]],
                [
                    candidate["candidate_id"]
                    for case in json.loads(review.review.read_bytes())["cases"]
                    for candidate in case["candidates"]
                    if candidate["authority"] == "approved"
                ],
            )

    def test_carried_progress_rejects_changed_predecessor(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            source = root / "source-review"
            target = root / "target-review"
            source_result = publish_terminal_conflict_review(report_path, source)
            publish_terminal_conflict_review(report_path, target)
            review = json.loads(source_result.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            first, second = [
                candidate["candidate_id"] for candidate in case["candidates"]
            ]
            record_terminal_conflict_decision(source, case["case_id"], first)
            carry_terminal_conflict_decisions(source, target)
            record_terminal_conflict_decision(
                source, case["case_id"], second, overwrite=True
            )

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "authority changed"
            ):
                load_terminal_conflict_review_progress(target)

    def test_tampered_copied_wav_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            audio = output / review["cases"][0]["candidates"][0]["audio"]
            audio.write_bytes(b"not a wav")

            with self.assertRaisesRegex(TerminalConflictReviewError, "WAV changed"):
                load_terminal_conflict_review(output)

    def create_source_review(self, root):
        primary, _, queue_id, report = self.create_fixture(root)
        published = publish_terminal_conflict_review(report, root / "conflict-review")
        review = json.loads(published.review.read_text(encoding="utf-8"))
        return primary, queue_id, review

    def test_source_authorities_reject_redirected_paths_with_identical_data(self):
        for name in ("queue.jsonl", "generated-audio"):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                primary, _, review = self.create_source_review(root)
                path = primary / name
                moved = path.rename(root / "relocated-source")
                symlink_or_skip(path, moved, target_is_directory=moved.is_dir())

                with self.assertRaises(TerminalConflictReviewError):
                    assert_terminal_conflict_review_source_authorities(review)

    def test_source_authorities_recheck_controls_after_reading_recordings(self):
        for change in ("state", "queue"):
            with self.subTest(change=change), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                primary, queue_id, review = self.create_source_review(root)
                database = primary / "generated-audio/generation-state.sqlite3"
                state = generation_database.read_state(database)
                item = state["items"][queue_id]
                wav = database.parent / item["path"]
                acquire = path_safety.open_regular_candidate
                changed = False

                def change_during_read(path, flags):
                    nonlocal changed
                    if Path(path) == wav and not changed:
                        changed = True
                        if change == "queue":
                            queue = primary / "queue.jsonl"
                            queue.write_bytes(queue.read_bytes() + b"\n")
                        else:
                            item["updated_at"] = "2026-08-27T12:00:00+00:00"
                            replace_generation_state(database, state)
                    return acquire(path, flags)

                with (
                    patch.object(
                        path_safety, "open_regular_candidate", change_during_read
                    ),
                    self.assertRaises(TerminalConflictReviewError),
                ):
                    assert_terminal_conflict_review_source_authorities(review)
                self.assertTrue(changed)

    def test_source_authority_change_blocks_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            state_path = primary / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["review_status"] = "rejected"
            state["items"][queue_id]["status"] = "generated"
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "authority changed"
            ):
                record_terminal_conflict_decision(
                    output,
                    case["case_id"],
                    case["candidates"][0]["candidate_id"],
                )

            self.assertFalse(created.progress.exists())

    def test_source_state_change_after_reconciliation_blocks_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            primary, _secondary, queue_id, report_path = self.create_fixture(root)
            state_path = primary / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["items"][queue_id]["updated_at"] = "2026-08-26T12:00:00+00:00"
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "changed after reconciliation"
            ):
                publish_terminal_conflict_review(
                    report_path,
                    root / "conflict-review",
                )

            self.assertFalse((root / "conflict-review").exists())

    def test_progress_rejects_overwrite_without_explicit_permission(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            case = review["cases"][0]
            first = case["candidates"][0]["candidate_id"]
            second = case["candidates"][1]["candidate_id"]
            record_terminal_conflict_decision(output, case["case_id"], first)

            with self.assertRaisesRegex(TerminalConflictReviewError, "already decided"):
                record_terminal_conflict_decision(output, case["case_id"], second)

            progress = record_terminal_conflict_decision(
                output, case["case_id"], second, overwrite=True
            )
            self.assertEqual(progress["decisions"][0]["decision"], second)

    def test_review_directory_symlink_is_rejected_by_read_and_write_apis(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            alias = root / "review-alias"
            symlink_or_skip(alias, output, target_is_directory=True)

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "must not be a symlink"
            ):
                load_terminal_conflict_review(alias)
            with self.assertRaisesRegex(
                TerminalConflictReviewError, "must not be a symlink"
            ):
                record_terminal_conflict_decision(
                    alias,
                    review["cases"][0]["case_id"],
                    NEITHER_ACCEPTABLE,
                )

            self.assertFalse(created.progress.exists())

    def test_interrupted_publication_removes_its_staging_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"

            with patch(
                "vntts.authoring.terminal_conflict_review._assert_source_authorities",
                side_effect=KeyboardInterrupt,
            ):
                with self.assertRaises(KeyboardInterrupt):
                    publish_terminal_conflict_review(report_path, output)

            self.assertFalse(output.exists())
            self.assertEqual(
                list(root.glob(".conflict-review.staging-*")),
                [],
            )

    def test_publication_failure_is_reported_as_a_review_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"

            with (
                patch(
                    "vntts.authoring.terminal_conflict_review.rename_directory_no_replace",
                    side_effect=AtomicPublicationError("simulated no-replace failure"),
                ),
                self.assertRaisesRegex(
                    TerminalConflictReviewError, "simulated no-replace failure"
                ),
            ):
                publish_terminal_conflict_review(report_path, output)

            self.assertFalse(output.exists())

    def test_wire_validator_rejects_more_than_two_candidates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            result = publish_terminal_conflict_review(
                report_path, root / "conflict-review"
            )
            document = json.loads(result.review.read_text(encoding="utf-8"))
            document["cases"][0]["candidates"].append(
                dict(document["cases"][0]["candidates"][0])
            )
            document["candidate_count"] += 1
            document["review_id"] = canonical_document_sha256(
                {key: value for key, value in document.items() if key != "review_id"}
            )

            with self.assertRaisesRegex(
                TerminalConflictReviewError, "exactly two candidates"
            ):
                validate_terminal_conflict_review_document(
                    document, root / "conflict-review"
                )

    def test_malformed_progress_pids_preserve_lock_and_review_without_lookup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            case_id = review["cases"][0]["case_id"]
            lock = output / ".progress.lock"
            (output / ".progress.lock.guard").write_bytes(b"\0")
            for pid in (True, False, 0, -1, 42.0, "42", None, 0x100000000, 10**100):
                lock.write_bytes(
                    json.dumps(
                        {
                            "schema": PROGRESS_LEASE_SCHEMA,
                            "schema_version": PROGRESS_LEASE_VERSION,
                            "pid": pid,
                            "hostname": socket.gethostname(),
                            "lease_id": "malformed-owner",
                            "process_started_at": "recorded-start",
                        },
                        indent=2,
                    ).encode()
                    + b"\n"
                )
                before = tree_hashes(output)
                with (
                    self.subTest(pid=pid),
                    patch.object(
                        terminal_module, "process_is_alive", return_value=False
                    ) as alive,
                    patch.object(
                        terminal_module, "process_started_at", return_value="own-start"
                    ) as started,
                    self.assertRaisesRegex(
                        TerminalConflictReviewError,
                        "Unrecognized terminal conflict progress lock",
                    ),
                ):
                    record_terminal_conflict_decision(
                        output, case_id, NEITHER_ACCEPTABLE
                    )
                alive.assert_not_called()
                started.assert_called_once_with(os.getpid())
                self.assertEqual(tree_hashes(output), before)

    def test_foreign_windows_dword_progress_lease_stays_recognized_and_blocks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            lock = output / ".progress.lock"
            lock.write_bytes(
                json.dumps(
                    {
                        "schema": PROGRESS_LEASE_SCHEMA,
                        "schema_version": PROGRESS_LEASE_VERSION,
                        "pid": 0xFFFFFFFF,
                        "hostname": "foreign-" + socket.gethostname(),
                        "lease_id": "windows-owner",
                    },
                    indent=2,
                ).encode()
                + b"\n"
            )
            (output / ".progress.lock.guard").write_bytes(b"\0")
            before = tree_hashes(output)
            with (
                patch("vntts.authoring.generation_lease.native_os", "posix"),
                patch.object(terminal_module, "process_is_alive") as alive,
                patch.object(
                    terminal_module, "process_started_at", return_value="own-start"
                ) as started,
                self.assertRaisesRegex(
                    TerminalConflictReviewError,
                    "Another terminal conflict decision is being saved",
                ),
            ):
                record_terminal_conflict_decision(
                    output, review["cases"][0]["case_id"], NEITHER_ACCEPTABLE
                )
            alive.assert_not_called()
            started.assert_called_once_with(os.getpid())
            self.assertEqual(tree_hashes(output), before)

    def test_dead_progress_lease_is_archived_and_review_continues(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            lock = output / ".progress.lock"
            lock.write_text(
                json.dumps(
                    {
                        "schema": PROGRESS_LEASE_SCHEMA,
                        "schema_version": PROGRESS_LEASE_VERSION,
                        "pid": 999999,
                        "hostname": socket.gethostname(),
                        "process_started_at": "stale",
                        "lease_id": "dead-owner",
                        "started_at": "2026-08-26T12:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )

            with patch(
                "vntts.authoring.terminal_conflict_review.process_is_alive",
                return_value=False,
            ):
                progress = record_terminal_conflict_decision(
                    output,
                    review["cases"][0]["case_id"],
                    NEITHER_ACCEPTABLE,
                )

            self.assertEqual(len(progress["decisions"]), 1)
            self.assertFalse(lock.exists())
            self.assertEqual(len(list(output.glob(".progress.lock.interrupted-*"))), 1)

    @unittest.skipUnless(
        hasattr(os, "mkfifo") and hasattr(os, "O_NONBLOCK"), "POSIX FIFO"
    )
    def test_progress_lease_captures_refuse_fifo_and_recover(self):
        for selected_call in (1, 2):
            with self.subTest(capture=selected_call), TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
                sources_before = tree_hashes(root)
                output = root / "conflict-review"
                created = publish_terminal_conflict_review(report_path, output)
                case_id = json.loads(created.review.read_bytes())["cases"][0]["case_id"]
                lock = output / ".progress.lock"
                payload = json.dumps(
                    {
                        "schema": PROGRESS_LEASE_SCHEMA,
                        "schema_version": PROGRESS_LEASE_VERSION,
                        "pid": 999999,
                        "hostname": socket.gethostname(),
                        "process_started_at": "stale",
                        "lease_id": "dead-owner",
                        "started_at": "2026-08-26T12:00:00+00:00",
                    }
                ).encode()
                lock.write_bytes(payload)
                lock.chmod(0o444)
                guard = output / ".progress.lock.guard"
                guard.write_bytes(b"\0")
                guard_inode = guard.stat().st_ino
                before = tree_hashes(root)
                original = terminal_module.read_regular_bytes
                calls, refused = [], []

                def refuse_capture(path):
                    if path != lock:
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

                error_type = (
                    OSError if selected_call == 2 else TerminalConflictReviewError
                )
                label = (
                    "regular file"
                    if selected_call == 2
                    else "Unrecognized terminal conflict progress lock"
                )
                with patch.object(
                    terminal_module, "process_is_alive", return_value=False
                ):
                    with (
                        patch.object(
                            terminal_module, "read_regular_bytes", refuse_capture
                        ),
                        self.assertRaisesRegex(error_type, label) as caught,
                    ):
                        record_terminal_conflict_decision(
                            output, case_id, NEITHER_ACCEPTABLE
                        )
                    self.assertEqual(len(calls), selected_call)
                    self.assertEqual(len(refused), 1)
                    self.assertIs(
                        caught.exception
                        if selected_call == 2
                        else caught.exception.__cause__,
                        refused[0],
                    )
                    self.assertEqual(tree_hashes(root), before)
                    self.assertEqual(stat.S_IMODE(lock.stat().st_mode), 0o444)
                    self.assertFalse(list(output.glob(".progress.lock.interrupted-*")))
                    progress = record_terminal_conflict_decision(
                        output, case_id, NEITHER_ACCEPTABLE
                    )
                self.assertEqual(progress["decisions"][0]["case_id"], case_id)
                self.assertEqual(
                    load_terminal_conflict_review_progress(output), progress
                )
                self.assertFalse(lock.exists())
                archives = list(output.glob(".progress.lock.interrupted-*"))
                self.assertEqual(len(archives), 1)
                self.assertEqual(archives[0].read_bytes(), payload)
                after = tree_hashes(root)
                self.assertEqual(
                    {path: after[path] for path in sources_before}, sources_before
                )
                self.assertEqual(guard.stat().st_ino, guard_inode)

    def test_progress_lease_write_failure_leaves_no_partial_lock(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            case_id = json.loads(created.review.read_text(encoding="utf-8"))["cases"][
                0
            ]["case_id"]
            lock = output / ".progress.lock"

            with (
                patch(
                    "vntts.authoring.authority.os.fsync",
                    side_effect=OSError("injected fsync failure"),
                ),
                self.assertRaisesRegex(
                    TerminalConflictReviewError, "injected fsync failure"
                ),
            ):
                record_terminal_conflict_decision(output, case_id, NEITHER_ACCEPTABLE)

            self.assertFalse(lock.exists())
            progress = record_terminal_conflict_decision(
                output, case_id, NEITHER_ACCEPTABLE
            )
            self.assertEqual(progress["decisions"][0]["case_id"], case_id)
            self.assertFalse(lock.exists())

    def test_live_progress_lease_blocks_concurrent_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            (output / ".progress.lock").write_text(
                json.dumps(
                    {
                        "schema": PROGRESS_LEASE_SCHEMA,
                        "schema_version": PROGRESS_LEASE_VERSION,
                        "pid": 1234,
                        "hostname": socket.gethostname(),
                        "process_started_at": "same-start",
                        "lease_id": "live-owner",
                        "started_at": "2026-08-26T12:00:00+00:00",
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch(
                    "vntts.authoring.terminal_conflict_review.process_is_alive",
                    return_value=True,
                ),
                patch(
                    "vntts.authoring.terminal_conflict_review.process_started_at",
                    return_value="same-start",
                ),
                self.assertRaisesRegex(
                    TerminalConflictReviewError,
                    "Another terminal conflict decision is being saved",
                ),
            ):
                record_terminal_conflict_decision(
                    output,
                    review["cases"][0]["case_id"],
                    NEITHER_ACCEPTABLE,
                )

    def test_progress_recovery_guard_blocks_a_successor_writer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report_path = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report_path, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))

            with (
                exclusive_advisory_lock(output / ".progress.lock.guard"),
                self.assertRaisesRegex(
                    TerminalConflictReviewError,
                    "Another terminal conflict decision is being saved",
                ),
            ):
                record_terminal_conflict_decision(
                    output,
                    review["cases"][0]["case_id"],
                    NEITHER_ACCEPTABLE,
                )

            self.assertFalse((output / ".progress.lock").exists())

    def test_progress_lease_schema_version_requires_exact_integer(self):
        value = {
            "schema": PROGRESS_LEASE_SCHEMA,
            "schema_version": True,
            "pid": 1,
            "hostname": "host",
            "lease_id": "lease",
        }
        self.assertFalse(terminal_module._is_stored_progress_lease(value))

    def test_candidate_metadata_uses_checksum_bound_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, report = self.create_fixture(root)
            output = root / "conflict-review"
            created = publish_terminal_conflict_review(report, output)
            review = json.loads(created.review.read_text(encoding="utf-8"))
            candidate = review["cases"][0]["candidates"][0]
            audio = output / candidate["audio"]
            probe = terminal_module.pcm16_mono_layout

            def replace_before_decode(source):
                audio.write_bytes(b"replaced after checksum")
                return probe(source)

            with patch.object(
                terminal_module,
                "pcm16_mono_layout",
                side_effect=replace_before_decode,
            ):
                terminal_module._validate_candidate_audio(
                    candidate, output, candidate["audio_sha256"]
                )
            self.assertEqual(audio.read_bytes(), b"replaced after checksum")


if __name__ == "__main__":
    unittest.main()
