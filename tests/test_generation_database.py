import copy
import json
import os
import sqlite3
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import Context, copy_context
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.symlink_support import symlink_or_skip
from vntts import generation_database as database
from vntts.document_identity import canonical_document_sha256, sha256_file
from vntts.support import PerformanceLog, performance_operation_id


def item(line="one", *, attempts=1):
    return {
        "line_id": f"line:{line}",
        "text_sha256": "b" * 64,
        "status": "generated",
        "review_status": "pending_review",
        "voice_character": "Hero",
        "path": f"audio/{line}.wav",
        "file_sha256": "c" * 64,
        "attempts": attempts,
        "attempts_by_provider": {"synthetic": attempts},
        "provenance": {"seed": 3, "configured": [True, None]},
    }


def state():
    return {
        "schema": "vntts.authoring-generation-state",
        "schema_version": 1,
        "queue_sha256": "a" * 64,
        "game": "Synthetic Game",
        "language": "en",
        "active": None,
        "items": {"one": item(), "two": item("two", attempts=2)},
        "synthesis_controls": {
            "d" * 64: [
                {
                    "role": "voice",
                    "kind": "file",
                    "path": "voice.wav",
                    "sha256": "e" * 64,
                }
            ]
        },
    }


def read_first_batch(path, cursor=None):
    return database.read_generation_batch(
        path,
        selected_queue_ids=frozenset({"one"}),
        allowed_queue_ids=frozenset({"one", "two"}),
        include_progress=True,
        progress_cursor=cursor,
    )


def unselected_failures(path, selected="one", *, allowed=("one", "two")):
    return database.read_generation_batch(
        path,
        selected_queue_ids=frozenset({selected}),
        allowed_queue_ids=frozenset(allowed),
        include_progress=False,
    ).unselected_failures


class GenerationDatabaseTest(unittest.TestCase):
    def test_review_holds_write_lock_and_only_commits_the_selected_item(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            authority = dict(
                queue_sha256=original["queue_sha256"], state_sha256=sha256_file(path)
            )
            with closing(sqlite3.connect(path, timeout=0)) as other:
                header = "SELECT revision, metadata FROM run"
                revision, metadata = other.execute(header).fetchone()

                def decide(row):
                    with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                        other.execute("BEGIN IMMEDIATE")
                    return {**row, "review_status": "rejected"}

                with (
                    patch.object(
                        database, "_write_items", side_effect=ValueError("interrupted")
                    ),
                    self.assertRaisesRegex(ValueError, "interrupted"),
                ):
                    database.review_item(path, "one", update=decide, **authority)
                self.assertEqual(sha256_file(path), authority["state_sha256"])
                with (
                    patch.object(
                        database,
                        "_validate_item_headers",
                        side_effect=AssertionError("unrelated headers"),
                    ),
                    patch.object(
                        database,
                        "_read_metadata",
                        side_effect=AssertionError("unrelated controls"),
                    ),
                ):
                    changed = database.review_item(
                        path, "one", update=decide, **authority
                    )
                self.assertEqual(
                    other.execute(header).fetchone(), (revision + 1, metadata)
                )
            self.assertEqual(
                changed, original["items"]["one"] | {"review_status": "rejected"}
            )
            original["items"]["one"] = changed
            self.assertEqual(database.read_state(path), original)
            with self.assertRaisesRegex(ValueError, "authority changed"):
                database.review_item(path, "two", update=decide, **authority)
            self.assertEqual(database.read_state(path), original)

    def test_cohort_receipt_detects_raw_edits_without_revision_changes(self):
        for sql in (
            "UPDATE items SET payload=json_set(payload,'$.provenance.seed',7) WHERE queue_id='two'",
            "UPDATE items SET attempts=3 WHERE queue_id='two'",
            "UPDATE items SET review_status='pending_review' WHERE queue_id='one'",
            "UPDATE run SET metadata=json_set(metadata,'$.language','fr')",
            "DELETE FROM controls",
        ):
            with self.subTest(sql=sql), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                original = state()
                database.write_state(path, original)
                with closing(sqlite3.connect(path, timeout=0)) as other:

                    def decide(rows):
                        self.assertEqual(list(rows), ["one"])
                        with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                            other.execute("BEGIN IMMEDIATE")
                        return {"one": {**rows["one"], "review_status": "rejected"}}

                    _, receipt = database.review_cohort(
                        path,
                        frozenset({"one"}),
                        state_sha256=sha256_file(path),
                        queue_sha256=original["queue_sha256"],
                        update=decide,
                    )
                    self.assertEqual(receipt.verify(path), sha256_file(path))
                    with other:
                        self.assertEqual(other.execute(sql).rowcount, 1)
                    with self.assertRaisesRegex(
                        ValueError, "changed after review commit"
                    ):
                        receipt.verify(path)

    def test_generation_measurements_aggregate_fast_transactions_until_completion(self):
        log = PerformanceLog()
        with (
            TemporaryDirectory() as directory,
            patch("vntts.support.performance_log", log),
            patch.object(database, "perf_counter", return_value=10.0),
        ):
            path = Path(directory) / "generation-state.sqlite3"
            with database.measure_generation_run():
                operation_id = performance_operation_id.get()
                database.write_state(path, state())
                for _ in range(3):
                    with database.measure_generation_run():
                        self.assertEqual(performance_operation_id.get(), operation_id)
                        database.read_progress(path)
                        database.write_state(path, state())
                    self.assertEqual(log.snapshot(), [])
                self.assertEqual(log.snapshot(), [])
            events = {event["operation"]: event for event in log.snapshot()}
            self.assertEqual(events["bulk-generation-database-read"]["count"], 3)
            self.assertEqual(events["bulk-generation-database-write"]["count"], 3)
            self.assertEqual(events["bulk-generation-database-initialize"]["count"], 1)
            self.assertEqual(events["bulk-generation-total"]["count"], 1)
            self.assertTrue(all(event["elapsed_ms"] == 0 for event in events.values()))
            self.assertTrue(
                all(event["operation_id"] == operation_id for event in events.values())
            )
            self.assertTrue(
                all(event["timing_scope"] == "inclusive" for event in events.values())
            )
            self.assertIsNone(performance_operation_id.get())

    def test_generation_measurements_flush_failure_and_restore_outer_context(self):
        log = PerformanceLog()
        token = performance_operation_id.set("outer-operation")
        try:
            with patch("vntts.support.performance_log", log):
                with self.assertRaisesRegex(RuntimeError, "failed work"):
                    with database.measure_generation_run():
                        with database.measure_generation_phase("example"):
                            raise RuntimeError("failed work")
                self.assertEqual(performance_operation_id.get(), "outer-operation")
                before = log.snapshot()
                with database.measure_generation_phase("outside-run"):
                    pass
                self.assertEqual(log.snapshot(), before)
        finally:
            performance_operation_id.reset(token)
        self.assertEqual(len(before), 2)
        self.assertTrue(all(event["outcome"] == "failed" for event in before))
        self.assertEqual(len({event["operation_id"] for event in before}), 1)

    def test_unregistered_saved_output_is_refused_without_reading_recordings(
        self,
    ):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            database.require_registered_output(output)
            (output / ".generation-lease.json").write_text("lease")
            database.require_registered_output(output)
            legacy = output / "unregistered-recording.wav"
            legacy.write_bytes(b"saved work")
            with patch.object(
                database,
                "read_regular_bytes",
                side_effect=AssertionError("opened saved work"),
            ):
                with self.assertRaisesRegex(ValueError, "clear saved preparation data"):
                    database.require_registered_output(output)
            database.write_state(database.state_path(output), state())
            database.require_registered_output(output)

    def test_progress_refuses_old_and_inexact_working_state_schema_versions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            for schema, version in (
                ("r1999.bulk-generation-state", 1),
                ("vntts.authoring-generation-state", True),
                ("vntts.authoring-generation-state", 1.0),
            ):
                value = state()
                value.update(schema=schema, schema_version=version)
                database.write_state(path, value)
                with self.assertRaisesRegex(ValueError, "working-state schema"):
                    database.read_progress(path)
                with self.assertRaisesRegex(ValueError, "working-state schema"):
                    database.active_attempt(path)

    def test_all_success_paths_are_available_without_decoding_item_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            database.write_state(path, state())
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "UPDATE items SET payload='invalid evidence' WHERE queue_id='two'"
                )
                connection.commit()
            with patch.object(
                database, "_object", side_effect=AssertionError("decoded evidence")
            ):
                self.assertEqual(
                    set(database.read_audio_paths(path)),
                    {"audio/one.wav", "audio/two.wav"},
                )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "UPDATE items SET audio_path=NULL WHERE queue_id='two'"
                )
                connection.commit()
            with self.assertRaisesRegex(ValueError, "audio path"):
                database.read_audio_paths(path)

    def test_progress_reads_counts_and_line_identity_without_completed_evidence(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            value["items"]["cancelled"] = {
                "status": "failed",
                "failure": {"kind": "cancelled", "attempt_counted": False},
            }
            value["items"]["failed"] = {
                "status": "failed",
                "failure": {"kind": "backend_error"},
            }
            for status in ("live_fallback", "omitted"):
                value["items"][status] = {"status": status, "review_status": status}
            value["active"] = {"phase": "rendering", "generation_owner_pid": 42}
            database.write_state(path, value)
            with closing(sqlite3.connect(path)) as connection:
                connection.execute(
                    "UPDATE items SET payload = 'not JSON' WHERE status = 'generated'"
                )
                connection.execute("UPDATE controls SET payload = 'not JSON'")
                connection.commit()
            before = path.read_bytes()
            with patch.object(
                database, "decode_json", wraps=database.decode_json
            ) as decode:
                progress = database.read_progress(path)
            self.assertEqual(
                (progress.generated, progress.failed, progress.other_terminal),
                (2, 1, 2),
            )
            self.assertEqual(progress.live_fallbacks, 1)
            self.assertEqual(progress.queue_sha256, value["queue_sha256"])
            self.assertEqual(progress.active, value["active"])
            self.assertEqual(
                progress.ready_lines, (("line:one", "b" * 64), ("line:two", "b" * 64))
            )
            self.assertEqual(decode.call_count, 1)
            self.assertIsNone(progress.recovery_queue_ids)
            with patch.object(database, "_ready_lines", side_effect=AssertionError):
                summary = database.read_progress(path, for_recovery=True)
                self.assertEqual(
                    database.read_progress_queue_sha256(path), progress.queue_sha256
                )
            self.assertEqual(
                database.read_completed_queue_ids(
                    path,
                    queue_sha256=progress.queue_sha256,
                    allowed_queue_ids=frozenset(value["items"]),
                ),
                {"one", "two", "live_fallback", "omitted"},
            )
            self.assertFalse(summary.ready_lines)
            self.assertEqual(summary.recovery_queue_ids, {"cancelled", "failed"})
            self.assertEqual((summary.failed, summary.cancelled), (1, 1))
            self.assertEqual(summary.pending_review, progress.pending_review)
            self.assertEqual(path.read_bytes(), before)
            with self.assertRaises(ValueError):
                database.read_state(path)

    def test_progress_rejects_counted_cancellation_before_renderer_creation(self):
        for marker in ({}, {"attempt_counted": True}, {"attempt_counted": 0}):
            with self.subTest(marker=marker), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                value = state()
                value["items"] = {
                    "cancelled": {
                        "status": "failed",
                        "failure": {"kind": "cancelled", **marker},
                    }
                }
                database.write_state(path, value)
                for read in (
                    database.read_progress,
                    database.read_progress_queue_sha256,
                    lambda path: database.read_completed_queue_ids(
                        path,
                        queue_sha256=value["queue_sha256"],
                        allowed_queue_ids=frozenset(value["items"]),
                    ),
                ):
                    with self.assertRaisesRegex(
                        ValueError, "Invalid cancellation attempt count"
                    ):
                        read(path)

    def test_progress_rejects_malformed_failed_evidence(self):
        for payload in ("not JSON", "[]", '{"status":"approved"}'):
            with self.subTest(payload=payload), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                value = state()
                value["items"]["failed"] = {"status": "failed"}
                database.write_state(path, value)
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute(
                        "UPDATE items SET payload = ? WHERE status = 'failed'",
                        (payload,),
                    )
                    connection.commit()
                before = path.read_bytes()
                for read in (
                    database.read_progress,
                    database.read_progress_queue_sha256,
                    lambda path: database.read_completed_queue_ids(
                        path,
                        queue_sha256=value["queue_sha256"],
                        allowed_queue_ids=frozenset(value["items"]),
                    ),
                ):
                    with self.assertRaises(ValueError):
                        read(path)
                self.assertEqual(path.read_bytes(), before)

    def test_storage_preflight_rejects_foreign_queue_and_unknown_items(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            database.write_state(path, value)
            with self.assertRaisesRegex(ValueError, "another queue"):
                database.read_completed_queue_ids(
                    path,
                    queue_sha256="b" * 64,
                    allowed_queue_ids=frozenset(value["items"]),
                )
            with self.assertRaisesRegex(ValueError, "unknown queue IDs"):
                database.read_completed_queue_ids(
                    path,
                    queue_sha256=value["queue_sha256"],
                    allowed_queue_ids=frozenset({"one"}),
                )

    def test_preflight_and_result_reject_inconsistent_review_status(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            database.write_state(path, state())
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("UPDATE items SET review_status = 'approved'")
            with self.assertRaisesRegex(ValueError, "item status"):
                database.read_progress_queue_sha256(path)
            with self.assertRaisesRegex(ValueError, "item status"):
                database.read_progress(path, for_recovery=True)

    def test_progress_is_one_snapshot_during_concurrent_update(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            original["active"] = {"phase": "initial"}
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["active"] = {"phase": "updated"}
            changed["items"]["one"].update(status="failed", review_status=None)
            updated = threading.Event()
            finished = threading.Event()
            errors = []
            write = database._write
            counts = database._progress_counts

            def notified(*args, **kwargs):
                write(*args, **kwargs)
                updated.set()

            def writer():
                try:
                    database.write_state(path, changed, changed_items=("one",))
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()

            thread = threading.Thread(target=writer)

            def read_counts(connection):
                thread.start()
                self.assertTrue(updated.wait(10))
                self.assertFalse(finished.wait(0.1))
                return counts(connection)

            with (
                patch.object(database, "_write", side_effect=notified),
                patch.object(database, "_progress_counts", side_effect=read_counts),
            ):
                progress = database.read_progress(path, for_recovery=True)
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(progress.active, original["active"])
            self.assertEqual((progress.generated, progress.failed), (2, 0))
            self.assertEqual(progress.recovery_queue_ids, frozenset())
            after = database.read_progress(path, for_recovery=True)
            self.assertEqual(after.active, changed["active"])
            self.assertEqual((after.generated, after.failed), (1, 1))
            self.assertEqual(after.recovery_queue_ids, {"one"})

    def test_complete_initial_state_is_published_atomically_and_round_trips(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "generation-state.sqlite3"
            legacy = root / "generation-state.json"
            original = json.dumps(state())
            legacy.write_text(original)
            link = os.link
            inspected = []

            def inspect_publication(source, destination):
                self.assertFalse(path.exists())
                self.assertEqual(database.read_state(source), state())
                inspected.append(source)
                return link(source, destination)

            with patch(
                "vntts.generation_database.os.link", side_effect=inspect_publication
            ):
                database.write_state(path, state(), changed_items=())
            self.assertEqual(len(inspected), 1)
            self.assertEqual(database.state_path(root), path)
            self.assertEqual(database.read_state(path), state())
            self.assertEqual(database.read_snapshot(path.read_bytes()), state())
            self.assertEqual(legacy.read_text(), original)
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(
                    connection.execute("SELECT revision FROM run").fetchone(), (1,)
                )
                self.assertEqual(
                    connection.execute(
                        "SELECT attempts FROM items WHERE queue_id='two'"
                    ).fetchone(),
                    (2,),
                )
                metadata = json.loads(
                    connection.execute("SELECT metadata FROM run").fetchone()[0]
                )
                self.assertNotIn("items", metadata)
                self.assertNotIn("synthesis_controls", metadata)

    def test_optional_legacy_controls_shape_is_preserved(self):
        for kind in ("absent", "null", "object"):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                value = state()
                if kind == "absent":
                    del value["synthesis_controls"]
                elif kind == "null":
                    value["synthesis_controls"] = None
                database.write_state(path, value)
                self.assertEqual(database.read_state(path), value)
                self.assertEqual(database.read_snapshot(path.read_bytes()), value)
                value["synthesis_controls"] = {}
                database.write_state(path, value, changed_items=())
                self.assertEqual(database.read_state(path), value)

    def test_invalid_evidence_fails_without_publishing_state(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            value["items"]["one"]["provenance"]["invalid"] = object()
            with self.assertRaises(ValueError):
                database.write_state(path, value)
            self.assertFalse(path.exists())

            for status, review in (("failed", "approved"), ("generated", "approved")):
                value = state()
                value["items"]["one"].update(status=status, review_status=review)
                with (
                    self.subTest(status=status, review=review),
                    self.assertRaisesRegex(ValueError, "status"),
                ):
                    database.write_state(path, value)
                self.assertFalse(path.exists())

    def test_missing_reads_do_not_create_directories_or_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "missing"
            path = root / "generation-state.sqlite3"
            self.assertEqual(database.state_path(root), path)
            for operation in (
                lambda: database.read_state(path),
                lambda: database.read_progress(path),
                lambda: database.active_attempt(path),
            ):
                with self.assertRaises(ValueError):
                    operation()
            self.assertFalse(root.exists())

    def test_failed_first_write_never_masks_legacy_json_with_empty_database(self):
        for failure in ("write", "sync"):
            with self.subTest(failure=failure), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "generation-state.sqlite3"
                legacy = root / "generation-state.json"
                legacy.write_text(json.dumps(state()))
                original = legacy.read_bytes()
                target = "_write" if failure == "write" else "_sync_regular_file"
                with patch.object(
                    database, target, side_effect=OSError("interrupted publication")
                ):
                    with self.assertRaises(OSError):
                        database.write_state(path, state())
                self.assertFalse(path.exists())
                self.assertEqual(database.state_path(root), path)
                self.assertEqual(legacy.read_bytes(), original)
                self.assertEqual(list(root.iterdir()), [legacy])
                database.write_state(path, state())
                self.assertEqual(database.read_state(path), state())

    def test_retake_batch_preserves_other_controls_and_rejects_stale_publication(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            original = state()
            database.write_state(path, original)
            changes = {
                key: (
                    canonical_document_sha256(row),
                    {**row, "path": f"accepted-audio/{key}.wav"},
                )
                for key, row in original["items"].items()
            }
            added = {"f" * 64: [{"role": "voice", "path": "other.wav"}]}
            digest = original["queue_sha256"]
            expected = original["synthesis_controls"]
            with self.assertRaisesRegex(ValueError, "controls changed"):
                database.replace_items_if_current(
                    path,
                    digest,
                    changes,
                    expected_controls={"d" * 64: []},
                    new_controls=added,
                )
            self.assertEqual(database.read_state(path), original)
            stale = dict(changes)
            stale["two"] = (
                canonical_document_sha256(item("two", attempts=1)),
                changes["two"][1],
            )
            with self.assertRaisesRegex(ValueError, "changed"):
                database.replace_items_if_current(
                    path, digest, stale, expected_controls=expected, new_controls=added
                )
            self.assertEqual(database.read_state(path), original)
            with self.assertRaisesRegex(ValueError, "controls changed"):
                database.replace_items_if_current(
                    path,
                    digest,
                    changes,
                    expected_controls=expected,
                    new_controls={**added, "d" * 64: []},
                )
            self.assertEqual(database.read_state(path), original)
            database.replace_items_if_current(
                path, digest, changes, expected_controls=expected, new_controls=added
            )
            updated = database.read_state(path)
            self.assertEqual(
                updated["items"], {key: pair[1] for key, pair in changes.items()}
            )
            self.assertEqual(
                updated["synthesis_controls"],
                {**original["synthesis_controls"], **added},
            )

    def test_failed_transaction_rolls_back_metadata_items_and_controls(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["active"] = {"phase": "publishing"}
            changed["items"]["one"]["attempts"] = 4
            changed["items"]["two"]["status"] = "invalid"
            changed["synthesis_controls"] = {}
            with self.assertRaises(ValueError):
                database.write_state(path, changed)
            self.assertEqual(database.read_state(path), original)
            with closing(sqlite3.connect(path)) as connection:
                self.assertEqual(
                    connection.execute("SELECT revision FROM run").fetchone(), (1,)
                )

    def test_related_snapshot_borrows_only_whole_matching_rows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            original["items"]["deleted"] = item("deleted")
            database.write_state(path, original)
            seed, expected = database.read_state_for_item_update(path)
            source = state()
            source["items"]["two"]["provenance"]["configured"][0] = 1
            source["items"]["added"] = item("added")
            source["synthesis_controls"] = {}
            source["language"] = "fr"
            database.write_state(path, source)
            with patch.object(
                database, "_decode_item", wraps=database._decode_item
            ) as decode:
                result = expected.read_related_snapshot(
                    path.read_bytes(), seed["items"]
                )
            self.assertEqual(result, source)
            self.assertIs(result["items"]["one"], seed["items"]["one"])
            self.assertIs(
                type(result["items"]["two"]["provenance"]["configured"][0]), int
            )
            self.assertCountEqual(
                [call.args[0][0] for call in decode.call_args_list], ["two", "added"]
            )
            with closing(sqlite3.connect(path)) as connection:
                connection.execute("UPDATE items SET attempts=4 WHERE queue_id='one'")
                connection.commit()
            with self.assertRaisesRegex(ValueError, "index differs"):
                expected.read_related_snapshot(path.read_bytes(), seed["items"])

    def test_staged_write_verifies_exact_seed_records_and_decodes_only_changes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            with closing(sqlite3.connect(path)) as connection:
                # Imported records need not use the writer's compact JSON layout.
                connection.execute("UPDATE run SET metadata=' ' || metadata")
                connection.execute(
                    "UPDATE items SET payload=' ' || payload WHERE queue_id='two'"
                )
                connection.commit()
            seed, expected = database.read_state_for_item_update(path)
            self.assertEqual(seed, original)
            changes = {"one": item(attempts=3), "new": item("new")}
            database.write_state(
                path,
                {**seed, "items": changes},
                changed_items=tuple(changes),
                controls_unchanged=True,
            )
            with patch.object(
                database, "_decode_item", wraps=database._decode_item
            ) as decode:
                self.assertEqual(expected.verify_staged(path, changes), changes)
            self.assertEqual(decode.call_count, len(changes))
            committed = path.read_bytes()
            for sql in (
                "UPDATE run SET metadata=' ' || metadata",
                "UPDATE controls SET payload='[]'",
                "UPDATE items SET attempts=4 WHERE queue_id='two'",
                "UPDATE items SET payload=replace(payload,'true','1') WHERE queue_id='two'",
                "DELETE FROM items WHERE queue_id='two'",
                "DELETE FROM items WHERE queue_id='new'",
            ):
                with self.subTest(sql=sql):
                    path.write_bytes(committed)
                    with closing(sqlite3.connect(path)) as connection:
                        connection.execute(sql)
                        connection.commit()
                    with self.assertRaisesRegex(ValueError, "expected item update"):
                        expected.verify_staged(path, changes)

    def test_full_and_delta_updates_delete_only_the_requested_items(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["items"]["one"]["attempts"] = 5
            changed["items"]["one"]["attempts_by_provider"]["synthetic"] = 5
            changed["items"]["two"]["unserializable"] = object()
            database.write_state(path, changed, changed_items=("one",))
            expected = copy.deepcopy(original)
            expected["items"]["one"] = changed["items"]["one"]
            self.assertEqual(database.read_state(path), expected)
            changed = copy.deepcopy(expected)
            del changed["items"]["one"]
            database.write_state(path, changed, changed_items=("one",))
            self.assertEqual(database.read_state(path), changed)
            changed["items"] = {"three": item("three")}
            changed["synthesis_controls"] = {}
            database.write_state(path, changed)
            self.assertEqual(database.read_state(path), changed)

    def test_active_only_update_does_not_encode_or_write_any_item(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["active"] = {
                "queue_id": "one",
                "phase": "generating",
                "total_attempts": 3,
            }
            changed["items"]["one"]["unserializable"] = object()
            queries = []
            connect = sqlite3.connect

            def traced(*args, **kwargs):
                connection = connect(*args, **kwargs)
                connection.set_trace_callback(queries.append)
                return connection

            with patch("vntts.generation_database.sqlite3.connect", side_effect=traced):
                database.write_state(path, changed, changed_items=())
            self.assertFalse(
                any(
                    query.startswith(
                        ("INSERT INTO items", "UPDATE items", "DELETE FROM items")
                    )
                    for query in queries
                )
            )
            self.assertEqual(database.active_attempt(path), changed["active"])
            expected = copy.deepcopy(original)
            expected["active"] = changed["active"]
            self.assertEqual(database.read_state(path), expected)

    def test_unchanged_controls_save_has_constant_work_and_keeps_admission_checks(self):
        for size in (1, 200):
            with self.subTest(size=size), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                original = state()
                original["synthesis_controls"] = {
                    f"{index:064x}": [{"registered": index}] for index in range(size)
                }
                database.write_state(path, original)
                changed = copy.deepcopy(original)
                changed["active"] = {"phase": "generating"}
                changed["synthesis_controls"]["unvisited"] = object()
                with (
                    patch.object(database, "_write_controls") as write_controls,
                    patch.object(database, "_encode", wraps=database._encode) as encode,
                ):
                    database.write_state(
                        path, changed, changed_items=(), controls_unchanged=True
                    )
                write_controls.assert_not_called()
                self.assertEqual(encode.call_count, 1)
                expected = copy.deepcopy(original)
                expected["active"] = changed["active"]
                self.assertEqual(database.read_state(path), expected)
                for replacement in (None, [], "invalid"):
                    changed["synthesis_controls"] = replacement
                    with self.assertRaises(ValueError):
                        database.write_state(
                            path, changed, changed_items=(), controls_unchanged=True
                        )
                    self.assertEqual(database.read_state(path), expected)
                changed = copy.deepcopy(expected)
                changed["queue_sha256"] = "f" * 64
                with self.assertRaisesRegex(ValueError, "another queue"):
                    database.write_state(
                        path, changed, changed_items=(), controls_unchanged=True
                    )
                self.assertEqual(database.read_state(path), expected)

    def test_unchanged_controls_initialization_still_writes_complete_state(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            database.write_state(
                path, state(), changed_items=(), controls_unchanged=True
            )
            self.assertEqual(database.read_state(path), state())

    def test_empty_item_delta_still_updates_controls_by_default(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["synthesis_controls"] = {"new": [{"registered": "replacement"}]}
            database.write_state(path, changed, changed_items=())
            self.assertEqual(database.read_state(path), changed)

    def test_failed_and_interrupted_items_without_line_identity_round_trip(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            value["items"]["failed"] = {
                "status": "failed",
                "attempts": 0,
                "last_error": "interrupted",
                "attempts_by_provider": {"synthetic": 0},
            }
            database.write_state(path, value)
            self.assertEqual(database.read_state(path), value)
            selected = database.read_state(
                path, selected_line_ids=frozenset({"line:one"})
            )
            self.assertEqual(set(selected["items"]), {"one", "failed"})

    def test_review_reads_only_flagged_or_exact_queue_ids_without_line_identity(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            value["items"].update(
                {
                    "failed": {"status": "failed"},
                    "other": {"status": "failed"},
                    "live": {
                        "status": "live_fallback",
                        "review_status": "live_fallback",
                    },
                }
            )
            database.write_state(path, value)
            flagged = database.read_state(path, failures_only=True)
            self.assertEqual(set(flagged["items"]), {"failed", "other", "live"})
            with patch.object(database, "_object", wraps=database._object) as decoded:
                selected = database.read_state(
                    path, selected_queue_ids=frozenset({"failed"})
                )
            self.assertEqual(decoded.call_count, 2)  # Run metadata and one attempt.
            self.assertEqual(selected["items"], {"failed": value["items"]["failed"]})
            self.assertEqual(
                selected["synthesis_controls"], value["synthesis_controls"]
            )
            with self.assertRaisesRegex(ValueError, "unknown queue IDs"):
                database.read_state(
                    path,
                    selected_queue_ids=frozenset({"failed"}),
                    allowed_queue_ids=frozenset({"failed"}),
                )

    def test_selected_read_decodes_only_selected_items_and_checks_all_ids_and_statuses(
        self,
    ):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            database.write_state(path, value)
            with patch.object(database, "_object", wraps=database._object) as decoded:
                selected = database.read_state(
                    path,
                    selected_line_ids=frozenset({"line:one"}),
                    allowed_queue_ids=frozenset(value["items"]),
                )
            self.assertEqual(set(selected["items"]), {"one"})
            self.assertEqual(decoded.call_count, 2)
            self.assertEqual(
                selected["synthesis_controls"], value["synthesis_controls"]
            )
            with self.assertRaisesRegex(ValueError, "unknown queue IDs"):
                database.read_state(
                    path,
                    selected_line_ids=frozenset({"line:one"}),
                    allowed_queue_ids=frozenset({"one"}),
                )
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute(
                    "UPDATE items SET review_status='invalid' WHERE queue_id='two'"
                )
            with self.assertRaisesRegex(ValueError, "invalid item status"):
                database.read_state(path, selected_line_ids=frozenset({"line:one"}))

    def test_generation_batch_retains_whole_state_for_recovery_and_publication(self):
        for marker in (
            "active",
            "reviewed_waveform_publication",
            "terminal_conflict_resolution",
            "config_rebase",
        ):
            with self.subTest(marker=marker), TemporaryDirectory() as directory:
                path = database.state_path(Path(directory))
                value = state()
                if marker in {"active", "reviewed_waveform_publication"}:
                    value[marker] = {"queue_id": "two"}
                else:
                    value["items"]["two"][marker] = None
                database.write_state(path, value)
                batch = read_first_batch(path)
                self.assertEqual(batch.state, value)
                self.assertIsNone(batch.initial_progress)

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_batch_session_reuses_negative_marker_probe_across_ordinary_writes(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with (
                patch.object(
                    database,
                    "_has_publication_markers",
                    wraps=database._has_publication_markers,
                ) as probe,
                database.generation_batch_session(path),
            ):
                before = database.snapshot_file(path)
                self.assertEqual(set(read_first_batch(path).state["items"]), {"one"})
                value["game"] = "Updated"
                database.write_state(
                    path, value, changed_items=(), controls_unchanged=True
                )
                self.assertEqual(read_first_batch(path).state["game"], "Updated")
                value["items"]["one"] = item(attempts=3)
                database.write_state(path, value, changed_items=("one",))
                self.assertEqual(
                    read_first_batch(path).state["items"], {"one": item(attempts=3)}
                )
                probe.assert_called_once()
                self.assertEqual(database.read_snapshot(before), state())
                self.assertEqual(
                    database.read_snapshot(database.snapshot_file(path)), value
                )

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_session_preflight_rechecks_metadata_but_reuses_item_validation(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with (
                database.generation_batch_session(path),
                patch.object(
                    database, "_failed_queue_items", wraps=database._failed_queue_items
                ) as failures,
                patch.object(
                    database,
                    "_check_progress_status",
                    wraps=database._check_progress_status,
                ) as statuses,
            ):
                check = database.read_progress_queue_sha256
                self.assertEqual(check(path), value["queue_sha256"])
                self.assertEqual(check(path), value["queue_sha256"])
                value["items"]["two"] = {"status": "failed"}
                database.write_state(path, value, changed_items=("two",))
                self.assertEqual(check(path), value["queue_sha256"])
                value["schema_version"] = 2
                database.write_state(path, value, changed_items=())
                with self.assertRaisesRegex(ValueError, "schema"):
                    check(path)
                failures.assert_called_once()
                statuses.assert_called_once()

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_session_preflight_rejects_bad_cancellation_after_checked_batch(self):
        for external in (True, False):
            with self.subTest(external=external), TemporaryDirectory() as directory:
                path = database.state_path(Path(directory))
                value = state()
                database.write_state(path, value)
                with (
                    database.generation_batch_session(path),
                    patch.object(database._BatchSession, "matches", return_value=True),
                ):
                    read_first_batch(path)
                    with patch.object(
                        database, "_failed_queue_items", side_effect=AssertionError
                    ):
                        self.assertEqual(
                            database.read_progress_queue_sha256(path),
                            value["queue_sha256"],
                        )
                    value["items"]["two"] = {
                        "status": "failed",
                        "failure": {"kind": "cancelled", "attempt_counted": True},
                    }
                    if external:
                        with database.generation_batch_session(path):
                            database.write_state(path, value, changed_items=("two",))
                        # This local commit must not hide another connection's edit.
                        database.write_state(path, value, changed_items=())
                    else:
                        database.write_state(path, value, changed_items=("two",))
                    with self.assertRaisesRegex(ValueError, "Invalid cancellation"):
                        database.read_progress_queue_sha256(path)

    def assert_progress_matches_fresh_read(self, path):
        # A separate context bypasses both the retained connection and its index.
        fresh = Context()
        expected = fresh.run(database.read_progress, path, for_recovery=True)
        progress = database.read_progress(path, for_recovery=True)
        self.assertEqual(progress, expected)
        self.assertEqual(database.read_progress(path, for_recovery=True), expected)
        self.assertEqual(
            database.read_progress(path), fresh.run(database.read_progress, path)
        )
        return progress

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_session_recovery_progress_tracks_retries_deletions_and_full_rewrites(self):
        def terminal(status):
            return {"status": status, "review_status": status}

        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            failed = {"status": "failed"}
            cancelled = {
                "status": "failed",
                "failure": {"kind": "cancelled", "attempt_counted": False},
            }
            with database.generation_batch_session(path):
                read_first_batch(path)
                previous = self.assert_progress_matches_fresh_read(path)
                for items, changed in (
                    ({"one": item() | {"review_status": "rejected"}}, ("one",)),
                    ({"one": terminal("approved")}, ("one",)),
                    ({"one": failed}, ("one",)),
                    # Same failure count, different recovery ID.
                    ({"one": item(), "two": failed}, ("one", "two")),
                    ({"one": failed, "two": cancelled}, ("one", "two")),
                    ({"one": cancelled, "two": failed}, ("one", "two", "one")),
                    ({"one": item(attempts=2)}, ("one",)),
                    ({}, ("two",)),
                    # Replay both the successful retry and the deletion.
                    ({"one": item(attempts=2)}, ("one", "two")),
                    ({"one": terminal("live_fallback")}, ("one",)),
                    ({"one": terminal("omitted")}, ("one",)),
                    ({"one": failed}, ("one",)),
                    ({"two": cancelled}, None),
                ):
                    with self.subTest(items=items, changed=changed):
                        before = copy.deepcopy(previous)
                        value["items"] = items
                        database.write_state(path, value, changed_items=changed)
                        current = self.assert_progress_matches_fresh_read(path)
                        self.assertEqual(previous, before)
                        previous = current

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_batch_session_tracks_failures_across_selections_without_rescanning(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            failed = {"status": "failed"}
            cancelled = {
                "status": "failed",
                "failure": {"kind": "cancelled", "attempt_counted": False},
            }
            with database.generation_batch_session(path):
                self.assertEqual(unselected_failures(path), 0)
                with (
                    patch.object(
                        database, "_validate_item_headers", side_effect=AssertionError
                    ),
                    patch.object(
                        database, "_progress_counts", side_effect=AssertionError
                    ),
                    patch.object(
                        database, "_failed_queue_items", side_effect=AssertionError
                    ),
                ):
                    self.assertEqual(unselected_failures(path), 0)
                    for record, expected in (
                        (failed, 1),
                        (cancelled, 0),
                        (failed, 1),
                        (item("two"), 0),
                        (failed, 1),
                        (None, 0),
                        (cancelled, 0),
                    ):
                        with self.subTest(record=record):
                            if record is None:
                                del value["items"]["two"]
                            else:
                                value["items"]["two"] = record
                            database.write_state(path, value, changed_items=("two",))
                            self.assertEqual(unselected_failures(path), expected)
                            self.assertEqual(unselected_failures(path, "two"), 0)
                            self.assertEqual(
                                database.read_progress(path, for_recovery=True).failed,
                                expected,
                            )
                self.assertCountEqual(
                    read_first_batch(path).initial_progress,
                    (
                        database.GenerationProgressItem("one", "generated", "line:one"),
                        database.GenerationProgressItem("two", "cancelled", None),
                    ),
                )

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_batch_progress_requires_the_last_delivered_cursor(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with database.generation_batch_session(path):
                first = read_first_batch(path)
                self.assertTrue(first.reset_progress)
                self.assertIsNotNone(first.progress_cursor)
                value["items"]["two"] = {
                    "status": "failed",
                    "failure": {"kind": "cancelled", "attempt_counted": False},
                }
                database.write_state(path, value, changed_items=("two",))
                second = read_first_batch(path, first.progress_cursor)
                self.assertFalse(second.reset_progress)
                self.assertEqual(
                    second.initial_progress,
                    (database.GenerationProgressItem("two", "cancelled", None),),
                )
                del value["items"]["two"]
                database.write_state(path, value, changed_items=("two",))
                lost = read_first_batch(path, second.progress_cursor)
                self.assertFalse(lost.reset_progress)
                self.assertEqual(
                    lost.initial_progress,
                    (database.GenerationProgressItem("two", None, None),),
                )
                replay = read_first_batch(path, second.progress_cursor)
                self.assertTrue(replay.reset_progress)
                self.assertEqual(
                    replay.initial_progress,
                    (database.GenerationProgressItem("one", "generated", "line:one"),),
                )
                fresh = read_first_batch(path)
                self.assertTrue(fresh.reset_progress)
                self.assertEqual(fresh.initial_progress, replay.initial_progress)

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_external_edit_invalidates_a_matching_progress_cursor(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            database.write_state(path, state())
            with (
                database.generation_batch_session(path),
                patch.object(database._BatchSession, "matches", return_value=True),
            ):
                first = read_first_batch(path)
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute("DELETE FROM items WHERE queue_id='two'")
                fresh = read_first_batch(path, first.progress_cursor)
                self.assertTrue(fresh.reset_progress)
                self.assertEqual(
                    fresh.initial_progress,
                    (database.GenerationProgressItem("one", "generated", "line:one"),),
                )

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_unchanged_writes_do_not_enqueue_progress(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with database.generation_batch_session(path):
                start = read_first_batch(path)
                database.write_state(path, value, changed_items=("one", "two"))
                current = read_first_batch(path, start.progress_cursor)
                self.assertFalse(current.reset_progress)
                self.assertEqual(current.initial_progress, ())

    @patch.object(database, "can_reuse_stat", new=lambda _: False)
    @patch.object(database._BatchSession, "matches", new=lambda *_: True)
    def test_session_discards_page_cache_when_change_times_are_unreliable(self):
        self._check_replaced_cancellation()

    def test_native_session_detects_replaced_cancellation(self):
        self._check_replaced_cancellation()

    def _check_replaced_cancellation(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            replacement = path.with_name("replacement.sqlite3")
            value = state()
            value["items"]["two"] = {
                "status": "failed",
                "failure": {"kind": "cancelled", "attempt_counted": False},
            }
            database.write_state(path, value)
            value["items"]["two"]["failure"]["attempt_counted"] = True
            database.write_state(replacement, value)
            before = path.stat()
            payload = replacement.read_bytes()
            self.assertEqual(len(payload), before.st_size)
            self.assertEqual(payload[:100], path.read_bytes()[:100])
            with database.generation_batch_session(path):
                self.assertEqual(
                    database.read_progress_queue_sha256(path), value["queue_sha256"]
                )
                path.write_bytes(payload)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                with self.assertRaisesRegex(ValueError, "Invalid cancellation"):
                    database.read_progress_queue_sha256(path)

    def test_batch_session_rechecks_allowed_ids_after_warm_read(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            database.write_state(path, state())
            with database.generation_batch_session(path):
                self.assertEqual(unselected_failures(path), 0)
                with self.assertRaisesRegex(ValueError, "unknown queue IDs"):
                    unselected_failures(path, allowed=("one",))

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_batch_session_refreshes_failures_after_external_commit_and_rollback(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with (
                database.generation_batch_session(path),
                patch.object(database._BatchSession, "matches", return_value=True),
            ):
                self.assertEqual(unselected_failures(path), 0)
                self.assert_progress_matches_fresh_read(path)
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(
                        "UPDATE items SET status='failed', review_status=NULL, "
                        "payload=json_set(payload,'$.status','failed','$.review_status',NULL) "
                        "WHERE queue_id='two'"
                    )
                # A local metadata commit must not hide the external item edit.
                database.write_state(path, value, changed_items=())
                self.assert_progress_matches_fresh_read(path)
                self.assertEqual(unselected_failures(path), 1)
                value["active"] = {"phase": "rendering"}
                value["items"]["one"]["status"] = "invalid"
                with self.assertRaisesRegex(ValueError, "item status"):
                    database.write_state(path, value, changed_items=("two", "one"))
                self.assert_progress_matches_fresh_read(path)
                self.assertEqual(unselected_failures(path), 1)

    def test_batch_session_detects_new_markers_on_unselected_items(self):
        markers = ("config_rebase", "terminal_conflict_resolution")
        writers = ("local", "external", "external_then_local")
        for marker, writer in product(markers, writers):
            with (
                self.subTest(marker=marker, writer=writer),
                TemporaryDirectory() as root,
            ):
                path = database.state_path(Path(root))
                value = state()
                database.write_state(path, value)
                with database.generation_batch_session(path):
                    selected = read_first_batch(path).state
                    self.assertEqual(set(selected["items"]), {"one"})
                    value["items"]["two"][marker] = None
                    if writer == "local":
                        database.write_state(path, value, changed_items=("two",))
                    else:
                        with closing(sqlite3.connect(path)) as connection, connection:
                            connection.execute(
                                "UPDATE items SET payload=? WHERE queue_id='two'",
                                (json.dumps(value["items"]["two"]),),
                            )
                        if writer == "external_then_local":
                            database.write_state(path, selected, changed_items=())
                    batch = read_first_batch(path)
                    self.assertEqual(batch.state, value)
                    self.assertIsNone(batch.initial_progress)

    @patch.object(database, "can_reuse_stat", new=lambda _: True)
    def test_batch_session_detects_external_commit_even_with_unchanged_file_stats(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            database.write_state(path, value)
            with (
                database.generation_batch_session(path),
                patch.object(database._BatchSession, "matches", return_value=True),
            ):
                self.assertEqual(list(read_first_batch(path).state["items"]), ["one"])
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(
                        "UPDATE items SET payload=json_set(payload,'$.config_rebase',NULL) "
                        "WHERE queue_id='two'"
                    )
                value["items"]["two"]["config_rebase"] = None
                self.assertEqual(read_first_batch(path).state, value)

    def test_batch_session_accepts_only_full_reads_as_evidence_of_absence(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            value["items"]["two"]["config_rebase"] = None
            database.write_state(path, value)
            with database.generation_batch_session(path):
                subset = database.read_state(
                    path, selected_queue_ids=frozenset({"one"})
                )
                self.assertEqual(list(subset["items"]), ["one"])
                self.assertEqual(read_first_batch(path).state, value)

    def test_closed_batch_session_cannot_reopen_from_a_copied_context(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            database.write_state(path, state())
            with database.generation_batch_session(path):
                context = copy_context()
                read_first_batch(path)
            with patch.object(
                database,
                "_has_publication_markers",
                wraps=database._has_publication_markers,
            ) as probe:
                context.run(read_first_batch, path)
                context.run(read_first_batch, path)
                self.assertEqual(probe.call_count, 2)

    @unittest.skipUnless(os.name == "posix", "uses POSIX change time")
    def test_batch_session_reopens_after_in_place_restore_with_same_header(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            database.write_state(path, state())
            replacement = path.with_name("replacement.sqlite3")
            value = state()
            value["items"]["two"]["config_rebase"] = None
            database.write_state(replacement, value)
            before = path.stat()
            payload = replacement.read_bytes()
            self.assertEqual(before.st_size, len(payload))
            self.assertEqual(path.read_bytes()[:100], payload[:100])
            with database.generation_batch_session(path):
                self.assertEqual(list(read_first_batch(path).state["items"]), ["one"])
                path.write_bytes(payload)
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertEqual(read_first_batch(path).state, value)

    def test_batch_session_keeps_committed_marker_after_rollback(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            value["items"]["two"]["config_rebase"] = None
            database.write_state(path, value)
            with database.generation_batch_session(path):
                self.assertEqual(read_first_batch(path).state, value)
                invalid = state()
                invalid["items"]["one"]["status"] = "invalid"
                with self.assertRaisesRegex(ValueError, "item status"):
                    database.write_state(path, invalid, changed_items=("two", "one"))
                self.assertEqual(read_first_batch(path).state, value)

    @unittest.skipUnless(os.name == "posix", "replaces an open database")
    def test_batch_session_detects_replacement_with_same_revision(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            database.write_state(path, state())
            replacement = path.with_name("replacement.sqlite3")
            value = state()
            value["items"]["two"]["config_rebase"] = None
            database.write_state(replacement, value)
            with database.generation_batch_session(path):
                self.assertEqual(set(read_first_batch(path).state["items"]), {"one"})
                replacement.replace(path)
                self.assertEqual(read_first_batch(path).state, value)

    def test_generation_batch_without_observer_still_accounts_for_other_failures(self):
        with TemporaryDirectory() as directory:
            path = database.state_path(Path(directory))
            value = state()
            value["items"].update(
                {
                    "retry": {"status": "failed"},
                    "other": {"status": "failed"},
                    "stop": {
                        "status": "failed",
                        "failure": {"kind": "cancelled", "attempt_counted": False},
                    },
                }
            )
            database.write_state(path, value)
            batch = database.read_generation_batch(
                path,
                selected_queue_ids=frozenset({"retry"}),
                allowed_queue_ids=frozenset(value["items"]),
                include_progress=False,
            )
            self.assertEqual(set(batch.state["items"]), {"retry"})
            self.assertIsNone(batch.initial_progress)
            self.assertEqual(batch.unselected_failures, 1)
            with self.assertRaisesRegex(ValueError, "item-level writes"):
                database.write_state(path, batch.state)
            self.assertEqual(database.read_state(path), value)
            missing = path.with_name("missing.sqlite3")
            with self.assertRaises(ValueError):
                database.write_state(missing, batch.state, changed_items=("retry",))
            self.assertFalse(missing.exists())

    def test_waveform_publication_requires_full_item_evidence_and_large_selection_is_supported(
        self,
    ):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            value = state()
            value["reviewed_waveform_publication"] = {"authority": "all-items"}
            database.write_state(path, value)
            self.assertEqual(
                database.read_state(path, selected_line_ids=frozenset()), value
            )
            self.assertEqual(
                database.read_state(path, selected_queue_ids=frozenset()), value
            )
            self.assertEqual(database.read_state(path, failures_only=True), value)
            del value["reviewed_waveform_publication"]
            database.write_state(path, value)
            selected = frozenset(
                {f"line:{index}" for index in range(1900)} | {"line:one"}
            )
            self.assertEqual(
                set(database.read_state(path, selected_line_ids=selected)["items"]),
                {"one"},
            )

    def test_payload_and_index_disagreement_is_rejected(self):
        for field, value in (
            ("line_id", "other"),
            ("attempts", 99),
            ("audio_sha256", "other"),
        ):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                database.write_state(path, state())
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(
                        f"UPDATE items SET {field}=? WHERE queue_id='one'", (value,)
                    )
                with self.assertRaisesRegex(ValueError, "index differs"):
                    database.read_state(path)
                with self.assertRaisesRegex(ValueError, "index differs"):
                    database.read_snapshot(path.read_bytes())

    def test_future_corrupt_and_unrelated_databases_are_never_overwritten(self):
        for damage in ("future", "application", "corrupt", "empty"):
            with self.subTest(damage=damage), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                if damage in {"future", "application"}:
                    database.write_state(path, state())
                    with closing(sqlite3.connect(path)) as connection:
                        connection.execute(
                            "PRAGMA user_version=999"
                            if damage == "future"
                            else "PRAGMA application_id=123"
                        )
                else:
                    path.write_bytes(
                        b"corrupt saved database" if damage == "corrupt" else b""
                    )
                before = path.read_bytes()
                for operation in (
                    lambda: database.read_state(path),
                    lambda: database.write_state(path, state()),
                    lambda: database.write_state(
                        path, state(), changed_items=(), controls_unchanged=True
                    ),
                    lambda: database.active_attempt(path),
                    lambda: database.read_snapshot(before),
                ):
                    with self.assertRaises(ValueError):
                        operation()
                    self.assertEqual(path.read_bytes(), before)

    def test_schema_without_committed_state_is_not_silently_initialized(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            database.write_state(path, state())
            with closing(sqlite3.connect(path)) as connection, connection:
                connection.execute("DELETE FROM run")
            before = path.read_bytes()
            for operation in (
                lambda: database.read_state(path),
                lambda: database.write_state(path, state()),
                lambda: database.write_state(
                    path, state(), changed_items=(), controls_unchanged=True
                ),
            ):
                with self.assertRaisesRegex(ValueError, "no committed state"):
                    operation()
                self.assertEqual(path.read_bytes(), before)

    def test_changed_schema_views_triggers_and_indexes_are_rejected_before_writes(self):
        changes = (
            "CREATE VIEW fake AS SELECT * FROM items",
            "CREATE TRIGGER destructive AFTER UPDATE ON run BEGIN DELETE FROM items; END",
            "ALTER TABLE items ADD COLUMN extra TEXT",
            "DROP INDEX items_line",
            "CREATE INDEX unexpected ON items(attempts)",
        )
        for statement in changes:
            with self.subTest(statement=statement), TemporaryDirectory() as directory:
                path = Path(directory) / "generation-state.sqlite3"
                database.write_state(path, state())
                with closing(sqlite3.connect(path)) as connection:
                    connection.execute(statement)
                before = path.read_bytes()
                for operation in (
                    lambda: database.read_state(path),
                    lambda: database.write_state(path, state()),
                    lambda: database.write_state(
                        path, state(), changed_items=(), controls_unchanged=True
                    ),
                    lambda: database.read_snapshot(before),
                ):
                    with self.assertRaisesRegex(ValueError, "schema objects"):
                        operation()
                    self.assertEqual(path.read_bytes(), before)

    def test_symlink_database_journals_and_parent_are_rejected(self):
        for suffix in ("", "-journal", "-wal", "-shm"):
            with self.subTest(suffix=suffix), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "generation-state.sqlite3"
                outside = root / "outside"
                outside.write_bytes(b"saved work")
                symlink_or_skip(Path(str(path) + suffix), outside)
                for operation in (
                    lambda: database.read_state(path),
                    lambda: database.write_state(path, state()),
                    lambda: database.write_state(
                        path, state(), changed_items=(), controls_unchanged=True
                    ),
                ):
                    with self.assertRaises(ValueError):
                        operation()
                self.assertEqual(outside.read_bytes(), b"saved work")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.mkdir()
            alias = root / "alias"
            symlink_or_skip(alias, outside, target_is_directory=True)
            with self.assertRaises(ValueError):
                database.write_state(alias / "generation-state.sqlite3", state())
            self.assertEqual(list(outside.iterdir()), [])

    def test_stable_read_snapshot_survives_concurrent_writer(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["items"]["one"]["attempts"] = 8
            updated = threading.Event()
            finished = threading.Event()
            errors = []
            write = database._write

            def notified(*args, **kwargs):
                write(*args, **kwargs)
                updated.set()

            def writer():
                try:
                    database.write_state(path, changed, changed_items=("one",))
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()

            with patch.object(database, "_write", side_effect=notified):
                with database._connection(path) as connection:
                    self.assertEqual(
                        connection.execute("SELECT revision FROM run").fetchone(), (1,)
                    )
                    thread = threading.Thread(target=writer)
                    thread.start()
                    self.assertTrue(updated.wait(10))
                    self.assertFalse(finished.is_set())
                    self.assertEqual(database._read(connection), original)
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(database.read_state(path), changed)

    def test_concurrent_initial_delta_publication_keeps_all_item_counters(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "generation-state.sqlite3"
            program = "from pathlib import Path; import sys; from vntts import generation_database as d; key=sys.argv[2]; d.write_state(Path(sys.argv[1]), {'queue_sha256':'a'*64,'active':None,'items':{key:{'status':'failed','attempts':int(key)}},'synthesis_controls':{}}, changed_items=(key,))"
            children = [
                subprocess.Popen(
                    [sys.executable, "-c", program, str(path), str(index)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                for index in range(6)
            ]
            try:
                for child in children:
                    _stdout, stderr = child.communicate(timeout=30)
                    self.assertEqual(child.returncode, 0, stderr.decode())
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                        child.communicate()
            result = database.read_state(path)
            self.assertEqual(set(result["items"]), {str(index) for index in range(6)})
            for index in range(6):
                self.assertEqual(result["items"][str(index)]["attempts"], index)
            self.assertEqual(list(root.iterdir()), [path])

    def test_file_snapshot_blocks_commit_until_committed_bytes_are_captured(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            database.write_state(path, original)
            changed = copy.deepcopy(original)
            changed["items"]["one"]["attempts"] = 8
            updated = threading.Event()
            finished = threading.Event()
            errors = []
            write = database._write
            read = database.read_regular_bytes

            def notified(*args, **kwargs):
                write(*args, **kwargs)
                updated.set()

            def writer():
                try:
                    database.write_state(path, changed, changed_items=("one",))
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()

            thread = threading.Thread(target=writer)

            def capture(snapshot_path):
                thread.start()
                self.assertTrue(updated.wait(10))
                self.assertFalse(finished.wait(0.1))
                return read(snapshot_path)

            with (
                patch.object(database, "_write", side_effect=notified),
                patch.object(database, "read_regular_bytes", side_effect=capture),
            ):
                payload = database.snapshot_file(path)
                thread.join(10)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(database.read_snapshot(payload), original)
            self.assertEqual(database.read_state(path), changed)

    def test_snapshot_checksum_ignores_pages_spilled_before_rollback(self):
        with (
            TemporaryDirectory() as directory,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            path = Path(directory) / "generation-state.sqlite3"
            original = state()
            original["game"] = "x" * 131072
            database.write_state(path, original)
            committed = sha256_file(path)
            started = threading.Event()

            def read_checksum():
                started.set()
                return database.snapshot_sha256(path)

            with closing(sqlite3.connect(path)) as writer:
                writer.execute("PRAGMA cache_size=4")
                writer.execute("BEGIN IMMEDIATE")
                writer.execute(
                    "UPDATE run SET metadata=replace(metadata, ?, ?)",
                    ("x" * 256, "y" * 256),
                )
                self.assertNotEqual(sha256_file(path), committed)
                reader = pool.submit(read_checksum)
                self.assertTrue(started.wait(10))
                with self.assertRaises(TimeoutError):
                    reader.result(timeout=0.1)
                writer.rollback()
            self.assertEqual(reader.result(timeout=10), committed)

    def test_another_queue_cannot_replace_saved_state(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generation-state.sqlite3"
            database.write_state(path, state())
            changed = state()
            changed["queue_sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "another queue"):
                database.write_state(path, changed)
            self.assertEqual(database.read_state(path), state())


if __name__ == "__main__":
    unittest.main()
