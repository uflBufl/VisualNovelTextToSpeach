import hashlib
import json
import threading
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from tests.authoring_fixtures import (
    create_pending_cohort_workspace,
    current_carry_fields,
    write_legacy_fixture,
)
from tests.generation_state_fixtures import replace_generation_state
from tests.symlink_support import symlink_or_skip
from vntts import generation_database
from vntts.authoring import cohort_review as cohort_review_module
from vntts.authoring import workspace_inspection as inspection_module
from vntts.authoring.bulk_generation import _canonical_sha256
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.cohort_review import (
    CohortReviewError,
    apply_cohort_review_decision,
    build_cohort_review_decision,
    build_cohort_review_plan,
    execute_cohort_review_decision,
    load_cohort_review_decision,
    load_cohort_review_plan,
    write_cohort_review_decision,
    write_cohort_review_plan,
)
from vntts.authoring.generation_manifest import approved_manifest_entries


class AuthoringCohortReviewTest(unittest.TestCase):
    def create_pending_workspace(self, root):
        return create_pending_cohort_workspace(root)

    def test_projection_captures_committed_controls_before_a_concurrent_commit(self):
        with TemporaryDirectory() as directory:
            workspace, path, queue_id = self.create_pending_workspace(Path(directory))
            original = generation_database.read_state(path)
            changed = deepcopy(original)
            changed["items"][queue_id]["attempts"] += 1
            updated, finished = threading.Event(), threading.Event()
            errors = []
            write = generation_database._write
            plan = build_cohort_review_plan(workspace)
            read = generation_database._review_digest

            def notified(*args, **kwargs):
                write(*args, **kwargs)
                updated.set()

            def writer():
                try:
                    generation_database.write_state(
                        path, changed, changed_items=(queue_id,)
                    )
                except BaseException as error:
                    errors.append(error)
                finally:
                    finished.set()

            thread = threading.Thread(target=writer)

            def capture(connection, candidate):
                self.assertEqual(candidate, path)
                thread.start()
                self.assertTrue(updated.wait(10))
                self.assertFalse(finished.wait(0.1))
                return read(connection, candidate)

            try:
                with (
                    patch.object(generation_database, "_write", side_effect=notified),
                    patch.object(
                        generation_database, "_review_digest", side_effect=capture
                    ),
                ):
                    _directory, _queue, _path, rows = (
                        cohort_review_module._load_bound_review_workspace(
                            workspace, plan.document, frozenset({queue_id})
                        )
                    )
            finally:
                thread.join(10)

            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(rows, {queue_id: original["items"][queue_id]})
            self.assertEqual(generation_database.read_state(path), changed)

    def test_second_state_projection_cannot_hide_pending_items(self):
        with TemporaryDirectory() as directory:
            workspace, path, queue_id = self.create_pending_workspace(Path(directory))
            payload = path.read_bytes()
            original_load = inspection_module.load_generation_state_object_snapshot
            original_project = inspection_module._list_review_items_from_read
            state_reads = 0

            def alternate_second_capture(candidate, *arguments, **keywords):
                nonlocal state_reads
                if Path(candidate) == path:
                    state_reads += 1
                    if state_reads == 2:
                        alternate = generation_database.read_snapshot(payload)
                        alternate["items"][queue_id].update(
                            status="approved", review_status="approved"
                        )
                        replace_generation_state(path, alternate)
                return original_load(candidate, *arguments, **keywords)

            def restore_after_projection(*arguments, **keywords):
                rows = original_project(*arguments, **keywords)
                path.write_bytes(payload)
                return rows

            with (
                patch.object(
                    inspection_module,
                    "load_generation_state_object_snapshot",
                    side_effect=alternate_second_capture,
                ),
                patch.object(
                    inspection_module,
                    "_list_review_items_from_read",
                    side_effect=restore_after_projection,
                ),
            ):
                plan = build_cohort_review_plan(workspace)
            self.assertEqual(state_reads, 1)
            self.assertEqual(plan.document["pending_item_count"], 1)
            self.assertEqual(
                plan.document["state_sha256"], hashlib.sha256(payload).hexdigest()
            )

    def test_review_snapshot_binds_rows_and_state_even_when_no_pending_rows(self):
        with TemporaryDirectory() as directory:
            workspace, path, queue_id = self.create_pending_workspace(Path(directory))
            for status, review_status in (
                ("generated", "pending_review"),
                ("approved", "approved"),
            ):
                state = generation_database.read_state(path)
                state["items"][queue_id].update(
                    status=status, review_status=review_status
                )
                replace_generation_state(path, state)
                snapshot = inspection_module.load_review_items_snapshot(workspace)
                self.assertEqual(snapshot.state, state)
                self.assertEqual(
                    snapshot.state_sha256, hashlib.sha256(path.read_bytes()).hexdigest()
                )
                self.assertEqual(snapshot.items[0].status, status)
                self.assertEqual(snapshot.items[0].review_status, review_status)
                self.assertEqual(
                    snapshot.items[0].authority.state_sha256, snapshot.state_sha256
                )
                self.assertEqual(
                    snapshot.items, inspection_module.list_review_items(workspace)
                )
                plan = build_cohort_review_plan(workspace)
                self.assertEqual(plan.document["state_sha256"], snapshot.state_sha256)
                self.assertEqual(
                    plan.document["pending_item_count"], int(status == "generated")
                )

    def test_review_snapshot_keeps_active_review_and_rejects_old_schema(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, path, queue_id = self.create_pending_workspace(
                root / "workspace"
            )
            fixture = write_legacy_fixture(root / "legacy")
            active = generation_database.read_state(fixture["state"])["active"]
            self.assertEqual(active["queue_id"], queue_id)
            queue_item = VoiceGenerationQueue.load(workspace / "queue.jsonl").items[0]
            state = generation_database.read_state(path)
            result = state["items"][queue_id]
            result.update(
                current_carry_fields(
                    workspace, queue_item, path.parent / result["path"]
                )
            )
            result.update(status="generated", review_status="pending_review")
            replace_generation_state(path, state)
            for schema in (
                "vntts.authoring-generation-state",
                "r1999.bulk-generation-state",
            ):
                state = generation_database.read_state(path)
                state["schema"] = schema
                state["active"] = active
                replace_generation_state(path, state)
                if schema == "r1999.bulk-generation-state":
                    with self.assertRaisesRegex(
                        CohortReviewError, "Unsupported generation state schema"
                    ):
                        build_cohort_review_plan(workspace)
                    continue
                snapshot = inspection_module.load_review_items_snapshot(workspace)
                self.assertEqual(snapshot.state["active"], active)
                plan = build_cohort_review_plan(workspace)
                self.assertEqual(plan.document["pending_item_count"], 1)
                self.assertEqual(plan.document["state_sha256"], snapshot.state_sha256)

    def test_review_snapshot_without_state_keeps_empty_list_behavior(self):
        with TemporaryDirectory() as directory:
            workspace, path, _queue_id = self.create_pending_workspace(Path(directory))
            path.unlink()
            self.assertIsNone(inspection_module.load_review_items_snapshot(workspace))
            self.assertEqual(inspection_module.list_review_items(workspace), ())
            with self.assertRaisesRegex(CohortReviewError, "no generation state"):
                build_cohort_review_plan(workspace)

    def test_plan_is_deterministic_and_samples_every_attention_item(self):
        with TemporaryDirectory() as directory:
            workspace, _state, queue_id = self.create_pending_workspace(Path(directory))

            first = build_cohort_review_plan(workspace)
            second = build_cohort_review_plan(workspace)

        self.assertEqual(first, second)
        self.assertEqual(first.document["schema_version"], 1)
        self.assertEqual(first.document["policy"]["schema_version"], 3)
        self.assertEqual(
            first.document["policy"]["attention_thresholds"],
            {
                "silence_ratio_at_least": None,
                "internal_pause_seconds_at_least": 1.2,
            },
        )
        self.assertEqual(first.document["cohort_count"], 1)
        self.assertEqual(first.document["pending_item_count"], 1)
        self.assertEqual(first.document["sample_item_count"], 1)
        cohort = first.document["cohorts"][0]
        self.assertEqual(cohort["sample_queue_ids"], [queue_id])
        self.assertEqual(cohort["items"][0]["queue_id"], queue_id)
        # Pace is report-only. A slow line without a waveform defect stays in
        # the ordinary clean sample instead of becoming mandatory attention.
        self.assertEqual(cohort["items"][0]["technical_flags"], [])
        self.assertGreater(cohort["items"][0]["words_per_minute"], 0)
        self.assertEqual(cohort["items"][0]["pace_advisories"], [])
        self.assertTrue(cohort["items"][0]["sampled"])
        self.assertEqual(first.plan_id, first.document["plan_id"])

    def test_sampling_reads_records_once_and_preserves_attention_and_expansion(self):
        class CountedRecords(list):
            def __iter__(self):
                self.traversals += 1
                return super().__iter__()

        values = [
            {
                "queue_id": f"{bucket}-{index}",
                "length_bucket": bucket,
                "technical_flags": ["pause"] if index == 0 else [],
            }
            for bucket in ("short", "medium", "long")
            for index in range(7)
        ]
        attention = {f"{bucket}-0" for bucket in ("short", "medium", "long")}
        previous = attention
        for count in range(1, 6):
            with self.subTest(count=count):
                records = CountedRecords(values)
                records.traversals = 0
                sampled = cohort_review_module._sample_cohort_queue_ids(
                    "a" * 64, records, count
                )
                self.assertEqual(records.traversals, 1)
                self.assertTrue(previous.issubset(sampled))
                self.assertEqual(len(sampled), 3 * (count + 1))
                self.assertEqual(
                    sampled,
                    cohort_review_module._sample_cohort_queue_ids(
                        "a" * 64, tuple(reversed(values)), count
                    ),
                )
                for bucket in ("short", "medium", "long"):
                    self.assertEqual(
                        sum(queue_id.startswith(bucket) for queue_id in sampled),
                        count + 1,
                    )
                previous = sampled

    def test_plan_selection_accepts_iterables_and_preserves_exact_identity(self):
        with TemporaryDirectory() as directory:
            workspace, _state, queue_id = self.create_pending_workspace(Path(directory))
            expected = build_cohort_review_plan(workspace, queue_ids=[queue_id])
            for selected in ((queue_id,), {queue_id}, iter([queue_id])):
                self.assertEqual(
                    build_cohort_review_plan(workspace, queue_ids=selected), expected
                )
            for selected in (queue_id, b"queue", iter([]), iter([queue_id, queue_id])):
                with self.assertRaises(CohortReviewError):
                    build_cohort_review_plan(workspace, queue_ids=selected)

    def test_plan_loader_validates_nested_records_and_inventory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            output = root / "malformed-plan.json"

            mutations = (
                lambda d: d["cohorts"][0]["items"][0].__setitem__("queue_id", []),
                lambda d: d["cohorts"][0]["items"][0].__setitem__(
                    "audio_sha256", "bad"
                ),
                lambda d: d["cohorts"][0]["items"][0].__setitem__(
                    "technical_flags", [[]]
                ),
                lambda d: d["cohorts"][0]["items"][0].__setitem__("word_count", True),
                lambda d: d["cohorts"][0]["items"][0].__setitem__("word_count", -1),
                lambda d: d["cohorts"][0]["items"][0].__setitem__(
                    "length_bucket", "wrong"
                ),
                lambda d: d["cohorts"][0]["items"][0].__setitem__("sampled", False),
                lambda d: d["cohorts"][0].__setitem__("sample_queue_ids", [[]]),
                lambda d: d["cohorts"][0].__setitem__(
                    "sample_queue_ids", [queue_id, queue_id]
                ),
                lambda d: d["cohorts"][0].__setitem__("sample_queue_ids", ["missing"]),
                lambda d: d["cohorts"][0]["items"].append(
                    deepcopy(d["cohorts"][0]["items"][0])
                ),
                lambda d: d["cohorts"][0].__setitem__("item_count", 2),
                lambda d: d["cohorts"][0].__setitem__("attention_count", 1),
                lambda d: d["cohorts"][0]["identity"].__setitem__(
                    "provider", "changed"
                ),
                lambda d: d.__setitem__("sample_item_count", 2),
                lambda d: d.__setitem__("pending_item_count", 2),
                lambda d: d.__setitem__("cohort_count", 2),
                lambda d: d.__setitem__("blocked_item_count", 1),
                lambda d: d.__setitem__(
                    "blocked_items",
                    [{"queue_id": queue_id, "line_id": "blocked", "reason": "unbound"}],
                ),
                lambda d: d["policy"]["length_buckets"].__setitem__(
                    "short_max_words", 6.0
                ),
            )
            for index, mutate in enumerate(mutations):
                with self.subTest(mutation=index):
                    document = deepcopy(plan.document)
                    mutate(document)
                    document["plan_id"] = _canonical_sha256(
                        {
                            key: value
                            for key, value in document.items()
                            if key != "plan_id"
                        }
                    )
                    output.write_text(json.dumps(document))
                    with self.assertRaises(CohortReviewError):
                        load_cohort_review_plan(output)

    def test_legacy_plans_do_not_require_optional_pace_reports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, _queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            output = root / "legacy-plan.json"
            for version in (1, 2, 3):
                with self.subTest(version=version):
                    document = deepcopy(plan.document)
                    for item in document["cohorts"][0]["items"]:
                        for field in (
                            "words_per_minute",
                            "pace_baseline_wpm",
                            "pace_ratio",
                            "pace_baseline_scope",
                            "pace_advisories",
                        ):
                            item.pop(field, None)
                    document["policy"]["schema_version"] = version
                    if version == 1:
                        document["policy"].pop("attention_thresholds")
                    elif version == 2:
                        document["policy"]["attention_thresholds"] = {
                            "silence_ratio_at_least": 0.3,
                            "internal_pause_seconds_at_least": 1.0,
                        }
                    document["plan_id"] = _canonical_sha256(
                        {
                            key: value
                            for key, value in document.items()
                            if key != "plan_id"
                        }
                    )
                    output.write_text(json.dumps(document))
                    self.assertEqual(load_cohort_review_plan(output).document, document)

    def test_decision_enums_raise_domain_errors_in_builders_and_loaders(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            accepted = build_cohort_review_decision(
                plan, cohort_id, "accepted", reviewed_queue_ids=[queue_id]
            )
            output = root / "invalid-decision.json"
            for value in ([], {}, True, 4, None, "unknown"):
                with self.subTest(value=value):
                    with self.assertRaises(CohortReviewError):
                        build_cohort_review_decision(
                            plan, cohort_id, value, reviewed_queue_ids=[queue_id]
                        )
                    with self.assertRaises(CohortReviewError):
                        build_cohort_review_decision(
                            plan,
                            cohort_id,
                            "accepted",
                            reviewed_queue_ids=[queue_id],
                            sample_assessments={
                                queue_id: {"assessment": value, "defect_reasons": []}
                            },
                        )
                    for mutate in (
                        lambda d: d.__setitem__("decision", value),
                        lambda d: d["sample_assessments"][0].__setitem__(
                            "assessment", value
                        ),
                        lambda d: d["item_review_statuses"][0].__setitem__(
                            "review_status", value
                        ),
                    ):
                        document = deepcopy(accepted.document)
                        mutate(document)
                        document["decision_id"] = _canonical_sha256(
                            {
                                key: item
                                for key, item in document.items()
                                if key != "decision_id"
                            }
                        )
                        output.write_text(json.dumps(document))
                        with self.assertRaises(CohortReviewError):
                            load_cohort_review_decision(output)

    def test_all_decision_versions_preserve_terminal_and_expand_statuses(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            output = root / "versioned-decision.json"
            for name in ("accepted", "rejected", "expand"):
                decision = build_cohort_review_decision(
                    plan,
                    cohort_id,
                    name,
                    reviewed_queue_ids=[queue_id],
                    next_clean_samples_per_bucket=2 if name == "expand" else None,
                )
                for version in (1, 2, 3, 4):
                    with self.subTest(decision=name, version=version):
                        document = deepcopy(decision.document)
                        document["schema_version"] = version
                        if version < 3:
                            document.pop("item_review_statuses")
                        if version == 1:
                            for assessment in document["sample_assessments"]:
                                assessment.pop("defect_reasons")
                        document["decision_id"] = _canonical_sha256(
                            {
                                key: item
                                for key, item in document.items()
                                if key != "decision_id"
                            }
                        )
                        output.write_text(json.dumps(document))
                        self.assertEqual(
                            load_cohort_review_decision(output).document, document
                        )

    def test_legacy_null_item_statuses_preserve_terminal_projection(self):
        for version in (1, 2):
            for name, expected in (("accepted", "approved"), ("rejected", "rejected")):
                with (
                    self.subTest(version=version, decision=name),
                    TemporaryDirectory() as directory,
                ):
                    workspace, state_path, queue_id = self.create_pending_workspace(
                        Path(directory)
                    )
                    plan = build_cohort_review_plan(workspace)
                    decision = build_cohort_review_decision(
                        plan,
                        plan.document["cohorts"][0]["cohort_id"],
                        name,
                        reviewed_queue_ids=[queue_id],
                    ).to_dict()
                    decision["schema_version"] = version
                    decision["item_review_statuses"] = None
                    decision.pop("sample_assessments")
                    decision["decision_id"] = _canonical_sha256(
                        {
                            key: value
                            for key, value in decision.items()
                            if key != "decision_id"
                        }
                    )
                    projection = apply_cohort_review_decision(workspace, plan, decision)
                    self.assertEqual(projection.queue_ids, (queue_id,))
                    self.assertEqual(projection.review_status, expected)
                    state = generation_database.read_state(state_path)
                    self.assertEqual(
                        state["items"][queue_id]["review_status"], expected
                    )
                    self.assertEqual(
                        state["items"][queue_id]["cohort_review"][
                            "item_review_statuses"
                        ],
                        [],
                    )
                    self.assertIsNone(decision["item_review_statuses"])

    def test_projection_rejects_noninteger_workspace_version_before_state_write(self):
        with TemporaryDirectory() as directory:
            workspace, state, queue_id = self.create_pending_workspace(Path(directory))
            plan = build_cohort_review_plan(workspace)
            decision = build_cohort_review_decision(
                plan,
                plan.document["cohorts"][0]["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )
            workspace_path = workspace / "workspace.json"
            configuration = json.loads(workspace_path.read_text())
            before = state.read_bytes()
            for version in (float(configuration["schema_version"]), True, []):
                with self.subTest(version=version):
                    workspace_path.write_text(
                        json.dumps(dict(configuration, schema_version=version))
                    )
                    with self.assertRaisesRegex(
                        CohortReviewError, "Unsupported authoring workspace"
                    ):
                        apply_cohort_review_decision(workspace, plan, decision)
                    self.assertEqual(state.read_bytes(), before)

    def test_legacy_policy_v1_plan_remains_readable(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, _queue_id = self.create_pending_workspace(root)
            document = deepcopy(build_cohort_review_plan(workspace).document)
            document["policy"]["schema_version"] = 1
            document["policy"].pop("attention_thresholds")
            document["plan_id"] = _canonical_sha256(
                {key: value for key, value in document.items() if key != "plan_id"}
            )
            path = root / "legacy-plan.json"
            path.write_text(json.dumps(document), encoding="utf-8")

            loaded = load_cohort_review_plan(path)

        self.assertEqual(loaded.document["policy"]["schema_version"], 1)
        self.assertNotIn("attention_thresholds", loaded.document["policy"])

    def test_policy_v3_threshold_tamper_is_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, _queue_id = self.create_pending_workspace(root)
            document = deepcopy(build_cohort_review_plan(workspace).document)
            document["policy"]["attention_thresholds"][
                "internal_pause_seconds_at_least"
            ] = 1.0
            document["plan_id"] = _canonical_sha256(
                {key: value for key, value in document.items() if key != "plan_id"}
            )
            path = root / "tampered-plan.json"
            path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(CohortReviewError, "thresholds are invalid"):
                load_cohort_review_plan(path)

    def test_plan_rejects_non_integer_versions_and_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state, _queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace).document

            def assert_rejected(mutate):
                document = deepcopy(plan)
                mutate(document)
                document["plan_id"] = _canonical_sha256(
                    {key: value for key, value in document.items() if key != "plan_id"}
                )
                path = root / "forged-plan.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(CohortReviewError, "must be an integer"):
                    load_cohort_review_plan(path)

            assert_rejected(lambda value: value.__setitem__("schema_version", True))

            def legacy_policy_version(value):
                value["policy"]["schema_version"] = 1.0
                value["policy"].pop("attention_thresholds")

            assert_rejected(legacy_policy_version)
            assert_rejected(lambda value: value.__setitem__("cohort_count", True))
            assert_rejected(lambda value: value.__setitem__("pending_item_count", 1.0))
            assert_rejected(lambda value: value.__setitem__("sample_item_count", True))
            assert_rejected(lambda value: value.__setitem__("blocked_item_count", 1.0))
            assert_rejected(
                lambda value: value["cohorts"][0].__setitem__("item_count", True)
            )
            assert_rejected(
                lambda value: value["cohorts"][0].__setitem__("attention_count", 1.0)
            )

    def test_terminal_item_is_not_planned_again(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, _queue_id = self.create_pending_workspace(
                Path(directory)
            )
            state = generation_database.read_state(state_path)
            result = next(iter(state["items"].values()))
            result["status"] = "approved"
            result["review_status"] = "approved"
            replace_generation_state(state_path, state)

            plan = build_cohort_review_plan(workspace)

        self.assertEqual(plan.document["cohort_count"], 0)
        self.assertEqual(plan.document["pending_item_count"], 0)
        self.assertEqual(plan.document["sample_item_count"], 0)

    def test_incomplete_legacy_provenance_is_reported_not_guessed(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, _queue_id = self.create_pending_workspace(
                Path(directory)
            )
            state = generation_database.read_state(state_path)
            next(iter(state["items"].values())).pop("generation_profile")
            replace_generation_state(state_path, state)

            with self.assertRaisesRegex(CohortReviewError, "generation_profile"):
                build_cohort_review_plan(workspace)

    def test_seed_change_creates_a_distinct_plan_and_cohort(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, _queue_id = self.create_pending_workspace(
                Path(directory)
            )
            first = build_cohort_review_plan(workspace)
            state = generation_database.read_state(state_path)
            next(iter(state["items"].values()))["seed"] += 1
            replace_generation_state(state_path, state)

            second = build_cohort_review_plan(workspace)

        self.assertNotEqual(first.plan_id, second.plan_id)
        self.assertNotEqual(
            first.document["cohorts"][0]["cohort_id"],
            second.document["cohorts"][0]["cohort_id"],
        )

    def test_state_change_during_projection_fails_closed(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, _queue_id = self.create_pending_workspace(
                Path(directory)
            )

            def mutate(*_arguments, **_keywords):
                state = generation_database.read_state(state_path)
                state["active"] = {"phase": "changed"}
                replace_generation_state(state_path, state)
                return ()

            with (
                patch(
                    "vntts.authoring.workspace_inspection._list_review_items_from_read",
                    side_effect=mutate,
                ),
                self.assertRaisesRegex(CohortReviewError, "state changed"),
            ):
                build_cohort_review_plan(workspace)

    def test_sample_count_is_bounded(self):
        with self.assertRaisesRegex(CohortReviewError, "integer from 1 to 5"):
            build_cohort_review_plan("unused", clean_samples_per_bucket=0)

    def test_exact_selection_rejects_items_that_are_not_pending(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace, queue_ids=[queue_id])
            with self.assertRaisesRegex(CohortReviewError, "not pending"):
                build_cohort_review_plan(workspace, queue_ids=["missing"])

        self.assertEqual(plan.document["policy"]["selected_queue_ids"], [queue_id])
        self.assertEqual(plan.document["pending_item_count"], 1)

    def test_cli_prints_the_same_public_plan(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            expected = build_cohort_review_plan(
                workspace, queue_ids=[queue_id]
            ).document
            stdout = StringIO()

            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "cohort-review-plan",
                        str(workspace),
                        "--queue-id",
                        queue_id,
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue()), expected)
        self.assertEqual(
            expected["policy"]["selected_queue_ids"],
            [queue_id],
        )

    def test_accept_requires_every_sample_and_binds_every_target_wav(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort = plan.document["cohorts"][0]

            with self.assertRaisesRegex(CohortReviewError, "Every sampled WAV"):
                build_cohort_review_decision(
                    plan,
                    cohort["cohort_id"],
                    "accepted",
                    reviewed_queue_ids=[],
                )
            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )

        self.assertEqual(decision.document["projection_review_status"], "approved")
        self.assertEqual(
            decision.document["sample_assessments"],
            [
                {
                    "queue_id": queue_id,
                    "assessment": "heard",
                    "defect_reasons": [],
                }
            ],
        )
        self.assertEqual(decision.document["reviewed_samples"][0]["queue_id"], queue_id)
        self.assertEqual(decision.document["target_items"][0]["queue_id"], queue_id)
        self.assertEqual(
            decision.document["target_items"][0]["audio_sha256"],
            cohort["items"][0]["audio_sha256"],
        )

    def test_terminal_apply_uses_bound_state_instead_of_rescanning_plan(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            decision = build_cohort_review_decision(
                plan,
                plan.document["cohorts"][0]["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )

            with (
                patch(
                    "vntts.authoring.cohort_review.build_cohort_review_plan",
                    side_effect=AssertionError("full plan rescan"),
                ),
                patch(
                    "vntts.authoring.cohort_review.load_review_items_snapshot",
                    side_effect=AssertionError("review state rescan"),
                ),
            ):
                projection = apply_cohort_review_decision(workspace, plan, decision)

        self.assertEqual(projection.queue_ids, (queue_id,))

    def test_reject_requires_reviewed_evidence_but_not_every_sample(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]

            with self.assertRaisesRegex(CohortReviewError, "at least one"):
                build_cohort_review_decision(
                    plan, cohort_id, "rejected", reviewed_queue_ids=[]
                )
            decision = build_cohort_review_decision(
                plan, cohort_id, "rejected", reviewed_queue_ids=[queue_id]
            )

        self.assertEqual(decision.document["projection_review_status"], "rejected")

    def test_bad_sample_is_bound_to_rejection_and_blocks_acceptance(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]

            with self.assertRaisesRegex(CohortReviewError, "marked as bad"):
                build_cohort_review_decision(
                    plan,
                    cohort_id,
                    "accepted",
                    reviewed_queue_ids=[queue_id],
                    sample_assessments={queue_id: "bad"},
                )
            decision = build_cohort_review_decision(
                plan,
                cohort_id,
                "rejected",
                reviewed_queue_ids=[queue_id],
                sample_assessments={queue_id: "bad"},
            )

        self.assertEqual(
            decision.document["sample_assessments"],
            [
                {
                    "queue_id": queue_id,
                    "assessment": "bad",
                    "defect_reasons": ["unspecified"],
                }
            ],
        )

    def test_bad_sample_preserves_multiple_explicit_defect_reasons(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]

            decision = build_cohort_review_decision(
                plan,
                cohort_id,
                "rejected",
                reviewed_queue_ids=[queue_id],
                sample_assessments={
                    queue_id: {
                        "assessment": "bad",
                        "defect_reasons": [
                            "repetition",
                            "pause_or_pacing",
                        ],
                    }
                },
            )

        self.assertEqual(
            decision.document["sample_assessments"][0]["defect_reasons"],
            ["pause_or_pacing", "repetition"],
        )

    def test_version_one_decision_remains_readable_without_guessed_reasons(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            document = deepcopy(
                build_cohort_review_decision(
                    plan,
                    cohort_id,
                    "rejected",
                    reviewed_queue_ids=[queue_id],
                    sample_assessments={queue_id: "bad"},
                ).document
            )
            document["schema_version"] = 1
            document.pop("item_review_statuses")
            for assessment in document["sample_assessments"]:
                assessment.pop("defect_reasons")
            document["decision_id"] = _canonical_sha256(
                {key: value for key, value in document.items() if key != "decision_id"}
            )
            path = root / "legacy-decision.json"
            path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")

            loaded = load_cohort_review_decision(path)

        self.assertNotIn("defect_reasons", loaded.document["sample_assessments"][0])

    def test_decision_rejects_non_integer_schema_versions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            decision = build_cohort_review_decision(
                plan,
                plan.document["cohorts"][0]["cohort_id"],
                "rejected",
                reviewed_queue_ids=[queue_id],
            ).document

            def assert_rejected(mutate):
                document = deepcopy(decision)
                mutate(document)
                document["decision_id"] = _canonical_sha256(
                    {
                        key: value
                        for key, value in document.items()
                        if key != "decision_id"
                    }
                )
                path = root / "forged-decision.json"
                path.write_text(json.dumps(document), encoding="utf-8")
                with self.assertRaisesRegex(CohortReviewError, "must be an integer"):
                    load_cohort_review_decision(path)

            def legacy_schema_version(value):
                value["schema_version"] = True
                value.pop("item_review_statuses")
                for assessment in value["sample_assessments"]:
                    assessment.pop("defect_reasons")

            assert_rejected(legacy_schema_version)
            assert_rejected(
                lambda value: value["plan_policy"].__setitem__("schema_version", 1.0)
            )

    def test_split_decision_binds_each_individually_sampled_target(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = deepcopy(build_cohort_review_plan(workspace).document)
            cohort = plan["cohorts"][0]
            second = deepcopy(cohort["items"][0])
            second.update(
                {
                    "queue_id": f"{queue_id}-second",
                    "line_id": f"{second['line_id']}-second",
                    "text_sha256": "c" * 64,
                    "audio_sha256": "d" * 64,
                    "sampled": True,
                }
            )
            cohort["items"].append(second)
            cohort["item_count"] = 2
            cohort["sample_queue_ids"].append(second["queue_id"])
            plan["pending_item_count"] = 2
            plan["sample_item_count"] = 2
            plan["plan_id"] = _canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_id"}
            )

            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "split",
                reviewed_queue_ids=[queue_id, second["queue_id"]],
                sample_assessments={
                    queue_id: {
                        "assessment": "bad",
                        "defect_reasons": ["pause_or_pacing"],
                    },
                    second["queue_id"]: "acceptable",
                },
            )

        self.assertIsNone(decision.document["projection_review_status"])
        self.assertEqual(
            decision.document["item_review_statuses"],
            [
                {"queue_id": queue_id, "review_status": "rejected"},
                {"queue_id": second["queue_id"], "review_status": "approved"},
            ],
        )

    def test_split_decision_leaves_an_unsampled_target_pending(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = deepcopy(build_cohort_review_plan(workspace).document)
            cohort = plan["cohorts"][0]
            second = deepcopy(cohort["items"][0])
            second.update(
                {
                    "queue_id": f"{queue_id}-unsampled",
                    "line_id": f"{second['line_id']}-unsampled",
                    "text_sha256": "c" * 64,
                    "audio_sha256": "d" * 64,
                    "sampled": False,
                }
            )
            cohort["items"].append(second)
            cohort["item_count"] = 2
            plan["pending_item_count"] = 2
            plan["plan_id"] = _canonical_sha256(
                {key: value for key, value in plan.items() if key != "plan_id"}
            )

            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "split",
                reviewed_queue_ids=[queue_id],
                sample_assessments={
                    queue_id: {
                        "assessment": "bad",
                        "defect_reasons": ["pause_or_pacing"],
                    }
                },
            )

        self.assertEqual(decision.document["schema_version"], 4)
        self.assertEqual(
            decision.document["item_review_statuses"],
            [
                {"queue_id": queue_id, "review_status": "rejected"},
                {"queue_id": second["queue_id"], "review_status": "pending_review"},
            ],
        )

    def test_expand_requires_complete_current_sample_and_larger_bound(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]

            with self.assertRaisesRegex(CohortReviewError, "larger integer"):
                build_cohort_review_decision(
                    plan,
                    cohort_id,
                    "expand",
                    reviewed_queue_ids=[queue_id],
                    next_clean_samples_per_bucket=1,
                )
            decision = build_cohort_review_decision(
                plan,
                cohort_id,
                "expand",
                reviewed_queue_ids=[queue_id],
                next_clean_samples_per_bucket=2,
            )

        self.assertIsNone(decision.document["projection_review_status"])
        self.assertEqual(decision.document["next_clean_samples_per_bucket"], 2)

    def test_plan_identity_tamper_is_rejected(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, _queue_id = self.create_pending_workspace(
                Path(directory)
            )
            document = build_cohort_review_plan(workspace).to_dict()
            document["state_sha256"] = "0" * 64

            with self.assertRaisesRegex(CohortReviewError, "identity is invalid"):
                build_cohort_review_decision(
                    document,
                    document["cohorts"][0]["cohort_id"],
                    "accepted",
                    reviewed_queue_ids=document["cohorts"][0]["sample_queue_ids"],
                )

    def test_plan_and_decision_publish_without_replacement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            plan_path = root / "review-plan.json"
            write_cohort_review_plan(plan, plan_path)
            loaded = load_cohort_review_plan(plan_path)
            cohort_id = loaded.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                loaded, cohort_id, "accepted", reviewed_queue_ids=[queue_id]
            )
            decision_path = root / "decision.json"
            write_cohort_review_decision(decision, decision_path)

            with self.assertRaisesRegex(CohortReviewError, "output exists"):
                write_cohort_review_plan(plan, plan_path)
            with self.assertRaisesRegex(CohortReviewError, "output exists"):
                write_cohort_review_decision(decision, decision_path)
            self.assertEqual(
                json.loads(decision_path.read_text(encoding="utf-8")),
                decision.document,
            )

    def test_cli_records_exact_decision_from_published_plan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            plan_path = root / "review-plan.json"
            decision_path = root / "decision.json"
            write_cohort_review_plan(plan, plan_path)
            stdout = StringIO()

            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "cohort-review-decision",
                        str(plan_path),
                        cohort_id,
                        "accepted",
                        "--reviewed-queue-id",
                        queue_id,
                        "--output",
                        str(decision_path),
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertEqual(
                json.loads(stdout.getvalue()),
                json.loads(decision_path.read_text(encoding="utf-8")),
            )

    def test_execute_checks_only_targets_and_rechecks_after_writing_evidence(self):
        for changed in (False, True):
            with self.subTest(changed=changed), TemporaryDirectory() as directory:
                workspace, path, queue_id = self.create_pending_workspace(
                    Path(directory)
                )
                plan = build_cohort_review_plan(workspace)
                decision = build_cohort_review_decision(
                    plan,
                    plan.document["cohorts"][0]["cohort_id"],
                    "accepted",
                    reviewed_queue_ids=[queue_id],
                )
                write = cohort_review_module._write_or_validate_document

                def save_evidence(target, document, label):
                    write(target, document, label)
                    if changed and target.name.startswith("decision-"):
                        config = workspace / "workspace.json"
                        data = json.loads(config.read_text(encoding="utf-8"))
                        data["narrator_character"] = "Changed narrator"
                        config.write_text(json.dumps(data), encoding="utf-8")

                with (
                    patch.object(
                        cohort_review_module,
                        "_write_or_validate_document",
                        save_evidence,
                    ),
                    patch.object(
                        generation_database,
                        "_read_items",
                        wraps=generation_database._read_items,
                    ) as reads,
                ):
                    if changed:
                        with self.assertRaisesRegex(
                            CohortReviewError, "configuration changed"
                        ):
                            execute_cohort_review_decision(workspace, plan, decision)
                    else:
                        execute_cohort_review_decision(workspace, plan, decision)
                selections = [call.args[2] for call in reads.call_args_list]
                self.assertTrue(
                    all(ids is not None and ids <= {queue_id} for ids in selections)
                )
                if changed:
                    self.assertFalse(any(selections))
                status = generation_database.read_state(path)["items"][queue_id][
                    "review_status"
                ]
                self.assertEqual(status, "pending_review" if changed else "approved")

    def test_terminal_decision_preserves_exact_state_and_playback_provenance(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort = plan.document["cohorts"][0]
            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )

            result = apply_cohort_review_decision(workspace, plan, decision)
            state = generation_database.read_state(state_path)
            entries = approved_manifest_entries(state, state_path.parent)

        self.assertEqual(result.queue_ids, (queue_id,))
        self.assertEqual(result.review_status, "approved")
        self.assertEqual(state["items"][queue_id]["status"], "approved")
        self.assertEqual(state["items"][queue_id]["review_status"], "approved")
        provenance = state["items"][queue_id]["cohort_review"]
        self.assertEqual(provenance["decision_id"], decision.decision_id)
        self.assertEqual(
            provenance["target_audio_sha256"],
            cohort["items"][0]["audio_sha256"],
        )
        self.assertEqual(len(entries), 1)
        self.assertEqual(
            entries[0]["cohort_review"]["decision_id"],
            decision.decision_id,
        )

    def test_changed_wav_blocks_projection_without_state_mutation(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort = plan.document["cohorts"][0]
            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "rejected",
                reviewed_queue_ids=[queue_id],
            )
            before = state_path.read_bytes()
            state = generation_database.read_snapshot(before)
            audio = state_path.parent / state["items"][queue_id]["path"]
            audio.write_bytes(audio.read_bytes() + b"changed")

            with self.assertRaisesRegex(
                CohortReviewError, "checksum mismatch|authority changed"
            ):
                apply_cohort_review_decision(workspace, plan, decision)

            self.assertEqual(state_path.read_bytes(), before)

    def test_changed_workspace_configuration_blocks_projection(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            decision = build_cohort_review_decision(
                plan,
                plan.document["cohorts"][0]["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )
            state_before = state_path.read_bytes()
            workspace_path = workspace / "workspace.json"
            document = json.loads(workspace_path.read_text(encoding="utf-8"))
            document["narrator_character"] = "Changed narrator"
            workspace_path.write_text(json.dumps(document), encoding="utf-8")

            with self.assertRaisesRegex(CohortReviewError, "configuration changed"):
                apply_cohort_review_decision(workspace, plan, decision)

            self.assertEqual(state_path.read_bytes(), state_before)

    def test_expand_decision_never_changes_generation_state(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                plan,
                cohort_id,
                "expand",
                reviewed_queue_ids=[queue_id],
                next_clean_samples_per_bucket=2,
            )
            before = state_path.read_bytes()

            with self.assertRaisesRegex(CohortReviewError, "cannot be applied"):
                apply_cohort_review_decision(workspace, plan, decision)

            self.assertEqual(state_path.read_bytes(), before)

    def test_mismatched_decision_creates_no_immutable_evidence(self):
        for decision_name in ("accepted", "expand"):
            with (
                self.subTest(decision=decision_name),
                TemporaryDirectory() as directory,
            ):
                workspace, _state_path, queue_id = self.create_pending_workspace(
                    Path(directory)
                )
                plan = build_cohort_review_plan(workspace)
                cohort_id = plan.document["cohorts"][0]["cohort_id"]
                options = (
                    {"next_clean_samples_per_bucket": 2}
                    if decision_name == "expand"
                    else {}
                )
                decision = build_cohort_review_decision(
                    plan,
                    cohort_id,
                    decision_name,
                    reviewed_queue_ids=[queue_id],
                    **options,
                )
                forged = deepcopy(decision.document)
                forged["plan_id"] = "0" * 64
                forged["decision_id"] = _canonical_sha256(
                    {
                        key: value
                        for key, value in forged.items()
                        if key != "decision_id"
                    }
                )

                with self.assertRaisesRegex(
                    CohortReviewError, "belongs to a different plan"
                ):
                    execute_cohort_review_decision(workspace, plan, forged)

                self.assertFalse((workspace / "cohort-reviews").exists())

    def test_rejection_failed_commit_preserves_state(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                plan, cohort_id, "rejected", reviewed_queue_ids=[queue_id]
            )
            state_before = state_path.read_bytes()
            with (
                patch(
                    "vntts.generation_database._write_items",
                    side_effect=OSError("injected state commit failure"),
                ),
                self.assertRaisesRegex(
                    CohortReviewError, "injected state commit failure"
                ),
            ):
                apply_cohort_review_decision(workspace, plan, decision)

            state = generation_database.read_state(state_path)
            self.assertEqual(state_path.read_bytes(), state_before)
            self.assertEqual(
                state["items"][queue_id]["review_status"], "pending_review"
            )
            self.assertNotIn(
                queue_id,
                {
                    entry["queue_id"]
                    for entry in approved_manifest_entries(state, state_path.parent)
                },
            )

    def test_wav_change_before_commit_preserves_state(self):
        with TemporaryDirectory() as directory:
            workspace, state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort = plan.document["cohorts"][0]
            decision = build_cohort_review_decision(
                plan,
                cohort["cohort_id"],
                "accepted",
                reviewed_queue_ids=[queue_id],
            )
            state = generation_database.read_state(state_path)
            audio = state_path.parent / state["items"][queue_id]["path"]
            state_before = state_path.read_bytes()
            from vntts.authoring import generation_review

            original = generation_review._validate_cohort_approved_wavs

            def mutate_after_validation(*args, **kwargs):
                original(*args, **kwargs)
                audio.write_bytes(audio.read_bytes() + b"changed-after-validation")

            with (
                patch(
                    "vntts.authoring.generation_review._validate_cohort_approved_wavs",
                    side_effect=mutate_after_validation,
                ),
                self.assertRaisesRegex(CohortReviewError, "authority changed"),
            ):
                apply_cohort_review_decision(workspace, plan, decision)

            self.assertEqual(state_path.read_bytes(), state_before)

    def test_recomputed_decision_cannot_forge_reviewed_wav_evidence(self):
        with TemporaryDirectory() as directory:
            workspace, _state_path, queue_id = self.create_pending_workspace(
                Path(directory)
            )
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                plan, cohort_id, "rejected", reviewed_queue_ids=[queue_id]
            )
            forged = deepcopy(decision.document)
            forged["reviewed_samples"][0]["audio_sha256"] = "0" * 64
            forged["decision_id"] = _canonical_sha256(
                {key: value for key, value in forged.items() if key != "decision_id"}
            )

            with self.assertRaisesRegex(CohortReviewError, "evidence does not match"):
                apply_cohort_review_decision(workspace, plan, forged)

    def test_cli_applies_persisted_terminal_decision(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                plan, cohort_id, "rejected", reviewed_queue_ids=[queue_id]
            )
            plan_path = root / "plan.json"
            decision_path = root / "decision.json"
            write_cohort_review_plan(plan, plan_path)
            write_cohort_review_decision(decision, decision_path)
            stdout = StringIO()

            with redirect_stdout(stdout):
                exit_code = authoring_main(
                    [
                        "cohort-review-apply",
                        str(workspace),
                        str(plan_path),
                        str(decision_path),
                    ]
                )
            state = generation_database.read_state(state_path)

        self.assertEqual(exit_code, 0)
        self.assertEqual(json.loads(stdout.getvalue())["review_status"], "rejected")
        self.assertEqual(state["items"][queue_id]["review_status"], "rejected")

    def test_workspace_evidence_directory_symlink_fails_before_projection(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, state_path, queue_id = self.create_pending_workspace(root)
            plan = build_cohort_review_plan(workspace)
            cohort_id = plan.document["cohorts"][0]["cohort_id"]
            decision = build_cohort_review_decision(
                plan, cohort_id, "rejected", reviewed_queue_ids=[queue_id]
            )
            outside = root / "outside"
            outside.mkdir()
            symlink_or_skip(
                workspace / "cohort-reviews", outside, target_is_directory=True
            )
            before = state_path.read_bytes()

            with self.assertRaisesRegex(CohortReviewError, "cannot be a symlink"):
                execute_cohort_review_decision(workspace, plan, decision)

            self.assertEqual(state_path.read_bytes(), before)
            self.assertEqual(tuple(outside.iterdir()), ())


if __name__ == "__main__":
    unittest.main()
