import hashlib
import json
import sqlite3
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.authoring_fixtures import create_failed_reference_workspace
from tests.generation_state_fixtures import replace_generation_state
from tests.source_reference_fixtures import (
    PreviewBackendFactory as _PreviewBackendFactory,
)
from vntts import generation_database
from vntts.advisory_lock import (
    AdvisoryLockBusyError,
    exclusive_advisory_lock,
)
from vntts.authoring import failure_reference_audit as audit_module
from vntts.authoring import reference_render_comparison
from vntts.authoring.cli import main as authoring_main
from vntts.authoring.failure_reference_audit import (
    FailureReferenceAuditError,
    _reference_candidate,
    load_failure_reference_audit,
    load_failure_reference_decisions,
    publish_failure_reference_audit,
    record_failure_reference_decision,
)
from vntts.authoring.failure_reference_binding import (
    FailureReferenceBindingError,
    load_failure_reference_binding_document,
    publish_failure_reference_binding,
)
from vntts.authoring.failure_reference_preview import (
    FailureReferencePreviewCancelled,
    FailureReferencePreviewService,
)
from vntts.authoring.listening import record_trial_preference
from vntts.authoring.reference_render_comparison import (
    REFERENCE_RENDER_INPUT_SCHEMA,
    REFERENCE_RENDER_INPUT_VERSION,
    ReferenceRenderComparisonError,
    create_reference_render_listening,
    import_reference_render_preference,
    load_reference_render_comparison_document,
    load_reference_render_plan,
    publish_reference_render_comparison,
)


def _canonical_sha256(value):
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


class FailureReferenceAuditTest(unittest.TestCase):
    def create_failed_workspace(self, root):
        return create_failed_reference_workspace(root)

    def test_snapshot_failure_keeps_audit_error_and_leaves_no_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            for failure in (
                PermissionError("unreadable state"),
                ValueError("unsafe state"),
            ):
                with (
                    self.subTest(failure=type(failure)),
                    patch.object(audit_module, "snapshot_file", side_effect=failure),
                    self.assertRaises(FailureReferenceAuditError) as caught,
                ):
                    publish_failure_reference_audit(workspace, output)
                self.assertIs(caught.exception.__cause__, failure)
                self.assertFalse(output.exists())

    def test_invalid_reference_keeps_byte_identity_when_analysis_fails(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "reference.wav"
            payload = b"not a WAV"
            reference.write_bytes(payload)

            candidate = _reference_candidate(
                root / "manifest.json", Path(reference.name)
            )

            self.assertEqual(candidate["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertIsNone(candidate["analysis"])
            self.assertIn("Unable to read reference WAV", candidate["analysis_error"])
            self.assertEqual(reference.read_bytes(), payload)

    def test_repair_plan_uses_captured_queue_and_publication_detects_replacement(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _ = self.create_failed_workspace(root)
            output = root / "audit"
            original = audit_module.generation_queue_repair_plan

            def replace_then_plan(state_path, queue, digest):
                self.assertEqual(
                    hashlib.sha256(queue.path.read_bytes()).hexdigest(), digest
                )
                queue.path.write_bytes(b"changed")
                return original(state_path, queue, digest)

            with (
                patch.object(
                    audit_module, "generation_queue_repair_plan", replace_then_plan
                ),
                self.assertRaisesRegex(FailureReferenceAuditError, "changed"),
            ):
                publish_failure_reference_audit(workspace, output)
            self.assertFalse(output.exists())

    def test_audit_binds_case_candidates_and_private_key(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            output = root / "audit"

            result = publish_failure_reference_audit(workspace, output, seed=7)
            loaded = load_failure_reference_audit(output)
            document = json.loads((output / "audit.json").read_text())

        self.assertEqual(result, loaded)
        self.assertEqual(document["case_count"], 1)
        self.assertEqual(document["groups"][0]["cases"][0]["queue_id"], queue_id)
        self.assertIn("neither_acceptable", document["groups"][0]["decision_options"])

    def test_audit_rejects_non_integer_schema_and_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output, seed=0)
            original_audit = json.loads((output / "audit.json").read_text())
            original_key = json.loads((output / ".blind-key.json").read_text())

            def assert_rejected(mutate_audit, mutate_key=lambda _key: None):
                audit = json.loads(json.dumps(original_audit))
                key = json.loads(json.dumps(original_key))
                mutate_audit(audit)
                mutate_key(key)
                audit["audit_id"] = _canonical_sha256(
                    {name: value for name, value in audit.items() if name != "audit_id"}
                )
                key["audit_id"] = audit["audit_id"]
                (output / "audit.json").write_text(json.dumps(audit))
                (output / ".blind-key.json").write_text(json.dumps(key))
                with self.assertRaisesRegex(
                    FailureReferenceAuditError, "schema|count|malformed"
                ):
                    load_failure_reference_audit(output)

            assert_rejected(
                lambda audit: audit.__setitem__(
                    "schema_version", float(audit["schema_version"])
                ),
                lambda key: key.__setitem__(
                    "schema_version", float(key["schema_version"])
                ),
            )
            for queue_id in ([], {}, None):
                with self.subTest(queue_id=queue_id):
                    assert_rejected(
                        lambda audit: audit["groups"][0]["cases"][0].__setitem__(
                            "queue_id", queue_id
                        )
                    )
            assert_rejected(lambda audit: audit.__setitem__("case_count", True))
            assert_rejected(lambda audit: audit.__setitem__("group_count", True))
            assert_rejected(
                lambda audit: audit["groups"][0].__setitem__("case_count", True)
            )
            assert_rejected(
                lambda audit: audit["groups"][0].__setitem__(
                    "candidate_count", float(audit["groups"][0]["candidate_count"])
                )
            )

    def test_audit_rejects_non_object_inventory_and_source_documents(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            for path in (output / "audit.json", output / ".blind-key.json"):
                original = path.read_bytes()
                for value in ([], None, True, 1, "text"):
                    path.write_text(json.dumps(value))
                    with (
                        self.subTest(path=path.name, value=value),
                        self.assertRaisesRegex(
                            FailureReferenceAuditError, "is malformed"
                        ),
                    ):
                        load_failure_reference_audit(output)
                path.write_bytes(original)
            original_bytes = state_path.read_bytes()
            original = generation_database.read_state(state_path)
            for value in ([], None, True, 1, "text"):
                with self.subTest(source_metadata=value):
                    try:
                        with closing(sqlite3.connect(state_path)) as connection:
                            connection.execute(
                                "UPDATE run SET metadata=? WHERE id=1",
                                (json.dumps(value),),
                            )
                            connection.commit()
                        with self.assertRaisesRegex(
                            FailureReferenceAuditError, "record must be an object"
                        ):
                            load_failure_reference_audit(output)
                    finally:
                        state_path.write_bytes(original_bytes)
            for items in ([], None, True, 1, "text"):
                with self.subTest(items=items):
                    malformed = {**original, "items": items}
                    with self.assertRaisesRegex(
                        ValueError, "requires items, controls and queue identity"
                    ):
                        replace_generation_state(state_path, malformed)
                    self.assertEqual(state_path.read_bytes(), original_bytes)
                    try:
                        with closing(sqlite3.connect(state_path)) as connection:
                            connection.execute(
                                "UPDATE run SET metadata=? WHERE id=1",
                                (json.dumps(malformed),),
                            )
                            connection.commit()
                        with self.assertRaisesRegex(
                            FailureReferenceAuditError,
                            "metadata differs from its indexes",
                        ):
                            load_failure_reference_audit(output)
                    finally:
                        state_path.write_bytes(original_bytes)

    def test_nul_workspace_is_refused_before_filesystem_lookup(self):
        with patch.object(audit_module, "Path") as path:
            with self.assertRaisesRegex(FailureReferenceAuditError, "workspace path"):
                audit_module._audit_workspace_path({"workspace": "bad\x00/workspace"})
        path.assert_not_called()

    def test_audit_rejects_invalid_workspace_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            audit_path, key_path = output / "audit.json", output / ".blind-key.json"
            original_audit = json.loads(audit_path.read_bytes())
            original_key = json.loads(key_path.read_bytes())
            for value in (None, True, 1, [], {}, "\x00"):
                with self.subTest(workspace=value):
                    document = {**original_audit, "workspace": value}
                    document["audit_id"] = _canonical_sha256(
                        {
                            name: item
                            for name, item in document.items()
                            if name != "audit_id"
                        }
                    )
                    key = {**original_key, "audit_id": document["audit_id"]}
                    audit_path.write_text(json.dumps(document))
                    key_path.write_text(json.dumps(key))
                    with self.assertRaisesRegex(
                        FailureReferenceAuditError, "workspace path"
                    ):
                        load_failure_reference_audit(output)

    def test_non_finite_documents_raise_audit_errors(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output, seed=0)
            audit = json.loads((output / "audit.json").read_text())
            record_failure_reference_decision(
                output, audit["groups"][0]["group_id"], "neither_acceptable"
            )
            sources = (
                (output / "audit.json", load_failure_reference_audit, lambda doc: doc),
                (
                    output / ".blind-key.json",
                    load_failure_reference_audit,
                    lambda doc: doc["groups"][0],
                ),
                (
                    output / "decisions.json",
                    load_failure_reference_decisions,
                    lambda doc: doc,
                ),
                (
                    workspace / "generated-audio/generation-state.sqlite3",
                    load_failure_reference_audit,
                    lambda doc: doc["items"][queue_id],
                ),
            )
            for path, loader, target in sources:
                original = path.read_bytes()
                for number in (float("nan"), float("inf"), float("-inf")):
                    with self.subTest(document=path.name, number=number):
                        document = (
                            generation_database.read_state(path)
                            if path
                            == workspace / "generated-audio/generation-state.sqlite3"
                            else json.loads(original)
                        )
                        target(document)["unexpected_number"] = number
                        try:
                            if path.suffix == ".sqlite3":
                                with self.assertRaises(ValueError):
                                    replace_generation_state(path, document)
                                self.assertEqual(path.read_bytes(), original)
                                with closing(sqlite3.connect(path)) as connection:
                                    connection.execute(
                                        "UPDATE items SET payload=? WHERE queue_id=?",
                                        (
                                            json.dumps(document["items"][queue_id]),
                                            queue_id,
                                        ),
                                    )
                                    connection.commit()
                            else:
                                path.write_text(json.dumps(document))
                            with self.assertRaises(FailureReferenceAuditError):
                                loader(output)
                        finally:
                            path.write_bytes(original)

    def test_explicit_audit_scope_accepts_only_current_failed_queue_ids(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)

            scoped = publish_failure_reference_audit(
                workspace, root / "scoped", queue_ids=(queue_id,)
            )
            with self.assertRaisesRegex(
                FailureReferenceAuditError, "not current failures"
            ):
                publish_failure_reference_audit(
                    workspace, root / "missing", queue_ids=("missing",)
                )

        self.assertEqual(scoped.case_count, 1)

    def test_explicit_audit_normalizes_legacy_string_only_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            item = state["items"][queue_id]
            item.pop("failure")
            item["last_error"] = "Legacy output failed speech quality: silence"
            replace_generation_state(state_path, state)

            publish_failure_reference_audit(
                workspace,
                root / "audit",
                queue_ids=(queue_id,),
            )
            case = json.loads((root / "audit/audit.json").read_text())["groups"][0][
                "cases"
            ][0]

            self.assertEqual(case["failure"]["kind"], "speech_silence")
            self.assertEqual(case["failure"]["error_type"], "LegacyStringFailure")
            self.assertTrue(case["failure"]["inferred_from_legacy_error"])

    def test_audio_tamper_fails_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            document = json.loads((output / "audit.json").read_text())
            audio = output / document["groups"][0]["candidates"][0]["audio"]
            audio.write_bytes(b"changed")

            with self.assertRaisesRegex(FailureReferenceAuditError, "audio changed"):
                load_failure_reference_audit(output)

    def test_private_mapping_tamper_fails_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            key_path = output / ".blind-key.json"
            key = json.loads(key_path.read_text())
            key["groups"][0]["candidates"][0]["source_reference"] = "forged.wav"
            key_path.write_text(json.dumps(key))

            with self.assertRaisesRegex(FailureReferenceAuditError, "blind key"):
                load_failure_reference_audit(output)

    def test_candidate_and_neither_decisions_are_exact_and_checksum_bound(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            audit = json.loads((output / "audit.json").read_text())
            group = audit["groups"][0]
            candidate = group["candidates"][0]

            first = record_failure_reference_decision(
                output, group["group_id"], candidate["candidate_id"]
            )
            self.assertEqual(first, load_failure_reference_decisions(output))
            self.assertEqual(
                first["decisions"][0]["selected_reference_sha256"],
                candidate["sha256"],
            )
            self.assertEqual(first["decisions"][0]["case_queue_ids"], [queue_id])
            self.assertEqual(first["schema_version"], 4)

            legacy = {**first, "schema_version": 2}
            legacy.pop("decision_set_id")
            legacy["decision_set_id"] = hashlib.sha256(
                json.dumps(
                    legacy,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            (output / "decisions.json").write_text(json.dumps(legacy))
            self.assertEqual(
                load_failure_reference_decisions(output)["schema_version"], 2
            )

            second = record_failure_reference_decision(
                output, group["group_id"], "neither_acceptable"
            )
            self.assertIsNone(second["decisions"][0]["selected_reference_sha256"])

            decisions_path = output / "decisions.json"
            decisions = json.loads(decisions_path.read_text())
            decisions["decisions"][0]["case_queue_ids"] = ["forged"]
            decisions_path.write_text(json.dumps(decisions))
            with self.assertRaisesRegex(
                FailureReferenceAuditError, "decision identity changed"
            ):
                load_failure_reference_decisions(output)

    def test_conditional_decision_save_preserves_competing_writer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            group = json.loads((output / "audit.json").read_text())["groups"][0]
            expected = load_failure_reference_decisions(output)
            competitor = record_failure_reference_decision(
                output, group["group_id"], "neither_acceptable"
            )
            before = (output / "decisions.json").read_bytes()
            with self.assertRaisesRegex(
                FailureReferenceAuditError, "changed before decision save"
            ):
                record_failure_reference_decision(
                    output,
                    group["group_id"],
                    group["candidates"][0]["candidate_id"],
                    expected_decisions=expected,
                )
            self.assertEqual((output / "decisions.json").read_bytes(), before)
            self.assertEqual(load_failure_reference_decisions(output), competitor)
            updated = record_failure_reference_decision(
                output,
                group["group_id"],
                group["candidates"][0]["candidate_id"],
                expected_decisions=competitor,
            )
            self.assertEqual(
                updated["decisions"][0]["decision"],
                group["candidates"][0]["candidate_id"],
            )

    def test_decision_guard_timeout_uses_audit_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            group = json.loads((output / "audit.json").read_text())["groups"][0]
            with patch.object(
                audit_module,
                "exclusive_advisory_lock",
                side_effect=AdvisoryLockBusyError("guard busy"),
            ):
                with self.assertRaisesRegex(FailureReferenceAuditError, "guard busy"):
                    record_failure_reference_decision(
                        output, group["group_id"], "neither_acceptable"
                    )
            self.assertFalse((output / "decisions.json").exists())

    def test_decision_update_holds_shared_guard_until_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            group = json.loads((output / "audit.json").read_text())["groups"][0]
            entered = threading.Event()
            release = threading.Event()
            failures = []
            original = audit_module.load_failure_reference_decisions

            def pause_after_read(directory):
                current = original(directory)
                entered.set()
                if not release.wait(5):
                    raise AssertionError("Decision writer was not released")
                return current

            def write():
                try:
                    record_failure_reference_decision(
                        output, group["group_id"], "neither_acceptable"
                    )
                except BaseException as error:
                    failures.append(error)

            with patch.object(
                audit_module,
                "load_failure_reference_decisions",
                side_effect=pause_after_read,
            ):
                writer = threading.Thread(target=write)
                writer.start()
                try:
                    self.assertTrue(entered.wait(5))
                    with self.assertRaises(AdvisoryLockBusyError):
                        with exclusive_advisory_lock(output / "decisions.json.lock"):
                            self.fail("Decision writer did not hold the shared guard")
                finally:
                    release.set()
                    writer.join(5)
            self.assertFalse(writer.is_alive())
            self.assertEqual(failures, [])
            self.assertEqual(
                load_failure_reference_decisions(output)["decisions"][0]["decision"],
                "neither_acceptable",
            )

    def test_decision_schema_version_requires_exact_integer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output, seed=7)
            record_failure_reference_decision(
                output,
                json.loads((output / "audit.json").read_text())["groups"][0][
                    "group_id"
                ],
                "neither_acceptable",
            )
            decisions_path = output / "decisions.json"
            original = json.loads(decisions_path.read_text())
            for version in (True, float(original["schema_version"]), [], {}, None, "4"):
                malformed = {**original, "schema_version": version}
                malformed["decision_set_id"] = _canonical_sha256(
                    {
                        name: value
                        for name, value in malformed.items()
                        if name != "decision_set_id"
                    }
                )
                decisions_path.write_text(json.dumps(malformed))
                with (
                    self.subTest(version=version),
                    self.assertRaisesRegex(FailureReferenceAuditError, "malformed"),
                ):
                    load_failure_reference_decisions(output)
            for value in ([], None, True, 1, "text"):
                decisions_path.write_text(json.dumps(value))
                with (
                    self.subTest(root=value),
                    self.assertRaisesRegex(
                        FailureReferenceAuditError, "decisions are malformed"
                    ),
                ):
                    load_failure_reference_decisions(output)

    def test_unrelated_state_review_does_not_invalidate_exact_failure_cases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state = generation_database.read_state(state_path)
            state["audit_unrelated_diagnostic"] = {"refresh": 1}
            replace_generation_state(state_path, state)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)

            state = generation_database.read_state(state_path)
            state["audit_unrelated_diagnostic"]["refresh"] = 2
            replace_generation_state(state_path, state)
            self.assertEqual(load_failure_reference_audit(output).case_count, 1)

            state = generation_database.read_state(state_path)
            state["items"][queue_id]["attempts"] += 1
            replace_generation_state(state_path, state)
            with self.assertRaisesRegex(FailureReferenceAuditError, queue_id):
                load_failure_reference_audit(output)

    def test_preview_is_ephemeral_exact_and_cached_for_the_dialog_lifetime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            document = json.loads((output / "audit.json").read_text())
            group = document["groups"][0]
            candidate = group["candidates"][0]
            text = group["cases"][0]["text"]
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state_before = state_path.read_bytes()
            factory = _PreviewBackendFactory()
            service = FailureReferencePreviewService(output, backend_factory=factory)

            first = service.generate(group["group_id"], candidate["candidate_id"], text)
            second = service.generate(
                group["group_id"], candidate["candidate_id"], text
            )
            reference = (
                factory.backends[0]
                .registry.resolve(f"Reference candidate {candidate['sha256'][:16]}")
                .references[0]
            )
            service.close()

            self.assertEqual(first, second)
            self.assertEqual(len(factory.backends), 1)
            self.assertEqual(len(factory.backends[0].requests), 1)
            self.assertEqual(first.backend, "moss-tts")
            self.assertEqual(first.generation_profile, "stable")
            self.assertEqual(first.seed, 0)
            self.assertTrue(first.payload.startswith(b"RIFF"))
            self.assertEqual(state_path.read_bytes(), state_before)
            self.assertFalse((output / "decisions.json").exists())
            self.assertFalse(reference.exists())
            self.assertEqual(factory.backends[0].stop_calls, 1)

    def test_preview_revalidates_candidate_after_render(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            document = json.loads((output / "audit.json").read_text())
            group = document["groups"][0]
            candidate = group["candidates"][0]
            audio = output / candidate["audio"]

            def tamper(_backend, _request):
                audio.write_bytes(b"changed during preview")

            service = FailureReferencePreviewService(
                output, backend_factory=_PreviewBackendFactory(on_render=tamper)
            )
            with self.assertRaisesRegex(FailureReferenceAuditError, "audio changed"):
                service.generate(
                    group["group_id"],
                    candidate["candidate_id"],
                    group["cases"][0]["text"],
                )
            service.close()

    def test_preview_cancellation_has_no_audio_or_authoring_write(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, _queue_id = self.create_failed_workspace(root)
            output = root / "audit"
            publish_failure_reference_audit(workspace, output)
            document = json.loads((output / "audit.json").read_text())
            group = document["groups"][0]
            candidate = group["candidates"][0]
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state_before = state_path.read_bytes()
            entered = threading.Event()

            def wait_for_cancel(_backend, request):
                entered.set()
                deadline = time.monotonic() + 2.0
                while (
                    not request.cancellation_requested() and time.monotonic() < deadline
                ):
                    time.sleep(0.005)

            service = FailureReferencePreviewService(
                output,
                backend_factory=_PreviewBackendFactory(on_render=wait_for_cancel),
            )
            errors = []

            def generate():
                try:
                    service.generate(
                        group["group_id"],
                        candidate["candidate_id"],
                        group["cases"][0]["text"],
                    )
                except Exception as error:  # noqa: BLE001 - asserted below
                    errors.append(error)

            worker = threading.Thread(target=generate)
            worker.start()
            self.assertTrue(entered.wait(1.0))
            service.cancel()
            worker.join(2.0)
            service.close()

            self.assertFalse(worker.is_alive())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], FailureReferencePreviewCancelled)
            self.assertEqual(state_path.read_bytes(), state_before)
            self.assertFalse((output / "decisions.json").exists())

    def test_render_and_audit_inputs_wrap_undecodable_json(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = root / "plan.json"
            comparison = root / "comparison"
            comparison.mkdir()
            for path, loader, argument in (
                (plan, load_reference_render_plan, plan),
                (
                    comparison / "comparison.json",
                    load_reference_render_comparison_document,
                    comparison,
                ),
            ):
                with self.subTest(path=path):
                    path.write_bytes(b"\xff")
                    with self.assertRaises(ReferenceRenderComparisonError):
                        loader(argument)

            workspace, _queue_id = self.create_failed_workspace(root)
            audit = root / "audit"
            publish_failure_reference_audit(workspace, audit)
            for path, loader in (
                (audit / "audit.json", load_failure_reference_audit),
                (audit / ".blind-key.json", load_failure_reference_audit),
                (
                    workspace / "generated-audio/generation-state.sqlite3",
                    load_failure_reference_audit,
                ),
                (audit / "decisions.json", load_failure_reference_decisions),
            ):
                with self.subTest(path=path):
                    original = path.read_bytes() if path.exists() else None
                    try:
                        path.write_bytes(b"\xff")
                        with self.assertRaises(FailureReferenceAuditError):
                            loader(audit)
                    finally:
                        if original is None:
                            path.unlink()
                        else:
                            path.write_bytes(original)

    def test_publishes_render_only_alternative_reference_comparison(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            audit_root = root / "audit"
            audit = publish_failure_reference_audit(workspace, audit_root, seed=0)
            document = json.loads((audit_root / "audit.json").read_text())
            group = document["groups"][0]
            self.assertEqual(len(group["candidates"]), 2)
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "schema": REFERENCE_RENDER_INPUT_SCHEMA,
                        "schema_version": REFERENCE_RENDER_INPUT_VERSION,
                        "audit": str(audit_root),
                        "audit_id": audit.audit_id,
                        "arms": [
                            {
                                "arm_id": f"candidate-{index}",
                                "samples": [
                                    {
                                        "queue_id": queue_id,
                                        "case_group_id": group["group_id"],
                                        "candidate_group_id": group["group_id"],
                                        "candidate_id": candidate["candidate_id"],
                                    }
                                ],
                            }
                            for index, candidate in enumerate(
                                group["candidates"], start=1
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            original_plan = plan_path.read_bytes()
            unicode_plan = plan_path.with_name("plan-utf16.json")
            unicode_payload = original_plan.decode("utf-8").encode("utf-16")
            unicode_plan.write_bytes(unicode_payload)
            decoded_plan = load_reference_render_plan(unicode_plan)
            self.assertEqual(decoded_plan.queue_ids, (queue_id,))
            self.assertEqual(
                decoded_plan.sha256, hashlib.sha256(unicode_payload).hexdigest()
            )
            state_path = workspace / "generated-audio/generation-state.sqlite3"
            state_before = state_path.read_bytes()
            factory = _PreviewBackendFactory()

            comparison = publish_reference_render_comparison(
                load_reference_render_plan(plan_path),
                root / "comparison",
                backend_factory=factory,
            )
            session = create_reference_render_listening(
                comparison.directory, root / "listening", seed=7
            )

            comparison_path = comparison.directory / "comparison.json"
            original_comparison = json.loads(comparison_path.read_text())
            for field, value in (
                ("schema_version", True),
                ("schema_version", 1.0),
                ("complete_count", True),
                ("failure_count", 0.0),
                ("complete_pair_queue_ids", []),
                ("queue_ids", ["another-queue-id"]),
                ("outcome", []),
                ("outcome", {}),
                ("outcome", None),
                ("extra_metadata", float("nan")),
            ):
                with self.subTest(field=field, value=value):
                    forged = json.loads(json.dumps(original_comparison))
                    if field == "outcome":
                        forged["arms"][0]["renders"][0][field] = value
                    elif field in {"complete_count", "failure_count"}:
                        forged["arms"][0][field] = value
                    else:
                        forged[field] = value
                    forged.pop("comparison_id")
                    forged["comparison_id"] = _canonical_sha256(forged)
                    comparison_path.write_text(json.dumps(forged), encoding="utf-8")
                    with self.assertRaises(ReferenceRenderComparisonError):
                        load_reference_render_comparison_document(comparison.directory)
            comparison_path.write_text(
                json.dumps(original_comparison), encoding="utf-8"
            )

            self.assertEqual(comparison.arm_count, 2)
            self.assertEqual(comparison.sample_count, 1)
            self.assertEqual(comparison.complete_pair_count, 1)
            self.assertTrue(session.is_file())
            self.assertEqual(state_path.read_bytes(), state_before)
            self.assertEqual(len(factory.backends), 1)
            self.assertEqual(len(factory.backends[0].requests), 2)

            first_report = next(comparison.directory.glob("arms/*/report.json"))
            first_report.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "report changed"
            ):
                create_reference_render_listening(
                    comparison.directory, root / "tampered-listening", seed=7
                )

    def test_listening_selects_two_complete_arms_without_rerendering(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            audit_root = root / "audit"
            audit = publish_failure_reference_audit(workspace, audit_root, seed=0)
            audit_document = json.loads((audit_root / "audit.json").read_text())
            group = audit_document["groups"][0]
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "schema": REFERENCE_RENDER_INPUT_SCHEMA,
                        "schema_version": REFERENCE_RENDER_INPUT_VERSION,
                        "audit": str(audit_root),
                        "audit_id": audit.audit_id,
                        "arms": [
                            {
                                "arm_id": f"complete-{index}",
                                "samples": [
                                    {
                                        "queue_id": queue_id,
                                        "case_group_id": group["group_id"],
                                        "candidate_group_id": group["group_id"],
                                        "candidate_id": candidate["candidate_id"],
                                    }
                                ],
                            }
                            for index, candidate in enumerate(
                                group["candidates"], start=1
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            comparison = publish_reference_render_comparison(
                load_reference_render_plan(plan_path),
                root / "comparison",
                backend_factory=_PreviewBackendFactory(),
            )
            comparison_path = comparison.directory / "comparison.json"
            comparison_document = json.loads(comparison_path.read_text())
            incomplete_root = comparison.directory / "arms/incomplete"
            incomplete_root.mkdir()
            incomplete_report = incomplete_root / "report.json"
            incomplete_report.write_text(
                json.dumps(
                    {
                        "schema": "vntts.voice-model-report",
                        "schema_version": 1,
                        "model_id": "incomplete",
                        "provider": "reference-render-comparison",
                        "backend": "reference-render-comparison",
                        "model": "one exact alternative reference per sample",
                        "samples": [],
                    }
                ),
                encoding="utf-8",
            )
            comparison_document["arms"].append(
                {
                    "arm_id": "incomplete",
                    "report": "arms/incomplete/report.json",
                    "report_sha256": hashlib.sha256(
                        incomplete_report.read_bytes()
                    ).hexdigest(),
                    "complete_count": 0,
                    "failure_count": 1,
                    "renders": [
                        {
                            "id": queue_id,
                            "line_id": group["cases"][0]["line_id"],
                            "text": group["cases"][0]["text"],
                            "text_sha256": group["cases"][0]["text_sha256"],
                            "case_group_id": group["group_id"],
                            "candidate_group_id": group["group_id"],
                            "candidate_id": group["candidates"][0]["candidate_id"],
                            "reference_sha256": group["candidates"][0]["sha256"],
                            "outcome": "error",
                            "error": "typed limited",
                        }
                    ],
                }
            )
            comparison_document["reports"].append("arms/incomplete/report.json")
            comparison_document["complete_pair_queue_ids"] = []
            comparison_document.pop("comparison_id")
            comparison_document["comparison_id"] = _canonical_sha256(
                comparison_document
            )
            comparison_path.write_text(
                json.dumps(comparison_document, sort_keys=True), encoding="utf-8"
            )

            self.assertEqual(
                authoring_main(
                    [
                        "failure-reference-render-session",
                        str(comparison.directory),
                        "--output",
                        str(root / "listening"),
                        "--seed",
                        "7",
                        "--arm-id",
                        "complete-1",
                        "--arm-id",
                        "complete-2",
                    ]
                ),
                0,
            )
            session = root / "listening/session.json"
            session_document = json.loads(session.read_text())
            key_document = json.loads(session.with_name(".blind-key.json").read_text())
            record_trial_preference(
                session,
                session_document["trials"][0]["trial_id"],
                "a",
                report_path=session.with_name("report.json"),
            )
            fresh_audit = root / "fresh-audit"
            publish_failure_reference_audit(
                workspace, fresh_audit, seed=19, queue_ids=(queue_id,)
            )
            imported = import_reference_render_preference(
                fresh_audit, comparison.directory, session, queue_id
            )

            self.assertEqual(session_document["trial_count"], 1)
            self.assertEqual(
                {value["model_id"] for value in key_document["models"]},
                {"complete-1", "complete-2"},
            )
            self.assertIn(imported.selected_arm_id, {"complete-1", "complete-2"})
            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "no complete matched samples"
            ):
                create_reference_render_listening(
                    comparison.directory,
                    root / "invalid-listening",
                    arm_ids=("complete-1", "incomplete"),
                )

    def assert_import_preserves_competing_decision(
        self, root, workspace, comparison_root, session, queue_id
    ):
        conflict_audit = root / "conflict-audit"
        publish_failure_reference_audit(
            workspace, conflict_audit, seed=19, queue_ids=(queue_id,)
        )
        competitor = None

        def save_competing_decision(directory, group_id, candidate_id, **kwargs):
            nonlocal competitor
            competitor = record_failure_reference_decision(
                directory, group_id, "neither_acceptable"
            )
            return record_failure_reference_decision(
                directory, group_id, candidate_id, **kwargs
            )

        with patch.object(
            reference_render_comparison,
            "record_failure_reference_decision",
            side_effect=save_competing_decision,
        ):
            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "changed before decision save"
            ):
                import_reference_render_preference(
                    conflict_audit, comparison_root, session, queue_id
                )
        self.assertEqual(load_failure_reference_decisions(conflict_audit), competitor)

    def assert_reference_import_rejects_replacements(
        self, audit_root, comparison_root, session, queue_id, replacements
    ):
        original_source_reference = reference_render_comparison._source_reference
        expected_decisions = load_failure_reference_decisions(audit_root)["decisions"]
        for path, replace_payload in replacements:
            with self.subTest(path=path, has_decision=bool(expected_decisions)):
                original = path.read_bytes()

                def replace_after_selection(render, groups):
                    selected = original_source_reference(render, groups)
                    path.write_bytes(replace_payload(original))
                    return selected

                try:
                    with patch.object(
                        reference_render_comparison,
                        "_source_reference",
                        side_effect=replace_after_selection,
                    ):
                        with self.assertRaisesRegex(
                            ReferenceRenderComparisonError, "changed"
                        ):
                            import_reference_render_preference(
                                audit_root,
                                comparison_root,
                                session,
                                queue_id,
                            )
                finally:
                    path.write_bytes(original)
                self.assertEqual(
                    load_failure_reference_decisions(audit_root)["decisions"],
                    expected_decisions,
                )

    def assert_reference_import_rejects_malformed_report(
        self, audit_root, comparison_root, session, queue_id
    ):
        report_path = session.with_name("report.json")
        original = report_path.read_bytes()
        for field, value, python_equal in (
            ("schema_version", True, True),
            ("completed_trials", 1.0, True),
            ("complete", 1, True),
            ("completed_trials", float("nan"), False),
        ):
            with self.subTest(report_field=field):
                malformed = json.loads(original)
                malformed[field] = value
                self.assertEqual(malformed == json.loads(original), python_equal)
                try:
                    report_path.write_text(json.dumps(malformed), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ReferenceRenderComparisonError, "stale or changed"
                    ):
                        import_reference_render_preference(
                            audit_root, comparison_root, session, queue_id
                        )
                finally:
                    report_path.write_bytes(original)
                self.assertEqual(
                    load_failure_reference_decisions(audit_root)["decisions"], []
                )

        allowed = json.loads(original)
        allowed["generated_at"] = "2000-01-01T00:00:00+00:00"
        allowed["operator_note"] = "Extra metadata remains compatible"
        report_path.write_text(json.dumps(allowed), encoding="utf-8")

    def test_imports_exact_blind_preference_into_fresh_audit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            source_audit_root = root / "source-audit"
            source_audit = publish_failure_reference_audit(
                workspace, source_audit_root, seed=0, queue_ids=(queue_id,)
            )
            source_document = json.loads((source_audit_root / "audit.json").read_text())
            source_group = source_document["groups"][0]
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "schema": REFERENCE_RENDER_INPUT_SCHEMA,
                        "schema_version": REFERENCE_RENDER_INPUT_VERSION,
                        "audit": str(source_audit_root),
                        "audit_id": source_audit.audit_id,
                        "arms": [
                            {
                                "arm_id": f"reference-{index}",
                                "samples": [
                                    {
                                        "queue_id": queue_id,
                                        "case_group_id": source_group["group_id"],
                                        "candidate_group_id": source_group["group_id"],
                                        "candidate_id": candidate["candidate_id"],
                                    }
                                ],
                            }
                            for index, candidate in enumerate(
                                source_group["candidates"], start=1
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            comparison = publish_reference_render_comparison(
                load_reference_render_plan(plan_path),
                root / "comparison",
                backend_factory=_PreviewBackendFactory(),
            )
            session = create_reference_render_listening(
                comparison.directory, root / "listening", seed=7
            )
            trial_id = json.loads(session.read_text())["trials"][0]["trial_id"]
            record_trial_preference(
                session,
                trial_id,
                "a",
                report_path=session.with_name("report.json"),
            )
            selected_assignment = json.loads(
                session.with_name(".blind-key.json").read_text()
            )["assignments"][0]["a"]
            selected_arm = selected_assignment["model_id"]
            selected_reference_sha256 = next(
                value["reference_sha256"]
                for arm in json.loads(
                    (comparison.directory / "comparison.json").read_text()
                )["arms"]
                if arm["arm_id"] == selected_arm
                for value in arm["renders"]
                if value["id"] == queue_id
            )
            self.assert_import_preserves_competing_decision(
                root, workspace, comparison.directory, session, queue_id
            )

            fresh_audit_root = root / "fresh-audit"
            fresh_audit = publish_failure_reference_audit(
                workspace, fresh_audit_root, seed=19, queue_ids=(queue_id,)
            )
            fresh_document = json.loads((fresh_audit_root / "audit.json").read_text())
            fresh_key_path = fresh_audit_root / ".blind-key.json"
            fresh_key = json.loads(fresh_key_path.read_text())
            selected_private = next(
                candidate
                for candidate in fresh_key["groups"][0]["candidates"]
                if candidate["source_sha256"] == selected_reference_sha256
            )
            selected_private["source_reference"] = "references/snapshotted-voice/03.ogg"
            fresh_document["blind_key_groups_sha256"] = _canonical_sha256(
                fresh_key["groups"]
            )
            fresh_document.pop("audit_id")
            expected_fresh_audit_id = _canonical_sha256(fresh_document)
            fresh_document["audit_id"] = expected_fresh_audit_id
            fresh_key["audit_id"] = expected_fresh_audit_id
            (fresh_audit_root / "audit.json").write_text(
                json.dumps(fresh_document, sort_keys=True)
            )
            fresh_key_path.write_text(json.dumps(fresh_key, sort_keys=True))

            for path in (
                session.with_name(".blind-key.json"),
                session.with_name("report.json"),
            ):
                with self.subTest(undecodable=path):
                    original = path.read_bytes()
                    try:
                        path.write_bytes(b"\xff")
                        with self.assertRaises(ReferenceRenderComparisonError):
                            import_reference_render_preference(
                                fresh_audit_root,
                                comparison.directory,
                                session,
                                queue_id,
                            )
                    finally:
                        path.write_bytes(original)

            self.assert_reference_import_rejects_malformed_report(
                fresh_audit_root, comparison.directory, session, queue_id
            )
            comparison_document = json.loads(
                (comparison.directory / "comparison.json").read_text()
            )
            arm = next(
                value
                for value in comparison_document["arms"]
                if value["arm_id"] == selected_arm
            )
            render = next(value for value in arm["renders"] if value["id"] == queue_id)
            audio = comparison.directory / "arms" / selected_arm / render["audio"]
            control = comparison.directory / comparison_document["controls"][0]["audio"]

            def changed_json(payload):
                return json.dumps({**json.loads(payload), "changed": True}).encode()

            def changed_preference(payload):
                document = json.loads(payload)
                document["trials"][0]["rating"]["preference"] = "b"
                return json.dumps(document).encode()

            def changed_version(payload):
                return json.dumps(
                    {**json.loads(payload), "schema_version": True}
                ).encode()

            replacements = (
                (session, changed_preference),
                (session, changed_version),
                (comparison.directory / "comparison.json", changed_json),
                (session.with_name(".blind-key.json"), changed_json),
                (session.with_name("report.json"), changed_json),
                (source_audit_root / "audit.json", lambda payload: payload + b"\n"),
                (source_audit_root / ".blind-key.json", changed_json),
                (fresh_key_path, changed_json),
                (audio, lambda payload: payload + b"changed"),
                (comparison.directory / arm["report"], lambda payload: payload + b"\n"),
                (control, lambda payload: payload + b"changed"),
                (
                    source_audit_root / source_group["candidates"][0]["audio"],
                    lambda payload: payload + b"changed",
                ),
                (
                    fresh_audit_root
                    / fresh_document["groups"][0]["candidates"][0]["audio"],
                    lambda payload: payload + b"changed",
                ),
            )

            self.assert_reference_import_rejects_replacements(
                fresh_audit_root, comparison.directory, session, queue_id, replacements
            )

            original_session = session.read_bytes()
            report_path = session.with_name("report.json")
            original_report = report_path.read_bytes()
            changed_session = changed_preference(original_session)
            session.write_bytes(changed_session)
            reference_render_comparison.aggregate_listening_report(session, report_path)
            session.write_bytes(original_session)
            original_validate_report = (
                reference_render_comparison._validate_listening_report
            )

            def replace_session_during_report_validation(*args, **kwargs):
                session.write_bytes(changed_session)
                try:
                    return original_validate_report(*args, **kwargs)
                finally:
                    session.write_bytes(original_session)

            try:
                with patch.object(
                    reference_render_comparison,
                    "_validate_listening_report",
                    side_effect=replace_session_during_report_validation,
                ):
                    with self.assertRaisesRegex(
                        ReferenceRenderComparisonError, "changed"
                    ):
                        import_reference_render_preference(
                            fresh_audit_root, comparison.directory, session, queue_id
                        )
            finally:
                session.write_bytes(original_session)
                report_path.write_bytes(original_report)
            self.assertEqual(
                load_failure_reference_decisions(fresh_audit_root)["decisions"], []
            )

            imported = import_reference_render_preference(
                fresh_audit_root,
                comparison.directory,
                session,
                queue_id,
            )
            self.assert_reference_import_rejects_replacements(
                fresh_audit_root, comparison.directory, session, queue_id, replacements
            )
            repeated = import_reference_render_preference(
                fresh_audit_root,
                comparison.directory,
                session,
                queue_id,
            )
            decisions = load_failure_reference_decisions(fresh_audit_root)
            binding_root = root / "binding"
            publish_failure_reference_binding(fresh_audit_root, binding_root)
            binding = load_failure_reference_binding_document(binding_root)
            self.assertEqual(
                authoring_main(
                    [
                        "failure-reference-import-listening",
                        str(fresh_audit_root),
                        str(comparison.directory),
                        str(session),
                        queue_id,
                    ]
                ),
                0,
            )

            self.assertEqual((imported.created, repeated.created), (True, False))
            self.assertNotEqual(fresh_audit.audit_id, expected_fresh_audit_id)
            self.assertEqual(imported.audit_id, expected_fresh_audit_id)
            self.assertEqual(imported.decision_set_id, repeated.decision_set_id)
            self.assertEqual(
                imported.selected_reference_sha256,
                selected_reference_sha256,
            )
            authority = decisions["decisions"][0]["selection_authority"]
            self.assertEqual(authority["selected_arm_id"], selected_arm)
            self.assertEqual(authority["queue_id"], queue_id)
            self.assertEqual(
                authority["selected_render_sha256"],
                selected_assignment["audio_sha256"],
            )
            self.assertEqual(binding["groups"][0]["selection_authority"], authority)
            binding_path = binding_root / "binding.json"
            original_binding = binding_path.read_bytes()
            for version in (True, 1.0, [], {}):
                malformed = json.loads(original_binding)
                malformed["groups"][0]["selection_authority"]["schema_version"] = (
                    version
                )
                malformed["binding_id"] = _canonical_sha256(
                    {
                        name: value
                        for name, value in malformed.items()
                        if name not in {"binding_id", "published_at"}
                    }
                )
                binding_path.write_text(json.dumps(malformed, sort_keys=True))
                with (
                    self.subTest(binding_selection_version=version),
                    self.assertRaisesRegex(
                        FailureReferenceBindingError,
                        "Reference binding selection authority is malformed",
                    ),
                ):
                    load_failure_reference_binding_document(binding_root)
                binding_path.write_bytes(original_binding)
            decisions_path = fresh_audit_root / "decisions.json"
            original_decisions = decisions_path.read_bytes()
            for version in (True, 1.0, [], {}):
                malformed = json.loads(original_decisions)
                malformed["decisions"][0]["selection_authority"]["schema_version"] = (
                    version
                )
                malformed.pop("decision_set_id")
                malformed["decision_set_id"] = _canonical_sha256(malformed)
                decisions_path.write_text(json.dumps(malformed, sort_keys=True))
                with (
                    self.subTest(selection_authority_version=version),
                    self.assertRaisesRegex(
                        FailureReferenceAuditError,
                        "selection authority is malformed",
                    ),
                ):
                    load_failure_reference_decisions(fresh_audit_root)
                decisions_path.write_bytes(original_decisions)
            legacy_v3 = json.loads((fresh_audit_root / "decisions.json").read_text())
            legacy_v3["schema_version"] = 3
            legacy_v3.pop("decision_set_id")
            legacy_v3["decision_set_id"] = _canonical_sha256(legacy_v3)
            (fresh_audit_root / "decisions.json").write_text(
                json.dumps(legacy_v3, sort_keys=True)
            )
            self.assertEqual(
                load_failure_reference_decisions(fresh_audit_root)["schema_version"],
                3,
            )
            legacy_binding_root = root / "legacy-v3-binding"
            publish_failure_reference_binding(fresh_audit_root, legacy_binding_root)
            self.assertEqual(
                load_failure_reference_binding_document(legacy_binding_root)["groups"][
                    0
                ]["selection_authority"],
                authority,
            )

    def test_import_rejects_tie_and_stale_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            audit_root = root / "audit"
            audit = publish_failure_reference_audit(
                workspace, audit_root, seed=0, queue_ids=(queue_id,)
            )
            document = json.loads((audit_root / "audit.json").read_text())
            group = document["groups"][0]
            plan_path = root / "plan.json"
            plan_path.write_text(
                json.dumps(
                    {
                        "schema": REFERENCE_RENDER_INPUT_SCHEMA,
                        "schema_version": REFERENCE_RENDER_INPUT_VERSION,
                        "audit": str(audit_root),
                        "audit_id": audit.audit_id,
                        "arms": [
                            {
                                "arm_id": f"reference-{index}",
                                "samples": [
                                    {
                                        "queue_id": queue_id,
                                        "case_group_id": group["group_id"],
                                        "candidate_group_id": group["group_id"],
                                        "candidate_id": candidate["candidate_id"],
                                    }
                                ],
                            }
                            for index, candidate in enumerate(
                                group["candidates"], start=1
                            )
                        ],
                    }
                ),
                encoding="utf-8",
            )
            comparison = publish_reference_render_comparison(
                load_reference_render_plan(plan_path),
                root / "comparison",
                backend_factory=_PreviewBackendFactory(),
            )
            session = create_reference_render_listening(
                comparison.directory, root / "listening", seed=7
            )
            trial_id = json.loads(session.read_text())["trials"][0]["trial_id"]
            record_trial_preference(
                session,
                trial_id,
                "tie",
                report_path=session.with_name("report.json"),
            )
            fresh_audit = root / "fresh-audit"
            publish_failure_reference_audit(
                workspace, fresh_audit, seed=19, queue_ids=(queue_id,)
            )
            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "did not select"
            ):
                import_reference_render_preference(
                    fresh_audit, comparison.directory, session, queue_id
                )

            record_trial_preference(
                session,
                trial_id,
                "a",
                overwrite=True,
                report_path=session.with_name("report.json"),
            )
            report = json.loads(session.with_name("report.json").read_text())
            report["completed_trials"] = 0
            session.with_name("report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "report is stale"
            ):
                import_reference_render_preference(
                    fresh_audit, comparison.directory, session, queue_id
                )

    def test_render_plan_rejects_duplicate_or_cross_character_controls(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, queue_id = self.create_failed_workspace(root)
            audit_root = root / "audit"
            audit = publish_failure_reference_audit(workspace, audit_root)
            document = json.loads((audit_root / "audit.json").read_text())
            group = document["groups"][0]
            candidate = group["candidates"][0]
            plan = {
                "schema": REFERENCE_RENDER_INPUT_SCHEMA,
                "schema_version": REFERENCE_RENDER_INPUT_VERSION,
                "audit": str(audit_root),
                "audit_id": audit.audit_id,
                "arms": [
                    {
                        "arm_id": arm_id,
                        "samples": [
                            {
                                "queue_id": queue_id,
                                "case_group_id": group["group_id"],
                                "candidate_group_id": group["group_id"],
                                "candidate_id": candidate["candidate_id"],
                            }
                        ],
                    }
                    for arm_id in ("one", "two")
                ],
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            with self.assertRaisesRegex(
                ReferenceRenderComparisonError, "repeat the same control"
            ):
                load_reference_render_plan(plan_path)


if __name__ == "__main__":
    unittest.main()
