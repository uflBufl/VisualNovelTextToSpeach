import copy
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.authoring_fixtures import tree_hashes
from tests.symlink_support import symlink_or_skip
from tests.terminal_conflict_fixtures import create_terminal_conflict_fixture
from vntts.authoring import authority
from vntts.authoring import terminal_conflict_resolution as resolution_module
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.terminal_conflict_resolution import (
    TerminalConflictResolutionError,
    assert_terminal_conflict_resolution_source_authorities,
    load_terminal_conflict_resolution,
    load_terminal_conflict_resolution_document,
    load_terminal_resolution_evidence,
    publish_terminal_conflict_resolution,
    validate_terminal_conflict_resolution_document,
)
from vntts.authoring.terminal_conflict_review import (
    NEITHER_ACCEPTABLE,
    publish_terminal_conflict_review,
    record_terminal_conflict_decision,
)
from vntts.directory_publication import AtomicPublicationError


class TerminalConflictResolutionTest(unittest.TestCase):
    def create_review(self, root, *, item_count=1):
        primary, secondary, queue_id, report = create_terminal_conflict_fixture(
            root, item_count=item_count
        )
        directory = root / "conflict-review"
        published = publish_terminal_conflict_review(report, directory)
        document = json.loads(published.review.read_text(encoding="utf-8"))
        return primary, secondary, queue_id, directory, document

    def create_selected_resolution(self, root):
        _, _, _, review, document = self.create_review(root)
        case = document["cases"][0]
        record_terminal_conflict_decision(
            review, case["case_id"], case["candidates"][0]["candidate_id"]
        )
        return publish_terminal_conflict_resolution(review, root / "resolution")

    def source_hashes(self, root):
        return {
            key: value
            for key, value in tree_hashes(root).items()
            if not key.startswith(("conflict-review/", "resolution/"))
        }

    def test_incomplete_review_cannot_publish_resolution(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, _document = self.create_review(
                root
            )

            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "progress.*unavailable"
            ):
                publish_terminal_conflict_resolution(review, root / "resolution")

            self.assertFalse((root / "resolution").exists())

    def test_publication_failure_is_reported_as_a_resolution_error(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, document = self.create_review(root)
            case = document["cases"][0]
            record_terminal_conflict_decision(
                review, case["case_id"], case["candidates"][0]["candidate_id"]
            )

            with (
                patch(
                    "vntts.authoring.terminal_conflict_resolution.rename_directory_no_replace",
                    side_effect=AtomicPublicationError("simulated no-replace failure"),
                ),
                self.assertRaisesRegex(
                    TerminalConflictResolutionError, "simulated no-replace failure"
                ),
            ):
                publish_terminal_conflict_resolution(review, root / "resolution")

            self.assertFalse((root / "resolution").exists())
            self.assertEqual(list(root.glob(".resolution.staging-*")), [])

    def test_selected_candidate_is_copied_and_publication_is_idempotent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, queue_id, review, review_document = (
                self.create_review(root)
            )
            case = review_document["cases"][0]
            candidate = case["candidates"][0]
            record_terminal_conflict_decision(
                review,
                case["case_id"],
                candidate["candidate_id"],
            )
            before = self.source_hashes(root)

            created = publish_terminal_conflict_resolution(review, root / "resolution")
            repeated = publish_terminal_conflict_resolution(review, root / "resolution")

            self.assertTrue(created.created)
            self.assertFalse(repeated.created)
            self.assertEqual(created.resolution_id, repeated.resolution_id)
            self.assertEqual(created.case_count, 1)
            self.assertEqual(created.selected_count, 1)
            self.assertEqual(created.neither_count, 0)
            document = load_terminal_conflict_resolution_document(root / "resolution")
            record = document["resolutions"][0]
            self.assertEqual(record["queue_id"], queue_id)
            self.assertEqual(record["decision"], "selected_candidate")
            self.assertEqual(record["selected_candidate_id"], candidate["candidate_id"])
            copied = root / "resolution" / record["selected_audio"]
            self.assertEqual(
                hashlib.sha256(copied.read_bytes()).hexdigest(),
                candidate["audio_sha256"],
            )
            self.assertEqual(before, self.source_hashes(root))

    def test_neither_decision_publishes_no_audio(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, review_document = (
                self.create_review(root)
            )
            case = review_document["cases"][0]
            record_terminal_conflict_decision(
                review,
                case["case_id"],
                NEITHER_ACCEPTABLE,
            )

            result = publish_terminal_conflict_resolution(review, root / "resolution")

            document = load_terminal_conflict_resolution_document(root / "resolution")
            self.assertEqual(result.selected_count, 0)
            self.assertEqual(result.neither_count, 1)
            self.assertEqual(document["resolutions"][0]["decision"], NEITHER_ACCEPTABLE)
            self.assertIsNone(document["resolutions"][0]["selected_candidate_id"])
            self.assertFalse((root / "resolution" / "audio").exists())

    def test_evidence_reads_selected_wav_once_and_defers_history(self):
        with TemporaryDirectory() as directory:
            result = self.create_selected_resolution(Path(directory))
            report = Path(directory) / "reconciliation.json"
            report.write_bytes(report.read_bytes() + b"\n")
            with patch.object(
                authority, "read_regular_bytes", wraps=authority.read_regular_bytes
            ) as read:
                evidence = load_terminal_resolution_evidence(result.directory)

            selected = evidence.resolution["resolutions"][0]["selected_audio"]
            self.assertEqual(
                [
                    call.args[0]
                    for call in read.call_args_list
                    if call.args[0].suffix == ".wav"
                ],
                [result.directory / selected],
            )
            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "reconciliation changed"
            ):
                assert_terminal_conflict_resolution_source_authorities(result.directory)

    def test_source_check_rechecks_selected_wav_after_history(self):
        with TemporaryDirectory() as directory:
            result = self.create_selected_resolution(Path(directory))
            audio = next(result.directory.rglob("*.wav"))
            check_history = (
                resolution_module.assert_terminal_conflict_review_source_authorities
            )

            def replace_after_history(review):
                check_history(review)
                audio.write_bytes(b"changed")

            with (
                patch.object(
                    resolution_module,
                    "assert_terminal_conflict_review_source_authorities",
                    side_effect=replace_after_history,
                ),
                self.assertRaisesRegex(TerminalConflictResolutionError, "WAV changed"),
            ):
                assert_terminal_conflict_resolution_source_authorities(result.directory)

    def test_evidence_rejects_rehashed_subset_of_review_cases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, review, document = self.create_review(root, item_count=2)
            for case in document["cases"]:
                record_terminal_conflict_decision(
                    review, case["case_id"], NEITHER_ACCEPTABLE
                )
            result = publish_terminal_conflict_resolution(review, root / "resolution")
            changed = json.loads(result.resolution.read_text(encoding="utf-8"))
            changed["resolutions"].pop()
            changed["case_count"] -= 1
            changed["neither_count"] -= 1
            del changed["resolution_id"]
            changed["resolution_id"] = canonical_document_sha256(changed)
            result.resolution.write_text(json.dumps(changed), encoding="utf-8")

            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "exact review cases"
            ):
                load_terminal_resolution_evidence(result.directory)

    def test_resolution_rechecks_selected_review_wav_before_publication(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _, _, _, review, document = self.create_review(root)
            case = document["cases"][0]
            candidate = case["candidates"][0]
            record_terminal_conflict_decision(
                review, case["case_id"], candidate["candidate_id"]
            )

            def replace_after_staging(staging):
                result = load_terminal_conflict_resolution(staging)
                (review / candidate["audio"]).write_bytes(b"changed")
                return result

            with (
                patch.object(
                    resolution_module,
                    "load_terminal_conflict_resolution",
                    side_effect=replace_after_staging,
                ),
                self.assertRaisesRegex(TerminalConflictResolutionError, "WAV changed"),
            ):
                publish_terminal_conflict_resolution(review, root / "resolution")
            self.assertFalse((root / "resolution").exists())

    def test_selected_audio_tamper_and_directory_symlink_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, review_document = (
                self.create_review(root)
            )
            case = review_document["cases"][0]
            record_terminal_conflict_decision(
                review,
                case["case_id"],
                case["candidates"][0]["candidate_id"],
            )
            result = publish_terminal_conflict_resolution(review, root / "resolution")
            document = json.loads(result.resolution.read_text(encoding="utf-8"))
            audio = root / "resolution" / document["resolutions"][0]["selected_audio"]
            audio.write_bytes(b"changed")

            with self.assertRaisesRegex(TerminalConflictResolutionError, "WAV changed"):
                load_terminal_conflict_resolution(root / "resolution")

            alias = root / "resolution-alias"
            symlink_or_skip(alias, root / "resolution", target_is_directory=True)
            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "must not be a symlink"
            ):
                load_terminal_conflict_resolution(alias)

    def test_resolution_schema_binds_selected_identity_and_aware_timestamp(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, review_document = (
                self.create_review(root)
            )
            case = review_document["cases"][0]
            record_terminal_conflict_decision(
                review,
                case["case_id"],
                case["candidates"][0]["candidate_id"],
            )
            result = publish_terminal_conflict_resolution(review, root / "resolution")
            document = json.loads(result.resolution.read_text(encoding="utf-8"))

            changed_authority = copy.deepcopy(document)
            record = changed_authority["resolutions"][0]
            record["selected_authority"] = (
                "rejected" if record["selected_authority"] == "approved" else "approved"
            )
            changed_authority["resolution_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in changed_authority.items()
                    if key != "resolution_id"
                }
            )
            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "Selected.*identity changed"
            ):
                validate_terminal_conflict_resolution_document(
                    changed_authority, root / "resolution"
                )

            naive_time = copy.deepcopy(document)
            naive_time["resolutions"][0]["reviewed_at"] = "2026-08-26T12:00:00"
            naive_time["resolution_id"] = canonical_document_sha256(
                {
                    key: value
                    for key, value in naive_time.items()
                    if key != "resolution_id"
                }
            )
            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "requires a timezone"
            ):
                validate_terminal_conflict_resolution_document(
                    naive_time, root / "resolution"
                )

            (root / "resolution" / "unbound.txt").write_text(
                "not part of the immutable resolution",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(
                TerminalConflictResolutionError, "inventory changed"
            ):
                load_terminal_conflict_resolution(root / "resolution")

    def test_selected_metadata_uses_checksum_bound_payload(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, queue_id, review, document = self.create_review(root)
            case = document["cases"][0]
            record_terminal_conflict_decision(
                review, case["case_id"], case["candidates"][0]["candidate_id"]
            )
            output = root / "resolution"
            created = publish_terminal_conflict_resolution(review, output)
            resolution = json.loads(created.resolution.read_text(encoding="utf-8"))
            record = resolution["resolutions"][0]
            audio = output / record["selected_audio"]
            probe = resolution_module.pcm16_mono_layout

            def replace_before_decode(source):
                audio.write_bytes(b"replaced after checksum")
                return probe(source)

            with patch.object(
                resolution_module,
                "pcm16_mono_layout",
                side_effect=replace_before_decode,
            ):
                selected = resolution_module._validate_resolution_record_selection(
                    record, record["candidate_ids"], queue_id, output
                )
            self.assertEqual(selected, record["selected_audio"])
            self.assertEqual(audio.read_bytes(), b"replaced after checksum")

    def test_corrupted_selected_copy_aborts_publication_and_cleans_staging(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            _primary, _secondary, _queue_id, review, document = self.create_review(root)
            case = document["cases"][0]
            record_terminal_conflict_decision(
                review, case["case_id"], case["candidates"][0]["candidate_id"]
            )
            write_bytes = Path.write_bytes
            corrupted = False

            def corrupt_selected_copy(path, payload):
                nonlocal corrupted
                written = write_bytes(path, payload)
                if path.suffix == ".wav" and any(
                    parent.name.startswith(".resolution.staging-")
                    for parent in path.parents
                ):
                    write_bytes(path, b"corrupted selected copy")
                    corrupted = True
                return written

            with (
                patch.object(Path, "write_bytes", corrupt_selected_copy),
                self.assertRaisesRegex(TerminalConflictResolutionError, "WAV changed"),
            ):
                publish_terminal_conflict_resolution(review, root / "resolution")
            self.assertTrue(corrupted)
            self.assertFalse((root / "resolution").exists())
            self.assertEqual(list(root.glob(".resolution.staging-*")), [])


if __name__ == "__main__":
    unittest.main()
