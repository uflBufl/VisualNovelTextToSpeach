"""Publish and record bounded human review of terminal authority conflicts."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, NotRequired, TypeAlias, TypedDict, TypeGuard

from durable_file import atomic_write_json
from vntts_artifacts.audio import Pcm16MonoWavError

from vntts.audio.wav import pcm16_mono_layout
from vntts.authoring.advisory_lock import (
    AdvisoryLockBusyError,
    exclusive_advisory_lock,
)
from vntts.authoring.authority import (
    AuthoringAuthorityError,
    AuthoritySnapshot,
    assert_authority_snapshot,
    canonical_document_sha256,
    capture_authority_file,
    write_json_document_no_replace,
)
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    process_is_alive,
    process_started_at,
)
from vntts.authoring.generation_lease import is_process_id
from vntts.authoring.generation_review import (
    ReviewAuthority,
    review_snapshot_item,
)
from vntts.authoring.generation_state import (
    StateItems,
    generation_state_items,
    generation_state_sha256,
    generation_state_snapshot,
)
from vntts.authoring.publication import (
    AtomicPublicationError,
    no_replace_destination,
    rename_directory_no_replace,
    staged_directory,
)
from vntts.authoring.reconciliation_schema import (
    AuthoringReconciliationSchemaError,
    validate_authoring_reconciliation_document,
)
from vntts.authoring.terminal_conflict_records import (
    require_terminal_conflict_file,
    require_terminal_conflict_sha256,
    require_terminal_conflict_text,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    list_review_items,
)
from vntts.authoring.workbench_contracts import ReviewItem
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.content_revision import SourceSignature, reusable_file_signature
from vntts.document_identity import sha256_file
from vntts.json_types import decode_json, has_schema_version, is_json_object
from vntts.path_safety import (
    PathChecks,
    contained_regular_file,
    open_regular_binary,
    read_regular_bytes,
    read_regular_text,
    safe_relative_path,
)

TERMINAL_CONFLICT_REVIEW_SCHEMA = "vntts.authoring-terminal-conflict-review"
TERMINAL_CONFLICT_REVIEW_VERSION = 1
TERMINAL_CONFLICT_PROGRESS_SCHEMA = "vntts.authoring-terminal-conflict-review-progress"
TERMINAL_CONFLICT_PROGRESS_VERSION = 1
TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION = 2
SUPPORTED_TERMINAL_CONFLICT_PROGRESS_VERSIONS = frozenset(
    {TERMINAL_CONFLICT_PROGRESS_VERSION, TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION}
)
NEITHER_ACCEPTABLE = "neither_acceptable"
PROGRESS_LEASE_SCHEMA = "vntts.authoring-terminal-conflict-progress-lease"
PROGRESS_LEASE_VERSION = 1

JsonDocument: TypeAlias = dict[str, object]


class TerminalConflictReviewAuthority(TypedDict):
    queue_sha256: str
    state_sha256: str
    item_sha256: str
    audio_sha256: str


class TerminalConflictReviewSourceAuthority(TypedDict):
    workspace_id: str
    state: str
    queue: str
    review_authority: TerminalConflictReviewAuthority


class TerminalConflictReviewCandidate(TypedDict):
    candidate_id: str
    authority: str
    audio: str
    audio_sha256: str
    sample_rate: int
    sample_count: int
    source_authorities: list[TerminalConflictReviewSourceAuthority]
    workspace_ids: list[str]


class _TerminalConflictCandidateDraft(TypedDict):
    authority: str
    audio_sha256: str
    workspace_ids: list[str]
    source_authorities: list[TerminalConflictReviewSourceAuthority]
    audio_path: Path


class TerminalConflictReviewCase(TypedDict):
    case_id: str
    queue_id: str
    line_id: str
    queue_record_sha256: str
    text_sha256: str
    speaker: str
    voice_character: str
    text: str
    candidates: list[TerminalConflictReviewCandidate]


class TerminalConflictReviewDocument(TypedDict):
    schema: str
    schema_version: int
    review_id: str
    source_reconciliation: str
    source_reconciliation_sha256: str
    source_report_id: str
    policy: dict[str, str]
    case_count: int
    candidate_count: int
    cases: list[TerminalConflictReviewCase]


class TerminalConflictReviewDecision(TypedDict):
    case_id: str
    decision: str
    reviewed_at: str


class TerminalConflictReviewProgress(TypedDict):
    schema: str
    schema_version: int
    review_id: str
    updated_at: str
    decisions: list[TerminalConflictReviewDecision]
    carry_forward: NotRequired[dict[str, object]]


class _ProgressLease(TypedDict):
    schema: str
    schema_version: int
    pid: int
    hostname: str
    process_started_at: str | None
    lease_id: str
    started_at: str


class _StoredProgressLease(TypedDict):
    schema: str
    schema_version: int
    pid: int
    hostname: str
    lease_id: str
    process_started_at: NotRequired[object]


@dataclass(frozen=True)
class _ReviewPublicationInput:
    snapshot: AuthoritySnapshot
    report: JsonDocument
    conflicts: list[JsonDocument]
    workspace_records: dict[str, JsonDocument]
    workspace_paths: dict[str, Path]


def _is_review_document(value: object) -> TypeGuard[TerminalConflictReviewDocument]:
    return is_json_object(value)


def _is_progress_document(value: object) -> TypeGuard[TerminalConflictReviewProgress]:
    return is_json_object(value)


def _is_progress_decision(value: object) -> TypeGuard[TerminalConflictReviewDecision]:
    return is_json_object(value)


def _is_review_case(value: object) -> TypeGuard[TerminalConflictReviewCase]:
    return is_json_object(value)


def _is_review_candidate(value: object) -> TypeGuard[TerminalConflictReviewCandidate]:
    return is_json_object(value)


def _is_source_authority(
    value: object,
) -> TypeGuard[TerminalConflictReviewSourceAuthority]:
    return is_json_object(value)


class TerminalConflictReviewError(RuntimeError):
    """Terminal authority conflict evidence is invalid or changed."""


def _contained_file(root: str | Path, value: object, label: str) -> Path:
    return Path(
        require_terminal_conflict_file(
            root, value, label, error_type=TerminalConflictReviewError
        )
    )


def _text(value: object, label: str) -> str:
    return str(
        require_terminal_conflict_text(
            value, label, error_type=TerminalConflictReviewError
        )
    )


def _sha256(value: object, label: str) -> str:
    return str(
        require_terminal_conflict_sha256(
            value, label, error_type=TerminalConflictReviewError
        )
    )


def _text_list(value: object, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TerminalConflictReviewError(f"{label} is invalid")
    return list(value)


def _aware_timestamp(value: object, label: str) -> datetime:
    parsed = datetime.fromisoformat(_text(value, label))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise TerminalConflictReviewError(f"{label} requires a timezone")
    return parsed


@dataclass(frozen=True)
class TerminalConflictReview:
    directory: Path
    review_id: str
    case_count: int
    candidate_count: int
    completed_count: int = 0
    created: bool = False

    @property
    def review(self) -> Path:
        return self.directory / "review.json"

    @property
    def progress(self) -> Path:
        return self.directory / "progress.json"

    def to_dict(self) -> JsonDocument:
        return {
            "directory": str(self.directory),
            "review": str(self.review),
            "progress": str(self.progress),
            "review_id": self.review_id,
            "case_count": self.case_count,
            "candidate_count": self.candidate_count,
            "completed_count": self.completed_count,
            "created": self.created,
        }


def _review_publication_input(reconciliation_path: Path) -> _ReviewPublicationInput:
    try:
        report_snapshot = capture_authority_file(
            reconciliation_path, "authoring reconciliation"
        )
        report = validate_authoring_reconciliation_document(
            report_snapshot.json_document("authoring reconciliation")
        )
    except (
        AuthoringAuthorityError,
        AuthoringReconciliationSchemaError,
        OSError,
        ValueError,
    ) as error:
        raise TerminalConflictReviewError(str(error)) from error
    conflicts = _objects(report.get("terminal_conflicts"), "terminal conflicts")
    if not conflicts:
        raise TerminalConflictReviewError(
            "Authoring reconciliation has no terminal conflicts"
        )
    workspaces = _objects(report.get("workspaces"), "reconciliation workspaces")
    workspace_records = {
        _text(value.get("workspace_id"), "Workspace ID"): value for value in workspaces
    }
    workspace_paths = {
        workspace_id: Path(_text(value.get("workspace"), "Workspace path")).resolve()
        for workspace_id, value in workspace_records.items()
    }
    if len(workspace_records) != len(workspaces):
        raise TerminalConflictReviewError("Reconciliation workspaces are duplicated")
    return _ReviewPublicationInput(
        report_snapshot, report, conflicts, workspace_records, workspace_paths
    )


def _conflict_workspace_queue_ids(
    conflicts: list[JsonDocument],
) -> dict[str, set[str]]:
    workspace_queue_ids: dict[str, set[str]] = {}
    for conflict in conflicts:
        queue_id = _text(conflict.get("queue_id"), "Conflict queue ID")
        for occurrence in _objects(
            conflict.get("occurrences"), "terminal conflict occurrences"
        ):
            workspace_queue_ids.setdefault(
                _text(occurrence.get("workspace_id"), "Conflict workspace ID"),
                set(),
            ).add(queue_id)
    return workspace_queue_ids


def _review_rows_for_conflicts(
    inputs: _ReviewPublicationInput,
) -> dict[tuple[str, str], ReviewItem]:
    review_rows: dict[tuple[str, str], ReviewItem] = {}
    for workspace_id, queue_ids in sorted(
        _conflict_workspace_queue_ids(inputs.conflicts).items()
    ):
        workspace = inputs.workspace_paths.get(workspace_id)
        if workspace is None:
            raise TerminalConflictReviewError(
                f"Conflict references an unknown workspace: {workspace_id}"
            )
        try:
            rows = list_review_items(workspace, tuple(sorted(queue_ids)))
        except AuthoringWorkbenchError as error:
            raise TerminalConflictReviewError(str(error)) from error
        indexed = {row.queue_id: row for row in rows}
        if set(indexed) != queue_ids:
            raise TerminalConflictReviewError(
                f"Conflict outcomes are unavailable: {workspace_id}"
            )
        review_rows.update(
            ((workspace_id, queue_id), row) for queue_id, row in indexed.items()
        )
    return review_rows


def _review_candidate_drafts(
    queue_id: str,
    occurrences: list[JsonDocument],
    inputs: _ReviewPublicationInput,
    review_rows: dict[tuple[str, str], ReviewItem],
) -> tuple[
    dict[tuple[str, str], _TerminalConflictCandidateDraft],
    tuple[str, str, str, str] | None,
]:
    candidates: dict[tuple[str, str], _TerminalConflictCandidateDraft] = {}
    shared: tuple[str, str, str, str] | None = None
    for occurrence in occurrences:
        workspace_id = _text(occurrence.get("workspace_id"), "Conflict workspace ID")
        authority_name = _text(occurrence.get("authority"), "Conflict authority")
        if inputs.workspace_paths.get(workspace_id) is None:
            raise TerminalConflictReviewError(
                f"Conflict references an unknown workspace: {workspace_id}"
            )
        row = review_rows[(workspace_id, queue_id)]
        expected_review = {"approved": "approved", "rejected": "rejected"}.get(
            authority_name
        )
        if (
            expected_review is None
            or row.review_status != expected_review
            or row.line_id != occurrence["line_id"]
            or hashlib.sha256(row.text.encode("utf-8")).hexdigest()
            != occurrence["text_sha256"]
            or row.authority is None
            or row.audio is None
            or row.state is None
            or row.queue is None
        ):
            raise TerminalConflictReviewError(
                f"Conflict authority changed: {workspace_id}/{queue_id}"
            )
        workspace_record = inputs.workspace_records[workspace_id]
        if (
            row.authority.state_sha256 != workspace_record["state_sha256"]
            or row.authority.queue_sha256 != workspace_record["queue_sha256"]
        ):
            raise TerminalConflictReviewError(
                f"Conflict source changed after reconciliation: {workspace_id}"
            )
        # The workspace projection already bound this row to its state and
        # queue. Read one original per distinct candidate when staging it.
        digest = row.authority.audio_sha256
        candidate = candidates.setdefault(
            (authority_name, digest),
            {
                "authority": authority_name,
                "audio_sha256": digest,
                "audio_path": row.audio,
                "workspace_ids": [],
                "source_authorities": [],
            },
        )
        candidate["workspace_ids"].append(workspace_id)
        candidate["source_authorities"].append(
            {
                "workspace_id": workspace_id,
                "state": str(row.state.resolve()),
                "queue": str(row.queue.resolve()),
                "review_authority": {
                    "queue_sha256": row.authority.queue_sha256,
                    "state_sha256": row.authority.state_sha256,
                    "item_sha256": row.authority.item_sha256,
                    "audio_sha256": row.authority.audio_sha256,
                },
            }
        )
        row_shared = (row.line_id, row.speaker, row.voice_character, row.text)
        if shared is None:
            shared = row_shared
        elif shared != row_shared:
            raise TerminalConflictReviewError(
                f"Conflict display identity changed: {queue_id}"
            )
    return candidates, shared


def _stable_review_candidates(
    candidates: dict[tuple[str, str], _TerminalConflictCandidateDraft],
    queue_id: str,
    position: int,
    staging: Path,
) -> list[TerminalConflictReviewCandidate]:
    if len(candidates) != 2:
        raise TerminalConflictReviewError(
            f"Terminal conflict review requires exactly two distinct WAVs: {queue_id}"
        )
    stable_candidates: list[TerminalConflictReviewCandidate] = []
    for candidate_position, ((_authority, digest), candidate) in enumerate(
        sorted(candidates.items()), start=1
    ):
        candidate_id = canonical_document_sha256(
            {
                "queue_id": queue_id,
                "authority": candidate["authority"],
                "audio_sha256": digest,
            }
        )
        relative = (
            Path("audio") / f"{position:02d}" / f"candidate-{candidate_position}.wav"
        )
        destination = staging / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            recording = capture_authority_file(candidate["audio_path"], "conflict WAV")
        except AuthoringAuthorityError as error:
            raise TerminalConflictReviewError(str(error)) from error
        if recording.sha256 != digest:
            raise TerminalConflictReviewError(f"Conflict WAV changed: {queue_id}")
        destination.write_bytes(recording.payload)
        copied_payload = read_regular_bytes(destination)
        if hashlib.sha256(copied_payload).hexdigest() != digest:
            raise TerminalConflictReviewError(
                f"Conflict WAV changed while copied: {queue_id}"
            )
        try:
            info = pcm16_mono_layout(copied_payload)
        except Pcm16MonoWavError as error:
            raise TerminalConflictReviewError(str(error)) from error
        stable_candidates.append(
            {
                "candidate_id": candidate_id,
                "audio": relative.as_posix(),
                "authority": candidate["authority"],
                "audio_sha256": candidate["audio_sha256"],
                "sample_rate": info.sample_rate,
                "sample_count": info.sample_count,
                "workspace_ids": sorted(candidate["workspace_ids"]),
                "source_authorities": sorted(
                    candidate["source_authorities"],
                    key=lambda value: value["workspace_id"],
                ),
            }
        )
    return stable_candidates


def _review_case(
    conflict: JsonDocument,
    position: int,
    inputs: _ReviewPublicationInput,
    review_rows: dict[tuple[str, str], ReviewItem],
    staging: Path,
) -> JsonDocument:
    queue_id = _text(conflict.get("queue_id"), "Conflict queue ID")
    occurrences = _objects(conflict.get("occurrences"), "terminal conflict occurrences")
    if len({value["queue_record_sha256"] for value in occurrences}) != 1:
        raise TerminalConflictReviewError(
            f"Conflict changes queue content and cannot be audio-reviewed: {queue_id}"
        )
    if len({value["text_sha256"] for value in occurrences}) != 1:
        raise TerminalConflictReviewError(
            f"Conflict changes text and cannot be audio-reviewed: {queue_id}"
        )
    candidates, shared = _review_candidate_drafts(
        queue_id, occurrences, inputs, review_rows
    )
    stable_candidates = _stable_review_candidates(
        candidates, queue_id, position, staging
    )
    if shared is None:
        raise TerminalConflictReviewError(
            f"Conflict display identity changed: {queue_id}"
        )
    line_id, speaker, voice_character, text = shared
    candidate_ids = [value["candidate_id"] for value in stable_candidates]
    queue_record_sha256 = occurrences[0]["queue_record_sha256"]
    text_sha256 = occurrences[0]["text_sha256"]
    return {
        "case_id": canonical_document_sha256(
            {
                "queue_id": queue_id,
                "queue_record_sha256": queue_record_sha256,
                "text_sha256": text_sha256,
                "candidate_ids": candidate_ids,
            }
        ),
        "queue_id": queue_id,
        "line_id": line_id,
        "queue_record_sha256": queue_record_sha256,
        "text_sha256": text_sha256,
        "speaker": speaker,
        "voice_character": voice_character,
        "text": text,
        "candidates": stable_candidates,
    }


def _review_document(
    inputs: _ReviewPublicationInput,
    review_rows: dict[tuple[str, str], ReviewItem],
    staging: Path,
) -> tuple[JsonDocument, int]:
    cases = [
        _review_case(conflict, position, inputs, review_rows, staging)
        for position, conflict in enumerate(inputs.conflicts, start=1)
    ]
    candidate_total = len(cases) * 2
    body: JsonDocument = {
        "schema": TERMINAL_CONFLICT_REVIEW_SCHEMA,
        "schema_version": TERMINAL_CONFLICT_REVIEW_VERSION,
        "source_reconciliation": str(inputs.snapshot.path),
        "source_reconciliation_sha256": inputs.snapshot.sha256,
        "source_report_id": inputs.report["report_id"],
        "policy": {
            "candidate_order": "stable opaque digest order",
            "decision_scope": "one explicit winner or neither per exact queue ID",
            "workspace_mutation": "forbidden",
        },
        "case_count": len(cases),
        "candidate_count": candidate_total,
        "cases": cases,
    }
    review_id = canonical_document_sha256(body)
    return {**body, "review_id": review_id}, candidate_total


def publish_terminal_conflict_review(
    reconciliation_path: str | Path, output_directory: str | Path
) -> TerminalConflictReview:
    """Publish exact distinct WAV choices for every current terminal conflict."""
    inputs = _review_publication_input(Path(reconciliation_path).expanduser().resolve())
    output = no_replace_destination(output_directory)

    output.parent.mkdir(parents=True, exist_ok=True)
    output_exists = output.exists() or output.is_symlink()
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        review_rows = _review_rows_for_conflicts(inputs)
        document, candidate_total = _review_document(inputs, review_rows, staging)
        atomic_write_json(staging / "review.json", document, sort_keys=True)
        review = load_terminal_conflict_review_document(staging)
        if review != document:
            raise TerminalConflictReviewError(
                "Terminal conflict review changed while loaded"
            )
        _assert_source_authorities(review, publication=inputs)
        review_id = review["review_id"]
        if output_exists:
            existing = load_terminal_conflict_review(output)
            if existing.review_id != review_id:
                raise TerminalConflictReviewError(
                    f"Terminal conflict review output has another identity: {output}"
                )
            return existing
        try:
            rename_directory_no_replace(staging, output)
        except (AtomicPublicationError, OSError) as error:
            raise TerminalConflictReviewError(
                f"Unable to publish terminal conflict review: {error}"
            ) from error
    return TerminalConflictReview(
        output, review_id, review["case_count"], candidate_total, 0, True
    )


def load_terminal_conflict_review(directory: str | Path) -> TerminalConflictReview:
    """Load one immutable conflict review and its optional decision progress."""
    directory = _review_directory(directory)
    session = load_terminal_conflict_review_session(directory)
    document = session.review
    completed = (
        len(session.progress["decisions"]) if session.progress is not None else 0
    )
    return TerminalConflictReview(
        directory,
        document["review_id"],
        document["case_count"],
        document["candidate_count"],
        completed,
        False,
    )


@dataclass(frozen=True)
class TerminalConflictReviewSession:
    """One coherent immutable review and optional decision progress snapshot."""

    directory: Path
    review: TerminalConflictReviewDocument
    progress: TerminalConflictReviewProgress | None


@dataclass
class _ProgressChecks:
    """Evidence scoped to one progress lock. Never retain recording payloads."""

    documents: list[tuple[AuthoritySnapshot, str]] = dataclass_field(
        default_factory=list
    )
    recordings: list[tuple[Path, str, SourceSignature | None]] = dataclass_field(
        default_factory=list
    )

    def capture_recording(self, path: Path) -> AuthoritySnapshot:
        # Bind the revision to the descriptor that supplied the bytes, even
        # when an entire directory is swapped during open.
        try:
            with open_regular_binary(path) as stream:
                signature = reusable_file_signature(stream.fileno())
                payload = stream.read()
                if (
                    signature is not None
                    and reusable_file_signature(stream.fileno()) != signature
                ):
                    raise TerminalConflictReviewError(
                        "Terminal conflict WAV changed during read"
                    )
        except OSError as error:
            raise TerminalConflictReviewError(
                f"Unable to read conflict WAV: {error}"
            ) from error
        digest = hashlib.sha256(payload).hexdigest()
        self.recordings.append((path, digest, signature))
        return AuthoritySnapshot(path, payload, digest)

    def assert_current(self, *, freshly_read: bool = False) -> None:
        paths = PathChecks()
        for path, digest, signature in self.recordings:
            try:
                if not paths.is_canonical(path):
                    raise TerminalConflictReviewError(
                        "Terminal conflict WAV path changed"
                    )
                # On coarse filesystems the admitted bytes serve as the first
                # check. Rehash on return and before subsequent commits.
                if signature is None and freshly_read:
                    continue
                if signature is not None and reusable_file_signature(path) == signature:
                    continue
                if sha256_file(path) != digest:
                    raise TerminalConflictReviewError("Terminal conflict WAV changed")
            except OSError as error:
                raise TerminalConflictReviewError(
                    f"Unable to recheck conflict WAV: {error}"
                ) from error
        for snapshot, label in self.documents:
            assert_authority_snapshot(snapshot, label)


def _capture_review_document(
    directory: Path,
    checks: _ProgressChecks | None = None,
) -> tuple[AuthoritySnapshot, TerminalConflictReviewDocument]:
    try:
        snapshot = capture_authority_file(
            directory / "review.json", "terminal conflict review"
        )
        document = _validate_review_with_audio(
            snapshot.json_document("terminal conflict review"), directory, checks=checks
        )
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    return snapshot, document


def load_terminal_conflict_review_document(
    directory: str | Path,
) -> TerminalConflictReviewDocument:
    """Return one exact validated immutable review, independently of progress."""
    directory = _review_directory(directory)
    snapshot, document = _capture_review_document(directory)
    try:
        assert_authority_snapshot(snapshot, "terminal conflict review")
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    return document


def load_terminal_conflict_review_session(
    directory: str | Path,
) -> TerminalConflictReviewSession:
    """Load one validated review and its optional progress without rereading WAVs."""
    return _load_review_session(directory, require_progress=False)


def _load_review_session(
    directory: str | Path, *, require_progress: bool
) -> TerminalConflictReviewSession:
    directory = _review_directory(directory)
    review_snapshot, review = _capture_review_document(directory)
    progress_path = directory / "progress.json"
    progress_snapshot = None
    progress = None
    try:
        if require_progress or progress_path.exists() or progress_path.is_symlink():
            progress_snapshot = capture_authority_file(
                progress_path, "terminal conflict progress"
            )
            progress = _validate_progress(
                progress_snapshot.json_document("terminal conflict progress"), review
            )
            _assert_progress_carry_forward(progress, review)
        assert_authority_snapshot(review_snapshot, "terminal conflict review")
        if progress_snapshot is not None:
            assert_authority_snapshot(progress_snapshot, "terminal conflict progress")
        elif progress_path.exists() or progress_path.is_symlink():
            raise TerminalConflictReviewError(
                "Terminal conflict progress changed while loaded"
            )
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    return TerminalConflictReviewSession(directory, review, progress)


def load_terminal_conflict_candidate_audio(
    directory: str | Path, case_id: str, candidate_id: str
) -> bytes:
    """Return exact copied WAV bytes for one displayed blind candidate."""
    directory = _review_directory(directory)
    # Opening and saving audit all recordings. Playback needs the current
    # document and the bytes bound to the displayed case and candidate.
    try:
        snapshot = capture_authority_file(
            directory / "review.json", "terminal conflict review"
        )
        document = _validate_review_structure(
            snapshot.json_document("terminal conflict review")
        )
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    case = next(
        (item for item in document["cases"] if item["case_id"] == case_id), None
    )
    if case is None:
        raise TerminalConflictReviewError(f"Unknown terminal conflict: {case_id}")
    candidate = next(
        (item for item in case["candidates"] if item["candidate_id"] == candidate_id),
        None,
    )
    if candidate is None:
        raise TerminalConflictReviewError(
            f"Unknown terminal conflict candidate: {candidate_id}"
        )
    payload = _validate_candidate_audio(candidate, directory, candidate["audio_sha256"])
    assert_authority_snapshot(
        snapshot, "terminal conflict review", error_type=TerminalConflictReviewError
    )
    return payload


def _review_document_header(value: object) -> TerminalConflictReviewDocument:
    if (
        not _is_review_document(value)
        or value.get("schema") != TERMINAL_CONFLICT_REVIEW_SCHEMA
        or not has_schema_version(value, TERMINAL_CONFLICT_REVIEW_VERSION)
    ):
        raise TerminalConflictReviewError("Unsupported terminal conflict review")
    expected_fields = {
        "schema",
        "schema_version",
        "review_id",
        "source_reconciliation",
        "source_reconciliation_sha256",
        "source_report_id",
        "policy",
        "case_count",
        "candidate_count",
        "cases",
    }
    if set(value) != expected_fields:
        raise TerminalConflictReviewError("Terminal conflict review fields changed")
    review_id = _sha256(value["review_id"], "Terminal conflict review ID")
    body = {key: item for key, item in value.items() if key != "review_id"}
    if canonical_document_sha256(body) != review_id:
        raise TerminalConflictReviewError("Terminal conflict review identity changed")
    _sha256(value["source_reconciliation_sha256"], "Source reconciliation hash")
    _sha256(value["source_report_id"], "Source reconciliation report ID")
    source_reconciliation = _text(
        value["source_reconciliation"], "Source reconciliation path"
    )
    if not Path(source_reconciliation).is_absolute():
        raise TerminalConflictReviewError("Source reconciliation path must be absolute")
    if value["policy"] != {
        "candidate_order": "stable opaque digest order",
        "decision_scope": "one explicit winner or neither per exact queue ID",
        "workspace_mutation": "forbidden",
    }:
        raise TerminalConflictReviewError("Terminal conflict review policy changed")
    cases = value["cases"]
    if not isinstance(cases, list) or not cases:
        raise TerminalConflictReviewError("Terminal conflict review cases are empty")
    if type(value["case_count"]) is not int or value["case_count"] != len(cases):
        raise TerminalConflictReviewError("Terminal conflict case count changed")
    return value


def _candidate_identity(
    candidate: object,
    queue_id: str,
    identities: set[tuple[str, str]],
) -> str:
    if not _is_review_candidate(candidate) or set(candidate) != {
        "candidate_id",
        "authority",
        "audio",
        "audio_sha256",
        "sample_rate",
        "sample_count",
        "source_authorities",
        "workspace_ids",
    }:
        raise TerminalConflictReviewError("Terminal conflict candidate is malformed")
    candidate_id = _sha256(candidate["candidate_id"], "Terminal conflict candidate ID")
    authority = candidate["authority"]
    if not isinstance(authority, str) or authority not in {"approved", "rejected"}:
        raise TerminalConflictReviewError(
            "Terminal conflict candidate authority is invalid"
        )
    digest = _sha256(candidate["audio_sha256"], "Terminal conflict candidate WAV hash")
    expected_id = canonical_document_sha256(
        {"queue_id": queue_id, "authority": authority, "audio_sha256": digest}
    )
    if candidate_id != expected_id or (authority, digest) in identities:
        raise TerminalConflictReviewError(
            "Terminal conflict candidate identity changed"
        )
    identities.add((authority, digest))
    return candidate_id


def _validate_candidate_audio(
    candidate: object, root: Path, digest: str, checks: _ProgressChecks | None = None
) -> bytes:
    if not _is_review_candidate(candidate):
        raise TerminalConflictReviewError("Terminal conflict candidate is malformed")
    audio = _contained_file(root, candidate["audio"], "candidate WAV")
    if checks is None:
        payload = read_regular_bytes(audio)
        actual = hashlib.sha256(payload).hexdigest()
    else:
        snapshot = checks.capture_recording(audio)
        payload, actual = snapshot.payload, snapshot.sha256
    if actual != digest:
        raise TerminalConflictReviewError("Terminal conflict WAV changed")
    try:
        info = pcm16_mono_layout(payload)
    except Pcm16MonoWavError as error:
        raise TerminalConflictReviewError(str(error)) from error
    if (
        type(candidate["sample_rate"]) is not int
        or candidate["sample_rate"] != info.sample_rate
        or type(candidate["sample_count"]) is not int
        or candidate["sample_count"] != info.sample_count
    ):
        raise TerminalConflictReviewError("Terminal conflict WAV metadata changed")
    return payload


def _validate_source_authority(source: object) -> None:
    if not _is_source_authority(source) or set(source) != {
        "workspace_id",
        "state",
        "queue",
        "review_authority",
    }:
        raise TerminalConflictReviewError(
            "Terminal conflict source authority is malformed"
        )
    _text(source["workspace_id"], "Terminal conflict source workspace")
    state_path = Path(_text(source["state"], "Terminal conflict source state"))
    queue_path = Path(_text(source["queue"], "Terminal conflict source queue"))
    if not state_path.is_absolute() or not queue_path.is_absolute():
        raise TerminalConflictReviewError(
            "Terminal conflict source paths must be absolute"
        )
    review_authority = source["review_authority"]
    if not isinstance(review_authority, dict) or set(review_authority) != {
        "queue_sha256",
        "state_sha256",
        "item_sha256",
        "audio_sha256",
    }:
        raise TerminalConflictReviewError(
            "Terminal conflict review authority is malformed"
        )
    for key, authority_digest in review_authority.items():
        _sha256(authority_digest, f"Terminal conflict review authority {key}")


def _validate_candidate_sources(candidate: object) -> None:
    if not _is_review_candidate(candidate):
        raise TerminalConflictReviewError("Terminal conflict candidate is malformed")
    workspace_ids: object = candidate["workspace_ids"]
    if (
        not isinstance(workspace_ids, list)
        or not workspace_ids
        or any(not isinstance(item, str) or not item for item in workspace_ids)
        or workspace_ids != sorted(set(workspace_ids))
    ):
        raise TerminalConflictReviewError(
            "Terminal conflict candidate workspaces changed"
        )
    source_authorities: object = candidate["source_authorities"]
    if (
        not isinstance(source_authorities, list)
        or len(source_authorities) != len(workspace_ids)
        or any(not isinstance(item, dict) for item in source_authorities)
        or [item.get("workspace_id") for item in source_authorities] != workspace_ids
    ):
        raise TerminalConflictReviewError(
            "Terminal conflict source authorities changed"
        )
    for source in source_authorities:
        _validate_source_authority(source)


def _validate_review_case(
    case: object,
    seen_cases: set[str],
    seen_queue_ids: set[str],
) -> int:
    if not _is_review_case(case) or set(case) != {
        "case_id",
        "queue_id",
        "line_id",
        "queue_record_sha256",
        "text_sha256",
        "speaker",
        "voice_character",
        "text",
        "candidates",
    }:
        raise TerminalConflictReviewError("Terminal conflict case is malformed")
    case_id = _sha256(case["case_id"], "Terminal conflict case ID")
    queue_id = _text(case["queue_id"], "Terminal conflict queue ID")
    if case_id in seen_cases or queue_id in seen_queue_ids:
        raise TerminalConflictReviewError("Terminal conflict case is duplicated")
    seen_cases.add(case_id)
    seen_queue_ids.add(queue_id)
    _text(case["line_id"], "Terminal conflict line ID")
    queue_record_sha256 = _sha256(
        case["queue_record_sha256"], "Terminal conflict queue-record hash"
    )
    text_sha256 = _sha256(case["text_sha256"], "Terminal conflict text hash")
    text = _text(case["text"], "Terminal conflict text")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != text_sha256:
        raise TerminalConflictReviewError("Terminal conflict text changed")
    _text(case["speaker"], "Terminal conflict speaker")
    _text(case["voice_character"], "Terminal conflict voice character")
    candidates: object = case["candidates"]
    if not isinstance(candidates, list) or len(candidates) != 2:
        raise TerminalConflictReviewError(
            "Terminal conflict requires exactly two candidates"
        )
    candidate_ids: list[str] = []
    identities: set[tuple[str, str]] = set()
    for candidate in candidates:
        candidate_ids.append(_candidate_identity(candidate, queue_id, identities))
        _validate_candidate_sources(candidate)
    expected_case_id = canonical_document_sha256(
        {
            "queue_id": queue_id,
            "queue_record_sha256": queue_record_sha256,
            "text_sha256": text_sha256,
            "candidate_ids": candidate_ids,
        }
    )
    if case_id != expected_case_id:
        raise TerminalConflictReviewError("Terminal conflict case identity changed")
    return len(candidates)


def validate_terminal_conflict_review_document(
    document: object, directory: str | Path
) -> TerminalConflictReviewDocument:
    return _validate_review_with_audio(copy.deepcopy(document), directory)


def _validate_review_with_audio(
    document: object, directory: str | Path, *, checks: _ProgressChecks | None = None
) -> TerminalConflictReviewDocument:
    value = _validate_review_structure(document)
    root = Path(directory).resolve()
    for case in value["cases"]:
        for candidate in case["candidates"]:
            _validate_candidate_audio(
                candidate, root, candidate["audio_sha256"], checks
            )
    return value


def _validate_review_structure(document: object) -> TerminalConflictReviewDocument:
    value = _review_document_header(document)
    cases = value["cases"]
    seen_cases: set[str] = set()
    seen_queue_ids: set[str] = set()
    candidate_count = 0
    for case in cases:
        candidate_count += _validate_review_case(case, seen_cases, seen_queue_ids)
    if (
        type(value["candidate_count"]) is not int
        or value["candidate_count"] != candidate_count
    ):
        raise TerminalConflictReviewError("Terminal conflict candidate count changed")
    return value


def load_terminal_conflict_review_progress(
    directory: str | Path,
) -> TerminalConflictReviewProgress:
    session = _load_review_session(directory, require_progress=True)
    assert session.progress is not None
    return session.progress


def record_terminal_conflict_decision(
    directory: str | Path,
    case_id: str,
    decision: str,
    *,
    overwrite: bool = False,
) -> TerminalConflictReviewProgress:
    """Atomically record one human winner without changing source workspaces."""
    return _record_decisions(
        _review_directory(directory), (case_id, decision), overwrite=overwrite
    )


def _save_progress(
    path: Path,
    progress: TerminalConflictReviewProgress,
    previous: AuthoritySnapshot | None,
    checks: _ProgressChecks,
    sources: _CohortSources | None = None,
    *,
    freshly_read: bool = True,
) -> AuthoritySnapshot:
    """Commit a valid prefix, then confirm exactly what the caller will see."""
    checks.assert_current(freshly_read=freshly_read)
    if sources is not None:
        sources.assert_current()
    if previous is None:
        write_json_document_no_replace(path, progress, "terminal conflict progress")
    else:
        assert_authority_snapshot(previous, "terminal conflict progress")
        atomic_write_json(path, progress, sort_keys=True)
    saved = capture_authority_file(path, "terminal conflict progress")
    if canonical_document_sha256(
        saved.json_document("terminal conflict progress")
    ) != canonical_document_sha256(progress):
        raise TerminalConflictReviewError(
            "Terminal conflict progress changed during save"
        )
    checks.assert_current()
    assert_authority_snapshot(saved, "terminal conflict progress")
    return saved


def _record_decisions(
    directory: Path, manual: tuple[str, str] | None, *, overwrite: bool = False
) -> TerminalConflictReviewProgress:
    with _progress_lock(directory):
        checks = _ProgressChecks()
        review_snapshot, review = _capture_review_document(directory, checks)
        checks.documents.append((review_snapshot, "terminal conflict review"))
        path = directory / "progress.json"
        previous = None
        if path.exists() or path.is_symlink():
            previous = capture_authority_file(path, "terminal conflict progress")
            progress = _validate_progress(
                previous.json_document("terminal conflict progress"), review
            )
            _assert_progress_carry_forward(progress, review, checks=checks)
        else:
            progress = {
                "schema": TERMINAL_CONFLICT_PROGRESS_SCHEMA,
                "schema_version": TERMINAL_CONFLICT_PROGRESS_VERSION,
                "review_id": review["review_id"],
                "updated_at": "",
                "decisions": [],
            }
        existing = {item["case_id"]: item for item in progress["decisions"]}
        if manual is not None:
            case_id, decision = manual
            case = next(
                (item for item in review["cases"] if item["case_id"] == case_id), None
            )
            if case is None:
                raise TerminalConflictReviewError(
                    f"Unknown terminal conflict: {case_id}"
                )
            if decision != NEITHER_ACCEPTABLE and not any(
                choice["candidate_id"] == decision for choice in case["candidates"]
            ):
                raise TerminalConflictReviewError(
                    "Terminal conflict decision is not a candidate or neither"
                )
            if case_id in existing:
                if not overwrite:
                    raise TerminalConflictReviewError(
                        "Terminal conflict is already decided"
                    )
                if "carry_forward" in progress and case_id in _text_list(
                    progress["carry_forward"]["case_ids"],
                    "Terminal conflict carried case IDs",
                ):
                    raise TerminalConflictReviewError(
                        "Carried terminal conflict decision identity changed"
                    )
            _assert_source_authorities(review)
            pending = [manual]
            sources = None
        else:
            sources = _CohortSources()
            _assert_source_authorities(review, cohort=sources)
            pending = _approved_decisions(review, set(existing), sources.approved)
            if not pending:
                raise TerminalConflictReviewError(
                    "No exact approved cohort decisions can be carried"
                )

        for index, (case_id, decision) in enumerate(pending):
            now = datetime.now(timezone.utc).isoformat()
            existing[case_id] = {
                "case_id": case_id,
                "decision": decision,
                "reviewed_at": now,
            }
            progress["decisions"] = [existing[key] for key in sorted(existing)]
            progress["updated_at"] = now
            previous = _save_progress(
                path, progress, previous, checks, sources, freshly_read=index == 0
            )
        return progress


def carry_terminal_conflict_decisions(
    source_directory: str | Path, target_directory: str | Path
) -> TerminalConflictReviewProgress:
    """Carry content-identical decisions into a current-authority review.

    A completed decision belongs to the immutable candidate copies in the
    source review, not to the continued immutability of every unrelated item in
    its source workspace.  The target review independently binds the current
    workspace authorities; the carry ledger binds the exact predecessor review,
    progress and candidate identities that the operator actually heard.
    """
    source_directory = _review_directory(source_directory)
    target_directory = _review_directory(target_directory)
    if source_directory == target_directory:
        raise TerminalConflictReviewError(
            "Terminal conflict carry requires distinct review directories"
        )
    with _progress_lock(target_directory):
        target_progress = target_directory / "progress.json"
        if target_progress.exists() or target_progress.is_symlink():
            raise TerminalConflictReviewError(
                "Target terminal conflict review already has progress"
            )
        checks = _ProgressChecks()
        try:
            source_review_snapshot = capture_authority_file(
                source_directory / "review.json", "source terminal conflict review"
            )
            source_progress_snapshot = capture_authority_file(
                source_directory / "progress.json",
                "source terminal conflict progress",
            )
            target_review_snapshot = capture_authority_file(
                target_directory / "review.json", "target terminal conflict review"
            )
            source_review = _validate_review_with_audio(
                source_review_snapshot.json_document("source terminal conflict review"),
                source_directory,
                checks=checks,
            )
            source_progress = _validate_progress(
                source_progress_snapshot.json_document(
                    "source terminal conflict progress"
                ),
                source_review,
            )
            target_review = _validate_review_with_audio(
                target_review_snapshot.json_document("target terminal conflict review"),
                target_directory,
                checks=checks,
            )
        except AuthoringAuthorityError as error:
            raise TerminalConflictReviewError(str(error)) from error
        _assert_progress_carry_forward(source_progress, source_review, checks=checks)
        source_cases = {case["case_id"]: case for case in source_review["cases"]}
        target_cases = {case["case_id"]: case for case in target_review["cases"]}
        carried = []
        for decision in source_progress["decisions"]:
            case_id = decision["case_id"]
            source_case = source_cases.get(case_id)
            target_case = target_cases.get(case_id)
            if source_case is None or target_case is None:
                continue
            source_candidates = [
                candidate["candidate_id"] for candidate in source_case["candidates"]
            ]
            target_candidates = [
                candidate["candidate_id"] for candidate in target_case["candidates"]
            ]
            if source_candidates != target_candidates:
                continue
            carried.append(copy.deepcopy(decision))
        if not carried:
            raise TerminalConflictReviewError(
                "No content-identical terminal conflict decisions can be carried"
            )
        carried.sort(key=lambda value: value["case_id"])
        now = datetime.now(timezone.utc).isoformat()
        progress: TerminalConflictReviewProgress = {
            "schema": TERMINAL_CONFLICT_PROGRESS_SCHEMA,
            "schema_version": TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION,
            "review_id": target_review["review_id"],
            "updated_at": now,
            "decisions": carried,
            "carry_forward": {
                "source_review": str(source_review_snapshot.path),
                "source_review_sha256": source_review_snapshot.sha256,
                "source_progress": str(source_progress_snapshot.path),
                "source_progress_sha256": source_progress_snapshot.sha256,
                "source_review_id": source_review["review_id"],
                "case_ids": [decision["case_id"] for decision in carried],
            },
        }
        checks.documents.extend(
            (
                (source_review_snapshot, "source terminal conflict review"),
                (source_progress_snapshot, "source terminal conflict progress"),
                (target_review_snapshot, "target terminal conflict review"),
            )
        )
        _assert_source_authorities(target_review)
        _save_progress(target_progress, progress, None, checks)
        return progress


def carry_approved_cohort_terminal_conflict_decisions(
    directory: str | Path,
) -> TerminalConflictReviewProgress:
    """Reuse exact human cohort approvals for matching current candidates.

    Rejections are intentionally not promoted: rejecting one cohort WAV does
    not establish that another historical candidate is acceptable.  Every
    selected candidate must be approved in the current state, carry the exact
    cohort sample assessment, and match the review's queue ID and WAV digest.
    Decisions are saved through the normal progress transaction, so a crash can
    leave only a valid prefix and a concurrent authority change still fails
    closed.
    """
    return _record_decisions(_review_directory(directory), None)


@dataclass
class _CohortSources:
    """Only explicit sample approvals and evidence needed between commits."""

    approved: set[tuple[str, str]] = dataclass_field(default_factory=set)
    checks: _ProgressChecks = dataclass_field(default_factory=_ProgressChecks)
    groups: tuple[TerminalReviewSource, ...] = ()

    def assert_current(self) -> None:
        self.checks.assert_current()
        try:
            for group in self.groups:
                group.assert_controls()
        except (BulkGenerationError, OSError) as error:
            raise TerminalConflictReviewError(
                f"Terminal conflict authority changed: {error}"
            ) from error


def _approved_decisions(
    review: TerminalConflictReviewDocument,
    completed: set[str],
    approved: set[tuple[str, str]],
) -> list[tuple[str, str]]:
    pending = []
    for case in review["cases"]:
        if case["case_id"] in completed:
            continue
        choices = [
            candidate["candidate_id"]
            for candidate in case["candidates"]
            if candidate["authority"] == "approved"
            and any(
                (source["workspace_id"], case["queue_id"]) in approved
                for source in candidate["source_authorities"]
            )
        ]
        if len(choices) > 1:
            raise TerminalConflictReviewError(
                f"Multiple cohort-approved candidates exist: {case['queue_id']}"
            )
        if choices:
            pending.append((case["case_id"], choices[0]))
    return pending


def _has_exact_cohort_approval(queue_id: str, item: JsonDocument) -> bool:
    # review_items already bound this row and recording to the candidate.
    if item.get("status") != "approved" or item.get("review_status") != "approved":
        return False
    cohort = item.get("cohort_review")
    if not isinstance(cohort, dict) or cohort.get("decision") not in {
        "accepted",
        "split",
    }:
        return False
    samples = cohort.get("reviewed_samples")
    assessments = cohort.get("sample_assessments")
    if (
        not isinstance(samples, list)
        or not any(
            sample.get("queue_id") == queue_id
            and sample.get("audio_sha256") == item["file_sha256"]
            for sample in samples
            if isinstance(sample, dict)
        )
        or not isinstance(assessments, list)
        or not any(
            assessment.get("queue_id") == queue_id
            and assessment.get("assessment")
            in (
                {"heard", "acceptable"}
                if cohort["decision"] == "accepted"
                else {"acceptable"}
            )
            for assessment in assessments
            if isinstance(assessment, dict)
        )
    ):
        return False
    if cohort["decision"] == "split":
        statuses = cohort.get("item_review_statuses")
        if not isinstance(statuses, list) or not any(
            status.get("queue_id") == queue_id
            and status.get("review_status") == "approved"
            for status in statuses
            if isinstance(status, dict)
        ):
            return False
    return True


def validate_terminal_conflict_review_progress_document(
    progress: object, review: TerminalConflictReviewDocument
) -> TerminalConflictReviewProgress:
    """Return validated mutable decisions for an already validated review."""
    return _validate_progress(progress, review)


def assert_terminal_conflict_progress_carry_forward(
    progress: TerminalConflictReviewProgress, review: TerminalConflictReviewDocument
) -> None:
    """Recheck an optional predecessor decision ledger and its authorities."""
    try:
        _assert_progress_carry_forward(progress, review)
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error


def assert_terminal_conflict_review_source_authorities(
    review: TerminalConflictReviewDocument,
) -> None:
    """Require every source state, queue, item and WAV to match the review."""
    _assert_source_authorities(review)


def load_review_reconciliation(
    review: TerminalConflictReviewDocument,
) -> tuple[AuthoritySnapshot, dict[str, JsonDocument]]:
    try:
        report_snapshot = capture_authority_file(
            review["source_reconciliation"], "source reconciliation"
        )
        report = validate_authoring_reconciliation_document(
            report_snapshot.json_document("authoring reconciliation")
        )
    except (AuthoringAuthorityError, AuthoringReconciliationSchemaError) as error:
        raise TerminalConflictReviewError(str(error)) from error
    if (
        report_snapshot.sha256 != review["source_reconciliation_sha256"]
        or report["report_id"] != review["source_report_id"]
    ):
        raise TerminalConflictReviewError(
            "Source reconciliation changed after conflict review publication"
        )
    workspace_records = {
        _text(value.get("workspace_id"), "Workspace ID"): value
        for value in _objects(report.get("workspaces"), "reconciliation workspaces")
    }
    return report_snapshot, workspace_records


@dataclass(frozen=True)
class TerminalReviewSource:
    """All candidates attributed to one state and queue in a reconciliation."""

    directory: Path
    state_sha256: str
    queue_sha256: str
    authorities: dict[str, ReviewAuthority]

    @property
    def state_path(self) -> Path:
        return self.directory / "generated-audio/generation-state.sqlite3"

    @property
    def queue_path(self) -> Path:
        return self.directory / "queue.jsonl"

    def assert_paths(self) -> None:
        if (
            self.state_path.resolve() != self.state_path
            or self.queue_path.resolve() != self.queue_path
        ):
            raise TerminalConflictReviewError("Terminal conflict source paths changed")

    def assert_controls(self) -> None:
        self.assert_paths()
        if (
            generation_state_sha256(self.state_path) != self.state_sha256
            or sha256_file(self.queue_path) != self.queue_sha256
        ):
            raise TerminalConflictReviewError(
                "Terminal conflict authority changed during review"
            )

    def review_items(
        self,
        *,
        checked_state: tuple[JsonDocument, str] | None = None,
        checked_queue_sha256: str | None = None,
    ) -> StateItems:
        """Check each item identity once. The caller must still check its WAV."""
        if checked_state is None:
            state, digest, _ = generation_state_snapshot(
                self.state_path, selected_queue_ids=frozenset(self.authorities)
            )
        else:
            state, digest = checked_state
        if checked_queue_sha256 is None:
            checked_queue_sha256 = sha256_file(self.queue_path)
        if (
            digest != self.state_sha256
            or checked_queue_sha256 != self.queue_sha256
            or state.get("queue_sha256") != self.queue_sha256
        ):
            raise TerminalConflictReviewError("Terminal conflict authority changed")
        items = generation_state_items(state)
        rows = {}
        for queue_id, authority in self.authorities.items():
            row = review_snapshot_item(items, queue_id, authority)
            if row.get("file_sha256") != authority.audio_sha256:
                raise TerminalConflictReviewError(
                    f"Terminal conflict authority changed: {queue_id}"
                )
            rows[queue_id] = row
        return rows

    def audit_recordings(
        self,
        rows: StateItems,
        destinations: dict[str, StagedWavs],
        *,
        checks: _ProgressChecks | None = None,
    ) -> list[tuple[Path, str]]:
        """Verify both alternatives, copying only the selected source recordings."""
        owners: dict[Path, list[str]] = {}
        for queue_id, row in rows.items():
            relative = safe_relative_path(
                row.get("path"),
                "Terminal conflict source WAV",
                error_type=TerminalConflictReviewError,
            )
            owners.setdefault(relative, []).append(queue_id)
        snapshots = []
        for relative, queue_ids in owners.items():
            path = contained_regular_file(
                self.state_path.parent,
                relative,
                "Terminal conflict source WAV",
                error_type=TerminalConflictReviewError,
            )
            capture = (
                checks.capture_recording(path)
                if checks is not None
                else capture_authority_file(path, "terminal conflict source WAV")
            )
            for queue_id in queue_ids:
                if capture.sha256 != self.authorities[queue_id].audio_sha256:
                    raise TerminalConflictReviewError(
                        f"Terminal conflict authority changed: {queue_id}"
                    )
                if queue_id in destinations:
                    destinations[queue_id].write_verified(
                        queue_id,
                        relative,
                        capture.payload,
                        capture.sha256,
                        label="Terminal conflict WAV",
                    )
            snapshots.append((path, capture.sha256))
        return snapshots


def terminal_review_sources(
    review: TerminalConflictReviewDocument,
    workspace_records: dict[str, JsonDocument],
) -> dict[str, TerminalReviewSource]:
    """Bind all choices, including rejected and unselected ones, to their report."""
    groups: dict[str, TerminalReviewSource] = {}
    for case in review["cases"]:
        queue_id = case["queue_id"]
        for candidate in case["candidates"]:
            for source in candidate["source_authorities"]:
                workspace_id = source["workspace_id"]
                group = groups.get(workspace_id)
                if group is None:
                    record = workspace_records.get(workspace_id)
                    if record is None:
                        raise TerminalConflictReviewError(
                            "Terminal conflict workspace disappeared from reconciliation"
                        )
                    group = TerminalReviewSource(
                        Path(
                            _text(record.get("workspace"), "Workspace path")
                        ).resolve(),
                        _sha256(record["state_sha256"], "Workspace state digest"),
                        _sha256(record["queue_sha256"], "Workspace queue digest"),
                        {},
                    )
                    group.assert_paths()
                    groups[workspace_id] = group
                if (
                    Path(source["state"]) != group.state_path
                    or Path(source["queue"]) != group.queue_path
                ):
                    raise TerminalConflictReviewError(
                        f"Terminal conflict source paths changed: {workspace_id}"
                    )
                authority = ReviewAuthority(**source["review_authority"])
                if (
                    authority.state_sha256 != group.state_sha256
                    or authority.queue_sha256 != group.queue_sha256
                    or authority.audio_sha256 != candidate["audio_sha256"]
                    or queue_id in group.authorities
                ):
                    raise TerminalConflictReviewError(
                        f"Terminal conflict reconciliation authority changed: {workspace_id}"
                    )
                group.authorities[queue_id] = authority
    return groups


def _assert_source_authorities(
    review: TerminalConflictReviewDocument,
    *,
    publication: _ReviewPublicationInput | None = None,
    cohort: _CohortSources | None = None,
) -> None:
    if publication is None:
        report_snapshot, workspace_records = load_review_reconciliation(review)
    else:
        # The staged review was compared with the projection of this report.
        report_snapshot, workspace_records = (
            publication.snapshot,
            publication.workspace_records,
        )
    groups = terminal_review_sources(review, workspace_records)
    if cohort is not None:
        cohort.groups = tuple(groups.values())
        cohort.checks.documents.append((report_snapshot, "source reconciliation"))
    try:
        for workspace_id, group in groups.items():
            rows = group.review_items()
            group.audit_recordings(
                rows, {}, checks=cohort.checks if cohort is not None else None
            )
            if cohort is not None:
                cohort.approved.update(
                    (workspace_id, queue_id)
                    for queue_id, item in rows.items()
                    if _has_exact_cohort_approval(queue_id, item)
                )
        # A writer may have committed while a different recording was read.
        for group in groups.values():
            group.assert_controls()
    except (AuthoringAuthorityError, BulkGenerationError, OSError) as error:
        raise TerminalConflictReviewError(
            f"Terminal conflict authority changed: {error}"
        ) from error
    try:
        assert_authority_snapshot(report_snapshot, "source reconciliation")
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error


def _objects(value: object, label: str) -> list[JsonDocument]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TerminalConflictReviewError(f"{label.capitalize()} are malformed")
    return [item for item in value if isinstance(item, dict)]


def _progress_document(
    progress: object, review: TerminalConflictReviewDocument
) -> tuple[TerminalConflictReviewProgress, int]:
    value = copy.deepcopy(progress)
    version = value.get("schema_version") if isinstance(value, dict) else None
    required = {"schema", "schema_version", "review_id", "updated_at", "decisions"}
    if version == TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION:
        required.add("carry_forward")
    if (
        not _is_progress_document(value)
        or value.get("schema") != TERMINAL_CONFLICT_PROGRESS_SCHEMA
        or type(version) is not int
        or version not in SUPPORTED_TERMINAL_CONFLICT_PROGRESS_VERSIONS
        or value.get("review_id") != review["review_id"]
        or set(value) != required
    ):
        raise TerminalConflictReviewError("Terminal conflict progress is invalid")
    _aware_timestamp(value["updated_at"], "Terminal conflict progress timestamp")
    return value, version


def _validate_progress_decisions(
    value: TerminalConflictReviewProgress, review: TerminalConflictReviewDocument
) -> set[str]:
    cases = {item["case_id"]: item for item in review["cases"]}
    decisions: object = value["decisions"]
    if not isinstance(decisions, list):
        raise TerminalConflictReviewError("Terminal conflict decisions are invalid")
    seen: set[str] = set()
    for decision in decisions:
        if not _is_progress_decision(decision) or set(decision) != {
            "case_id",
            "decision",
            "reviewed_at",
        }:
            raise TerminalConflictReviewError("Terminal conflict decision is malformed")
        case_id = decision["case_id"]
        if not isinstance(case_id, str) or case_id in seen or case_id not in cases:
            raise TerminalConflictReviewError(
                "Terminal conflict decision is duplicated"
            )
        seen.add(case_id)
        allowed = {item["candidate_id"] for item in cases[case_id]["candidates"]}
        allowed.add(NEITHER_ACCEPTABLE)
        if (
            not isinstance(decision["decision"], str)
            or decision["decision"] not in allowed
        ):
            raise TerminalConflictReviewError("Terminal conflict winner is invalid")
        _aware_timestamp(
            decision["reviewed_at"], "Terminal conflict decision timestamp"
        )
    if decisions != sorted(decisions, key=lambda item: item["case_id"]):
        raise TerminalConflictReviewError("Terminal conflict decisions are not sorted")
    return seen


def _validate_progress_carry(
    value: TerminalConflictReviewProgress, version: int, seen: set[str]
) -> None:
    if version != TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION:
        return
    carry: object = value["carry_forward"]
    if not isinstance(carry, dict) or set(carry) != {
        "source_review",
        "source_review_sha256",
        "source_progress",
        "source_progress_sha256",
        "source_review_id",
        "case_ids",
    }:
        raise TerminalConflictReviewError(
            "Terminal conflict carry-forward ledger is malformed"
        )
    for field in ("source_review", "source_progress"):
        path = carry.get(field)
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise TerminalConflictReviewError(
                "Terminal conflict carry-forward path is invalid"
            )
    for field in ("source_review_sha256", "source_progress_sha256"):
        _sha256(carry.get(field), f"Terminal conflict carry-forward {field}")
    _sha256(carry.get("source_review_id"), "Terminal conflict source review ID")
    case_ids = carry.get("case_ids")
    if (
        not isinstance(case_ids, list)
        or not case_ids
        or any(not isinstance(case_id, str) or not case_id for case_id in case_ids)
        or case_ids != sorted(set(case_ids))
        or not set(case_ids).issubset(seen)
    ):
        raise TerminalConflictReviewError(
            "Terminal conflict carried case identities are invalid"
        )


def _validate_progress(
    progress: object, review: TerminalConflictReviewDocument
) -> TerminalConflictReviewProgress:
    value, version = _progress_document(progress, review)
    seen = _validate_progress_decisions(value, review)
    _validate_progress_carry(value, version, seen)
    return value


def _assert_progress_carry_forward(
    progress: TerminalConflictReviewProgress,
    review: TerminalConflictReviewDocument,
    seen: set[tuple[str, str]] | None = None,
    *,
    checks: _ProgressChecks | None = None,
) -> None:
    if progress.get("schema_version") != TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION:
        return
    carry = progress["carry_forward"]
    source_review_path = _text(
        carry["source_review"], "Terminal conflict carry-forward source review"
    )
    source_progress_path = _text(
        carry["source_progress"], "Terminal conflict carry-forward source progress"
    )
    key = (source_review_path, source_progress_path)
    observed = set() if seen is None else set(seen)
    if key in observed:
        raise TerminalConflictReviewError(
            "Terminal conflict carry-forward ledger contains a cycle"
        )
    observed.add(key)
    try:
        review_snapshot = capture_authority_file(
            source_review_path, "carried terminal conflict review"
        )
        progress_snapshot = capture_authority_file(
            source_progress_path, "carried terminal conflict progress"
        )
        if review_snapshot.sha256 != _sha256(
            carry["source_review_sha256"], "Carried review SHA-256"
        ) or progress_snapshot.sha256 != _sha256(
            carry["source_progress_sha256"], "Carried progress SHA-256"
        ):
            raise TerminalConflictReviewError(
                "Carried terminal conflict authority changed"
            )
        source_review = _validate_review_with_audio(
            review_snapshot.json_document("carried terminal conflict review"),
            review_snapshot.path.parent,
            checks=checks,
        )
        source_progress = _validate_progress(
            progress_snapshot.json_document("carried terminal conflict progress"),
            source_review,
        )
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    if source_review["review_id"] != _sha256(
        carry["source_review_id"], "Terminal conflict source review ID"
    ):
        raise TerminalConflictReviewError(
            "Carried terminal conflict review identity changed"
        )
    source_cases = {case["case_id"]: case for case in source_review["cases"]}
    target_cases = {case["case_id"]: case for case in review["cases"]}
    source_decisions = {
        decision["case_id"]: decision for decision in source_progress["decisions"]
    }
    target_decisions = {
        decision["case_id"]: decision for decision in progress["decisions"]
    }
    for case_id in _text_list(carry["case_ids"], "Terminal conflict carried case IDs"):
        source_case = source_cases.get(case_id)
        target_case = target_cases.get(case_id)
        if (
            source_case is None
            or target_case is None
            or [candidate["candidate_id"] for candidate in source_case["candidates"]]
            != [candidate["candidate_id"] for candidate in target_case["candidates"]]
            or source_decisions.get(case_id) != target_decisions.get(case_id)
        ):
            raise TerminalConflictReviewError(
                "Carried terminal conflict decision identity changed"
            )
    _assert_progress_carry_forward(
        source_progress, source_review, observed, checks=checks
    )
    if checks is not None:
        checks.documents.extend(
            (
                (review_snapshot, "carried terminal conflict review"),
                (progress_snapshot, "carried terminal conflict progress"),
            )
        )
        return
    assert_authority_snapshot(review_snapshot, "carried terminal conflict review")
    assert_authority_snapshot(progress_snapshot, "carried terminal conflict progress")


def _review_directory(directory: str | Path) -> Path:
    argument = Path(directory).expanduser()
    if argument.is_symlink():
        raise TerminalConflictReviewError(
            "Terminal conflict review directory must not be a symlink"
        )
    try:
        resolved = argument.resolve()
    except OSError as error:
        raise TerminalConflictReviewError(
            f"Unable to resolve terminal conflict review directory: {error}"
        ) from error
    if not resolved.is_dir():
        raise TerminalConflictReviewError(
            f"Terminal conflict review directory is unavailable: {resolved}"
        )
    return resolved


def _new_progress_lease() -> _ProgressLease:
    return {
        "schema": PROGRESS_LEASE_SCHEMA,
        "schema_version": PROGRESS_LEASE_VERSION,
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "process_started_at": process_started_at(os.getpid()),
        "lease_id": uuid.uuid4().hex,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }


def _is_stored_progress_lease(value: object) -> TypeGuard[_StoredProgressLease]:
    return (
        isinstance(value, dict)
        and value.get("schema") == PROGRESS_LEASE_SCHEMA
        and has_schema_version(value, PROGRESS_LEASE_VERSION)
        and is_process_id(value.get("pid"))
        and isinstance(value.get("hostname"), str)
        and bool(value["hostname"])
        and isinstance(value.get("lease_id"), str)
        and bool(value["lease_id"])
    )


def _stored_progress_lease(path: Path) -> tuple[bytes, _StoredProgressLease]:
    try:
        payload = read_regular_bytes(path)
        existing = decode_json(payload.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TerminalConflictReviewError(
            "Unrecognized terminal conflict progress lock blocks review"
        ) from error
    if not _is_stored_progress_lease(existing):
        raise TerminalConflictReviewError(
            "Unrecognized terminal conflict progress lock blocks review"
        )
    return payload, existing


def _stored_lease_is_live(existing: _StoredProgressLease) -> bool:
    if existing["hostname"] != socket.gethostname():
        raise TerminalConflictReviewError(
            "Another terminal conflict decision is being saved"
        )
    if not process_is_alive(existing["pid"]):
        return False
    recorded_start = existing.get("process_started_at")
    actual_start = process_started_at(existing["pid"])
    if recorded_start is None or actual_start is None:
        raise TerminalConflictReviewError(
            "Another terminal conflict decision is being saved"
        )
    return recorded_start == actual_start


def _recover_stale_progress_lock(directory: Path, path: Path) -> None:
    existing_payload, existing = _stored_progress_lease(path)
    if _stored_lease_is_live(existing):
        raise TerminalConflictReviewError(
            "Another terminal conflict decision is being saved"
        )
    interrupted = directory / (".progress.lock.interrupted-" + uuid.uuid4().hex)
    if read_regular_bytes(path) != existing_payload:
        raise TerminalConflictReviewError(
            "Terminal conflict progress lock changed during recovery"
        )
    try:
        path.rename(interrupted)
    except OSError as error:
        raise TerminalConflictReviewError(
            "Unable to recover an interrupted terminal conflict save"
        ) from error


def _remove_progress_lock(path: Path, guard_path: Path, lease: _ProgressLease) -> None:
    try:
        with exclusive_advisory_lock(guard_path, blocking=True):
            if decode_json(read_regular_text(path, encoding="utf-8")) == lease:
                path.unlink()
    except OSError, UnicodeError, json.JSONDecodeError, AdvisoryLockBusyError:
        return


@contextmanager
def _progress_lock(directory: Path) -> Iterator[None]:
    path = directory / ".progress.lock"
    guard_path = directory / ".progress.lock.guard"
    lease = _new_progress_lease()
    try:
        with exclusive_advisory_lock(guard_path):
            if path.exists():
                _recover_stale_progress_lock(directory, path)
            try:
                write_json_document_no_replace(
                    path,
                    lease,
                    "terminal conflict progress lock",
                    error_type=TerminalConflictReviewError,
                )
            except TerminalConflictReviewError as error:
                if isinstance(error.__cause__, FileExistsError):
                    raise TerminalConflictReviewError(
                        "Another terminal conflict decision is being saved"
                    ) from error
                raise
    except AdvisoryLockBusyError as error:
        raise TerminalConflictReviewError(
            "Another terminal conflict decision is being saved"
        ) from error
    try:
        yield
    except AuthoringAuthorityError as error:
        raise TerminalConflictReviewError(str(error)) from error
    finally:
        _remove_progress_lock(path, guard_path, lease)


__all__ = [
    "NEITHER_ACCEPTABLE",
    "TERMINAL_CONFLICT_PROGRESS_SCHEMA",
    "TERMINAL_CONFLICT_PROGRESS_VERSION",
    "TERMINAL_CONFLICT_PROGRESS_CARRY_VERSION",
    "SUPPORTED_TERMINAL_CONFLICT_PROGRESS_VERSIONS",
    "TERMINAL_CONFLICT_REVIEW_SCHEMA",
    "TERMINAL_CONFLICT_REVIEW_VERSION",
    "TerminalConflictReview",
    "TerminalConflictReviewError",
    "TerminalConflictReviewSession",
    "TerminalReviewSource",
    "assert_terminal_conflict_progress_carry_forward",
    "assert_terminal_conflict_review_source_authorities",
    "carry_approved_cohort_terminal_conflict_decisions",
    "carry_terminal_conflict_decisions",
    "load_review_reconciliation",
    "load_terminal_conflict_review",
    "load_terminal_conflict_candidate_audio",
    "load_terminal_conflict_review_document",
    "load_terminal_conflict_review_progress",
    "load_terminal_conflict_review_session",
    "publish_terminal_conflict_review",
    "record_terminal_conflict_decision",
    "terminal_review_sources",
    "validate_terminal_conflict_review_document",
    "validate_terminal_conflict_review_progress_document",
]
