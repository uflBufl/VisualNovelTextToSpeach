"""Checksum-bound blinded reference audit for speech-quality failures."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias, TypedDict

from durable_file import atomic_write_json
from vntts_artifacts import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
    VoiceGenerationQueueItem,
)
from vntts_artifacts.voice_manifest import (
    VoiceManifestEntry,
    VoiceManifestError,
    normalize_character_name,
)

from vntts.advisory_lock import (
    AdvisoryLockBusyError,
    exclusive_advisory_lock,
)
from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.generation_failures import (
    generation_queue_repair_plan,
    normalized_failure_record,
)
from vntts.authoring.generation_state import (
    BulkGenerationError,
    decode_generation_state_snapshot,
    generation_state_snapshot,
)
from vntts.authoring.private_files import private_file_is_restricted
from vntts.authoring.publication import publication_errors
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    load_workspace_authority,
)
from vntts.authoring.workspace_foundation import contained_regular_file
from vntts.directory_publication import rename_directory_no_replace, staged_directory
from vntts.document_identity import file_sha256, is_lowercase_sha256
from vntts.generation_database import snapshot_file
from vntts.json_types import decode_json, has_schema_version, is_json_object
from vntts.path_safety import (
    copy_regular_file,
    no_replace_destination,
    read_regular_bytes,
    read_regular_text,
)
from vntts.reference_quality import ReferenceQualityReport, analyze_reference_bytes
from vntts.voices import load_voice_manifest

JsonDocument: TypeAlias = dict[str, object]


class _AuditCase(TypedDict):
    queue_id: str
    text: str


class _AuditCandidate(TypedDict):
    candidate_id: str
    audio: str
    sha256: str


class _AuditGroup(TypedDict):
    group_id: str
    synthesis_voice_character: str
    cases: list[_AuditCase]
    candidates: list[_AuditCandidate]
    decision_options: list[str]


class _AuditIdentity(TypedDict):
    synthesis_voice_character: str
    control_character: str
    speaker: str
    references: list[Path]
    synthesis_provenance_sha256: object


class _AuditCaseDraft(TypedDict):
    queue_id: str
    line_id: str
    text: str
    text_sha256: str
    speaker: str | None
    failure_sha256: str
    failure: JsonDocument


class _GeneratedGroup(TypedDict):
    group_id: str
    identity: _AuditIdentity
    cases: list[_AuditCaseDraft]


class _ReferenceCandidate(TypedDict):
    source: Path
    source_reference: Path
    sha256: str
    analysis: ReferenceQualityReport | None
    analysis_error: str | None


@dataclass(frozen=True)
class _AuditPublicationSource:
    directory: Path
    configuration: JsonDocument
    queue_path: Path
    state_path: Path
    manifest_path: Path
    snapshots: dict[str, bytes]
    queue: VoiceGenerationQueue
    queue_sha256: str
    voices: Sequence[VoiceManifestEntry]
    plan_records: list[JsonDocument]


@dataclass(frozen=True)
class _StagedAuditGroups:
    public_groups: list[JsonDocument]
    private_groups: list[JsonDocument]
    source_files: list[tuple[Path, str]]
    blinded_trial_count: int


def _document(value: object, message: str) -> JsonDocument:
    if not is_json_object(value):
        raise FailureReferenceAuditError(message)
    return {key: item for key, item in value.items()}


def _documents(value: object, message: str) -> list[JsonDocument]:
    if not isinstance(value, list):
        raise FailureReferenceAuditError(message)
    return [_document(item, message) for item in value]


def _text(value: object, message: str) -> str:
    if not isinstance(value, str):
        raise FailureReferenceAuditError(message)
    return value


def _text_list(value: object, message: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise FailureReferenceAuditError(message)
    return list(value)


def _audit_groups(value: object) -> list[_AuditGroup]:
    groups: list[_AuditGroup] = []
    for raw_group in _documents(value, "Reference audit group is malformed"):
        cases: list[_AuditCase] = [
            _AuditCase(
                queue_id=_text(
                    case.get("queue_id"), "Reference audit group is malformed"
                ),
                text=_text(case.get("text"), "Reference audit group is malformed"),
            )
            for case in _documents(
                raw_group.get("cases"), "Reference audit group is malformed"
            )
        ]
        candidates: list[_AuditCandidate] = [
            _AuditCandidate(
                candidate_id=_text(
                    candidate.get("candidate_id"),
                    "Reference audit candidates are malformed",
                ),
                audio=_text(
                    candidate.get("audio"), "Reference audit candidates are malformed"
                ),
                sha256=_text(
                    candidate.get("sha256"), "Reference audit candidates are malformed"
                ),
            )
            for candidate in _documents(
                raw_group.get("candidates"), "Reference audit candidates are malformed"
            )
        ]
        options = raw_group.get("decision_options")
        if not isinstance(options, list) or not all(
            isinstance(option, str) for option in options
        ):
            raise FailureReferenceAuditError("Reference audit candidates are malformed")
        groups.append(
            {
                "group_id": _text(
                    raw_group.get("group_id"), "Reference audit group is malformed"
                ),
                "synthesis_voice_character": _text(
                    raw_group.get("synthesis_voice_character"),
                    "Reference audit group is malformed",
                ),
                "cases": cases,
                "candidates": candidates,
                "decision_options": options,
            }
        )
    return groups


FAILURE_REFERENCE_AUDIT_SCHEMA = "vntts.authoring-failure-reference-audit"
FAILURE_REFERENCE_AUDIT_KEY_SCHEMA = "vntts.authoring-failure-reference-audit-key"
FAILURE_REFERENCE_AUDIT_VERSION = 2
FAILURE_REFERENCE_DECISIONS_SCHEMA = "vntts.authoring-failure-reference-decisions"
FAILURE_REFERENCE_DECISIONS_VERSION = 4
_LEGACY_FAILURE_REFERENCE_DECISIONS_VERSIONS = frozenset({2, 3})
_SELECTION_AUTHORITY_DECISION_VERSIONS = frozenset({3, 4})


class FailureReferenceAuditError(RuntimeError):
    """Reference audit authority is unsafe or has changed."""


def _audit_document_sha256(document: object) -> str:
    try:
        return canonical_document_sha256(document)
    except (TypeError, ValueError) as error:
        raise FailureReferenceAuditError(
            f"Reference audit document cannot be canonically hashed: {error}"
        ) from error


@dataclass(frozen=True)
class FailureReferenceAudit:
    directory: Path
    audit_id: str
    case_count: int
    group_count: int
    blinded_trial_count: int

    def to_dict(self) -> JsonDocument:
        return {
            "directory": str(self.directory),
            "audit": str(self.directory / "audit.json"),
            "audit_id": self.audit_id,
            "case_count": self.case_count,
            "group_count": self.group_count,
            "blinded_trial_count": self.blinded_trial_count,
        }


@dataclass(frozen=True)
class FailureReferenceAudio:
    group_id: str
    candidate_id: str
    path: Path
    sha256: str
    payload: bytes


@publication_errors(FailureReferenceAuditError)
def publish_failure_reference_audit(
    workspace_directory: str | Path,
    output_directory: str | Path,
    *,
    seed: int = 0,
    queue_ids: Sequence[str] | None = None,
) -> FailureReferenceAudit:
    """Publish one immutable task over every exact reference-comparison failure."""
    workspace = Path(workspace_directory).expanduser().resolve()
    output = no_replace_destination(output_directory)
    if output.exists() or output.is_symlink():
        raise FailureReferenceAuditError(f"Reference audit output exists: {output}")
    source = _load_audit_publication_source(workspace)
    selected = _select_audit_failure_records(source.plan_records, queue_ids)
    grouped = _group_audit_cases(source, selected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with staged_directory(output.parent, prefix=f".{output.name}.staging-") as staging:
        staged = _stage_audit_groups(staging, source.manifest_path, grouped, seed)
        audit_id = _write_staged_audit(source, staging, selected, staged)
        _assert_audit_publication_sources_unchanged(source, staged.source_files)
        rename_directory_no_replace(staging, output)
        return FailureReferenceAudit(
            output,
            audit_id,
            len(selected),
            len(staged.public_groups),
            staged.blinded_trial_count,
        )


def _load_audit_publication_source(workspace: Path) -> _AuditPublicationSource:
    try:
        directory, configuration, _workspace_sha256 = load_workspace_authority(
            workspace
        )
    except AuthoringWorkbenchError as error:
        raise FailureReferenceAuditError(str(error)) from error
    queue_path = directory / _text(
        configuration.get("queue"), "Workspace queue path is invalid"
    )
    state_path = (
        directory
        / _text(configuration.get("output"), "Workspace output path is invalid")
        / "generation-state.sqlite3"
    )
    voice_manifest = _document(
        configuration.get("voice_manifest"), "Workspace voice manifest is invalid"
    )
    manifest_path = directory / _text(
        voice_manifest.get("path"), "Workspace voice manifest path is invalid"
    )
    snapshots = {}
    for label, path in (
        ("workspace", directory / "workspace.json"),
        ("queue", queue_path),
        ("state", state_path),
        ("voice_manifest", manifest_path),
    ):
        snapshots[label] = (
            _read_state_bytes(path) if label == "state" else read_regular_bytes(path)
        )
    try:
        queue = VoiceGenerationQueue.from_bytes(queue_path, snapshots["queue"])
        _manifest, voices = load_voice_manifest(manifest_path, allow_legacy=False)
    except (VoiceGenerationQueueError, VoiceManifestError) as error:
        raise FailureReferenceAuditError(str(error)) from error
    queue_sha256 = hashlib.sha256(snapshots["queue"]).hexdigest()
    plan = generation_queue_repair_plan(state_path, queue, queue_sha256)
    plan_records = _documents(
        plan.get("records"), "Failure repair plan records are invalid"
    )
    return _AuditPublicationSource(
        directory,
        configuration,
        queue_path,
        state_path,
        manifest_path,
        snapshots,
        queue,
        queue_sha256,
        voices,
        plan_records,
    )


def _select_audit_failure_records(
    plan_records: list[JsonDocument], queue_ids: Sequence[str] | None
) -> list[JsonDocument]:
    records_by_id = {
        _text(record.get("queue_id"), "Failure repair queue ID is invalid"): record
        for record in plan_records
    }
    if queue_ids is None:
        selected = [
            record
            for record in plan_records
            if record.get("action") == "reference_comparison"
        ]
    else:
        requested = tuple(queue_ids)
        if (
            not requested
            or any(not isinstance(value, str) or not value for value in requested)
            or len(set(requested)) != len(requested)
        ):
            raise FailureReferenceAuditError(
                "Explicit reference audit queue IDs must be unique non-empty text"
            )
        missing = sorted(set(requested) - set(records_by_id))
        if missing:
            raise FailureReferenceAuditError(
                "Explicit reference audit items are not current failures: "
                + ", ".join(missing)
            )
        selected = [records_by_id[queue_id] for queue_id in requested]
    if not selected:
        raise FailureReferenceAuditError(
            "Workspace has no reference-comparison failures"
        )
    return selected


def _group_audit_cases(
    source: _AuditPublicationSource, selected: list[JsonDocument]
) -> dict[str, _GeneratedGroup]:
    queue_by_id = {item.queue_id: item for item in source.queue.items}
    state = _document(
        decode_generation_state_snapshot(source.snapshots["state"]),
        "Generation state is invalid",
    )
    state_items = _document(state.get("items"), "Generation state items are invalid")
    grouped: dict[str, _GeneratedGroup] = {}
    for record in selected:
        _add_audit_case(
            grouped,
            source.configuration,
            source.voices,
            record,
            state_items,
            queue_by_id,
        )
    return grouped


def _add_audit_case(
    grouped: dict[str, _GeneratedGroup],
    configuration: JsonDocument,
    voices: Sequence[VoiceManifestEntry],
    record: JsonDocument,
    state_items: JsonDocument,
    queue_by_id: dict[str, VoiceGenerationQueueItem],
) -> None:
    queue_id = _text(record.get("queue_id"), "Failure repair queue ID is invalid")
    result = state_items.get(queue_id)
    item = queue_by_id.get(queue_id)
    if not isinstance(result, dict) or item is None:
        raise FailureReferenceAuditError(
            f"Reference audit item disappeared: {queue_id}"
        )
    synthesis_voice_character = _text(
        record.get("synthesis_voice_character"),
        "Failure repair voice character is invalid",
    )
    control_character = (
        _text(
            configuration.get("narrator_character"),
            "Workspace narrator character is invalid",
        )
        if synthesis_voice_character == "Narrator"
        else synthesis_voice_character
    )
    entry = _resolve_voice(voices, control_character)
    identity: _AuditIdentity = {
        "synthesis_voice_character": synthesis_voice_character,
        "control_character": entry.character,
        "speaker": entry.speaker,
        "references": list(entry.references),
        "synthesis_provenance_sha256": result.get("synthesis_provenance_sha256"),
    }
    group_id = _audit_document_sha256(identity)
    group = grouped.get(group_id)
    if group is None:
        group = _GeneratedGroup(group_id=group_id, identity=identity, cases=[])
        grouped[group_id] = group
    group["cases"].append(
        {
            "queue_id": queue_id,
            "line_id": item.line_id,
            "text": item.text,
            "text_sha256": item.text_sha256,
            "speaker": item.speaker,
            "failure_sha256": _audit_document_sha256(result),
            "failure": normalized_failure_record(result, text=item.text),
        }
    )


def _stage_audit_groups(
    staging: Path,
    manifest_path: Path,
    grouped: dict[str, _GeneratedGroup],
    seed: int,
) -> _StagedAuditGroups:
    public_groups: list[JsonDocument] = []
    private_groups: list[JsonDocument] = []
    source_files: list[tuple[Path, str]] = []
    blinded_trial_count = 0
    for group_id, group in sorted(grouped.items()):
        public, private, sources, trial_count = _stage_audit_group(
            staging, manifest_path, group_id, group, seed
        )
        public_groups.append(public)
        private_groups.append(private)
        source_files.extend(sources)
        blinded_trial_count += trial_count
    return _StagedAuditGroups(
        public_groups, private_groups, source_files, blinded_trial_count
    )


def _stage_audit_group(
    staging: Path,
    manifest_path: Path,
    group_id: str,
    group: _GeneratedGroup,
    seed: int,
) -> tuple[JsonDocument, JsonDocument, list[tuple[Path, str]], int]:
    candidates, source_files = _reference_candidates(group, manifest_path)
    public_candidates, private_candidates = _copy_audit_candidates(
        staging, group_id, candidates, seed
    )
    cases = sorted(group["cases"], key=lambda value: value["queue_id"])
    public: JsonDocument = {
        "group_id": group_id,
        "synthesis_voice_character": group["identity"]["synthesis_voice_character"],
        "case_count": len(cases),
        "cases": cases,
        "candidate_count": len(public_candidates),
        "candidates": public_candidates,
        "decision_options": [
            *(value["candidate_id"] for value in public_candidates),
            "neither_acceptable",
        ],
    }
    private: JsonDocument = {
        "group_id": group_id,
        "control_character": group["identity"]["control_character"],
        "speaker": group["identity"]["speaker"],
        "candidates": private_candidates,
    }
    return public, private, source_files, len(candidates) * (len(candidates) - 1) // 2


def _reference_candidates(
    group: _GeneratedGroup, manifest_path: Path
) -> tuple[list[_ReferenceCandidate], list[tuple[Path, str]]]:
    candidates: list[_ReferenceCandidate] = []
    source_files: list[tuple[Path, str]] = []
    for reference in group["identity"]["references"]:
        candidate = _reference_candidate(manifest_path, reference)
        source_files.append((candidate["source"], candidate["sha256"]))
        candidates.append(candidate)
    return candidates, source_files


def _reference_candidate(manifest_path: Path, reference: Path) -> _ReferenceCandidate:
    source = (manifest_path.parent / reference).resolve()
    try:
        source.relative_to(manifest_path.parent.resolve())
    except ValueError as error:
        raise FailureReferenceAuditError(
            f"Reference leaves the workspace manifest root: {reference}"
        ) from error
    if not source.is_file() or source.is_symlink():
        raise FailureReferenceAuditError(f"Reference is missing or unsafe: {reference}")
    payload = read_regular_bytes(source)
    analysis: ReferenceQualityReport | None
    try:
        analysis = analyze_reference_bytes(payload, path=source)
        digest = analysis["sha256"]
        analysis_error = None
    except ValueError as error:
        analysis = None
        digest = hashlib.sha256(payload).hexdigest()
        analysis_error = str(error)
    return {
        "source": source,
        "source_reference": reference,
        "sha256": digest,
        "analysis": analysis,
        "analysis_error": analysis_error,
    }


def _copy_audit_candidates(
    staging: Path, group_id: str, candidates: list[_ReferenceCandidate], seed: int
) -> tuple[list[JsonDocument], list[JsonDocument]]:
    order = list(range(len(candidates)))
    random.Random(f"{seed}:{group_id}").shuffle(order)
    public_candidates: list[JsonDocument] = []
    private_candidates: list[JsonDocument] = []
    for position, candidate_index in enumerate(order, start=1):
        candidate = candidates[candidate_index]
        relative = _copy_audit_candidate(staging, group_id, position, candidate)
        candidate_id = f"candidate-{position:02d}"
        public_candidates.append(
            {
                "candidate_id": candidate_id,
                "audio": relative.as_posix(),
                "sha256": candidate["sha256"],
                "analysis": candidate["analysis"],
                "analysis_error": candidate["analysis_error"],
            }
        )
        private_candidates.append(
            {
                "candidate_id": candidate_id,
                "source_reference": candidate["source_reference"],
                "source_sha256": candidate["sha256"],
            }
        )
    return public_candidates, private_candidates


def _copy_audit_candidate(
    staging: Path, group_id: str, position: int, candidate: _ReferenceCandidate
) -> Path:
    suffix = candidate["source"].suffix.lower() or ".audio"
    relative = Path("audio") / group_id / f"candidate-{position:02d}{suffix}"
    target = staging / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    copy_regular_file(candidate["source"], target, preserve_metadata=True)
    if file_sha256(target, error_type=OSError) != candidate["sha256"]:
        raise FailureReferenceAuditError("Copied reference checksum changed")
    return relative


def _write_staged_audit(
    source: _AuditPublicationSource,
    staging: Path,
    selected: list[JsonDocument],
    staged: _StagedAuditGroups,
) -> str:
    body = _audit_document(source, selected, staged)
    audit_id = _audit_document_sha256(body)
    document = {**body, "audit_id": audit_id}
    key = {
        "schema": FAILURE_REFERENCE_AUDIT_KEY_SCHEMA,
        "schema_version": FAILURE_REFERENCE_AUDIT_VERSION,
        "audit_id": audit_id,
        "groups": staged.private_groups,
    }
    (staging / "audit.json").write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    key_path = staging / ".blind-key.json"
    key_path.write_text(
        json.dumps(key, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    key_path.chmod(0o600)
    return audit_id


def _audit_document(
    source: _AuditPublicationSource,
    selected: list[JsonDocument],
    staged: _StagedAuditGroups,
) -> JsonDocument:
    return {
        "schema": FAILURE_REFERENCE_AUDIT_SCHEMA,
        "schema_version": FAILURE_REFERENCE_AUDIT_VERSION,
        "workspace": str(source.directory),
        "workspace_id": source.configuration["workspace_id"],
        "workspace_sha256": hashlib.sha256(source.snapshots["workspace"]).hexdigest(),
        "queue_sha256": source.queue_sha256,
        "state_sha256": hashlib.sha256(source.snapshots["state"]).hexdigest(),
        "voice_manifest_sha256": hashlib.sha256(
            source.snapshots["voice_manifest"]
        ).hexdigest(),
        "case_count": len(selected),
        "group_count": len(staged.public_groups),
        "blinded_trial_count": staged.blinded_trial_count,
        "blind_key_groups_sha256": _audit_document_sha256(staged.private_groups),
        "groups": staged.public_groups,
        "authority": (
            "A candidate decision audits exact reference bytes only. It does not "
            "approve a failed line or mutate a voice manifest. Neither acceptable "
            "must remain available."
        ),
    }


def _assert_audit_publication_sources_unchanged(
    source: _AuditPublicationSource, source_files: list[tuple[Path, str]]
) -> None:
    for label, path in (
        ("workspace", source.directory / "workspace.json"),
        ("queue", source.queue_path),
        ("state", source.state_path),
        ("voice_manifest", source.manifest_path),
    ):
        payload = (
            _read_state_bytes(path) if label == "state" else read_regular_bytes(path)
        )
        if payload != source.snapshots[label]:
            raise FailureReferenceAuditError(
                f"Reference audit {label} changed during publication"
            )
    for path, digest in source_files:
        if file_sha256(path, error_type=OSError) != digest:
            raise FailureReferenceAuditError(
                f"Reference changed during publication: {path}"
            )


def _read_state_bytes(path: Path) -> bytes:
    try:
        return snapshot_file(path)
    except (OSError, ValueError) as error:
        raise FailureReferenceAuditError(str(error)) from error


def load_failure_reference_audit(directory: str | Path) -> FailureReferenceAudit:
    """Validate one self-contained audit and its exact source authority."""
    return _load_validated_audit(directory)[0]


def _load_validated_audit(
    directory: str | Path,
) -> tuple[FailureReferenceAudit, JsonDocument]:
    directory, document, key = _read_failure_reference_audit(directory)
    claimed, groups, private_groups = _validate_audit_documents(document, key)
    private_by_group = _index_blind_key_groups(private_groups)
    _validate_audit_inventory(directory, document, groups, private_by_group)
    _validate_audit_source_authority(document, groups)
    case_count, group_count, blinded_trial_count = _validated_audit_counts(document)
    audit = FailureReferenceAudit(
        directory,
        claimed,
        case_count,
        group_count,
        blinded_trial_count,
    )
    return audit, document


def _read_json(path: Path, *, encoding: str | None = None) -> object:
    return decode_json(read_regular_text(path, encoding=encoding))


def _read_failure_reference_audit(
    directory: str | Path,
) -> tuple[Path, JsonDocument, JsonDocument]:
    resolved = Path(directory).expanduser().resolve()
    audit_path = resolved / "audit.json"
    key_path = resolved / ".blind-key.json"
    if not private_file_is_restricted(key_path):
        raise FailureReferenceAuditError("Reference audit blind key mode must be 0600")
    try:
        document: object = _read_json(audit_path, encoding="utf-8")
        key: object = _read_json(key_path, encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise FailureReferenceAuditError(str(error)) from error
    return (
        resolved,
        _document(document, "Reference audit document is malformed"),
        _document(key, "Reference audit blind key is malformed"),
    )


def _validate_audit_documents(
    document: JsonDocument, key: JsonDocument
) -> tuple[str, list[object], list[object]]:
    if (
        document.get("schema") != FAILURE_REFERENCE_AUDIT_SCHEMA
        or not has_schema_version(document, FAILURE_REFERENCE_AUDIT_VERSION)
        or key.get("schema") != FAILURE_REFERENCE_AUDIT_KEY_SCHEMA
        or not has_schema_version(key, FAILURE_REFERENCE_AUDIT_VERSION)
    ):
        raise FailureReferenceAuditError("Unsupported reference audit schema")
    claimed = document.get("audit_id")
    if (
        claimed
        != _audit_document_sha256(
            {name: value for name, value in document.items() if name != "audit_id"}
        )
        or key.get("audit_id") != claimed
    ):
        raise FailureReferenceAuditError("Reference audit identity changed")
    groups = document.get("groups")
    if not isinstance(groups, list) or document.get("group_count") != len(groups):
        raise FailureReferenceAuditError("Reference audit groups are malformed")
    private_groups = key.get("groups")
    if not isinstance(private_groups, list) or _audit_document_sha256(
        private_groups
    ) != document.get("blind_key_groups_sha256"):
        raise FailureReferenceAuditError("Reference audit blind key changed")
    return _text(claimed, "Reference audit identity changed"), groups, private_groups


def _index_blind_key_groups(private_groups: list[object]) -> dict[str, JsonDocument]:
    private_by_group: dict[str, JsonDocument] = {}
    for private_group in private_groups:
        if not isinstance(private_group, dict):
            raise FailureReferenceAuditError("Reference audit blind key is malformed")
        group_id = private_group.get("group_id")
        if not isinstance(group_id, str) or group_id in private_by_group:
            raise FailureReferenceAuditError("Reference audit blind key is malformed")
        private_by_group[group_id] = _document(
            private_group, "Reference audit blind key is malformed"
        )
    return private_by_group


def _validate_audit_inventory(
    directory: Path,
    document: JsonDocument,
    groups: list[object],
    private_by_group: dict[str, JsonDocument],
) -> None:
    cases = 0
    group_ids: set[str] = set()
    blinded_trial_count = 0
    for group in groups:
        group_id, case_count, trial_count = _validate_audit_group(
            directory, group, private_by_group, group_ids
        )
        group_ids.add(group_id)
        cases += case_count
        blinded_trial_count += trial_count
    if set(private_by_group) != group_ids:
        raise FailureReferenceAuditError("Reference audit blind key is malformed")
    if cases != document.get("case_count"):
        raise FailureReferenceAuditError("Reference audit case count changed")
    if blinded_trial_count != document.get("blinded_trial_count"):
        raise FailureReferenceAuditError("Reference audit trial count changed")


def _validated_audit_counts(document: JsonDocument) -> tuple[int, int, int]:
    case_count = document["case_count"]
    group_count = document["group_count"]
    blinded_trial_count = document["blinded_trial_count"]
    if type(case_count) is not int or type(group_count) is not int:
        raise FailureReferenceAuditError("Reference audit case count changed")
    if type(blinded_trial_count) is not int:
        raise FailureReferenceAuditError("Reference audit trial count changed")
    return case_count, group_count, blinded_trial_count


def _validate_audit_group(
    directory: Path,
    group: object,
    private_by_group: dict[str, JsonDocument],
    group_ids: set[str],
) -> tuple[str, int, int]:
    if not isinstance(group, dict) or not isinstance(group.get("cases"), list):
        raise FailureReferenceAuditError("Reference audit group is malformed")
    document = _document(group, "Reference audit group is malformed")
    group_id = document.get("group_id")
    if not isinstance(group_id, str) or group_id in group_ids:
        raise FailureReferenceAuditError("Reference audit group is malformed")
    candidates = _validate_audit_candidates(document)
    _validate_blind_key_candidates(group_id, candidates, private_by_group)
    cases = document["cases"]
    if not isinstance(cases, list):
        raise FailureReferenceAuditError("Reference audit group is malformed")
    if type(document.get("case_count")) is not int or document.get("case_count") != len(
        cases
    ):
        raise FailureReferenceAuditError("Reference audit case count changed")
    _validate_audit_candidate_files(directory, candidates)
    return group_id, len(cases), len(candidates) * (len(candidates) - 1) // 2


def _validate_audit_candidates(group: JsonDocument) -> list[JsonDocument]:
    candidates = group.get("candidates")
    if (
        not isinstance(candidates, list)
        or type(group.get("candidate_count")) is not int
        or group.get("candidate_count") != len(candidates)
        or not candidates
    ):
        raise FailureReferenceAuditError("Reference audit candidates are malformed")
    candidate_documents = [
        _document(value, "Reference audit candidates are malformed")
        for value in candidates
    ]
    candidate_ids = [value.get("candidate_id") for value in candidate_documents]
    if (
        any(not isinstance(value, str) or not value for value in candidate_ids)
        or len(set(candidate_ids)) != len(candidate_ids)
        or group.get("decision_options") != [*candidate_ids, "neither_acceptable"]
    ):
        raise FailureReferenceAuditError("Reference audit candidates are malformed")
    return candidate_documents


def _validate_blind_key_candidates(
    group_id: str,
    candidates: list[JsonDocument],
    private_by_group: dict[str, JsonDocument],
) -> None:
    private_group = private_by_group.get(group_id)
    private_candidates = (
        private_group.get("candidates") if isinstance(private_group, dict) else None
    )
    if not isinstance(private_candidates, list) or [
        (value.get("candidate_id"), value.get("source_sha256"))
        for value in private_candidates
        if isinstance(value, dict)
    ] != [(value["candidate_id"], value.get("sha256")) for value in candidates]:
        raise FailureReferenceAuditError("Reference audit blind key is malformed")


def _validate_audit_candidate_files(
    directory: Path, candidates: list[JsonDocument]
) -> None:
    for candidate in candidates:
        path = _contained_regular_file(directory, candidate.get("audio"))
        if file_sha256(path, error_type=OSError) != candidate.get("sha256"):
            raise FailureReferenceAuditError("Reference audit audio changed")


def _validate_audit_source_authority(
    document: JsonDocument, groups: list[object]
) -> None:
    workspace = _audit_workspace_path(document)
    for field, path in (
        ("workspace_sha256", workspace / "workspace.json"),
        ("queue_sha256", workspace / "queue.jsonl"),
        ("voice_manifest_sha256", workspace / "inputs/voice/manifest.json"),
    ):
        if not path.is_file() or file_sha256(path, error_type=OSError) != document.get(
            field
        ):
            raise FailureReferenceAuditError(
                f"Reference audit source authority changed: {field}"
            )
    try:
        raw_state, _state_sha256, _payload = generation_state_snapshot(
            workspace / "generated-audio/generation-state.sqlite3"
        )
    except (OSError, UnicodeDecodeError, ValueError, BulkGenerationError) as error:
        raise FailureReferenceAuditError(str(error)) from error
    state = _document(raw_state, "Reference audit source state is malformed")
    items = _document(state.get("items"), "Reference audit source items are malformed")
    for group in _documents(groups, "Reference audit group is malformed"):
        for case in _documents(group["cases"], "Reference audit group is malformed"):
            queue_id = _text(
                case.get("queue_id"), "Reference audit case queue ID is malformed"
            )
            result = items.get(queue_id)
            if not isinstance(result, dict) or _audit_document_sha256(
                result
            ) != case.get("failure_sha256"):
                raise FailureReferenceAuditError(
                    f"Reference audit failure authority changed: {queue_id}"
                )


def _audit_workspace_path(document: JsonDocument) -> Path:
    workspace = document.get("workspace", "")
    if not isinstance(workspace, str):
        raise FailureReferenceAuditError("Reference audit workspace path must be text")
    if "\x00" in workspace:
        raise FailureReferenceAuditError("Reference audit workspace path is invalid")
    try:
        return Path(workspace).expanduser().resolve()
    except (OSError, RuntimeError, ValueError) as error:
        raise FailureReferenceAuditError(
            f"Reference audit workspace path is invalid: {error}"
        ) from error


def load_failure_reference_decisions(directory: str | Path) -> JsonDocument:
    """Load the current exact decision set, or an empty set when not started."""
    audit = load_failure_reference_audit(directory)
    path = audit.directory / "decisions.json"
    if not path.is_file():
        return {
            "schema": FAILURE_REFERENCE_DECISIONS_SCHEMA,
            "schema_version": FAILURE_REFERENCE_DECISIONS_VERSION,
            "audit_id": audit.audit_id,
            "decisions": [],
            "decision_set_id": None,
            "updated_at": None,
        }
    try:
        document = _read_json(path, encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise FailureReferenceAuditError(str(error)) from error
    if not isinstance(document, dict):
        raise FailureReferenceAuditError("Reference audit decisions are malformed")
    schema_version = document.get("schema_version")
    if (
        document.get("schema") != FAILURE_REFERENCE_DECISIONS_SCHEMA
        or type(schema_version) is not int
        or schema_version
        not in {
            *_LEGACY_FAILURE_REFERENCE_DECISIONS_VERSIONS,
            FAILURE_REFERENCE_DECISIONS_VERSION,
        }
        or document.get("audit_id") != audit.audit_id
        or not isinstance(document.get("decisions"), list)
        or not isinstance(document.get("updated_at"), str)
    ):
        raise FailureReferenceAuditError("Reference audit decisions are malformed")
    try:
        updated_at = datetime.fromisoformat(document["updated_at"])
    except ValueError as error:
        raise FailureReferenceAuditError(
            "Reference audit decision timestamp is malformed"
        ) from error
    if updated_at.tzinfo is None or updated_at.utcoffset() is None:
        raise FailureReferenceAuditError(
            "Reference audit decision timestamp must include a timezone"
        )
    claimed = document.get("decision_set_id")
    actual = _audit_document_sha256(
        {name: value for name, value in document.items() if name != "decision_set_id"}
    )
    if claimed != actual:
        raise FailureReferenceAuditError("Reference audit decision identity changed")
    _validate_decision_inventory(
        audit.directory,
        document["decisions"],
        schema_version=document["schema_version"],
    )
    return _document(document, "Reference audit decisions are malformed")


def record_failure_reference_decision(
    directory: str | Path,
    group_id: str,
    decision: str,
    *,
    selection_authority: JsonDocument | None = None,
    expected_decisions: JsonDocument | None = None,
) -> JsonDocument:
    """Record one decision; imports may require an unchanged decision set."""
    audit, audit_document = _load_validated_audit(directory)
    try:
        with exclusive_advisory_lock(
            audit.directory / "decisions.json.lock", blocking=True
        ):
            return _record_failure_reference_decision(
                audit,
                audit_document,
                group_id,
                decision,
                selection_authority=selection_authority,
                expected_decisions=expected_decisions,
            )
    except (OSError, AdvisoryLockBusyError) as error:
        raise FailureReferenceAuditError(str(error)) from error


def _record_failure_reference_decision(
    audit: FailureReferenceAudit,
    audit_document: JsonDocument,
    group_id: str,
    decision: str,
    *,
    selection_authority: JsonDocument | None,
    expected_decisions: JsonDocument | None,
) -> JsonDocument:
    groups = _audit_groups(audit_document.get("groups"))
    group = next(
        (value for value in groups if value["group_id"] == group_id),
        None,
    )
    if group is None:
        raise FailureReferenceAuditError(
            f"Reference audit group is unknown: {group_id}"
        )
    if decision not in group["decision_options"]:
        raise FailureReferenceAuditError("Reference audit decision is unsupported")
    candidate = next(
        (value for value in group["candidates"] if value["candidate_id"] == decision),
        None,
    )
    current = load_failure_reference_decisions(audit.directory)
    if expected_decisions is not None and current != expected_decisions:
        raise FailureReferenceAuditError(
            "Reference audit decisions changed before decision save"
        )
    decisions = {
        _text(value.get("group_id"), "Reference audit decision is malformed"): value
        for value in _documents(
            current.get("decisions"), "Reference audit decision is malformed"
        )
    }
    selected_reference_sha256 = candidate["sha256"] if candidate is not None else None
    case_queue_ids = [value["queue_id"] for value in group["cases"]]
    recorded: JsonDocument = {
        "group_id": group_id,
        "decision": decision,
        "selected_reference_sha256": selected_reference_sha256,
        "case_queue_ids": case_queue_ids,
    }
    if selection_authority is not None:
        recorded["selection_authority"] = _validate_selection_authority(
            selection_authority,
            queue_ids=case_queue_ids,
            selected_reference_sha256=selected_reference_sha256,
        )
    decisions[group_id] = recorded
    updated_at = datetime.now(timezone.utc).isoformat()
    body = {
        "schema": FAILURE_REFERENCE_DECISIONS_SCHEMA,
        "schema_version": FAILURE_REFERENCE_DECISIONS_VERSION,
        "audit_id": audit.audit_id,
        "decisions": [decisions[key] for key in sorted(decisions)],
        "updated_at": updated_at,
    }
    document = {**body, "decision_set_id": _audit_document_sha256(body)}
    _validate_decision_inventory(
        audit.directory,
        _documents(document["decisions"], "Reference audit decision is malformed"),
        schema_version=FAILURE_REFERENCE_DECISIONS_VERSION,
    )
    final_audit = load_failure_reference_audit(audit.directory)
    if final_audit.audit_id != audit.audit_id:
        raise FailureReferenceAuditError("Reference audit changed before decision save")
    atomic_write_json(audit.directory / "decisions.json", document, sort_keys=True)
    return document


def _source_reference_character_family(
    value: str, *, label: str, error_type: type[Exception]
) -> str:
    prefix = "Source reference "
    marker = " cluster-"
    if not value.startswith(prefix) or marker not in value:
        raise error_type(
            f"{label} is restricted to source-reference character families"
        )
    character = value[len(prefix) :].partition(marker)[0]
    if not character:
        raise error_type(f"{label} source-reference identity is malformed")
    return character


def prepare_failure_reference_audio(
    directory: str | Path, group_id: str, candidate_id: str
) -> FailureReferenceAudio:
    """Read and checksum one copied candidate once for immutable Qt playback."""
    audit, document = _load_validated_audit(directory)
    return _prepare_failure_reference_audio(audit, document, group_id, candidate_id)


def _prepare_failure_reference_audio(
    audit: FailureReferenceAudit,
    document: JsonDocument,
    group_id: str,
    candidate_id: str,
) -> FailureReferenceAudio:
    """Bind candidate bytes using the full validator's actual document."""
    groups = _audit_groups(document.get("groups"))
    group = next(
        (value for value in groups if value["group_id"] == group_id),
        None,
    )
    if group is None:
        raise FailureReferenceAuditError(
            f"Reference audit group is unknown: {group_id}"
        )
    candidate = next(
        (
            value
            for value in group["candidates"]
            if value["candidate_id"] == candidate_id
        ),
        None,
    )
    if candidate is None:
        raise FailureReferenceAuditError(
            f"Reference audit candidate is unknown: {candidate_id}"
        )
    path = _contained_regular_file(audit.directory, candidate["audio"])
    payload = read_regular_bytes(path)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != candidate["sha256"]:
        raise FailureReferenceAuditError("Reference audit audio changed")
    return FailureReferenceAudio(group_id, candidate_id, path, digest, payload)


def _validate_decision_inventory(
    directory: str | Path, decisions: Sequence[JsonDocument], *, schema_version: int
) -> None:
    audit = _document(
        _read_json(Path(directory) / "audit.json"),
        "Reference audit group is malformed",
    )
    groups = {value["group_id"]: value for value in _audit_groups(audit.get("groups"))}
    seen = set()
    for value in decisions:
        required = {
            "group_id",
            "decision",
            "selected_reference_sha256",
            "case_queue_ids",
        }
        accepted_shapes = {frozenset(required)}
        if schema_version in _SELECTION_AUTHORITY_DECISION_VERSIONS:
            accepted_shapes.add(frozenset({*required, "selection_authority"}))
        if not isinstance(value, dict) or frozenset(value) not in accepted_shapes:
            raise FailureReferenceAuditError("Reference audit decision is malformed")
        group_id = _text(value["group_id"], "Reference audit decision group is invalid")
        group = groups.get(group_id)
        if group is None or group_id in seen:
            raise FailureReferenceAuditError(
                "Reference audit decision group is invalid"
            )
        seen.add(group_id)
        decision = _text(value["decision"], "Reference audit decision is unsupported")
        if decision not in group["decision_options"]:
            raise FailureReferenceAuditError("Reference audit decision is unsupported")
        candidate = next(
            (item for item in group["candidates"] if item["candidate_id"] == decision),
            None,
        )
        expected_hash = candidate["sha256"] if candidate is not None else None
        if value["selected_reference_sha256"] != expected_hash or value[
            "case_queue_ids"
        ] != [item["queue_id"] for item in group["cases"]]:
            raise FailureReferenceAuditError(
                "Reference audit decision authority changed"
            )
        if "selection_authority" in value:
            _validate_selection_authority(
                _document(
                    value["selection_authority"],
                    "Reference audit selection authority is malformed",
                ),
                queue_ids=_text_list(
                    value["case_queue_ids"],
                    "Reference audit decision authority changed",
                ),
                selected_reference_sha256=(
                    value["selected_reference_sha256"]
                    if isinstance(value["selected_reference_sha256"], str)
                    else None
                ),
            )


def _validate_selection_authority(
    value: JsonDocument,
    *,
    queue_ids: list[str],
    selected_reference_sha256: str | None,
) -> JsonDocument:
    hash_fields, text_fields = _selection_authority_shape(value)
    _validate_selection_authority_fields(value, hash_fields, text_fields)
    if (
        queue_ids != [value["queue_id"]]
        or value["selected_reference_sha256"] != selected_reference_sha256
    ):
        raise FailureReferenceAuditError("Reference audit selection authority changed")
    return dict(value)


def _selection_authority_shape(
    value: JsonDocument,
) -> tuple[set[str], set[str]]:
    blind_required = {
        "schema",
        "schema_version",
        "comparison_id",
        "comparison_sha256",
        "source_audit_id",
        "source_audit_sha256",
        "listening_session_sha256",
        "listening_key_sha256",
        "listening_report_sha256",
        "trial_id",
        "selected_side",
        "selected_arm_id",
        "selected_render_sha256",
        "source_candidate_group_id",
        "source_candidate_id",
        "source_reference",
        "selected_reference_sha256",
        "queue_id",
        "text_sha256",
    }
    hypothesis_required = {
        "schema",
        "schema_version",
        "review_id",
        "review_sha256",
        "decision_sha256",
        "comparison_id",
        "comparison_sha256",
        "source_audit_id",
        "source_audit_sha256",
        "selected_arm_id",
        "selected_arm_report_sha256",
        "selected_render_sha256",
        "source_candidate_group_id",
        "source_candidate_id",
        "source_reference",
        "selected_reference_sha256",
        "queue_id",
        "text_sha256",
    }
    if not isinstance(value, dict) or not has_schema_version(value, 1):
        raise FailureReferenceAuditError(
            "Reference audit selection authority is malformed"
        )
    schema = value.get("schema")
    if schema == "vntts.authoring-reference-render-selection":
        if set(value) != blind_required or value.get("selected_side") not in {"a", "b"}:
            raise FailureReferenceAuditError(
                "Reference audit selection authority is malformed"
            )
        hash_fields = {
            "comparison_id",
            "comparison_sha256",
            "source_audit_id",
            "source_audit_sha256",
            "listening_session_sha256",
            "listening_key_sha256",
            "listening_report_sha256",
            "selected_render_sha256",
            "source_candidate_group_id",
            "selected_reference_sha256",
            "text_sha256",
        }
        text_fields = {
            "trial_id",
            "selected_arm_id",
            "source_candidate_id",
            "source_reference",
            "queue_id",
        }
    elif schema == "vntts.authoring-render-hypothesis-selection":
        if set(value) != hypothesis_required:
            raise FailureReferenceAuditError(
                "Reference audit selection authority is malformed"
            )
        hash_fields = {
            "review_id",
            "review_sha256",
            "decision_sha256",
            "comparison_id",
            "comparison_sha256",
            "source_audit_id",
            "source_audit_sha256",
            "selected_arm_report_sha256",
            "selected_render_sha256",
            "source_candidate_group_id",
            "selected_reference_sha256",
            "text_sha256",
        }
        text_fields = {
            "selected_arm_id",
            "source_candidate_id",
            "source_reference",
            "queue_id",
        }
    else:
        raise FailureReferenceAuditError(
            "Reference audit selection authority is malformed"
        )
    return hash_fields, text_fields


def _validate_selection_authority_fields(
    value: JsonDocument, hash_fields: set[str], text_fields: set[str]
) -> None:
    for field in hash_fields:
        digest = value[field]
        if not is_lowercase_sha256(digest):
            raise FailureReferenceAuditError(
                "Reference audit selection authority hash is malformed"
            )
    for field in text_fields:
        text = value[field]
        if not isinstance(text, str) or not text or text != text.strip():
            raise FailureReferenceAuditError(
                "Reference audit selection authority text is malformed"
            )


def _resolve_voice(
    voices: Sequence[VoiceManifestEntry], character: str
) -> VoiceManifestEntry:
    wanted = normalize_character_name(character)
    matches = [
        voice
        for voice in voices
        if wanted
        in {
            normalize_character_name(voice.character),
            *(normalize_character_name(alias) for alias in voice.aliases),
        }
    ]
    if len(matches) != 1 or not matches[0].references:
        raise FailureReferenceAuditError(
            f"Reference audit voice is absent or ambiguous: {character!r}"
        )
    return matches[0]


def _contained_regular_file(directory: str | Path, relative: object) -> Path:
    return Path(
        contained_regular_file(
            directory,
            relative,
            "reference audit audio",
            error_type=FailureReferenceAuditError,
        )
    )
