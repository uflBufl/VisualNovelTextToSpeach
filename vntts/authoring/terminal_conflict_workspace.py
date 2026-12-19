"""Apply completed terminal-conflict resolutions to immutable workspaces."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from durable_file import atomic_write_json

from vntts.authoring.authority import (
    AuthoringAuthorityError,
    AuthoritySnapshot,
    assert_authority_snapshot,
    capture_authority_file,
)
from vntts.authoring.bulk_generation import BulkGenerationError
from vntts.authoring.generation_state import StateItems, write_generation_state
from vntts.authoring.publication import generation_publication_leases
from vntts.authoring.reconciliation_schema import (
    AuthoringReconciliationSchemaError,
    validate_authoring_reconciliation_document,
)
from vntts.authoring.terminal_conflict_records import (
    TerminalConflictWorkspaceLedger,
    TerminalConflictWorkspaceSource,
)
from vntts.authoring.terminal_conflict_resolution import (
    TerminalConflictResolutionDocument,
    TerminalConflictResolutionError,
    TerminalResolutionEvidence,
    load_terminal_resolution_evidence,
)
from vntts.authoring.terminal_conflict_review import (
    TerminalConflictReviewCandidate,
    TerminalConflictReviewError,
    TerminalConflictReviewSourceAuthority,
    TerminalReviewSource,
    load_review_reconciliation,
    terminal_review_sources,
)
from vntts.authoring.terminal_conflict_successor import (
    APPLY_APPROVED_OUTCOME,
    NEW_REPAIR_HYPOTHESIS,
    RETAIN_EXPLICIT_REJECTION,
    TerminalConflictSuccessorDocument,
    TerminalConflictSuccessorError,
    validate_terminal_conflict_successor_document,
)
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    WorkspaceCreationResult,
    default_workspaces_root,
    load_workspace_authority,
    load_workspace_json,
    validate_workspace_provenance_extensions,
)
from vntts.authoring.workspace_config import (
    workspace_id_for_config,
    workspace_queue_sha256,
    workspace_successor_config_fingerprint,
)
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.authoring.workspace_state import (
    cached_workspace_generation_state,
    shared_workspace_state_reads,
)
from vntts.authoring.workspace_successor import SuccessorBase
from vntts.directory_publication import (
    AtomicPublicationError,
    rename_directory_no_replace,
    staged_directory,
)
from vntts.document_identity import sha256_file
from vntts.path_safety import PathChecks, contained_no_replace_destination
from vntts.process_status import process_is_alive


def merge_terminal_conflict_resolution(
    base_workspace: str | Path,
    successor_directory: str | Path,
    workspaces_root: str | Path | None = None,
) -> WorkspaceCreationResult:
    """Create one immutable-config workspace from completed conflict choices."""
    root = Path(workspaces_root or default_workspaces_root()).expanduser().resolve()
    try:
        inputs = _load_terminal_conflict_merge_inputs(
            base_workspace, successor_directory
        )
        root.mkdir(parents=True, exist_ok=True)
        with staged_directory(root, prefix=".conflict-merge-staging-") as staging:
            output = staging / "generated-audio"
            output.mkdir()
            selected = _stage_terminal_conflict_sources(inputs, output)
            merge, workspace_id, config_fingerprint = _merge_identity(inputs, selected)
            destination = contained_no_replace_destination(
                root,
                Path(workspace_id),
                "Conflict merge destination",
                error_type=AuthoringWorkbenchError,
            )
            with shared_workspace_state_reads(fresh=True):
                _stage_terminal_conflict_workspace(
                    staging, inputs, selected, merge, workspace_id, config_fingerprint
                )
                return _publish_staged_terminal_conflict_workspace(
                    _TerminalConflictPublication(
                        staging, destination, merge, selected, inputs
                    )
                )
    except (
        AuthoringAuthorityError,
        BulkGenerationError,
        TerminalConflictResolutionError,
        TerminalConflictReviewError,
        OSError,
    ) as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _merge_identity(
    inputs: _TerminalConflictMergeInputs,
    selected: _TerminalConflictSelection,
) -> tuple[dict[str, object], str, str]:
    merge = {
        "schema": "vntts.authoring-terminal-conflict-workspace-merge",
        "schema_version": 1,
        "base_workspace_id": inputs.base_workspace_id,
        "base_state_sha256": inputs.base.state_sha256,
        "source_report_id": inputs.report["report_id"],
        "source_reconciliation_sha256": inputs.report_snapshot.sha256,
        "terminal_resolution_id": inputs.evidence.resolution["resolution_id"],
        "terminal_resolution_sha256": inputs.evidence.resolution_snapshot.sha256,
        "terminal_successor_id": inputs.successor["successor_id"],
        "terminal_successor_sha256": inputs.successor_snapshot.sha256,
        "sources": selected.sources,
        "items": selected.ledgers,
    }
    base_source = inputs.base.document.get("source")
    if not isinstance(base_source, dict):
        raise AuthoringWorkbenchError("Terminal conflict base source is malformed")
    import_id = _record_text(base_source, "import_id")
    config_fingerprint = workspace_successor_config_fingerprint(
        inputs.base.document,
        import_id,
        overlays={"terminal_conflict_merge": merge},
    )
    workspace_id = workspace_id_for_config(import_id, config_fingerprint)
    return merge, workspace_id, config_fingerprint


@dataclass(frozen=True)
class _TerminalConflictSelection:
    """Only final state rows and small identities survive the recording audit."""

    state: dict[str, object]
    base_snapshots: list[tuple[Path, str]]
    snapshots: list[tuple[Path, str]]
    controls: tuple[TerminalReviewSource, ...]
    sources: list[TerminalConflictWorkspaceSource]
    ledgers: list[TerminalConflictWorkspaceLedger]


@dataclass(frozen=True)
class _TerminalConflictMergeInputs:
    """Validated authority inputs owned by one merge operation."""

    successor_snapshot: AuthoritySnapshot
    successor: TerminalConflictSuccessorDocument
    evidence: TerminalResolutionEvidence
    report_snapshot: AuthoritySnapshot
    review_report_snapshot: AuthoritySnapshot
    report: dict[str, object]
    base: SuccessorBase
    base_workspace_id: str
    report_workspaces: dict[str, dict[str, object]]


@dataclass(frozen=True)
class _TerminalConflictPublication:
    """Staged output and immutable authority contract for lease-bound publication."""

    staging: Path
    destination: Path
    merge: dict[str, object]
    selected: _TerminalConflictSelection
    inputs: _TerminalConflictMergeInputs


def _load_terminal_conflict_merge_inputs(
    base_workspace: str | Path, successor_directory: str | Path
) -> _TerminalConflictMergeInputs:
    """Load one exact successor, its review chain, and the reconciled base workspace."""
    successor_snapshot, successor = _load_terminal_conflict_successor(
        successor_directory
    )
    resolution_path = Path(successor["terminal_resolution"]).resolve()
    evidence = load_terminal_resolution_evidence(resolution_path.parent)
    if (
        evidence.resolution_snapshot.path != resolution_path
        or evidence.resolution_snapshot.sha256
        != successor["terminal_resolution_sha256"]
        or evidence.resolution["resolution_id"] != successor["terminal_resolution_id"]
    ):
        raise AuthoringWorkbenchError("Terminal conflict successor resolution changed")
    report_snapshot = capture_authority_file(
        successor["source_reconciliation"], "terminal conflict source reconciliation"
    )
    if report_snapshot.sha256 != successor["source_reconciliation_sha256"]:
        raise AuthoringWorkbenchError("Terminal conflict source reconciliation changed")
    try:
        report = validate_authoring_reconciliation_document(
            report_snapshot.json_document("terminal conflict source reconciliation")
        )
    except AuthoringReconciliationSchemaError as error:
        raise AuthoringWorkbenchError(str(error)) from error
    _assert_terminal_conflict_chain(successor, evidence.resolution, report)
    # The successor may reference a separately serialized copy of the
    # review report. Each file has its own byte identity and the same report ID.
    review_report = report_snapshot
    if Path(evidence.review["source_reconciliation"]) != report_snapshot.path:
        review_report, _ = load_review_reconciliation(evidence.review)
    if (
        evidence.review["source_reconciliation_sha256"] != review_report.sha256
        or evidence.review["source_report_id"] != report["report_id"]
    ):
        raise AuthoringWorkbenchError("Terminal conflict review reconciliation changed")
    base = SuccessorBase.load(base_workspace, "terminal conflict base")
    workspace_id = _record_text(base.document, "workspace_id")
    if workspace_id != report["primary_workspace_id"]:
        raise AuthoringWorkbenchError(
            "Terminal conflict merge must use the reconciled primary workspace"
        )
    workspaces = {
        _record_text(item, "workspace_id"): item
        for item in _object_records(report["workspaces"], "workspaces")
    }
    primary = workspaces.get(workspace_id)
    if (
        primary is None
        or Path(_record_text(primary, "workspace")).resolve() != base.directory
    ):
        raise AuthoringWorkbenchError(
            "Terminal conflict base workspace differs from its reconciliation"
        )
    if (
        primary["state_sha256"] != base.state_sha256
        or primary["queue_sha256"] != base.queue_sha256
        or primary["config_fingerprint"] != base.document["config_fingerprint"]
    ):
        raise AuthoringWorkbenchError(
            "Terminal conflict base authority changed after reconciliation"
        )
    return _TerminalConflictMergeInputs(
        successor_snapshot,
        successor,
        evidence,
        report_snapshot,
        review_report,
        report,
        base,
        workspace_id,
        workspaces,
    )


def _load_terminal_conflict_successor(
    successor_directory: str | Path,
) -> tuple[AuthoritySnapshot, TerminalConflictSuccessorDocument]:
    try:
        successor_root = Path(successor_directory).expanduser().resolve()
        snapshot = capture_authority_file(
            successor_root / "successor.json", "terminal conflict successor"
        )
        return snapshot, validate_terminal_conflict_successor_document(
            snapshot.json_document("terminal conflict successor"), successor_root
        )
    except (AuthoringAuthorityError, TerminalConflictSuccessorError) as error:
        raise AuthoringWorkbenchError(str(error)) from error


def _assert_terminal_conflict_chain(
    successor: TerminalConflictSuccessorDocument,
    resolution: TerminalConflictResolutionDocument,
    report: dict[str, object],
) -> None:
    if (
        report["report_id"] != successor["source_report_id"]
        or report["report_id"] != resolution["source_report_id"]
    ):
        raise AuthoringWorkbenchError(
            "Terminal conflict workspace sources have different reports"
        )
    records = successor["resolved_terminal_conflicts"]
    resolution_by_id = {item["queue_id"]: item for item in resolution["resolutions"]}
    report_conflicts = {
        item["queue_id"]: item
        for item in _object_records(report["terminal_conflicts"], "terminal conflicts")
    }
    if (
        {item["queue_id"] for item in records} != set(resolution_by_id)
        or set(resolution_by_id) != set(report_conflicts)
        or any(
            item["resolution"] != resolution_by_id[item["queue_id"]]
            or item["historical_conflict"] != report_conflicts[item["queue_id"]]
            for item in records
        )
    ):
        raise AuthoringWorkbenchError(
            "Terminal conflict successor no longer matches its exact sources"
        )
    if any(item["next_action"] == NEW_REPAIR_HYPOTHESIS for item in records):
        raise AuthoringWorkbenchError(
            "A neither-acceptable conflict requires a new repair hypothesis"
        )


@dataclass(frozen=True)
class _SelectedTerminalConflictCandidate:
    queue_id: str
    next_action: str
    candidate: TerminalConflictReviewCandidate
    source: TerminalConflictReviewSourceAuthority


def _selected_terminal_conflict_candidates(
    inputs: _TerminalConflictMergeInputs,
) -> list[_SelectedTerminalConflictCandidate]:
    review_cases = {item["queue_id"]: item for item in inputs.evidence.review["cases"]}
    resolution_records = {
        item["queue_id"]: item for item in inputs.evidence.resolution["resolutions"]
    }
    selected: list[_SelectedTerminalConflictCandidate] = []
    for projected in inputs.successor["resolved_terminal_conflicts"]:
        queue_id = projected["queue_id"]
        resolved = resolution_records[queue_id]
        case = review_cases.get(queue_id)
        if case is None or resolved["selected_candidate_id"] is None:
            raise AuthoringWorkbenchError(
                f"Terminal conflict resolution is not applicable: {queue_id}"
            )
        candidate = next(
            (
                item
                for item in case["candidates"]
                if item["candidate_id"] == resolved["selected_candidate_id"]
            ),
            None,
        )
        if candidate is None:
            raise AuthoringWorkbenchError(
                f"Terminal conflict candidate disappeared: {queue_id}"
            )
        authorities = sorted(
            candidate["source_authorities"], key=lambda item: item["workspace_id"]
        )
        base_authorities = [
            item
            for item in authorities
            if item["workspace_id"] == inputs.base_workspace_id
        ]
        if base_authorities:
            source = base_authorities[0]
        elif len(authorities) == 1 or (
            len({item["review_authority"]["item_sha256"] for item in authorities}) == 1
        ):
            source = authorities[0]
        else:
            raise AuthoringWorkbenchError(
                f"Selected conflict has ambiguous state provenance: {queue_id}"
            )
        selected.append(
            _SelectedTerminalConflictCandidate(
                queue_id, projected["next_action"], candidate, source
            )
        )
    return selected


def _selected_ledger(
    selection: _SelectedTerminalConflictCandidate,
    item: dict[str, object],
) -> TerminalConflictWorkspaceLedger:
    queue_id = selection.queue_id
    expected_status = (
        ("approved", "approved")
        if selection.next_action == APPLY_APPROVED_OUTCOME
        else ("generated", "rejected")
    )
    if (
        selection.next_action not in {APPLY_APPROVED_OUTCOME, RETAIN_EXPLICIT_REJECTION}
        or (item.get("status"), item.get("review_status")) != expected_status
        or selection.candidate["authority"] != expected_status[1]
    ):
        raise AuthoringWorkbenchError(
            f"Terminal conflict selected authority changed: {queue_id}"
        )
    if "terminal_conflict_resolution" in item:
        raise AuthoringWorkbenchError(
            f"Terminal conflict source was already resolved: {queue_id}"
        )
    # The resolution WAV and the original source both match this candidate's
    # digest. Neither payload needs to survive until ledger construction.
    authority = selection.source["review_authority"]
    return {
        "queue_id": queue_id,
        "source_workspace_id": selection.source["workspace_id"],
        "source_state_sha256": authority["state_sha256"],
        "source_item_sha256": authority["item_sha256"],
        "audio_sha256": authority["audio_sha256"],
        "status": expected_status[0],
        "review_status": expected_status[1],
        "selected_candidate_id": selection.candidate["candidate_id"],
        "next_action": selection.next_action,
    }


def _stage_terminal_conflict_sources(
    inputs: _TerminalConflictMergeInputs, output: Path
) -> _TerminalConflictSelection:
    grouped: dict[str, list[_SelectedTerminalConflictCandidate]] = {}
    for selection in _selected_terminal_conflict_candidates(inputs):
        grouped.setdefault(selection.source["workspace_id"], []).append(selection)
    sources = terminal_review_sources(inputs.evidence.review, inputs.report_workspaces)
    base = inputs.base
    snapshots: list[tuple[Path, str]] = []
    base_snapshots = [(base.directory / "workspace.json", base.workspace_sha256)]
    # The primary workspace can be absent from the conflicting alternatives.
    sources.setdefault(
        inputs.base_workspace_id,
        TerminalReviewSource(base.directory, base.state_sha256, base.queue_sha256, {}),
    )
    staged = StagedWavs(output, base_snapshots, error_type=AuthoringWorkbenchError)
    target = base.projected_state()
    items = cast(StateItems, target["items"])
    retained = dict.fromkeys(base.items, staged)
    records: list[TerminalConflictWorkspaceSource] = []
    ledgers: list[TerminalConflictWorkspaceLedger] = []
    for workspace_id, source in sources.items():
        choices = grouped.get(workspace_id, [])
        record = inputs.report_workspaces[workspace_id]
        checked = None
        checked_queue = None
        is_base = workspace_id == inputs.base_workspace_id
        if is_base:
            checked = (base.state, base.state_sha256)
            checked_queue = base.queue_sha256
        elif choices:
            with shared_workspace_state_reads(fresh=True):
                directory, document, digest = load_workspace_authority(source.directory)
                cached = cached_workspace_generation_state(directory, document)
                if cached is not None:
                    checked = (cached[1], cached[3])
            if (
                document["workspace_id"] != workspace_id
                or document["source"] != base.document["source"]
                or document["config_fingerprint"] != record["config_fingerprint"]
                or source.queue_sha256 != base.queue_sha256
            ):
                raise AuthoringWorkbenchError(
                    f"Terminal conflict source authority is inconsistent: {workspace_id}"
                )
            checked_queue = workspace_queue_sha256(
                document, error_type=AuthoringWorkbenchError
            )
            snapshots.append((directory / "workspace.json", digest))

        rows = source.review_items(
            checked_state=checked, checked_queue_sha256=checked_queue
        )
        if not is_base:
            destinations = {entry.queue_id: staged for entry in choices}
            snapshots.extend(source.audit_recordings(rows, destinations))
            for queue_id in destinations:
                retained.pop(queue_id, None)
        if not choices:
            continue
        records.append(
            {
                "workspace_id": workspace_id,
                "config_fingerprint": _record_text(record, "config_fingerprint"),
                "state_sha256": source.state_sha256,
                "terminal_item_count": len(choices),
            }
        )
        for entry in choices:
            row = rows[entry.queue_id]
            ledger = _selected_ledger(entry, row)
            ledgers.append(ledger)
            items[entry.queue_id] = {
                **row,
                "terminal_conflict_resolution": {
                    key: value for key, value in ledger.items() if key != "queue_id"
                },
            }

    # Even superseded recordings bind the base and must be checked under
    # its publication lease. Write only paths still owned by the result.
    base.audit_recordings(
        retained, "Conflict merge base WAV", discarded_snapshots=base_snapshots
    )
    return _TerminalConflictSelection(
        target,
        base_snapshots,
        snapshots,
        tuple(sources.values()),
        sorted(records, key=lambda value: value["workspace_id"]),
        sorted(ledgers, key=lambda value: value["queue_id"]),
    )


def _stage_terminal_conflict_workspace(
    staging: Path,
    inputs: _TerminalConflictMergeInputs,
    selected: _TerminalConflictSelection,
    merge: dict[str, object],
    workspace_id: str,
    config_fingerprint: str,
) -> None:
    inputs.base.stage_inputs(staging, selected.base_snapshots)
    write_generation_state(
        staging / "generated-audio/generation-state.sqlite3", selected.state
    )
    workspace = inputs.base.document.copy()
    workspace.update(
        {
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "terminal_conflict_merge": merge,
            "config_fingerprint": config_fingerprint,
        }
    )
    atomic_write_json(staging / "workspace.json", workspace, sort_keys=True)
    import_snapshot = load_workspace_json(
        staging / "provenance/import.json", "conflict merge import snapshot"
    )
    validate_workspace_provenance_extensions(staging, workspace, import_snapshot)


def _publish_staged_terminal_conflict_workspace(
    publication: _TerminalConflictPublication,
) -> WorkspaceCreationResult:
    """Revalidate immutable inputs under source leases and atomically publish staging."""
    try:
        controls = publication.selected.controls
        for source in controls:
            source.assert_paths()
        source_lease_context = generation_publication_leases(
            ((source.state_path.parent, source.queue_sha256) for source in controls),
            process_checker=process_is_alive,
        )
        with source_lease_context as held_leases:
            for source in controls:
                source_output = source.state_path.parent
                if any(source_output.rglob("*.partial.wav")):
                    raise AuthoringWorkbenchError(
                        "Terminal conflict source became active before publication"
                    )
            paths = PathChecks()
            for label, snapshots in (
                ("base", publication.selected.base_snapshots),
                ("source", publication.selected.snapshots),
            ):
                for path, digest in snapshots:
                    if not paths.is_canonical_file(path) or sha256_file(path) != digest:
                        raise AuthoringWorkbenchError(
                            f"Terminal conflict {label} changed before workspace publication"
                        )
            inputs = publication.inputs
            previous = inputs.evidence
            current = load_terminal_resolution_evidence(
                previous.resolution_snapshot.path.parent
            )
            if (
                current.resolution_snapshot.sha256
                != previous.resolution_snapshot.sha256
            ):
                raise AuthoringWorkbenchError(
                    "Terminal conflict resolution changed before workspace publication"
                )
            current.assert_current_documents()
            assert_authority_snapshot(
                inputs.successor_snapshot, "terminal conflict successor"
            )
            assert_authority_snapshot(
                inputs.report_snapshot, "terminal conflict source reconciliation"
            )
            if inputs.review_report_snapshot is not inputs.report_snapshot:
                assert_authority_snapshot(
                    inputs.review_report_snapshot,
                    "terminal conflict review reconciliation",
                )
            for source in controls:
                try:
                    source.assert_controls()
                except (
                    TerminalConflictReviewError,
                    BulkGenerationError,
                    OSError,
                ) as error:
                    label = (
                        "base"
                        if source.directory == inputs.base.directory
                        else "source"
                    )
                    raise AuthoringWorkbenchError(
                        f"Terminal conflict {label} changed before workspace publication: {error}"
                    ) from error
            for lease in held_leases:
                lease.assert_owned()
            if publication.destination.exists():
                _directory, existing, _workspace_sha256 = load_workspace_authority(
                    publication.destination
                )
                if existing.get("terminal_conflict_merge") != publication.merge:
                    raise AuthoringWorkbenchError(
                        "Terminal conflict workspace conflicts with another resolution"
                    )
                return WorkspaceCreationResult(publication.destination, False)
            try:
                rename_directory_no_replace(
                    publication.staging, publication.destination
                )
            except (AtomicPublicationError, OSError) as error:
                if publication.destination.exists():
                    _directory, existing, _workspace_sha256 = load_workspace_authority(
                        publication.destination
                    )
                    if existing.get("terminal_conflict_merge") == publication.merge:
                        for lease in held_leases:
                            lease.mark_committed()
                        return WorkspaceCreationResult(publication.destination, False)
                raise AuthoringWorkbenchError(
                    f"Unable to publish terminal conflict workspace: {error}"
                ) from error
            for lease in held_leases:
                lease.mark_committed()
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(
            f"Terminal conflict source became active before publication: {error}"
        ) from error
    return WorkspaceCreationResult(publication.destination, True)


def _object_records(value: object, label: str) -> list[dict[str, object]]:
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise AuthoringWorkbenchError(f"Terminal conflict {label} are malformed")
    return value


def _record_text(record: dict[str, object], field: str) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise AuthoringWorkbenchError(f"Terminal conflict record {field} is malformed")
    return value


__all__ = ["merge_terminal_conflict_resolution"]
