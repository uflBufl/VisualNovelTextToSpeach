"""Terminal outcome merge workspace lifecycle."""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict, cast

from durable_file import atomic_write_json

from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    BulkGenerationError,
    JsonDocument,
)
from vntts.authoring.failure_repair import (
    BOUNDED_SEED_RETRY,
    INLINE_PAUSE_MARKER,
    OFFLINE_FALLBACK_BACKEND,
    SENTENCE_BOUNDARY_SEGMENTATION,
)
from vntts.authoring.game_pack import FinalGamePackError
from vntts.authoring.generation_lease import (
    GenerationLease,
    process_is_alive,
)
from vntts.authoring.generation_state import StateItems, write_generation_state
from vntts.authoring.publication import (
    AtomicPublicationError,
    generation_publication_leases,
    publication_errors,
    staged_directory,
)
from vntts.authoring.publication import (
    rename_directory_no_replace as _rename_directory_no_replace,
)
from vntts.authoring.terminal_conflict_records import is_terminal_review_outcome
from vntts.authoring.workbench_contracts import (
    AuthoringWorkbenchError,
    WorkspaceCreationResult,
)
from vntts.authoring.workspace_authority import (
    _load_json,
    _load_workspace,
    _required_text,
    _stable_workspace_state,
    _validate_workspace_carry_forward,
    _validate_workspace_input_config,
    _validate_workspace_offline_fallback_state,
    _validate_workspace_outcome_merge,
    _validate_workspace_terminal_conflict_merge,
)
from vntts.authoring.workspace_config import (
    workspace_id_for_config,
    workspace_successor_config_fingerprint,
)
from vntts.authoring.workspace_creation import (
    default_workspaces_root,
)
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.authoring.workspace_state import shared_workspace_state_reads
from vntts.authoring.workspace_successor import SuccessorBase
from vntts.document_identity import sha256_file
from vntts.path_safety import contained_no_replace_destination

_terminal_review_outcome = is_terminal_review_outcome


class _ReconciliationSelection(TypedDict):
    report_id: str
    base: JsonDocument
    sources: dict[Path, dict[str, JsonDocument]]


def merge_workspace_outcomes(
    base_workspace: str | Path,
    outcome_workspaces: Iterable[str | Path],
    workspaces_root: str | Path | None = None,
) -> WorkspaceCreationResult:
    """Create a config-addressed successor from exact reviewed repair outcomes."""
    return _merge_workspace_outcomes(
        base_workspace,
        outcome_workspaces,
        workspaces_root,
        reconciliation_selection=None,
    )


def merge_reconciled_workspace_outcomes(
    base_workspace: str | Path,
    outcome_workspaces: Iterable[str | Path],
    reconciliation_selection: _ReconciliationSelection,
    workspaces_root: str | Path | None = None,
) -> WorkspaceCreationResult:
    """Merge only terminal outcomes selected by an immutable reconciliation."""
    return _merge_workspace_outcomes(
        base_workspace,
        outcome_workspaces,
        workspaces_root,
        reconciliation_selection=reconciliation_selection,
    )


def _load_outcome_merge_base(
    base_workspace: str | Path,
    outcome_workspaces: Iterable[str | Path],
    reconciliation_selection: _ReconciliationSelection | None,
) -> tuple[SuccessorBase, tuple[Path, ...]]:
    base = SuccessorBase.load(base_workspace, "base")
    source_values = tuple(
        Path(value).expanduser().resolve() for value in outcome_workspaces
    )
    if not source_values:
        raise AuthoringWorkbenchError(
            "Outcome merge requires at least one source workspace"
        )
    if len(set(source_values)) != len(source_values):
        raise AuthoringWorkbenchError("Outcome merge source workspace is duplicated")
    if base.directory in source_values:
        raise AuthoringWorkbenchError("Outcome merge source must differ from its base")

    if reconciliation_selection is not None:
        base_report = reconciliation_selection["base"]
        if (
            base_report["workspace_id"] != base.document["workspace_id"]
            or base_report["config_fingerprint"] != base.document["config_fingerprint"]
            or base_report["queue_sha256"] != base.queue_sha256
            or base_report["state_sha256"] != base.state_sha256
        ):
            raise AuthoringWorkbenchError(
                "Reconciliation primary workspace authority changed"
            )
    return base, source_values


def _outcome_merge_selection(
    source: SuccessorBase,
    base: SuccessorBase,
    reconciliation_selection: _ReconciliationSelection | None,
) -> tuple[Sequence[str], dict[str, JsonDocument] | None]:
    if source.document["source"] != base.document["source"]:
        raise AuthoringWorkbenchError(
            "Outcome merge workspaces must share one immutable import"
        )
    if source.queue_sha256 != base.queue_sha256:
        raise AuthoringWorkbenchError(
            "Outcome merge source queue differs from its base"
        )

    selected_records = None
    if reconciliation_selection is None:
        carry = source.document.get("carry_forward")
        if not isinstance(carry, dict) or carry.get("schema_version") not in {3, 4}:
            raise AuthoringWorkbenchError(
                "Outcome merge source must be a current failure-repair workspace"
            )
        selected_ids = carry.get("failed_queue_ids")
        if not isinstance(selected_ids, list) or not selected_ids:
            raise AuthoringWorkbenchError(
                "Outcome merge source has no exact repair selection"
            )
    else:
        selected_records = reconciliation_selection["sources"].get(source.directory)
        if not isinstance(selected_records, dict) or not selected_records:
            raise AuthoringWorkbenchError(
                "Reconciliation source has no exact terminal selection"
            )
        source_report = _outcome_json_object(
            next(iter(selected_records.values())).get("workspace"),
            "reconciliation source workspace",
        )
        if (
            source_report["workspace_id"] != source.document["workspace_id"]
            or Path(
                _required_text(
                    source_report.get("workspace"),
                    "Reconciliation source workspace path",
                )
            ).resolve()
            != source.directory
            or source_report["config_fingerprint"]
            != source.document["config_fingerprint"]
            or source_report["queue_sha256"] != base.queue_sha256
            or source_report["state_sha256"] != source.state_sha256
        ):
            raise AuthoringWorkbenchError(
                "Reconciliation terminal source authority changed"
            )
        selected_ids = sorted(selected_records)
    return selected_ids, selected_records


def _outcome_merge_ledger_item(
    base: SuccessorBase,
    source: SuccessorBase,
    queue_id: str,
    result: JsonDocument,
    selected_records: dict[str, JsonDocument] | None,
) -> JsonDocument:
    base_result = base.items.get(queue_id)
    source_item_sha256 = canonical_document_sha256(result)
    if selected_records is None:
        repair = result.get("failure_repair")
        if not isinstance(repair, dict) or repair.get("strategy") not in {
            SENTENCE_BOUNDARY_SEGMENTATION,
            BOUNDED_SEED_RETRY,
            INLINE_PAUSE_MARKER,
            OFFLINE_FALLBACK_BACKEND,
        }:
            raise AuthoringWorkbenchError(
                f"Outcome merge item {queue_id!r} lacks a supported repair outcome"
            )
        source_failure = result.get("carry_forward")
        if source_failure is None:
            source_failure = repair.get("source_failure")
        root_source_failure = _root_carry_forward_authority(source_failure)
        if (
            not isinstance(root_source_failure, dict)
            or root_source_failure.get("source_workspace_id")
            != base.document["workspace_id"]
            or not isinstance(base_result, dict)
            or root_source_failure.get("source_item_sha256")
            != canonical_document_sha256(base_result)
        ):
            raise AuthoringWorkbenchError(
                f"Outcome merge source authority is stale for {queue_id!r}"
            )
    else:
        expected = selected_records[queue_id]
        action = _outcome_json_object(expected.get("action"), "reconciliation action")
        selected_source = _outcome_json_object(
            expected.get("source"), "reconciliation source"
        )
        authority = (
            "approved"
            if (result.get("status"), result.get("review_status"))
            == ("approved", "approved")
            else "rejected"
        )
        if (
            # Successful rows already match the queue shared by both inputs.
            action["line_id"] != result["line_id"]
            or action["text_sha256"] != result["text_sha256"]
            or selected_source["workspace_id"] != source.document["workspace_id"]
            or selected_source["authority"] != authority
            or selected_source["state_item_sha256"] != source_item_sha256
        ):
            raise AuthoringWorkbenchError(
                f"Reconciliation terminal source is stale for {queue_id!r}"
            )
    if _terminal_review_outcome(base_result):
        raise AuthoringWorkbenchError(
            f"Outcome merge conflicts with existing review authority for {queue_id!r}"
        )

    return {
        "source_workspace_id": source.document["workspace_id"],
        "source_state_sha256": source.state_sha256,
        "source_item_sha256": source_item_sha256,
        "audio_sha256": result.get("file_sha256"),
        "status": result["status"],
        "review_status": result["review_status"],
    }


def _stage_outcome_merge_sources(
    base: SuccessorBase,
    source_values: Sequence[Path],
    reconciliation_selection: _ReconciliationSelection | None,
    staged: StagedWavs,
    target_items: StateItems,
) -> tuple[list[JsonDocument], dict[str, JsonDocument]]:
    records: dict[str, JsonDocument] = {}
    ledger: dict[str, JsonDocument] = {}
    for directory in source_values:
        source = SuccessorBase.load(directory, "source")
        selected_ids, selected_records = _outcome_merge_selection(
            source, base, reconciliation_selection
        )
        workspace_id = cast(str, source.document["workspace_id"])
        if workspace_id in records:
            raise AuthoringWorkbenchError(
                "Outcome merge source workspace identity is duplicated"
            )
        destinations = {}
        for queue_id in selected_ids:
            result = source.items.get(queue_id)
            if result is None or not _terminal_review_outcome(result):
                if selected_records is not None:
                    raise AuthoringWorkbenchError(
                        f"Reconciliation terminal source is stale for {queue_id!r}"
                    )
                continue
            if queue_id in ledger:
                raise AuthoringWorkbenchError(
                    f"Outcome merge has conflicting sources for {queue_id!r}"
                )
            item = _outcome_merge_ledger_item(
                base, source, queue_id, result, selected_records
            )
            ledger[queue_id] = {"queue_id": queue_id, **item}
            target_items[queue_id] = {**result, "outcome_merge": item}
            destinations[queue_id] = staged
        if not destinations:
            raise AuthoringWorkbenchError(
                f"Outcome merge source {workspace_id!r} has no reviewed repair outcomes"
            )
        # Validate every owner, including unselected rows. Only the chosen
        # recordings are written, directly from the capture used for validation.
        source.audit_recordings(destinations, "Outcome merge WAV")
        staged.snapshots.extend(source.control_snapshots())
        records[workspace_id] = {
            "workspace_id": workspace_id,
            "config_fingerprint": source.document["config_fingerprint"],
            "state_sha256": source.state_sha256,
            "terminal_item_count": len(destinations),
        }
    return [records[key] for key in sorted(records)], ledger


def _outcome_merge_identity(
    base: SuccessorBase,
    records: list[JsonDocument],
    ledger: dict[str, JsonDocument],
    reconciliation_selection: _ReconciliationSelection | None,
) -> tuple[JsonDocument, str, str]:
    outcome_merge = {
        "schema": "vntts.authoring-workspace-outcome-merge",
        "schema_version": 2 if reconciliation_selection is not None else 1,
        "base_workspace_id": base.document["workspace_id"],
        "base_state_sha256": base.state_sha256,
        "sources": records,
        "items": [ledger[key] for key in sorted(ledger)],
    }
    if reconciliation_selection is not None:
        outcome_merge["source_reconciliation_id"] = reconciliation_selection[
            "report_id"
        ]
    source = _outcome_json_object(base.document.get("source"), "base source")
    import_id = _required_text(source.get("import_id"), "Base import ID")
    config_fingerprint = workspace_successor_config_fingerprint(
        base.document,
        import_id,
        overlays={"outcome_merge": outcome_merge},
    )
    workspace_id = workspace_id_for_config(import_id, config_fingerprint)
    return outcome_merge, config_fingerprint, workspace_id


def _outcome_json_object(value: object, label: str) -> JsonDocument:
    if not isinstance(value, dict):
        raise AuthoringWorkbenchError(f"{label.title()} must be an object")
    return value


def _write_outcome_merge_workspace(
    base: SuccessorBase,
    staging: Path,
    output: Path,
    target_state: JsonDocument,
    workspace_id: str,
    outcome_merge: JsonDocument,
    config_fingerprint: str,
) -> None:
    write_generation_state(output / "generation-state.sqlite3", target_state)
    workspace = base.document.copy()
    workspace.update(
        {
            "workspace_id": workspace_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "outcome_merge": outcome_merge,
            "config_fingerprint": config_fingerprint,
        }
    )
    atomic_write_json(staging / "workspace.json", workspace, sort_keys=True)
    import_snapshot = _load_json(
        staging / "provenance/import.json", "merged import snapshot"
    )
    _validate_workspace_carry_forward(staging, workspace)
    _validate_workspace_input_config(staging, workspace, import_snapshot)
    # Reopen the persisted output independently of both input captures.
    _, persisted, _, _ = _stable_workspace_state(staging, workspace, "staged")
    _validate_workspace_offline_fallback_state(staging, workspace, state=persisted)
    _validate_workspace_outcome_merge(staging, workspace, state=persisted)
    _validate_workspace_terminal_conflict_merge(staging, workspace, state=persisted)
    if workspace.get("config_rebase") is not None:
        module = importlib.import_module("vntts.authoring.config_rebase")
        module.validate_config_rebase_workspace(staging, workspace, persisted)


def _commit_staged_outcome_merge(
    staging: Path,
    destination: Path,
    outcome_merge: JsonDocument,
    held_leases: Sequence[GenerationLease],
) -> WorkspaceCreationResult:
    if destination.exists():
        _directory, existing = _load_workspace(destination)
        if existing.get("outcome_merge") != outcome_merge:
            raise AuthoringWorkbenchError(
                "Outcome merge destination conflicts with another source set"
            )
        return WorkspaceCreationResult(destination, False)
    try:
        _rename_directory_no_replace(staging, destination)
    except (AtomicPublicationError, OSError, FinalGamePackError) as error:
        if destination.exists():
            _directory, existing = _load_workspace(destination)
            if existing.get("outcome_merge") == outcome_merge:
                for lease in held_leases:
                    lease.mark_committed()
                return WorkspaceCreationResult(destination, False)
        raise AuthoringWorkbenchError(
            f"Unable to publish outcome merge workspace: {error}"
        ) from error
    for lease in held_leases:
        lease.mark_committed()
    return WorkspaceCreationResult(destination, True)


@publication_errors(AuthoringWorkbenchError)
def _publish_staged_outcome_merge(
    base: SuccessorBase,
    source_values: Sequence[Path],
    snapshots: Sequence[tuple[Path, str]],
    staging: Path,
    destination: Path,
    outcome_merge: JsonDocument,
) -> WorkspaceCreationResult:
    try:
        source_directories = (base.directory, *source_values)
        with generation_publication_leases(
            (
                (directory / "generated-audio", base.queue_sha256)
                for directory in source_directories
            ),
            process_checker=process_is_alive,
        ) as held_leases:
            if any(
                any((directory / "generated-audio").rglob("*.partial.wav"))
                for directory in source_directories
            ):
                raise AuthoringWorkbenchError(
                    "Outcome merge source became active before publication"
                )
            for path, digest in snapshots:
                if (
                    path.resolve() != path
                    or not path.is_file()
                    or sha256_file(path) != digest
                ):
                    raise AuthoringWorkbenchError(
                        "Outcome merge source changed before workspace publication"
                    )
            for lease in held_leases:
                lease.assert_owned()
            with shared_workspace_state_reads(fresh=True):
                return _commit_staged_outcome_merge(
                    staging, destination, outcome_merge, held_leases
                )
    except BulkGenerationError as error:
        raise AuthoringWorkbenchError(
            f"Outcome merge source became active before publication: {error}"
        ) from error


@publication_errors(AuthoringWorkbenchError)
def _merge_workspace_outcomes(
    base_workspace: str | Path,
    outcome_workspaces: Iterable[str | Path],
    workspaces_root: str | Path | None,
    *,
    reconciliation_selection: _ReconciliationSelection | None,
) -> WorkspaceCreationResult:
    """Assemble one exact terminal-outcome successor."""
    base, source_values = _load_outcome_merge_base(
        base_workspace,
        outcome_workspaces,
        reconciliation_selection,
    )
    root = Path(workspaces_root or default_workspaces_root()).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with staged_directory(root, prefix=".merge-staging-") as staging:
        output = staging / "generated-audio"
        output.mkdir()
        snapshots = base.control_snapshots()
        staged = StagedWavs(output, snapshots, error_type=AuthoringWorkbenchError)
        target_state = base.projected_state()
        try:
            records, ledger = _stage_outcome_merge_sources(
                base,
                source_values,
                reconciliation_selection,
                staged,
                cast(StateItems, target_state["items"]),
            )
            base.audit_recordings(
                {key: staged for key in base.items if key not in ledger},
                "Merged base WAV",
                discarded_snapshots=snapshots,
            )
            outcome_merge, config_fingerprint, workspace_id = _outcome_merge_identity(
                base, records, ledger, reconciliation_selection
            )
            destination = contained_no_replace_destination(
                root,
                Path(workspace_id),
                "Outcome merge destination",
                error_type=AuthoringWorkbenchError,
            )
            base.stage_inputs(staging, snapshots)
            with shared_workspace_state_reads(fresh=True):
                _write_outcome_merge_workspace(
                    base,
                    staging,
                    output,
                    target_state,
                    workspace_id,
                    outcome_merge,
                    config_fingerprint,
                )
        except (BulkGenerationError, ValueError) as error:
            raise AuthoringWorkbenchError(str(error)) from error
        return _publish_staged_outcome_merge(
            base,
            source_values,
            snapshots,
            staging,
            destination,
            outcome_merge,
        )


def _root_carry_forward_authority(value: object) -> object:
    if not isinstance(value, dict):
        return value
    observed = set()
    current = value
    while isinstance(current.get("source_parent_carry_forward"), dict):
        digest = canonical_document_sha256(current)
        if digest in observed:
            raise AuthoringWorkbenchError("Nested carry-forward provenance is cyclic")
        observed.add(digest)
        current = current["source_parent_carry_forward"]
    return current


__all__ = [
    "merge_reconciled_workspace_outcomes",
    "merge_workspace_outcomes",
]
