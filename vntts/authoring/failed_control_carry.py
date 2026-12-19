"""Carry exact non-playable failed controls onto an additive workspace config."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from durable_file import atomic_write_json
from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.bulk_generation import (
    _state_items as _generation_state_items,
)
from vntts.authoring.bulk_generation import process_is_alive
from vntts.authoring.config_rebase import _route_reference_identity
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_state import (
    load_generation_state,
    load_generation_state_from_snapshot,
    load_generation_state_object_snapshot,
    load_stable_generation_queue,
    read_generation_state_document,
    write_generation_state,
)
from vntts.authoring.publication import generation_publication_leases
from vntts.authoring.workbench import (
    AuthoringWorkbenchError,
    load_workspace_authority,
)
from vntts.authoring.workspace_config import workspace_missing_voice_policy
from vntts.authoring.workspace_voice_runtime import (
    load_workspace_voice_routing,
)
from vntts.document_identity import sha256_file
from vntts.json_types import decode_json
from vntts.path_safety import PathChecks, read_regular_bytes, read_regular_text

FAILED_CONTROL_CARRY_SCHEMA = "vntts.authoring-failed-control-carry"
FAILED_CONTROL_CARRY_VERSION = 1
FAILED_CONTROL_CARRY_FILENAME = "failed-control-carry.json"


class FailedControlCarryError(RuntimeError):
    """Failed controls cannot be carried without preserving their exact route."""


@dataclass(frozen=True)
class FailedControlCarryResult:
    target_workspace: Path
    report: Path
    created: bool
    carry_id: str
    item_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "target_workspace": str(self.target_workspace),
            "report": str(self.report),
            "created": self.created,
            "carry_id": self.carry_id,
            "item_count": self.item_count,
        }


@dataclass(frozen=True)
class _CarryControlCapture:
    queue: VoiceGenerationQueue
    source_state: dict[str, object]
    target_state: dict[str, object]
    source_state_sha256: str
    snapshots: tuple[tuple[Path, str, str], ...]


@dataclass(frozen=True)
class _CarryControlProposal:
    state: dict[str, object]
    base_state_id: str
    records: list[dict[str, object]]
    voice_controls: tuple[tuple[Path, str, str], ...]


def carry_failed_controls(
    source_workspace: str | Path,
    target_workspace: str | Path,
    queue_ids: object,
) -> FailedControlCarryResult:
    """Copy exact failed state items when an additive config keeps their route."""
    requested = _queue_ids(queue_ids)
    try:
        source_directory, source, source_workspace_sha256 = load_workspace_authority(
            source_workspace
        )
        target_directory, target, target_workspace_sha256 = load_workspace_authority(
            target_workspace
        )
    except AuthoringWorkbenchError as error:
        raise FailedControlCarryError(str(error)) from error
    if source_directory == target_directory:
        raise FailedControlCarryError(
            "Failed-control carry requires distinct workspaces"
        )
    source_origin = source.get("source")
    target_origin = target.get("source")
    source_import_id = (
        source_origin.get("import_id") if isinstance(source_origin, dict) else None
    )
    target_import_id = (
        target_origin.get("import_id") if isinstance(target_origin, dict) else None
    )
    if (
        not isinstance(source_import_id, str)
        or not isinstance(target_import_id, str)
        or source_import_id != target_import_id
    ):
        raise FailedControlCarryError("Failed-control workspaces use different imports")
    source_queue = source_directory / "queue.jsonl"
    target_queue = target_directory / "queue.jsonl"
    try:
        source_queue_payload = read_regular_bytes(source_queue)
        target_queue_payload = read_regular_bytes(target_queue)
    except OSError as error:
        raise FailedControlCarryError(str(error)) from error
    if source_queue_payload != target_queue_payload:
        raise FailedControlCarryError(
            "Failed-control carry queues are not byte-identical"
        )
    queue_sha256 = hashlib.sha256(source_queue_payload).hexdigest()
    source_output = source_directory / "generated-audio"
    target_output = target_directory / "generated-audio"
    report_path = target_output / FAILED_CONTROL_CARRY_FILENAME
    try:
        with generation_publication_leases(
            ((source_output, queue_sha256), (target_output, queue_sha256)),
            process_checker=process_is_alive,
        ):
            source_directory, source, source_workspace_sha256 = (
                load_workspace_authority(source_directory)
            )
            target_directory, target, target_workspace_sha256 = (
                load_workspace_authority(target_directory)
            )
            source_state_path = source_output / "generation-state.sqlite3"
            target_state_path = target_output / "generation-state.sqlite3"
            capture = _capture_carry_controls(
                source_queue,
                target_queue,
                source_state_path,
                target_state_path,
                queue_sha256,
            )
            proposal = _prepare_carry_controls(
                source_directory, source, target_directory, target, capture, requested
            )
            body = {
                "schema": FAILED_CONTROL_CARRY_SCHEMA,
                "schema_version": FAILED_CONTROL_CARRY_VERSION,
                "source_workspace_id": source["workspace_id"],
                "source_workspace_sha256": source_workspace_sha256,
                "source_state_sha256": capture.source_state_sha256,
                "target_workspace_id": target["workspace_id"],
                "target_workspace_sha256": target_workspace_sha256,
                "queue_sha256": queue_sha256,
                "target_base_state_id": proposal.base_state_id,
                "target_result_state_id": canonical_document_sha256(proposal.state),
                "items": proposal.records,
                "authority": (
                    "Exact non-playable failed controls only. This carry adds no "
                    "audio, generation attempt, review decision or voice binding."
                ),
            }
            report = {**body, "carry_id": canonical_document_sha256(body)}
            if report_path.is_symlink():
                raise FailedControlCarryError(
                    "Failed-control carry report must not be a symbolic link"
                )
            if report_path.exists():
                _validate_existing_report(report_path, report, proposal.state)
                _assert_carry_controls_unchanged(capture, proposal)
                return _result(target_directory, report_path, report, created=False)
            _assert_carry_controls_unchanged(capture, proposal)
            write_generation_state(
                target_state_path,
                proposal.state,
                changed_items=requested,
                controls_unchanged=True,
            )
            load_generation_state(target_state_path, target_queue)
            atomic_write_json(report_path, report, sort_keys=True)
            _validate_existing_report(report_path, report, proposal.state)
            return _result(target_directory, report_path, report, created=True)
    except (
        AuthoringWorkbenchError,
        BulkGenerationError,
        OSError,
        ValueError,
    ) as error:
        raise FailedControlCarryError(str(error)) from error


def _prepare_carry_controls(
    source_directory: Path,
    source: dict[str, object],
    target_directory: Path,
    target: dict[str, object],
    capture: _CarryControlCapture,
    requested: tuple[str, ...],
) -> _CarryControlProposal:
    source_state, target_state = capture.source_state, capture.target_state
    queue_by_id = {item.queue_id: item for item in capture.queue.items}
    source_items = _generation_state_items(source_state)
    target_items = _generation_state_items(target_state)
    source_routing = load_workspace_voice_routing(
        source_directory, source, error_type=AuthoringWorkbenchError
    )
    target_routing = load_workspace_voice_routing(
        target_directory, target, error_type=AuthoringWorkbenchError
    )
    source_policy = workspace_missing_voice_policy(
        source, error_type=AuthoringWorkbenchError
    )
    target_policy = workspace_missing_voice_policy(
        target, error_type=AuthoringWorkbenchError
    )
    records: list[dict[str, object]] = []
    # The report identifies the target without any previously carried rows.
    # Neither the source records nor the retained target rows are edited.
    base_items = target_items.copy()
    proposed_items = target_items.copy()
    for queue_id in requested:
        queue_item = queue_by_id.get(queue_id)
        result = source_items.get(queue_id)
        target_result = target_items.get(queue_id)
        if queue_item is None:
            raise FailedControlCarryError(
                f"Failed-control queue ID is absent: {queue_id}"
            )
        if not isinstance(result, dict) or result.get("status") != "failed":
            raise FailedControlCarryError(
                f"Failed-control source item is not failed: {queue_id}"
            )
        if result.get("path") is not None or result.get("file_sha256") is not None:
            raise FailedControlCarryError(
                f"Failed-control source unexpectedly publishes a WAV: {queue_id}"
            )
        source_route = _route_reference_identity(
            source_routing,
            source_policy,
            source,
            queue_item,
            result=result,
            failure_reference_binding=source_routing.failure_binding,
        )
        target_route = _route_reference_identity(
            target_routing,
            target_policy,
            target,
            queue_item,
            source_result=result,
            failure_reference_binding=target_routing.failure_binding,
        )
        if source_route != target_route:
            raise FailedControlCarryError(
                "Failed-control target changes the effective reference for "
                f"{queue_id!r}"
            )
        if target_result is not None and target_result != result:
            raise FailedControlCarryError(
                f"Failed-control target item is already different: {queue_id}"
            )
        proposed_items[queue_id] = result
        base_items.pop(queue_id, None)
        records.append(
            {
                "queue_id": queue_id,
                "source_item_sha256": canonical_document_sha256(result),
                "effective_voice_character": source_route[0],
                "reference_sha256s": list(source_route[1]),
            }
        )
    voice_controls = tuple(
        (path, digest, f"{label} voice input")
        for label, routing in (("source", source_routing), ("target", target_routing))
        for path, digest in routing.controls().items()
    )
    return _CarryControlProposal(
        {**target_state, "items": proposed_items},
        canonical_document_sha256({**target_state, "items": base_items}),
        records,
        voice_controls,
    )


def _capture_carry_controls(
    source_queue: Path,
    target_queue: Path,
    source_state_path: Path,
    target_state_path: Path,
    queue_sha256: str,
) -> _CarryControlCapture:
    queue, captured_queue_sha256 = load_stable_generation_queue(source_queue)
    if captured_queue_sha256 != queue_sha256:
        raise FailedControlCarryError(
            "Failed-control source queue changed during capture"
        )
    source_state, source_sha256, _source_payload = (
        load_generation_state_object_snapshot(
            source_state_path,
            "source generation state",
            error_type=FailedControlCarryError,
        )
    )
    target_state, target_sha256, _target_payload = (
        load_generation_state_object_snapshot(
            target_state_path,
            "target generation state",
            error_type=FailedControlCarryError,
        )
    )
    source_state = load_generation_state_from_snapshot(
        source_state_path, queue, queue_sha256, state_document=source_state
    )
    target_state = load_generation_state_from_snapshot(
        target_state_path, queue, queue_sha256, state_document=target_state
    )
    if source_state.get("active") is not None or target_state.get("active") is not None:
        raise FailedControlCarryError(
            "Failed-control carry authority has an active attempt"
        )
    return _CarryControlCapture(
        queue,
        source_state,
        target_state,
        source_sha256,
        (
            (source_queue, queue_sha256, "source queue"),
            (target_queue, queue_sha256, "target queue"),
            (source_state_path, source_sha256, "source generation state"),
            (target_state_path, target_sha256, "target generation state"),
        ),
    )


def _assert_carry_controls_unchanged(
    capture: _CarryControlCapture, proposal: _CarryControlProposal
) -> None:
    paths = PathChecks()
    for path, digest, label in (*capture.snapshots, *proposal.voice_controls):
        if not paths.is_canonical(path) or sha256_file(path) != digest:
            raise FailedControlCarryError(
                f"Failed-control {label} changed before publication"
            )


def _validate_existing_report(
    report_path: Path,
    expected: Mapping[str, object],
    expected_state: Mapping[str, object],
) -> None:
    try:
        observed = decode_json(read_regular_text(report_path, encoding="utf-8"))
        state_path = report_path.parent / "generation-state.sqlite3"
        observed_state = read_generation_state_document(state_path)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise FailedControlCarryError(str(error)) from error
    if observed != expected:
        raise FailedControlCarryError("Existing failed-control carry report differs")
    if observed_state != expected_state:
        raise FailedControlCarryError("Carried failed-control state changed")


def _queue_ids(values: object) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise FailedControlCarryError("Failed-control queue IDs must be non-empty")
    queue_ids = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise FailedControlCarryError("Failed-control queue ID is invalid")
        queue_ids.append(value.strip())
    if len(queue_ids) != len(set(queue_ids)):
        raise FailedControlCarryError("Failed-control queue IDs must be distinct")
    return tuple(sorted(queue_ids))


def _result(
    target: str | Path,
    report_path: str | Path,
    report: Mapping[str, object],
    *,
    created: bool,
) -> FailedControlCarryResult:
    carry_id = report.get("carry_id")
    items = report.get("items")
    if not isinstance(carry_id, str) or not isinstance(items, list):
        raise FailedControlCarryError("Failed-control carry report is malformed")
    return FailedControlCarryResult(
        Path(target).resolve(),
        Path(report_path).resolve(),
        created,
        carry_id,
        len(items),
    )


__all__ = [
    "FAILED_CONTROL_CARRY_FILENAME",
    "FAILED_CONTROL_CARRY_SCHEMA",
    "FAILED_CONTROL_CARRY_VERSION",
    "FailedControlCarryError",
    "FailedControlCarryResult",
    "carry_failed_controls",
]
