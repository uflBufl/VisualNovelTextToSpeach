"""Immutable generation-state snapshots owned by an authoring workspace."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableSequence, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from vntts.authoring.authority import AuthoritySnapshot
from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_manifest import capture_generated_wav
from vntts.authoring.generation_state import (
    StateItems,
    generation_state_sha256,
    load_generation_queue_snapshot,
    load_generation_state_object_snapshot,
    load_stable_generation_queue,
    validate_generation_state_snapshot,
    validate_recording_quality,
)
from vntts.authoring.workspace_config import workspace_queue_sha256
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.path_safety import ContainedPaths, safe_relative_path

WorkspaceState = tuple[VoiceGenerationQueue, dict[str, object], bytes, str]


@dataclass
class _WorkspaceRead:
    snapshot: WorkspaceState
    inactive: bool


WorkspaceStateCache = dict[tuple[str, object], _WorkspaceRead]

_SHARED_STATE_READS: ContextVar[WorkspaceStateCache | None] = ContextVar(
    "shared_workspace_state_reads", default=None
)


@contextmanager
def shared_workspace_state_reads(*, fresh: bool = False) -> Iterator[None]:
    """Reuse one fully validated immutable state during a bounded UI read."""
    if not fresh and _SHARED_STATE_READS.get() is not None:
        yield
        return
    token = _SHARED_STATE_READS.set({})
    try:
        yield
    finally:
        _SHARED_STATE_READS.reset(token)


def cached_workspace_generation_state(
    directory: str | Path, workspace: Mapping[str, object]
) -> WorkspaceState | None:
    entry = _cached_read(directory, workspace)
    return entry.snapshot if entry is not None else None


def _cached_read(
    directory: str | Path, workspace: Mapping[str, object]
) -> _WorkspaceRead | None:
    cache = _SHARED_STATE_READS.get()
    return cache.get(_state_cache_key(directory, workspace)) if cache else None


def checked_workspace_queue(
    directory: str | Path, workspace: Mapping[str, object], state: Mapping[str, object]
) -> VoiceGenerationQueue | None:
    """Only the state admitted in this scope is bound to the checked queue."""
    cached = cached_workspace_generation_state(directory, workspace)
    return cached[0] if cached is not None and cached[1] is state else None


def share_workspace_generation_state(
    directory: str | Path,
    workspace: Mapping[str, object],
    result: WorkspaceState,
    *,
    inactive: bool,
) -> None:
    cache = _SHARED_STATE_READS.get()
    if cache is not None:
        cache[_state_cache_key(directory, workspace)] = _WorkspaceRead(result, inactive)


def load_stable_workspace_generation_state(
    directory: str | Path,
    workspace: Mapping[str, object],
    label: str,
    *,
    error_type: type[Exception] = ValueError,
) -> WorkspaceState:
    """Capture one inactive queue-bound state and its exact payload identity."""
    directory = Path(directory).expanduser().resolve()
    cached = _cached_read(directory, workspace)
    if cached is not None:
        # A workbench read may audit the rows of an active generation.
        # Only the first consumer requiring an inactive source needs this gate.
        if not cached.inactive:
            _require_inactive(
                directory / "generated-audio", cached.snapshot[1], label, error_type
            )
            cached.inactive = True
        return cached.snapshot
    expected_queue_sha256 = workspace_queue_sha256(workspace, error_type=error_type)
    queue_path = directory / "queue.jsonl"
    if queue_path.is_symlink() or not queue_path.is_file():
        raise error_type("Workspace queue is missing or unsafe")
    try:
        queue: VoiceGenerationQueue
        queue_sha256: str
        queue, queue_sha256 = load_stable_generation_queue(
            queue_path, expected_sha256=expected_queue_sha256
        )
    except BulkGenerationError as error:
        raise error_type(str(error)) from error

    result = _load_stable_workspace_generation_state(
        directory, queue, queue_sha256, label, error_type
    )
    share_workspace_generation_state(directory, workspace, result, inactive=True)
    return result


def load_workspace_transfer_state(
    directory: Path,
    snapshot: AuthoritySnapshot,
    label: str,
    *,
    error_type: type[Exception],
) -> WorkspaceState:
    """Parse the bound queue once. Defer file checks to the transfer."""
    try:
        queue = load_generation_queue_snapshot(snapshot.path, snapshot.payload)
    except BulkGenerationError as error:
        raise error_type(str(error)) from error
    return _load_stable_workspace_generation_state(
        directory, queue, snapshot.sha256, label, error_type, defer_recordings=True
    )


def _load_stable_workspace_generation_state(
    directory: Path,
    queue: VoiceGenerationQueue,
    queue_sha256: str,
    label: str,
    error_type: type[Exception],
    *,
    defer_recordings: bool = False,
) -> WorkspaceState:
    output = directory / "generated-audio"
    state_path = output / "generation-state.sqlite3"
    try:
        parsed, digest, payload = load_generation_state_object_snapshot(
            state_path, f"{label} generation state"
        )
        validate_generation_state_snapshot(
            parsed,
            output,
            queue,
            queue_sha256,
            validate_files=False,
        )
        if not defer_recordings:
            audit_workspace_recordings(output, cast(StateItems, parsed["items"]), {})
    except (UnicodeDecodeError, ValueError, BulkGenerationError) as error:
        raise error_type(f"Outcome merge {label} state is invalid: {error}") from error
    if defer_recordings:
        # New outputs recheck the database under the publication lease.
        # Existing outputs call the same stability gate after the WAV audit.
        _require_inactive(output, parsed, label, error_type)
    else:
        assert_workspace_state_current(output, parsed, digest, label, error_type)
    return queue, parsed, payload, digest


def assert_workspace_state_current(
    output: Path,
    state: dict[str, object],
    digest: str,
    label: str,
    error_type: type[Exception],
) -> None:
    """A generation may have started while recordings were being inspected."""
    if (
        generation_state_sha256(
            output / "generation-state.sqlite3", error_type=error_type
        )
        != digest
    ):
        raise error_type(f"Outcome merge {label} state changed while it was loaded")
    _require_inactive(output, state, label, error_type)


def _require_inactive(
    output: Path, parsed: dict[str, object], label: str, error_type: type[Exception]
) -> None:
    if parsed.get("active") is not None:
        raise error_type(f"Outcome merge {label} has an active generation attempt")
    check_generation_artifacts(output, f"Outcome merge {label}", error_type)


def check_generation_artifacts(
    output: Path, label: str, error_type: type[Exception]
) -> None:
    if (output / ".generation-lease.json").exists():
        raise error_type(f"{label} has a generation lease")
    if any(output.rglob("*.partial.wav")):
        raise error_type(f"{label} has a partial generation artifact")


def audit_workspace_recordings(
    source: Path,
    items: StateItems,
    destinations: Mapping[str, StagedWavs],
    *,
    label: str = "Generated WAV",
    discarded_snapshots: MutableSequence[tuple[Path, str]] | None = None,
) -> None:
    """Check all recording owners and stage selected rows from those same bytes."""
    # Group only within one input tree. Equal paths in two workspaces must
    # each be checked, even if they claim identical audio.
    owners: dict[str, list[tuple[str, dict[str, object]]]] = {}
    for queue_id, item in items.items():
        path = item.get("path")
        if not isinstance(path, str):
            continue
        if (
            item["status"] in ("approved", "generated")
            or queue_id in destinations
            or discarded_snapshots is not None
        ):
            owners.setdefault(path, []).append((queue_id, item))

    paths = ContainedPaths(source, error_type=BulkGenerationError)
    for path, rows in owners.items():
        _audit_workspace_wav(
            paths, path, rows, destinations, label, discarded_snapshots
        )


def _audit_workspace_wav(
    paths: ContainedPaths,
    path: str,
    rows: Sequence[tuple[str, dict[str, object]]],
    destinations: Mapping[str, StagedWavs],
    label: str,
    discarded_snapshots: MutableSequence[tuple[Path, str]] | None,
) -> None:
    relative = safe_relative_path(path, label, error_type=BulkGenerationError)
    audio = paths.resolve(relative, label)
    capture = capture_generated_wav(rows[0][0], audio)
    if (
        discarded_snapshots is not None
        and len(rows) > 1
        and not StagedWavs.shareable(relative, capture.sha256)
    ):
        raise BulkGenerationError(f"{label} path collides with {rows[0][0]!r}")
    snapshots = discarded_snapshots
    for queue_id, item in rows:
        if item["status"] in ("approved", "generated"):
            # Each owner has its own quality evidence, even when replaced.
            validate_recording_quality(item, queue_id, capture)
        elif item.get("file_sha256") != capture.sha256:
            # Failed attempts can retain an earlier recording without
            # claiming a successful review or current quality metrics.
            raise BulkGenerationError(f"{label} changed for {queue_id!r}")
        destination = destinations.get(queue_id)
        if destination is None:
            continue
        if snapshots is None:
            snapshots = destination.snapshots
        destination.write_verified(
            queue_id,
            relative,
            capture.payload,
            capture.sha256,
            label=label,
        )
    if snapshots is not None:
        # A merge still binds the original base even when its last owner
        # is replaced. Keep the publication check without writing the WAV.
        snapshots.append((paths.root / relative, capture.sha256))


def _state_cache_key(
    directory: str | Path, workspace: Mapping[str, object]
) -> tuple[str, object]:
    return (
        str(Path(directory).expanduser().resolve()),
        workspace.get("config_fingerprint"),
    )


__all__ = [
    "assert_workspace_state_current",
    "audit_workspace_recordings",
    "cached_workspace_generation_state",
    "check_generation_artifacts",
    "checked_workspace_queue",
    "load_stable_workspace_generation_state",
    "load_workspace_transfer_state",
    "share_workspace_generation_state",
    "shared_workspace_state_reads",
]
