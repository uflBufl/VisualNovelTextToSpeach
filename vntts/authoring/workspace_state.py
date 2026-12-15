"""Immutable generation-state snapshots owned by an authoring workspace."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import cast

from vntts_artifacts.voice_generation_queue import VoiceGenerationQueue

from vntts.authoring.generation_lease import BulkGenerationError
from vntts.authoring.generation_manifest import capture_generated_wav
from vntts.authoring.generation_state import (
    StateItems,
    generation_state_sha256,
    load_generation_state_object_snapshot,
    load_stable_generation_queue,
    validate_generation_state_document,
    validate_recording_quality,
)
from vntts.authoring.workspace_config import workspace_queue_sha256
from vntts.authoring.workspace_foundation import StagedWavs
from vntts.path_safety import contained_path, safe_relative_path

WorkspaceState = tuple[VoiceGenerationQueue, dict[str, object], bytes, str]
WorkspaceStateCache = dict[tuple[str, object], WorkspaceState]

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
    cache = _SHARED_STATE_READS.get()
    if cache is None:
        return None
    return cache.get(_state_cache_key(directory, workspace))


def share_workspace_generation_state(
    directory: str | Path,
    workspace: Mapping[str, object],
    result: WorkspaceState,
) -> None:
    cache = _SHARED_STATE_READS.get()
    if cache is not None:
        cache[_state_cache_key(directory, workspace)] = result


def load_stable_workspace_generation_state(
    directory: str | Path,
    workspace: Mapping[str, object],
    label: str,
    *,
    error_type: type[Exception] = ValueError,
) -> WorkspaceState:
    """Capture one inactive queue-bound state and its exact payload identity."""
    directory = Path(directory).expanduser().resolve()
    cached = cached_workspace_generation_state(directory, workspace)
    if cached is not None:
        return cached
    result = _load_stable_workspace_generation_state(
        directory, workspace, label, error_type
    )
    share_workspace_generation_state(directory, workspace, result)
    return result


def load_workspace_transfer_state(
    directory: Path,
    workspace: Mapping[str, object],
    label: str,
    *,
    error_type: type[Exception],
) -> WorkspaceState:
    """Defer file checks to the transfer. Never publish this result to UI readers."""
    return _load_stable_workspace_generation_state(
        directory, workspace, label, error_type, defer_recordings=True
    )


def _load_stable_workspace_generation_state(
    directory: Path,
    workspace: Mapping[str, object],
    label: str,
    error_type: type[Exception],
    *,
    defer_recordings: bool = False,
) -> WorkspaceState:
    expected_queue_sha256 = workspace_queue_sha256(workspace, error_type=error_type)
    queue_path = directory / "queue.jsonl"
    if queue_path.is_symlink() or not queue_path.is_file():
        raise error_type("Workspace queue is missing or unsafe")
    try:
        queue: VoiceGenerationQueue
        queue_sha256: str
        queue, queue_sha256 = load_stable_generation_queue(queue_path)
    except BulkGenerationError as error:
        raise error_type(str(error)) from error
    if queue_sha256 != expected_queue_sha256:
        raise error_type("Workspace queue was modified")

    output = directory / "generated-audio"
    state_path = output / "generation-state.sqlite3"
    try:
        parsed, digest, payload = load_generation_state_object_snapshot(
            state_path, f"{label} generation state"
        )
        validated = validate_generation_state_document(
            parsed,
            output,
            queue,
            queue_sha256,
            validate_files=False,
        )
        if not defer_recordings:
            audit_workspace_recordings(output, cast(StateItems, validated["items"]), {})
    except (UnicodeDecodeError, ValueError, BulkGenerationError) as error:
        raise error_type(f"Outcome merge {label} state is invalid: {error}") from error
    if parsed != validated:
        raise error_type(f"Outcome merge {label} state changed while it was loaded")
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
    if (output / ".generation-lease.json").exists():
        raise error_type(f"Outcome merge {label} has a generation lease")
    if any(output.rglob("*.partial.wav")):
        raise error_type(f"Outcome merge {label} has a partial generation artifact")


def audit_workspace_recordings(
    source: Path,
    items: StateItems,
    destinations: Mapping[str, StagedWavs],
    *,
    label: str = "Generated WAV",
) -> None:
    """Check all recording owners and stage selected rows from those same bytes."""
    # Group only within one input tree. Equal paths in two workspaces must
    # each be checked, even if they claim identical audio.
    owners: dict[str, list[tuple[str, dict[str, object]]]] = {}
    for queue_id, item in items.items():
        path = item.get("path")
        if not isinstance(path, str):
            continue
        if item["status"] in ("approved", "generated"):
            owners.setdefault(path, []).append((queue_id, item))
        elif queue_id in destinations:
            destinations[queue_id].copy(source, queue_id, item, label=label)

    for path, rows in owners.items():
        _audit_workspace_wav(source, path, rows, destinations, label)


def _audit_workspace_wav(
    source: Path,
    path: str,
    rows: Sequence[tuple[str, dict[str, object]]],
    destinations: Mapping[str, StagedWavs],
    label: str,
) -> None:
    audio = contained_path(source, Path(path), label, error_type=BulkGenerationError)
    capture = capture_generated_wav(rows[0][0], audio)
    relative = None
    for queue_id, item in rows:
        # Even discarded rows and distinct reviews of the same recording
        # have their own quality evidence.
        validate_recording_quality(item, queue_id, capture)
        destination = destinations.get(queue_id)
        if destination is None:
            continue
        if relative is None:
            relative = safe_relative_path(
                path, label, error_type=destination.error_type
            )
            destination.snapshots.append((audio, capture.sha256))
        destination.write_verified(
            queue_id,
            relative,
            capture.payload,
            capture.sha256,
            label=label,
        )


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
    "load_stable_workspace_generation_state",
    "load_workspace_transfer_state",
    "share_workspace_generation_state",
    "shared_workspace_state_reads",
]
