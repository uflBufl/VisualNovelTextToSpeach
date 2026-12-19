"""Exact human-review snapshots and leased SQLite transactions."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeAlias, TypeGuard, cast

from vntts import generation_database
from vntts.authoring.authority import AuthoritySnapshot
from vntts.authoring.authority import canonical_document_sha256 as _canonical_sha256
from vntts.authoring.generation_lease import (
    BulkGenerationError,
    BulkGenerationSourceChangedError,
    GenerationLease,
)
from vntts.authoring.generation_manifest import (
    validate_success_file as _validate_success_file,
)
from vntts.authoring.generation_state import (
    StateItems,
    decode_generation_state_snapshot,
    generation_state_file,
    generation_state_sha256,
    generation_state_snapshot,
    read_generation_state_payload,
    validate_generation_state_snapshot,
)
from vntts.authoring.generation_state import contained_state_path as _within
from vntts.authoring.generation_state import generation_state_items as _state_items
from vntts.authoring.generation_state import required_state_text as _generation_text
from vntts.authoring.generation_state import safe_state_relative_path as _safe_relative
from vntts.authoring.publication import publication_errors
from vntts.document_identity import sha256_file
from vntts.json_types import is_json_object as _is_json_document
from vntts.path_safety import read_regular_bytes
from vntts.process_status import process_is_alive

JsonDocument: TypeAlias = dict[str, object]
_GenerationLease = GenerationLease


def _is_review_authorities(
    value: object,
) -> TypeGuard[dict[str, ReviewAuthority]]:
    return (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(queue_id, str) and isinstance(authority, ReviewAuthority)
            for queue_id, authority in value.items()
        )
    )


def _is_review_decisions(value: object) -> TypeGuard[dict[str, str]]:
    return isinstance(value, dict) and all(
        isinstance(queue_id, str) and isinstance(decision, str)
        for queue_id, decision in value.items()
    )


@dataclass(frozen=True)
class ReviewAuthority:
    """Exact immutable inputs that one human review decision applies to."""

    queue_sha256: str
    state_sha256: str
    item_sha256: str
    audio_sha256: str


@dataclass(frozen=True)
class ReviewCommit:
    """Durable result of one compare-and-swap review decision."""

    queue_id: str
    status: str
    review_status: str
    updated_at: str
    authority: ReviewAuthority


def generation_review_authority(
    state_path: str | Path, queue_id: str
) -> ReviewAuthority:
    """Snapshot one reviewable state item and its exact validated WAV."""
    authority = generation_review_authorities(state_path, (queue_id,)).get(queue_id)
    if authority is None:
        raise BulkGenerationError(f"Generated queue item does not exist: {queue_id}")
    return authority


@publication_errors(BulkGenerationError)
def generation_review_authorities(
    state_path: str | Path, queue_ids: Sequence[object]
) -> dict[str, ReviewAuthority]:
    """Snapshot several generated WAV authorities from one immutable state read."""
    state_path = generation_state_file(state_path)
    selected_queue_ids = tuple(
        sorted({_generation_text(value, "Queue ID") for value in queue_ids})
    )
    if not selected_queue_ids:
        return {}
    document, state_sha256, _payload = generation_state_snapshot(
        state_path, selected_queue_ids=frozenset(selected_queue_ids)
    )
    state = validate_generation_state_snapshot(document, state_path.parent, None, None)
    items = _state_items(state)
    authorities: dict[str, ReviewAuthority] = {}
    for queue_id in selected_queue_ids:
        item = items.get(queue_id)
        if item is None or item.get("status") not in {
            "generated",
            "approved",
        }:
            raise BulkGenerationError(
                f"Generated queue item does not exist: {queue_id}"
            )
        # Snapshot validation already verified this row against the WAV.
        # The decision will independently recheck the selected recording.
        authorities[queue_id] = ReviewAuthority(
            queue_sha256=_generation_text(state.get("queue_sha256"), "Queue SHA-256"),
            state_sha256=state_sha256,
            item_sha256=_canonical_sha256(item),
            audio_sha256=cast(str, item["file_sha256"]),
        )
    if generation_state_sha256(state_path) != state_sha256:
        raise BulkGenerationSourceChangedError(
            "Generation state changed while review authorities were captured"
        )
    return authorities


def assert_review_authorities(
    state_path: str | Path,
    authorities: object,
    queue_path: str | Path,
) -> tuple[JsonDocument, dict[str, tuple[JsonDocument, bytes]]]:
    """Validate one cohort against one shared state and queue snapshot."""
    if not _is_review_authorities(authorities):
        raise BulkGenerationError("Cohort review authorities must be a non-empty map")
    state_sha256, queue_sha256 = _cohort_review_snapshot(authorities)
    state_path = generation_state_file(state_path)
    queue_path = Path(queue_path).expanduser().resolve()
    state = _read_review_state(state_path, queue_path, state_sha256, queue_sha256)
    snapshots, audio_paths = _cohort_review_audio_snapshots(
        state, state_path, authorities
    )
    _assert_cohort_review_snapshot_stable(
        state_path, queue_path, state_sha256, queue_sha256, authorities, audio_paths
    )
    return state, snapshots


def _cohort_review_snapshot(
    authorities: Mapping[str, ReviewAuthority],
) -> tuple[str, str]:
    state = {value.state_sha256 for value in authorities.values()}
    queue = {value.queue_sha256 for value in authorities.values()}
    if len(state) != 1 or len(queue) != 1:
        raise BulkGenerationError("Cohort review authorities do not share one snapshot")
    return next(iter(state)), next(iter(queue))


def _read_review_state(
    state_path: Path, queue_path: Path, state_sha256: str, queue_sha256: str
) -> JsonDocument:
    try:
        state_payload = read_generation_state_payload(state_path)
        queue_payload = read_regular_bytes(queue_path)
    except OSError as error:
        raise BulkGenerationError(
            f"Unable to read cohort review controls: {error}"
        ) from error
    if hashlib.sha256(state_payload).hexdigest() != state_sha256:
        raise BulkGenerationError(
            "Review authority changed after the cohort was displayed; refresh before deciding"
        )
    if hashlib.sha256(queue_payload).hexdigest() != queue_sha256:
        raise BulkGenerationError(
            "Review queue changed after the cohort was displayed; refresh before deciding"
        )
    return _review_state_document(state_payload, state_path, queue_sha256)


def _review_state_document(
    payload: bytes, state_path: Path, queue_sha256: str
) -> JsonDocument:
    try:
        state = decode_generation_state_snapshot(payload)
    except (UnicodeDecodeError, ValueError) as error:
        raise BulkGenerationError(
            f"Unable to read generation state {state_path}: {error}"
        ) from error
    if (
        not _is_json_document(state)
        or not isinstance(state.get("items"), dict)
        or state.get("queue_sha256") != queue_sha256
    ):
        raise BulkGenerationError("Generation state items or queue identity changed")
    return state


def _cohort_review_audio_snapshots(
    state: JsonDocument, state_path: Path, authorities: Mapping[str, ReviewAuthority]
) -> tuple[dict[str, tuple[JsonDocument, bytes]], dict[str, Path]]:
    snapshots: dict[str, tuple[JsonDocument, bytes]] = {}
    paths: dict[str, Path] = {}
    items = _state_items(state)
    for raw_queue_id, authority in authorities.items():
        queue_id = _generation_text(raw_queue_id, "Cohort review queue ID")
        item = review_snapshot_item(items, queue_id, authority)
        audio = _review_audio_path(state_path, queue_id, item)
        audio_bytes = _review_snapshot_audio(audio, queue_id, authority)
        snapshots[queue_id], paths[queue_id] = (item, audio_bytes), audio
    return snapshots, paths


def review_snapshot_item(
    items: StateItems, queue_id: str, authority: ReviewAuthority
) -> JsonDocument:
    item = items.get(queue_id)
    if item is None or item.get("status") not in {"generated", "approved"}:
        raise BulkGenerationError(f"Generated queue item does not exist: {queue_id}")
    if _canonical_sha256(item) != authority.item_sha256:
        raise BulkGenerationError(
            "Review authority changed after the cohort was displayed; refresh before deciding"
        )
    return item


def _review_snapshot_audio(
    audio: Path, queue_id: str, authority: ReviewAuthority
) -> bytes:
    try:
        payload = read_regular_bytes(audio)
    except OSError as error:
        raise BulkGenerationError(
            f"Generated WAV is unreadable for {queue_id!r}: {error}"
        ) from error
    if hashlib.sha256(payload).hexdigest() != authority.audio_sha256:
        raise BulkGenerationError(
            "Review authority changed after the cohort was displayed; refresh before deciding"
        )
    return payload


@publication_errors(BulkGenerationError)
def _assert_cohort_review_snapshot_stable(
    state_path: Path,
    queue_path: Path,
    state_sha256: str,
    queue_sha256: str,
    authorities: Mapping[str, ReviewAuthority],
    audio_paths: Mapping[str, Path],
) -> None:
    if (
        generation_state_sha256(state_path) != state_sha256
        or sha256_file(queue_path) != queue_sha256
    ):
        raise BulkGenerationError(
            "Review authority changed while the cohort was being validated"
        )
    for raw_queue_id, authority in authorities.items():
        queue_id = _generation_text(raw_queue_id, "Cohort review queue ID")
        if sha256_file(audio_paths[queue_id]) != authority.audio_sha256:
            raise BulkGenerationError(
                "Review authority changed while the cohort was being validated"
            )


def _review_audio_path(state_path: Path, queue_id: str, item: JsonDocument) -> Path:
    relative = _safe_relative(item.get("path"), f"State item {queue_id!r} path")
    return _within(state_path.parent, relative, "Generated WAV")


def _check_review_queue(
    queue_path: str | Path | None, authority: ReviewAuthority
) -> None:
    if (
        queue_path is None
        or sha256_file(Path(queue_path).expanduser()) != authority.queue_sha256
    ):
        raise BulkGenerationError(
            "Review queue changed after the item was displayed; refresh before deciding"
        )


@publication_errors(BulkGenerationError)
def load_review_audio_bytes(
    state_path: str | Path,
    queue_path: str | Path,
    queue_id: str,
    expected_authority: object,
) -> bytes:
    """Read the exact selected WAV bytes without rescanning unrelated outcomes."""
    if not isinstance(expected_authority, ReviewAuthority):
        raise BulkGenerationError("Review authority snapshot is invalid")
    state_path = generation_state_file(state_path)
    try:
        item = generation_database.review_item(
            state_path,
            queue_id,
            state_sha256=expected_authority.state_sha256,
            queue_sha256=expected_authority.queue_sha256,
        )
    except (OSError, ValueError) as error:
        raise BulkGenerationError(str(error)) from error
    _validate_review_locked_authority(item, queue_id, expected_authority)
    _check_review_queue(queue_path, expected_authority)
    audio = _review_audio_path(state_path, queue_id, item)
    return _review_snapshot_audio(audio, queue_id, expected_authority)


def review_generation_item(
    state_path: str | Path,
    queue_id: str,
    decision: str,
    *,
    expected_authority: object = None,
    queue_path: str | Path | None = None,
) -> ReviewCommit | JsonDocument:
    """Commit one exact review decision to transactional working state."""
    if decision not in {"approved", "rejected"}:
        raise BulkGenerationError("Review decision must be approved or rejected")
    state_path = generation_state_file(state_path)
    state = None
    if expected_authority is None:
        # CLI callers have no admitted snapshot and expect the complete result.
        state, state_sha256, _payload = generation_state_snapshot(state_path)
        validate_generation_state_snapshot(state, state_path.parent, None, None)
        queue_sha256 = _generation_text(state.get("queue_sha256"), "Queue SHA-256")
    elif isinstance(expected_authority, ReviewAuthority):
        state_sha256 = expected_authority.state_sha256
        queue_sha256 = expected_authority.queue_sha256
    else:
        raise BulkGenerationError("Review authority snapshot is invalid")

    with _GenerationLease(
        state_path.parent, queue_sha256, process_checker=process_is_alive
    ) as lease:

        def update(item: JsonDocument) -> JsonDocument:
            _validate_review_locked_authority(item, queue_id, expected_authority)
            proposed = _reviewed_item(
                item, decision, datetime.now(timezone.utc).isoformat()
            )
            if expected_authority is not None:
                _check_review_queue(queue_path, expected_authority)
            audio = _review_audio_path(state_path, queue_id, item)
            if sha256_file(audio) != item["file_sha256"]:
                raise BulkGenerationError(
                    "Review authority changed before commit: generated WAV checksum mismatch"
                )
            lease.assert_owned()
            return proposed

        try:
            committed = generation_database.review_item(
                state_path,
                queue_id,
                state_sha256=state_sha256,
                queue_sha256=queue_sha256,
                update=update,
            )
        except (OSError, ValueError) as error:
            raise BulkGenerationError(
                f"Unable to save review decision: {error}"
            ) from error
        try:
            lease.assert_owned()
        except BulkGenerationError as error:
            raise BulkGenerationError(
                f"Review decision was saved, but lease ownership changed: {error}"
            ) from error
        lease.mark_committed()
        if state is not None:
            cast(StateItems, state["items"])[queue_id] = committed
            return state
        assert expected_authority is not None
        return ReviewCommit(
            queue_id=queue_id,
            status=_generation_text(committed["status"], "Review status"),
            review_status=decision,
            updated_at=_generation_text(committed["updated_at"], "Review time"),
            authority=ReviewAuthority(
                queue_sha256=queue_sha256,
                state_sha256=generation_state_sha256(state_path),
                item_sha256=_canonical_sha256(committed),
                audio_sha256=expected_authority.audio_sha256,
            ),
        )


def _validate_review_locked_authority(
    item: JsonDocument, queue_id: str, authority: ReviewAuthority | None
) -> None:
    if item.get("status") not in {"generated", "approved"}:
        raise BulkGenerationError(f"Generated queue item does not exist: {queue_id}")
    if authority is not None and (
        _canonical_sha256(item) != authority.item_sha256
        or item.get("file_sha256") != authority.audio_sha256
    ):
        raise BulkGenerationError(
            "Review authority changed after the item was displayed"
        )


def review_generation_cohort(
    state_path: str | Path,
    queue_path: str | Path,
    authorities: object,
    decision: object,
    *,
    provenance: object,
) -> tuple[ReviewCommit, ...]:
    """Commit one exact cohort decision in a single state transaction."""
    if not _is_review_authorities(authorities):
        raise BulkGenerationError("Cohort review authorities must be a non-empty map")
    authorities = dict(authorities)
    decisions = _cohort_review_decisions(authorities, decision)
    provenance = _cohort_review_provenance(provenance)
    state_path = generation_state_file(state_path)
    queue_path = Path(queue_path).expanduser().resolve()
    state_sha256, queue_sha256 = _cohort_review_snapshot(authorities)
    with _GenerationLease(
        state_path.parent,
        queue_sha256,
        process_checker=process_is_alive,
    ) as lease:

        def update(rows: JsonDocument) -> StateItems:
            # _read_items has already checked each selected JSON object and index.
            items = cast(StateItems, rows)
            changes = _cohort_review_changes(items, authorities, decisions, provenance)
            _validate_cohort_approved_wavs(changes, state_path, authorities=authorities)
            # SQLite protects the rows. Files outside it, including skipped
            # recordings, must still match the displayed cohort at the write.
            for queue_id, authority in authorities.items():
                audio = _review_audio_path(state_path, queue_id, items[queue_id])
                if sha256_file(audio) != authority.audio_sha256:
                    raise BulkGenerationError(
                        "Cohort review authority changed before commit"
                    )
            if sha256_file(queue_path) != queue_sha256:
                raise BulkGenerationError(
                    "Cohort review queue changed before the final commit"
                )
            lease.assert_owned()
            return changes

        try:
            changes, expected = generation_database.review_cohort(
                state_path,
                frozenset(authorities),
                state_sha256=state_sha256,
                queue_sha256=queue_sha256,
                update=update,
            )
        except (OSError, ValueError) as error:
            raise BulkGenerationError(
                f"Unable to save review decision: {error}"
            ) from error
        try:
            lease.assert_owned()
            committed_state_sha256 = expected.verify(state_path)
            if sha256_file(queue_path) != queue_sha256:
                raise BulkGenerationError("Cohort review queue changed after commit")
            _validate_cohort_approved_wavs(changes, state_path)
        except (BulkGenerationError, OSError, ValueError) as error:
            raise BulkGenerationError(
                f"Cohort review decision was saved, but authority changed: {error}"
            ) from error
        lease.mark_committed()
    return tuple(
        ReviewCommit(
            queue_id=queue_id,
            status=_generation_text(item.get("status"), "Review status"),
            review_status=decisions[queue_id],
            updated_at=_generation_text(item["updated_at"], "Review time"),
            authority=ReviewAuthority(
                queue_sha256=queue_sha256,
                state_sha256=committed_state_sha256,
                item_sha256=_canonical_sha256(item),
                audio_sha256=authorities[queue_id].audio_sha256,
            ),
        )
        for queue_id, item in changes.items()
    )


def _cohort_review_decisions(
    authorities: Mapping[str, ReviewAuthority], decision: object
) -> dict[str, str]:
    if isinstance(decision, str):
        decisions = {queue_id: decision for queue_id in authorities}
    elif _is_review_decisions(decision):
        decisions = dict(decision)
    else:
        raise BulkGenerationError(
            "Cohort review decision must be approved, rejected, or an exact item map"
        )
    if set(decisions) != set(authorities) or any(
        value not in {"approved", "rejected", "pending_review"}
        for value in decisions.values()
    ):
        raise BulkGenerationError(
            "Cohort review item decisions must bind every authority to approved, "
            "rejected, or unchanged pending review"
        )
    if set(decisions.values()) == {"pending_review"}:
        raise BulkGenerationError("Cohort review decision does not change any item")
    return decisions


def _cohort_review_provenance(provenance: object) -> JsonDocument:
    if not _is_json_document(provenance):
        raise BulkGenerationError("Cohort review provenance must be an object")
    # All rows share the decision evidence. Only per-recording fields differ.
    return copy.deepcopy(provenance)


def _reviewed_item(item: JsonDocument, decision: str, updated_at: str) -> JsonDocument:
    return {
        **item,
        "review_status": decision,
        "status": "approved" if decision == "approved" else "generated",
        "updated_at": updated_at,
    }


def _cohort_review_changes(
    items: StateItems,
    authorities: Mapping[str, ReviewAuthority],
    decisions: Mapping[str, str],
    provenance: JsonDocument,
) -> StateItems:
    changes: StateItems = {}
    updated_at = datetime.now(timezone.utc).isoformat()
    for queue_id, authority in authorities.items():
        item = review_snapshot_item(items, queue_id, authority)
        if (item.get("status"), item.get("review_status")) != (
            "generated",
            "pending_review",
        ):
            raise BulkGenerationError(
                f"Cohort item is no longer pending review: {queue_id}"
            )
        status = decisions[queue_id]
        if status == "pending_review":
            continue
        proposed = _reviewed_item(item, status, updated_at)
        proposed["cohort_review"] = {
            **provenance,
            "projection_review_status": status,
            "target_audio_sha256": authority.audio_sha256,
        }
        changes[queue_id] = proposed
    return changes


def _validate_cohort_approved_wavs(
    changes: StateItems,
    state_path: Path,
    *,
    authorities: Mapping[str, ReviewAuthority] | None = None,
) -> None:
    """Check one approved recording at a time, then recheck live files after commit."""
    for queue_id, item in changes.items():
        if item["review_status"] != "approved":
            continue
        audio = _review_audio_path(state_path, queue_id, item)
        if authorities is None:
            _validate_success_file(queue_id, item, audio)
        else:
            authority = authorities[queue_id]
            captured = AuthoritySnapshot(
                audio,
                _review_snapshot_audio(audio, queue_id, authority),
                authority.audio_sha256,
            )
            _validate_success_file(queue_id, item, captured)


# Preserve existing public record identities for imports and stored pickles.
ReviewAuthority.__module__ = "vntts.authoring.bulk_generation"
ReviewCommit.__module__ = "vntts.authoring.bulk_generation"
