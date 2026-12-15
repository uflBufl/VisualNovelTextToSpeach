"""Compose one strict additive successor of two generation queues."""

from __future__ import annotations

from functools import partial
from os import PathLike
from pathlib import Path
from typing import TypedDict, TypeGuard

from vntts_artifacts.voice_generation_queue import (
    VoiceGenerationQueue,
    VoiceGenerationQueueError,
    write_voice_generation_queue,
)

from vntts.authoring.authority import canonical_document_sha256
from vntts.authoring.generation_state import (
    BulkGenerationError,
    load_stable_generation_queue,
)
from vntts.authoring.publication import publication_errors
from vntts.document_identity import file_sha256, is_lowercase_sha256
from vntts.json_types import has_schema_version

SCHEMA = "vntts.authoring-generation-queue-extension"
SCHEMA_VERSION = 1
FIELD = "vntts.authoring.queue_extension"
WORKSPACE_SCHEMA = "vntts.authoring-workspace-queue-extension"
WORKSPACE_VERSION = 1


class QueueExtensionError(ValueError):
    """Raised when an additive queue successor is unsafe or inconsistent."""


class AddedQueueItem(TypedDict):
    queue_id: str
    item_sha256: str


class QueueExtensionLedger(TypedDict):
    schema: str
    schema_version: int
    base_queue_sha256: str
    extension_queue_sha256: str
    base_item_count: int
    added_item_count: int
    added_items: list[AddedQueueItem]
    extension_id: str


_file_sha256 = partial(file_sha256, error_type=QueueExtensionError)


def _document_sha256(document: object, label: str) -> str:
    try:
        return canonical_document_sha256(document)
    except UnicodeEncodeError as error:
        raise QueueExtensionError(
            f"Queue extension {label} contains invalid UTF-8 text"
        ) from error


@publication_errors(QueueExtensionError)
def publish_additive_generation_queue(
    base_queue: str | PathLike[str],
    extension_queue: str | PathLike[str],
    output: str | PathLike[str],
) -> Path:
    """Publish a strict queue superset while preserving exact item documents."""
    base_path = Path(base_queue).expanduser().resolve()
    extension_path = Path(extension_queue).expanduser().resolve()
    output_path = Path(output).expanduser().resolve()
    if base_path == extension_path or output_path in {base_path, extension_path}:
        raise QueueExtensionError("Queue extension requires three distinct paths")
    try:
        base, base_sha256 = load_stable_generation_queue(base_path)
        extension, extension_sha256 = load_stable_generation_queue(extension_path)
    except BulkGenerationError as error:
        raise QueueExtensionError(str(error)) from (error.__cause__ or error)
    for field in ("game", "language"):
        if base.metadata.get(field) != extension.metadata.get(field):
            raise QueueExtensionError(f"Queue extension {field} differs from its base")
    base_by_id = {item.queue_id: item.document for item in base.items}
    extension_by_id = {item.queue_id: item.document for item in extension.items}
    overlap = sorted(set(base_by_id) & set(extension_by_id))
    if overlap:
        raise QueueExtensionError(
            "Queue extension collides with base queue IDs: " + ", ".join(overlap)
        )
    if not extension_by_id:
        raise QueueExtensionError("Queue extension adds no generation items")

    added = [
        {
            "queue_id": queue_id,
            "item_sha256": _document_sha256(document, f"item {queue_id!r}"),
        }
        for queue_id, document in sorted(extension_by_id.items())
    ]
    ledger = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "base_queue_sha256": base_sha256,
        "extension_queue_sha256": extension_sha256,
        "base_item_count": len(base_by_id),
        "added_item_count": len(added),
        "added_items": added,
    }
    ledger["extension_id"] = _document_sha256(ledger, "ledger")
    metadata = dict(extension.metadata)
    for derived_field in (
        "action_counts",
        "character_count",
        "filters",
        "item_count",
        "partial_source_audio_count",
        "source_audio_status_counts",
        "source_kind_counts",
    ):
        metadata.pop(derived_field, None)
    metadata["source_generation_queue_sha256"] = base_sha256
    metadata[FIELD] = ledger

    ordered = sorted(
        (*base_by_id.values(), *extension_by_id.values()),
        key=_story_order_key,
    )
    _assert_queue_source(base_path, base_sha256, "base")
    _assert_queue_source(extension_path, extension_sha256, "extension")
    try:
        write_voice_generation_queue(output_path, metadata, ordered)
        result = VoiceGenerationQueue.load(output_path)
    except (VoiceGenerationQueueError, UnicodeEncodeError) as error:
        raise QueueExtensionError(
            f"Could not publish queue extension: {error}"
        ) from error
    observed = {item.queue_id: item.document for item in result.items}
    if observed != {**base_by_id, **extension_by_id}:
        raise QueueExtensionError("Published queue extension changed item documents")
    return output_path


def validate_additive_generation_queue(
    queue_path: str | PathLike[str] | VoiceGenerationQueue,
    *,
    base_queue: str | PathLike[str] | None = None,
) -> tuple[VoiceGenerationQueue, QueueExtensionLedger]:
    """Validate the embedded extension ledger and optional exact base queue."""
    if isinstance(queue_path, VoiceGenerationQueue):
        queue = queue_path
    else:
        path = Path(queue_path).expanduser().resolve()
        try:
            queue = VoiceGenerationQueue.load(path)
        except VoiceGenerationQueueError as error:
            raise QueueExtensionError(str(error)) from error
    return queue, _validated_queue_ledger(queue, base_queue=base_queue)


def _validated_queue_ledger(
    queue: VoiceGenerationQueue,
    *,
    base_queue: str | PathLike[str] | None,
) -> QueueExtensionLedger:
    ledger = queue.metadata.get(FIELD)
    if not _validate_extension_ledger(ledger, queue, base_queue=base_queue):
        raise QueueExtensionError("Generation queue extension ledger is malformed")
    return ledger


def _validate_extension_ledger(
    ledger: object,
    queue: VoiceGenerationQueue,
    *,
    base_queue: str | PathLike[str] | None,
) -> TypeGuard[QueueExtensionLedger]:
    required = {
        "schema",
        "schema_version",
        "base_queue_sha256",
        "extension_queue_sha256",
        "base_item_count",
        "added_item_count",
        "added_items",
        "extension_id",
    }
    if (
        not isinstance(ledger, dict)
        or set(ledger) != required
        or ledger.get("schema") != SCHEMA
        or not has_schema_version(ledger, SCHEMA_VERSION)
    ):
        return False
    body = {key: value for key, value in ledger.items() if key != "extension_id"}
    if ledger.get("extension_id") != _document_sha256(body, "ledger"):
        raise QueueExtensionError("Generation queue extension identity changed")
    base_sha256 = _sha256(ledger.get("base_queue_sha256"), "Base queue SHA-256")
    _sha256(ledger.get("extension_queue_sha256"), "Extension queue SHA-256")
    if queue.metadata.get("source_generation_queue_sha256") != base_sha256:
        raise QueueExtensionError("Generation queue base provenance changed")
    added = ledger.get("added_items")
    if not isinstance(added, list) or not added:
        raise QueueExtensionError("Generation queue extension adds no items")
    added_by_id: dict[str, str] = {}
    for record in added:
        if not isinstance(record, dict) or set(record) != {"queue_id", "item_sha256"}:
            raise QueueExtensionError("Generation queue added-item ledger is malformed")
        queue_id = record.get("queue_id")
        if not isinstance(queue_id, str) or not queue_id or queue_id in added_by_id:
            raise QueueExtensionError("Generation queue added IDs are invalid")
        added_by_id[queue_id] = _sha256(
            record.get("item_sha256"), "Added queue item SHA-256"
        )
    observed = {item.queue_id: item.document for item in queue.items}
    if set(added_by_id) - set(observed):
        raise QueueExtensionError("Generation queue added item is absent")
    for queue_id, digest in added_by_id.items():
        if _document_sha256(observed[queue_id], f"item {queue_id!r}") != digest:
            raise QueueExtensionError("Generation queue added item changed")
    base_ids = set(observed) - set(added_by_id)
    if (
        type(ledger.get("added_item_count")) is not int
        or ledger.get("added_item_count") != len(added_by_id)
        or type(ledger.get("base_item_count")) is not int
        or ledger.get("base_item_count") != len(base_ids)
    ):
        raise QueueExtensionError("Generation queue extension counts changed")
    if base_queue is not None:
        base_path = Path(base_queue).expanduser().resolve()
        try:
            base, _ = load_stable_generation_queue(
                base_path, expected_sha256=base_sha256
            )
        except BulkGenerationError as error:
            raise QueueExtensionError(
                f"Generation queue extension base changed or is invalid: {error}"
            ) from (error.__cause__ or error)
        expected = {item.queue_id: item.document for item in base.items}
        if expected != {queue_id: observed[queue_id] for queue_id in base_ids}:
            raise QueueExtensionError("Generation queue changed or removed base items")
    return True


def workspace_queue_extension(
    queue_path: str | PathLike[str], *, base_queue: str | PathLike[str]
) -> dict[str, object]:
    """Build the compact workspace binding for one validated target queue."""
    path = Path(queue_path).expanduser().resolve()
    try:
        queue, queue_sha256 = load_stable_generation_queue(path)
    except BulkGenerationError as error:
        raise QueueExtensionError(str(error)) from (error.__cause__ or error)
    ledger = _validated_queue_ledger(queue, base_queue=base_queue)
    _assert_queue_source(path, queue_sha256, "target")
    return {
        "schema": WORKSPACE_SCHEMA,
        "schema_version": WORKSPACE_VERSION,
        "base_queue_path": "provenance/seed-generation-queue.jsonl",
        "queue_path": "inputs/generation-queue.jsonl",
        "queue_sha256": queue_sha256,
        "base_queue_sha256": ledger["base_queue_sha256"],
        "extension_queue_sha256": ledger["extension_queue_sha256"],
        "extension_id": ledger["extension_id"],
        "added_item_count": ledger["added_item_count"],
        "added_queue_ids": sorted(
            record["queue_id"] for record in ledger["added_items"]
        ),
    }


def _assert_queue_source(path: Path, expected_sha256: str, label: str) -> None:
    if _file_sha256(path) != expected_sha256:
        raise QueueExtensionError(f"Generation queue extension {label} changed")


def _story_order_key(document: dict[str, object]) -> tuple[int, int, int, str, str]:
    return (
        _integer_order(document.get("collection_order")),
        _integer_order(document.get("story_order")),
        _integer_order(document.get("sequence")),
        str(document.get("line_id") or ""),
        str(document.get("queue_id") or ""),
    )


def _integer_order(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 2**63 - 1


def _sha256(value: object, label: str) -> str:
    if not is_lowercase_sha256(value):
        raise QueueExtensionError(f"{label} is invalid")
    assert isinstance(value, str)
    return value


__all__ = [
    "FIELD",
    "QueueExtensionError",
    "publish_additive_generation_queue",
    "validate_additive_generation_queue",
    "workspace_queue_extension",
]
