"""Leaf primitives for exclusive generation-output ownership."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Callable, TypedDict

from vntts_artifacts.text_utils import slugify

from vntts import process_status
from vntts.advisory_lock import (
    AdvisoryLockBusyError,
    exclusive_advisory_lock,
)
from vntts.authoring.authority import write_json_document_no_replace
from vntts.authoring.workspace_foundation import load_json_object
from vntts.json_types import decode_json
from vntts.path_safety import read_regular_bytes

LEASE_SCHEMA = "vntts.authoring-generation-lease"
LEASE_VERSION = 1


class GenerationLeaseDocument(TypedDict):
    schema: str
    schema_version: int
    queue_sha256: str
    pid: int
    hostname: str
    process_started_at: str | None
    lease_id: str
    started_at: str


class BulkGenerationError(RuntimeError):
    """A queue cannot be generated or resumed safely."""


class BulkGenerationSourceChangedError(BulkGenerationError):
    """A queue or synthesis control changed during a generation snapshot."""

    __module__ = "vntts.authoring.bulk_generation"


def archive_interrupted_artifact(
    output_directory: str | Path,
    source: str | Path,
    *,
    expected_payload: bytes | None = None,
) -> Path:
    """Move one abandoned output artifact into its contained recovery archive."""
    output_directory = Path(output_directory).resolve()
    source = Path(source)
    payload = read_regular_bytes(source)
    if expected_payload is not None and payload != expected_payload:
        raise BulkGenerationError(
            f"Interrupted artifact changed before recovery: {source}"
        )
    archive_root = (output_directory / "interrupted").resolve()
    try:
        archive_root.relative_to(output_directory)
    except ValueError as error:
        raise BulkGenerationError(
            "Interrupted artifact directory must stay within generation output"
        ) from error
    archive_root.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()[:12]
    stem = slugify(source.name) or "artifact"
    candidate = archive_root / f"{stem}-{digest}{source.suffix}"
    suffix = 2
    while candidate.exists():
        if read_regular_bytes(candidate) == payload:
            if (
                expected_payload is not None
                and read_regular_bytes(source) != expected_payload
            ):
                raise BulkGenerationError(
                    f"Interrupted artifact changed before recovery: {source}"
                )
            source.unlink()
            return candidate
        candidate = archive_root / f"{stem}-{digest}-{suffix}{source.suffix}"
        suffix += 1
    if expected_payload is not None and read_regular_bytes(source) != expected_payload:
        raise BulkGenerationError(
            f"Interrupted artifact changed before recovery: {source}"
        )
    os.replace(source, candidate)
    return candidate


class GenerationLease:
    """Exclusive, crash-recoverable ownership of one generated-audio directory."""

    def __init__(
        self,
        output_directory: str | Path,
        queue_sha256: str,
        *,
        process_checker: Callable[[object], bool],
        expected_previous: Mapping[str, object] | None = None,
    ) -> None:
        self.expected_previous = expected_previous
        self.output_directory = Path(output_directory)
        self.path = self.output_directory / ".generation-lease.json"
        self.queue_sha256 = queue_sha256
        self.process_checker = process_checker
        self.lease_id = secrets.token_hex(16)
        self.committed = False
        self.document: GenerationLeaseDocument | None = None
        self.interrupted_process: dict[str, object] | None = None

    def __enter__(self) -> GenerationLease:
        try:
            with exclusive_advisory_lock(self.path.with_suffix(".guard")):
                if self.expected_previous is not None and not self.path.exists():
                    raise BulkGenerationError(
                        "Cancelled generation lease is no longer current"
                    )
                if self.path.exists():
                    self._archive_previous_lease()
                lease: GenerationLeaseDocument = {
                    "schema": LEASE_SCHEMA,
                    "schema_version": LEASE_VERSION,
                    "queue_sha256": self.queue_sha256,
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "process_started_at": process_status.process_started_at(
                        os.getpid()
                    ),
                    "lease_id": self.lease_id,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }
                self.document = lease
                try:
                    write_json_document_no_replace(
                        self.path,
                        lease,
                        "generation lease",
                        error_type=BulkGenerationError,
                    )
                except BulkGenerationError as error:
                    if isinstance(error.__cause__, FileExistsError):
                        raise BulkGenerationError(
                            "Another generation process acquired the output"
                        ) from error
                    raise
        except AdvisoryLockBusyError as error:
            raise BulkGenerationError(
                "Another generation process acquired the output"
            ) from error
        return self

    def _archive_previous_lease(self) -> None:
        try:
            lease_payload = read_regular_bytes(self.path)
            parsed: object = decode_json(lease_payload.decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise BulkGenerationError(
                f"Unable to read generation lease {self.path}: {error}"
            ) from error
        if (
            not isinstance(parsed, dict)
            or type(parsed.get("schema_version")) is not int
            or parsed.get("schema") != LEASE_SCHEMA
            or parsed.get("schema_version") != LEASE_VERSION
            or not isinstance(parsed.get("queue_sha256"), str)
            or not process_status.is_process_id(parsed.get("pid"))
        ):
            raise BulkGenerationError(
                f"Unrecognized generation lease blocks output: {self.path}"
            )
        existing: dict[str, object] = parsed
        if self.expected_previous is not None and existing != self.expected_previous:
            raise BulkGenerationError("Cancelled generation lease ownership changed")
        same_host = existing.get("hostname") in {
            None,
            socket.gethostname(),
        }
        live = same_host and self.process_checker(existing.get("pid"))
        recorded_start = existing.get("process_started_at")
        if live and recorded_start is not None:
            actual_start = process_status.process_started_at(existing.get("pid"))
            if actual_start is not None:
                live = recorded_start == actual_start
        if not same_host or live:
            raise BulkGenerationError(
                f"Another generation process is active with PID {existing.get('pid')}"
            )
        archived = archive_interrupted_artifact(
            self.output_directory,
            self.path,
            expected_payload=lease_payload,
        )
        self.interrupted_process = {
            "lease": str(archived.resolve()),
            "lease_sha256": hashlib.sha256(lease_payload).hexdigest(),
            "pid": existing["pid"],
            "recorded_status": "running",
            "detected_status": "interrupted",
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        ownership_error: (
            BulkGenerationError | AdvisoryLockBusyError | OSError | None
        ) = None
        try:
            with exclusive_advisory_lock(
                self.path.with_suffix(".guard"), blocking=True
            ):
                current = _load_json(self.path)
                if current == self.document:
                    self.path.unlink()
                else:
                    ownership_error = BulkGenerationError(
                        "Generation lease ownership changed during the run"
                    )
        except (BulkGenerationError, AdvisoryLockBusyError, OSError) as error:
            ownership_error = error
        if ownership_error is not None and error_type is None and not self.committed:
            raise BulkGenerationError(str(ownership_error)) from ownership_error

    def assert_owned(self) -> None:
        current = _load_json(self.path)
        if current != self.document:
            raise BulkGenerationError(
                "Generation lease ownership changed during the run"
            )

    def mark_committed(self) -> None:
        """Do not report cleanup ambiguity as failure after an external commit."""
        self.committed = True


def _load_json(path: str | Path) -> dict[str, object]:
    return load_json_object(
        path,
        "generation lease",
        error_type=BulkGenerationError,
        object_label="Generation lease",
    )


__all__ = [
    "LEASE_SCHEMA",
    "LEASE_VERSION",
    "BulkGenerationError",
    "BulkGenerationSourceChangedError",
    "GenerationLeaseDocument",
    "GenerationLease",
    "archive_interrupted_artifact",
]
