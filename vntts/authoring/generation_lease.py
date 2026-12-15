"""Leaf primitives for exclusive generation-output ownership."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from os import name as native_os
from pathlib import Path
from subprocess import run as run_process
from types import TracebackType
from typing import Callable, Literal, SupportsInt, TypedDict, TypeGuard

from vntts_artifacts.text_utils import slugify

from vntts.authoring.advisory_lock import (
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


def is_process_id(value: object) -> TypeGuard[int]:
    return type(value) is int and 0 < value <= 0xFFFFFFFF


def is_native_process_id(value: object) -> TypeGuard[int]:
    return is_process_id(value) and (native_os == "nt" or value <= 0x7FFFFFFF)


def inspect_process_status(pid: object) -> Literal["live", "dead", "unknown"]:
    """Return ``live``, ``dead`` or ``unknown`` without changing the process."""
    process_id = _process_id(pid)
    if process_id is None:
        return "unknown"
    if native_os == "nt":
        return _inspect_windows_process(process_id)
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return "dead"
    except PermissionError, OSError:
        return "unknown"
    return "live"


def process_is_alive(pid: object) -> bool:
    """Fail closed for ownership checks when liveness cannot be inspected."""
    return inspect_process_status(pid) != "dead"


def _inspect_windows_process(pid: int) -> Literal["live", "dead", "unknown"]:
    # On Windows signal zero can send a console control event. Query the handle.
    import ctypes
    from ctypes import wintypes

    process_query_limited_information = 0x1000
    still_active = 259
    error_access_denied = 5
    error_invalid_parameter = 87
    kernel32 = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    )
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL

    handle = kernel32.OpenProcess(process_query_limited_information, False, pid)
    if not handle:
        error = getattr(ctypes, "get_last_error")()
        if error == error_invalid_parameter:
            return "dead"
        if error == error_access_denied:
            return "unknown"
        return "unknown"
    try:
        exit_code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
            return "unknown"
        return "live" if exit_code.value == still_active else "dead"
    finally:
        kernel32.CloseHandle(handle)


_own_start: tuple[int, tuple[str | None, ...], str] | None = None


def process_started_at(pid: object, *, timeout: float | None = None) -> str | None:
    """Return the operating-system process start identity when inspectable."""
    global _own_start
    process_id = _process_id(pid)
    if process_id is None:
        return None
    if process_id != os.getpid() or timeout is not None:
        return _probe_process_start(process_id, timeout)
    # A fork inherits memory but gets a new PID. ps formats lstart in local
    # time, so a change of time zone or locale must invalidate its text too.
    context = (
        datetime.now().astimezone().tzname(),
        *(os.environ.get(name) for name in ("TZ", "LC_ALL", "LC_TIME", "LANG", "PATH")),
    )
    cached = _own_start
    if cached is not None and cached[0] == process_id and cached[1] == context:
        return cached[2]
    started = _probe_process_start(process_id, timeout)
    if started is not None:
        _own_start = process_id, context, started
    return started


def _probe_process_start(process_id: int, timeout: float | None) -> str | None:
    try:
        completed = run_process(
            ("ps", "-o", "lstart=", "-p", str(process_id)),
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None
    except OSError, subprocess.CalledProcessError:
        output = ""
    else:
        output = completed.stdout.strip()
    if output or native_os != "nt":
        return output or None
    # Standard Windows installations have no `ps`; retain its output when
    # available so leases written by older versions keep the same identity.
    import psutil

    try:
        return f"psutil:{psutil.Process(process_id).create_time()}"
    except psutil.Error, OSError:
        return None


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
                    "process_started_at": process_started_at(os.getpid()),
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
            or not is_process_id(parsed.get("pid"))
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
            actual_start = process_started_at(existing.get("pid"))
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


def _process_id(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(
        value, (str, bytes, bytearray, SupportsInt)
    ):
        return None
    try:
        process_id = int(value)
    except TypeError, ValueError, OverflowError:
        return None
    return process_id if is_native_process_id(process_id) else None


__all__ = [
    "LEASE_SCHEMA",
    "LEASE_VERSION",
    "BulkGenerationError",
    "BulkGenerationSourceChangedError",
    "GenerationLeaseDocument",
    "GenerationLease",
    "archive_interrupted_artifact",
    "inspect_process_status",
    "is_process_id",
    "is_native_process_id",
    "process_is_alive",
    "process_started_at",
]
