"""Portable PID validation, process liveness, and process start identity."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from os import name as native_os
from subprocess import run as run_process
from typing import Literal, SupportsInt, TypeGuard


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
