"""Reconnect inherited worker pipes when Windows starts Python without a console."""

import ctypes
import os
import sys
from ctypes import wintypes

from vntts.cleanup import attempt_cleanup


def restore_worker_stdio(*, include_stdin: bool = False) -> None:
    streams = [("stdout", -11, "w"), ("stderr", -12, "w")]
    if include_stdin:
        streams.append(("stdin", -10, "r"))
    if sys.platform != "win32" or all(
        getattr(sys, name) is not None for name, _, _ in streams
    ):
        return

    import _winapi
    import msvcrt

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = (wintypes.DWORD,)
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.GetFileType.argtypes = (wintypes.HANDLE,)
    kernel32.GetFileType.restype = wintypes.DWORD

    for name, identifier, mode in streams:
        if getattr(sys, name) is not None:
            continue
        handle = kernel32.GetStdHandle(identifier)
        if (
            handle in (None, ctypes.c_void_p(-1).value)
            or kernel32.GetFileType(handle) != 3
        ):
            continue
        # GetStdHandle borrows a process handle; the Python stream owns only a duplicate.
        process = _winapi.GetCurrentProcess()
        duplicate = _winapi.DuplicateHandle(
            process, handle, process, 0, False, _winapi.DUPLICATE_SAME_ACCESS
        )
        try:
            access = os.O_RDONLY if mode == "r" else os.O_WRONLY
            descriptor = msvcrt.open_osfhandle(
                duplicate, access | os.O_BINARY | os.O_NOINHERIT
            )
        except BaseException as error:
            attempt_cleanup(
                lambda: _winapi.CloseHandle(duplicate),
                description="Worker pipe handle cleanup",
                primary_error=error,
            )
            raise
        try:
            stream = os.fdopen(descriptor, mode, buffering=1, errors="backslashreplace")
        except BaseException as error:
            attempt_cleanup(
                lambda: os.close(descriptor),
                description="Worker pipe descriptor cleanup",
                primary_error=error,
            )
            raise
        setattr(sys, name, stream)
