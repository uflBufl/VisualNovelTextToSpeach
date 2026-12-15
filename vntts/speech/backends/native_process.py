"""Own the native speech server and its Windows job for the process lifetime."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path
from subprocess import Popen as launch_process
from typing import BinaryIO

from vntts.cleanup import attempt_cleanup

_CREATE_SUSPENDED = 0x00000004
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_TH32CS_SNAPTHREAD = 0x00000004
_THREAD_SUSPEND_RESUME = 0x0002
_PROCESS_ASSIGN_JOB = 0x0101


if sys.platform == "win32":
    from ctypes import wintypes

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("per_process_time", ctypes.c_longlong),
            ("per_job_time", ctypes.c_longlong),
            ("limit_flags", wintypes.DWORD),
            ("minimum_working_set", ctypes.c_size_t),
            ("maximum_working_set", ctypes.c_size_t),
            ("active_process_limit", wintypes.DWORD),
            ("affinity", ctypes.c_size_t),
            ("priority_class", wintypes.DWORD),
            ("scheduling_class", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("read_operations", ctypes.c_ulonglong),
            ("write_operations", ctypes.c_ulonglong),
            ("other_operations", ctypes.c_ulonglong),
            ("read_bytes", ctypes.c_ulonglong),
            ("write_bytes", ctypes.c_ulonglong),
            ("other_bytes", ctypes.c_ulonglong),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("basic", _BasicLimits),
            ("io", _IoCounters),
            ("process_memory_limit", ctypes.c_size_t),
            ("job_memory_limit", ctypes.c_size_t),
            ("peak_process_memory", ctypes.c_size_t),
            ("peak_job_memory", ctypes.c_size_t),
        ]

    class _ThreadEntry(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("usage", wintypes.DWORD),
            ("thread_id", wintypes.DWORD),
            ("owner_process_id", wintypes.DWORD),
            ("base_priority", wintypes.LONG),
            ("priority_delta", wintypes.LONG),
            ("flags", wintypes.DWORD),
        ]

    class _WindowsKillOnCloseJob:
        def __init__(self, process: subprocess.Popen[bytes]) -> None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [
                wintypes.HANDLE,
                wintypes.HANDLE,
            ]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.OpenProcess.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.CreateToolhelp32Snapshot.argtypes = [
                wintypes.DWORD,
                wintypes.DWORD,
            ]
            kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            kernel32.Thread32First.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ThreadEntry),
            ]
            kernel32.Thread32First.restype = wintypes.BOOL
            kernel32.Thread32Next.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ThreadEntry),
            ]
            kernel32.Thread32Next.restype = wintypes.BOOL
            kernel32.OpenThread.argtypes = [
                wintypes.DWORD,
                wintypes.BOOL,
                wintypes.DWORD,
            ]
            kernel32.OpenThread.restype = wintypes.HANDLE
            kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
            kernel32.ResumeThread.restype = wintypes.DWORD
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                raise ctypes.WinError(ctypes.get_last_error())
            self._kernel32 = kernel32
            self._handle = handle
            limits = _ExtendedLimits()
            limits.basic.limit_flags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            try:
                if not kernel32.SetInformationJobObject(
                    handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._assign_process(process)
                self._resume_process_thread(process)
            except BaseException:
                self.close()
                raise

        def _assign_process(self, process: subprocess.Popen[bytes]) -> None:
            process_handle = self._kernel32.OpenProcess(
                _PROCESS_ASSIGN_JOB, False, process.pid
            )
            if not process_handle:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                if not self._kernel32.AssignProcessToJobObject(
                    self._handle, process_handle
                ):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                self._kernel32.CloseHandle(process_handle)

        def _resume_process_thread(self, process: subprocess.Popen[bytes]) -> None:
            snapshot = self._kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPTHREAD, 0)
            if snapshot == wintypes.HANDLE(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                entry = _ThreadEntry(size=ctypes.sizeof(_ThreadEntry))
                found = self._kernel32.Thread32First(snapshot, ctypes.byref(entry))
                while found and entry.owner_process_id != process.pid:
                    found = self._kernel32.Thread32Next(snapshot, ctypes.byref(entry))
                if not found:
                    raise RuntimeError(
                        "Unable to find the suspended MOSS process thread"
                    )
                thread = self._kernel32.OpenThread(
                    _THREAD_SUSPEND_RESUME, False, entry.thread_id
                )
                if not thread:
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    if self._kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                        raise ctypes.WinError(ctypes.get_last_error())
                finally:
                    self._kernel32.CloseHandle(thread)
            finally:
                self._kernel32.CloseHandle(snapshot)

        def close(self) -> None:
            if self._handle is not None:
                self._kernel32.CloseHandle(self._handle)
                self._handle = None


else:

    class _WindowsKillOnCloseJob:
        def __init__(self, process: subprocess.Popen[bytes]) -> None:
            raise RuntimeError("Windows Job Objects require Windows")

        def close(self) -> None:
            pass


def _launch_owned_process(
    command: list[str],
    *,
    stdin: BinaryIO | int | None,
    stdout: BinaryIO | int | None,
    stderr: BinaryIO | int | None,
    cwd: str | Path | None,
    creationflags: int,
) -> tuple[subprocess.Popen[bytes], _WindowsKillOnCloseJob | None]:
    if sys.platform != "win32":
        return (
            launch_process(
                command,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                cwd=cwd,
                creationflags=creationflags,
            ),
            None,
        )
    process = launch_process(
        command,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        cwd=cwd,
        creationflags=creationflags | _CREATE_SUSPENDED,
    )
    try:
        return process, _WindowsKillOnCloseJob(process)
    except BaseException as error:
        attempt_cleanup(
            process.kill,
            description="Native speech process kill",
            primary_error=error,
        )
        attempt_cleanup(
            lambda: process.wait(timeout=2),
            description="Native speech process wait",
            primary_error=error,
        )
        raise
