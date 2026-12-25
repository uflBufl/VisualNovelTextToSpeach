"""Verify native speech process ownership and rollback with real Win32 handles."""

import ctypes
import subprocess
import sys
import time
import unittest
from ctypes import wintypes
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vntts.speech.backends import native_process

_ACQUISITIONS = {
    "CreateJobObjectW": "job",
    "OpenProcess": "process",
    "CreateToolhelp32Snapshot": "snapshot",
    "OpenThread": "thread",
}
_INVALID_HANDLE = wintypes.HANDLE(-1).value
_ERROR_INVALID_HANDLE = 6
_HANDLE_FLAG_PROTECT_FROM_CLOSE = 2


@unittest.skipUnless(sys.platform == "win32", "Windows Job Object semantics")
class WindowsNativeProcessTests(unittest.TestCase):
    def setUp(self):
        self.marker = Path(self.enterContext(TemporaryDirectory())) / "ready"
        self.process = None
        self.kernel = native_process._load_kernel32()
        self.kernel.GetHandleInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        self.kernel.GetHandleInformation.restype = wintypes.BOOL
        self.kernel.SetHandleInformation.argtypes = [
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        self.kernel.SetHandleInformation.restype = wintypes.BOOL
        self.raw_close = self.kernel.CloseHandle
        self.open_handles = {}
        self.closed_roles = set()
        self.close_failure = None
        self.enterContext(
            patch.object(native_process, "_load_kernel32", return_value=self.kernel)
        )
        self.enterContext(
            patch.object(native_process, "launch_process", self._create_process)
        )
        for name, role in _ACQUISITIONS.items():
            self.enterContext(
                patch.object(
                    self.kernel,
                    name,
                    self._capture_handle(getattr(self.kernel, name), role),
                )
            )
        self.enterContext(patch.object(self.kernel, "CloseHandle", self._close_handle))
        self.addCleanup(self._reap_test_handles)

    def _capture_handle(self, acquire, role):
        def capture(*args):
            handle = acquire(*args)
            if handle and handle != _INVALID_HANDLE:
                self.open_handles[handle] = role
            return handle

        return capture

    def _handle_is_valid(self, handle):
        flags = wintypes.DWORD()
        return bool(self.kernel.GetHandleInformation(handle, ctypes.byref(flags)))

    def _close_handle(self, handle):
        role = self.open_handles[handle]
        if self.close_failure is not None:
            result = self.close_failure(role, handle)
            if result is not None:
                return result
        result = self.raw_close(handle)
        if result:
            self.assertFalse(self._handle_is_valid(handle), role)
            del self.open_handles[handle]
            self.closed_roles.add(role)
        return result

    def _reap_test_handles(self):
        for handle in self.open_handles:
            if self._handle_is_valid(handle):
                self.raw_close(handle)

    @staticmethod
    def _reap_test_process(process):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)

    def _create_process(self, *args, **kwargs):
        self.process = subprocess.Popen(*args, **kwargs)
        self.addCleanup(self._reap_test_process, self.process)
        return self.process

    def _launch(self):
        return native_process._launch_owned_process(
            [
                sys.executable,
                "-c",
                "import sys, time; from pathlib import Path; "
                "Path(sys.argv[1]).touch(); time.sleep(60)",
                str(self.marker),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=None,
            creationflags=0,
        )

    def _wait_until_running(self):
        deadline = time.monotonic() + 10
        while not self.marker.exists():
            self.assertIsNone(self.process.poll())
            self.assertLess(
                time.monotonic(), deadline, "Child never reached its entry point"
            )
            time.sleep(0.01)

    def _assert_rolled_back(self, *, ran=False):
        # A recorded return code means rollback itself completed the bounded wait.
        self.assertIsNotNone(self.process.returncode)
        self.assertEqual(self.marker.exists(), ran)
        self.assertFalse(self.open_handles)

    def _fail_close_once(self, target, *, first_wait_for_child=False):
        failures = []

        def fail_target_once(role, handle):
            if role != target or failures:
                return None
            if first_wait_for_child:
                self._wait_until_running()
            protect = _HANDLE_FLAG_PROTECT_FROM_CLOSE
            self.assertTrue(self.kernel.SetHandleInformation(handle, protect, protect))
            try:
                closed = self.raw_close(handle)
                error = ctypes.get_last_error()
                self.assertFalse(closed)
                self.assertTrue(self._handle_is_valid(handle))
                self.assertNotEqual(error, _ERROR_INVALID_HANDLE)
                failures.append(error)
            finally:
                self.assertTrue(self.kernel.SetHandleInformation(handle, protect, 0))
            ctypes.set_last_error(error)
            return closed

        self.close_failure = fail_target_once
        return failures

    def test_limit_preparation_failure_never_acquires_job(self):
        primary = MemoryError("job limit allocation failed")
        with (
            patch.object(native_process, "_ExtendedLimits", side_effect=primary),
            patch.object(
                self.kernel, "CreateJobObjectW", wraps=self.kernel.CreateJobObjectW
            ) as create,
            self.assertRaises(MemoryError) as raised,
        ):
            self._launch()
        self.assertIs(raised.exception, primary)
        create.assert_not_called()
        self._assert_rolled_back()

    def test_real_win32_failures_stop_the_suspended_child_and_release_handles(self):
        configurations = (
            (
                "SetInformationJobObject",
                lambda job, _, buf, size: (job, -1, buf, size),
                {"job"},
            ),
            (
                "AssignProcessToJobObject",
                lambda job, _: (job, None),
                {"job", "process"},
            ),
            (
                "Thread32First",
                lambda _, entry: (None, entry),
                {"job", "process", "snapshot"},
            ),
            ("ResumeThread", lambda _: (None,), set(_ACQUISITIONS.values())),
        )
        for operation, invalid_args, expected_closed in configurations:
            with self.subTest(operation=operation):
                real_call = getattr(self.kernel, operation)
                self.closed_roles.clear()
                actual_errors = []

                def fail_native_call(*args):
                    result = real_call(*invalid_args(*args))
                    actual_errors.append(ctypes.get_last_error())
                    return result

                with (
                    patch.object(self.kernel, operation, fail_native_call),
                    self.assertRaises(OSError) as raised,
                ):
                    self._launch()
                self.assertEqual(actual_errors, [raised.exception.winerror])
                self.assertEqual(self.closed_roles, expected_closed)
                self._assert_rolled_back()

    def test_assignment_error_survives_failed_process_and_job_handle_closes(self):
        process_errors = self._fail_close_once("process")
        fail_process = self.close_failure
        job_errors = self._fail_close_once("job")
        fail_job = self.close_failure
        real_assign = self.kernel.AssignProcessToJobObject
        assignment_errors = []

        def fail_assignment(job, _):
            result = real_assign(job, None)
            assignment_errors.append(ctypes.get_last_error())
            return result

        def fail_close(role, handle):
            return (
                fail_process(role, handle)
                if role == "process"
                else fail_job(role, handle)
            )

        self.close_failure = fail_close
        with (
            patch.object(self.kernel, "AssignProcessToJobObject", fail_assignment),
            self.assertLogs("vntts.cleanup", "ERROR"),
            self.assertRaises(OSError) as raised,
        ):
            self._launch()
        error = raised.exception
        self.assertEqual(assignment_errors, [error.winerror])
        self.assertEqual(
            error.__notes__,
            [
                f"Native speech process handle close failed: {ctypes.WinError(process_errors[0])}",
                f"Native speech Job Object handle close failed: {ctypes.WinError(job_errors[0])}",
            ],
        )
        self.assertEqual(self.closed_roles, {"process", "job"})
        self._assert_rolled_back()

    def test_close_failure_after_resume_reaps_the_running_child(self):
        for role in ("thread", "snapshot"):
            with self.subTest(role=role):
                self.marker.unlink(missing_ok=True)
                self.closed_roles.clear()
                failures = self._fail_close_once(role, first_wait_for_child=True)
                with self.assertRaises(OSError) as raised:
                    self._launch()
                self.assertEqual(failures, [raised.exception.winerror])
                self.assertEqual(self.closed_roles, set(_ACQUISITIONS.values()))
                self._assert_rolled_back(ran=True)

    def test_job_close_keeps_ownership_when_the_handle_is_still_valid(self):
        failures = self._fail_close_once("job")
        process, job = self._launch()
        self._wait_until_running()
        with self.assertRaises(OSError) as raised:
            job.close()
        self.assertEqual(failures, [raised.exception.winerror])
        self.assertIsNone(process.poll())
        job.close()
        job.close()
        process.wait(timeout=2)
        self.assertEqual(self.closed_roles, set(_ACQUISITIONS.values()))
        self._assert_rolled_back(ran=True)

    def test_job_close_reports_and_releases_an_already_invalid_handle(self):
        process, job = self._launch()
        self._wait_until_running()
        (handle,) = self.open_handles
        self.assertTrue(self.raw_close(handle))
        with self.assertRaises(OSError) as raised:
            job.close()
        self.assertEqual(raised.exception.winerror, _ERROR_INVALID_HANDLE)
        job.close()
        self.assertFalse(self._handle_is_valid(handle))
        del self.open_handles[handle]
        process.wait(timeout=2)
        self._assert_rolled_back(ran=True)
