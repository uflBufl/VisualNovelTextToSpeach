import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.speech.runtime.ownership import RuntimeUse, read_record
from vntts.speech.runtime.preparation import (
    RuntimePreparationCancelled,
    run_runtime_command,
)


class RuntimePreparationTest(unittest.TestCase):
    @unittest.skipIf(sys.platform == "win32", "POSIX process groups")
    def test_cancellation_stops_installer_descendants_and_reaps_worker(self):
        native_popen = subprocess.Popen
        children = []
        with TemporaryDirectory() as directory:
            heartbeat = Path(directory) / "heartbeat"
            descendant = (
                "import pathlib,time; p=pathlib.Path(__import__('sys').argv[1]); "
                "\nwhile True:\n with p.open('a') as f: f.write('tick\\n')\n time.sleep(.01)"
            )
            worker = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable, '-c', {descendant!r}, sys.argv[1]]); "
                "time.sleep(30)"
            )

            def spawn(*args, **kwargs):
                process = native_popen(*args, **kwargs)
                children.append(process)
                return process

            with (
                patch(
                    "vntts.speech.runtime.preparation.launch_process", side_effect=spawn
                ),
                self.assertRaises(RuntimePreparationCancelled),
            ):
                run_runtime_command(
                    [sys.executable, "-c", worker, str(heartbeat)],
                    cancellation=heartbeat.exists,
                    timeout=5,
                )
            self.assertIsNotNone(children[0].poll())
            ticks = heartbeat.read_bytes()
            time.sleep(0.05)
            self.assertEqual(heartbeat.read_bytes(), ticks)

    def test_windows_job_owns_installers_before_the_worker_is_resumed(self):
        process = Mock(returncode=0, pid=123)
        process.poll.return_value = 0
        process.communicate.return_value = (b"", b"")
        actions = Mock()
        with (
            patch("psutil.Process") as identity,
            patch("vntts.speech.runtime.preparation.sys.platform", "win32"),
            patch("vntts.speech.runtime.preparation.RecorderJob") as job,
            patch(
                "vntts.speech.runtime.preparation.launch_process", return_value=process
            ) as launch,
        ):
            actions.attach_mock(job.return_value.assign, "assign")
            actions.attach_mock(identity.return_value.resume, "resume")
            run_runtime_command(["uv"], cancellation=None)
            self.assertEqual(
                [call[0] for call in actions.mock_calls], ["assign", "resume"]
            )
            self.assertTrue(launch.call_args.kwargs["creationflags"] & 0x4)
            self.assertFalse(launch.call_args.kwargs["start_new_session"])
            job.return_value.close.assert_called_once()

    def test_subprocess_cancellation_drains_and_terminates_child(self):
        cancellation = Event()
        process = Mock(returncode=None)
        process.poll.return_value = None

        def wait(*_args, **_kwargs):
            cancellation.set()
            raise subprocess.TimeoutExpired("uv", 0.1)

        process.communicate.side_effect = wait
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", return_value=process
            ),
            patch("vntts.speech.runtime.preparation.RecorderJob"),
            patch("psutil.Process"),
            patch("vntts.subprocess_utils.terminate_process") as terminate,
            self.assertRaisesRegex(TTSSynthesisError, "cancelled") as caught,
        ):
            run_runtime_command(["uv"], cancellation=cancellation)
        terminate.assert_called_once_with(process)
        self.assertIsInstance(caught.exception, RuntimePreparationCancelled)
        self.assertEqual(
            str(caught.exception),
            "Speech runtime preparation cancelled. Retry when ready.",
        )

    def test_subprocess_stderr_is_only_included_when_requested(self):
        process = Mock(returncode=0)
        process.poll.return_value = 0
        process.communicate.return_value = (b"stdout\n", b"stderr\n")
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", return_value=process
            ),
            patch("vntts.speech.runtime.preparation.RecorderJob"),
            patch("psutil.Process"),
        ):
            self.assertEqual(
                run_runtime_command(["tool"], cancellation=None), b"stdout\n"
            )
            self.assertEqual(
                run_runtime_command(["tool"], cancellation=None, include_stderr=True),
                b"stdout\nstderr\n",
            )

    def test_streams_partial_stderr_once_before_the_child_finishes(self):
        process = Mock(returncode=0)
        process.poll.return_value = 0
        chunks = iter(
            [
                b"Downloading torch (58.2MiB)\rPrepare",
                b"d 2 packages in 1s\nChecking ",
                b"runtime",
            ]
        )
        capture = []
        updates = []

        def launch(*_args, **kwargs):
            capture.append(kwargs["stderr"])
            return process

        def wait(*_args, **_kwargs):
            capture[0].write(next(chunks))
            capture[0].flush()
            if process.communicate.call_count < 3:
                # Windows' communicate() does not include captured output on timeout.
                raise subprocess.TimeoutExpired("uv", 0.1)
            return b"result", None

        process.communicate.side_effect = wait

        def progress(line):
            updates.append((line, process.communicate.call_count))

        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", side_effect=launch
            ),
            patch("vntts.speech.runtime.preparation.RecorderJob"),
            patch("psutil.Process"),
        ):
            result = run_runtime_command(
                ["uv"], cancellation=None, stderr_progress=progress
            )
        self.assertEqual(result, b"result")
        self.assertTrue(capture[0].closed)
        self.assertFalse(Path(capture[0].name).exists())
        self.assertEqual(
            updates,
            [
                ("Downloading torch (58.2MiB)", 1),
                ("Prepared 2 packages in 1s", 2),
                ("Checking runtime", 3),
            ],
        )

    def test_real_command_progress_can_cancel_the_running_installer(self):
        cancellation = Event()
        updates = []
        captures, children = [], []
        native_popen = subprocess.Popen

        def launch(*args, **kwargs):
            captures.append(kwargs["stderr"])
            child = native_popen(*args, **kwargs)
            children.append(child)
            return child

        def progress(line):
            updates.append(line)
            cancellation.set()

        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", side_effect=launch
            ),
            self.assertRaises(RuntimePreparationCancelled),
        ):
            run_runtime_command(
                [
                    sys.executable,
                    "-c",
                    "import sys,time; print('Downloading dependency', "
                    "file=sys.stderr, flush=True); time.sleep(30)",
                ],
                cancellation=cancellation,
                stderr_progress=progress,
                timeout=5,
            )
        self.assertEqual(updates, ["Downloading dependency"])
        self.assertIsNotNone(children[0].poll())
        self.assertTrue(captures[0].closed)
        self.assertFalse(Path(captures[0].name).exists())

    def test_progress_capture_preserves_command_failure_diagnostics(self):
        updates = []
        with self.assertRaisesRegex(
            TTSConfigurationError, "install speech dependencies"
        ) as failure:
            run_runtime_command(
                [
                    sys.executable,
                    "-c",
                    "import sys; print('dependency probe rejected', file=sys.stderr); "
                    "sys.exit(3)",
                ],
                cancellation=None,
                stderr_progress=updates.append,
                timeout=5,
            )
        self.assertEqual(updates, ["dependency probe rejected"])
        self.assertNotIn("dependency probe rejected", str(failure.exception))
        self.assertIn("dependency probe rejected", failure.exception.__notes__)

    def test_real_command_drains_both_pipes_and_supplies_stdin(self):
        payload = b"input" * 40000
        output = run_runtime_command(
            [
                sys.executable,
                "-c",
                "import sys; data=sys.stdin.buffer.read(); "
                "sys.stdout.buffer.write(data); sys.stderr.buffer.write(b'e' * 200000)",
            ],
            cancellation=None,
            input_bytes=payload,
            include_stderr=True,
            timeout=10,
        )
        self.assertEqual(output, payload + b"e" * 200000)

    def test_timeout_preserves_child_claim_and_stops_process(self):
        process = Mock(returncode=None)
        process.poll.return_value = None
        use = Mock()
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", return_value=process
            ),
            patch("vntts.speech.runtime.preparation.RecorderJob"),
            patch("psutil.Process"),
            patch("vntts.speech.runtime.preparation.monotonic", side_effect=(0, 2)),
            patch("vntts.subprocess_utils.terminate_process") as terminate,
            self.assertRaisesRegex(TTSConfigurationError, "timed out"),
        ):
            run_runtime_command(["tool"], cancellation=None, timeout=1, runtime_use=use)
        use.begin_launch.assert_called_once_with()
        use.launched.assert_called_once_with(process)
        terminate.assert_called_once_with(process)
        process.communicate.assert_not_called()

    def test_post_launch_registration_failure_keeps_primary_error_and_stops_child(self):
        process = Mock(returncode=None)
        process.poll.return_value = None
        primary = OSError("child claim unavailable")
        use = Mock()
        use.launched.side_effect = primary
        cleanup_error = ValueError("termination failed")
        cleanup_error.add_note("termination context")
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process", return_value=process
            ),
            patch("vntts.speech.runtime.preparation.RecorderJob"),
            patch("psutil.Process"),
            patch("vntts.speech.runtime.preparation.monotonic") as clock,
            patch(
                "vntts.subprocess_utils.terminate_process", side_effect=cleanup_error
            ) as terminate,
            self.assertRaises(OSError) as raised,
        ):
            run_runtime_command(["tool"], cancellation=None, runtime_use=use)
        self.assertIs(raised.exception, primary)
        use.launched.assert_called_once_with(process)
        clock.assert_not_called()
        terminate.assert_called_once_with(process)
        self.assertEqual(primary.__notes__[-1], "termination context")

    def test_post_launch_clock_failure_registers_and_reaps_real_child_before_claim_closure(
        self,
    ):
        self._assert_clock_failure_cleanup(exit_before_cleanup=False)

    def test_clock_failure_closes_pipes_when_child_exited_before_first_read(self):
        self._assert_clock_failure_cleanup(exit_before_cleanup=True)

    def _assert_clock_failure_cleanup(self, *, exit_before_cleanup):
        native_popen = subprocess.Popen
        children = []
        primary = OSError("clock unavailable")
        with TemporaryDirectory() as directory:
            use = RuntimeUse(Path(directory))

            def spawn(*args, **kwargs):
                child = native_popen(*args, **kwargs)
                children.append(child)
                return child

            def clock():
                self.assertEqual(use.processes, children)
                self.assertEqual(read_record(use.path)["children"], [children[0].pid])
                self.assertFalse(read_record(use.path)["launching"])
                if exit_before_cleanup:
                    self.assertEqual(children[0].wait(timeout=5), 0)
                raise primary

            script = "pass" if exit_before_cleanup else "import time; time.sleep(30)"
            try:
                with (
                    patch(
                        "vntts.speech.runtime.preparation.launch_process",
                        side_effect=spawn,
                    ),
                    patch(
                        "vntts.speech.runtime.preparation.monotonic", side_effect=clock
                    ),
                    self.assertRaises(OSError) as raised,
                ):
                    run_runtime_command(
                        [sys.executable, "-c", script],
                        cancellation=None,
                        input_bytes=b"pending input",
                        runtime_use=use,
                    )
                self.assertIs(raised.exception, primary)
                self.assertEqual(len(children), 1)
                self.assertIsNotNone(children[0].poll())
                self.assertTrue(children[0].stdin.closed)
                self.assertTrue(children[0].stdout.closed)
                self.assertTrue(children[0].stderr.closed)
                use.close()
                self.assertFalse(use.path.exists())
            finally:
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=5)
                    for pipe in (child.stdin, child.stdout, child.stderr):
                        pipe.close()
                use.close()

    def test_failed_launch_clears_launch_marker_without_claiming_child(self):
        use = Mock()
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process",
                side_effect=OSError("missing"),
            ),
            self.assertRaisesRegex(OSError, "missing"),
        ):
            run_runtime_command(["tool"], cancellation=None, runtime_use=use)
        use.begin_launch.assert_called_once_with()
        use.launched.assert_called_once_with(None)

    def test_failed_launch_preserves_spawn_error_when_reset_fails(self):
        use = Mock()
        use.launched.side_effect = OSError("launch marker unavailable")
        with (
            patch(
                "vntts.speech.runtime.preparation.launch_process",
                side_effect=OSError("missing executable"),
            ),
            self.assertRaisesRegex(OSError, "missing executable") as raised,
        ):
            run_runtime_command(["tool"], cancellation=None, runtime_use=use)

        self.assertTrue(
            any(
                "Speech runtime launch reset failed" in note
                for note in raised.exception.__notes__
            )
        )


if __name__ == "__main__":
    unittest.main()
