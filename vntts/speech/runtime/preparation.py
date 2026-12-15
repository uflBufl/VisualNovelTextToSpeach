"""Cancellation and captured commands shared by speech runtime preparation."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from subprocess import Popen as launch_process
from tempfile import TemporaryDirectory
from time import monotonic
from typing import TYPE_CHECKING, BinaryIO, Protocol, TypeAlias, runtime_checkable

from vntts.cleanup import attempt_cleanup, cleanup_on_exit
from vntts.speech.errors import TTSConfigurationError, TTSSynthesisError
from vntts.subprocess_utils import terminate_running_process
from vntts.windows_recording_process import RecorderJob

if TYPE_CHECKING:
    from vntts.speech.runtime.ownership import RuntimeUse

ProgressCallback: TypeAlias = Callable[[str], None]


class RuntimePreparationCancelled(TTSSynthesisError):
    """The user cancelled speech runtime preparation."""


@runtime_checkable
class CancellationToken(Protocol):
    def is_set(self) -> bool: ...


Cancellation: TypeAlias = CancellationToken | Callable[[], bool] | None


def _stop_command(process: subprocess.Popen[bytes], job: RecorderJob | None) -> None:
    # uv can launch installers: cancellation must stop those writers as well.
    if job is not None:
        with cleanup_on_exit(
            lambda: terminate_running_process(process),
            description="Speech runtime process cleanup",
        ):
            job.close()
    elif sys.platform != "win32" and type(process.pid) is int:
        with cleanup_on_exit(
            lambda: terminate_running_process(process),
            description="Speech runtime process drain",
        ):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
    else:
        terminate_running_process(process)


def check_runtime_cancelled(cancellation: Cancellation) -> None:
    if cancellation is not None:
        cancelled = (
            cancellation.is_set()
            if isinstance(cancellation, CancellationToken)
            else cancellation()
        )
        if cancelled:
            raise RuntimePreparationCancelled(
                "Speech runtime preparation cancelled. Retry when ready."
            )


@contextmanager
def _command_stderr(
    progress: ProgressCallback | None,
) -> Iterator[tuple[int | BinaryIO, BinaryIO | None]]:
    if progress is None:
        yield subprocess.PIPE, None
        return
    # Separate handles let every OS read live output without competing with communicate().
    with TemporaryDirectory(prefix="vntts-runtime-") as directory:
        path = Path(directory) / "stderr"
        with path.open("wb") as writer, path.open("rb") as reader:
            yield writer, reader


def run_runtime_command(
    command: Sequence[str],
    *,
    cancellation: Cancellation,
    environment: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    input_bytes: bytes | None = None,
    timeout: float = 1800,
    runtime_use: RuntimeUse | None = None,
    include_stderr: bool = False,
    stderr_progress: ProgressCallback | None = None,
) -> bytes:
    """Drain child output while keeping cancellation and shutdown bounded."""
    check_runtime_cancelled(cancellation)
    with _command_stderr(stderr_progress) as (stderr_target, stderr_reader):
        if runtime_use is not None:
            runtime_use.begin_launch()
        job = None
        try:
            if sys.platform == "win32":
                job = RecorderJob()
            process = launch_process(
                command,
                stdin=subprocess.PIPE
                if input_bytes is not None
                else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=stderr_target,
                env=environment,
                cwd=cwd,
                creationflags=(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0) | 0x4
                    if sys.platform == "win32"
                    else 0
                ),
                start_new_session=sys.platform != "win32",
            )
        except Exception as launch_error:
            if job is not None:
                attempt_cleanup(
                    job.close,
                    description="Speech runtime process ownership",
                    primary_error=launch_error,
                )
            if runtime_use is not None:
                attempt_cleanup(
                    lambda: runtime_use.launched(None),
                    description="Speech runtime launch reset",
                    primary_error=launch_error,
                )
            raise
        with cleanup_on_exit(
            lambda: _stop_command(process, job),
            description="Speech runtime process cleanup",
        ):
            if runtime_use is not None:
                runtime_use.launched(process)
            if job is not None:
                import psutil

                job.assign(process)
                psutil.Process(process.pid).resume()
            pending_stderr = b""

            def report_stderr(*, final: bool = False) -> None:
                nonlocal pending_stderr
                if stderr_progress is None or stderr_reader is None:
                    return
                pending_stderr += stderr_reader.read()
                lines = pending_stderr.replace(b"\r", b"\n").split(b"\n")
                pending_stderr = lines.pop()
                if final and pending_stderr:
                    lines.append(pending_stderr)
                    pending_stderr = b""
                for line in lines:
                    if line.strip():
                        stderr_progress(line.decode("utf-8", errors="replace").strip())
                pending_stderr = pending_stderr[-16384:]

            deadline = monotonic() + timeout
            while True:
                check_runtime_cancelled(cancellation)
                if monotonic() >= deadline:
                    raise TTSConfigurationError(
                        "Speech runtime preparation timed out. Retry when ready."
                    )
                try:
                    output, error = process.communicate(input_bytes, timeout=0.1)
                    report_stderr(final=True)
                    if stderr_reader is not None and (
                        include_stderr or process.returncode
                    ):
                        stderr_reader.seek(
                            0 if include_stderr else max(0, stderr_reader.tell() - 4000)
                        )
                        error = stderr_reader.read()
                    break
                except subprocess.TimeoutExpired:
                    report_stderr()
                    input_bytes = None
            if process.returncode:
                details = error.decode("utf-8", errors="replace")[-4000:].strip()
                if stderr_progress is not None:
                    failure = TTSConfigurationError(
                        "Could not install speech dependencies. See Support and logs for details."
                    )
                    if details:
                        failure.add_note(details)
                    raise failure
                raise TTSConfigurationError(
                    f"Speech runtime preparation failed. Retry when ready. {details}"
                )
            check_runtime_cancelled(cancellation)
            return output + error if include_stderr else output
