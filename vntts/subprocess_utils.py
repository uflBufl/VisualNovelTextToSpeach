"""Small shared helpers for captured subprocesses."""

import subprocess
import sys
from contextlib import ExitStack, suppress

_SHUTDOWN_TIMEOUT = 5


def terminate_process(
    process: subprocess.Popen[str] | subprocess.Popen[bytes],
    *,
    timeout: float = _SHUTDOWN_TIMEOUT,
) -> None:
    with suppress(OSError):
        process.terminate()
    try:
        process.communicate(timeout=timeout)
        return
    except subprocess.TimeoutExpired, OSError, ValueError:
        pass
    with suppress(OSError):
        process.kill()
    # Kill is the strongest local action; leave OS cleanup rather than hanging.
    with suppress(subprocess.TimeoutExpired, OSError):
        process.wait(timeout=timeout)


def terminate_running_process(
    process: subprocess.Popen[str] | subprocess.Popen[bytes],
) -> bool:
    """Return whether the child was still running when cleanup began."""
    if process.poll() is not None:
        return False
    terminate_process(process)
    return True


def close_captured_pipes(
    process: subprocess.Popen[str] | subprocess.Popen[bytes],
) -> None:
    """Release pipes still owned by a captured command after interrupted I/O."""
    pipes = [
        pipe
        for pipe in (process.stdin, process.stdout, process.stderr)
        if pipe is not None and not pipe.closed
    ]
    if not pipes:
        return
    if sys.platform == "win32":
        # A timed communicate() can leave threads holding the pipe locks.
        # Let it join its own threads with a deadline instead of blocking in close().
        process.communicate(timeout=_SHUTDOWN_TIMEOUT)
        return
    with ExitStack() as stack:
        for pipe in pipes:
            stack.callback(pipe.close)


def finish_captured_process(
    process: subprocess.Popen[str] | subprocess.Popen[bytes],
) -> bool:
    """Return whether cleanup stopped a live child owned by this caller."""
    running = terminate_running_process(process)
    # poll() can reap a child before communicate(). On Windows a live child's
    # termination already spent its bounded wait on the I/O threads.
    if not running or sys.platform != "win32":
        close_captured_pipes(process)
    return running and process.returncode is not None


def last_output_line(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return next(
        (line.strip() for line in reversed(value.splitlines()) if line.strip()), None
    )


__all__ = [
    "close_captured_pipes",
    "finish_captured_process",
    "last_output_line",
    "terminate_process",
    "terminate_running_process",
]
