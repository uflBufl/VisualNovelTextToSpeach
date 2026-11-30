"""Copy a current test child's Apple crash report into its private failure bundle."""

from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import time
from datetime import datetime
from pathlib import Path

_WAIT_SECONDS = 4.0
_POLL_SECONDS = 0.2
_MAX_REPORT_BYTES = 8 * 1024 * 1024


def _in_run(value: str, started_at: float) -> bool:
    # Apple's procLaunch can have four fractional digits while time.time()
    # resolves microseconds. Compare at the precision recorded in the report.
    if not isinstance(value, str):
        return False
    stamp, zone = value.rsplit(" ", 1)
    fraction = stamp.partition(".")[2]
    pattern = "%Y-%m-%d %H:%M:%S.%f %z" if fraction else "%Y-%m-%d %H:%M:%S %z"
    recorded = datetime.strptime(f"{stamp} {zone}", pattern).timestamp()
    return recorded + math.pow(0.1, len(fraction)) > started_at


def _belongs_to_child(data: bytes, suffix: str, pid: int, started_at: float) -> bool:
    content = data.decode("utf-8")
    if suffix == ".ips":
        header_line, _, body = content.partition("\n")
        metadata = json.loads(header_line)
        if not isinstance(metadata, dict) or str(metadata.get("bug_type")) != "309":
            return False
        report = json.loads(body)
        if not isinstance(report, dict):
            return False
        return (
            type(report.get("pid")) is int
            and report["pid"] == pid
            and _in_run(report["procLaunch"], started_at)
            and _in_run(report["captureTime"], started_at)
        )
    # Legacy headers contain blank lines, but identity stays near the beginning.
    header = content[:16384]
    process = re.search(r"^Process:\s+[^\r\n]+\[(\d+)\]\s*$", header, re.MULTILINE)
    captured = re.search(r"^Date/Time:\s+([^\r\n]+)$", header, re.MULTILINE)
    return bool(
        process
        and captured
        and int(process[1]) == pid
        and _in_run(captured[1].strip(), started_at)
    )


def _read_report(path: Path, started_at: float) -> bytes | None:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or metadata.st_mtime < started_at
            or not 0 < metadata.st_size <= _MAX_REPORT_BYTES
        ):
            return None
        data = stream.read(_MAX_REPORT_BYTES + 1)
        return data if len(data) <= _MAX_REPORT_BYTES else None


def copy_macos_test_crash_report(
    pid: int, started_at: float, destination: Path
) -> Path | None:
    """Wait briefly for this run's report; never print or collect unrelated reports.

    ``started_at`` is wall-clock time captured immediately before spawning the child.
    ``destination`` is the existing private failure-bundle directory.
    Diagnostic collection is best effort and must not replace the test result.
    """
    if sys.platform != "darwin" or pid <= 0:
        return None
    reports = Path.home() / "Library" / "Logs" / "DiagnosticReports"
    deadline = time.monotonic() + _WAIT_SECONDS
    while True:
        try:
            if reports.is_symlink():
                return None
            with os.scandir(reports) as entries:
                for entry in entries:
                    if time.monotonic() >= deadline:
                        return None
                    path = Path(entry.path)
                    if path.suffix not in (".ips", ".crash"):
                        continue
                    try:
                        data = _read_report(path, started_at)
                        if data is None or not _belongs_to_child(
                            data, path.suffix, pid, started_at
                        ):
                            continue
                        target = destination / ("macos-test-crash" + path.suffix)
                        descriptor = os.open(
                            target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                        )
                        try:
                            with os.fdopen(descriptor, "wb") as stream:
                                stream.write(data)
                        except OSError:
                            target.unlink(missing_ok=True)
                            raise
                        return target
                    except OSError, ValueError, KeyError, TypeError, RecursionError:
                        continue
        except FileNotFoundError:
            pass
        except OSError:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(_POLL_SECONDS, remaining))
