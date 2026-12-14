"""Persistent Python stacks and Windows abort locations for support reports."""

import faulthandler
import logging
import os
import re
import stat
import sys
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypedDict

from vntts.path_safety import open_regular_binary

_MAX_BYTES = 512 * 1024
_MAX_FAULTS = 4
_MAX_THREADS = 32
_MAX_FRAMES = 64
_descriptor: int | None = None
_path: Path | None = None
_recording_error: str | None = None
_native_abort_enabled = False
_native_abort_error: str | None = None
# The Windows handler appends one bounded line immediately before chaining to
# faulthandler. A complete native record can survive even if Python cannot dump.
_FAULT = re.compile(
    r"^VNTTS-ABORT-1 (?P<time>[0-9a-f]{16})"
    r"(?P<stack>(?: (?:[A-Za-z0-9_.?-]{1,64}\+[0-9a-f]{8}|\?)){0,64})"
    r"(?P<more>!?)\r?\n(?P<python>Fatal Python error: Aborted\r?$)?"
    r"|^(?:Fatal Python error:|Windows fatal exception:)[^\r\n]{0,512}\r?$",
    re.M,
)
# An arbitrary installed DLL can have a personal filename. Keep only known
# runtime modules in the ZIP, retaining frame order and image-relative offsets.
_PUBLIC_MODULE = re.compile(
    r"(?:ucrtbase|msvcrt|vcruntime140(?:_1)?|msvcp140(?:_[12])?|ntdll|kernel32|"
    r"kernelbase|user32|win32u|combase|ole32|gdi32|python3(?:\d{1,2}t?)?|"
    r"pyside6(?:\.abi3)?|shiboken6(?:\.abi3)?|qwindows|torch_cpu|torch_python|"
    r"Qt6(?:Core|Gui|Widgets|Svg|Network|Multimedia|OpenGL|Qml|Quick))\.dll"
    r"|(?:QtCore|QtGui|QtWidgets|QtSvg|QtNetwork|QtMultimedia|Shiboken|"
    r"_windows_crash)(?:\.cp3\d{1,2}t?-win_amd64)?\.pyd"
    r"|(?:pythonw?|vntts-app|VisualNovelTextToSpeech)\.exe",
    re.I | re.ASCII,
)
_THREAD = re.compile(
    r"^((?:Current thread|Thread) 0x[0-9a-f]+(?: \[[^\r\n]*\])?|Stack)"
    r" \(most recent call first\):[^\r\n]*\r?$",
    re.M | re.I,
)
_FRAME = re.compile(r'\s*File "([^\r\n]{1,500})", line ([0-9]{1,10}) in (.+)')
_FUNCTION = re.compile(
    r"(?:[A-Za-z_][A-Za-z0-9_]{0,159}|"
    r"<(?:module|lambda|listcomp|dictcomp|setcomp|genexpr)>)"
)


class _Frame(TypedDict):
    file: str
    function: str
    line: int


def configure_fatal_crash_log(path: Path) -> None:
    """Own one append-only descriptor until OS exit, including native teardown."""
    global _descriptor, _path, _recording_error
    if _descriptor is not None:
        return
    _path = path
    descriptor = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            path,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_APPEND
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_BINARY", 0),
            0o600,
        )
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError("Fatal stack recording requires a regular file")
        faulthandler.enable(descriptor, all_threads=True, c_stack=False)
    except (OSError, RuntimeError) as error:
        if descriptor is not None:
            os.close(descriptor)
        _recording_error = type(error).__name__
        logging.getLogger(__name__).warning(
            "Fatal stack recording is unavailable (%s)", _recording_error
        )
        return
    _descriptor, _recording_error = descriptor, None
    # Closing or rotating this descriptor can redirect the handler to another file.
    if sys.platform == "win32":
        _enable_native_abort(descriptor)


def _enable_native_abort(descriptor: int) -> None:
    global _native_abort_enabled, _native_abort_error
    try:
        from vntts._windows_crash import install

        install(descriptor)
    except (ImportError, OSError, RuntimeError) as error:
        # Older editable installs may not have rebuilt the extension yet.
        _native_abort_error = type(error).__name__
        logging.getLogger(__name__).warning(
            "Windows abort stack recording is unavailable (%s)", _native_abort_error
        )
    else:
        _native_abort_enabled = True
        _native_abort_error = None


def _native_abort(header: re.Match[str]) -> dict[str, object]:
    try:
        recorded_at = datetime(1601, 1, 1, tzinfo=UTC) + timedelta(
            microseconds=int(header["time"], 16) // 10
        )
    except OverflowError:
        return {}
    frames = []
    for location in header["stack"].split():
        name, _, offset = location.partition("+")
        frames.append(
            {
                "module": name if _PUBLIC_MODULE.fullmatch(name) else "<external>",
                "rva": f"0x{offset}" if offset else None,
            }
        )
    return {
        "recorded_at": recorded_at.isoformat(),
        "native_stack": frames,
        "native_stack_truncated": bool(header["more"]),
    }


def _frame(line: str) -> _Frame | None:
    match = _FRAME.fullmatch(line)
    if match is None or not _FUNCTION.fullmatch(match[3]):
        return None
    line_number = int(match[2])
    if not 0 <= line_number < 2**31:
        return None
    source = re.search(
        r"(?:^|/)((?:vntts|scripts|tests)/(?:[A-Za-z_][A-Za-z0-9_]*/)*"
        r"[A-Za-z_][A-Za-z0-9_]*\.py)$",
        match[1].replace("\\", "/"),
    )
    return {
        "file": source[1] if source else "<external>",
        "function": match[3],
        "line": line_number,
    }


def _frames(text: str) -> tuple[list[_Frame], bool]:
    frames = []
    for line in text.splitlines():
        frame = _frame(line)
        if frame is not None:
            frames.append(frame)
            if len(frames) > _MAX_FRAMES:
                break
    return frames[:_MAX_FRAMES], len(frames) > _MAX_FRAMES


def _threads(text: str) -> tuple[list[dict[str, object]], bool]:
    headers = list(_THREAD.finditer(text))
    spans = [
        (header, headers[index + 1].start() if index + 1 < len(headers) else len(text))
        for index, header in enumerate(headers)
    ]
    spans.sort(key=lambda span: not span[0][1].lower().startswith(("current", "stack")))
    threads = []
    for header, end in spans[:_MAX_THREADS]:
        frames, truncated = _frames(text[header.end() : end])
        threads.append(
            {
                "current": header[1].lower().startswith(("current", "stack")),
                "frames": frames,
                "truncated": truncated,
            }
        )
    return threads, len(headers) > _MAX_THREADS


def _faults(text: str, *, input_truncated: bool) -> list[dict[str, object]]:
    headers = list(deque(_FAULT.finditer(text), maxlen=_MAX_FAULTS))
    faults = []
    if not headers and input_truncated:
        threads, _truncated = _threads(text)
        if threads:
            return [{"reason": "unknown", "threads": threads, "truncated": True}]
    reasons = {
        "segmentation fault",
        "aborted",
        "bus error",
        "illegal instruction",
        "floating-point exception",
        "access violation",
        "stack overflow",
    }
    for index, header in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        threads, truncated = _threads(text[header.end() : end])
        native = header["time"] is not None
        reason = "aborted" if native else header[0].partition(":")[2].strip().lower()
        faults.append(
            {
                "reason": reason if reason in reasons else "fatal-python-error",
                "threads": threads,
                "truncated": truncated or (native and not header["python"]),
                **(_native_abort(header) if native else {}),
            }
        )
    return faults


def fatal_crash_report() -> dict[str, object]:
    report: dict[str, object] = {
        "version": 1,
        "available": False,
        "recording_enabled": _descriptor is not None,
        "recording_error": _recording_error,
        "native_abort_recording_enabled": _native_abort_enabled,
        "native_abort_recording_error": _native_abort_error,
        "current_process_correlation_available": False,
        "native_memory_dump_included": False,
        "faults": [],
    }
    if _path is None:
        return report
    try:
        with open_regular_binary(_path) as source:
            size = source.seek(0, os.SEEK_END)
            source.seek(max(0, size - _MAX_BYTES))
            payload = source.read(_MAX_BYTES)
        if size > _MAX_BYTES:
            payload = payload.partition(b"\n")[2]
        faults = _faults(
            payload.decode("utf-8", errors="replace"), input_truncated=size > _MAX_BYTES
        )
        report.update(
            available=bool(faults), faults=faults, truncated=size > _MAX_BYTES
        )
    except FileNotFoundError:
        pass
    except OSError as error:
        report["read_error"] = type(error).__name__
    return report
