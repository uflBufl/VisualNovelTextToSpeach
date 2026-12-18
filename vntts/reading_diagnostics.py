"""Repeatable, bounded Reading diagnostics shared by UI and support export."""

import hashlib
import json
import math
import os
import re
import shutil
import stat
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import psutil
from vntts_artifacts.atomic_io import atomic_output_path

from vntts.cleanup import attempt_cleanup
from vntts.diagnostic_recording import (
    MAX_DIAGNOSTIC_MEDIA_BYTES,
    MAX_DIAGNOSTIC_SECONDS,
    NativeDiagnosticRecording,
)
from vntts.path_safety import open_regular_binary, safe_relative_path
from vntts.process_identity import process_fingerprint, validate_process_fingerprint
from vntts.support_timeline_acquisition import TimelineAcquisition

if TYPE_CHECKING:
    from PIL.Image import Image

    from vntts.chapter_voice_preload import ChapterDialogue
    from vntts.support import GenerationTimelineLog

_active: "ReadingDiagnosticSession | None" = None
_active_session_lock = Lock()
# Windows cannot replace a report while the desktop history reader has it open.
_session_report_lock = Lock()
_dead_owners_seen: dict[tuple[int, float], float] = {}


def record_diagnostic_event(category: str, operation: str, **details: object) -> None:
    session = _active
    if session is None:
        return
    event = {"category": category, "operation": operation, "occurred_at": monotonic()}
    for key, value in details.items():
        if key in {"callback_timing", "dac_timing"} and isinstance(value, dict):
            event.update({f"{key}_{name}": number for name, number in value.items()})
        else:
            event[key] = value
    try:
        session.runtime.record(event)
    except Exception:
        # Observability cannot cancel playback or generation.
        pass


def retain_ocr_resolution(
    frame: object,
    raw: object,
    *,
    match_result: str,
    line: "ChapterDialogue | None" = None,
    run_id: object = None,
    capture_id: object = None,
) -> None:
    """Retain text only for the selected game's explicitly recorded captures."""
    try:
        session = _active
        if session is None or session.recording is None:
            return
        from vntts.capture.provenance import CaptureProvenance
        from vntts.dialog_capture import CapturedDialogFrame
        from vntts.ocr.result import OCRResult

        if not isinstance(frame, CapturedDialogFrame) or not isinstance(raw, OCRResult):
            return
        provenance = frame.provenance
        target = session.recording.target
        now = monotonic()
        if (
            session.phase != "recording"
            or session.stop_requested.is_set()
            or not isinstance(provenance, CaptureProvenance)
            or not provenance.success
            or not isinstance(run_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", run_id)
            or not isinstance(capture_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}", capture_id)
            or provenance.run_id != run_id
            or provenance.capture_id != capture_id
            or type(provenance.window_id) is not int
            or provenance.window_id <= 0
            or type(provenance.owner_pid) is not int
            or provenance.owner_pid <= 0
            or provenance.window_id != target.get("window_id")
            or provenance.owner_pid != target.get("pid")
            or not session.started_monotonic
            <= provenance.started_monotonic
            <= provenance.completed_monotonic
            <= now
            <= session.started_monotonic + session.seconds
        ):
            return
        session.runtime.record_ocr_resolution(
            {
                "category": "ocr",
                "operation": "story-ocr-evidence",
                "run_id": run_id,
                "capture_id": capture_id,
                "window_id": provenance.window_id,
                "owner_pid": provenance.owner_pid,
                "started_monotonic": provenance.started_monotonic,
                "completed_monotonic": provenance.completed_monotonic,
                "occurred_at": now,
                "match_result": match_result,
                "line_id": line.line_id if line else None,
                "ocr_confidence": raw.confidence,
                "ocr_speaker_confidence": raw.speaker_confidence,
                "ocr_dialogue_confidence": raw.dialogue_confidence,
            },
            raw_character=raw.character,
            raw_text=raw.text,
            **(
                {
                    "canonical_character": line.speaker,
                    "canonical_text": line.text,
                }
                if line
                else {}
            ),
        )
    except Exception:
        # Optional evidence cannot affect OCR admission, routing or Stop.
        pass


def arm_audio_worker_recording(
    identity: dict[str, object], interrupted: Callable[[], bool]
) -> bool:
    session = _active
    if (
        session is None
        or session.recording is None
        or not session._accepting_evidence()
    ):
        return True
    started = monotonic()
    try:
        ready, reason = session.recording.wait_for_worker(identity, interrupted)
    except Exception as error:
        ready, reason = False, "capture-failed"
        try:
            session.recording._fail_capture("rust-arming", error)
        except Exception:
            # Recorder diagnostics must not interrupt the audio owner.
            pass
    record_diagnostic_event(
        "audio",
        "rust-recording-arm",
        **identity,
        ready=ready,
        reason=reason,
        wait_ms=round((monotonic() - started) * 1000, 3),
    )
    return reason != "cancelled" or not interrupted()


def finish_audio_worker_recording(identity: dict[str, object]) -> None:
    """Finalize an owned process segment before its audio worker exits."""
    session = _active
    if session is None or session.recording is None:
        return
    started = monotonic()
    try:
        ready, reason = session.recording.finish_worker(identity)
    except Exception as error:
        ready, reason = False, "capture-failed"
        try:
            session.recording._fail_capture("rust-retirement", error)
        except Exception:
            pass  # Optional recording must not prevent worker cleanup.
    record_diagnostic_event(
        "audio",
        "rust-recording-retire",
        **identity,
        ready=ready,
        reason=reason,
        wait_ms=round((monotonic() - started) * 1000, 3),
    )


def retain_diagnostic_source(
    line_id: str, path: Path | None, digest: str | None
) -> None:
    session = _active
    if session is None or session.recording is None or path is None or digest is None:
        return
    if re.fullmatch(r"[0-9a-f]{64}", digest):
        with session.source_lock:
            if session._accepting_evidence() and len(session.sources) < 200:
                session.sources[(line_id, digest)] = path


def retain_visual_wait_frames(
    routed: object, latest: object, *, run_id: str, generation: int, frame_version: int
) -> None:
    session = _active
    if session is None or session.recording is None:
        return
    from vntts.dialog_capture import CapturedDialogFrame

    if not isinstance(routed, CapturedDialogFrame) or not isinstance(
        latest, CapturedDialogFrame
    ):
        return
    target = session.recording.target
    frames = (routed, latest)
    for frame in frames:
        provenance = frame.provenance
        if (
            provenance is None
            or not provenance.success
            or provenance.run_id != run_id
            or provenance.window_id != target.get("window_id")
            or provenance.owner_pid != target.get("pid")
            or frame.image.width * frame.image.height > 2_000_000
        ):
            return
    try:
        with session.visual_wait_lock:
            key = (run_id, generation)
            if not session._accepting_evidence() or key in session.visual_wait_frames:
                return
            pixels = sum(frame.image.width * frame.image.height for frame in frames)
            if (
                len(session.visual_wait_frames) >= 12
                or session.visual_wait_pixels + pixels > 8_000_000
            ):
                session.visual_wait_dropped += 1
                return
            images = tuple(frame.image.convert("RGB") for frame in frames)
            metadata: dict[str, object] = {
                "run_id": run_id,
                "generation": generation,
                "frame_version": frame_version,
                "observed_monotonic": monotonic(),
                "frames": [
                    {
                        "capture": frame.provenance.as_dict()
                        if frame.provenance
                        else None,
                        "ocr_regions": frame.ocr_regions.to_json()
                        if frame.ocr_regions
                        else None,
                    }
                    for frame in frames
                ],
            }
            if not session._accepting_evidence():
                return
            session.visual_wait_frames[key] = (images, metadata)
            session.visual_wait_pixels += pixels
    except Exception:
        # Optional evidence must never interfere with continuation or Stop.
        pass


def _write_json(path: Path, document: dict[str, object]) -> None:
    with atomic_output_path(path) as temporary:
        temporary.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def selected_recording_target(
    target: object,
) -> dict[str, object]:
    from vntts.capture.targets import WindowCaptureTarget
    from vntts.diagnostic_recording import process_executable

    if not isinstance(target, WindowCaptureTarget):
        raise RuntimeError("Select a game window in capture settings before recording")
    window = target.last_window
    if window is not None:
        current = target.backend.get_window(window.handle)
        if current is None or current.process_id != window.process_id:
            raise RuntimeError(
                "Selected game window changed; recalibrate before recording"
            )
        window = current
    else:
        matches = [
            w
            for w in target.list_windows()
            if w.title.casefold() == target.window_title.casefold()
        ]
        if len(matches) != 1:
            raise RuntimeError(
                "Recording needs one exact game window; select it in capture settings"
            )
        window = matches[0]
    if window.minimized:
        raise RuntimeError("Restore the selected game window before recording")
    bounds = target.backend.get_client_geometry(window.handle)
    return {
        "pid": window.process_id,
        "window_id": window.handle,
        "executable": process_executable(window.process_id),
        "title": window.title,
        "bounds": bounds.as_monitor(),
    }


def _diagnostic_export_entries(directory: Path) -> list[tuple[str, Path]]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Diagnostic session directory is unsafe")
    entries: list[tuple[str, Path]] = []
    total = 0
    for index, path in enumerate(directory.rglob("*")):
        if path == directory / "support.zip":
            continue
        if index >= 2048:
            raise ValueError("Diagnostic export exceeds its bounded file budget")
        if path.is_symlink():
            raise ValueError("Diagnostic evidence contains a symlink")
        if not path.is_file():
            continue
        total += path.stat().st_size
        # Interrupted audio may include an original and a finalized recovery copy.
        if total > 2 * MAX_DIAGNOSTIC_MEDIA_BYTES + 1024**3 or len(entries) >= 1024:
            raise ValueError("Diagnostic export exceeds its bounded evidence budget")
        filename = "reading-session/" + path.relative_to(directory).as_posix()
        safe_relative_path(filename, "Diagnostic archive entry")
        entries.append((filename, path))
    return sorted(entries)


def _journal_has_cutoff(path: Path, identity: object) -> bool:
    if path.is_symlink():
        return False
    with open_regular_binary(path) as source:
        source.seek(0, 2)
        source.seek(max(0, source.tell() - 8192))
        tail = source.read(8192)
    if not tail.endswith(b"\n"):
        return False
    final = json.loads(tail.splitlines()[-1])
    return bool(
        isinstance(final, dict)
        and final.get("kind") == "stop"
        and final.get("status") == "cutoff-written"
        and final.get("acquisition_id") == identity
    )


@dataclass(frozen=True)
class SavedDiagnosticSession:
    directory: Path
    session_id: str
    report: dict[str, object]

    def status(self) -> dict[str, object]:
        return dict(self.report)

    def export_entries(self) -> list[tuple[str, Path]]:
        if self.report.get("status") == "interrupted":
            _prepare_interrupted_export(self)
        return _diagnostic_export_entries(self.directory)


@dataclass(frozen=True)
class DiagnosticSessionEntry:
    directory: Path
    session_id: str
    report: dict[str, object] | None
    size_bytes: int | None
    saved: SavedDiagnosticSession | None
    error: str = ""
    file_counts: dict[str, int] | None = None


def _directory_session_id(directory: Path) -> str | None:
    match = re.fullmatch(
        r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{2}-[0-9]{2}-[0-9]{2}Z_[\w.-]{1,80}_)?([0-9a-f]{32})",
        directory.name,
    )
    return match[1] if match else None


def _session_directory(root: Path, session_id: str) -> Path:
    if (
        root.is_symlink()
        or not root.is_dir()
        or re.fullmatch(r"[0-9a-f]{32}", session_id) is None
    ):
        raise ValueError("Diagnostic session directory is unsafe")
    matches = [
        directory
        for directory in root.iterdir()
        if _directory_session_id(directory) == session_id
    ]
    if len(matches) != 1:
        raise ValueError("Diagnostic session directory is missing or ambiguous")
    directory = matches[0]
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Diagnostic session directory is unsafe")
    return directory


def _session_report(directory: Path) -> dict[str, object]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Diagnostic session directory is unsafe")
    metadata = directory / "session.json"
    with _session_report_lock:
        if metadata.is_symlink():
            raise ValueError("Diagnostic metadata contains a symlink")
        with open_regular_binary(metadata) as source:
            payload = source.read(65537)
    if len(payload) > 65536:
        raise ValueError("Diagnostic metadata exceeds its size limit")
    report = json.loads(payload)
    if (
        not isinstance(report, dict)
        or report.get("schema") != "vntts.reading-diagnostics"
        or type(report.get("version")) is not int
        or report["version"] != 1
        or report.get("session_id") != _directory_session_id(directory)
        or not isinstance(report.get("started_at"), str)
    ):
        raise ValueError("Diagnostic metadata is invalid")
    if datetime.fromisoformat(report["started_at"]).tzinfo is None:
        raise ValueError("Diagnostic start date has no timezone")
    return report


def _is_active_session(directory: Path) -> bool:
    # A worker may release the current session while history is loading.
    active = _active
    return (
        active is not None
        and not active.finished.is_set()
        and active.directory.resolve() == directory.resolve()
    )


def _finished_session(
    directory: Path, report: dict[str, object]
) -> SavedDiagnosticSession:
    if report.get("status") != "finished":
        raise ValueError("Diagnostic session is not finished")
    if _is_active_session(directory):
        raise ValueError("Diagnostic session is still active or finalizing")
    for name in ("timeline", "runtime"):
        journal = report.get(name)
        if (
            not isinstance(journal, dict)
            or not isinstance(journal.get("acquisition_id"), str)
            or not _journal_has_cutoff(
                directory / (name + ".jsonl"), journal["acquisition_id"]
            )
        ):
            raise ValueError("Diagnostic journals are incomplete")
    return SavedDiagnosticSession(directory, str(report["session_id"]), report)


def load_saved_diagnostic_session(
    root: Path, session_id: str
) -> SavedDiagnosticSession | None:
    try:
        directory = _session_directory(root, session_id)
        return _exportable_session(directory, _session_report(directory))
    except OSError, ValueError, TypeError, IndexError:
        return None


def _process_is_running(
    pid: object, created: object, fingerprint: object = None
) -> bool:
    if (
        not isinstance(pid, int)
        or isinstance(pid, bool)
        or pid <= 0
        or not isinstance(created, (int, float))
        or isinstance(created, bool)
        or isinstance(created, int)
        and created.bit_length() > 64
        or not math.isfinite(created)
        or created <= 0
    ):
        raise ValueError("Diagnostic owner identity is invalid")
    saved = validate_process_fingerprint(fingerprint)
    try:
        process = psutil.Process(pid)
        if process.status() == psutil.STATUS_ZOMBIE:
            return False
        # Missing or incompatible identity cannot prove that an existing PID is dead.
        if saved is None:
            return True
        current = process_fingerprint(process)
        if current["scheme"] != saved["scheme"]:
            return True
        return current["token"] == saved["token"]
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _assert_interrupted_owner_stopped(report: dict[str, object], reason: str) -> None:
    owner = report.get("owner")
    if isinstance(owner, dict):
        if _process_is_running(
            owner.get("pid"), owner.get("created"), owner.get("fingerprint")
        ):
            raise ValueError(reason)
        if report.get("target") is not None:
            identity = (owner["pid"], owner["created"])
            if identity not in _dead_owners_seen:
                if len(_dead_owners_seen) >= 256:
                    _dead_owners_seen.pop(next(iter(_dead_owners_seen)))
                _dead_owners_seen[identity] = monotonic()
            # A helper launched after the last snapshot still has a 10-second native watchdog.
            if monotonic() - _dead_owners_seen[identity] < 15:
                raise ValueError("Waiting for interrupted recorders to stop")
    else:
        # Legacy captures had their own deadline/watchdog but no owner identity.
        duration = report.get("duration_limit_seconds")
        if type(duration) is not int or not 1 <= duration <= MAX_DIAGNOSTIC_SECONDS:
            raise ValueError(reason)
        age = (
            datetime.now(timezone.utc)
            - datetime.fromisoformat(str(report["started_at"]))
        ).total_seconds()
        if age <= duration + 30:
            raise ValueError(reason)


def _assert_interrupted_media_stopped(report: dict[str, object]) -> None:
    recording = report.get("recording")
    if isinstance(recording, dict):
        captures = recording.get("captures", [])
        if isinstance(captures, list):
            for capture in captures:
                if not isinstance(capture, dict):
                    continue
                if capture.get("helper_created") is not None:
                    if _process_is_running(
                        capture.get("helper_pid"),
                        capture["helper_created"],
                        capture.get("helper_fingerprint"),
                    ):
                        raise ValueError("Diagnostic media is still finalizing")
                elif type(capture.get("helper_pid")) is int and psutil.pid_exists(
                    capture["helper_pid"]
                ):
                    raise ValueError("Diagnostic media is still finalizing")


def _exportable_session(
    directory: Path, report: dict[str, object]
) -> SavedDiagnosticSession:
    try:
        return _finished_session(directory, report)
    except ValueError as error:
        reason = str(error)
    if _is_active_session(directory):
        raise ValueError("Diagnostic session is still active or finalizing")
    if report.get("status") not in {"recording", "stopping", "finalizing", "finished"}:
        raise ValueError(reason)
    _assert_interrupted_owner_stopped(report, reason)
    _assert_interrupted_media_stopped(report)
    partial = {
        **report,
        "status": "interrupted",
        "original_status": report["status"],
        "analysis_status": "partial",
        "interruption_reason": reason,
    }
    return SavedDiagnosticSession(directory, str(report["session_id"]), partial)


def _prepare_interrupted_export(session: SavedDiagnosticSession) -> None:
    from vntts.diagnostic_caf import diagnostic_audio_path
    from vntts.reading_diagnostics_analysis import analyze_session

    _exportable_session(session.directory, _session_report(session.directory))
    entries = _diagnostic_export_entries(session.directory)
    errors = []
    recovered = []
    for _, path in entries:
        if path.suffix.lower() != ".caf" or path.name.endswith(".recovered.caf"):
            continue
        try:
            result = diagnostic_audio_path(path)
            if result != path:
                recovered.append(str(result.relative_to(session.directory)))
        except (OSError, ValueError, RuntimeError) as error:
            errors.append(f"{path.relative_to(session.directory)}: {error}")
    try:
        analyze_session(session.directory, interrupted=True)
    except (OSError, ValueError, RuntimeError) as error:
        errors.append(f"Analysis: {error}")
    _write_json(
        session.directory / "recovery.json",
        {
            "status": "partial",
            "reason": "Recording ended without a verified complete finalization; originals preserved.",
            "recovered_audio": recovered,
            "errors": errors,
        },
    )


def _session_inventory(directory: Path) -> tuple[int, dict[str, int]]:
    if not stat.S_ISDIR(directory.stat(follow_symlinks=False).st_mode):
        raise ValueError("Diagnostic session directory is unsafe")
    total = 0
    file_counts: dict[str, int] = {}

    def fail(error: OSError) -> None:
        raise error

    for parent, directories, files in os.walk(directory, onerror=fail):
        for name in directories + files:
            path = Path(parent) / name
            try:
                metadata = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                # Active sessions replace temporary metadata during the scan.
                continue
            if stat.S_ISLNK(metadata.st_mode):
                raise ValueError("Diagnostic evidence contains a symlink")
            if stat.S_ISREG(metadata.st_mode):
                total += metadata.st_size
                suffix = path.suffix.lower()
                file_counts[suffix] = file_counts.get(suffix, 0) + 1
            elif not stat.S_ISDIR(metadata.st_mode):
                raise ValueError("Diagnostic evidence contains an unsafe file")
    return total, file_counts


def _history_entry(directory: Path) -> DiagnosticSessionEntry:
    session_id = _directory_session_id(directory)
    assert session_id is not None
    report = None
    saved = None
    size = None
    file_counts = None
    errors = []
    try:
        size, file_counts = _session_inventory(directory)
        legacy_archive = _legacy_session_archive(directory, session_id)
        if legacy_archive is not None:
            size += legacy_archive.stat().st_size
            file_counts[".zip"] = file_counts.get(".zip", 0) + 1
    except (OSError, ValueError) as error:
        errors.append(str(error))
    try:
        report = _session_report(directory)
        if not errors:
            saved = _exportable_session(directory, report)
            report = saved.report
    except (OSError, ValueError, TypeError, IndexError) as error:
        errors.append(str(error))
    return DiagnosticSessionEntry(
        directory, session_id, report, size, saved, "; ".join(errors), file_counts
    )


def _session_started(entry: DiagnosticSessionEntry) -> datetime:
    if entry.report is not None:
        return datetime.fromisoformat(str(entry.report["started_at"]))
    return datetime.min.replace(tzinfo=timezone.utc)


def list_diagnostic_sessions(root: Path) -> list[DiagnosticSessionEntry]:
    try:
        metadata = root.stat(follow_symlinks=False)
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError("Diagnostic sessions root is unsafe")
    entries = [
        _history_entry(directory)
        for directory in root.iterdir()
        if _directory_session_id(directory) is not None
    ]
    return sorted(entries, key=_session_started, reverse=True)


def latest_finished_diagnostic_session(root: Path) -> SavedDiagnosticSession | None:
    if root.is_symlink() or not root.is_dir():
        return None
    latest: SavedDiagnosticSession | None = None
    try:
        for directory in root.iterdir():
            session_id = _directory_session_id(directory)
            if session_id is None:
                continue
            try:
                saved = _finished_session(directory, _session_report(directory))
            except OSError, ValueError, TypeError, IndexError:
                continue
            if latest is None or datetime.fromisoformat(
                str(saved.report["started_at"])
            ) > datetime.fromisoformat(str(latest.report["started_at"])):
                latest = saved
    except OSError:
        return None
    return latest


def _legacy_session_archive(directory: Path, session_id: str) -> Path | None:
    archive = directory.parent / (session_id + ".zip")
    try:
        if not stat.S_ISREG(archive.stat(follow_symlinks=False).st_mode):
            return None
        with open_regular_binary(archive) as source, zipfile.ZipFile(source) as bundle:
            metadata = bundle.getinfo("reading-session/session.json")
            if metadata.file_size > 65536:
                return None
            report = json.loads(bundle.read(metadata))
            if (
                isinstance(report, dict)
                and report.get("schema") == "vntts.reading-diagnostics"
                and report.get("version") == 1
                and report.get("session_id") == session_id
            ):
                return archive
    except OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile:
        pass
    return None


def delete_saved_diagnostic_session(root: Path, session_id: str) -> None:
    directory = _session_directory(root, session_id)
    _exportable_session(directory, _session_report(directory))
    # Inspect all evidence before rmtree; no symlinks or special files are owned data.
    _session_inventory(directory)
    legacy_archive = _legacy_session_archive(directory, session_id)
    if legacy_archive is not None:
        legacy_archive.unlink()
    shutil.rmtree(directory)


class ReadingDiagnosticSession:
    def __init__(
        self,
        root: Path,
        timelines: "GenerationTimelineLog",
        *,
        seconds: int = 600,
        target: dict[str, object] | None = None,
    ) -> None:
        if type(seconds) is not int or not 1 <= seconds <= MAX_DIAGNOSTIC_SECONDS:
            raise ValueError(
                "Diagnostic session duration must be between 1 and 3600 seconds"
            )
        with _active_session_lock:
            if _active is not None:
                raise RuntimeError("A diagnostic session is already active")
            self._start(root, timelines, seconds, target)

    def _start(
        self,
        root: Path,
        timelines: "GenerationTimelineLog",
        seconds: int,
        target: dict[str, object] | None,
    ) -> None:
        global _active
        root.mkdir(parents=True, exist_ok=True)
        self.session_id = uuid4().hex
        started = datetime.now(timezone.utc)
        title = str((target or {}).get("title") or "logs")
        title = re.sub(r"[^\w.-]+", "_", title).strip("._-")[:80] or "recording"
        title = title.encode("utf-8")[:180].decode("utf-8", errors="ignore")
        self.directory = root / (
            started.strftime("%Y-%m-%d_%H-%M-%SZ_") + title + "_" + self.session_id
        )
        self.seconds = seconds
        self._initialize_retained_evidence()
        self.started_at = started.isoformat()
        self.started_monotonic = monotonic()
        self.deadline = self.started_monotonic + seconds
        process = psutil.Process()
        self.owner = {
            "pid": os.getpid(),
            "created": process.create_time(),
            "fingerprint": process_fingerprint(process),
        }
        self.stop_requested = Event()
        self.finished = Event()
        self.analysis_cancelled = Event()
        self.phase = "recording"
        self.failure: str | None = None
        self.recording: NativeDiagnosticRecording | None = None
        if target is not None:
            from vntts.audio.rust.worker import active_audio_workers

            # Prepare the recorder before creating a history entry or opening journals.
            self.recording = NativeDiagnosticRecording(
                self.directory,
                target,
                seconds,
                active_audio_workers,
                root.parent / "diagnostic-tools",
                deadline=self.deadline,
            )
        self.analysis_status = "not-requested"
        capacity = math.ceil(seconds / 600)
        limits = {
            "maximum_events": 20_000 * capacity,
            "maximum_bytes": 8 * 1024**2 * capacity,
        }
        self.directory.mkdir()
        self.runtime = TimelineAcquisition(
            self.directory / "runtime.jsonl",
            accepting_events=self._accepting_evidence,
            **limits,
        )
        timeline = None
        try:
            timelines.start_acquisition(
                self.directory / "timeline.jsonl",
                accepting_events=self._accepting_evidence,
                **limits,
            )
            timeline = timelines.acquisition
            assert timeline is not None
            self.timeline = timeline
            self._persist()
            self.thread = Thread(
                target=self._run, name="reading-diagnostics", daemon=True
            )
            _active = self
            self.thread.start()
        except BaseException as error:
            if _active is self:
                _active = None
            self.stop_requested.set()
            if timeline is not None:
                attempt_cleanup(
                    timeline.stop,
                    description="Diagnostic timeline rollback",
                    primary_error=error,
                )
            attempt_cleanup(
                self.runtime.stop,
                description="Diagnostic runtime journal rollback",
                primary_error=error,
            )
            raise

    def _accepting_evidence(self) -> bool:
        return (
            self.phase == "recording"
            and not self.stop_requested.is_set()
            and monotonic() < self.deadline
        )

    def _initialize_retained_evidence(self) -> None:
        self.sources: dict[tuple[str, str], Path] = {}
        self.source_lock = Lock()
        self.retained_sources: dict[tuple[str, str], dict[str, object]] = {}
        self.source_errors: dict[tuple[str, str], str] = {}
        self.source_bytes = 0
        self.visual_wait_lock = Lock()
        self.visual_wait_frames: dict[
            tuple[str, int], tuple[tuple[Image, ...], dict[str, object]]
        ] = {}
        self.visual_wait_pixels = 0
        self.visual_wait_dropped = 0

    def _run_recording(self) -> None:
        assert self.recording is not None
        try:
            self.recording.run()
        except Exception as error:
            self.failure = type(error).__name__
            self.recording.worker_failed(error)

    def _run(self) -> None:
        recording_thread = None
        try:
            if self.recording is not None:
                try:
                    recording_thread = Thread(
                        target=self._run_recording, name="reading-media", daemon=True
                    )
                    recording_thread.start()
                except Exception as error:
                    self.failure = type(error).__name__
                    self.recording.worker_failed(error)
            while not self.stop_requested.is_set():
                remaining = self.deadline - monotonic()
                if remaining <= 0:
                    break
                try:
                    if self.recording is not None:
                        self._retain_sources()
                except (OSError, ValueError) as error:
                    self.failure = type(error).__name__
                try:
                    self._persist()
                except (OSError, ValueError) as error:
                    self.failure = type(error).__name__
                self.stop_requested.wait(min(1, max(0, self.deadline - monotonic())))
        except Exception as error:
            self.failure = type(error).__name__
            self.stop_requested.wait(max(0, self.deadline - monotonic()))
        finally:
            self._finalize(recording_thread)

    def _finalize(self, recording_thread: Thread | None) -> None:
        global _active
        self.phase = "finalizing"
        try:
            # Signal both journal writers and the recorder before waiting for them.
            self.timeline.close_admission()
            self.runtime.close_admission()
            if self.recording is not None:
                self.recording.cancelled.set()
            for journal in (self.timeline, self.runtime):
                try:
                    journal.stop()
                except Exception as error:
                    self.failure = type(error).__name__
            if self.recording is not None:
                self._analyze_recorded_media(recording_thread)
        except Exception as error:
            if self.recording is not None:
                self.analysis_status = "unavailable"
            self.failure = type(error).__name__
        finally:
            try:
                # The UI requests its final inventory when it observes "finished".
                # Keep reporting "finalizing" until the saved report is available.
                self._persist(finished=True)
            except OSError as error:
                self.failure = type(error).__name__
            finally:
                with _active_session_lock:
                    if _active is self:
                        _active = None
                    self.phase = "finished"
                    self.finished.set()

    def _analyze_recorded_media(self, recording_thread: Thread | None) -> None:
        if recording_thread is not None and recording_thread.is_alive():
            # Native teardown shares one budget across all owned processes.
            # Retain ownership until release; Stop's caller has its own bound.
            recording_thread.join()
        self._retain_visual_wait_frames()
        try:
            self._retain_sources()
        except (OSError, ValueError) as error:
            self.failure = type(error).__name__
        self.analysis_status = "running"
        self._persist()
        from vntts.reading_diagnostics_analysis import analyze_session

        analyze_session(self.directory, cancelled=self.analysis_cancelled)
        self.analysis_status = "partial" if self.source_errors else "complete"

    def stop(self, timeout: float = 0) -> None:
        self.stop_requested.set()
        if self.recording is not None:
            self.recording.cancelled.set()
        if timeout:
            self.analysis_cancelled.set()
            self.thread.join(max(0, min(timeout, 15)))

    def status(self) -> dict[str, object]:
        phase = self.phase
        timeline = self.timeline.status()
        runtime = self.runtime.status()
        if phase == "finished" and (
            timeline["writer_running"] or runtime["writer_running"]
        ):
            # A bounded stop can return before the journal cutoff reaches disk.
            phase = "finalizing"
        remaining_seconds = (
            max(0, math.ceil(self.deadline - monotonic()))
            if phase == "recording"
            else 0
        )
        if phase == "recording" and (
            self.stop_requested.is_set() or remaining_seconds == 0
        ):
            phase = "stopping"
        return {
            "schema": "vntts.reading-diagnostics",
            "version": 1,
            "session_id": self.session_id,
            "started_at": self.started_at,
            "started_monotonic": self.started_monotonic,
            "duration_limit_seconds": self.seconds,
            "remaining_seconds": remaining_seconds if phase == "recording" else 0,
            "owner": self.owner,
            "status": phase,
            "media_status": self.recording.status if self.recording else "disabled",
            "target": self.recording.target if self.recording else None,
            "media_error": self.recording.error_message if self.recording else None,
            "analysis_status": self.analysis_status,
            "visual_wait_pairs": len(self.visual_wait_frames),
            "visual_wait_dropped": self.visual_wait_dropped,
            "error_type": self.failure,
            "timeline": timeline,
            "runtime": runtime,
            "privacy": (
                "Media recording was selected. The session may include selected game "
                "video/audio, used source WAVs, recognized text and matched story "
                "dialogue. Dialogue text may be retained even if media recording "
                "fails. No desktop or microphone recording."
                if self.recording is not None
                else "Log-only session: game video/audio, source WAVs, recognized "
                "text and matched story dialogue are excluded."
            ),
        }

    def _persist(self, *, finished: bool = False) -> None:
        report = self.status()
        if finished:
            report["status"] = "finished"
        if self.recording:
            report["recording"] = self.recording.report()
        with _session_report_lock:
            _write_json(self.directory / "session.json", report)

    def _retain_sources(self) -> None:
        directory = self.directory / "sources"
        directory.mkdir(exist_ok=True)
        with self.source_lock:
            pending = list(self.sources.items())
        for key, audio in pending:
            if self.phase == "recording" and not self._accepting_evidence():
                break
            if key in self.retained_sources or key in self.source_errors:
                continue
            line_id, digest = key
            try:
                with open_regular_binary(audio) as source:
                    data = source.read(64 * 1024**2 + 1)
                if (
                    len(data) > 64 * 1024**2
                    or self.source_bytes + len(data) > 256 * 1024**2
                ):
                    raise ValueError("Source WAV evidence exceeds diagnostic budget")
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("Source WAV changed since playback admission")
                output = directory / (digest + ".wav")
                if not output.exists():
                    with atomic_output_path(output) as temporary:
                        temporary.write_bytes(data)
                    self.source_bytes += len(data)
                self.retained_sources[key] = {
                    "line_id": line_id,
                    "audio_sha256": digest,
                    "audio": output.relative_to(self.directory).as_posix(),
                }
            except (OSError, ValueError) as error:
                self.source_errors[key] = str(error)
            self._persist_sources()
        if not (self.directory / "sources.json").exists():
            self._persist_sources()
        if self.source_errors:
            raise ValueError(next(iter(self.source_errors.values())))

    def _persist_sources(self) -> None:
        _write_json(
            self.directory / "sources.json",
            {
                "entries": list(self.retained_sources.values()),
                "errors": [
                    {"line_id": key[0], "audio_sha256": key[1], "error": error}
                    for key, error in self.source_errors.items()
                ],
            },
        )

    def _retain_visual_wait_frames(self) -> None:
        with self.visual_wait_lock:
            snapshots = tuple(self.visual_wait_frames.values())
        if not snapshots:
            return
        directory = self.directory / "visual-waits"
        directory.mkdir(exist_ok=True)
        entries = []
        for index, (images, metadata) in enumerate(snapshots):
            paths = []
            for role, image in zip(("routed", "latest"), images, strict=True):
                path = directory / f"{index:02d}-{role}.png"
                image.save(path)
                paths.append(path.name)
            entries.append({**metadata, "images": paths})
        _write_json(
            directory / "frames.json",
            {"entries": entries, "dropped": self.visual_wait_dropped},
        )

    def export_entries(self) -> list[tuple[str, Path]]:
        if not self.finished.is_set():
            raise RuntimeError(
                "Stop the diagnostic session and wait for finalization before exporting"
            )
        if self.runtime.status().get("writer_running") or self.timeline.status().get(
            "writer_running"
        ):
            raise RuntimeError("Diagnostic journal is still finalizing")
        self._persist()
        return _diagnostic_export_entries(self.directory)
