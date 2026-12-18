"""Own the active Reading recording and the Support dialog's saved sessions."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QSystemTrayIcon

from vntts.async_ui import LatestTaskRunner
from vntts.qt_dialogs import confirm_export_destination
from vntts.reading_diagnostics import (
    DiagnosticSessionEntry,
    ReadingDiagnosticSession,
    SavedDiagnosticSession,
    delete_saved_diagnostic_session,
    latest_finished_diagnostic_session,
    list_diagnostic_sessions,
    load_saved_diagnostic_session,
    selected_recording_target,
)
from vntts.settings import AppSettings
from vntts.support import SupportBundleBuilder, support_bundle_path

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.support_ui import SupportCenterDialog


class _UnavailableSession(Exception):
    pass


def _write_bundle(
    path: Path,
    builder: partial[SupportBundleBuilder],
    session_id: str | None,
    *,
    progress: Callable[[str], None],
) -> str:
    """Resolve the selected ID from disk in the worker, independently of the recorder."""
    session = None
    if session_id is not None:
        session = load_saved_diagnostic_session(path, session_id)
        if session is None:
            raise _UnavailableSession(
                "Selected session is no longer available for export"
            )
        path = session.directory / "support.zip"
    return str(builder(diagnostic_session=session, progress=progress).build(str(path)))


class DiagnosticSessions(QObject):
    def __init__(self, tray: TrayApplication, root: Path, *, restore: bool) -> None:
        super().__init__(tray)
        self.tray = tray
        self.root = root
        self.current: ReadingDiagnosticSession | SavedDiagnosticSession | None = (
            latest_finished_diagnostic_session(root) if restore else None
        )
        self._reported_failure: str | None = None
        self.history_runner = LatestTaskRunner(self)
        self.history_runner.finished.connect(self._history_finished)
        self._deleting: str | None = None
        self._history_pending = False
        self.export_runner = LatestTaskRunner(self)
        self.export_runner.progressChanged.connect(self._export_progress)
        self.export_runner.finished.connect(self._export_finished)

    def bind(self, dialog: SupportCenterDialog) -> None:
        dialog.reading_status_provider = self.status
        dialog.reading_start_requested.connect(self.start)
        dialog.reading_stop_requested.connect(self.stop)
        dialog.reading_export_requested.connect(self.export_session)
        dialog.reading_delete_requested.connect(self.delete)
        dialog.reading_history_requested.connect(self.refresh_history)
        dialog.reading_folder_requested.connect(self.open_folder)
        dialog.export_requested.connect(self.export_report)

    def status(self) -> dict[str, object] | None:
        return self.current.status() if self.current is not None else None

    def start(self, media: bool, seconds: int) -> None:
        if self.tray.lifecycle.closing:
            return
        dialog = self.tray.support_dialog
        try:
            target = (
                selected_recording_target(self.tray.controller.capture_target)
                if media
                else None
            )
            self.current = ReadingDiagnosticSession(
                self.root,
                self.tray.generation_timelines,
                seconds=seconds,
                target=target,
            )
        except Exception as error:
            logging.getLogger(__name__).exception("Unable to start diagnostic session")
            if dialog is not None:
                dialog.set_reading_start_error(f"Unable to start diagnostics: {error}")
            return
        if dialog is not None:
            dialog.set_reading_start_error("")
            dialog.refresh_reading_session()
        identity = (
            f" Window {target['window_id']}, PID {target['pid']}: {target['title']}."
            if target
            else ""
        )
        self.tray.set_status("Diagnostic session started." + identity)

    def stop(self) -> None:
        if self.current is not None and not isinstance(
            self.current, SavedDiagnosticSession
        ):
            self.current.stop()
            if self.tray.support_dialog is not None:
                self.tray.support_dialog.refresh_reading_session()

    def shutdown(self) -> None:
        # Already submitted archive writes may finish after Qt goes away.
        self.history_runner.cancel()
        self.export_runner.cancel()
        if self.current is not None and not isinstance(
            self.current, SavedDiagnosticSession
        ):
            self.current.stop(timeout=15)

    def report_media_failure(self) -> None:
        session = self.current
        if (
            self.tray.lifecycle.shutting_down
            or session is None
            or isinstance(session, SavedDiagnosticSession)
        ):
            return
        status = session.status()
        session_id = session.session_id
        if (
            status["media_status"] not in {"degraded", "failed"}
            or session_id == self._reported_failure
        ):
            return
        self._reported_failure = session_id
        message = (
            "Diagnostic media recording is incomplete. Available media streams and "
            "Reading logs continue until Stop or the session deadline. Open Support "
            "to inspect missing intervals or capture errors."
            if status["status"] == "recording"
            else "Diagnostic media recording is incomplete. Open Support to inspect missing intervals or capture errors."
        )
        self.tray.support_log.add(
            "diagnostic-recording",
            message,
            session_id=session_id,
            media_status=status["media_status"],
        )
        self.tray.set_status(message)

    def open_folder(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            if QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root))):
                return
        except OSError as error:
            self.tray.show_error(
                f"Unable to open the diagnostic sessions folder: {error}"
            )
            return
        self.tray.show_error("Unable to open the diagnostic sessions folder")

    def refresh_history(self) -> None:
        if self.tray.lifecycle.shutting_down:
            return
        if self.history_runner.active:
            self._history_pending = True
            return
        self._history_pending = False
        if self.tray.support_dialog is not None:
            self.tray.support_dialog.set_history_busy(True)
        self.history_runner.start(list_diagnostic_sessions, self.root)

    def _history_finished(
        self, entries: list[DiagnosticSessionEntry] | None, error: Exception | None
    ) -> None:
        deleted_id, self._deleting = self._deleting, None
        if self.tray.lifecycle.shutting_down:
            return
        if deleted_id is not None and error is None:
            if self.current is not None and self.current.session_id == deleted_id:
                self.current = None
        dialog = self.tray.support_dialog
        retry = deleted_id is not None or self._history_pending
        if dialog is not None:
            dialog.set_history_busy(False)
            if deleted_id is not None:
                dialog.set_deletion_status(
                    f"Unable to delete session: {error}" if error else ""
                )
            else:
                dialog.set_history_status(
                    f"Unable to load session history: {error}" if error else ""
                )
            if entries is not None and not retry:
                dialog.set_diagnostic_sessions(entries)
            # Updating the current session can itself request a fresh inventory.
            dialog.refresh_reading_session()
        if retry and not self.history_runner.active:
            self.refresh_history()

    def _can_use_saved_session(self, session_id: str) -> bool:
        if (
            self.tray.lifecycle.closing
            or self.export_runner.active
            or self.history_runner.active
        ):
            return False
        current = self.current
        return (
            current is None
            or current.session_id != session_id
            or isinstance(current, SavedDiagnosticSession)
            or current.finished.is_set()
        )

    def delete(self, session_id: str) -> None:
        if not self._can_use_saved_session(session_id):
            return
        self._deleting = session_id
        dialog = self.tray.support_dialog
        if dialog is not None:
            dialog.set_history_busy(True)
            dialog.set_deletion_status("Deleting selected session...")
        self.history_runner.start(
            delete_saved_diagnostic_session, self.root, session_id
        )

    def export_session(self, session_id: str) -> None:
        if self._can_use_saved_session(session_id):
            self._start_export(self.root, session_id)

    def _can_export_report(self) -> bool:
        if self.tray.lifecycle.closing or self.export_runner.active:
            return False
        if self._deleting is not None:
            if self.tray.support_dialog is not None:
                self.tray.support_dialog.set_export_result(
                    None, "Wait until session deletion finishes, then export again."
                )
            return False
        return True

    def export_report(self) -> None:
        if not self._can_export_report():
            return
        path, _ = QFileDialog.getSaveFileName(
            None, "Export support bundle", "vntts-support.zip", "ZIP archives (*.zip)"
        )
        destination = support_bundle_path(path) if path else None
        if destination is None or not confirm_export_destination(
            None, Path(path).expanduser(), destination
        ):
            if (
                self.tray.support_dialog is not None
                and not self.tray.lifecycle.shutting_down
            ):
                self.tray.support_dialog.set_export_result(
                    None, "Support report export cancelled."
                )
            return
        # Both native dialogs run a nested event loop.
        if self._can_export_report():
            self._start_export(destination)

    def _start_export(self, path: Path, session_id: str | None = None) -> None:
        # Bind runtime inputs here. The worker must not read the tray after
        # a settings change or after the desktop shuts down.
        tray = self.tray
        tray.support_log.add("status", "Creating support bundle...")
        active = getattr(tray.controller, "settings", None)
        builder = partial(
            SupportBundleBuilder,
            tray.settings,
            tray.support_log,
            active_settings=active if isinstance(active, AppSettings) else None,
            diagnostic=tray.controller.get_latest_diagnostic(),
            generation_timelines=tray.generation_timelines,
            session_timings=tray.session_timings,
            previous_session=tray.previous_session,
            audio_lifecycle=tray.audio_lifecycle,
            voice_library=tray.controller.voice_library,
        )
        if tray.support_dialog is not None:
            tray.support_dialog.set_export_started()
        self.export_runner.start_with_progress(_write_bundle, path, builder, session_id)

    def _export_progress(self, message: str) -> None:
        if (
            self.export_runner.active
            and not self.tray.lifecycle.shutting_down
            and self.tray.support_dialog is not None
        ):
            self.tray.support_dialog.set_export_progress(message)

    def _export_finished(self, output: str | None, error: Exception | None) -> None:
        tray = self.tray
        if tray.lifecycle.shutting_down:
            return
        dialog = tray.support_dialog
        if error is None and output is not None:
            if dialog is not None:
                dialog.set_export_result(True, output)
            tray.support_log.add("status", f"Support bundle saved to {output}")
            self.refresh_history()
            return

        message = str(error or "No support bundle returned")
        if dialog is not None:
            dialog.set_export_result(False, message)
        if isinstance(error, _UnavailableSession):
            self.refresh_history()
        failure = f"Support bundle export failed: {message}"
        tray.support_log.add("error", failure)
        if dialog is not None and dialog.isVisible() and not dialog.isMinimized():
            return
        if tray.tray.isVisible() and QSystemTrayIcon.supportsMessages():
            tray._show_tray_notification(
                "Support report export failed",
                "Open Support and logs for details.",
                QSystemTrayIcon.MessageIcon.Critical,
                recovery="support",
            )
        else:
            tray.set_status(failure)
