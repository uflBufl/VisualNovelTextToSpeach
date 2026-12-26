"""Coordinate live snapshots and user-requested captures for the desktop."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QTimer

from vntts.async_ui import LatestTaskRunner
from vntts.diagnostics import (
    DiagnosticSnapshot,
    diagnostic_error_guidance,
    diagnostic_remediation,
    macos_permission_warnings,
)
from vntts.diagnostics_ui import DiagnosticsDialog
from vntts.macos import get_macos_permission_status
from vntts.ocr.regions import CaptureRegionNeedsCalibration

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.controller import AppController


def _inspect(controller: AppController, cancelled: Event) -> DiagnosticSnapshot | None:
    if cancelled.is_set():
        return None
    return controller.inspect_current_dialog(
        notify=False, publish=False, cancel=cancelled
    )


@dataclass(slots=True)
class _Refresh:
    source: object
    cancelled: Event = field(default_factory=Event)


class LiveDiagnostics(QObject):
    """Let only the current request publish a manual snapshot to the player."""

    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.dialog: DiagnosticsDialog | None = None
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._finished)
        self._request: _Refresh | None = None
        self._showing_snapshot = False

    def open(self) -> bool:
        tray = self.tray
        if tray.lifecycle.closing or tray.reading_calibration.concealed_for_capture:
            return False
        if self.dialog is None:
            self.dialog = DiagnosticsDialog()
            self.dialog.refresh_requested.connect(self.refresh)
            self.dialog.refresh_cancelled.connect(self._retire)
            self.dialog.calibration_requested.connect(tray.reading_calibration.start)
            self.dialog.remediation_requested.connect(self._remediate)
            self.dialog.closed.connect(self._retire)
        dialog = self.dialog
        dialog.set_capture_controls_available(tray.calibrate_action.isEnabled())
        if dialog.refresh_in_flight:
            return dialog.isVisible()
        snapshot = tray.controller.get_latest_diagnostic()
        if snapshot is not None:
            dialog.set_snapshot(snapshot)
            self._showing_snapshot = True
        elif dialog.last_capture_time:
            dialog.clear_snapshot()
        warnings = macos_permission_warnings()
        dialog.set_permission_warnings(
            warnings,
            remediation=("macos-permissions", "Open macOS permissions")
            if warnings
            else None,
        )
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return True

    def set_capture_controls_available(self, available: bool) -> None:
        if self.dialog is not None:
            self.dialog.set_capture_controls_available(available)

    def set_calibration_pending(
        self, pending: bool, error: Exception | None = None
    ) -> None:
        if self.dialog is not None:
            self.dialog.set_calibration_pending(pending)
            if error is not None:
                self.dialog.set_warning(self.tray._stop_failure_message(error))

    def refresh_if_visible(self) -> None:
        if (
            self.dialog is not None
            and self.dialog.isVisible()
            and self.tray.lifecycle.accepting_actions
            and not self.tray.reading_calibration.active
        ):
            self.dialog.request_refresh()

    def refresh(self) -> None:
        # Invalidate the previous worker before checking permissions or waiting
        # for the concealed screen to settle. A retry already looks in flight.
        self._retire()
        dialog = self.dialog
        if dialog is None or not dialog.refresh_in_flight:
            return
        if (
            not self.tray.lifecycle.accepting_actions
            or self.tray.reading_calibration.active
        ):
            dialog.cancel_refresh(restore=True)
            return
        try:
            permission = get_macos_permission_status()["screen_capture"]
        except Exception as error:
            self._failed(error)
            return
        if permission is False:
            self.warning(
                "Screen Recording permission is missing. Open System Settings -> "
                "Privacy & Security -> Screen & System Audio Recording, allow the "
                "terminal or VNTTS, then quit and reopen it."
            )
            return

        request = self._request = _Refresh(self.tray.controller.capture.identity())
        screen = self.tray._loaded_settings().capture_mode == "screen"
        if screen:
            dialog.conceal_for_capture()
        QTimer.singleShot(200 if screen else 0, self, partial(self._launch, request))

    def _launch(self, request: _Refresh) -> None:
        if request is not self._request:
            return
        if self.tray.lifecycle.closing or self._source_changed():
            self.cancel()
            return
        self.runner.start(_inspect, self.tray.controller, request.cancelled)

    def _source_changed(self) -> bool:
        return (
            self._request is not None
            and self._request.source != self.tray.controller.capture.identity()
        )

    def _retire(self) -> None:
        if self._request is not None:
            self._request.cancelled.set()
            self._request = None
        self.runner.cancel()

    def cancel(self) -> None:
        if self.dialog is not None:
            self.dialog.cancel_refresh(restore=True)

    def shutdown(self) -> None:
        self._retire()
        if self.dialog is not None:
            self.dialog.close()

    def _finished(
        self, snapshot: DiagnosticSnapshot | None, error: Exception | None
    ) -> None:
        if self.dialog is None or not self.dialog.refresh_in_flight:
            return
        if self.tray.lifecycle.closing or self._source_changed():
            self.cancel()
            return
        self._request = None
        if error is not None:
            self._failed(error)
            return
        if snapshot is None:
            self.warning("Diagnostic capture returned no result")
            return
        try:
            committed = self.tray.controller.commit_diagnostic_snapshot(snapshot)
        except Exception as failure:
            self._failed(failure)
            return
        self._display(committed, manual=True)

    def update(self, snapshot: DiagnosticSnapshot) -> None:
        # A queued live update can arrive after a newer manual capture or
        # after changing games. Only the player knows the current snapshot.
        if (
            not self.tray.lifecycle.shutting_down
            and self.tray.controller.get_latest_diagnostic() is snapshot
        ):
            self._display(snapshot, manual=False)

    def _display(self, snapshot: DiagnosticSnapshot, *, manual: bool) -> None:
        self._showing_snapshot = True
        self.tray.dashboard.set_diagnostic(snapshot)
        if self.dialog is not None and (manual or not self.dialog.refresh_in_flight):
            self.dialog.set_snapshot(snapshot)

    def runtime_changed(self) -> None:
        # A window retry or setup commit can rebind a ready reader in place.
        if self._source_changed():
            self.cancel()
        if (
            self._showing_snapshot
            and self.tray.controller.get_latest_diagnostic() is None
        ):
            self._showing_snapshot = False
            self.tray.dashboard.clear_diagnostic()
            if self.dialog is not None:
                self.dialog.clear_snapshot()

    def _failed(self, error: Exception) -> None:
        if isinstance(error, CaptureRegionNeedsCalibration):
            self.warning(str(error), remediation=("story-area", "Edit reading areas…"))
        else:
            self.warning(diagnostic_error_guidance(error))

    def warning(
        self, message: str, *, remediation: tuple[str, str] | None = None
    ) -> None:
        logging.getLogger(__name__).warning("Live diagnostics: %s", message)
        if self.dialog is not None:
            self.dialog.set_warning(
                message, remediation=remediation or diagnostic_remediation(message)
            )

    def _remediate(self, remediation: str) -> None:
        if remediation == "story-area":
            self.tray.reading_calibration.start()
        elif remediation == "macos-permissions":
            self.tray.open_macos_permissions()
        elif remediation == "settings":
            self.tray.open_settings()
