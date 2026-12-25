"""Own desktop Reading area capture, editing and the return to Settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from PIL import Image
from PySide6.QtCore import QObject, Qt, QTimer

from vntts.async_ui import LatestTaskRunner
from vntts.calibration import (
    CaptureWindowVisibility,
    DialogRegionOverlay,
    capture_calibration_preview,
    show_calibration_overlay,
)
from vntts.capture.targets import (
    DisplayCaptureTarget,
    WindowCaptureTarget,
    capture_target_binding,
)
from vntts.capture.window import WindowGeometry
from vntts.games import reading_layout_for_target
from vntts.ocr.regions import CaptureRegionNeedsCalibration
from vntts.reading.areas import ReadingAreas
from vntts.settings import capture_target_identity

if TYPE_CHECKING:
    from vntts.app import TrayApplication
    from vntts.settings_ui.dialog import SettingsDialog

_CHANGED = "The selected game changed. Edit the reading areas again."


@dataclass(frozen=True)
class _Binding:
    profile: str | None
    mode: str
    title: str | None
    window: tuple[int, int, str] | None

    def matches_target(self, target: object) -> bool:
        actual = capture_target_binding(target)
        if actual is None or capture_target_identity(
            *actual
        ) != capture_target_identity(self.mode, self.title):
            return False
        if self.window is None:
            return True
        selected = (
            target.selected_window if isinstance(target, WindowCaptureTarget) else None
        )
        return selected is not None and selected.identity == self.window


@dataclass
class _Edit:
    binding: _Binding
    dialog: SettingsDialog | None
    cancelled: Event = field(default_factory=Event)
    visibility: CaptureWindowVisibility | None = None
    target: object | None = None
    overlay: DialogRegionOverlay | None = None


def _capture(
    target: object | None, cancelled: Event
) -> tuple[WindowGeometry | None, Image.Image] | None:
    if cancelled.is_set():
        return None
    return capture_calibration_preview(target, cancel=cancelled)


class ReadingCalibration(QObject):
    """Keep each frozen frame attached to the game and draft that requested it."""

    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self._captured)
        self._current: _Edit | None = None
        self._returning: SettingsDialog | None = None

    @property
    def active(self) -> bool:
        return self._current is not None or self._returning is not None

    @property
    def concealed_for_capture(self) -> bool:
        return self._current is not None and self._current.visibility is not None

    @property
    def settings_pending(self) -> bool:
        return self._returning is not None or (
            self._current is not None and self._current.dialog is not None
        )

    @property
    def overlay(self) -> DialogRegionOverlay | None:
        return self._current.overlay if self._current else None

    def sync_controls(self, available: bool) -> None:
        self.tray.calibrate_action.setEnabled(available)
        self.tray.live_diagnostics.set_capture_controls_available(available)

    def start(self) -> None:
        tray = self.tray
        if self.active:
            if self.overlay is not None:
                tray.set_status("Finish editing the reading areas first.")
            return
        if not tray.lifecycle.accepting_actions:
            tray.set_status("Controller reconfiguration is already in progress")
            return
        if tray.live_stop_runner.active:
            tray.set_status("Live capture is already stopping; please wait")
            return
        if tray.controller.is_live_running is True:
            tray.live_diagnostics.set_calibration_pending(True)
            tray._stop_live_then(
                self._after_stop,
                "Stopping reading before editing the areas…",
                wait_for_speech=False,
                on_failure=self._stop_failed,
            )
            return
        self._begin(None)

    def _after_stop(self) -> None:
        self.tray.live_diagnostics.set_calibration_pending(False)
        self.start()

    def _stop_failed(self, error: Exception | None) -> None:
        self.tray.live_diagnostics.set_calibration_pending(False, error)

    def edit_settings(self, dialog: SettingsDialog) -> None:
        if self.active or not self.tray.lifecycle.accepting_actions:
            dialog._show_validation_message(
                "Finish the current operation before selecting an area."
            )
            self._queue_settings(dialog)
            return
        self._begin(dialog)

    def _binding(self, dialog: SettingsDialog | None = None) -> _Binding:
        if dialog is not None:
            mode, title = dialog.area_target()
            selected = (
                dialog.game_window.selected_window() if mode == "window" else None
            )
            profile = None
        else:
            settings = self.tray.settings
            mode, title = settings.capture_mode, settings.game_window_title
            selected = self.tray._configured_game_window()
            profile = settings.active_profile_id
        return _Binding(profile, mode, title, selected.identity if selected else None)

    def _begin(self, dialog: SettingsDialog | None) -> None:
        edit = self._current = _Edit(self._binding(dialog), dialog)
        screen = edit.binding.mode == "screen"
        if screen:
            edit.visibility = CaptureWindowVisibility(
                self, may_restore=lambda _window: not self.tray.lifecycle.shutting_down
            )
        else:
            self.tray.live_diagnostics.cancel()
        self.tray.set_status(
            "Capturing the screen…" if screen else "Capturing the game window…"
        )
        QTimer.singleShot(
            200 if screen else 0, self, partial(self._start_capture, edit)
        )

    def _capture_target(self, edit: _Edit) -> object:
        dialog = edit.dialog
        if dialog is None:
            # A cancelled settings apply can leave the reader on the previous game.
            target = self.tray.controller.capture_target
            if edit.binding.matches_target(target):
                return target
        if edit.binding.mode != "window":
            return DisplayCaptureTarget()
        title = (
            dialog.game_window.selected_text()
            if dialog is not None
            else edit.binding.title
        )
        selected = dialog.game_window.selected_window() if dialog is not None else None
        if selected is None:
            return self.tray.controller.window_capture_target(title)
        target = WindowCaptureTarget(title)
        target.bind_window(selected)
        return target

    def _start_capture(self, edit: _Edit) -> None:
        if edit is not self._current:
            return
        if self.tray.lifecycle.closing:
            self.cancel()
            return
        try:
            if edit.binding != self._binding(edit.dialog):
                raise ValueError(_CHANGED)
            edit.target = self._capture_target(edit)
        except Exception as error:
            self._capture_error(edit, error)
            return
        self.runner.start(_capture, edit.target, edit.cancelled)

    def _captured(
        self,
        result: tuple[WindowGeometry | None, Image.Image] | None,
        error: Exception | None,
    ) -> None:
        edit = self._current
        if edit is None:
            return
        if self.tray.lifecycle.closing:
            self.cancel()
            return
        if error is not None or result is None:
            self._capture_error(edit, error)
            return
        try:
            if edit.binding != self._binding(edit.dialog):
                raise ValueError(_CHANGED)
            self._open_overlay(edit, *result)
        except Exception as failure:
            self._capture_error(edit, failure)

    def _capture_error(self, edit: _Edit, error: Exception | None) -> None:
        message = f"Unable to capture the game image: {error or 'no image returned'}"
        if edit.dialog is not None:
            edit.dialog._show_validation_message(message)
        self._finish(edit)
        self.tray.show_error(message)

    def _open_overlay(
        self, edit: _Edit, geometry: WindowGeometry | None, background: Image.Image
    ) -> None:
        dialog = edit.dialog
        if dialog is not None:
            dialogue, scene = dialog.capture_areas()
            enabled = dialog.scene_enabled()
            detect_anecdotes = dialog.detect_anecdotes.isChecked()
            read_map_content = dialog.read_map_content.isChecked()
            read_screen_pages = dialog.read_screen_pages.isChecked()
            language = dialog.ocr_language.code()
            minimum = dialog.ocr_minimum_confidence.value()
        else:
            try:
                calibration = self.tray.controller._capture_calibration(
                    settings=self.tray.settings, target=edit.target, include_scene=True
                )
                dialogue, scene = calibration.dialogue, calibration.scene
            except CaptureRegionNeedsCalibration:
                dialogue, scene = None, None
            enabled = self.tray.settings.discover_text_layouts
            detect_anecdotes = self.tray.settings.detect_anecdotes
            read_map_content = self.tray.settings.read_map_content
            read_screen_pages = self.tray.settings.read_screen_pages
            language = self.tray.settings.ocr_language
            minimum = self.tray.settings.ocr_minimum_confidence
        overlay = edit.overlay = show_calibration_overlay(
            geometry,
            background=background,
            save_areas=partial(self._save, edit),
            capture_region=dialogue,
            story_region=scene,
            discover_text_layouts=enabled,
            read_screen_pages=read_screen_pages,
            game_layout=reading_layout_for_target(
                edit.binding.mode,
                edit.binding.title,
                detect_anecdotes=detect_anecdotes,
                read_map_content=read_map_content,
            ),
            story_recognizer=partial(
                self.tray.controller.preview_story_area,
                minimum_confidence=minimum,
                detect_anecdotes=detect_anecdotes,
                read_map_content=read_map_content,
                read_screen_pages=read_screen_pages,
                target=edit.target,
            ),
            draft=dialog is not None,
            language=language,
            minimum_confidence=minimum,
        )
        overlay.closed.connect(partial(self._closed, edit, overlay))
        overlay.save_failed.connect(self.tray.set_status)
        self.tray.set_status("Adjust the reading areas on the frozen image.")

    def _save(self, edit: _Edit, areas: ReadingAreas) -> None:
        if edit is not self._current or edit.cancelled.is_set():
            raise ValueError(_CHANGED)
        if edit.dialog is None:
            self._save_runtime(areas, binding=edit.binding)
        else:
            if edit.binding != self._binding(edit.dialog):
                raise ValueError(_CHANGED)
            edit.dialog.select_draft_areas(areas)

    def _closed(self, edit: _Edit, overlay: DialogRegionOverlay) -> None:
        overlay.deleteLater()
        if edit is not self._current:
            return
        saved = overlay.saved_areas is not None
        if not saved:
            message = "Reading area changes cancelled"
        elif edit.dialog is None:
            message = "Reading areas saved"
        else:
            message = "Reading areas selected. Save Settings to keep them."
        self.tray.set_status(message)
        self._finish(edit)
        readiness = self.tray.readiness_dialog
        if (
            saved
            and edit.dialog is None
            and readiness is not None
            and readiness.isVisible()
        ):
            readiness.update_settings(self.tray._loaded_settings())

    def _finish(self, edit: _Edit) -> None:
        if edit.visibility is not None:
            edit.visibility.restore()
        self._current = None
        if edit.dialog is not None:
            self._queue_settings(edit.dialog)
        self.tray.live_diagnostics.refresh_if_visible()

    def _queue_settings(self, dialog: SettingsDialog) -> None:
        # Keep ownership until exec() resumes, including the turn between
        # closing the overlay and delivering the queued callback.
        self._returning = dialog
        self.resume_settings()

    def resume_settings(self) -> None:
        if self._returning is not None and not self.tray.lifecycle.closing:
            QTimer.singleShot(
                0, self, partial(self._return_to_settings, self._returning)
            )

    def _return_to_settings(self, dialog: SettingsDialog) -> None:
        if self._returning is not dialog or self.tray.lifecycle.closing:
            return
        self._returning = None
        dialog.area_summary.edit_button.setFocus(Qt.FocusReason.OtherFocusReason)
        self.tray._edit_settings(dialog, areas=dialog.area_edits)

    def cancel(self) -> None:
        edit, self._current = self._current, None
        if edit is None:
            return
        edit.cancelled.set()
        if self.runner.cancel() and isinstance(edit.target, DisplayCaptureTarget):
            edit.target.close()
        if edit.overlay is not None:
            edit.overlay.close()
        if edit.visibility is not None:
            edit.visibility.restore()
        if edit.dialog is not None:
            self._queue_settings(edit.dialog)

    def shutdown(self) -> None:
        self.cancel()
        if self._returning is not None:
            self._returning.reject()
            self._returning = None

    def _save_runtime(self, areas: ReadingAreas, *, binding: _Binding) -> None:
        tray = self.tray
        if binding != self._binding():
            raise ValueError(_CHANGED)
        complete_setup = (
            tray._capture_setup_pending and tray.settings.capture_mode == "screen"
        )
        changed = areas.enabled != tray.settings.discover_text_layouts
        candidate = tray.settings.updated(
            onboarding_completed=complete_setup or tray.settings.onboarding_completed,
            discover_text_layouts=areas.enabled,
        )
        tray._save_settings_candidate(
            candidate, dialog_region=areas.dialogue, story_region=areas.scene
        )
        tray.settings = candidate
        if complete_setup:
            tray._capture_setup_pending = False
            tray.dashboard.set_configuration(tray._runtime_settings())
            tray.reading_controls.refresh()
        if changed:
            tray._start_configuration_apply(
                candidate,
                progress_status=None,
                success_status=None,
                after_apply=tray.live_diagnostics.refresh_if_visible,
            )
