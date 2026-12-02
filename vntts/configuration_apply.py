"""Background application of already-persisted desktop configuration."""

from collections.abc import Callable
from enum import IntEnum
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Protocol

from PySide6.QtCore import QObject, SignalInstance
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QMenu, QPushButton, QTabWidget

from vntts.action_icons import set_action_icon
from vntts.async_ui import LatestTaskRunner
from vntts.player_session import PlayerSessionOwner
from vntts.settings import (
    AppSettings,
    is_live_sequence_audio_mode,
    reconcile_capture_target,
    restart_required_setting_changes,
    user_preferences,
)
from vntts.window_capture import WindowInfo

if TYPE_CHECKING:
    from vntts.app import SettingsDialog
    from vntts.durable_settings import CaptureAreaEdits
    from vntts.ocr import DialogRegion
    from vntts.pregeneration_ui import OfflineAudioPreparationDialog


class AreaSelection(IntEnum):
    DIALOGUE = 2
    STORY = 3


class _ConfigurationDialog(Protocol):
    def exec(self) -> int: ...

    def settings(self) -> AppSettings: ...


class _Controller(Protocol):
    settings: AppSettings

    @property
    def is_ready(self) -> bool: ...

    @property
    def is_live_running(self) -> bool: ...

    def shutdown(self) -> None: ...

    def apply_settings(
        self, settings: AppSettings, *, cancellation: Event | None = None
    ) -> bool | None: ...

    def prepare_startup(self) -> None: ...

    def request_shutdown(self) -> None: ...

    def start(self) -> bool | None: ...

    def cancel_settings_apply(self, cancellation: Event) -> bool: ...

    def select_game_window(
        self, window: WindowInfo, *, bind_current: bool = False
    ) -> None: ...

    def set_auto_advance_enabled(self, enabled: bool) -> bool: ...


class _Dashboard(Protocol):
    live_button: QPushButton
    sections: QTabWidget
    prepare_reading_button: QPushButton

    def set_configuration(self, settings: AppSettings) -> None: ...

    def show_reading(self) -> None: ...


class _Signals(Protocol):
    onboarding_test_finished: SignalInstance
    hotkeys_requested: SignalInstance


class ConfigurationApplyMixin:
    _active_settings_dialog: "SettingsDialog | None" = None
    cancel_configuration_action: QAction
    configuration_runner: LatestTaskRunner
    _configuration_generation: int | None
    _configuration_cancellation: Event | None
    _configuration_success_status: str | None
    _configuration_refresh_hotkeys: bool
    _configuration_restart: bool
    _configuration_after_apply: Callable[[], object] | None

    if TYPE_CHECKING:
        settings: AppSettings
        controller: _Controller
        session_owner: PlayerSessionOwner
        dashboard: _Dashboard
        signals: _Signals
        pregeneration_dialog: OfflineAudioPreparationDialog | None
        setup_menu: QMenu
        settings_action: QAction
        sequence_resync_action: QAction
        sequence_expected_action: QAction
        _controller_busy: bool
        _settings_area_dialog: SettingsDialog | None
        _last_saved_settings: AppSettings | None
        _controller_ready: bool
        last_controller_error: str | None
        _capture_setup_pending: bool
        _shutting_down: bool
        live_stop_runner: LatestTaskRunner

        def _needs_modal_stop(self) -> bool: ...

        def _stop_live_then(
            self, continuation: Callable[[], object], status: str
        ) -> bool: ...

        def _begin_controller_lifecycle(
            self, cancellation: Event | None = None
        ) -> int: ...

        def _finish_controller_lifecycle(self) -> None: ...

        def _lifecycle_is_current(self, generation: int | None) -> bool: ...

        def set_status(self, message: str | None) -> None: ...

        def set_ready(self, ready: bool) -> None: ...

        def show_error(self, message: str) -> None: ...

        def _create_settings_dialog(self) -> SettingsDialog: ...

        def _pick_settings_area(
            self, dialog: SettingsDialog, selection: AreaSelection
        ) -> None: ...

        def _create_asset_manager_dialog(self) -> _ConfigurationDialog: ...

        def _configure_macos_launch_at_login(self, enabled: bool) -> None: ...

        def _update_auto_advance_action(self) -> None: ...

        def _sync_active_profile(
            self, *, report_error: Callable[[str], None] | None = None
        ) -> bool: ...

        def _save_settings_candidate(
            self,
            candidate: AppSettings,
            *,
            dialog_region: DialogRegion | None = None,
            story_region: DialogRegion | None = None,
            area_edits: CaptureAreaEdits | None = None,
        ) -> Path: ...

        def _runtime_settings(
            self, settings: AppSettings | None = None
        ) -> AppSettings: ...

    def _refresh_preparation_settings(self) -> None:
        preparation = self.pregeneration_dialog
        if preparation is not None:
            playback_settings = self._runtime_settings()
            if not preparation.has_pending_work():
                preparation.apply_narrator_settings(self.settings)
                preparation.publisher.base_pack = (
                    Path(pack).expanduser().resolve()
                    if (pack := playback_settings.game_pack)
                    else None
                )
            preparation.apply_playback_settings(playback_settings)

    def _setup_configuration_apply(self) -> None:
        if not isinstance(self, QObject):
            raise TypeError("ConfigurationApplyMixin requires a QObject host")
        self.cancel_configuration_action = QAction("Cancel settings apply", self)
        set_action_icon(self.cancel_configuration_action, "x")
        self.cancel_configuration_action.setVisible(False)
        self.cancel_configuration_action.setEnabled(False)
        self.cancel_configuration_action.setStatusTip(
            "Cancel only the current runtime apply; saved settings are retained"
        )
        self.cancel_configuration_action.triggered.connect(
            self.cancel_configuration_apply
        )
        self.setup_menu.insertAction(
            self.settings_action,
            self.cancel_configuration_action,
        )
        self.configuration_runner = LatestTaskRunner(self)
        self.configuration_runner.finished.connect(self._configuration_apply_finished)
        self.configuration_runner.activeChanged.connect(
            self._configuration_runner_active_changed
        )
        self._configuration_generation = None
        self._configuration_cancellation = None
        self._configuration_success_status = None
        self._configuration_refresh_hotkeys = False
        self._configuration_restart = False
        self._configuration_after_apply = None

    def _configuration_runner_active_changed(self, active: bool) -> None:
        self.cancel_configuration_action.setVisible(active)
        self.cancel_configuration_action.setEnabled(active and not self._shutting_down)

    def _start_configuration_apply(
        self,
        settings: AppSettings,
        *,
        progress_status: str | None,
        success_status: str | None,
        refresh_hotkeys: bool = False,
        restart: bool = False,
        after_apply: Callable[[], object] | None = None,
    ) -> None:
        settings = self._runtime_settings(settings)
        # A cancelled replacement can leave the saved and loaded identities apart.
        restart = restart or (
            self._controller_ready
            and bool(
                restart_required_setting_changes(self.controller.settings, settings)
            )
        )
        self._refresh_preparation_settings()
        cancellation = Event()
        generation = self._begin_controller_lifecycle(cancellation)
        self._configuration_generation = generation
        self._configuration_cancellation = cancellation
        self._configuration_success_status = success_status
        self._configuration_refresh_hotkeys = bool(refresh_hotkeys)
        self._configuration_restart = restart
        self._configuration_after_apply = after_apply
        if progress_status is not None:
            self.set_status(progress_status)
        self.configuration_runner.start(
            self.session_owner.configure,
            generation,
            settings,
            self._configuration_cancellation,
            restart=restart,
        )

    def cancel_configuration_apply(self) -> None:
        self._configuration_after_apply = None
        cancellation = self._configuration_cancellation
        if cancellation is None or not self.configuration_runner.active:
            self.set_status("No runtime configuration apply is in progress")
            return
        if self._configuration_restart:
            self.session_owner.cancel()
            self.cancel_configuration_action.setEnabled(False)
            self.set_status(
                "Cancelling narrator reload; saved selection remains for restart..."
            )
            return
        if self.controller.cancel_settings_apply(cancellation):
            self.session_owner.cancel()
            self.cancel_configuration_action.setEnabled(False)
            self.set_status(
                "Cancelling runtime apply; saved settings remain for restart..."
            )
            return
        self.cancel_configuration_action.setEnabled(False)
        self.set_status("Runtime configuration apply is already completing")

    def _configuration_apply_finished(
        self, result: tuple[bool, bool] | None, error: Exception | None
    ) -> None:
        generation = self._configuration_generation
        after_apply = self._configuration_after_apply
        cancellation = self._configuration_cancellation
        reported_error = self.last_controller_error
        self._configuration_after_apply = None
        self._configuration_generation = None
        self._configuration_cancellation = None
        if not self._lifecycle_is_current(generation):
            return
        self._finish_controller_lifecycle()
        if self._configuration_restart:
            self.set_ready(self.controller.is_ready)
            self._configuration_restart = False
        if error is not None:
            self.show_error(
                "Settings were saved, but runtime reconfiguration failed: "
                f"{error}. Restart the application to apply them."
            )
            return
        assert result is not None
        current, applied = result
        if not current:
            return
        if not applied:
            if cancellation is not None and cancellation.is_set():
                self.set_status(
                    "Runtime apply cancelled; saved settings will take effect after restart"
                )
            elif reported_error is None:
                self.show_error(
                    "Settings were saved, but runtime reconfiguration failed. "
                    "Restart the application to apply them."
                )
            return
        if self._configuration_refresh_hotkeys:
            self.signals.hotkeys_requested.emit()
        self._configuration_refresh_hotkeys = False
        if self._configuration_success_status is not None:
            self.set_status(self._configuration_success_status)
        self._configuration_success_status = None
        if after_apply is not None:
            after_apply()

    def _report_settings_failure(
        self, message: str, restore_voice_bindings: Callable[[], None]
    ) -> None:
        try:
            restore_voice_bindings()
        except (OSError, ValueError) as error:
            message += f"; restoring the previous voice selection also failed: {error}"
        self.show_error(message)

    def _save_capture_selection(
        self,
        candidate: AppSettings,
        areas: "CaptureAreaEdits | None" = None,
    ) -> tuple[AppSettings, Path]:
        candidate, changed = reconcile_capture_target(self.settings, candidate)
        if not areas:
            path = self._save_settings_candidate(candidate)
        else:
            if candidate.capture_mode == "screen" and ("screen", None) in areas:
                candidate = candidate.updated(onboarding_completed=True)
            path = self._save_settings_candidate(candidate, area_edits=areas)
        if changed or areas:
            if self._last_saved_settings is not None:
                candidate = candidate.updated(
                    onboarding_completed=self._last_saved_settings.onboarding_completed
                )
            self._capture_setup_pending = not candidate.onboarding_completed
        return candidate, path

    def _save_settings_with_login_rollback(
        self,
        updated_settings: AppSettings,
        original_settings: AppSettings,
        *,
        restore_voice_bindings: Callable[[], None],
        areas: "CaptureAreaEdits | None" = None,
    ) -> tuple[AppSettings, Path] | None:
        launch_changed = (
            updated_settings.launch_at_login != original_settings.launch_at_login
        )
        if launch_changed:
            try:
                self._configure_macos_launch_at_login(updated_settings.launch_at_login)
            except OSError as error:
                self._report_settings_failure(
                    f"Unable to configure launch at login: {error}",
                    restore_voice_bindings,
                )
                return None
        try:
            return self._save_capture_selection(updated_settings, areas)
        except (OSError, ValueError) as error:
            rollback_error = None
            if launch_changed:
                try:
                    self._configure_macos_launch_at_login(
                        original_settings.launch_at_login
                    )
                except OSError as caught_error:
                    rollback_error = caught_error
            message = f"Unable to save settings: {error}"
            if rollback_error is not None:
                message += f"; launch-at-login rollback also failed: {rollback_error}"
            self._report_settings_failure(message, restore_voice_bindings)
            return None

    def open_settings(self, *, section: str | None = None) -> None:
        current = self._active_settings_dialog
        if current is not None:
            if section:
                current.section_navigation.setCurrentText(section)
            current.raise_()
            return
        if self._settings_area_dialog is not None:
            self.set_status("Finish or cancel area selection to return to Settings.")
            return
        if self._controller_busy or self._shutting_down:
            self.set_status("Controller reconfiguration is already in progress")
            return
        if self.live_stop_runner.active:
            self.set_status("Live capture is already stopping; please wait")
            return
        if self._needs_modal_stop():
            self._stop_live_then(
                lambda: self.open_settings(section=section),
                "Stopping reading before opening Settings...",
            )
            return
        dialog = self._create_settings_dialog()
        if section:
            dialog.section_navigation.setCurrentText(section)
        self._edit_settings(dialog)

    def _edit_settings(
        self, dialog: SettingsDialog, *, areas: "CaptureAreaEdits | None" = None
    ) -> None:
        if self._shutting_down:
            dialog.reject()
            return
        self._active_settings_dialog = dialog
        try:
            result = dialog.exec()
        finally:
            self._active_settings_dialog = None
        if result in (AreaSelection.DIALOGUE, AreaSelection.STORY):
            self._pick_settings_area(dialog, AreaSelection(result))
            return
        if result != QDialog.DialogCode.Accepted:
            return
        try:
            updated_settings = user_preferences(dialog.settings())
        except (OSError, ValueError) as error:
            self._report_settings_failure(
                f"Unable to read settings: {error}",
                dialog.restore_initial_voice_bindings,
            )
            return
        original_settings = self.settings
        saved = self._save_settings_with_login_rollback(
            updated_settings,
            original_settings,
            restore_voice_bindings=dialog.restore_initial_voice_bindings,
            areas=areas,
        )
        if saved is None:
            return
        updated_settings, _path = saved
        selected_window = dialog.game_window.selected_window()
        if (
            updated_settings.capture_mode == "window"
            and isinstance(selected_window, WindowInfo)
            and selected_window.title.strip().casefold()
            == (updated_settings.game_window_title or "").strip().casefold()
        ):
            self.controller.select_game_window(selected_window)
        restart_changes = restart_required_setting_changes(
            self.controller.settings if self._controller_ready else original_settings,
            updated_settings,
        )
        self.settings = updated_settings
        runtime_settings = self._runtime_settings()
        self.dashboard.set_configuration(runtime_settings)
        self.sequence_resync_action.setVisible(
            is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
        )
        self.sequence_expected_action.setVisible(
            is_live_sequence_audio_mode(runtime_settings.live_sequence_mode)
        )
        self._update_auto_advance_action()
        self._sync_active_profile()
        self._start_configuration_apply(
            self.settings,
            progress_status=None,
            success_status=None,
            refresh_hotkeys=True,
            restart=bool(restart_changes and self._controller_ready),
        )

    def open_assets(self) -> None:
        if self._controller_busy or self._shutting_down:
            self.set_status("Controller reconfiguration is already in progress")
            return
        dialog = self._create_asset_manager_dialog()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        candidate = user_preferences(dialog.settings())
        try:
            path = self._save_settings_candidate(candidate)
        except OSError as error:
            self.show_error(f"Unable to save voice library settings: {error}")
            return
        self.settings = candidate
        self.dashboard.set_configuration(self._runtime_settings())
        profile_synced = self._sync_active_profile()
        profile_suffix = ""
        if not profile_synced:
            profile_suffix = "; active profile could not be updated"
        self._start_configuration_apply(
            self.settings,
            progress_status="Applying voice library settings...",
            success_status=(
                f"Assets updated; speech reloaded. Saved to {path}{profile_suffix}"
                if self._controller_ready
                else f"Assets updated. Saved to {path}{profile_suffix}"
            ),
            restart=bool(self._controller_ready),
        )
