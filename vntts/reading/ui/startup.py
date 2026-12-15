"""Coordinate Reading startup on the desktop, from window checks to playback."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QSignalBlocker, Signal

from vntts.application_lifecycle import ReadingStart
from vntts.async_ui import LatestTaskRunner
from vntts.capture.window import (
    WindowAmbiguousError,
    WindowCaptureError,
    WindowMinimizedError,
    WindowNotFoundError,
)
from vntts.reading.sequence.status import SequenceUnavailableReason
from vntts.reading.ui.preparation import reading_pack_identity
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    restart_required_setting_changes,
    user_preferences,
)

if TYPE_CHECKING:
    from vntts.app import TrayApplication


def window_recovery_hint(error: BaseException) -> str | None:
    for cause in (error, error.__cause__):
        if isinstance(cause, WindowMinimizedError):
            return "Restore the game window or choose another window."
        if isinstance(cause, WindowAmbiguousError):
            return "Close duplicate game windows or choose another window."
        if isinstance(cause, WindowNotFoundError):
            return "Open the game or choose another window."
    return None


def _same_target(first: AppSettings, second: AppSettings) -> bool:
    return capture_target_identity(
        first.capture_mode, first.game_window_title
    ) == capture_target_identity(second.capture_mode, second.game_window_title)


def _can_reuse_runtime(loaded: AppSettings, requested: AppSettings) -> bool:
    return (
        loaded.live_sequence_mode == requested.live_sequence_mode
        and not restart_required_setting_changes(loaded, requested)
    )


class ReadingStartupController(QObject):
    """Own the requested source and its retry until Reading takes over."""

    _window_failed = Signal(int, str, str)

    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self.finished)
        self.retry_settings: AppSettings | None = None
        self.window_hint: str | None = None
        self._window_failed.connect(self._window_error)

    def clear_retry(self) -> None:
        self.retry_settings = None
        self.window_hint = None

    def retry_for_capture(self, candidate: AppSettings) -> AppSettings | None:
        pending = self.retry_settings
        if pending is None or not _same_target(pending, candidate):
            return None
        return pending.updated(
            capture_mode=candidate.capture_mode,
            game_window_title=candidate.game_window_title,
            active_profile_id=candidate.active_profile_id,
            onboarding_completed=candidate.onboarding_completed,
        )

    def update_offline_preferences(self, candidate: AppSettings) -> None:
        if self.retry_settings is not None:
            self.retry_settings = self.retry_settings.with_offline_preferences(
                candidate
            )

    def report_window_error(self, hint: str, message: str) -> None:
        # Capture failures can be reported by the reader's worker thread.
        self._window_failed.emit(self.tray.session_owner.generation, hint, message)

    def _window_error(self, generation: int, hint: str, message: str) -> None:
        tray = self.tray
        if not tray.lifecycle.is_current(generation):
            return
        # A worker can report the failure before applying the requested
        # settings. The currently loaded story may belong to a previous start.
        start = tray.lifecycle.reading_start
        if start is not None and start.settings is not None:
            self.retry_settings = start.settings
        elif self.retry_settings is None:
            loaded = tray.controller.settings
            self.retry_settings = (
                loaded if isinstance(loaded, AppSettings) else tray._runtime_settings()
            )
        changed = hint != self.window_hint
        self.window_hint = hint
        tray._show_window_recovery(hint, message, notify=changed)

    def _recover_window(self, error: Exception, settings: AppSettings | None) -> bool:
        if window_recovery_hint(error) is None:
            return False
        self.retry_settings = settings
        self.tray.report_controller_error(error)
        return True

    def window_available(self, settings: AppSettings) -> bool:
        tray = self.tray
        pending = self.retry_settings
        if settings.capture_mode == "window":
            try:
                tray.controller.check_reading_window(
                    settings.game_window_title,
                    retry=pending is not None and _same_target(pending, settings),
                )
            except (WindowCaptureError, OSError) as error:
                if not self._recover_window(error, settings):
                    tray.report_controller_error(error)
                return False
        if pending is not None:
            self.clear_retry()
            tray.last_controller_error = None
            tray._apply_controller_action_state()
        return True

    def start_live(
        self,
        *,
        can_initialize: bool,
        window_checked: bool,
        from_ocr: bool,
        reveal_game: bool,
    ) -> bool:
        tray = self.tray
        pending = self.retry_settings
        if can_initialize and not (
            tray.lifecycle.ready and pending == tray.controller.settings
        ):
            self.prepare(
                start_live=True, reading_settings=pending, reveal_game=reveal_game
            )
            return False
        if not window_checked:
            tray.session_timings.begin_reading(monotonic())
        if not tray._audio_runtime_available():
            return False
        if not window_checked and not self.window_available(tray.controller.settings):
            return False
        if reveal_game:
            tray._reveal_reading_window(tray.controller.settings)
        if from_ocr:
            return tray._start_live_from_ocr()
        return tray.live_scope.start()

    def source_settings(
        self, *, require_preparation: bool = False
    ) -> AppSettings | None:
        if require_preparation:
            return self.tray.preparation_reading.available_settings()
        return user_preferences(self.tray.settings)

    def loaded_source_matches(self) -> bool:
        tray = self.tray
        loaded = tray.controller.settings
        if not isinstance(loaded, AppSettings):
            return True
        requested = tray.preparation_reading.loaded_settings() or user_preferences(
            tray.settings
        )
        return (
            reading_pack_identity(loaded) == reading_pack_identity(requested)
            and loaded.live_sequence_mode == requested.live_sequence_mode
        )

    def _model_ready(self, settings: AppSettings) -> bool:
        if settings.story_index and settings.audio_source_policy != "live-tts-only":
            return True
        return settings.live_model_selected and self.tray.model_setup.is_ready_for_use(
            settings.speech_backend, model_name=settings.tts_model
        )

    def prepare(
        self,
        *,
        start_live: bool = False,
        require_preparation: bool = False,
        reading_settings: AppSettings | None = None,
        reveal_game: bool = False,
    ) -> None:
        tray = self.tray
        if not tray.lifecycle.accepting_actions:
            tray._set_reading_status(
                "VNTTS is shutting down."
                if tray.lifecycle.closing
                else "Reading controls are updating. Try Read again when ready."
            )
            return
        if tray.narrator_dialog is not None:
            tray._set_reading_status(
                "Save or cancel your voice selection before reading."
            )
            tray.dashboard.show_voices()
            return
        if start_live:
            tray.session_timings.begin_reading(monotonic())
        if not tray._audio_runtime_available():
            tray._set_reading_status(
                tray._audio_runtime_error or "Select Audio setup before reading."
            )
            return

        # Only a retry explicitly carries forward a failed window's source.
        reading = reading_settings or self.source_settings(
            require_preparation=require_preparation
        )
        if reading is None:
            tray._set_reading_status(
                "Resume generation to make Read available for this story."
            )
            tray.dashboard.show_stories()
            return
        tray.voice_auditions.suspend()
        reason = tray.preparation_reading.reason_for(
            reading, require_preparation=require_preparation
        )
        with QSignalBlocker(tray.dashboard.sections):
            tray.dashboard.show_reading()
        if not tray.settings.onboarding_completed:
            tray._set_reading_status(
                "Finish Reading setup to read this story. Background preparation will continue."
                if require_preparation
                else "Finish Reading setup before starting to read."
            )
            tray.run_onboarding(
                reading_settings=reading if require_preparation else reading_settings,
                start_live=start_live,
            )
            return
        if start_live and not self.window_available(reading):
            return
        if not self._model_ready(reading):
            tray._set_reading_status(
                "Choose an installed live reading model in Settings. Manage downloads under Models."
            )
            return
        if start_live and reveal_game:
            tray._reveal_reading_window(reading)
        loaded = tray.controller.settings
        if (
            isinstance(loaded, AppSettings)
            and _can_reuse_runtime(loaded, reading)
            and self.attach(reading, start_live=start_live, sequence_reason=reason)
        ):
            return
        generation = tray._begin_controller_lifecycle()
        tray.lifecycle.reading_start = ReadingStart(
            generation, start_live, reading, reason
        )
        tray._set_reading_status(
            "Preparing reading; it will start automatically when ready."
            if start_live
            else "Loading the speech model and voices; controls will unlock "
            "automatically when ready"
        )
        tray._apply_runtime_control_state(tray._runtime_control_state())
        self.runner.start(self.initialize, generation, reading)

    def attach(
        self,
        runtime_settings: AppSettings,
        *,
        start_live: bool,
        sequence_reason: SequenceUnavailableReason | None = None,
    ) -> bool:
        tray = self.tray
        if not tray.controller.is_ready:
            # Cold startup applies these settings in the reading worker, where
            # recognition can warm up alongside the content preparation.
            return False
        generation = tray._begin_controller_lifecycle(preserve_runtime=True)
        failure: Exception | None = None
        try:
            applied = tray.session_owner.attach(generation, runtime_settings)
        except Exception as error:
            applied = False
            failure = error
        finally:
            current = tray._finish_controller_lifecycle(generation)
        if not current:
            return True
        if not applied:
            if failure is not None and self._recover_window(failure, runtime_settings):
                return True
            if self.window_hint is not None:
                self.retry_settings = runtime_settings
                return True
            message = "Unable to connect in-progress prepared audio"
            tray.show_error(message if failure is None else f"{message}: {failure}")
            tray._set_reading_status(
                "Unable to connect prepared audio. Start reading to try again."
            )
            return True
        tray.preparation_reading.retain(
            runtime_settings, sequence_reason=sequence_reason
        )
        if tray.controller.is_ready:
            tray.lifecycle.ready = True
            tray.preparation_reading.bind()
            tray._apply_controller_action_state()
            if tray.preparation_reading.preparing:
                tray._set_reading_status(
                    "Reading uses finished recordings while preparation continues. "
                    "If you catch up, it waits for that dialogue instead of starting "
                    "a second TTS generation."
                )
            elif not start_live:
                tray._set_reading_status("Reading is ready. Select Start reading.")
            if (
                start_live
                and tray.lifecycle.may_resume(generation)
                and not tray.controller.is_live_running
            ):
                tray.toggle_live(window_checked=True)
            return True
        return False

    def initialize(self, generation: int, settings: AppSettings) -> bool:
        """Run in the worker using the settings captured by the UI thread."""
        tray = self.tray
        loaded = tray.controller.settings
        if isinstance(loaded, AppSettings) and (
            reading_pack_identity(loaded) != reading_pack_identity(settings)
            or not _can_reuse_runtime(loaded, settings)
        ):
            return tray.session_owner.start(generation, settings=settings)
        return tray.session_owner.start(generation)

    def finished(self, ready: bool | None, error: Exception | None) -> None:
        tray = self.tray
        start = tray.lifecycle.take_reading_start()
        if start is None:
            return
        settings = start.settings
        if ready and error is None and settings is not None:
            tray.preparation_reading.retain(
                settings, sequence_reason=start.sequence_reason
            )
        if not tray._finish_controller_lifecycle(start.generation):
            return
        if error is not None:
            if not self._recover_window(error, settings):
                tray.last_controller_error = f"Unable to initialize controller: {error}"
                tray.show_error(tray.last_controller_error)
            ready = False
        if not ready and not tray.last_controller_error:
            tray.last_controller_error = "Unable to initialize reading."
        if not ready and settings is not None and self.window_hint is None:
            tray._set_reading_status(
                tray.last_controller_error or "Unable to initialize reading."
            )
        tray.signals.ready_changed.emit(ready)
        if not ready or not tray.lifecycle.may_continue(start.generation):
            return
        if settings is not None and not (
            start.start_live and tray.lifecycle.may_resume(start.generation)
        ):
            tray._set_reading_status("Reading is ready. Select Start reading.")
        if tray.hotkey_listener is None:
            tray.schedule_hotkeys()
        if (
            start.start_live
            and tray.lifecycle.may_resume(start.generation)
            and not tray.controller.is_live_running
        ):
            tray.toggle_live(window_checked=True)
