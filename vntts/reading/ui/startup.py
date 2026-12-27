"""Coordinate Reading startup on the desktop, from window checks to playback."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QSignalBlocker

from vntts.application_lifecycle import ReadingStart
from vntts.async_ui import LatestTaskRunner
from vntts.capture.window import (
    WindowAmbiguousError,
    WindowCaptureError,
    WindowMinimizedError,
    WindowNotFoundError,
)
from vntts.reading.content.snapshot import matches_title, name_key
from vntts.reading.ui.preparation import reading_pack_identity
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    user_preferences,
)

if TYPE_CHECKING:
    from pathlib import Path

    from vntts.app import TrayApplication
    from vntts.reading.content.story_content import GameContent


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


class ReadingStartupController(QObject):
    """Own the requested source and its retry until Reading takes over."""

    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.runner = LatestTaskRunner(self)
        self.runner.finished.connect(self.finished)
        self.retry_settings: AppSettings | None = None
        self._retry_start: ReadingStart | None = None
        self.window_hint: str | None = None
        self._pending_catalogs: dict[Path, tuple[str, str | None]] = {}

    def catalog_imported(self, content: GameContent) -> None:
        # Stories can publish while Reading is live. Keep the current matcher
        # and queued speech until the next request, even if Stories closes.
        path = content.story_index
        self._pending_catalogs.pop(path, None)
        snapshot = self.tray.controller.prepared_audio.snapshot
        if snapshot is None:
            return
        previous = next(
            (
                row.revision.source_sha256
                for row in snapshot.catalogs
                if row.story_index == path
            ),
            None,
        )
        if previous != content.story_index_sha256:
            self._pending_catalogs[path] = content.game, previous

    def catalog_changed(self) -> bool:
        """Only refresh the selected game, including its first installation."""
        if not self._pending_catalogs:
            return False
        controller = self.tray.controller
        snapshot = controller.prepared_audio.snapshot
        if snapshot is None:
            return False
        settings = controller.settings
        loaded = {
            row.story_index: row.revision.source_sha256 for row in snapshot.catalogs
        }
        for path, (game, previous) in tuple(self._pending_catalogs.items()):
            if loaded.get(path) != previous:
                # Another settings apply or discovery pass already admitted it.
                del self._pending_catalogs[path]
                continue
            # With no catalog yet, only automatic discovery can bind by title.
            if previous is not None or (
                not settings.story_index
                and not settings.game_pack
                and matches_title(game, name_key(settings.game_window_title or ""))
            ):
                return True
        return False

    def clear_retry(self) -> None:
        self.retry_settings = None
        self._retry_start = None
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

    def window_failed(self, hint: str, message: str) -> None:
        tray = self.tray
        # A worker can report the failure before applying the requested
        # settings. The currently loaded story may belong to a previous start.
        start = tray.lifecycle.reading_start
        if start is not None and start.settings is not None:
            self._retry_start = start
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
        if self.retry_settings != settings:
            self._retry_start = None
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
            tray.live_diagnostics.runtime_changed()
        if pending is not None:
            self.clear_retry()
            tray.last_controller_error = None
            tray.reading_controls.refresh()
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
            self._retry_start is None
            and tray.lifecycle.ready
            and pending == tray.controller.settings
        ):
            self.prepare(
                start_live=True, reading_settings=pending, reveal_game=reveal_game
            )
            return False
        if not window_checked and not from_ocr and self.catalog_changed():
            self.prepare(
                start_live=True,
                reading_settings=tray.controller.settings,
                reveal_game=reveal_game,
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
        if tray._loaded_settings().read_screen_pages:
            return tray._toggle_controller_live()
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
        if not settings.needs_live_speech:
            return True
        return settings.live_model_selected and self.tray.model_setup.is_ready_for_use(
            settings.speech_backend, model_name=settings.tts_model
        )

    def prepare(
        self,
        *,
        start_live: bool = False,
        read_once: bool = False,
        require_preparation: bool = False,
        reading_settings: AppSettings | None = None,
        reveal_game: bool = False,
    ) -> None:
        tray = self.tray
        if not tray.lifecycle.accepting_actions or tray.live_stop_runner.active:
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
        if start_live or read_once:
            tray.session_timings.begin_reading(monotonic())
        if not tray._audio_runtime_available():
            tray._set_reading_status(
                tray._audio_runtime_error or "Select Audio setup before reading."
            )
            return

        # A retry or catalog refresh keeps the requested playback source.
        reading = reading_settings or self.source_settings(
            require_preparation=require_preparation
        )
        if reading is None:
            tray._set_reading_status(
                "Resume generation to make Read available for this story."
            )
            tray.dashboard.show_stories()
            return
        tray.suspend_voice_auditions()
        reason = (
            self._retry_start.sequence_reason
            if self._retry_start is not None and reading_settings == self.retry_settings
            else tray.preparation_reading.reason_for(
                reading, require_preparation=require_preparation
            )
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
        reuse = tray.session_owner.can_reuse_runtime(reading)
        resume = start_live or (reuse and tray.controller.is_live_running is True)
        generation = tray._begin_controller_lifecycle(preserve_runtime=reuse)
        tray.lifecycle.reading_start = start = ReadingStart(
            generation,
            resume,
            reading,
            reason,
            reuse_runtime=reuse,
            read_once=read_once,
        )
        tray._set_reading_status(
            "Reading will start automatically when ready."
            if start.autostart
            else "Preparing reading. Controls will unlock when ready."
        )
        tray.reading_controls.refresh_playback()
        self.runner.start(
            tray.session_owner.start, generation, settings=reading, reuse_runtime=reuse
        )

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
        if error is not None or not ready:
            self._start_failed(start, error)
            return
        tray.signals.ready_changed.emit(True)
        if not tray.lifecycle.may_continue(start.generation):
            return
        if tray.preparation_reading.preparing and (
            settings is None or not settings.read_screen_pages
        ):
            tray._set_reading_status(
                "Reading uses finished recordings while preparation continues. "
                "If you catch up, it waits for that dialogue instead of starting "
                "a second TTS generation."
            )
        elif settings is not None and not (
            start.autostart and tray.lifecycle.may_resume(start.generation)
        ):
            tray._set_reading_status("Reading is ready. Select Start reading.")
        if tray.hotkey_listener is None:
            tray.schedule_hotkeys()
        if (
            start.autostart
            and tray.lifecycle.may_resume(start.generation)
            and not tray.controller.is_live_running
        ):
            if self.catalog_changed():
                tray._set_reading_status(
                    "Stories changed during setup. Start reading again."
                )
            elif start.read_once:
                tray.read_once(indexed_current=False)
            else:
                tray.toggle_live(window_checked=True)

    def _start_failed(self, start: ReadingStart, error: Exception | None) -> None:
        tray = self.tray
        settings = start.settings
        window_failed = self.window_hint is not None or (
            error is not None and self._recover_window(error, settings)
        )
        if window_failed:
            # The controller can already hold the requested settings when
            # capture fails. Retrying must finish the handoff first.
            self._retry_start = start
            self.retry_settings = settings
        if start.reuse_runtime and tray.controller.is_ready:
            if not window_failed:
                message = "Unable to connect in-progress prepared audio"
                tray.show_error(message if error is None else f"{message}: {error}")
                tray._set_reading_status(
                    "Unable to connect prepared audio. Start reading to try again."
                )
            return
        if error is not None and not window_failed:
            tray.last_controller_error = f"Unable to initialize controller: {error}"
            tray.show_error(tray.last_controller_error)
        if not tray.last_controller_error:
            tray.last_controller_error = "Unable to initialize reading."
        if settings is not None and not window_failed:
            tray._set_reading_status(tray.last_controller_error)
        tray.signals.ready_changed.emit(False)
