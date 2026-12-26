"""Coordinate the Reading setup wizard, its preview and saved preferences."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from threading import Event
from time import perf_counter
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, QThread, QTimer, Signal
from PySide6.QtWidgets import QDialog, QWidget

from vntts.async_ui import LatestTaskRunner
from vntts.calibration import CaptureWindowVisibility
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowInfo
from vntts.cleanup import cleanup_on_exit
from vntts.controller import AppController
from vntts.dialog_capture import format_runtime_error
from vntts.durable_settings import remembered_capture_areas, remembered_game_content
from vntts.ocr.regions import CaptureRegionNeedsCalibration
from vntts.onboarding_ui import OnboardingWizard, ReadingTestPhase
from vntts.reading.ui.preparation import preparation_audio_identity
from vntts.reading.ui.preview import (
    CANCELLED,
    ModelSetupRequired,
    PreviewResult,
    PreviewSuccess,
    ReadingPreview,
)
from vntts.settings import (
    AppSettings,
    capture_target_identity,
    content_path_setting_names,
    user_preferences,
)
from vntts.speech.model_choices import POCKET_BACKEND

if TYPE_CHECKING:
    from vntts.app import TrayApplication


@dataclass
class _CaptureRequest:
    generation: int
    cancelled: Event
    ready: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)
    restored: Event = field(default_factory=Event)
    visibility: CaptureWindowVisibility | None = None
    wizard: QWidget | None = None


class ReadingSetupController(QObject):
    """Own a setup draft until it is saved, discarded or closed at shutdown."""

    test_finished = Signal(bool, str)
    test_progress = Signal(int, object)
    capture_requested = Signal(object)
    capture_released = Signal(object)

    def __init__(self, tray: TrayApplication) -> None:
        super().__init__(tray)
        self.tray = tray
        self.wizard: OnboardingWizard | None = None
        self.editing_voices = False
        self.reading_settings: AppSettings | None = None
        self._start_live = False
        self.preview_settings: AppSettings | None = None
        self._preview: ReadingPreview | None = None
        self.cancel_event = Event()
        self.test_generation: int | None = None
        self._capture_request: _CaptureRequest | None = None
        self.test_runner = LatestTaskRunner(self)
        self.test_runner.finished.connect(self._test_finished)
        self.test_progress.connect(self._show_progress)
        self.capture_requested.connect(self._hide_capture_windows)
        self.capture_released.connect(self._restore_capture_windows)

    def shutdown(self) -> None:
        self.cancel_event.set()
        self.test_runner.cancel()
        self.test_generation = None
        self._preview = None
        self.editing_voices = False
        self.reading_settings = None
        self.preview_settings = None
        self._start_live = False
        if self._capture_request is not None:
            self._restore_capture_windows(self._capture_request)
        wizard, self.wizard = self.wizard, None
        if wizard is not None:
            # Release calibration and model installation even during a running
            # test. Detaching first keeps the ordinary exit/rollback path inert.
            wizard.done(QDialog.DialogCode.Rejected)
            wizard.deleteLater()

    def cancel_start(self) -> None:
        self._start_live = False

    def open(
        self,
        *,
        reading_settings: AppSettings | None = None,
        start_live: bool = False,
    ) -> None:
        if (
            not self.tray.lifecycle.accepting_actions
            or self.tray.live_stop_runner.active
        ):
            self.tray.set_status(
                "Reading controls are updating. Try setup again when ready."
            )
            return
        if self.tray.narrator_dialog is not None:
            self.tray.dashboard.show_voices()
            return
        if self.wizard is not None:
            if start_live or (
                reading_settings is not None
                and self.reading_settings != reading_settings
            ):
                self.tray._set_reading_status(
                    "Finish or cancel the open Reading setup, then select Read for this story."
                )
            if self.wizard.calibration_page.concealed_for_capture:
                return
            self.wizard.show()
            self.wizard.raise_()
            self.wizard.activateWindow()
            return

        try:
            calibration = self.tray.controller.capture.calibration(
                settings=self.tray.settings, include_scene=True
            )
            dialogue_region, story_region = calibration.dialogue, calibration.scene
        except CaptureRegionNeedsCalibration:
            dialogue_region = None
            story_region = None
        reading = reading_settings or self.tray._runtime_settings()
        wizard = OnboardingWizard(
            self.tray.settings,
            model_setup=self.tray.model_setup,
            needs_live_speech=reading.needs_live_speech,
            remembered_game_content=remembered_game_content(
                self.tray._settings_path, self.tray.settings
            ),
            remembered_capture_areas=remembered_capture_areas(
                self.tray.settings,
                dialogue_region if self.tray.settings.onboarding_completed else None,
                story_region,
            ),
            capture_target_factory=(
                self.tray.controller.window_capture_target
                if isinstance(self.tray.controller, AppController)
                else WindowCaptureTarget
            ),
            initial_window=self.tray._configured_game_window(),
            reading_setup=True,
            start_live=start_live,
            capture_region=dialogue_region,
            story_region=story_region,
            story_recognizer_factory=lambda settings, target: partial(
                self.tray.controller.preview_story_area,
                minimum_confidence=settings.ocr_minimum_confidence,
                detect_anecdotes=settings.detect_anecdotes,
                read_map_content=settings.read_map_content,
                read_screen_pages=settings.read_screen_pages,
                target=target,
            ),
        )
        self.wizard = wizard
        self.preview_settings = None
        self.reading_settings = reading_settings
        self._start_live = start_live
        wizard.voices_requested.connect(self._open_voices)
        wizard.test_requested.connect(self.run_test)
        wizard.cancel_requested.connect(self.cancel_test)
        self.test_finished.connect(wizard.test_page.set_result)
        wizard.finished.connect(partial(self._finish, wizard))
        if (
            start_live
            and isinstance(self.tray.controller, AppController)
            and self.tray.controller.selected_game_window is not None
            and self.tray.controller.selected_game_window.title.strip()
            == wizard.configuration_page.game_window.selected_text().strip()
        ):
            wizard.next_page()
        wizard.show()
        wizard.raise_()
        wizard.activateWindow()

    def _open_voices(self) -> None:
        self.editing_voices = True
        self.tray.open_voice_previews()

    def voice_settings(self) -> AppSettings:
        if not self.editing_voices or self.wizard is None:
            return self.tray.settings
        speech = self.wizard.configuration_page.reading_speech_settings()
        return (
            self.tray.settings.with_live_model(speech.live_model_choice)
            if speech.live_model_selected
            else speech
        )

    def resume_after_voices(self) -> None:
        if not self.editing_voices:
            return
        self.editing_voices = False
        if self.wizard is not None:
            self.wizard.resume_after_editor(self.tray.settings)

    def run_test(self, settings: AppSettings) -> None:
        if (
            not self.tray.lifecycle.accepting_actions
            or self.tray.live_stop_runner.active
        ):
            self.test_finished.emit(
                False, "Reading controls are updating. Try the test again when ready."
            )
            return
        if self.tray.reading_calibration.active:
            self.test_finished.emit(
                False, "Finish editing the reading areas before testing speech."
            )
            return
        settings = self._runtime_settings(settings)
        needs_live = settings.needs_live_speech
        if needs_live and self._needs_model_setup(
            settings, require_choice=self.wizard is not None
        ):
            self._request_live_model(settings)
            return
        model_name = settings.tts_model
        if settings.speech_backend == "coqui-xtts" and not model_name and needs_live:
            self.test_finished.emit(
                False, "Select a Coqui model before testing speech."
            )
            return
        if (
            needs_live
            and settings.speech_backend == "coqui-xtts"
            and not settings.xtts_terms_accepted
        ):
            self.test_finished.emit(
                False, "Accept the XTTS CPML terms before testing live speech."
            )
            return
        cancel_event = Event()
        generation = self.tray._begin_controller_lifecycle(cancel_event)
        self.test_generation = generation
        self.cancel_event = cancel_event
        wizard = self.wizard
        window = wizard.draft_window if wizard else None
        self._preview = ReadingPreview(
            tray=self.tray,
            generation=generation,
            settings=settings,
            cancelled=cancel_event,
            regions=wizard.capture_regions() if wizard else None,
            window=window if isinstance(window, WindowInfo) else None,
            line=wizard.test_page.preview_line if wizard else None,
            capture_context=partial(self._capture, generation, cancel_event),
            progress=self.test_progress.emit,
            needs_model_setup=partial(
                self._needs_model_setup, require_choice=wizard is not None
            ),
        )
        self.test_runner.start(self._preview.run)

    def _needs_model_setup(
        self, settings: AppSettings, *, require_choice: bool
    ) -> bool:
        if require_choice and not settings.live_model_selected:
            return True
        return not self.tray.model_setup.is_ready_for_use(
            settings.speech_backend, model_name=settings.tts_model
        )

    def _request_live_model(
        self, settings: AppSettings, *, repair_reason: str = ""
    ) -> None:
        if repair_reason and settings.speech_backend == POCKET_BACKEND:
            self.tray.model_setup.require_pocket_repair(repair_reason)
        self.test_finished.emit(
            False,
            "Choose an installed speech model or install one here to read this line.",
        )

    def _runtime_settings(self, settings: AppSettings) -> AppSettings:
        selected = self.reading_settings
        if selected is None or capture_target_identity(
            selected.capture_mode, selected.game_window_title
        ) != capture_target_identity(settings.capture_mode, settings.game_window_title):
            return self.tray._runtime_settings(settings)
        current = self.tray.preparation_reading.available_settings()
        if current is not None and preparation_audio_identity(
            current
        ) == preparation_audio_identity(selected):
            # Story order can finish preparing while the setup window is open.
            self.reading_settings = selected = current
        return settings.updated(
            **{name: getattr(selected, name) for name in content_path_setting_names},
            live_sequence_mode=selected.live_sequence_mode,
            force_live_narrator=selected.force_live_narrator,
            speech_rate_percent=selected.speech_rate_percent,
        )

    def _show_progress(self, generation: int, phase: ReadingTestPhase) -> None:
        if (
            generation == self.test_generation
            and self.tray.lifecycle.is_current(generation)
            and not self.cancel_event.is_set()
            and self.wizard is not None
        ):
            self.wizard.test_page.set_phase(phase)

    @contextmanager
    def _capture(self, generation: int, cancelled: Event) -> Iterator[None]:
        if QThread.currentThread() == self.thread():
            raise RuntimeError("Setup capture must run in a background worker")
        request = _CaptureRequest(generation, cancelled)
        self.capture_requested.emit(request)
        deadline = perf_counter() + 5.0
        with cleanup_on_exit(
            lambda: self._release_capture(request),
            description="Setup capture control restoration",
        ):
            while not request.ready.wait(0.05):
                if cancelled.is_set() or not self.tray.session_owner.is_current(
                    generation
                ):
                    raise RuntimeError(CANCELLED)
                if perf_counter() >= deadline:
                    raise RuntimeError(
                        "Timed out preparing unobstructed dialogue capture"
                    )
            if cancelled.is_set() or not self.tray.session_owner.is_current(generation):
                raise RuntimeError(CANCELLED)
            yield
        if cancelled.is_set() or not self.tray.session_owner.is_current(generation):
            raise RuntimeError(CANCELLED)

    def _release_capture(self, request: _CaptureRequest) -> None:
        request.finished.set()
        self.capture_released.emit(request)
        if not request.restored.wait(5.0):
            raise RuntimeError("Timed out restoring setup controls after capture")

    def _hide_capture_windows(self, request: _CaptureRequest) -> None:
        if (
            request.finished.is_set()
            or request.cancelled.is_set()
            or not self.tray.lifecycle.is_current(request.generation)
        ):
            request.ready.set()
            return
        if self.tray.controller.settings.capture_mode == "window":
            request.ready.set()
            return
        request.wizard = self.wizard
        request.visibility = CaptureWindowVisibility(
            self,
            may_restore=lambda window: (
                not self.tray.lifecycle.shutting_down
                and (window is not request.wizard or window is self.wizard)
            ),
        )
        self._capture_request = request
        if request.visibility.windows:
            QTimer.singleShot(200, self, request.ready.set)
        else:
            request.ready.set()

    def _restore_capture_windows(self, request: _CaptureRequest) -> None:
        try:
            if self._capture_request is not request:
                return
            self._capture_request = None
            if request.visibility is not None:
                request.visibility.restore()
        finally:
            request.restored.set()

    def _test_finished(
        self,
        result: PreviewResult | None,
        error: Exception | None,
    ) -> None:
        generation = self.test_generation
        self.test_generation = None
        if not self.tray.lifecycle.is_current(generation):
            return
        preview, self._preview = self._preview, None
        if preview is not None and preview.applied_settings is not None:
            self.preview_settings = preview.applied_settings
        if self.cancel_event.is_set() and isinstance(result, PreviewSuccess):
            # Cancel arrived after the worker retained the runtime and before
            # Qt delivered its success. Keep controls busy through teardown.
            self.test_generation = self.tray._begin_controller_lifecycle()
            self.test_runner.start(
                self.tray.session_owner.run,
                self.test_generation,
                lambda _cancel: self.tray.controller.shutdown(),
                None,
            )
            return
        self.tray.lifecycle.ready = (
            bool(self.tray.controller.is_ready)
            and self.tray.controller.shutdown_requested.is_set() is not True
        )
        if self.tray.lifecycle.ready:
            self.tray.last_controller_error = None
        if not self.tray._finish_controller_lifecycle(generation):
            return
        if self.cancel_event.is_set():
            if error is not None:
                self.tray.report_controller_error(error)
            self.tray.set_status(None, details="Reading test cancelled.")
            self.test_finished.emit(False, CANCELLED)
            return
        if isinstance(result, ModelSetupRequired):
            wizard = self.wizard
            settings = result.settings
            if wizard is not None and wizard.test_page.speech_controls is not None:
                wizard.needs_live_speech = True
                wizard.configuration_page._refresh_speech_models()
            if (
                settings.live_model_selected
                and settings.speech_backend == "coqui-xtts"
                and not settings.xtts_terms_accepted
            ):
                self.test_finished.emit(
                    False, "Accept the XTTS CPML terms before testing live speech."
                )
                if wizard is not None:
                    wizard.configuration_page.terms.setFocus()
                return
            self._request_live_model(settings, repair_reason=result.repair_reason)
            return
        if error is not None:
            result = False, format_runtime_error(error)
        if isinstance(result, PreviewSuccess):
            if self.wizard is not None and self.wizard.reading_setup:
                self.wizard.test_page.preview_line = result.line
            self.test_finished.emit(True, result.message)
            return
        assert result is not None
        self.test_finished.emit(*result)

    def cancel_test(self) -> None:
        if not self.cancel_event.is_set() and self.tray.lifecycle.is_current(
            self.test_generation
        ):
            self.tray.session_owner.cancel()

    def _finish(self, wizard: OnboardingWizard, result: int) -> None:
        if wizard is not self.wizard:
            return
        self.cancel_event.set()
        self.test_finished.disconnect(wizard.test_page.set_result)
        self.wizard = None
        self.editing_voices = False
        start_live = self._start_live
        self._start_live = False

        if result != QDialog.DialogCode.Accepted:
            self.reading_settings = None
            self.tray._set_reading_status(
                "Reading setup cancelled. Select Read to try again."
            )
            wizard.deleteLater()
            self.tray.show_dashboard()
            self._restore_runtime(wizard.initial_window)
            return

        candidate = user_preferences(wizard.settings())
        try:
            dialog_region, story_region = wizard.capture_regions()
            path = (
                self.tray._save_settings_candidate(
                    candidate, dialog_region=dialog_region, story_region=story_region
                )
                if dialog_region is not None
                else self.tray._save_settings_candidate(candidate)
            )
        except (OSError, ValueError) as error:
            self.reading_settings = None
            self.tray.set_status("Setup required")
            self.tray.show_error(f"Unable to save setup settings: {error}")
            self.tray._set_reading_status(
                f"Unable to save Reading setup: {error}. Select Read to try again."
            )
            wizard.deleteLater()
            self.tray.show_dashboard()
            self._restore_runtime(wizard.initial_window)
            return
        self.preview_settings = None
        self.tray.reading_startup.clear_retry()
        if (
            isinstance(wizard.draft_window, WindowInfo)
            and candidate.capture_mode == "window"
        ):
            self.tray.controller.select_game_window(
                wizard.draft_window, bind_current=True
            )
            self.tray.live_diagnostics.runtime_changed()
        self.tray.settings = candidate
        reading_settings = None
        selected = self.reading_settings
        if selected is not None and capture_target_identity(
            selected.capture_mode, selected.game_window_title
        ) == capture_target_identity(
            candidate.capture_mode, candidate.game_window_title
        ):
            reading_settings = self._runtime_settings(candidate)
            self.tray.preparation_reading.retain(reading_settings)
            self.tray.preparation_reading.bind()
        self.reading_settings = None
        self.tray._update_auto_advance_action()
        # A recorded-audio test can succeed before the live reader is initialized.
        self.tray.dashboard.set_configuration(candidate)
        self.tray._refresh_preparation_settings()
        self.tray.set_ready(self.tray.controller.is_ready)
        wizard.deleteLater()
        self.tray.show_dashboard()
        self.tray.dashboard.show_reading()
        self.tray.dashboard.live_button.setFocus()
        self.tray._set_reading_status(
            "Reading setup saved. Starting narration..."
            if start_live
            else "Reading setup saved. Click Start reading when ready. "
            f"Settings saved to {path}."
        )
        self.tray.signals.hotkeys_requested.emit()
        if start_live or (
            reading_settings is not None and wizard.start_live_after_save
        ):
            self.tray.prepare_reading(
                reading_settings=reading_settings, start_live=start_live
            )

    def _restore_runtime(self, window: WindowInfo | None) -> None:
        preview_settings = self.preview_settings
        self.preview_settings = None
        if (
            preview_settings is not None
            and not self.tray.lifecycle.shutting_down
            and self.tray.controller.settings is preview_settings
            and preview_settings != self.tray.settings
        ):
            if (
                isinstance(window, WindowInfo)
                and self.tray.settings.capture_mode == "window"
                and (self.tray.settings.game_window_title or "").strip().casefold()
                == window.title.strip().casefold()
            ):
                self.tray.controller.select_game_window(window)
            self.tray._start_configuration_apply(
                self.tray.settings,
                progress_status="Restoring the saved Reading setup...",
                success_status="Saved Reading setup restored.",
            )
