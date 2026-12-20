"""Run one Reading test under exclusive ownership of the player."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING

from vntts.audio.control import PcmAdmission, pcm_admission_context
from vntts.audio.observer import observe_playback_start
from vntts.capture.screenshot import ScreenCaptureError
from vntts.capture.window import WindowInfo
from vntts.dialog_capture import format_runtime_error
from vntts.ocr.assets import RecognitionFilesUnavailable
from vntts.ocr.regions import DialogRegion
from vntts.onboarding import capture_timed_out
from vntts.onboarding_ui import ReadingTestPhase
from vntts.settings import AppSettings
from vntts.speech.errors import SpeechRuntimeError
from vntts.speech.model_choices import POCKET_BACKEND
from vntts.speech.presentation import playback_labels

if TYPE_CHECKING:
    from vntts.app import TrayApplication

CANCELLED = "OCR-to-speech test cancelled."


@dataclass(frozen=True)
class PreviewSuccess:
    line: tuple[str, str]
    message: str


class ModelSetupRequired(RuntimeError):
    def __init__(
        self,
        settings: AppSettings,
        *,
        repair_reason: str = "",
    ) -> None:
        super().__init__("Prepare the model before reading this line.")
        self.settings = settings
        self.repair_reason = repair_reason


type PreviewResult = tuple[bool, str] | PreviewSuccess | ModelSetupRequired


def needs_live_speech(settings: AppSettings) -> bool:
    return not settings.story_index or settings.audio_source_policy == "live-tts-only"


@dataclass
class ReadingPreview:
    """Snapshot wizard input on the UI thread, then run without reading widgets."""

    tray: TrayApplication
    generation: int
    settings: AppSettings
    cancelled: Event
    regions: tuple[DialogRegion | None, DialogRegion | None] | None
    window: WindowInfo | None
    line: tuple[str, str] | None
    capture_context: Callable[[], AbstractContextManager[None]]
    progress: Callable[[int, ReadingTestPhase], None]
    needs_model_setup: Callable[[AppSettings], bool]
    applied_settings: AppSettings | None = field(default=None, init=False)

    def run(self) -> PreviewResult:
        generation, cancel_event = self.generation, self.cancelled
        started_at = monotonic()

        def playback_started() -> None:
            at = monotonic()
            self.tray.session_timings.mark(
                "setup-test-first-audio",
                at=at,
                elapsed_ms=round((at - started_at) * 1000, 3),
                timing_provenance="observed",
                measurement="playback-start-notification",
            )
            self.progress(generation, ReadingTestPhase.PLAYING)

        token = pcm_admission_context.set(
            PcmAdmission(lambda: not cancel_event.is_set())
        )
        try:
            with observe_playback_start(playback_started):
                stale_result: PreviewResult = False, CANCELLED
                return self.tray.session_owner.run(
                    generation, self._check, stale_result
                )
        finally:
            pcm_admission_context.reset(token)

    def _check(self, cancel_event: Event) -> PreviewResult:
        settings = self.settings
        generation = self.generation
        window = self.window
        preview_line = self.line
        started = preview_succeeded = False

        try:
            if cancel_event.is_set():
                return False, CANCELLED
            preparation_error = self._prepare_controller(cancel_event)
            if preparation_error is not None:
                return False, preparation_error

            def prepare_live() -> None:
                nonlocal started
                self.progress(generation, ReadingTestPhase.VOICE)
                started = self._start_live(cancel_event)

            prepared_route_test = not needs_live_speech(settings)
            if not prepared_route_test:
                prepare_live()
            if cancel_event.is_set():
                return False, CANCELLED

            live_fallback = prepare_live if prepared_route_test else None
            if preview_line is None:
                region, story_region = self.regions or (None, None)
                self.progress(generation, ReadingTestPhase.RECOGNIZING)
                character, text = self.tray.controller.test_current_dialog(
                    **({"window": window} if window is not None else {}),
                    capture_context=self.capture_context,
                    prepare_live=live_fallback,
                    region=region,
                    story_region=story_region,
                    cancel=cancel_event,
                )
            else:
                character, text = preview_line
                self.tray.controller.replay_test_dialog(
                    character, text, prepare_live=live_fallback, cancel=cancel_event
                )
            if cancel_event.is_set():
                return False, CANCELLED
            message = f"{character}: {text}" if character else text
            if prepared_route_test:
                _, label = playback_labels(
                    self.tray.controller.last_audio_source_description, character
                )
                message += f"\nAudio: {label}"
            preview_succeeded = True
            return PreviewSuccess((character, text), message)
        except ModelSetupRequired as error:
            return error
        except RecognitionFilesUnavailable as error:
            if cancel_event.is_set():
                return False, CANCELLED
            logging.getLogger(__name__).exception(
                "Reading test recognition files unavailable"
            )
            return False, error.recovery
        except SpeechRuntimeError as error:
            if cancel_event.is_set():
                return False, CANCELLED
            if settings.speech_backend == POCKET_BACKEND:
                return ModelSetupRequired(settings, repair_reason=str(error))
            return False, format_runtime_error(error)
        except Exception as error:
            if cancel_event.is_set():
                return False, CANCELLED
            if isinstance(error, ScreenCaptureError) and capture_timed_out(
                error.__cause__
            ):
                logging.getLogger(__name__).exception("Reading test capture timed out")
                source = (
                    "the game window"
                    if settings.capture_mode == "window"
                    else "the selected screen area"
                )
                return False, (
                    "No image arrived in time. Make sure the screen is unlocked "
                    f"and the dialogue is visible in {source}, then choose "
                    "“Read this line” again."
                )
            return False, format_runtime_error(error)
        finally:
            self._finish(cancel_event, started, preview_succeeded)

    def _finish(
        self, cancel_event: Event, started: bool, preview_succeeded: bool
    ) -> None:
        try:
            if cancel_event.is_set() or (started and not preview_succeeded):
                self.tray.controller.shutdown()
        except Exception as error:
            self.tray.report_controller_error(error)

    def _start_live(self, cancel_event: Event) -> bool:
        settings = self.settings
        model_name = settings.tts_model
        if cancel_event.is_set():
            raise RuntimeError(CANCELLED)
        if self.needs_model_setup(settings):
            raise ModelSetupRequired(settings)
        if settings.speech_backend == "coqui-xtts":
            if not model_name:
                raise RuntimeError("Select a Coqui model before testing live speech.")
            if (
                not settings.xtts_terms_accepted
                or not self.tray.controller.model_assets.is_ready(model_name)
            ):
                raise ModelSetupRequired(settings)
        if cancel_event.is_set():
            raise RuntimeError(CANCELLED)
        self.tray._moss_setup_required = False
        started = bool(self.tray.controller.start())
        if not started:
            if (
                settings.speech_backend == POCKET_BACKEND
                and self.tray._speech_runtime_failure
            ):
                raise ModelSetupRequired(
                    settings, repair_reason=self.tray._speech_runtime_failure
                )
            if settings.speech_backend == "moss-tts" and self.tray._moss_setup_required:
                raise ModelSetupRequired(settings)
            raise RuntimeError(
                self.tray.last_controller_error
                or "The live speech engine could not be initialized."
            )

        return started

    def _prepare_controller(self, cancel_event: Event) -> str | None:
        previous_settings = self.tray.controller.settings
        try:
            applied = self.tray.session_owner.apply_preview_settings(
                self.generation, self.settings, cancel_event
            )
        finally:
            if self.tray.controller.settings is not previous_settings:
                self.applied_settings = self.tray.controller.settings
        if cancel_event.is_set():
            return CANCELLED
        if applied is False:
            return (
                self.tray.last_controller_error
                or "Unable to apply Reading test settings. Try again."
            )
        self.tray.last_controller_error = None
        self.tray.controller.prepare_startup()
        if cancel_event.is_set():
            self.tray.controller.request_shutdown()
            return CANCELLED
        return None
