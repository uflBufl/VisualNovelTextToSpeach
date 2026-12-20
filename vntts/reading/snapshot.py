"""Prepare a single dialogue capture for Reading, scope discovery or diagnostics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Literal

from vntts.capture.screenshot import PathInput, get_screenshot_directory
from vntts.capture.targets import WindowCaptureTarget, capture_target_binding
from vntts.diagnostics import DiagnosticSnapshot
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogRead,
    DialogVoiceRouter,
    OCRUncertainError,
)
from vntts.games import reading_layout
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.parsing import VoiceRegistry
from vntts.ocr.regions import DialogRegion, OCRRegions
from vntts.ocr.result import OCRResult, default_minimum_ocr_confidence
from vntts.ocr.review import UncertainFrameRecorder
from vntts.ocr.timeout import CancellationSignal, check_cancelled
from vntts.reading.areas import CaptureCalibration
from vntts.settings import capture_target_identity

if TYPE_CHECKING:
    from vntts.controller import AppController
    from vntts.reading.recognition import StoryObservationLease
    from vntts.settings import AppSettings


def _recognition_settings(settings: AppSettings) -> tuple[object, ...]:
    # Playback-only preferences can be changed without replacing the reader.
    return (
        settings.active_profile_id,
        settings.capture_mode,
        settings.game_window_title,
        settings.ocr_language,
        settings.ocr_minimum_confidence,
        settings.discover_text_layouts,
        settings.detect_anecdotes,
        settings.read_map_content,
        settings.story_index,
    )


@dataclass(frozen=True, slots=True)
class _CaptureCancellation:
    cancelled: Callable[[], bool]

    def is_set(self) -> bool:
        return self.cancelled()


@dataclass(frozen=True, slots=True)
class SnapshotSource:
    """Pin the runtime binding now and sample the editable areas at capture time."""

    app: AppController
    settings: AppSettings
    target: object | None
    voice_router: DialogVoiceRouter | None

    @classmethod
    def current(cls, app: AppController) -> SnapshotSource:
        return cls(app, app.settings, app.capture_target, app.voice_router)

    def _cancelled(self, stop: CancellationSignal | None) -> Callable[[], bool]:
        app, target = self.app, self.target
        window = (
            target.selected_window if isinstance(target, WindowCaptureTarget) else None
        )

        def cancelled() -> bool:
            return (
                (stop is not None and stop.is_set())
                or app.shutdown_requested.is_set()
                or app.capture_target is not target
                or (
                    window is not None
                    and isinstance(target, WindowCaptureTarget)
                    and target.selected_window != window
                )
                or (
                    app.settings is not self.settings
                    and _recognition_settings(app.settings)
                    != _recognition_settings(self.settings)
                )
            )

        return cancelled

    def prepare(
        self,
        mode: Literal["one-shot", "scope", "inspect", "preview"],
        *,
        diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None,
        region: DialogRegion | None = None,
        story_region: DialogRegion | None = None,
        stop: CancellationSignal | None = None,
        draft_target: WindowCaptureTarget | None = None,
        lease: StoryObservationLease | None = None,
    ) -> DialogRead:
        app, settings = self.app, self.settings
        target = self.target if draft_target is None else draft_target
        cancelled = (
            partial(app.recognition.observation_cancelled, lease)
            if lease is not None
            else self._cancelled(stop)
        )
        check_cancelled(cancelled)
        corrections = app.correction_dictionary
        if region is None:
            calibration = app._capture_calibration(settings=settings, target=target)
        else:
            # A draft owns its geometry. Never inherit a saved split or scene.
            binding = capture_target_binding(target) or (
                settings.capture_mode,
                settings.game_window_title,
            )
            calibration = CaptureCalibration(
                capture_target_identity(*binding), region, None, story_region
            )
        prefer_dialogue = mode in ("one-shot", "preview")
        select = None
        if settings.discover_text_layouts and calibration.scene is not None:
            if prefer_dialogue:
                layout = reading_layout(settings, binding=calibration.target)
                prefer_dialogue = not layout.prefer_scene_text
            select = partial(
                app.scene.select,
                calibration=calibration,
                settings=settings,
                cancel_event=_CaptureCancellation(cancelled),
                require_model=mode == "preview",
                corrections=corrections,
            )
        return DialogRead(
            self.voice_router,
            get_screenshot_directory(settings),
            capture_target=target,
            minimum_confidence=settings.ocr_minimum_confidence,
            uncertain_frame_recorder=app.uncertain_frame_recorder,
            diagnostic_handler=diagnostic_handler
            if diagnostic_handler is not None
            else app.diagnostics.publish,
            voice_resolver=app._resolve_voice_label,
            ocr_language=settings.ocr_language,
            correction_dictionary=corrections,
            region=calibration.dialogue,
            ocr_regions=calibration.ocr_regions,
            result_resolver=partial(
                app.recognition.resolve_text,
                cancelled=cancelled,
                lease=lease,
            ),
            frame_selector=select,
            prefer_dialogue=prefer_dialogue,
            cancelled=cancelled,
        )


def read_scope_snapshot(
    read: DialogRead,
    uncertain_handler: Callable[[OCRResult, float], object] | None = None,
) -> tuple[str | None, str]:
    try:
        result = read.recognize()
    except OCRUncertainError as error:
        if uncertain_handler is not None:
            uncertain_handler(error.result, error.minimum_confidence)
        return None, ""
    return result.character, result.text


@dataclass(frozen=True, slots=True)
class _SnapshotVoices:
    registry: VoiceRegistry


def read_live_snapshot(
    screenshot_directory: PathInput,
    voice_registry: VoiceRegistry | None = None,
    capture_target: object | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    uncertain_handler: Callable[[OCRResult, float], object] | None = None,
    uncertain_frame_recorder: UncertainFrameRecorder | None = None,
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None,
    voice_resolver: Callable[[str], str] | None = None,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
    region: DialogRegion | None = None,
    ocr_regions: OCRRegions | None = None,
    result_resolver: Callable[[OCRResult], OCRResult] | None = None,
    frame_selector: Callable[[CapturedDialogFrame], CapturedDialogFrame] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[str | None, str]:
    """Read from a standalone voice registry through the same snapshot pipeline."""
    return read_scope_snapshot(
        DialogRead(
            _SnapshotVoices(voice_registry) if voice_registry is not None else None,
            screenshot_directory,
            capture_target=capture_target,
            minimum_confidence=minimum_confidence,
            uncertain_frame_recorder=uncertain_frame_recorder,
            diagnostic_handler=diagnostic_handler,
            voice_resolver=voice_resolver,
            ocr_language=ocr_language,
            correction_dictionary=correction_dictionary,
            region=region,
            ocr_regions=ocr_regions,
            result_resolver=result_resolver,
            frame_selector=frame_selector,
            prefer_dialogue=False,
            cancelled=cancelled,
        ),
        uncertain_handler,
    )
