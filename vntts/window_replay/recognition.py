"""Read recorded pixels with the live OCR engines and retain no frame images."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogLayoutSession,
    dialog_completion_cue_visible,
    dialog_glyphs_visible,
    fingerprint_dialog_frame,
    recognize_live_frame,
)
from vntts.ocr.detection import cached_text_detection_models
from vntts.ocr.detection_worker import TextDetectionWorker
from vntts.ocr.result import OCRResult
from vntts.ocr.worker import PersistentOCR
from vntts.reading.live_ocr.contracts import Observation
from vntts.reading.observation import ReadingObservation
from vntts.reading.ocr_runtime import detect_page_lines, local_sparse_model
from vntts.reading.screen_page import select_page
from vntts.window_replay.recording import DialogueSettings, WindowRecording

if TYPE_CHECKING:
    from PIL import Image


@dataclass(frozen=True, kw_only=True)
class PageObservation(ReadingObservation):
    ocr: list[str]


@dataclass(frozen=True, kw_only=True)
class DialogueObservation(ReadingObservation):
    raw: OCRResult
    recognized: Observation
    uncertain: bool
    fingerprint: bytes
    visible: bool
    complete: bool


type RecordedObservation = PageObservation | DialogueObservation


def _read_page(
    image: Image.Image, recording: WindowRecording, detector: TextDetectionWorker
) -> PageObservation:
    detection = detect_page_lines(detector, image, recording.region, recording.minimum)
    page = select_page(
        CapturedDialogFrame(
            image=image, canonical_image=image, capture_ms=0, layout_kind="page"
        ),
        detection,
        recording.region,
        recording.minimum,
    )
    return PageObservation(
        ocr=[row.text for row in detection.lines],
        layout_id=page.layout_id,
        layout_kind=page.layout_kind,
        navigation_allowed=page.navigation_allowed,
        page_lines=page.page_lines,
    )


def _read_dialogue(
    image: Image.Image,
    *,
    recording: WindowRecording,
    settings: DialogueSettings,
    layout: DialogLayoutSession,
    worker: PersistentOCR,
    timeout_seconds: float,
) -> DialogueObservation:
    # The PNG is already the calibrated crop. Resolve its current name/body
    # split in capture order, including frames where the divider disappears.
    frame = layout.apply(
        CapturedDialogFrame(
            image=image,
            capture_ms=0,
            capture_region=recording.region,
            ocr_regions=settings.regions,
        )
    )
    raw = worker.recognize(
        frame.image,
        minimum_confidence=recording.minimum,
        language=settings.language,
        ocr_regions=frame.ocr_regions,
        layout_resolved=True,
        timeout=timeout_seconds,
    )
    uncertain = False

    def mark_uncertain(result: OCRResult, minimum: float) -> None:
        nonlocal uncertain
        uncertain = True

    recognized = recognize_live_frame(
        replace(frame, recognized_result=raw),
        minimum_confidence=recording.minimum,
        ocr_language=settings.language,
        uncertain_handler=mark_uncertain,
    )
    return DialogueObservation(
        raw=replace(raw, processed_image=None, speaker_image=None),
        recognized=recognized,
        uncertain=uncertain,
        fingerprint=fingerprint_dialog_frame(frame),
        visible=dialog_glyphs_visible(frame),
        complete=dialog_completion_cue_visible(frame),
    )


@contextmanager
def recognizer(
    recording: WindowRecording, *, measured: bool, timeout_seconds: float
) -> Iterator[Callable[[Image.Image], RecordedObservation]]:
    if settings := recording.dialogue:
        with closing(PersistentOCR(local_sparse_model(settings.language))) as native:
            if measured:
                native.probe(settings.language, None, timeout=timeout_seconds)
            yield partial(
                _read_dialogue,
                recording=recording,
                settings=settings,
                layout=DialogLayoutSession(),
                worker=native,
                timeout_seconds=timeout_seconds,
            )
    else:
        with closing(
            TextDetectionWorker(
                *cached_text_detection_models(),
                timeout_seconds=timeout_seconds,
                startup_timeout_seconds=timeout_seconds,
            )
        ) as detector:
            if measured:
                detector.prepare()
            yield partial(_read_page, recording=recording, detector=detector)
