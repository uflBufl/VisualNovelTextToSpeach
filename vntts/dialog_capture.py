"""Connect captured dialogue frames to OCR, diagnostics and speech."""

import sys
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import partial
from hashlib import blake2b
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, Protocol, TypeAlias, TypedDict, Unpack

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import label, maximum_filter

from vntts.audio.playback import spoken_text_for_backend
from vntts.capture.provenance import CaptureProvenance, notify_capture_provenance
from vntts.capture.screenshot import (
    PathInput,
    ScreenCaptureError,
    capture_dialog,
    save_capture_png,
)
from vntts.capture.window import WindowCaptureError
from vntts.diagnostics import DiagnosticSnapshot
from vntts.dialog import (
    is_empty,
    is_symbol_only_text,
    speak_dialog,
    symbol_text_key,
)
from vntts.ocr.assets import RecognitionFilesUnavailable, recognition_repair_hint
from vntts.ocr.backend import OCRBackend
from vntts.ocr.corrections import OCRCorrectionDictionary
from vntts.ocr.layout import (
    detect_standalone_ellipsis_frame,
    has_dialogue_pixels,
    resolve_ocr_regions,
)
from vntts.ocr.parsing import VoiceRegistry
from vntts.ocr.regions import DialogRegion, OCRRegions, get_global_capture_regions
from vntts.ocr.result import (
    OCRResult,
    default_minimum_ocr_confidence,
    format_ocr_confidence,
)
from vntts.ocr.review import UncertainFrameRecorder
from vntts.ocr.timeout import OCRPreviewCancelled, check_cancelled
from vntts.ocr.worker import recognize_dialog_image_result
from vntts.reading.documents import ReadingDocument
from vntts.reading.observation import ReadingObservation, observation_for
from vntts.speech.errors import AudioPlaybackError, TTSError
from vntts.voices import VoiceManifestError

Clock: TypeAlias = Callable[[], float]


class DialogVoiceRouter(Protocol):
    @property
    def registry(self) -> VoiceRegistry: ...


class OCRError(RuntimeError):
    pass


class ShortDialogueModelRequired(OCRError, RecognitionFilesUnavailable):
    """Standard OCR found a compact English dialogue line it could not read."""


class OCRUncertainError(OCRError):
    def __init__(self, result: OCRResult, minimum_confidence: float) -> None:
        self.result = result
        self.minimum_confidence = minimum_confidence
        super().__init__(
            f"confidence {format_ocr_confidence(result.confidence, minimum_confidence)} is below the required "
            f"{minimum_confidence}%"
        )


class TTSInitializationError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class _FrameLayout:
    """Keep calibration separate from what was detected on these pixels."""

    image: Image.Image
    configured: OCRRegions | None
    effective: OCRRegions | None


@dataclass(frozen=True)
class CapturedDialogFrame(ReadingObservation):
    image: Image.Image
    capture_ms: float
    ocr_regions: OCRRegions | None = None
    provenance: CaptureProvenance | None = None
    canonical_image: Image.Image | None = None
    capture_region: DialogRegion | None = None
    recognized_result: OCRResult | None = None
    layout_detection_ms: float = 0.0
    # A typing turn can keep matching context without exposing a playable document.
    pending_document_id: str | None = None

    _layout: _FrameLayout | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.layout.page:
            source = self.provenance
            buffer_id = (
                (source.session_id, source.layout_epoch, source.frame_sequence)
                if isinstance(source, CaptureProvenance)
                and source.session_id is not None
                and source.frame_sequence is not None
                else None
            )
            object.__setattr__(self, "page_buffer_id", buffer_id)
        if not self.uses_dialogue_region:
            object.__setattr__(self, "ocr_regions", None)
            object.__setattr__(self, "_layout", None)
            return
        configured = self.ocr_regions
        previous = self._layout
        # dataclasses.replace copies both fields. Keep even a negative detection
        # across metadata changes, but start a new image from its calibration.
        if previous is not None and configured is previous.effective:
            if self.image is previous.image:
                return
            configured = previous.configured
        effective = resolve_ocr_regions(self.image, configured)
        if configured is not None and configured._resolved:
            configured = None
        object.__setattr__(
            self, "_layout", _FrameLayout(self.image, configured, effective)
        )
        object.__setattr__(self, "ocr_regions", effective)

    def as_pending(
        self,
        layout_id: str | None = None,
        *,
        document: ReadingDocument | None = None,
        pending_document_id: str | None = None,
    ) -> "CapturedDialogFrame":
        """Hold story reading without carrying over text or a previous input target."""
        return replace(
            self,
            layout_id=self.layout_id if layout_id is None else layout_id,
            layout_kind="pending",
            navigation_allowed=False,
            continue_point=None,
            silent_event_id=None,
            recognized_result=None,
            document=document,
            pending_document_id=pending_document_id,
            page_lines=(),
        )

    @property
    def dialogue_text_region(self) -> DialogRegion | None:
        """Map the actual dialogue body into the canonical window image."""
        if self.capture_region is None or self.canonical_image is None:
            return None
        if self.ocr_regions is None:
            return self.capture_region
        width, height = self.canonical_image.size
        left, top, right, bottom = self.capture_region._pixel_box(width, height)
        x, y, end_x, end_y = self.ocr_regions.dialogue._pixel_box(
            right - left, bottom - top
        )
        return DialogRegion(
            (left + x) / width,
            (top + y) / height,
            (end_x - x) / width,
            (end_y - y) / height,
        )


class DialogLayoutSession:
    """Retain detected geometry until the ordered capture context changes."""

    def __init__(self) -> None:
        self._context: object = object()
        self._regions: OCRRegions | None = None

    def apply(
        self, frame: CapturedDialogFrame, *, context: object = None
    ) -> CapturedDialogFrame:
        source = frame.provenance
        signature = (
            context,
            frame.layout.page,
            frame.image.size,
            None
            if source is None
            else (
                source.run_id,
                source.window_id,
                source.owner_pid,
                source.session_id,
                source.layout_epoch,
            ),
        )
        if signature != self._context:
            self._context = signature
            self._regions = None
        regions = frame.ocr_regions
        if regions is not None and regions._resolved:
            self._regions = regions
        elif self._regions is not None:
            return replace(frame, ocr_regions=self._regions)
        return frame


def recognize_screenshot_result(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
    ocr_backend: OCRBackend | None = None,
    ocr_regions: OCRRegions | None = None,
    result_resolver: Callable[[OCRResult], OCRResult] | None = None,
    raw_result_observer: Callable[[OCRResult], None] | None = None,
    *,
    diagnose_missing_sparse_model: bool = False,
    layout_resolved: bool = False,
    cancel: Event | Callable[[], bool] | None = None,
) -> OCRResult:
    cancelled = cancel.is_set if isinstance(cancel, Event) else cancel
    check_cancelled(cancelled)
    try:
        if ocr_backend is not None:
            recognize = ocr_backend.recognize
        else:
            recognize = recognize_dialog_image_result
            if layout_resolved:
                recognize = partial(recognize, layout_resolved=True)
            if diagnose_missing_sparse_model:
                recognize = partial(recognize, diagnose_missing_sparse_model=True)
            if cancelled is not None:
                recognize = partial(recognize, cancelled=cancelled)
        if ocr_regions is None:
            result = recognize(
                image,
                voice_registry,
                minimum_confidence=minimum_confidence,
                language=ocr_language,
            )
        else:
            result = recognize(
                image,
                voice_registry,
                minimum_confidence=minimum_confidence,
                language=ocr_language,
                ocr_regions=ocr_regions,
            )
        check_cancelled(cancelled)
        return _resolve_ocr_result(
            result, correction_dictionary, result_resolver, raw_result_observer
        )
    except OCRPreviewCancelled:
        raise
    except Exception as error:
        raise OCRError(str(error)) from error


def _resolve_ocr_result(
    result: OCRResult,
    corrections: OCRCorrectionDictionary | None,
    resolver: Callable[[OCRResult], OCRResult] | None,
    observer: Callable[[OCRResult], None] | None,
) -> OCRResult:
    if observer is not None:
        try:
            observer(result)
        except Exception:
            pass
    if corrections is not None:
        result = corrections.correct_result(result)
    return resolver(result) if resolver is not None else result


def _capture_regions(
    region: DialogRegion | None, ocr_regions: OCRRegions | None
) -> tuple[DialogRegion, OCRRegions | None]:
    if region is not None:
        return region, ocr_regions
    dialogue, split, _, _ = get_global_capture_regions()
    return dialogue, ocr_regions if ocr_regions is not None else split


def _captured_frame(
    image: Image.Image,
    capture_ms: float,
    ocr_regions: OCRRegions | None,
    *,
    provenance: CaptureProvenance | None,
    canonical_image: Image.Image | None,
    capture_region: DialogRegion,
    read_screen_pages: bool,
) -> CapturedDialogFrame:
    # Page selection always uses the window, even when it finds no text.
    # Only dialogue needs the speaker/body split at frame construction.
    return CapturedDialogFrame(
        image,
        capture_ms,
        ocr_regions,
        provenance=provenance,
        canonical_image=canonical_image,
        capture_region=capture_region,
        layout_id="screen-page" if read_screen_pages else "dialogue",
        layout_kind="page" if read_screen_pages else "dialogue",
        navigation_allowed=not read_screen_pages,
    )


def capture_live_frame(
    screenshot_directory: PathInput,
    capture_target: object | None = None,
    *,
    region: DialogRegion | None = None,
    clock: Clock = monotonic,
    ocr_regions: OCRRegions | None = None,
    run_id: str | None = None,
    provenance_handler: Callable[[CaptureProvenance], object] | None = None,
    layout_session: DialogLayoutSession | None = None,
    layout_context: object = None,
    scene_region: DialogRegion | None = None,
    read_screen_pages: bool = False,
) -> CapturedDialogFrame:
    region, ocr_regions = _capture_regions(region, ocr_regions)
    capture_started = clock()
    records: list[CaptureProvenance] = []
    canonical_frames: list[Image.Image] = []

    def captured(record: CaptureProvenance) -> None:
        records.append(record)
        if provenance_handler is not None:
            notify_capture_provenance(provenance_handler, record)

    image, _output = capture_dialog(
        screenshot_directory,
        save_screenshot=False,
        region=region,
        capture_target=capture_target,
        keep_open=True,
        run_id=run_id,
        provenance_handler=captured,
        # Scene analysis uses the window coordinate system. Plain dialogue
        # only needs its own pixels, including in replay capture.
        canonical_handler=canonical_frames.append if scene_region is not None else None,
    )
    frame = _captured_frame(
        image=image,
        capture_ms=(clock() - capture_started) * 1000,
        ocr_regions=ocr_regions,
        provenance=records[-1] if records else None,
        canonical_image=canonical_frames[-1] if canonical_frames else None,
        capture_region=region,
        read_screen_pages=read_screen_pages,
    )
    return (
        frame
        if layout_session is None
        else layout_session.apply(
            frame,
            context=(run_id, capture_target, region, ocr_regions, layout_context),
        )
    )


def _frame_image(frame: object) -> Image.Image:
    image = getattr(frame, "image", None)
    if not isinstance(image, Image.Image):
        raise TypeError("Dialog frame has no image")
    return image


def frame_ocr_regions(frame: object) -> OCRRegions | None:
    """Adapt image callbacks that did not construct a dialogue frame."""
    if isinstance(frame, CapturedDialogFrame) and (
        frame.uses_dialogue_region or frame.recognized_result is not None
    ):
        return frame.ocr_regions
    return resolve_ocr_regions(_frame_image(frame), getattr(frame, "ocr_regions", None))


def dialog_ellipsis_visible(frame: object, regions: OCRRegions | None) -> bool:
    """Check the same dialogue body that OCR read, including unsplit frames."""
    if not observation_for(frame).uses_dialogue_region:
        return False
    image = _frame_image(frame)
    if regions is not None:
        return detect_standalone_ellipsis_frame(
            regions.dialogue.crop(image), dialogue_only=True
        )
    return detect_standalone_ellipsis_frame(image, layout_resolved=True)


def fingerprint_dialog_frame(frame: object) -> bytes:
    """Fingerprint bright dialogue glyphs while ignoring the animated backdrop."""
    if not observation_for(frame).uses_dialogue_region:
        result = getattr(frame, "recognized_result", None)
        text = (
            f"{result.character}\0{result.text}"
            if isinstance(result, OCRResult)
            else ""
        )
        return blake2b(text.encode("utf-8"), digest_size=16).digest()
    grayscale = _frame_image(frame).convert("L")
    # Dialogue boxes in supported games are translucent, so hashing the whole
    # crop makes character animation and video behind the box look like new
    # dialogue. Keep only the bright glyph cores before downsampling. Using the
    # cores also avoids tiny anti-aliasing changes where text meets the moving
    # background while still preserving additions to typewriter text.
    width, height = grayscale.size

    def glyph_band(
        top: int,
        bottom: int,
        output_height: int,
        minimum_brightness: int,
        *,
        ignore_continue_indicator: bool = False,
        region_image: Image.Image | None = None,
    ) -> bytes:
        band = (
            grayscale.crop((0, top, width, bottom))
            if region_image is None
            else region_image.convert("L")
        )
        if ignore_continue_indicator:
            # Clear the chrome before measuring the band's brightest pixel;
            # otherwise a blinking indicator also changes the threshold used
            # for every dialogue glyph outside the ignored area.
            indicator_left = round(width * 0.92)
            indicator_top = max(0, round(height * 0.68) - top)
            band.paste(0, (indicator_left, indicator_top, width, bottom - top))
        brightest = band.getextrema()[1]
        assert isinstance(brightest, (int, float))
        # Fully covered glyph pixels keep the same value even when the
        # anti-aliased edge is composited over a changing background.
        glyph_threshold = max(minimum_brightness, brightest)
        mask = band.point(
            tuple(255 if value >= glyph_threshold else 0 for value in range(256))
        )
        mask = Image.fromarray(
            maximum_filter(np.asarray(mask), size=5, mode="nearest")
        ).resize(
            (256, output_height),
            Image.Resampling.LANCZOS,
        )
        # Collapse resize ringing so sub-pixel capture noise cannot invalidate
        # the cache.
        glyph_bytes: bytes = mask.point(
            tuple(255 if value >= 32 else 0 for value in range(256))
        ).tobytes()
        return glyph_bytes

    # Speaker labels are often dimmer than dialogue, so fingerprint the upper
    # label and lower text bands independently. The overlap accommodates games
    # whose first dialogue line starts unusually high.
    regions = getattr(frame, "ocr_regions", None)
    if isinstance(regions, OCRRegions):
        source = _frame_image(frame)
        label = glyph_band(
            0, height, 27, 180, region_image=regions.speaker.crop(source)
        )
        dialog = glyph_band(
            0,
            height,
            45,
            200,
            region_image=regions.dialogue.crop(_without_continue_indicator(source)),
        )
        return blake2b(label + dialog, digest_size=16).digest()
    label_bottom = max(1, round(height * 0.36))
    dialog_top = min(height - 1, round(height * 0.25))
    label = glyph_band(0, label_bottom, 27, 180)
    dialog = glyph_band(
        dialog_top,
        height,
        45,
        200,
        ignore_continue_indicator=True,
    )
    return blake2b(label + dialog, digest_size=16).digest()


def dialog_glyphs_visible(frame: object) -> bool:
    """Return whether the dialogue band has plausible bright text pixels.

    This deliberately remains a cheap, OCR-free fail-closed gate. Three pixels
    are enough for an anti-aliased ellipsis in the smallest supported test font,
    while a mostly bright crop is treated as a popup or calibration failure
    rather than dialogue.
    """
    if not observation_for(frame).uses_dialogue_region:
        result = getattr(frame, "recognized_result", None)
        return isinstance(result, OCRResult) and bool(result.text.strip())
    grayscale = _frame_image(frame).convert("L")
    width, height = grayscale.size
    dialog_top = min(height - 1, round(height * 0.25))
    dialog = grayscale.crop((0, dialog_top, width, height))
    regions = getattr(frame, "ocr_regions", None)
    if isinstance(regions, OCRRegions):
        dialog = regions.dialogue.crop(grayscale)
    return has_dialogue_pixels(dialog)


def _pixel_components(mask: NDArray[np.bool_]) -> list[list[tuple[int, int]]]:
    # Diagonal neighbors belong to the same glyph, just like horizontal ones.
    labels, count = label(mask, structure=np.ones((3, 3)))
    components: list[list[tuple[int, int]]] = [[] for _ in range(count)]
    ys, xs = np.nonzero(mask)
    for x, y, component in zip(xs, ys, labels[ys, xs], strict=True):
        components[int(component) - 1].append((int(x), int(y)))
    return components


def _dialog_completion_cue_pixels(frame: object) -> list[tuple[int, int]]:
    if not dialog_glyphs_visible(frame):
        return []
    grayscale = _frame_image(frame).convert("L")
    width, height = grayscale.size
    left = min(width - 1, round(width * 0.94))
    top = min(height - 1, round(height * 0.68))
    bottom = min(height, max(top + 1, round(height * 0.96)))
    region = grayscale.crop((left, top, width, bottom))
    components = _pixel_components(np.asarray(region) >= 150)

    minimum_component_pixels = max(4, round(width / 240))
    maximum_width = max(6, round(width * 0.02))
    maximum_height = max(6, round(height * 0.12))
    for component in components:
        xs = [point[0] for point in component]
        ys = [point[1] for point in component]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        component_width = max_x - min_x + 1
        component_height = max_y - min_y + 1
        center_x = left + (min_x + max_x) / 2
        center_y = top + (min_y + max_y) / 2
        aspect_ratio = component_width / component_height
        if (
            minimum_component_pixels <= len(component) <= 500
            and 3 <= component_width <= maximum_width
            and 3 <= component_height <= maximum_height
            and width * 0.95 <= center_x <= width * 0.99
            and height * 0.78 <= center_y <= height * 0.93
            and 0.65 <= aspect_ratio <= 2.5
            and max_y < region.height - 1
            and len(component) / (component_width * component_height) >= 0.12
        ):
            return [(left + x, top + y) for x, y in component]
    return []


def dialog_completion_cue_visible(frame: object) -> bool:
    """Use the admitted entry on a sheet and the continue indicator for lower dialogue."""
    screen = observation_for(frame)
    if not screen.navigation_allowed:
        return False
    if screen.uses_click:
        return screen.continue_point is not None
    return screen.uses_dialogue_region and bool(_dialog_completion_cue_pixels(frame))


def _without_continue_indicator(image: Image.Image) -> Image.Image:
    image = image.copy()
    width, height = image.size
    image.paste(0, (round(width * 0.92), round(height * 0.68), width, height))
    return image


def ellipsis_speaker_hint(
    character: str | None,
    raw_text: str | None,
    story_resolver: object,
) -> str:
    """Recover an ellipsis nameplate only from checksum-bound story speakers."""
    observed = str(character or "Narrator").strip() or "Narrator"
    if observed.casefold() not in {"narrator", "unknown", "???"}:
        return observed
    prefix = str(raw_text or "").strip().casefold()
    speaker_names = getattr(story_resolver, "speaker_names", {})
    if not isinstance(speaker_names, Mapping):
        return observed
    for name in sorted(set(speaker_names.values()), key=len, reverse=True):
        normalized = str(name).strip()
        if normalized and prefix.startswith(normalized.casefold()):
            return normalized
    return observed


def recognize_live_frame(
    frame: object,
    voice_registry: VoiceRegistry | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    uncertain_handler: Callable[[OCRResult, float], object] | None = None,
    uncertain_frame_recorder: UncertainFrameRecorder | None = None,
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None,
    voice_resolver: Callable[[str], str] | None = None,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
    ellipsis_speaker_resolver: object | None = None,
    *,
    clock: Clock = monotonic,
    result_resolver: Callable[[OCRResult], OCRResult] | None = None,
    raw_result_observer: Callable[[OCRResult], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[str | None, str]:
    image = _frame_image(frame)
    capture_ms = getattr(frame, "capture_ms", None)
    if not isinstance(capture_ms, (int, float)) or isinstance(capture_ms, bool):
        raise TypeError("Dialog frame has no capture timing")
    ocr_started = clock()
    check_cancelled(cancelled)
    regions = frame_ocr_regions(frame)
    precomputed = getattr(frame, "recognized_result", None)
    if isinstance(precomputed, OCRResult):
        result = _resolve_ocr_result(
            precomputed, correction_dictionary, result_resolver, raw_result_observer
        )
    else:
        result = recognize_screenshot_result(
            image,
            voice_registry,
            minimum_confidence,
            ocr_language,
            correction_dictionary,
            ocr_regions=regions,
            layout_resolved=True,
            result_resolver=result_resolver,
            raw_result_observer=raw_result_observer,
            cancel=cancelled,
        )
    check_cancelled(cancelled)
    visual_ellipsis = dialog_ellipsis_visible(frame, regions)
    recognized_text = (
        "..."
        if visual_ellipsis and not is_symbol_only_text(result.text)
        else result.text
    )
    visual_text_confirmed = (
        visual_ellipsis and symbol_text_key(recognized_text) == "..."
    )
    recognized_character = result.character
    if recognized_text == "..." and ellipsis_speaker_resolver is not None:
        recognized_character = ellipsis_speaker_hint(
            result.character,
            result.text,
            ellipsis_speaker_resolver,
        )
    ocr_ms = (clock() - ocr_started) * 1000 + getattr(frame, "layout_detection_ms", 0.0)
    snapshot = DiagnosticSnapshot(
        image=image,
        character=recognized_character or "Narrator",
        text=recognized_text,
        confidence=result.confidence,
        preprocessing_profile=result.profile,
        voice=(
            voice_resolver(recognized_character)
            if voice_resolver is not None
            else "Not loaded"
        ),
        capture_ms=capture_ms,
        ocr_ms=ocr_ms,
        corrections=result.corrections,
        processed_image=result.processed_image,
        speaker_image=result.speaker_image,
        speaker_confidence=result.speaker_confidence,
        dialogue_confidence=result.dialogue_confidence,
        speaker_note=result.speaker_note,
        capture_provenance=getattr(image, "info", {}).get("capture_provenance"),
        ocr_regions=regions,
    )
    check_cancelled(cancelled)
    if diagnostic_handler is not None:
        diagnostic_handler(snapshot)
        check_cancelled(cancelled)
    if (
        (
            not visual_text_confirmed
            or bool(result.speaker_note)
            or (
                result.speaker_confidence is not None
                and result.speaker_confidence < minimum_confidence
            )
        )
        and (recognized_text or result.speaker_note)
        and not result.is_readable(minimum_confidence)
    ):
        if uncertain_frame_recorder is not None:
            uncertain_frame_recorder.record(
                image,
                result,
                minimum_confidence,
            )
        if uncertain_handler is not None:
            uncertain_handler(result, minimum_confidence)
        return None, ""
    if uncertain_frame_recorder is not None:
        uncertain_frame_recorder.reset()
    return recognized_character, recognized_text


def recognize_screenshot(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
) -> tuple[str, str]:
    result = recognize_screenshot_result(
        image,
        voice_registry,
        minimum_confidence,
        ocr_language,
        correction_dictionary,
    )
    if result.text and not result.is_readable(minimum_confidence):
        raise OCRUncertainError(result, minimum_confidence)
    return result.character, result.text


def analyze_dialog_snapshot(
    screenshot_directory: PathInput,
    voice_registry: VoiceRegistry | None = None,
    capture_target: object | None = None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    *,
    save_screenshot: bool = False,
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None,
    voice_resolver: Callable[[str], str] | None = None,
    clock: Clock = monotonic,
    ocr_language: str = "eng",
    correction_dictionary: OCRCorrectionDictionary | None = None,
    region: DialogRegion | None = None,
    ocr_regions: OCRRegions | None = None,
    result_resolver: Callable[[OCRResult], OCRResult] | None = None,
    capture_context: Callable[[], AbstractContextManager[None]] | None = None,
    frame_selector: Callable[[CapturedDialogFrame], CapturedDialogFrame] | None = None,
    prefer_dialogue: bool = False,
    read_screen_pages: bool = False,
    cancel: Event | Callable[[], bool] | None = None,
    frame_observer: Callable[[CapturedDialogFrame], None] | None = None,
) -> tuple[Image.Image, Path | None, OCRResult]:
    cancelled = cancel.is_set if isinstance(cancel, Event) else cancel
    region, ocr_regions = _capture_regions(region, ocr_regions)
    canonical: list[Image.Image] = []
    provenance: list[CaptureProvenance] = []
    with capture_context() if capture_context is not None else nullcontext():
        check_cancelled(cancelled)
        capture_started = clock()
        image, output = capture_dialog(
            screenshot_directory,
            save_screenshot=save_screenshot,
            region=region,
            capture_target=capture_target,
            cancel=cancel,
            canonical_handler=canonical.append if frame_selector is not None else None,
            provenance_handler=provenance.append
            if frame_selector is not None or frame_observer is not None
            else None,
        )
        capture_ms = (clock() - capture_started) * 1000

    check_cancelled(cancelled)
    ocr_started = clock()
    precomputed = None
    dialogue_error = None
    selected = _captured_frame(
        image,
        capture_ms,
        ocr_regions,
        provenance=provenance[-1] if provenance else None,
        canonical_image=canonical.pop() if canonical else None,
        capture_region=region,
        read_screen_pages=read_screen_pages,
    )
    ocr_regions = selected.ocr_regions
    if prefer_dialogue:
        try:
            precomputed = recognize_screenshot_result(
                image,
                voice_registry,
                minimum_confidence,
                ocr_language,
                ocr_regions=ocr_regions,
                layout_resolved=True,
                diagnose_missing_sparse_model=True,
                cancel=cancel,
            )
        except OCRError as error:
            dialogue_error = error
        check_cancelled(cancelled)
    if frame_selector is not None and (
        precomputed is None
        or (
            not precomputed.sparse_model_needed
            and not precomputed.is_readable(minimum_confidence)
        )
    ):
        selected = frame_selector(selected)
        if selected.image is not image or selected.ocr_regions != ocr_regions:
            precomputed = dialogue_error = None
        image, ocr_regions = selected.image, selected.ocr_regions
        if output is not None and selected.layout_kind in ("caption", "anecdote"):
            save_capture_png(image, output)
        if selected.recognized_result is not None:
            precomputed = selected.recognized_result
        elif selected.layout_kind == "pending":
            precomputed = OCRResult("Narrator", "", 0, "layout-pending", 0)
        elif precomputed is None:
            ocr_regions = frame_ocr_regions(selected)
    if frame_observer is not None and selected.canonical_image is not None:
        selected = replace(selected, canonical_image=None)
    check_cancelled(cancelled)
    if precomputed is None and dialogue_error is not None:
        raise dialogue_error
    result = (
        _resolve_ocr_result(precomputed, correction_dictionary, result_resolver, None)
        if precomputed is not None
        else recognize_screenshot_result(
            image,
            voice_registry,
            minimum_confidence,
            ocr_language,
            correction_dictionary,
            ocr_regions=ocr_regions,
            layout_resolved=True,
            result_resolver=result_resolver,
            cancel=cancel,
        )
    )
    check_cancelled(cancelled)
    ocr_ms = (clock() - ocr_started) * 1000
    snapshot = DiagnosticSnapshot(
        image=image,
        character=result.character or "Narrator",
        text=result.text,
        confidence=result.confidence,
        preprocessing_profile=result.profile,
        voice=(
            voice_resolver(result.character)
            if voice_resolver is not None
            else "Not loaded"
        ),
        capture_ms=capture_ms,
        ocr_ms=ocr_ms,
        corrections=result.corrections,
        processed_image=result.processed_image,
        speaker_image=result.speaker_image,
        speaker_confidence=result.speaker_confidence,
        dialogue_confidence=result.dialogue_confidence,
        speaker_note=result.speaker_note,
        capture_provenance=getattr(image, "info", {}).get("capture_provenance"),
        ocr_regions=ocr_regions,
    )
    check_cancelled(cancelled)
    if diagnostic_handler is not None:
        diagnostic_handler(snapshot)
        check_cancelled(cancelled)
    if prefer_dialogue and result.sparse_model_needed and not result.text.strip():
        raise ShortDialogueModelRequired(
            f"Short dialogue recognition files are missing or damaged. {recognition_repair_hint()}"
        )
    if frame_observer is not None:
        frame_observer(selected)
    return image, output, result


class DialogReadOptions(TypedDict, total=False):
    """Options shared by direct reads and the scheduler's defaults."""

    capture_target: object | None
    speech_handler: Callable[[str, str], object] | None
    minimum_confidence: float
    uncertain_frame_recorder: UncertainFrameRecorder | None
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None
    voice_resolver: Callable[[str], str] | None
    ocr_language: str
    correction_dictionary: OCRCorrectionDictionary | None
    prefer_dialogue: bool


class _DirectReadOptions(DialogReadOptions, total=False):
    region: DialogRegion | None
    ocr_regions: OCRRegions | None
    result_resolver: Callable[[OCRResult], OCRResult] | None
    frame_selector: Callable[[CapturedDialogFrame], CapturedDialogFrame] | None
    frame_observer: Callable[[CapturedDialogFrame], None] | None
    cancelled: Callable[[], bool] | None


@dataclass(frozen=True, slots=True)
class DialogRead:
    """One capture and its recognition, diagnostics and delivery callbacks."""

    voice_router: DialogVoiceRouter | None
    screenshot_directory: PathInput
    capture_target: object | None = None
    speech_handler: Callable[[str, str], object] | None = None
    minimum_confidence: float = default_minimum_ocr_confidence
    uncertain_frame_recorder: UncertainFrameRecorder | None = None
    diagnostic_handler: Callable[[DiagnosticSnapshot], object] | None = None
    voice_resolver: Callable[[str], str] | None = None
    ocr_language: str = "eng"
    correction_dictionary: OCRCorrectionDictionary | None = None
    region: DialogRegion | None = None
    ocr_regions: OCRRegions | None = None
    result_resolver: Callable[[OCRResult], OCRResult] | None = None
    frame_selector: Callable[[CapturedDialogFrame], CapturedDialogFrame] | None = None
    prefer_dialogue: bool = True
    _: KW_ONLY
    read_screen_pages: bool = False
    frame_observer: Callable[[CapturedDialogFrame], None] | None = None
    cancelled: Callable[[], bool] | None = None

    def analyze(
        self,
        *,
        capture_context: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> tuple[Image.Image, Path | None, OCRResult]:
        return analyze_dialog_snapshot(
            self.screenshot_directory,
            self.voice_router.registry if self.voice_router is not None else None,
            capture_target=self.capture_target,
            region=self.region,
            minimum_confidence=self.minimum_confidence,
            diagnostic_handler=self.diagnostic_handler,
            voice_resolver=self.voice_resolver,
            ocr_language=self.ocr_language,
            correction_dictionary=self.correction_dictionary,
            ocr_regions=self.ocr_regions,
            result_resolver=self.result_resolver,
            frame_selector=self.frame_selector,
            prefer_dialogue=self.prefer_dialogue,
            read_screen_pages=self.read_screen_pages,
            capture_context=capture_context,
            frame_observer=self.frame_observer,
            cancel=self.cancelled,
        )

    def recognize(
        self,
        *,
        capture_context: Callable[[], AbstractContextManager[None]] | None = None,
    ) -> OCRResult:
        image, _, result = self.analyze(capture_context=capture_context)
        check_cancelled(self.cancelled)
        recorder = self.uncertain_frame_recorder
        if result.text and not result.is_readable(self.minimum_confidence):
            if recorder is not None:
                recorder.record(image, result, self.minimum_confidence)
                check_cancelled(self.cancelled)
            raise OCRUncertainError(result, self.minimum_confidence)
        if recorder is not None:
            recorder.reset()
            check_cancelled(self.cancelled)
        return result

    def __call__(self) -> None:
        result = self.recognize()
        if is_empty(result.text):
            print("Captured dialog has no text")
            return
        print(f"{result.character} is speaking now")
        print(f"Captured dialog with text:\n{result.text}")
        self.deliver(result.character, result.text)

    def deliver(self, character: str, text: str) -> object:
        if self.speech_handler is not None:
            return self.speech_handler(character, text)
        speak = getattr(self.voice_router, "speak")
        speak_dialog(
            spoken_text_for_backend(text, self.voice_router),
            lambda value: speak(character, value),
        )
        return None


def run_dialog_read_safely(
    read: Callable[[], None],
    error_handler: Callable[[Exception], object] | None = None,
) -> None:
    try:
        read()
    except OCRPreviewCancelled:
        return
    except Exception as error:
        if isinstance(error, ScreenCaptureError) and error.cancelled:
            return
        (error_handler or report_runtime_error)(error)


def read_dialog(
    voice_router: DialogVoiceRouter,
    screenshot_directory: PathInput,
    *args: Any,
    **options: Unpack[_DirectReadOptions],
) -> None:
    """Keep the original positional and keyword interface for direct callers."""
    DialogRead(voice_router, screenshot_directory, *args, **options)()


def read_dialog_safely(
    voice_router: DialogVoiceRouter,
    screenshot_directory: PathInput,
    error_handler: Callable[[Exception], object] | None = None,
    *args: Any,
    **options: Unpack[_DirectReadOptions],
) -> None:
    run_dialog_read_safely(
        partial(read_dialog, voice_router, screenshot_directory, *args, **options),
        error_handler,
    )


def format_runtime_error(error: BaseException) -> str:
    if isinstance(error, WindowCaptureError) or (
        isinstance(error, ScreenCaptureError)
        and isinstance(error.__cause__, WindowCaptureError)
    ):
        message = f"Screen capture unavailable: {error}"
    elif isinstance(error, ScreenCaptureError):
        message = f"Screen capture failed: {error}"
    elif isinstance(error, OCRError):
        message = f"Tesseract OCR failed: {error}"
    elif isinstance(error, TTSInitializationError):
        message = f"Unable to initialize TTS engine: {error}"
    elif isinstance(error, TTSError):
        message = f"TTS model or synthesis failed: {error}"
    elif isinstance(error, AudioPlaybackError):
        message = f"Audio playback failed: {error}"
    elif isinstance(error, VoiceManifestError):
        message = f"Voice configuration failed: {error}"
    else:
        message = f"Unexpected dialog processing failure: {error}"
    return message


def report_runtime_error(error: BaseException) -> None:
    print(format_runtime_error(error), file=sys.stderr)
