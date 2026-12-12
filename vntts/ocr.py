import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Protocol, Self, TypeVar
from uuid import uuid4

import numpy as np
import pytesseract
from durable_file import atomic_write_json
from PIL import Image, ImageEnhance, ImageOps
from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter
from vntts_artifacts.atomic_io import atomic_output_group

from vntts.dialog import (
    MAX_CHARACTER_NAME_LENGTH,
    is_probable_character_name,
    is_symbol_only_text,
    parse_dialog,
)
from vntts.json_types import decode_json
from vntts.ocr_review import OCR_REVIEW_SCHEMA_VERSION
from vntts.path_safety import read_regular_text
from vntts.tesseract_config import tesseract_config
from vntts.versioned_json import write_versioned_json

default_dialog_region_file = Path("~/.config/vntts/dialog-region.json").expanduser()
default_minimum_ocr_confidence = 60.0

OcrData = Mapping[str, Sequence[object]]


class VoiceRegistry(Protocol):
    def resolve_closest_character(self, text: str) -> str | None: ...


OcrTextRecognizer = Callable[..., str]
OcrDataRecognizer = Callable[..., OcrData]
OcrCombinedRecognizer = Callable[
    [Image.Image, str, Callable[[], float | None]], tuple[str, OcrData]
]
OcrSparseRecognizer = Callable[
    [Image.Image, Callable[[], float | None]], tuple[str, float]
]
_OcrValue = TypeVar("_OcrValue")


class OCRPreviewCancelled(RuntimeError):
    """The user cancelled a pending or active OCR preview."""


def _call_ocr(
    recognizer: Callable[..., _OcrValue],
    image: Image.Image,
    remaining_timeout: Callable[[], float | None],
    **options: object,
) -> _OcrValue:
    timeout = remaining_timeout()
    if timeout is not None:
        options["timeout"] = timeout
    return recognizer(image, **options)


def _ocr_budget(
    timeout: float | None, cancelled: Callable[[], bool] | None
) -> Callable[[], float | None]:
    if timeout is not None:
        try:
            finite = math.isfinite(timeout)
        except OverflowError:
            finite = False
        if not finite or timeout <= 0:
            raise ValueError("OCR timeout must be positive and finite")
    deadline = monotonic() + timeout if timeout is not None else None

    def remaining() -> float | None:
        if cancelled is not None and cancelled():
            raise OCRPreviewCancelled("OCR preview cancelled")
        if deadline is None:
            return None
        seconds = deadline - monotonic()
        if seconds <= 0:
            raise TimeoutError("OCR preview timed out")
        return seconds

    return remaining


@dataclass(frozen=True)
class DialogRegion:
    left: float
    top: float
    width: float
    height: float

    def __post_init__(self) -> None:
        values = (self.left, self.top, self.width, self.height)
        if not all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (not isinstance(value, float) or math.isfinite(value))
            for value in values
        ):
            raise ValueError("Dialog region values must be finite numbers")
        if self.left < 0 or self.top < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("Dialog region values must be positive and normalized")
        if self.left + self.width > 1 or self.top + self.height > 1:
            raise ValueError("Dialog region must fit inside the screen")

    @classmethod
    def from_mapping(cls, value: object) -> Self:
        if not isinstance(value, Mapping):
            raise ValueError("dialog_region must be an object")
        coordinates: list[float] = []
        for name in ("left", "top", "width", "height"):
            coordinate = value.get(name)
            if not isinstance(coordinate, (int, float)):
                raise ValueError(f"dialog_region {name} must be a number")
            coordinates.append(coordinate)
        return cls(*coordinates)

    def crop(self, image: Image.Image) -> Image.Image:
        return image.crop(self._pixel_box(*image.size))

    def contains(self, other: "DialogRegion") -> bool:
        # Normalized edge sums can differ by roundoff even at the same pixel.
        tolerance = 1e-12
        return (
            self.left <= other.left + tolerance
            and self.top <= other.top + tolerance
            and other.left + other.width <= self.left + self.width + tolerance
            and other.top + other.height <= self.top + self.height + tolerance
        )

    def capture_box(self, monitor: Mapping[str, int]) -> dict[str, int]:
        monitor_left = monitor.get("left", 0)
        monitor_top = monitor.get("top", 0)
        monitor_width = monitor["width"]
        monitor_height = monitor["height"]
        left, top, right, bottom = self._pixel_box(monitor_width, monitor_height)
        return {
            "left": monitor_left + left,
            "top": monitor_top + top,
            "width": right - left,
            "height": bottom - top,
        }

    def _pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        if width <= 0 or height <= 0:
            raise ValueError("Capture dimensions must be positive")
        left = min(width - 1, round(self.left * width))
        top = min(height - 1, round(self.top * height))
        right = min(width, max(left + 1, round((self.left + self.width) * width)))
        bottom = min(height, max(top + 1, round((self.top + self.height) * height)))
        return left, top, right, bottom

    def to_json(self) -> dict[str, float]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


default_dialog_region = DialogRegion(0.0, 0.68, 1.0, 0.32)


@dataclass(frozen=True)
class OCRRegions:
    """Independent OCR rectangles normalized inside one captured image."""

    speaker: DialogRegion
    dialogue: DialogRegion
    _resolved: bool = field(default=False, kw_only=True, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.speaker, DialogRegion) or not isinstance(
            self.dialogue, DialogRegion
        ):
            raise ValueError("OCR regions must contain speaker and dialogue rectangles")
        if max(self.speaker.left, self.dialogue.left) < min(
            self.speaker.left + self.speaker.width,
            self.dialogue.left + self.dialogue.width,
        ) and max(self.speaker.top, self.dialogue.top) < min(
            self.speaker.top + self.speaker.height,
            self.dialogue.top + self.dialogue.height,
        ):
            raise ValueError("Speaker and dialogue OCR regions must not overlap")

    @classmethod
    def from_mapping(cls, value: object) -> "OCRRegions":
        if not isinstance(value, Mapping):
            raise ValueError("ocr_regions must be an object")

        return cls(
            DialogRegion.from_mapping(value.get("speaker")),
            DialogRegion.from_mapping(value.get("dialogue")),
        )

    def to_json(self) -> dict[str, dict[str, float]]:
        return {"speaker": self.speaker.to_json(), "dialogue": self.dialogue.to_json()}


def has_dialogue_pixels(grayscale: Image.Image) -> bool:
    """Allow a tiny anti-aliased ellipsis, but exclude mostly bright popups."""
    bright_pixels = sum(grayscale.histogram()[160:])
    return 3 <= bright_pixels <= round(grayscale.width * grayscale.height * 0.25)


def resolve_ocr_regions(
    image: Image.Image, configured: OCRRegions | None = None
) -> OCRRegions | None:
    """Follow an unambiguous thin divider; retain calibration on other layouts."""
    if configured is not None and configured._resolved:
        return configured
    width, height = image.size
    if width < 64 or height < 24:
        return configured
    left, right = 0, width
    if configured is not None:
        left = min(
            configured.speaker._pixel_box(width, height)[0],
            configured.dialogue._pixel_box(width, height)[0],
        )
        right = max(
            configured.speaker._pixel_box(width, height)[2],
            configured.dialogue._pixel_box(width, height)[2],
        )
    divider = _dialogue_divider(
        np.asarray(image.convert("L"), dtype=np.float32), left, right
    )
    if divider is None:
        return configured
    line_left, line_right, band_top, band_bottom = divider
    padding = max(4, round(width * 0.015))
    name_left, name_right = (
        max(0, line_left - padding),
        min(width, line_right + padding),
    )
    text_left, text_right = name_left, name_right
    text_bottom = height
    if configured is not None:
        text_left, _, text_right, text_bottom = configured.dialogue._pixel_box(
            width, height
        )
    name_top = max(0, band_top - max(8, round(height * 0.35)))
    name_bottom = band_top
    if name_bottom <= name_top or band_bottom >= text_bottom:
        return configured
    name_box = _nameplate_bounds(image, (name_left, name_top, name_right, name_bottom))
    if configured is not None:
        x, _, end_x, _ = configured.speaker._pixel_box(width, height)
        if max(x, name_box[0]) < min(end_x, name_box[2]):
            name_box = (
                max(x, name_box[0]),
                name_box[1],
                min(end_x, name_box[2]),
                name_box[3],
            )
        else:
            name_box = (x, name_top, end_x, name_bottom)

    def region(box: tuple[int, int, int, int]) -> DialogRegion:
        x, y, end_x, end_y = box
        return DialogRegion(
            x / width,
            y / height,
            min(1 - x / width, (end_x - x) / width),
            min(1 - y / height, (end_y - y) / height),
        )

    return OCRRegions(
        region(name_box),
        region((text_left, band_bottom, text_right, text_bottom)),
        _resolved=True,
    )


def _dialogue_divider(
    pixels: np.ndarray, left: int, right: int
) -> tuple[int, int, int, int] | None:
    """Locate one thin rule that can safely separate the speaker and dialogue."""
    height, _ = pixels.shape
    ridge = (
        pixels[1:-1, left:right]
        - (pixels[:-2, left:right] + pixels[2:, left:right]) / 2
    )
    support = np.abs(ridge) > 2
    counts = support.sum(axis=1)
    counts[:2] = 0
    counts[round(height * 0.75) :] = 0
    candidates = np.flatnonzero(counts >= (right - left) * 0.4)
    if not candidates.size:
        return None
    row = int(candidates[np.argmax(counts[candidates])])
    divider = row + 1
    # Group one rule's contiguous rows before looking for competing rules.
    band_top = divider
    band_bottom = divider + 1
    while band_top > 1 and counts[band_top - 2] >= counts[row] * 0.8:
        band_top -= 1
    while band_bottom < height - 1 and counts[band_bottom - 1] >= counts[row] * 0.8:
        band_bottom += 1
    # Nearby antialiasing rows may have gaps; reject only separate rules.
    if any(
        abs(int(other) - row) > 3
        and not band_top <= int(other) + 1 < band_bottom
        and counts[other] >= counts[row] * 0.9
        for other in candidates
    ):
        return None
    runs, _ = label(support[row])
    spans = [bounds[0] for bounds in find_objects(runs) if bounds is not None]
    longest = max(spans, key=lambda span: span.stop - span.start)
    length = longest.stop - longest.start
    if length < (right - left) * 0.35:
        return None
    thickness = band_bottom - band_top
    if thickness > max(5, round(height * 0.02)):
        # A tighter vertical crop can still contain one long, thin rule.
        if thickness > round(length * 0.005):
            return None
        profile = np.median(
            pixels[
                band_top - 1 : band_bottom + 1,
                left + longest.start : left + longest.stop,
            ],
            axis=1,
        )
        profile = profile - np.linspace(profile[0], profile[-1], len(profile))
        if -profile.min() > profile.max():
            profile = -profile
        slopes = np.diff(np.maximum(profile, 0))
        slopes = slopes[np.abs(slopes) > 2]
        # A second rise after the peak indicates competing rules.
        if np.any((slopes[:-1] < 0) & (slopes[1:] > 0)):
            return None
    spans = [span for span in spans if span.stop - span.start >= (right - left) * 0.02]
    line_left = left + min(span.start for span in spans)
    line_right = left + max(span.stop for span in spans)
    return line_left, line_right, band_top, band_bottom


def _nameplate_bounds(
    image: Image.Image, box: tuple[int, int, int, int]
) -> tuple[int, int, int, int]:
    """Tighten the name around strokes aligned with the divider's left edge."""
    left, top, right, bottom = box
    pixels = np.asarray(image.crop(box).convert("L"), dtype=np.int16)
    light = float(np.median(pixels)) < 128
    contrast = (
        pixels - minimum_filter(pixels, size=3)
        if light
        else maximum_filter(pixels, size=3) - pixels
    )
    foreground = (contrast >= 16) & (
        pixels >= np.median(pixels) + 32 if light else pixels <= np.median(pixels) - 32
    )
    components, _ = label(foreground, structure=np.ones((3, 3)))
    glyphs = [
        bounds
        for bounds in find_objects(components)
        if bounds is not None
        and bounds[0].stop - bounds[0].start >= 4
        and 1 <= bounds[1].stop - bounds[1].start <= (bottom - top) * 2
        and bounds[0].stop - bounds[0].start < (bottom - top) * 0.9
    ]
    anchors = [g for g in glyphs if g[1].start <= max(12, (right - left) * 0.06)]
    if not anchors:
        if (
            not any(
                g[1].stop - g[1].start <= (g[0].stop - g[0].start) * 3 for g in glyphs
            )
            and int(pixels.max()) - int(pixels.min()) >= 32
            and next(_isolated_speaker_strokes(pixels), None) is None
        ):
            # A wide empty band can contain scenery edges far from the name's
            # anchor. Preserve unanchored glyphs and uniformly faint labels.
            right = min(right, left + max(12, round((right - left) * 0.06)))
            return left, top, right, bottom
        return box
    anchor = max(anchors, key=lambda g: g[0].stop)
    baseline = anchor[0].stop
    tolerance = max(3.0, (bottom - top) * 0.15)
    # A detached lower mark can establish the baseline (for example in "?!").
    # Include the body directly above it and its neighbors on the same line.
    ay, ax = anchor
    mark_height = ay.stop - ay.start
    for gy, gx in anchors:
        if (
            gy.stop - gy.start > mark_height
            and 0 <= ay.start - gy.stop <= mark_height
            and max(ax.start, gx.start) < min(ax.stop, gx.stop)
        ):
            tolerance = max(tolerance, baseline - gy.stop)
    aligned = [g for g in glyphs if abs(g[0].stop - baseline) <= tolerance]
    aligned.sort(key=lambda g: g[1].start)
    gap = max(12, anchor[0].stop - anchor[0].start)
    group = [aligned[0]]
    group_right = aligned[0][1].stop
    for glyph in aligned[1:]:
        if glyph[1].start > group_right + gap:
            if anchor in group:
                break
            group.clear()
        group.append(glyph)
        group_right = max(group_right, glyph[1].stop)
    # Include detached dots/accents by padding the aligned glyph line vertically.
    padding = max(3, round((bottom - top) * 0.1))
    return (
        max(left, left + min(g[1].start for g in group) - padding),
        max(top, top + min(g[0].start for g in group) - padding),
        min(right, left + group_right + padding),
        min(bottom, top + max(g[0].stop for g in group) + padding),
    )


def _speaker_stroke_background(patch: np.ndarray, y: slice, x: slice) -> np.ndarray:
    rows = np.concatenate((patch[: y.start], patch[y.stop :]), axis=0)
    columns = np.concatenate((patch[:, : x.start], patch[:, x.stop :]), axis=1)
    if not rows.size or not columns.size:
        rows = columns = corners = patch
    else:
        corners = np.concatenate((rows[:, : x.start], rows[:, x.stop :]), axis=1)
    # A clipped stroke must not supply its own estimated background.
    background: np.ndarray = (
        np.median(columns, axis=1)[:, None]
        + np.median(rows, axis=0)[None, :]
        - np.median(corners)
    )
    return background


# Bounds in the original crop, component pixels, and minimum supported ink height.
_SpeakerStroke = tuple[slice, slice, np.ndarray, int]


def _isolated_speaker_strokes(pixels: np.ndarray) -> Iterator[_SpeakerStroke]:
    """Retain faint ink over smooth local background despite distant scenery."""
    height, width = pixels.shape
    for dark, contrast in enumerate(
        (
            pixels - minimum_filter(pixels, size=3),
            maximum_filter(pixels, size=3) - pixels,
        )
    ):
        components, _ = label(contrast >= 16, structure=np.ones((3, 3)))
        for index, bounds in enumerate(find_objects(components), start=1):
            if bounds is None:
                continue
            y, x = bounds
            h, w = y.stop - y.start, x.stop - x.start
            if h < 4 or not 1 <= w <= h * 3:
                continue
            top, left = max(0, y.start - 2 * h), max(0, x.start - 2 * h)
            patch = pixels[
                top : min(height, y.stop + 2 * h), left : min(width, x.stop + 2 * h)
            ]
            # Row/column medians tolerate ramps and stripes without treating
            # faint letters as part of the surrounding scene's brightness.
            background = _speaker_stroke_background(
                patch,
                slice(y.start - top, y.stop - top),
                slice(x.start - left, x.stop - left),
            )
            if np.mean(np.abs(patch - background) <= 2) < 0.8:
                continue
            residual = (
                pixels[bounds]
                - background[
                    y.start - top : y.stop - top, x.start - left : x.stop - left
                ]
            )
            ink = (
                np.abs(residual)
                if y.start == 0 or y.stop == height
                else (-residual if dark else residual)[components[bounds] == index]
            )
            if ink.max() >= 16:
                yield y, x, components[bounds] == index, 4


def combine_ocr_regions(
    speaker: DialogRegion,
    dialogue: DialogRegion,
    capture_region: DialogRegion | None = None,
) -> tuple[DialogRegion, OCRRegions]:
    """Combine screen selections into one capture and two relative crops."""
    OCRRegions(speaker, dialogue)
    regions = (
        (speaker, dialogue)
        if capture_region is None
        else (speaker, dialogue, capture_region)
    )
    left = min(region.left for region in regions)
    top = min(region.top for region in regions)
    right = max(region.left + region.width for region in regions)
    bottom = max(region.top + region.height for region in regions)
    capture = DialogRegion(left, top, right - left, bottom - top)

    def relative(region: DialogRegion) -> DialogRegion:
        x = (region.left - left) / capture.width
        y = (region.top - top) / capture.height
        return DialogRegion(
            x,
            y,
            min(1 - x, region.width / capture.width),
            min(1 - y, region.height / capture.height),
        )

    return capture, OCRRegions(relative(speaker), relative(dialogue))


@dataclass(frozen=True)
class OCRLine:
    text: str
    left: int
    top: int
    right: int
    bottom: int


def format_ocr_confidence(score: float, minimum: float) -> str:
    """Keep the displayed score on the same side of the recognition threshold."""
    for places in (0, 1, 2):
        value = f"{score:.{places}f}"
        if (float(value) < minimum) == (score < minimum):
            return f"{value}%"
    return f"{score}%"


@dataclass(frozen=True)
class OCRResult:
    character: str
    text: str
    confidence: float
    profile: str
    attempts: int
    corrections: tuple[str, ...] = ()
    processed_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_image: Image.Image | None = field(default=None, repr=False, compare=False)
    speaker_confidence: float | None = None
    dialogue_confidence: float | None = None
    speaker_note: str = ""
    source_text_confirmed: bool = False
    sparse_model_needed: bool = False

    def is_confident(self, minimum: float = default_minimum_ocr_confidence) -> bool:
        return self.confidence >= minimum and (
            any(character.isalnum() for character in self.text)
            or is_symbol_only_text(self.text)
        )

    def is_readable(self, minimum: float = default_minimum_ocr_confidence) -> bool:
        # Exact source authority does not change the measured OCR confidence.
        return self.source_text_confirmed or self.is_confident(minimum)


def detect_standalone_ellipsis_frame(
    image: object, *, dialogue_only: bool = False
) -> bool:
    """Detect three isolated dialogue-band dots without relying on OCR text."""
    if not isinstance(image, Image.Image):
        return False
    rgb = image.convert("RGB")
    if not dialogue_only and (regions := resolve_ocr_regions(rgb)) is not None:
        rgb = regions.dialogue.crop(rgb)
        dialogue_only = True
    width, height = rgb.size
    top = 0 if dialogue_only else min(height - 1, round(height * 0.38))
    bottom = (
        height if dialogue_only else min(height, max(top + 1, round(height * 0.88)))
    )
    pixels = np.asarray(rgb.crop((0, top, width, bottom)))
    brightness = pixels.min(axis=2)
    bright = (brightness >= 150) & (pixels.max(axis=2) - brightness <= 45)
    components, count = label(bright, structure=np.ones((3, 3)))
    if count != 3:
        return False
    dots = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(components == index)
        dot_width, dot_height = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        area = len(xs)
        if (
            area < 2
            # Filled dots may lose a couple of edge pixels to rasterization.
            or area < dot_width * dot_height * 0.75 - 2
            or max(dot_width, dot_height) > 2 * min(dot_width, dot_height)
            or max(dot_width, dot_height) > max(4, pixels.shape[0] * 0.12)
        ):
            return False
        dots.append((float(xs.mean()), float(ys.mean()), dot_width, dot_height, area))
    dots.sort()
    scale = sum(max(dot[2], dot[3]) for dot in dots) / 3
    gaps = [dots[index + 1][0] - dots[index][0] for index in range(2)]
    return bool(
        max(dot[4] for dot in dots) <= 2 * min(dot[4] for dot in dots)
        and max(dot[1] for dot in dots) - min(dot[1] for dot in dots) <= scale * 0.5
        and all(1.5 * scale <= gap <= 4.5 * scale for gap in gaps)
        and max(gaps) <= 1.5 * min(gaps)
    )


class UncertainFrameRecorder:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser()
        self.lock = Lock()
        self.last_fingerprint: tuple[str, str, float, str] | None = None

    def record(
        self, image: Image.Image, result: OCRResult, minimum_confidence: float
    ) -> Path | None:
        fingerprint = (
            result.character,
            " ".join(result.text.split()),
            round(result.confidence, 1),
            result.profile,
        )
        with self.lock:
            if fingerprint == self.last_fingerprint:
                return None
            stem = f"uncertain-{datetime.now():%Y-%m-%d-%H-%M-%S}-{uuid4().hex}"
            image_path = self.directory / f"{stem}.png"
            metadata_path = self.directory / f"{stem}.json"
            with atomic_output_group(image_path, metadata_path) as (
                temporary_image,
                temporary_metadata,
            ):
                image.save(temporary_image, format="PNG")
                write_versioned_json(
                    temporary_metadata,
                    OCR_REVIEW_SCHEMA_VERSION,
                    {
                        "image": image_path.name,
                        "character": result.character,
                        "text": result.text,
                        "confidence": result.confidence,
                        "minimum_confidence": minimum_confidence,
                        "preprocessing_profile": result.profile,
                        "attempts": result.attempts,
                    },
                )
            self.last_fingerprint = fingerprint
            return image_path

    def reset(self) -> None:
        with self.lock:
            self.last_fingerprint = None


def parse_dialog_region(value: str) -> DialogRegion:
    try:
        values = [float(part.strip()) for part in value.split(",")]
    except (AttributeError, ValueError) as error:
        raise ValueError(
            "Dialog region must be left,top,width,height normalized to 0..1"
        ) from error
    if len(values) != 4:
        raise ValueError(
            "Dialog region must be left,top,width,height normalized to 0..1"
        )
    return DialogRegion(*values)


def get_dialog_region_file() -> Path:
    configured_path = os.environ.get("VNTTS_DIALOG_REGION_FILE")
    return (
        Path(configured_path).expanduser()
        if configured_path
        else default_dialog_region_file
    )


CAPTURE_COORDINATE_SPACE = "normalized_capture_content_v1"


class CaptureRegionNeedsCalibration(ValueError):
    pass


def validate_capture_coordinate_space(value: object) -> None:
    # Previous captures used the same client extent (full window without shadows on macOS).
    if value not in (None, CAPTURE_COORDINATE_SPACE):
        raise CaptureRegionNeedsCalibration(
            "This saved capture area uses an unknown coordinate space. Recalibrate it before reading."
        )


def load_dialog_region(path: str | Path) -> DialogRegion:
    path = Path(path).expanduser()
    try:
        value = decode_json(read_regular_text(path, encoding="utf-8"))
        if isinstance(value, Mapping):
            validate_capture_coordinate_space(value.get("coordinate_space"))
        return DialogRegion.from_mapping(value)
    except CaptureRegionNeedsCalibration:
        raise
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Unable to load dialog region {path}: {error}") from error


def save_dialog_region(
    region: DialogRegion, path: str | Path, *, ocr_regions: OCRRegions | None = None
) -> None:
    path = Path(path).expanduser()
    value: dict[str, object] = dict(region.to_json())
    value["coordinate_space"] = CAPTURE_COORDINATE_SPACE
    if path.is_file():
        try:
            previous = decode_json(read_regular_text(path, encoding="utf-8"))
        except ValueError:
            previous = None
        if isinstance(previous, Mapping) and previous.get("coordinate_space") in (
            None,
            CAPTURE_COORDINATE_SPACE,
        ):
            for key in ("story_region", "story_binding"):
                if key in previous:
                    value[key] = previous[key]
    if ocr_regions is not None:
        value["ocr_regions"] = ocr_regions.to_json()
    atomic_write_json(path, value)


def save_story_region(
    region: DialogRegion | None,
    path: str | Path,
    *,
    capture_mode: str,
    game_window_title: str | None,
) -> None:
    path = Path(path).expanduser()
    if path.is_file():
        try:
            value = decode_json(read_regular_text(path, encoding="utf-8"))
        except ValueError:
            if region is None:
                return
            raise
        if not isinstance(value, dict):
            if region is None:
                return
            raise ValueError("Dialog region configuration must be an object")
    elif region is None:
        return
    else:
        value = {
            **default_dialog_region.to_json(),
            "coordinate_space": CAPTURE_COORDINATE_SPACE,
        }
    if region is None:
        if "story_region" not in value and "story_binding" not in value:
            return
        value.pop("story_region", None)
        value.pop("story_binding", None)
    else:
        validate_capture_coordinate_space(value.get("coordinate_space"))
        value["story_region"] = region.to_json()
        value["story_binding"] = {
            "capture_mode": capture_mode,
            "game_window_title": game_window_title,
        }
    atomic_write_json(path, value)


def get_story_region(
    *,
    profile_region: DialogRegion | None = None,
    coordinate_space: str | None = None,
    capture_mode: str,
    game_window_title: str | None,
    use_profile: bool = False,
) -> DialogRegion | None:
    if use_profile:
        if profile_region is not None:
            validate_capture_coordinate_space(coordinate_space)
        return profile_region
    try:
        value = decode_json(
            read_regular_text(get_dialog_region_file(), encoding="utf-8")
        )
        if not isinstance(value, dict) or value.get("story_region") is None:
            return None
        if value.get("story_binding") != {
            "capture_mode": capture_mode,
            "game_window_title": game_window_title,
        }:
            return None
        validate_capture_coordinate_space(value.get("coordinate_space"))
        return DialogRegion.from_mapping(value["story_region"])
    except CaptureRegionNeedsCalibration:
        raise
    except OSError, TypeError, ValueError:
        return None


def load_ocr_regions(path: str | Path) -> OCRRegions | None:
    value = decode_json(read_regular_text(Path(path).expanduser(), encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Dialog region configuration must be an object")
    regions = value.get("ocr_regions")
    return None if regions is None else OCRRegions.from_mapping(regions)


def get_ocr_regions(
    capture_region: DialogRegion,
    profile_region: DialogRegion | None = None,
    profile_regions: OCRRegions | None = None,
) -> OCRRegions | None:
    if profile_region is not None:
        if capture_region != profile_region:
            return None
        return (
            replace(profile_regions, _resolved=False)
            if profile_regions is not None and profile_regions._resolved
            else profile_regions
        )
    path = get_dialog_region_file()
    try:
        if not path.is_file() or capture_region != load_dialog_region(path):
            return None
        return load_ocr_regions(path)
    except OSError, TypeError, ValueError:
        return None


def get_dialog_region(
    profile_region: DialogRegion | None = None, *, coordinate_space: str | None = None
) -> DialogRegion:
    configured_region = os.environ.get("VNTTS_DIALOG_REGION")
    if configured_region:
        try:
            return parse_dialog_region(configured_region)
        except ValueError as error:
            print(f"Invalid VNTTS_DIALOG_REGION: {error}; using saved/default region")

    if profile_region is not None:
        validate_capture_coordinate_space(coordinate_space)
        return profile_region

    region_file = get_dialog_region_file()
    if region_file.is_file():
        try:
            return load_dialog_region(region_file)
        except CaptureRegionNeedsCalibration:
            raise
        except ValueError as error:
            print(f"{error}; using default region")
    return default_dialog_region


def preprocess_dialog_image(image: Image.Image, *, enhance: bool = True) -> Image.Image:
    image = ImageOps.grayscale(image)
    if enhance:
        # A short line can occupy less than 1% of the crop; clipping loses its glyphs.
        image = ImageOps.autocontrast(image)
        image = ImageEnhance.Contrast(image).enhance(1.8)
        scale = max(1.0, min(2.0, 600 / max(1, image.height)))
        if scale > 1:
            image = image.resize(
                (round(image.width * scale), round(image.height * scale)),
                Image.Resampling.LANCZOS,
            )
    return ImageOps.invert(image) if np.median(np.asarray(image)) < 128 else image


def recognize_dialog_image(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    recognize_text: OcrTextRecognizer | None = None,
    recognize_data: OcrDataRecognizer | None = None,
    language: str = "eng",
    *,
    recognize_combined: OcrCombinedRecognizer | None = None,
) -> tuple[str, str]:
    result = recognize_dialog_image_result(
        image,
        voice_registry,
        recognize_text,
        recognize_data,
        language=language,
        recognize_combined=recognize_combined,
    )
    return result.character, result.text


def recognize_dialog_image_result(
    image: Image.Image,
    voice_registry: VoiceRegistry | None = None,
    recognize_text: OcrTextRecognizer | None = None,
    recognize_data: OcrDataRecognizer | None = None,
    *,
    minimum_confidence: float = default_minimum_ocr_confidence,
    language: str = "eng",
    timeout: float | None = None,
    cancelled: Callable[[], bool] | None = None,
    ocr_regions: OCRRegions | None = None,
    recognize_combined: OcrCombinedRecognizer | None = None,
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
) -> OCRResult:
    remaining_timeout = _ocr_budget(timeout, cancelled)
    if recognize_data is None or (
        recognize_combined is None and recognize_text is None
    ):
        from vntts.ocr_worker import recognize_dialog_image_result as recognize_native

        return recognize_native(
            image,
            voice_registry,
            recognize_text=recognize_text,
            recognize_data=recognize_data,
            recognize_combined=recognize_combined,
            recognize_sparse=recognize_sparse,
            minimum_confidence=minimum_confidence,
            language=language,
            timeout=remaining_timeout(),
            cancelled=cancelled,
            ocr_regions=ocr_regions,
            diagnose_missing_sparse_model=diagnose_missing_sparse_model,
        )

    ocr_regions = resolve_ocr_regions(image, ocr_regions)
    if ocr_regions is not None:
        speaker_image = ocr_regions.speaker.crop(image)
        speaker = _recognize_isolated_region(
            speaker_image,
            recognize_text,
            recognize_data,
            language,
            remaining_timeout,
            speaker=True,
            recognize_combined=recognize_combined,
        )
        dialogue = _recognize_isolated_region(
            ocr_regions.dialogue.crop(image),
            recognize_text,
            recognize_data,
            language,
            remaining_timeout,
            speaker=False,
            minimum_confidence=minimum_confidence,
            recognize_combined=recognize_combined,
            recognize_sparse=recognize_sparse,
            diagnose_missing_sparse_model=diagnose_missing_sparse_model,
        )
        speaker_noise = is_speaker_ocr_noise(
            speaker.text, speaker.confidence, minimum_confidence
        )
        character = normalize_recognized_speaker(
            "" if speaker_noise else speaker.text, voice_registry
        )
        return OCRResult(
            character,
            dialogue.text,
            min(speaker.confidence, dialogue.confidence)
            if not speaker_noise and speaker.text.strip()
            else dialogue.confidence,
            dialogue.profile,
            max(speaker.attempts, dialogue.attempts),
            processed_image=dialogue.processed_image,
            speaker_image=speaker.processed_image,
            speaker_confidence=speaker.confidence if speaker.text.strip() else None,
            dialogue_confidence=dialogue.confidence,
            speaker_note=(
                f"Name OCR noise ignored: {speaker.text}" if speaker_noise else ""
            ),
            sparse_model_needed=dialogue.sparse_model_needed,
        )

    remaining_timeout()
    return _recognize_preprocessed_dialog(
        preprocess_dialog_image(image),
        voice_registry,
        recognize_text,
        recognize_data,
        language,
        recognize_combined,
        remaining_timeout,
        recognize_sparse,
        diagnose_missing_sparse_model,
        minimum_confidence=minimum_confidence,
    )


def _recognize_isolated_region(
    image: Image.Image,
    recognize_text: OcrTextRecognizer | None,
    recognize_data: OcrDataRecognizer,
    language: str,
    remaining_timeout: Callable[[], float | None],
    *,
    speaker: bool,
    recognize_combined: OcrCombinedRecognizer | None,
    minimum_confidence: float = default_minimum_ocr_confidence,
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
) -> OCRResult:
    remaining_timeout()
    processed = preprocess_dialog_image(image)
    if speaker:
        # Preprocessing already normalizes the background to light polarity.
        border = 10
        scale_x = processed.width / image.width
        scale_y = processed.height / image.height
        processed = ImageOps.expand(processed, border=border, fill=255)
        data = _call_ocr(
            recognize_data,
            processed,
            remaining_timeout,
            config=tesseract_config(7),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )
        data = _visible_speaker_data(data, image, scale_x, scale_y, border)
        text = " ".join(word for word, _confidence in _recognized_words(data))
    else:
        if recognize_combined is not None:
            text, data = recognize_combined(processed, language, remaining_timeout)
        else:
            assert recognize_text is not None
            text = _call_ocr(
                recognize_text,
                processed,
                remaining_timeout,
                config=tesseract_config(6),
                lang=language,
            )
            data = _call_ocr(
                recognize_data,
                processed,
                remaining_timeout,
                config=tesseract_config(6),
                output_type=pytesseract.Output.DICT,
                lang=language,
            )
        text = normalize_dialogue_ocr_text(text, data)
    result = OCRResult(
        "Narrator",
        text,
        calculate_ocr_confidence(data),
        "sauvola",
        1,
        processed_image=processed,
    )
    if (
        not speaker
        and not text
        and detect_standalone_ellipsis_frame(image, dialogue_only=True)
    ):
        return replace(result, text="...")
    return (
        _recover_sparse_dialogue(
            result,
            image,
            language,
            remaining_timeout,
            recognize_sparse,
            diagnose_missing_sparse_model,
            minimum_confidence=minimum_confidence,
        )
        if not speaker
        else result
    )


def _recover_sparse_dialogue(
    result: OCRResult,
    image: Image.Image,
    language: str,
    remaining_timeout: Callable[[], float | None],
    recognize_sparse: OcrSparseRecognizer | None,
    diagnose_missing_sparse_model: bool = False,
    *,
    minimum_confidence: float,
) -> OCRResult:
    if (
        recognize_sparse is None and not diagnose_missing_sparse_model
    ) or language.casefold() not in {"eng", "en"}:
        return result
    # A short utterance can be misread as a single low-confidence word.
    # Never substitute a compact fragment for a sentence or a silent cue.
    has_text = bool(result.text.strip())
    if has_text and (
        recognize_sparse is None
        or result.confidence >= minimum_confidence
        or sum(any(c.isalnum() for c in word) for word in result.text.split()) != 1
    ):
        return result
    from vntts.sparse_ocr import isolate_sparse_line

    remaining_timeout()
    crop = isolate_sparse_line(image)
    remaining_timeout()
    if crop is None:
        return result
    if recognize_sparse is None:
        return replace(result, sparse_model_needed=True)
    text, confidence = recognize_sparse(crop, remaining_timeout)
    remaining_timeout()
    if has_text and (
        confidence < minimum_confidence or not any(c.isalnum() for c in text)
    ):
        return replace(result, attempts=result.attempts + 1)
    return replace(
        result,
        text=text.strip(),
        confidence=confidence,
        dialogue_confidence=confidence,
        profile="ppocrv5-sparse",
        attempts=result.attempts + 1,
        processed_image=crop,
    )


def _recognize_preprocessed_dialog(
    image: Image.Image,
    voice_registry: VoiceRegistry | None,
    recognize_text: OcrTextRecognizer | None,
    recognize_data: OcrDataRecognizer,
    language: str,
    recognize_combined: OcrCombinedRecognizer | None,
    remaining_timeout: Callable[[], float | None],
    recognize_sparse: OcrSparseRecognizer | None = None,
    diagnose_missing_sparse_model: bool = False,
    *,
    minimum_confidence: float = default_minimum_ocr_confidence,
) -> OCRResult:
    if recognize_combined is not None:
        recognized_text, data = recognize_combined(image, language, remaining_timeout)
    else:
        recognized_text = None
        data = _call_ocr(
            recognize_data,
            image,
            remaining_timeout,
            config=tesseract_config(6),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )

    speaker = recognize_speaker_from_data(
        data,
        voice_registry,
        image_width=image.width,
        image_height=image.height,
    )
    if speaker is None and _has_ocr_geometry(data):
        # PSM 6 is reliable for paragraph text but can merge a long decorative
        # separator into the short nameplate above it. Sparse-layout analysis
        # keeps those regions independent and recovers names such as Fatutu.
        sparse_data = _call_ocr(
            recognize_data,
            image,
            remaining_timeout,
            config=tesseract_config(11),
            output_type=pytesseract.Output.DICT,
            lang=language,
        )
        speaker = recognize_speaker_from_data(
            sparse_data,
            voice_registry,
            image_width=image.width,
            image_height=image.height,
        )
    dialog_image = None
    if speaker is not None:
        character, speaker_line = speaker
        dialog_image = crop_dialog_text(image, speaker_line)
        if recognize_combined is not None:
            dialog_text, dialog_data = recognize_combined(
                dialog_image, language, remaining_timeout
            )
        else:
            assert recognize_text is not None
            dialog_text = _call_ocr(
                recognize_text,
                dialog_image,
                remaining_timeout,
                config=tesseract_config(6),
                lang=language,
            )
            dialog_data = None
        dialog_lines = clean_dialog_lines(dialog_text)
        if dialog_lines:
            if dialog_data is None:
                dialog_data = _call_ocr(
                    recognize_data,
                    dialog_image,
                    remaining_timeout,
                    config=tesseract_config(6),
                    output_type=pytesseract.Output.DICT,
                    lang=language,
                )
            dialog_lines = clean_dialog_lines_from_data(dialog_data, dialog_lines)
            confidence = calculate_ocr_confidence(dialog_data)
            result = OCRResult(
                character,
                " ".join(dialog_lines),
                confidence,
                "sauvola",
                1,
                processed_image=dialog_image,
                speaker_image=image,
                dialogue_confidence=confidence,
            )
            return _recover_sparse_dialogue(
                result,
                dialog_image,
                language,
                remaining_timeout,
                recognize_sparse,
                diagnose_missing_sparse_model,
                minimum_confidence=minimum_confidence,
            )

    if recognized_text is None:
        assert recognize_text is not None
        recognized_text = _call_ocr(
            recognize_text,
            image,
            remaining_timeout,
            config=tesseract_config(6),
            lang=language,
        )
    character, text = parse_recognized_dialog(recognized_text, voice_registry)
    result = OCRResult(
        character,
        text,
        calculate_ocr_confidence(data),
        "sauvola",
        1,
        processed_image=image,
    )
    if dialog_image is None:
        return result
    recovered = _recover_sparse_dialogue(
        result,
        dialog_image,
        language,
        remaining_timeout,
        recognize_sparse,
        diagnose_missing_sparse_model,
        minimum_confidence=minimum_confidence,
    )
    if recovered.sparse_model_needed or recovered.profile != result.profile:
        return replace(
            recovered,
            character=speaker[0] if speaker else character,
            speaker_image=image,
            dialogue_confidence=recovered.confidence,
        )
    return recovered


def recognize_speaker_from_data(
    data: OcrData,
    voice_registry: VoiceRegistry | None = None,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> tuple[str, OCRLine] | None:
    if not _has_ocr_geometry(data):
        return None
    lines = extract_ocr_lines(data)[:6]

    if voice_registry is not None:
        for line in lines:
            if len(line.text) > MAX_CHARACTER_NAME_LENGTH:
                continue
            character = voice_registry.resolve_closest_character(line.text)
            if character is not None and _has_dialog_below(line, lines):
                return character, line

    candidates = []
    for position, line in enumerate(lines[:-1]):
        if len(line.text) > MAX_CHARACTER_NAME_LENGTH:
            continue
        if _normalize_unknown_nameplate(
            line.text
        ) != "???" and not is_probable_character_name(line.text):
            continue
        if image_height is not None and line.top > image_height * 0.6:
            continue

        dialog_lines = [
            candidate
            for candidate in lines[position + 1 :]
            if candidate.top > line.bottom
        ]
        if image_width is not None:
            if line.right - line.left > image_width * 0.45:
                continue
            dialog_lines = [
                candidate
                for candidate in dialog_lines
                if abs(line.left - candidate.left) <= image_width * 0.15
            ]
        if not dialog_lines:
            continue
        first_dialog_line = dialog_lines[0]
        # Short, complete lines such as ``This ...``, ``No.`` or ``...`` are
        # common in visual novels. Geometry already proves that this line sits
        # below a plausible nameplate; requiring twelve characters here loses
        # those lines before the checksum-bound sequence matcher can see them.
        if len(first_dialog_line.text.strip()) < 3:
            continue

        score = len(first_dialog_line.text)
        if len(line.text.split()) == 1 and line.text.istitle():
            score += 100
        score -= position
        candidates.append((score, line))

    if not candidates:
        return None
    _score, speaker_line = max(candidates, key=lambda candidate: candidate[0])
    character = _normalize_unknown_nameplate(speaker_line.text)
    # The game's ``???`` nameplate is consistently read as ``22``. Keep this
    # normalization local to the geometrically isolated label; other numbers pass.
    return character, speaker_line


def _normalize_unknown_nameplate(text: str) -> str:
    value = text.strip()
    glyphs = "".join(value.split()).replace("？", "?")
    # Tesseract reads the game's ``???`` as 22, 22?, or 2???; do not turn
    # ordinary numeric NPC labels such as 6 or 37 into an unknown speaker.
    if value == "22" or (
        2 <= len(glyphs) <= 4 and "?" in glyphs and set(glyphs) <= {"2", "?"}
    ):
        return "???"
    return value


def _visible_speaker_data(
    data: OcrData, image: Image.Image, scale_x: float, scale_y: float, border: int
) -> OcrData:
    if not all(key in data for key in ("left", "top", "width", "height")):
        return data if speaker_glyphs_visible(image) else {}
    boxes = []
    words = []
    confidences = []
    for word, conf, x, y, w, h in zip(
        *(
            data.get(key, ())
            for key in ("text", "conf", "left", "top", "width", "height")
        ),
        strict=False,
    ):
        if not isinstance(word, str) or not word.strip():
            continue
        if not (
            isinstance(x, int)
            and isinstance(y, int)
            and isinstance(w, int)
            and isinstance(h, int)
            and w > 0
            and h > 0
        ):
            continue
        boxes.append(
            (
                (x - border) / scale_x,
                (y - border) / scale_y,
                (x + w - border) / scale_x,
                (y + h - border) / scale_y,
            )
        )
        words.append(word)
        confidences.append(conf)
    span = visible_speaker_span(image, boxes)
    return {"text": words[span], "conf": confidences[span]}


def visible_speaker_span(
    image: Image.Image, boxes: Sequence[tuple[float, float, float, float]]
) -> slice:
    """Trim unsupported outer tokens, keeping punctuation within a real name."""
    if not boxes:
        return slice(0, 0)
    first, last = len(boxes), -1
    bounds = [
        (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
        for left, top, right, bottom in boxes
    ]
    for y, x, ink, minimum_height in _speaker_strokes(image):
        for i, (left, top, right, bottom) in enumerate(bounds):
            if first <= i <= last:
                continue
            x0, x1 = max(left, x.start), min(right, x.stop)
            y0, y1 = max(top, y.start), min(bottom, y.stop)
            if x0 >= x1 or y1 - y0 < minimum_height:
                continue
            overlap = ink[y0 - y.start : y1 - y.start, x0 - x.start : x1 - x.start]
            if np.count_nonzero(overlap.any(axis=1)) >= minimum_height:
                first, last = min(first, i), max(last, i)
        if first == 0 and last == len(boxes) - 1:
            break
    return slice(first, last + 1)


def speaker_glyphs_visible(image: Image.Image) -> bool:
    return next(_speaker_strokes(image), None) is not None


def _speaker_strokes(image: Image.Image) -> Iterator[_SpeakerStroke]:
    pixels = np.asarray(image.convert("L"), dtype=np.int16)
    if np.ptp(pixels) < 16:
        return
    # Ink has background on both sides; a broad surface supplies only one edge.
    # shortcut: qualify fonts below 4px or 16 levels of contrast before widening this gate.
    stroke_width = 2
    while stroke_width <= max(2, pixels.shape[0] // 2):
        size = stroke_width + 1
        for contrast in (
            pixels - maximum_filter(minimum_filter(pixels, size=size), size=size),
            minimum_filter(maximum_filter(pixels, size=size), size=size) - pixels,
        ):
            components, _count = label(contrast >= 16, structure=np.ones((3, 3)))
            for index, bounds in enumerate(find_objects(components), start=1):
                if bounds is None:
                    continue
                height = bounds[0].stop - bounds[0].start
                width = bounds[1].stop - bounds[1].start
                clipped = bounds[0].start == 0 or bounds[0].stop == pixels.shape[0]
                minimum_height = max(4, stroke_width) - int(clipped)
                if (
                    height < minimum_height
                    or (
                        height < 2 * stroke_width - int(clipped)
                        and width > stroke_width
                    )
                    or width > height * 3
                ):
                    continue
                if width > 2 * height:
                    ys, xs = np.nonzero(components[bounds] == index)
                    slope = np.cov(xs, ys, bias=True)[0, 1] / np.var(xs)
                    # Shallow straight ridges can come from shelves and book edges.
                    if np.std(ys - slope * xs) < 1:
                        continue
                yield bounds[0], bounds[1], components[bounds] == index, minimum_height
        stroke_width *= 2
    yield from _isolated_speaker_strokes(pixels)


def is_speaker_ocr_noise(
    text: str,
    confidence: float,
    minimum_confidence: float = default_minimum_ocr_confidence,
) -> bool:
    name = _normalize_unknown_nameplate(" ".join(text.split()))
    if not name or name == "???":
        return False
    if not any(character.isalnum() for character in name):
        return True
    # Low confidence alone cannot distinguish an unusual name from scenery.
    return confidence < minimum_confidence and any(
        not any(character.isalnum() for character in word) for word in name.split()
    )


def normalize_recognized_speaker(
    text: str, voice_registry: VoiceRegistry | None = None
) -> str:
    character = _normalize_unknown_nameplate(" ".join(text.split())) or "Narrator"
    if voice_registry is not None and character != "Narrator":
        return voice_registry.resolve_closest_character(character) or character
    return character


def _has_dialog_below(speaker_line: OCRLine, lines: Sequence[OCRLine]) -> bool:
    return any(line.top > speaker_line.bottom and len(line.text) >= 3 for line in lines)


def _has_ocr_geometry(data: OcrData) -> bool:
    return {
        "block_num",
        "par_num",
        "line_num",
        "left",
        "top",
        "width",
        "height",
    }.issubset(data)


def normalize_dialogue_ocr_text(text: str, data: OcrData) -> str:
    # The explicit dialogue rectangle supplies layout authority. Keep
    # one-letter words and punctuation instead of nameplate/UI heuristics.
    text = " ".join(line.strip() for line in text.splitlines()).strip()
    words = _recognized_words(data)
    cleaned = _trim_trailing_ocr_noise(words)
    if len(cleaned) < len(words):
        return " ".join(word for word, _confidence in cleaned)
    return text


def calculate_ocr_confidence(data: OcrData) -> float:
    weighted_confidence = 0.0
    total_weight = 0
    for text, confidence in _trim_trailing_ocr_noise(_recognized_words(data)):
        weight = max(1, sum(character.isalnum() for character in text))
        weighted_confidence += confidence * weight
        total_weight += weight
    return weighted_confidence / total_weight if total_weight else 0.0


def extract_ocr_lines(data: OcrData) -> list[OCRLine]:
    grouped_words: dict[
        tuple[object, object, object], list[tuple[str, int, int, int, int]]
    ] = {}
    for position, raw_text in enumerate(data.get("text", [])):
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text:
            continue
        try:
            left = data["left"][position]
            top = data["top"][position]
            width = data["width"][position]
            height = data["height"][position]
            block = data["block_num"][position]
            paragraph = data["par_num"][position]
            line = data["line_num"][position]
        except IndexError:
            continue
        if not (
            isinstance(left, int)
            and isinstance(top, int)
            and isinstance(width, int)
            and isinstance(height, int)
        ):
            continue
        key = (
            block,
            paragraph,
            line,
        )
        try:
            words = grouped_words.setdefault(key, [])
        except TypeError:
            continue
        words.append(
            (
                text,
                left,
                top,
                width,
                height,
            )
        )

    lines = []
    for words in grouped_words.values():
        left = min(word[1] for word in words)
        top = min(word[2] for word in words)
        right = max(word[1] + word[3] for word in words)
        bottom = max(word[2] + word[4] for word in words)
        lines.append(
            OCRLine(
                text=" ".join(word[0] for word in words),
                left=left,
                top=top,
                right=right,
                bottom=bottom,
            )
        )
    return sorted(lines, key=lambda line: (line.top, line.left))


def crop_dialog_text(image: Image.Image, speaker_line: OCRLine) -> Image.Image:
    horizontal_margin = round(image.width * 0.02)
    vertical_margin = round(image.height * 0.03)
    return image.crop(
        (
            max(0, speaker_line.left - horizontal_margin),
            min(image.height, speaker_line.bottom + vertical_margin),
            image.width,
            image.height,
        )
    )


def clean_dialog_lines(text: str) -> list[str]:
    lines = []
    for line in (text or "").splitlines():
        line = _strip_trailing_ocr_glyphs(line.strip())
        alphanumeric_characters = sum(character.isalnum() for character in line)
        if (
            (line and alphanumeric_characters == 0)
            or alphanumeric_characters >= 3
            or (alphanumeric_characters >= 2 and len(line.split()) == 1)
        ):
            lines.append(line)
    return lines


def clean_dialog_lines_from_data(
    data: OcrData, fallback_lines: Sequence[str]
) -> list[str]:
    """Remove trailing non-alphanumeric glyphs after a full sentence."""
    fallback_lines = list(fallback_lines)
    words = _recognized_words(data)
    cleaned_words = _trim_trailing_ocr_noise(words)
    if len(cleaned_words) == len(words):
        return fallback_lines
    cleaned = clean_dialog_lines(" ".join(word for word, _ in cleaned_words))
    return cleaned or fallback_lines


def _recognized_words(data: OcrData) -> list[tuple[str, float]]:
    words: list[tuple[str, float]] = []
    confidences = data.get("conf", [])
    for position, raw_text in enumerate(data.get("text", [])):
        if not isinstance(raw_text, str):
            continue
        text = raw_text.strip()
        if not text or position >= len(confidences):
            continue
        raw_confidence = confidences[position]
        if isinstance(raw_confidence, bool) or not isinstance(
            raw_confidence, (str, int, float)
        ):
            continue
        try:
            confidence = float(raw_confidence)
        except TypeError, ValueError, OverflowError:
            continue
        # Tesseract reports word confidence on a 0..100 percent scale.
        if not 0 <= confidence <= 100:
            continue
        words.append((text, confidence))
    return words


def _last_confident_terminal_position(words: Sequence[tuple[str, float]]) -> int | None:
    terminal_position = None
    for position, (text, confidence) in enumerate(words):
        if text.rstrip("\"'”’)]}").endswith((".", "!", "?", "…")) and confidence >= 60:
            terminal_position = position
    return terminal_position


def _trim_trailing_ocr_noise(
    words: Sequence[tuple[str, float]],
) -> Sequence[tuple[str, float]]:
    if not any(
        character.isalnum() for text, _confidence in words for character in text
    ):
        return words
    terminal_position = _last_confident_terminal_position(words)
    if terminal_position is None or terminal_position == len(words) - 1:
        return words
    suffix = words[terminal_position + 1 :]
    return (
        words[: terminal_position + 1]
        if not any(character.isalnum() for text, _ in suffix for character in text)
        else words
    )


def _strip_trailing_ocr_glyphs(line: str) -> str:
    if not any(character.isalnum() for character in line):
        return line
    tokens = line.split()
    while tokens:
        token = tokens[-1]
        if any(character.isalnum() for character in token):
            break
        if token and all(character in ".!?…" for character in token):
            break
        tokens.pop()
    return " ".join(tokens)


def parse_recognized_dialog(
    text: str, voice_registry: VoiceRegistry | None = None
) -> tuple[str, str]:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if voice_registry is not None:
        for position, line in enumerate(lines[:6]):
            if len(line) > MAX_CHARACTER_NAME_LENGTH:
                continue
            character = voice_registry.resolve_closest_character(line)
            if character is None:
                continue
            dialog_lines = clean_dialog_lines("\n".join(lines[position + 1 :]))
            if dialog_lines:
                return character, " ".join(dialog_lines)

    if lines and _normalize_unknown_nameplate(lines[0]) == "???":
        dialog_lines = clean_dialog_lines("\n".join(lines[1:]))
        if dialog_lines:
            return "???", " ".join(dialog_lines)

    if len(lines) >= 2 and is_probable_character_name(lines[0]):
        dialog_lines = clean_dialog_lines("\n".join(lines[1:]))
        if dialog_lines:
            return lines[0], " ".join(dialog_lines)

    character, dialog = parse_dialog(text)
    return character, dialog
