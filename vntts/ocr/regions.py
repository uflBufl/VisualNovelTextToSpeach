"""Screen coordinates, calibration and per-profile region settings."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self

from PIL import Image

from vntts.json_types import decode_json
from vntts.path_safety import read_regular_text
from vntts.versioned_json import file_revision, write_json_if_unchanged

default_dialog_region_file = Path("~/.config/vntts/dialog-region.json").expanduser()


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

    def enclosing(self, other: "DialogRegion") -> "DialogRegion":
        if self.contains(other):
            return self
        left, top = min(self.left, other.left), min(self.top, other.top)
        right = max(self.left + self.width, other.left + other.width)
        bottom = max(self.top + self.height, other.top + other.height)
        return DialogRegion(left, top, right - left, bottom - top)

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
        return _dialog_region_from_payload(_read_capture_payload(path))
    except CaptureRegionNeedsCalibration:
        raise
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Unable to load dialog region {path}: {error}") from error


def _read_capture_payload(path: Path) -> object:
    return decode_json(read_regular_text(path, encoding="utf-8"))


def _dialog_region_from_payload(value: object) -> DialogRegion:
    if isinstance(value, Mapping):
        validate_capture_coordinate_space(value.get("coordinate_space"))
    return DialogRegion.from_mapping(value)


def dialogue_document(
    previous: Mapping[str, object],
    region: DialogRegion,
    *,
    ocr_regions: OCRRegions | None = None,
) -> dict[str, object]:
    value = dict(previous)
    if value.get("coordinate_space") not in (None, CAPTURE_COORDINATE_SPACE):
        value.pop("story_region", None)
        value.pop("story_binding", None)
    value.update(region.to_json())
    value["coordinate_space"] = CAPTURE_COORDINATE_SPACE
    if ocr_regions is None:
        value.pop("ocr_regions", None)
    else:
        value["ocr_regions"] = ocr_regions.to_json()
    return value


def save_dialog_region(
    region: DialogRegion, path: str | Path, *, ocr_regions: OCRRegions | None = None
) -> None:
    path = Path(path).expanduser()
    revision = file_revision(path)
    previous = None
    if revision is not None:
        try:
            previous = decode_json(read_regular_text(path, encoding="utf-8"))
        except ValueError:
            pass
    value = dialogue_document(
        previous if isinstance(previous, dict) else {}, region, ocr_regions=ocr_regions
    )
    write_json_if_unchanged(
        path, value, revision=revision, document_name="Dialogue region"
    )


def set_story_area(
    value: dict[str, object],
    region: DialogRegion | None,
    *,
    capture_mode: str,
    game_window_title: str | None,
) -> None:
    if region is None:
        value.pop("story_region", None)
        value.pop("story_binding", None)
    else:
        validate_capture_coordinate_space(value.get("coordinate_space"))
        value["story_region"] = region.to_json()
        value["story_binding"] = {
            "capture_mode": capture_mode,
            "game_window_title": game_window_title,
        }


def save_story_region(
    region: DialogRegion | None,
    path: str | Path,
    *,
    capture_mode: str,
    game_window_title: str | None,
) -> None:
    path = Path(path).expanduser()
    revision = file_revision(path)
    if revision is not None:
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
    if region is None and "story_region" not in value and "story_binding" not in value:
        return
    set_story_area(
        value, region, capture_mode=capture_mode, game_window_title=game_window_title
    )
    write_json_if_unchanged(
        path, value, revision=revision, document_name="Scene region"
    )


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
        return _story_region_from_payload(
            _read_capture_payload(get_dialog_region_file()),
            capture_mode,
            game_window_title,
        )
    except CaptureRegionNeedsCalibration:
        raise
    except OSError, TypeError, ValueError:
        return None


def _story_region_from_payload(
    value: object, capture_mode: str, game_window_title: str | None
) -> DialogRegion | None:
    if not isinstance(value, dict) or value.get("story_region") is None:
        return None
    if value.get("story_binding") != {
        "capture_mode": capture_mode,
        "game_window_title": game_window_title,
    }:
        return None
    validate_capture_coordinate_space(value.get("coordinate_space"))
    try:
        return DialogRegion.from_mapping(value["story_region"])
    except ValueError:
        return None


def load_ocr_regions(path: str | Path) -> OCRRegions | None:
    return _ocr_regions_from_payload(_read_capture_payload(Path(path).expanduser()))


def _ocr_regions_from_payload(value: object) -> OCRRegions | None:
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
        if not path.is_file():
            return None
        value = _read_capture_payload(path)
        if capture_region != _dialog_region_from_payload(value):
            return None
        return _ocr_regions_from_payload(value)
    except OSError, TypeError, ValueError:
        return None


def _environment_dialog_region() -> DialogRegion | None:
    configured_region = os.environ.get("VNTTS_DIALOG_REGION")
    if configured_region:
        try:
            return parse_dialog_region(configured_region)
        except ValueError as error:
            print(f"Invalid VNTTS_DIALOG_REGION: {error}; using saved/default region")

    return None


def get_dialog_region(
    profile_region: DialogRegion | None = None, *, coordinate_space: str | None = None
) -> DialogRegion:
    override = _environment_dialog_region()
    if override is not None:
        return override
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


def get_global_capture_regions(
    *, story_binding: tuple[str, str | None] | None = None
) -> tuple[DialogRegion, OCRRegions | None, DialogRegion | None, DialogRegion | None]:
    """Resolve dialogue, split and scene, retaining the saved crop for editing."""
    override = _environment_dialog_region()
    path = get_dialog_region_file()
    dialogue = override or default_dialog_region
    if not path.is_file():
        return dialogue, None, None, None

    value = None
    saved_dialogue = None
    try:
        value = _read_capture_payload(path)
        saved_dialogue = _dialog_region_from_payload(value)
    except CaptureRegionNeedsCalibration:
        if override is None:
            raise
    except (OSError, KeyError, TypeError, ValueError) as error:
        if override is None:
            print(f"Unable to load dialog region {path}: {error}; using default region")

    dialogue = override or saved_dialogue or default_dialog_region
    split = None
    if dialogue == saved_dialogue:
        try:
            split = _ocr_regions_from_payload(value)
        except ValueError:
            pass
    scene = (
        _story_region_from_payload(value, *story_binding)
        if story_binding is not None
        else None
    )
    return dialogue, split, scene, saved_dialogue
