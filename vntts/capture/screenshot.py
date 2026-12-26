"""Crop native frames and persist screenshots with their capture metadata."""

import json
import os
import warnings
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Protocol, TypeAlias
from uuid import uuid4

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from vntts.capture.backends.linux import ensure_screen_capture_supported
from vntts.capture.native import CaptureError, NativeFrame
from vntts.capture.provenance import CaptureProvenance, notify_capture_provenance
from vntts.capture.targets import DisplayCaptureTarget, WindowCaptureTarget
from vntts.capture.window import WindowCaptureError
from vntts.ocr.regions import DialogRegion, get_dialog_region

default_screenshot_directory = Path("logs/screenshots")
PathInput: TypeAlias = str | os.PathLike[str]


class ScreenshotSettings(Protocol):
    @property
    def screenshot_directory(self) -> str: ...


class ScreenCaptureError(RuntimeError):
    provenance: CaptureProvenance | None = None

    @property
    def cancelled(self) -> bool:
        cause = self.__cause__
        return isinstance(cause, CaptureError) and cause.code == "cancelled"


def get_screenshot_directory(settings: ScreenshotSettings | None = None) -> Path:
    if settings is not None:
        return Path(settings.screenshot_directory).expanduser()

    configured_directory = os.environ.get("VNTTS_SCREENSHOT_DIR")
    if not configured_directory:
        return default_screenshot_directory

    return Path(configured_directory)


def create_screenshot_path(screenshot_directory: PathInput) -> Path:
    screenshot_directory = Path(screenshot_directory)
    formatted_date = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    return screenshot_directory / f"dialog-{formatted_date}-{uuid4().hex}.png"


def _capture_provenance(
    capture_id: str,
    run_id: str | None,
    started: float,
    capture_target: object,
    frame: NativeFrame | None,
    dialog_box: dict[str, int] | None,
    image: Image.Image | None,
    error: BaseException | None = None,
) -> CaptureProvenance:
    source = (
        capture_target if isinstance(capture_target, DisplayCaptureTarget) else None
    )
    window = (
        capture_target.last_window
        if isinstance(capture_target, WindowCaptureTarget)
        else None
    )
    return CaptureProvenance(
        capture_id=capture_id,
        run_id=run_id,
        started_monotonic=started,
        completed_monotonic=monotonic(),
        requested_window_title=(
            capture_target.window_title
            if isinstance(capture_target, WindowCaptureTarget)
            else None
        ),
        window_id=window.handle if window is not None else None,
        window_title=window.title if window is not None else None,
        owner_pid=window.process_id if window is not None else None,
        window_bounds=(
            dict(
                zip(
                    ("left", "top", "width", "height"),
                    frame.desktop_bounds,
                    strict=True,
                )
            )
            if frame
            else None
        ),
        capture_bounds=dialog_box,
        output_dimensions=image.size if image is not None else None,
        success=error is None,
        error_type=type(error).__name__ if error is not None else None,
        mechanism=frame.backend if frame else "native",
        scope=frame.scope
        if frame
        else (
            "selected_window"
            if isinstance(capture_target, WindowCaptureTarget)
            else "display"
        ),
        session_id=frame.session_id if frame else None,
        frame_sequence=frame.frame_sequence if frame else None,
        layout_epoch=frame.layout_epoch if frame else None,
        acquired_monotonic=frame.acquired_at + source.clock_offset
        if frame and source
        else None,
        source_monotonic=(
            frame.source_time + source.clock_offset
            if frame and source and frame.source_time is not None
            else None
        ),
        clock_uncertainty_ms=source.clock_uncertainty * 1000
        if frame and source
        else None,
    )


def capture_dialog(
    screenshot_directory: PathInput | None = None,
    *,
    save_screenshot: bool = True,
    region: DialogRegion | None = None,
    capture_target: object | None = None,
    keep_open: bool = False,
    cancel: Event | Callable[[], bool] | None = None,
    run_id: str | None = None,
    provenance_handler: Callable[[CaptureProvenance], object] | None = None,
    canonical_handler: Callable[[Image.Image], None] | None = None,
) -> tuple[Image.Image, Path | None]:
    capture_id = uuid4().hex
    started = monotonic()
    frame = None
    target = DisplayCaptureTarget() if capture_target is None else capture_target
    dialog_box = None
    image = None

    def provenance(error: BaseException | None = None) -> CaptureProvenance:
        return _capture_provenance(
            capture_id,
            run_id,
            started,
            target,
            frame,
            dialog_box,
            image,
            error,
        )

    try:
        ensure_screen_capture_supported()
        if screenshot_directory is None:
            screenshot_directory = get_screenshot_directory()
        screenshot_directory = Path(screenshot_directory)
        if save_screenshot:
            screenshot_directory.mkdir(parents=True, exist_ok=True)

        if not isinstance(target, DisplayCaptureTarget):
            raise WindowCaptureError("Unsupported native capture source")
        frame = target.capture_native(
            keep_open=keep_open and capture_target is not None, cancel=cancel
        )
        x, y, width, height = frame.content_rect
        canonical = None
        if canonical_handler is not None:
            canonical = frame.to_image(rect=frame.content_rect)
            canonical_handler(canonical)
        region = region or get_dialog_region()
        dialog_box = region.capture_box({"width": width, "height": height})
        if canonical is not None:
            image = region.crop(canonical)
        else:
            image = frame.to_image(
                rect=(
                    x + dialog_box["left"],
                    y + dialog_box["top"],
                    dialog_box["width"],
                    dialog_box["height"],
                )
            )
    except Exception as error:
        raise _capture_failure(error, provenance(error), provenance_handler) from error

    record = provenance()
    image.info["capture_provenance"] = record.as_dict()
    output = None
    if save_screenshot:
        output = create_screenshot_path(screenshot_directory)
        try:
            save_capture_png(image, output)
        except Exception as error:
            record = provenance(error)
            image.info["capture_provenance"] = record.as_dict()
            raise _capture_failure(error, record, provenance_handler) from error
    notify_capture_provenance(provenance_handler, record)
    return image, output


def save_capture_png(image: Image.Image, output: Path) -> None:
    """Keep the saved pixels and both copies of their capture metadata together."""
    metadata_json = json.dumps(image.info.get("capture_provenance", {}), sort_keys=True)
    png_metadata = PngInfo()
    png_metadata.add_text("capture_provenance", metadata_json)
    image.save(output, pnginfo=png_metadata)
    try:
        output.with_suffix(".capture.json").write_text(
            metadata_json + "\n", encoding="utf-8"
        )
    except OSError as error:
        # The PNG still embeds provenance when its optional sidecar cannot be saved.
        warnings.warn(
            f"Unable to save capture provenance sidecar: {type(error).__name__}",
            RuntimeWarning,
            stacklevel=2,
        )


def _capture_failure(
    error: BaseException,
    record: CaptureProvenance,
    handler: Callable[[CaptureProvenance], object] | None,
) -> ScreenCaptureError:
    failure = ScreenCaptureError(str(error))
    failure.provenance = record
    notify_capture_provenance(handler, record)
    return failure
