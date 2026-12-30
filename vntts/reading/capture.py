"""Keep window selection, native capture and calibrated frames on the same source."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, Protocol

from vntts.capture.provenance import CaptureProvenance
from vntts.capture.screenshot import get_screenshot_directory
from vntts.capture.targets import (
    DisplayCaptureTarget,
    WindowCaptureTarget,
    capture_target_binding,
)
from vntts.capture.window import (
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
)
from vntts.dialog_capture import (
    CapturedDialogFrame,
    DialogLayoutSession,
    capture_live_frame,
)
from vntts.numeric_values import optional_finite_number
from vntts.ocr.regions import CaptureRegionNeedsCalibration, DialogRegion, OCRRegions
from vntts.profiles import resolve_capture_calibration, resolve_story_region
from vntts.reading.areas import CaptureCalibration
from vntts.reading.commands import ReadingCommandTarget
from vntts.reading.live import LiveDialogReader
from vntts.settings import capture_target_identity

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import Event

    from PIL import Image

    from vntts.controller import AppController
    from vntts.ocr.result import OCRResult
    from vntts.settings import AppSettings


class CaptureTarget(Protocol):
    def get_geometry(self) -> WindowGeometry | None: ...
    def is_focused(self) -> bool: ...


def observed_window(settings: AppSettings, target: object | None) -> object | None:
    """Compare cached window ownership during story lookup without a native probe."""
    if settings.capture_mode != "window":
        return None
    window = getattr(target, "last_window", None)
    if window is None:
        return None
    token = target.binding_token if isinstance(target, WindowCaptureTarget) else None
    return window, token


class _CaptureIdentity(NamedTuple):
    profile: str | None
    source: tuple[str, str | None]
    window: object | None


@dataclass(slots=True)
class _Selection:
    """Keep the picker's choice or a checked title until settings take effect."""

    window: WindowInfo | None = None
    target: WindowCaptureTarget | None = None

    def matches(self, title: str | None) -> bool:
        expected = (title or "").strip().casefold()
        # A retry can resolve a longer title from an originally partial one.
        return (
            self.window is not None and self.window.title.strip().casefold() == expected
        ) or (
            self.target is not None
            and self.target.selected_window == self.window
            and self.target.window_title.casefold() == expected
        )


class ReadingCapture:
    def __init__(self, app: AppController) -> None:
        self._app = app
        self._selection = _Selection()
        self.layout = DialogLayoutSession()

    @property
    def selected_window(self) -> WindowInfo | None:
        return self._selection.window

    def geometry(self) -> WindowGeometry | None:
        target = self._app.capture_target
        return None if target is None else target.get_geometry()

    def identity(self) -> _CaptureIdentity:
        settings = self._app.settings
        target = self._app.capture_target
        return _CaptureIdentity(
            settings.active_profile_id,
            capture_target_identity(settings.capture_mode, settings.game_window_title),
            target.binding_token if isinstance(target, WindowCaptureTarget) else None,
        )

    def create_target(self) -> CaptureTarget:
        app = self._app
        if app.settings.capture_mode != "window":
            return DisplayCaptureTarget()
        title = app.settings.game_window_title
        if self._selection.matches(title):
            return self.window_target(title)
        current = app.capture_target
        if (
            isinstance(current, WindowCaptureTarget)
            and current.window_title.casefold() == (title or "").strip().casefold()
        ):
            # A title-only target remembers its resolved process. Recreating it
            # on a volume change would silently accept a different process.
            return current
        return app.capture_target_factory(title)

    def reconfigure(self, command: ReadingCommandTarget) -> bool:
        app = self._app
        selection, current = self._selection, app.capture_target
        target = self.create_target()
        if (
            not command.current()
            or current is not app.capture_target
            or selection is not self._selection
        ):
            return False
        if selection.target is not target:
            self._selection = _Selection()
        app.capture_target = target
        return True

    def window_target(self, title: str | None) -> WindowCaptureTarget:
        selection = self._selection
        if not selection.matches(title):
            return WindowCaptureTarget(title)
        if selection.target is None:
            assert selection.window is not None
            target = self._app.capture_target_factory(title)
            if not isinstance(target, WindowCaptureTarget):
                raise WindowCaptureUnavailableError(
                    "This capture backend cannot bind the selected game window"
                )
            target.bind_window(selection.window)
            selection.target = target
        return selection.target

    def select_window(self, window: WindowInfo, *, bind_current: bool = False) -> None:
        selection = self._selection = _Selection(window)
        target = self._app.capture_target
        if (
            bind_current
            and isinstance(target, WindowCaptureTarget)
            and target.window_title.casefold() == window.title.strip().casefold()
        ):
            # A completed setup preview already built the reader with this target.
            previous = self.identity()
            target.bind_window(window)
            selection.target = target
            if previous != self.identity():
                self._app.diagnostics.clear()

    def check_window(self, title: str | None, *, retry: bool = False) -> None:
        """Only explicit idle retries may acquire a new window owner."""
        app = self._app
        current = app.capture_target
        selection = self._selection
        previous = self.identity()
        use_runtime = previous.source == capture_target_identity("window", title)
        if use_runtime and (app.is_live_running or app.is_one_shot_read_running):
            self.geometry()
            return

        command = ReadingCommandTarget(app)

        def require_current() -> None:
            if (
                selection is not self._selection
                or current is not app.capture_target
                or not command.current()
                or (
                    use_runtime
                    and (app.is_live_running or app.is_one_shot_read_running)
                )
            ):
                raise WindowNotFoundError(
                    "Selected game window changed during validation"
                )

        target: CaptureTarget | None
        if selection.matches(title):
            target = self.window_target(title)
        else:
            target = current if use_runtime else app.capture_target_factory(title)
        if retry and isinstance(target, WindowCaptureTarget):
            target.retry_geometry(require_current=require_current)
        elif target is not None:
            target.get_geometry()
        require_current()
        if use_runtime and target is not current:
            self.close()
            require_current()
            app.capture_target = target
        if isinstance(target, WindowCaptureTarget) and (
            target.selected_window is not None or not use_runtime
        ):
            # Keep the process validated for a pending profile without turning
            # a title-only lookup into an explicit picker selection.
            self._selection = _Selection(target.selected_window, target)
        if previous != self.identity():
            app.diagnostics.clear()

    def close(self) -> None:
        target = self._app.capture_target
        if isinstance(target, DisplayCaptureTarget):
            target.close()

    def input_guard(self) -> Callable[[], bool]:
        """Bind an input to the selected source, including a title-resolved window."""
        app = self._app
        target = app.capture_target
        source = self.identity()
        window = observed_window(app.settings, target)

        def current() -> bool:
            return (
                target is app.capture_target
                and source == self.identity()
                # A first focus probe may resolve an as-yet unknown title.
                and (window is None or window == observed_window(app.settings, target))
            )

        return current

    def is_game_focused(self) -> bool:
        target = self._app.capture_target
        return (
            self._app.settings.capture_mode == "window"
            and target is not None
            and target.is_focused()
        )

    def available(self) -> bool:
        if self._app.settings.capture_mode == "screen":
            target = self._app.capture_target
            return isinstance(target, DisplayCaptureTarget) and not isinstance(
                target, WindowCaptureTarget
            )
        return self.is_game_focused()

    def preview_story_area(
        self,
        image: Image.Image,
        story_region: DialogRegion,
        dialogue_region: DialogRegion,
        cancel_event: Event,
        *,
        target: object | None = None,
        minimum_confidence: float | None = None,
        detect_anecdotes: bool | None = None,
        read_map_content: bool | None = None,
        read_screen_pages: bool | None = None,
    ) -> OCRResult:
        """Test a frozen image without changing saved permission or reading state."""
        request = self._app.scene.begin(cancel_event, source_only=True)
        settings = request.settings
        if not story_region.contains(dialogue_region):
            raise ValueError("The scene area must contain the dialogue box")
        minimum = optional_finite_number(
            settings.ocr_minimum_confidence
            if minimum_confidence is None
            else minimum_confidence
        )
        if minimum is None or not 0 <= minimum <= 100:
            raise ValueError("OCR minimum confidence must be between 0 and 100")
        pages = (
            settings.read_screen_pages
            if read_screen_pages is None
            else read_screen_pages
        )
        if pages:
            # The whole scene is eligible, including text over the dialogue box.
            frame = CapturedDialogFrame(
                image,
                0,
                canonical_image=image,
                layout_kind="page",
                navigation_allowed=False,
            )
        else:
            frame = CapturedDialogFrame(
                dialogue_region.crop(image),
                0,
                ocr_regions=self._preview_split(settings, target, dialogue_region),
                canonical_image=image,
                capture_region=dialogue_region,
            )
        return self._app.scene.preview(
            frame,
            story_region,
            minimum,
            request,
            detect_anecdotes=settings.detect_anecdotes
            if detect_anecdotes is None
            else detect_anecdotes,
            read_map_content=settings.read_map_content
            if read_map_content is None
            else read_map_content,
            read_screen_pages=pages,
        )

    def live_frame(self) -> CapturedDialogFrame:
        request = self._app.scene.begin()
        calibration = self.calibration(settings=request.settings, target=request.target)
        frame = capture_live_frame(
            get_screenshot_directory(request.settings),
            request.target,
            region=calibration.dialogue,
            ocr_regions=calibration.ocr_regions,
            run_id=getattr(request.reader, "run_id", None),
            provenance_handler=partial(self.record_provenance, request.reader),
            layout_session=self.layout,
            layout_context=(request.settings.active_profile_id, calibration),
            read_screen_pages=request.settings.read_screen_pages,
            scene_region=(
                calibration.scene if request.settings.discover_text_layouts else None
            ),
        )
        return self._app.scene.live(frame, calibration, request)

    def record_provenance(
        self, reader: LiveDialogReader | None, provenance: CaptureProvenance
    ) -> None:
        # A previous capture must not report into a replacement reader's timeline.
        if reader is not self._app.live_reader or (
            reader is not None and provenance.run_id != reader.run_id
        ):
            return
        health = (
            reader.pipeline.ocr.snapshot()
            if isinstance(reader, LiveDialogReader)
            else {}
        )
        details = {
            key: value
            for key, value in provenance.as_dict().items()
            if key not in {"requested_window_title", "window_title", "session_id"}
        }
        details["capture_session_id"] = provenance.session_id
        details.update(health)
        self._app.pipeline_event_handler(
            "capture",
            max(1, reader.active_generation if reader else 1),
            provenance.completed_monotonic,
            **details,
        )

    def story_region(self) -> DialogRegion | None:
        return resolve_story_region(self._app.settings, self._app.profile_store)

    def calibration(
        self,
        *,
        settings: AppSettings | None = None,
        target: object | None = None,
        include_scene: bool | None = None,
    ) -> CaptureCalibration:
        settings = self._app.settings if settings is None else settings
        binding = settings.capture_mode, settings.game_window_title
        actual = capture_target_binding(target)
        if actual is not None and capture_target_identity(
            *actual
        ) != capture_target_identity(*binding):
            binding = actual
        return resolve_capture_calibration(
            settings,
            self._app.profile_store,
            include_scene=include_scene,
            target_binding=binding,
        )

    def _preview_split(
        self, settings: AppSettings, target: object | None, region: DialogRegion
    ) -> OCRRegions | None:
        if target is not None and not self._preview_matches_capture_target(
            settings, target
        ):
            return None
        try:
            calibration = self.calibration(
                settings=settings, target=target, include_scene=False
            )
        except CaptureRegionNeedsCalibration:
            # A draft can replace obsolete coordinates.
            return None
        return calibration.ocr_regions if calibration.dialogue == region else None

    def _preview_matches_capture_target(
        self, settings: AppSettings, target: object
    ) -> bool:
        binding = capture_target_binding(target)
        if binding is None or capture_target_identity(
            *binding
        ) != capture_target_identity(settings.capture_mode, settings.game_window_title):
            return False
        current = self._app.capture_target
        if not isinstance(target, WindowCaptureTarget) or target is current:
            return True
        saved = self.selected_window
        if isinstance(current, WindowCaptureTarget):
            saved = current.selected_window or current.last_window or saved
        draft = target.selected_window or target.last_window
        return (
            saved is not None and draft is not None and saved.identity == draft.identity
        )
