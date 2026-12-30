"""macOS window enumeration, focus and calibration handoff."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from threading import Event
from time import monotonic

from vntts.capture.native import CaptureError, capture_cancelled
from vntts.capture.window import (
    WindowCaptureError,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
)


class MacOSWindowBackend:
    def __init__(
        self, quartz: object | None = None, workspace: object | None = None
    ) -> None:
        if sys.platform != "darwin" and quartz is None:
            raise WindowCaptureUnavailableError(
                "macOS game-window capture is available only on macOS"
            )
        if quartz is None:
            try:
                import Quartz
            except ImportError as error:
                raise WindowCaptureUnavailableError(
                    "macOS window capture requires pyobjc-framework-Quartz"
                ) from error
            quartz = Quartz
        self.quartz = quartz
        self.workspace = workspace

    def _window_info(self, values: object) -> WindowInfo | None:
        quartz = self.quartz
        get_value = getattr(values, "get")
        layer = int(get_value(getattr(quartz, "kCGWindowLayer"), 0))
        bounds = get_value(getattr(quartz, "kCGWindowBounds")) or {}
        get_bound = getattr(bounds, "get")
        width = round(float(get_bound("Width", 0)))
        height = round(float(get_bound("Height", 0)))
        owner = str(get_value(getattr(quartz, "kCGWindowOwnerName")) or "").strip()
        name = str(get_value(getattr(quartz, "kCGWindowName")) or "").strip()
        alpha = get_value(getattr(quartz, "kCGWindowAlpha"), 1.0)
        if not owner or width <= 0 or height <= 0 or alpha == 0:
            return None
        if layer != 0:
            geometry = WindowGeometry(
                round(float(get_bound("X", 0))),
                round(float(get_bound("Y", 0))),
                width,
                height,
            )
            if not name or not self._is_fullscreen_surface(layer, geometry):
                return None
        title = f"{owner} - {name}" if name and name != owner else owner
        return WindowInfo(
            handle=int(
                getattr(values, "__getitem__")(getattr(quartz, "kCGWindowNumber"))
            ),
            title=title,
            process_id=int(get_value(getattr(quartz, "kCGWindowOwnerPID"), 0)),
            minimized=not bool(
                get_value(getattr(quartz, "kCGWindowIsOnscreen"), False)
            ),
        )

    def _is_fullscreen_surface(self, layer: int, geometry: WindowGeometry) -> bool:
        quartz = self.quartz
        status_level_key = getattr(quartz, "kCGStatusWindowLevelKey", None)
        # Some exclusive fullscreen games raise their window to the status level.
        if status_level_key is None or layer != getattr(quartz, "CGWindowLevelForKey")(
            status_level_key
        ):
            return False
        error, displays, _count = getattr(quartz, "CGGetActiveDisplayList")(
            32, None, None
        )
        if error:
            return False
        for display in displays:
            bounds = getattr(quartz, "CGDisplayBounds")(display)
            left, top = round(bounds.origin.x), round(bounds.origin.y)
            right = left + round(bounds.size.width)
            bottom = top + round(bounds.size.height)
            # The fullscreen mode can outsize the display after the game loses focus.
            if (
                geometry.left <= left
                and geometry.top <= top
                and geometry.left + geometry.width >= right
                and geometry.top + geometry.height >= bottom
            ):
                return True
        return False

    def _copy_windows(self, option: int, window_id: int = 0) -> Sequence[object]:
        windows: Sequence[object] = getattr(self.quartz, "CGWindowListCopyWindowInfo")(
            option, window_id
        )
        if windows is None:
            if option == getattr(self.quartz, "kCGWindowListOptionIncludingWindow"):
                return ()
            raise WindowCaptureError(
                "macOS did not return window information; allow Screen Recording "
                "access in System Settings"
            )
        return windows

    def list_windows(self, *, include_hidden: bool = False) -> list[WindowInfo]:
        quartz = self.quartz
        if include_hidden:
            return self._list_windows(getattr(quartz, "kCGWindowListOptionAll"))
        return self._list_windows(
            getattr(quartz, "kCGWindowListOptionOnScreenOnly")
            | getattr(quartz, "kCGWindowListExcludeDesktopElements")
        )

    def _list_windows(self, option: int) -> list[WindowInfo]:
        values = self._copy_windows(option, getattr(self.quartz, "kCGNullWindowID"))
        candidates: list[tuple[WindowInfo, bool]] = []
        for item in values:
            window = self._window_info(item)
            if window is not None and window.process_id != os.getpid():
                named = bool(
                    str(
                        getattr(item, "get")(getattr(self.quartz, "kCGWindowName"))
                        or ""
                    ).strip()
                )
                candidates.append((window, named))
        named_windows = {
            (window.process_id, window.title) for window, named in candidates if named
        }
        windows = [
            window
            for window, named in candidates
            if named
            or not window.minimized
            or (window.process_id, window.title) not in named_windows
        ]
        return sorted(windows, key=lambda window: window.title.casefold())

    def _window_entry(self, handle: int) -> object | None:
        quartz = self.quartz
        number = getattr(quartz, "kCGWindowNumber")
        # A scoped query may omit the window during a fullscreen Space change.
        # Retry only the original ID, even when another window has the same title.
        for option, relative in (
            (getattr(quartz, "kCGWindowListOptionIncludingWindow"), handle),
            (
                getattr(quartz, "kCGWindowListOptionAll"),
                getattr(quartz, "kCGNullWindowID"),
            ),
        ):
            for item in self._copy_windows(option, relative):
                if int(getattr(item, "get")(number, -1)) == handle:
                    return item
        return None

    def get_window(self, handle: int) -> WindowInfo | None:
        item = self._window_entry(handle)
        return self._window_info(item) if item is not None else None

    def get_client_geometry(self, handle: int) -> WindowGeometry:
        item = self._window_entry(handle)
        if item is None:
            raise WindowNotFoundError(
                "Selected macOS game window is no longer available"
            )
        bounds = getattr(item, "get")(getattr(self.quartz, "kCGWindowBounds")) or {}
        get_bound = getattr(bounds, "get")
        geometry = WindowGeometry(
            left=round(float(get_bound("X", 0))),
            top=round(float(get_bound("Y", 0))),
            width=round(float(get_bound("Width", 0))),
            height=round(float(get_bound("Height", 0))),
        )
        if geometry.width <= 0 or geometry.height <= 0:
            raise WindowCaptureError("Selected game window has no visible capture area")
        return geometry

    def get_foreground_handle(self) -> int:
        quartz = self.quartz
        values = self._copy_windows(
            getattr(quartz, "kCGWindowListOptionOnScreenOnly")
            | getattr(quartz, "kCGWindowListExcludeDesktopElements"),
            getattr(quartz, "kCGNullWindowID"),
        )
        for item in values:
            window = self._window_info(item)
            if window is not None:
                return window.handle
        return 0

    def get_foreground_process_id(self) -> int:
        """Return the application that actually owns keyboard focus.

        Quartz window ordering is not an application-focus authority on macOS:
        a fullscreen window on another display or Space can remain first in the
        returned Z-order. NSWorkspace reports the process that receives an
        unaddressed keyboard event, which is the identity auto advance needs.
        """
        workspace = self.workspace
        if workspace is None:
            from AppKit import NSWorkspace

            workspace = NSWorkspace.sharedWorkspace()
            self.workspace = workspace
        application = getattr(workspace, "frontmostApplication")()
        if application is None:
            return 0
        return int(getattr(application, "processIdentifier")())

    @staticmethod
    def _aerospace_executable() -> str | None:
        # GUI applications need not inherit Homebrew's shell PATH.
        return shutil.which("aerospace") or shutil.which(
            "aerospace", path="/opt/homebrew/bin:/usr/local/bin"
        )

    @staticmethod
    def _run_aerospace(executable: str, *arguments: str) -> str | None:
        try:
            return subprocess.run(
                [executable, *arguments],
                capture_output=True,
                text=True,
                check=True,
                timeout=0.7,
            ).stdout
        except OSError, subprocess.SubprocessError:
            return None

    def _aerospace_workspace(self, executable: str, window: WindowInfo) -> str | None:
        output = self._run_aerospace(
            executable,
            "list-windows",
            "--all",
            "--format",
            "%{window-id}%{tab}%{app-pid}%{tab}%{workspace}",
            "--json",
        )
        try:
            entries = json.loads(output or "[]")
        except ValueError:
            return None
        if not isinstance(entries, list):
            return None
        for entry in entries:
            if (
                isinstance(entry, dict)
                and entry.get("window-id") == window.handle
                and entry.get("app-pid") == window.process_id
            ):
                workspace = entry.get("workspace")
                return workspace if isinstance(workspace, str) else None
        return None

    def _activate_application(
        self, window: WindowInfo, *, before_activate: Callable[[], object] | None = None
    ) -> bool:
        windows = [
            candidate
            for candidate in self.list_windows(include_hidden=True)
            if candidate.process_id == window.process_id
        ]
        # App activation cannot select an exact window; avoid another same-app window.
        if len(windows) != 1 or windows[0].handle != window.handle:
            return False
        try:
            from AppKit import (
                NSApplicationActivateIgnoringOtherApps,
                NSRunningApplication,
            )

            application = NSRunningApplication.runningApplicationWithProcessIdentifier_(
                window.process_id
            )
            if application is None:
                return False
            if before_activate is not None:
                before_activate()
            return bool(
                application.activateWithOptions_(NSApplicationActivateIgnoringOtherApps)
            )
        except ImportError, AttributeError, RuntimeError:
            return False

    def _window_is_on_display(
        self, window: WindowInfo, *, geometry: WindowGeometry | None = None
    ) -> bool:
        if window.minimized:
            return False
        quartz = self.quartz
        if not hasattr(quartz, "CGGetActiveDisplayList"):
            return False
        error, displays, _count = getattr(quartz, "CGGetActiveDisplayList")(
            32, None, None
        )
        if error:
            return False
        geometry = geometry or self.get_client_geometry(window.handle)
        uncovered = [
            (
                geometry.left,
                geometry.top,
                geometry.left + geometry.width,
                geometry.top + geometry.height,
            )
        ]
        for display in displays:
            bounds = getattr(quartz, "CGDisplayBounds")(display)
            left, top = bounds.origin.x, bounds.origin.y
            right, bottom = left + bounds.size.width, top + bounds.size.height
            remaining = []
            for x1, y1, x2, y2 in uncovered:
                ix1, iy1 = max(x1, left), max(y1, top)
                ix2, iy2 = min(x2, right), min(y2, bottom)
                if ix1 >= ix2 or iy1 >= iy2:
                    remaining.append((x1, y1, x2, y2))
                    continue
                remaining.extend(
                    rectangle
                    for rectangle in (
                        (x1, y1, x2, iy1),
                        (x1, iy2, x2, y2),
                        (x1, iy1, ix1, iy2),
                        (ix2, iy1, x2, iy2),
                    )
                    if rectangle[0] < rectangle[2] and rectangle[1] < rectangle[3]
                )
            uncovered = remaining
        return not uncovered

    def reveal_for_calibration(
        self,
        window: WindowInfo,
        *,
        cancel: Event | Callable[[], bool] | None = None,
    ) -> None:
        """Best-effort reveal of this exact window for an explicit calibration."""

        def current_window() -> WindowInfo:
            if capture_cancelled(cancel):
                raise CaptureError("Capture cancelled", code="cancelled")
            current = self.get_window(window.handle)
            if current is None or (
                current.process_id != window.process_id or current.title != window.title
            ):
                raise WindowNotFoundError(
                    "Selected game window changed or closed; select its window again"
                )
            return current

        revealed = self._reveal_window(window, lambda _switched: current_window())
        deadline = monotonic() + 0.8
        waiter = Event()
        while not self._window_is_on_display(current_window()):
            if not revealed or monotonic() >= deadline:
                raise WindowCaptureError(
                    "Move the entire game window onto the screen and retry calibration."
                )
            waiter.wait(0.05)

    def _reveal_window(
        self, window: WindowInfo, check_current: Callable[[bool], object]
    ) -> bool:
        check_current(False)
        revealed = False
        switched_workspace = False
        executable = self._aerospace_executable()
        if executable and (workspace := self._aerospace_workspace(executable, window)):
            check_current(False)
            if (
                self._run_aerospace(executable, "workspace", "--", workspace)
                is not None
            ):
                switched_workspace = True
                check_current(True)
                revealed = (
                    self._run_aerospace(
                        executable, "focus", "--window-id", str(window.handle)
                    )
                    is not None
                )
        if not revealed:
            check_current(switched_workspace)
            revealed = self._activate_application(
                window, before_activate=lambda: check_current(switched_workspace)
            )
        return revealed

    def reveal_for_reading(
        self, window: WindowInfo, *, cancel: Callable[[], bool]
    ) -> bool:
        """Hand off an explicit Start from this app to the exact selected window."""
        source_pid = os.getpid()

        def current_window(switched_workspace: bool) -> None:
            if cancel():
                raise CaptureError("Capture cancelled", code="cancelled")
            current = self.get_window(window.handle)
            if current is None or current.identity != window.identity:
                raise WindowNotFoundError(
                    "Selected game window changed or closed; select its window again"
                )
            foreground = self.get_foreground_process_id()
            allowed = (
                {source_pid, window.process_id} if switched_workspace else {source_pid}
            )
            if foreground not in allowed:
                raise CaptureError("Focus handoff cancelled", code="cancelled")

        try:
            return self._reveal_window(window, current_window)
        except CaptureError:
            return False
