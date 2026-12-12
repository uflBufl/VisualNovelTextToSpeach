import ctypes
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import Event, Lock
from time import monotonic
from typing import Protocol

import psutil

from vntts.native_capture import (
    CaptureError,
    NativeCaptureSession,
    NativeFrame,
    capture_cancelled,
)
from vntts.process_identity import process_fingerprint


class WindowCaptureError(RuntimeError):
    pass


class WindowCaptureUnavailableError(WindowCaptureError):
    pass


class WindowNotFoundError(WindowCaptureError):
    pass


class WindowAmbiguousError(WindowNotFoundError):
    pass


class WindowMinimizedError(WindowCaptureError):
    pass


@dataclass(frozen=True)
class WindowInfo:
    handle: int
    title: str
    process_id: int
    minimized: bool = False

    @property
    def identity(self) -> tuple[int, int, str]:
        return self.handle, self.process_id, self.title.strip().casefold()


@dataclass(frozen=True)
class WindowGeometry:
    left: int
    top: int
    width: int
    height: int

    def as_monitor(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


class Win32WindowBackend:
    def __init__(self, user32: object | None = None) -> None:
        if sys.platform != "win32" and user32 is None:
            raise WindowCaptureUnavailableError(
                "Game-window capture is available only on Windows"
            )

        from ctypes import wintypes

        self.wintypes = wintypes
        self.user32: object = user32 or getattr(ctypes, "WinDLL")(
            "user32", use_last_error=True
        )
        self.callback_type = getattr(ctypes, "WINFUNCTYPE")(
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.LPARAM,
        )
        self._configure_functions()

    @staticmethod
    def _integer(value: object) -> int:
        if isinstance(value, int | float | str | bytes | bytearray):
            return int(value)
        raise WindowCaptureError("Windows returned an invalid numeric window value")

    def _call(self, name: str, *arguments: object) -> object:
        function = getattr(self.user32, name)
        result: object = function(*arguments)
        return result

    def _configure_functions(self) -> None:
        wintypes = self.wintypes
        functions = {
            "EnumWindows": ([self.callback_type, wintypes.LPARAM], wintypes.BOOL),
            "IsWindow": ([wintypes.HWND], wintypes.BOOL),
            "IsWindowVisible": ([wintypes.HWND], wintypes.BOOL),
            "IsIconic": ([wintypes.HWND], wintypes.BOOL),
            "GetWindowTextLengthW": ([wintypes.HWND], ctypes.c_int),
            "GetWindowTextW": (
                [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int],
                ctypes.c_int,
            ),
            "GetWindowThreadProcessId": (
                [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)],
                wintypes.DWORD,
            ),
            "GetClientRect": (
                [wintypes.HWND, ctypes.POINTER(wintypes.RECT)],
                wintypes.BOOL,
            ),
            "ClientToScreen": (
                [wintypes.HWND, ctypes.POINTER(wintypes.POINT)],
                wintypes.BOOL,
            ),
            "GetForegroundWindow": ([], wintypes.HWND),
        }
        for name, (argument_types, result_type) in functions.items():
            function: object = getattr(self.user32, name)
            setattr(function, "argtypes", argument_types)
            setattr(function, "restype", result_type)

    def list_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []

        def collect(handle: object, _parameter: object) -> bool:
            window = self.get_window(handle)
            if window is not None and window.process_id != os.getpid():
                windows.append(window)
            return True

        callback = self.callback_type(collect)
        if not self._call("EnumWindows", callback, 0):
            raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
        return sorted(windows, key=lambda window: window.title.casefold())

    def get_window(self, handle: object) -> WindowInfo | None:
        if not self._call("IsWindow", handle):
            return None
        if not self._call("IsWindowVisible", handle):
            return None
        title_length = self._integer(self._call("GetWindowTextLengthW", handle))
        if title_length <= 0:
            return None
        title_buffer = ctypes.create_unicode_buffer(title_length + 1)
        if (
            self._integer(
                self._call("GetWindowTextW", handle, title_buffer, len(title_buffer))
            )
            <= 0
        ):
            return None
        title = title_buffer.value.strip()
        if not title:
            return None
        process_id = self.wintypes.DWORD()
        self._call("GetWindowThreadProcessId", handle, ctypes.byref(process_id))
        handle_value = getattr(handle, "value", handle)
        return WindowInfo(
            handle=self._integer(handle_value),
            title=title,
            process_id=process_id.value,
            minimized=bool(self._call("IsIconic", handle)),
        )

    def get_client_geometry(self, handle: int) -> WindowGeometry:
        rectangle = self.wintypes.RECT()
        if not self._call("GetClientRect", handle, ctypes.byref(rectangle)):
            raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())

        top_left = self.wintypes.POINT(rectangle.left, rectangle.top)
        bottom_right = self.wintypes.POINT(rectangle.right, rectangle.bottom)
        if not self._call("ClientToScreen", handle, ctypes.byref(top_left)):
            raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())
        if not self._call("ClientToScreen", handle, ctypes.byref(bottom_right)):
            raise getattr(ctypes, "WinError")(getattr(ctypes, "get_last_error")())

        width = bottom_right.x - top_left.x
        height = bottom_right.y - top_left.y
        if width <= 0 or height <= 0:
            raise WindowCaptureError("Selected game window has no visible client area")
        return WindowGeometry(top_left.x, top_left.y, width, height)

    def get_foreground_handle(self) -> int:
        handle = self._call("GetForegroundWindow")
        handle_value = getattr(handle, "value", handle)
        return self._integer(handle_value or 0)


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
            raise WindowCaptureError(
                "macOS did not return window information; allow Screen Recording "
                "access in System Settings"
            )
        return windows

    def list_windows(self) -> list[WindowInfo]:
        quartz = self.quartz
        return self._list_windows(
            getattr(quartz, "kCGWindowListOptionOnScreenOnly")
            | getattr(quartz, "kCGWindowListExcludeDesktopElements")
        )

    def list_calibration_windows(self) -> list[WindowInfo]:
        return self._list_windows(getattr(self.quartz, "kCGWindowListOptionAll"))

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

    def get_window(self, handle: int) -> WindowInfo | None:
        quartz = self.quartz
        # Relative-window lists can omit the same window during fullscreen Space changes.
        values = self._copy_windows(
            getattr(quartz, "kCGWindowListOptionAll"),
            getattr(quartz, "kCGNullWindowID"),
        )
        for item in values:
            if int(getattr(item, "get")(getattr(quartz, "kCGWindowNumber"), -1)) == int(
                handle
            ):
                return self._window_info(item)
        return None

    def get_client_geometry(self, handle: int) -> WindowGeometry:
        quartz = self.quartz
        values = self._copy_windows(
            getattr(quartz, "kCGWindowListOptionAll"),
            getattr(quartz, "kCGNullWindowID"),
        )
        for item in values:
            if int(getattr(item, "get")(getattr(quartz, "kCGWindowNumber"), -1)) != int(
                handle
            ):
                continue
            bounds = getattr(item, "get")(getattr(quartz, "kCGWindowBounds")) or {}
            get_bound = getattr(bounds, "get")
            geometry = WindowGeometry(
                left=round(float(get_bound("X", 0))),
                top=round(float(get_bound("Y", 0))),
                width=round(float(get_bound("Width", 0))),
                height=round(float(get_bound("Height", 0))),
            )
            if geometry.width <= 0 or geometry.height <= 0:
                raise WindowCaptureError(
                    "Selected game window has no visible capture area"
                )
            return geometry
        raise WindowNotFoundError("Selected macOS game window is no longer available")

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
            for candidate in self.list_calibration_windows()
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


class LinuxX11WindowBackend:
    def __init__(
        self,
        display: object | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        environment = os.environ if environment is None else environment
        if display is None and sys.platform != "linux":
            raise WindowCaptureUnavailableError(
                "X11 game-window capture is available only on Linux"
            )
        if display is None and not environment.get("DISPLAY"):
            raise WindowCaptureUnavailableError(
                "X11 capture requires an interactive session with DISPLAY set"
            )
        if display is None:
            try:
                from Xlib.display import Display
            except ImportError as error:
                raise WindowCaptureUnavailableError(
                    "X11 game-window capture requires python-xlib"
                ) from error
            try:
                display = Display()
            except Exception as error:
                raise WindowCaptureUnavailableError(
                    f"Unable to connect to the X11 display: {error}"
                ) from error
        if display is None:
            raise WindowCaptureUnavailableError("Unable to connect to the X11 display")
        self.display = display
        self.root = getattr(display, "screen")().root
        self._atoms: dict[str, object] = {}

    def _atom(self, name: str) -> object:
        if name not in self._atoms:
            self._atoms[name] = getattr(self.display, "intern_atom")(name)
        return self._atoms[name]

    def _property(
        self, window: object, name: str, property_type: object = 0
    ) -> Sequence[object] | bytes | None:
        try:
            value = getattr(window, "get_full_property")(
                self._atom(name), property_type
            )
        except Exception:
            return None
        value = None if value is None else getattr(value, "value")
        if isinstance(value, bytes) or isinstance(value, Sequence):
            return value
        return None

    @staticmethod
    def _integer(value: object) -> int:
        if isinstance(value, int | float | str | bytes | bytearray):
            return int(value)
        raise WindowCaptureError("X11 returned an invalid numeric window property")

    def _client_ids(self) -> list[int]:
        values = self._property(self.root, "_NET_CLIENT_LIST_STACKING")
        if values is None:
            values = self._property(self.root, "_NET_CLIENT_LIST")
        if values is not None:
            return [self._integer(value) for value in values]
        try:
            return [
                self._integer(getattr(window, "id"))
                for window in getattr(self.root, "query_tree")().children
            ]
        except Exception as error:
            raise WindowCaptureError(
                f"Unable to enumerate X11 windows: {error}"
            ) from error

    def _title(self, window: object) -> str:
        value = self._property(
            window,
            "_NET_WM_NAME",
            self._atom("UTF8_STRING"),
        )
        if value is not None:
            if isinstance(value, bytes):
                return value.decode("utf-8", errors="replace").strip()
            return (
                bytes(self._integer(item) for item in value)
                .decode("utf-8", errors="replace")
                .strip()
            )
        try:
            return (getattr(window, "get_wm_name")() or "").strip()
        except Exception:
            return ""

    def _window_info(self, handle: int) -> WindowInfo | None:
        try:
            window = getattr(self.display, "create_resource_object")(
                "window", int(handle)
            )
            title = self._title(window)
            attributes = getattr(window, "get_attributes")()
        except Exception:
            return None
        if not title:
            return None
        process_ids = self._property(window, "_NET_WM_PID")
        process_id = (
            self._integer(process_ids[0])
            if process_ids is not None and len(process_ids)
            else 0
        )
        states = self._property(window, "_NET_WM_STATE")
        hidden = self._atom("_NET_WM_STATE_HIDDEN")
        minimized = attributes.map_state != 2 or (
            states is not None and hidden in states
        )
        return WindowInfo(int(handle), title, process_id, minimized)

    def list_windows(self) -> list[WindowInfo]:
        windows: list[WindowInfo] = []
        for handle in self._client_ids():
            window = self._window_info(handle)
            if window is not None and window.process_id != os.getpid():
                windows.append(window)
        return sorted(windows, key=lambda window: window.title.casefold())

    def get_window(self, handle: int) -> WindowInfo | None:
        return self._window_info(handle)

    def get_client_geometry(self, handle: int) -> WindowGeometry:
        try:
            window = getattr(self.display, "create_resource_object")(
                "window", int(handle)
            )
            geometry = getattr(window, "get_geometry")()
            translated = getattr(self.root, "translate_coords")(window, 0, 0)
        except Exception as error:
            raise WindowNotFoundError(
                "Selected X11 game window is no longer available"
            ) from error
        if geometry.width <= 0 or geometry.height <= 0:
            raise WindowCaptureError("Selected game window has no visible client area")
        return WindowGeometry(
            int(translated.x),
            int(translated.y),
            int(geometry.width),
            int(geometry.height),
        )

    def get_foreground_handle(self) -> int:
        values = self._property(self.root, "_NET_ACTIVE_WINDOW")
        return self._integer(values[0]) if values is not None and len(values) else 0


class WaylandWindowBackend:
    message = (
        "Capture is unavailable in native Wayland sessions. Log out and select "
        "an X11 desktop session before starting the application. Wayland blocks "
        "the global window enumeration, screen capture, and hotkeys this app needs."
    )

    def list_windows(self) -> list[WindowInfo]:
        raise WindowCaptureUnavailableError(self.message)

    def get_window(self, _handle: int) -> WindowInfo | None:
        raise WindowCaptureUnavailableError(self.message)

    def get_client_geometry(self, _handle: int) -> WindowGeometry:
        raise WindowCaptureUnavailableError(self.message)

    def get_foreground_handle(self) -> int:
        raise WindowCaptureUnavailableError(self.message)


def is_native_wayland_session(
    *, platform: str | None = None, environment: Mapping[str, str] | None = None
) -> bool:
    platform = sys.platform if platform is None else platform
    environment = os.environ if environment is None else environment
    if not platform.startswith("linux"):
        return False
    session_type = environment.get("XDG_SESSION_TYPE", "").strip().casefold()
    return session_type == "wayland" or (
        bool(environment.get("WAYLAND_DISPLAY")) and session_type != "x11"
    )


def ensure_screen_capture_supported(
    *, platform: str | None = None, environment: Mapping[str, str] | None = None
) -> None:
    if is_native_wayland_session(platform=platform, environment=environment):
        raise WindowCaptureUnavailableError(WaylandWindowBackend.message)


class _WindowBackend(Protocol):
    def list_windows(self) -> list[WindowInfo]: ...

    def get_window(self, handle: int) -> WindowInfo | None: ...

    def get_client_geometry(self, handle: int) -> WindowGeometry: ...

    def get_foreground_handle(self) -> int: ...


def create_window_backend(
    *, platform: str | None = None, environment: Mapping[str, str] | None = None
) -> _WindowBackend:
    platform = sys.platform if platform is None else platform
    environment = os.environ if environment is None else environment
    if platform == "win32":
        return Win32WindowBackend()
    if platform == "darwin":
        return MacOSWindowBackend()
    if platform.startswith("linux"):
        if is_native_wayland_session(platform=platform, environment=environment):
            return WaylandWindowBackend()
        return LinuxX11WindowBackend(environment=environment)
    raise WindowCaptureUnavailableError(
        f"Game-window capture is unsupported on platform {platform!r}"
    )


class DisplayCaptureTarget:
    """Own one lazily opened native source; close can interrupt an active request."""

    def __init__(self) -> None:
        self._capture_lock = Lock()
        self._source_lock = Lock()
        self._source: NativeCaptureSession | None = None
        self._source_target: dict[str, object] | None = None
        self._capture_cancelled = Event()
        self.clock_offset = 0.0
        self.clock_uncertainty = 0.0

    def _native_target(self) -> dict[str, object]:
        return {"kind": "display", "display_id": 0}

    def capture_native(
        self,
        *,
        cancel: Event | Callable[[], bool] | None = None,
        keep_open: bool = True,
    ) -> NativeFrame:
        with self._source_lock:
            cancelled = self._capture_cancelled

        def interrupted() -> bool:
            return cancelled.is_set() or capture_cancelled(cancel)

        with self._capture_lock:
            try:
                if interrupted():
                    raise CaptureError("Capture cancelled", code="cancelled")
                ensure_screen_capture_supported()
                target = self._native_target()
                with self._source_lock:
                    source = self._source
                if source is not None and target != self._source_target:
                    source.close()
                    source = None
                release_after_frame = source is None and not keep_open
                if source is None:
                    source = NativeCaptureSession(target, cancel=interrupted)
                    with self._source_lock:
                        if interrupted():
                            source.close()
                            raise CaptureError("Capture cancelled", code="cancelled")
                        self._source = source
                        self._source_target = target
                frame = source.capture(cancel=interrupted)
                self.clock_offset = source.clock_offset
                self.clock_uncertainty = source.clock_uncertainty
                if release_after_frame:
                    with self._source_lock:
                        source, self._source = self._source, None
                        self._source_target = None
                    if source is not None:
                        source.close()
                return frame
            except BaseException:
                with self._source_lock:
                    current = cancelled is self._capture_cancelled
                if current:
                    self.close()
                raise

    def close(self) -> None:
        with self._source_lock:
            self._capture_cancelled.set()
            self._capture_cancelled = Event()
            source, self._source = self._source, None
            self._source_target = None
        if source is not None:
            source.close()

    def get_geometry(self) -> WindowGeometry | None:
        return None

    def is_focused(self) -> bool:
        return False


class WindowCaptureTarget(DisplayCaptureTarget):
    def __init__(
        self, window_title: str | None, backend: _WindowBackend | None = None
    ) -> None:
        super().__init__()
        self._process_identity: tuple[int, dict[str, str]] | None = None
        self.window_title = (window_title or "").strip()
        self._backend = backend
        self._handle: int | None = None
        self.last_window: WindowInfo | None = None
        self._selected_window: WindowInfo | None = None

    @property
    def selected_window(self) -> WindowInfo | None:
        return self._selected_window

    def bind_window(self, window: WindowInfo) -> None:
        if window.title.strip().casefold() != self.window_title.casefold():
            raise ValueError("Selected window does not match the configured title")
        previous = self.last_window
        if previous is not None and (previous.handle, previous.process_id) != (
            window.handle,
            window.process_id,
        ):
            self.close()
            self._process_identity = None
        self._bind_resolved_window(window)

    def _bind_resolved_window(self, window: WindowInfo) -> None:
        self._selected_window = window
        self._handle = window.handle
        self.last_window = window

    @property
    def backend(self) -> _WindowBackend:
        if self._backend is None:
            self._backend = create_window_backend()
        return self._backend

    def list_windows(self) -> list[WindowInfo]:
        return self.backend.list_windows()

    def prepare_calibration(
        self, *, cancel: Event | Callable[[], bool] | None = None
    ) -> None:
        reveal = getattr(type(self.backend), "reveal_for_calibration", None)
        if reveal is None:
            return
        with self._source_lock:
            cancelled = self._capture_cancelled

        def interrupted() -> bool:
            return cancelled.is_set() or capture_cancelled(cancel)

        if interrupted():
            raise CaptureError("Capture cancelled", code="cancelled")
        unbound = self._selected_window is None and self.last_window is None
        exact = []
        if unbound:
            exact = [
                item
                for item in self.list_windows()
                if item.title.strip().casefold() == self.window_title.casefold()
            ]
            list_all = getattr(type(self.backend), "list_calibration_windows", None)
            if not exact and list_all is not None:
                exact = [
                    item
                    for item in list_all(self.backend)
                    if item.title.strip().casefold() == self.window_title.casefold()
                ]
        window = (
            self._unique_window(exact)
            if exact
            else self._resolve_window(update_selection=not unbound)
        )
        if (
            self._selected_window is None
            and window.title.strip().casefold() != self.window_title.casefold()
        ):
            return
        self._check_process_identity(window)
        self._bind_resolved_window(window)

        def reveal_cancelled() -> bool:
            if interrupted():
                return True
            if self._selected_window is not window:
                raise WindowNotFoundError(
                    "Selected game window changed during calibration"
                )
            self._check_process_identity(window)
            return False

        reveal(self.backend, window, cancel=reveal_cancelled)
        if interrupted():
            raise CaptureError("Capture cancelled", code="cancelled")
        self._check_process_identity(self._resolve_window())

    def reveal_for_reading(self, *, cancel: Callable[[], bool] | None = None) -> bool:
        reveal = getattr(type(self.backend), "reveal_for_reading", None)
        window = self._selected_window or self.last_window
        if (
            reveal is None
            or window is None
            or window.title.strip().casefold() != self.window_title.casefold()
        ):
            return False
        with self._source_lock:
            cancelled = self._capture_cancelled

        def interrupted() -> bool:
            if (
                cancelled.is_set()
                or (cancel is not None and cancel())
                or (self._selected_window or self.last_window) != window
            ):
                return True
            self._check_process_identity(window)
            return False

        return bool(reveal(self.backend, window, cancel=interrupted))

    def _visible_window(self) -> WindowInfo:
        window = self._resolve_window()
        if window.minimized:
            raise WindowMinimizedError(
                f"Selected game window {window.title!r} is minimized"
            )
        return window

    def calibration_geometry(self) -> WindowGeometry | None:
        if not isinstance(self.backend, MacOSWindowBackend):
            return None
        window = self._visible_window()
        self._check_process_identity(window)
        geometry = self.backend.get_client_geometry(window.handle)
        if not self.backend._window_is_on_display(window, geometry=geometry):
            raise WindowCaptureError(
                "Move the entire game window onto the screen and retry calibration."
            )
        return geometry

    def get_geometry(self) -> WindowGeometry:
        return self.backend.get_client_geometry(self._visible_window().handle)

    def retry_geometry(self) -> WindowGeometry:
        """On an explicit retry, allow a unique exact title to acquire a new owner."""
        previous_window = self._selected_window or self.last_window
        if previous_window is not None:
            try:
                window = self._visible_window()
                if self._process_identity is not None:
                    self._check_process_identity(window)
                return self.backend.get_client_geometry(window.handle)
            except WindowAmbiguousError:
                raise
            except WindowNotFoundError:
                pass

        title = (
            previous_window.title if previous_window is not None else self.window_title
        )
        matches = [
            window
            for window in self.list_windows()
            if window.title.strip().casefold() == title.strip().casefold()
        ]
        replacement = self._unique_window(matches)
        if replacement.minimized:
            raise WindowMinimizedError(
                f"Selected game window {replacement.title!r} is minimized"
            )
        geometry = self.backend.get_client_geometry(replacement.handle)
        self.close()
        self._process_identity = None
        self._bind_resolved_window(replacement)
        return geometry

    def _native_target(self) -> dict[str, object]:
        window = self._visible_window()
        self._check_process_identity(window)
        return {"kind": "window", "window_id": window.handle, "pid": window.process_id}

    def _check_process_identity(self, window: WindowInfo) -> None:
        try:
            identity = (
                window.process_id,
                process_fingerprint(psutil.Process(window.process_id)),
            )
        except psutil.Error as error:
            raise WindowNotFoundError("Selected game process is unavailable") from error
        if self._process_identity is not None and identity != self._process_identity:
            raise WindowNotFoundError(
                "Selected game process changed; select its window again"
            )
        self._process_identity = identity

    def is_focused(self) -> bool:
        window = self._resolve_window()
        process_probe = getattr(
            type(self.backend),
            "get_foreground_process_id",
            None,
        )
        if process_probe is not None:
            return int(process_probe(self.backend)) == int(window.process_id)
        return int(self.backend.get_foreground_handle()) == int(window.handle)

    def input_focus_snapshot(self) -> dict[str, object]:
        window = self._resolve_window(update_selection=False)
        snapshot: dict[str, object] = {
            "selected_window_id": int(window.handle),
            "selected_pid": int(window.process_id),
        }
        process_probe = getattr(type(self.backend), "get_foreground_process_id", None)
        if process_probe is not None:
            foreground_pid = int(process_probe(self.backend))
            if foreground_pid > 0:
                snapshot["foreground_pid"] = foreground_pid
            snapshot["focused"] = (
                foreground_pid > 0 and foreground_pid == window.process_id
            )
        else:
            foreground_handle = int(self.backend.get_foreground_handle())
            if foreground_handle > 0:
                snapshot["foreground_window_id"] = foreground_handle
                foreground = self.backend.get_window(foreground_handle)
                if foreground is not None and foreground.process_id > 0:
                    snapshot["foreground_pid"] = int(foreground.process_id)
            snapshot["focused"] = (
                foreground_handle > 0 and foreground_handle == window.handle
            )
        return snapshot

    def _resolve_window(self, *, update_selection: bool = True) -> WindowInfo:
        if not self.window_title:
            raise WindowNotFoundError("Select a game window on Reading")

        selected = self._selected_window
        if selected is not None:
            window = self.backend.get_window(selected.handle)
            if window is None or window.identity != selected.identity:
                raise WindowNotFoundError(
                    "Selected game window changed or closed; select its window again"
                )
            if update_selection:
                self.last_window = window
            return window

        if self._handle is not None:
            window = self.backend.get_window(self._handle)
            if (
                window is not None
                and self._title_matches(window.title)
                and (
                    self.last_window is None
                    or window.process_id == self.last_window.process_id
                )
            ):
                if update_selection:
                    self.last_window = window
                return window
            if update_selection:
                self._handle = None

        windows = [
            item
            for item in self.backend.list_windows()
            if self._title_matches(item.title)
        ]
        if self.last_window is not None:
            windows = [
                item
                for item in windows
                if item.process_id == self.last_window.process_id
            ]
        exact = [
            item
            for item in windows
            if item.title.casefold() == self.window_title.casefold()
        ]
        window = self._unique_window(exact or windows)
        if update_selection:
            self._handle = window.handle
            self.last_window = window
        return window

    def _unique_window(self, candidates: list[WindowInfo]) -> WindowInfo:
        if not candidates:
            raise WindowNotFoundError(
                f"Game window {self.window_title!r} is unavailable; select it again"
            )
        if len(candidates) > 1:
            raise WindowAmbiguousError(
                f"Multiple game windows match {self.window_title!r}. Capture is unavailable."
            )
        return candidates[0]

    def _title_matches(self, title: str) -> bool:
        expected = self.window_title.casefold()
        actual = title.casefold()
        return expected == actual or expected in actual


def list_windows(backend: _WindowBackend | None = None) -> list[WindowInfo]:
    backend = backend or create_window_backend()
    return backend.list_windows()


def enable_windows_dpi_awareness(user32: object | None = None) -> bool:
    if sys.platform != "win32" and user32 is None:
        return False
    user32 = user32 or getattr(ctypes, "WinDLL")("user32", use_last_error=True)
    try:
        set_awareness = getattr(user32, "SetProcessDpiAwarenessContext")
    except AttributeError:
        try:
            return bool(getattr(user32, "SetProcessDPIAware")())
        except AttributeError:
            return False

    set_awareness.argtypes = [ctypes.c_void_p]
    set_awareness.restype = ctypes.c_bool
    per_monitor_v2 = ctypes.c_void_p(-4)
    return bool(set_awareness(per_monitor_v2))
