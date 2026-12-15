"""X11 window enumeration and session support checks."""

import os
import sys
from collections.abc import Mapping, Sequence

from vntts.capture.window import (
    WindowCaptureError,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowNotFoundError,
)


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
