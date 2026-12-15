"""Window enumeration and DPI handling on Windows."""

import ctypes
import os
import sys

from vntts.capture.window import (
    WindowCaptureError,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
)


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
