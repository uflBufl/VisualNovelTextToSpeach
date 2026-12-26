"""Click text from a native frame only while its game window can receive it."""

import ctypes
import logging
import sys
from collections.abc import Callable
from ctypes import wintypes
from dataclasses import dataclass, replace
from typing import Any

from vntts.capture.backends.macos import MacOSWindowBackend
from vntts.capture.backends.windows import Win32WindowBackend
from vntts.capture.provenance import CaptureProvenance
from vntts.capture.targets import WindowCaptureTarget
from vntts.capture.window import WindowCaptureError, WindowGeometry, WindowInfo

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClickContinueResult:
    """Outcome of one dispatch attempt, including whether a fresh frame may retry."""

    dispatched: bool
    reason: str = ""
    retryable: bool = False

    def __bool__(self) -> bool:
        return self.dispatched


def click_continue(
    target: WindowCaptureTarget,
    provenance: CaptureProvenance,
    point: tuple[float, float],
    *,
    content_size: tuple[int, int] | None = None,
    refusal: Callable[[], str | None] | None = None,
) -> ClickContinueResult:
    """Send one left click at a normalized point in the frame's canonical content."""
    if sys.platform not in ("darwin", "win32"):
        return ClickContinueResult(False, "click-platform-unsupported")
    window = target.selected_window or target.last_window
    if window is None or window.handle <= 0 or window.process_id <= 0:
        return ClickContinueResult(False, "click-window-unselected")
    if not provenance.success:
        return ClickContinueResult(False, "click-capture-failed")
    if provenance.scope != "selected_window":
        return ClickContinueResult(False, "click-capture-scope-mismatch")
    if provenance.coordinate_space != "canonical_content_pixels_v1":
        return ClickContinueResult(False, "click-capture-coordinate-space-mismatch")
    if (
        provenance.window_id != window.handle
        or provenance.owner_pid != window.process_id
    ):
        return ClickContinueResult(False, "click-capture-window-mismatch")
    if not all(0 <= coordinate < 1 for coordinate in point):
        return ClickContinueResult(False, "click-point-invalid")

    try:
        backend = target.backend
    except Exception:
        _LOG.debug("Continue click backend unavailable", exc_info=True)
        return ClickContinueResult(False, "click-backend-unavailable")
    native_backend: MacOSWindowBackend | Win32WindowBackend
    if sys.platform == "darwin" and isinstance(backend, MacOSWindowBackend):
        native_backend = backend
        mechanism = "macos_screencapturekit"
    elif sys.platform == "win32" and isinstance(backend, Win32WindowBackend):
        native_backend = backend
        mechanism = "windows_graphics_capture"
    else:
        return ClickContinueResult(False, "click-backend-unsupported")
    if provenance.mechanism != mechanism:
        return ClickContinueResult(False, "click-capture-mechanism-mismatch")

    bounds = provenance.window_bounds
    if bounds is None:
        return ClickContinueResult(False, "click-capture-bounds-missing")
    try:
        geometry = WindowGeometry(**bounds)
        if geometry.width <= 0 or geometry.height <= 0:
            return ClickContinueResult(False, "click-capture-bounds-invalid")
    except TypeError:
        return ClickContinueResult(False, "click-capture-bounds-invalid")

    macos = mechanism == "macos_screencapturekit"
    try:
        current = native_backend.get_window(window.handle)
    except Exception as error:
        _LOG.debug("Continue click window lookup failed", exc_info=True)
        return ClickContinueResult(
            False,
            "click-window-query-failed",
            retryable=macos and isinstance(error, (WindowCaptureError, OSError)),
        )
    if current is None:
        return ClickContinueResult(False, "click-window-missing", retryable=macos)
    if current.minimized:
        return ClickContinueResult(False, "click-window-minimized")
    if current.identity != window.identity:
        return ClickContinueResult(False, "click-window-identity-changed")
    try:
        target._check_process_identity(current)
    except Exception:
        _LOG.debug("Continue click process identity check failed", exc_info=True)
        return ClickContinueResult(False, "click-process-identity-unverified")

    try:
        if isinstance(native_backend, Win32WindowBackend):
            return _click_windows(
                native_backend, current, geometry, point, content_size, refusal
            )
        return _click_macos(native_backend, current, geometry, point, refusal)
    except Exception:
        _LOG.debug("Continue click failed", exc_info=True)
        return ClickContinueResult(False, "click-native-error")


def _click_macos(
    backend: MacOSWindowBackend,
    window: WindowInfo,
    geometry: WindowGeometry,
    point: tuple[float, float],
    input_refusal: Callable[[], str | None] | None,
) -> ClickContinueResult:
    from ApplicationServices import AXIsProcessTrusted

    quartz: Any = backend.quartz
    button = quartz.kCGMouseButtonLeft
    if not AXIsProcessTrusted():
        return ClickContinueResult(False, "click-accessibility-denied")
    if quartz.CGEventSourceButtonState(
        quartz.kCGEventSourceStateCombinedSessionState, button
    ):
        return ClickContinueResult(False, "click-button-held", retryable=True)

    # ScreenCaptureKit uses pixels, while Quartz bounds and events use desktop points.
    location = (
        geometry.left + point[0] * geometry.width,
        geometry.top + point[1] * geometry.height,
    )
    error, _displays, count = quartz.CGGetDisplaysWithPoint(location, 1, None, None)
    if error:
        return ClickContinueResult(False, "click-display-query-failed", retryable=True)
    if not count:
        # A display can disappear briefly during a desktop transition.
        # No event was posted. The reader may verify a new frame once.
        return ClickContinueResult(False, "click-point-off-display", retryable=True)
    move, down, up = (
        quartz.CGEventCreateMouseEvent(None, event_type, location, button)
        for event_type in (
            quartz.kCGEventMouseMoved,
            quartz.kCGEventLeftMouseDown,
            quartz.kCGEventLeftMouseUp,
        )
    )
    if move is None or down is None or up is None:
        return ClickContinueResult(False, "click-event-creation-failed", retryable=True)
    quartz.CGEventSetIntegerValueField(down, quartz.kCGMouseEventClickState, 1)
    quartz.CGEventSetIntegerValueField(up, quartz.kCGMouseEventClickState, 1)
    refusal = _macos_hit_refusal(backend, window, geometry, location)
    if refusal is not None:
        return refusal
    if input_refusal is not None and (reason := input_refusal()):
        return ClickContinueResult(False, reason)
    tap = quartz.kCGHIDEventTap
    # Games can use pointer motion to update which control receives the click.
    try:
        quartz.CGEventPost(tap, move)
    except Exception:
        _LOG.debug("Continue click hover failed", exc_info=True)
        return ClickContinueResult(False, "click-hover-failed", retryable=True)
    refusal = _macos_hit_refusal(backend, window, geometry, location)
    if refusal is not None:
        return replace(refusal, reason=f"{refusal.reason}-after-hover")
    if quartz.CGEventSourceButtonState(
        quartz.kCGEventSourceStateCombinedSessionState, button
    ):
        return ClickContinueResult(
            False, "click-button-held-after-hover", retryable=True
        )

    if input_refusal is not None and (reason := input_refusal()):
        return ClickContinueResult(False, reason)
    # A post can fail after submitting an event. Release the button but do not retry.
    posting = "mouse-down"
    try:
        try:
            quartz.CGEventPost(tap, down)
            posting = "mouse-up"
        finally:
            quartz.CGEventPost(tap, up)
    except Exception:
        _LOG.debug("Continue click button dispatch failed", exc_info=True)
        return ClickContinueResult(False, f"click-{posting}-uncertain")
    return ClickContinueResult(True, "dispatched")


def _macos_focus_refusal(
    backend: MacOSWindowBackend, process_id: int
) -> ClickContinueResult | None:
    try:
        foreground_pid = backend.get_foreground_process_id()
    except Exception as error:
        _LOG.debug("Continue click foreground lookup failed", exc_info=True)
        return ClickContinueResult(
            False,
            "click-focus-query-failed",
            retryable=isinstance(error, OSError),
        )
    if foreground_pid <= 0:
        return ClickContinueResult(False, "click-focus-unavailable", retryable=True)
    if foreground_pid != process_id:
        return ClickContinueResult(False, "click-window-unfocused")
    return None


def _macos_hit_refusal(
    backend: MacOSWindowBackend,
    window: WindowInfo,
    geometry: WindowGeometry,
    location: tuple[float, float],
) -> ClickContinueResult | None:
    refusal = _macos_focus_refusal(backend, window.process_id)
    if refusal is not None:
        return refusal
    quartz: Any = backend.quartz
    try:
        rows = quartz.CGWindowListCopyWindowInfo(
            quartz.kCGWindowListOptionOnScreenOnly, quartz.kCGNullWindowID
        )
    except Exception as error:
        _LOG.debug("Continue click on-screen window lookup failed", exc_info=True)
        return ClickContinueResult(
            False,
            "click-window-list-query-failed",
            retryable=isinstance(error, OSError),
        )
    if rows is None:
        return ClickContinueResult(
            False, "click-window-list-unavailable", retryable=True
        )

    x, y = location
    # Quartz orders on-screen windows front to back, including non-game overlays.
    occluders = []
    selected = False
    matching_bounds = 0
    expected_bounds = (geometry.left, geometry.top, geometry.width, geometry.height)
    for row in rows:
        bounds = row[quartz.kCGWindowBounds]
        left, top, width, height = (
            float(bounds[key]) for key in ("X", "Y", "Width", "Height")
        )
        hits = left <= x < left + width and top <= y < top + height
        owner_pid = row.get(quartz.kCGWindowOwnerPID)
        actual_bounds = (left, top, width, height)
        if owner_pid == window.process_id and actual_bounds == expected_bounds:
            matching_bounds += 1
        if row.get(quartz.kCGWindowNumber) != window.handle:
            if hits and not selected:
                occluders.append((row, actual_bounds))
            continue
        if owner_pid != window.process_id:
            return ClickContinueResult(False, "click-hit-window-identity-changed")
        actual = WindowGeometry(round(left), round(top), round(width), round(height))
        if actual != geometry:
            return ClickContinueResult(False, "click-window-geometry-changed")
        if not hits:
            return ClickContinueResult(False, "click-point-outside-window")
        if not occluders:
            return None
        selected = True
    if not selected:
        return ClickContinueResult(False, "click-window-not-onscreen")
    try:
        if (
            matching_bounds == 1
            and _macos_fullscreen_system_layers(
                quartz, occluders, window.process_id, location
            )
            and _macos_accessibility_hit(window, geometry, location)
        ):
            return _macos_focus_refusal(backend, window.process_id)
    except Exception:
        _LOG.debug(
            "Continue click could not verify the accessibility hit", exc_info=True
        )
    return ClickContinueResult(False, "click-window-occluded")


def _macos_fullscreen_system_layers(
    quartz: Any,
    occluders: list[tuple[Any, tuple[float, float, float, float]]],
    process_id: int,
    location: tuple[float, float],
) -> bool:
    # Full-display surfaces just below the main menu can cover the Quartz
    # window list while passing input through. Keep every other overlap blocked.
    dock = quartz.CGWindowLevelForKey(quartz.kCGDockWindowLevelKey)
    menu = quartz.CGWindowLevelForKey(quartz.kCGMainMenuWindowLevelKey)
    for row, _bounds in occluders:
        owner = row.get(quartz.kCGWindowOwnerPID, 0)
        if (
            owner <= 0
            or owner == process_id
            or not (dock < row.get(quartz.kCGWindowLayer, dock) < menu)
        ):
            return False
    error, displays, count = quartz.CGGetDisplaysWithPoint(location, 2, None, None)
    if error or count != 1 or not displays:
        return False
    bounds = quartz.CGDisplayBounds(displays[0])
    display = (bounds.origin.x, bounds.origin.y, bounds.size.width, bounds.size.height)
    return all(bounds == display for _row, bounds in occluders)


def _macos_accessibility_hit(
    window: WindowInfo, geometry: WindowGeometry, location: tuple[float, float]
) -> bool:
    import ApplicationServices as ax

    system = ax.AXUIElementCreateSystemWide()
    if system is None:
        return False
    error, hit = ax.AXUIElementCopyElementAtPosition(system, *location, None)
    owner = (ax.kAXErrorSuccess, window.process_id)
    if error or hit is None or ax.AXUIElementGetPid(hit, None) != owner:
        return False

    error, target = ax.AXUIElementCopyAttributeValue(hit, ax.kAXWindowAttribute, None)
    if error or target is None or ax.AXUIElementGetPid(target, None) != owner:
        return False

    def attribute(name: str) -> object:
        error, value = ax.AXUIElementCopyAttributeValue(target, name, None)
        return None if error else value

    if (
        attribute(ax.kAXRoleAttribute) != ax.kAXWindowRole
        or attribute(ax.kAXSubroleAttribute) != ax.kAXStandardWindowSubrole
        or attribute(ax.kAXMainAttribute) is not True
    ):
        return False
    # A missing AX window number is safe only with the unique Quartz match
    # already established by the caller.
    number = ax.AXUIElementCopyAttributeValue(target, "AXWindowNumber", None)
    if number not in (
        (ax.kAXErrorSuccess, window.handle),
        (ax.kAXErrorAttributeUnsupported, None),
        (ax.kAXErrorNoValue, None),
    ):
        return False

    position = attribute(ax.kAXPositionAttribute)
    size = attribute(ax.kAXSizeAttribute)
    if position is None or size is None:
        return False
    point_ok, point = ax.AXValueGetValue(position, ax.kAXValueCGPointType, None)
    size_ok, extent = ax.AXValueGetValue(size, ax.kAXValueCGSizeType, None)
    return (
        point_ok
        and size_ok
        and (point.x, point.y, extent.width, extent.height)
        == (geometry.left, geometry.top, geometry.width, geometry.height)
    )


def _click_windows(
    backend: Win32WindowBackend,
    window: WindowInfo,
    geometry: WindowGeometry,
    point: tuple[float, float],
    content_size: tuple[int, int] | None,
    input_refusal: Callable[[], str | None] | None,
) -> ClickContinueResult:
    handle = window.handle
    dwm = getattr(ctypes, "WinDLL")("dwmapi", use_last_error=True)
    get_bounds = dwm.DwmGetWindowAttribute
    get_bounds.argtypes = (
        wintypes.HWND,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.RECT),
        wintypes.DWORD,
    )
    get_bounds.restype = ctypes.c_long
    extended_frame_bounds = 9
    surface = wintypes.RECT()
    if (
        get_bounds(
            handle, extended_frame_bounds, ctypes.byref(surface), ctypes.sizeof(surface)
        )
        != 0
    ):
        return ClickContinueResult(False, "click-window-bounds-query-failed")
    if geometry != WindowGeometry(
        surface.left,
        surface.top,
        surface.right - surface.left,
        surface.bottom - surface.top,
    ):
        return ClickContinueResult(False, "click-window-geometry-changed")

    client = backend.get_client_geometry(handle)
    if content_size is not None and (client.width, client.height) != content_size:
        return ClickContinueResult(False, "click-client-size-changed")
    x, y = int(point[0] * client.width), int(point[1] * client.height)
    if x > 0x7FFF or y > 0x7FFF:
        return ClickContinueResult(False, "click-point-outside-client-range")
    hit_test = getattr(backend.user32, "WindowFromPoint")
    hit_test.argtypes = (wintypes.POINT,)
    hit_test.restype = wintypes.HWND
    post = getattr(backend.user32, "PostMessageW")
    post.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
    post.restype = wintypes.BOOL
    key_state = getattr(backend.user32, "GetAsyncKeyState")
    key_state.argtypes = (ctypes.c_int,)
    key_state.restype = ctypes.c_short
    system_metric = getattr(backend.user32, "GetSystemMetrics")
    system_metric.argtypes = (ctypes.c_int,)
    system_metric.restype = ctypes.c_int

    location = wintypes.POINT(client.left + x, client.top + y)
    if backend.get_foreground_handle() != handle:
        return ClickContinueResult(False, "click-window-unfocused")
    if hit_test(location) != handle:
        return ClickContinueResult(False, "click-window-occluded")
    sm_swapbutton = 23
    vk_lbutton, vk_rbutton = 0x01, 0x02
    physical_button = vk_rbutton if system_metric(sm_swapbutton) else vk_lbutton
    if key_state(physical_button) & 0x8000:
        return ClickContinueResult(False, "click-button-held", retryable=True)
    if input_refusal is not None and (reason := input_refusal()):
        return ClickContinueResult(False, reason)
    # Target the HWND directly and preserve the user's physical pointer position.
    coordinates = (y << 16) | x
    wm_lbuttondown, wm_lbuttonup = 0x0201, 0x0202
    mk_lbutton = 0x0001
    try:
        if not post(handle, wm_lbuttondown, mk_lbutton, coordinates):
            return ClickContinueResult(False, "click-mouse-down-rejected")
    except Exception:
        _LOG.debug("Continue click Windows button press failed", exc_info=True)
        return ClickContinueResult(False, "click-mouse-down-uncertain")

    try:
        if key_state(physical_button) & 0x8000:
            return ClickContinueResult(False, "click-mouse-up-button-held")
        if post(handle, wm_lbuttonup, 0, coordinates):
            return ClickContinueResult(True, "dispatched")
        # A rejected post did not queue the release. Retry only that message in
        # the same queue so it cannot overtake the already queued press.
        current = backend.get_window(handle)
        if current is None or current.identity != window.identity:
            return ClickContinueResult(False, "click-mouse-up-window-changed")
        if key_state(physical_button) & 0x8000:
            return ClickContinueResult(False, "click-mouse-up-button-held")
        if post(handle, wm_lbuttonup, 0, coordinates):
            return ClickContinueResult(True, "click-mouse-up-recovered")
    except Exception:
        _LOG.debug("Continue click Windows button release failed", exc_info=True)
    return ClickContinueResult(False, "click-mouse-up-uncertain")
