"""Select a capture source and manage its native session."""

import os
import sys
from collections.abc import Callable, Mapping
from threading import Event, Lock

import psutil

from vntts.capture.backends.linux import (
    LinuxX11WindowBackend,
    WaylandWindowBackend,
    ensure_screen_capture_supported,
    is_native_wayland_session,
)
from vntts.capture.backends.macos import MacOSWindowBackend
from vntts.capture.backends.windows import Win32WindowBackend
from vntts.capture.native import (
    CaptureError,
    NativeCaptureSession,
    NativeFrame,
    capture_cancelled,
)
from vntts.capture.window import (
    WindowAmbiguousError,
    WindowBackend,
    WindowCaptureError,
    WindowCaptureUnavailableError,
    WindowGeometry,
    WindowInfo,
    WindowMinimizedError,
    WindowNotFoundError,
)
from vntts.process_identity import process_fingerprint


def create_window_backend(
    *, platform: str | None = None, environment: Mapping[str, str] | None = None
) -> WindowBackend:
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
        self, window_title: str | None, backend: WindowBackend | None = None
    ) -> None:
        super().__init__()
        self._process_identity: tuple[int, dict[str, str]] | None = None
        self.window_title = (window_title or "").strip()
        self._backend = backend
        self._handle: int | None = None
        self.last_window: WindowInfo | None = None
        self._selected_window: WindowInfo | None = None
        self._binding_token: object | None = None

    @property
    def selected_window(self) -> WindowInfo | None:
        return self._selected_window

    @property
    def binding_token(self) -> object | None:
        """A recovered process can reuse both the old PID and window handle."""
        return self._binding_token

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

    def _bind_resolved_window(
        self, window: WindowInfo, *, recovered: bool = False
    ) -> None:
        if (
            recovered
            or self._selected_window is None
            or self._selected_window.identity != window.identity
        ):
            self._binding_token = object()
        self._selected_window = window
        self._handle = window.handle
        self.last_window = window

    @property
    def backend(self) -> WindowBackend:
        if self._backend is None:
            self._backend = create_window_backend()
        return self._backend

    def list_windows(self, *, include_hidden: bool = False) -> list[WindowInfo]:
        if include_hidden and isinstance(self.backend, MacOSWindowBackend):
            return self.backend.list_windows(include_hidden=True)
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
            if not exact:
                exact = [
                    item
                    for item in self.list_windows(include_hidden=True)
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

    def retry_geometry(
        self, *, require_current: Callable[[], None] | None = None
    ) -> WindowGeometry:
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
        # Native geometry and source shutdown may both outlive the selection.
        if require_current is not None:
            require_current()
        self.close()
        if require_current is not None:
            require_current()
        self._process_identity = None
        self._bind_resolved_window(replacement, recovered=True)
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


def capture_target_binding(target: object) -> tuple[str, str | None] | None:
    if isinstance(target, WindowCaptureTarget):
        return "window", target.window_title
    if isinstance(target, DisplayCaptureTarget):
        return "screen", None
    return None


def list_windows(backend: WindowBackend | None = None) -> list[WindowInfo]:
    backend = backend or create_window_backend()
    return backend.list_windows()
