"""Window identity, geometry and the platform backend contract."""

from dataclasses import dataclass
from typing import Protocol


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


class WindowBackend(Protocol):
    def list_windows(self) -> list[WindowInfo]: ...

    def get_window(self, handle: int) -> WindowInfo | None: ...

    def get_client_geometry(self, handle: int) -> WindowGeometry: ...

    def get_foreground_handle(self) -> int: ...
