"""Lifetime of a caller waiting for the shared speech model setup."""

from collections.abc import Callable, Container

from PySide6.QtCore import QEvent, QObject, Signal
from shiboken6 import isValid


class ModelRequest(QObject):
    """Keep watching the owner until a single ready or cancel callback is delivered."""

    abandoned = Signal(object)

    def __init__(
        self,
        parent: QObject,
        *,
        backend: str | None,
        owner: QObject | None,
        on_ready: Callable[[str], None],
        on_cancel: Callable[[], None] | None,
        abandon_on_hide: bool,
    ) -> None:
        super().__init__(parent)
        self.backend = backend
        self.owner = owner
        self._on_ready: Callable[[str], None] | None = on_ready
        self._on_cancel = on_cancel
        self._abandon_on_hide = abandon_on_hide
        if owner is not None:
            owner.installEventFilter(self)
            owner.destroyed.connect(self._abandon)

    @property
    def requires_choice(self) -> bool:
        return self.backend is None

    def accepts(self, backend: str, choices: Container[str]) -> bool:
        return backend in choices if self.requires_choice else backend == self.backend

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.owner and (
            event.type() in (QEvent.Type.Close, QEvent.Type.Destroy)
            or self._abandon_on_hide
            and event.type() == QEvent.Type.Hide
        ):
            self._abandon()
        return False

    def _abandon(self) -> None:
        self.release()
        self.abandoned.emit(self)

    def release(self) -> bool:
        """Detach once and report whether the caller can still be notified."""
        if self._on_ready is None:
            return False
        self._on_ready = self._on_cancel = None
        owner, self.owner = self.owner, None
        if not isValid(self):
            return False
        self.deleteLater()
        if owner is not None:
            # An earlier destroyed slot can settle us before our own slot runs.
            if not isValid(owner):
                return False
            owner.removeEventFilter(self)
            owner.destroyed.disconnect(self._abandon)
        return True

    def complete(self, backend: str) -> None:
        callback = self._on_ready
        if self.release() and callback is not None:
            callback(backend)

    def cancel(self) -> None:
        callback = self._on_cancel
        if self.release() and callback is not None:
            callback()
