"""Lifetime of a caller waiting for the shared speech model setup."""

from collections.abc import Callable, Container

from PySide6.QtCore import QEvent, QObject, Signal
from shiboken6 import isValid

from vntts.speech import model_readiness
from vntts.speech.model_choices import (
    CONFIGURED_MODELS,
    MODEL_NAMES,
    POCKET_CLONING_MODELS,
    POCKET_MODELS,
    configured_selection,
    setup_choice,
)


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
        model_name: str | None,
        configured_model: bool,
        repair_reason: str,
    ) -> None:
        super().__init__(parent)
        self.backend = (
            setup_choice(backend, model_name) if backend is not None else None
        )
        self.model_name = model_name
        self.verify_download = configured_model and self.backend in CONFIGURED_MODELS
        self.repair_reason = repair_reason if self.backend in POCKET_MODELS else ""
        self.owner = owner
        self._on_ready: Callable[[str], None] | None = on_ready
        self._on_cancel = on_cancel
        if owner is not None:
            owner.installEventFilter(self)
            owner.destroyed.connect(self._abandon)

    @property
    def requires_choice(self) -> bool:
        return self.backend is None

    def package_issue(self, choices: Container[str]) -> str:
        if self.backend is None:
            if not choices:
                return "No speech models are included in this application package."
        elif not model_readiness.included_in_package(self.backend):
            name = MODEL_NAMES.get(self.backend, self.backend)
            return f"{name} is not included in this application package."
        return ""

    def accepts(
        self, backend: str, choices: Container[str], source: str | None
    ) -> bool:
        """Use the same model identity for selection, shared transfers and completion."""
        if self.requires_choice:
            return backend in choices
        if self.backend != backend:
            return False
        if backend not in CONFIGURED_MODELS:
            return True
        return configured_selection(backend, self.model_name) == configured_selection(
            backend, source
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.owner and (
            event.type() in (QEvent.Type.Close, QEvent.Type.Destroy)
            or self.backend in POCKET_CLONING_MODELS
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
