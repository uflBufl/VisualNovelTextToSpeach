"""Pocket voice cloning status and setup action for voice and story editors."""

from typing import TYPE_CHECKING

from PySide6.QtCore import Signal
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from vntts.speech.backends.pocket import model as pocket_model

if TYPE_CHECKING:
    from vntts.model_download_ui import ModelSetup


class PocketSetupControl(QWidget):
    readyChanged = Signal(bool)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        model_setup: ModelSetup | None = None,
        catalog_only: bool = False,
        model_name: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._ready = False
        self.model_setup = model_setup
        self.catalog_only = catalog_only
        self.model_name = model_name
        if model_setup is not None:
            model_setup.pocket_cloning_installed.connect(self.refresh)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.button = QPushButton("Prepare voice cloning...")
        self.button.setAccessibleDescription(
            "Sign in through your browser, accept Pocket model terms and download "
            "the original model once. Built-in voices need no account."
        )
        self.button.clicked.connect(self._open_setup)
        if catalog_only:
            self.button.setText("Settings > Models")
            self.button.setAccessibleDescription(
                "Prepare voice cloning in Settings > Models"
            )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.status, 1)
        layout.addWidget(self.button)
        self.refresh()

    @property
    def is_ready(self) -> bool:
        return self._ready

    def refresh(self) -> None:
        ready = pocket_model.pocket_model_ready(self.model_name)
        changed = self._ready != ready
        self._ready = ready
        self.status.setText(
            "Voice cloning is ready."
            if ready
            else "This reference voice needs Pocket voice cloning."
            if self.catalog_only
            else "Clone voices from a reference recording."
        )
        self.button.setEnabled(not ready)
        if changed:
            self.readyChanged.emit(ready)

    def showEvent(self, event: QShowEvent) -> None:
        self.refresh()
        super().showEvent(event)

    def _open_setup(self) -> None:
        if self.model_setup is None:
            from vntts.model_download_ui import ModelSetup

            self.model_setup = ModelSetup.for_standalone_editor()
            self.model_setup.pocket_cloning_installed.connect(self.refresh)
        if self.catalog_only:
            self.model_setup.open_catalog()
        else:
            self.model_setup.open_pocket_cloning(
                self.window(), self.refresh, self.model_name
            )
