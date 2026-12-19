"""Pocket voice cloning in the shared model dialog."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Literal

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QDialog, QLabel, QWidget

from vntts.huggingface_assets import AssetProgress
from vntts.release_backends import speech_model_choice
from vntts.speech.backends.pocket import model as pocket_model
from vntts.speech.backends.pocket.model import prepare_pocket_model
from vntts.speech.model_operations import POCKET_BACKEND
from vntts.speech.ui.hub_sign_in import HubSignInPanel


class PocketCloningPanel(HubSignInPanel):
    terms_instructions = (
        "Accept the original Pocket model terms in your browser, then continue."
    )

    def __init__(self, parent: QWidget, *, status: QLabel) -> None:
        self.model_name: str | None = None
        super().__init__(parent, status=status)

    def _initial_activity(self) -> AssetProgress:
        return AssetProgress("runtime", "Preparing the original Pocket model...")

    def _worker(self) -> Callable[..., None]:
        return partial(
            prepare_pocket_model,
            model_name=self.model_name,
            continue_event=self.continue_event,
        )

    def _complete(self, error: Exception | None) -> bool:
        ready = error is None and pocket_model.pocket_model_ready(self.model_name)
        if error is not None:
            self.status.setText(f"Unable to prepare Pocket voice cloning: {error}")
            self.retry_button.show()
        elif ready:
            self.status.setText("Pocket voice cloning is ready on this computer.")
        else:
            self.status.setText(
                "Pocket setup did not finish. Retry to prepare voice cloning."
            )
            self.retry_button.show()
        return ready


@dataclass(frozen=True)
class CloningResult:
    choice: str
    ready: bool
    cancelled: bool


class PocketCloning(QObject):
    """Keep the dialog alive through initial progress, authorization retries and exit."""

    started = Signal()
    settled = Signal(object)

    def __init__(self, dialog: QDialog, panel: PocketCloningPanel) -> None:
        super().__init__(dialog)
        self._dialog = dialog
        self._delete_on_close = dialog.testAttribute(
            Qt.WidgetAttribute.WA_DeleteOnClose
        )
        self._panel = panel
        self._phase: Literal["idle", "running", "stopping", "failed"] = "idle"
        panel.starting.connect(self._started)
        panel.settled.connect(self._settled)

    @property
    def engaged(self) -> bool:
        return self._phase != "idle"

    @property
    def running(self) -> bool:
        return self._phase in {"running", "stopping"}

    @property
    def stopping(self) -> bool:
        return self._phase == "stopping"

    def start(self, model_name: str | None) -> None:
        if not self.engaged:
            self._panel.model_name = model_name
            self._panel.start()

    def _started(self) -> None:
        # Progress can close the owner before the runner even becomes active.
        self._phase = "running"
        self._dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.started.emit()

    def dismiss(self) -> None:
        if self._phase == "running":
            self._phase = "stopping"
            self._panel.cancel()
        elif self._phase == "failed":
            self._phase = "idle"

    def _settled(self, ready: bool) -> None:
        # activeChanged(False) precedes finished, including during code renewal.
        cancelled = self.stopping or self._panel.cancel_event.is_set()
        choice = speech_model_choice(POCKET_BACKEND, self._panel.model_name)
        self._phase = "idle" if ready or cancelled else "failed"
        if self._delete_on_close:
            self._dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            # The setup owner can already be gone during application shutdown.
            if not self._dialog.isVisible():
                self._dialog.deleteLater()
        self.settled.emit(CloningResult(choice, ready and not cancelled, cancelled))
